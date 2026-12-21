"""Probe: does `norm(h + f0)` beat the hole query `h` at the other occlusion levels (`low`, `medium`)?
(Training-free, reporting only; the four rows and five differences below are fixed, nothing is tuned.)

  python experiments/stage3/probe_levels.py                    # frozen + occl-mixed-s0/1/2, dev low/medium/high
  python experiments/stage3/probe_levels.py --limit 20 --out levels_smoke

Run with the repo's .venv python on GPU 0 only (CUDA_VISIBLE_DEVICES=0). Same dev queries, gallery,
preprocessing, fp16 autocast and metric as probe_blend / probe_select / eval_phase1 (their helpers are
imported). Per model and level, the L2-normalised vectors of
  h     hole query, mean-colour fill painted in memory (eval_phase1's dev `mean`)
  c     the clean query (eval_phase1's dev `clean` of that level)
  f0    the FLUX-filled query (`flux_fill`; the only FLUX fill that exists at low and medium)
  sum1  norm(h + f0)
Gate (a full run stops before any analysis unless it passes; with --limit it is only reported):
  h, c   reproduce eval_phase1's saved `<model>|dev|<level>|{mean,clean}` in 100% of queries, every level;
  f0     of `frozen` reproduces `frozen|dev|<level>|flux` at every level where that key is saved;
  sum1   at `high` reproduces probe_blend's saved `<model>|B_h1` (<DATA_ROOT>/stage3/probes/blend).
Output: R@1 / R@10 / R@100 per model, level and row; paired bootstrap differences (10,000 resamples,
seed 0, 95%) at R@10 and R@1; helps / harms at R@10; mean +- std over the three occl-mixed seeds; and the
differences pooled over the three levels (photos resampled if the levels share the same photos, else
queries). Writes <DATA_ROOT>/stage3/probes/<--out>/{results.csv, ranks.npz, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch
from eval_phase1 import DTYPE, KS, ci, dev_level
from phase1_common import (
    DEV,
    GALLERY_RUN,
    N_BOOT,
    OUT,
    SEED,
    encode,
    found,
    load_encoder,
    local_path,
)
from probe_select import EVAL_DIR, MODELS, SEEDED, norm, to_rank

LEVELS = ("low", "medium", "high")
ROWS = ("h", "f0", "sum1", "c")
DESC = {
    "h": "hole, mean fill",
    "f0": "one FLUX fill",
    "sum1": "norm(h + f0)",
    "c": "clean query (reference)",
}
DIFFS = (("sum1", "h"), ("sum1", "f0"), ("f0", "h"), ("c", "sum1"), ("c", "h"))
DIFF_KS = (10, 1)
HH_ROWS = ("sum1", "f0")  # helps / harms versus h at R@10


def dname(a, b):
    return f"{a} - {b}"


def query_ids(level):
    with open(DEV / "queries" / "true_paste" / level / "manifest.csv") as f:
        return [r["image_id"] for r in csv.DictReader(f)]


def interval(d, boot):
    """(value, lo, hi, excludes_0) in pp: eval_phase1's ci() for the rounded numbers, the unrounded
    percentiles for the 'excludes 0' decision."""
    val, lo, hi = ci(d, boot)
    raw = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
    return val, lo, hi, bool(raw[0] > 0 or raw[1] < 0)


def dstr(t):
    return f"{t[0]:+5.1f} [{t[1]:+5.1f}, {t[2]:+5.1f}]{'*' if t[3] else ' '}"


def seed_line(label, vals):
    """vals: [(value, lo, hi, excludes_0)] of the three occl-mixed seeds."""
    v = np.array([t[0] for t in vals])
    ex = sum(t[3] for t in vals)
    return (
        f"  {label:<14} {v.mean():+.2f}+-{v.std(ddof=1):.2f} (seeds {', '.join(f'{x:+.1f}' for x in v)}; "
        f"interval excludes 0 in {ex}/{len(vals)})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument(
        "--out", default="levels", help="folder under <DATA_ROOT>/stage3/probes"
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    print(f"models {list(MODELS)}; dev {list(LEVELS)}; GPU {gpu}; fp16", flush=True)

    # ---- inputs
    t0 = time.time()
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        g_hotel = np.array([int(r["hotel_id"]) for r in csv.DictReader(f)])
    gvec = torch.from_numpy(
        np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")
    ).cuda()
    assert gvec.shape == (len(g_hotel), 512), gvec.shape
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    if args.limit:
        dev = dev[: args.limit]
    n = len(dev)
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]

    # do the three levels use the same photos? (compare the query ids of the level manifests)
    ids = {lvl: query_ids(lvl) for lvl in LEVELS}
    same_photos = all(
        len(ids[lvl]) == len(set(ids[lvl])) and set(ids[lvl]) == set(ids[LEVELS[0]])
        for lvl in LEVELS
    )
    print(
        f"PHOTOS: query ids of the {len(LEVELS)} level manifests "
        f"({', '.join(f'{lvl} {len(ids[lvl])}' for lvl in LEVELS)}): "
        + (
            "identical sets -> the pooled bootstrap resamples PHOTOS (all three levels of a photo together)"
            if same_photos
            else "NOT the same photos -> the pooled bootstrap resamples queries"
        ),
        flush=True,
    )

    x = {}  # level -> {h, c, f0}: fp16 image tensors
    for lvl in LEVELS:
        d = dev_level(
            q_ids, lvl, args.workers
        )  # clean, mean, white, black, flux (= f0)
        x[lvl] = {"h": d["mean"], "c": d["clean"], "f0": d["flux"]}
        del d
    print(
        f"queries built, {time.time() - t0:.0f} s: dev {n} queries x {len(LEVELS)} levels x {len(ROWS) - 1} query sets",
        flush=True,
    )
    saved = np.load(EVAL_DIR / "ranks.npz")
    blend = np.load(OUT / "probes" / "blend" / "ranks.npz")
    print(
        "saved frozen flux keys: "
        + ", ".join(
            f"{lvl} {'present' if f'frozen|dev|{lvl}|flux' in saved.files else 'ABSENT'}"
            for lvl in LEVELS
        ),
        flush=True,
    )

    @torch.no_grad()
    def search(q):
        sims = q.to(gvec.device).half() @ gvec.T
        return sims.topk(100, dim=1).indices.cpu().numpy()

    # ---- per model: encode, rows, gate
    rank = {}  # (model, level, row) -> ranks
    gate_ok = True
    for name in MODELS:
        t0 = time.time()
        vec, _ = load_encoder(name)
        for lvl in LEVELS:
            v = {k: encode(vec, xx, DTYPE) for k, xx in x[lvl].items()}
            v["sum1"] = norm(v["h"] + v["f0"])
            for row in ROWS:
                rank[(name, lvl, row)] = to_rank(search(v[row]), q_hotel, g_hotel)
            del v
        del vec
        torch.cuda.empty_cache()
        gates = []
        for lvl in LEVELS:
            gates += [
                ("h", lvl, f"{name}|dev|{lvl}|mean", saved),
                ("c", lvl, f"{name}|dev|{lvl}|clean", saved),
            ]
            if name == "frozen" and f"frozen|dev|{lvl}|flux" in saved.files:
                gates.append(("f0", lvl, f"frozen|dev|{lvl}|flux", saved))
        gates.append(("sum1", "high", f"{name}|B_h1", blend))
        for row, lvl, key, src in gates:
            same = float((rank[(name, lvl, row)] == src[key][:n]).mean())
            ok = same == 1.0
            gate_ok &= ok
            where = "probe_blend" if src is blend else "phase-1"
            print(
                f"GATE {name:<14} {lvl:<6} {row:<5} vs saved {key} ({where}): identical ranks in "
                f"{100 * same:.1f}% of queries -> {'OK' if ok else 'FAIL'}",
                flush=True,
            )
        if not gate_ok and not args.limit:
            raise SystemExit("GATE FAILED: nothing scored")
        print(f"{name} encoded and searched, {time.time() - t0:.0f} s", flush=True)
    print(
        f"GATE {'passed' if gate_ok else 'FAILED (smoke run: not enforced)'}",
        flush=True,
    )

    # ---- numbers
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    R = {
        (m, lvl, r): [round(100 * found(rank[(m, lvl, r)], K).mean(), 1) for K in KS]
        for (m, lvl, r) in rank
    }

    def hit(m, lvl, r, K):
        return found(rank[(m, lvl, r)], K).astype(float)

    DF = {}  # (model, level, a, b, K) -> (value, lo, hi, excludes0)
    for m in MODELS:
        for lvl in LEVELS:
            for a, b in DIFFS:
                for K in DIFF_KS:
                    DF[(m, lvl, a, b, K)] = interval(
                        hit(m, lvl, a, K) - hit(m, lvl, b, K), boot
                    )
    HH = {}  # (model, level, row) -> (helps, harms) versus h at R@10
    for m in MODELS:
        for lvl in LEVELS:
            h10 = hit(m, lvl, "h", 10).astype(bool)
            for r in HH_ROWS:
                a10 = hit(m, lvl, r, 10).astype(bool)
                HH[(m, lvl, r)] = (int((a10 & ~h10).sum()), int((~a10 & h10).sum()))
    # pooled over the three levels
    if same_photos:
        pboot = boot  # photo indices: a resampled photo brings all three of its levels
    else:
        pboot = np.random.default_rng(SEED).integers(
            0, len(LEVELS) * n, size=(N_BOOT, len(LEVELS) * n)
        )
    PD = {}  # (model, a, b, K) -> (value, lo, hi, excludes0)
    for m in MODELS:
        for a, b in DIFFS:
            for K in DIFF_KS:
                per = np.stack(
                    [hit(m, lvl, a, K) - hit(m, lvl, b, K) for lvl in LEVELS]
                )  # (levels, n)
                d = per.mean(0) if same_photos else per.reshape(-1)
                PD[(m, a, b, K)] = interval(d, pboot)
    resample = "photos" if same_photos else "queries"

    # ---- print
    for lvl in LEVELS:
        print(f"\n=== dev {lvl}, {n} queries. R@1 / R@10 / R@100 (percent)")
        for m in MODELS:
            print(f"-- {m}")
            for r in ROWS:
                a, b, c = R[(m, lvl, r)]
                print(f"  {r:<6}{DESC[r]:<26}{a:5.1f} / {b:5.1f} / {c:5.1f}")
    seed_ms = {}
    for lvl in LEVELS:
        print(
            f"\n=== dev {lvl}, occl-mixed seeds ({', '.join(SEEDED)}): mean +- std (ddof 1) over {len(SEEDED)} seeds. "
            "R@1 / R@10 / R@100"
        )
        for r in ROWS:
            a = np.array([R[(s, lvl, r)] for s in SEEDED])
            seed_ms[(lvl, r)] = (a.mean(0), a.std(0, ddof=1))
            cells = " / ".join(
                f"{mu:5.1f}+-{sd:3.1f}" for mu, sd in zip(*seed_ms[(lvl, r)])
            )
            print(f"  {r:<6}{DESC[r]:<26}{cells}")

    print(
        f"\n=== PAIRED DIFFERENCES per model and level: percentage points [95% paired bootstrap over queries, "
        f"{N_BOOT} resamples, seed {SEED}]; * = interval excludes 0"
    )
    for lvl in LEVELS:
        for m in MODELS:
            print(f"-- dev {lvl}, {m}")
            print(
                f"  {'difference':<14}"
                + "".join(f"{'R@' + str(K):<24}" for K in DIFF_KS)
            )
            for a, b in DIFFS:
                print(
                    f"  {dname(a, b):<14}"
                    + "".join(f"{dstr(DF[(m, lvl, a, b, K)]):<24}" for K in DIFF_KS)
                )

    print(
        "\n=== HELPS / HARMS at R@10 versus h (number of queries; helps = found with the row, not with h)"
    )
    for lvl in LEVELS:
        for m in MODELS:
            print(
                f"  dev {lvl:<6} {m:<14}"
                + "   ".join(
                    f"{r} helps {HH[(m, lvl, r)][0]} / harms {HH[(m, lvl, r)][1]}"
                    for r in HH_ROWS
                )
            )
    print(
        f"  mean +- std over the {len(SEEDED)} occl-mixed seeds (seed values in brackets)"
    )
    for lvl in LEVELS:
        for r in HH_ROWS:
            for j, w in enumerate(("helps", "harms")):
                v = np.array([HH[(s, lvl, r)][j] for s in SEEDED], float)
                print(
                    f"  dev {lvl:<6} {r:<5} {w:<5} {v.mean():.1f}+-{v.std(ddof=1):.1f} ({', '.join(str(int(t)) for t in v)})"
                )

    print(
        f"\n=== PAIRED DIFFERENCE SUMMARY over the {len(SEEDED)} occl-mixed seeds "
        "(difference in pp; mean+-std, seed values, intervals excluding 0)"
    )
    lines = []
    for lvl in LEVELS:
        for K in DIFF_KS:
            print(f"-- dev {lvl}, R@{K}")
            for a, b in DIFFS:
                lines.append(
                    f"dev {lvl} R@{K}"
                    + seed_line(dname(a, b), [DF[(s, lvl, a, b, K)] for s in SEEDED])
                )
                print(lines[-1][len(f"dev {lvl} R@{K}") :])

    print(
        f"\n=== POOLED over the {len(LEVELS)} levels ({len(LEVELS) * n} queries per model; bootstrap resamples {resample}, "
        f"{N_BOOT} resamples, seed {SEED}); pp [95%]; * = interval excludes 0"
    )
    for m in MODELS:
        print(f"-- {m}")
        print(
            f"  {'difference':<14}" + "".join(f"{'R@' + str(K):<24}" for K in DIFF_KS)
        )
        for a, b in DIFFS:
            print(
                f"  {dname(a, b):<14}"
                + "".join(f"{dstr(PD[(m, a, b, K)]):<24}" for K in DIFF_KS)
            )
    print(f"-- pooled, occl-mixed seeds ({len(SEEDED)})")
    plines = []
    for K in DIFF_KS:
        print(f"-- pooled, R@{K}")
        for a, b in DIFFS:
            plines.append(
                f"pooled R@{K}"
                + seed_line(dname(a, b), [PD[(s, a, b, K)] for s in SEEDED])
            )
            print(plines[-1][len(f"pooled R@{K}") :])

    # ---- save
    out = OUT / "probes" / args.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "kind",
                "model",
                "level",
                "row",
                "ref",
                "metric",
                "value",
                "lo",
                "hi",
                "excludes_0",
            ]
        )
        for (m, lvl, r), vals in R.items():
            for K, val in zip(KS, vals):
                w.writerow(["recall", m, lvl, r, "", f"R@{K}", val, "", "", ""])
        for (m, lvl, a, b, K), (val, lo, hi, ex) in DF.items():
            w.writerow(["diff", m, lvl, a, b, f"R@{K}", val, lo, hi, int(ex)])
        for (m, a, b, K), (val, lo, hi, ex) in PD.items():
            w.writerow(
                ["diff_pooled", m, "pooled", a, b, f"R@{K}", val, lo, hi, int(ex)]
            )
        for (m, lvl, r), (hp, hm) in HH.items():
            w.writerow(["helps", m, lvl, r, "h", "R@10", hp, "", "", ""])
            w.writerow(["harms", m, lvl, r, "h", "R@10", hm, "", "", ""])
    np.savez(
        out / "ranks.npz", **{f"{m}|{lvl}|{r}": v for (m, lvl, r), v in rank.items()}
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": list(MODELS),
                "levels": list(LEVELS),
                "n": n,
                "gpu": gpu,
                "precision": "fp16",
                "gate_ok": bool(gate_ok),
                "same_photos_across_levels": bool(same_photos),
                "pooled_resamples": resample,
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "rows": DESC,
                "recall": {
                    f"{m}|{lvl}|{r}": dict(zip(map(str, KS), v))
                    for (m, lvl, r), v in R.items()
                },
                "seed_mean_std": {
                    f"{lvl}|{r}": {
                        f"R@{K}": [round(float(mu[i]), 2), round(float(sd[i]), 2)]
                        for i, K in enumerate(KS)
                    }
                    for (lvl, r), (mu, sd) in seed_ms.items()
                },
                "diff": {
                    f"{m}|{lvl}|{a}-{b}|R@{K}": dict(
                        zip(("value", "lo", "hi", "excludes_0"), t)
                    )
                    for (m, lvl, a, b, K), t in DF.items()
                },
                "diff_pooled": {
                    f"{m}|{a}-{b}|R@{K}": dict(
                        zip(("value", "lo", "hi", "excludes_0"), t)
                    )
                    for (m, a, b, K), t in PD.items()
                },
                "helps_harms_vs_h_R@10": {
                    f"{m}|{lvl}|{r}": {"helps": hp, "harms": hm}
                    for (m, lvl, r), (hp, hm) in HH.items()
                },
                "summary_lines": lines + plines,
            },
            indent=1,
        )
    )
    if args.limit:
        print(
            f"smoke test: first {args.limit} queries, results saved under --out {args.out}"
        )
    print("PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
