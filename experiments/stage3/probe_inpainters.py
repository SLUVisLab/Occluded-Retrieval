"""Probe (Q43): does the hole + fill sum work with cheap inpainters?
(Training-free, reporting only; the eight rows and the differences below are fixed, nothing is tuned.)

  python experiments/stage3/probe_inpainters.py              # frozen + occl-mixed-s0/1/2, dev medium/high
  python experiments/stage3/probe_inpainters.py --limit 20 --out inpainters_smoke

Run with the repo's .venv python on one GPU, after make_cheap_fills.py. Same dev queries, gallery,
preprocessing, fp16 autocast and metric as probe_levels / probe_blend / eval_phase1 (their helpers are
imported). Per model and level, the L2-normalised vectors of
  h        hole query, mean-colour fill painted in memory (eval_phase1's dev `mean`)
  c        the clean query (eval_phase1's dev `clean` of that level)
  f_<x>    the query filled by x: flux (`flux_fill`), telea, lama (same compositing, see make_cheap_fills.py)
  s_<x>    norm(h + f_<x>)
Gate (a full run stops before any analysis unless it passes; with --limit it is only reported):
  h, c     reproduce eval_phase1's saved `<model>|dev|<level>|{mean,clean}` in 100% of queries;
  f_flux   of `frozen` reproduces `frozen|dev|<level>|flux`;
  s_flux   reproduces probe_levels' saved `<model>|<level>|sum1`.
The gate is always 100%, for all models before any analysis. By default the saved ranks are the ones made on
an A100. fp16 rounding differs between GPU types, so on another GPU type pass --ref-dir: a folder with
phase1/{ranks.npz,summary.json} and levels/{ranks.npz,summary.json}, made on that GPU type by the unchanged
eval_phase1.py and probe_levels.py:
  python experiments/stage3/eval_phase1.py --runs occl-mixed-s0,occl-mixed-s1,occl-mixed-s2 \
      --out ../probes/a4000_reference/phase1
  python experiments/stage3/probe_levels.py --limit 1000 --out a4000_reference/levels
(1000 = all dev queries; with --limit, probe_levels reports its gate against the A100 ranks instead of
stopping.) With --ref-dir the reference is first compared with the A100 ranks (information, not a gate),
printed and saved to <ref-dir>/hardware_check.json.
Output: R@1 / R@10 / R@100 per model, level and row; paired bootstrap differences (10,000 resamples,
seed 0, 95%) at R@10 and R@1; helps / harms versus h at R@10; mean +- std over the three occl-mixed seeds.
Writes <DATA_ROOT>/stage3/probes/<--out>/{results.csv, ranks.npz, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from eval_phase1 import DTYPE, KS, dev_level
from phase1_common import (
    DEV,
    GALLERY_RUN,
    N_BOOT,
    OUT,
    SEED,
    encode,
    found,
    load_encoder,
    load_queries,
    local_path,
)
from probe_levels import dname, dstr, interval, seed_line
from probe_select import EVAL_DIR, MODELS, SEEDED, norm, to_rank

LEVELS = ("medium", "high")
FILLS = {"flux": "flux_fill", "telea": "telea", "lama": "lama"}  # -> query folder
DESC = {
    "h": "hole, mean fill",
    **{f"f_{x}": f"{x} fill alone" for x in FILLS},
    **{f"s_{x}": f"norm(h + f_{x})" for x in FILLS},
    "c": "clean query (reference)",
}
ROWS = tuple(DESC)
HH_ROWS = tuple(r for r in ROWS if r not in ("h", "c"))  # helps / harms versus h
DIFFS = (
    *((f"f_{x}", "h") for x in FILLS),
    *((f"s_{x}", "h") for x in FILLS),
    *((f"s_{x}", f"f_{x}") for x in FILLS),
    ("s_telea", "s_flux"),
    ("s_lama", "s_flux"),
)
DIFF_KS = (10, 1)
A100_REF = {"phase1": EVAL_DIR, "levels": OUT / "probes" / "levels"}


def gated(name, lvl):
    """(row, reference file, key) of every gated row of one model and level."""
    rows = [
        ("h", "phase1", f"{name}|dev|{lvl}|mean"),
        ("c", "phase1", f"{name}|dev|{lvl}|clean"),
        ("s_flux", "levels", f"{name}|{lvl}|sum1"),
    ]
    if name == "frozen":
        rows.append(("f_flux", "phase1", f"frozen|dev|{lvl}|flux"))
    return rows


def compare(new, old):
    """% identical ranks, max position shift (a miss counts as rank 101), hit-count differences at KS."""
    a, b = (np.where(r == 0, 101, r).astype(int) for r in (new, old))
    return {
        "identical_pct": round(100 * float((a == b).mean()), 1),
        "max_shift": int(np.abs(a - b).max()),
        "hit_diff": {
            str(K): int(found(new, K).sum()) - int(found(old, K).sum()) for K in KS
        },
    }


def cstr(r):
    return (
        f"identical {r['identical_pct']:5.1f}%, max shift {r['max_shift']}, hit-count diff R@1/10/100 "
        + " / ".join(f"{h:+d}" for h in r["hit_diff"].values())
    )


def hardware_check(ref, a100, gpus, path):
    """The reference ranks against the A100 ranks, both made by the same unchanged scripts."""
    print(
        f"HARDWARE CHECK (information, not a gate): reference ({gpus['phase1']} / {gpus['levels']}) versus the "
        "saved A100 ranks, both from the unchanged eval_phase1.py / probe_levels.py",
        flush=True,
    )
    rec = {}
    for m in MODELS:
        for lvl in LEVELS:
            for row, src, key in gated(m, lvl):
                r = rec[f"{m}|{lvl}|{row}"] = compare(ref[src][key], a100[src][key])
                print(f"HW {m:<14} {lvl:<6} {row:<6} {cstr(r)}", flush=True)
    pct = [r["identical_pct"] for r in rec.values()]
    print(
        f"HW summary, {len(rec)} rows: identical {min(pct)}% to {max(pct)}%, largest shift "
        f"{max(r['max_shift'] for r in rec.values())}, largest hit-count diff "
        f"{max(abs(h) for r in rec.values() for h in r['hit_diff'].values())}",
        flush=True,
    )
    path.write_text(json.dumps({"reference_gpu": gpus, "rows": rec}, indent=1))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument(
        "--out", default="inpainters", help="folder under <DATA_ROOT>/stage3/probes"
    )
    ap.add_argument(
        "--ref-dir",
        type=Path,
        default=None,
        help="reference ranks made on this GPU type; default: the saved A100 files",
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    ref_dirs = (
        {k: args.ref_dir / k for k in A100_REF}
        if args.ref_dir is not None
        else A100_REF
    )
    ref_gpu = {
        k: json.loads((d / "summary.json").read_text())["gpu"]
        for k, d in ref_dirs.items()
    }
    if args.ref_dir is not None:
        print(
            f"Measured on an {gpu} against a reference made on an {ref_gpu['phase1']}; "
            "the A100 rerun is still planned.",
            flush=True,
        )
        assert set(ref_gpu.values()) == {gpu}, (ref_gpu, gpu)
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

    x = {}  # level -> {h, c, f_flux, f_telea, f_lama}: fp16 image tensors
    for lvl in LEVELS:
        d = dev_level(q_ids, lvl, args.workers)  # clean, mean, white, black, flux
        x[lvl] = {"h": d["mean"], "c": d["clean"], "f_flux": d["flux"]}
        del d
        for name in ("telea", "lama"):
            x[lvl][f"f_{name}"] = load_queries(q_ids, lvl, FILLS[name], args.workers)[
                0
            ].half()
        assert all(len(t) == n for t in x[lvl].values())
    print(
        f"queries built, {time.time() - t0:.0f} s: dev {n} queries x {len(LEVELS)} levels x {len(x[LEVELS[0]])} query sets",
        flush=True,
    )
    timing = {}
    for name in ("telea", "lama"):
        for lvl in LEVELS:
            t = json.loads((DEV / "raw" / f"{name}_timing_{lvl}.json").read_text())
            timing[f"{name}|{lvl}"] = t
            print(
                f"TIMING {name:<6} {lvl:<7} mean {t['mean_ms']} / median {t['median_ms']} / p95 {t['p95_ms']} ms per "
                f"query, batch 1, n {t['n']} ({t['hardware']})",
                flush=True,
            )
    ref = {k: np.load(d / "ranks.npz") for k, d in ref_dirs.items()}
    a100 = {k: np.load(d / "ranks.npz") for k, d in A100_REF.items()}
    hw = None
    if args.ref_dir is not None:
        hw = hardware_check(ref, a100, ref_gpu, args.ref_dir / "hardware_check.json")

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
            for f_ in FILLS:
                v[f"s_{f_}"] = norm(v["h"] + v[f"f_{f_}"])
            for row in ROWS:
                rank[(name, lvl, row)] = to_rank(search(v[row]), q_hotel, g_hotel)
            del v
        del vec
        torch.cuda.empty_cache()
        for lvl in LEVELS:
            for row, src, key in gated(name, lvl):
                rk = rank[(name, lvl, row)]
                same = float((rk == ref[src][key][:n]).mean())
                ok = same == 1.0
                gate_ok &= ok
                print(
                    f"GATE {name:<14} {lvl:<6} {row:<6} vs {key} ({src}, {ref_gpu[src]}): identical ranks in "
                    f"{100 * same:.1f}% of queries -> {'OK' if ok else 'FAIL'}",
                    flush=True,
                )
                if args.ref_dir is not None:
                    print(
                        f"  info, vs the A100 ranks: {cstr(compare(rk, a100[src][key][:n]))}",
                        flush=True,
                    )
        print(f"{name} encoded and searched, {time.time() - t0:.0f} s", flush=True)
    if not gate_ok and not args.limit:  # all models are gated first
        raise SystemExit("GATE FAILED: nothing scored")
    print(
        f"GATE {'passed' if gate_ok else 'FAILED (smoke run: not enforced)'}",
        flush=True,
    )

    # ---- numbers
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    R = {
        key: [round(100 * found(rk, K).mean(), 1) for K in KS]
        for key, rk in rank.items()
    }

    def hit(m, lvl, r, K):
        return found(rank[(m, lvl, r)], K).astype(float)

    DF = {}  # (model, level, a, b, K) -> (value, lo, hi, excludes0)
    HH = {}  # (model, level, row) -> (helps, harms) versus h at R@10
    for m in MODELS:
        for lvl in LEVELS:
            for a, b in DIFFS:
                for K in DIFF_KS:
                    DF[(m, lvl, a, b, K)] = interval(
                        hit(m, lvl, a, K) - hit(m, lvl, b, K), boot
                    )
            h10 = hit(m, lvl, "h", 10).astype(bool)
            for r in HH_ROWS:
                a10 = hit(m, lvl, r, 10).astype(bool)
                HH[(m, lvl, r)] = (int((a10 & ~h10).sum()), int((~a10 & h10).sum()))

    # ---- print
    for lvl in LEVELS:
        print(f"\n=== dev {lvl}, {n} queries. R@1 / R@10 / R@100 (percent)")
        for m in MODELS:
            print(f"-- {m}")
            for r in ROWS:
                a, b, c = R[(m, lvl, r)]
                print(f"  {r:<9}{DESC[r]:<26}{a:5.1f} / {b:5.1f} / {c:5.1f}")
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
            print(
                f"  {r:<9}{DESC[r]:<26}{cells}   (R@10 seeds {', '.join(f'{t:.1f}' for t in a[:, 1])})"
            )

    print(
        f"\n=== PAIRED DIFFERENCES per model and level: percentage points [95% paired bootstrap over queries, "
        f"{N_BOOT} resamples, seed {SEED}]; * = interval excludes 0"
    )
    for lvl in LEVELS:
        for m in MODELS:
            print(f"-- dev {lvl}, {m}")
            print(
                f"  {'difference':<20}"
                + "".join(f"{'R@' + str(K):<24}" for K in DIFF_KS)
            )
            for a, b in DIFFS:
                print(
                    f"  {dname(a, b):<20}"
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
                    f"{r} {HH[(m, lvl, r)][0]} / {HH[(m, lvl, r)][1]}" for r in HH_ROWS
                )
            )
    print(
        f"  mean +- std over the {len(SEEDED)} occl-mixed seeds (seed values in brackets)"
    )
    for lvl in LEVELS:
        for r in HH_ROWS:
            cells = []
            for j, w in enumerate(("helps", "harms")):
                v = np.array([HH[(s, lvl, r)][j] for s in SEEDED], float)
                cells.append(
                    f"{w} {v.mean():.1f}+-{v.std(ddof=1):.1f} ({', '.join(str(int(t)) for t in v)})"
                )
            print(f"  dev {lvl:<6} {r:<8} {'   '.join(cells)}")

    print(
        f"\n=== PAIRED DIFFERENCE SUMMARY over the {len(SEEDED)} occl-mixed seeds "
        "(difference in pp; mean+-std, seed values, intervals excluding 0)"
    )
    lines = []
    for lvl in LEVELS:
        for K in DIFF_KS:
            print(f"-- dev {lvl}, R@{K}")
            for a, b in DIFFS:
                line = seed_line(dname(a, b), [DF[(s, lvl, a, b, K)] for s in SEEDED])
                lines.append(f"dev {lvl} R@{K}{line}")
                print(line)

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
                "gate": "identical ranks in 100% of queries",
                "reference": "saved A100 ranks"
                if args.ref_dir is None
                else args.ref_dir.name,
                "reference_gpu": ref_gpu,
                "hardware_check_reference_vs_a100": hw,
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "rows": DESC,
                "fill_timing": timing,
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
                "helps_harms_vs_h_R@10": {
                    f"{m}|{lvl}|{r}": {"helps": hp, "harms": hm}
                    for (m, lvl, r), (hp, hm) in HH.items()
                },
                "summary_lines": lines,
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
