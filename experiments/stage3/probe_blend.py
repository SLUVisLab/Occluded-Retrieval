"""Probe (control for probe_select's `blend`): is FLUX content needed, and how many FLUX fills?
(Training-free, reporting only; every row below is pre-fixed and nothing is tuned or added here.)

  python probe_blend.py                          # frozen + occl-mixed-s0/1/2, dev `high`
  python probe_blend.py --limit 20 --out blend_smoke

Run from experiments/stage3 (or with it on sys.path) with the repo's .venv python on GPU 0 only
(CUDA_VISIBLE_DEVICES=0). Same 1,000 dev `high` queries, gallery, preprocessing, fp16 autocast and
metric as probe_select / eval_phase1 (their helpers are imported). Per model the L2-normalised
vectors
  h hb hw c   hole query painted in memory with the mean / black / white fill, and the clean query
              (eval_phase1's dev `mean`, `black`, `white`, `clean`)
  f0..f4      the five FLUX-filled queries (`flux_fill`, `flux_fill_s1` .. `flux_fill_s4`)
  hc0 hc1     random-colour fill (shapes.fill "colour"), two copies
  hn0 hn1     noise fill (shapes.fill "noise"), two copies
  hflip       the `h` image flipped left-to-right after the eval transform (hole flipped with it)
hc / hn are painted in memory on the official hole pixels at full resolution, then the eval
transform, by calling shapes.fill(img, hole, rng, fills=("colour",)) / ("noise",) with
rng = np.random.default_rng(1000 + query_index + 100000 * j) for copy j (query_index = position in
dev_1k.csv).
Every row is norm(sum of the listed unit vectors) unless a weight is given (see ROWS below).
fbar_n = norm(mean of f0..f_{n-1}) (the same direction as the sum; this is how probe_select builds it).

Gate (the script stops unless it passes; with --limit it is only reported): ranks of h, hb, hw, c
reproduce eval_phase1's saved `<model>|dev|high|{mean,black,white,clean}` in 100% of queries, f0
reproduces `frozen|dev|high|flux` (the only saved FLUX key), and fbar5 / blend5 reproduce
probe_select's saved `<model>|fbar` / `<model>|blend`.
Output per model and row: R@1 / R@10 / R@100, mean +- std over the three occl-mixed seeds, paired
bootstrap differences (10,000 resamples, seed 0, 95%) at R@10 and R@1 versus h, f0, blend5.
Writes <DATA_ROOT>/stage3/probes/<--out>/{results.csv, ranks.npz, summary.json}.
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
    IMG_T,
    N_BOOT,
    OUT,
    SEED,
    encode,
    fill,
    found,
    load_encoder,
    load_queries,
    local_path,
)
from PIL import Image
from probe_select import EVAL_DIR, FLUX_QT, LEVEL, MODELS, SEEDED, norm, to_rank
from torch.utils.data import DataLoader, Dataset

W_CURVE = (0.0, 0.25, 0.5, 0.75, 1.0)
REFS = ("h", "f0", "blend5")  # paired differences are taken against these
DIFF_KS = (10, 1)
# (name, description); the order is the print order
ROWS = [
    ("h", "hole, mean fill"),
    ("hb", "hole, black fill"),
    ("hw", "hole, white fill"),
    ("f0", "one FLUX fill"),
    ("c", "clean query (reference)"),
    ("fbar5", "norm(f0+..+f4)"),
    ("blend5", "norm(h + fbar5)"),
    ("A1", "h + hb"),
    ("A2", "h + hb + hw"),
    ("A3", "h + hb + hw + hc0 + hn0"),
    ("A4", "h + hb + hw + hc0 + hc1 + hn0 + hn1"),
    ("A5", "h + hflip"),
    ("B_f1", "f0"),
    ("B_f2", "fbar_2"),
    ("B_f3", "fbar_3"),
    ("B_f5", "fbar5"),
    ("B_h1", "norm(h + f0)"),
    ("B_h2", "norm(h + fbar_2)"),
    ("B_h3", "norm(h + fbar_3)"),
    ("B_h5", "blend5"),
    ("B_h1_j1", "norm(h + f1)"),
    ("B_h1_j2", "norm(h + f2)"),
    ("B_h1_j3", "norm(h + f3)"),
    ("B_h1_j4", "norm(h + f4)"),
    *[(f"C_w{w:.2f}", f"norm({w:.2f} * fbar5 + {1 - w:.2f} * h)") for w in W_CURVE],
    ("D1", "norm(A3 + fbar5)"),
]
ROW_NAMES = [r for r, _ in ROWS]
DESC = dict(ROWS)
J_ROWS = ("B_h1", "B_h1_j1", "B_h1_j2", "B_h1_j3", "B_h1_j4")  # norm(h + f_j), j = 0..4
EXTRA = (("colour", 0), ("colour", 1), ("noise", 0), ("noise", 1))  # -> hc0 hc1 hn0 hn1


class ExtraFills(Dataset):
    """true_paste photo + its official hole -> (4, 3, 224, 224): hc0, hc1, hn0, hn1, painted at full
    resolution with shapes.fill (rng seeded by query position and copy), then the eval transform."""

    def __init__(self, paths, holes):
        self.paths, self.holes = paths, holes

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = np.array(Image.open(self.paths[i]).convert("RGB"))
        hole = np.asarray(Image.open(self.holes[i]).convert("L")) > 127
        assert hole.shape == a.shape[:2], (hole.shape, a.shape)
        imgs = []
        for name, j in EXTRA:
            rng = np.random.default_rng(1000 + i + 100000 * j)
            imgs.append(IMG_T(Image.fromarray(fill(a, hole, rng, fills=(name,))[0])))
        return torch.stack(imgs)


def extra_fills(q_ids, workers):
    with open(DEV / "queries" / "true_paste" / LEVEL / "manifest.csv") as f:
        m = {r["image_id"]: r for r in csv.DictReader(f)}
    ds = ExtraFills([m[i]["path"] for i in q_ids], [m[i]["hole"] for i in q_ids])
    x = torch.cat(
        [b.half() for b in DataLoader(ds, batch_size=50, num_workers=workers)]
    )
    return {f"h{n[0]}{j}": x[:, k].contiguous() for k, (n, j) in enumerate(EXTRA)}


def vectors(v):
    """Every row of ROWS (unit vectors, (n, 512)) from the encoded query sets v."""

    def S(*vs):
        return norm(sum(vs))

    def fb(k):
        return norm(torch.stack([v[f"f{i}"] for i in range(k)]).mean(0))

    h, hb, hw = v["h"], v["hb"], v["hw"]
    fbar5 = fb(5)
    A3 = S(h, hb, hw, v["hc0"], v["hn0"])
    r = {
        "h": h, "hb": hb, "hw": hw, "f0": v["f0"], "c": v["c"],
        "fbar5": fbar5, "blend5": S(h, fbar5),
        "A1": S(h, hb),
        "A2": S(h, hb, hw),
        "A3": A3,
        "A4": S(h, hb, hw, v["hc0"], v["hc1"], v["hn0"], v["hn1"]),
        "A5": S(h, v["hflip"]),
        "B_f1": v["f0"], "B_f2": fb(2), "B_f3": fb(3), "B_f5": fbar5,
        "B_h1": S(h, v["f0"]), "B_h2": S(h, fb(2)), "B_h3": S(h, fb(3)), "B_h5": S(h, fbar5),
        "D1": S(A3, fbar5),
    }  # fmt: skip
    for j in range(1, 5):
        r[f"B_h1_j{j}"] = S(h, v[f"f{j}"])
    for w in W_CURVE:
        r[f"C_w{w:.2f}"] = norm(w * fbar5 + (1 - w) * h)
    assert set(r) == set(ROW_NAMES)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument(
        "--out", default="blend", help="folder under <DATA_ROOT>/stage3/probes"
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    print(f"models {list(MODELS)}; dev {LEVEL}; GPU {gpu}; fp16", flush=True)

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
    d = dev_level(
        q_ids, LEVEL, args.workers
    )  # clean, mean, white, black, flux (= f0), fp16
    x = {
        "h": d["mean"],
        "hb": d["black"],
        "hw": d["white"],
        "c": d["clean"],
        "f0": d["flux"],
    }
    for k, qt in enumerate(FLUX_QT[1:], 1):
        x[f"f{k}"] = load_queries(q_ids, LEVEL, qt, args.workers)[0].half()
    del d
    x.update(extra_fills(q_ids, args.workers))
    x["hflip"] = torch.flip(x["h"], dims=[3])
    print(
        f"queries built, {time.time() - t0:.0f} s: dev {LEVEL} {n} queries x {len(x)} query sets",
        flush=True,
    )
    saved = np.load(EVAL_DIR / "ranks.npz")
    sel = np.load(OUT / "probes" / "select" / "ranks.npz")

    @torch.no_grad()
    def search(q):
        sims = q.to(gvec.device).half() @ gvec.T
        return sims.topk(100, dim=1).indices.cpu().numpy()

    # ---- per model: encode, rows, gate
    rank = {}  # (model, row) -> ranks
    gate_ok = True
    for name in MODELS:
        t0 = time.time()
        vec, _ = load_encoder(name)
        v = {k: encode(vec, xx, DTYPE) for k, xx in x.items()}
        del vec
        torch.cuda.empty_cache()
        for row, vv in vectors(v).items():
            rank[(name, row)] = to_rank(search(vv), q_hotel, g_hotel)
        del v
        gates = [
            ("h", f"{name}|dev|{LEVEL}|mean", saved), ("hb", f"{name}|dev|{LEVEL}|black", saved),
            ("hw", f"{name}|dev|{LEVEL}|white", saved), ("c", f"{name}|dev|{LEVEL}|clean", saved),
            ("fbar5", f"{name}|fbar", sel), ("blend5", f"{name}|blend", sel),
        ]  # fmt: skip
        if name == "frozen":
            gates.append(("f0", f"{name}|dev|{LEVEL}|flux", saved))
        for row, key, src in gates:
            same = float((rank[(name, row)] == src[key][:n]).mean())
            ok = same == 1.0
            gate_ok &= ok
            print(
                f"GATE {name:<14} {row:<6} vs saved {key}: identical ranks in {100 * same:.1f}% of queries "
                f"-> {'OK' if ok else 'FAIL'}",
                flush=True,
            )
        if not gate_ok and not args.limit:
            raise SystemExit("GATE FAILED: nothing scored")
        for row, ref in (("C_w0.00", "h"), ("C_w1.00", "fbar5"), ("C_w0.50", "blend5")):
            same = bool((rank[(name, row)] == rank[(name, ref)]).all())
            print(
                f"CHECK {name:<14} {row} ranks identical to {ref}: {same}", flush=True
            )
            assert same, f"{name}: {row} != {ref}"
        print(f"{name} encoded and searched, {time.time() - t0:.0f} s", flush=True)
    print(
        f"GATE {'passed' if gate_ok else 'FAILED (smoke run: not enforced)'}",
        flush=True,
    )

    # ---- numbers
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    R = {
        (m, r): [round(100 * found(rank[(m, r)], K).mean(), 1) for K in KS]
        for m, r in rank
    }
    DF = {}  # (model, row, ref, K) -> (value, lo, hi, excludes0)
    for m in MODELS:
        for r in ROW_NAMES:
            for ref in REFS:
                if r == ref:
                    continue
                for K in DIFF_KS:
                    dd = found(rank[(m, r)], K).astype(float) - found(
                        rank[(m, ref)], K
                    ).astype(float)
                    val, lo, hi = ci(dd, boot)
                    raw = np.percentile(dd[boot].mean(1) * 100, [2.5, 97.5])
                    DF[(m, r, ref, K)] = (val, lo, hi, bool(raw[0] > 0 or raw[1] < 0))

    def dstr(t):
        return f"{t[0]:+5.1f} [{t[1]:+5.1f}, {t[2]:+5.1f}]{'*' if t[3] else ' '}"

    print(f"\n=== dev {LEVEL}, {n} queries. R@1 / R@10 / R@100 (percent)")
    for m in MODELS:
        print(f"-- {m}")
        for r in ROW_NAMES:
            a, b, c = R[(m, r)]
            print(f"  {r:<9}{DESC[r]:<44}{a:5.1f} / {b:5.1f} / {c:5.1f}")
    print(
        f"\n=== occl-mixed seeds ({', '.join(SEEDED)}): mean +- std (ddof 1) over {len(SEEDED)} seeds. R@1 / R@10 / R@100"
    )
    seed_ms = {}
    for r in ROW_NAMES:
        a = np.array([R[(s, r)] for s in SEEDED])
        seed_ms[r] = (a.mean(0), a.std(0, ddof=1))
        cells = " / ".join(f"{mu:5.1f}+-{sd:3.1f}" for mu, sd in zip(*seed_ms[r]))
        print(f"  {r:<9}{DESC[r]:<44}{cells}")

    # B_h1 over j = 0..4: is f0 a lucky choice?
    jstat = {}
    print(
        "\n=== B_h1 over the five FLUX fills j = 0..4: norm(h + f_j); mean [min, max] over j"
    )
    for m in MODELS:
        rec = np.array([R[(m, r)] for r in J_ROWS])
        jstat[m] = {
            "recall_mean": rec.mean(0).tolist(),
            "recall_min": rec.min(0).tolist(),
            "recall_max": rec.max(0).tolist(),
        }
        line = f"  {m:<14}R@1/10/100 " + " / ".join(
            f"{mu:5.1f} [{lo:5.1f},{hi:5.1f}]"
            for mu, lo, hi in zip(rec.mean(0), rec.min(0), rec.max(0))
        )
        print(line)
        for ref in REFS:
            for K in DIFF_KS:
                # norm(h + f0) is B_h1; against h / f0 / blend5 per j
                vals = [DF[(m, r, ref, K)] for r in J_ROWS]
                v = np.array([t[0] for t in vals])
                ex = sum(t[3] for t in vals)
                jstat[m][f"vs_{ref}_R@{K}"] = {
                    "mean": float(v.mean()),
                    "min": float(v.min()),
                    "max": float(v.max()),
                    "excl0_of_5": int(ex),
                }
                print(
                    f"      vs {ref:<6} R@{K:<2} diff mean {v.mean():+.2f} [{v.min():+.1f}, {v.max():+.1f}]  "
                    f"interval excludes 0 in {ex}/5 fills"
                )
    print("  mean over j, seeds' own values and mean +- std over seeds")
    for K_i, K in enumerate(KS):
        a = np.array([jstat[s]["recall_mean"][K_i] for s in SEEDED])
        print(
            f"    R@{K:<3} mean over j: {a.mean():5.1f}+-{a.std(ddof=1):3.1f} (seeds {', '.join(f'{x:.1f}' for x in a)})"
        )

    def summary_line(r, ref, K, models=SEEDED):
        t = [DF[(s, r, ref, K)] for s in models]
        v = np.array([x[0] for x in t])
        ex = sum(x[3] for x in t)
        return (
            f"  {r:<9} vs {ref:<6} R@{K:<2} {v.mean():+.2f}+-{v.std(ddof=1):.2f} (seeds {', '.join(f'{x:+.1f}' for x in v)}; "
            f"interval excludes 0 in {ex}/3)"
        )

    print(
        f"\n=== PAIRED DIFFERENCES per model: percentage points [95% paired bootstrap, {N_BOOT} resamples, seed {SEED}]; * = interval excludes 0"
    )
    for m in MODELS:
        print(f"-- {m}")
        print(
            f"  {'row':<9}"
            + "".join(
                f"{'vs ' + ref + ' R@' + str(K):<24}" for ref in REFS for K in DIFF_KS
            )
        )
        for r in ROW_NAMES:
            cells = ""
            for ref in REFS:
                for K in DIFF_KS:
                    cells += f"{dstr(DF[(m, r, ref, K)]) if r != ref else '-':<24}"
            print(f"  {r:<9}{cells}")
    print(
        f"\n=== PAIRED DIFFERENCE SUMMARY over the {len(SEEDED)} occl-mixed seeds (difference in pp; mean+-std, seed values)"
    )
    lines = []
    for ref in REFS:
        for K in DIFF_KS:
            print(f"-- versus {ref}, R@{K}")
            for r in ROW_NAMES:
                if r != ref:
                    lines.append(summary_line(r, ref, K))
                    print(lines[-1])
    print("-- frozen (single model), same differences: see the per-model block above")

    # ---- save
    out = OUT / "probes" / args.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["kind", "model", "row", "ref", "metric", "value", "lo", "hi", "excludes_0"]
        )
        for (m, r), vals in R.items():
            for K, val in zip(KS, vals):
                w.writerow(["recall", m, r, "", f"R@{K}", val, "", "", ""])
        for (m, r, ref, K), (val, lo, hi, ex) in DF.items():
            w.writerow(["diff", m, r, ref, f"R@{K}", val, lo, hi, int(ex)])
    np.savez(out / "ranks.npz", **{f"{m}|{r}": v for (m, r), v in rank.items()})
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": list(MODELS),
                "level": LEVEL,
                "n": n,
                "gpu": gpu,
                "precision": "fp16",
                "gate_ok": bool(gate_ok),
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "rows": DESC,
                "recall": {
                    f"{m}|{r}": dict(zip(map(str, KS), v)) for (m, r), v in R.items()
                },
                "seed_mean_std": {
                    r: {
                        f"R@{K}": [round(float(mu[i]), 2), round(float(sd[i]), 2)]
                        for i, K in enumerate(KS)
                    }
                    for r, (mu, sd) in seed_ms.items()
                },
                "diff": {
                    f"{m}|{r}|vs_{ref}|R@{K}": {
                        "value": val,
                        "lo": lo,
                        "hi": hi,
                        "excludes_0": ex,
                    }
                    for (m, r, ref, K), (val, lo, hi, ex) in DF.items()
                },
                "j_over_fills": jstat,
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
