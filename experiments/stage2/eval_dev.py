"""Stage-2 dev comparison: every trained stage-2 query encoder, and the frozen hotel encoder, on the
1,000 dev queries at every occlusion level, against FLUX + the frozen encoder.

Step 5 of the order of work in notes/specs/stage2.md. Dev is used only for this comparison: no
tuning, no checkpoint selection (each run's best.pt was picked on the held-out hotels), and the
test queries are never loaded.

  python eval_dev.py                          # frozen + every run in <DATA_ROOT>/stage2/runs
  python eval_dev.py --levels high --models frozen   # the sanity gate alone
  python eval_dev.py --limit 40               # smoke test (nothing is saved)

Queries, preprocessing, hole-to-patch mapping, gallery and metric are those of stage 1's
hotel_encoder_dev.py (run s1-03), imported from there: the baselines author's eval transform
(resize short side to 224, bicubic, centre crop), a 16 px patch is hidden if any pixel of the
(dilated) hole falls in it after the same resize and crop, the gallery is s1-03's cached vectors
of the frozen hotel encoder (24,554 photos), and the score is the rank of the first same-hotel
gallery photo within the top 100 (R@1 / R@10 / R@100). Query types: true_paste (clean, nothing
hidden), black, white, flux_fill (FLUX seed 0; the hole is passed as `hidden`). Models run under
fp16 autocast, as s1-03 did: under bf16 (used in training) the frozen encoder moves near-ties and
misses the s1-03 gate at FLUX by 0.3. `--precision bf16 --no-gate --out dev_eval_bf16` is the
sensitivity check.

Sanity gate, before any trained model is scored: the frozen encoder must reproduce s1-03 at
`high`, R@10 (black 34.2, FLUX 40.9, clean 44.5) within 0.15, else the script stops.

Comparisons per level at R@1 and R@10, as differences with paired-bootstrap 95% intervals
(10,000 resamples, seed 0):
  a  every row vs frozen + flux_fill (the bar to beat)
  b  every row vs frozen on the same query type
  c  fi-k12 black vs occl black
  d  fi-ft-k8 black vs occl black
  e  occl black vs occl-clean black
  f  white vs black, for each model
Writes <DATA_ROOT>/stage2/<--out, default dev_eval>/{ranks.npz, results.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "stage1"))
from eval_heldout import load_run
from hotel_encoder_dev import (
    DEV,
    GALLERY_RUN,
    LEVELS,
    N_BOOT,
    QTYPES,
    SEED,
    Photos,
    first_hit_ranks,
    found,
)
from local_paths import DATA_ROOT, local_path
from model import Hotel

RUNS = DATA_ROOT / "stage2" / "runs"
KS = (1, 10, 100)
GATE_LEVEL, GATE_TOL = "high", 0.15
GATE = {"black": 34.2, "flux_fill": 40.9, "true_paste": 44.5}  # R@10, s1-03 (RUNS.md)
PRECISION = {"bf16": torch.bfloat16, "fp16": torch.float16}


def make_encoder(name, device):
    """Returns f(x, hidden) -> (B, 512) normalised vectors for one model."""
    if name == "frozen":
        m = Hotel().to(device).eval()
        return lambda x, hidden: m.vector(x)
    m, _ = load_run(name)
    return lambda x, hidden: m(x, hidden)


@torch.no_grad()
def vectors(f, x, hidden, dtype, bs=100):
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype):
            out.append(f(x[i : i + bs].cuda(), hidden[i : i + bs].cuda()).float())
    v = torch.cat(out)
    assert torch.isfinite(v).all(), "non-finite query vectors"
    return v


def load_queries(q_ids, lvl, qt, workers):
    with open(DEV / "queries" / qt / lvl / "manifest.csv") as f:
        m = {r["image_id"]: r for r in csv.DictReader(f)}
    paths = [m[i]["path"] for i in q_ids]
    holes = None if qt == "true_paste" else [m[i]["hole"] for i in q_ids]  # clean: nothing hidden
    xs, hs = [], []
    for x, h in DataLoader(Photos(paths, holes, hide_frac=0.0), batch_size=50, num_workers=workers):
        xs.append(x)
        hs.append(h)
    return torch.cat(xs), torch.cat(hs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="default: frozen + every run with a best.pt")
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--qtypes", default=",".join(QTYPES))
    ap.add_argument("--limit", type=int, default=0, help="smoke test on the first N queries; saves nothing")
    ap.add_argument("--precision", default="fp16", choices=list(PRECISION))
    ap.add_argument("--no-gate", action="store_true", help="report the sanity gate but do not stop on it")
    ap.add_argument("--out", default="dev_eval", help="folder under <DATA_ROOT>/stage2")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    dtype = PRECISION[args.precision]
    levels, qtypes = args.levels.split(","), args.qtypes.split(",")
    models = (
        args.models.split(",")
        if args.models
        else ["frozen", *sorted(p.parent.name for p in RUNS.glob("*/best.pt"))]
    )
    assert models[0] == "frozen"
    device = torch.device("cuda")
    OUT = DATA_ROOT / "stage2" / args.out

    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
    gvec = torch.from_numpy(np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")).to(device)
    assert gvec.shape == (len(gal), 512), gvec.shape
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    if args.limit:
        dev = dev[: args.limit]
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    print(f"models {models}; levels {levels}; query types {qtypes}; {len(dev)} queries; {args.precision}", flush=True)

    t0 = time.time()
    queries = {}
    for lvl in levels:
        for qt in qtypes:
            queries[(lvl, qt)] = load_queries(q_ids, lvl, qt, args.workers)
    print(f"queries loaded, {time.time() - t0:.0f} s", flush=True)

    ranks = {}

    def score(name, f):
        for (lvl, qt), (x, hidden) in queries.items():
            v = vectors(f, x, hidden, dtype)
            ranks[(name, lvl, qt)] = first_hit_ranks(v, gvec, q_hotel, g_hotel)

    def r10(name, lvl, qt):
        return round(100 * found(ranks[(name, lvl, qt)], 10).mean(), 1)

    # sanity gate: the frozen encoder reproduces s1-03
    t0 = time.time()
    f = make_encoder("frozen", device)
    score("frozen", f)
    print(f"frozen scored, {time.time() - t0:.0f} s", flush=True)
    if GATE_LEVEL in levels and all(q in qtypes for q in GATE):
        s1 = np.load(DATA_ROOT / "stage1" / "s1-03" / "dinov3_h50k" / "ranks.npz")
        ok = True
        for qt, want in GATE.items():
            got = r10("frozen", GATE_LEVEL, qt)
            same = float((ranks[("frozen", GATE_LEVEL, qt)] == s1[f"{GATE_LEVEL}|{qt}|normal"][: len(dev)]).mean())
            good = abs(got - want) <= GATE_TOL
            ok &= good
            print(f"GATE {GATE_LEVEL} {qt} R@10: got {got}, s1-03 {want}, "
                  f"identical ranks in {100 * same:.1f}% of queries -> {'OK' if good else 'FAIL'}", flush=True)
        if not ok and not args.limit and not args.no_gate:
            raise SystemExit("GATE FAILED: the frozen encoder does not reproduce s1-03; no trained model scored")
    del f

    for name in models[1:]:
        t0 = time.time()
        f = make_encoder(name, device)
        score(name, f)
        print(f"{name} scored, {time.time() - t0:.0f} s", flush=True)
        del f
        torch.cuda.empty_cache()

    # tables
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(dev), size=(N_BOOT, len(dev)))
    rows = []

    def add_score(name, lvl, qt):
        r = ranks[(name, lvl, qt)]
        for k in KS:
            rows.append({"comparison": "score", "level": lvl, "model": name, "query": qt,
                         "ref_model": "", "ref_query": "", "metric": f"R@{k}",
                         "value": round(100 * found(r, k).mean(), 1), "lo": "", "hi": ""})

    def add_diff(tag, lvl, a, b):
        """a, b = (model, query). Difference a - b in percentage points, paired bootstrap."""
        for k in (1, 10):
            d = found(ranks[(a[0], lvl, a[1])], k) - found(ranks[(b[0], lvl, b[1])], k)
            lo, hi = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
            rows.append({"comparison": tag, "level": lvl, "model": a[0], "query": a[1],
                         "ref_model": b[0], "ref_query": b[1], "metric": f"R@{k}",
                         "value": round(100 * d.mean(), 1), "lo": round(lo, 1), "hi": round(hi, 1)})

    for lvl in levels:
        for name in models:
            for qt in qtypes:
                add_score(name, lvl, qt)
                if "flux_fill" in qtypes:
                    add_diff("a", lvl, (name, qt), ("frozen", "flux_fill"))
                add_diff("b", lvl, (name, qt), ("frozen", qt))
            if "black" in qtypes and "white" in qtypes:
                add_diff("f", lvl, (name, "white"), (name, "black"))
        for tag, a, b in (("c", "fi-k12", "occl"), ("d", "fi-ft-k8", "occl"), ("e", "occl", "occl-clean")):
            if a in models and b in models and "black" in qtypes:
                add_diff(tag, lvl, (a, "black"), (b, "black"))

    if args.limit:
        print("smoke test: nothing saved")
        for r in rows:
            if r["comparison"] == "score" and r["metric"] in ("R@1", "R@10"):
                print(r["level"], r["model"], r["query"], r["metric"], r["value"])
        print("EVAL DONE (smoke)")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "ranks.npz", image_ids=np.array(q_ids),
             **{"|".join(k): r for k, r in ranks.items()})
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps({
        "models": models, "levels": levels, "query_types": qtypes, "n_queries": len(dev),
        "precision": args.precision, "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
        "gate": {"level": GATE_LEVEL, "R@10_s1-03": GATE,
                 "R@10_got": {q: r10("frozen", GATE_LEVEL, q) for q in GATE} if GATE_LEVEL in levels else None},
        "rows": rows}, indent=1))

    print("\nR@1 / R@10 by model, level, query type")
    for lvl in levels:
        print(f"\n{lvl}:  {'model':<10}" + "".join(f" {q:>16}" for q in qtypes))
        for name in models:
            cells = "".join(
                f" {100 * found(ranks[(name, lvl, q)], 1).mean():7.1f}/{100 * found(ranks[(name, lvl, q)], 10).mean():<7.1f}"
                for q in qtypes)
            print(f"  {name:<14}{cells}")
    print("EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
