"""Phase-1 scoring (notes/specs/stage3.md, Q3, Q13, Q21, Q29): the frozen encoder and the given
stage-3 runs, on held-out hotels with unseen shapes and on dev. Reports only; nothing is tuned here.

  python eval_phase1.py                         # frozen + every run in <DATA_ROOT>/stage3/runs with a best.pt
  python eval_phase1.py --runs occl-mixed-s0,occl-mixed-s1,occl-mixed-s2,occl-rect-s0
  python eval_phase1.py --runs smoke-mixed --limit 100 --out smoke

Two sets, every query painted in memory (never the official JPEG black / white images):
  (a) held-out 500 queries (stage 2's ValQueries photos and gallery), one fixed VOC-B hole each
      (15% to 45% of the frame, log-uniform, seeded by query position), fills mean / white / black,
      plus clean (nothing hidden). VOC-B is the bank no checkpoint was selected on (that was VOC-A).
  (b) dev, 1,000 queries, low / medium / high: the true_paste photo with exactly the official hole
      pixels set to mean / white / black (full resolution, then the eval transform), plus clean
      (the true_paste photo as it is) and frozen + FLUX (the existing flux_fill queries).
Queries, preprocessing, gallery, metric (rank of the first same-hotel gallery photo, top 100:
R@1 / R@10 / R@100) and the paired bootstrap (10,000 resamples, seed 0) are those of stage 2's
eval_dev.py / eval_heldout.py. Models run under fp16 autocast (as eval_dev.py does).

Gate, before any run is scored: frozen + in-memory white at dev `high` must give R@10 34.0
(the colour pre-check) within 0.15, else the script stops. With --limit it is only reported.
A run's logged selection score (VOC-A, mean fill) must also be reproduced, else the script stops.

Reported per run, against the frozen encoder on the same query (paired bootstrap), against frozen +
FLUX on dev, fill harm / fill help (R@10, against the same encoder's black query), the mean and
spread over seeds (runs named <group>-s<seed>), and encoder timing on the GPU used.
Writes <DATA_ROOT>/stage3/phase1_eval/<--out>/{ranks.npz, results.csv, seeds.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time

import numpy as np
import torch
from phase1_common import (
    DEV,
    FILL_NAMES,
    GAL,
    GALLERY_RUN,
    IMG_T,
    LEVELS,
    N_BOOT,
    OUT,
    RUNS,
    SEED,
    HeldOutQueries,
    encode,
    first_hit,
    first_hit_ranks,
    found,
    load_encoder,
    load_queries,
    local_path,
    paint,
    recall,
    splits,
    tensors,
    voc_bank,
)
from PIL import Image
from torch.utils.data import DataLoader, Dataset

DTYPE = torch.float16
KS = (1, 10, 100)
GATE_LEVEL, GATE_R10, GATE_TOL = "high", 34.0, 0.15
EVAL_DIR = OUT / "phase1_eval"
Q_HELD = ("clean", *FILL_NAMES)
Q_DEV = ("clean", *FILL_NAMES, "flux")


class DevQueries(Dataset):
    """true_paste photo + its official hole -> (1 + len(FILL_NAMES), 3, 224, 224): clean, then the
    hole pixels set to each fill at full resolution, all through the eval transform."""

    def __init__(self, paths, holes):
        self.paths, self.holes = paths, holes

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = np.array(Image.open(self.paths[i]).convert("RGB"))
        hole = np.asarray(Image.open(self.holes[i]).convert("L")) > 127
        assert hole.shape == a.shape[:2], (hole.shape, a.shape)
        imgs = [a] + [paint(a, hole, f) for f in FILL_NAMES]
        return torch.stack([IMG_T(Image.fromarray(b)) for b in imgs])


def dev_level(q_ids, lvl, workers):
    """{query type: (N, 3, 224, 224) fp16} for one level."""
    with open(DEV / "queries" / "true_paste" / lvl / "manifest.csv") as f:
        m = {r["image_id"]: r for r in csv.DictReader(f)}
    ds = DevQueries([m[i]["path"] for i in q_ids], [m[i]["hole"] for i in q_ids])
    x = torch.cat(
        [b.half() for b in DataLoader(ds, batch_size=50, num_workers=workers)]
    )
    out = {q: x[:, k].contiguous() for k, q in enumerate(("clean", *FILL_NAMES))}
    out["flux"] = load_queries(q_ids, lvl, "flux_fill", workers)[0].half()
    return out


def ci(d, boot):
    """Mean difference in percentage points and its 95% paired-bootstrap interval."""
    lo, hi = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
    return round(100 * d.mean(), 1), round(lo, 1), round(hi, 1)


@torch.no_grad()
def timing(vec, x):
    """Milliseconds per query to encode on this GPU (fp16 autocast, input already on the GPU,
    no image loading), at batch 1 and batch 100."""
    out = {}
    for bs, reps in ((1, 100), (100, 10)):
        xb = x[:bs].cuda().float()
        for _ in range(5):
            with torch.autocast("cuda", DTYPE):
                vec(xb)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            with torch.autocast("cuda", DTYPE):
                vec(xb)
        torch.cuda.synchronize()
        out[f"batch{bs}"] = round(1000 * (time.perf_counter() - t0) / (reps * bs), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--runs",
        default="",
        help="comma list; default: every run under stage3/runs with a best.pt",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="first N queries only (smoke test); gate not enforced",
    )
    ap.add_argument(
        "--out", default="phase1", help="folder under <DATA_ROOT>/stage3/phase1_eval"
    )
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    runs = (
        args.runs.split(",")
        if args.runs
        else sorted(
            p.parent.name
            for p in RUNS.glob("*/best.pt")
            if not p.parent.name.startswith("smoke")
        )
    )
    models = ["frozen", *runs]
    gpu = torch.cuda.get_device_name()
    print(f"models {models}; GPU {gpu}; fp16", flush=True)

    # ---- inputs
    t0 = time.time()
    _, _, val = splits()
    paths = val[val["query"]].path.to_numpy()
    held_gal = torch.from_numpy(np.load(GAL)).float()
    held = {}
    for f in FILL_NAMES:
        c, o = tensors(HeldOutQueries(paths, voc_bank("b"), f), args.workers)
        held["clean"] = c
        held[f] = o
    sel_x = tensors(HeldOutQueries(paths, voc_bank("a"), "mean"), args.workers)[
        1
    ]  # selection set, for the check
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
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    devx = {lvl: dev_level(q_ids, lvl, args.workers) for lvl in LEVELS}
    print(
        f"queries built, {time.time() - t0:.0f} s: held-out {len(paths)}, dev {len(dev)} x {len(LEVELS)} levels",
        flush=True,
    )

    n_held = args.limit or len(paths)
    ranks = {}  # (model, set, level, query) -> rank of the first same-hotel photo (0 = not in the top 100)

    def score(name, vec):
        for q, x in held.items():
            ranks[(name, "held", "", q)] = first_hit(
                encode(vec, x, DTYPE), val, held_gal
            )[:n_held]
        for lvl, d in devx.items():
            for q, x in d.items():
                if q == "flux" and name != "frozen":
                    continue  # the FLUX fills are only the frozen encoder's bar to beat
                ranks[(name, "dev", lvl, q)] = first_hit_ranks(
                    encode(vec, x, DTYPE), gvec, q_hotel, g_hotel
                )

    def r(key, k):
        return round(100 * found(ranks[key], k).mean(), 1)

    # ---- frozen, then the gate
    vec, _ = load_encoder("frozen")
    score("frozen", vec)
    tim = timing(vec, devx[GATE_LEVEL]["clean"])
    print(
        f"TIMING frozen encoder on {gpu}, fp16, ms per query: batch 1 {tim['batch1']}, batch 100 {tim['batch100']}",
        flush=True,
    )
    got = r(("frozen", "dev", GATE_LEVEL, "white"), 10)
    ok = abs(got - GATE_R10) <= GATE_TOL
    ref = OUT / "precheck_colour" / "ranks.npz"
    same = ""
    if ref.exists():
        pre = np.load(ref)[f"frozen|{GATE_LEVEL}|white"][: len(dev)]
        same = f", identical ranks to the colour pre-check in {100 * float((ranks[('frozen', 'dev', GATE_LEVEL, 'white')] == pre).mean()):.1f}% of queries"
    print(
        f"GATE frozen + in-memory white, dev {GATE_LEVEL} R@10: got {got}, expected {GATE_R10} "
        f"(+-{GATE_TOL}){same} -> {'OK' if ok else 'FAIL'}",
        flush=True,
    )
    if not ok and not args.limit and not args.no_gate:
        raise SystemExit("GATE FAILED: no run scored")
    del vec

    # ---- runs
    for name in runs:
        t0 = time.time()
        vec, ck = load_encoder(name)
        sel = recall(encode(vec, sel_x, torch.bfloat16), val, held_gal)
        good = all(abs(a - b) < 0.25 for a, b in zip(sel, ck["val"]))
        print(
            f"{name}: best.pt step {ck['step']}; VOC-A mean R@1/R@10 {sel}, logged {ck['val']} "
            f"{'OK' if good else 'MISMATCH'}",
            flush=True,
        )
        if not good:
            raise SystemExit(f"{name}: does not reproduce its logged selection score")
        score(name, vec)
        print(f"{name} scored, {time.time() - t0:.0f} s", flush=True)
        del vec
        torch.cuda.empty_cache()

    # ---- tables
    rng = np.random.default_rng(SEED)
    boot = {
        "held": rng.integers(0, n_held, size=(N_BOOT, n_held)),
        "dev": rng.integers(0, len(dev), size=(N_BOOT, len(dev))),
    }
    rows = []

    def add(tag, name, st, lvl, q, metric, value, lo="", hi=""):
        rows.append(
            {
                "comparison": tag,
                "model": name,
                "set": st,
                "level": lvl,
                "query": q,
                "metric": metric,
                "value": value,
                "lo": lo,
                "hi": hi,
            }
        )

    for (name, st, lvl, q), rk in ranks.items():
        for k in KS:
            add(
                "score", name, st, lvl, q, f"R@{k}", round(100 * found(rk, k).mean(), 1)
            )
        if name != "frozen":
            for k in (1, 10):
                d = found(rk, k) - found(ranks[("frozen", st, lvl, q)], k)
                add(
                    "vs_frozen_same_query", name, st, lvl, q, f"R@{k}", *ci(d, boot[st])
                )
        if st == "dev" and q != "flux":
            for k in (1, 10):
                d = found(rk, k) - found(ranks[("frozen", st, lvl, "flux")], k)
                add("vs_frozen_flux", name, st, lvl, q, f"R@{k}", *ci(d, boot[st]))
        if q in ("mean", "white") or (q == "flux" and name == "frozen"):
            b10 = found(ranks[(name, st, lvl, "black")], 10)
            f10 = found(rk, 10)
            add(
                "fill_harm_vs_black",
                name,
                st,
                lvl,
                q,
                "R@10",
                int(((b10 == 1) & (f10 == 0)).sum()),
            )
            add(
                "fill_help_vs_black",
                name,
                st,
                lvl,
                q,
                "R@10",
                int(((b10 == 0) & (f10 == 1)).sum()),
            )

    # mean and spread over seeds
    def grp(name):
        m = re.fullmatch(r"(.+)-s\d+", name)
        return m.group(1) if m else None

    agg = []
    keys = {}
    for row in rows:
        g = grp(row["model"])
        if g:
            keys.setdefault(
                (
                    g,
                    row["comparison"],
                    row["set"],
                    row["level"],
                    row["query"],
                    row["metric"],
                ),
                [],
            ).append(row["value"])
    for (g, tag, st, lvl, q, metric), vals in keys.items():
        v = np.array(vals, float)
        agg.append(
            {
                "group": g,
                "comparison": tag,
                "set": st,
                "level": lvl,
                "query": q,
                "metric": metric,
                "n_seeds": len(v),
                "mean": round(float(v.mean()), 2),
                "std": round(float(v.std(ddof=1)), 2) if len(v) > 1 else "",
                "min": round(float(v.min()), 2),
                "max": round(float(v.max()), 2),
            }
        )

    def get(tag, name, st, lvl, q, metric):
        return next(
            x
            for x in rows
            if (
                x["comparison"],
                x["model"],
                x["set"],
                x["level"],
                x["query"],
                x["metric"],
            )
            == (tag, name, st, lvl, q, metric)
        )

    def cells(name, st, lvl, qs):
        return "".join(
            f" {q}: {get('score', name, st, lvl, q, 'R@1')['value']:5.1f}/"
            f"{get('score', name, st, lvl, q, 'R@10')['value']:5.1f}/"
            f"{get('score', name, st, lvl, q, 'R@100')['value']:5.1f} "
            for q in qs
        )

    print("\nR@1 / R@10 / R@100")
    for st, lvl, qs in [("held", "", Q_HELD)] + [("dev", lv, Q_DEV) for lv in LEVELS]:
        print(
            f"-- {'held-out 500, VOC-B holes' if st == 'held' else f'dev {len(dev)}, {lvl}'}"
        )
        for name in models:
            qq = [q for q in qs if (name, st, lvl, q) in ranks]
            print(f"  {name:<16}{cells(name, st, lvl, qq)}")
    print(
        "\nR@10 difference, percentage points [95% paired bootstrap], against the frozen encoder on the "
        "same query / on dev against frozen + FLUX"
    )
    for st, lvl in [("held", "")] + [("dev", lv) for lv in LEVELS]:
        print(f"-- {st} {lvl}")
        for name in runs:
            parts = []
            for q in FILL_NAMES:
                g = get("vs_frozen_same_query", name, st, lvl, q, "R@10")
                parts.append(f"{q} {g['value']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}]")
            if st == "dev":
                for q in FILL_NAMES:
                    g = get("vs_frozen_flux", name, st, lvl, q, "R@10")
                    parts.append(
                        f"{q} vs FLUX {g['value']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}]"
                    )
            print(f"  {name:<16}" + "   ".join(parts))
    print(
        "\nFill harm / fill help against the same encoder's black query (R@10, queries)"
    )
    for st, lvl in [("held", "")] + [("dev", lv) for lv in LEVELS]:
        for name in models:
            qs = [q for q in ("mean", "white", "flux") if (name, st, lvl, q) in ranks]
            print(
                f"  {st:<5}{lvl:<7}{name:<16}"
                + "   ".join(
                    f"{q}: harm {get('fill_harm_vs_black', name, st, lvl, q, 'R@10')['value']}"
                    f" / help {get('fill_help_vs_black', name, st, lvl, q, 'R@10')['value']}"
                    for q in qs
                )
            )
    if agg:
        print("\nMean +- std (min..max) over seeds, R@10")
        for g in sorted({a["group"] for a in agg}):
            for st, lvl in [("held", "")] + [("dev", lv) for lv in LEVELS]:
                parts = []
                for q in Q_HELD:
                    a = next(
                        x
                        for x in agg
                        if (
                            x["group"],
                            x["comparison"],
                            x["set"],
                            x["level"],
                            x["query"],
                            x["metric"],
                        )
                        == (g, "score", st, lvl, q, "R@10")
                    )
                    parts.append(
                        f"{q} {a['mean']:.1f}+-{a['std'] if a['std'] != '' else 0:.1f} ({a['min']:.1f}..{a['max']:.1f})"
                    )
                print(f"  {g:<12}{st:<5}{lvl:<7}n={a['n_seeds']}  " + "   ".join(parts))

    if args.limit:
        print(
            f"smoke test: first {args.limit} queries, results saved under --out {args.out}"
        )
    out = EVAL_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "ranks.npz", **{"|".join(k): v for k, v in ranks.items()})
    for fname, data in (("results.csv", rows), ("seeds.csv", agg)):
        if data:
            with open(out / fname, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(data)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": models,
                "gpu": gpu,
                "precision": "fp16",
                "n_held": n_held,
                "n_dev": len(dev),
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "timing_ms_per_query": tim,
                "gate": {
                    "level": GATE_LEVEL,
                    "R@10_expected": GATE_R10,
                    "R@10_got": got,
                    "ok": bool(ok),
                },
            },
            indent=1,
        )
    )
    print("EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
