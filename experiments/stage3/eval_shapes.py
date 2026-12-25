"""Q34: phase-1 encoders on holes that are not person-shaped (notes/specs/stage3.md, Q34). Training-free,
reporting only; nothing is tuned or selected here.

  python experiments/stage3/eval_shapes.py                 # frozen + every phase-1 run
  python experiments/stage3/eval_shapes.py --limit 20 --out smoke

Same 500 held-out photos, gallery, preprocessing, metric (rank of the first same-hotel gallery photo,
top 100: R@1 / R@10 / R@100), fp16 autocast and paired bootstrap (10,000 resamples, seed 0) as
eval_phase1.py part (a); the helpers are imported from it and from phase1_common. Hole banks
(shapes_q34.py), each hole 15% to 45% of the frame, seeded by query position:
  objects   non-person VOC object outlines from the VOC-B images
  freeform  DeepFill v2 free-form brush strokes (arXiv:1806.03589, Algorithm 1)
fills mean / white / black, plus clean (nothing hidden, the same for both banks).

Gate, before any run is scored: the frozen encoder with VOC-B person holes and mean fill must give
R@1 / R@10 / R@100 of eval_phase1's held-out frozen mean result (35.4 / 49.0 / 64.0), else the script
stops. (With --limit it is only reported.) For information, every model's person-hole mean ranks are
also compared with eval_phase1's saved ranks.

Reported per model: R@1 / R@10 / R@100; R@10 (and R@1) difference against the frozen encoder on the same
query with a 95% paired bootstrap; mean and std over seeds per mix; paired-bootstrap differences
mixed - people and mixed - rect for each seed index (s0 against s0, ...).
Writes <DATA_ROOT>/stage3/phase1_eval/shapes/{ranks.npz, results.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time

import numpy as np
import torch
from eval_phase1 import DTYPE, EVAL_DIR, KS, ci
from phase1_common import (
    FILL_NAMES,
    GAL,
    N_BOOT,
    RUNS,
    SEED,
    HeldOutQueries,
    encode,
    first_hit,
    found,
    load_encoder,
    splits,
    tensors,
    voc_bank,
)
from shapes_q34 import FreeFormQueries, objects_queries

BANKS = ("objects", "freeform")
GATE = (
    35.4,
    49.0,
    64.0,
)  # eval_phase1, frozen, held-out VOC-B, mean fill: R@1 / R@10 / R@100
MIXES = ("mixed", "people", "rect")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--runs", default="", help="comma list; default: the 9 phase-1 runs"
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument(
        "--out", default="shapes", help="folder under <DATA_ROOT>/stage3/phase1_eval"
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    runs = (
        args.runs.split(",")
        if args.runs
        else [f"occl-{m}-s{s}" for m in MIXES for s in range(3)]
    )
    for r in runs:
        assert (RUNS / r / "best.pt").exists(), f"no checkpoint for {r}"
    models = ["frozen", *runs]
    gpu = torch.cuda.get_device_name()
    print(f"models {models}; GPU {gpu}; fp16", flush=True)

    # ---- queries
    t0 = time.time()
    _, _, val = splits()
    paths = val[val["query"]].path.to_numpy()
    held_gal = torch.from_numpy(np.load(GAL)).float()
    n_held = args.limit or len(paths)
    x = {}  # (bank, query) -> (500, 3, 224, 224)
    for f in FILL_NAMES:
        c, o = tensors(objects_queries(paths, f), args.workers)
        x["clean"] = c
        x[("objects", f)] = o
        x[("freeform", f)] = tensors(FreeFormQueries(paths, f), args.workers)[1]
    x[("persons", "mean")] = tensors(
        HeldOutQueries(paths, voc_bank("b"), "mean"), args.workers
    )[1]
    print(f"queries built, {time.time() - t0:.0f} s: held-out {len(paths)}", flush=True)
    for b in (*BANKS, "persons"):
        a = np.array(
            [
                (x[(b, "mean")][i] != x["clean"][i]).any(0).float().mean().item()
                for i in range(len(paths))
            ]
        )
        print(
            f"hole area (pixels changed) {b:<9} p10/median/p90 "
            f"{100 * np.percentile(a, 10):.1f} / {100 * np.median(a):.1f} / {100 * np.percentile(a, 90):.1f} %",
            flush=True,
        )

    prev = np.load(EVAL_DIR / "phase1" / "ranks.npz")
    ranks = {}  # (model, bank, query) -> rank of the first same-hotel photo (0 = not in the top 100)

    def score(name, vec):
        for key, xx in x.items():
            bank, q = ("clean", "clean") if key == "clean" else key
            ranks[(name, bank, q)] = first_hit(encode(vec, xx, DTYPE), val, held_gal)[
                :n_held
            ]

    def r(key, k):
        return round(100 * found(ranks[key], k).mean(), 1)

    # ---- frozen, then the gate
    vec, _ = load_encoder("frozen")
    score("frozen", vec)
    got = tuple(float(r(("frozen", "persons", "mean"), k)) for k in KS)
    same = 100 * float(
        (
            ranks[("frozen", "persons", "mean")] == prev["frozen|held||mean"][:n_held]
        ).mean()
    )
    ok = got == GATE
    print(
        f"GATE frozen + VOC-B person holes + mean fill, R@1/R@10/R@100: got {got}, expected {GATE}, "
        f"identical ranks to eval_phase1 in {same:.1f}% of queries -> {'OK' if ok else 'FAIL'}",
        flush=True,
    )
    if not ok and not args.limit:
        raise SystemExit("GATE FAILED: no run scored")
    del vec

    # ---- runs
    for name in runs:
        t0 = time.time()
        vec, _ = load_encoder(name)
        score(name, vec)
        same = 100 * float(
            (
                ranks[(name, "persons", "mean")] == prev[f"{name}|held||mean"][:n_held]
            ).mean()
        )
        print(
            f"{name} scored, {time.time() - t0:.0f} s; person-hole mean ranks identical to eval_phase1 in {same:.1f}%",
            flush=True,
        )
        del vec
        torch.cuda.empty_cache()

    # ---- tables
    boot = np.random.default_rng(SEED).integers(0, n_held, size=(N_BOOT, n_held))
    rows = []

    def add(tag, name, bank, q, metric, value, lo="", hi=""):
        rows.append(
            {
                "comparison": tag,
                "model": name,
                "bank": bank,
                "query": q,
                "metric": metric,
                "value": value,
                "lo": lo,
                "hi": hi,
            }
        )

    cols = [(b, q) for b in BANKS for q in FILL_NAMES] + [("clean", "clean")]
    for name in models:
        for bank, q in cols:
            rk = ranks[(name, bank, q)]
            for k in KS:
                add("score", name, bank, q, f"R@{k}", r((name, bank, q), k))
            if name != "frozen":
                for k in (1, 10):
                    d = found(rk, k) - found(ranks[("frozen", bank, q)], k)
                    add("vs_frozen_same_query", name, bank, q, f"R@{k}", *ci(d, boot))

    def get(tag, name, bank, q, metric):
        return next(
            x_
            for x_ in rows
            if (x_["comparison"], x_["model"], x_["bank"], x_["query"], x_["metric"])
            == (tag, name, bank, q, metric)
        )

    seeds = sorted(
        {int(m.group(1)) for n in runs if (m := re.fullmatch(r".+-s(\d+)", n))}
    )
    for bank, q in cols:
        for s in seeds:
            mx = f"occl-mixed-s{s}"
            for other in ("people", "rect"):
                ot = f"occl-{other}-s{s}"
                if mx in runs and ot in runs:
                    for k in (1, 10):
                        d = found(ranks[(mx, bank, q)], k) - found(
                            ranks[(ot, bank, q)], k
                        )
                        add(
                            f"mixed_minus_{other}",
                            f"s{s}",
                            bank,
                            q,
                            f"R@{k}",
                            *ci(d, boot),
                        )

    agg = []
    for mix in MIXES:
        names = [n for n in runs if n.startswith(f"occl-{mix}-s")]
        if not names:
            continue
        for bank, q in cols:
            for tag, metrics in (
                ("score", ("R@1", "R@10", "R@100")),
                ("vs_frozen_same_query", ("R@10",)),
            ):
                for metric in metrics:
                    v = np.array(
                        [get(tag, n, bank, q, metric)["value"] for n in names], float
                    )
                    agg.append(
                        {
                            "comparison": "seed_mean_" + tag,
                            "model": mix,
                            "bank": bank,
                            "query": q,
                            "metric": metric,
                            "value": round(float(v.mean()), 2),
                            "lo": round(float(v.std(ddof=1)), 2) if len(v) > 1 else "",
                            "hi": len(v),
                        }
                    )  # lo = std over seeds, hi = number of seeds
    rows += agg

    def cells(name, bank):
        out = ""
        for q in (*FILL_NAMES, "clean"):
            b = "clean" if q == "clean" else bank
            v = [get("score", name, b, q, f"R@{k}")["value"] for k in KS]
            out += f" {q}: {v[0]:5.1f}/{v[1]:5.1f}/{v[2]:5.1f} "
        return out

    print("\nR@1 / R@10 / R@100 (held-out 500)")
    for bank in BANKS:
        print(f"-- bank {bank}")
        for name in models:
            print(f"  {name:<16}{cells(name, bank)}")
    print(
        "\nR@10 difference, percentage points [95% paired bootstrap], against the frozen encoder on the same query"
    )
    for bank in BANKS:
        print(f"-- bank {bank}")
        for name in runs:
            parts = []
            for q in (*FILL_NAMES,):
                g = get("vs_frozen_same_query", name, bank, q, "R@10")
                parts.append(f"{q} {g['value']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}]")
            print(f"  {name:<16}" + "   ".join(parts))
    print("-- clean query")
    for name in runs:
        g = get("vs_frozen_same_query", name, "clean", "clean", "R@10")
        print(f"  {name:<16}clean {g['value']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}]")

    print("\nMean +- std over seeds (n=3), R@1 / R@10 / R@100, and R@10 minus frozen")
    for bank in BANKS:
        print(f"-- bank {bank}")
        for mix in MIXES:
            parts = []
            for q in FILL_NAMES:
                z = [
                    next(
                        a
                        for a in agg
                        if (
                            a["model"],
                            a["bank"],
                            a["query"],
                            a["metric"],
                            a["comparison"],
                        )
                        == (mix, bank, q, m, tg)
                    )
                    for m, tg in (
                        ("R@1", "seed_mean_score"),
                        ("R@10", "seed_mean_score"),
                        ("R@100", "seed_mean_score"),
                        ("R@10", "seed_mean_vs_frozen_same_query"),
                    )
                ]
                sd = lambda a: a["lo"] if a["lo"] != "" else 0
                parts.append(
                    f"{q}: {z[0]['value']:.1f}+-{sd(z[0]):.1f} / {z[1]['value']:.1f}+-{sd(z[1]):.1f} / "
                    f"{z[2]['value']:.1f}+-{sd(z[2]):.1f} (vs frozen {z[3]['value']:+.1f})"
                )
            print(f"  {mix:<8}" + "   ".join(parts))
    print(
        "\nPaired bootstrap, percentage points [95%], same seed index: mixed minus people / mixed minus rect"
    )
    for k in (10, 1):
        for bank in BANKS:
            print(f"-- R@{k}, bank {bank}")
            for s in seeds:
                parts = []
                for q in FILL_NAMES:
                    for other in ("people", "rect"):
                        g = get(f"mixed_minus_{other}", f"s{s}", bank, q, f"R@{k}")
                        parts.append(
                            f"{q} vs {other} {g['value']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}]"
                        )
                print(f"  s{s}  " + "   ".join(parts))
    if args.limit:
        print(
            f"smoke test: first {args.limit} queries, results saved under --out {args.out}"
        )

    out = EVAL_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "ranks.npz", **{"|".join(k): v for k, v in ranks.items()})
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": models,
                "gpu": gpu,
                "precision": "fp16",
                "n_held": n_held,
                "banks": {
                    "objects": "non-person VOC-B object outlines",
                    "freeform": "DeepFill v2 Algorithm 1",
                },
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "gate": {
                    "R@1/10/100_expected": GATE,
                    "R@1/10/100_got": got,
                    "ok": bool(ok),
                },
                "seed_mean": [a for a in agg],
            },
            indent=1,
        )
    )
    print("EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
