"""Several holes, the scoring (notes/specs/stage3.md, Q53, Q55): does the hole query do worse, or better, when the
same hidden area is split into 2 or 3 separate holes? Training-free, dev only, reporting only: the sets, the row
and the reading below were fixed before any number was seen.

  python experiments/stage3/make_several_holes.py      # first: the masks (CPU)
  python experiments/stage3/eval_several_holes.py      # then: gate and scoring, on an A100
  python experiments/stage3/eval_several_holes.py --limit 20 --holes several_holes_smoke   # smoke test

One query type, the hole query (hidden region in the photo's mean colour), on the frozen encoder and the nine
occlusion-trained ones. Photos, painting, eval transform, gallery, fp16 autocast, metric and paired bootstrap
(10,000 resamples, seed 0) are those of score_dev2.py `h` (eval_phase1's dev `mean`); only the masks change.

Gate: the original dev hole queries, `medium` and `high`, all ten encoders, must give the ranks saved by
`score_dev2.py --split dev` in 100% of queries, on the GPU type that made them. Otherwise nothing is saved or
printed. (With --limit it is only reported.)

Reading: per level and k > 1, the R@10 hit with k holes minus the hit with 1 hole (the re-made k1 set), per query.
Splitting the hole "changes the result" only if all three occl-mixed seeds move in the same direction with
intervals that exclude zero. The other encoders, the seed-averaged difference (mean of the three hits on each
side, one interval) and the version without the queries whose original hole has several regions are secondary.
Reference, no rule: k1 minus the original hole query, which shows what moving the silhouette does.
The same area in more holes touches more patches: both shares are printed beside every number, not separated.

Writes <DATA_ROOT>/stage3/probes/<--holes>/{ranks.npz, results.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch
from eval_phase1 import DTYPE, KS, DevQueries
from phase1_common import (
    DEV,
    FILL_NAMES,
    N_BOOT,
    OUT,
    SEED,
    encode,
    first_hit_ranks,
    found,
    load_encoder,
)
from probe_inpainters import compare, cstr
from probe_levels import dstr, interval
from score_dev2 import ALL_MODELS, GROUPS, gallery, provenance, save_ranks, write_json
from torch.utils.data import DataLoader

from make_several_holes import SETS

REF = OUT / "probes" / "score_dev2" / "dev"
MEAN = 1 + FILL_NAMES.index("mean")  # DevQueries returns clean, then the fills


def hole_queries(photos, holes, workers):
    """(N, 3, 224, 224) fp16, as eval_phase1's dev_level `mean`."""
    ds = DevQueries(photos, holes)
    return torch.cat(
        [b[:, MEAN].half() for b in DataLoader(ds, batch_size=50, num_workers=workers)]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--holes", default="several_holes", help="folder of make_several_holes.py"
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    out = OUT / "probes" / args.holes
    gpu = torch.cuda.get_device_name()
    ref_gpu = json.loads((REF / "summary.json").read_text())["gpu"]
    print(f"dev on {gpu}; gate reference made on {ref_gpu}; fp16", flush=True)
    if gpu != ref_gpu and not args.limit:
        raise SystemExit(f"REFUSED: the gate needs an {ref_gpu}")

    # ---- inputs
    t0 = time.time()
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))[: args.limit or None]
    ids = [r["image_id"] for r in dev]
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    _, g_hotel, gvec = gallery()
    gvec = torch.from_numpy(gvec).cuda()
    with open(out / "holes.csv") as f:
        made = {(r["level"], r["set"], r["image_id"]): r for r in csv.DictReader(f)}
    x, keep, multi, touch = {}, {}, {}, {}
    for lvl, names in SETS.items():
        with open(DEV / "queries" / "true_paste" / lvl / "manifest.csv") as f:
            m = {r["image_id"]: r for r in csv.DictReader(f)}
        info = [made[lvl, "orig", i] for i in ids]
        keep[lvl] = np.array([r["kept"] == "1" for r in info])
        multi[lvl] = np.array([r["multi"] == "1" for r in info])[keep[lvl]]
        kept = [i for i, k in zip(ids, keep[lvl]) if k]
        x[lvl, "orig"] = hole_queries(
            [m[i]["path"] for i in ids], [m[i]["hole"] for i in ids], args.workers
        )
        for name in names:
            x[lvl, name] = hole_queries(
                [m[i]["path"] for i in kept],
                [out / "holes" / f"{lvl}_{name}" / f"{i}.png" for i in kept],
                args.workers,
            )
        for name in ("orig", *names):
            touch[lvl, name] = [
                np.array([float(made[lvl, name, i][c]) for i in kept])
                for c in ("area", "patches")
            ]
    print(
        "queries built: "
        + ", ".join(f"{lvl} {s} {len(t)}" for (lvl, s), t in x.items())
        + f"; {time.time() - t0:.0f} s",
        flush=True,
    )

    # ---- ranks: no metric is printed before the gate
    rank = {}
    for name in ALL_MODELS:
        vec, _ = load_encoder(name)
        for (lvl, s), t in x.items():
            h = q_hotel if s == "orig" else q_hotel[keep[lvl]]
            rank[name, lvl, s] = first_hit_ranks(
                encode(vec, t, DTYPE), gvec, h, g_hotel
            )
        del vec
        torch.cuda.empty_cache()
        print(f"{name} encoded and searched, {time.time() - t0:.0f} s", flush=True)

    # ---- gate
    saved = np.load(REF / "ranks.npz")
    checks = []
    for name in ALL_MODELS:
        for lvl in SETS:
            new, old = rank[name, lvl, "orig"], saved[f"{name}|{lvl}|h"][: len(ids)]
            checks.append(bool((new == old).all()))
            print(
                f"GATE {name:<14} {lvl:<6} h vs score_dev2/dev: {cstr(compare(new, old))} -> "
                f"{'OK' if checks[-1] else 'FAIL'}",
                flush=True,
            )
    print(
        f"GATE {sum(checks)} of {len(checks)} comparisons identical in 100% of {len(ids)} queries",
        flush=True,
    )
    if not all(checks) and not args.limit:
        raise SystemExit("GATE FAILED: nothing scored")

    # ---- numbers, on the kept queries
    save_ranks(
        out, {**rank, **{("ids", lvl): np.array(ids)[keep[lvl]] for lvl in SETS}}
    )
    table, summary = [], {"sets": {}, "recall": {}, "diff": {}, "verdict": {}}

    def r_of(m, lvl, s):
        return rank[m, lvl, s][keep[lvl]] if s == "orig" else rank[m, lvl, s]

    def shares(lvl, s, sub):
        a, p = (100 * float(v[sub].mean()) for v in touch[lvl, s])
        return a, p

    for lvl, names in SETS.items():
        n = int(keep[lvl].sum())
        everyone = np.ones(n, bool)
        print(
            f"\n=== {lvl}: {n} queries in every set. R@1 / R@10 / R@100 (percent), mean over seeds"
        )
        for s in ("orig", *names):
            a, p = shares(lvl, s, everyone)
            summary["sets"][f"{lvl}|{s}"] = {"n": n, "area_pct": a, "patches_pct": p}
            print(f"-- {s}: hidden area {a:.1f}%, patches touched {p:.1f}%")
            for grp, models in GROUPS.items():
                v = np.array(
                    [
                        [100 * float(found(r_of(m, lvl, s), K).mean()) for K in KS]
                        for m in models
                    ]
                )
                for m, row in zip(models, v):
                    table += [
                        ["recall", m, lvl, s, "", "all", f"R@{K}", z, "", ""]
                        for K, z in zip(KS, row)
                    ]
                line = f"  {grp:<12}" + " / ".join(f"{z:5.1f}" for z in v.mean(0))
                if len(models) > 1:
                    line += f"   R@10 per seed {', '.join(f'{z:.1f}' for z in v[:, 1])}"
                print(line)
                summary["recall"][f"{lvl}|{s}|{grp}"] = v.tolist()

    print(
        f"\n=== PAIRED DIFFERENCES in R@10, points [95% paired bootstrap, {N_BOOT} resamples, seed {SEED}]; "
        "* = the interval excludes 0; x/3 = seeds whose interval excludes 0"
    )
    pairs = [(lvl, s, "k1") for lvl, names in SETS.items() for s in names[1:]]
    pairs += [(lvl, "k1", "orig") for lvl in SETS]
    for lvl, a, b in pairs:
        for which, sub in (
            ("all", np.ones(len(multi[lvl]), bool)),
            ("one region", ~multi[lvl]),
        ):
            n = int(sub.sum())
            boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
            (aa, pa), (ab, pb) = shares(lvl, a, sub), shares(lvl, b, sub)
            print(
                f"-- {lvl}, {a} - {b}{' (REFERENCE, no rule)' if b == 'orig' else ''}, {n} queries"
                f"{'' if which == 'all' else ' (without the originals with several regions)'}: hidden area "
                f"{ab:.1f}% -> {aa:.1f}%, patches touched {pb:.1f}% -> {pa:.1f}%"
            )
            for grp, models in GROUPS.items():
                for K in KS:
                    d = [
                        (found(r_of(m, lvl, a), K) - found(r_of(m, lvl, b), K))[sub]
                        for m in models
                    ]
                    t = [interval(v, boot) for v in d]
                    avg = interval(np.mean(d, 0), boot)
                    for m, (v, lo, hi, ex) in zip((*models, f"{grp} mean"), (*t, avg)):
                        table.append(
                            ["diff", m, lvl, a, b, which, f"R@{K}", v, lo, hi, int(ex)]
                        )
                    up, down = (sum(v[3] and s * v[0] > 0 for v in t) for s in (1, -1))
                    summary["diff"][f"{lvl}|{a}-{b}|{which}|{grp}|R@{K}"] = {
                        "seeds": t,
                        "mean_over_seeds": avg,
                        "above_0": up,
                        "below_0": down,
                    }
                    if K != 10:
                        continue
                    line = f"  {grp:<12}" + "  ".join(dstr(v) for v in t)
                    if len(t) > 1:
                        line += f"   {up + down}/3   seed-averaged {dstr(avg)}"
                    if grp == "occl-mixed" and b == "k1":
                        yes = 3 in (up, down)
                        verdict = (
                            "changes the result"
                            if yes
                            else "does not change the result"
                        )
                        summary["verdict"][f"{lvl}|{a}-{b}|{which}"] = verdict
                        line += "   << COUNTS" if which == "all" else ""
                    print(line)

    print(
        "\n=== VERDICT (rule fixed in advance: occl-mixed, 3 of 3 seeds, same direction, all queries)"
    )
    for lvl, a, b in pairs:
        if b == "k1":
            print(
                f"  {lvl}, {a[1:]} holes against 1: {summary['verdict'][f'{lvl}|{a}-{b}|all']}"
            )

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "kind model level set minus queries metric value lo hi excludes_0".split()
        )
        w.writerows(r + [""] * (11 - len(r)) for r in table)
    write_json(
        out / "summary.json",
        {
            **provenance(gpu),
            "split": "dev",
            "limit": args.limit,
            "precision": "fp16",
            "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
            "gate": {
                "comparisons": len(checks),
                "identical": sum(checks),
                "reference_gpu": ref_gpu,
            },
            "masks": json.loads((out / "masks.json").read_text()),
            **summary,
        },
    )
    print(
        "EVAL DONE"
        + (f" (smoke test, first {args.limit} queries)" if args.limit else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()
