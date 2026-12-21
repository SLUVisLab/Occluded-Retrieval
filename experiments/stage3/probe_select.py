"""Probe: is there a label-free signal, available at search time, that tells when to trust a FLUX fill?
(Training-free, reporting only; the selection rules in part C are pre-fixed and nothing is tuned here.)

  python experiments/stage3/probe_select.py                # frozen + occl-mixed-s0/1/2, dev `high`
  python experiments/stage3/probe_select.py --limit 20 --out smoke

Same 1,000 dev `high` queries, gallery, preprocessing, fp16 autocast and metric (rank of the first
same-hotel gallery photo within the top 100, 0 = miss; R@K = share with rank in 1..K) as
eval_phase1.py; the helpers are imported from it and from phase1_common. Per model, L2-normalised
query vectors of
  h    hole query, mean-colour fill painted in memory (eval_phase1's dev `mean`)
  hb   the same with black fill (eval_phase1's dev `black`)
  f0..f4  the five FLUX-filled queries (`flux_fill`, `flux_fill_s1` .. `flux_fill_s4`); fbar = normalise(mean f0..f4)
  c    the clean query (reference only)
Gate (the script stops unless it passes; with --limit it is only reported): the ranks of h, hb, c
reproduce eval_phase1's saved ranks (`|dev|high|mean`, `|black`, `|clean`) in 100% of queries for every
model, and for `frozen` the ranks of f0 reproduce `frozen|dev|high|flux`.

Part A  outcomes (R@1 / R@10 / R@100; who helps / harms at R@10; oracles = upper bounds, they peek at labels).
Part B  AUROC (95% bootstrap, 2,000 resamples, seed 0) of label-free signals for four targets.
          s1 fill agreement (mean pairwise cosine of f0..f4)   s2 cos(h, fbar)   s3 hole area
          s4 top-1 cosine / margin of h's first search          s5 the same for fbar
          s6 Jaccard overlap of the top-10 gallery lists of h and fbar
          T1 exactly one of (h, fbar) is an R@10 hit: is it fbar?   T2 first-hit ranks differ
          (miss = 101): is fbar's better?   T3 fbar is an R@10 hit   T4 h is an R@10 hit
Part C  pre-fixed selection rules R1-R5 (see RULES below), paired bootstrap (10,000 resamples, seed 0)
        of the R@10 difference against h and against fbar.
Mean and std over the three occl-mixed seeds are printed for parts A and C, the per-seed AUROCs side by side
for part B.
Writes <DATA_ROOT>/stage3/probes/<--out>/{results.csv, signals.npz, ranks.npz, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch
from eval_phase1 import DTYPE, KS, ci, dev_level
from hotel_encoder_dev import MASK_T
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
from PIL import Image
from scipy.stats import rankdata

LEVEL = "high"
MODELS = ("frozen", "occl-mixed-s0", "occl-mixed-s1", "occl-mixed-s2")
SEEDED = MODELS[1:]
N_AUC_BOOT = 2000
EVAL_DIR = OUT / "phase1_eval" / "phase1"
FLUX_QT = ("flux_fill", "flux_fill_s1", "flux_fill_s2", "flux_fill_s3", "flux_fill_s4")
SIGNALS = (
    "s1_agree",
    "s2_cos_h_fbar",
    "s3_area",
    "s4_top1_h",
    "s4_margin_h",
    "s5_top1_fbar",
    "s5_margin_fbar",
    "s6_jaccard",
)
TARGETS = ("T1_only_one_hits", "T2_ranks_differ", "T3_fbar_hit", "T4_h_hit")
RULES = {
    "R1_median_s1": "fbar where s1 >= median(s1), else h",
    "R2_blend_pct_s1": "normalise(h + w * fbar), w = percentile rank of s1 in [0, 1]",
    "R3_top1_pick": "the larger top-1 gallery cosine of h / fbar",
    "R4_margin_pick": "the larger margin (top-1 minus mean of ranks 2-10) of h / fbar",
    "R5_blend_jaccard": "normalise(h + w * fbar), w = Jaccard overlap of the top-10 lists",
}


def norm(v):
    return torch.nn.functional.normalize(v.float(), dim=-1)


def hole_area(q_ids):
    """Fraction of the 224 x 224 frame the encoder sees that is hidden: the official hole, resized and
    centre-cropped like the photo (nearest)."""
    with open(DEV / "queries" / "true_paste" / LEVEL / "manifest.csv") as f:
        m = {r["image_id"]: r for r in csv.DictReader(f)}
    return np.array(
        [
            (np.asarray(MASK_T(Image.open(m[i]["hole"]).convert("L"))) > 127).mean()
            for i in q_ids
        ]
    )


def to_rank(top, q_hotel, g_hotel):
    """Rank of the first same-hotel gallery photo in the top 100 (0 = miss), as first_hit_ranks."""
    hits = g_hotel[top] == q_hotel[:, None]
    return np.where(hits.any(1), hits.argmax(1) + 1, 0)


def best_of(*rs):
    """Per-query best (smallest) first-hit rank over the given rank arrays; a miss counts as 101."""
    r = np.min([np.where(x == 0, 101, x) for x in rs], 0)
    return np.where(r == 101, 0, r)


def auroc_boot(x, y, idx):
    """AUROC of x for the binary y (ties count half) on the queries, and on each bootstrap resample
    `idx` (B, n) of them (95% interval; resamples with one class only are left out)."""

    def one(xs, ys):  # (..., n)
        rk = rankdata(xs, axis=-1)
        npos = ys.sum(-1)
        nneg = ys.shape[-1] - npos
        s = (rk * ys).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (s - npos * (npos + 1) / 2) / (npos * nneg)
        return np.where((npos > 0) & (nneg > 0), a, np.nan)

    a0 = float(one(x, y.astype(float)))
    ab = one(x[idx], y[idx].astype(float))
    ab = ab[~np.isnan(ab)]
    if len(ab) == 0:
        return a0, float("nan"), float("nan")
    lo, hi = np.percentile(ab, [2.5, 97.5])
    return a0, float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument(
        "--out", default="select", help="folder under <DATA_ROOT>/stage3/probes"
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
    x = {"h": d["mean"], "hb": d["black"], "c": d["clean"], "f0": d["flux"]}
    for k, qt in enumerate(FLUX_QT[1:], 1):
        x[f"f{k}"] = load_queries(q_ids, LEVEL, qt, args.workers)[0].half()
    del d
    area = hole_area(q_ids)
    print(
        f"queries built, {time.time() - t0:.0f} s: dev {LEVEL} {n} queries x {len(x)} query sets; "
        f"hole area p10/median/p90 {100 * np.percentile(area, 10):.1f} / {100 * np.median(area):.1f} / "
        f"{100 * np.percentile(area, 90):.1f} % of the 224 px frame",
        flush=True,
    )
    saved = np.load(EVAL_DIR / "ranks.npz")

    @torch.no_grad()
    def search(q):
        """Top-100 gallery indices and cosines of (n, 512) query vectors, as first_hit_ranks computes."""
        sims = q.to(gvec.device).half() @ gvec.T
        top = sims.topk(100, dim=1)
        return top.indices.cpu().numpy(), top.values.float().cpu().numpy()

    def margin(v):  # top-1 minus the mean of ranks 2-10
        return v[:, 0] - v[:, 1:10].mean(1)

    # ---- per model: encode, gate, searches
    rank = {}  # (model, name) -> ranks
    sig = {}  # (model, signal) -> (n,)
    gate_ok = True
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, n, size=(N_BOOT, n))
    for name in MODELS:
        t0 = time.time()
        vec, _ = load_encoder(name)
        v = {k: encode(vec, xx, DTYPE) for k, xx in x.items()}
        del vec
        torch.cuda.empty_cache()
        v["fbar"] = norm(torch.stack([v[f"f{k}"] for k in range(5)]).mean(0))
        v["blend"] = norm(v["h"] + v["fbar"])
        for k in ("h", "hb", "c", "f0", "f1", "f2", "f3", "f4", "fbar", "blend"):
            top, val = search(v[k])
            rank[(name, k)] = to_rank(top, q_hotel, g_hotel)
            if k in ("h", "fbar"):
                sig[(name, f"top_{k}")] = top
                sig[(name, f"val_{k}")] = val
        # gate
        for k, ref in (("h", "mean"), ("hb", "black"), ("c", "clean")) + (
            (("f0", "flux"),) if name == "frozen" else ()
        ):
            same = float(
                (rank[(name, k)] == saved[f"{name}|dev|{LEVEL}|{ref}"][:n]).mean()
            )
            ok = same == 1.0
            gate_ok &= ok
            print(
                f"GATE {name:<14} {k:<2} vs saved {name}|dev|{LEVEL}|{ref}: identical ranks in {100 * same:.1f}% "
                f"of queries -> {'OK' if ok else 'FAIL'}",
                flush=True,
            )
        if not gate_ok and not args.limit:
            raise SystemExit("GATE FAILED: nothing scored")
        # signals
        fs = torch.stack([v[f"f{k}"] for k in range(5)])  # (5, n, 512)
        iu = np.triu_indices(5, 1)
        pair = torch.einsum("snd,tnd->nst", fs, fs)[:, iu[0], iu[1]]
        sig[(name, "s1_agree")] = pair.mean(1).cpu().numpy()
        sig[(name, "s2_cos_h_fbar")] = (v["h"] * v["fbar"]).sum(1).cpu().numpy()
        sig[(name, "s3_area")] = area
        sig[(name, "s4_top1_h")] = sig[(name, "val_h")][:, 0]
        sig[(name, "s4_margin_h")] = margin(sig[(name, "val_h")])
        sig[(name, "s5_top1_fbar")] = sig[(name, "val_fbar")][:, 0]
        sig[(name, "s5_margin_fbar")] = margin(sig[(name, "val_fbar")])
        th, tf = sig[(name, "top_h")][:, :10], sig[(name, "top_fbar")][:, :10]
        inter = np.array([len(set(a) & set(b)) for a, b in zip(th, tf)])
        sig[(name, "s6_jaccard")] = inter / (20 - inter)
        # pre-fixed rules
        s1 = sig[(name, "s1_agree")]
        pick = {
            "R1_median_s1": s1 >= np.median(s1),
            "R3_top1_pick": sig[(name, "s5_top1_fbar")] > sig[(name, "s4_top1_h")],
            "R4_margin_pick": sig[(name, "s5_margin_fbar")]
            > sig[(name, "s4_margin_h")],
        }
        for rule, p in pick.items():
            rank[(name, rule)] = np.where(p, rank[(name, "fbar")], rank[(name, "h")])
            sig[(name, f"use_fbar_{rule}")] = p
        for rule, w in (
            ("R2_blend_pct_s1", (rankdata(s1) - 1) / max(n - 1, 1)),
            ("R5_blend_jaccard", sig[(name, "s6_jaccard")]),
        ):
            wt = torch.from_numpy(w).float().cuda()[:, None]
            rank[(name, rule)] = to_rank(
                search(norm(v["h"] + wt * v["fbar"]))[0], q_hotel, g_hotel
            )
            sig[(name, f"w_{rule}")] = w
        print(f"{name} encoded and searched, {time.time() - t0:.0f} s", flush=True)
        del v
    print(
        f"GATE {'passed' if gate_ok else 'FAILED (smoke run: not enforced)'}",
        flush=True,
    )

    # ---- tables
    rows = []

    def add(part, model, item, metric, value, lo="", hi="", n_=""):
        rows.append(
            {
                "part": part,
                "model": model,
                "item": item,
                "metric": metric,
                "value": value,
                "lo": lo,
                "hi": hi,
                "n": n_,
            }
        )

    def rk(model, k):
        return rank[(model, k)]

    def hit10(model, k):
        return found(rk(model, k), 10).astype(bool)

    # ---- Part A
    A_ITEMS = ("h", "f0", "f1", "f2", "f3", "f4", "fbar", "blend", "c")
    A_LABEL = {
        "h": "h (hole, mean fill)",
        "f0": "f0 (FLUX seed 0)",
        "f1": "f1",
        "f2": "f2",
        "f3": "f3",
        "f4": "f4",
        "fbar": "fbar (mean of f0..f4)",
        "blend": "uniform blend h+fbar",
        "c": "c (clean, reference)",
    }
    ORACLES = {
        "oracle_h_f0": ("h", "f0"),
        "oracle_h_fbar": ("h", "fbar"),
        "oracle_h_f0_f4": ("h", "f0", "f1", "f2", "f3", "f4"),
        "noise_floor_h_hb": ("h", "hb"),
    }
    for name in MODELS:
        for k in A_ITEMS + ("hb",):
            for K in KS:
                add(
                    "A", name, k, f"R@{K}", round(100 * found(rk(name, k), K).mean(), 1)
                )
        for o, members in ORACLES.items():
            r = best_of(*[rk(name, m) for m in members])
            for K in KS:
                add("A", name, o, f"R@{K}", round(100 * found(r, K).mean(), 1))
        h = hit10(name, "h")
        for k in ("f0", "fbar"):
            f = hit10(name, k)
            add("A", name, k, "helps_vs_h_R@10", int((f & ~h).sum()))
            add("A", name, k, "harms_vs_h_R@10", int((~f & h).sum()))

    def rec(part, name, item, lbl=None):
        r = [
            next(
                x["value"]
                for x in rows
                if (x["part"], x["model"], x["item"], x["metric"])
                == (part, name, item, f"R@{K}")
            )
            for K in KS
        ]
        return f"{r[0]:5.1f} / {r[1]:5.1f} / {r[2]:5.1f}"

    print(f"\n=== PART A: outcomes, dev {LEVEL}, {n} queries. R@1 / R@10 / R@100")
    for name in MODELS:
        print(f"-- {name}")
        for k in A_ITEMS:
            print(f"  {A_LABEL[k]:<26}{rec('A', name, k)}")
        print(f"  {'hb (hole, black fill)':<26}{rec('A', name, 'hb')}")
        h, f0, fb = hit10(name, "h"), hit10(name, "f0"), hit10(name, "fbar")
        print(
            f"  R@10 vs h: f0 helps {(f0 & ~h).sum()} / harms {(~f0 & h).sum()};   "
            f"fbar helps {(fb & ~h).sum()} / harms {(~fb & h).sum()}"
        )
        print("  ORACLES (upper bounds: they choose per query with the labels)")
        for o, members in ORACLES.items():
            tag = (
                "NOISE FLOOR for oracles: best of (h, hb)"
                if o.startswith("noise")
                else f"oracle best of ({', '.join(members) if len(members) < 6 else 'h, f0..f4'})"
            )
            print(f"  {tag:<48}{rec('A', name, o)}")

    def seed_table(part, items, labels, metrics=KS):
        print(
            f"-- mean +- std over {len(SEEDED)} occl-mixed seeds (R@1 / R@10 / R@100)"
        )
        for k in items:
            cells = []
            for K in metrics:
                v = np.array(
                    [
                        next(
                            x["value"]
                            for x in rows
                            if (x["part"], x["model"], x["item"], x["metric"])
                            == (part, s, k, f"R@{K}")
                        )
                        for s in SEEDED
                    ],
                    float,
                )
                cells.append(f"{v.mean():5.1f}+-{v.std(ddof=1):3.1f}")
            print(f"  {labels[k]:<48}" + " / ".join(cells))

    print("\n=== PART A, occl-mixed seeds")
    seed_table(
        "A",
        A_ITEMS + ("hb",) + tuple(ORACLES),
        {
            **A_LABEL,
            "hb": "hb (hole, black fill)",
            "oracle_h_f0": "ORACLE best of (h, f0)",
            "oracle_h_fbar": "ORACLE best of (h, fbar)",
            "oracle_h_f0_f4": "ORACLE best of (h, f0..f4)",
            "noise_floor_h_hb": "NOISE FLOOR best of (h, hb)",
        },
    )
    for k in ("f0", "fbar"):
        for w in ("helps", "harms"):
            v = np.array(
                [
                    next(
                        x["value"]
                        for x in rows
                        if (x["part"], x["model"], x["item"], x["metric"])
                        == ("A", s, k, f"{w}_vs_h_R@10")
                    )
                    for s in SEEDED
                ],
                float,
            )
            print(
                f"  {k} {w} vs h at R@10 (queries): {v.mean():.1f}+-{v.std(ddof=1):.1f}  (seeds {v.astype(int).tolist()})"
            )

    # ---- Part B
    print(
        f"\n=== PART B: AUROC [95% bootstrap, {N_AUC_BOOT} resamples, seed {SEED}] of label-free signals; raw signal, "
        "below 0.5 = it points the other way"
    )
    auc = {}  # (model, signal, target) -> (a, lo, hi, n)
    tinfo = {}
    for name in MODELS:
        h, fb = hit10(name, "h"), hit10(name, "fbar")
        rh = np.where(rk(name, "h") == 0, 101, rk(name, "h"))
        rf = np.where(rk(name, "fbar") == 0, 101, rk(name, "fbar"))
        sub = {
            "T1_only_one_hits": (h != fb, fb),
            "T2_ranks_differ": (rh != rf, rf < rh),
            "T3_fbar_hit": (np.ones(n, bool), fb),
            "T4_h_hit": (np.ones(n, bool), h),
        }
        for t, (m, y) in sub.items():
            tinfo[(name, t)] = (int(m.sum()), int(y[m].sum()))
            ii = np.nonzero(m)[0]
            r_ = np.random.default_rng(SEED)
            idx = r_.integers(0, len(ii), size=(N_AUC_BOOT, len(ii)))
            for s in SIGNALS:
                a, lo, hi = auroc_boot(sig[(name, s)][ii], y[ii], idx)
                auc[(name, s, t)] = (a, lo, hi, len(ii))
                add(
                    "B",
                    name,
                    f"{s}|{t}",
                    "AUROC",
                    round(a, 3),
                    round(lo, 3),
                    round(hi, 3),
                    len(ii),
                )
        print(f"-- {name}")
        for t in TARGETS:
            nn, npos = tinfo[(name, t)]
            print(f"  {t}: n = {nn} queries, positives {npos}")
        print(f"  {'signal':<16}" + "".join(f"{t:<27}" for t in TARGETS))
        for s in SIGNALS:
            print(
                f"  {s:<16}"
                + "".join(
                    f"{auc[(name, s, t)][0]:.3f} [{auc[(name, s, t)][1]:.3f}, {auc[(name, s, t)][2]:.3f}]   "
                    for t in TARGETS
                )
            )
    print(
        "\n-- per-seed AUROC side by side (occl-mixed-s0 / s1 / s2; frozen in brackets for reference). "
        "* = the three seeds' intervals all exclude 0.5 on the same side"
    )
    for t in TARGETS:
        print(
            f"  {t}: n = "
            + " / ".join(str(tinfo[(s, t)][0]) for s in SEEDED)
            + f" (frozen {tinfo[('frozen', t)][0]})"
        )
        for s in SIGNALS:
            a = [auc[(m, s, t)] for m in SEEDED]
            star = (
                "*" if all(x[1] > 0.5 for x in a) or all(x[2] < 0.5 for x in a) else " "
            )
            print(
                f"    {s:<16}"
                + " / ".join(f"{x[0]:.3f}" for x in a)
                + f"  mean {np.mean([x[0] for x in a]):.3f} {star}   (frozen {auc[('frozen', s, t)][0]:.3f})"
            )

    # ---- Part C
    print("\n=== PART C: pre-fixed selection rules (no tuning). R@1 / R@10 / R@100")
    for rule, text in RULES.items():
        print(f"  {rule}: {text}")
    C_ITEMS = ("h", "fbar", "blend") + tuple(RULES)
    for name in MODELS:
        for k in tuple(RULES):
            for K in KS:
                add(
                    "C", name, k, f"R@{K}", round(100 * found(rk(name, k), K).mean(), 1)
                )
            for ref in ("h", "fbar"):
                dlt = found(rk(name, k), 10) - found(rk(name, ref), 10)
                add("C", name, k, f"R@10_minus_{ref}", *ci(dlt, boot))
        for k in ("h", "fbar", "blend"):
            for K in KS:  # already in part A; repeat for part C lookups
                add(
                    "C", name, k, f"R@{K}", round(100 * found(rk(name, k), K).mean(), 1)
                )
        fr = {
            k: float(sig[(name, f"use_fbar_{k}")].mean())
            for k in ("R1_median_s1", "R3_top1_pick", "R4_margin_pick")
        }
        add("C", name, "share_fbar", "R1_median_s1", round(fr["R1_median_s1"], 3))
        add("C", name, "share_fbar", "R3_top1_pick", round(fr["R3_top1_pick"], 3))
        add("C", name, "share_fbar", "R4_margin_pick", round(fr["R4_margin_pick"], 3))
        add(
            "C",
            name,
            "w_mean",
            "R2_blend_pct_s1",
            round(float(sig[(name, "w_R2_blend_pct_s1")].mean()), 3),
        )
        add(
            "C",
            name,
            "w_mean",
            "R5_blend_jaccard",
            round(float(sig[(name, "w_R5_blend_jaccard")].mean()), 3),
        )

    def cget(name, item, metric):
        return next(
            x
            for x in rows
            if (x["part"], x["model"], x["item"], x["metric"])
            == ("C", name, item, metric)
        )

    def dstr(x):
        return f"{x['value']:+5.1f} [{x['lo']:+5.1f}, {x['hi']:+5.1f}]"

    print(
        "(R@10 difference in percentage points [95% paired bootstrap, 10,000 resamples, seed 0])"
    )
    for name in MODELS:
        print(f"-- {name}")
        print(
            f"  {'rule':<20}{'R@1 / R@10 / R@100':<26}{'R@10 vs h':<22}{'R@10 vs fbar':<22}"
        )
        for k in ("h", "fbar", "blend") + tuple(RULES):
            if k in RULES:
                tail = f"{dstr(cget(name, k, 'R@10_minus_h')):<22}{dstr(cget(name, k, 'R@10_minus_fbar')):<22}"
                if k in ("R1_median_s1", "R3_top1_pick", "R4_margin_pick"):
                    tail += f"fbar used on {100 * cget(name, 'share_fbar', k)['value']:.1f}%"
                else:
                    tail += f"mean w {cget(name, 'w_mean', k)['value']:.2f}"
            else:
                tail = "(reference)"
            print(f"  {k:<20}{rec('C', name, k):<26}{tail}")
    print(f"\n=== PART C, occl-mixed seeds: mean +- std over {len(SEEDED)} seeds")
    seed_table("C", C_ITEMS, {k: k for k in C_ITEMS})
    print("  R@10 difference, mean +- std over seeds, and the seeds' own values")
    for k in RULES:
        parts = []
        for ref in ("h", "fbar"):
            v = np.array([cget(s, k, f"R@10_minus_{ref}")["value"] for s in SEEDED])
            lo = [cget(s, k, f"R@10_minus_{ref}")["lo"] for s in SEEDED]
            hi = [cget(s, k, f"R@10_minus_{ref}")["hi"] for s in SEEDED]
            ex = sum(1 for a, b in zip(lo, hi) if a > 0 or b < 0)
            parts.append(
                f"vs {ref} {v.mean():+.2f}+-{v.std(ddof=1):.2f} (seeds {', '.join(f'{x:+.1f}' for x in v)}; "
                f"interval excludes 0 in {ex}/3)"
            )
        print(f"  {k:<20}" + "   ".join(parts))

    # ---- save
    out = OUT / "probes" / args.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez(out / "ranks.npz", **{f"{m}|{k}": v for (m, k), v in rank.items()})
    np.savez(
        out / "signals.npz",
        image_id=np.array(q_ids),
        **{
            f"{m}|{k}": v
            for (m, k), v in sig.items()
            if k in SIGNALS or k.startswith(("w_", "use_fbar_", "top_", "val_"))
        },
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": list(MODELS),
                "level": LEVEL,
                "n": n,
                "gpu": gpu,
                "precision": "fp16",
                "gate_ok": bool(gate_ok),
                "auroc_bootstrap": {"resamples": N_AUC_BOOT, "seed": SEED, "ci": 95},
                "rule_bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "rules": RULES,
                "target_n_and_positives": {
                    f"{m}|{t}": list(v) for (m, t), v in tinfo.items()
                },
                "auroc": {
                    f"{m}|{s}|{t}": {
                        "auroc": round(a, 4),
                        "lo": round(lo, 4),
                        "hi": round(hi, 4),
                        "n": nn,
                    }
                    for (m, s, t), (a, lo, hi, nn) in auc.items()
                },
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
