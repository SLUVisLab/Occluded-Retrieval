"""Probe: do the two training-free gains (sum of query vectors, patch re-ranking) add up?
(Training-free, reporting only; every row below is fixed in advance and nothing is tuned or added here.)

  python experiments/stage3/probe_stack.py                       # full run
  python experiments/stage3/probe_stack.py --limit 20 --out smoke

Run with the repo's .venv python on GPU 0 only (CUDA_VISIBLE_DEVICES=0). Dev queries only, levels `high`
and `medium` (1,000 queries each), models `frozen` and `occl-mixed-s0/1/2`.

Query vectors per model and level (unit vectors; the helpers of probe_rerank / probe_blend are imported):
  h     the hole query painted the mean colour (eval_phase1's dev `mean`)
  f0    the same query after one FLUX inpainting (query type `flux_fill`)
  sum1  norm(h + f0)
Two first searches, each over the whole gallery with the stored frozen gallery vectors, keeping its OWN
top 100:  H (query vector h)  and  S (query vector sum1).  The global cosine used by the `sum` and `rrf`
orderings is the first search's own cosine (with h for H, with sum1 for S).

Re-ranking is probe_rerank's machinery (maxsim / orderings), unchanged: spaces `token` and `head`; gallery
patches G-frozen and G-same (`frozen` only G-frozen); patch sets `vis` (patches outside the hole) and `all`;
orderings maxsim, sum, rrf. Patch source `hole`: query patches from the hole image (mean fill); run on H and
on S. Patch source `flux`: query patches from the FLUX-filled image f0 (`vis` = the same hidden-patch mask
as the hole image; `all` = every patch incl. the generated ones); run on S only. Gallery photos encoded:
the union of the top-100 lists of both first searches (per encoder where the encoder differs).

PRIMARY ROW (named before running): space head, gallery G-frozen, patch set vis, ordering sum, patch source
hole. Everything else is secondary and printed as such. No row is picked after the fact; the one
"best by R@10" block is read off dev and is not a selected result.

Gate (a full run stops before any analysis if it fails; with --limit it is only reported):
  1. every H first search and every H + re-ranking row has the ranks probe_rerank saved, in 100.0% of queries;
  2. S first-search ranks at `high` equal probe_blend's saved `<model>|B_h1` in 100.0% of queries;
  3. for each first search, R@100 is unchanged by every re-ranking row;
  4. (extra) f0's ranks for `frozen` equal eval_phase1's saved `frozen|dev|<level>|flux`.

Paired bootstrap as the other probes: 10,000 resamples, seed 0, 95%, eval_phase1's `ci` formula, R@10 and
R@1. For every re-ranking row R: S+R - S, S+R - H, S+R - (H+R) (H+R is always the same row with patch source
hole); plus S - H and H+R - H. Seed groups: mean +- std (ddof 1) over the 3 occl-mixed seeds.

Writes <DATA_ROOT>/stage3/probes/stack/<--out>/{results.csv, ranks.npz, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from eval_phase1 import DTYPE, ci, dev_level
from hotel_encoder_dev import MASK_T
from phase1_common import (
    DEV,
    GALLERY_RUN,
    N_BOOT,
    OUT,
    SEED,
    encode,
    first_hit_ranks,
    found,
    hidden_patches,
    load_encoder,
    local_path,
)
from PIL import Image
from probe_rerank import (
    GALS,
    KS,
    MODELS,
    ORDERINGS,
    PATCHES,
    PHASE1_RANKS,
    QLEVELS,
    SEEDED,
    SPACES,
    TOP,
    GalleryImages,
    feats_of,
    first_rank,
    maxsim,
    orderings,
    query_feats,
)
from probe_rerank import ROOT as RERANK_ROOT
from torch.utils.data import DataLoader

ROOT = OUT / "probes" / "stack"
BLEND_RANKS = OUT / "probes" / "blend" / "ranks.npz"
FIRSTS = ("H", "S")
SOURCES = {"H": ("hole",), "S": ("hole", "flux")}
DIFF_KS = (10, 1)
NONE = ("", "", "", "")  # row key of a first search without re-ranking
PRIMARY = ("head", "G-frozen", "vis", "sum")


def rows_of(model):
    """Re-ranking rows (space, gallery, patches, ordering) of a model, probe_rerank's order."""
    gals = GALS if model in SEEDED else GALS[:1]
    return [
        (sp, g, ps, od)
        for g in gals
        for sp in SPACES
        for ps in PATCHES
        for od in ORDERINGS
    ]


def rl(rk):
    return "-" if rk == NONE else f"{rk[0]:<5} {rk[1]:<8} {rk[2]:<3} {rk[3]:<6}"


def diff_stats(d, boot):
    """eval_phase1's `ci` formula, plus whether the unrounded 95% interval excludes 0."""
    m = (
        d.astype(np.int8)[boot].sum(1, dtype=np.int64) / len(d) * 100
    )  # exact: d is in {-1, 0, 1}
    raw = np.percentile(m, [2.5, 97.5])
    return (
        round(100 * d.mean(), 1),
        round(raw[0], 1),
        round(raw[1], 1),
        bool(raw[0] > 0 or raw[1] < 0),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="first N queries only (smoke test); gate only reported",
    )
    ap.add_argument(
        "--out", default="", help="sub-folder under <DATA_ROOT>/stage3/probes/stack"
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    T0 = time.time()
    gpu = torch.cuda.get_device_name()
    print(
        f"models {list(MODELS)}; levels {list(QLEVELS)}; GPU {gpu}; fp16; limit {args.limit or 'none'}",
        flush=True,
    )

    # ---- inputs: gallery, dev queries (hole image, FLUX image, hidden-patch mask) per level
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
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
    qx, vis = (
        {},
        {},
    )  # (level, "hole"/"flux") -> (n, 3, 224, 224) fp16; level -> (n, 196) bool visible
    for lvl in QLEVELS:
        d = dev_level(q_ids, lvl, args.workers)
        qx[lvl, "hole"], qx[lvl, "flux"] = d["mean"], d["flux"]
        del d
        with open(DEV / "queries" / "true_paste" / lvl / "manifest.csv") as f:
            m = {r["image_id"]: r for r in csv.DictReader(f)}
        hid = np.stack(
            [
                hidden_patches(
                    np.asarray(MASK_T(Image.open(m[i]["hole"]).convert("L"))) > 127
                ).numpy()
                for i in q_ids
            ]
        )
        vis[lvl] = ~hid
    no_vis = {lvl: int((~vis[lvl].any(1)).sum()) for lvl in QLEVELS}
    hid_share = {lvl: round(float(1 - vis[lvl].mean()), 3) for lvl in QLEVELS}
    vis_t = {lvl: torch.from_numpy(vis[lvl]).cuda() for lvl in QLEVELS}
    print(
        f"queries built, {time.time() - T0:.0f} s: dev {n}; hidden patch share {hid_share}; "
        f"queries with no visible patch {no_vis}",
        flush=True,
    )

    saved_rr = np.load(RERANK_ROOT / "ranks.npz")
    saved_blend = np.load(BLEND_RANKS)
    saved_p1 = np.load(PHASE1_RANKS)
    gates = []  # (text, ok)

    def gate(text, same):
        ok = same == 100.0
        gates.append(
            (
                f"GATE {text}: identical in {same:.1f}% of queries -> {'OK' if ok else 'FAIL'}",
                ok,
            )
        )

    # ---- first searches H and S, gates 1 (first search) and 2 and 4
    encs, vecs, top, gs, qvec = {}, {}, {}, {}, {}
    rank = {}  # (model, level, first, source, rk) -> ranks; rk = (space, gallery, patches, ordering)
    for name in MODELS:
        vec, _ = load_encoder(name)
        vecs[name], encs[name] = vec, vec.__self__
        for lvl in QLEVELS:
            h = encode(vec, qx[lvl, "hole"], DTYPE)
            f0 = encode(vec, qx[lvl, "flux"], DTYPE)
            if name == "frozen":
                gate(
                    f"f0 {name} dev {lvl} vs phase1 ranks.npz {name}|dev|{lvl}|flux (extra)",
                    100
                    * float(
                        (
                            first_hit_ranks(f0, gvec, q_hotel, g_hotel)
                            == saved_p1[f"{name}|dev|{lvl}|flux"][:n]
                        ).mean()
                    ),
                )
            qv = {"H": h, "S": F.normalize((h + f0).float(), dim=-1)}
            for fs, v in qv.items():
                tv, ti = (v.half() @ gvec.T).topk(TOP, dim=1)  # as first_hit_ranks
                top[name, lvl, fs] = ti
                gs[name, lvl, fs] = tv.float().cpu().numpy()
                hit = g_hotel[ti.cpu().numpy()] == q_hotel[:, None]
                rank[name, lvl, fs, "", NONE] = np.where(
                    hit.any(1), hit.argmax(1) + 1, 0
                )
            r = rank[name, lvl, "H", "", NONE]
            assert (r == first_hit_ranks(qv["H"], gvec, q_hotel, g_hotel)).all()
            gate(
                f"{name} dev {lvl} H first search vs probe_rerank {name}|{lvl}|first",
                100 * float((r == saved_rr[f"{name}|{lvl}|first||||"][:n]).mean()),
            )
            if lvl == "high":
                gate(
                    f"{name} dev {lvl} S first search vs probe_blend {name}|B_h1",
                    100
                    * float(
                        (
                            rank[name, lvl, "S", "", NONE]
                            == saved_blend[f"{name}|B_h1"][:n]
                        ).mean()
                    ),
                )
            qvec[name, lvl] = qv
        print(f"{name}: queries searched, {time.time() - T0:.0f} s", flush=True)
    for text, _ in gates:
        print(text, flush=True)
    if not all(ok for _, ok in gates) and not args.limit:
        raise SystemExit("GATE FAILED (first searches): nothing re-ranked")

    # ---- gallery images: union of the top-100 lists of both first searches
    need_all = np.unique(
        np.concatenate([t.cpu().numpy().ravel() for t in top.values()])
    )
    t1 = time.time()
    u8 = torch.cat(
        list(
            DataLoader(
                GalleryImages([gal[i]["path"] for i in need_all]),
                batch_size=128,
                num_workers=args.workers,
            )
        )
    )
    print(
        f"gallery images: {len(need_all)} of {len(gal)} (candidates of any first search), loaded {time.time() - t1:.0f} s",
        flush=True,
    )

    def build_gallery(name, ids):
        rows = np.searchsorted(need_all, ids)
        t2 = time.time()
        gf = feats_of(encs[name], lambda a, b: u8[rows[a:b]], len(ids))
        pos = torch.full((len(gal),), -1, dtype=torch.long, device="cuda")
        pos[torch.from_numpy(ids).cuda()] = torch.arange(len(ids), device="cuda")
        print(
            f"gallery patch features under {name}: {len(ids)} photos, {time.time() - t2:.0f} s",
            flush=True,
        )
        return gf, pos

    def run_config(name, gsrc, gf, pos, qf):
        for lvl in QLEVELS:
            valid = vis[lvl].any(1)
            for fs in FIRSTS:
                cand = pos[top[name, lvl, fs]]
                assert (cand >= 0).all()
                hit = g_hotel[top[name, lvl, fs].cpu().numpy()] == q_hotel[:, None]
                for src in SOURCES[fs]:
                    for sp in SPACES:
                        s_vis, s_all = maxsim(
                            qf[lvl, src][sp], gf[sp], cand, vis_t[lvl]
                        )
                        for ps, s in (("vis", s_vis), ("all", s_all)):
                            o = orderings(
                                gs[name, lvl, fs],
                                s.cpu().numpy(),
                                valid if ps == "vis" else np.ones(n, bool),
                            )
                            for od, order in o.items():
                                rank[name, lvl, fs, src, (sp, gsrc, ps, od)] = (
                                    first_rank(hit, order)
                                )

    # ---- patch features of the queries, re-ranking (one model at a time to keep GPU memory low)
    gf_frozen = pos_frozen = None
    for name in MODELS:
        t3 = time.time()
        qf = {
            (lvl, src): query_feats(encs[name], qx[lvl, src])
            for lvl in QLEVELS
            for src in ("hole", "flux")
        }
        worst = min(
            float(
                (
                    F.normalize(qf[lvl, "hole"]["head"].float().mean(1), dim=-1)
                    * qvec[name, lvl]["H"]
                )
                .sum(1)
                .min()
            )
            for lvl in QLEVELS
        )
        print(
            f"{name}: query patch features done; min cosine of normalised mean of head-space hole patches with h {worst:.4f}",
            flush=True,
        )
        if gf_frozen is None:
            gf_frozen, pos_frozen = build_gallery("frozen", need_all)
        run_config(name, "G-frozen", gf_frozen, pos_frozen, qf)
        if name in SEEDED:
            ids = np.unique(
                torch.cat(
                    [top[name, lvl, fs].flatten() for lvl in QLEVELS for fs in FIRSTS]
                )
                .cpu()
                .numpy()
            )
            gf, pos = build_gallery(name, ids)
            run_config(name, "G-same", gf, pos, qf)
            del gf, pos
        del qf
        torch.cuda.empty_cache()
        print(
            f"{name} re-ranked, {time.time() - t3:.0f} s (total {time.time() - T0:.0f} s); "
            f"peak GPU memory so far {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
            flush=True,
        )
    del gf_frozen, pos_frozen
    torch.cuda.empty_cache()

    # ---- gates 1 (re-ranking rows) and 3
    for name in MODELS:
        for lvl in QLEVELS:
            pct = [
                100
                * float(
                    (
                        rank[name, lvl, "H", "hole", rk]
                        == saved_rr[f"{name}|{lvl}|rerank|{'|'.join(rk)}"][:n]
                    ).mean()
                )
                for rk in rows_of(name)
            ]
            gate(
                f"{name} dev {lvl}: {len(pct)} H + re-ranking rows vs probe_rerank ranks.npz "
                f"({sum(p == 100.0 for p in pct)} of {len(pct)} rows identical; lowest row {min(pct):.1f}%)",
                min(pct),
            )
    r100_bad = r100_n = 0
    for (m, lvl, fs, src, rk), r in rank.items():
        if rk != NONE:
            r100_n += 1
            r100_bad += int(
                (found(r, 100) != found(rank[m, lvl, fs, "", NONE], 100)).any()
            )
    gates.append(
        (
            (
                f"GATE R@100 unchanged by every re-ranking row: {r100_n} variants, {r100_bad} with a changed R@100 (must be 0) "
                f"-> {'OK' if r100_bad == 0 else 'FAIL'}"
            ),
            r100_bad == 0,
        )
    )
    for text, _ in gates[-(len(MODELS) * len(QLEVELS) + 1) :]:
        print(text, flush=True)
    gate_ok = all(ok for _, ok in gates)
    print(f"GATE overall: {'OK' if gate_ok else 'FAIL'}", flush=True)
    if not gate_ok and not args.limit:
        raise SystemExit("GATE FAILED: no analysis")

    # ---- numbers
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    fnd = {k: {K: found(r, K) for K in KS} for k, r in rank.items()}
    R = {k: {K: 100 * float(v[K].mean()) for K in KS} for k, v in fnd.items()}
    DF = {}  # (model, level, contrast, source, rk, K) -> (value, lo, hi, excludes0)
    for m in MODELS:
        for lvl in QLEVELS:
            h0, s0 = fnd[m, lvl, "H", "", NONE], fnd[m, lvl, "S", "", NONE]
            for K in DIFF_KS:
                DF[m, lvl, "S-H", "", NONE, K] = diff_stats(s0[K] - h0[K], boot)
            for rk in rows_of(m):
                for K in DIFF_KS:
                    hr = fnd[m, lvl, "H", "hole", rk][K]
                    DF[m, lvl, "H+R-H", "hole", rk, K] = diff_stats(hr - h0[K], boot)
                    for src in SOURCES["S"]:
                        sr = fnd[m, lvl, "S", src, rk][K]
                        for c, d in (
                            ("S+R-S", sr - s0[K]),
                            ("S+R-H", sr - h0[K]),
                            ("S+R-(H+R)", sr - hr),
                        ):
                            DF[m, lvl, c, src, rk, K] = diff_stats(d, boot)
    d_chk = (
        fnd[MODELS[0], QLEVELS[0], "S", "", NONE][10]
        - fnd[MODELS[0], QLEVELS[0], "H", "", NONE][10]
    )
    primary_check = ci(d_chk, boot)
    assert primary_check == DF[MODELS[0], QLEVELS[0], "S-H", "", NONE, 10][:3], (
        primary_check
    )

    def dstr(t):
        return f"{t[0]:+5.1f} [{t[1]:+5.1f}, {t[2]:+5.1f}]{'*' if t[3] else ' '}"

    def gstr(ms, lvl, c, src, rk, K):
        t = [DF[m, lvl, c, src, rk, K] for m in ms]
        v = np.array([x[0] for x in t])
        return f"{v.mean():+5.2f}+-{v.std(ddof=1):4.2f} ({', '.join(f'{x:+.1f}' for x in v)}; excl 0 {sum(x[3] for x in t)}/{len(ms)})"

    def gain(ms, lvl, K, c, src, rk):
        return float(np.mean([DF[m, lvl, c, src, rk, K][0] for m in ms]))

    def rstr(ms, lvl, fs, src, rk):
        a = np.array([[R[(m, lvl, fs, src, rk)][K] for K in KS] for m in ms])
        if len(ms) == 1:
            return " ".join(f"{x:5.1f}" for x in a[0])
        return " ".join(
            f"{mu:5.1f}+-{sd:3.1f}" for mu, sd in zip(a.mean(0), a.std(0, ddof=1))
        )

    P = PRIMARY
    print(
        f"\nPRIMARY ROW (named before running): space {P[0]}, gallery {P[1]}, patch set {P[2]}, ordering {P[3]}, patch source hole"
    )
    print(
        f"paired bootstrap: {N_BOOT} resamples, seed {SEED}, 95% interval; * = interval excludes 0; percentage points"
    )

    def primary_block(ms, label):
        for lvl in QLEVELS:
            print(f"-- PRIMARY, dev {lvl}, {label}: R@1 / R@5 / R@10 / R@100")
            for nm, fs, src, rk in (
                ("H (hole query)", "H", "", NONE),
                ("H+R", "H", "hole", P),
                ("S (sum1)", "S", "", NONE),
                ("S+R", "S", "hole", P),
            ):
                print(f"   {nm:<16}{rstr(ms, lvl, fs, src, rk)}")
            for c in ("S+R-S", "S+R-H", "S+R-(H+R)", "S-H", "H+R-H"):
                for K in DIFF_KS:
                    src, rk = ("", NONE) if c == "S-H" else ("hole", P)
                    if len(ms) == 1:
                        print(
                            f"   {c:<10} R@{K:<2} {dstr(DF[ms[0], lvl, c, src, rk, K])}"
                        )
                    else:
                        print(f"   {c:<10} R@{K:<2} {gstr(ms, lvl, c, src, rk, K)}")
            for K in DIFF_KS:
                gs_, gr_ = (
                    gain(ms, lvl, K, "S-H", "", NONE),
                    gain(ms, lvl, K, "H+R-H", "hole", P),
                )
                print(
                    f"   ADDITIVITY R@{K:<2} ({label}): gain S over H {gs_:+.2f}; gain H+R over H {gr_:+.2f}; "
                    f"sum {gs_ + gr_:+.2f}; measured gain S+R over H {gain(ms, lvl, K, 'S+R-H', 'hole', P):+.2f}"
                )

    primary_block(SEEDED, "occl-mixed, mean over 3 seeds (+- std, ddof 1; seed values)")
    print("   per seed, with intervals:")
    for m in SEEDED:
        for lvl in QLEVELS:
            print(
                f"   {m} dev {lvl}: "
                + "; ".join(
                    f"{c} R@{K} {dstr(DF[m, lvl, c, 'hole' if c != 'S-H' else '', P if c != 'S-H' else NONE, K])}"
                    for c in ("S+R-S", "S+R-H", "S+R-(H+R)", "S-H")
                    for K in DIFF_KS
                )
            )
    primary_block(("frozen",), "frozen encoder")

    # ---- secondary tables
    def order_rows(ms):
        out = [("H", "", NONE)] + [("H", "hole", rk) for rk in rows_of(ms[0])]
        out += [("S", "", NONE)] + [
            ("S", src, rk) for src in SOURCES["S"] for rk in rows_of(ms[0])
        ]
        return out

    def table(ms, lvl, label):
        print(
            f"\n--- SECONDARY, dev {lvl}, {label}: R@1 / R@5 / R@10 / R@100; contrasts at R@10 and R@1"
        )
        for fs, src, rk in order_rows(ms):
            nm = (
                f"{fs}{'' if rk == NONE else '+R'}"
                f"{'' if not src else ' [' + src + ']'} {rl(rk)}"
            )
            tag = " (PRIMARY)" if (rk == P and src == "hole") else ""
            line = f"  {nm:<44}{rstr(ms, lvl, fs, src, rk)}"
            cs = (
                ["S-H"] if (fs == "S" and rk == NONE)
                else ["H+R-H"] if fs == "H" and rk != NONE
                else ["S+R-S", "S+R-H", "S+R-(H+R)"] if fs == "S" else []
            )  # fmt: skip
            for c in cs:
                for K in DIFF_KS:
                    line += f"\n        {c:<10} R@{K:<2} " + (
                        dstr(DF[ms[0], lvl, c, src, rk, K])
                        if len(ms) == 1
                        else gstr(ms, lvl, c, src, rk, K)
                    )
            print(line + tag)

    print(
        "\n\n=== SECONDARY ROWS (everything except the primary row's headline; fixed list, no row selected)"
    )
    for lvl in QLEVELS:
        table(
            SEEDED,
            lvl,
            "occl-mixed seed mean +- std (contrasts: mean+-std (seed values; interval excludes 0 in x/3))",
        )
    for lvl in QLEVELS:
        table(
            ("frozen",),
            lvl,
            "frozen encoder (contrasts with 95% paired-bootstrap interval)",
        )
    print("\n\n=== PER-SEED DETAIL (secondary)")
    for m in SEEDED:
        for lvl in QLEVELS:
            table((m,), lvl, m)

    print(
        "\n=== compact summary: best re-ranking rows by seed-mean R@10, READ OFF DEV (not a selected result; nothing was tuned and no setting is picked from this)"
    )
    best = {}
    for lvl in QLEVELS:
        base = {
            fs: np.mean([R[m, lvl, fs, "", NONE][10] for m in SEEDED]) for fs in FIRSTS
        }
        cand = sorted(
            (
                (np.mean([R[m, lvl, fs, src, rk][10] for m in SEEDED]), fs, src, rk)
                for fs, src, rk in order_rows(SEEDED)
                if rk != NONE
            ),
            reverse=True,
        )[:5]
        print(f"-- dev {lvl}: first search R@10 H {base['H']:.1f}, S {base['S']:.1f}")
        for v, fs, src, rk in cand:
            print(f"   {fs}+R [{src}] {rl(rk)}  seed-mean R@10 {v:.1f}")
        best[lvl] = [
            {"first": fs, "source": src, "row": list(rk), "R@10": round(float(v), 2)}
            for v, fs, src, rk in cand
        ]

    # ---- write
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (m, lvl, fs, src, rk), r in R.items():
        for K in KS:
            rows.append(
                {"kind": "recall", "model": m, "level": lvl, "first": fs, "source": src, "space": rk[0], "gallery": rk[1],
                     "patches": rk[2], "ordering": rk[3], "metric": f"R@{K}", "value": round(r[K], 2),
                     "primary": int(rk == P and src == "hole")}
            )  # fmt: skip
    for (m, lvl, c, src, rk, K), (v, lo, hi, ex) in DF.items():
        rows.append(
            {"kind": "diff", "model": m, "level": lvl, "contrast": c, "source": src, "space": rk[0], "gallery": rk[1],
                 "patches": rk[2], "ordering": rk[3], "metric": f"R@{K}", "value": v, "lo": lo, "hi": hi, "excludes_0": int(ex),
                 "primary": int(rk == P and src == "hole")}
        )  # fmt: skip
    for key in sorted({k[1:] for k in R}, key=str):
        for K in KS:
            a = np.array([R[(m, *key)][K] for m in SEEDED])
            lvl, fs, src, rk = key
            rows.append(
                {"kind": "seed_recall", "model": "occl-mixed (3 seeds)", "level": lvl, "first": fs, "source": src, "space": rk[0],
                     "gallery": rk[1], "patches": rk[2], "ordering": rk[3], "metric": f"R@{K}", "value": round(a.mean(), 2),
                     "std": round(a.std(ddof=1), 2), "seeds": " ".join(f"{x:.1f}" for x in a),
                     "primary": int(rk == P and src == "hole")}
            )  # fmt: skip
    for key in sorted({k[1:] for k in DF}, key=str):
        a = [DF[(m, *key)] for m in SEEDED]
        lvl, c, src, rk, K = key
        v = np.array([t[0] for t in a])
        rows.append(
            {"kind": "seed_diff", "model": "occl-mixed (3 seeds)", "level": lvl, "contrast": c, "source": src, "space": rk[0],
                 "gallery": rk[1], "patches": rk[2], "ordering": rk[3], "metric": f"R@{K}", "value": round(v.mean(), 2),
                 "std": round(v.std(ddof=1), 2), "seeds": " ".join(f"{x:+.1f}" for x in v),
                 "excludes_0": sum(t[3] for t in a), "primary": int(rk == P and src == "hole")}
        )  # fmt: skip
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez(
        out / "ranks.npz",
        **{
            "|".join((m, lvl, fs, src, *rk)): v
            for (m, lvl, fs, src, rk), v in rank.items()
        },
    )
    addit = {}
    for lvl in QLEVELS:
        for K in DIFF_KS:
            for grp, ms in (("occl-mixed seed mean", SEEDED), ("frozen", ("frozen",))):
                gs_, gr_ = (
                    gain(ms, lvl, K, "S-H", "", NONE),
                    gain(ms, lvl, K, "H+R-H", "hole", P),
                )
                addit[f"{grp}|{lvl}|R@{K}"] = {
                    "gain_S_over_H": round(gs_, 3), "gain_HR_over_H": round(gr_, 3),
                    "sum": round(gs_ + gr_, 3), "measured_gain_SR_over_H": round(gain(ms, lvl, K, "S+R-H", "hole", P), 3),
                }  # fmt: skip
    prim = {}
    for lvl in QLEVELS:
        for c in ("S+R-S", "S+R-H", "S+R-(H+R)", "S-H", "H+R-H"):
            for K in DIFF_KS:
                src, rk = ("", NONE) if c == "S-H" else ("hole", P)
                t = [DF[m, lvl, c, src, rk, K] for m in SEEDED]
                v = np.array([x[0] for x in t])
                prim[f"{lvl}|{c}|R@{K}"] = {
                    "seed_mean": round(float(v.mean()), 3), "seed_std": round(float(v.std(ddof=1)), 3),
                    "seeds": [x[0] for x in t], "intervals": [[x[1], x[2]] for x in t],
                    "excludes_0_of_3": int(sum(x[3] for x in t)),
                    "frozen": list(DF["frozen", lvl, c, src, rk, K]),
                }  # fmt: skip
    elapsed = round(time.time() - T0)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": list(MODELS),
                "levels": list(QLEVELS),
                "gpu": gpu,
                "precision": "fp16",
                "n_dev": n,
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "hidden_patch_share": hid_share,
                "queries_with_no_visible_patch": no_vis,
                "primary_row": {
                    "space": P[0],
                    "gallery": P[1],
                    "patches": P[2],
                    "ordering": P[3],
                    "source": "hole",
                },
                "gate": {"lines": [t for t, _ in gates], "ok": bool(gate_ok)},
                "r100_check": {"variants": r100_n, "changed": r100_bad},
                "primary_differences": prim,
                "additivity_primary": addit,
                "best_by_seed_mean_R@10_read_off_dev_not_selected": best,
                "seconds": elapsed,
            },
            indent=1,
        )
    )
    if args.limit:
        print(
            f"smoke test: first {args.limit} queries, results saved under --out {args.out}"
        )
    print(f"PROBE DONE, {elapsed} s", flush=True)


if __name__ == "__main__":
    main()
