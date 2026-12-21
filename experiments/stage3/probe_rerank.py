"""Probe: does a training-free, mask-aware patch-level re-ranking of the top 100 help?
(Training-free, reporting only; nothing is tuned or selected here. Every setting below is fixed in advance.)

  python experiments/stage3/probe_rerank.py                       # full run
  python experiments/stage3/probe_rerank.py --limit 20 --out smoke

Why: at dev `high` the right hotel is in the top 10 for 42% of queries but in the top 100 for 58%
(eval_phase1), so re-ordering the top 100 has a large ceiling.

Query encoders: `frozen` and `occl-mixed-s0/1/2`. Query types on dev: a hole query with the mean-colour
fill at `high` and at `medium` (exactly eval_phase1's dev `mean` query) and the clean photo. Same
preprocessing, fp16 autocast, gallery (stored frozen vectors), metric (rank of the first same-hotel
gallery photo in the top 100) and paired bootstrap (10,000 resamples, seed 0) as eval_phase1.py.

First search: cosine of the query vector with the frozen gallery vectors, as eval_phase1; keep the top
100 per query. Gate (the run stops otherwise): the first-hit ranks computed from our own top-100 lists
equal eval_phase1's saved ranks.npz entries for every model and query type.

Patch features of a photo under encoder E: t = E.forward_tokens(x)[1]; p = E.backbone.norm(t)[:, npt:]
(196 x 768). Two spaces: "token" = L2-normalised p; "head" = L2-normalised E.head(p) per patch (the
space of the global vector: the retrieval vector is the normalised mean of these). Gallery patch
features come from G-frozen (the frozen encoder, consistent with the stored gallery vectors) and
G-same (the query's own encoder; identical to G-frozen for `frozen`, so reported once).

Re-ranking score of a candidate g (MaxSim): S(q, g) = mean over a set P of query patches i of
max over gallery patches j of cos(q_i, g_j). Patch sets: vis (P = the visible patches; a patch is hidden
if any pixel of it is in the hole) and all (P = all 196; the mask-unaware control; identical to vis for
clean queries, so reported once there). Final orderings of the top 100: maxsim (by S), sum (global
cosine + S), rrf (reciprocal-rank fusion of the global and S rankings, k = 60). A query with no visible
patch keeps its first-search order (counted).

Query expansion baseline (global vectors only): new query = normalise(q + sum of the top-k first-search
gallery vectors), searched over the whole gallery; k in 1, 3, 5, 10.

Writes <DATA_ROOT>/stage3/probes/rerank/<--out>/{results.csv, ranks.npz, summary.json}.
"Best" rows in the summary table are read off dev; they are not a selected result.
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
    IMG_T,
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
from torch.utils.data import DataLoader, Dataset

ROOT = OUT / "probes" / "rerank"
PHASE1_RANKS = OUT / "phase1_eval" / "phase1" / "ranks.npz"
MODELS = ("frozen", "occl-mixed-s0", "occl-mixed-s1", "occl-mixed-s2")
SEEDED = MODELS[1:]
QLEVELS = ("high", "medium")
# hole queries, and the clean query of each level (eval_phase1's `clean`: the true_paste photo as it is; it
# differs between the levels, so it is reported per level)
QTYPES = ("high", "medium", "clean_high", "clean_medium")
SPACES = ("token", "head")
GALS = ("G-frozen", "G-same")
PATCHES = ("vis", "all")
ORDERINGS = ("maxsim", "sum", "rrf")
QE_KS = (1, 3, 5, 10)
RRF_K = 60
KS = (1, 5, 10, 100)
TOP = 100


# ---------------------------------------------------------------- patch features
class GalleryImages(Dataset):
    """Gallery photos through the eval transform up to the uint8 crop (resize + centre crop of IMG_T);
    ToTensor + Normalize are applied later on the GPU with the same float ops."""

    def __init__(self, paths):
        self.paths = paths
        self.t = IMG_T.transforms[:2]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        for t in self.t:
            im = t(im)
        return torch.from_numpy(np.asarray(im).copy())  # 224 x 224 x 3 uint8


_MEAN = torch.tensor(IMG_T.transforms[3].mean).view(1, 3, 1, 1)
_STD = torch.tensor(IMG_T.transforms[3].std).view(1, 3, 1, 1)


def to_input(u8):
    """(B, 224, 224, 3) uint8 -> normalised fp32 on the GPU (ToTensor then Normalize)."""
    x = u8.cuda().permute(0, 3, 1, 2).float().div(255)
    return x.sub_(_MEAN.cuda()).div_(_STD.cuda())


@torch.no_grad()
def patch_feats(E, x):
    """x: (B, 3, 224, 224) fp32 on the GPU -> (token, head) unit-norm per-patch features, (B, 196, D) fp16."""
    with torch.autocast("cuda", DTYPE):
        t = E.forward_tokens(x)[1]
        p = E.backbone.norm(t)[:, E.npt :]
        h = E.head(p)
    p, h = p.float(), h.float()
    assert torch.isfinite(p).all() and torch.isfinite(h).all(), (
        "non-finite patch features"
    )
    return F.normalize(p, dim=-1).half(), F.normalize(h, dim=-1).half()


@torch.no_grad()
def feats_of(E, get_u8, n, bs=100):
    tok = torch.empty(n, 196, 768, dtype=torch.half, device="cuda")
    hd = torch.empty(n, 196, 512, dtype=torch.half, device="cuda")
    for i in range(0, n, bs):
        tok[i : i + bs], hd[i : i + bs] = patch_feats(
            E, to_input(get_u8(i, min(i + bs, n)))
        )
    return {"token": tok, "head": hd}


@torch.no_grad()
def query_feats(E, x, bs=100):
    n = len(x)
    tok = torch.empty(n, 196, 768, dtype=torch.half, device="cuda")
    hd = torch.empty(n, 196, 512, dtype=torch.half, device="cuda")
    for i in range(0, n, bs):
        tok[i : i + bs], hd[i : i + bs] = patch_feats(E, x[i : i + bs].cuda().float())
    return {"token": tok, "head": hd}


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def maxsim(qf, gf, cand_rows, vis, bs=8):
    """qf (N, 196, D), gf (M, 196, D) fp16; cand_rows (N, 100) long rows of gf; vis (N, 196) bool.
    Returns (S_vis, S_all), (N, 100) float32. S = mean over query patches of the max over gallery
    patches of the cosine."""
    n, d = qf.shape[0], qf.shape[2]
    s_vis = torch.empty(n, TOP, device="cuda")
    s_all = torch.empty(n, TOP, device="cuda")
    for i in range(0, n, bs):
        q = qf[i : i + bs]
        b = len(q)
        g = gf[cand_rows[i : i + bs]].reshape(b, TOP * 196, d)  # (b, 100*196, D)
        sim = torch.bmm(q, g.transpose(1, 2)).view(b, 196, TOP, 196)
        mx = sim.max(-1).values.float()  # (b, 196, 100)
        v = vis[i : i + bs].float()[:, :, None]
        s_vis[i : i + bs] = (mx * v).sum(1) / v.sum(1).clamp(min=1)
        s_all[i : i + bs] = mx.mean(1)
    return s_vis, s_all


def orderings(gs, s, valid):
    """gs: global cosines of the top 100 in first-search order (N, 100); s: MaxSim scores (N, 100).
    Returns {ordering: (N, 100) index into the first-search order}. Stable sorts: ties keep the first-search
    order. Queries not `valid` keep the first-search order."""
    n = len(gs)
    ident = np.tile(np.arange(TOP), (n, 1))
    by_s = np.argsort(-s, axis=1, kind="stable")
    rank_s = np.empty_like(by_s)
    np.put_along_axis(rank_s, by_s, np.tile(np.arange(TOP), (n, 1)), axis=1)
    rrf = 1 / (RRF_K + 1 + ident) + 1 / (RRF_K + 1 + rank_s)
    out = {
        "maxsim": by_s,
        "sum": np.argsort(-(gs + s), axis=1, kind="stable"),
        "rrf": np.argsort(-rrf, axis=1, kind="stable"),
    }
    return {k: np.where(valid[:, None], v, ident) for k, v in out.items()}


def first_rank(hit, order):
    h = np.take_along_axis(hit, order, axis=1)
    return np.where(h.any(1), h.argmax(1) + 1, 0)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="first N queries only (smoke test); gate only reported",
    )
    ap.add_argument(
        "--out", default="", help="sub-folder under <DATA_ROOT>/stage3/probes/rerank"
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    T0 = time.time()
    gpu = torch.cuda.get_device_name()
    print(
        f"models {list(MODELS)}; GPU {gpu}; fp16; limit {args.limit or 'none'}",
        flush=True,
    )

    # ---- inputs: gallery vectors + labels, dev queries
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
    )  # query type -> (n, 3, 224, 224) fp16 tensor / (n, 196) bool visible patches
    for lvl in QLEVELS:
        d = dev_level(q_ids, lvl, args.workers)
        qx[lvl] = d["mean"]
        qx[f"clean_{lvl}"] = d["clean"]
        vis[f"clean_{lvl}"] = np.ones((n, 196), bool)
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
    no_vis = {q: int((~vis[q].any(1)).sum()) for q in QTYPES}
    hid_share = {q: round(float(1 - vis[q].mean()), 3) for q in QTYPES}
    print(
        f"queries built, {time.time() - T0:.0f} s: dev {n}; hidden patch share {hid_share}; "
        f"queries with no visible patch {no_vis}",
        flush=True,
    )

    # ---- first search, ranks, gate
    saved = np.load(PHASE1_RANKS)
    encs, qvec, top, gs, qf = {}, {}, {}, {}, {}
    first = {}  # (model, qtype) -> ranks
    gate_lines = []
    gate_ok = True
    for name in MODELS:
        vec, _ = load_encoder(name)
        E = vec.__self__
        encs[name] = E
        for q in QTYPES:
            v = encode(vec, qx[q], DTYPE)
            qvec[name, q] = v
            sims = v.half() @ gvec.T  # exactly first_hit_ranks
            tv, ti = sims.topk(TOP, dim=1)
            top[name, q] = ti
            gs[name, q] = tv.float().cpu().numpy()
            hit = g_hotel[ti.cpu().numpy()] == q_hotel[:, None]
            r = np.where(hit.any(1), hit.argmax(1) + 1, 0)
            assert (r == first_hit_ranks(v, gvec, q_hotel, g_hotel)).all()
            first[name, q] = r
            lvl, kind = (q[6:], "clean") if q.startswith("clean_") else (q, "mean")
            ref = saved[f"{name}|dev|{lvl}|{kind}"][:n]
            same = 100 * float((r == ref).mean())
            ok = same == 100.0
            gate_ok &= ok
            gate_lines.append(
                f"GATE {name} dev {q}: first-hit ranks identical to phase1 ranks.npz in {same:.1f}% of queries "
                f"-> {'OK' if ok else 'FAIL'}"
            )
        print(f"{name}: queries searched, {time.time() - T0:.0f} s", flush=True)
    for line in gate_lines:
        print(line, flush=True)
    print(f"GATE overall: {'OK' if gate_ok else 'FAIL'}", flush=True)
    if not gate_ok and not args.limit:
        raise SystemExit("GATE FAILED: nothing re-ranked")

    # ---- patch features of the queries (and check against the global vectors)
    for name in MODELS:
        worst = 1.0
        for q in QTYPES:
            f = query_feats(encs[name], qx[q])
            qf[name, q] = f
            pooled = F.normalize(f["head"].float().mean(1), dim=-1)
            worst = min(worst, float((pooled * qvec[name, q]).sum(1).min()))
        print(
            f"{name}: query patch features done; min cosine of normalised mean of head-space patches with the global "
            f"vector {worst:.4f}",
            flush=True,
        )

    # ---- gallery patch features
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
        f"gallery images: {len(need_all)} of {len(gal)} (candidates of any query), loaded {time.time() - t1:.0f} s",
        flush=True,
    )

    def build_gallery(name, ids):
        """Patch features of gallery photos `ids` (sorted gallery indices) under encoder `name`."""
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

    # ---- re-rank
    ranks = {}  # (model, qtype, family, space, gal, patches, order) -> ranks

    def run_config(name, gsrc, gf, pos):
        for q in QTYPES:
            cand = pos[top[name, q]]
            assert (cand >= 0).all()
            hit = g_hotel[top[name, q].cpu().numpy()] == q_hotel[:, None]
            valid = vis[q].any(1)
            for sp in SPACES:
                s_vis, s_all = maxsim(
                    qf[name, q][sp], gf[sp], cand, torch.from_numpy(vis[q]).cuda()
                )
                for pset, s in (("vis", s_vis), ("all", s_all)):
                    if q.startswith("clean") and pset == "all":
                        continue  # identical to vis
                    o = orderings(
                        gs[name, q],
                        s.cpu().numpy(),
                        valid if pset == "vis" else np.ones(n, bool),
                    )
                    for od, order in o.items():
                        ranks[name, q, "rerank", sp, gsrc, pset, od] = first_rank(
                            hit, order
                        )

    t3 = time.time()
    gf, pos = build_gallery("frozen", need_all)
    run_config("frozen", "G-frozen", gf, pos)
    print(f"frozen re-ranked, {time.time() - t3:.0f} s", flush=True)
    for name in SEEDED:
        run_config(name, "G-frozen", gf, pos)
    gf_frozen, pos_frozen = gf, pos
    del gf, pos
    for name in SEEDED:
        ids = np.unique(
            torch.cat([top[name, q].flatten() for q in QTYPES]).cpu().numpy()
        )
        gf, pos = build_gallery(name, ids)
        run_config(name, "G-same", gf, pos)
        del gf, pos
        torch.cuda.empty_cache()
        print(f"{name} re-ranked, {time.time() - T0:.0f} s", flush=True)
    del gf_frozen, pos_frozen
    torch.cuda.empty_cache()

    # ---- first search and query expansion rows
    for name in MODELS:
        for q in QTYPES:
            ranks[name, q, "first", "", "", "", ""] = first[name, q]
            for k in QE_KS:
                qn = F.normalize(
                    qvec[name, q] + gvec[top[name, q][:, :k]].float().sum(1), dim=-1
                )
                ranks[name, q, "qe", "", "", "", f"k={k}"] = first_hit_ranks(
                    qn, gvec, q_hotel, g_hotel
                )

    # ---- tables
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    rows = []
    cols = ["model", "query", "family", "space", "gallery", "patches", "ordering"]
    r100_bad = 0
    n_rerank = 0
    for key, rk in ranks.items():
        base = ranks[key[0], key[1], "first", "", "", "", ""]
        row = dict(zip(cols, key))
        for k in KS:
            row[f"R@{k}"] = round(100 * found(rk, k).mean(), 1)
        for k in (1, 10):
            d = found(rk, k) - found(base, k)
            row[f"dR@{k}"], row[f"dR@{k}_lo"], row[f"dR@{k}_hi"] = ci(d, boot)
        if key[2] == "rerank":
            n_rerank += 1
            r100_bad += int((found(rk, 100) != found(base, 100)).any())
        rows.append(row)
    print(
        f"\nR@100 check: {n_rerank} re-ranking variants, {r100_bad} with a changed R@100 (must be 0) -> "
        f"{'OK' if r100_bad == 0 else 'FAIL'}",
        flush=True,
    )

    metrics = [f"R@{k}" for k in KS] + ["dR@1", "dR@10"]
    vkey = lambda r: (
        r["query"],
        r["family"],
        r["space"],
        r["gallery"],
        r["patches"],
        r["ordering"],
    )
    agg = []
    groups = {}
    for r in rows:
        if r["model"] in SEEDED:
            groups.setdefault(vkey(r), []).append(r)
    for k_, rs in groups.items():
        a = dict(zip(cols, ("occl-mixed (mean of 3 seeds)", *k_)))
        for m_ in metrics:
            v = np.array([r[m_] for r in rs], float)
            a[m_] = round(float(v.mean()), 2)
            a[f"{m_}_std"] = round(float(v.std(ddof=1)), 2)
        a["seeds_dR@10_ci_above_0"] = sum(r["dR@10_lo"] > 0 for r in rs)
        a["seeds_dR@10_ci_below_0"] = sum(r["dR@10_hi"] < 0 for r in rs)
        agg.append(a)

    def label(r):
        if r["family"] == "first":
            return "first search (global cosine)"
        if r["family"] == "qe":
            return f"query expansion {r['ordering']}"
        return f"{r['space']:<5} {r['gallery']:<8} {r['patches']:<3} {r['ordering']}"

    def order_key(r):
        fam = {"first": 0, "rerank": 1, "qe": 2}[r["family"]]
        return (
            fam,
            SPACES.index(r["space"]) if r["space"] else 0,
            GALS.index(r["gallery"]) if r["gallery"] else 0,
            PATCHES.index(r["patches"]) if r["patches"] else 0,
            ORDERINGS.index(r["ordering"]) if r["family"] == "rerank" else 0,
            int(r["ordering"][2:]) if r["family"] == "qe" else 0,
        )

    qname = {
        "high": "dev high hole, mean fill",
        "medium": "dev medium hole, mean fill",
        "clean_high": "dev clean query (the high set's photos)",
        "clean_medium": "dev clean query (the medium set's photos)",
    }
    print(
        "\n=== frozen encoder (one model; R@1 / R@5 / R@10 / R@100 and R@10 / R@1 difference vs first search "
        "[95% paired bootstrap], percentage points)"
    )
    for q in QTYPES:
        print(f"-- {qname[q]} (frozen)")
        for r in sorted(
            [r for r in rows if r["model"] == "frozen" and r["query"] == q],
            key=order_key,
        ):
            print(
                f"  {label(r):<34} {r['R@1']:5.1f} {r['R@5']:5.1f} {r['R@10']:5.1f} {r['R@100']:5.1f}   "
                f"dR@10 {r['dR@10']:+5.1f} [{r['dR@10_lo']:+5.1f}, {r['dR@10_hi']:+5.1f}]   "
                f"dR@1 {r['dR@1']:+5.1f} [{r['dR@1_lo']:+5.1f}, {r['dR@1_hi']:+5.1f}]"
            )
    print(
        "\n=== occl-mixed, mean +- std over the 3 seeds (R@1 / R@5 / R@10 / R@100; mean difference vs the same seed's "
        "first search; seeds whose R@10 difference CI is above / below 0)"
    )
    for q in QTYPES:
        print(f"-- {qname[q]}")
        for a in sorted([a for a in agg if a["query"] == q], key=order_key):
            print(
                f"  {label(a):<34} "
                + " ".join(f"{a[f'R@{k}']:5.1f}+-{a[f'R@{k}_std']:3.1f}" for k in KS)
                + f"   dR@10 {a['dR@10']:+5.1f}+-{a['dR@10_std']:3.1f}  dR@1 {a['dR@1']:+5.1f}+-{a['dR@1_std']:3.1f}"
                + f"   CI>0 {a['seeds_dR@10_ci_above_0']}/3 CI<0 {a['seeds_dR@10_ci_below_0']}/3"
            )
    print(
        "\n=== compact summary: best rows by seed-mean R@10, READ OFF DEV (not a selected result; nothing was tuned "
        "and no setting is picked from this)"
    )
    summary_best = {}
    for q in QTYPES:
        base = next(a for a in agg if a["query"] == q and a["family"] == "first")
        cand = sorted(
            [a for a in agg if a["query"] == q and a["family"] != "first"],
            key=lambda a: -a["R@10"],
        )[:5]
        print(
            f"-- {qname[q]}: first search R@1 {base['R@1']:.1f} R@10 {base['R@10']:.1f}"
        )
        for a in cand:
            print(
                f"   {label(a):<34} R@1 {a['R@1']:5.1f}  R@10 {a['R@10']:5.1f}  dR@10 {a['dR@10']:+5.1f}  dR@1 {a['dR@1']:+5.1f}"
            )
        summary_best[q] = [
            {
                **{c: a[c] for c in cols[1:]},
                "R@1": a["R@1"],
                "R@10": a["R@10"],
                "dR@10": a["dR@10"],
            }
            for a in cand
        ]

    # ---- write
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    allrows = rows + agg
    fields = list(dict.fromkeys(k for r in allrows for k in r))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(allrows)
    np.savez(out / "ranks.npz", **{"|".join(k): v for k, v in ranks.items()})
    elapsed = round(time.time() - T0)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": list(MODELS),
                "gpu": gpu,
                "precision": "fp16",
                "n_dev": n,
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "hidden_patch_share": hid_share,
                "queries_with_no_visible_patch": no_vis,
                "gate": {"lines": gate_lines, "ok": bool(gate_ok)},
                "r100_check": {"variants": n_rerank, "changed": r100_bad},
                "best_by_seed_mean_R@10_read_off_dev_not_selected": summary_best,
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
