"""Probe: how much of a match rests on painted-in pixels, and where the gain of the hole + fill sum comes from.
(Training-free, reporting only; the rows, differences, signals and groups below are fixed, nothing is tuned.)

  python experiments/stage3/probe_reliance.py --ref-dir <DATA_ROOT>/stage3/probes/a4000_reference
  python experiments/stage3/probe_reliance.py --limit 20 --out reliance_smoke --ref-dir ...

The tool is not ours. Stylianou, Souvenir and Pless, "Visualizing Deep Similarity Networks" (WACV 2019,
arXiv 1901.00536) showed that when a network averages its spatial features into one vector, the similarity
of two images splits exactly into one contribution per region. This probe applies their decomposition, on
the query side only, to queries whose hole was filled by an inpainter.

Same dev queries, gallery, preprocessing, fp16 autocast and metric as probe_inpainters / probe_levels (their
helpers are imported). Models: frozen, occl-mixed-s0/1/2; dev medium and high; one FLUX fill (seed 0).

Decomposition. p_i are the 196 final patch tokens after the backbone's last LayerNorm, which acts on each
token and so is already inside p_i. The read-out is u = W mean_i(p_i) + b, q = u / |u| (fc_norm is the
identity in this encoder; asserted), so for a gallery vector g
  q . g = sum_i (g . W p_i) / (196 |u|)  +  (g . b) / |u|        one term per patch and one bias term.
Computed in fp32 and compared with the score of the vector used for retrieval (fp16 autocast); a full run
stops if any query is off by more than 1e-3.

"Hole patch" is the rule of pool_visible in hotel_encoder_dev: any pixel of the resized, cropped official
hole is in the patch (Photos, hide_frac 0; returned by load_queries).

Part A  R@1 / R@10 / R@100 of
          h          hole query, mean-colour fill            c   the clean query
          f1         the FLUX-filled query, normal pooling
          f0.75, f0.5, f0.25, f0   the same image, its hole patches weighted by a in the average (f0: visible only)
          s          norm(h + f1)
          s_vis      norm(h + f0)      s_holeonly  norm(h + read-out of the filled image's hole patches alone)
        with paired bootstrap differences (10,000 resamples, seed 0, 95%).
Part B  R1 = share of the patch-attributed score of f1 against its own top-1 gallery image that comes from hole
        patches; R1_rel = R1 / (hole patches / 196); R10 = mean of R1 over its top 10. Their distributions, and
        AUROC for probe_select's targets (its code and definitions, with f1 as the fill): "ranks differ: is the
        fill's better?" and "the filled query misses at R@10". No rule is fitted.
Part C  s against the best-ranked gallery image of the correct hotel and the best-ranked one of any wrong hotel:
        the margin (correct minus wrong) split into hole image / visible, hole image / hole, filled image /
        visible, filled image / hole patches, plus the bias; over all queries, those s helps at R@10 against h,
        and those it harms.
A query with no visible patch falls back to normal pooling in f0, one with no hole patch falls back to it in
f_holeonly; R1_rel is undefined without hole patches and such queries are left out of it. All are counted.

Gate (a full run stops before any analysis unless it passes; with --limit it is only reported): h, c, s, and f1
of frozen reproduce the reference ranks in 100% of queries, as probe_inpainters gates them (see there for
--ref-dir), and f1 through the weighted-pooling code gives the ranks of the plain fill vector.
Writes <DATA_ROOT>/stage3/probes/<--out>/{results.csv, ranks.npz (ranks, signals, margin parts), summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
from probe_inpainters import A100_REF, compare, cstr, gated
from probe_levels import dname, dstr, interval, seed_line
from probe_select import MODELS, N_AUC_BOOT, SEEDED, auroc_boot, norm, to_rank
from probe_select import SIGNALS as OLD_SIGNALS

LEVELS = ("high", "medium")
WEIGHTS = {"f1": 1.0, "f0.75": 0.75, "f0.5": 0.5, "f0.25": 0.25, "f0": 0.0}
DESC = {
    "h": "hole, mean fill",
    "f1": "FLUX fill, normal pooling",
    "f0.75": "fill patches weighted 0.75",
    "f0.5": "fill patches weighted 0.5",
    "f0.25": "fill patches weighted 0.25",
    "f0": "fill, visible patches only",
    "s": "norm(h + f1)",
    "s_vis": "norm(h + f0)",
    "s_holeonly": "norm(h + f_holeonly)",
    "c": "clean query (reference)",
}
ROWS = tuple(DESC)
DISCOUNTS = ("f0.75", "f0.5", "f0.25", "f0")
DIFFS = (
    *((a, "f1") for a in DISCOUNTS),
    *((a, "h") for a in WEIGHTS),
    ("s", "h"),
    ("s_vis", "h"),
    ("s_holeonly", "h"),
    ("s_vis", "s"),
    ("s_holeonly", "s"),
    ("f0.5", "s"),
)
DIFF_KS = (10, 1)
SIGNALS = ("R1", "R1_rel", "R10")
TARGETS = {
    "fill_ranks_higher": "T2_ranks_differ",  # -> probe_select's target
    "fill_misses_R@10": "T3_fbar_hit",  # its complement: AUROC -> 1 - AUROC
}
GROUPS = ("hole_img|visible", "hole_img|hole", "fill_img|visible", "fill_img|hole")
PARTS = (*GROUPS, "bias")
GATE_ROW = {"h": "h", "c": "c", "s_flux": "s", "f_flux": "f1"}  # probe_inpainters' name
TOL = 1e-3
BS = 100  # as phase1_common.encode


@torch.no_grad()
def patch_tokens(enc, x):
    """The (N, 196, 768) tokens that Hotel.readout averages, on the GPU, same batches as encode()."""
    out = []
    for i in range(0, len(x), BS):
        with torch.autocast("cuda", DTYPE):
            t = enc.forward_tokens(x[i : i + BS].cuda().float())[1]
            out.append(enc.backbone.norm(t)[:, enc.npt :])
    return torch.cat(out)


@torch.no_grad()
def pool(enc, p, w):
    """read_out(sum_i w_i p_i / sum_i w_i), w (N, 196). Written as mean(w p) / mean(w), so that w = 1 is
    bit for bit the plain read-out."""
    out = []
    for i in range(0, len(p), BS):
        q, v = p[i : i + BS], w[i : i + BS, :, None]
        with torch.autocast("cuda", DTYPE):
            m = (q * v.to(q.dtype)).mean(1) / v.float().mean(1)
            u = enc.head(enc.backbone.fc_norm(m.to(q.dtype)))
        out.append(F.normalize(u.float(), dim=-1))
    r = torch.cat(out)
    assert torch.isfinite(r).all(), "non-finite query vectors"
    return r


@torch.no_grad()
def split(enc, p, hidden):
    """The exact split of the normally pooled vector in fp32: q = vis + hole + bias, each (N, 512); and |u|."""
    W, b = enc.head.weight.float(), enc.head.bias.float()
    p = p.float()
    k = p.shape[1]
    vis = (p * (~hidden)[..., None]).sum(1) @ W.T / k
    hole = (p * hidden[..., None]).sum(1) @ W.T / k
    nu = (vis + hole + b).norm(dim=-1, keepdim=True)
    return {"visible": vis / nu, "hole": hole / nu, "bias": b[None] / nu, "norm": nu}


@torch.no_grad()
def per_patch(enc, p, nu, g):
    """(N, 196) contributions of every patch to q . g, one gallery vector g (N, 512) per query, fp32."""
    gw = g @ enc.head.weight.float()  # (N, 768)
    return torch.einsum("nkd,nd->nk", p.float(), gw) / (p.shape[1] * nu)


def dist(x):
    x = x[~np.isnan(x)]
    q = np.percentile(x, [25, 50, 75])
    return {
        "mean": float(x.mean()),
        "q25": float(q[0]),
        "median": float(q[1]),
        "q75": float(q[2]),
        "n": len(x),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument(
        "--out", default="reliance", help="folder under <DATA_ROOT>/stage3/probes"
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
    ref_name = "saved A100 ranks" if args.ref_dir is None else args.ref_dir.name
    print(
        f"GPU {gpu}; reference: {ref_name}, made on {ref_gpu['phase1']} / {ref_gpu['levels']}",
        flush=True,
    )
    if args.ref_dir is not None:
        assert set(ref_gpu.values()) == {gpu}, (ref_gpu, gpu)
    print(f"models {list(MODELS)}; dev {list(LEVELS)}; fp16", flush=True)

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
    assert np.isin(q_hotel, g_hotel).all(), "a query's hotel is not in the gallery"

    x, hidden, patches = {}, {}, {}
    for lvl in LEVELS:
        d = dev_level(q_ids, lvl, args.workers)  # clean, mean, white, black, flux
        x[lvl] = {"h": d["mean"], "c": d["clean"], "f1": d["flux"]}
        del d
        hidden[lvl] = load_queries(q_ids, lvl, "flux_fill", args.workers)[1].cuda()
        nh = hidden[lvl].sum(1).cpu().numpy()
        assert hidden[lvl].shape == (n, 196), hidden[lvl].shape
        patches[lvl] = {
            "n_hole": nh,
            "mean_share": float(nh.mean() / 196),
            "no_visible_patch": int((nh == 196).sum()),
            "no_hole_patch": int((nh == 0).sum()),
        }
        print(
            f"PATCHES dev {lvl:<6} hole patches mean {nh.mean():.1f} of 196 ({100 * nh.mean() / 196:.1f}%); queries with "
            f"no visible patch {patches[lvl]['no_visible_patch']}, with no hole patch {patches[lvl]['no_hole_patch']}",
            flush=True,
        )
    print(f"queries built, {time.time() - t0:.0f} s: dev {n} queries", flush=True)
    ref = {k: np.load(d / "ranks.npz") for k, d in ref_dirs.items()}

    correct = torch.from_numpy(q_hotel[:, None] == g_hotel[None]).cuda()  # (n, gallery)

    # ---- per model: encode, rows, split, gate
    rank = {}  # (model, level, row) -> ranks
    sig = {}  # (model, level, signal) -> (n,)
    marg = {}  # (model, level) -> (n, 5) margin parts
    info = {}  # (model, level) -> extra facts of the split
    err = {}  # (model, level, check) -> largest completeness error
    gate_ok = True
    for name in MODELS:
        t0 = time.time()
        vec, _ = load_encoder(name)
        enc = vec.__self__
        assert type(enc).__name__ == "Hotel"
        assert isinstance(enc.backbone.fc_norm, torch.nn.Identity)
        for lvl in LEVELS:
            hid = hidden[lvl]
            v = {k: encode(vec, xx, DTYPE) for k, xx in x[lvl].items()}
            plain = v["f1"]
            tok = {k: patch_tokens(enc, x[lvl][k]) for k in ("h", "f1")}
            ones = torch.ones(hid.shape, device=hid.device)
            for row, a in WEIGHTS.items():
                w = torch.where(hid, a * ones, ones)
                w[w.sum(1) == 0] = 1.0  # f0 without a visible patch: normal pooling
                v[row] = pool(enc, tok["f1"], w)
            w = hid.float()
            w[w.sum(1) == 0] = 1.0  # no hole patch: normal pooling
            f_holeonly = pool(enc, tok["f1"], w)
            v["s"] = norm(v["h"] + plain)
            v["s_vis"] = norm(v["h"] + v["f0"])
            v["s_holeonly"] = norm(v["h"] + f_holeonly)

            with torch.no_grad():
                top = {}
                for row in ROWS:
                    sims = v[row].half() @ gvec.T
                    top[row] = sims.topk(100, dim=1).indices
                    if row == "s":  # best image of the correct / of any wrong hotel
                        best_ok = sims.masked_fill(~correct, -9).argmax(1)
                        best_no = sims.masked_fill(correct, -9).argmax(1)
                    rank[(name, lvl, row)] = to_rank(
                        top[row].cpu().numpy(), q_hotel, g_hotel
                    )
                top_plain = (plain.half() @ gvec.T).topk(100, dim=1).indices
            rk_plain = to_rank(top_plain.cpu().numpy(), q_hotel, g_hotel)

            # the split, fp32
            sp = {k: split(enc, tok[k], hid) for k in tok}

            def err_max(key, approx, exact, name=name, lvl=lvl):
                err[(name, lvl, key)] = float((approx - exact).abs().max())

            # Part B: f1 against its own top 10
            g10 = gvec[top["f1"][:, :10]].float()  # (n, 10, 512)
            c10 = {
                k: torch.einsum("nd,nkd->nk", sp["f1"][k], g10)
                for k in ("visible", "hole", "bias")
            }
            err_max(
                "f1, top 10",
                sum(c10.values()),
                torch.einsum("nd,nkd->nk", v["f1"], g10),
            )
            pp = per_patch(enc, tok["f1"], sp["f1"]["norm"], g10[:, 0])
            err_max(
                "f1, top 1, per patch",
                pp.sum(1) + c10["bias"][:, 0],
                (v["f1"] * g10[:, 0]).sum(1),
            )
            r1 = (pp * hid).sum(1) / pp.sum(1)
            share10 = c10["hole"] / (c10["hole"] + c10["visible"])
            area = hid.float().mean(1)
            sig[(name, lvl, "R1")] = r1.double().cpu().numpy()
            sig[(name, lvl, "R1_rel")] = (
                torch.where(area > 0, r1 / area.clamp(min=1e-9), torch.nan)
                .double()
                .cpu()
                .numpy()
            )
            sig[(name, lvl, "R10")] = share10.mean(1).double().cpu().numpy()
            info[(name, lvl)] = {
                "top1_score_mean": float((v["f1"] * g10[:, 0]).sum(1).mean()),
                "top1_bias_mean": float(c10["bias"][:, 0].mean()),
                "smallest_patch_sum_top10": float((c10["hole"] + c10["visible"]).min()),
            }

            # Part C: s against the best correct and the best wrong image
            ns = (v["h"] + plain).norm(dim=-1, keepdim=True)
            side = {}
            for tag, idx in (("correct", best_ok), ("wrong", best_no)):
                g = gvec[idx].float()
                for k in ("h", "f1"):
                    cp = per_patch(enc, tok[k], sp[k]["norm"], g)
                    err_max(
                        f"{k}, best {tag}, per patch",
                        cp.sum(1) + (sp[k]["bias"] * g).sum(1),
                        (v[k] * g).sum(1),
                    )
                parts = torch.stack(
                    [
                        (sp[k][part] * g).sum(1)
                        for k in ("h", "f1")
                        for part in ("visible", "hole")
                    ]
                    + [((sp["h"]["bias"] + sp["f1"]["bias"]) * g).sum(1)],
                    1,
                )
                side[tag] = parts / ns
                err_max(f"s, best {tag}", side[tag].sum(1), (v["s"] * g).sum(1))
            marg[(name, lvl)] = (side["correct"] - side["wrong"]).cpu().numpy()

            # gate
            for row_, src, key in gated(name, lvl):
                row = GATE_ROW[row_]
                rk, old = rank[(name, lvl, row)], ref[src][key][:n]
                ok = bool((rk == old).all())
                gate_ok &= ok
                print(
                    f"GATE {name:<14} {lvl:<6} {row:<3} vs {key} ({src}, {ref_gpu[src]}): {cstr(compare(rk, old))} "
                    f"-> {'OK' if ok else 'FAIL'}",
                    flush=True,
                )
            rk = rank[(name, lvl, "f1")]
            ok = bool((rk == rk_plain).all())
            gate_ok &= ok
            print(
                f"GATE {name:<14} {lvl:<6} f1 by weighted pooling vs the plain fill vector: {cstr(compare(rk, rk_plain))}, "
                f"max |dv| {float((v['f1'] - plain).abs().max()):.1e} -> {'OK' if ok else 'FAIL'}",
                flush=True,
            )
            mine = {k: e for k, e in err.items() if k[:2] == (name, lvl)}
            worst = max(mine, key=mine.get)
            print(
                f"COMPLETENESS {name:<14} {lvl:<6} largest |parts + bias - q.g| {mine[worst]:.1e} ({worst[2]}; "
                f"{len(mine)} checks x {n} queries) -> {'OK' if mine[worst] <= TOL else 'FAIL'}",
                flush=True,
            )
            del v, tok, sp
        del vec, enc
        torch.cuda.empty_cache()
        print(f"{name} encoded and searched, {time.time() - t0:.0f} s", flush=True)
    max_err = max(err.values())
    complete = max_err <= TOL
    print(
        f"COMPLETENESS largest error over everything {max_err:.2e} (tolerance {TOL:g}) -> {'OK' if complete else 'FAIL'}",
        flush=True,
    )
    if not (gate_ok and complete) and not args.limit:
        raise SystemExit("GATE OR COMPLETENESS FAILED: nothing scored")
    print(
        f"GATE {'passed' if gate_ok else 'FAILED (smoke run: not enforced)'}",
        flush=True,
    )

    # ================================================================ Part A
    out_rows = []

    def add(part, model, lvl, item, ref_, metric, value, lo="", hi="", ex=""):
        out_rows.append([part, model, lvl, item, ref_, metric, value, lo, hi, ex])

    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    R = {
        key: [round(100 * found(rk, K).mean(), 1) for K in KS]
        for key, rk in rank.items()
    }

    def hit(m, lvl, r, K):
        return found(rank[(m, lvl, r)], K).astype(float)

    DF = {}
    for m in MODELS:
        for lvl in LEVELS:
            for a, b in DIFFS:
                for K in DIFF_KS:
                    d = hit(m, lvl, a, K) - hit(m, lvl, b, K)
                    DF[(m, lvl, a, b, K)] = interval(d, boot)
    for (m, lvl, r), vals in R.items():
        for K, val in zip(KS, vals):
            add("A", m, lvl, r, "", f"R@{K}", val)
    for (m, lvl, a, b, K), (val, lo, hi, ex) in DF.items():
        add("A", m, lvl, a, b, f"diff R@{K}", val, lo, hi, int(ex))

    print(
        f"\n=== PART A: a discount inside one image. {n} queries, R@1 / R@10 / R@100 (percent)"
    )
    seed_ms = {}
    for lvl in LEVELS:
        for m in MODELS:
            print(f"-- dev {lvl}, {m}")
            for r in ROWS:
                a, b, c = R[(m, lvl, r)]
                print(f"  {r:<11}{DESC[r]:<28}{a:5.1f} / {b:5.1f} / {c:5.1f}")
        print(
            f"-- dev {lvl}, mean +- std (ddof 1) over the {len(SEEDED)} occl-mixed seeds"
        )
        for r in ROWS:
            a = np.array([R[(s, lvl, r)] for s in SEEDED])
            mu, sd = a.mean(0), a.std(0, ddof=1)
            seed_ms[(lvl, r)] = (mu, sd)
            print(
                f"  {r:<11}{DESC[r]:<28}"
                + " / ".join(f"{i:5.1f}+-{j:3.1f}" for i, j in zip(mu, sd))
                + f"   (R@10 seeds {', '.join(f'{t:.1f}' for t in a[:, 1])})"
            )
    print(
        f"\n=== PART A, PAIRED DIFFERENCES: percentage points [95% paired bootstrap, {N_BOOT} resamples, seed {SEED}]; "
        "* = interval excludes 0"
    )
    for lvl in LEVELS:
        for m in MODELS:
            print(f"-- dev {lvl}, {m}")
            print(
                f"  {'difference':<18}"
                + "".join(f"{'R@' + str(K):<24}" for K in DIFF_KS)
            )
            for a, b in DIFFS:
                print(
                    f"  {dname(a, b):<18}"
                    + "".join(f"{dstr(DF[(m, lvl, a, b, K)]):<24}" for K in DIFF_KS)
                )
    print(f"\n=== PART A, DIFFERENCE SUMMARY over the {len(SEEDED)} occl-mixed seeds")
    lines = []
    for lvl in LEVELS:
        for K in DIFF_KS:
            print(f"-- dev {lvl}, R@{K}")
            for a, b in DIFFS:
                line = seed_line(dname(a, b), [DF[(s, lvl, a, b, K)] for s in SEEDED])
                lines.append(f"dev {lvl} R@{K}{line}")
                print(line)

    # ================================================================ Part B
    print(
        "\n=== PART B: fill reliance of f1 (R1: hole patches' share of the patch-attributed top-1 score; R1_rel: over "
        "the hole's share of the patches; R10: mean over the top 10)"
    )
    DS = {}
    for lvl in LEVELS:
        print(
            f"-- dev {lvl} (mean hole share of the patches {patches[lvl]['mean_share']:.3f})"
        )
        print(
            f"  {'model':<15}{'signal':<8}{'mean':>7}{'q25':>8}{'median':>8}{'q75':>8}{'n':>6}"
        )
        for m in MODELS:
            for s in SIGNALS:
                d = DS[(m, lvl, s)] = dist(sig[(m, lvl, s)])
                print(
                    f"  {m:<15}{s:<8}{d['mean']:7.3f}{d['q25']:8.3f}{d['median']:8.3f}{d['q75']:8.3f}{d['n']:6d}"
                )
                for k, val in d.items():
                    add("B", m, lvl, s, "", k, round(val, 4))
            i = info[(m, lvl)]
            print(
                f"  {m:<15}top-1 score mean {i['top1_score_mean']:.4f}, of which bias {i['top1_bias_mean']:+.4f}; "
                f"smallest patch sum in any top 10 {i['smallest_patch_sum_top10']:.4f}"
            )
    old = json.loads((OUT / "probes" / "select" / "summary.json").read_text())["auroc"]
    AUC, TN = {}, {}
    print(
        f"\n=== PART B: AUROC [95% bootstrap, {N_AUC_BOOT} resamples, seed {SEED}]; below 0.5 = it points the other way"
    )
    for lvl in LEVELS:
        for m in MODELS:
            rh, rf = (
                np.where(rank[(m, lvl, r)] == 0, 101, rank[(m, lvl, r)])
                for r in ("h", "f1")
            )
            sub = {
                "fill_ranks_higher": (rh != rf, rf < rh),
                "fill_misses_R@10": (
                    np.ones(n, bool),
                    ~hit(m, lvl, "f1", 10).astype(bool),
                ),
            }
            for t, (mask, y) in sub.items():
                for s in SIGNALS:
                    z = sig[(m, lvl, s)]
                    ii = np.nonzero(mask & ~np.isnan(z))[0]
                    idx = np.random.default_rng(SEED).integers(
                        0, len(ii), size=(N_AUC_BOOT, len(ii))
                    )
                    a = auroc_boot(z[ii], y[ii], idx)
                    AUC[(m, lvl, s, t)] = a
                    TN[(m, lvl, s, t)] = (len(ii), int(y[ii].sum()))
                    add("B", m, lvl, s, t, "AUROC", *(round(q, 4) for q in a))
    for lvl in LEVELS:
        for t, t_old in TARGETS.items():
            print(f"-- dev {lvl}, target {t}")
            for m in MODELS:
                nn, npos = TN[(m, lvl, "R1", t)]
                print(
                    f"  {m:<15}n {nn}, positives {npos}   "
                    + "   ".join(
                        "{} {:.3f} [{:.3f}, {:.3f}]".format(s, *AUC[(m, lvl, s, t)])
                        for s in SIGNALS
                    )
                )
            for s in SIGNALS:
                a = [AUC[(m, lvl, s, t)] for m in SEEDED]
                star = all(q[1] > 0.5 for q in a) or all(q[2] < 0.5 for q in a)
                print(
                    f"  occl-mixed seeds, {s:<7}"
                    + " / ".join(f"{q[0]:.3f}" for q in a)
                    + f"  mean {np.mean([q[0] for q in a]):.3f}{' * (all three intervals exclude 0.5, same side)' if star else ''}"
                )
            if lvl == "high":
                flip = t == "fill_misses_R@10"
                for tag, ms in (("frozen", ("frozen",)), ("occl-mixed mean", SEEDED)):
                    e = {
                        s: np.mean([old[f"{m}|{s}|{t_old}"]["auroc"] for m in ms])
                        for s in OLD_SIGNALS
                    }
                    e = {s: 1 - q if flip else q for s, q in e.items()}
                    print(
                        f"  probe_select's eight signals ({tag}; fill = mean of five, A100"
                        f"{', 1 - AUROC of its T3' if flip else ''}): {min(e.values()):.3f} to {max(e.values()):.3f}   "
                        + ", ".join(f"{s} {q:.3f}" for s, q in e.items())
                    )

    # ================================================================ Part C
    print(
        "\n=== PART C: margin of s (best correct image minus best wrong image), split into patch groups.\n"
        "  margin x1000 = mean of each part in score units (the parts add up to the total);\n"
        "  % of mean = that mean over the mean total margin;\n"
        "  mean share = mean over queries of part / that query's own margin (unstable when a margin is near 0)"
    )
    PC = {}
    for lvl in LEVELS:
        for m in MODELS:
            g = marg[(m, lvl)].astype(float)
            tot = g.sum(1)
            s10, h10 = (hit(m, lvl, r, 10).astype(bool) for r in ("s", "h"))
            for q, mask in (
                ("all", np.ones(n, bool)),
                ("helped", s10 & ~h10),
                ("harmed", ~s10 & h10),
            ):
                nq = int(mask.sum())
                if nq == 0:
                    continue
                mu = g[mask].mean(0)
                share = g[mask] / tot[mask][:, None]
                PC[(m, lvl, q)] = {
                    "n": nq,
                    "n_positive_margin": int((tot[mask] > 0).sum()),
                    "total_x1000": float(1000 * tot[mask].mean()),
                    "margin_x1000": dict(zip(PARTS, (1000 * mu).tolist())),
                    "pct_of_mean": dict(zip(PARTS, (100 * mu / mu.sum()).tolist())),
                    "mean_share_pct": dict(zip(PARTS, (100 * share.mean(0)).tolist())),
                    "smallest_abs_margin_x1000": float(1000 * np.abs(tot[mask]).min()),
                }
                for k in ("margin_x1000", "pct_of_mean", "mean_share_pct"):
                    for p_, val in PC[(m, lvl, q)][k].items():
                        add("C", m, lvl, p_, q, k, round(val, 3))
                add("C", m, lvl, "total", q, "margin_x1000", round(1000 * mu.sum(), 3))
                add("C", m, lvl, "total", q, "n", nq)

    def cells(d):
        return "".join(f"{d[p_]:>18.2f}" for p_ in PARTS)

    for lvl in LEVELS:
        print(f"-- dev {lvl}")
        print(
            f"  {'model':<16}{'queries':<8}{'n (margin > 0)':<16}{'measure':<14}{'total':>8}"
            + "".join(f"{p_:>18}" for p_ in PARTS)
        )
        for q in ("all", "helped", "harmed"):
            for m in MODELS:
                if (m, lvl, q) not in PC:
                    print(f"  {m:<16}{q:<8}0")
                    continue
                d = PC[(m, lvl, q)]
                head = f"  {m:<16}{q:<8}{str(d['n']) + ' (' + str(d['n_positive_margin']) + ')':<16}"
                print(
                    f"{head}{'margin x1000':<14}{d['total_x1000']:8.2f}{cells(d['margin_x1000'])}"
                )
                print(f"{'':<42}{'% of mean':<14}{'':>8}{cells(d['pct_of_mean'])}")
                print(
                    f"{'':<42}{'mean share %':<14}{'':>8}{cells(d['mean_share_pct'])}"
                )
            if all((s, lvl, q) in PC for s in SEEDED):
                ds = [PC[(s, lvl, q)] for s in SEEDED]
                mu = {p_: np.mean([d["margin_x1000"][p_] for d in ds]) for p_ in PARTS}
                tot = sum(mu.values())
                print(
                    f"  {'occl-mixed mean':<16}{q:<24}{'margin x1000':<14}{tot:8.2f}{cells(mu)}"
                )
                print(
                    f"{'':<42}{'% of mean':<14}{'':>8}{cells({k: 100 * z / tot for k, z in mu.items()})}"
                )

    # ---- save
    out = OUT / "probes" / args.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "part",
                "model",
                "level",
                "item",
                "ref",
                "metric",
                "value",
                "lo",
                "hi",
                "excludes_0",
            ]
        )
        w.writerows(out_rows)
    np.savez(
        out / "ranks.npz",
        image_id=np.array(q_ids),
        margin_parts=np.array(PARTS),
        **{f"{m}|{lvl}|{r}": z for (m, lvl, r), z in rank.items()},
        **{f"signal|{m}|{lvl}|{s}": z for (m, lvl, s), z in sig.items()},
        **{f"margin|{m}|{lvl}": z for (m, lvl), z in marg.items()},
        **{f"n_hole_patches|{lvl}": d["n_hole"] for lvl, d in patches.items()},
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": list(MODELS),
                "levels": list(LEVELS),
                "n": n,
                "gpu": gpu,
                "precision": "fp16 autocast for the retrieval vectors, fp32 for the split",
                "gate_ok": bool(gate_ok),
                "reference": ref_name,
                "reference_gpu": ref_gpu,
                "completeness": {
                    "tolerance": TOL,
                    "largest_error": max_err,
                    "errors": {"|".join(k): e for k, e in err.items()},
                },
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "auroc_bootstrap": {"resamples": N_AUC_BOOT, "seed": SEED, "ci": 95},
                "patches": {
                    lvl: {k: z for k, z in d.items() if k != "n_hole"}
                    for lvl, d in patches.items()
                },
                "rows": DESC,
                "recall": {
                    "|".join(k): dict(zip(map(str, KS), z)) for k, z in R.items()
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
                        zip(("value", "lo", "hi", "excludes_0"), z)
                    )
                    for (m, lvl, a, b, K), z in DF.items()
                },
                "summary_lines": lines,
                "reliance": {"|".join(k): z for k, z in DS.items()},
                "score_split_info": {"|".join(k): z for k, z in info.items()},
                "auroc": {
                    "|".join(k): dict(
                        zip(("auroc", "lo", "hi", "n", "positives"), (*z, *TN[k]))
                    )
                    for k, z in AUC.items()
                },
                "margin": {"|".join(k): z for k, z in PC.items()},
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
