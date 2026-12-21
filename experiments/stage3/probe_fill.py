"""Training-free ceiling probes for a feature fill (notes/specs/stage3.md, phase 2). Reports only;
nothing is tuned or selected here.

  python experiments/stage3/probe_fill.py --limit 20 --out smoke     # smoke test (dev limited to 20)
  python experiments/stage3/probe_fill.py                            # full run

Encoders: frozen, occl-mixed-s0/1/2 (the hotel encoder `Hotel`, as phase1_common.load_encoder loads it).
Query sets, as in eval_phase1.py: (a) the 500 held-out photos with their VOC-B hole, mean-colour fill;
(b) dev, 1,000 queries at `medium` and `high`, official hole painted in memory with the mean colour.
Gallery vectors, metric (rank of the first same-hotel photo, top 100: R@1 / R@10 / R@100), fp16
autocast and the paired bootstrap (10,000 resamples, seed 0, same draws) are eval_phase1's.
With --limit only the dev sets are cut (the held-out ranking needs all 500 queries); gates are then
only reported.

`hidden` (196 bools): a 16 px patch is hidden if any of its pixels is in the hole (held-out: the 224 px
hole; dev: the official hole through the resize and crop, nearest). For dev the full-resolution paste
is resized bicubic, so a visible-looking patch at the hole's edge can still carry a little fill colour;
every patch whose pixels differ between the occluded and the clean tensor is therefore hidden too
(the extra patches are counted in the log). That makes "oracle at k = 0" exactly the clean query.

Queries per model:
  plain   normal forward of the mean-filled photo           clean   normal forward of the clean photo
  Probe 1, oracle fill at block k in {0, 4, 8, 12}: the hidden patches' tokens after block k are
          replaced by the encoder's own tokens after block k on the CLEAN photo, then blocks k..12.
    A<k>  blocks 0..k with key_mask = [prefix True, ~hidden] (nobody attends to hidden patches), as in
          stage 2's FeatureInpainter.forward
    B<k>  blocks 0..k with no key mask (the encoder sees the mean-coloured fill, as in training)
  Probe 2, hole ignored, nothing from the clean photo:
    p2a   normal forward, readout averages only the visible patch tokens
    p2b   all 12 blocks blocked as in A, visible-only readout
    p2c   all 12 blocks blocked as in A, the usual average over all patches
          (a query with no visible patch falls back to the normal readout; counted)

Gates (enforced unless --limit): plain and clean ranks of every model on every set equal the ones saved
by eval_phase1 (phase1_eval/phase1/ranks.npz) in 100% of queries. Sanity: A0 / B0 equal the clean
query; with `hidden` all False every variant equals the plain forward of the same photo (fp32: identical
ranks; fp16: vectors within 1e-3, as an all-True key mask uses another attention kernel).

Writes <DATA_ROOT>/stage3/probes/fill/<--out>/{results.csv, ranks.npz, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from eval_phase1 import DTYPE, EVAL_DIR, KS, ci
from hotel_encoder_dev import MASK_T
from phase1_common import (
    DEV,
    GAL,
    GALLERY_RUN,
    GRID,
    IMG_T,
    N_BOOT,
    SEED,
    HeldOutQueries,
    first_hit,
    first_hit_ranks,
    found,
    hidden_patches,
    load_encoder,
    local_path,
    paint,
    splits,
    voc_bank,
)
from phase1_common import OUT as STAGE3_OUT
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MODELS = ("frozen", "occl-mixed-s0", "occl-mixed-s1", "occl-mixed-s2")
OK_ORACLE = (0, 4, 8, 12)
VARIANTS = (
    "plain",
    "clean",
    *(f"A{k}" for k in OK_ORACLE),
    *(f"B{k}" for k in OK_ORACLE),
    "p2a",
    "p2b",
    "p2c",
)
SETS = (("held", ""), ("dev", "medium"), ("dev", "high"))
BS = 100  # as phase1_common.encode
VEC_TOL = 1e-3  # fp16 tolerance on vectors for the "equals" sanity lines


# ---------------------------------------------------------------- queries
class DevMean(Dataset):
    """true_paste photo with exactly the official hole pixels set to the mean colour (full resolution,
    then the eval transform, as eval_phase1.DevQueries), plus the hole through the same resize and crop."""

    def __init__(self, paths, holes):
        self.paths, self.holes = paths, holes

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = np.array(Image.open(self.paths[i]).convert("RGB"))
        hole = np.asarray(Image.open(self.holes[i]).convert("L")) > 127
        assert hole.shape == a.shape[:2], (hole.shape, a.shape)
        h224 = np.asarray(MASK_T(Image.open(self.holes[i]).convert("L"))) > 127
        return (
            IMG_T(Image.fromarray(a)),
            IMG_T(Image.fromarray(paint(a, hole, "mean"))),
            hidden_patches(h224),
        )


def collect(ds, workers, half):
    c, o, h = [], [], []
    for a, b, m in DataLoader(ds, batch_size=50, num_workers=workers):
        c.append(a)
        o.append(b)
        h.append(m)
    c, o, h = torch.cat(c), torch.cat(o), torch.cat(h)
    if half:  # eval_phase1 stores the dev tensors as fp16
        c, o = c.half(), o.half()
    return c, o, h


def with_changed_patches(c, o, h):
    """hidden = hole patches plus every patch whose pixels differ between occluded and clean."""
    diff = (o != c).any(1)  # (N, 224, 224)
    p = diff.reshape(len(c), GRID, 16, GRID, 16).any((2, 4)).reshape(len(c), -1)
    return h | p, int((p & ~h).sum()), int((h & ~p).sum())


# ---------------------------------------------------------------- the probes
def readout_visible(enc, t, hidden):
    """Final tokens -> vector, averaging only the visible patch tokens (per sample); a sample with no
    visible patch gets the normal readout. Same norm / head / normalise as Hotel.readout."""
    bb = enc.backbone
    x = bb.norm(t)[:, enc.npt :].float()
    vis = (~hidden).float()[..., None]
    n = vis.sum(1)
    m = (x * vis).sum(1) / n.clamp(min=1)
    v = F.normalize(enc.head(bb.fc_norm(m)).float(), dim=-1)
    none = (n[:, 0] == 0)[:, None]
    return torch.where(none, enc.readout(t), v), none[:, 0]


def replace(t, oracle, hidden, npt):
    patches = torch.where(hidden[..., None], oracle.to(t.dtype), t[:, npt:])
    return torch.cat([t[:, :npt], patches], 1)


@torch.no_grad()
def variants(enc, clean, occ, hidden):
    """{variant: (B, 512) vectors} for one batch (on the GPU, inside autocast) and the number of
    queries that had no visible patch."""
    npt, nb = enc.npt, len(enc.backbone.blocks)
    B = hidden.shape[0]
    keys = torch.cat([hidden.new_ones(B, npt), ~hidden], 1)
    out = {"plain": enc.vector(occ).float(), "clean": enc.vector(clean).float()}
    # the encoder's own tokens on the clean photo, after block k
    t, rope_c = enc.embed(clean)
    mids, prev = {0: t}, 0
    for k in OK_ORACLE[1:]:
        t = enc.blocks(t, rope_c, prev, k)
        mids[k], prev = t, k
    to, rope = enc.embed(occ)
    for k in OK_ORACLE:
        orac = mids[k][:, npt:]
        ta = replace(enc.blocks(to, rope, 0, k, key_mask=keys), orac, hidden, npt)
        out[f"A{k}"] = enc.readout(enc.blocks(ta, rope, k, nb)).float()
        tb = replace(enc.blocks(to, rope, 0, k), orac, hidden, npt)
        out[f"B{k}"] = enc.readout(enc.blocks(tb, rope, k, nb)).float()
    t_plain = enc.blocks(to, rope, 0, nb)
    t_block = enc.blocks(to, rope, 0, nb, key_mask=keys)
    out["p2a"], none = readout_visible(enc, t_plain, hidden)
    out["p2b"], _ = readout_visible(enc, t_block, hidden)
    out["p2c"] = enc.readout(t_block).float()
    return out, int(none.sum())


def run_all(enc, clean, occ, hidden, dtype=DTYPE):
    """variants over a whole query set -> ({variant: (N, 512) cpu}, number without a visible patch).
    dtype None: plain fp32, no autocast (only for the all-False sanity check)."""
    acc, nvis = {}, 0
    for i in range(0, len(clean), BS):
        c, o = clean[i : i + BS].cuda().float(), occ[i : i + BS].cuda().float()
        with torch.autocast("cuda", dtype, enabled=dtype is not None):
            v, n = variants(enc, c, o, hidden[i : i + BS].cuda())
        nvis += n
        for k, x in v.items():
            assert torch.isfinite(x).all(), f"non-finite vectors in {k}"
            acc.setdefault(k, []).append(x.cpu())
    return {k: torch.cat(v) for k, v in acc.items()}, nvis


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit", type=int, default=0, help="first N dev queries only (smoke test)"
    )
    ap.add_argument(
        "--out",
        default="",
        help="subfolder of <DATA_ROOT>/stage3/probes/fill (default: none)",
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    print(f"models {list(MODELS)}; GPU {gpu}; fp16 autocast", flush=True)
    prev = np.load(EVAL_DIR / "phase1" / "ranks.npz")

    # ---- queries
    t0 = time.time()
    _, _, val = splits()
    paths = val[val["query"]].path.to_numpy()
    held_gal = torch.from_numpy(np.load(GAL)).float()
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        g_hotel = np.array([int(r["hotel_id"]) for r in csv.DictReader(f)])
    gvec = torch.from_numpy(
        np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")
    ).cuda()
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    if args.limit:
        dev = dev[: args.limit]
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    n_dev = len(dev)
    qs, stats = {}, {}
    qs[("held", "")] = collect(
        HeldOutQueries(paths, voc_bank("b"), "mean"), args.workers, False
    )
    for lvl in ("medium", "high"):
        with open(DEV / "queries" / "true_paste" / lvl / "manifest.csv") as f:
            m = {r["image_id"]: r for r in csv.DictReader(f)}
        qs[("dev", lvl)] = collect(
            DevMean([m[i]["path"] for i in q_ids], [m[i]["hole"] for i in q_ids]),
            args.workers,
            True,
        )
    for key, (c, o, h) in list(qs.items()):
        h2, extra, lost = with_changed_patches(c, o, h)
        qs[key] = (c, o, h2)
        stats[key] = {
            "n": len(c),
            "mean_hidden_patches": round(float(h2.sum(1).float().mean()), 2),
            "mean_hole_patches": round(float(h.sum(1).float().mean()), 2),
            "extra_patches_changed_outside_hole": extra,
            "hole_patches_with_no_changed_pixel": lost,
        }
        print(
            f"set {key[0]} {key[1]:<7} n={len(c)}: hidden patches mean {stats[key]['mean_hidden_patches']} of {GRID * GRID} "
            f"(hole alone {stats[key]['mean_hole_patches']}); patches changed outside the hole made hidden: {extra}; "
            f"hole patches with no changed pixel (kept hidden): {lost}",
            flush=True,
        )
    print(f"queries built, {time.time() - t0:.0f} s", flush=True)

    def rank(key, v):
        if key[0] == "held":
            return first_hit(v, val, held_gal)
        return first_hit_ranks(v, gvec, q_hotel, g_hotel)

    def saved(model, key, q):
        return prev[f"{model}|{key[0]}|{key[1]}|{q}"][: len(qs[key][0])]

    ranks, nonvis, sanity = {}, {}, []  # ranks[(model, set, level, variant)]
    gate_ok = True
    for name in MODELS:
        t0 = time.time()
        vec, _ = load_encoder(name)
        enc = vec.__self__
        assert type(enc).__name__ == "Hotel"
        for key, (c, o, h) in qs.items():
            v, nv = run_all(enc, c, o, h)
            nonvis[(name, *key)] = nv
            for var, x in v.items():
                ranks[(name, *key, var)] = rank(key, x)
            # gate: plain / clean reproduce the saved ranks
            for var, q in (("plain", "mean"), ("clean", "clean")):
                same = 100 * float(
                    (ranks[(name, *key, var)] == saved(name, key, q)).mean()
                )
                ok = same == 100.0
                gate_ok &= ok
                print(
                    f"GATE {name:<14} {key[0]} {key[1]:<7} {var:<5} ranks identical to eval_phase1 in {same:.1f}% -> {'OK' if ok else 'FAIL'}",
                    flush=True,
                )
            # sanity: k = 0 equals the clean query
            for var in ("A0", "B0"):
                same = 100 * float(
                    (ranks[(name, *key, var)] == ranks[(name, *key, "clean")]).mean()
                )
                dv = float((v[var] - v["clean"]).abs().max())
                ok = same == 100.0 and dv <= VEC_TOL
                sanity.append(ok)
                print(
                    f"SANITY {name:<14} {key[0]} {key[1]:<7} {var} = clean query: ranks identical in {same:.1f}%, max |dv| {dv:.2e} -> {'OK' if ok else 'FAIL'}",
                    flush=True,
                )
            # visible-patch-less queries
            print(
                f"NOVISIBLE {name:<14} {key[0]} {key[1]:<7} queries with no visible patch: {nv}",
                flush=True,
            )
        # sanity: nothing hidden -> every variant equals the plain forward (clean photos, held-out and dev high).
        # An all-True key mask makes attention use another GPU kernel than no mask, so under fp16 the vectors
        # differ by rounding noise (~4e-4) that can swap near-tied gallery photos: there the vectors must agree
        # within VEC_TOL (rank agreement is only printed); in fp32 the ranks must be identical.
        for key in (("held", ""), ("dev", "high")):
            c = qs[key][0]
            zero = torch.zeros(len(c), GRID * GRID, dtype=torch.bool)
            for dt, tag in ((DTYPE, "fp16"), (None, "fp32")):
                v, _ = run_all(enc, c, c, zero, dt)
                worst, bad, rk_same = 0.0, [], 1.0
                rp = rank(key, v["plain"])
                for var in VARIANTS[2:]:
                    same = float((rank(key, v[var]) == rp).mean())
                    dv = float((v[var] - v["plain"]).abs().max())
                    worst, rk_same = max(worst, dv), min(rk_same, same)
                    if dv > (VEC_TOL if dt else 1e-4) or (dt is None and same != 1.0):
                        bad.append(f"{var} ({100 * same:.1f}%, {dv:.1e})")
                ok = not bad
                sanity.append(ok)
                print(
                    f"SANITY {name:<14} {key[0]} {key[1]:<7} {tag} hidden all False: all {len(VARIANTS) - 2} variants equal the plain forward, "
                    f"max |dv| {worst:.2e}, lowest rank agreement {100 * rk_same:.1f}% -> {'OK' if ok else 'FAIL ' + ', '.join(bad)}",
                    flush=True,
                )
        print(f"{name} scored, {time.time() - t0:.0f} s", flush=True)
        del vec, enc
        torch.cuda.empty_cache()
    if not args.limit and not gate_ok:
        raise SystemExit("GATE FAILED: nothing reported")
    if not args.limit and not all(sanity):
        raise SystemExit("SANITY CHECK FAILED: nothing reported")

    # ---- tables
    rng = np.random.default_rng(SEED)
    n_held = len(qs[("held", "")][0])
    boot = {
        "held": rng.integers(0, n_held, size=(N_BOOT, n_held)),
        "dev": rng.integers(0, n_dev, size=(N_BOOT, n_dev)),
    }
    rows = []

    def add(model, st, lvl, var, metric, value, lo="", hi=""):
        rows.append(
            {
                "model": model,
                "set": st,
                "level": lvl,
                "variant": var,
                "metric": metric,
                "value": value,
                "lo": lo,
                "hi": hi,
            }
        )

    cell = {}  # (model, set, level, variant) -> {metric: value}
    for (name, st, lvl, var), rk in ranks.items():
        c = cell.setdefault((name, st, lvl, var), {})
        for k in KS:
            c[f"R@{k}"] = round(100 * found(rk, k).mean(), 1)
            add(name, st, lvl, var, f"R@{k}", c[f"R@{k}"])
        if var != "plain":
            d = found(rk, 10) - found(ranks[(name, st, lvl, "plain")], 10)
            c["dR10"], c["lo"], c["hi"] = ci(d, boot[st])
            add(name, st, lvl, var, "R@10 minus plain", c["dR10"], c["lo"], c["hi"])

    seeds = [m for m in MODELS if re.fullmatch(r"occl-mixed-s\d+", m)]
    agg = {}  # (set, level, variant) -> {metric: (mean, std)}
    for st, lvl in SETS:
        for var in VARIANTS:
            d = {}
            for metric in ("R@1", "R@10", "R@100", "dR10"):
                if metric == "dR10" and var == "plain":
                    continue
                x = np.array([cell[(m, st, lvl, var)][metric] for m in seeds], float)
                d[metric] = (round(float(x.mean()), 2), round(float(x.std(ddof=1)), 2))
                add("occl-mixed:mean", st, lvl, var, metric, d[metric][0])
                add("occl-mixed:std", st, lvl, var, metric, d[metric][1])
            agg[(st, lvl, var)] = d

    def title(st, lvl):
        return (
            "held-out 500, VOC-B holes, mean fill"
            if st == "held"
            else f"dev {n_dev}, {lvl}, official holes, mean fill"
        )

    print(
        "\n==== per model: R@1 / R@10 / R@100 and R@10 minus the plain hole query [95% paired bootstrap]"
    )
    for st, lvl in SETS:
        print(f"-- {title(st, lvl)}")
        for name in MODELS:
            print(f"  {name}")
            for var in VARIANTS:
                c = cell[(name, st, lvl, var)]
                diff = (
                    ""
                    if var == "plain"
                    else f"   dR@10 {c['dR10']:+5.1f} [{c['lo']:+5.1f}, {c['hi']:+5.1f}]"
                )
                print(
                    f"    {var:<6}{c['R@1']:5.1f} /{c['R@10']:5.1f} /{c['R@100']:5.1f}{diff}"
                )

    print(
        f"\n==== mean +- std over the {len(seeds)} occl-mixed seeds (std with ddof 1)"
    )
    print(
        f"     frozen encoder (reference) is in the per-model tables above; hidden patches below are of {GRID * GRID}"
    )
    for st, lvl in SETS:
        print(
            f"-- {title(st, lvl)}; mean hidden patches {stats[(st, lvl)]['mean_hidden_patches']}"
        )
        print(
            f"    {'variant':<7}{'R@1':>14}{'R@10':>14}{'R@100':>14}{'R@10 - plain':>18}"
        )
        for var in VARIANTS:
            d = agg[(st, lvl, var)]
            f = lambda m, d=d: f"{d[m][0]:6.1f} +-{d[m][1]:4.1f}"
            dd = "" if var == "plain" else f"{d['dR10'][0]:+7.1f} +-{d['dR10'][1]:4.1f}"
            print(f"    {var:<7}{f('R@1'):>14}{f('R@10'):>14}{f('R@100'):>14}{dd:>18}")
    print(
        "\nqueries with no visible patch (fell back to the normal readout in p2a / p2b):"
    )
    for k, v in nonvis.items():
        if v:
            print(f"  {k}: {v}")
    print(f"  total over all models and sets: {sum(nonvis.values())}")

    out = STAGE3_OUT / "probes" / "fill" / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "ranks.npz", **{"|".join(k): v for k, v in ranks.items()})
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": list(MODELS),
                "variants": list(VARIANTS),
                "gpu": gpu,
                "precision": "fp16 autocast",
                "n_held": n_held,
                "n_dev": n_dev,
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "gates_ok": bool(gate_ok),
                "sanity_ok": bool(all(sanity)),
                "hidden_patches": {f"{k[0]}|{k[1]}": v for k, v in stats.items()},
                "no_visible_patch_queries": {"|".join(k): v for k, v in nonvis.items()},
                "seed_mean_std": {
                    f"{st}|{lvl}|{var}": {m: list(x) for m, x in d.items()}
                    for (st, lvl, var), d in agg.items()
                },
            },
            indent=1,
        )
    )
    print(f"wrote {out}")
    print("PROBE FILL DONE", flush=True)


if __name__ == "__main__":
    main()
