"""CPU analyses of saved dev-split embeddings: several FLUX fills per query, and combined rankings.

  seeds  (run s1-04) FLUX fills with seeds 0-4 of the 1,000 `high` dev queries.
         - each seed alone: how much does one fill's result depend on the seed?
         - the mean of the 5 fills' vectors (re-normalized): does it beat a single fill?
         - disagreement between fills (mean pairwise cosine of their vectors) against whether
           the seed-0 fill finds the hotel, next to the official mask area as a baseline predictor.
  fuse   (run s1-05) FLUX-filled query (normal vector) combined with the black-mask query under
         visible-token encoding (pooled), per query. Two rules, both fixed before looking:
         - mean: average of the two cosine similarities to each gallery photo
         - rrf: reciprocal-rank fusion, score = 1/(60 + rank_a) + 1/(60 + rank_b)

Inputs (written by mask_methods_dev.py --save-embeddings and hotel_encoder_dev.py):
  dinov2       <DATA_ROOT>/stage1/<emb_run>/q_<level>_<qtype>.npz, gallery in s1-01/
  dinov3_h50k  <DATA_ROOT>/stage1/<emb_run>/dinov3_h50k/q_..., gallery in s1-03/dinov3_h50k/
  dinov3       likewise
Metric and paired bootstrap as in mask_methods_dev.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT, local_path

S = DATA_ROOT / "stage1"
KS = (1, 10, 100)
N_BOOT, SEED = 10_000, 0
SEEDS = ("flux_fill", "flux_fill_s1", "flux_fill_s2", "flux_fill_s3", "flux_fill_s4")
# per encoder: where its gallery is, and (query setting, gallery file) for each readout
ENC = {
    "dinov2": {
        "sub": "", "gdir": S / "s1-01",
        "fill": ("cls", "cls"), "vis": ("pool_visible", "pool"), "vt": ("vt_pool", "pool"),
    },
    "dinov3_h50k": {
        "sub": "dinov3_h50k", "gdir": S / "s1-03" / "dinov3_h50k",
        "fill": ("normal", "normal"), "vis": ("pool_visible", "normal"), "vt": ("vt_normal", "normal"),
    },
    "dinov3": {
        "sub": "dinov3", "gdir": S / "s1-03" / "dinov3",
        "fill": ("normal", "normal"), "vis": ("pool_visible", "normal"), "vt": ("vt_normal", "normal"),
    },
}


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Data:
    def __init__(self):
        with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
            self.g_hotel = np.array([int(r["hotel_id"]) for r in csv.DictReader(f)])
        with open(DATA_ROOT / "dev" / "dev_1k.csv") as f:
            dev = list(csv.DictReader(f))
        self.q_ids = np.array([r["image_id"] for r in dev])
        self.q_hotel = np.array([int(r["hotel_id"]) for r in dev])
        self.area = {lvl: np.array([float(r[f"{lvl}_area"]) for r in dev]) for lvl in ("low", "medium", "high")}
        self.boot = np.random.default_rng(SEED).integers(0, len(dev), size=(N_BOOT, len(dev)))
        self._g = {}

    def gallery(self, enc, gname):
        key = (enc, gname)
        if key not in self._g:
            self._g[key] = np.load(ENC[enc]["gdir"] / f"gallery_{gname}.npy").astype(np.float32)
        return self._g[key]

    def query(self, enc, run, lvl, qt, setting):
        z = np.load(S / run / ENC[enc]["sub"] / f"q_{lvl}_{qt}.npz")
        assert (z["image_ids"].astype(str) == self.q_ids).all()
        return z[setting].astype(np.float32)

    def ranks_from_scores(self, sc):
        top = np.argpartition(-sc, 100, axis=1)[:, :100]
        order = np.take_along_axis(-sc, top, 1).argsort(1)
        top = np.take_along_axis(top, order, 1)
        hits = self.g_hotel[top] == self.q_hotel[:, None]
        return np.where(hits.any(1), hits.argmax(1) + 1, 0)

    def recall(self, r):
        return {f"R@{k}": round(100 * found(r, k).mean(), 1) for k in KS}

    def diff(self, r, ref, k=10):
        d = found(r, k) - found(ref, k)
        lo, hi = np.percentile(d[self.boot].mean(1) * 100, [2.5, 97.5])
        return {"diff": round(100 * d.mean(), 1), "ci": f"[{lo:+.1f}, {hi:+.1f}]"}


def found(r, k):
    return ((r > 0) & (r <= k)).astype(float)


def full_ranks(sc):
    """Rank (1 = best) of every gallery photo, per query."""
    order = np.argsort(-sc, axis=1)
    rk = np.empty_like(order)
    rk[np.arange(sc.shape[0])[:, None], order] = np.arange(1, sc.shape[1] + 1)
    return rk


def auroc(score, positive):
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    rk = allv.argsort().argsort().astype(float)
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=rk)
    rk = (sums / cnt)[inv]
    return float((rk[: len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


def seeds(d: Data, run: str, encoders) -> dict:
    out = {}
    for enc in encoders:
        cfg, res = ENC[enc], {}
        for readout in ("fill", "vis"):
            setting, gname = cfg[readout]
            g = d.gallery(enc, gname)
            V = np.stack([norm(d.query(enc, run, "high", qt, setting)) for qt in SEEDS])
            per = [d.ranks_from_scores(v @ g.T) for v in V]
            per_r = [d.recall(r) for r in per]
            mean_v = norm(V.mean(0))
            r_mean = d.ranks_from_scores(mean_v @ g.T)
            res[readout] = {
                "setting": setting,
                "per_seed": per_r,
                "seed_range": {
                    k: [min(p[k] for p in per_r), max(p[k] for p in per_r),
                        round(float(np.mean([p[k] for p in per_r])), 2)]
                    for k in per_r[0]
                },
                "mean_of_5": d.recall(r_mean),
                "mean_of_5_vs_seed0": d.diff(r_mean, per[0]),
                "found10_any_seed": round(100 * np.max([found(r, 10) for r in per], 0).mean(), 1),
                "found10_all_seeds": round(100 * np.min([found(r, 10) for r in per], 0).mean(), 1),
            }
            if readout == "fill":
                C = np.einsum("snd,tnd->nst", V, V)
                iu = np.triu_indices(len(SEEDS), 1)
                agree = C[:, iu[0], iu[1]].mean(1)
                f10 = found(per[0], 10).astype(bool)
                q = np.quantile(agree, [0.25, 0.5, 0.75])
                bins = np.digitize(agree, q)
                res["disagreement"] = {
                    "mean_pairwise_cos": round(float(agree.mean()), 3),
                    "auroc_low_agreement_predicts_miss": round(auroc(-agree, ~f10), 3),
                    "auroc_mask_area_predicts_miss": round(auroc(d.area["high"], ~f10), 3),
                    "spearman_agreement_vs_area": round(
                        float(np.corrcoef(agree.argsort().argsort(), d.area["high"].argsort().argsort())[0, 1]), 3
                    ),
                    "R@10_by_agreement_quartile_low_to_high": [
                        round(100 * f10[bins == b].mean(), 1) for b in range(4)
                    ],
                }
        black = d.ranks_from_scores(
            norm(d.query(enc, run, "high", "black", cfg["fill"][0])) @ d.gallery(enc, cfg["fill"][1]).T
        )
        vt = d.ranks_from_scores(
            norm(d.query(enc, run, "high", "black", cfg["vt"][0])) @ d.gallery(enc, cfg["vt"][1]).T
        )
        res["black_fill_readout"] = d.recall(black)
        res["black_visible_token"] = d.recall(vt)
        out[enc] = res
    return out


def fuse(d: Data, runs: dict, levels) -> dict:
    out = {}
    for enc, run in runs.items():
        cfg = ENC[enc]
        for lvl in levels:
            sa = norm(d.query(enc, run, lvl, "flux_fill", cfg["fill"][0])) @ d.gallery(enc, cfg["fill"][1]).T
            sb = norm(d.query(enc, run, lvl, "black", cfg["vt"][0])) @ d.gallery(enc, cfg["vt"][1]).T
            ra, rb = d.ranks_from_scores(sa), d.ranks_from_scores(sb)
            rows = {"flux": ra, "visible_token": rb, "mean": d.ranks_from_scores((sa + sb) / 2)}
            rows["rrf"] = d.ranks_from_scores(1 / (60 + full_ranks(sa)) + 1 / (60 + full_ranks(sb)))
            fa, fb = found(ra, 10).astype(bool), found(rb, 10).astype(bool)
            out[f"{enc}|{lvl}"] = {
                "only_flux_finds": int((fa & ~fb).sum()),
                "only_visible_token_finds": int((fb & ~fa).sum()),
                "both_miss": int((~fa & ~fb).sum()),
                **{
                    name: {**d.recall(r), "vs_flux": d.diff(r, ra), "vs_visible_token": d.diff(r, rb)}
                    for name, r in rows.items()
                },
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seeds", "fuse"])
    ap.add_argument("--dinov2-run", default="s1-04-dinov2")
    ap.add_argument("--dinov3-run", default="s1-04")
    ap.add_argument("--levels", default="low,medium,high")
    ap.add_argument("--out", required=True, help="run name for the output folder")
    args = ap.parse_args()
    d = Data()
    runs = {"dinov2": args.dinov2_run, "dinov3_h50k": args.dinov3_run, "dinov3": args.dinov3_run}
    if args.cmd == "seeds":
        res = {}
        for enc, run in runs.items():
            res.update(seeds(d, run, [enc]))
    else:
        res = fuse(d, runs, args.levels.split(","))
    out = S / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.cmd}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
