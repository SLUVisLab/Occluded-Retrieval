"""Plain DINOv2 with and without the mask, on the dev split (runs s1-01, s1-02).

Query types (default true_paste, black, white; s1-02 adds flux_fill). Settings, all without
a prompt:
- cls: the final [CLS] token, the normal retrieval vector
- pool_all: mean of all final patch tokens (the pooling baseline, hole included)
- pool_visible: mean of the final patch tokens the hole does not touch (mask-aware pooling)
- vt_cls / vt_pool: visible-token encoding, hidden patches removed before the encoder

For a filled query, "visible" means the real pixels: the filled hole is left out.

A patch counts as hidden if any of its pixels is in the dilated hole. Photos are squashed to
336 x 336 (no crop), masks resized with nearest neighbour. Gallery vectors are cls for the
[CLS] settings and pool_all for the pooled settings.

Scoring follows the baselines author's port of the Hotels-50K metric: the rank of the first gallery photo
from the query's hotel, within the top 100. Paired bootstrap (10,000 resamples) against the
black-mask [CLS] query at the same level.

Writes <DATA_ROOT>/stage1/<run>/{results.csv, summary.json, ranks.npz}; gallery vectors are
cached in <DATA_ROOT>/stage1/s1-01/. --save-embeddings also writes the query vectors
(q_<level>_<qtype>.npz), used by s1-04. With flux_fill among the query types, every row is also
compared against the FLUX-filled [CLS] query.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from timm.data import resolve_data_config
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT, local_path

MODEL = "vit_base_patch14_dinov2.lvd142m"
RES, PATCH = 336, 14
GRID = RES // PATCH
LEVELS = ("low", "medium", "high")
QTYPES = ("true_paste", "black", "white")
KS = (1, 10, 100)
N_BOOT, SEED = 10_000, 0
DEV = DATA_ROOT / "dev"
GALLERY_DIR = DATA_ROOT / "stage1" / "s1-01"


class Photos(Dataset):
    def __init__(self, paths, holes=None):
        self.paths, self.holes = paths, holes

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB").resize((RES, RES), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)
        if self.holes is None:
            return x, torch.zeros(GRID * GRID, dtype=torch.bool)
        h = Image.open(self.holes[i]).convert("L").resize((RES, RES), Image.NEAREST)
        h = np.asarray(h) > 127
        hidden = h.reshape(GRID, PATCH, GRID, PATCH).any(axis=(1, 3)).ravel()
        return x, torch.from_numpy(hidden)


class Encoder:
    def __init__(self, device):
        self.m = (
            timm.create_model(MODEL, pretrained=True, img_size=RES).eval().to(device)
        )
        assert self.m.num_prefix_tokens == 1
        cfg = resolve_data_config({}, model=self.m)
        self.mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
        self.device = device

    @torch.no_grad()
    def tokens(self, x_uint8, keep=None):
        x = (x_uint8.to(self.device).float() / 255 - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16):
            m = self.m
            t = m._pos_embed(m.patch_embed(x))
            if keep is not None:
                t = t[
                    :,
                    torch.cat(
                        [torch.zeros(1, dtype=torch.long, device=t.device), keep + 1]
                    ),
                ]
            t = m.norm(m.blocks(m.norm_pre(t)))
        return t.float()


def l2(x):
    return F.normalize(x, dim=-1)


def encode_gallery(enc, paths):
    cls, pool = [], []
    dl = DataLoader(Photos(paths), batch_size=128, num_workers=16)
    for i, (x, _) in enumerate(dl):
        t = enc.tokens(x)
        cls.append(l2(t[:, 0]).half().cpu())
        pool.append(l2(t[:, 1:].mean(1)).half().cpu())
        if i % 40 == 0:
            print(f"  gallery {i * 128}/{len(paths)}", flush=True)
    return torch.cat(cls), torch.cat(pool)


def encode_queries(enc, paths, holes):
    out = {k: [] for k in ("cls", "pool_all", "pool_visible", "vt_cls", "vt_pool")}
    hidden_frac = []
    dl = DataLoader(Photos(paths, holes), batch_size=64, num_workers=16)
    for x, hidden in dl:
        t = enc.tokens(x)
        out["cls"].append(l2(t[:, 0]))
        out["pool_all"].append(l2(t[:, 1:].mean(1)))
        vis = (~hidden).to(t.device).float()
        out["pool_visible"].append(
            l2((t[:, 1:] * vis[..., None]).sum(1) / vis.sum(1, keepdim=True))
        )
        for j in range(
            x.shape[0]
        ):  # visible-token encoding: different length per image
            keep = torch.nonzero(~hidden[j]).squeeze(1).to(enc.device)
            tj = enc.tokens(x[j : j + 1], keep=keep)[0]
            out["vt_cls"].append(l2(tj[0])[None])
            out["vt_pool"].append(l2(tj[1:].mean(0))[None])
        hidden_frac.append(hidden.float().mean(1))
    return {k: torch.cat(v) for k, v in out.items()}, torch.cat(hidden_frac)


def first_hit_ranks(q, g, q_hotel, g_hotel):
    sims = q.to(g.device).half() @ g.T
    top = sims.topk(100, dim=1).indices.cpu().numpy()
    hits = g_hotel[top] == q_hotel[:, None]
    return np.where(hits.any(1), hits.argmax(1) + 1, 0)


def found(r, k):
    return ((r > 0) & (r <= k)).astype(float)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steervit_stage0"))
    from common import select_device

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="s1-01")
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--qtypes", default=",".join(QTYPES))
    ap.add_argument(
        "--save-embeddings",
        action="store_true",
        help="also write q_<level>_<qtype>.npz (query vectors per setting)",
    )
    args = ap.parse_args()
    levels, qtypes = args.levels.split(","), args.qtypes.split(",")
    assert "black" in qtypes, "black is the reference"
    out = DATA_ROOT / "stage1" / args.run
    out.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)

    device = select_device()
    enc = Encoder(device)

    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
    gc, gp = GALLERY_DIR / "gallery_cls.npy", GALLERY_DIR / "gallery_pool.npy"
    t0 = time.time()
    if gc.exists() and gp.exists():
        g_cls, g_pool = torch.from_numpy(np.load(gc)), torch.from_numpy(np.load(gp))
    else:
        g_cls, g_pool = encode_gallery(enc, [r["path"] for r in gal])
        np.save(gc, g_cls.numpy())
        np.save(gp, g_pool.numpy())
    print(f"gallery: {len(gal)} photos, {time.time() - t0:.0f} s")
    g_cls, g_pool = g_cls.to(device), g_pool.to(device)

    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]

    ranks, hidden_share = {}, {}
    for lvl in levels:
        for qt in qtypes:
            with open(DEV / "queries" / qt / lvl / "manifest.csv") as f:
                m = {r["image_id"]: r for r in csv.DictReader(f)}
            vecs, hf = encode_queries(
                enc, [m[i]["path"] for i in q_ids], [m[i]["hole"] for i in q_ids]
            )
            hidden_share[lvl] = float(hf.mean())
            if args.save_embeddings:
                np.savez(
                    out / f"q_{lvl}_{qt}.npz",
                    image_ids=np.array(q_ids),
                    **{k: v.half().cpu().numpy() for k, v in vecs.items()},
                )
            for setting, v in vecs.items():
                g = g_cls if setting in ("cls", "vt_cls") else g_pool
                ranks[(lvl, qt, setting)] = first_hit_ranks(v, g, q_hotel, g_hotel)
            print(f"{lvl}/{qt} done", flush=True)

    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(dev), size=(N_BOOT, len(dev)))
    rows = []
    refs = [("black_cls", "black")] + (
        [("flux_cls", "flux_fill")] if "flux_fill" in qtypes else []
    )
    for (lvl, qt, setting), r in ranks.items():
        row = {"level": lvl, "query": qt, "setting": setting}
        for k in KS:
            row[f"R@{k}"] = round(100 * found(r, k).mean(), 1)
        for name, ref_qt in refs:
            ref = ranks[(lvl, ref_qt, "cls")]
            for k in KS:
                d = found(r, k) - found(ref, k)
                lo, hi = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
                row[f"vs_{name}@{k}"] = round(100 * d.mean(), 1)
                row[f"ci_{name}@{k}"] = f"[{lo:+.1f}, {hi:+.1f}]"
        rows.append(row)
    np.savez(
        out / "ranks.npz",
        image_ids=np.array(q_ids),
        **{"|".join(key): r for key, r in ranks.items()},
    )
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(
        json.dumps({"hidden_patch_share": hidden_share, "rows": rows}, indent=2)
    )
    print(
        "\nhidden patch share (any rule):",
        {k: round(v, 3) for k, v in hidden_share.items()},
    )
    for lvl in levels:
        head = "   R@10 vs black [CLS]"
        if len(refs) > 1:
            head += "      R@10 vs FLUX [CLS]"
        print(f"\n{lvl}:  query/setting               R@1   R@10  R@100{head}")
        for r in rows:
            if r["level"] == lvl:
                line = (
                    f"  {r['query']:<11} {r['setting']:<13} {r['R@1']:5.1f} {r['R@10']:6.1f}"
                    f" {r['R@100']:6.1f}"
                )
                for name, _ in refs:
                    line += f"   {r[f'vs_{name}@10']:+5.1f} {r[f'ci_{name}@10']}"
                print(line)


if __name__ == "__main__":
    main()
