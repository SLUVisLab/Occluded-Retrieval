"""Visible-token encoding on plain DINOv2: drop the patches under the mask before the ViT.

Stage-1 question Q1 asks whether training-free mask methods compete with text steering.
This checks the simplest one on public data (PASCAL VOC 2x2 mosaics, one tile hidden)
before it touches hotels:

1. Exactness: dropping no tokens must reproduce the normal forward pass.
2. Contamination: how much a filled hole changes the features of the *visible* patches
   (black, white and mean-colour fills), compared with dropping the hole's tokens.
3. A small retrieval proxy: each query is a mosaic with one tile hidden; the gallery holds
   all 363 mosaics with their tiles rearranged (same four photos, different positions), so
   a match needs the content, not identical pixels. Reported for [CLS] and for mean-pooled
   visible patches (mask-aware pooling).

Writes <DATA_ROOT>/stage0/visible_tokens/summary.json.
"""

from __future__ import annotations

import json

import numpy as np
import timm
import torch
import torch.nn.functional as F
from common import OUT_ROOT, select_device
from mosaic_fig6 import GRID, TILE, build_mosaics
from timm.data import resolve_data_config

MODEL = "vit_base_patch14_dinov2.lvd142m"
RES = 336
OUT = OUT_ROOT / "visible_tokens"
TILE_PATCHES = TILE // 14  # 12
# Gallery layout: tile at position k moves to position REARRANGE[k].
REARRANGE = [1, 3, 0, 2]


def tile_patch_ids(k: int) -> np.ndarray:
    r, c = divmod(k, 2)
    rows = np.arange(r * TILE_PATCHES, (r + 1) * TILE_PATCHES)
    cols = np.arange(c * TILE_PATCHES, (c + 1) * TILE_PATCHES)
    return (rows[:, None] * GRID + cols[None, :]).ravel()


def rearrange(img: np.ndarray) -> np.ndarray:
    out = np.empty_like(img)
    for k in range(4):
        r, c = divmod(k, 2)
        r2, c2 = divmod(REARRANGE[k], 2)
        out[r2 * TILE : (r2 + 1) * TILE, c2 * TILE : (c2 + 1) * TILE] = img[
            r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE
        ]
    return out


class Encoder:
    def __init__(self, device):
        self.model = timm.create_model(MODEL, pretrained=True, img_size=RES).eval()
        self.model.to(device)
        cfg = resolve_data_config({}, model=self.model)
        self.mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
        self.mean_rgb = np.round(np.array(cfg["mean"]) * 255).astype(np.uint8)
        self.device = device
        assert self.model.num_prefix_tokens == 1, "expected no register tokens"

    def to_tensor(self, imgs: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        return (x - self.mean) / self.std

    @torch.no_grad()
    def tokens(self, imgs: np.ndarray, keep: np.ndarray | None = None) -> torch.Tensor:
        """Final-layer tokens [CLS, patches...]. `keep` = patch indices to keep (others dropped)."""
        m = self.model
        x = m.patch_embed(self.to_tensor(imgs))
        x = m._pos_embed(x)  # adds position embeddings and prepends [CLS]
        if keep is not None:
            idx = torch.as_tensor(np.concatenate([[0], keep + 1]), device=self.device)
            x = x[:, idx]
        x = m.norm_pre(x)
        x = m.blocks(x)
        return m.norm(x).float()


def cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=-1)


def recall_at_1(queries: torch.Tensor, gallery: torch.Tensor) -> tuple[float, float]:
    q, g = F.normalize(queries, dim=-1), F.normalize(gallery, dim=-1)
    sims = q @ g.T
    correct = sims.diag()
    rank = (sims > correct[:, None]).sum(1) + 1
    return float((rank == 1).float().mean() * 100), float(rank.float().mean())


def main() -> None:
    device = select_device()
    enc = Encoder(device)
    mosaics = build_mosaics()
    n = len(mosaics)
    all_ids = np.arange(GRID * GRID)

    # 1. Exactness check on a few mosaics.
    sample = np.stack([m["image"] for m in mosaics[:8]])
    full = enc.tokens(sample)
    same = enc.tokens(sample, keep=all_ids)
    exact_max_abs = float((full - same).abs().max())

    results = {k: [] for k in ("clean", "black", "white", "mean", "drop")}
    contamination = {k: [] for k in ("black", "white", "mean", "drop")}
    q_cls = {k: [] for k in ("clean", "black", "white", "mean", "drop")}
    q_pool = {k: [] for k in ("clean", "black", "white", "mean", "drop")}
    g_cls, g_pool = [], []

    for m in mosaics:
        hide = m["index"] % 4
        hidden = tile_patch_ids(hide)
        visible = np.setdiff1d(all_ids, hidden)
        r, c = divmod(hide, 2)
        ys, xs = slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE)

        img = m["image"]
        variants = {"clean": img}
        for name, colour in (
            ("black", np.zeros(3, np.uint8)),
            ("white", np.full(3, 255, np.uint8)),
            ("mean", enc.mean_rgb),
        ):
            v = img.copy()
            v[ys, xs] = colour
            variants[name] = v

        batch = np.stack([variants[k] for k in ("clean", "black", "white", "mean")])
        toks = enc.tokens(batch)
        clean_tok = toks[0]
        dropped = enc.tokens(img[None], keep=visible)[0]  # [CLS] + visible patches

        for i, name in enumerate(("clean", "black", "white", "mean")):
            results[name].append(float(cos(toks[i, 0], clean_tok[0])))
            q_cls[name].append(toks[i, 0])
            q_pool[name].append(toks[i, 1:][visible].mean(0))
            if name != "clean":
                contamination[name].append(
                    float(cos(toks[i, 1:][visible], clean_tok[1:][visible]).mean())
                )
        results["drop"].append(float(cos(dropped[0], clean_tok[0])))
        contamination["drop"].append(
            float(cos(dropped[1:], clean_tok[1:][visible]).mean())
        )
        q_cls["drop"].append(dropped[0])
        q_pool["drop"].append(dropped[1:].mean(0))

        g = enc.tokens(rearrange(img)[None])[0]
        g_cls.append(g[0])
        g_pool.append(g[1:].mean(0))

    g_cls_t, g_pool_t = torch.stack(g_cls), torch.stack(g_pool)
    retrieval = {}
    for name, cls_vectors in q_cls.items():
        r1, mr = recall_at_1(torch.stack(cls_vectors), g_cls_t)
        p1, pr = recall_at_1(torch.stack(q_pool[name]), g_pool_t)
        retrieval[name] = {
            "cls_R@1": round(r1, 1),
            "cls_mean_rank": round(mr, 2),
            "visible_pool_R@1": round(p1, 1),
            "visible_pool_mean_rank": round(pr, 2),
        }

    summary = {
        "model": MODEL,
        "resolution": RES,
        "mosaics": n,
        "hidden_fraction": 0.25,
        "exactness_max_abs_diff_no_tokens_dropped": exact_max_abs,
        "cls_cosine_to_clean": {
            k: round(float(np.mean(v)), 4) for k, v in results.items()
        },
        "visible_patch_cosine_to_clean": {
            k: round(float(np.mean(v)), 4) for k, v in contamination.items()
        },
        "retrieval_rearranged_gallery": retrieval,
        "gallery_note": "gallery = the same 4 photos per mosaic in rearranged positions, 363 items",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
