"""Stage 0, step 2: reproduce SteerViT Fig. 6 (MOSAIC PR-AUC: DINOv2 14.3, SteerViT 50.2).

Checks that our [CLS]-attention measurement matches the paper before pointing it at hotels.

Protocol (paper, Sec. 4.2 / App. B.2, where stated): 363 2x2 mosaics of PASCAL VOC images,
each padded to 1:1; prompt = an object class; ground truth = that class's segmentation over the
mosaic's patch grid, across all four tiles; heatmap = final-block [CLS]-to-patch attention;
score = PR-AUC per (mosaic, class).

Not stated in the paper, chosen here (all reported as variants where it matters):
  * VOC2012 segmentation val (1,449 images), shuffled with a fixed seed and taken in groups
    of four (363 mosaics; the last reuses the first images to fill four tiles).
  * each image centre-padded with black to a square, resized to 168 px; mosaic 336 x 336.
  * prompt = plain class name ("potted plant", "dining table", "tv monitor", ...).
  * heads averaged; sink suppression on (SteerViT's API default) or off.
  * a patch is positive if >= 50% of its pixels are the class ("half") or any are ("any").
  * PR-AUC as average precision (sklearn) or trapezoidal area under the PR curve.

Usage: python experiments/steervit_stage0/mosaic_fig6.py
Outputs: /data/projects/occluded-retrieval/stage0/fig6/{pairs.csv, summary.json, examples/*.png}
"""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from common import OUT_ROOT, load_steervit, normalize_only, select_device
from PIL import Image
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

VOC = Path("/data/datasets/pascal_voc/VOCdevkit/VOC2012")
SEED = 0
TILE = 168
GRID = 24  # 336 / 14
PATCH = 14
CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]
PROMPTS = {
    "aeroplane": "airplane",
    "diningtable": "dining table",
    "motorbike": "motorbike",
    "pottedplant": "potted plant",
    "tvmonitor": "tv monitor",
}
OUT = OUT_ROOT / "fig6"


def load_tile(image_id: str) -> tuple[np.ndarray, np.ndarray]:
    img = np.array(Image.open(VOC / "JPEGImages" / f"{image_id}.jpg").convert("RGB"))
    seg = np.array(
        Image.open(VOC / "SegmentationClass" / f"{image_id}.png")
    )  # palette indices
    h, w = seg.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    img_sq = np.zeros((side, side, 3), np.uint8)
    seg_sq = np.zeros((side, side), np.uint8)
    img_sq[top : top + h, left : left + w] = img
    seg_sq[top : top + h, left : left + w] = seg
    img_t = np.array(Image.fromarray(img_sq).resize((TILE, TILE), Image.BILINEAR))
    seg_t = np.array(Image.fromarray(seg_sq).resize((TILE, TILE), Image.NEAREST))
    return img_t, seg_t


def build_mosaics() -> list[dict]:
    ids = (VOC / "ImageSets/Segmentation/val.txt").read_text().split()
    order = np.random.default_rng(SEED).permutation(len(ids))
    n = -(-len(ids) // 4)  # ceil
    order = np.concatenate([order, order[: n * 4 - len(order)]])
    mosaics = []
    for m in range(n):
        tiles = [load_tile(ids[i]) for i in order[4 * m : 4 * m + 4]]
        img = np.zeros((2 * TILE, 2 * TILE, 3), np.uint8)
        seg = np.zeros((2 * TILE, 2 * TILE), np.uint8)
        for k, (ti, ts) in enumerate(tiles):
            r, c = divmod(k, 2)
            img[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] = ti
            seg[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] = ts
        mosaics.append(
            {
                "index": m,
                "ids": [ids[i] for i in order[4 * m : 4 * m + 4]],
                "image": img,
                "seg": seg,
            }
        )
    return mosaics


def patch_fraction(seg: np.ndarray, cls: int) -> np.ndarray:
    """Fraction of each 14x14 patch's pixels labelled `cls` (void label 255 counts as not-cls)."""
    return (seg == cls).reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3))


def pr_auc(gt: np.ndarray, score: np.ndarray, kind: str) -> float:
    if kind == "ap":
        return float(average_precision_score(gt, score))
    precision, recall, _ = precision_recall_curve(gt, score)
    return float(auc(recall, precision))


@torch.no_grad()
def heatmaps(model, image_tensor, prompts, remove_sinks):
    texts = prompts if prompts is not None else None
    batch = image_tensor.expand(len(prompts) if prompts else 1, -1, -1, -1).contiguous()
    maps = model.get_attention_heatmaps(
        batch, texts=texts, remove_sinks=remove_sinks, interpolate=False
    )
    return maps.float().cpu().numpy()  # (B, 24, 24)


def save_example(m, prompt, cls, maps_by_model):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(m["image"])
    axes[0].contour(
        np.kron(patch_fraction(m["seg"], cls) >= 0.5, np.ones((PATCH, PATCH))),
        levels=[0.5],
        colors="lime",
    )
    axes[0].set_title(f"mosaic {m['index']}: '{prompt}'")
    for ax, (name, hm) in zip(axes[1:], maps_by_model.items()):
        ax.imshow(m["image"])
        ax.imshow(
            np.kron(hm, np.ones((PATCH, PATCH))), alpha=0.6, cmap="inferno"
        )  # nearest upsampling
        ax.set_title(name)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    (OUT / "examples").mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / "examples" / f"mosaic{m['index']:03d}_{CLASSES[cls]}.png", dpi=110
    )
    plt.close(fig)


def main():
    device = select_device()
    model, *_ = load_steervit(device)
    mosaics = build_mosaics()
    print(f"{len(mosaics)} mosaics")

    rows = []
    for m in mosaics:
        present = [c for c in range(1, 21) if (patch_fraction(m["seg"], c) > 0).any()]
        if not present:
            continue
        x = normalize_only(model, m["image"]).to(device)
        prompts = [PROMPTS.get(CLASSES[c], CLASSES[c]) for c in present]
        maps = {
            (name, sinks): (
                heatmaps(model, x, None, sinks)[0][None].repeat(len(present), 0)
                if name == "dinov2"
                else heatmaps(model, x, prompts, sinks)
            )
            for name, sinks in itertools.product(("dinov2", "steervit"), (True, False))
        }
        for j, c in enumerate(present):
            frac = patch_fraction(m["seg"], c).ravel()
            for rule, gt in (("half", frac >= 0.5), ("any", frac > 0)):
                if gt.sum() == 0 or gt.all():
                    continue
                for (name, sinks), hm in maps.items():
                    for kind in ("ap", "trapz"):
                        rows.append(
                            {
                                "mosaic": m["index"],
                                "class": CLASSES[c],
                                "prompt": prompts[j],
                                "model": name,
                                "remove_sinks": sinks,
                                "gt_rule": rule,
                                "pr_auc_kind": kind,
                                "pos_patches": int(gt.sum()),
                                "pr_auc": pr_auc(gt, hm[j].ravel(), kind),
                            }
                        )
        if m["index"] < 8:
            c = present[0]
            save_example(
                m,
                prompts[0],
                c,
                {
                    "DINOv2 (no prompt)": maps[("dinov2", True)][0],
                    "SteerViT": maps[("steervit", True)][0],
                },
            )

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    rng = np.random.default_rng(SEED)
    summary = {
        "n_mosaics": len(mosaics),
        "paper": {"dinov2": 14.3, "steervit": 50.2},
        "variants": {},
    }
    keys = sorted(
        {(r["model"], r["remove_sinks"], r["gt_rule"], r["pr_auc_kind"]) for r in rows}
    )
    for key in keys:
        sel = [
            r
            for r in rows
            if (r["model"], r["remove_sinks"], r["gt_rule"], r["pr_auc_kind"]) == key
        ]
        scores = np.array([r["pr_auc"] for r in sel])
        by_mosaic = {}
        for r in sel:
            by_mosaic.setdefault(r["mosaic"], []).append(r["pr_auc"])
        mosaic_means = np.array([np.mean(v) for v in by_mosaic.values()])
        boot = [rng.choice(mosaic_means, len(mosaic_means)).mean() for _ in range(2000)]
        name = f"{key[0]}|sinks_removed={key[1]}|gt={key[2]}|{key[3]}"
        summary["variants"][name] = {
            "pairs": len(sel),
            "mean_over_pairs": round(100 * scores.mean(), 1),
            "mean_over_mosaics": round(100 * mosaic_means.mean(), 1),
            "ci95_over_mosaics": [
                round(100 * np.percentile(boot, 2.5), 1),
                round(100 * np.percentile(boot, 97.5), 1),
            ],
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
