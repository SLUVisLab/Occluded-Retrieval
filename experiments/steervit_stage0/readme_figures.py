"""Example figures for the stage-0 README, made from four COCO val2017 photos.

Makes, in docs/figures/stage0/:
  fig6_example.png        a 2x2 mosaic of four photos (dog, cat, bird, train), and for each photo's class
                          the final-block [CLS] attention of plain DINOv2 and of SteerViT prompted with the
                          class name, with that class's mask outline (patches >= 50% class) drawn on.
  hidden_tile_example.png the same mosaic with one tile hidden as black, white and mean colour, and with its
                          patches dropped before the encoder (visible-token encoding); each panel's title
                          gives the [CLS] cosine to the clean mosaic.

These are illustrations only. They use ONLY four photos licensed CC BY 2.0 (COCO val2017 licence id 4),
credited in docs/figures/stage0/CREDITS.md. They are not the PASCAL VOC photos that stage 0 scored, and no
Hotels-50K image is used. Everything else is the stage-0 code: tile preprocessing (centre-pad to a square,
resize to 168 px, 2x2 mosaic), `heatmaps`, `patch_fraction` and `pr_auc` from mosaic_fig6.py, and the
`Encoder` (clean / filled / dropped-token forward passes) from visible_tokens.py.

Usage: python experiments/steervit_stage0/readme_figures.py
Env:   COCO_DIR (a COCO 2017 folder with val2017/ and annotations/instances_val2017.json), read from the
       environment or from data/paths.env via experiments/local_paths.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from common import load_steervit, normalize_only, select_device
from mosaic_fig6 import (
    CLASSES,
    GRID,
    PATCH,
    PROMPTS,
    TILE,
    heatmaps,
    patch_fraction,
    pr_auc,
)
from PIL import Image, ImageDraw
from visible_tokens import Encoder, cos, tile_patch_ids

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import local_path  # noqa: E402

COCO = local_path("COCO_DIR")
OUT = Path(__file__).resolve().parents[2] / "docs/figures/stage0"

# (COCO image id, COCO category name, VOC class). All are licence id 4 (CC BY 2.0), contain no "person"
# annotation and exactly one annotated VOC-class instance. Mosaic order = tile order (row-major).
PHOTOS = [
    (331075, "dog", "dog"),
    (163155, "cat", "cat"),
    (56545, "bird", "bird"),
    (508482, "train", "train"),
]
HIDDEN_TILE = 1  # which tile the hidden-tile figure hides (0..3, row-major)
OUTLINE_COLOURS = ["lime", "cyan", "yellow", "magenta"]


def pad_tile(img: np.ndarray, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same operations as mosaic_fig6.load_tile, on arrays: centre-pad black to square, resize to TILE."""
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


def load_coco_tiles() -> tuple[dict, list[dict]]:
    ann = json.load(open(COCO / "annotations/instances_val2017.json"))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    infos = {i["id"]: i for i in ann["images"]}
    tiles = []
    for image_id, coco_cat, voc_cls in PHOTOS:
        info = infos[image_id]
        assert info["license"] == 4, f"{image_id}: not CC BY 2.0 in COCO metadata"
        anns = [a for a in ann["annotations"] if a["image_id"] == image_id]
        assert "person" not in {cats[a["category_id"]] for a in anns}
        inst = [a for a in anns if cats[a["category_id"]] == coco_cat]
        assert len(inst) == 1 and not inst[0]["iscrowd"], f"{image_id}: want one instance"
        img = np.array(Image.open(COCO / "val2017" / info["file_name"]).convert("RGB"))
        mask_im = Image.new("L", (info["width"], info["height"]), 0)
        for poly in inst[0]["segmentation"]:
            ImageDraw.Draw(mask_im).polygon(poly, fill=CLASSES.index(voc_cls))
        img_t, seg_t = pad_tile(img, np.array(mask_im))
        tiles.append({"id": image_id, "cls": CLASSES.index(voc_cls), "image": img_t, "seg": seg_t})
    return infos, tiles


def build_mosaic(tiles: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    img = np.zeros((2 * TILE, 2 * TILE, 3), np.uint8)
    seg = np.zeros((2 * TILE, 2 * TILE), np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, 2)
        img[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] = t["image"]
        seg[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] = t["seg"]
    return img, seg


def class_outline(ax, seg: np.ndarray, cls: int, colour: str, lw: float = 1.6) -> None:
    ax.contour(
        np.kron(patch_fraction(seg, cls) >= 0.5, np.ones((PATCH, PATCH))),
        levels=[0.5],
        colors=colour,
        linewidths=lw,
    )


def save_png(fig, path: Path) -> None:
    """Save and shrink the palette to 256 colours so the PNG stays small enough for a README."""
    import io

    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    Image.open(buf).convert("RGB").quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
        path, optimize=True
    )


def fig6_example(model, device, mosaic: np.ndarray, seg: np.ndarray, tiles: list[dict]) -> None:
    import matplotlib.pyplot as plt

    classes = [t["cls"] for t in tiles]
    prompts = [PROMPTS.get(CLASSES[c], CLASSES[c]) for c in classes]
    x = normalize_only(model, mosaic).to(device)
    dino = heatmaps(model, x, None, True)[0]
    steer = heatmaps(model, x, prompts, True)

    fig, axes = plt.subplots(3, 4, figsize=(10, 8.1))
    for k, c in enumerate(classes):
        gt = patch_fraction(seg, c).ravel() >= 0.5
        row_titles = (
            f"Input mosaic, class '{prompts[k]}'\n(outline = patches ≥ 50% {prompts[k]})",
            f"DINOv2, no prompt\nPR-AUC {100 * pr_auc(gt, dino.ravel(), 'ap'):.0f}",
            f"SteerViT, prompt '{prompts[k]}'\nPR-AUC {100 * pr_auc(gt, steer[k].ravel(), 'ap'):.0f}",
        )
        for row, hm in enumerate((None, dino, steer[k])):
            a = axes[row, k]
            a.imshow(mosaic)
            if hm is not None:
                a.imshow(np.kron(hm, np.ones((PATCH, PATCH))), alpha=0.6, cmap="inferno")
            class_outline(a, seg, c, "lime", lw=1.6)
            a.set_title(row_titles[row], fontsize=8.5, pad=3)
            a.axis("off")
    fig.suptitle(
        "Heatmap = final-block [CLS]→patch attention (heads averaged, sinks suppressed); "
        "green outline = where the prompted class is",
        fontsize=9,
        y=0.04,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.07, wspace=0.04, hspace=0.18)
    save_png(fig, OUT / "fig6_example.png")


def hidden_tile_example(device, mosaic: np.ndarray) -> dict:
    import matplotlib.pyplot as plt

    enc = Encoder(device)
    hide = HIDDEN_TILE
    hidden = tile_patch_ids(hide)
    visible = np.setdiff1d(np.arange(GRID * GRID), hidden)
    r, c = divmod(hide, 2)
    ys, xs = slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE)

    variants = {"clean": mosaic}
    for name, colour in (
        ("black", np.zeros(3, np.uint8)),
        ("white", np.full(3, 255, np.uint8)),
        ("mean", enc.mean_rgb),
    ):
        v = mosaic.copy()
        v[ys, xs] = colour
        variants[name] = v
    toks = enc.tokens(np.stack([variants[k] for k in ("clean", "black", "white", "mean")]))
    dropped = enc.tokens(mosaic[None], keep=visible)[0]
    sims = {k: float(cos(toks[i, 0], toks[0, 0])) for i, k in enumerate(("black", "white", "mean"), start=1)}
    sims["drop"] = float(cos(dropped[0], toks[0, 0]))

    # Visible-token panel: the hidden patches are not seen by the encoder, drawn as a grey tile with hatching.
    drop_img = mosaic.copy()
    drop_img[ys, xs] = 127
    panels = [
        ("Clean mosaic\n(reference)", variants["clean"]),
        (f"Hole filled black\n[CLS] cosine to clean = {sims['black']:.3f}", variants["black"]),
        (f"Hole filled white\n[CLS] cosine to clean = {sims['white']:.3f}", variants["white"]),
        (f"Hole filled mean colour\n[CLS] cosine to clean = {sims['mean']:.3f}", variants["mean"]),
        (f"Visible-token encoding\n(hidden patches dropped)\n[CLS] cosine to clean = {sims['drop']:.3f}", drop_img),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.5))
    for k, (a, (title, im)) in enumerate(zip(axes, panels)):
        a.imshow(im)
        a.set_title(title, fontsize=8.5)
        a.axis("off")
        if k == 4:
            a.add_patch(
                plt.Rectangle(
                    (c * TILE, r * TILE), TILE, TILE, fill=False, hatch="//", edgecolor="white", lw=0
                )
            )
    fig.tight_layout()
    save_png(fig, OUT / "hidden_tile_example.png")
    return sims


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    OUT.mkdir(parents=True, exist_ok=True)
    device = select_device()
    _, tiles = load_coco_tiles()
    mosaic, seg = build_mosaic(tiles)
    model, *_ = load_steervit(device)
    fig6_example(model, device, mosaic, seg, tiles)
    del model
    sims = hidden_tile_example(device, mosaic)
    print("[CLS] cosine to clean mosaic, hidden tile", HIDDEN_TILE, sims)


if __name__ == "__main__":
    main()
