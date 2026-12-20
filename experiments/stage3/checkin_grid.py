"""Check-in A grids: training photos as stage 3 will see them (mixed shapes pasted on), VOC-A and
VOC-B holes on training photos, and raw brush-stroke / COCO-object masks. Writes PNGs under
<DATA_ROOT>/stage3/checkin/ only: they are made from dataset photos, so they must never be
committed or shared publicly.

  python experiments/stage3/checkin_grid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "stage2"))
from data import AUG, RES, load, splits
from local_paths import DATA_ROOT
from silhouettes import Silhouettes, place

from shapes import FILLS, VOC_A, VOC_B, ShapeSampler, fill

OUT = DATA_ROOT / "stage3" / "checkin"
LABEL = 28


def tile(img: np.ndarray, text: str, text2: str = "") -> Image.Image:
    t = Image.new("RGB", (img.shape[1], img.shape[0] + LABEL), "white")
    t.paste(Image.fromarray(img), (0, 0))
    d = ImageDraw.Draw(t)
    d.text((3, img.shape[0] + 2), text, fill=(0, 0, 0))
    if text2:
        d.text((3, img.shape[0] + 14), text2, fill=(90, 90, 90))
    return t


def sheet(tiles: list[Image.Image], cols: int, path: Path) -> None:
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    s = Image.new("RGB", (cols * w, rows * h), "white")
    for n, t in enumerate(tiles):
        s.paste(t, ((n % cols) * w, (n // cols) * h))
    s.save(path)
    print("wrote", path, s.size)


def photos(df, n: int, rng) -> list[np.ndarray]:
    out = []
    for p in df.path.to_numpy()[rng.permutation(len(df))]:
        im = load(p)
        if im is not None:
            out.append(np.array(AUG(im)))
        if len(out) == n:
            break
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr, _, _ = splits()
    rng = np.random.default_rng(11)
    sampler = ShapeSampler("mixed")
    sources = ("people", "coco", "brush")
    small, large = 0.02, 0.25

    # 1. 24 training photos: 3 sources x 4 fills x (small, large), in an order that mixes them
    combos = [(s, f, a) for a in (small, large) for s in sources for f in FILLS]
    combos = [combos[i] for i in rng.permutation(len(combos))]
    imgs = photos(tr.sample(400, random_state=3), len(combos), rng)
    tiles = []
    for im, (src, fl, a) in zip(imgs, combos, strict=True):
        hole, part = sampler.one(
            RES, RES, rng, source=src, area=a * float(np.exp(rng.uniform(-0.3, 0.3)))
        )
        out, name = fill(im, hole, rng, fills=(fl,))
        tiles.append(
            tile(
                out,
                f"{src}{':' + part.cls if part.cls else ''}  {100 * part.area:.1f}%",
                f"fill {name}",
            )
        )
    sheet(tiles, 6, OUT / "grid_mixed.png")

    # 1b. what the sampler really does: 24 draws of the full recipe (none / one / two holes)
    imgs = photos(tr.sample(200, random_state=5), 24, rng)
    tiles = []
    for im in imgs:
        s = sampler(RES, RES, rng)
        out, name = fill(im, s.hole, rng)
        desc = (
            " + ".join(f"{p.source} {100 * p.area:.1f}%" for p in s.parts) or "no hole"
        )
        tiles.append(tile(out, desc, f"fill {name}" if s.parts else ""))
    sheet(tiles, 6, OUT / "grid_sampler.png")

    # 2. 12 VOC-A and 12 VOC-B holes (black), areas 5% to 40% as the held-out check uses
    imgs = photos(tr.sample(200, random_state=7), 24, rng)
    tiles = []
    for k, (name, path) in enumerate((("VOC-A", VOC_A), ("VOC-B", VOC_B))):
        bank = Silhouettes(path)
        for im in imgs[12 * k : 12 * k + 12]:
            a = float(np.exp(rng.uniform(np.log(0.05), np.log(0.40))))
            hole = place(bank.masks[rng.integers(len(bank))], RES, RES, a, rng)
            o = im.copy()
            o[hole] = 0
            tiles.append(tile(o, name, f"{100 * hole.mean():.1f}% area"))
    sheet(tiles, 6, OUT / "grid_voc.png")

    # 3. 48 raw masks on white: 24 brush strokes, 24 COCO objects
    tiles = []
    for src in ("brush", "coco"):
        for _ in range(24):
            hole, part = sampler.one(RES, RES, rng, source=src)
            a = np.full((RES, RES, 3), 255, np.uint8)
            a[hole] = 0
            a[[0, -1], :] = 160
            a[:, [0, -1]] = 160
            tiles.append(
                tile(
                    a,
                    f"{src}{':' + part.cls if part.cls else ''}",
                    f"{100 * part.area:.1f}% area",
                )
            )
    sheet(tiles, 8, OUT / "masks.png")


if __name__ == "__main__":
    main()
