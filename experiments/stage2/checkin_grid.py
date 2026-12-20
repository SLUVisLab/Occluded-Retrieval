"""Check-in grid: training photos as stage 2 will see them (silhouette pasted, hole filled,
hidden patches outlined), plus the held-out query style. Writes a PNG under data/ only: it is
made from dataset photos, so it must never be committed or shared publicly.

  python experiments/stage2/checkin_grid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT

from data import GRID, MEAN, PATCH, STD, Pairs, ValQueries, splits

OUT = DATA_ROOT / "stage2" / "checkin"


def to_img(x: torch.Tensor, hidden: torch.Tensor) -> Image.Image:
    a = ((x * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    for j in np.flatnonzero(hidden.numpy()):
        r, c = divmod(int(j), GRID)
        d.rectangle([c * PATCH, r * PATCH, c * PATCH + PATCH - 1, r * PATCH + PATCH - 1], outline=(255, 0, 0))
    return im


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr, hotels, val = splits()
    print(f"train {len(tr)} photos of {len(hotels)} hotels; held-out {len(val)} photos, {val['query'].sum()} queries")
    ds = Pairs(tr, hotels)
    rng = np.random.default_rng(7)
    tiles = []
    for i in rng.choice(len(ds), 12, replace=False):
        clean, occ, hid, _ = ds[int(i)]
        for k in range(2):
            tiles += [to_img(clean[k], torch.zeros_like(hid[k])), to_img(occ[k], hid[k])]
    vq = ValQueries(val[val["query"]].path.to_numpy()[:12])
    for i in range(12):
        c, o, h = vq[i]
        tiles += [to_img(c, torch.zeros_like(h)), to_img(o, h)]
    cols, S = 8, 224
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * S, rows * S), "white")
    for n, t in enumerate(tiles):
        sheet.paste(t, ((n % cols) * S, (n // cols) * S))
    sheet.save(OUT / "grid.png")
    print("wrote", OUT / "grid.png", "- rows 1-6: training pairs (clean | occluded), rows 7-9: held-out queries")


if __name__ == "__main__":
    main()
