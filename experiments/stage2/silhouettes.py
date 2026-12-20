"""Training silhouettes (Hotels-50K `people_crops`) and pasting them onto training photos.

Rules (notes/specs/stage2.md): per photo, 10% no silhouette, 10% two, otherwise one; each covers
a log-uniform 0.5% to 50% of the frame (aspect kept, height capped at 95% with the silhouette
widened beyond that), is randomly flipped and placed with at least half of it inside the frame.
(The agreed "height 20 to 85%" rule reached a median of only 5.6% area and almost never the
`high` level's sizes, so the area is sampled instead.)
The hole is filled, one third each, with black, one random colour, or random pixel noise.

  python experiments/stage2/silhouettes.py cache   # people_crops/*.png -> silhouettes.npz
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT

SRC = DATA_ROOT / "datasets" / "hotels50k_people_crops"
CACHE = SRC / "silhouettes.npz"
VOC = DATA_ROOT / "datasets" / "pascal_voc" / "VOCdevkit" / "VOC2012"
VOC_CACHE = DATA_ROOT / "datasets" / "pascal_voc" / "person_silhouettes.npz"


def cache() -> None:
    from PIL import Image

    files = sorted((SRC / "people_crops").glob("*.png"), key=lambda p: int(p.stem))
    shapes, flat = [], []
    for f in files:
        a = np.asarray(Image.open(f).convert("RGBA"))[..., 3] > 127
        ys, xs = np.nonzero(a)
        a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]  # tight box
        shapes.append(a.shape)
        flat.append(a.ravel())
    np.savez_compressed(
        CACHE, ids=np.array([int(f.stem) for f in files]), shapes=np.array(shapes),
        bits=np.concatenate(flat),
    )
    print(f"cached {len(files)} silhouettes -> {CACHE}")


def cache_voc(min_pixels=2000, min_height=60) -> None:
    """Person outlines from PASCAL VOC 2012 instance masks (class 15), a bank no model has
    trained on, to test whether a model memorised the training silhouettes. Same format as
    cache(); instances under min_pixels or min_height are skipped."""
    from PIL import Image

    shapes, flat, ids = [], [], []
    for f in sorted((VOC / "SegmentationObject").glob("*.png")):
        obj = np.asarray(Image.open(f))
        cls = np.asarray(Image.open(VOC / "SegmentationClass" / f.name))
        for k in np.unique(obj):
            if k in (0, 255):
                continue
            a = obj == k
            if np.bincount(cls[a]).argmax() != 15 or a.sum() < min_pixels:
                continue
            ys, xs = np.nonzero(a)
            a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            if a.shape[0] < min_height:
                continue
            shapes.append(a.shape)
            flat.append(a.ravel())
            ids.append(f"{f.stem}:{k}")
    np.savez_compressed(VOC_CACHE, ids=np.array(ids), shapes=np.array(shapes), bits=np.concatenate(flat))
    print(f"cached {len(ids)} VOC person outlines -> {VOC_CACHE}")


class Silhouettes:
    def __init__(self, path: Path = CACHE):
        z = np.load(path)
        self.shapes = z["shapes"]
        ends = np.cumsum(self.shapes.prod(1))
        bits = z["bits"]
        self.masks = [bits[e - n : e].reshape(s) for e, n, s in zip(ends, self.shapes.prod(1), self.shapes)]

    def __len__(self) -> int:
        return len(self.masks)


def resize_nearest(m: np.ndarray, h: int, w: int) -> np.ndarray:
    ys = (np.arange(h) * m.shape[0] / h).astype(int)
    xs = (np.arange(w) * m.shape[1] / w).astype(int)
    return m[ys][:, xs]


def place(sil: np.ndarray, H: int, W: int, area_frac: float, rng, min_inside=0.5, hmax=0.95) -> np.ndarray:
    """A HxW bool hole with one silhouette scaled so that it covers about area_frac of the
    frame (aspect kept; if that needs a height above hmax * H, the height is capped and the
    silhouette widened), flipped at random, at a random position with at least min_inside
    of its pixels inside the frame."""
    fill_share = sil.mean()
    target = area_frac * H * W / fill_share  # box area h * w
    h = np.sqrt(target * sil.shape[0] / sil.shape[1])
    h = min(h, hmax * H)
    w = target / h
    h, w = max(2, round(h)), max(1, min(W, round(w)))
    s = resize_nearest(sil, h, w)
    if rng.random() < 0.5:
        s = s[:, ::-1]
    total = s.sum()
    out = np.zeros((H, W), bool)
    for _ in range(20):
        y0 = rng.integers(-h // 2, H - h // 2 + 1)
        x0 = rng.integers(-w // 2, W - w // 2 + 1)
        ys, xs = slice(max(y0, 0), min(y0 + h, H)), slice(max(x0, 0), min(x0 + w, W))
        part = s[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0]
        if part.size and part.sum() >= min_inside * total:
            out[ys, xs] |= part
            return out
    return out  # rare: give up, no silhouette


def sample_hole(sils: Silhouettes, H: int, W: int, rng, amin=0.005, amax=0.50) -> np.ndarray:
    """Area per silhouette is log-uniform in [amin, amax] of the frame."""
    r = rng.random()
    n = 0 if r < 0.10 else (2 if r < 0.20 else 1)
    hole = np.zeros((H, W), bool)
    for _ in range(n):
        sil = sils.masks[rng.integers(len(sils))]
        hole |= place(sil, H, W, float(np.exp(rng.uniform(np.log(amin), np.log(amax)))), rng)
    return hole


def fill(img: np.ndarray, hole: np.ndarray, rng) -> np.ndarray:
    """img: HxWx3 uint8. One third each: black, one random colour, random pixel noise."""
    out = img.copy()
    r = rng.random()
    if r < 1 / 3:
        out[hole] = 0
    elif r < 2 / 3:
        out[hole] = rng.integers(0, 256, 3, dtype=np.uint8)
    else:
        out[hole] = rng.integers(0, 256, (int(hole.sum()), 3), dtype=np.uint8)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["cache"]:
        cache()
    elif sys.argv[1:] == ["cache_voc"]:
        cache_voc()
