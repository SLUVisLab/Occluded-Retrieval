"""Training and held-out data for stage 2 (notes/specs/stage2.md).

Photos: the baselines author's encoder training index (Hotels-50K train photos of non-test hotels),
split exactly as their scripts/train_encoder.py does: 3,000 held-out hotels (rng seed 0) for model
selection, 500 held-out TraffickCam queries, the rest of the held-out photos as the gallery.

Each training item is a hotel; it returns two photos of it (from different visits when possible),
each as (clean, occluded, hidden): their training augmentations are applied once, then a training
silhouette is pasted on the augmented photo, so clean and occluded share the same geometry.
`hidden` marks the 14 x 14 patches with any hole pixel.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import local_path
from silhouettes import Silhouettes, fill, place, sample_hole

RES, PATCH = 224, 16
GRID = RES // PATCH
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
IPR = local_path("INPAINT_RETRIEVAL_DIR")
H50K_META = local_path("H50K_DATA_DIR") / "input" / "dataset"  # Hotels-50K metadata

AUG = T.Compose(
    [
        T.RandomResizedCrop(RES, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.2, 0.05),
    ]
)
EVAL = T.Compose([T.Resize(RES, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(RES)])


def to_tensor(a: np.ndarray) -> torch.Tensor:
    return (torch.from_numpy(a).permute(2, 0, 1).float() / 255 - MEAN) / STD


def hidden_patches(hole: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(hole.reshape(GRID, PATCH, GRID, PATCH).any(axis=(1, 3)).ravel())


def splits():
    """(train_df, train_hotels, val_df) exactly as the baselines author's train_encoder.py."""
    df = pd.read_csv(IPR / "manifests" / "encoder_train_index.csv.gz")
    test = set(pd.read_csv(H50K_META / "test_set.csv", usecols=["hotel_id"]).hotel_id)
    assert not test & set(df.hotel_id)
    assert not set(pd.read_csv(IPR / "manifests" / "gallery.csv").hotel_id) & set(df.hotel_id)
    nv = df.groupby("hotel_id").visit.nunique()
    hot = np.sort(nv.index.to_numpy())
    rng = np.random.default_rng(0)
    held = set(rng.choice(hot, 3000, replace=False).tolist())
    val = df[df.hotel_id.isin(held)].reset_index(drop=True)
    cand = val[(val.source == "traffickcam") & (val.hotel_id.map(nv) >= 2)]
    qh = cand.sample(frac=1, random_state=0).drop_duplicates("hotel_id").head(500).index
    val["query"] = val.index.isin(qh)
    tr = df[~df.hotel_id.isin(held)]
    cnt = tr.groupby("hotel_id").size()
    hotels = cnt[cnt >= 2].index.to_numpy()
    return tr[tr.hotel_id.isin(set(hotels))], hotels, val


def load(p: str):
    try:
        im = Image.open(p)
        im.draft("RGB", (448, 448))
        return im.convert("RGB")
    except (OSError, ValueError, SyntaxError):  # unreadable or truncated photo
        return None


class Pairs(Dataset):
    """Item = hotel index -> (2, 3, H, W) clean, (2, 3, H, W) occluded, (2, 196) hidden, index."""

    def __init__(self, df, hotels, sils: Silhouettes | None = None):
        g = {h: d for h, d in df.groupby("hotel_id")}
        self.items = [(g[h].path.to_numpy(), g[h].visit.to_numpy()) for h in hotels]
        self.sils = sils or Silhouettes()

    def __len__(self):
        return len(self.items)

    def one(self, p, rng):
        im = load(p)
        if im is None:
            return None
        a = np.array(AUG(im))
        hole = sample_hole(self.sils, RES, RES, rng)
        return to_tensor(a), to_tensor(fill(a, hole, rng)), hidden_patches(hole)

    def __getitem__(self, i):
        rng = np.random.default_rng()
        p, v = self.items[i]
        for _ in range(5):
            a = rng.integers(len(p))
            o = np.flatnonzero(v != v[a])
            if not len(o):
                o = np.delete(np.arange(len(p)), a)
            x, y = self.one(p[a], rng), self.one(p[rng.choice(o)], rng)
            if x is not None and y is not None:
                return (*(torch.stack([u, w]) for u, w in zip(x, y)), i)
        z = torch.zeros(2, 3, RES, RES)
        return z, z, torch.zeros(2, GRID * GRID, dtype=torch.bool), i


class ValQueries(Dataset):
    """Held-out queries with one fixed silhouette each (area log-uniform 15% to 45%, about the
    dev split's `high` level, where methods differ; seeded by
    position), hole filled with `fill_mode` (black or white). Returns clean, occluded, hidden."""

    def __init__(self, paths, fill_mode="black", sils: Silhouettes | None = None, seed=12345):
        self.paths, self.fill_mode, self.seed = list(paths), fill_mode, seed
        self.sils = sils or Silhouettes()

    def __len__(self):
        return len(self.paths)

    def hole(self, i):
        """The fixed RES x RES hole of query i (FLUX on held-out reuses it)."""
        rng = np.random.default_rng([self.seed, i])
        sil = self.sils.masks[rng.integers(len(self.sils))]
        area = float(np.exp(rng.uniform(np.log(0.15), np.log(0.45))))
        return place(sil, RES, RES, area, rng)

    def __getitem__(self, i):
        im = load(self.paths[i])
        a = np.array(EVAL(im)) if im is not None else np.zeros((RES, RES, 3), np.uint8)
        hole = self.hole(i)
        o = a.copy()
        o[hole] = 0 if self.fill_mode == "black" else 255
        return to_tensor(a), to_tensor(o), hidden_patches(hole)


class Gallery(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = load(self.paths[i])
        a = np.array(EVAL(im)) if im is not None else np.zeros((RES, RES, 3), np.uint8)
        return to_tensor(a)
