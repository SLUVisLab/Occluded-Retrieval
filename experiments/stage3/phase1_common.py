"""Shared pieces of the stage-3 phase-1 scripts (train.py, eval_phase1.py).

Stage 2's modules (`train`, `data`, `model`, `silhouettes`, `eval_heldout`) are imported, not
copied. Stage 3 has its own `train.py`, so stage 2's folder goes first on sys.path here: every
`import train` in these scripts means stage 2's helpers (Batches, sct_asym, recall, ...).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "stage1", HERE.parent, HERE.parent / "stage2"):
    sys.path.insert(0, str(_p))  # stage 2 ends up first

# Everything that lives in the other stages' folders is imported here, after the path set-up,
# so train.py and eval_phase1.py import from this module only.
import train as stage2_train
from eval_dev import load_queries  # noqa: F401
from eval_heldout import first_hit, found  # noqa: F401
from hotel_encoder_dev import (  # noqa: F401
    DEV,
    GALLERY_RUN,
    IMG_T,
    LEVELS,
    N_BOOT,
    SEED,
    first_hit_ranks,
)
from local_paths import DATA_ROOT, local_path  # noqa: F401
from model import Hotel, OcclusionTrained
from shapes import VOC_A, VOC_B, fill
from silhouettes import Silhouettes

from data import (  # noqa: F401
    AUG,
    EVAL,
    GRID,
    RES,
    Pairs,
    ValQueries,
    hidden_patches,
    load,
    splits,
    to_tensor,
)

assert Path(stage2_train.__file__).parent.name == "stage2", stage2_train.__file__

OUT = DATA_ROOT / "stage3"
RUNS = OUT / "runs"
# frozen clean vectors of the held-out gallery (stage 2's `prep`)
GAL = stage2_train.GAL
recall = stage2_train.recall
FILL_NAMES = ("mean", "white", "black")
# fill() draws from it, but with a single name nothing depends on it
_RNG = np.random.default_rng(0)


def paint(a: np.ndarray, hole: np.ndarray, name: str) -> np.ndarray:
    """The photo (HxWx3 uint8) with exactly the hole pixels set to `name` (mean / white / black):
    stage 3's in-memory fill, the same code the training fills use."""
    return fill(a, hole, _RNG, fills=(name,))[0]


class HeldOutQueries(ValQueries):
    """Stage 2's held-out queries (one fixed hole each, 15% to 45% of the frame, seeded by query
    position) with the hole drawn from `bank` and painted in memory with `fill_name`.
    Returns clean, occluded, hidden patches."""

    def __init__(self, paths, bank: Silhouettes, fill_name: str, seed: int = 12345):
        super().__init__(paths, sils=bank, seed=seed)
        self.fill_name = fill_name

    def __getitem__(self, i):
        im = load(self.paths[i])
        a = np.array(EVAL(im)) if im is not None else np.zeros((224, 224, 3), np.uint8)
        hole = self.hole(i)
        return (
            to_tensor(a),
            to_tensor(paint(a, hole, self.fill_name)),
            hidden_patches(hole),
        )


def voc_bank(which: str) -> Silhouettes:
    return Silhouettes({"a": VOC_A, "b": VOC_B}[which])


def tensors(ds, workers: int):
    """(clean, occluded) fp32 tensors of every item of a held-out query dataset."""
    xs, os_ = [], []
    for c, o, _ in DataLoader(ds, batch_size=50, num_workers=workers):
        xs.append(c)
        os_.append(o)
    return torch.cat(xs), torch.cat(os_)


@torch.no_grad()
def encode(vec, x, dtype, bs: int = 100):
    """vec: x -> (B, 512) normalised vectors; x: CPU tensor of any float dtype."""
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype):
            out.append(vec(x[i : i + bs].cuda().float()).float())
    v = torch.cat(out)
    assert torch.isfinite(v).all(), "non-finite query vectors"
    return v


def load_encoder(name: str):
    """'frozen' or a stage-3 run name -> (x -> vector function, logged val of its best.pt)."""
    if name == "frozen":
        m = Hotel().cuda().eval()
        return m.vector, None
    ck = torch.load(RUNS / name / "best.pt", map_location="cpu", weights_only=False)
    m = OcclusionTrained(Hotel())
    res = m.load_state_dict(ck["state"], strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    assert not [k for k in ck["state"] if k in res.missing_keys]
    m = m.cuda().eval()
    return m.enc.vector, ck
