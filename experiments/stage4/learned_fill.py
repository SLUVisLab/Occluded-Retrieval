"""The three learned fills of stage 4, rung 1 (notes/specs/stage4.md, Q62, Q67, Q70), and their held-out queries.

Not a script: train_fill.py, check_fill.py and eval_fill.py import it. Terms follow GLOSSARY.md.

A learned fill is one fill shared by every photo, trained through the frozen encoder so that the filled
query's vector comes close to the clean query's vector. The encoder and the gallery never change.

- `colour`   3 numbers, one RGB colour painted into the hidden region of every photo.
- `texture`  one 224 x 224 x 3 image in the encoder's input frame, shown only inside the hidden region: pixel
             (y, x) of the photo shows pixel (y, x) of the texture, wherever the hidden region lies.
- `token`    one 768-number vector that replaces the hidden patches inside the encoder. As in Experiment 2's plain
             mask token (stage2/model.py, MaskTokenAdapter) it goes in after the patch embedding and before the
             first block, and a patch counts as hidden if any of its pixels is. This DINOv3 adds no position
             embedding to its tokens: positions enter as a rotation inside every block (RoPE), which a replaced
             patch gets like any other. Unlike in Experiment 2, nothing in the encoder is adapted.

Colour and texture are pixel values in [0, 1]. project() puts them back into that range after every training step,
and snapped() rounds them to whole 8-bit levels, so a filled query is an ordinary image. Every score, held-out or
dev, and every checkpoint uses the rounded values.

In training and on the held-out queries the occlusion mask is drawn in the 224-pixel frame and all three fills are
applied there. eval_fill.py says how they are applied to the dev queries, whose occlusion masks are larger images.

Stage 3's code is imported, not copied. phase1_common puts stage 2's folder first on sys.path, so stage 3's
train.py has to be loaded by its path (`stage3_train`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent / "stage3"
sys.path.insert(0, str(STAGE3))
import phase1_common  # noqa: E402, F401  (sets sys.path for the imports below)
from phase1_common import DATA_ROOT, RES, HeldOutQueries, hidden_patches  # noqa: E402

from data import MEAN, STD  # noqa: E402

_spec = importlib.util.spec_from_file_location("stage3_train", STAGE3 / "train.py")
stage3_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage3_train)

OUT = DATA_ROOT / "stage4"
RUNS = OUT / "runs"
KINDS = ("colour", "texture", "token")
SEEDS = (0, 1, 2)
DIM = 768


def run_name(kind: str, seed: int) -> str:
    return f"{kind}-s{seed}"


# ---------------------------------------------------------------- the fills
class PixelFill(nn.Module):
    """`colour` (3, 1, 1) or `texture` (3, 224, 224): pixel values in [0, 1]."""

    def __init__(self, kind: str, init: str = "random"):
        super().__init__()
        size = {"colour": (3, 1, 1), "texture": (3, RES, RES)}[kind]
        if init == "random":  # every value uniform in [0, 1]
            v = torch.rand(size)
        elif (
            init == "grey"
        ):  # the mean colour the encoder normalises by, plus slight noise
            v = MEAN + 0.02 * torch.randn(size)
        else:
            raise ValueError(init)
        self.kind = kind
        self.pixels = nn.Parameter(v.clamp(0, 1))
        self.register_buffer("mean", MEAN.clone(), persistent=False)
        self.register_buffer("std", STD.clone(), persistent=False)

    def paint(self, x, hole):
        """x: (B, 3, 224, 224) normalised photos; hole: (B, 1, 224, 224) bool, the hidden region."""
        return torch.where(hole, (self.pixels - self.mean) / self.std, x)

    def forward(self, enc, x, hole, hidden):
        return enc.vector(self.paint(x, hole))

    @torch.no_grad()
    def project(self):
        self.pixels.clamp_(0, 1)

    def snapped(self) -> dict:
        return {"pixels": (self.pixels.detach() * 255).round() / 255}

    def rgb8(self):
        """uint8 (H, W, 3); a colour is 1 x 1."""
        v = (self.pixels.detach() * 255).round().to(torch.uint8)
        return v.permute(1, 2, 0).cpu().numpy()


class TokenFill(nn.Module):
    """One vector in place of the embeddings of the hidden patches."""

    kind = "token"

    def __init__(self, init: str = "random"):
        super().__init__()
        assert init == "random", init
        self.token = nn.Parameter(torch.zeros(DIM))
        nn.init.normal_(self.token, std=0.02)  # as Experiment 2's mask token

    def forward(self, enc, x, hole, hidden):
        """hidden: (B, 196) bool, the patches with any hidden pixel."""
        t, rope = enc.embed(x)
        p = torch.where(hidden[..., None], self.token.to(t.dtype), t[:, enc.npt :])
        t = torch.cat([t[:, : enc.npt], p], 1)
        return enc.readout(enc.blocks(t, rope, 0, len(enc.backbone.blocks)))

    def project(self):
        pass

    def snapped(self) -> dict:
        return {"token": self.token.detach().clone()}


def make_fill(kind: str, init: str = "random") -> nn.Module:
    return TokenFill(init) if kind == "token" else PixelFill(kind, init)


def load_fill(name: str):
    """A finished run -> (fill with its best checkpoint, checkpoint)."""
    ck = torch.load(RUNS / name / "best.pt", map_location="cpu", weights_only=False)
    f = make_fill(ck["args"]["kind"])
    f.load_state_dict(ck["state"], strict=True)
    return f.cuda().eval(), ck


# ---------------------------------------------------------------- data
class FillPairs(stage3_train.ShapePairs):
    """Stage 3's training items (hotel pairs, augmentations, the `mixed` occlusion-mask sampler) without a painted
    fill. Item = hotel index -> (2, 3, H, W) clean, (2, 1, H, W) hidden region, (2, 196) hidden patches, index."""

    def one(self, p, rng):
        im = stage3_train.load(p)
        if im is None:
            return None
        a = stage3_train.np.array(stage3_train.AUG(im))
        hole = self.sampler(RES, RES, rng).hole
        return (
            stage3_train.to_tensor(a),
            torch.from_numpy(hole)[None],
            hidden_patches(hole),
        )

    def __getitem__(self, i):
        clean, hole, hidden, i = super().__getitem__(i)
        if hole.shape[1] != 1:  # no readable photo in five tries: nothing hidden
            hole = torch.zeros(2, 1, RES, RES, dtype=torch.bool)
        return clean, hole, hidden, i


class HeldOutHoles(HeldOutQueries):
    """Stage 3's held-out queries; returns clean, mean-mask query, hidden region (1, H, W), hidden patches."""

    def __getitem__(self, i):
        clean, mean, hidden = super().__getitem__(i)
        return clean, mean, torch.from_numpy(self.hole(i))[None], hidden


def held_out(paths, bank, workers: int) -> dict:
    """Every held-out query of one shape bank, as CPU tensors."""
    dl = DataLoader(
        HeldOutHoles(paths, bank, "mean"), batch_size=50, num_workers=workers
    )
    parts = zip(*dl)
    return dict(zip(("clean", "mean", "hole", "hidden"), map(torch.cat, parts)))


# ---------------------------------------------------------------- encoding
@torch.no_grad()
def encode_filled(fill, enc, x, hole, hidden, dtype, bs: int = 100):
    """Vectors of the filled queries through `enc`; batches and autocast as phase1_common.encode."""
    out = []
    for i in range(0, len(x), bs):
        s = slice(i, i + bs)
        with torch.autocast("cuda", dtype):
            v = fill(enc, x[s].cuda().float(), hole[s].cuda(), hidden[s].cuda())
        out.append(v.float())
    v = torch.cat(out)
    assert torch.isfinite(v).all(), "non-finite query vectors"
    return v


def weights_hash(m: nn.Module) -> str:
    """sha256 over the names and bytes of every parameter and buffer."""
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode() + b"\0" + v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
