"""The four fills of stage 4, rung 2 (notes/specs/stage4.md, "Rung 2: design"), and how a filled query is made.

Not a script: train_net.py, check_net.py and eval_net.py import it. Terms follow GLOSSARY.md.

Rung 2 makes the fill depend on the photo: inside the hidden region it is the mean-mask query's own pixel plus a
learned residual, kept in [0, 1]. A zero residual gives the mean-mask query back bit for bit. Nothing under the
occlusion mask is an input: the fill sees the mean-mask query and the hidden region only, never the clean photo.

- `resid`      one residual texture R (3, 224, 224), the same for every photo. No network.
- `colournet`  a colour shift dc (3 numbers) per photo, from a tiny network on the mean-mask query and the region.
- `texnet`     dc plus a per-photo mix of K = 8 residual textures; dc and the mix weights from the tiny network.
- `texenc`     as `texnet`, but dc and the weights come from a small MLP on the frozen encoder's vector of the
               mean-mask query (no gradient) and the photo's mean colour.

Residuals are in pixel units (0 to 1). dc = 0.5 * tanh(raw), weights = softmax(logits). The last linear layer of
every network starts at zero, so training starts at dc = 0 and uniform weights.

make_filled() is the only place where a filled query is made: training, the held-out checks and the scoring of dev
all call it. The fill's own network runs in float32, and so does the encoder when it makes the conditioning vector of
`texenc`, whatever precision the filled query is scored in: under bf16 or fp16 autocast that vector shifts a little
with the size of the batch, and the network can turn that into several 8-bit levels.
In training the pixels are left unrounded; everywhere else `rounded=True` puts the filled pixels on whole 8-bit
levels, through a table made by the same code that makes the photos (data.to_tensor).
"""

from __future__ import annotations

import numpy as np
import torch
from learned_fill import OUT, stage3_train
from phase1_common import RES, Hotel, paint
from torch import nn

from data import STD, to_tensor

# "float32" below means float32: without these two lines PyTorch may run float32 convolutions (by default) and
# matrix products on this GPU generation at reduced precision (TF32). Encoder passes under autocast are not affected.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

RUNS2 = OUT / "runs2"
KINDS = ("resid", "colournet", "texnet", "texenc")
NETS = KINDS[1:]  # the kinds with a network
K = 8  # residual textures of `texnet` and `texenc`
DC_MAX = 0.5
NOISE = 0.02  # standard deviation of the textures at the start
VEC = 512  # length of the encoder's vector


def run_name(kind: str, seed: int, pixel: bool = False) -> str:
    return f"{kind}-s{seed}" + ("-px" if pixel else "")


# ---------------------------------------------------------------- the fills
def tiny_network(n_out: int) -> nn.Sequential:
    """(B, 4, 224, 224) -> (B, n_out). No batch normalisation: a photo's fill must not depend on its batch."""

    def conv(a, b, k, s):
        return nn.Conv2d(a, b, k, stride=s, padding=k // 2), nn.GELU()

    return nn.Sequential(
        *conv(4, 32, 5, 4),
        *conv(32, 64, 3, 2),
        *conv(64, 128, 3, 2),
        *conv(128, 128, 3, 2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 128),
        nn.GELU(),
        nn.Linear(128, n_out),
    )


def small_mlp(n_out: int) -> nn.Sequential:
    """(B, 512 + 3) -> (B, n_out)."""
    return nn.Sequential(nn.Linear(VEC + 3, 256), nn.GELU(), nn.Linear(256, n_out))


def region_colour(x, hole):
    """(B, 3): the photo's mean colour, normalised, read off the mean-mask query: the median of the hidden region's
    pixels, which is the painted colour itself even where resizing has blended the region's edge (dev). A photo
    with nothing hidden gets the mean of its pixels; no pixel of it is painted, so nothing depends on that."""
    v = x.masked_fill(~hole, float("nan")).flatten(2)
    m = torch.nanmedian(v, dim=2).values
    return torch.where(torch.isnan(m), x.mean((2, 3)), m)


class NetFill(nn.Module):
    """One of the four kinds. forward(): mean-mask queries (normalised) -> filled queries, unrounded or rounded."""

    def __init__(self, kind: str):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        n_tex = {"resid": 1, "colournet": 0}.get(kind, K)
        if n_tex:
            self.textures = nn.Parameter(NOISE * torch.randn(n_tex, 3, RES, RES))
        if kind != "resid":
            n_out = 3 if kind == "colournet" else 3 + K
            self.net = small_mlp(n_out) if kind == "texenc" else tiny_network(n_out)
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        # normalised value of each 8-bit level per channel, by the code that makes the photos
        grey = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, 2)
        self.register_buffer("levels", to_tensor(grey)[:, 0], persistent=False)
        self.register_buffer("std", STD.clone(), persistent=False)

    # -- parameters
    def texture_parameters(self):
        return [p for n, p in self.named_parameters() if n == "textures"]

    def network_parameters(self):
        return [p for n, p in self.named_parameters() if n != "textures"]

    # -- what the fill adds
    def picks(self, x, hole, vec=None):
        """Per photo: (dc (B, 3) in pixel units or None, texture weights (B, K) or None)."""
        if self.kind == "resid":
            return None, None
        if self.kind == "texenc":
            o = self.net(torch.cat([vec.float(), region_colour(x, hole)], 1))
        else:
            o = self.net(torch.cat([x, hole.to(x.dtype)], 1))
        dc = DC_MAX * torch.tanh(o[:, :3])
        return dc, (o[:, 3:].softmax(1) if self.kind != "colournet" else None)

    def residual(self, x, hole, vec=None):
        """The residual in pixel units, broadcastable to (B, 3, 224, 224)."""
        dc, w = self.picks(x, hole, vec)
        if dc is None:
            return self.textures
        r = dc[:, :, None, None]
        return r if w is None else r + torch.einsum("bk,kchw->bchw", w, self.textures)

    # -- the filled query
    def snap(self, x):
        """Every pixel to the nearest whole 8-bit level."""
        lo, hi = self.levels[:, :1, None], self.levels[:, -1:, None]
        u = (255 * (x - lo) / (hi - lo)).round().clamp(0, 255).long()
        c = torch.arange(3, device=x.device)[None, :, None, None]
        return self.levels[c, u]

    def compose(self, x, hole, residual, rounded: bool):
        """x + residual inside the hidden region, clamped to the pixel range; x itself outside, bit for bit."""
        y = x + residual / self.std
        y = torch.clamp(y, self.levels[:, :1, None], self.levels[:, -1:, None])
        return torch.where(hole, self.snap(y) if rounded else y, x)

    def forward(self, x, hole, vec=None, rounded: bool = False):
        with torch.autocast("cuda", enabled=False):
            x = x.float()
            return self.compose(x, hole, self.residual(x, hole, vec), rounded)


def condition(fill: NetFill, frozen, x):
    """The frozen encoder's vector of the mean-mask query for `texenc` (float32, no gradient), else None."""
    if fill.kind != "texenc":
        return None
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        return frozen.vector(x.float())


def make_filled(fill: NetFill, frozen, x, hole, rounded: bool):
    """x: (B, 3, 224, 224) normalised mean-mask queries, hole: (B, 1, 224, 224) bool -> the filled queries.
    `frozen` is the frozen encoder, whichever encoder scores the result."""
    return fill(x, hole, condition(fill, frozen, x), rounded)


@torch.no_grad()
def fill_queries(fill: NetFill, frozen, x, hole, bs: int = 100):
    """Rounded filled queries for CPU tensors of any float dtype, as float32 CPU tensors."""
    return torch.cat(
        [
            make_filled(
                fill, frozen, x[i : i + bs].cuda(), hole[i : i + bs].cuda(), True
            ).cpu()
            for i in range(0, len(x), bs)
        ]
    )


@torch.no_grad()
def pick_queries(fill: NetFill, frozen, x, hole, bs: int = 100):
    """(dc, texture weights) of every query as float32 CPU tensors, None where the kind has none."""
    out = []
    for i in range(0, len(x), bs):
        a, h = x[i : i + bs].cuda().float(), hole[i : i + bs].cuda()
        out.append(fill.picks(a, h, condition(fill, frozen, a)))
    return tuple(None if p[0] is None else torch.cat(p).cpu() for p in zip(*out))


# ---------------------------------------------------------------- the two losses
def embedding_loss(q, target):
    """Rung 1's: 1 - cosine similarity to the clean photo's vector. (B, 512) normalised each."""
    return (1 - (q.float() * target.float()).sum(-1)).mean()


def pixel_loss(y, clean, hole, std):
    """The control of Q66: mean absolute difference in pixel units over the hidden pixels of the batch. No encoder."""
    d = ((y.float() - clean.float()).abs() * std * hole).sum()
    return d / (3 * hole.sum()).clamp(min=1)


def frozen_encoder():
    """The frozen encoder on the GPU, in eval mode, with no gradient on any weight."""
    enc = Hotel().cuda().eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def training_loss(fill: NetFill, enc, clean, mean, hole, pixel: bool):
    """The loss of one training step, unrounded pixels. The clean photos are the target only. With `pixel` the
    encoder is used for nothing but the input of `texenc`."""
    y = make_filled(fill, enc, mean, hole, rounded=False)
    if pixel:
        return pixel_loss(y, clean, hole, fill.std)
    with torch.autocast("cuda", torch.bfloat16):
        with torch.no_grad():
            target = enc.vector(clean)
        q = enc.vector(y)
    return embedding_loss(q, target)


# ---------------------------------------------------------------- data
def training_views(a: np.ndarray, hole: np.ndarray):
    """An augmented photo (uint8) and its occlusion mask -> clean, mean-mask query (painted by stage 3's own
    function), hidden region (1, H, W)."""
    return (
        to_tensor(a),
        to_tensor(paint(a, hole, "mean")),
        torch.from_numpy(hole)[None],
    )


class NetPairs(stage3_train.ShapePairs):
    """Stage 3's training items (hotel pairs, augmentations, the `mixed` occlusion-mask sampler).
    Item = hotel index -> (2, 3, H, W) clean, (2, 3, H, W) mean-mask, (2, 1, H, W) hidden region, index."""

    def one(self, p, rng):
        im = stage3_train.load(p)
        if im is None:
            return None
        a = np.array(stage3_train.AUG(im))
        return training_views(a, self.sampler(RES, RES, rng).hole)

    def __getitem__(self, i):
        clean, mean, hole, i = super().__getitem__(i)
        if hole.ndim != 4:  # no readable photo in five tries: nothing hidden
            hole = torch.zeros(2, 1, RES, RES, dtype=torch.bool)
        return clean, mean, hole, i


# ---------------------------------------------------------------- finished runs
def load_net(name: str):
    """A finished run -> (fill with its best checkpoint, checkpoint)."""
    ck = torch.load(RUNS2 / name / "best.pt", map_location="cpu", weights_only=False)
    f = NetFill(ck["args"]["kind"])
    f.load_state_dict(ck["state"], strict=True)
    return f.cuda().eval(), ck
