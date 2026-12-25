"""The kind `texkm` of stage 4 (the follow-up check to rung 2): each photo gets exactly one of K residual textures.

Not a script: train_router.py imports it. Terms follow GLOSSARY.md.

In rung 2 the eight textures of `texnet` and `texenc` started alike with even weights, so every step pushed all of
them the same way and they ended nearly identical. Here a fixed rule sends each photo to one texture, so each texture
is trained on its own photos only.

- Router, not trained: the frozen encoder's vector of the mean-mask query, made by fill_net.condition() exactly as
  for `texenc` (float32), and the centre with the highest cosine similarity to it.
- Centres: spherical k-means, fit once per K on 20,000 (photo, occlusion mask) pairs of the training hotels.
- Fill: `resid` of rung 2 with the photo's own texture. No mixing, no colour shift. Composing, clamping and rounding
  are NetFill's own code, and a filled query is made by fill_net.make_filled() like every fill of rung 2.

Nothing under the occlusion mask is an input: router and fill see the mean-mask query and the hidden region only.
"""

from __future__ import annotations

import numpy as np
import torch
from fill_net import NetFill, NetPairs, condition, load_net, run_name
from learned_fill import OUT
from phase1_common import splits
from shapes import ShapeSampler
from torch import nn
from torch.utils.data import DataLoader, Subset

RUNS2B = OUT / "runs2b"
CENTRES = RUNS2B / "centres.pt"
TEXTURES = (1, 8, 32)  # K, the number of textures; 1 is `resid` trained on
N_SAMPLE = 20_000  # (photo, occlusion mask) pairs the centres are fit on
ITERATIONS = 50
FIT_WORKERS = (
    24  # part of the recipe: the augmentations depend on the number of loader workers
)


def router_name(k: int, seed: int) -> str:
    return f"texkm-k{k}-s{seed}"


# ---------------------------------------------------------------- the fill
class RouterFill(NetFill):
    """`resid` with K textures and a fixed router. centres: (K, 512), unit length. textures: (K, 3, 224, 224).

    Each texture is a parameter of its own: a texture without a photo in the batch then has no gradient at all, and
    Adam skips it. As one (K, ...) parameter it would get a gradient of zero and still move by Adam's momentum."""

    def __init__(self, centres, textures):
        super().__init__("resid")
        del self.textures
        self.kind = "texenc"  # what condition() looks at: this fill reads the encoder's vector as `texenc` does
        assert len(centres) == len(textures), (len(centres), len(textures))
        self.register_buffer("centres", centres.detach().clone().float())
        self.tex = nn.ParameterList(
            nn.Parameter(t.detach().clone().float()) for t in textures
        )
        self.last = None  # clusters of the last batch, for the logs

    def texture_parameters(self):
        return list(self.tex)

    def network_parameters(self):
        return []

    def clusters(self, vec):
        """(B, 512) unit vectors -> the cluster of each photo."""
        return (vec.float() @ self.centres.T).argmax(1)

    def residual(self, x, hole, vec=None):
        self.last = self.clusters(vec)
        return torch.stack([self.tex[k] for k in self.last.tolist()])


def start_fill(k: int, seed: int, centres) -> RouterFill:
    """K copies of the trained texture of rung 2's resid-s{seed}."""
    texture = load_net(run_name("resid", seed))[0].textures.detach().cpu()
    return RouterFill(centres, texture.expand(k, -1, -1, -1))


def load_router(name: str, which: str = "best"):
    """A finished run -> (fill with its best or last checkpoint, checkpoint)."""
    ck = torch.load(
        RUNS2B / name / f"{which}.pt", map_location="cpu", weights_only=False
    )
    s = ck["state"]
    f = RouterFill(
        s["centres"], [s[f"tex.{i}"] for i in range(sum(k != "centres" for k in s))]
    )
    f.load_state_dict(s, strict=True)
    return f.cuda().eval(), ck


@torch.no_grad()
def vectors(fill: RouterFill, frozen, x, bs: int = 100):
    """The router's input for CPU mean-mask queries, as float32 CPU vectors."""
    return torch.cat([condition(fill, frozen, b.cuda()).cpu() for b in x.split(bs)])


# ---------------------------------------------------------------- the centres
@torch.no_grad()
def training_sample(frozen):
    """The router's vectors of N_SAMPLE (photo, occlusion mask) pairs: two photos each of randomly drawn training
    hotels, with the augmentations and the `mixed` occlusion masks of the training steps, seed 0."""
    np.random.seed(0)
    torch.manual_seed(0)
    tr, hotels, _ = splits()
    ds = NetPairs(tr, hotels, ShapeSampler("mixed"), ("mean",), 0)
    draw = np.random.default_rng(0).permutation(len(hotels))[: N_SAMPLE // 2 + 64]
    probe = RouterFill(torch.zeros(1, 512), torch.zeros(1, 3, 1, 1))
    out, shown, unreadable = [], [], 0
    for clean, mean, hole, _ in DataLoader(
        Subset(ds, draw.tolist()), 64, num_workers=FIT_WORKERS, pin_memory=True
    ):
        clean, mean, hole = (b.flatten(0, 1) for b in (clean, mean, hole))
        ok = clean.flatten(1).any(1)  # an unreadable photo comes as all zeros
        unreadable += int((~ok).sum())
        shown.append(hole[ok].flatten(1).any(1))
        v = condition(probe, frozen, mean.cuda(non_blocking=True)).cpu()
        out.append(v[ok])
    v, shown = torch.cat(out)[:N_SAMPLE], torch.cat(shown)[:N_SAMPLE]
    assert len(v) == N_SAMPLE, len(v)
    return v, {
        "unreadable": unreadable,
        "nothing_hidden": int((~shown).sum()),
        "training_hotels": len(ds),
    }


def spherical_kmeans(x, k: int, iterations: int = ITERATIONS, seed: int = 0):
    """x: (N, D) vectors -> (K, D) float32 centres of unit length, and how the fit went. On the CPU in float64.
    For unit vectors the squared distance is 2 - 2 cos, so k-means++ draws a photo with weight 1 - cos to its nearest
    centre so far."""
    x = x.double().numpy()
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    d = 1 - x @ c[0]
    while len(c) < k:
        p = d.clip(0)
        c.append(x[rng.choice(len(x), p=p / p.sum())])
        d = np.minimum(d, 1 - x @ c[-1])
    c = np.stack(c)
    cosine, moved, old = [], [], None
    for _ in range(iterations):
        s = x @ c.T
        a = s.argmax(1)
        cosine.append(float(s.max(1).mean()))
        moved.append(len(x) if old is None else int((a != old).sum()))
        old = a
        total = np.eye(k)[a].T @ x
        n = np.linalg.norm(total, axis=1, keepdims=True)
        c = np.where(n > 0, total / np.where(n > 0, n, 1), c)  # empty: stays put
    return torch.from_numpy(c).float(), {
        "mean_cosine": cosine,
        "photos_that_changed_cluster": moved,
    }


def fit(frozen) -> dict:
    """The centres of every K, from one sample."""
    v, about = training_sample(frozen)
    out = {"vectors": v, "sample": about, "centres": {}, "sizes": {}, "fit": {}}
    for k in TEXTURES:
        c, how = spherical_kmeans(v, k)
        out["centres"][k], out["fit"][k] = c, how
        out["sizes"][k] = torch.bincount((v @ c.T).argmax(1), minlength=k).tolist()
    return out
