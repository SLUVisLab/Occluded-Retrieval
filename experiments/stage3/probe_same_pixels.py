"""Probe: how different are the encoder's outputs for a visible patch in the mean-mask query and in the FLUX-filled
query, although its pixels are the same? (Reporting only; one to three minutes on the CPU, scores nothing.)

  python experiments/stage3/probe_same_pixels.py

The first 100 dev queries at `high`, one FLUX fill (seed 0), fp32. Only visible patches whose 256 input pixels are
bit-identical in both photos are compared. Next to the hidden region a few are not, because the photo is shrunk after
the fill is pasted in. Per model:

  change   |a - b| / |a| of the patch token (a: mean-mask query, b: filled query), before block 1, after each of the
           12 blocks, and for the final output (after the last LayerNorm; this is what the read-out averages)
  similar  cosine similarity of the two final outputs
  other    the same between two different visible patches of the mean-mask query, for comparison

That outputs depend on the other patches follows from attention and is not a finding of ours; this only measures how
much. Writes <DATA_ROOT>/stage3/probes/same_pixels/summary.json.
"""

from __future__ import annotations

import csv
import json
import time

import torch
import torch.nn.functional as F
from eval_phase1 import dev_level
from phase1_common import DEV, OUT, RUNS, Hotel, OcclusionTrained, load_queries

N, LEVEL, BS, PATCH, WORKERS, THREADS = 100, "high", 25, 16, 8, 16
MODELS = ("frozen", *(f"occl-mixed-s{s}" for s in range(3)))


def load_cpu(name: str) -> Hotel:
    """phase1_common.load_encoder, on the CPU."""
    m = Hotel()
    if name != "frozen":
        ck = torch.load(RUNS / name / "best.pt", map_location="cpu", weights_only=False)
        o = OcclusionTrained(m)
        res = o.load_state_dict(ck["state"], strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
        assert not [k for k in ck["state"] if k in res.missing_keys]
        m = o.enc
    return m.float().eval()


def stages(m: Hotel, x):
    """(14, N, 196, 768): patch tokens before block 1, after blocks 1 to 12, and the final outputs."""
    out = []
    for i in range(0, len(x), BS):
        t, rope = m.embed(x[i : i + BS])
        s = [t]
        for blk in m.backbone.blocks:
            t = blk(t, rope=rope)
            s.append(t)
        s.append(m.backbone.norm(t))
        out.append(torch.stack([a[:, m.npt :] for a in s]))
    return torch.cat(out, 1)


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    torch.set_num_threads(THREADS)
    with open(DEV / "dev_1k.csv") as f:
        ids = [r["image_id"] for r in csv.DictReader(f)][:N]
    d = dev_level(ids, LEVEL, WORKERS)
    h, f1 = d["mean"].float(), d["flux"].float()
    visible = ~load_queries(ids, LEVEL, "flux_fill", WORKERS)[1].bool()
    diff = (h - f1).abs().amax(1).unfold(1, PATCH, PATCH).unfold(2, PATCH, PATCH)
    same = visible & (diff.amax((-1, -2)).flatten(1) == 0)
    pair = same[:, :, None] & same[:, None, :] & ~torch.eye(196, dtype=torch.bool)
    res = {
        "queries": N,
        "level": LEVEL,
        "visible_patches_mean": visible.sum(1).float().mean().item(),
        "share_with_identical_pixels": (same.sum() / visible.sum()).item(),
        "models": {},
    }
    print(
        f"{N} queries, {LEVEL}: {res['visible_patches_mean']:.1f} visible patches per query, "
        f"{100 * res['share_with_identical_pixels']:.1f}% of them with identical pixels",
        flush=True,
    )
    for name in MODELS:
        m = load_cpu(name)
        a, b = stages(m, h), stages(m, f1)
        rel = (a - b).norm(dim=-1) / a.norm(dim=-1)
        assert rel[0][same].max() == 0  # the same pixels give the same input tokens
        u = F.normalize(a[-1], dim=-1)
        r = {
            "change": [v[same].mean().item() for v in rel],
            "similar": F.cosine_similarity(a[-1], b[-1], dim=-1)[same].mean().item(),
            "other": (u @ u.transpose(1, 2))[pair].mean().item(),
        }
        res["models"][name] = r
        print(
            f"{name:<14} change % {' '.join(f'{100 * v:.0f}' for v in r['change'])} | "
            f"similar {r['similar']:.3f} | other {r['other']:.3f}  ({time.time() - t0:.0f} s)",
            flush=True,
        )
    out = OUT / "probes" / "same_pixels"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
