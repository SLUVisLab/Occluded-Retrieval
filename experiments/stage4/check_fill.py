"""Correctness checks for the learned fills (stage 4, rung 1), one GPU, about a minute. Exits non-zero on failure.

  python experiments/stage4/check_fill.py

On 32 held-out queries with their VOC-A occlusion masks:
1. Colour: painting the photo's own mean colour gives exactly the mean-mask query.
2. Every fill: changing what is under the occlusion mask does not change the vector, so nothing hidden leaks in.
3. Token: with nothing hidden, the vector is the frozen encoder's vector of the clean photo.
4. Token: replacing the hidden patches outside the encoder's own code gives the same input as inside it, that is,
   the visible patches and the prefix tokens enter the first block unchanged.
5. A real optimiser step reaches the fill and nothing else: no encoder weight gets a gradient, and the sha256 of all
   encoder weights is the same before and after 20 steps. The learning rate is large, to make a leak visible.
6. After those steps pixel values lie in [0, 1], and the rounded ones are whole 8-bit levels.
"""

from __future__ import annotations

import sys

import torch
from learned_fill import KINDS, held_out, make_fill, weights_hash
from phase1_common import Hotel, splits, voc_bank

ok = True


def check(name: str, good: bool, note: str = "") -> None:
    global ok
    ok &= bool(good)
    print(
        f"{'OK  ' if good else 'FAIL'} {name}{': ' + note if note else ''}", flush=True
    )


def main() -> None:
    torch.manual_seed(0)
    enc = Hotel().cuda().eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    before = weights_hash(enc)
    _, _, val = splits()
    q = held_out(val[val["query"]].path.to_numpy()[:32], voc_bank("a"), 8)
    clean, mean, hole, hidden = (
        q[k].cuda() for k in ("clean", "mean", "hole", "hidden")
    )
    noise = torch.where(hole, torch.randn_like(clean), clean)

    colour = make_fill("colour").cuda()
    diff = 0.0
    for i in range(len(clean)):
        c = mean[i][:, hole[i, 0]][
            :, 0
        ]  # the normalised colour that paint(..., "mean") used
        with torch.no_grad():
            colour.pixels.copy_((c[:, None, None] * colour.std + colour.mean))
            snap = make_fill("colour").cuda()
            snap.load_state_dict(colour.snapped())
            diff = max(
                diff,
                (snap.paint(clean[i : i + 1], hole[i : i + 1]) - mean[i])
                .abs()
                .max()
                .item(),
            )
    check(
        "1 colour = photo's mean -> mean-mask query",
        diff < 1e-6,
        f"max pixel difference {diff:.1e}",
    )

    for kind in KINDS:
        f = make_fill(kind).cuda()
        with torch.no_grad():
            a, b = f(enc, clean, hole, hidden), f(enc, noise, hole, hidden)
        check(
            f"2 {kind}: hidden content does not matter",
            torch.equal(a, b),
            f"max difference {(a - b).abs().max():.1e}",
        )

    tok = make_fill("token").cuda()
    with torch.no_grad():
        d = (
            (tok(enc, clean, hole, torch.zeros_like(hidden)) - enc.vector(clean))
            .abs()
            .max()
            .item()
        )
        check(
            "3 token, nothing hidden = clean vector", d == 0, f"max difference {d:.1e}"
        )
        t, rope = enc.embed(clean)
        seen = {}
        hook = enc.backbone.blocks[0].register_forward_pre_hook(
            lambda m, a: seen.update(t=a[0])
        )
        tok(enc, clean, hole, hidden)
        hook.remove()
        s, npt = seen["t"], enc.npt
        same = torch.equal(s[:, :npt], t[:, :npt]) and torch.equal(
            s[:, npt:][~hidden], t[:, npt:][~hidden]
        )
        put = bool((s[:, npt:][hidden] == tok.token).all())
        check(
            "4 token enters at the hidden patches only",
            same and put,
            f"{hidden.float().sum(1).mean():.1f} of 196 patches hidden",
        )
        print(
            f"     patch embeddings: mean norm {t[:, npt:].norm(dim=-1).mean():.3f}; the token starts at {tok.token.norm():.3f}"
        )
        target = enc.vector(clean)

    for kind in KINDS:
        f = make_fill(kind).cuda()
        start = [p.detach().clone() for p in f.parameters()]
        opt = torch.optim.Adam(f.parameters(), lr=0.3)
        for _ in range(20):
            with torch.autocast("cuda", torch.bfloat16):
                v = f(enc, clean, hole, hidden)
            loss = (1 - (v.float() * target).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            f.project()
        moved = max((p - s).abs().max().item() for p, s in zip(f.parameters(), start))
        none = all(p.grad is None for p in enc.parameters())
        check(
            f"5 {kind}: 20 steps move the fill, no encoder weight has a gradient",
            moved > 0 and none,
            f"largest change {moved:.2f}",
        )
        check(
            f"5 {kind}: encoder sha256 unchanged",
            weights_hash(enc) == before,
            before[:16],
        )
        if kind != "token":
            p, r = f.pixels, f.snapped()["pixels"] * 255
            check(
                f"6 {kind}: pixels in range, rounded to 8 bits",
                p.min() >= 0 and p.max() <= 1 and (r - r.round()).abs().max() < 1e-3,
                f"{p.min():.2f} to {p.max():.2f}",
            )
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
