"""Correctness checks for the fills of rung 2 (stage 4), one GPU, a minute or two. Exits non-zero on failure.

  python experiments/stage4/check_net.py
  python experiments/stage4/check_net.py --kinds texenc

On 32 held-out queries with their VOC-A occlusion masks, for every kind. A fill at its starting values does not
depend on the photo yet, so checks 3, 4, 5, the formula in 2 and the first part of 7 use "stirred" fills: the last layer and the
textures are random and large enough that dc differs between photos and some pixels reach the ends of the range.

0. Training photos: the mean-mask version equals the clean photo outside the hidden region and is one colour inside,
   the mean of the visible pixels rounded down. The held-out mean-mask queries equal what the training code makes.
1. A zero residual returns the mean-mask query bit for bit, rounded or not, and its vector.
2. At the start dc = 0 and the mix is uniform, and the fill differs from the mean-mask query only by the noise of
   the textures. The formula of every kind, with stirred fills, equals a plain recomputation in pixel units from the
   raw outputs of the network, and the tiny network does use the hidden region.
3. Changing what is under the occlusion mask in the clean photo changes neither the filled query nor its vector.
4. A photo gets the same fill alone and in a batch, within TOL.
5. Outside the hidden region nothing changes, bit for bit. Inside, values are within [0, 1], and whole 8-bit levels
   when rounded.
6. Twenty real optimiser steps move every parameter of the fill, no encoder weight gets a gradient, and the
   encoder's sha256 is unchanged.
7. The pixel loss does not touch the encoder: the encoder runs zero times in it (`texenc`: once, for its input, and
   without gradient), and twenty steps run with no encoder at hand. Its value equals a plain recomputation.
Checks 6 and 7 use the loss function and the frozen encoder of train_net.py's own steps (fill_net.training_loss,
fill_net.frozen_encoder).
"""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import numpy as np
import torch
from fill_net import (
    KINDS,
    K,
    NetFill,
    NetPairs,
    condition,
    frozen_encoder,
    make_filled,
    pixel_loss,
    training_loss,
    training_views,
)
from learned_fill import held_out, weights_hash
from phase1_common import load, splits, voc_bank
from shapes import ShapeSampler

from data import EVAL, MEAN, STD

BF16 = torch.bfloat16
N = 32
TOL = 0.5 / 255  # pixel units: half an 8-bit level
ok = True


def check(name: str, good: bool, note: str = "") -> None:
    global ok
    ok &= bool(good)
    print(
        f"{'OK  ' if good else 'FAIL'} {name}{': ' + note if note else ''}", flush=True
    )


@torch.no_grad()
def stirred(kind, enc, x, hole) -> NetFill:
    """A fill that depends strongly on the photo: raw values up to 1, logits up to 3, textures of std 0.3."""
    f = NetFill(kind).cuda()
    if f.texture_parameters():
        f.textures.normal_(std=0.3)
    if kind != "resid":
        last = f.net[-1]
        last.weight.normal_()
        seen = {}
        hook = last.register_forward_hook(lambda m, a, o: seen.update(o=o))
        f(x, hole, condition(f, enc, x))
        last.bias.copy_(-seen["o"].mean(0))
        f(x, hole, condition(f, enc, x))
        hook.remove()
        size = seen["o"].abs().max(0).values
        want = torch.tensor([1.0] * 3 + [3.0] * (len(size) - 3), device=size.device)
        last.weight.mul_((want / size)[:, None])
        last.bias.mul_(want / size)
    return f


def optimiser(f, lr=1e-3):
    g = [(f.network_parameters(), lr), (f.texture_parameters(), 1e-2)]
    return torch.optim.Adam([{"params": p, "lr": r} for p, r in g if p])


def to_levels(x):
    """Normalised pixels -> 0 to 255, on the CPU."""
    return 255 * (x.detach().cpu() * STD + MEAN)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kinds", default=",".join(KINDS))
    args = ap.parse_args()
    kinds = args.kinds.split(",")
    assert set(kinds) <= set(KINDS), kinds
    torch.manual_seed(0)
    enc = frozen_encoder()
    check(
        "0 the training script's encoder is frozen",
        not enc.training and not any(p.requires_grad for p in enc.parameters()),
    )
    before = weights_hash(enc)
    tr, hotels, val = splits()
    paths = val[val["query"]].path.to_numpy()[:N]
    q = held_out(paths, voc_bank("a"), 8)
    clean, mean, hole = (q[k].cuda() for k in ("clean", "mean", "hole"))
    calls = []
    enc.backbone.blocks[0].register_forward_hook(lambda m, a, o: calls.append(1))

    def vector(x):
        with torch.no_grad(), torch.autocast("cuda", BF16):
            return enc.vector(x)

    # ---- 0. how the inputs are made
    few = hotels[:8]
    ds = NetPairs(
        tr[tr.hotel_id.isin(set(few))], few, ShapeSampler("mixed"), ("mean",), 0
    )
    good, hidden = True, 0
    for i in range(len(ds)):
        for c, m, h in zip(*ds[i][:3]):
            h = h[0]
            c, m = to_levels(c).round(), to_levels(m).round()
            good &= torch.equal(c[:, ~h], m[:, ~h])
            if h.any():
                hidden += 1
                own = torch.floor(c[:, ~h].double().mean(1) + 1e-9).float()
                good &= bool((m[:, h] == own[:, None]).all())
    check(
        "0 training photos: mean-mask version is right",
        good and hidden > 4,
        f"{hidden} of {2 * len(ds)} photos with something hidden",
    )
    photos = [np.array(EVAL(load(p))) for p in paths]
    holes = [h[0].numpy() for h in q["hole"]]
    rng = np.random.default_rng(1)
    other = []
    for a, h in zip(photos, holes):
        b = a.copy()
        b[h] = rng.integers(0, 256, (int(h.sum()), 3), dtype=np.uint8)
        other.append(b)

    def views(imgs):
        return tuple(
            map(torch.stack, zip(*(training_views(a, h) for a, h in zip(imgs, holes))))
        )

    v1, v2 = views(photos), views(other)
    check(
        "0 held-out queries = what the training code makes",
        torch.equal(v1[0], q["clean"])
        and torch.equal(v1[1], q["mean"])
        and torch.equal(v1[2], q["hole"]),
    )
    probe = NetFill("resid").cuda()
    check(
        "0 whole levels survive fp16 storage",
        torch.equal(probe.snap(mean.half().float()), mean)
        and torch.equal(probe.snap(mean), mean),
    )

    v_mean = vector(mean)
    for kind in kinds:
        # ---- 1. zero residual
        f = NetFill(kind).cuda()
        with torch.no_grad():
            for p in f.texture_parameters():
                p.zero_()
            a, b = (make_filled(f, enc, mean, hole, r) for r in (False, True))
        check(
            f"1 {kind}: zero residual = mean-mask query, bit for bit",
            torch.equal(a, mean)
            and torch.equal(b, mean)
            and torch.equal(vector(b), v_mean),
        )

        # ---- 2. starting values
        f = NetFill(kind).cuda()
        with torch.no_grad():
            dc, w = f.picks(mean, hole, condition(f, enc, mean))
            y = make_filled(f, enc, mean, hole, False)
        shift = (y - mean).abs() * f.std
        noise = f.textures.detach().abs().max().item() if f.texture_parameters() else 0
        check(
            f"2 {kind}: starts at dc = 0, uniform mix, only texture noise",
            (dc is None or bool((dc == 0).all()))
            and (w is None or bool(((w - 1 / K).abs() < 1e-7).all()))
            and shift.max().item() <= noise + 1e-6,
            f"std of the change {255 * ((y - mean) * f.std)[hole.expand_as(y)].std():.2f} levels, "
            f"largest {255 * shift.max():.2f}, largest texture value {255 * noise:.2f}",
        )

        # the formula, written out again photo by photo in pixel units on the CPU
        f = stirred(kind, enc, mean, hole)
        raw = {}
        with torch.no_grad():
            if kind != "resid":
                hook = f.net[-1].register_forward_hook(lambda m, a, o: raw.update(o=o))
            y = to_levels(make_filled(f, enc, mean, hole, False)).double() / 255
            if kind != "resid":
                hook.remove()
        tex = (
            [t.double().cpu() for t in f.textures.detach()]
            if f.texture_parameters()
            else []
        )
        base, worst = to_levels(mean).double() / 255, 0.0
        for i in range(N):
            r = torch.zeros(3, 224, 224, dtype=torch.float64)
            if kind == "resid":
                r += tex[0]
            else:
                o = raw["o"][i].double().cpu().numpy()
                r += torch.from_numpy(0.5 * np.tanh(o[:3])).view(3, 1, 1)
                if len(o) > 3:
                    share = np.exp(o[3:]) / np.exp(o[3:]).sum()
                    assert len(tex) == len(share) == 8
                    for s, t in zip(share, tex):
                        r += s * t
            want = (base[i] + r).clip(0, 1)
            want[:, ~q["hole"][i, 0]] = base[i][:, ~q["hole"][i, 0]]
            worst = max(worst, (y[i] - want).abs().max().item())
        check(
            f"2 {kind}: the formula, recomputed in pixel units",
            worst < 1e-5,
            f"largest difference {255 * worst:.5f} levels",
        )
        if kind in ("colournet", "texnet"):
            with torch.no_grad():
                a, b = f.picks(mean, hole)[0], f.picks(mean, ~hole)[0]
            check(
                f"2 {kind}: the network uses the hidden region",
                (a - b).abs().amax(1).min().item() > 1e-4,
            )

        # ---- 3. nothing hidden leaks
        with torch.no_grad():
            a, b = (
                make_filled(f, enc, v[1].cuda(), v[2].cuda(), True) for v in (v1, v2)
            )
            dc, w = f.picks(mean, hole, condition(f, enc, mean))
        spread = "" if dc is None else f", dc spread over photos {dc.std(0).tolist()}"
        spread += "" if w is None else f", largest weight {w.max():.2f}"
        check(
            f"3 {kind}: hidden content does not matter",
            not torch.equal(v1[0], v2[0])
            and torch.equal(a, b)
            and torch.equal(vector(a), vector(b)),
            f"the clean photos differ by up to {(v1[0] - v2[0]).abs().max():.1f}{spread}",
        )
        if dc is not None:
            check(
                f"3 {kind}: the stirred fill does depend on the photo",
                dc.std(0).min().item() > 0.02,
            )

        # ---- 4. independent of the batch
        with torch.no_grad():
            many = make_filled(f, enc, mean, hole, False)
            one = torch.cat(
                [
                    make_filled(f, enc, mean[i : i + 1], hole[i : i + 1], False)
                    for i in range(N)
                ]
            )
            r_many, r_one = (
                f.compose(many, hole, 0, True),
                f.compose(one, hole, 0, True),
            )
        d = ((many - one).abs() * f.std).max().item()
        moved = (r_many != r_one)[hole.expand_as(many)].float().mean().item()
        check(
            f"4 {kind}: same fill alone and in a batch of {N}",
            d < TOL,
            f"largest difference {255 * d:.4f} levels (tolerance {255 * TOL:.1f}), {100 * moved:.3f}% of the "
            f"rounded hidden values differ",
        )

        # ---- 5. where and in which range
        with torch.no_grad():
            r = make_filled(f, enc, mean, hole, True)
        out = ~hole.expand_as(r)
        lo, hi = f.levels[:, :1, None], f.levels[:, -1:, None]
        inside = to_levels(r)[~out.cpu()]
        ends = ((inside < 0.5) | (inside > 254.5)).float().mean().item()
        check(
            f"5 {kind}: untouched outside, valid 8-bit pixels inside",
            torch.equal(r[out], mean[out])
            and torch.equal(many[out], mean[out])
            and all(bool(((z >= lo) & (z <= hi)).all()) for z in (r, many))
            and torch.equal(f.snap(r), r)
            and (inside - inside.round()).abs().max().item() < 1e-3,
            f"{100 * ends:.1f}% of the hidden values at 0 or 255",
        )

        # ---- 6. real steps, embedding loss
        f = NetFill(kind).cuda()
        start = {n: p.detach().clone() for n, p in f.named_parameters()}
        opt, losses = optimiser(f), []
        for _ in range(20):
            loss = training_loss(f, enc, clean, mean, hole, pixel=False)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        still = [n for n, p in f.named_parameters() if torch.equal(p, start[n])]
        check(
            f"6 {kind}: 20 steps move every parameter, no encoder weight has a gradient",
            not still and all(p.grad is None for p in enc.parameters()),
            f"loss {losses[0]:.4f} -> {losses[-1]:.4f}"
            + (f", NOT MOVED {still}" if still else ""),
        )
        check(
            f"6 {kind}: encoder sha256 unchanged",
            weights_hash(enc) == before,
            before[:16],
        )

        # ---- 7. the pixel loss
        f = stirred(kind, enc, mean, hole)
        calls.clear()
        y = make_filled(f, enc, mean, hole, False)
        n_input = len(calls)
        calls.clear()
        loss = training_loss(f, enc, clean, mean, hole, pixel=True)
        loss.backward()
        h = hole.cpu().expand_as(y)
        plain = (to_levels(y)[h] - to_levels(clean)[h]).abs().double().mean() / 255
        check(
            f"7 {kind}: no encoder in the pixel loss, and its value is right",
            n_input == (kind == "texenc")
            and len(calls) == n_input
            and loss.item() == pixel_loss(y, clean, hole, f.std).item()
            and all(p.grad is None for p in enc.parameters())
            and abs(loss.item() - plain.item()) < 1e-5,
            f"encoder runs: {n_input} for the input, {len(calls) - n_input} more in the step; loss {loss.item():.5f}, "
            f"recomputed {plain:.5f}",
        )
        f = NetFill(kind).cuda()
        start = {n: p.detach().clone() for n, p in f.named_parameters()}
        vec = condition(f, enc, mean)
        assert vec is None or not vec.requires_grad
        # no encoder at hand: a stand-in that can only repeat the saved input of `texenc`
        stand_in = None if vec is None else SimpleNamespace(vector=lambda x: vec)
        opt = optimiser(f)
        calls.clear()
        for _ in range(20):
            loss = training_loss(f, stand_in, clean, mean, hole, pixel=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        still = [n for n, p in f.named_parameters() if torch.equal(p, start[n])]
        check(
            f"7 {kind}: 20 pixel-loss steps without the encoder",
            not still and not calls and weights_hash(enc) == before,
        )
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
