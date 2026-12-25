"""Stage 4, rung 2: train one fill that depends on the photo, through the frozen encoder (notes/specs/stage4.md).

  python experiments/stage4/train_net.py --kind texnet --seed 0           # run texnet-s0, with the settings below
  python experiments/stage4/train_net.py --kind texnet --seed 0 --pixel   # its control of Q66: run texnet-s0-px
  python experiments/stage4/train_net.py --kind colournet --lr 0.001 --name tune2-colournet-lr0.001
  python experiments/stage4/train_net.py --table                          # held-out scores of all finished runs, no GPU

What is trained: the fill's own numbers only (fill_net.py: residual textures and a small network). The encoder is
the frozen one, in eval mode, with no gradient on its weights; their sha256 is taken before and after the run, and
the run stops with an error if it changed.

Objective, one of two, never both:
- embedding (default), as rung 1: 1 - cos(vector of the filled photo, vector of the same photo clean).
- pixel (--pixel, the control of Q66): the mean absolute difference in pixel units between the fill and the clean
  photo over the hidden pixels of the batch. No encoder is in this loss. (`texenc` still reads the frozen encoder's
  vector of the mean-mask query as an input, without gradient.)

Data: rung 1's (stage 3's, imported): the training hotels, 64 hotels x 2 photos per step, stage 2's augmentations, a
new occlusion mask per photo from the `mixed` sampler. The mean-mask version of a photo is painted by stage 3's own
function. All kinds and both objectives see the same photos, augmentations and occlusion masks for a given seed and
number of workers.

Optimiser, as rung 1: Adam without weight decay, gradients clipped at norm 1.0 (over all trained numbers together),
warm-up then cosine to zero. Residual textures use learning rate 0.01, rung 1's pick for a texture; the network has
its own (--lr).

Checkpoint: every --val_every steps the 500 held-out queries, each with one fixed VOC-A occlusion mask, are filled
(filled pixels rounded to 8 bits) and searched. best.pt = the best R@1 + R@10, ties by the lower held-out loss. For
a pixel-loss control best.pt = the lowest held-out pixel loss; its recall is logged and picks nothing. Dev is never
read here.

Outputs: <DATA_ROOT>/stage4/runs2/<name>/{best.pt, last.pt, log.jsonl, args.json}, and textures.png (0.5 + residual,
clipped to the pixel range) for the kinds with textures. A run cannot be resumed; it takes minutes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from fill_net import (
    KINDS,
    RUNS2,
    K,
    NetFill,
    NetPairs,
    embedding_loss,
    fill_queries,
    frozen_encoder,
    load_net,
    pick_queries,
    pixel_loss,
    run_name,
    training_loss,
)
from learned_fill import held_out, stage3_train, weights_hash
from phase1_common import GAL, encode, recall, splits, voc_bank
from PIL import Image
from shapes import ShapeSampler
from torch.utils.data import DataLoader

BF16 = torch.bfloat16
TEXTURE_LR = 1e-2
# kind -> (learning rate of its network, steps); picked on the held-out hotels, seed 0 (see the docstring's rule)
SETTINGS = {
    "resid": (0.0, 2000),
    "colournet": (3e-4, 6000),
    "texnet": (3e-4, 2000),
    "texenc": (3e-3, 2000),
}


def pick_key(rec: dict, pixel: bool) -> tuple:
    """Sort key of one held-out check: larger is better."""
    if pixel:
        return (-rec["val_px"],)
    return round(sum(rec["val"]), 6), -rec["val_loss"]


def table() -> None:
    """Best check of every run by the rule of its objective, from the logs."""
    print(
        f"{'run':<30}{'net lr':>8}{'steps':>7}{'best':>6}   VOC-A R@1 / R@10    sum   loss    pixel loss  minutes  GPU"
    )
    for d in sorted(RUNS2.glob("*/log.jsonl")):
        recs = [json.loads(s) for s in d.read_text().splitlines()]
        a = json.loads((d.parent / "args.json").read_text())
        vals = [r for r in recs if "val" in r and r["step"] > 0]
        if not vals:
            continue
        b = max(vals, key=lambda r: pick_key(r, a["pixel"]))
        end = (
            "" if recs[-1].get("event") == "end" else f"  (at step {vals[-1]['step']})"
        )
        print(
            f"{d.parent.name:<30}{a['lr']:>8g}{a['steps']:>7}{b['step']:>6}   {b['val'][0]:5.1f} / {b['val'][1]:5.1f}"
            f"     {sum(b['val']):5.1f}  {b['val_loss']:.4f}  {b['val_px']:.4f}    {vals[-1]['minutes']:6.1f}  {a['gpu']}{end}"
        )


def save_textures(fill: NetFill, path) -> None:
    """The residual textures side by side, as 0.5 + residual."""
    t = (0.5 + fill.textures.detach().cpu()).clamp(0, 1)
    t = (255 * t).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    rows = [np.concatenate(t[i : i + 4], 1) for i in range(0, len(t), 4)]
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--pixel", action="store_true", help="pixel loss alone (Q66)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="", help="default: <kind>-s<seed>[-px]")
    ap.add_argument("--steps", type=int, default=None, help="default: SETTINGS")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--val_every", type=int, default=None, help="default: steps / 10")
    ap.add_argument("--p", type=int, default=64, help="hotels per step (2 photos each)")
    ap.add_argument(
        "--lr", type=float, default=None, help="of the network; default: SETTINGS"
    )
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.table:
        return table()
    if args.kind is None:
        ap.error("--kind is required")
    lr, steps = SETTINGS[args.kind]
    args.lr = lr if args.lr is None else args.lr
    args.steps = args.steps or steps
    args.val_every = args.val_every or args.steps // 10
    args.name = args.name or run_name(args.kind, args.seed, args.pixel)
    args.texture_lr = TEXTURE_LR
    warmup = min(args.warmup, max(1, args.steps // 10))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # without this the backward pass of a convolution differs from run to run
    torch.backends.cudnn.deterministic = True
    gpu = torch.cuda.get_device_name()
    out = RUNS2 / args.name
    if (out / "log.jsonl").exists() and not args.overwrite:
        raise SystemExit(f"{out.name} already has a log; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").write_text("")
    (out / "args.json").write_text(
        json.dumps({**vars(args), "warmup_used": warmup, "gpu": gpu}, indent=1)
    )

    def log(r):
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")

    fill = NetFill(args.kind).cuda()  # drawn right after seeding
    torch.manual_seed(args.seed)  # the kinds draw different amounts: same data for all
    enc = frozen_encoder()
    before = weights_hash(enc)

    tr, hotels, val = splits()
    gal = torch.from_numpy(np.load(GAL)).float()
    t0 = time.time()
    hq = held_out(val[val["query"]].path.to_numpy(), voc_bank("a"), args.workers)
    print(f"held-out queries built, {time.time() - t0:.0f} s", flush=True)
    v_clean = encode(enc.vector, hq["clean"], BF16)

    def score(x):
        """Held-out queries -> (R@1, R@10), embedding loss, pixel loss."""
        v = encode(enc.vector, x, BF16)
        px = pixel_loss(x, hq["clean"], hq["hole"], fill.std.cpu())
        return (
            recall(v, val, gal),
            round(embedding_loss(v, v_clean).item(), 4),
            round(px.item(), 5),
        )

    refs = {k: score(hq[k]) for k in ("mean", "clean")}
    print(
        f"held-out VOC-A R@1/R@10, loss, pixel loss: mean-mask query {refs['mean']}, clean query {refs['clean']}",
        flush=True,
    )

    def validate():
        fill.eval()
        r, vl, vp = score(fill_queries(fill, enc, hq["mean"], hq["hole"]))
        rec = {"val": r, "val_loss": vl, "val_px": vp}
        dc, w = pick_queries(fill, enc, hq["mean"], hq["hole"])
        if dc is not None:
            rec["dc_levels"] = [round(c, 1) for c in (255 * dc.abs().mean(0)).tolist()]
        if w is not None:  # 1 = all textures used alike on a photo, 0 = one only
            h = -(w * w.clamp(min=1e-12).log()).sum(1) / math.log(K)
            rec["mix_entropy"] = round(h.mean().item(), 3)
            rec["mix_mean"] = [round(c, 3) for c in w.mean(0).tolist()]
        if fill.texture_parameters():
            t = fill.textures.detach()
            rec["texture_std_levels"] = round(255 * t.std().item(), 1)
        fill.train()
        return rec

    groups = [
        {"params": fill.network_parameters(), "base": args.lr},
        {"params": fill.texture_parameters(), "base": TEXTURE_LR},
    ]
    opt = torch.optim.Adam([{**g, "lr": g["base"]} for g in groups if g["params"]])
    n_par = sum(p.numel() for p in fill.parameters())
    ds = NetPairs(tr, hotels, ShapeSampler("mixed"), ("mean",), args.seed)
    rec = validate()
    log(
        {
            "event": "start",
            "gpu": gpu,
            "step": 0,
            **rec,
            "refs": refs,
            "encoder_sha256": before,
            "trained_numbers": n_par,
        }
    )
    print(
        f"{args.name} on {gpu}: {n_par} trainable numbers, objective {'PIXEL' if args.pixel else 'embedding'}, network lr "
        f"{args.lr}, texture lr {TEXTURE_LR}, {args.steps} steps x {2 * args.p} photos; before training {rec}",
        flush=True,
    )

    wif = lambda w: np.random.seed((torch.initial_seed() + w) % 2**32)
    best, step, epoch, total, n, wait, busy = None, 0, 0, 0.0, 0, 0.0, 0.0
    t_start = time.time()
    while step < args.steps:
        ds.epoch = epoch
        epoch += 1
        it = iter(
            DataLoader(
                ds,
                batch_sampler=stage3_train.Batches(len(hotels), args.p),
                num_workers=args.workers,
                pin_memory=True,
                worker_init_fn=wif,
            )
        )
        while step < args.steps:
            t_a = time.time()
            batch = next(it, None)
            if batch is None:
                break
            wait += time.time() - t_a
            clean, mean, hole = (
                b.flatten(0, 1).cuda(non_blocking=True) for b in batch[:3]
            )
            for g in opt.param_groups:
                g["lr"] = g["base"] * stage3_train.lr_scale(step, args.steps, warmup)
            loss = training_loss(fill, enc, clean, mean, hole, args.pixel)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fill.parameters(), 1.0)
            opt.step()
            total += loss.item()  # also syncs, so the timings are real
            n += 1
            step += 1
            busy += time.time() - t_a
            if step % args.log_every == 0:
                print(
                    f"step {step} loss {total / n:.4f} {n / busy:.2f} steps/s (data wait {100 * wait / busy:.0f}%) "
                    f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G",
                    flush=True,
                )
            if step % args.val_every == 0 or step == args.steps:
                rec = {
                    "step": step,
                    "minutes": round((time.time() - t_start) / 60, 2),
                    "steps_per_s": round(n / busy, 2),
                    "loss": round(total / n, 4),
                    **validate(),
                }
                print(
                    f"== step {step} ({rec['minutes']:.1f} min) VOC-A R@1/R@10 {rec['val']}, loss {rec['val_loss']}, "
                    f"pixel loss {rec['val_px']}, "
                    + ", ".join(
                        f"{k} {rec[k]}"
                        for k in ("dc_levels", "mix_entropy", "texture_std_levels")
                        if k in rec
                    ),
                    flush=True,
                )
                log(rec)
                total, n, wait, busy = 0.0, 0, 0.0, 0.0
                ck = {
                    "state": {
                        k: v.detach().cpu() for k, v in fill.state_dict().items()
                    },
                    "args": vars(args),
                    "encoder_sha256": before,
                    **{k: rec[k] for k in ("step", "val", "val_loss", "val_px")},
                }
                torch.save(ck, out / "tmp.pt")
                os.replace(out / "tmp.pt", out / "last.pt")
                if best is None or pick_key(rec, args.pixel) > best:
                    best = pick_key(rec, args.pixel)
                    torch.save(ck, out / "tmp.pt")
                    os.replace(out / "tmp.pt", out / "best.pt")

    after = weights_hash(enc)
    grads = [k for k, p in enc.named_parameters() if p.grad is not None]
    log(
        {
            "event": "end",
            "encoder_sha256": after,
            "encoder_unchanged": after == before,
            "encoder_grads": len(grads),
        }
    )
    print(
        f"encoder sha256 before {before[:16]}, after {after[:16]}; weights with a gradient: {len(grads)}"
    )
    if after != before or grads:
        raise SystemExit("ENCODER CHANGED: this run is invalid")
    if fill.texture_parameters():
        save_textures(load_net(args.name)[0], out / "textures.png")
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
