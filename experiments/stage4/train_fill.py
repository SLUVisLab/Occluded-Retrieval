"""Stage 4, rung 1: train one learned fill through the frozen encoder (notes/specs/stage4.md, Q60 to Q70).

  python experiments/stage4/train_fill.py --kind colour --seed 0      # run colour-s0, with the settings picked below
  python experiments/stage4/train_fill.py --kind texture --seed 1
  python experiments/stage4/train_fill.py --kind token --seed 2
  python experiments/stage4/train_fill.py --kind colour --steps 300 --val_every 100 --name smoke-colour
  python experiments/stage4/train_fill.py --table                     # held-out scores of all finished runs, no GPU

What is trained: the fill's own numbers only (learned_fill.py: 3, 150,528 or 768 of them). The encoder is the
frozen one for both sides, in eval mode, with no gradient on its weights; their sha256 is taken before and after
the run, and the run stops with an error if it changed.

Objective: the first loss of Experiment 2 (`dist` in stage2/train.py), alone:
  1 - cos(vector of the filled photo, vector of the same photo clean), averaged over the batch.
No retrieval loss, no pixel loss, no "look natural" term.

Data: stage 3's, imported. The training hotels, 64 hotels x 2 photos per step, stage 2's augmentations, and a new
occlusion mask per photo from the `mixed` sampler (10% of photos get none, 10% two).

Optimiser: Adam without weight decay (decay would pull a colour towards black), gradients clipped at norm 1.0,
stage 3's schedule (warm-up, then cosine to zero). After each step pixel values are put back into [0, 1].

Checkpoint, as stage 3 picks it: every --val_every steps the 500 held-out queries, each with one fixed VOC-A
occlusion mask, are filled (pixels rounded to 8 bits) and searched; best.pt = best R@1 + R@10. The same queries
as mean-mask and clean queries are logged once, for reference. Learning rate and initialisation were picked the
same way, on seed 0: the setting whose best checkpoint has the highest R@1 + R@10, ties by the lower held-out
loss at that checkpoint. The winners are the defaults in SETTINGS. For the texture and the token, 6,000 steps did not
beat 2,000 by the same rule, so every run has 2,000. Dev is never read here.

Outputs: <DATA_ROOT>/stage4/runs/<name>/{best.pt, last.pt, log.jsonl, args.json}, and fill.png for the pixel
fills. A run cannot be resumed; it takes minutes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from learned_fill import (
    KINDS,
    RUNS,
    FillPairs,
    encode_filled,
    held_out,
    load_fill,
    make_fill,
    run_name,
    stage3_train,
    weights_hash,
)
from phase1_common import GAL, Hotel, encode, recall, splits, voc_bank
from PIL import Image
from shapes import ShapeSampler
from torch.utils.data import DataLoader

BF16 = torch.bfloat16
# kind -> (learning rate, initialisation), picked on the held-out hotels (see above)
SETTINGS = {
    "colour": (1e-1, "random"),
    "texture": (1e-2, "grey"),
    "token": (1e-1, "random"),
}


def table() -> None:
    """Best checkpoint of every run, from the logs."""
    print(
        f"{'run':<28}{'lr':>8} {'init':<7}{'steps':>6}{'best':>6}   VOC-A R@1 / R@10   loss    minutes  GPU"
    )
    for d in sorted(RUNS.glob("*/log.jsonl")):
        recs = [json.loads(s) for s in d.read_text().splitlines()]
        a = json.loads((d.parent / "args.json").read_text())
        vals = [r for r in recs if "val" in r and r["step"] > 0]
        if not vals:
            continue
        b = max(vals, key=lambda r: r["val"][0] + r["val"][1])
        print(
            f"{d.parent.name:<28}{a['lr']:>8g} {a['init']:<7}{a['steps']:>6}{b['step']:>6}"
            f"   {b['val'][0]:5.1f} / {b['val'][1]:5.1f}     {b['val_loss']:.4f}  {vals[-1]['minutes']:6.1f}  {a['gpu']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="", help="default: <kind>-s<seed>")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--val_every", type=int, default=200)
    ap.add_argument("--p", type=int, default=64, help="hotels per step (2 photos each)")
    ap.add_argument("--lr", type=float, default=None, help="default: SETTINGS")
    ap.add_argument("--init", choices=["random", "grey"], default=None)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.table:
        return table()
    if args.kind is None:
        ap.error("--kind is required")
    lr, init = SETTINGS[args.kind]
    args.lr = lr if args.lr is None else args.lr
    args.init = args.init or init
    args.name = args.name or run_name(args.kind, args.seed)
    warmup = min(args.warmup, max(1, args.steps // 10))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu = torch.cuda.get_device_name()
    out = RUNS / args.name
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

    fill = make_fill(args.kind, args.init).cuda()  # drawn right after seeding
    enc = Hotel().cuda().eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    before = weights_hash(enc)

    tr, hotels, val = splits()
    gal = torch.from_numpy(np.load(GAL)).float()
    t0 = time.time()
    hq = held_out(val[val["query"]].path.to_numpy(), voc_bank("a"), args.workers)
    print(f"held-out queries built, {time.time() - t0:.0f} s", flush=True)
    v_clean = encode(enc.vector, hq["clean"], BF16)
    refs = {}
    for k in ("mean", "clean"):
        v = encode(enc.vector, hq[k], BF16)
        refs[k] = (
            recall(v, val, gal),
            round((1 - (v * v_clean).sum(-1)).mean().item(), 4),
        )
    print(
        f"held-out VOC-A R@1/R@10, loss: mean-mask query {refs['mean']}, clean query {refs['clean']}",
        flush=True,
    )

    shipped = make_fill(
        args.kind, args.init
    ).cuda()  # the rounded copy that is scored and saved

    def validate():
        shipped.load_state_dict(fill.snapped())
        v = encode_filled(shipped, enc, hq["clean"], hq["hole"], hq["hidden"], BF16)
        return recall(v, val, gal), round((1 - (v * v_clean).sum(-1)).mean().item(), 4)

    def describe():
        s = next(iter(fill.snapped().values()))
        if args.kind == "token":
            return {"norm": round(s.norm().item(), 3)}
        return {"rgb": [round(c, 1) for c in (255 * s.mean((1, 2))).tolist()]}

    opt = torch.optim.Adam(fill.parameters(), lr=args.lr)
    n_par = sum(p.numel() for p in fill.parameters())
    ds = FillPairs(tr, hotels, ShapeSampler("mixed"), ("mean",), args.seed)
    r, vl = validate()
    log(
        {
            "event": "start",
            "gpu": gpu,
            "step": 0,
            "val": r,
            "val_loss": vl,
            "refs": refs,
            "encoder_sha256": before,
            **describe(),
        }
    )
    print(
        f"{args.name} on {gpu}: {n_par} trainable numbers, lr {args.lr}, init {args.init}, {args.steps} steps x "
        f"{2 * args.p} photos; before training R@1/R@10 {r}, loss {vl}, {describe()}",
        flush=True,
    )

    wif = lambda w: np.random.seed((torch.initial_seed() + w) % 2**32)
    best, step, epoch, total, n, wait, busy = -1.0, 0, 0, 0.0, 0, 0.0, 0.0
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
            clean, hole, hidden = (
                b.flatten(0, 1).cuda(non_blocking=True) for b in batch[:3]
            )
            for g in opt.param_groups:
                g["lr"] = args.lr * stage3_train.lr_scale(step, args.steps, warmup)
            with torch.autocast("cuda", BF16):
                with torch.no_grad():
                    target = enc.vector(clean)
                q = fill(enc, clean, hole, hidden)
            loss = (1 - (q.float() * target.float()).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fill.parameters(), 1.0)
            opt.step()
            fill.project()
            total += loss.item()  # also syncs, so the timings are real
            n += 1
            step += 1
            busy += time.time() - t_a
            if step % args.log_every == 0:
                print(
                    f"step {step} loss {total / n:.4f} {n / busy:.2f} steps/s (data wait {100 * wait / busy:.0f}%) "
                    f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G {describe()}",
                    flush=True,
                )
            if step % args.val_every == 0 or step == args.steps:
                r, vl = validate()
                rec = {
                    "step": step,
                    "minutes": round((time.time() - t_start) / 60, 2),
                    "steps_per_s": round(n / busy, 2),
                    "loss": round(total / n, 4),
                    "val": r,
                    "val_loss": vl,
                    **describe(),
                }
                print(
                    f"== step {step} ({rec['minutes']:.1f} min) VOC-A R@1/R@10 {r}, loss {vl}",
                    flush=True,
                )
                log(rec)
                total, n, wait, busy = 0.0, 0, 0.0, 0.0
                ck = {
                    "state": {k: v.cpu() for k, v in shipped.state_dict().items()},
                    "args": vars(args),
                    "step": step,
                    "val": r,
                    "val_loss": vl,
                    "encoder_sha256": before,
                }
                torch.save(ck, out / "tmp.pt")
                os.replace(out / "tmp.pt", out / "last.pt")
                if sum(r) > best:
                    best = sum(r)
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
    if args.kind != "token":
        im = load_fill(args.name)[0].rgb8()
        Image.fromarray(np.broadcast_to(im, (224, 224, 3)).copy()).save(
            out / "fill.png"
        )
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
