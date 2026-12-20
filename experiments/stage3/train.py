"""Stage-3 phase 1: train an occlusion-trained query encoder on varied shapes (notes/specs/stage3.md).

  python experiments/stage3/train.py --mix mixed --seed 0          # occl-mixed-s0, 40,000 steps
  python experiments/stage3/train.py --mix people --seed 1
  python experiments/stage3/train.py --mix rect --seed 2
  python experiments/stage3/train.py --mix mixed --steps 100 --val_every 50 --name smoke-mixed

Stage 2's `occl` method, unchanged except for what the spec changes (Q3, Q12, Q13, Q15, Q29):
the whole encoder is fine-tuned on occluded photos and is never given the mask; the frozen
encoder's vector of the clean photo is the target; same losses (distillation + asymmetric
selectively contrastive triplet), AdamW (weight decay 0.05), lr 1e-4 head / 1e-5 backbone, 64
hotels x 2 photos per step, stage 2's augmentations and hotel pairs.

Changed from stage 2:
- Holes come from shapes.ShapeSampler (`--mix mixed|people|rect`), painted in memory with a fill
  drawn per photo from `--fills` (default: 1/5 each mean, white, black, one random colour, noise).
- A fixed step budget (`--steps`, default 40,000), 500-step warm-up and cosine over the steps
  (the warm-up is cut to a tenth of the steps for very short runs), not a time budget.
- `--seed` seeds torch, numpy, the sampler and the data-loader workers: every training item draws
  from a generator seeded by (seed, epoch, hotel), whatever the worker count.
- Selection: the 500 held-out queries, each with one fixed VOC-A hole (15% to 45%, log-uniform,
  seeded by query position) filled with the photo's mean colour; best.pt = best R@1 + R@10 of
  the checks every `--val_every` steps. The same queries with a fixed training silhouette and
  mean fill are logged as `val_sil`, for reference only (never used to select).

Outputs: <DATA_ROOT>/stage3/runs/<name>/{best.pt, last.pt, log.jsonl, args.json}. A run cannot
be resumed; a run that stops early leaves best.pt and last.pt from its last check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
from phase1_common import (
    AUG,
    GRID,
    RES,
    RUNS,
    HeldOutQueries,
    Hotel,
    OcclusionTrained,
    Pairs,
    Silhouettes,
    encode,
    hidden_patches,
    load,
    splits,
    stage2_train,
    tensors,
    to_tensor,
    voc_bank,
)
from shapes import FILLS, ShapeSampler, fill
from torch.utils.data import DataLoader

Batches, sct_asym, recall = (
    stage2_train.Batches,
    stage2_train.sct_asym,
    stage2_train.recall,
)


class ShapePairs(Pairs):
    """Stage 2's hotel pairs, with holes from a ShapeSampler and fills from `fills`.
    Item = hotel index -> (2, 3, H, W) clean, (2, 3, H, W) occluded, (2, 196) hidden, index.
    The generator of item i in epoch e is seeded by (seed, e, i)."""

    def __init__(self, df, hotels, sampler: ShapeSampler, fills, seed: int):
        super().__init__(
            df,
            hotels,
            sils=sampler.people if sampler.people is not None else Silhouettes(),
        )
        self.sampler, self.fills, self.seed, self.epoch = sampler, tuple(fills), seed, 0

    def one(self, p, rng):
        im = load(p)
        if im is None:
            return None
        a = np.array(AUG(im))
        hole = self.sampler(RES, RES, rng).hole
        return (
            to_tensor(a),
            to_tensor(fill(a, hole, rng, self.fills)[0]),
            hidden_patches(hole),
        )

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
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


def lr_scale(step: int, steps: int, warmup: int) -> float:
    """Warm-up over `warmup` steps, then cosine to 0 at `steps`."""
    return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / steps))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mix", choices=["mixed", "people", "rect"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="", help="default: occl-<mix>-s<seed>")
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument(
        "--fills",
        default=",".join(FILLS),
        help="comma list of mean,white,black,colour,noise",
    )
    ap.add_argument("--p", type=int, default=64, help="hotels per step (2 photos each)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone_lr", type=float, default=1e-5)
    ap.add_argument("--w_dist", type=float, default=1.0)
    ap.add_argument("--w_ret", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.name = args.name or f"occl-{args.mix}-s{args.seed}"
    warmup = min(args.warmup, max(1, args.steps // 10))
    fills = args.fills.split(",")
    assert set(fills) <= set(FILLS), fills

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu = torch.cuda.get_device_name()
    out = RUNS / args.name
    if (out / "log.jsonl").exists() and not args.overwrite:
        raise SystemExit(f"{out} already has a log; pass --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").write_text("")
    (out / "args.json").write_text(
        json.dumps({**vars(args), "warmup_used": warmup, "gpu": gpu}, indent=1)
    )

    def log(r):
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")

    tr, hotels, val = splits()
    gal = torch.from_numpy(np.load(stage2_train.GAL)).float()
    paths = val[val["query"]].path.to_numpy()
    # fixed held-out queries, built once: VOC-A holes + mean fill select; training silhouettes + mean fill for reference
    t0 = time.time()
    xs = {
        "val": tensors(HeldOutQueries(paths, voc_bank("a"), "mean"), args.workers)[1],
        "val_sil": tensors(HeldOutQueries(paths, Silhouettes(), "mean"), args.workers)[
            1
        ],
    }
    print(f"held-out queries built, {time.time() - t0:.0f} s", flush=True)

    teacher = Hotel().cuda().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model = OcclusionTrained(Hotel()).cuda()  # never given the mask
    opt = torch.optim.AdamW(
        [
            {"params": model.enc.backbone.parameters(), "lr": args.backbone_lr},
            {"params": model.enc.head.parameters(), "lr": args.lr},
        ],
        weight_decay=0.05,
    )
    base = [g["lr"] for g in opt.param_groups]
    sampler = ShapeSampler(args.mix)
    ds = ShapePairs(tr, hotels, sampler, fills, args.seed)
    print(
        f"{args.name} on {gpu}: mix {args.mix}, fills {fills}, {args.steps} steps; "
        f"train {len(tr)} photos / {len(hotels)} hotels",
        flush=True,
    )

    def validate():
        model.eval()
        r = {
            k: recall(encode(model.enc.vector, x, torch.bfloat16), val, gal)
            for k, x in xs.items()
        }
        model.train()
        return r

    wif = lambda w: np.random.seed((torch.initial_seed() + w) % 2**32)
    r = validate()
    print(
        f"val before training: VOC-A mean R@1/R@10 {r['val']}, silhouette mean {r['val_sil']}",
        flush=True,
    )
    log(
        {
            "event": "start",
            "gpu": gpu,
            "step": 0,
            "val": r["val"],
            "val_sil": r["val_sil"],
        }
    )

    best, step, epoch = -1.0, 0, 0
    sums, n, train_s, wait_s = {}, 0, 0.0, 0.0
    t_start = time.time()
    model.train()
    while step < args.steps:
        ds.epoch = epoch
        epoch += 1
        dl = DataLoader(
            ds,
            batch_sampler=Batches(len(hotels), args.p),
            num_workers=args.workers,
            pin_memory=True,
            worker_init_fn=wif,
        )
        it = iter(dl)
        while step < args.steps:
            t_a = time.time()
            try:
                clean, occ, _, i = next(it)
            except StopIteration:
                break
            t_b = time.time()
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * lr_scale(step, args.steps, warmup)
            clean = torch.cat([clean[:, 0], clean[:, 1]]).cuda(non_blocking=True)
            occ = torch.cat([occ[:, 0], occ[:, 1]]).cuda(non_blocking=True)
            lab = torch.cat([i, i]).cuda()
            with torch.autocast("cuda", torch.bfloat16):
                with torch.no_grad():
                    g_ = teacher.readout(teacher.forward_tokens(clean)[1])
                q = model(occ)
            dist = (1 - (q.float() * g_.float()).sum(-1)).mean()
            ret, hard = sct_asym(q.float(), g_.float(), lab)
            loss = args.w_dist * dist + args.w_ret * ret
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], 1.0
            )
            opt.step()
            for k, v in (("dist", dist), ("ret", ret), ("hard", hard)):
                sums[k] = (
                    sums.get(k, 0.0) + v.item()
                )  # also syncs, so the timings below are real
            n += 1
            step += 1
            wait_s += t_b - t_a
            train_s += time.time() - t_a
            if step % args.log_every == 0:
                print(
                    f"step {step} "
                    + " ".join(f"{k} {v / n:.4f}" for k, v in sums.items())
                    + f" {n / train_s:.2f} steps/s (data wait {100 * wait_s / train_s:.0f}%) "
                    f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G",
                    flush=True,
                )
            if step % args.val_every == 0 or step == args.steps:
                r = validate()
                sel = r["val"][0] + r["val"][1]
                rec = {
                    "step": step,
                    "hours": round((time.time() - t_start) / 3600, 3),
                    "steps_per_s": round(n / train_s, 3),
                    "data_wait": round(wait_s / train_s, 3),
                    "gpu": gpu,
                    "val": r["val"],
                    "val_sil": r["val_sil"],
                    **{k: round(v / n, 4) for k, v in sums.items()},
                }
                print(
                    f"== step {step} ({rec['hours']:.2f} h) VOC-A mean R@1/R@10 {r['val']}, "
                    f"silhouette mean (reference) {r['val_sil']}",
                    flush=True,
                )
                log(rec)
                sums, n, train_s, wait_s = {}, 0, 0.0, 0.0
                state = {
                    k: v.detach().cpu()
                    for k, v in model.named_parameters()
                    if v.requires_grad
                }
                ck = {
                    "state": state,
                    "args": vars(args),
                    "step": step,
                    "val": r["val"],
                    "val_sil": r["val_sil"],
                }
                torch.save(ck, out / "tmp.pt")
                if sel > best:
                    best = sel
                    shutil.copyfile(out / "tmp.pt", out / "tmp_best.pt")
                    os.replace(out / "tmp_best.pt", out / "best.pt")
                os.replace(out / "tmp.pt", out / "last.pt")
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
