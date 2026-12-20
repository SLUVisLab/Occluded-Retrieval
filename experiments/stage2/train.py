"""Train a stage-2 query encoder on the hotel-trained DINOv3 (notes/specs/stage2.md).

  python train.py prep                                  # cache held-out gallery vectors (once)
  python train.py run --method inpaint --k 8 --name fi-k8
  python train.py run --method masktoken --name masktoken
  python train.py run --method occl --name occl
  python train.py run --method occl --clean_train --name occl-clean   # control: no silhouettes
  python train.py run --method inpaint_ft --k 8 --name fi-ft-k8       # predictor + encoder fine-tuned
  python train.py run ... --smoke 20                    # 20 steps + one validation, nothing saved

Every step: 64 hotels x 2 photos. The frozen encoder on the clean photos gives the targets.
Loss = w_feat * hidden-patch block-k features (inpaint only; per-token layer-normed MSE)
     + w_dist * (1 - cos(query vector, clean vector of the same photo))
     + w_ret  * the baselines author's selectively contrastive triplet loss, asymmetric: each
                occluded query against the frozen clean vectors of the batch; the positive is
                the other photo of the same hotel.
Batches are random hotels (no look-alike batches, unlike the baselines author's training).
Learning-rate schedule as theirs: 500-step warm-up, cosine over a fixed time budget.

Model selection: the 500 held-out queries with one fixed black silhouette each (data.ValQueries)
against the held-out gallery (frozen clean vectors, their own visit removed), R@1 + R@10, as
in their validate(). Outputs: <DATA_ROOT>/stage2/runs/<name>/{log.jsonl, best.pt, args.json}.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT
from model import (
    FeatureInpainter,
    Hotel,
    MaskTokenAdapter,
    OcclusionTrained,
    n_trainable,
)

from data import Gallery, Pairs, ValQueries, splits

OUT = DATA_ROOT / "stage2"
GAL = OUT / "heldout_gallery.npy"


class Batches:
    def __init__(self, n, p):
        self.n, self.p = n, p

    def __len__(self):
        return self.n // self.p

    def __iter__(self):
        order = np.random.permutation(self.n)
        for b in range(len(self)):
            yield order[b * self.p : (b + 1) * self.p].tolist()


def sct_asym(q, g, lab, t=0.1, lam=1.0):
    """q, g: (2P, D) normalised; row i of q and row (i + P) % 2P of g are the same hotel."""
    P = len(q) // 2
    S = q @ g.T
    idx = torch.arange(2 * P, device=q.device)
    sp = S[idx, (idx + P) % (2 * P)]
    sn = S.masked_fill(lab[:, None] == lab[None], -2).max(1).values
    hard = sn >= sp
    return torch.where(hard, lam * sn, F.softplus((sn - sp) / t)).mean(), hard.float().mean()


def token_ln(x):
    return F.layer_norm(x.float(), x.shape[-1:])


def build(method, k, enc):
    if method == "inpaint":
        return FeatureInpainter(enc, k)
    if method == "inpaint_ft":
        return FeatureInpainter(enc, k, train_enc=True)
    if method == "masktoken":
        return MaskTokenAdapter(enc)
    if method == "occl":
        return OcclusionTrained(enc)
    raise ValueError(method)


@torch.no_grad()
def heldout_vectors(fn, ds, bs=128, workers=16):
    out = []
    for batch in DataLoader(ds, batch_size=bs, num_workers=workers):
        with torch.autocast("cuda", torch.bfloat16):
            out.append(fn(batch).float())
    return torch.cat(out)


@torch.no_grad()
def recall(qv, val, gal):
    """R@1, R@10 as in the baselines author's validate(): gallery = non-query held-out photos,
    the query's own visit removed."""
    qi = torch.from_numpy(np.flatnonzero(val["query"].to_numpy())).cuda()
    h = torch.from_numpy(val.hotel_id.to_numpy()).cuda()
    v = torch.from_numpy(val.groupby(["hotel_id", "visit"]).ngroup().to_numpy()).cuda()
    S = qv.cuda() @ gal.cuda().T
    S[v[qi][:, None] == v[None]] = -2
    S[:, qi] = -2
    hit = h[S.topk(10, dim=1).indices] == h[qi][:, None]
    return round(100 * hit[:, 0].float().mean().item(), 2), round(100 * hit.any(1).float().mean().item(), 2)


def prep(args):
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, val = splits()
    enc = Hotel().cuda().eval()
    t0 = time.time()
    gal = heldout_vectors(lambda x: enc.vector(x.cuda()), Gallery(val.path), workers=args.workers)
    gal = gal.cpu()
    np.save(GAL, gal.half().numpy())
    qp = val[val["query"]].path.to_numpy()
    res = {"clean": recall(gal[val["query"].to_numpy()], val, gal)}
    for mode in ("black", "white"):
        ds = ValQueries(qp, fill_mode=mode)
        res[f"occluded_{mode}"] = recall(heldout_vectors(lambda b: enc.vector(b[1].cuda()), ds, workers=args.workers), val, gal)
    print(f"held-out gallery {len(gal)} vectors in {time.time() - t0:.0f} s; frozen encoder R@1/R@10: {res}")
    (OUT / "heldout_frozen.json").write_text(json.dumps(res, indent=1))


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = OUT / "runs" / args.name
    if not args.smoke:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    tr, hotels, val = splits()
    gal = torch.from_numpy(np.load(GAL)).float()
    vq = ValQueries(val[val["query"]].path.to_numpy(), fill_mode="black")

    teacher = Hotel().cuda().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    # the inpainter may share the frozen teacher (it never changes it); the mask-token adapter
    # patches LoRA into its encoder's blocks and the occlusion-trained encoder is fine-tuned, so both get their own copy
    # inpaint_ft deep-copies the teacher it is given, so it never changes the teacher either
    model = build(args.method, args.k, teacher if args.method.startswith("inpaint") else Hotel()).cuda()
    finetune = args.method in ("occl", "inpaint_ft")  # methods whose whole encoder trains
    if finetune:
        params = [
            {"params": model.enc.backbone.parameters(), "lr": args.backbone_lr},
            {"params": model.enc.head.parameters(), "lr": args.lr},
        ]
        if args.method == "inpaint_ft":
            params.append({"params": model.pred.parameters(), "lr": args.lr})
    else:
        params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    base = [g["lr"] for g in opt.param_groups]
    print(f"{args.method} k={args.k}: {n_trainable(model) / 1e6:.2f}M trainable; train {len(tr)} photos / {len(hotels)} hotels", flush=True)

    def val_fn():
        model.eval()
        qv = heldout_vectors(lambda b: model(b[1].cuda(), b[2].cuda()), vq, workers=args.workers)
        model.train()
        if not finetune:
            model.enc.eval()  # frozen parts stay in eval mode
        return recall(qv, val, gal)

    ds = Pairs(tr, hotels)
    wif = lambda w: np.random.seed((torch.initial_seed() + w) % 2**32)

    def log(r):
        if not args.smoke:
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")

    r0 = val_fn()
    print(f"val before training R@1/R@10 {r0}", flush=True)
    log({"step": 0, "hours": 0.0, "val": r0})
    best, step, t0, frac = -1.0, 0, time.time(), 0.0
    model.train()
    if not finetune:
        model.enc.eval()
    while frac < 1:
        dl = DataLoader(ds, batch_sampler=Batches(len(hotels), args.p), num_workers=args.workers,
                        pin_memory=True, worker_init_fn=wif, persistent_workers=False)
        sums, n, te = {}, 0, time.time()
        for clean, occ, hid, i in dl:
            frac = min(1.0, (time.time() - t0) / (args.hours * 3600))
            s = min(1.0, (step + 1) / 500) * 0.5 * (1 + math.cos(math.pi * frac))
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * s
            clean = torch.cat([clean[:, 0], clean[:, 1]]).cuda(non_blocking=True)
            occ = torch.cat([occ[:, 0], occ[:, 1]]).cuda(non_blocking=True)
            hid = torch.cat([hid[:, 0], hid[:, 1]]).cuda(non_blocking=True)
            if args.clean_train:  # control: same recipe, nothing pasted, nothing hidden
                occ, hid = clean, torch.zeros_like(hid)
            lab = torch.cat([i, i]).cuda()
            with torch.autocast("cuda", torch.bfloat16):
                with torch.no_grad():
                    mid, fin = teacher.forward_tokens(clean, upto=args.k if args.method.startswith("inpaint") else None)
                    g = teacher.readout(fin)
                if args.method.startswith("inpaint"):
                    q, pred = model(occ, hid, return_pred=True)
                else:
                    q = model(occ, hid)
            terms = {}
            if args.method.startswith("inpaint") and hid.any():
                tgt = mid[:, teacher.npt :][hid]
                terms["feat"] = F.mse_loss(token_ln(pred[hid]), token_ln(tgt))
            terms["dist"] = (1 - (q.float() * g.float()).sum(-1)).mean()
            terms["ret"], hard = sct_asym(q.float(), g.float(), lab)
            w = {"feat": args.w_feat, "dist": args.w_dist, "ret": args.w_ret}
            loss = sum(w[k] * v for k, v in terms.items())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g_ in opt.param_groups for p in g_["params"]], 1.0)
            opt.step()
            for k_, v in terms.items():
                sums[k_] = sums.get(k_, 0.0) + v.item()
            sums["hard"] = sums.get("hard", 0.0) + hard.item()
            n += 1
            step += 1
            if step % 50 == 0 or (args.smoke and step <= 3):
                msg = " ".join(f"{k_} {v / n:.4f}" for k_, v in sums.items())
                print(f"step {step} {msg} {n * 2 * args.p / (time.time() - te):.0f} img/s "
                      f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G", flush=True)
            if (args.smoke and step >= args.smoke) or frac >= 1 or (not args.smoke and step % args.val_every == 0):
                break
        r = val_fn()
        hrs = (time.time() - t0) / 3600
        rec = {"step": step, "hours": round(hrs, 3), "val": r, **{k_: round(v / max(n, 1), 4) for k_, v in sums.items()}}
        print(f"== step {step} ({hrs:.2f} h) val R@1/R@10 {r}", flush=True)
        log(rec)
        if args.smoke:
            break
        if r[0] + r[1] > best:
            best = r[0] + r[1]
            state = {k_: v.detach().cpu() for k_, v in model.named_parameters() if v.requires_grad}
            torch.save({"state": state, "args": vars(args), "step": step, "val": r}, out / "tmp.pt")
            os.replace(out / "tmp.pt", out / "best.pt")
    print("TRAIN DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run"])
    ap.add_argument("--method", choices=["inpaint", "inpaint_ft", "masktoken", "occl"], default="inpaint")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--name", default="dev")
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--p", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone_lr", type=float, default=1e-5)
    ap.add_argument("--w_feat", type=float, default=1.0)
    ap.add_argument("--w_dist", type=float, default=1.0)
    ap.add_argument("--w_ret", type=float, default=1.0)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--clean_train", action="store_true",
                    help="train on clean photos only (control for the occlusion-trained encoder)")
    args = ap.parse_args()
    prep(args) if args.cmd == "prep" else run(args)


if __name__ == "__main__":
    main()
