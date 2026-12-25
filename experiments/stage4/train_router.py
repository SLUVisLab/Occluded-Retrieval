"""Stage 4, follow-up check to rung 2: can several textures help when they can grow apart? (fill_router.py: `texkm`)

  python experiments/stage4/train_router.py --fit               # the centres of every K, once
  python experiments/stage4/train_router.py --check fill        # and: step, fit, broken. Exits non-zero on failure
  python experiments/stage4/train_router.py --check fill --k 8  # one K only, to run the parts side by side
  python experiments/stage4/train_router.py --k 8 --seed 0      # run texkm-k8-s0
  python experiments/stage4/train_router.py --score             # held-out hotels, once, on the card type of rung 2

Training is `resid`'s of rung 2 (train_net.py) with K textures in place of one: the frozen encoder, the loss 1 minus
the cosine similarity to the clean query's vector, the training hotels, the `mixed` occlusion masks, 64 hotels x 2
photos per step, Adam, learning rate 0.01 with warm-up then cosine to zero, gradients clipped at norm 1 over all
trained numbers, 12 loader workers, deterministic convolutions. Two differences: all K textures start as the trained
texture of resid-s<seed>, and a run has 6,000 steps. The runs of one seed see the same photos, augmentations and
occlusion masks whatever K is; the photos are those of resid-s<seed>, in other crops and colours. K = 1 is the reference: `resid` trained on through the same code.

Checkpoint: every --val_every steps, and at step 0, the 500 held-out queries with VOC-A occlusion masks. best.pt = the
best R@1 + R@10, ties by the lower held-out loss; step 0 counts, so "no change from `resid`" is a possible outcome.

--score reads the held-out hotels only, with VOC-A and VOC-B occlusion masks. GATE first: the ranks of the mean-mask
query, the clean query and resid-s0 to -s2 saved by rung 2, 100% identical or the script stops. Readings, each a
difference averaged over the three seeds with a 95% paired-bootstrap interval over the queries (10,000 resamples,
seed 0), and beside it the single seeds whose own interval excludes zero (seed s against seed s):
  1  K = 8 minus K = 1 and K = 32 minus K = 1: R@10 and the cosine similarity to the clean query's vector
  2  K = 1 minus `resid` as saved by rung 2: the same two
VOC-B is the primary set, because it picks no checkpoint. Dev, dev-2 and the test queries are never read here.

Result (2026-12-23): reading 1 says nothing. All nine runs picked step 0, which is `resid` itself, so every difference
against K = 1 is zero. See "Rung 2, follow-up check" in notes/specs/stage4.md.

Outputs: <DATA_ROOT>/stage4/runs2b/centres.pt and /<name>/{best.pt, last.pt, log.jsonl, args.json,
textures-best.png, textures-last.png};
<DATA_ROOT>/stage4/eval/rung2b/{ranks.npz, summary.json}. A run cannot be resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import torch
from fill_net import (
    NetPairs,
    embedding_loss,
    fill_queries,
    frozen_encoder,
    load_net,
    make_filled,
    run_name,
    training_loss,
    training_views,
)
from fill_router import (
    CENTRES,
    RUNS2B,
    TEXTURES,
    RouterFill,
    fit,
    load_router,
    router_name,
    spherical_kmeans,
    start_fill,
    vectors,
)
from learned_fill import OUT, SEEDS, held_out, stage3_train, weights_hash
from phase1_common import GAL, encode, first_hit, found, load, recall, splits, voc_bank
from shapes import ShapeSampler
from torch.utils.data import DataLoader
from train_net import TEXTURE_LR, pick_key, save_textures

from data import EVAL, MEAN, STD

BF16 = torch.bfloat16
FP16 = torch.float16  # what every score of stages 3 and 4 uses
STEPS, WARMUP, HOTELS, WORKERS = 6000, 100, 64, 12
ENCODER_SHA = "602c9481a84f8111"
RUNG2 = OUT / "eval" / "rung2"
OUT2B = OUT / "eval" / "rung2b"
N_BOOT = 10_000
SCORING_GPU = "NVIDIA A100 80GB PCIe"  # rung 2's; its summary.json also holds dev results, so it is not opened


def centres_file() -> dict:
    return torch.load(CENTRES, map_location="cpu", weights_only=False)


def held_out_paths(val):
    return val[val["query"]].path.to_numpy()


# ---------------------------------------------------------------- how far the textures moved
def correlations(a, b=None):
    """Pixel correlation of every row of `a` with the same row of `b`, or of every pair of rows of `a`."""

    def unit(t):
        t = t.detach().cpu().double().flatten(1)
        t = t - t.mean(1, keepdim=True)
        return t / t.norm(dim=1, keepdim=True)

    if b is not None:
        return (unit(a) * unit(b)).sum(1).tolist()
    c = unit(a) @ unit(a).T
    return [float(c[i, j]) for i, j in combinations(range(len(c)), 2)]


def movement(tex, start) -> dict:
    """tex, start: (K, 3, 224, 224). Correlations as (mean, smallest, largest); levels are 8-bit levels."""

    def three(v):
        return [round(float(f(v)), 4) for f in (np.mean, np.min, np.max)] if v else None

    d = tex.detach().cpu() - start.detach().cpu()
    return {
        "corr_with_start": three(correlations(tex, start)),
        "corr_between": three(correlations(tex)) if len(tex) > 1 else None,
        "rms_change_levels": three((255 * d.flatten(1).pow(2).mean(1).sqrt()).tolist()),
        "std_levels": three((255 * tex.detach().cpu().flatten(1).std(1)).tolist()),
    }


# ---------------------------------------------------------------- training
def optimiser(fill):
    return torch.optim.Adam(fill.texture_parameters(), lr=TEXTURE_LR)


def train_step(fill, enc, opt, clean, mean, hole, lr: float):
    """One step on GPU tensors -> (loss, gradient norm before clipping). Also what `--check step` tests."""
    for g in opt.param_groups:
        g["lr"] = lr
    loss = training_loss(fill, enc, clean, mean, hole, pixel=False)
    opt.zero_grad(set_to_none=True)  # None, not zero: see RouterFill
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(fill.parameters(), 1.0)
    opt.step()
    return loss.item(), norm.item()


def train(args) -> None:
    k, seed = args.k, args.seed
    args.name = args.name or router_name(k, seed)
    args.val_every = args.val_every or args.steps // 10
    warmup = min(WARMUP, max(1, args.steps // 10))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    gpu = torch.cuda.get_device_name()
    out = RUNS2B / args.name
    if (out / "log.jsonl").exists() and not args.overwrite:
        raise SystemExit(f"{out.name} already has a log; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").write_text("")
    settings = {
        "kind": "texkm",
        "k": k,
        "seed": seed,
        "name": args.name,
        "steps": args.steps,
        "val_every": args.val_every,
        "warmup": warmup,
        "p": HOTELS,
        "workers": WORKERS,
        "texture_lr": TEXTURE_LR,
        "start": run_name("resid", seed),
        "gpu": gpu,
    }
    (out / "args.json").write_text(json.dumps(settings, indent=1))

    def log(r):
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")

    enc = frozen_encoder()
    before = weights_hash(enc)
    assert before.startswith(ENCODER_SHA), before
    fill = start_fill(k, seed, centres_file()["centres"][k]).cuda()
    start = torch.stack(list(fill.tex)).detach().cpu()
    torch.manual_seed(seed)  # same data for every K, whatever was drawn so far

    tr, hotels, val = splits()
    gal = torch.from_numpy(np.load(GAL)).float()
    hq = held_out(held_out_paths(val), voc_bank("a"), WORKERS)
    v_clean = encode(enc.vector, hq["clean"], BF16)
    sizes = torch.bincount(
        fill.clusters(vectors(fill, enc, hq["mean"]).cuda()), minlength=k
    ).tolist()

    def validate():
        v = encode(enc.vector, fill_queries(fill, enc, hq["mean"], hq["hole"]), BF16)
        return {
            "val": recall(v, val, gal),
            "val_loss": round(embedding_loss(v, v_clean).item(), 4),
            **movement(torch.stack(list(fill.tex)), start),
        }

    best = None

    def keep(rec):
        """last.pt always, best.pt if this check is the best so far."""
        nonlocal best
        ck = {
            "state": {n: v.detach().cpu() for n, v in fill.state_dict().items()},
            "args": settings,
            "encoder_sha256": before,
            **{n: rec[n] for n in ("step", "val", "val_loss")},
        }
        names = ["last"]
        if best is None or pick_key(rec, False) > best:
            best = pick_key(rec, False)
            names.append("best")
        for n in names:
            torch.save(ck, out / "tmp.pt")
            os.replace(out / "tmp.pt", out / f"{n}.pt")

    rec = {"step": 0, **validate()}
    log(
        {
            "event": "start",
            "gpu": gpu,
            **rec,
            "encoder_sha256": before,
            "trained_numbers": sum(p.numel() for p in fill.parameters()),
            "held_out_sizes_VOC-A": sizes,
        }
    )
    keep(rec)
    print(
        f"{args.name} on {gpu}: {k} textures from {settings['start']}, {args.steps} steps x {2 * HOTELS} photos, "
        f"held-out photos per cluster {sizes}\n== step 0 VOC-A R@1/R@10 {rec['val']}, loss {rec['val_loss']}",
        flush=True,
    )

    opt = optimiser(fill)
    ds = NetPairs(tr, hotels, ShapeSampler("mixed"), ("mean",), seed)
    wif = lambda w: np.random.seed((torch.initial_seed() + w) % 2**32)
    photos = torch.zeros(k, dtype=torch.long)
    step, epoch, sums, n, busy, wait = 0, 0, np.zeros(3), 0, 0.0, 0.0
    t_start = time.time()
    while step < args.steps:
        ds.epoch = epoch
        epoch += 1
        it = iter(
            DataLoader(
                ds,
                batch_sampler=stage3_train.Batches(len(hotels), HOTELS),
                num_workers=WORKERS,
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
            lr = TEXTURE_LR * stage3_train.lr_scale(step, args.steps, warmup)
            loss, norm = train_step(fill, enc, opt, clean, mean, hole, lr)
            photos += torch.bincount(fill.last, minlength=k).cpu()
            sums += (loss, norm, norm > 1)
            n += 1
            step += 1
            busy += time.time() - t_a
            if step % 50 == 0:
                print(
                    f"step {step} loss {sums[0] / n:.4f} {n / busy:.2f} steps/s (data wait {100 * wait / busy:.0f}%) "
                    f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G",
                    flush=True,
                )
            if step % args.val_every == 0 or step == args.steps:
                rec = {
                    "step": step,
                    "minutes": round((time.time() - t_start) / 60, 2),
                    "steps_per_s": round(n / busy, 2),
                    "loss": round(sums[0] / n, 4),
                    "grad_norm": round(sums[1] / n, 4),
                    "steps_clipped_pct": round(100 * sums[2] / n, 1),
                    **validate(),
                }
                log(rec)
                keep(rec)
                print(
                    f"== step {step} ({rec['minutes']:.1f} min) VOC-A R@1/R@10 {rec['val']}, loss {rec['val_loss']}, "
                    f"correlation with the start {rec['corr_with_start']}, between textures {rec['corr_between']}",
                    flush=True,
                )
                sums, n, busy, wait = np.zeros(3), 0, 0.0, 0.0

    after = weights_hash(enc)
    grads = sum(p.grad is not None for p in enc.parameters())
    log(
        {
            "event": "end",
            "encoder_sha256": after,
            "encoder_unchanged": after == before,
            "encoder_grads": grads,
            "training_photos_per_texture": photos.tolist(),
        }
    )
    print(f"training photos per texture {photos.tolist()}")
    print(
        f"encoder sha256 before {before[:16]}, after {after[:16]}; weights with a gradient: {grads}"
    )
    if after != before or grads:
        raise SystemExit("ENCODER CHANGED: this run is invalid")
    for which in ("best", "last"):
        tex = torch.stack(list(load_router(args.name, which)[0].tex))
        save_textures(SimpleNamespace(textures=tex), out / f"textures-{which}.png")
    print("TRAIN DONE", flush=True)


# ---------------------------------------------------------------- checks
class Checks:
    def __init__(self):
        self.results = {}

    def __call__(self, name: str, good, note: str = "") -> None:
        self.results[name] = bool(good)
        print(
            f"{'OK  ' if good else 'FAIL'} {name}{': ' + note if note else ''}",
            flush=True,
        )

    @property
    def ok(self) -> bool:
        return all(self.results.values())


def stirred(cls, centres) -> RouterFill:
    """Textures that differ strongly from one another and reach the ends of the pixel range."""
    g = torch.Generator().manual_seed(1)
    return cls(centres, 0.3 * torch.randn(len(centres), 3, 224, 224, generator=g))


def scrambled_views(paths, holes, views=training_views):
    """(clean, mean-mask, region) of the photos, twice: as they are, and with random pixels under the occlusion mask."""
    rng, out = np.random.default_rng(1), ([], [])
    for p, h in zip(paths, holes):
        a = np.array(EVAL(load(p)))
        b = a.copy()
        b[h] = rng.integers(0, 256, (int(h.sum()), 3), dtype=np.uint8)
        for o, im in zip(out, (a, b)):
            o.append(views(im, h))
    return [tuple(map(torch.stack, zip(*o))) for o in out]


@torch.no_grad()
def check_fill(c: Checks, cls, enc, q, centres, two, seeds=SEEDS, alone=500) -> None:
    """The fill itself, for a class `cls`, so that copies broken on purpose go through the same tests. q: held-out
    queries on the CPU; two: scrambled_views() of the first of them."""
    x, hole = q["mean"], q["hole"]
    ks = sorted(centres)

    def run(f, a, h, rounded=True, bs=100):
        parts, own = [], []
        for i in range(0, len(a), bs):
            parts.append(
                make_filled(f, enc, a[i : i + bs].cuda(), h[i : i + bs].cuda(), rounded)
            )
            own.append(f.last)
        return torch.cat(parts).cpu(), torch.cat(own).cpu()

    # step 0 is `resid`; zero textures are the mean-mask query
    for s in seeds:
        resid = load_net(run_name("resid", s))[0]
        want = [
            torch.cat(
                [
                    make_filled(resid, enc, a.cuda(), h.cuda(), r).cpu()
                    for a, h in zip(x.split(100), hole.split(100))
                ]
            )
            for r in (False, True)
        ]
        for k in ks:
            f = start_fill(k, s, centres[k])
            f = cls(f.centres, list(f.tex)).cuda()
            same = [
                torch.equal(run(f, x, hole, r)[0], w)
                for r, w in zip((False, True), want)
            ]
            c(f"K={k} at step 0 = resid-s{s}, bit for bit", all(same))
    for k in ks:
        f = cls(centres[k], torch.zeros(k, 3, 224, 224)).cuda()
        same = [torch.equal(run(f, x, hole, r)[0], x) for r in (False, True)]
        c(f"K={k}: zero textures = the mean-mask query, bit for bit", all(same))

    unit = {k: v.double().numpy() for k, v in centres.items()}
    k = ks[0]
    vec = vectors(cls(centres[k], torch.zeros(k, 3, 224, 224)).cuda(), enc, x)
    for k in ks:
        f = stirred(cls, centres[k]).cuda()
        y, own = run(f, x, hole, False)
        rounded = run(f, x, hole, True)[0]
        # router and formula again, photo by photo, with other code
        cos = vec.double().numpy() @ unit[k].T
        c(
            f"K={k}: the nearest centre by a separate computation",
            np.array_equal(cos.argmax(1), own.numpy()),
            f"photos per cluster {np.bincount(own.numpy(), minlength=k).tolist()}",
        )
        tex, worst, whole = [t.detach().double().cpu() for t in f.tex], 0.0, 0.0
        for i in range(0, len(x), 10):
            base = x[i].double() * STD + MEAN
            want = torch.where(
                hole[i], (base + tex[int(cos[i].argmax())]).clamp(0, 1), base
            )
            worst = max(worst, float((y[i].double() * STD + MEAN - want).abs().max()))
            r = 255 * (rounded[i].double() * STD + MEAN)
            whole = max(whole, float((r - (255 * want).round()).abs().max()))
        c(
            f"K={k}: the formula, recomputed in pixel units",
            worst < 1e-5 and whole < 1.001,
            f"largest difference {255 * worst:.5f} levels unrounded, {whole:.3f} rounded",
        )
        levels = 255 * (rounded.double() * STD + MEAN)
        out = ~hole.expand_as(x)
        c(
            f"K={k}: untouched outside the hidden region, whole 8-bit levels inside",
            torch.equal(rounded[out], x[out])
            and torch.equal(y[out], x[out])
            and float((levels - levels.round()).abs().max()) < 1e-3
            and -1e-3 < float(levels.min())
            and float(levels.max()) < 255 + 1e-3,
        )
        # alone and in a batch
        m = alone if k > 1 else min(alone, 50)
        y1, own1 = run(f, x[:m], hole[:m], False, bs=1)
        top = np.sort(cos, 1)
        gap = (top[:, -1] - top[:, -2]).min() if k > 1 else np.inf
        c(
            f"K={k}: a photo alone = the same photo in a batch, cluster and fill ({m} photos)",
            torch.equal(own1, own[:m]) and torch.equal(y1, y[:m]),
            f"smallest lead of a photo's nearest centre {gap:.6f}",
        )
        # nothing under the occlusion mask gets in
        (c1, m1, h1), (c2, m2, _) = two
        (a, ka), (b, kb) = run(f, m1, h1), run(f, m2, h1)
        c(
            f"K={k}: hidden pixels do not matter, cluster and fill ({len(m1)} photos)",
            not torch.equal(c1, c2) and torch.equal(ka, kb) and torch.equal(a, b),
        )


def check_step(c: Checks, cls, enc, batch, centres, ks) -> None:
    """Real steps on training photos: only textures with a photo in the batch move, and the encoder gets nothing."""
    clean, mean, hole = (b.cuda() for b in batch)
    for k in ks:
        f = stirred(cls, centres[k])
        f = cls(centres[k], 0.1 * torch.stack([t.detach() for t in f.tex])).cuda()
        with torch.no_grad():
            own = f.clusters(vectors(f, enc, mean.cpu()).cuda())
        shown = hole.flatten(1).any(1)
        groups = [torch.arange(len(mean), device=own.device)]  # then one cluster alone
        groups += [torch.nonzero(own == j)[:, 0] for j in own.unique()[:3]]
        opt, good, still = optimiser(f), True, 0
        for g in groups:
            old = [t.detach().clone() for t in f.tex]
            train_step(f, enc, opt, clean[g], mean[g], hole[g], TEXTURE_LR)
            moved = {j for j in range(k) if not torch.equal(old[j], f.tex[j])}
            inside = set(own[g].tolist())
            good &= moved <= inside and set(own[g][shown[g]].tolist()) <= moved
            still += k - len(moved)
        c(
            f"K={k}: a step moves only the textures of the clusters in its batch",
            good and (k == 1 or still > 0),
            f"{len(groups)} steps, {still} textures without a photo stayed put",
        )
    c(
        "no encoder weight has a gradient",
        all(p.grad is None and not p.requires_grad for p in enc.parameters()),
    )


class BatchRouter(RouterFill):
    def clusters(self, vec):
        return super().clusters(vec - vec.mean(0))


class WrongTexture(RouterFill):
    def residual(self, x, hole, vec=None):
        y = super().residual(x, hole, vec)
        return y.roll(1, 0)


class FarthestCentre(RouterFill):
    def clusters(self, vec):
        return (vec.float() @ self.centres.T).argmin(1)


class NoStd(RouterFill):
    def compose(self, x, hole, residual, rounded):
        return super().compose(x, hole, residual * self.std, rounded)


class Everywhere(RouterFill):
    def compose(self, x, hole, residual, rounded):
        return super().compose(x, torch.ones_like(hole), residual, rounded)


class NotRounded(RouterFill):
    def compose(self, x, hole, residual, rounded):
        return super().compose(x, hole, residual, False)


class OneParameter(RouterFill):
    """All textures in every graph: a texture without a photo gets a gradient of zero, not none."""

    def residual(self, x, hole, vec=None):
        self.last = self.clusters(vec)
        return torch.stack(list(self.tex))[self.last]


def leaky_views(a, h):
    """Paints the occlusion mask without its first row of hidden pixels."""
    small = h.copy()
    small[np.flatnonzero(h.any(1))[:1]] = False
    clean, mean, _ = training_views(a, small)
    return clean, mean, torch.from_numpy(h)[None]


def training_batch():
    """128 training photos as one training step gets them."""
    np.random.seed(0)
    torch.manual_seed(0)
    tr, hotels, _ = splits()
    ds = NetPairs(tr, hotels, ShapeSampler("mixed"), ("mean",), 0)
    b = next(
        iter(
            DataLoader(
                ds,
                batch_sampler=stage3_train.Batches(len(hotels), HOTELS),
                num_workers=8,
            )
        )
    )
    return tuple(t.flatten(0, 1) for t in b[:3])


def check(part: str, only: int | None) -> None:
    torch.backends.cudnn.deterministic = True
    enc = frozen_encoder()
    before = weights_hash(enc)
    c = Checks()
    c("the encoder is the frozen encoder", before.startswith(ENCODER_SHA), before[:16])
    saved = centres_file()
    centres = {k: v for k, v in saved["centres"].items() if only in (None, k)}
    if part in ("fill", "broken"):
        val = splits()[2]
        paths = held_out_paths(val)
        q = held_out(paths, voc_bank("a"), WORKERS)
    if part == "fill":
        gal = torch.from_numpy(np.load(GAL)).float()
        sets = {"A": q, "B": held_out(paths, voc_bank("b"), WORKERS)}
        two = scrambled_views(paths[:100], [h[0].numpy() for h in q["hole"][:100]])
        c(
            "held-out queries = what the training code makes",
            all(
                torch.equal(a, q[n][:100])
                for a, n in zip(two[0], ("clean", "mean", "hole"))
            ),
        )
        check_fill(c, RouterFill, enc, q, centres, two)
        for s in SEEDS if 1 in centres else ():
            pair = (
                load_net(run_name("resid", s))[0],
                start_fill(1, s, centres[1]).cuda(),
            )
            same = []
            for b in sets.values():
                a, b = (
                    first_hit(
                        encode(
                            enc.vector, fill_queries(f, enc, b["mean"], b["hole"]), FP16
                        ),
                        val,
                        gal,
                    )
                    for f in pair
                )
                same.append(np.array_equal(a, b))
            c(
                f"K=1 at step 0: held-out ranks of resid-s{s}, VOC-A and VOC-B",
                all(same),
            )
    elif part == "step":
        check_step(c, RouterFill, enc, training_batch(), centres, list(centres))
    elif part == "fit":
        tr, hotels, val = splits()
        c(
            "the sample's hotels and photos are not among the held-out ones",
            not set(hotels) & set(val.hotel_id) and not set(tr.path) & set(val.path),
            f"{len(hotels)} training hotels, {val.hotel_id.nunique()} held-out hotels",
        )
        new = fit(enc)
        c(
            "the sample is the same when made again",
            torch.equal(new["vectors"], saved["vectors"])
            and new["sample"] == saved["sample"],
            json.dumps(saved["sample"]),
        )
        for k, centre in centres.items():
            c(
                f"K={k}: the k-means is the same when run twice",
                torch.equal(new["centres"][k], centre)
                and new["sizes"][k] == saved["sizes"][k],
                f"sizes {saved['sizes'][k]}",
            )
            v = saved["vectors"].double()
            a = (v @ centre.double().T).argmax(1)
            own = torch.stack([v[a == j].sum(0) for j in range(k)])
            off = (own / own.norm(dim=1, keepdim=True) - centre).norm(dim=1).max()
            how = saved["fit"][k]
            c(
                f"K={k}: unit centres, each the mean direction of its photos, no empty cluster",
                bool(((centre.norm(dim=1) - 1).abs() < 1e-6).all())
                and min(saved["sizes"][k]) > 0
                and float(off) < 0.05
                and np.diff(how["mean_cosine"]).min() > -1e-12,
                f"largest gap {off:.4f}, mean cosine {how['mean_cosine'][0]:.4f} -> {how['mean_cosine'][-1]:.4f}, "
                f"photos that changed cluster in the last iteration {how['photos_that_changed_cluster'][-1]}",
            )
        g = np.random.default_rng(0)
        truth = g.integers(0, 5, 2000)
        blobs = g.normal(size=(5, 64))[truth] + 0.1 * g.normal(size=(2000, 64))
        got = spherical_kmeans(torch.from_numpy(blobs), 5)[0]
        a = (torch.from_numpy(blobs).float() @ got.T).argmax(1).numpy()
        c("k-means finds five groups made on purpose", len(set(zip(truth, a))) == 5)
    else:  # broken: every bad copy has to fail at least one check
        few = {n: t[:40] for n, t in q.items()}
        holes = [h[0].numpy() for h in few["hole"]]
        good = scrambled_views(paths[:40], holes)
        leaky = scrambled_views(paths[:40], holes, leaky_views)
        cases = [
            (cls, good)
            for cls in (
                BatchRouter,
                WrongTexture,
                FarthestCentre,
                NoStd,
                Everywhere,
                NotRounded,
            )
        ]
        for cls, two in (*cases, (RouterFill, leaky), (RouterFill, good)):
            t = Checks()
            name = "hidden pixels let in" if two is leaky else cls.__name__
            print(f"---- {name}")
            check_fill(t, cls, enc, few, centres, two, seeds=(0,), alone=40)
            bad = [n for n, r in t.results.items() if not r]
            if cls is RouterFill and two is good:
                c("the real fill passes the same tests", t.ok)
            else:
                c(f"broken copy caught, {name}", bool(bad), f"{len(bad)} tests failed")
        t = Checks()
        print("---- OneParameter")
        check_step(t, OneParameter, enc, training_batch(), centres, list(centres))
        c("broken copy caught, OneParameter", not t.ok)
    after = weights_hash(enc)
    c("encoder sha256 unchanged", after == before, f"{before[:16]} -> {after[:16]}")
    print(f"CHECK {part}: " + ("ALL CHECKS PASSED" if c.ok else "CHECKS FAILED"))
    sys.exit(0 if c.ok else 1)


# ---------------------------------------------------------------- scoring
def hits_interval(d, boot):
    """(value, lo, hi, side) in percentage points for a difference of hits averaged over three seeds. The side (1
    above zero, -1 below, 0 neither) is decided in whole numbers, thirds of a hit, as eval_net.py does."""
    third = np.rint(3 * d).astype(np.int64)
    assert np.allclose(third, 3 * d)
    lo, hi = np.percentile(third[boot].sum(1), [2.5, 97.5])
    f = 100 / (3 * len(d))
    return f * int(third.sum()), f * lo, f * hi, int(lo > 0) - int(hi < 0)


def cosine_interval(d, boot):
    lo, hi = np.percentile(d[boot].mean(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), int(lo > 0) - int(hi < 0)


def score(smoke: bool) -> None:
    gpu = torch.cuda.get_device_name()
    if gpu != SCORING_GPU:
        raise SystemExit(f"REFUSED: rung 2 was scored on an {SCORING_GPU}, not {gpu}")
    out = OUT2B.with_name("rung2b-smoke") if smoke else OUT2B
    if (out / "ranks.npz").exists() and not smoke:
        raise SystemExit(f"REFUSED: scored once, and {out.name} has results")
    enc = frozen_encoder()
    sha = weights_hash(enc)
    assert sha.startswith(ENCODER_SHA), sha

    # ---- the nine runs, as they should be
    saved, runs = centres_file(), {}
    for k in TEXTURES:
        for s in SEEDS:
            name = f"smoke-k{k}" if smoke else router_name(k, s)
            f, ck = load_router(name)
            a = ck["args"]
            lines = (RUNS2B / name / "log.jsonl").read_text().splitlines()
            end = json.loads(lines[-1])
            assert end["event"] == "end" and end["encoder_unchanged"], name
            assert end["encoder_grads"] == 0 and end["encoder_sha256"] == sha, name
            assert torch.equal(f.centres.cpu(), saved["centres"][k]), name
            assert len(f.tex) == a["k"] == k, name
            if not smoke:
                assert (a["seed"], a["steps"], a["val_every"]) == (s, STEPS, 600), name
                assert (a["p"], a["workers"]) == (HOTELS, WORKERS), name
                assert a["texture_lr"] == TEXTURE_LR, name
                assert a["start"] == run_name("resid", s), name
            runs[router_name(k, s)] = name, f, ck, end

    # ---- inputs, held-out hotels only
    val = splits()[2]
    paths = held_out_paths(val)
    gal = torch.from_numpy(np.load(GAL)).float()
    held = {b: held_out(paths, voc_bank(b.lower()), 16) for b in "AB"}
    ref = np.load(RUNG2 / "ranks.npz")
    ref = {n: ref[n] for n in ref.files if "held_" in n}
    rank, cos, clean = {}, {}, {}

    def row(b, name, x):
        v = encode(enc.vector, x, FP16)
        if name == "c":
            clean[b] = v
        rank[b, name] = first_hit(v, val, gal)
        cos[b, name] = (v * clean[b]).sum(-1).double().cpu().numpy()

    # ---- the gate
    resid = {run_name("resid", s): load_net(run_name("resid", s))[0] for s in SEEDS}
    good = []
    for b, q in held.items():
        row(b, "c", q["clean"])
        row(b, "h", q["mean"])
        for r, f in resid.items():
            row(b, r, fill_queries(f, enc, q["mean"], q["hole"]))
        for r in ("h", "c", *resid):
            same = rank[b, r] == ref[f"frozen|held_VOC-{b}|{r}"]
            good.append(bool(same.all()))
            print(
                f"GATE held-out VOC-{b} {r:<9} {int(same.sum())} of {len(same)} ranks identical"
                f" -> {'OK' if good[-1] else 'FAIL'}"
            )
    print(
        f"GATE {sum(good)} of {len(good)} rows with 100% identical ranks, on an {gpu}"
    )
    if not all(good):
        raise SystemExit("GATE FAILED: nothing scored")

    # ---- the nine runs; ranks saved before any reading is printed
    clusters = {}
    for b, q in held.items():
        for r, (_, f, _, _) in runs.items():
            row(b, r, fill_queries(f, enc, q["mean"], q["hole"]))
        for k in TEXTURES:
            f = runs[router_name(k, 0)][1]
            clusters[b, k] = f.clusters(vectors(f, enc, q["mean"]).cuda()).cpu().numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "ranks.npz",
        **{f"rank|VOC-{b}|{r}": v for (b, r), v in rank.items()},
        **{f"cos|VOC-{b}|{r}": v for (b, r), v in cos.items()},
        **{f"cluster|VOC-{b}|k{k}": v for (b, k), v in clusters.items()},
    )
    print("ranks saved", flush=True)

    # ---- the table
    n = len(paths)
    boot = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
    table = {
        f"VOC-{b}|{r}": [
            *(100 * float(found(rank[b, r], k).mean()) for k in (1, 10, 100)),
            float(cos[b, r].mean()),
        ]
        for b, r in rank
    }
    print(
        "\n=== HELD-OUT HOTELS, 500 queries, R@1 / R@10 / R@100, cosine to the clean query's vector"
    )
    for r in ("h", "c", *resid, *runs):
        cells = "   ".join(
            f"VOC-{b} {' / '.join(f'{v:5.1f}' for v in table[f'VOC-{b}|{r}'][:3])}  {table[f'VOC-{b}|{r}'][3]:.4f}"
            for b in "BA"
        )
        note = f"   picked step {runs[r][2]['step']}" if r in runs else ""
        print(f"  {r:<13}{cells}{note}")

    # ---- the readings
    def names(arm):
        return [
            run_name("resid", s) if arm == "resid" else router_name(arm, s)
            for s in SEEDS
        ]

    readings = {}
    print(
        "\n=== READINGS, first minus second, averaged over the seeds [95% interval]; seeds above / below zero"
    )
    for a, z in ((8, 1), (32, 1), (1, "resid")):
        for b in "BA":
            for metric in ("R@10", "cosine"):
                get = (
                    (lambda r, b=b: found(rank[b, r], 10))
                    if metric == "R@10"
                    else (lambda r, b=b: cos[b, r])
                )
                f = hits_interval if metric == "R@10" else cosine_interval
                d = [get(p) - get(m) for p, m in zip(names(a), names(z))]
                t, single = f(np.mean(d, 0), boot), [f(v, boot) for v in d]
                up, down = (sum(v[3] == side for v in single) for side in (1, -1))
                label = (
                    f"k{a} - {'resid' if z == 'resid' else f'k{z}'}|VOC-{b}|{metric}"
                )
                readings[label] = {
                    "value": t,
                    "seeds": single,
                    "above": up,
                    "below": down,
                }
                p = "+.2f" if metric == "R@10" else "+.4f"
                print(
                    f"  {label:<26}{t[0]:{p}} [{t[1]:{p}}, {t[2]:{p}}]  {up} / {down} of 3 seeds"
                )

    def verdict(k):
        """The wording was fixed before the scoring."""
        if readings[f"k{k} - k1|VOC-B|R@10"]["value"][3] > 0:
            return (
                "specialised textures help on the held-out hotels; a candidate for a dev scoring, which is "
                "jmacd867's decision"
            )
        if readings[f"k{k} - k1|VOC-B|cosine"]["value"][3] > 0:
            return "closer vectors, no search gain shown"
        return "no gain shown from specialised textures"

    verdicts = {f"k{k}": verdict(k) for k in TEXTURES[1:]}
    print(
        "\n=== VERDICT (VOC-B; a difference under about 2 points of R@10 cannot be detected with 500 queries)"
    )
    for k, v in verdicts.items():
        print(f"  {k}: {v}")

    # written now, so that nothing below can cost the readings: a second scoring is refused
    summary = {
        "gpu": gpu,
        "precision": "fp16",
        "n": n,
        "smoke": smoke,
        "gate": {"rows": len(good), "identical": sum(good)},
        "encoder_sha256": sha,
        "bootstrap": {"resamples": N_BOOT, "seed": 0, "ci": 95},
        "runs": {
            r: {
                **{x: ck[x] for x in ("step", "val", "val_loss", "args")},
                "encoder_after": end["encoder_sha256"],
                "encoder_grads": end["encoder_grads"],
            }
            for r, (_, _, ck, end) in runs.items()
        },
        "table": table,
        "readings": readings,
        "verdicts": verdicts,
        "kmeans": {f"k{k}": saved["fit"][k] for k in TEXTURES},
        "sample": saved["sample"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # ---- the textures and the clusters (description, no reading)
    moved = {}
    for r, (name, _, ck, end) in runs.items():
        start = resid[ck["args"]["start"]].textures.detach().cpu()
        moved[r] = {"training_photos_per_texture": end["training_photos_per_texture"]}
        for which in ("best", "last"):
            tex = torch.stack(list(load_router(name, which)[0].tex)).detach().cpu()
            moved[r][which] = movement(tex, start.expand_as(tex))
        print(f"  {r}: {moved[r]}")
    sizes = {
        f"k{k}": {
            "training_sample": saved["sizes"][k],
            **{
                f"VOC-{b}": np.bincount(clusters[b, k], minlength=k).tolist()
                for b in "AB"
            },
        }
        for k in TEXTURES
    }
    print(f"\n=== CLUSTER SIZES\n{json.dumps(sizes)}")
    summary |= {"textures": moved, "cluster_sizes": sizes}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nSCORE DONE" + (" (smoke)" if smoke else ""), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--check", choices=("fill", "step", "fit", "broken"))
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="--score: runs smoke-k<K>")
    ap.add_argument("--k", type=int, choices=TEXTURES)
    ap.add_argument("--seed", type=int, choices=SEEDS, default=0)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--val_every", type=int, default=None, help="default: steps / 10")
    ap.add_argument("--name", default="", help="default: texkm-k<K>-s<seed>")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.fit:
        if CENTRES.exists():
            raise SystemExit("REFUSED: the centres are fit once, and the file exists")
        enc = frozen_encoder()
        assert weights_hash(enc).startswith(ENCODER_SHA)
        RUNS2B.mkdir(parents=True, exist_ok=True)
        c = {**fit(enc), "gpu": torch.cuda.get_device_name()}
        torch.save(c, CENTRES)
        print(json.dumps({n: c[n] for n in ("gpu", "sample", "sizes")}))
        print("FIT DONE")
    elif args.check:
        check(args.check, args.k)
    elif args.score:
        score(args.smoke)
    elif args.k is None:
        ap.error("--k is required")
    else:
        train(args)


if __name__ == "__main__":
    main()
