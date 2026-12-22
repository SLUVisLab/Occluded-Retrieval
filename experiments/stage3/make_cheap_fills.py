"""Cheap fills of the dev queries (Q43): Telea (classical, CPU) and LaMa (feed-forward, GPU).
With --split dev2, LaMa only, for the dev-2 queries (Q49). Generation only: no scoring.

Everything except the inpainter is stage 1's run_flux_fill.py: the same inputs
(inpaint_inputs/<level>/{images,masks}), the same working size (768 x 576, or 576 x 768 for portrait; photo
resized with Lanczos, mask with nearest neighbour), and its own `finalize` (output resized back with
Lanczos, only hole pixels taken from it, saved as PNG), which is imported and called, not copied.

  telea     cv2.inpaint, INPAINT_TELEA, radius 5 (the baselines author's Telea radius)
  lama      big-lama (Suvorov et al., WACV 2022), the TorchScript export that IOPaint / lama-cleaner use,
            default settings: one forward pass, fp32, no refinement
  finalize  raw/<method>/<level>/ -> queries/<method>/<level>/ + manifest.csv

  <project python>  make_cheap_fills.py telea
  <DATA_ROOT>/third_party/lama/env/bin/python  make_cheap_fills.py lama     # separate environment
  <project python>  make_cheap_fills.py finalize

  <DATA_ROOT>/third_party/lama/env/bin/python  make_cheap_fills.py lama --split dev2
  <project python>  make_cheap_fills.py finalize --split dev2

Paths are under <DATA_ROOT>/dev/, or <DATA_ROOT>/stage3/dev2/ with --split dev2 (the folders of
run_flux_fill_dev2.py). Resumable: finished files are skipped. Time per fill (batch 1) covers the
two resizes and the inpainter call, not reading or writing files; the first 3 calls are left out as warm-up.
It is printed and saved to raw/<method>_timing_<level>.json. LaMa environment: Python 3.10, torch 2.4.1
(cu121), numpy < 2, pillow; checkpoint <DATA_ROOT>/third_party/lama/ckpt/big-lama.pt, checked by md5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parent / "stage1"):
    sys.path.insert(0, str(_p))
import run_flux_fill as rff
from local_paths import DATA_ROOT

METHODS = ("telea", "lama")
SPLIT_METHODS = {"dev": METHODS, "dev2": ("lama",)}  # Q49 has no Telea row
RADIUS = 5
CKPT = DATA_ROOT / "third_party" / "lama" / "ckpt" / "big-lama.pt"
CKPT_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"  # the value IOPaint 1.6.0 checks
WARMUP = 3


def telea():
    """(photo, mask) uint8 arrays -> filled uint8 array; and the hardware it runs on."""
    import cv2

    cv2.setNumThreads(1)
    with open("/proc/cpuinfo") as f:
        cpu = next(ln.split(":")[1].strip() for ln in f if ln.startswith("model name"))
    return (
        lambda a, m: cv2.inpaint(a, m, RADIUS, cv2.INPAINT_TELEA),
        f"CPU, 1 thread, {cpu}",
    )


def lama():
    import torch

    md5 = hashlib.md5(CKPT.read_bytes()).hexdigest()
    if md5 != CKPT_MD5:
        raise SystemExit(f"{CKPT.name}: md5 {md5}, expected {CKPT_MD5}")
    model = torch.jit.load(str(CKPT), map_location="cpu").cuda().eval()

    @torch.no_grad()
    def run(a, m):
        # as IOPaint's LaMa.forward; both working sizes are multiples of 8, so no padding is needed
        x = torch.from_numpy(a).permute(2, 0, 1)[None].cuda().float() / 255
        k = (torch.from_numpy(m)[None, None].cuda() > 0).float()
        y = model(x, k)[0].permute(1, 2, 0)
        return (y * 255).clamp(0, 255).byte().cpu().numpy()

    return run, f"{torch.cuda.get_device_name()}, fp32"


def fill(method: str, levels, limit: int) -> None:
    run, hardware = {"telea": telea, "lama": lama}[method]()
    print(f"{method} on {hardware}", flush=True)
    for lvl in levels:
        src, dst = rff.INP / lvl, rff.DEV / "raw" / method / lvl
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted((src / "images").glob("*.png"))
        if limit:
            files = files[:limit]
        ms = []
        for f in files:
            out = dst / f.name
            if out.exists():
                continue
            im = Image.open(f).convert("RGB")
            mk = Image.open(src / "masks" / f.name).convert("L")
            W, H = rff.size(im.width, im.height)
            t0 = time.perf_counter()
            a = np.array(im.resize((W, H), Image.LANCZOS))
            m = np.array(mk.resize((W, H), Image.NEAREST))
            m = np.where(m > 127, 255, 0).astype(np.uint8)
            res = run(a, m)
            ms.append(1000 * (time.perf_counter() - t0))
            assert res.shape == a.shape and res.dtype == np.uint8, (
                res.shape,
                res.dtype,
            )
            tmp = out.with_name(f".{out.stem}.{os.getpid()}.png")
            Image.fromarray(res).save(tmp)
            tmp.replace(out)  # atomic: a reader never sees a half-written file
        t = np.array(ms[WARMUP:])
        if len(t) == 0:
            print(f"{method} {lvl}: {len(files)} files, {len(ms)} new", flush=True)
            continue
        rec = {
            "method": method,
            "level": lvl,
            "hardware": hardware,
            "n": len(t),
            "mean_ms": round(float(t.mean()), 1),
            "median_ms": round(float(np.median(t)), 1),
            "p95_ms": round(float(np.percentile(t, 95)), 1),
        }
        print(
            f"{method} {lvl}: {len(files)} files, {len(ms)} new; ms per query, batch 1 (n {rec['n']}): "
            f"mean {rec['mean_ms']}, median {rec['median_ms']}, p95 {rec['p95_ms']}",
            flush=True,
        )
        if not limit:
            p = rff.DEV / "raw" / f"{method}_timing_{lvl}.json"
            p.write_text(json.dumps(rec, indent=1))


def finalize(methods, levels) -> None:
    for method in methods:
        rff.raw_dir = lambda seed, m=method: rff.DEV / "raw" / m
        rff.query_dir = lambda seed, m=method: rff.DEV / "queries" / m
        print(method, flush=True)
        rff.finalize(levels, [0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=[*METHODS, "finalize"])
    ap.add_argument("--levels", default="medium,high")
    ap.add_argument(
        "--methods", default="", help="finalize only; default: all of the split"
    )
    ap.add_argument("--split", default="dev", choices=list(SPLIT_METHODS))
    ap.add_argument(
        "--limit", type=int, default=0, help="first N per level (smoke test)"
    )
    args = ap.parse_args()
    levels = args.levels.split(",")
    allowed = SPLIT_METHODS[args.split]
    if args.split == "dev2":  # as run_flux_fill_dev2.py
        rff.DEV = DATA_ROOT / "stage3" / "dev2"
        rff.INP = rff.DEV / "inpaint_inputs"
    if args.cmd == "finalize":
        methods = args.methods.split(",") if args.methods else list(allowed)
        assert set(methods) <= set(allowed), methods
        finalize(methods, levels)
    else:
        assert args.cmd in allowed, f"{args.cmd} is not made for {args.split}"
        fill(args.cmd, levels, args.limit)


if __name__ == "__main__":
    main()
