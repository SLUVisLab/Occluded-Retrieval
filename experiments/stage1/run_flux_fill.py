"""FLUX.1-Fill-dev on the dev split, exactly as the baselines author ran it on the test queries.

Copied from the baselines author's inpaint-retrieval, commit 1a96979: scripts/run_flux_fill.py (generation)
and scripts/make_conditions.py `finalize` (compositing). Settings: prompt "an empty hotel
room", 28 steps, guidance 30, 768 x 576 (576 x 768 for portrait), bf16, seed 0 for every
image, mask resized with nearest neighbour, output resized back with Lanczos and composited
so only hole pixels come from FLUX.

  fill      inpaint_inputs/<level>/{images,masks} -> raw/flux_fill/<level>/  (resumable)
  finalize  composite into the occluded image   -> queries/flux_fill/<level>/ + manifest.csv

--seeds 1,2,3,4 makes extra fills of the same queries (stage 1.5: several fills per query).
Seed 0 keeps the names above; seed k writes raw/flux_fill_s<k>/ and queries/flux_fill_s<k>/.

Paths are under <DATA_ROOT>/dev/. Levels run in the order given (default high, medium, low).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT

os.environ.setdefault("HF_HUB_CACHE", str(DATA_ROOT / "models"))

DEV = DATA_ROOT / "dev"
INP = DEV / "inpaint_inputs"
PROMPT = "an empty hotel room"


def name(seed: int) -> str:
    return "flux_fill" if seed == 0 else f"flux_fill_s{seed}"


def raw_dir(seed: int) -> Path:
    return DEV / "raw" / name(seed)


def query_dir(seed: int) -> Path:
    return DEV / "queries" / name(seed)
def size(w: int, h: int) -> tuple[int, int]:
    return (768, 576) if w >= h else (576, 768)


def fill(levels, steps, guidance, seeds, limit, reverse=False) -> None:
    import torch
    from diffusers import FluxFillPipeline

    pipe = FluxFillPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-Fill-dev", torch_dtype=torch.bfloat16
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for seed, lvl in [(s, lvl) for s in seeds for lvl in levels]:
        src, dst = INP / lvl, raw_dir(seed) / lvl
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted((src / "images").glob("*.png"))
        if limit:
            files = files[:limit]
        if reverse:  # a second GPU works from the other end; both skip finished files
            files = files[::-1]
        t0, done = time.time(), 0
        for n, f in enumerate(files):
            out = dst / f.name
            if out.exists():
                continue
            im = Image.open(f).convert("RGB")
            mk = Image.open(src / "masks" / f.name).convert("L")
            W, H = size(im.width, im.height)
            res = pipe(
                prompt=PROMPT,
                image=im.resize((W, H), Image.LANCZOS),
                mask_image=mk.resize((W, H), Image.NEAREST),
                height=H,
                width=W,
                guidance_scale=guidance,
                num_inference_steps=steps,
                max_sequence_length=512,
                generator=torch.Generator("cpu").manual_seed(seed),
            ).images[0]
            tmp = out.with_name(f".{out.stem}.{os.getpid()}.png")
            res.save(tmp)
            tmp.replace(out)  # atomic: a reader never sees a half-written file
            done += 1
            if done % 50 == 0 or done == 1:
                rate = (time.time() - t0) / done
                left = (len(files) - n - 1) * rate / 60
                print(
                    f"seed {seed} {lvl}: {n + 1}/{len(files)}  {rate:.1f} s/img  ~{left:.0f} min left in level",
                    flush=True,
                )


def finalize(levels, seeds) -> None:
    for seed, lvl in [(s, lvl) for s in seeds for lvl in levels]:
        RAW, Q = raw_dir(seed), query_dir(seed)
        with open(DEV / "queries" / "black" / lvl / "manifest.csv") as f:
            rows = list(csv.DictReader(f))
        out_rows = []
        for r in rows:
            iid = r["image_id"]
            base = np.asarray(
                Image.open(INP / lvl / "images" / f"{iid}.png").convert("RGB")
            )
            h = np.asarray(Image.open(INP / lvl / "masks" / f"{iid}.png")) > 127
            raw = Image.open(RAW / lvl / f"{iid}.png").convert("RGB")
            if raw.size != (base.shape[1], base.shape[0]):
                raw = raw.resize((base.shape[1], base.shape[0]), Image.LANCZOS)
            out = base.copy()
            out[h] = np.asarray(raw)[h]
            p = Q / lvl / f"{iid}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(out).save(p)
            out_rows.append([iid, str(p), r["hole"]])
        with open(Q / lvl / "manifest.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["image_id", "path", "hole"])
            w.writerows(out_rows)
        print(f"seed {seed} {lvl}: composited {len(out_rows)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fill", "finalize"])
    ap.add_argument("--levels", default="high,medium,low")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=30.0)
    ap.add_argument("--seeds", default="0", help="comma list; 0 is the baselines author's setting")
    ap.add_argument(
        "--limit", type=int, default=0, help="first N per level (timing test)"
    )
    ap.add_argument(
        "--reverse", action="store_true", help="work from the end of each level"
    )
    args = ap.parse_args()
    levels = args.levels.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.cmd == "fill":
        fill(levels, args.steps, args.guidance, seeds, args.limit, args.reverse)
    else:
        finalize(levels, seeds)


if __name__ == "__main__":
    main()
