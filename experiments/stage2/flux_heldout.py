"""FLUX.1-Fill-dev on the 500 held-out queries, with each query's fixed validation silhouette
(data.ValQueries.hole), so FLUX sits on the same held-out table as the stage-2 methods.

Settings as the baselines author's (experiments/stage1/run_flux_fill.py): prompt "an empty hotel
room", 28 steps, guidance 30, bf16, seed 0, mask resized with nearest neighbour, output resized
back with Lanczos and composited so only hole pixels come from FLUX. One change: the query is the
square centre crop the eval transform keeps, so FLUX runs at 672 x 672 (about the pixel count of
their 768 x 576) instead of a 4:3 frame.

Per query: centre square crop of the photo at its own resolution (what Resize(224) + CenterCrop
keeps), the 224 x 224 hole upsampled to it (nearest), hole blacked out, FLUX fill, composite,
then resized to 224 x 224 (bicubic). Writes <DATA_ROOT>/stage2/flux_heldout/q<i>.png (224, the
query) and raw/q<i>.png (FLUX output); resumable. Held-out data only.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT

os.environ.setdefault("HF_HUB_CACHE", str(DATA_ROOT / "models"))

from data import EVAL, RES, ValQueries, load, splits

OUT = DATA_ROOT / "stage2" / "flux_heldout"
PROMPT, STEPS, GUIDANCE, SIDE = "an empty hotel room", 28, 30.0, 672


def square(im):
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return im.crop((left, top, left + s, top + s))


def main():
    import torch
    from diffusers import FluxFillPipeline

    _, _, val = splits()
    vq = ValQueries(val[val["query"]].path.to_numpy(), fill_mode="black")
    (OUT / "raw").mkdir(parents=True, exist_ok=True)

    # check: square crop + resize gives (nearly) the eval transform's pixels
    diffs = []
    for i in range(20):
        im = load(vq.paths[i])
        a = np.asarray(EVAL(im)).astype(float)
        b = np.asarray(square(im).resize((RES, RES), Image.BICUBIC)).astype(float)
        diffs.append(np.abs(a - b).mean())
    print(f"crop-path check: mean |EVAL - square crop resize| = {np.mean(diffs):.2f} grey levels (of 255)", flush=True)

    pipe = FluxFillPipeline.from_pretrained("black-forest-labs/FLUX.1-Fill-dev", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    t0, done = time.time(), 0
    for i in range(len(vq)):
        q = OUT / f"q{i:03d}.png"
        if q.exists():
            continue
        sq = square(load(vq.paths[i]))
        s = sq.size[0]
        hole = np.asarray(Image.fromarray(vq.hole(i).astype(np.uint8) * 255).resize((s, s), Image.NEAREST)) > 127
        inp = np.array(sq)
        inp[hole] = 0
        res = pipe(
            prompt=PROMPT,
            image=Image.fromarray(inp).resize((SIDE, SIDE), Image.LANCZOS),
            mask_image=Image.fromarray(hole.astype(np.uint8) * 255).resize((SIDE, SIDE), Image.NEAREST),
            height=SIDE,
            width=SIDE,
            guidance_scale=GUIDANCE,
            num_inference_steps=STEPS,
            max_sequence_length=512,
            generator=torch.Generator("cpu").manual_seed(0),
        ).images[0]
        res.save(OUT / "raw" / f"q{i:03d}.png")
        out = np.array(sq)
        out[hole] = np.asarray(res.resize((s, s), Image.LANCZOS))[hole]
        tmp = OUT / f".q{i:03d}.{os.getpid()}.png"
        Image.fromarray(out).resize((RES, RES), Image.BICUBIC).save(tmp)
        tmp.replace(q)
        done += 1
        if done == 1 or done % 25 == 0:
            rate = (time.time() - t0) / done
            print(f"{i + 1}/{len(vq)}  {rate:.1f} s/img  ~{(len(vq) - i - 1) * rate / 60:.0f} min left", flush=True)
    print("FLUX DONE", flush=True)


if __name__ == "__main__":
    main()
