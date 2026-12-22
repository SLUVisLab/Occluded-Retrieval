"""FLUX.1 Fill on the dev-2 queries, with the dev recipe (spec Q44). Generation only: no scoring.

Runs experiments/stage1/run_flux_fill.py unchanged, with its input and output folder moved from
<DATA_ROOT>/dev/ to <DATA_ROOT>/stage3/dev2/. `fill` and `finalize` take that script's arguments
(--levels, --seeds, --limit, --reverse) and keep its defaults for every setting.

  plan      no GPU, no model: open every input, list what is done and what is left
  fill      inpaint_inputs/<level>/{images,masks} -> raw/flux_fill[_s<k>]/<level>/  (resumable)
  finalize  composite into the occluded image -> queries/flux_fill[_s<k>]/<level>/ + manifest.csv
  units     `fill` for a list of seed:level[:r] in one process (r: from the end of the level), so
            the model is loaded once; the list must name all seven units of Q44

FLUX_OFFLOAD=split2 needs two visible 16 GB cards: half the transformer blocks stay on each, and
only activations move. `units` then also takes two lists joined by a + argument and makes two fills
at a time, one per list. Same files, byte for byte, as hybrid2 (6 dev queries).

FLUX_OFFLOAD=hybrid2 runs `fill` and `units` on a 16 GB card (RTX A4000): every second transformer
block waits in pinned CPU memory (check_flux_a4000.py).

In both cases only where the weights sit changes. A4000 fills are near-identical, not
bit-identical, to fills made on an A100: on 6 dev `high` queries the mean absolute difference
inside the hole was 0.47 of 255, PSNR 47.7 dB and hotel-encoder cosine 0.9988 (two seeds on an
A100: 7.5, 25.2 dB, 0.947). Record which GPU type made the fills; the log names it. Without the
variable the whole model sits on the GPU, as on dev.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage1"))
import run_flux_fill as m

m.DEV = m.DATA_ROOT / "stage3" / "dev2"
m.INP = m.DEV / "inpaint_inputs"
IDS = HERE / "manifests" / "dev2_ids.csv"
# Q44: one fill per level, plus four more seeds at high
WORK = [(0, "high"), (0, "medium"), (0, "low")] + [(s, "high") for s in (1, 2, 3, 4)]


def plan() -> None:
    with open(IDS) as f:
        ids = {r["image_id"] for r in csv.DictReader(f)}
    for lvl in ("high", "medium", "low"):
        src = m.INP / lvl
        for sub in ("images", "masks"):
            found = {p.stem for p in (src / sub).glob("*.png")}
            assert found == ids, f"{lvl}/{sub}: {len(found ^ ids)} ids differ"
        with open(m.DEV / "queries" / "black" / lvl / "manifest.csv") as f:
            listed = [r["image_id"] for r in csv.DictReader(f)]
        assert len(listed) == len(ids) and set(listed) == ids, f"{lvl}: manifest"
        for i in sorted(ids):
            with (
                Image.open(src / "images" / f"{i}.png") as im,
                Image.open(src / "masks" / f"{i}.png") as mk,
            ):
                im.load()
                mk.load()
                assert im.size == mk.size, f"{lvl}/{i}: image and mask sizes differ"
                assert mk.getextrema()[1] == 255, f"{lvl}/{i}: empty mask"
        print(f"inputs {lvl}: {len(ids)} images and masks open, sizes match")
    total = left = 0
    for seed, lvl in WORK:
        out = m.raw_dir(seed) / lvl
        todo = sum(not (out / f"{i}.png").exists() for i in ids)
        total, left = total + len(ids), left + todo
        where = out.relative_to(m.DATA_ROOT)
        print(
            f"seed {seed} {lvl}: {len(ids)} fills, {todo} left -> <DATA_ROOT>/{where}"
        )
    print(f"total {total} fills, {left} left")


def load_once(offload: str) -> None:
    """Make stage 1's fill() load the model once per process, and place it as `offload` says."""
    import torch
    from check_flux_a4000 import Timed
    from diffusers import FluxFillPipeline

    if offload not in ("", "hybrid2", "split2"):
        raise SystemExit(f"FLUX_OFFLOAD={offload}: use hybrid2 or split2")
    real, box = FluxFillPipeline.from_pretrained, {}

    def patched(*args, **kwargs):
        if "pipe" not in box:
            pipe = real(*args, **kwargs)
            mode = {"hybrid2": ("hybrid", 2), "split2": ("split2", 0)}
            box["pipe"] = Timed(pipe, *mode[offload]) if offload else pipe
            print(
                f"model ready on {torch.cuda.get_device_name()}, offload {offload or 'none'}",
                flush=True,
            )
        return box["pipe"]

    FluxFillPipeline.from_pretrained = patched


def units(names: list[str], offload: str) -> None:
    lists = [part.split() for part in " ".join(names).split("+")]
    todo = [
        [(int(s), lvl, r == ["r"]) for s, lvl, *r in (n.split(":") for n in part)]
        for part in lists
    ]
    for t in todo:
        assert {(s, lvl) for s, lvl, _ in t} == set(WORK), "list all seven units"
    assert len(todo) == 1 or offload == "split2", "two lists need FLUX_OFFLOAD=split2"

    def work(t):
        for seed, lvl, reverse in t:
            end = " from the end" if reverse else ""
            print(f"unit seed {seed} {lvl}{end}", flush=True)
            m.fill([lvl], 28, 30.0, [seed], 0, reverse)

    if len(todo) == 1:
        work(todo[0])
    else:
        from check_flux_a4000 import in_threads
        from diffusers import FluxFillPipeline
        from torch import bfloat16

        # the same call as in stage 1's fill(), made once here for both threads
        pipe = FluxFillPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-Fill-dev", torch_dtype=bfloat16
        )
        in_threads(pipe, [lambda t=t: work(t) for t in todo])
    print("all units done", flush=True)


if __name__ == "__main__":
    cmd, offload = sys.argv[1:2], os.environ.get("FLUX_OFFLOAD", "")
    if cmd == ["plan"]:
        plan()
    elif cmd == ["units"]:
        load_once(offload)
        units(sys.argv[2:], offload)
    else:
        if cmd == ["fill"] and offload:
            load_once(offload)
        m.main()
