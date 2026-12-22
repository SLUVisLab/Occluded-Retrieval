"""Spot check of the dev-2 FLUX.1 Fill images: remake 24 of them one at a time, compare the files.

The 5,866 fills (run_flux_fill_dev2.py `units`) are made two at a time, in two threads that share
the model's weights. A rare threading fault could spoil a fill without an error. This script remakes
24 randomly picked fills in one thread, with the same code (stage 1's fill(), unchanged), the same
settings and the same weight placement (FLUX_OFFLOAD=split2), and compares the raw PNG files byte
for byte with the originals, which it only reads.

  plan            no GPU, no model: list the 24 fills, check their inputs, count the originals
  run [--resume]  remake them (two visible 16 GB cards, FLUX_OFFLOAD=split2), then compare
  compare         no GPU, no model: compare only

A different or missing file is a failure (exit code 1). 24 of 24 identical makes a fault in more
than about 12 % of the fills unlikely (95 % confidence); it cannot rule out a rarer one.

Everything is written under <DATA_ROOT>/stage3/probes/dev2_spotcheck/: inputs/ (links to the dev-2
inputs), raw/ (the remade fills) and result.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import run_flux_fill_dev2 as dev2
from PIL import Image

m = dev2.m  # stage 1's run_flux_fill, with its folders moved to dev-2
DEV2, INPUTS = m.DEV, m.INP  # taken before run() moves them; read only
OUT = m.DATA_ROOT / "stage3" / "probes" / "dev2_spotcheck"
Unit = tuple[int, str, str]  # seed, level, query id


def pick() -> list[Unit]:
    with open(dev2.IDS) as f:
        ids = [r["image_id"] for r in csv.DictReader(f)]
    units = sorted((seed, lvl, i) for seed, lvl in dev2.WORK for i in ids)
    assert len(units) == 5866, len(units)
    return random.Random(0).sample(units, 24)


def raw_file(root: Path, unit: Unit) -> Path:
    seed, lvl, i = unit
    return root / "raw" / m.name(seed) / lvl / f"{i}.png"


def make(folder: Path) -> Path:
    """Create a folder to write in; only under OUT, also when links are followed."""
    real = folder.resolve()
    assert real.is_relative_to(OUT.resolve()), f"{folder} is outside the output root"
    assert not real.is_relative_to(DEV2.resolve()), f"{folder} is among the originals"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def plan(picked: list[Unit]) -> None:
    there = 0
    for unit in picked:
        seed, lvl, i = unit
        for sub in ("images", "masks"):
            assert (INPUTS / lvl / sub / f"{i}.png").is_file(), f"no input: {unit}"
        done = raw_file(DEV2, unit).exists()
        there += done
        print(f"seed {seed} {lvl:6} {i:>8}  original {'exists' if done else 'not yet'}")
    print(f"{len(picked)} inputs and masks exist, {there} of {len(picked)} originals")


def run(picked: list[Unit], resume: bool) -> list[str]:
    """Remake the picked fills one at a time; returns the names of the GPUs."""
    if os.environ.get("FLUX_OFFLOAD") != "split2":
        raise SystemExit("run needs FLUX_OFFLOAD=split2 (and two visible GPUs)")
    missing = sum(not raw_file(DEV2, u).exists() for u in picked)
    if missing:
        raise SystemExit(f"{missing} of {len(picked)} originals do not exist yet")
    if not resume and any((OUT / "raw").rglob("*.png")):
        raise SystemExit("the output root already holds fills: remove, or use --resume")

    # fill() makes every image it finds in a folder, so each group gets a folder of links
    groups = sorted({(seed, lvl) for seed, lvl, _ in picked})
    for seed, lvl in groups:
        names = {f"{i}.png" for s, lv, i in picked if (s, lv) == (seed, lvl)}
        for sub in ("images", "masks"):
            folder = make(OUT / "inputs" / f"s{seed}" / lvl / sub)
            for n in names:
                if not (folder / n).is_symlink():
                    (folder / n).symlink_to((INPUTS / lvl / sub / n).resolve())
            assert {p.name for p in folder.iterdir()} == names, f"extra files: {folder}"

    dev2.load_once("split2")
    m.DEV = OUT
    for seed, lvl in groups:
        m.INP = OUT / "inputs" / f"s{seed}"
        make(m.raw_dir(seed) / lvl)
        m.fill([lvl], 28, 30.0, [seed], 0)  # the call that `units` makes

    import torch

    return [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())]


def pixels(a: Path, b: Path) -> dict:
    """How far apart two images are. Information only: the verdict is on the file bytes."""
    try:
        x, y = (np.asarray(Image.open(p).convert("RGB")).astype(int) for p in (a, b))
    except (OSError, SyntaxError) as e:  # a broken PNG must not stop the check
        return {"error": f"cannot be decoded: {type(e).__name__}"}
    if x.shape != y.shape:
        return {"error": f"sizes differ: {x.shape} and {y.shape}"}
    d = np.abs(x - y)
    return {"equal": not d.any(), "mean_abs": float(d.mean()), "max": int(d.max())}


def compare(picked: list[Unit], gpus: list[str] | None) -> int:
    """Compare SHA-256 of the files, write result.json; returns the number of failures."""
    rows = []
    for unit in picked:
        files = {"original": raw_file(DEV2, unit), "remade": raw_file(OUT, unit)}
        sha = {
            k: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
            for k, p in files.items()
        }
        row = dict(zip(("seed", "level", "id"), unit)) | {"sha256": sha}
        gone = [k for k, h in sha.items() if h is None]
        if not gone and sha["original"] == sha["remade"]:
            row["verdict"], note = "identical", ""
        elif gone:
            row["verdict"], note = "DIFFERENT", f"  missing: {', '.join(gone)}"
        else:
            row["verdict"], row["pixels"] = "DIFFERENT", pixels(*files.values())
            note = f"  pixels: {row['pixels']}"
        rows.append(row)
        print(f"seed {unit[0]} {unit[1]:6} {unit[2]:>8}  {row['verdict']}{note}")
    bad = sum(r["verdict"] != "identical" for r in rows)
    res = {
        "passed": bad == 0,
        "failures": bad,
        "gpus": gpus,  # null after `compare`, which does not see the GPUs
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "units": rows,
    }
    (make(OUT) / "result.json").write_text(json.dumps(res, indent=2))
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "compare"])
    ap.add_argument(
        "--resume", action="store_true", help="run: keep the fills of a stopped run"
    )
    args = ap.parse_args()
    picked = pick()
    if args.cmd == "plan":
        plan(picked)
    else:
        gpus = run(picked, args.resume) if args.cmd == "run" else None
        bad = compare(picked, gpus)
        n = len(picked)
        if bad:
            print(f"SPOT CHECK FAILED: {bad} of {n} differ")
        else:
            print(f"SPOT CHECK PASSED: {n}/{n} identical")
        raise SystemExit(int(bad > 0))
