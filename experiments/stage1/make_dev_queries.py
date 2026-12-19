"""Make the dev split's query types, the same way the baselines author's scripts/make_conditions.py does.

For each dev query and occlusion level (base = the dataset's occluded file, as a user would
hold it; hole = official mask dilated by 5 px, as in the baselines author's ipr/masks.py):

- true_paste: the real pixels pasted into the hole of the occluded file (fair clean query)
- black: the dataset's occluded file itself (the baselines author's masked_black)
- white: the occluded file with the hole set to white (as the TraffickCam app shows it)
- FLUX inputs: base image and hole mask as PNG, ready for a later FLUX run

Copied from the baselines author's inpaint-retrieval, commit 1a96979 (ipr/masks.py, make_conditions.py).
Writes under <DATA_ROOT>/dev/: queries/<type>/<level>/{<id>.png, manifest.csv} and
inpaint_inputs/<level>/{images,masks}/<id>.png. Nothing here goes in git.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT

DEV = DATA_ROOT / "dev"
MANIFEST = DEV / "dev_1k.csv"
Q = DEV / "queries"
INP = DEV / "inpaint_inputs"
LEVELS = ("low", "medium", "high")
DILATE_PX = 5


def hole(mask_path: str, dilate: int = DILATE_PX) -> np.ndarray:
    """bool (H, W): True where content is missing. Black in the provided mask = occluded."""
    h = np.asarray(Image.open(mask_path).convert("L")) < 128
    if dilate:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)
        )
        h = cv2.dilate(h.astype(np.uint8), k) > 0
    return h


def rgb(p) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def save(arr: np.ndarray, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(p)


def one(row: dict) -> dict:
    iid = row["image_id"]
    out = {}
    clean = rgb(row["clean_path"])
    for lvl in LEVELS:
        base = rgb(row[f"{lvl}_img"])
        h = hole(row[f"{lvl}_mask"])
        if clean.shape != base.shape:
            raise ValueError(f"{iid}: clean {clean.shape} vs occluded {base.shape}")
        tp = base.copy()
        tp[h] = clean[h]
        white = base.copy()
        white[h] = 255
        save(tp, Q / "true_paste" / lvl / f"{iid}.png")
        save(white, Q / "white" / lvl / f"{iid}.png")
        save(base, INP / lvl / "images" / f"{iid}.png")
        save((h * 255).astype(np.uint8), INP / lvl / "masks" / f"{iid}.png")
        out[lvl] = {
            "true_paste": str(Q / "true_paste" / lvl / f"{iid}.png"),
            "black": row[f"{lvl}_img"],
            "white": str(Q / "white" / lvl / f"{iid}.png"),
            "hole": str(INP / lvl / "masks" / f"{iid}.png"),
            "hole_area": float(h.mean()),
        }
    return {"image_id": iid, **out}


def main() -> None:
    with open(MANIFEST) as f:
        rows = list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(one, rows, chunksize=8))
    for lvl in LEVELS:
        for qtype in ("true_paste", "black", "white"):
            d = Q / qtype / lvl
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "manifest.csv", "w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["image_id", "path", "hole"])
                for r in results:
                    w.writerow([r["image_id"], r[lvl][qtype], r[lvl]["hole"]])
        areas = [r[lvl]["hole_area"] for r in results]
        print(
            f"{lvl}: {len(results)} queries, dilated hole median {100 * np.median(areas):.1f}%"
        )
    print(f"Wrote {Q} and {INP}")


if __name__ == "__main__":
    main()
