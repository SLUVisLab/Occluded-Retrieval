"""Build the stage-1 dev split: hotel-disjoint TraffickCam queries for choosing settings.

Hotels-50K has no validation split, and the baselines author's 2,000 queries are test queries that stage 1
may only score once. This draws a separate set of queries from test images whose hotels
are in the gallery but are NOT among the 2,000 query hotels, so no tuning touches a test
hotel. Rules (decided 2026-12-18, see notes/specs/steervit-stage1.md):

- candidates: Hotels-50K test images with a clean file and official masks at all three
  levels, whose hotel has gallery images and is not a hotel of the baselines author's 2,000 queries
- 1,000 images, at most one per hotel, seed 20261218
- mask area = fraction of pixels the official mask hides (before any dilation), computed
  exactly as the baselines author's scripts/build_manifests.py does (commit 1a96979)

Writes:
- <DATA_ROOT>/dev/dev_1k.csv: full manifest with paths (gitignored)
- experiments/stage1/manifests/dev_1k_ids.csv: ids and areas only, no paths (in git; the
  repo is public)
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT, local_path

SEED = 20261218
N = 1000
LEVELS = ("low", "medium", "high")
IPR_DIR = local_path("INPAINT_RETRIEVAL_DIR")  # the baselines author's project: manifests
TEST = local_path("H50K_TEST_DIR")  # Hotels-50K test set
HERE = Path(__file__).resolve().parent
OUT_FULL = DATA_ROOT / "dev" / "dev_1k.csv"
OUT_IDS = HERE / "manifests" / "dev_1k_ids.csv"


def index_tree(root: Path) -> dict[int, tuple[Path, int, int]]:
    """image_id -> (path, hotel_id, chain_id) for every jpg under root, skipping masks/."""
    out = {}
    for dp, _, fns in os.walk(root):
        if os.path.basename(dp) == "masks":
            continue
        d = Path(dp)  # .../<chain>/<hotel>/<source>
        for fn in fns:
            if fn.lower().endswith(".jpg") and not fn.startswith("."):
                out[int(Path(fn).stem)] = (
                    d / fn,
                    int(d.parent.name),
                    int(d.parent.parent.name),
                )
    return out


def hidden_fraction(mask: Path) -> float:
    # Provided masks: black (0) = occluded, white = visible.
    return float((np.asarray(Image.open(mask).convert("L")) < 128).mean())


def main() -> None:
    with open(IPR_DIR / "manifests" / "gallery.csv") as f:
        gallery_hotels = {int(r["hotel_id"]) for r in csv.DictReader(f)}
    with open(IPR_DIR / "manifests" / "queries_2k.csv") as f:
        rows = list(csv.DictReader(f))
    test_ids = {int(r["image_id"]) for r in rows}
    test_hotels = {int(r["hotel_id"]) for r in rows}

    clean = index_tree(TEST / "unoccluded")
    levels = {lvl: index_tree(TEST / f"{lvl}_occlusions") for lvl in LEVELS}

    def has_all(i: int) -> bool:
        if i not in clean:
            return False
        for lvl in LEVELS:
            if i not in levels[lvl]:
                return False
            p = levels[lvl][i][0]
            if not (p.parent / "masks" / f"{p.stem}.png").exists():
                return False
        return True

    candidates = sorted(
        i
        for i, (_, hotel, _) in clean.items()
        if hotel in gallery_hotels
        and hotel not in test_hotels
        and i not in test_ids
        and has_all(i)
    )
    by_hotel: dict[int, list[int]] = {}
    for i in candidates:
        by_hotel.setdefault(clean[i][1], []).append(i)

    rng = np.random.default_rng(SEED)
    hotels = sorted(by_hotel)
    chosen_hotels = sorted(rng.choice(hotels, size=N, replace=False).tolist())
    picks = sorted(int(rng.choice(by_hotel[h])) for h in chosen_hotels)

    full, ids = [], []
    for i in picks:
        path, hotel, chain = clean[i]
        row = {
            "image_id": i,
            "hotel_id": hotel,
            "chain_id": chain,
            "clean_path": str(path),
        }
        id_row = {"image_id": i, "hotel_id": hotel, "chain_id": chain}
        for lvl in LEVELS:
            img = levels[lvl][i][0]
            mask = img.parent / "masks" / f"{img.stem}.png"
            area = round(hidden_fraction(mask), 6)
            row |= {
                f"{lvl}_img": str(img),
                f"{lvl}_mask": str(mask),
                f"{lvl}_area": area,
            }
            id_row[f"{lvl}_area"] = area
        full.append(row)
        ids.append(id_row)

    assert len({r["hotel_id"] for r in full}) == N
    assert not ({r["hotel_id"] for r in full} & test_hotels)
    assert not ({r["image_id"] for r in full} & test_ids)

    for out, data in ((OUT_FULL, full), (OUT_IDS, ids)):
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)

    def pct(xs):
        return [round(100 * float(np.percentile(xs, q)), 1) for q in (10, 50, 90)]

    summary = {
        "seed": SEED,
        "candidates": len(candidates),
        "candidate_hotels": len(hotels),
        "picked": N,
        "chains_known": sum(r["chain_id"] > -1 for r in full),
        "area_pct_10_50_90": {
            lvl: pct([r[f"{lvl}_area"] for r in full]) for lvl in LEVELS
        },
        "test_2k_area_pct_10_50_90": {
            lvl: pct([float(r[f"{lvl}_area"]) for r in rows]) for lvl in LEVELS
        },
    }
    (OUT_FULL.parent / "dev_1k_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_FULL} and {OUT_IDS}")


if __name__ == "__main__":
    main()
