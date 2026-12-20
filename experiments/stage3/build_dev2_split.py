"""Build the stage-3 dev-2 split: a second hotel-disjoint query set, scored once for the final table.

The dev recipe of experiments/stage1/build_dev_split.py, from the gallery hotels that are neither
the baselines author's 2,000 test-query hotels nor dev hotels (notes/specs/stage3.md, Q10):

- candidates: Hotels-50K test photos (TraffickCam) with a clean file and official masks at all
  three levels, of a gallery hotel that is not a test-query or dev hotel
- usable (GLOSSARY.md): the hotel has a gallery photo from a different visit than the query. A
  visit is a TraffickCam upload day (the baselines author's encoder index: `tc_<day>`); every
  travel-site gallery photo is its own visit
- one query per hotel (every hotel with a usable query), picked with a seed from its usable
  candidates, seed 20261220; official masks, hidden fraction as in the dev split
- query types true_paste, black, white at all three levels: `python .../build_dev2_split.py
  make_queries` runs stage 1's make_dev_queries.py on this manifest (written under DATA_ROOT)

Writes:
- <DATA_ROOT>/stage3/dev2/dev2.csv: full manifest with paths (gitignored)
- experiments/stage3/manifests/dev2_ids.csv: ids and areas only, no paths (in git; public repo)
- <DATA_ROOT>/stage3/dev2/dev2_summary.json
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "stage1"))
sys.path.insert(0, str(HERE.parent / "stage2"))
from build_dev_split import LEVELS, hidden_fraction, index_tree
from local_paths import DATA_ROOT, local_path

SEED = 20261220
IPR_DIR = local_path("INPAINT_RETRIEVAL_DIR")
TEST = local_path("H50K_TEST_DIR")
META = local_path("H50K_DATA_DIR") / "input" / "dataset"
DEV_IDS = HERE.parent / "stage1" / "manifests" / "dev_1k_ids.csv"
OUT_DIR = DATA_ROOT / "stage3" / "dev2"
OUT_FULL = OUT_DIR / "dev2.csv"
OUT_IDS = HERE / "manifests" / "dev2_ids.csv"


def day(ts: pd.Series) -> pd.Series:
    return ts.astype(str).str.split(" ").str[0]


def main() -> None:
    gallery = pd.read_csv(IPR_DIR / "manifests" / "gallery.csv")
    queries = pd.read_csv(
        IPR_DIR / "manifests" / "queries_2k.csv", usecols=["image_id", "hotel_id"]
    )
    dev = pd.read_csv(DEV_IDS)
    gallery_hotels = set(gallery.hotel_id)
    test_hotels, test_ids = set(queries.hotel_id), set(queries.image_id)
    dev_hotels = set(dev.hotel_id)

    # visits: TraffickCam upload day; travel-site photos are each their own visit
    tr = pd.read_csv(
        META / "train_set.csv",
        header=None,
        usecols=[0, 3, 4],
        names=["image_id", "source", "ts"],
        low_memory=False,
    )
    tr["image_id"] = pd.to_numeric(tr.image_id, errors="coerce")
    tr = (
        tr.dropna(subset=["image_id"])
        .astype({"image_id": int})
        .drop_duplicates("image_id")
    )
    g = gallery.merge(tr, on="image_id", how="left")
    assert g.source.notna().all(), "gallery photo missing from train_set.csv"
    g["visit"] = np.where(
        g.source == "traffickcam", "tc_" + day(g.ts), "web_" + g.image_id.astype(str)
    )
    gallery_visits = g.groupby("hotel_id").visit.agg(set).to_dict()

    test_meta = pd.read_csv(META / "test_set.csv").set_index("image_id")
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

    def usable(i: int, hotel: int) -> bool:
        visit = "tc_" + str(test_meta.at[i, "upload_timestamp"]).split(" ")[0]
        return bool(gallery_visits[hotel] - {visit})

    pool = sorted(
        i
        for i, (p, hotel, _) in clean.items()
        if hotel in gallery_hotels
        and hotel not in test_hotels
        and hotel not in dev_hotels
        and i not in test_ids
        and p.parent.name == "traffickcam"
        and has_all(i)
    )
    pool_hotels = sorted({clean[i][1] for i in pool})
    cand: dict[int, list[int]] = {}
    for i in pool:
        if usable(i, clean[i][1]):
            cand.setdefault(clean[i][1], []).append(i)
    hotels = sorted(cand)

    rng = np.random.default_rng(SEED)
    picks = [int(rng.choice(cand[h])) for h in hotels]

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

    # Disjointness: dev, test-query, held-out and encoder-training hotels
    from data import splits

    tr_df, _, val_df = splits()
    got = {r["hotel_id"] for r in full}
    held = set(val_df.hotel_id)
    encoder_hotels = set(tr_df.hotel_id) | held
    assert len(got) == len(full) == len(picks)
    assert not got & dev_hotels, "overlap with dev hotels"
    assert not got & test_hotels, "overlap with test-query hotels"
    assert not {r["image_id"] for r in full} & test_ids
    assert not got & held, "overlap with held-out hotels"
    assert not got & encoder_hotels, "overlap with encoder-training hotels"
    assert got <= gallery_hotels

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
        "gallery_hotels": len(gallery_hotels),
        "test_query_hotels": len(test_hotels),
        "dev_hotels": len(dev_hotels),
        "hotels_not_test_or_dev": len(gallery_hotels - test_hotels - dev_hotels),
        "hotels_with_complete_test_photo": len(pool_hotels),
        "candidate_photos": len(pool),
        "hotels_with_usable_query": len(hotels),
        "picked": len(full),
        "chains_known": sum(r["chain_id"] > -1 for r in full),
        "area_pct_10_50_90": {
            lvl: pct([r[f"{lvl}_area"] for r in full]) for lvl in LEVELS
        },
        "overlap_asserts": "dev, test-query, held-out, encoder-training hotels: none",
    }
    (OUT_DIR / "dev2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_FULL} and {OUT_IDS}")


def make_queries() -> None:
    """Run stage 1's make_dev_queries on the dev-2 manifest (outputs under DATA_ROOT/stage3/dev2)."""
    import make_dev_queries as m

    m.DEV = OUT_DIR
    m.MANIFEST = OUT_FULL
    m.Q = OUT_DIR / "queries"
    m.INP = OUT_DIR / "inpaint_inputs"
    m.main()


if __name__ == "__main__":
    if sys.argv[1:] == ["make_queries"]:
        make_queries()
    else:
        main()
