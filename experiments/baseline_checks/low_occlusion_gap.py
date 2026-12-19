"""Is "filled beats clean at low occlusion" in the baselines author's baselines real, or noise?

At low occlusion (median 1% of pixels hidden), several filled conditions score above the
clean query on hotel@100 in the baselines author's table. This re-scores his saved per-query results and
puts paired bootstrap intervals on (condition - clean) for every encoder and level.

Reads the baselines author's project read-only (INPAINT_RETRIEVAL_DIR, see experiments/local_paths.py).
CPU only.
Writes <DATA_ROOT>/checks/low_occlusion_gap.csv and prints a summary.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT, local_path

IPR_DIR = local_path("INPAINT_RETRIEVAL_DIR")
KNN = IPR_DIR / "results" / "knn"
OUT = DATA_ROOT / "checks" / "low_occlusion_gap.csv"

KS = (1, 10, 100)
N_BOOT = 10_000
SEED = 0


def load_hotels() -> tuple[dict[int, int], dict[int, int]]:
    with open(IPR_DIR / "manifests" / "queries_2k.csv") as f:
        queries = {int(r["image_id"]): int(r["hotel_id"]) for r in csv.DictReader(f)}
    with open(IPR_DIR / "manifests" / "gallery.csv") as f:
        gallery = {int(r["image_id"]): int(r["hotel_id"]) for r in csv.DictReader(f)}
    return queries, gallery


def first_hit_rank(path: Path, queries, gallery) -> dict[int, int]:
    """Query id -> 1-based rank of the first same-hotel gallery image (0 = not in top 100)."""
    ranks = {}
    with open(path) as f:
        for row in csv.reader(f):
            qid = int(row[0])
            hits = [gallery[int(g)] == queries[qid] for g in row[1:]]
            ranks[qid] = hits.index(True) + 1 if any(hits) else 0
    return ranks


def found_by(ranks: np.ndarray, k: int) -> np.ndarray:
    return (ranks > 0) & (ranks <= k)


def main() -> None:
    queries, gallery = load_hotels()
    qids = sorted(queries)
    files = sorted(KNN.glob("*.csv"))
    encoders = sorted(
        {
            f.stem.removeprefix("clean_none_")
            for f in files
            if f.stem.startswith("clean_none_")
        }
    )
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(qids), size=(N_BOOT, len(qids)))

    rows = []
    for enc in encoders:
        clean = first_hit_rank(KNN / f"clean_none_{enc}.csv", queries, gallery)
        c = np.array([clean[q] for q in qids])
        for f in files:
            stem = f.stem
            if not stem.endswith(f"_{enc}") or stem.startswith("clean_"):
                continue
            cond_level = stem.removesuffix(f"_{enc}")
            cond, level = cond_level.rsplit("_", 1)
            r = first_hit_rank(f, queries, gallery)
            if set(r) != set(qids):
                raise SystemExit(f"{f.name}: query set differs from the manifest")
            x = np.array([r[q] for q in qids])
            for k in KS:
                a, b = found_by(x, k).astype(float), found_by(c, k).astype(float)
                d = a - b
                diffs = d[boot].mean(1) * 100
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                rows.append(
                    {
                        "encoder": enc,
                        "condition": cond,
                        "level": level,
                        "k": k,
                        "clean": round(100 * b.mean(), 2),
                        "condition_score": round(100 * a.mean(), 2),
                        "diff": round(100 * d.mean(), 2),
                        "ci_lo": round(lo, 2),
                        "ci_hi": round(hi, 2),
                        "only_condition_found": int(((a == 1) & (b == 0)).sum()),
                        "only_clean_found": int(((a == 0) & (b == 1)).sum()),
                    }
                )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{len(qids)} queries, {N_BOOT} paired bootstrap resamples. Wrote {OUT}")
    print("\nLow occlusion, condition minus clean (points), 95% CI; * = CI excludes 0")
    for k in KS:
        print(f"\nhotel@{k}")
        for row in rows:
            if row["level"] != "low" or row["k"] != k:
                continue
            star = "*" if row["ci_lo"] > 0 or row["ci_hi"] < 0 else " "
            print(
                f"  {row['encoder']:<20} {row['condition']:<14} clean {row['clean']:5.1f}"
                f"  cond {row['condition_score']:5.1f}  diff {row['diff']:+5.1f}"
                f" [{row['ci_lo']:+5.1f}, {row['ci_hi']:+5.1f}]{star}"
                f"  gained {row['only_condition_found']:3d} lost {row['only_clean_found']:3d}"
            )


if __name__ == "__main__":
    main()
