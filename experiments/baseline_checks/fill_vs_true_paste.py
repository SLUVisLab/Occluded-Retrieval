"""The WashU collaborator's "inpainting helps because photos look newer": does any fill beat the real pixels?

The baselines author's fills are composited: only pixels inside the (dilated) hole change. So the only way
a "newer look" can show up in his results is a fill scoring *above* `true_paste`, the real
pixels in the same occluded file. This compares every condition against `true_paste` at the
same level, for every encoder, with a paired bootstrap over the 2,000 test queries.

Reads the baselines author's saved per-query results (INPAINT_RETRIEVAL_DIR). CPU only.
Writes <DATA_ROOT>/checks/fill_vs_true_paste.csv and prints the conditions whose interval
lies above zero.
"""

from __future__ import annotations

import csv

import numpy as np
from low_occlusion_gap import (
    DATA_ROOT,
    KNN,
    KS,
    N_BOOT,
    SEED,
    first_hit_rank,
    found_by,
    load_hotels,
)

OUT = DATA_ROOT / "checks" / "fill_vs_true_paste.csv"
LEVELS = ("low", "medium", "high")


def main() -> None:
    queries, gallery = load_hotels()
    qids = sorted(queries)
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(qids), size=(N_BOOT, len(qids)))
    files = sorted(KNN.glob("*.csv"))
    encoders = sorted(
        f.stem.removeprefix("clean_none_")
        for f in files
        if f.stem.startswith("clean_none_")
    )

    def ranks(name: str) -> np.ndarray:
        r = first_hit_rank(KNN / f"{name}.csv", queries, gallery)
        return np.array([r[q] for q in qids])

    rows = []
    for enc in encoders:
        for lvl in LEVELS:
            ref_file = KNN / f"true_paste_{lvl}_{enc}.csv"
            if not ref_file.exists():
                continue
            ref = ranks(f"true_paste_{lvl}_{enc}")
            for f in files:
                stem = f.stem
                if not stem.endswith(f"_{lvl}_{enc}") or stem.startswith("true_paste_"):
                    continue
                cond = stem.removesuffix(f"_{lvl}_{enc}")
                x = ranks(stem)
                for k in KS:
                    a = found_by(x, k).astype(float)
                    b = found_by(ref, k).astype(float)
                    d = a - b
                    lo, hi = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
                    rows.append(
                        {
                            "encoder": enc,
                            "level": lvl,
                            "condition": cond,
                            "k": k,
                            "true_paste": round(100 * b.mean(), 2),
                            "condition_score": round(100 * a.mean(), 2),
                            "diff": round(100 * d.mean(), 2),
                            "ci_lo": round(lo, 2),
                            "ci_hi": round(hi, 2),
                        }
                    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    print(
        f"{len(rows)} comparisons ({len(qids)} queries, {N_BOOT} resamples). Wrote {OUT}"
    )
    above = [r for r in rows if r["ci_lo"] > 0]
    print(f"\nConditions significantly ABOVE true_paste (95% CI > 0): {len(above)}")
    for r in above:
        print(
            f"  {r['encoder']:<18} {r['level']:<7} {r['condition']:<13} @{r['k']:<3}"
            f" true_paste {r['true_paste']:5.1f}  cond {r['condition_score']:5.1f}"
            f"  diff {r['diff']:+5.1f} [{r['ci_lo']:+5.1f}, {r['ci_hi']:+5.1f}]"
        )
    print("\nBest fill vs true_paste, hotel@10 (diff, 95% CI):")
    for enc in encoders:
        for lvl in LEVELS:
            cands = [
                r
                for r in rows
                if r["encoder"] == enc
                and r["level"] == lvl
                and r["k"] == 10
                and not r["condition"].startswith("masked_")
            ]
            if cands:
                b = max(cands, key=lambda r: r["diff"])
                print(
                    f"  {enc:<18} {lvl:<7} {b['condition']:<13} {b['diff']:+5.1f}"
                    f" [{b['ci_lo']:+5.1f}, {b['ci_hi']:+5.1f}]"
                )


if __name__ == "__main__":
    main()
