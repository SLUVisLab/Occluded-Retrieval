"""A second reading of the dev-2 headline rows (Q54), and one comparison chosen after the scoring.

Reads saved first-hit ranks only: no GPU, no model, and it scores nothing again. Run it after
`score_dev2.py` has written the ranks (a few seconds on the CPU).

Part 1 was registered before dev-2 was scored (Q54). For claims 1, 3, 4 and 5 of Q49 it gives the gain
in R@10 averaged over the three occl-mixed seeds, with one interval:

  per query    the mean over the three seeds of the hit (1 or 0), on each side of the comparison
  gain         the mean over the queries of the difference between the two sides
  interval     paired bootstrap over queries (10,000 resamples, seed 0, 95%), with the same queries
               drawn for all seeds and both sides

In claim 1 the other side is the frozen encoder, which has no seeds. A claim is "supported on average"
if the whole interval lies above zero. This reading is secondary: the rule that counts is the 3-of-3
rule printed by score_dev2.py.

Part 2 was NOT registered. It was chosen after the dev-2 numbers had been seen, so it is a description
and no test: the mean-mask query + one FLUX fill, minus the FLUX fill alone, at each level and pooled
over the three levels (per query, the mean over the levels). The same difference is also given for the
frozen encoder at medium and high.

Rank format: first-hit rank, 1-indexed, 0 = no hit in the top 100.

Writes <DATA_ROOT>/stage3/probes/second_reading_dev2/summary.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT

PROBES = DATA_ROOT / "stage3" / "probes"
OUT = PROBES / "second_reading_dev2"
N_BOOT, SEED, K = 10_000, 0, 10
MIXED = [f"occl-mixed-s{s}" for s in range(3)]
LEVELS = ("low", "medium", "high")
# claim -> (level, row, row it is compared with, True if that row is on the frozen encoder)
REGISTERED = {
    "1": ("high", "h", "h", True),
    "3": ("high", "s_flux", "h", False),
    "4": ("high", "s_flux5", "h", False),
    "5 medium": ("medium", "s_flux_rr", "h", False),
    "5 high": ("high", "s_flux_rr", "h", False),
}


def hit(ranks: np.ndarray) -> np.ndarray:
    return ((ranks >= 1) & (ranks <= K)).astype(float)


def seed_mean(z, level: str, row: str) -> np.ndarray:
    return np.mean([hit(z[f"{m}|{level}|{row}"]) for m in MIXED], axis=0)


def interval(diff: np.ndarray, idx: np.ndarray) -> dict:
    boot = diff[idx].mean(axis=1) * 100
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"gain": float(diff.mean() * 100), "lo": float(lo), "hi": float(hi)}


def show(label: str, r: dict, verdict: str = "") -> None:
    print(f"  {label:44s} {r['gain']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]  {verdict}")


def read_split(split: str) -> dict | None:
    path = PROBES / "score_dev2" / split / "ranks.npz"
    if not path.exists():
        print(f"{split}: no saved ranks, skipped")
        return None
    z = np.load(path)
    n = len(z["frozen|high|h"])
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    out = {"queries": n, "registered": {}, "not_registered": {}}

    print(f"\n=== {split}, {n} queries, R@{K}, points")
    print(
        "-- Q54, registered before the scoring: gain averaged over the occl-mixed seeds"
    )
    for claim, (level, row, other, other_frozen) in REGISTERED.items():
        right = (
            hit(z[f"frozen|{level}|{other}"])
            if other_frozen
            else seed_mean(z, level, other)
        )
        r = interval(seed_mean(z, level, row) - right, idx)
        r["supported_on_average"] = r["lo"] > 0
        out["registered"][claim] = r
        side = "frozen " + other if other_frozen else other
        show(
            f"claim {claim}: {row} - {side}, {level}",
            r,
            "supported on average" if r["lo"] > 0 else "NOT supported on average",
        )

    print("-- NOT registered, chosen after the scoring: s_flux - f_flux")
    per_level = {
        lv: seed_mean(z, lv, "s_flux") - seed_mean(z, lv, "f_flux") for lv in LEVELS
    }
    for lv in LEVELS:
        out["not_registered"][lv] = interval(per_level[lv], idx)
        show(f"occl-mixed, {lv}", out["not_registered"][lv])
    out["not_registered"]["pooled"] = interval(
        np.mean(list(per_level.values()), axis=0), idx
    )
    show("occl-mixed, pooled over the three levels", out["not_registered"]["pooled"])
    for lv in ("medium", "high"):
        key = f"frozen {lv}"
        out["not_registered"][key] = interval(
            hit(z[f"frozen|{lv}|s_flux"]) - hit(z[f"frozen|{lv}|f_flux"]), idx
        )
        show(f"frozen, {lv}", out["not_registered"][key])
    return out


def main() -> None:
    summary = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "k": K,
        "resamples": N_BOOT,
        "seed": SEED,
    }
    for split in ("dev", "dev2"):
        summary[split] = read_split(split)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {(OUT / 'summary.json').relative_to(DATA_ROOT)}")


if __name__ == "__main__":
    main()
