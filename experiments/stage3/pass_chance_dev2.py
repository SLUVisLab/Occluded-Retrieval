"""How often would each dev-2 claim pass its rule if the dev gains were exactly right? (Q49 rules)

Reads saved dev ranks only: no GPU, no model, and nothing of dev-2. Run it before the dev-2 scoring, after
`score_dev2.py --split dev` has written the ranks (a few seconds on the CPU).

One round draws 838 queries from the 1,000 dev queries, with replacement and the same ones for every
encoder, as a stand-in for dev-2, and applies the rules of Q49 (R@10):

  claims 1, 3, 4, 5   all three occl-mixed seeds have a 95% paired-bootstrap interval above zero
  claim 2a            the seed ranges of occl-mixed and occl-people overlap
  claim 2b            every occl-rect seed is below every occl-mixed and occl-people seed

The share of rounds in which a rule holds is its pass chance. The dev result is taken as the truth, which is
optimistic for gains that were picked because they looked good on dev. The encoders stay the same, as they
do in the real scoring.

A paired difference is -1, 0 or +1 per query, so its bootstrap depends only on how many queries were gained
and lost. The resamples are drawn from those counts, once per distinct pair. This is the same bootstrap as in
score_dev2.py, but not the same random draws.

Writes <DATA_ROOT>/stage3/probes/pass_chance_dev2/summary.json, with the time and whether dev-2 was scored.
"""

from __future__ import annotations

import json
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT

PROBES = DATA_ROOT / "stage3" / "probes"
RANKS = PROBES / "score_dev2" / "dev" / "ranks.npz"
MARKER = PROBES / "score_dev2" / "dev2" / "SCORED.json"  # only checked for existence
OUT = PROBES / "pass_chance_dev2"
N_DEV2, ROUNDS, N_BOOT, SEED, K = 838, 10_000, 10_000, 0, 10
MIXED, PEOPLE, RECT = (
    [f"occl-{x}-s{s}" for s in range(3)] for x in ("mixed", "people", "rect")
)
CLAIMS = {  # claim -> (level, row, row it is compared with, encoder of that row: None = the same)
    "1 high": ("high", "h", "h", "frozen"),
    "3 high": ("high", "s_flux", "h", None),
    "4 high": ("high", "s_flux5", "h", None),
    "5 medium": ("medium", "s_flux_rr", "h", None),
    "5 high": ("high", "s_flux_rr", "h", None),
}


@cache
def gains(up: int, down: int) -> bool:
    """Is the 95% interval of (up - down) / N_DEV2 above zero?"""
    rng = np.random.default_rng([SEED, up, down])
    p = np.array([up, down, N_DEV2 - up - down]) / N_DEV2
    c = rng.multinomial(N_DEV2, p, size=N_BOOT)
    return bool(np.percentile(c[:, 0] - c[:, 1], 2.5) > 0)


def main() -> None:
    scored = MARKER.exists()
    ranks = np.load(RANKS)

    def hit(model, level, row):
        r = ranks[f"{model}|{level}|{row}"]  # 1-based, 0 = not found
        return ((r > 0) & (r <= K)).astype(np.int64)

    n = len(hit("frozen", "high", "h"))
    assert n == 1000, n
    draws = np.random.default_rng(SEED).integers(0, n, (ROUNDS, N_DEV2))
    # how often each dev query was drawn in each round
    times = np.stack([np.bincount(d, minlength=n) for d in draws])

    result = {}
    for name, (level, a, b, ref) in CLAIMS.items():
        ok = np.zeros((ROUNDS, 3), bool)
        dev = []
        for j, m in enumerate(MIXED):
            d = hit(m, level, a) - hit(ref or m, level, b)
            dev.append(100 * d.mean())
            up, down = times @ (d > 0), times @ (d < 0)
            ok[:, j] = [gains(int(u), int(v)) for u, v in zip(up, down, strict=True)]
        result[name] = {
            "dev_gain": dev,
            "per_seed": ok.mean(0).tolist(),
            "pass": ok.all(1).mean(),
        }

    s = {
        g: np.stack([times @ hit(m, "high", "h") for m in ms])
        for g, ms in (("mixed", MIXED), ("people", PEOPLE), ("rect", RECT))
    }
    lo, hi = ({g: f(v, axis=0) for g, v in s.items()} for f in (np.min, np.max))
    a = (lo["mixed"] <= hi["people"]) & (lo["people"] <= hi["mixed"])
    b = hi["rect"] < np.minimum(lo["mixed"], lo["people"])
    result["2a high"], result["2b high"] = {"pass": a.mean()}, {"pass": b.mean()}

    print(f"dev-2 scored already: {scored}")
    print(f"{ROUNDS} rounds of {N_DEV2} dev queries; dev gains taken as the truth\n")
    for name in sorted(result):
        r = result[name]
        extra = ""
        if "dev_gain" in r:
            extra = (
                "   dev " + " / ".join(f"{v:+.1f}" for v in r["dev_gain"])
                + "   one seed alone " + " / ".join(f"{100 * v:.0f}%" for v in r["per_seed"])
            )  # fmt: skip
        print(f"claim {name:9s} passes in {100 * r['pass']:5.1f}%{extra}")

    OUT.mkdir(parents=True, exist_ok=True)
    info = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "dev2_scored_already": scored,
        "rounds": ROUNDS,
        "queries": N_DEV2,
        "claims": {k: result[k] for k in sorted(result)},
    }
    (OUT / "summary.json").write_text(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
