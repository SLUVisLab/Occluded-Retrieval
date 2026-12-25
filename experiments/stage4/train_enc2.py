"""Stage 4, second encoder: train `resid` through an occlusion-trained encoder (notes/specs/stage4.md, "Second
encoder: design").

  python experiments/stage4/train_enc2.py --encoder occl-mixed-s0 --seed 0     # run resid-m0-s0

This runs train_net.py's own main() with two things exchanged, and nothing else:
- the encoder: the one named by --encoder instead of the frozen one. main() uses a single encoder, for the target
  (the clean photo's vector), for the filled photo's vector and for the held-out checks, so all three change.
- the output folder: <DATA_ROOT>/stage4/runs-enc2/<name>/ instead of runs2/.
The held-out gallery keeps the frozen encoder's vectors, as everywhere else.

The encoder is loaded at the place where main() loads its own, after the seeding, and takes the same draws from the
random numbers. So a run sees the same photos, augmentations and occlusion masks as rung 2's `resid` of that seed.

Names: resid-m<encoder seed>-s<fill seed>. With --encoder frozen (a check only: it repeats rung 2) resid-frozen-s<seed>.
Every other option goes to train_net.py unchanged; the settings of a real run are SETTINGS["resid"].
"""

from __future__ import annotations

import argparse
import sys

import fill_net
import train_net
from learned_fill import OUT, SEEDS
from phase1_common import load_encoder

RUNS_ENC2 = OUT / "runs-enc2"
MIXED = tuple(f"occl-mixed-s{s}" for s in range(3))


def enc2_name(encoder: str, seed: int) -> str:
    return f"resid-{encoder.replace('occl-mixed-s', 'm')}-s{seed}"


def second_encoder(name: str):
    """An encoder of stage 3 by name (or `frozen`), as fill_net.frozen_encoder() gives the frozen one: the class
    Hotel, on the GPU, in eval mode, with no gradient on any weight."""
    enc = load_encoder(name)[0].__self__
    assert type(enc).__name__ == "Hotel" and not enc.training, name
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def main(argv=None, runs=RUNS_ENC2) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], allow_abbrev=False
    )
    ap.add_argument("--encoder", required=True, choices=(*MIXED, "frozen"))
    ap.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args, rest = ap.parse_known_args(argv)
    for a in rest:  # argparse also accepts shortened names, so look at the start only
        if a.startswith(("--k", "--pi", "--n", "--t", "--se")):
            ap.error(
                f"{a}: the kind, the objective, the seed and the name are fixed here"
            )
    name = enc2_name(args.encoder, args.seed)
    print(f"{name}: trained through {args.encoder}", flush=True)
    # main() writes to train_net.RUNS2; load_net(), which it calls at the end, reads from fill_net.RUNS2
    train_net.RUNS2 = fill_net.RUNS2 = runs
    train_net.frozen_encoder = lambda: second_encoder(args.encoder)
    fixed = ["--kind", "resid", "--seed", str(args.seed), "--name", name]
    sys.argv = [sys.argv[0], *fixed, *rest]
    train_net.main()


if __name__ == "__main__":
    main()
