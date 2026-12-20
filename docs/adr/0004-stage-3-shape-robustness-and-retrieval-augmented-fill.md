# Stage 3 tests unseen shapes, and puts the feature guesser on the occlusion-trained encoder

Stage 2 did not support ADR 0003's bet as built. On dev (`high`, R@10, black-mask query), feature-space inpainting on the frozen encoder scored 37.1 to 37.4, significantly below FLUX + the frozen encoder (40.8). The plain occlusion-trained encoder, never given the mask, reached 42.4. Every trained method's gain also roughly halved on occlusion masks from a shape bank no model trained on (PASCAL VOC person outlines; occlusion-trained +6.8 → +4.0). And the real TraffickCam masks are drawn with the app's Select and Brush tools, unlike any of our training silhouettes.

So stage 3 asks whether gains survive **unseen shapes**, and reruns the comparison fairly: equal steps, 3 seeds, checkpoints picked on held-out hotels and reported on dev, and timing against FLUX. Feature-space inpainting stays the contribution, in a new form:
- **Base encoder:** the occlusion-trained encoder, not the frozen one. Every new row is compared with that encoder alone, not only with FLUX.
- **Retrieval-augmented:** the guesser also looks at the top-ranked gallery photos from a first search.
- **Fill confidence:** a per-patch weight says how much each guess counts next to the visible patches, in pooling and in attention.
- **Multi-guess:** several guesses instead of one average guess, as a secondary arm whose disagreement flags uncertain queries.

**Status:** accepted, 2026-12-20 (jmacd867, stage-3 design round 1). Details are in the draft [`notes/specs/stage3.md`](../../notes/specs/stage3.md), which is not final.

## Considered options

- **Rescue the stage-2 guesser on the frozen encoder** (more steps, more capacity): rejected as the main line. It starts 5 R@10 points behind the occlusion-trained encoder on dev.
- **Make stage 2 trustworthy first, with no new method:** folded in. The fairness rules apply to every stage-3 run.
- **A pixel inpainter tuned to continue walls without adding objects:** a pixel method, so not this contribution; proposed as a later arm, not decided.
- **Uncertainty, a SteerViT adapter, text prompts:** parked. Multi-guess inpainting covers the uncertainty idea inside the guesser.

## Consequences

- Query expansion, the training-free retrieval trick, is a required baseline for the retrieval-augmented guesser.
- Fill harm and fill help are reported for every filled query, pixel or feature, as the measure of whether a fill misleads the search.
- If the first search returns the wrong hotel, the retrieval-augmented guess can reinforce it. Fill confidence and fill harm are how that is caught.
- `fi-ft-k8` (guesser and encoder trained together) fell below the occlusion-trained encoder on dev (39.4 vs 42.4). The new module starts from the occlusion-trained encoder's weights and must beat it.
