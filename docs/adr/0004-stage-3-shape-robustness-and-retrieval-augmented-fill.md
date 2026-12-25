# Stage 3 tests unseen shapes, and puts the feature guesser on the occlusion-trained encoder

Stage 2 did not support ADR 0003's bet as built. On dev (`high`, R@10, black-mask query), feature-space inpainting on the frozen encoder scored 37.1 to 37.4, significantly below FLUX + the frozen encoder (40.8). The plain occlusion-trained encoder, never given the mask, reached 42.4. Every trained method's gain also roughly halved on occlusion masks from a shape bank no model trained on (PASCAL VOC person outlines; occlusion-trained +6.8 → +4.0). And the real TraffickCam masks are drawn with the app's Select and Brush tools, unlike any of our training silhouettes.

So stage 3 asks whether gains survive **unseen shapes**, and reruns the comparison fairly: equal steps, 3 seeds, checkpoints picked on held-out hotels and reported on dev, and timing against FLUX. Feature-space inpainting stays the contribution, in a new form:
- **Base encoder:** the occlusion-trained encoder, not the frozen one. Every new row is compared with that encoder alone, not only with FLUX.
- **Headline: a feature fill supervised by the clean photo, with fill confidence.** The occlusion mask is known, and we paste occluders onto clean photos, so the guesser is trained against the real hidden-patch features. A per-patch weight says how much each guess counts next to the visible patches, in pooling and in attention.
- **Retrieval augmentation is an input, not the claim.** The guesser also looks at the top-ranked gallery photos from a first search. Occluded person re-ID already completes queries from gallery neighbours (DFPC 2211.14742, FRT 2301.01879, NFR 2105.07345), so this part is credited to them.
- **Secondary contributions:** multi-guess inpainting, whose disagreement flags uncertain queries; and the unseen-shape study, since no recognition or retrieval paper found measures a train/test occlusion-shape mismatch.

Why this framing (jmacd867, round 1 Q11, after a full-text read of the three re-ID papers): all three detect the occlusion rather than take it as given. None has a clean target for the hidden region, because real occlusions have no ground truth. None weights reconstructed features by confidence, and none makes several guesses. See [`notes/literature/stage3-arxiv-review.md`](../../notes/literature/stage3-arxiv-review.md).

**Status:** accepted, 2026-12-20 (jmacd867, stage-3 design round 1). Details are in [`notes/specs/stage3.md`](../../notes/specs/stage3.md), agreed 2026-12-20. **Update 2026-12-21 (jmacd867, Q41):** the headline is parked. Tests without training showed that even a perfect guess adds at most 4.0 R@10 points at dev `high` on the occlusion-trained encoder, so the 12 planned runs (feature fill, fill confidence, retrieval augmentation, DFPC-style baseline) were not trained. Multi-guess inpainting, which was to follow them, was not started. This bounds what a guesser could win; it does not show that one fails. The unseen-shape study was run, and it is a re-test: Black et al. (IJCV 2021) had already found on Hotels-50K that the shape used in training matters little. Results: [`experiments/stage3/README.md`](../../experiments/stage3/README.md).

## Considered options

- **Rescue the stage-2 guesser on the frozen encoder** (more steps, more capacity): rejected as the main line. It starts 5 R@10 points behind the occlusion-trained encoder on dev.
- **Make stage 2 trustworthy first, with no new method:** folded in. The fairness rules apply to every stage-3 run.
- **A pixel inpainter tuned to continue walls without adding objects:** a pixel method, so not this contribution; proposed as a later arm, not decided.
- **Retrieval augmentation as the headline ("DFPC for hotels"):** rejected. The re-ID papers above already do a first search, neighbour fusion and a second search.
- **Drop retrieval augmentation:** rejected. Their ablations show large gains from the neighbour step (DFPC Rank-1 68.6 → 75.8, FRT 56.5 → 69.5). FRT's gain shrinks with fewer gallery images per identity, and our gallery has about 7 per hotel, so the size of the gain is an open question.
- **Uncertainty, a SteerViT adapter, text prompts:** parked. Multi-guess inpainting covers the uncertainty idea inside the guesser.

## Consequences

- Query expansion, the training-free retrieval trick, is a required baseline for the retrieval-augmented guesser, and so is a DFPC-style neighbour layer (query and neighbour patch features through one transformer layer).
- NFR's wrong-neighbour filter (a per-neighbour confidence from agreement with the other neighbours) is borrowed, with credit.
- Fill harm and fill help are reported for every filled query, pixel or feature, as the measure of whether a fill misleads the search.
- If the first search returns the wrong hotel, the retrieval-augmented guess can reinforce it. Fill confidence and fill harm are how that is caught.
- `fi-ft-k8` (guesser and encoder trained together) fell below the occlusion-trained encoder on dev (39.4 vs 42.4). The new module starts from the occlusion-trained encoder's weights and must beat it.
