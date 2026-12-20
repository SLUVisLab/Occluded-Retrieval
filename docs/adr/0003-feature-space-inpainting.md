# Stage 2's contribution is feature-space inpainting

Stage 1 found that FLUX helps the hotel-trained encoder because the encoder can use the content FLUX paints in: on the hotel DINOv3, pooling only the visible patches of a FLUX-filled query (40.6 R@10) beats pooling the same patches of the black-mask query (38.3), so the filled region improves the visible patches through attention. Simply ignoring the hole (mask-aware pooling, visible-token encoding) throws that away. So instead of filling pixels, we fill **features**: a light trained module predicts, from the visible patches, what the frozen encoder's features of the hidden patches would have been on the clean photo, and the summary vector is built from visible plus predicted features. This is the WashU collaborator's "fix it in the model, not the input" made concrete. It is far cheaper than a diffusion inpainter, invents no pixels an investigator could mistake for evidence, and needs no labels: the frozen encoder's features of the clean photo are the target.

**Status:** accepted as the main stage-2 contribution, 2026-12-19 (jmacd867). Design: predicted features enter partway through the frozen encoder, at block k ∈ {4, 8, 12}, after the first k blocks run on the visible patches only, so the later blocks let visible patches attend to predicted content (round 2, 2026-12-19). Details in [`notes/specs/stage2.md`](../../notes/specs/stage2.md). **Update 2026-12-20:** on dev, the guesser on the frozen encoder fell below FLUX and the occlusion-trained encoder; stage 3 moves it onto that encoder, with retrieval augmentation and fill confidence, see [ADR 0004](0004-stage-3-shape-robustness-and-retrieval-augmented-fill.md).

## Considered options

- **Feature-space inpainting:** chosen.
- **Mask-aware attention** (a learned bias on how much visible patches attend to hidden ones): kept as an ablation inside feature-space inpainting, not a contribution on its own.
- **Probabilistic query embedding** (a vector plus an uncertainty): not the main contribution, but the design should allow it, since several predictions of the hidden features give a disagreement signal for free, and stage 1.5 showed disagreement between FLUX fills predicts misses (AUROC 0.60 vs 0.52 for mask area).
- **A plain mask token:** a baseline, not a contribution.

## Consequences

- The plain mask-token adapter and the encoder fine-tuned on masked photos without the mask are required baselines (ADR 0002), so a gain can be attributed to predicting features rather than to training with occlusion.
- The frozen encoder and gallery stay as they are; only the predictor (and possibly light adapters on the query side) is trained.
