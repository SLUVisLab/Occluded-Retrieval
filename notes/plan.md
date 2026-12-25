# Plan

_Last updated: 2026-12-25. This is the first plan, from 2026-12-18; stages 2 to 4 are planned in [`specs/`](specs/). Terms follow [`GLOSSARY.md`](../GLOSSARY.md)._

## Starting point

Black, Keshavarz & Souvenir, *Evaluation of Image Inpainting for Classification and Retrieval* (WACV 2020), showed that filling the hidden region helps retrieval more than leaving it black, and that reconstruction quality (PSNR/SSIM) is a poor guide to retrieval quality. We repeat that evaluation with current inpainters and encoders, then try to beat the best off-the-shelf pipeline.

## Steps

1. **Baselines** _(done)_: pre-trained inpainters × encoders × datasets. See [`results/`](results/).
2. **Bounds**: the black-mask query is the floor, the clean query is the ceiling, and the best inpainter per query is an oracle ceiling for "pick a better off-the-shelf inpainter".
3. **Steering, stage 1** _(done 2026-12-19; attention was not measured)_: SteerViT's released DINOv2 adapter. 3 queries (black-mask, FLUX-filled, clean) × 3 settings (no prompt, generic prompt, descriptive prompt). Measure retrieval and whether [CLS] attention moves off the occluded region. Spec: [`specs/steervit-stage1.md`](specs/steervit-stage1.md).
4. **Steering, stage 2** _(parked 2026-12-19; stage 2 uses the occlusion mask instead of text prompts, see [ADR 0002](../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md))_: train our own SteerViT adapter on the hotel-trained DINOv3, using mosaics built from the team's single-object labeled images. Start with a pilot of about 20 GPU-hours.
5. **Mask-aware pooling** _(done, stage 1)_: drop or down-weight occluded patches inside the encoder. This is the mask-based comparison for steering.
6. **Encoder-only baseline** _(done, stages 2 and 3: the occlusion-trained encoder)_: train the retrieval model on occluded queries with no inpainter, so the encoder learns to cope with the hidden region. Joint training has to beat this, or the inpainter adds cost for nothing.
7. **Inpainter fine-tuning on synthetic occlusion**: paste occlusion masks onto clean training photos to get pairs (occluded photo, true photo) for free.
8. **Joint fine-tuning**: train the inpainter on a retrieval loss (the filled query's embedding should match the clean query's embedding and not other hotels'), plus a pixel term so the fill still looks like a room. Then unfreeze the encoder.

**Success** for the inpainting work means beating the best pre-trained pipeline (currently FLUX.1 Fill + hotel-trained DINOv3) and the encoder-only baseline on held-out queries, with a significant difference.

## Evaluation protocol

- The Hotels-50K protocol: test hotels also appear in the training split, and the gallery is drawn from training photos. Training on any training-split photo is allowed. Training, tuning or model selection on test queries, their occlusion masks, or anything derived from them is not.
- Splits: training, development queries (for tuning) and **held-out test queries**. The sets and their sizes are in [`specs/stage3.md`](specs/stage3.md), under "Evaluation sets".
- Scoring uses the baselines author's evaluation code, so new numbers are comparable with the baselines.
- Test results are computed once per finished method, at most 3 times per study, and every run is reported, not just the best seed.
- Report R@1 and R@10 (and R@100 where R@1 is low), with a paired bootstrap over queries against FLUX + the same encoder. With 2,000 queries the 95% interval on an R@1 near 30% is about ±2 points.
- _Proposed, not yet set up:_ test queries and scoring code kept outside the training environment, with the eval code checked against a stored hash.

## Future directions

- **Prompt index for TraffickCam.** Precompute steered gallery vectors for a fixed list of prompts (the objects investigators look for), one index per prompt, so a query only needs its own encoding. An unusual prompt not on the list runs a fresh pass. For "this, and also that", search with prompt A, keep a shortlist, re-encode only the shortlist with prompt B, and re-rank. This matters because the production gallery is terabytes and cannot be re-encoded for every new prompt.
- **Deployment licensing.** SteerViT's DINOv2-base adapter is research-only. A TraffickCam deployment would need SteerViT's commercial adapters or our own.

## Open questions

- **Does a prompt pull attention off a large black region, or toward invented content in a fill?** A diffusion fill may paint a headboard into the hidden region, and steering would then pull attention toward invented content.
- **Will the stage-2 training data cover small and unusual objects?** _(Parked 2026-12-19, with the text-prompt adapter.)_ The labeled images name one object each and may favor large, obvious ones. A 2×2 mosaic also shrinks each photo, and objects under one 14-pixel patch disappear. Measure the object list and sizes before training, mix mosaic layouts, and report results by object size.
- **Joint training through a diffusion model is expensive.** FLUX.1 Fill has about 12B parameters, and backpropagating through many denoising steps is costly. Options: LoRA, backpropagating through only the last few steps, a distilled few-step model, or a feed-forward inpainter (LaMa or MAT) as the jointly trained model.
- **Does the encoder have to change?** If the gallery side is fine-tuned too, the whole gallery must be re-embedded. Stages 2 and 3 avoid this by training only the query side.
- **Will a retrieval-trained inpainter still look like a room?** Trained only on retrieval, it may paint patterns the encoder likes. The pixel term guards against that, and the trade-off should be measured.
