# Stage 2: feature-space inpainting on the hotel-trained encoder

_Status: agreed, 2026-12-19 (design rounds 1 to 3). Owner: jmacd867. Decisions from the stage-2 design rounds (Q1 to Q19, see `notes/log.md`); background in [ADR 0002](../../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md) and [ADR 0003](../../docs/adr/0003-feature-space-inpainting.md). Terms follow [`GLOSSARY.md`](../../GLOSSARY.md)._

## Question

Can a small module trained on the query side of the hotel-trained DINOv3 recover what an occlusion mask hides **without inpainting the photo**, well enough to match or beat FLUX + the same frozen encoder?

Starting point (dev, `high`, R@10, s1-03): black-mask query 34.2, mask-aware pooling 38.3, FLUX 40.9, clean query 44.5.

## Method: feature-space inpainting

```text
occluded photo + occlusion mask
  patches touching the hole are hidden (any pixel in the dilated hole)
  frozen hotel DINOv3, blocks 1..k, on the visible patches only
  predictor: visible features + a learned mask token at each hidden position (encoder's RoPE positions)
             -> predicted block-k features of the hidden patches
  frozen blocks k+1..12 on visible + predicted patches
  average of patch features -> frozen linear head -> query vector
gallery: unchanged frozen hotel-encoder vectors
```

- **Hidden patch:** any pixel in the dilated hole, for training and evaluation alike (Q20). "More than half" is one ablation row.
- **k** is compared over {4, 8, 12} on the held-out hotels. k = 12 is "predict the final features and pool" (the simplest version, an ablation for free).
- **Predictor:** about 4 transformer blocks, narrower than the encoder (MAE-decoder style), about 10 to 20M trainable parameters. Encoder and head frozen. LoRA on the later frozen blocks is a second variant, tried only if the predictor plateaus.
- The encoder never sees hole pixels, so the hole's fill cannot leak in.

## Training

| | |
| --- | --- |
| Photos | The baselines author's training index (non-test hotels) minus the 3,000 held-out hotels |
| Preprocessing | Their training augmentations, then the silhouette pasted on; at evaluation their 224 px resize + center crop (as s1-03) |
| Masks | Training silhouettes (`people_crops` from the Hotels-50K release, disjoint from the test masks). One per photo, height 20 to 85% of the image, random position with at least half inside the frame, random flip; about 10% of photos get two, about 10% none. No test masks or test-mask statistics |
| Hole fill | One third each: black, one random colour (white included), random pixel noise |
| Loss | (1) hidden patches' block-k features vs the frozen encoder's block-k features on the clean photo; (2) final vector distilled to the clean vector; (3) the baselines author's retrieval loss against frozen gallery-side vectors. Weights chosen on the held-out hotels |
| Selection | Held-out hotels with pasted silhouettes only. Never on dev |
| Check | The training silhouettes' area spread should roughly span the dev split's `low` to `high` medians (1.0%, 14.0%, 26.4%); nothing is tuned to them |

## Implementation choices (2026-12-19, made while building; jmacd867 approved the first)

- **Silhouette size by area, not height.** The agreed "height 20 to 85%" rule gave a median of 5.6% of the photo and almost never `high`-level sizes (dev `high` median 26.4%), because the silhouettes are thin. Each silhouette now covers a log-uniform 0.5% to 50% of the photo (height capped at 95%, widened beyond that): about a third of holes are `low`-sized, a quarter `medium`, a sixth `high`. Approved with the check-in grid.
- **Held-out queries** get one fixed silhouette covering 15% to 45% (about `high`), black. With 5% to 40% the frozen encoder lost only 3.6 R@10 points (too little to separate checkpoints); now clean 39.6 / 54.6, occluded 34.4 / 49.4 (R@1 / R@10). The clean numbers equal the baselines author's training log exactly.
- **Random batches**, without the baselines author's look-alike batches.
- **The occlusion-trained encoder** uses the same asymmetric losses as the other methods (distillation + retrieval against the frozen clean vectors), with the whole encoder trainable (backbone lr 1e-5, head 1e-4, as theirs), so it differs from the predictor only in getting no mask and no predictor. It is not their script run as is, which would change the gallery side too.
- **The mask-token adapter** trains on distillation + retrieval (no patch-feature term), LoRA rank 128: 7.1M trainable vs the predictor's 7.7M.
- Code: [`experiments/stage2/`](../../experiments/stage2/); `check_model.py` verifies that blocking hidden patches as attention keys equals removing them, and that every method with nothing hidden reproduces the frozen encoder.

## Evaluation

Dev split (1,000 queries, `low`, `medium`, `high`), black-mask and white-mask queries, same metric and paired bootstrap as stage 1. Test (the baselines author's 2,000 queries) only at the end, within the 3-score limit.

Every table includes:

| Row | Why |
| --- | --- |
| Black-mask query, frozen encoder | floor |
| FLUX-filled query, frozen encoder | the bar to match or beat (main claim) |
| Clean query, frozen encoder | ceiling |
| Occlusion-trained encoder (their training script resumed from their checkpoint, silhouettes pasted, no mask input) | does giving the model the mask matter at all? |
| Mask-token adapter (learned token replaces hidden patches at the input, LoRA sized to match the predictor) | is predicting features better than a plain mask token? |
| Feature-space inpainting, k = 4, 8, 12 | the method and its ablation |
| Feature-space inpainting on FLUX-filled queries | secondary row |

Both baselines use the same photos, silhouettes, steps and roughly the same trainable parameters as the predictor.

## Compute

No GPU-hour cap. Any single job finishes within 48 h; at most both A100s plus two A4000s at once; always at least 2 GPUs free; idle GPUs only, never preempt anyone. GPU-hours reported in each update.

## Side experiment: text prompts on dev (parked)

Prompts for SteerViT's DINOv2 adapter, from OpenHotels' 18 object types. **Approved as is by jmacd867, 2026-12-19 (Q22)**; runs on dev on a night jmacd867 picks. "Everything except the person" is left out on purpose: text encoders handle negation badly.

| Id | Kind | Prompt |
| --- | --- | --- |
| G1 | generic | a hotel room |
| G2 | generic | the furniture and decor of a hotel room |
| G3 | generic | the walls, floor and furniture of the room |
| D1 | descriptive | the bed and headboard |
| D2 | descriptive | the lamps and artwork on the wall |
| D3 | descriptive | the window and curtains |
| D4 | descriptive | the nightstand and lamp |
| D5 | descriptive | the carpet and flooring pattern |
| D6 | descriptive | the desk, chair and TV |
| D7 | descriptive | the bathroom sink, mirror and shower |

## Order of work (Q21)

1. Download the training silhouettes; measure how long the baselines author's encoder training took, to size runs.
2. Silhouette-pasting pipeline. **Check-in: a grid of pasted training photos shown to jmacd867 before anything trains.**
3. The two baselines: occlusion-trained encoder, mask-token adapter.
4. Predictor at k = 12, 8, 4, selected on the held-out hotels. **Check-in: held-out results before dev.**
5. Dev comparison against FLUX; write-up.

Everything else runs without waiting, overnight included.
