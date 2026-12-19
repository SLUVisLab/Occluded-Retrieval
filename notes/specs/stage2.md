# Stage 2: feature-space inpainting on the hotel-trained encoder

_Status: draft, 2026-12-19. Owner: jmacd867. Decisions from the stage-2 design rounds (Q1 to Q19, see `notes/log.md`); background in [ADR 0002](../../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md) and [ADR 0003](../../docs/adr/0003-feature-space-inpainting.md). Terms follow [`GLOSSARY.md`](../../GLOSSARY.md)._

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

Draft prompts for SteerViT's DINOv2 adapter, from OpenHotels' 18 object types. Nothing runs until jmacd867 approves the list.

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

## Open (round 3)

- Patch-hidden rule for training and evaluation.
- Order of work and the check-ins with jmacd867.
- Approval of the prompt list.
