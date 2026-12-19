# SteerViT stage 0: setup check and Fig. 6 reproduction

_Run 2026-12-18 on abby-lambda (one RTX 2080 Ti), repeated on gpu3 (one A100 80GB) the same day. Code: [`experiments/steervit_stage0/`](../../experiments/steervit_stage0/). Raw outputs: `data/stage0/` (gitignored); the abby-lambda originals are at `/data/projects/occluded-retrieval/stage0/` on that machine._

Stage 0 checks the tools before stage 1 points them at hotels. It uses only public data (PASCAL VOC 2012), no Hotels-50K.

## Step 1: the released checkpoint on a 2080 Ti

| Check | Result |
| --- | --- |
| Backbone | `vit_base_patch14_dinov2.lvd142m`: plain DINOv2 ViT-B/14, **no register tokens** (1 prefix token) |
| Input | 336 × 336, a 24 × 24 grid of 14-px patches |
| Adapters | cross-attention in blocks 1, 3, 5, 7, 9, 11; all gates non-zero (tanh 0.01 to −0.49, largest in the last blocks) |
| Checkpoint keys | 42 adapter keys, **0 missing**. One unused key, `textPE.weight` (161 × 768): its values look like an untrained initialisation (std 1.00, row norm ≈ √768), and the released code never uses it. |
| fp16 vs fp32 | global feature cosine ≥ 0.99999; fp16 is about 3× faster |
| Speed (fp16, batch 64) | 285 img/s with no prompt, 235 img/s with a prompt; peak memory about 5 GB |
| Gallery re-encoding | about **1.7 min per prompt** for 24,554 photos on one GPU |

So the stage-1 compute estimate ("well under 10 GPU-hours") holds with a wide margin.

### Repeated on gpu3 (A100 80GB)

Same checkpoint, same results: 42 adapter keys with 0 missing, identical gate values, the same unused `textPE.weight`, and fp16 vs fp32 cosine ≥ 0.99999. Only the speed changes:

| Batch 64, fp16 | 2080 Ti | A100 |
| --- | --- | --- |
| No prompt | 285 img/s | 971 img/s |
| With a prompt | 235 img/s | 656 img/s |
| Gallery (24,554 photos) per prompt | 1.7 min | **0.6 min** |

A prompt moves the global feature a lot: mean cosine 0.32 between prompted and unprompted features of the same image. Encoding the gallery once for each of the 18 OpenHotels prompts takes about 11 minutes on one A100.

## Step 2: SteerViT Fig. 6 (MOSAIC PR-AUC)

The paper reports PR-AUC of final-block [CLS] attention against the prompted class's patch mask on 363 2 × 2 PASCAL VOC mosaics: **DINOv2 14.3, SteerViT 50.2**. It does not state the VOC split, how images are grouped, the prompt template, head pooling, sink removal, the patch rule or how PR-AUC is computed, so we fixed those choices (documented in `mosaic_fig6.py`) and report the variants.

Ours: VOC2012 segmentation val (1,449 images) shuffled with seed 0 and grouped in fours (363 mosaics), each image centre-padded to a square and resized to 168 px, prompt = class name, heads averaged, PR-AUC per (mosaic, class) averaged over pairs.

| Sinks removed | Patch rule | PR-AUC formula | DINOv2 | SteerViT | Gap |
| --- | --- | --- | --- | --- | --- |
| no | half | trapezoid | **15.6** | **49.0** | 33.4 |
| no | half | average precision | 17.2 | 51.8 | 34.6 |
| no | any | average precision | 18.7 | 54.8 | 36.1 |
| yes (SteerViT API default) | half | average precision | 19.6 | 55.8 | 36.2 |
| yes | any | average precision | 20.4 | 57.5 | 37.1 |
| _paper_ | | | _14.3_ | _50.2_ | _35.9_ |

Per-mosaic 95% bootstrap intervals are about ±0.7 (DINOv2) and ±1.3 (SteerViT). Chance level (the share of positive patches) is 4.0 (half rule) or 6.5 (any rule). All variants: `data/stage0/fig6/summary.json`.

**Verdict: reproduced.** Every variant gives SteerViT a 33 to 37 point lead over DINOv2, against 35.9 in the paper. The closest variant (no sink removal, half rule, trapezoid) is within 1.3 points of both published numbers. The remaining spread comes from protocol choices the paper leaves open, not from our attention extraction.

**What this means for stage 1:**
- Our [CLS]-attention measurement (last block, heads averaged, 24 × 24 patch grid) matches the paper's, and our masks line up with the patches. The example heatmaps show the mask outline sitting exactly on patch boundaries.
- SteerViT's own sink suppression raises every score by about 2 to 3 points. Report attention numbers both with and without it, as the stage-1 spec already requires for artifact tokens.
- Preprocessing must skip SteerViT's `get_transforms()` when masks matter: it resizes and centre-crops, which would shift pixels off their masks. `normalize_only()` in `common.py` does this correctly.
- An early hint for question 1 of the stage-1 spec: in the example mosaics, plain DINOv2 puts very little attention on the black padding bands. A black-mask region may not hold attention the way we feared. Stage 0 step 3 (occluded rooms) tests this directly.

Repeated on gpu3 (2026-12-18): all 16 variants give the same numbers as on abby-lambda. The example heatmaps are in `data/stage0/fig6/examples/` (gitignored; VOC is public, but keep them out of git like every other image).

## Step 4: visible-token encoding on plain DINOv2

_gpu3, one RTX A4000, a few minutes. Code: [`visible_tokens.py`](../../experiments/steervit_stage0/visible_tokens.py). Output: `data/stage0/visible_tokens/summary.json`._

Visible-token encoding drops the patches under the occlusion mask before the ViT runs. Before adding it to the stage-1 grid (decision Q1, 2026-12-18), we checked it on the 363 VOC mosaics with one whole tile (25% of the photo) hidden. The comparison fills are black, white (as the TraffickCam app shows hidden regions) and the ImageNet mean colour.

| Check | Black | White | Mean colour | Dropped (visible-token) |
| --- | --- | --- | --- | --- |
| [CLS] cosine to the clean mosaic | 0.832 | 0.838 | 0.838 | 0.835 |
| Visible patches' cosine to the same patches in the clean mosaic | 0.960 | 0.961 | 0.959 | 0.956 |
| Retrieval R@1, [CLS] | 94.8 | 95.6 | 95.6 | 94.8 |
| Retrieval R@1, visible patches averaged (mask-aware pooling) | 100 | 100 | 100 | 100 |

Retrieval: each query is a mosaic with one tile hidden; the gallery is all 363 mosaics with their four tiles moved to new positions, so a match needs the content, not identical pixels.

- **The method works mechanically.** Dropping no patches reproduces the normal forward pass exactly (maximum difference 0.0). Each image can drop a different number of patches, so batching needs equal counts or attention masking.
- **It gave no advantage here.** On plain DINOv2, a filled hole barely disturbs the visible patches (cosine 0.96 for every fill), and dropping the hole is no closer to the clean mosaic than filling it. The fill colour hardly matters.
- **Mask-aware pooling beat [CLS]** (100 vs about 95 R@1), but this test is too easy to rank pooling methods: it hits 100 for every fill.
- **Limits:** a square tile of an unrelated photo is not a person-shaped hole in a room, and this is plain DINOv2, not the CLIP-style encoders where the black-mask query hurts most in the baselines author's baselines.
- **For stage 1:** keep both mask methods as rows in the grid, since they are cheap. Expect little from visible-token encoding on DINOv2; the hotel dev split is the real test.
