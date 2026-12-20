# Stage 1: mask methods and text prompts against FLUX, on the dev split

Stage 1 compares ways of using the occlusion mask or a text prompt inside a frozen encoder with filling the hidden region using FLUX, on a 1,000-query dev split. All runs are retrieval scores; nothing here touches the test queries. Results: [`notes/results/steervit-stage1.md`](../../notes/results/steervit-stage1.md). Spec: [`notes/specs/steervit-stage1.md`](../../notes/specs/steervit-stage1.md). Run log: [`runs/steerable-vit/RUNS.md`](../../runs/steerable-vit/RUNS.md), rows s1-01 to s1-06.

## Run ids at a glance

Each run has an id: `s1` means stage 1, then the run number. A letter (`s1-03b`) marks a variant of the same run. Every run uses the same 1,000 dev queries.

| Id | What it asks, in plain words | Encoder | Answer (R@10 at `high`) |
| --- | --- | --- | --- |
| s1-01 | Do the mask methods (average only the visible patches; or remove the hidden patches before the encoder) recover what the black hole loses? | plain DINOv2 | Partly: black 5.4 → 7.3 / 7.7, clean 7.8 |
| s1-02 | s1-01 plus FLUX-filled queries: does using the mask match repainting? | plain DINOv2 | Matches or beats FLUX (7.3 / 7.7 vs 6.2), not significant |
| s1-03 | The same comparison on the baselines author's hotel-trained encoder | hotel DINOv3 (and plain DINOv3) | **Reversed: FLUX wins** (40.9 vs 38.3 / 36.5) |
| s1-03b | s1-03 with a stricter rule for which patches count as hidden (over 50% hole) | hotel DINOv3 | Same conclusion |
| s1-04 | Four more FLUX fills per query: does the seed matter, does averaging fills help, does disagreement between fills warn of a miss? | hotel DINOv3, plain DINOv2 | Seed barely matters; averaging +0.7; disagreement predicts misses |
| s1-05 | Combine FLUX with visible-token encoding for each query | all three | No significant gain over FLUX |
| s1-06 | SteerViT text prompts (same prompt on queries and gallery): do they lift the occluded query toward FLUX? | SteerViT (DINOv2) | Best prompt lifts every query about 5 points, but doesn't fix the hole |

## 1. Question

**What it tests.** Can a frozen encoder be kept from relying on the hidden region of a query, either by using the occlusion mask directly (mask-aware pooling, visible-token encoding) or by a text prompt (SteerViT steering), and does that match or beat repainting the pixels with FLUX? Four sub-questions:

1. Do the training-free mask methods recover the accuracy lost to the black-mask query, and how do they compare with FLUX (s1-01 to s1-03)?
2. Does it depend on the encoder, in particular on hotel training (s1-03)?
3. How stable is FLUX itself: does the random seed matter, and can several fills help or warn (s1-04, s1-05)?
4. Does a fixed text prompt lift the occluded query toward FLUX, more than it lifts clean queries (s1-06)?

**Why it was asked.** The baselines author's tables showed FLUX is the best inpainter, and the WashU collaborator's suggestion was to fix the information loss inside the model rather than by editing the photo (`notes/log.md`, 2026-12-18). Stage 0 had shown the tools work. Stage 1 is the first place the two approaches meet on hotel photos, and its result decided what stage 2 had to beat: FLUX with the same hotel encoder.

## 2. Setup

- **Dev split:** 1,000 Hotels-50K test photos from TraffickCam, from 1,877 hotels that have gallery photos and are **not** the hotel of any of the baselines author's 2,000 test queries; one photo per hotel, seed 20261218, official occlusion masks (`build_dev_split.py`; id-only list in `manifests/dev_1k_ids.csv`). Hidden area (10th / median / 90th percentile) matches the test queries: `low` 0.2 / 1.0 / 2.5%, `medium` 8.9 / 14.0 / 21.2%, `high` 17.7 / 26.4 / 37.8% (`data/dev/dev_1k_summary.json`; test median 1.0 / 14.2 / 27.0%). Candidate pool: 5,864 photos.
- **Gallery:** the baselines author's 24,554 photos (3,466 hotels), clean.
- **Query types** (each at `low`, `medium`, `high`): `true_paste` (the real pixels put back into the occluded file; the clean reference), black-mask (the dataset's occluded file), white-mask (hidden region set to white, as the app shows it), FLUX-filled (FLUX.1 Fill dev, the baselines author's settings: prompt "an empty hotel room", 28 steps, guidance 30, bf16, seed 0, composited so only pixels inside the occlusion mask change). For s1-04, four more FLUX fills (seeds 1 to 4) of the `high` queries. The occlusion mask used is the official one dilated by 5 px. A patch counts as hidden if any of its pixels is in the dilated occlusion mask.
- **Encoders:**
  - Plain DINOv2 ViT-B/14, no hotel training, 336 × 336 (photo squashed, no crop). Retrieval vector: [CLS], or the mean of patch tokens for the pooled settings. Absolute scores are low (R@10 below 8%). Used in s1-01, s1-02, s1-04 (partly), s1-05 (partly) and, with SteerViT's adapter, s1-06.
  - **The baselines author's hotel-trained DINOv3 ViT-B/16** (the one that matters), 224 px (resize short side, centre-crop). Its own retrieval vector is the mean of the final patch tokens through a 768 → 512 linear head, not [CLS]. s1-03 onward.
  - Plain DINOv3 ViT-B/16, same preprocessing, no hotel training (control, s1-03, s1-04, s1-05).
- **Settings:** *mask-aware pooling* (mean of the final patch tokens the occlusion mask does not touch); *visible-token encoding* (hidden tokens, and for DINOv3 their rotary-position rows, are removed before the blocks); [CLS] and all-patch pooling for reference; for FLUX-filled queries "visible" means the real pixels only.
- **Metric:** rank of the first same-hotel gallery photo within the top 100, reported as R@1, R@10, R@100. Differences are from a paired bootstrap over the same 1,000 queries, 10,000 resamples, 95%, seed 0. At R@10 the intervals are about ±1.5 points.

## 3. How it was isolated

- **Clean and floor references.** `true_paste` is the clean query (never the original clean files, see [`experiments/baseline_checks/`](../baseline_checks/README.md)); the black-mask query is the floor. Gaps are reported as the share of the black-to-clean gap each method closes.
- **Fill colour.** White-mask against black-mask in every run, so a result cannot depend on one fill colour.
- **Hotel training versus backbone and preprocessing.** s1-03 also runs plain DINOv3 with the same backbone and preprocessing and no hotel training. The ordering of the mask-based methods against FLUX flips only on the hotel-trained encoder, so hotel training is what changes it, not the DINOv3 backbone or the 224-px pipeline.
- **Does FLUX's invented content matter?** Mask-aware pooling on the FLUX-filled query (real pixels only) against FLUX's own vector separates "the fill helps the visible patches through attention" from "the encoder reads the invented pixels" (s1-02, s1-03).
- **Which patches count as hidden.** s1-03b repeats the hotel-encoder comparison hiding a patch only if more than half of it is inside the occlusion mask (40% of patches hidden at `high`, against 52% for the any-pixel rule), to show the result is not an artefact of the rule.
- **Implementation checks for visible-token encoding.** Keeping every token, or shuffling tokens together with their rotary rows, matches the full forward pass to fp16 noise (3e-4); shuffling tokens without their rows changes vectors by 0.1 to 0.2 (`RUNS.md`, s1-03). On plain DINOv2, visible-token encoding gives the same result for every query type, as it must: `true_paste` and black are identical at every level, and white and FLUX differ by at most 0.2 because the bicubic resize leaks edge pixels into neighbouring patches.
- **Scoring sanity check.** Dev clean R@1 is 32.0 and black-mask 20.7 on the hotel encoder, against the baselines author's 2,000 test queries: 32.3 and 20.2 (`RUNS.md`, s1-03). These are different queries, so this shows the scale is right, not an exact reproduction. The spec's stronger check (reproduce one of his numbers on his 2,000 queries from our scoring code) is unticked in `notes/specs/steervit-stage1.md` (the spec may simply not have been updated).
- **No-prompt control in s1-06.** Every prompt row is compared with "none" (SteerViT with no text, which is plain DINOv2) on the same query type and setting; "none" reproduces s1-01 and s1-02 (black [CLS] R@10 5.3, FLUX 6.3 against 6.2 in s1-02, a tie flipping under fp16).
- **The prompt acts on clean and FLUX queries too.** If a prompt lifts the clean query as much as the black-mask query, the gain is not specific to occlusion. s1-06 runs each prompt on `true_paste`, black and FLUX queries, and applies the same prompt to every gallery photo.
- **Dev only.** The test queries are not scored in stage 1. The dev hotels are disjoint from all 2,000 test hotels, so choosing settings on dev leaks nothing into the test set.
- **Seed and fill uncertainty.** s1-04 reruns FLUX with 4 more seeds to see how much one fill's score depends on the seed.

## 4. Runs and results

Commands are reconstructed from each script's arguments and docstring: `RUNS.md` does not record the exact command line. All are run from the repo root. R@10 in %, with a 95% paired-bootstrap interval where the source gives one.

| Run | Script and command | Headline result (source) | GPU time |
| --- | --- | --- | --- |
| s1-01 | `mask_methods_dev.py --run s1-01` (plain DINOv2; `true_paste`, black, white × [CLS], all-patch pooling, mask-aware pooling, visible-token encoding) | `high`: black [CLS] 5.4, clean 7.8; mask-aware pooling 7.3 (+1.9 [+0.3, +3.5] over black), visible-token pooled 7.7 (+2.3 [+0.7, +3.9]), visible-token [CLS] 5.3 (no gain). `low`/`medium`: no differences (`RUNS.md`) | ~0.1 h, A100 |
| s1-02 | `mask_methods_dev.py --run s1-02 --qtypes true_paste,black,white,flux_fill` (all levels; `data/stage1/s1-02*/`) | `high`: black [CLS] 5.3, FLUX [CLS] 6.2, mask-aware pooling 7.3 (+1.1 vs FLUX [−0.4, +2.7]), visible-token pooled 7.7 (+1.5 [−0.2, +3.1]), clean 7.7. Mask methods match or beat FLUX, not significantly. `low`/`medium`: all settings within 0.8 | ~0.3 h scoring on an A4000, plus FLUX fills for 3,000 queries ≈ 5.5 h on an A100 |
| s1-03 | `hotel_encoder_dev.py --run s1-03` (hotel DINOv3 and plain DINOv3; all levels and query types) | `high`, hotel DINOv3: black 34.2, **FLUX 40.9**, mask-aware pooling 38.3 (−2.6 [−4.5, −0.7] vs FLUX), visible-token 36.5 (−4.4 [−6.4, −2.4]), clean 44.5. Plain DINOv3: no significant differences (FLUX 10.1, mask methods 9.7). `medium`: nothing beats black significantly; visible-token −2.0 [−3.7, −0.4] below black. `low`: all equal | ~0.15 h, A4000 |
| s1-03b | `hotel_encoder_dev.py --run s1-03b --encoders dinov3_h50k --levels medium,high --qtypes black,flux_fill --hide-frac 0.5` | 40% of patches hidden at `high`. Mask-aware pooling 38.6 (−2.3 [−4.2, −0.5] vs FLUX), visible-token 38.3 (−2.6 [−4.5, −0.8]). Conclusion unchanged | < 0.1 h, A4000 |
| s1-04 | `run_flux_fill.py fill --levels high --seeds 1,2,3,4`, then `finalize` with the same flags; `hotel_encoder_dev.py --run s1-04 --levels high --qtypes black,flux_fill,flux_fill_s1,flux_fill_s2,flux_fill_s3,flux_fill_s4`; the same query types for plain DINOv2 with `mask_methods_dev.py --run s1-04-dinov2 --levels high --save-embeddings`; then `fill_analysis_dev.py seeds --out s1-04` | Hotel DINOv3: one fill 40.8 to 41.3 across seeds; mean of 5 fills 41.7 (+0.7 [−0.3, +1.7] vs seed 0), with mask-aware pooling 41.8 (+1.2 [+0.3, +2.2]); found by at least one fill 45.9, by all 36.4. Low agreement between fills predicts a miss (AUROC 0.60) better than mask area (0.52); lowest agreement quartile R@10 28.0 against about 49 in the top half. Plain DINOv2: no gain from averaging | ~7.7 h on 2 A100 (fills) + ~0.1 h on an A4000 |
| s1-05 | `fill_analysis_dev.py fuse --dinov2-run s1-05-dinov2 --dinov3-run s1-03 --out s1-05` (after `mask_methods_dev.py --run s1-05-dinov2 --qtypes black,flux_fill --save-embeddings`) | Hotel DINOv3 `high`: FLUX 41.0, mean of cosines 41.7 (+0.7 [−0.6, +2.0]), reciprocal-rank fusion 41.0 (+0.0 [−1.5, +1.5]). No significant gain on the hotel encoder or plain DINOv2; plain DINOv3 `high` mean +1.2 [+0.1, +2.3], marginal among 18 comparisons | < 0.05 h (A4000 for the DINOv2 embeddings; the fusion itself is CPU) |
| s1-06 | `steer_prompts_dev.py` (SteerViT DINOv2 adapter; 10 fixed prompts G1-G3, D1-D7 plus none; `true_paste`, black, FLUX × [CLS], all-patch pooling, mask-aware pooling; all levels) | See the table below | ~0.6 h, A4000 |
| (examples) | `show_examples.py --level high` | Panels for a few dev queries; made from dataset photos, so only written under `data/stage1/examples/` | CPU |

The hotel-encoder result at `high` in detail (`notes/results/steervit-stage1.md`, s1-03; R@10 against black-mask and against FLUX):

| Query | Setting | R@1 | R@10 | R@100 | R@10 vs black-mask | R@10 vs FLUX |
| --- | --- | --- | --- | --- | --- | --- |
| Black-mask | own vector | 20.7 | 34.2 | 49.1 | — | −6.7 [−8.9, −4.6] |
| White-mask | own vector | 19.6 | 34.0 | 48.6 | −0.2 [−1.8, +1.4] | −6.9 [−9.2, −4.7] |
| Black-mask | visible-token encoding | 23.4 | 36.5 | 51.5 | +2.3 [+0.4, +4.2] | −4.4 [−6.4, −2.4] |
| Black-mask | mask-aware pooling | 24.6 | 38.3 | 54.8 | +4.1 [+2.3, +5.9] | −2.6 [−4.5, −0.7] |
| FLUX-filled | mask-aware pooling | 27.4 | 40.6 | 56.7 | +6.4 [+4.3, +8.5] | −0.3 [−1.4, +0.8] |
| FLUX-filled | own vector | 27.7 | 40.9 | 57.5 | +6.7 [+4.6, +8.9] | — |
| Clean (`true_paste`) | own vector | 32.0 | 44.5 | 59.3 | +10.3 [+8.0, +12.7] | +3.6 [+2.0, +5.2] |

s1-06 at `high`, [CLS], R@10 (`data/stage1/s1-06/results.csv`; the interval is the change from "none" on the same query type):

| Prompt | Clean | Black-mask | FLUX-filled |
| --- | --- | --- | --- |
| none | 7.7 | 5.3 | 6.3 |
| G1 "a hotel room" | 7.5 | 6.0 | 6.9 |
| G2 "the furniture and decor of a hotel room" | 9.1 | 7.0 (+1.7 [+0.1, +3.3]) | 8.4 (+2.1 [+0.5, +3.7]) |
| G3 "the walls, floor and furniture of the room" | 9.1 | 7.3 (+2.0 [+0.4, +3.6]) | 8.7 (+2.4 [+0.7, +4.2]) |
| D1 "the bed and headboard" | 9.7 | 6.8 | 9.0 (+2.7 [+1.2, +4.3]) |
| D2 "the lamps and artwork on the wall" | 10.8 | 7.4 (+2.1 [+0.4, +3.9]) | 8.8 (+2.5 [+0.8, +4.2]) |
| D3 "the window and curtains" | 8.5 | 5.9 | 7.7 |
| D4 "the nightstand and lamp" | 10.5 | 6.2 | 8.6 (+2.3 [+0.6, +4.0]) |
| D5 "the carpet and flooring pattern" | 12.5 (+4.8 [+2.7, +7.0]) | 9.9 (+4.6 [+2.7, +6.6]) | 12.3 (+6.0 [+4.0, +8.1]) |
| D6 "the desk, chair and TV" | 6.8 | 5.0 | 6.6 |
| D7 "the bathroom sink, mirror and shower" | 7.0 | 5.3 | 6.5 |

D5 black-mask against unprompted FLUX: +3.6 [+1.6, +5.7]. D5 black-mask against D5 FLUX: −2.4 [−3.9, −1.0] (`RUNS.md`).

## 5. What the evidence shows, and what it doesn't

**Shows**
- **On the hotel-trained encoder, FLUX beats the training-free mask methods at `high`** (s1-03). FLUX closes 65% of the black-to-clean R@10 gap (34.2 → 40.9, clean 44.5); mask-aware pooling closes 40% and visible-token encoding 22%, both significantly below FLUX. The result holds under the stricter hiding rule (s1-03b).
- **It is hotel training that flips the ordering** (s1-03): plain DINOv3 with the same preprocessing behaves like plain DINOv2, with no significant differences between FLUX and the mask-based methods. A plausible reading, not tested: an encoder trained on hotel rooms can use FLUX's plausible room content, a generic encoder gets little from either.
- **On plain DINOv2 the mask-based methods match or beat FLUX, but not significantly** (s1-01, s1-02): FLUX does not beat any mask method. Superseded for the hotel encoder by s1-03.
- **Without any inpainter, the occlusion mask still helps on the hotel encoder:** mask-aware pooling is +4.1 R@10 over the black-mask query at `high` (s1-03).
- **Pooling only the real pixels of a FLUX-filled query equals FLUX's own vector on the hotel encoder** (40.6 vs 40.9), and is not better than pooling the black-mask query on plain DINOv2 (6.2 vs 7.3, s1-02).
- **FLUX's seed hardly matters on average but flips about 1 query in 10** (s1-04: 0.5 point across seeds; 45.9% found by at least one fill, 36.4% by all five). Averaging 5 fills adds about a point at 5× the cost; disagreement between fills flags likely misses better than mask area does.
- **Combining FLUX with visible-token encoding adds nothing significant on the hotel encoder** (s1-05).
- **A fixed prompt lifts every query, not specifically the occluded ones** (s1-06). D5 lifts clean +4.8, black-mask +4.6 and FLUX +6.0 R@10. A prompt-lifted black-mask query (D5, 9.9) beats the unprompted FLUX query (6.3), but the prompted FLUX query (12.3) beats the prompted black-mask query (−2.4). G1, D3, D6 and D7 give no significant lift on any query type; G2, G3, D1, D2 and D4 give smaller lifts on some.
- **`low` and `medium` carry no signal on plain DINOv2** (all settings within 0.8), and at `medium` nothing beats the black-mask query on the hotel encoder; only `high` separates the methods.

**Limits**
- **D5 was picked after looking at 10 prompts on dev, so its numbers are optimistic.** The s1-06 row in `RUNS.md` was written after the run, not before. D5's lift is also 4.8 on the clean query, so what it shows is that the prompt improves the plain-DINOv2 vector for this gallery, not that it recovers occluded content. s1-06 uses plain DINOv2 (no hotel training), so it says nothing about a prompt on the hotel encoder; stage 2 parked text prompts for that reason (ADR 0001, update of 2026-12-19).
- **1,000 queries give intervals of about ±1.5 points at R@10.** The plain-DINOv2 FLUX comparison at `high` is not decisive in either direction.
- **Plain DINOv2 scores are very low** (R@10 below 8% everywhere), so its differences are small in absolute terms.
- **Photos are squashed to 336 × 336 for DINOv2** (squash against pad is still open); the DINOv3 runs crop to the centre 224 px, so the two families do not see the same pixels.
- **fp16 ties.** Scoring is fp16 on GPU; the same query can differ by 0.1 point between runs (black [CLS] 5.4 on an A100 in s1-01, 5.3 on an A4000 in s1-02; FLUX [CLS] 6.2 in s1-02, 6.3 in s1-06). s1-04 and s1-05 are scored from saved embeddings in fp32 on CPU and can differ by up to 0.2 from the GPU tables.
- **Attention measures were not run.** The spec planned the share of [CLS] attention on hidden patches and heatmaps; I found no attention results in `RUNS.md`, the notes or `data/stage1/`. The stage-1 gate to stage 2 was dropped on 2026-12-19 (ADR 0001), so those measures were not pursued.
- **Not tried:** FLUX plus mask-aware pooling in the combination test (it would have been chosen after looking), other inpainters, the production inpainter, and prompts on the hotel encoder.
- Dev results are not test results: nothing in stage 1 has been scored on the 2,000 test queries.

## 6. Reproduce

**Environment:** the uv venv from [`experiments/steervit_stage0/README.md`](../steervit_stage0/README.md), plus `diffusers`, `accelerate`, `sentencepiece`, `protobuf` (FLUX), `pandas`, `opencv-python-headless`, `matplotlib`. Versions in the working environment: torch 2.14.1+cu126, timm 1.0.32, transformers 4.57.6, diffusers 0.39.0. Weights go to `data/models/` (`HF_HUB_CACHE`): SteerViT, RoBERTa-Large, DINOv2 (stage 0), FLUX.1-Fill-dev (gated: accept the licence on Hugging Face first). Plain DINOv3 loads with `timm` `pretrained=True`; I did not check where its weights are cached or whether they need a licence.

**`data/paths.env` variables** (names in `experiments/local_paths.py`):

| Script | Variables |
| --- | --- |
| `build_dev_split.py` | `INPAINT_RETRIEVAL_DIR`, `H50K_TEST_DIR` |
| `make_dev_queries.py`, `run_flux_fill.py` | none (they read `data/dev/dev_1k.csv`, which records the photo paths) |
| `mask_methods_dev.py`, `steer_prompts_dev.py`, `fill_analysis_dev.py`, `show_examples.py` | `INPAINT_RETRIEVAL_DIR` (gallery list and photos) |
| `hotel_encoder_dev.py` | `INPAINT_RETRIEVAL_DIR`, `IPR_OUTPUTS_DIR` (the hotel-trained checkpoint) |

`H50K_DATA_DIR` is not needed in stage 1.

**Commands, in order** (repo root; the scripts pick an idle GPU, or set `CUDA_VISIBLE_DEVICES`):

```bash
# 1. dev split and query types (CPU)
python experiments/stage1/build_dev_split.py            # data/dev/dev_1k.csv, manifests/dev_1k_ids.csv; expect 1,000 queries, median area 1.0 / 14.0 / 26.4 %
python experiments/stage1/make_dev_queries.py           # true_paste, black, white queries and FLUX inputs under data/dev/

# 2. FLUX fills, seed 0 (A100; about 5.5 h for 3,000 queries; resumable)
python experiments/stage1/run_flux_fill.py fill
python experiments/stage1/run_flux_fill.py finalize

# 3. s1-01, s1-02: plain DINOv2 (a few minutes on one GPU; the first run caches the gallery vectors in data/stage1/s1-01/)
python experiments/stage1/mask_methods_dev.py --run s1-01
python experiments/stage1/mask_methods_dev.py --run s1-02 --qtypes true_paste,black,white,flux_fill

# 4. s1-03, s1-03b: hotel DINOv3 and plain DINOv3 (about 0.15 h on an A4000)
python experiments/stage1/hotel_encoder_dev.py --run s1-03
python experiments/stage1/hotel_encoder_dev.py --run s1-03b --encoders dinov3_h50k --levels medium,high --qtypes black,flux_fill --hide-frac 0.5

# 5. s1-04: four more fills, then the analysis (about 7.7 h on 2 A100)
python experiments/stage1/run_flux_fill.py fill --levels high --seeds 1,2,3,4
python experiments/stage1/run_flux_fill.py finalize --levels high --seeds 1,2,3,4
python experiments/stage1/hotel_encoder_dev.py --run s1-04 --levels high --qtypes black,flux_fill,flux_fill_s1,flux_fill_s2,flux_fill_s3,flux_fill_s4
python experiments/stage1/mask_methods_dev.py --run s1-04-dinov2 --levels high --qtypes black,flux_fill,flux_fill_s1,flux_fill_s2,flux_fill_s3,flux_fill_s4 --save-embeddings
python experiments/stage1/fill_analysis_dev.py seeds --out s1-04          # CPU; writes data/stage1/s1-04/seeds.json

# 6. s1-05: combining rankings (CPU after the embeddings)
python experiments/stage1/mask_methods_dev.py --run s1-05-dinov2 --qtypes black,flux_fill --save-embeddings
python experiments/stage1/fill_analysis_dev.py fuse --dinov2-run s1-05-dinov2 --dinov3-run s1-03 --out s1-05   # writes data/stage1/s1-05/fuse.json

# 7. s1-06: SteerViT prompts (about 0.6 h on an A4000; gallery vectors cached per prompt, so a stopped run resumes)
python experiments/stage1/steer_prompts_dev.py             # data/stage1/s1-06/results.csv, 297 rows; ends with DONE
```

The exact flags for s1-03b to s1-05 were not recorded and are inferred from the scripts and output folders (`data/stage1/s1-04-dinov2/`, `s1-05-dinov2/`); check the numbers against the table in section 4 after running. Expected outputs: `results.csv` and `summary.json` (and `ranks.npz`) per run under `data/stage1/<run>/`, with columns `level, query, setting, R@1, R@10, R@100` and the paired differences. Everything under `data/` stays out of git, because the repo is public and these folders contain, or are derived from, dataset photos.

## 7. Files

| Script | What it does |
| --- | --- |
| `build_dev_split.py` | Builds the 1,000-query hotel-disjoint dev split; writes `data/dev/dev_1k.csv` (with paths, gitignored) and `manifests/dev_1k_ids.csv` (ids and areas only). |
| `make_dev_queries.py` | Makes the dev query types (`true_paste`, black, white) as the baselines author's pipeline does, and the inputs for FLUX. |
| `run_flux_fill.py` | FLUX.1 Fill dev on the dev split with the baselines author's settings; `fill` generates, `finalize` composites into the occluded photo; `--seeds` for extra fills. |
| `mask_methods_dev.py` | Plain DINOv2 with and without the occlusion mask (s1-01, s1-02): [CLS], all-patch pooling, mask-aware pooling, visible-token encoding; scoring and bootstrap shared by the other scripts. |
| `hotel_encoder_dev.py` | The same settings on the baselines author's hotel-trained DINOv3 and on plain DINOv3 (s1-03, s1-03b, s1-04); `--hide-frac` for the hiding rule. |
| `fill_analysis_dev.py` | CPU analyses of saved embeddings: seeds and disagreement between fills (s1-04), combined rankings (s1-05). |
| `steer_prompts_dev.py` | SteerViT text prompts G1-G3, D1-D7 on the dev split (s1-06). |
| `show_examples.py` | Example panels of queries and retrieved photos from saved ranks; output stays in `data/`. |
| `manifests/dev_1k_ids.csv` | Dev split: image ids, hotel ids and mask areas, no paths. |
