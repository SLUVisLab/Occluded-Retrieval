# Stage 2: query encoders trained on the hotel-trained DINOv3, selected on held-out hotels

Stage 2 trains small, query-side modules (and two controls) on the baselines author's hotel-trained DINOv3 so that an occluded query lands near its clean query, and compares them with FLUX plus the same frozen encoder. **Status: trained and selected on held-out hotels, then scored once on the 1,000 dev queries (section 4, "Dev comparison against FLUX"). The test set is untouched.** Spec: [`notes/specs/stage2.md`](../../notes/specs/stage2.md). Design records: [ADR 0002](../../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md), [ADR 0003](../../docs/adr/0003-feature-space-inpainting.md). The run records are in `data/stage2/STATUS.md` and `data/stage2/logs/`, which are gitignored, so this README is the public copy of the numbers.

## Run names at a glance

Stage-2 runs have names instead of numbers. Each one trains the query side for 5 hours and is scored on the 500 held-out queries.

- `fi` means feature-space inpainting (our method).
- `k` is the encoder block where the guess goes in.
- `ft` means the encoder was fine-tuned too.
- `occl` means occlusion-trained. Occlusion training is the recipe of the Hotels-50K paper (AAAI 2019, arXiv 1901.11397), which trained its network on photos with person-silhouette occlusions and released the training silhouettes we use. We re-test that 2019 recipe on a 2025 encoder (the hotel-trained DINOv3; DINOv3 was released in August 2025), on the query side only, and against 2024 diffusion inpainting (FLUX.1 Fill), none of which existed in 2019. The comparison of occlusion training with inpainting on Hotels-50K was first made by Black et al. (IJCV 2021), who found inpainting ahead with a ResNet-18 and 2019-era inpainters; the dev comparison below is a re-test of it.

| Name | What was trained, in plain words | Knows where the hole is? | R@10 (held-out) |
| --- | --- | --- | --- |
| `fi-k4`, `fi-k8`, `fi-k12` | A small guesser fills in the hidden patches' features after block 4, 8 or 12; encoder frozen | Yes | 52.8 / 52.0 / 52.8 |
| `fi-ft-k8` | The same guesser at block 8, with the encoder fine-tuned as well | Yes | 54.6 |
| `masktoken` (baseline) | One learned token replaces the hidden patches, plus small add-on layers (LoRA) | Yes | 54.8 |
| `occl` (baseline) | The whole encoder fine-tuned on photos with silhouettes pasted on | No | **56.0** |
| `occl-clean` (control) | `occl`'s recipe on photos with no silhouettes, to separate "more training" from "occlusion training" | No | 52.0 |

The references are scored with no training: no fix 49.2, FLUX 52.2, and a clean photo 54.6. Two scoring passes aren't training runs. `--voc` re-scores every model with unseen PASCAL VOC person shapes. `flux_heldout.py` fills the held-out queries with FLUX.

## 1. Question

**What it tests.** Can a small module trained on the query side of the hotel-trained DINOv3 recover what an occlusion mask hides, **without inpainting the photo**, well enough to match or beat FLUX plus the same frozen encoder? The proposed module is **feature-space inpainting**: from the visible patches, predict the features the hidden patches would have had on the clean query, then build the summary vector from visible plus predicted features. The gallery keeps the frozen encoder's vectors, so a deployed gallery is never re-indexed.

**Why it was asked.** Stage 1 (s1-03, dev, `high`, R@10) found that on the hotel-trained encoder FLUX (40.9) beats the training-free mask methods (mask-aware pooling 38.3, visible-token encoding 36.5), with the black-mask query at 34.2 and the clean query at 44.5. A training-free use of the occlusion mask was not enough, so stage 2 trains something. It also needs controls that separate "the model got the occlusion mask" from "the model was trained on occluded photos" (see section 3).

### Why feature-space inpainting

In one sentence: skip the pixels, and predict the frozen encoder's features for the hidden patches directly. The project documents give these reasons:

- **Fix the information loss inside the model, not the photo.** The WashU collaborator's suggestion; he also said inpainting adds a synthetic-to-real gap ([log, 2026-12-18](../../notes/log.md), "The WashU collaborator's message"; [ADR 0003](../../docs/adr/0003-feature-space-inpainting.md)).
- **Keep what a fill gives the hotel-trained encoder.** Pooling only the visible patches of a FLUX-filled query scores 40.6 R@10 against 38.3 on the black-mask query, so the fill helps the visible patches through attention, and mask-aware pooling and visible-token encoding throw that away ([ADR 0003](../../docs/adr/0003-feature-space-inpainting.md); [stage-1 results](../../notes/results/steervit-stage1.md), s1-03).
- **Cheaper, nothing invented, no labels.** ADR 0003 calls it far cheaper than a diffusion inpainter, with no painted pixels an investigator could mistake for evidence, and the frozen encoder's features of the clean photo are the target. It gives no per-query cost figure.
- **Query side only.** The gallery keeps the frozen encoder's vectors, so nothing is re-indexed ([ADR 0002](../../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md), update of 2026-12-19).

The result that motivated it is s1-03 (dev, `high`, R@10, [`RUNS.md`](../../runs/steerable-vit/RUNS.md)): FLUX 40.9 beats mask-aware pooling 38.3 (−2.6 [−4.5, −0.7]) and visible-token encoding 36.5 (−4.4 [−6.4, −2.4]); black-mask query 34.2, clean query 44.5.

So far (section 5): on the training shapes, `fi-k4`, `fi-k8` and `fi-k12` tie FLUX (+0.6, −0.2, +0.6 R@10, all intervals include zero) but trail `occl` (+3.2 [+1.6, +5.0] over `fi-k12`); on unseen VOC shapes their gain over the frozen encoder is no longer significant (`fi-k12` +1.2 [−1.0, +3.4]).

## 2. Setup

- **Encoder:** the baselines author's DINOv3 ViT-B/16 fine-tuned on Hotels-50K, 224 px (resize short side, centre-crop), vector = mean of the final patch tokens through a 768 → 512 linear head, L2-normalised. Frozen except where a method says otherwise.
- **Training data:** the baselines author's encoder-training index (Hotels-50K training photos of non-test hotels) minus 3,000 held-out hotels: 195,140 photos from 23,076 hotels. Each step is 64 hotels × 2 photos from different visits, with the baselines author's augmentations (random resized crop 40 to 100%, flip, colour jitter). Training hotels are asserted to share no hotel with the test set or the gallery (`data.py`).
- **Training occlusion masks:** the 6,485 training silhouettes Hotels-50K released (disjoint from its test occlusion masks), pasted on the augmented photo. Per photo: 10% no silhouette, 10% two, otherwise one; each covers a log-uniform 0.5% to 50% of the frame, random flip and position (at least half inside the frame). The hidden region is filled one third each with black, one random colour, or random pixel noise. A patch is hidden if any of its pixels is in the occlusion mask. No test occlusion masks and no test-mask statistics are used. (The first rule in the spec, silhouette height 20 to 85%, gave a median of 5.6% hidden area and almost no `high`-sized occlusion masks, so size is sampled by area. Approved by jmacd867 with the check-in grid.)
- **Held-out evaluation (selection and results):** 500 TraffickCam queries, one per held-out hotel, from the 3,000 held-out hotels; gallery = the 21,331 held-out photos (the 500 queries and each query's own visit are excluded when ranking). Each query gets one fixed black silhouette drawn from the 6,485 training silhouettes, covering 15% to 45% of the photo (log-uniform, about `high`, seeded by query position). With 5% to 40% the frozen encoder lost only 3.6 R@10 points, too little to separate checkpoints (spec).
- **Metric:** rank of the first same-hotel gallery photo within the top 100, reported as R@1, R@10, R@100. Paired bootstrap over the 500 queries, 10,000 resamples, 95% (percentile, seed 0), against the frozen encoder on the same query type and against the frozen encoder on the FLUX-filled query. With 500 queries, one query is 0.2 points and R@10 intervals are about ±2 points.
- **Methods:**
  - `fi-k4`, `fi-k8`, `fi-k12`: feature-space inpainting, frozen encoder. Blocks 1..k run on the visible patches only; a 4-block predictor (7.69M trainable parameters) turns the block-k features plus a learned mask token at each hidden position into predicted block-k features; blocks k+1..12 run on visible plus predicted patches. k = 12 predicts the final features directly.
  - `masktoken`: hidden patch embeddings replaced by one learned token, LoRA rank 128 on every block's qkv and proj (7.08M trainable). Gets the occlusion mask.
  - `occl`: the occlusion-trained encoder, a full copy of the encoder fine-tuned on occluded photos (86.03M trainable), **never given the occlusion mask**. This is the Hotels-50K paper's occlusion training (2019, arXiv 1901.11397) applied to the hotel DINOv3, which is why it is a baseline here and not a contribution.
  - `occl-clean`: the same recipe as `occl` with nothing pasted and nothing hidden (the control; `--clean_train`).
  - `fi-ft-k8`: the k = 8 inpainter plus the whole encoder fine-tuned (93.72M trainable).
- **Loss (all methods):** distillation of the query vector to the frozen encoder's clean vector (1 − cosine) + the baselines author's selectively contrastive retrieval loss against frozen clean vectors (asymmetric) + for the inpainters, a per-token layer-normalised MSE between predicted and frozen block-k features of the hidden patches. All three weights are 1.0 in every run (`args.json`), although the spec says the weights are chosen on held-out hotels; no weight search is recorded.
- **Training:** AdamW (weight decay 0.05), lr 1e-4 (backbone 1e-5 where it trains), 500-step warm-up, cosine over a fixed 5 h time budget per run, seed 0. The held-out queries are scored every 1,000 steps and the checkpoint with the best R@1 + R@10 is kept.
- **FLUX on held-out:** `flux_heldout.py` fills each query's fixed occlusion mask with FLUX.1 Fill dev (the baselines author's settings: prompt "an empty hotel room", 28 steps, guidance 30, bf16, seed 0, composited), on the 672 px square centre crop the 224 px transform keeps rather than the baselines author's 4:3 frame.

## 3. How it was isolated

- **Floor, bar and ceiling on the same queries.** Frozen encoder on the black-silhouette query (floor), on the FLUX-filled query (the bar to match or beat), on the clean query (the frozen encoder's ceiling).
- **Does giving the model the occlusion mask matter?** `occl` (no mask, fine-tuned on silhouettes) against `masktoken` and the inpainters (get the occlusion mask).
- **Is the gain from occlusion, or from more fine-tuning?** `occl-clean` runs the identical recipe, optimiser, loss and time budget on unoccluded photos only, so it gets the extra fine-tuning but never sees an occlusion mask. The difference `occl` − `occl-clean` is the effect of training with occlusion.
- **Does predicting features beat a plain mask token?** `fi-k*` against `masktoken`, with similar trainable size (7.7M vs 7.1M).
- **Is fine-tuning the encoder what helps?** `fi-ft-k8` against `fi-k8` and against `occl`.
- **Implementation checks (`check_model.py`, fp32, exits non-zero on failure):** (1) blocking hidden patches as attention keys equals removing them, for the visible patches (relative difference under 1e-5); (2) the inpainter with nothing hidden reproduces the frozen encoder's vector, for k = 4, 8, 12; (3) the mask-token adapter at initialisation with nothing hidden reproduces it; (4) `Hotel.vector` equals the baselines author's `encode_image` (normalised). These fix the "inpainter on a clean query = frozen" row and are why `fi-k*` clean scores equal the frozen encoder's.
- **Logged-score reproduction.** `eval_heldout.py` recomputes each run's black-silhouette R@1/R@10 from the saved checkpoint and stops if they differ from the logged best held-out score by 0.25 points or more. All seven passed (`s2-eval-*.log`, "OK").
- **The frozen held-out score matches the baselines author's own training log.** The frozen encoder's clean held-out R@1/R@10 is 39.6 / 54.6, which the spec states equals the baselines author's training log exactly (his log is not in this repo, so this README cannot show it). This confirms the split, gallery and scoring match his.
- **Hotels are disjoint:** training excludes the 3,000 held-out hotels, the test hotels and the gallery hotels, so held-out queries are from hotels never trained on.
- **Unseen-shape test (`eval_heldout.py --voc`).** The held-out occlusion masks use the same 6,485 silhouette shapes as training. A model that memorised those shapes would look good on the held-out table without having learned to cope with a person-shaped occlusion mask in general. The test reruns the same 500 photos with occlusion masks from a bank of PASCAL VOC person outlines that no model trained on (same area range, same black fill). The frozen encoder is the reference on both banks.
- **Dev and test are kept out.** Selection used the held-out queries only. Dev was scored once, after selection, for the FLUX comparison (section 4); test is kept for a finished method within the 3-score limit.

## 4. Runs and results

Commands run from the repo root. Numbers: `data/stage2/logs/s2-eval-final.log` (final table, 5 runs + frozen), `s2-eval-flux.log` (adds `fi-k4`, `fi-k8`), `s2-eval-voc.log` (unseen shapes), `data/stage2/runs/*/log.jsonl` and `args.json` (training), `data/stage2/STATUS.md`.

**Training runs** (each 5 h, `train.py run`, `--workers 12`, exit 0; the tmux/GPU assignment is in `data/stage2/STATUS.md`):

| Run | Command (after `train.py prep`) | Trainable | GPU | Steps | Best checkpoint (step; held-out R@1 / R@10) |
| --- | --- | --- | --- | --- | --- |
| `occl` | `python experiments/stage2/train.py run --method occl --name occl` | 86.03M | A100 | 54,348 | 25,360; 42.2 / 56.0 |
| `masktoken` | `... --method masktoken --name masktoken` | 7.08M | A100 | 53,484 | 45,000; 40.4 / 54.8 |
| `fi-k12` | `... --method inpaint --k 12 --name fi-k12` | 7.69M | A4000 | 29,616 | 18,720; 37.8 / 52.8 |
| `fi-k8` | `... --method inpaint --k 8 --name fi-k8` | 7.69M | A4000 | 26,167 | 20,360; 37.6 / 52.0 |
| `fi-k4` | `... --method inpaint --k 4 --name fi-k4` | 7.69M | A4000 | 23,544 | 9,000; 37.6 / 52.8 |
| `occl-clean` (control) | `... --method occl --clean_train --name occl-clean` | 86.03M | A100 | 56,934 | 39,360; 36.6 / 52.0 |
| `fi-ft-k8` | `... --method inpaint_ft --k 8 --name fi-ft-k8` | 93.72M | A100 | 51,671 | 34,720; 41.2 / 54.6 |

(Best-checkpoint steps from `log.jsonl`; the scores equal the eval's black-silhouette scores, as the eval checks.) Held-out gallery vectors: `train.py prep`, 45 s.

**Held-out results, 500 queries, black silhouette 15% to 45%** (`s2-eval-final.log`, `s2-eval-flux.log`). R@10 differences are paired; `vs frozen black` is the same query type for the frozen encoder, `vs FLUX` is against the frozen encoder on the FLUX-filled query.

| Query / method | R@1 | R@10 | R@100 | R@10 vs frozen black | R@10 vs FLUX |
| --- | --- | --- | --- | --- | --- |
| Frozen, black silhouette (no fix) | 34.4 | 49.2 | 63.2 | — | −3.0 [−5.4, −0.6] |
| Frozen, FLUX-filled (`flux_heldout.py`) | 37.4 | 52.2 | 64.6 | +3.0 [+0.6, +5.4] | — |
| Frozen, clean | 39.6 | 54.6 | 67.0 | +5.4 | +2.4 [+0.4, +4.4] |
| `occl-clean` (control) | 36.6 | 52.0 | 64.4 | +2.8 [+1.4, +4.4] | −0.2 [−2.4, +2.0] |
| `fi-k4` | 37.6 | 52.8 | 65.6 | +3.6 [+1.6, +5.8] | +0.6 [−1.2, +2.4] |
| `fi-k8` | 37.6 | 52.0 | 65.6 | +2.8 [+0.4, +5.2] | −0.2 [−2.2, +1.8] |
| `fi-k12` | 37.8 | 52.8 | 65.6 | +3.6 [+1.2, +6.0] | +0.6 [−1.2, +2.4] |
| `fi-ft-k8` | 41.2 | 54.6 | 67.4 | +5.4 [+3.2, +7.6] | +2.4 [+0.4, +4.6] |
| `masktoken` | 40.4 | 54.8 | 66.8 | +5.6 [+3.4, +7.8] | +2.6 [+0.8, +4.6] |
| `occl` | 42.2 | 56.0 | 67.6 | +6.8 [+4.6, +9.2] | +3.8 [+2.0, +5.8] |

(The "vs frozen black" value for the frozen clean row is 54.6 − 49.2, computed here; the log prints no interval for it.) Comparisons between methods, computed from `data/stage2/heldout_eval/ranks.npz` and `ranks_5runs.npz` with the eval's bootstrap (seed 0), R@10: `occl` − `occl-clean` +4.0 [+2.0, +6.0] (R@1 +5.6 [+3.0, +8.2]); `fi-ft-k8` − `occl` −1.4 [−2.8, 0.0] (R@1 −1.0 [−3.0, +1.0]); `occl` − `fi-k12` +3.2 [+1.6, +5.0]; `masktoken` − `fi-k12` +2.0 [+0.6, +3.6]; `fi-ft-k8` − `fi-k12` +1.8 [0.0, +3.6]; `fi-k12` − `fi-k8` +0.8 [−0.6, +2.2]; `fi-k4` − `fi-k8` +0.8 [−1.0, +2.6]. The first two also appear in `data/stage2/STATUS.md`.

Clean queries through each method (R@1 / R@10, same log): frozen 39.6 / 54.6; `fi-k4`, `fi-k8`, `fi-k12` 39.6 / 54.6 (the inpainters equal the frozen encoder on clean queries); `occl` 40.6 / 56.0 (+1.4 [+0.4, +2.6] over frozen); `masktoken` 41.0 / 55.6 (+1.0 [0.0, +2.0]); `fi-ft-k8` 41.6 / 56.4 (+1.8 [+0.6, +3.2]); `occl-clean` 41.4 / 55.4 (+0.8 [−0.6, +2.2]).

**Unseen shapes: the same 500 photos, occlusion masks from 1,190 PASCAL VOC person outlines** (`s2-eval-voc.log`, exit 0; GPU 4 per `STATUS.md`; the bank was cached by `silhouettes.py cache_voc`: instances of class "person", at least 2,000 pixels and 60 px high). Black, 15% to 45%. R@10 gain over the frozen encoder, shape bank of training silhouettes → VOC outlines:

| Method | R@1 (VOC) | R@10, train shapes | R@10, VOC | R@10 gain over frozen, train shapes → VOC |
| --- | --- | --- | --- | --- |
| Frozen black | 34.8 | 49.2 | 49.4 | (frozen is 34.4 / 49.2 on training shapes) |
| `occl` | 40.2 | 56.0 | 53.4 | +6.8 → +4.0 [+1.8, +6.4] |
| `masktoken` | 38.2 | 54.8 | 52.0 | +5.6 → +2.6 [+0.2, +5.2] |
| `fi-ft-k8` | 39.8 | 54.6 | 52.2 | +5.4 → +2.8 [+0.4, +5.2] |
| `occl-clean` | 36.0 | 52.0 | 51.2 | +2.8 → +1.8 [+0.2, +3.4] |
| `fi-k12` | 36.4 | 52.8 | 50.6 | +3.6 → +1.2 [−1.0, +3.4] |
| `fi-k8` | 35.8 | 52.0 | 50.8 | +2.8 → +1.4 [−0.8, +3.8] |
| `fi-k4` | 35.0 | 52.8 | 49.8 | +3.6 → +0.4 [−1.8, +2.6] |

Clean queries are unchanged (the photos are the same). `occl` − `occl-clean` on VOC occlusion masks: +2.2 [+0.2, +4.2] R@10 (recomputed from `heldout_eval_voc/ranks.npz`). `data/stage2/STATUS.md` summarises the same test.

### Dev comparison against FLUX (1,000 dev queries; `eval_dev.py`)

Run on 2026-12-20, after jmacd867 approved it at check-in 2. No checkpoint was chosen or tuned on dev. The dev holes come from the baselines author's test occlusions, not from the training silhouette bank. The frozen encoder first reproduced s1-03 (high R@10: black 34.2, FLUX 40.8 vs 40.9, clean 44.5; fp16, as s1-03 used). Source: `data/stage2/logs/s2-eval-dev.log` and `data/stage2/dev_eval/results.csv`.

`high` level, R@1 / R@10:

| Model | Clean | Black | White | FLUX-filled |
| --- | --- | --- | --- | --- |
| frozen | 32.0 / 44.5 | 20.8 / 34.2 | 19.5 / 34.0 | 27.7 / 40.8 |
| `fi-k4` | 32.0 / 44.5 | 23.9 / 37.4 | 23.4 / 37.5 | 24.0 / 37.4 |
| `fi-k8` | 32.0 / 44.5 | 23.8 / 37.3 | 24.3 / 37.1 | 23.8 / 37.3 |
| `fi-k12` | 32.0 / 44.5 | 23.9 / 37.1 | 24.4 / 36.9 | 23.9 / 37.1 |
| `fi-ft-k8` | 32.7 / 46.0 | 27.3 / 39.4 | 27.3 / 39.5 | 27.2 / 39.5 |
| `masktoken` | 32.6 / 45.9 | 27.2 / 39.5 | 27.1 / 39.4 | 27.1 / 39.4 |
| `occl` | 32.7 / 46.0 | 28.6 / 42.4 | 26.6 / 40.7 | 28.9 / 42.7 |
| `occl-clean` | 32.9 / 46.3 | 23.1 / 37.2 | 21.4 / 36.1 | 28.8 / 42.6 |

Black query against frozen + FLUX (the bar to beat), R@10, `high`:
- The frozen-encoder guessers are significantly below: `fi-k4` / `fi-k8` / `fi-k12` −3.4 / −3.5 / −3.7.
- Three models are level with FLUX: `fi-ft-k8` −1.4 [−3.2, +0.4], `masktoken` −1.3 [−3.1, +0.5], `occl` +1.6 [−0.2, +3.4].
- At `medium`, `occl` is significantly above FLUX: +2.3 [+0.9, +3.7].

Other comparisons (black query):
- `fi-k12` vs `occl`: −5.3 [−7.1, −3.6] at `high`.
- `fi-ft-k8` vs `occl`: −3.0 [−4.6, −1.5] at `high`.
- `occl` vs `occl-clean`: +5.2 [+3.3, +7.1] at `high`.

What this says:
- **The main claim holds only for the baselines.** Without pixel inpainting, the occlusion-trained encoder matches FLUX at `high` and beats it at `medium`. Our feature-space inpainting does not: frozen, it falls significantly short of FLUX, and fine-tuned it is level with FLUX but below `occl`.
- **Training on occluded photos is what helps.** Both trained encoders score about 42.7 on FLUX-filled queries, but the clean-trained control can't handle the black hole.
- **Fill colour.** The hidden-patch models ignore the fill colour, while `occl` loses 1.7 R@10 at `high` when the hole is white, which is what the TraffickCam app shows.
- **At `low`,** the fine-tuned models gain about 1–2 points on clean queries as well, so that gain is general, not about occlusion.

## 5. What the evidence shows, and what it doesn't

**Shows (held-out, 500 queries, training-silhouette occlusion masks unless stated)**
- **Hiding part of the query costs the frozen encoder 5.4 R@10; FLUX recovers 3.0 of it** (+3.0 [+0.6, +5.4], 55%).
- **Feature-space inpainting on the frozen encoder ties FLUX; it does not beat it.** `fi-k12` and `fi-k4` are +0.6 [−1.2, +2.4] against FLUX at R@10, `fi-k8` −0.2. All three are significantly above the frozen black-mask query (+2.8 to +3.6) and none is significantly different from the others (k = 12 vs 8: +0.8 [−0.6, +2.2]). k makes no detectable difference here.
- **Occlusion training is what helps the trained baselines:** `occl` beats the clean-training control by +4.0 [+2.0, +6.0] R@10. The control itself gains +2.8 [+1.4, +4.4] over the frozen black-mask query, so about 40% of `occl`'s +6.8 comes from extra fine-tuning on this recipe, not from occlusion. On clean queries the control is +0.8 [−0.6, +2.2].
- **The two baselines beat the inpainters and FLUX.** `occl` is +3.2 [+1.6, +5.0] above `fi-k12` and +3.8 [+2.0, +5.8] above FLUX; `masktoken` is +2.0 [+0.6, +3.6] above `fi-k12` and +2.6 [+0.8, +4.6] above FLUX. So in this setup the main claim of the spec (a feature-space module that matches or beats FLUX) holds only as a tie, and a plain fine-tuned encoder with no mask does better.
- **Fine-tuning the encoder together with the inpainter does not add over plain occlusion training:** `fi-ft-k8` is −1.4 [−2.8, 0.0] against `occl` (R@1 −1.0 [−3.0, +1.0]), and +1.8 [0.0, +3.6] over `fi-k12`.
- **Giving the model the occlusion mask did not help in this comparison:** `occl` (no mask) is above `masktoken` (mask) at 56.0 vs 54.8 R@10; no paired interval was computed for that pair, and the two differ in capacity (86.03M against 7.08M trainable), so the pair does not isolate the occlusion mask.
- **The unseen-shape test:** every trained method gains less on VOC outlines than on the training shapes, while the frozen encoder is about equally hard (49.4 vs 49.2). The gain over frozen falls by 1.0 to 3.2 R@10 points (about 40% for `occl`, half for `masktoken` and `fi-ft-k8`, two thirds for `fi-k12`). Intervals still exclude zero for `occl`, `masktoken`, `fi-ft-k8` and `occl-clean`, and include zero for all three inpainters (`fi-k12` +1.2 [−1.0, +3.4], `fi-k8` +1.4 [−0.8, +3.8], `fi-k4` +0.4 [−1.8, +2.6]). The order is similar on both banks: `occl` first, the fine-tuned baselines above the frozen-encoder inpainters; `fi-ft-k8` and `masktoken` swap places, and `occl-clean` moves above all three inpainters.

**Does not show**
- **The held-out numbers are optimistic for every trained method.** The same 500 queries, with the same occlusion masks, choose the checkpoint (best of about 70 to 170 checks by R@1 + R@10, `log.jsonl`) and produce the table. The frozen, FLUX and clean rows were not selected on, so the comparisons "trained method against FLUX" favour the trained methods by an unknown amount. Dev is the unselected check (section 4, scored once); test has not been run.
- **The VOC drop is not purely memorised shapes.** `occl-clean` never saw a silhouette, and its gain also fell by 1.0 (2.8 → 1.8). Checkpoint selection on the specific held-out occlusion masks, or noise (±2 points), could explain part of every method's fall. The test shows that part of the gain does not carry over to new shapes, but it cannot separate memorised shapes from selection and noise. `data/stage2/STATUS.md` recommends a shape bank kept out of training for the held-out check; the VOC bank is one way, and a split of the 6,485 training silhouettes would be another. Not done.
- **The VOC outlines are not the same distribution as dataset silhouettes** (PASCAL VOC people outlines include occluded, cropped and posed people). A drop could also reflect that.
- **Unequal training, despite the spec's "same steps".** Runs are matched on time (5 h), not steps. The inpainters ran on RTX A4000s and took 23,544 to 29,616 steps; the baselines ran on A100s and took 53,484 to 56,934. The inpainters' held-out R@10 is nearly flat after the first couple of thousand steps (`fi-k12`: 51.8 at step 360, 51.6 at 1,720, best 52.8 at 18,720), so more steps may not close the gap, but this was not tested.
- **`occl` has 86.03M trainable parameters against 7.69M for the inpainters (11×).** The size-matched comparison is `masktoken` (7.08M) against `fi-k*`; `occl` is a much larger change to the encoder.
- **Fine-tuned query encoders can pass the frozen encoder's clean ceiling** (`occl` 56.0 against frozen clean 54.6, `occl` − frozen clean +1.4 [−0.6, +3.4] R@10 from `ranks.npz`), partly because they also improve clean queries (+1.4 for `occl`). Reaching 54.6 is not the same as recovering what the occlusion mask hid.
- **FLUX on held-out is not exactly the baselines author's pipeline** (672 px square crop of the photo, not his 768 × 576 frame).
- **No test numbers exist.** The FLUX comparison the spec calls the main claim is made on dev in section 4; the held-out version above carries the selection caveat. The `fi-k*` runs on FLUX-filled queries (the spec's secondary row) are in the log (`fi-k12` 37.2 / 53.0, `fi-k4` 38.4 / 52.8, `fi-k8` 36.6 / 51.8) and are not significantly different from the frozen encoder (+0.8, +0.6, −0.4 R@10, all with intervals including zero).
- **Where sources disagree.** (1) The frozen black-silhouette R@10 is 49.4 in `train.py prep` (`heldout_frozen.json`, the "val before training" lines, the spec and `STATUS.md`'s first paragraph) and 49.2 in `eval_heldout.py` (`s2-eval-clean.log`, `s2-eval-final.log`): one query. This README uses 49.2, the value paired with the FLUX and trained rows. (2) `s2-eval-final.log` lists only five trained runs; `fi-k4` and `fi-k8` rows are from `s2-eval-flux.log` and `s2-eval-clean.log`, which give the same numbers for the runs they share with the final log. (3) The spec says runs use "the same steps"; they are matched on time. (4) `runs/steerable-vit/RUNS.md` has no stage-2 rows: stage-2 records live in the gitignored `data/stage2/STATUS.md`.
- **Process:** jmacd867 approved the second check-in (held-out results before dev) on 2026-12-20; dev was then scored once with the checkpoints already chosen. Nothing in stage 2 has touched test.

## 6. Reproduce

**Environment:** the uv venv from [`experiments/steervit_stage0/README.md`](../steervit_stage0/README.md), plus `pandas`, `diffusers`, `accelerate`, `sentencepiece`, `protobuf` (FLUX only), `pillow`. Versions in the working environment: torch 2.14.1+cu126, torchvision 0.29.1, timm 1.0.32, pandas 2.3.3, numpy 2.2.6, diffusers 0.39.0. `train.py` and `eval_heldout.py` use `.cuda()`, so choose the GPU with `CUDA_VISIBLE_DEVICES`. Lab rules: idle GPUs only, at least 2 GPUs left free, no job over 48 h.

**`data/paths.env` variables** (`experiments/local_paths.py`):

| Variable | Used by |
| --- | --- |
| `INPAINT_RETRIEVAL_DIR` | `data.py` (`manifests/encoder_train_index.csv.gz`, `manifests/gallery.csv`), `check_model.py` (the baselines author's `ipr` package) |
| `H50K_DATA_DIR` | `data.py` (Hotels-50K metadata, `input/dataset/test_set.csv`) |
| `IPR_OUTPUTS_DIR` | `model.py`, `check_model.py` (the hotel-trained checkpoint, `encoder_h50k/best.pt`) |

**Data that is not a variable** (under `data/`, gitignored): the Hotels-50K training silhouettes (`people_crops/*.png` from the dataset release) in `data/datasets/hotels50k_people_crops/`; PASCAL VOC 2012 in `data/datasets/pascal_voc/` (stage 0; the unseen-shape test needs `SegmentationObject` and `SegmentationClass`); FLUX.1-Fill-dev in `data/models/` (gated, see the stage-1 README). The training silhouettes were downloaded by hand on 2026-12-19; I do not know the download URL, so take them from the Hotels-50K release.

**Commands, in order** (repo root):

```bash
# 0. correctness checks (one GPU); every check line must print OK, exit 0
python experiments/stage2/check_model.py

# 1. silhouette caches (CPU)
python experiments/stage2/silhouettes.py cache         # 6,485 training silhouettes -> data/datasets/hotels50k_people_crops/silhouettes.npz
python experiments/stage2/silhouettes.py cache_voc     # 1,190 VOC person outlines -> data/datasets/pascal_voc/person_silhouettes.npz

# 2. (optional) check-in grid of pasted photos; written under data/, made from dataset photos, never commit or share
python experiments/stage2/checkin_grid.py

# 3. frozen held-out gallery vectors and frozen scores (45 s); expect clean 39.6 / 54.6 in data/stage2/heldout_frozen.json
python experiments/stage2/train.py prep

# 4. training, 5 h each; one GPU per run; best.pt, log.jsonl, args.json under data/stage2/runs/<name>/
python experiments/stage2/train.py run --method occl --name occl --workers 12                      # A100, ~13.4 GB
python experiments/stage2/train.py run --method masktoken --name masktoken --workers 12            # A100
python experiments/stage2/train.py run --method inpaint --k 12 --name fi-k12 --workers 12          # A4000, ~7.7 GB
python experiments/stage2/train.py run --method inpaint --k 8 --name fi-k8 --workers 12
python experiments/stage2/train.py run --method inpaint --k 4 --name fi-k4 --workers 12
python experiments/stage2/train.py run --method occl --clean_train --name occl-clean --workers 12  # control, A100
python experiments/stage2/train.py run --method inpaint_ft --k 8 --name fi-ft-k8 --workers 12      # A100, ~15.3 GB

# 5. FLUX on the 500 held-out queries (A100, 6.8 s per image, about 57 min; resumable)
python experiments/stage2/flux_heldout.py              # 500 PNGs in data/stage2/flux_heldout/, ends with FLUX DONE

# 6. held-out evaluation of every run with a best.pt, with FLUX rows (minutes on one GPU; no timing was logged)
python experiments/stage2/eval_heldout.py --workers 12   # data/stage2/heldout_eval/{ranks.npz, results.json}; one "OK" line per run, ends with EVAL DONE
#    expect, R@1 / R@10 black: frozen 34.4 / 49.2, FLUX 37.4 / 52.2, occl 42.2 / 56.0, fi-k12 37.8 / 52.8, occl-clean 36.6 / 52.0

# 7. unseen shapes (after step 1); writes data/stage2/heldout_eval_voc/
python experiments/stage2/eval_heldout.py --voc --workers 12
#    expect frozen black 34.8 / 49.4, occl 40.2 / 53.4, fi-k12 36.4 / 50.6
```

Training is not bit-for-bit repeatable: the time budget fixes the number of steps by speed, data loading is random per worker, and the baselines author's DINOv3 checkpoint must be the same file. Expect the same ordering, not the same last digit. Every held-out evaluation re-checks each run's logged score and stops on a mismatch.

The dev comparison (section 4) is `experiments/stage2/eval_dev.py`; it first reproduces s1-03's frozen and FLUX numbers and stops if they differ. There is no test scoring script yet.

## 7. Files

| Script | What it does |
| --- | --- |
| `train.py` | `prep` caches the frozen held-out gallery vectors; `run` trains one method for a fixed time, validating on the 500 held-out queries every 1,000 steps and keeping the best checkpoint. |
| `model.py` | The frozen hotel encoder (`Hotel`), `FeatureInpainter` (k, optionally with the encoder fine-tuned), `MaskTokenAdapter`, and `OcclusionTrained`. |
| `data.py` | The baselines author's training/held-out split, training pairs with silhouettes pasted, and the held-out queries with their fixed occlusion masks (`ValQueries`). |
| `silhouettes.py` | Training silhouettes and VOC person outlines: caching, area-based placement, filling the hidden region. |
| `check_model.py` | The four exactness checks on `model.py`. |
| `flux_heldout.py` | FLUX.1 Fill on the 500 held-out queries' fixed occlusion masks. |
| `eval_heldout.py` | Scores every saved run on clean, black-silhouette and FLUX-filled held-out queries, with the logged-score check and paired bootstraps; `--voc` for unseen shapes. |
| `checkin_grid.py` | Writes the check-in grid of pasted training photos under `data/` (dataset photos: never commit or share). |
