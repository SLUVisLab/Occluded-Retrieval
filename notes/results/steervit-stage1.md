# Stage 1 results (in progress)

_Dev split only (1,000 hotel-disjoint queries, see [`specs/steervit-stage1.md`](../specs/steervit-stage1.md)). Gallery: The baselines author's 24,554 photos. No prompt yet. Encoders: The baselines author's **hotel-trained DINOv3** (s1-03 onward, the one that matters) and, earlier, plain DINOv2 ViT-B/14 at 336 px with no hotel training (s1-01, s1-02), whose absolute numbers are low. Code: [`experiments/stage1/`](../../experiments/stage1/). Run log: [`runs/steerable-vit/RUNS.md`](../../runs/steerable-vit/RUNS.md). Raw outputs and embeddings: `data/stage1/`._

## Hotel-trained DINOv3: FLUX beats the mask methods at `high` (s1-03)

Encoder: The baselines author's DINOv3 ViT-B/16, fine-tuned on Hotels-50K training hotels that are not test hotels and selected on held-out non-test hotels (so the dev queries are not leaked). Evaluated as the baselines author does: resize the short side to 224, center-crop 224, fp16. Its own retrieval vector is **the average of the final patch tokens through a linear head**, not [CLS], so mask-aware pooling is the same readout with the hidden patches left out. Sanity check: on dev, clean R@1 is 32.0 and black-mask R@1 20.7; the baselines author's 2,000 test queries give 32.3 and 20.2.

R@10 in %:

| Query | Setting | `low` | `medium` | `high` |
| --- | --- | --- | --- | --- |
| Clean (`true_paste`) | model's own vector | 44.3 | 43.9 | 44.5 |
| Black-mask | model's own vector | 44.4 | 41.8 | 34.2 |
| White-mask | model's own vector | 44.0 | 40.0 | 34.0 |
| FLUX-filled | model's own vector | 44.2 | 42.5 | **40.9** |
| Black-mask | mask-aware pooling | 44.0 | 42.9 | 38.3 |
| Black-mask | visible-token encoding | 44.0 | 39.8 | 36.5 |
| FLUX-filled | mask-aware pooling (real pixels only) | 43.9 | 42.8 | 40.6 |

`high` in detail (paired bootstrap, 95%):

| Query | Setting | R@1 | R@10 | R@100 | R@10 vs black-mask | R@10 vs FLUX |
| --- | --- | --- | --- | --- | --- | --- |
| Black-mask | model's own vector | 20.7 | 34.2 | 49.1 | — | −6.7 [−8.9, −4.6] |
| White-mask | model's own vector | 19.6 | 34.0 | 48.6 | −0.2 [−1.8, +1.4] | −6.9 [−9.2, −4.7] |
| Black-mask | [CLS] (reference only) | 17.0 | 28.2 | 42.9 | −6.0 [−8.4, −3.6] | −12.7 [−15.3, −10.3] |
| Black-mask | visible-token encoding | 23.4 | 36.5 | 51.5 | +2.3 [+0.4, +4.2] | **−4.4 [−6.4, −2.4]** |
| Black-mask | mask-aware pooling | 24.6 | 38.3 | 54.8 | +4.1 [+2.3, +5.9] | **−2.6 [−4.5, −0.7]** |
| FLUX-filled | mask-aware pooling | 27.4 | 40.6 | 56.7 | +6.4 [+4.3, +8.5] | −0.3 [−1.4, +0.8] |
| FLUX-filled | model's own vector | 27.7 | 40.9 | 57.5 | +6.7 [+4.6, +8.9] | — |
| Clean (`true_paste`) | model's own vector | 32.0 | 44.5 | 59.3 | +10.3 [+8.0, +12.7] | +3.6 [+2.0, +5.2] |

**What it says:**
- **On the hotel-trained encoder, FLUX wins at `high`.** It closes 65% of the gap between the black-mask and clean queries at R@10 (34.2 → 40.9, clean 44.5). Mask-aware pooling closes 40% and visible-token encoding 22%; both are **significantly below FLUX**. The plain-DINOv2 result (mask methods ≥ FLUX, s1-02) does not carry over.
- **It is the hotel training that flips it, not the backbone or the preprocessing.** Plain DINOv3 with the same preprocessing (control) behaves like plain DINOv2: at `high`, FLUX 10.1, mask-aware pooling 9.7, visible-token encoding 9.7 R@10, none significantly different. A plausible reading: an encoder trained on hotel rooms can use FLUX's plausible room content, while a generic encoder gets little from either.
- **Without an inpainter, the mask still helps:** mask-aware pooling is +4.1 R@10 over the black-mask query at `high`, with no generation at all.
- **Visible-token encoding suits this encoder badly.** It trails mask-aware pooling at `high` and is significantly *below* the black-mask query at `medium` (−2.0 [−3.7, −0.4]). The fine-tuned model has only ever seen complete token sets.
- **At `medium` nothing beats the black-mask query significantly** (FLUX +0.7, mask-aware pooling +1.1); at `low` everything is equal.
- **Ignoring FLUX's patches adds nothing:** mask-aware pooling on the FLUX-filled query equals FLUX's own vector.
- **[CLS] is not this model's readout;** its rows are about 10 points lower everywhere and are listed for reference only.
- White-mask ≈ black-mask at `high`, but white is significantly worse at `medium` (40.0 vs 41.8, −1.8 [−3.1, −0.5]).

**Sensitivity: which patches count as hidden (s1-03b).** At 224 px with 16 px patches, the "any hole pixel" rule hides 52% of patches at `high` (38% on DINOv2's 336 / 14 grid), so the mask methods throw away many real pixels. Hiding a patch only if more than half of it is hole (40% hidden) changes little: mask-aware pooling 38.6 (−2.3 [−4.2, −0.5] vs FLUX), visible-token encoding 38.3 (−2.6 [−4.5, −0.8]). The conclusion does not depend on the rule.

## Combining FLUX with visible-token encoding (s1-05)

Per query, the FLUX-filled query's ranking was combined with the black-mask query's visible-token ranking (chosen because they succeeded on different queries in s1-02). Two rules, fixed before looking: the mean of the two cosine similarities, and reciprocal-rank fusion (k = 60). R@10, with the difference from FLUX alone:

| Encoder | Level | FLUX | Visible-token | Mean | RRF | Found by FLUX only / visible-token only / neither |
| --- | --- | --- | --- | --- | --- | --- |
| Hotel DINOv3 | `high` | 41.0 | 36.5 | 41.7 (+0.7 [−0.6, +2.0]) | 41.0 (+0.0 [−1.5, +1.5]) | 74 / 29 / 561 |
| Hotel DINOv3 | `medium` | 42.5 | 39.8 | 43.5 (+1.0 [−0.2, +2.2]) | 42.7 (+0.2 [−1.2, +1.5]) | 57 / 30 / 545 |
| Plain DINOv2 | `high` | 6.3 | 7.6 | 6.6 (+0.3 [−0.7, +1.3]) | 6.7 (+0.4 [−0.8, +1.6]) | 27 / 40 / 897 |
| Plain DINOv3 | `high` | 10.2 | 9.7 | 11.4 (+1.2 [+0.1, +2.3]) | 11.1 (+0.9 [−0.2, +2.0]) | 37 / 32 / 866 |

- **No combination beats FLUX significantly on the hotel encoder.** The one interval that excludes zero (plain DINOv3, mean, +1.2) is marginal among the 18 comparisons against FLUX (3 encoders × 3 levels × 2 rules), and that encoder is not the one we care about.
- On the hotel encoder FLUX finds far more queries alone than visible-token encoding does (74 vs 29), so there is little for the second ranking to add. Pairing FLUX with mask-aware pooling instead might do better, but was not tried: choosing it now would be choosing after looking.
- These numbers come from saved embeddings scored on CPU in fp32; s1-02's GPU fp16 scoring differs by up to 0.1 point (e.g. plain DINOv2 FLUX 6.2 vs 6.3) and by a few queries in the overlap counts (25 / 45 vs 27 / 40), from ties broken differently.

## Several FLUX fills per query (s1-04)

Four more FLUX fills (seeds 1 to 4, otherwise the baselines author's settings) of the 1,000 `high` dev queries, so each query has 5. R@10 in %:

| | Hotel DINOv3 | Plain DINOv3 | Plain DINOv2 |
| --- | --- | --- | --- |
| Black-mask query | 34.2 | 7.6 | 5.3 |
| One fill, seeds 0-4 (min to max) | 40.8 to 41.3 | 9.7 to 10.5 | 6.0 to 6.3 |
| Mean of the 5 fills' vectors | 41.7 (+0.7 [−0.3, +1.7] vs seed 0) | 10.9 (+0.7 [+0.1, +1.4]) | 6.0 (−0.3 [−1.0, +0.4]) |
| Mean of the 5 fills, mask-aware pooling | 41.8 (+1.2 [+0.3, +2.2] vs seed 0, same readout) | 11.0 (+0.4 [−0.1, +1.0]) | 6.3 (+0.0 [−0.4, +0.4]) |
| Found by at least one / by all 5 single fills | 45.9 / 36.4 | 12.3 / 8.1 | 8.2 / 4.7 |
| Clean (`true_paste`) | 44.5 | 11.7 | 7.7 |

Plain DINOv2 uses [CLS] for "one fill"; the DINOv3 models use their own vector. Scored from saved embeddings in fp32 (CPU), so a row can differ by up to 0.2 from the GPU fp16 tables (ties).

**Disagreement between fills** (mean pairwise cosine of the 5 fills' own vectors) as a warning that a query will be missed, measured by AUROC for "seed-0 fill not found in the top 10":

| | Hotel DINOv3 | Plain DINOv3 | Plain DINOv2 |
| --- | --- | --- | --- |
| Low agreement predicts a miss | 0.60 | 0.61 | 0.62 |
| Larger mask area predicts a miss (baseline) | 0.52 | 0.54 | 0.50 |
| R@10 by agreement quartile, lowest to highest | 28.0, 37.2, 49.6, 49.2 | 6.4, 9.2, 10.0, 15.2 | 3.6, 4.8, 7.6, 9.2 |

**What it says:**
- **The seed hardly matters on average:** one fill's R@10 varies by only 0.5 point across seeds on the hotel encoder. The baselines author's single seed-0 numbers are representative.
- **But it matters for individual queries:** about 1 query in 10 is found with some seeds and missed with others (45.9% found by at least one fill, 36.4% by all five).
- **Averaging 5 fills helps a little, at 5× the FLUX cost:** +0.7 R@10 on the hotel encoder (not significant), +1.2 with mask-aware pooling (significant, small), +1.7 at R@100 (57.5 → 59.2). It closes 73% of the black-to-clean gap instead of 65%.
- **Disagreement between fills is a usable warning, better than the mask's size.** Queries whose fills disagree most are found far less often (28% vs about 49% in the top half on the hotel encoder), and agreement predicts a miss better than mask area does (AUROC 0.60 vs 0.52). It is modest on its own; it could tell an investigator when a result is unreliable.

## Plain DINOv2, all levels at a glance (s1-02)

R@10 in %, same 1,000 dev queries at every level. Share of patches touching the dilated hole: `low` 3%, `medium` 22%, `high` 38%.

| Query | Setting | `low` | `medium` | `high` |
| --- | --- | --- | --- | --- |
| Clean (`true_paste`) | [CLS] | 7.8 | 7.9 | 7.7 |
| Black-mask | [CLS] | 7.7 | 7.5 | 5.3 |
| White-mask | [CLS] | 7.7 | 7.6 | 5.2 |
| FLUX-filled | [CLS] | 7.6 | 7.1 | 6.2 |
| Black-mask | mask-aware pooling | 7.8 | 7.9 | **7.3** |
| Black-mask | visible-token encoding, pooled | 7.6 | 7.8 | **7.7** |

- **`low` and `medium`: nothing differs.** Every setting is within 0.8 points of every other, and no interval against black-mask [CLS] or FLUX [CLS] excludes zero. On plain DINOv2, a hole of up to about a fifth of the patches costs nothing measurable at R@10, so there is nothing for any method to recover.
- **`high` is the only level where the methods separate** (table below). FLUX's [CLS] is the lowest row at `medium` (7.1, −0.4 vs black, not significant), so FLUX never helps significantly at any level on this encoder.
- Per-query overlap at `high`: 891 of 1,000 queries are missed by black [CLS], FLUX [CLS] and pooled visible-token encoding alike (R@10). Pooled visible-token encoding finds 45 that FLUX misses; FLUX finds 25 that it misses. The two succeed on different queries, which suggests combining them.
- Example panels (not in git: they contain dataset photos) are made by [`show_examples.py`](../../experiments/stage1/show_examples.py) into `data/stage1/examples/`. In one, the hole hides the room's centre and the visible patches are mostly door frames; pooling them retrieves doorways, while FLUX extends a partly visible bed runner and finds the hotel at rank 1.

## Plain DINOv2: mask methods against FLUX, `high` occlusion (s1-02)

38% of patches touch the dilated hole. R@k in %; differences are paired bootstraps over the same 1,000 queries (10,000 resamples, 95%).

| Query | Setting | R@1 | R@10 | R@100 | R@10 vs black [CLS] | R@10 vs FLUX [CLS] |
| --- | --- | --- | --- | --- | --- | --- |
| Black-mask | [CLS] | 2.3 | 5.3 | 11.9 | — | −0.9 [−2.2, +0.3] |
| White-mask | [CLS] | 2.3 | 5.2 | 10.9 | −0.1 [−0.9, +0.8] | −1.0 [−2.3, +0.3] |
| FLUX-filled | [CLS] | 3.3 | 6.2 | 12.8 | +0.9 [−0.3, +2.2] | — |
| FLUX-filled | mask-aware pooling (real pixels only) | 3.7 | 6.2 | 13.6 | +0.9 [−0.7, +2.4] | +0.0 [−1.4, +1.4] |
| Black-mask | all-patch pooling | 3.6 | 6.2 | 13.5 | +0.9 [−0.6, +2.4] | +0.0 [−1.4, +1.5] |
| Black-mask | **mask-aware pooling** | 4.1 | 7.3 | 13.7 | **+2.0 [+0.4, +3.6]** | +1.1 [−0.4, +2.7] |
| Black-mask | visible-token encoding, [CLS] | 2.2 | 5.3 | 12.4 | +0.0 [−1.0, +1.0] | −0.9 [−2.3, +0.5] |
| Black-mask | **visible-token encoding, pooled** | 3.8 | 7.7 | 14.2 | **+2.4 [+0.8, +4.0]** | +1.5 [−0.2, +3.1] |
| Clean (`true_paste`) | [CLS] | 4.4 | 7.7 | 14.7 | +2.4 [+1.1, +3.7] | +1.5 [+0.5, +2.5] |

**What it says (plain DINOv2, `high`; superseded for the hotel encoder by s1-03):**
- **FLUX helps a little:** 5.3 → 6.2 R@10 over the black-mask query, not significant on 1,000 queries.
- **Using the mask helps more, without any inpainting:** mask-aware pooling (7.3) and pooled visible-token encoding (7.7) are significantly above the black-mask query and reach the clean query (7.7). Against FLUX they are ahead by 1.1 and 1.5 points, but the intervals include zero.
- **The idea that would have counted against "fix it in the model" did not happen:** FLUX is not above any mask method.
- **FLUX plus the mask adds nothing here:** pooling only the real pixels of a FLUX-filled query gives 6.2, below the same pooling on the black-mask query (7.3). The invented content seems to leak into the visible patches' features through attention more than a black region does. Visible-token encoding removes the hole before the encoder, so it gives the same result for every query type (a sanity check that holds: `true_paste` and black are identical at every level; white and FLUX differ by up to 0.2, because they change pixels right up to the dilated hole's edge and the bicubic resize to 336 leaks those into neighbouring patches).
- **[CLS] is the wrong readout when part of the photo is missing:** visible-token [CLS] gains nothing, while the average of the same visible patches gains 2.4.
- **Fill colour does not matter:** white ≈ black throughout.

**Caveats:**
- Plain DINOv2 without hotel training: R@10 below 8% everywhere. **It does not hold for the hotel-trained DINOv3** (s1-03 above), where FLUX is significantly ahead.
- 1,000 queries give intervals of about ±1.5 points at R@10. Adding `medium` and `low` did not help, because nothing differs there; the FLUX comparison at `high` needs more queries or a stronger encoder to be decisive.
- Photos are squashed to 336 × 336; squash vs pad is still open.
- Scoring ran on an A4000 in fp16; s1-01 (A100) gave black-mask [CLS] 5.4 and clean 7.8 for the same queries. The 0.1-point differences are rank ties flipping under fp16, not a change in method.
