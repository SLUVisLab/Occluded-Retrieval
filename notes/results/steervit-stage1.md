# Stage 1 results (in progress)

_Dev split only (1,000 hotel-disjoint queries, see [`specs/steervit-stage1.md`](../specs/steervit-stage1.md)). Gallery: Gihwan's 24,554 photos. Encoder: plain DINOv2 ViT-B/14 at 336 px, **no hotel training and no prompt yet**, so absolute numbers are low. Code: [`experiments/stage1/`](../../experiments/stage1/). Run log: [`runs/steerable-vit/RUNS.md`](../../runs/steerable-vit/RUNS.md). Raw outputs: `data/stage1/`._

## All levels at a glance (s1-02)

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

## Mask methods against FLUX, `high` occlusion (s1-02)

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

**What it says (plain DINOv2, `high`):**
- **FLUX helps a little:** 5.3 → 6.2 R@10 over the black-mask query, not significant on 1,000 queries.
- **Using the mask helps more, without any inpainting:** mask-aware pooling (7.3) and pooled visible-token encoding (7.7) are significantly above the black-mask query and reach the clean query (7.7). Against FLUX they are ahead by 1.1 and 1.5 points, but the intervals include zero.
- **The idea that would have counted against "fix it in the model" did not happen:** FLUX is not above any mask method.
- **FLUX plus the mask adds nothing here:** pooling only the real pixels of a FLUX-filled query gives 6.2, below the same pooling on the black-mask query (7.3). The invented content seems to leak into the visible patches' features through attention more than a black region does. Visible-token encoding removes the hole before the encoder, so it gives the same result for every query type (a sanity check that holds: `true_paste` and black are identical at every level; white and FLUX differ by up to 0.2, because they change pixels right up to the dilated hole's edge and the bicubic resize to 336 leaks those into neighbouring patches).
- **[CLS] is the wrong readout when part of the photo is missing:** visible-token [CLS] gains nothing, while the average of the same visible patches gains 2.4.
- **Fill colour does not matter:** white ≈ black throughout.

**Caveats:**
- Plain DINOv2 without hotel training: R@10 below 8% everywhere. Whether this holds for the hotel-trained DINOv3 (clean R@1 32.3 on test) is the obvious next check.
- 1,000 queries give intervals of about ±1.5 points at R@10. Adding `medium` and `low` did not help, because nothing differs there; the FLUX comparison at `high` needs more queries or a stronger encoder to be decisive.
- Photos are squashed to 336 × 336; squash vs pad is still open.
- Scoring ran on an A4000 in fp16; s1-01 (A100) gave black-mask [CLS] 5.4 and clean 7.8 for the same queries. The 0.1-point differences are rank ties flipping under fp16, not a change in method.
