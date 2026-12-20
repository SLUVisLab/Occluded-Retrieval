# Stage 3: unseen occlusion shapes, and a retrieval-augmented feature guesser

_Status: **draft, not final** (round 1 of the stage-3 design, 2026-12-20; jmacd867 asked that the spec not be finalized before more rounds). Background in [ADR 0004](../../docs/adr/0004-stage-3-shape-robustness-and-retrieval-augmented-fill.md). Stage-2 results: [`experiments/stage2/README.md`](../../experiments/stage2/README.md). Terms follow [`GLOSSARY.md`](../../GLOSSARY.md)._

## Question

Does a query encoder trained on varied occlusion shapes keep its gain on **unseen shapes**? And on top of the best such encoder, does **retrieval-augmented feature inpainting** with **fill confidence** add anything?

Starting point (stage 2, dev, `high`, black-mask query, R@10): frozen encoder 34.2; FLUX + frozen encoder 40.8; frozen-encoder guesser 37.1 to 37.4; occlusion-trained encoder 42.4. On VOC person outlines (held-out hotels), the occlusion-trained encoder's gain over the frozen encoder fell from +6.8 to +4.0.

## Decided (round 1)

| # | Decision |
| --- | --- |
| Q1 | Main question: shape robustness, with stage 2's fairness problems fixed in the same runs. |
| Q2, Q7 | Feature-space inpainting stays the contribution, as **retrieval-augmented feature inpainting** with **fill confidence**. A per-hidden-patch weight (0 = mask-aware pooling, 1 = full fill) that acts in pooling and in attention. Confidence comes from agreement among the retrieved gallery photos and among the guesses. **Query expansion** is a required baseline. |
| Q3 | Fairness: **equal steps, not equal time**; **3 seeds** per method (mean and spread); checkpoints picked on the held-out hotels, results reported on dev; **timing** per query against FLUX (6.5 to 6.8 s on an A100). |
| Q4 | Work on branch `stage3-design`, made from `main` after stage 2 merged (PR #4). |
| Q5 | Keep designing; do not finalize this spec yet. |
| Q6 | **Fill harm** and **fill help** in every dev table, for every filled query. For the feature guesser, also the cosine similarity between guessed and clean hidden-patch features. |
| Q8 | **Multi-guess inpainting** as a secondary arm: several output heads, each trained only when its guess is closest ("winner takes all"); disagreement flags uncertain queries and feeds fill confidence. |
| Q9 | Base encoder: the stage-3 **occlusion-trained encoder**, starting from its trained weights; every new row is compared with that encoder alone. The gallery keeps the frozen encoder's vectors. |
| Q10 | Build a **dev-2 split**, scored once for the final stage-3 table before test. |

Reference numbers behind Q6 (stage-2 dev, frozen encoder, FLUX against the black-mask query, top 10): fill harm 29 and fill help 95 queries of 1,000 at `high`; 33 and 39 at `medium`.

## Evaluation sets

| Set | Queries | Use |
| --- | --- | --- |
| Held-out hotels | 500 (611 usable) | Pick checkpoints only |
| Dev | 1,000 | Everyday comparisons |
| Dev-2 | about 838 | Scored once, for the final stage-3 table |
| Test | the baselines author's 2,000 | At most 3 scores, at the very end |

Dev-2 uses the dev recipe: one usable query per hotel, from the 877 gallery hotels that are neither test-query nor dev hotels (838 have a gallery photo from a different visit), a fixed seed, official masks, id-only manifest in git.

## Facts gathered for later rounds

- **Shape sources.**
  - COCO 2017 is on gpu3, with about 262k person and 597k other-object instances.
  - Hotels-50K's test silhouettes are cut from COCO people, but no record says which ones, so training on COCO person masks could not be shown to exclude them. COCO non-person object masks carry no such risk and stand in for the app's Select tool.
  - No brush-stroke mask generator exists yet.
  - The VOC person outlines split into two disjoint banks of 590 and 600 outlines (by VOC's own train/val image split).
- **No spare training hotels.** The 14,290 Hotels-50K hotels outside every split have no TraffickCam photos, and their photo folders on disk are empty.

## Open (next rounds)

- Training shape bank(s): which sources, in what mix; which unseen-shape banks pick checkpoints and which report.
- Fill colour: the app sends white holes, and the occlusion-trained encoder lost 1.7 R@10 on white at `high` on dev.
- Number of retrieved gallery photos, how they enter the guesser, and how fill confidence is learned.
- Step budget, GPUs, order of work and check-ins.
- Later arm, not decided: a hotel-tuned pixel inpainter that continues the background without adding objects.
