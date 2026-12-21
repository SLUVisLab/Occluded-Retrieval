# Stage 3: unseen occlusion shapes, and a confidence-weighted feature fill

_Status: **agreed**, 2026-12-20 (stage-3 design rounds 1 to 3, Q1 to Q25; jmacd867). Owner: jmacd867. Background in [ADR 0004](../../docs/adr/0004-stage-3-shape-robustness-and-retrieval-augmented-fill.md). Stage-2 results: [`experiments/stage2/README.md`](../../experiments/stage2/README.md). Terms follow [`GLOSSARY.md`](../../GLOSSARY.md)._

## Question

Does a query encoder trained on varied occlusion shapes keep its gain on **unseen shapes**? And on top of the best such encoder, does a **feature fill supervised by the clean photo, with fill confidence**, add anything? The guesser also reads the top-ranked gallery photos (retrieval augmentation, credited to occluded person re-ID: DFPC, FRT, NFR).

Starting point (stage 2, dev, `high`, black-mask query, R@10): frozen encoder 34.2; FLUX + frozen encoder 40.8; frozen-encoder guesser 37.1 to 37.4; occlusion-trained encoder 42.4. On VOC person outlines (held-out hotels), the occlusion-trained encoder's gain over the frozen encoder fell from +6.8 to +4.0.

## Decisions

| # | Decision |
| --- | --- |
| Q1 | Main question: shape robustness, with stage 2's fairness problems fixed in the same runs. |
| Q2, Q7 | Feature-space inpainting stays the contribution, as **retrieval-augmented feature inpainting** with **fill confidence**. A per-hidden-patch weight (0 = mask-aware pooling, 1 = full fill) that acts in pooling and in attention. Confidence comes from agreement among the retrieved gallery photos and among the guesses. **Query expansion** is a required baseline. |
| Q3 | Fairness: **equal steps, not equal time**; **3 seeds** per method (mean and spread); checkpoints picked on the held-out hotels, results reported on dev; **timing** per query against FLUX (6.5 to 6.8 s on an A100). |
| Q4 | Work on branch `stage3-design`, made from `main` after stage 2 merged (PR #4). |
| Q5 | Design went on before the dev numbers; the spec was finalized only after the full design (Q25). |
| Q6 | **Fill harm** and **fill help** in every dev table, for every filled query. For the feature guesser, also the cosine similarity between guessed and clean hidden-patch features. |
| Q8 | **Multi-guess inpainting** as a secondary arm: several output heads, each trained only when its guess is closest ("winner takes all"); disagreement flags uncertain queries and feeds fill confidence. |
| Q9 | Base encoder: the stage-3 **occlusion-trained encoder**, starting from its trained weights; every new row is compared with that encoder alone. The gallery keeps the frozen encoder's vectors. |
| Q10 | Build a **dev-2 split**, scored once for the final stage-3 table before test. |
| Q11 | Headline contribution: the **clean-photo-supervised feature fill with fill confidence** (the occlusion mask is known, and pasting gives a true target for the hidden patches). Retrieval augmentation is an input, credited to DFPC (2211.14742), FRT (2301.01879) and NFR (2105.07345). A **DFPC-style neighbour layer** is a required baseline, and **NFR's wrong-neighbour filter** is borrowed. Secondary: multi-guess inpainting and the unseen-shape study. Basis: the full-text read in [`literature/stage3-arxiv-review.md`](../literature/stage3-arxiv-review.md). |
| Q12 | Training shapes, mixed: 40% Hotels-50K training silhouettes, 30% COCO object masks (not people; the app's Select tool), 30% synthetic brush strokes (the app's Brush tool); area 0.5% to 50% as in stage 2. No COCO people, since they can't be shown to exclude the test silhouettes. **Rectangle random erasing** is a weak-shape baseline. Also investigate **permanence** (Q17 to Q20). |
| Q13 | Unseen shapes: checkpoints picked on held-out hotels with **VOC-A** holes (590 outlines); results reported on held-out hotels with **VOC-B** holes (600) and on dev with its official masks. No model trains on VOC. |
| Q14 | **Fill colour test first**, training-free on dev, and the stage-3 fill colour is picked from it. Candidates: white, black, the rarest colour in hotel photos (from a colour histogram), the photo's average colour. Decided mainly on the frozen encoder, which never trained on any fill. The stage-2 `occl` is shown as a check; it is biased toward the fills it trained on. Result and choice: Q29. |
| Q15 | **40,000 steps per run**, checked every 1,000 steps. |
| Q16 | GPUs (winter break, jmacd867): **4 at once by day** (both A100s plus two A4000s, 2 left free); **all 6 overnight and at weekends** if the other 2 are idle. Idle GPUs only, never preempt anyone, any job under 48 h. |
| Q17 | Permanence, from the LightWeightModelSelection definition (`fixed`, `semi_fixed`, `portable`): **portable objects first**. A semi-fixed discount comes later, per object type, kept only where it measurably helps: the gold standard marks beds, artwork and TVs `semi_fixed`, and those may be what identifies a room. |
| Q18 | Our own portable list: suitcase, bags and backpacks, laptop, phone, clothes, towels, bathrobe, shoes, toiletries, bottles, cups and glasses, food, alarm clock, power strip, papers. Masks from Grounding DINO + SAM (on the lab disk), run once over the dev queries and checked by eye on about 50 photos (check images stay in `data/`). Training photos later. |
| Q19 | **Portable test, training-free, alongside the colour test:** hide portable objects in dev queries on top of the person hole; frozen encoder and `occl`; report the share of queries with portables, R@10 with and without hiding, and the same on affected queries only. Query side only. |
| Q20 | **Only if Q19 shows portables hurt:** a copy-paste arm, pasting real cut-out objects (with pixels) onto clean training photos with the clean vector as target, so the encoder learns to ignore clutter. |
| Q21 | **Phase 1, encoders** (occlusion-trained, 40k steps, 3 seeds each): `occl-mixed` (the Q12 mix; the new base encoder), `occl-people` (training silhouettes only), `occl-rect` (rectangles only). 9 runs. No `occl-clean`: stage 2 settled it on dev (+5.2 [+3.3, +7.1]). |
| Q22 | **Phase 2, modules on `occl-mixed`** (one run per base seed, 3 each): `fill` (clean-photo-supervised guesser), `fill-conf` (+ fill confidence), `fill-conf-ret` (+ retrieval augmentation with NFR's wrong-neighbour filter), `dfpc-layer` (baseline). 12 runs. Untrained rows: query expansion, FLUX + frozen encoder. Multi-guess (Q8) afterwards, on the best of these. |
| Q23 | In phase 2 `occl-mixed` is **frozen**; only the module trains. A fine-tuned variant is a later experiment, if the modules plateau. |
| Q24 | Order of work and check-ins: see below. |
| Q25 | Spec agreed; build starts; nothing trains before check-in A. |
| Q26 | Check-in A: brush strokes thicker and denser (minimum width about 3% of the image side, mostly overlapping strokes that fill a region, about 15% thinner single strokes), since Brush is used to paint over a person. |
| Q27 | All 79 COCO object classes kept (only the outline is used), smoothed into blobs (Gaussian blur, then threshold). |
| Q28 | Stair-step edges on large COCO masks left as they are. |
| Q29 | Fill colour, from the pre-check (dev, R@10 vs white; frozen at `high`: mean +2.1 [+0.7, +3.6], rare violet RGB (159, 0, 255) −0.7, black −0.8; `occl` within ±0.6 for every fill): the **photo's mean colour** is the headline fill (the backend repaints the hole before encoding). Training fills are 1/5 each mean, white, black, random colour, noise. Every dev table also shows white (what the app sends) and black (stage 2). The fill only reaches encoders that see hole pixels, so it strengthens the baselines, not the guessers. Chosen on dev; dev-2 is the unbiased check. |
| Check-in A | Passed (jmacd867, 2026-12-20) after the Q26 and Q27 changes. Final stats over 10,000 photos: sources 40% silhouettes, 29% brush, 30% COCO; hidden area p10 / median / p90 0.8% / 4.6% / 25%; brush width at least 7 px (median 21); COCO smoothing keeps 99% of mask area. |
| Q30 | Portable pre-check v1 was too weak to decide Q20: detections in only 27 of 1,000 dev photos, with visible misses on the eyeball sheet and a photographer's shirt in a mirror read as "clothes". Rerun with one prompt per term, box threshold 0.25, people excluded, fills painted in memory. Q20 waits for the rerun. |
| Q31 | **Clutter arm parked.** Portable pre-check v2 (one prompt per term, threshold 0.25) flagged 96.5% of dev photos, a median 19% of each photo, mostly fixtures (vanities, headboards, mattresses): hiding them cost 3.4 to 7.9 R@10. Neither run measures portables; the side finding is that hiding fixtures hurts. A hand-labelled subset is the honest test if permanence returns. |
| Q32 | Phase 1 launched 2026-12-20 15:39 (jmacd867): 9 runs, GPUs 0 to 3 by day, GPUs 4 and 5 from 20:00 if idle. |
| Check-in C | Phase 1 done 2026-12-21 (9 runs, exit 0). R@10, mean fill, mean over 3 seeds: held-out VOC-B `mixed` 54.3, `people` 54.3, `rect` 54.3 (frozen 49.0); dev `high` 42.2 / 42.0 / 41.4 (frozen 36.1, FLUX + frozen 40.8). Every run beats the frozen encoder on every set and fill; against FLUX at dev `high`, +0.5 to +1.8 (mean fill; 1 of 9 intervals excludes zero). `mixed` ties `people`; both lead `rect` by 0.6 to 0.8 at dev `high` (mean fill, no seed overlap; 1.0 with white fill), less at `medium`, where the seeds overlap. Every evaluation hole so far is person-shaped. |
| Q33 | Phase 2 runs on `occl-mixed` as planned (Q22, Q23), after the Q34 test (jmacd867, 2026-12-21). |
| Q34 | Training-free test with holes that are not person-shaped, on the 500 held-out photos and all 9 phase-1 checkpoints: (a) non-person VOC object outlines from VOC-B images, (b) free-form brush strokes from a published generator, not ours. Reporting only, never selection (jmacd867, 2026-12-21). **Result** (`eval_shapes.py`, gate reproduced eval_phase1 exactly): (a) 1,857 outlines of the 19 non-person classes from VOC val images; (b) DeepFill v2 free-form strokes (arXiv 1806.03589, Algorithm 1), area 15% to 45%. R@10, mean fill, mean over 3 seeds: objects `mixed` 53.3, `people` 53.6, `rect` 53.1 (frozen 50.4); free-form 53.1 / 52.9 / 52.1 (frozen 48.0). Every run beats frozen on both banks (all intervals exclude zero). `mixed` ties `people` on non-person holes too (1 of 18 paired intervals excludes zero, not consistent across seeds); `rect` is lowest, most clearly on free-form (3 of 9 paired intervals against `mixed` exclude zero). Object holes are clipped smaller (median 18% of the frame) than free-form (26%), so compare within a bank. |
| Q36 | Fill confidence: one number c in [0, 1] per guessed patch, acting in attention (visible patches' attention to a guess scaled by c) and in the final average (a guess counts c times a visible patch). Learned from the final losses plus a direct target: how close each guess comes to the true clean-photo features (jmacd867, 2026-12-21: "most similar to teacher distillation in NLP"). |
| Q35, Q37 to Q39 | Phase-2 build details (where the guess enters, gallery neighbours, baselines, order of runs): proposed 2026-12-21, **on hold**. The Q40 probes reported the same day (Q35: no difference between blocks at dev `high`); what gets built next is not decided. |
| Q40 | Before phase 2 is built, four training-free probes on the phase-1 checkpoints (jmacd867, 2026-12-21): (1) an oracle fill at blocks 4, 8 and 12 (the true clean-photo features for the hidden patches); (2) ignoring the hole (mask-aware pooling, blocked attention); (3) whether a label-free signal predicts when a FLUX fill helps (5 fills per dev `high` query); (4) mask-aware patch-level re-ranking of the top 100, plus query expansion. Why, from the saved ranks at dev `high`, R@10: a perfect fill adds at most +4.0 (`occl-mixed` 42.2, its own clean 46.2); FLUX on stage 2's `occl` nets +0.3 (helps 42 queries, harms 39; per-query oracle 46.6 against about 43.5 for the same oracle over two trivial fills); the right hotel is in the top 100 for 57.9% of queries and in the top 10 for 42.2%. The top 5 neighbours hold the right hotel only for queries already inside R@10 (R@5 37.9), so the Q37 design can raise R@1 but hardly R@10. The probes are analysis on dev; anything built on them is confirmed on dev-2. **Result** (`probe_fill.py`, `probe_select.py`, `probe_rerank.py`, and a control `probe_blend.py`; each reproduced check-in C's ranks 100%; dev `high`, R@10, `occl-mixed`, mean of 3 seeds, hole query 42.2): (1) the oracle fill gives +4.0 after block 4, 8 or 12 alike (+1.6 at `medium`, +1.8 held-out), and +2.9 to +3.8 if the hidden patches are blocked before the insert; (2) leaving hole patches out of the average −0.5 (frozen encoder: +3.1), blocking them from attention −4.0 to −4.7; (3) no label-free signal predicts when a fill helps (AUROC 0.47 to 0.52), and every pre-set picking rule ends below the plain sum of the hole vector and the fill vectors, which gains +1.7 with one FLUX fill and +2.4 with five (all 3 seeds' intervals exclude zero); cheap fills summed the same way gain nothing; (4) patch re-ranking of the top 100 gains +1.6 with frozen gallery patches (+2.5 if the gallery is re-encoded, which is not query-side) and about as much on clean queries; query expansion loses 2.8 to 5.6. Table and reading: [`experiments/stage3/README.md`](../../experiments/stage3/README.md), section 6. |
| Credit | `occl` is the occlusion training of the Hotels-50K paper (AAAI 2019, arXiv 1901.11397), which also released the training silhouettes: a baseline, re-tested here on the hotel DINOv3 (DINOv3: August 2025), query side only, against FLUX.1 Fill (2024). Pointed out by abby621, 2026-12-21. Every update names it as such. |
| Rule | Every stage-3 query is the true_paste photo with the hole painted in memory, the same way for every fill and every method; the official JPEG black and white dev images are not used (their compression alone moved R@10 by about 1 point). Every table shows several fills, so no method wins on fill choice. |

Reference numbers behind Q6 (stage-2 dev, frozen encoder, FLUX against the black-mask query, top 10): fill harm 29 and fill help 95 queries of 1,000 at `high`; 33 and 39 at `medium`.

## Evaluation sets

| Set | Queries | Use |
| --- | --- | --- |
| Held-out hotels | 500 (611 usable) | Pick checkpoints only |
| Dev | 1,000 | Everyday comparisons |
| Dev-2 | about 838 | Scored once, for the final stage-3 table |
| Test | the baselines author's 2,000 | At most 3 scores, at the very end |

Dev-2 uses the dev recipe: one usable query per hotel, from the 877 gallery hotels that are neither test-query nor dev hotels (838 have a gallery photo from a different visit), a fixed seed, official masks, id-only manifest in git.

## Facts gathered during the design

- **Shape sources.**
  - COCO 2017 is on gpu3, with about 262k person and 597k other-object instances.
  - Hotels-50K's test silhouettes are cut from COCO people, but no record says which ones, so training on COCO person masks could not be shown to exclude them. COCO non-person object masks carry no such risk and stand in for the app's Select tool.
  - No brush-stroke mask generator exists yet.
  - The VOC person outlines split into two disjoint banks of 590 and 600 outlines (by VOC's own train/val image split).
- **No spare training hotels.** The 14,290 Hotels-50K hotels outside every split have no TraffickCam photos, and their photo folders on disk are empty.

## Order of work (Q24)

1. **Build**, no training: COCO-object and brush-stroke shape banks, the VOC-A / VOC-B split, the dev-2 split, Grounding DINO + SAM for portable masks. **Check-in A:** a grid of training photos with the mixed shapes pasted on, shown to jmacd867 before anything trains (written under `data/`, never committed).
2. **Pre-checks**, training-free on dev, may overlap with step 1: the fill-colour test (Q14) and the portable test (Q19). **Check-in B:** jmacd867 picks the fill colour and decides on the clutter arm (Q20).
3. **Phase 1:** the 9 encoder runs (Q21). **Check-in C:** held-out VOC-B and dev results before phase 2.
4. **Phase 2:** the 12 module runs and query expansion (Q22). **Check-in D:** dev results, then multi-guess.
5. **Final:** dev-2 scored once, then the write-up. Test only at the very end, and only if jmacd867 decides.

## Left to implementation (reported at check-ins)

- Number of retrieved gallery photos, how they enter the guesser, and how fill confidence is learned. Gallery patch features cost about 7.4 GB at 16-bit if stored (24,554 × 196 × 768 × 2 bytes); the alternative is re-encoding only the top N per query. Our gallery has about 7 photos per hotel, and FRT's neighbour gain shrank with fewer gallery images per identity.
- Brush-stroke generator parameters, and the COCO-object filter (minimum size, classes kept), shown in the check-in A grid.

## Parked

- A hotel-tuned pixel inpainter that continues the background without adding objects.
- A semi-fixed discount (Q17), per object type.
- The clutter arm (Q20, Q31) and permanence masking.
