# Log

Newest first. Source is the `#tcam-inpainting` Slack channel unless noted.

## 2026-12-22

- **Q51, Q52 (jmacd867):** one reference row is added to the dev-2 list before any dev-2 number exists: the hole query with patch re-ranking and no fill, against the hole query. It is Q49's row 5 with the fill taken out, has no pass rule and counts for no headline row. On dev (`occl-mixed`, R@10, A100) it gave +1.03 at `medium` (1/3) and +1.60 at `high` (2/3). The pass rules stand as written in Q49. The row is in `experiments/stage3/score_dev2.py`; dev-2 is not scored.
- Q53 (jmacd867): one training-free check is added to the Q45 stop, several separate holes of the same total area, on dev, after dev-2 is scored. Design still open.

## 2026-12-21

- **Phase 1 finished** (9 runs, exit 0) and was scored (check-in C, `eval_phase1.py`). R@10, mean fill, mean over 3 seeds: held-out VOC-B `occl-mixed` 54.3, `occl-people` 54.3, `occl-rect` 54.3 (frozen 49.0); dev `high` 42.2 / 42.0 / 41.4 (frozen 36.1, FLUX + frozen 40.8). Details: [`experiments/stage3/README.md`](../experiments/stage3/README.md), Part 1, "Results".
- **Q33, Q34 (jmacd867):** phase 2 stays on `occl-mixed`; first a test with holes that are not person-shaped. Result: on VOC object outlines and DeepFill v2 free-form strokes every run still beats the frozen encoder, `mixed` ties `people`, `rect` is lowest. Shape variety in training buys nothing measurable.
- **jmacd867 posted a results summary** in the channel. **abby621 replied** that training on person-shaped occlusions is what the Hotels-50K paper did in 2019. Recorded: `occl` is that recipe (arXiv 1901.11397), a baseline; what is new here is the re-test on a 2025 encoder, query side only, against 2024 diffusion inpainting. Credit added to the READMEs and the spec.
- **Q36 (jmacd867):** fill confidence is learned from the final losses plus a direct target (how close each guess is to the true features).
- **Q40 (jmacd867):** phase 2 on hold; four training-free probes first (oracle fill, ignoring the hole, predicting when a fill helps, mask-aware re-ranking). Headroom from the saved ranks at dev `high`: a perfect fill adds at most +4.0 R@10; FLUX on the occlusion-trained encoder helps 42 queries and harms 39; the right hotel is in the top 100 for 57.9% of queries against 42.2% in the top 10. See [`specs/stage3.md`](specs/stage3.md).
- **Q40 probes ran** (training-free, dev, each gated on check-in C's ranks). At dev `high`, R@10, on `occl-mixed` (hole query 42.2, clean 46.2): a perfect feature fill gives +4.0 wherever it enters; ignoring the hole hurts the trained encoder; no signal predicts when a FLUX fill helps; the plain sum of the hole vector and FLUX fill vectors gains +1.7 (one fill) to +2.4 (five fills), and cheap fills gain nothing; patch re-ranking gains +1.6 query-side and as much on clean queries; query expansion hurts. Table: [`experiments/stage3/README.md`](../experiments/stage3/README.md), Part 2, "Results".
- **Q41, Q42 (jmacd867):** the 12 trained phase-2 runs are parked. Three follow-up checks on the hole + fill sum, no training: a prior-work search first, the sum at `low` and `medium`, and whether it adds up with patch re-ranking.
- **Q42 checks 2 and 3 ran.** The sum of the hole vector and one FLUX fill gains nothing at `low`, +0.6 R@10 at `medium` and +1.7 at `high`. With patch re-ranking it reaches +2.5 at `high` and +2.0 at `medium` over the hole query; the two overlap. The prior-work search (check 1) finished the same day; findings in [`literature/stage3-fill-fusion-prior-work.md`](literature/stage3-fill-fusion-prior-work.md): Black et al. (IJCV 2021) already compared inpainting with occlusion training on Hotels-50K, and the sum and several fills have close precedents (MoDE, DAR). Table: [`experiments/stage3/README.md`](../experiments/stage3/README.md), Part 2, "Results".
- **Read Black et al. (IJCV 2021) in full** (PDF supplied by jmacd867, kept out of git). On Hotels-50K it already compares inpainting with occlusion-augmented training, the 2019 silhouette recipe included, and finds inpainting ahead (top-10 at `high`: .033 against .025). It also finds that the occlusion shape used in training matters little there. So our stage-2 comparison and our phase-1 shape result are re-tests: the first with a different outcome on a 2025 encoder, the second with the same outcome. Credit added to the READMEs and the spec.
- **Q43 to Q45 (jmacd867):** test the hole + fill sum with cheap inpainters (Telea, LaMa); generate FLUX fills for dev-2 now and score dev-2 once, after the rows are fixed; then stop experiments and write stage 3 up as an update of Black et al. (IJCV 2021).
- **Q43 result (dev, RTX A4000, strict gate against a same-card reference; A100 rerun planned):** cheap inpainters do not give FLUX's gain on the occlusion-trained encoder. `occl-mixed`, `high`, R@10: hole + FLUX +1.8 (3/3), hole + Telea -0.1 (0/3), hole + LaMa +0.3 (0/3); Telea and LaMa alone -2.7 and -2.8 (3/3). Frozen encoder: all three sums gain (+6.1, +3.6, +1.7), the cheap ones less than FLUX. No cheap-inpainter row goes into the dev-2 list.
- **GPU type changes near-tie ranks:** the unchanged scripts on an RTX A4000 match their own A100 ranks in 97.0% to 98.8% of queries (shift of at most 4 positions, at most 2 hits in 1,000). Rank gates need a reference from the same GPU type; recall moves by at most 0.2 point.
- **Method-credit audit of Experiment 3:** added section 8 to `notes/literature/stage3-fill-fusion-prior-work.md` (who published each method first, 34 rows). Main gaps in the README: the teacher and student scheme with a fixed gallery (Huber et al., FG 2021; Budnik and Avrithis, arXiv 2006.16331), fill-then-search (Black et al., WACV 2020), Telea as their Fast Marching arm, and the split of the ignoring-the-hole credit between the WACV 2019 region search and Jain et al.
- **Q46 to Q48 (jmacd867):** scoring moves to the RTX A4000s with same-card rank gates while the A100s are in use; two training-free probes are added before the Q45 stop: fill reliance (the WACV 2019 region decomposition applied to filled queries) and the layer before the final linear layer (a re-test of Vo and Hays, arXiv 1803.03310, and of Liu et al., arXiv 1909.07464).
- **Q48 result (dev, RTX A4000):** searching with the 768-d input of the linear head is worse than the encoder's own 512-d vector: frozen encoder, R@10, clean -4.5 and -4.7, hole query -3.8 and -2.7, FLUX fill -3.6 and -3.1 (`medium`, `high`; all intervals exclude 0). A re-test of Vo and Hays (arXiv 1803.03310) and Liu et al. (arXiv 1909.07464) with the opposite outcome on this encoder.
- **Q47 result (dev, RTX A4000):** the per-patch split of a match score (region decomposition of Stylianou, Souvenir and Pless, WACV 2019) is exact here to within 1e-4. Filled patches get a share of the score equal to their share of the area (52% at `high`). Discounting them inside one image gives at most +1.1 at R@10 (1/3 seeds) against +1.8 for the hole + fill sum (3/3); adding only the filled patches' vector to the hole query gives +1.9 (3/3). Fill reliance as a selector signal is at chance on the trained encoders (AUROC 0.50).
- **Dev-2 FLUX fills started on the RTX A4000s (Q44, Q46):** FLUX.1 Fill does not fit on one 16 GB card with the dev settings, so its transformer is split across two cards (`FLUX_OFFLOAD=split2` in `run_flux_fill_dev2.py`); every setting is unchanged and the output is byte-identical to the one-card streaming method on six dev queries. A4000 fills are near-identical to the A100 fills of the same query and seed (mean absolute difference 0.47 of 255 inside the hole, against 7.55 between two seeds), not bit-identical. Streaming weights to four single cards gave no speed-up over one, because the four cards share one link to the CPU. Nothing on dev-2 is scored yet.
- **Q49, Q50 (jmacd867):** the dev-2 row list is accepted and fixed before any dev-2 number exists: five headline comparisons with their exact dev counterparts, the clean and FLUX-alone reference rows, and LaMa as secondary; Telea, fill reliance and the layer before the head are dropped. Dev-2 is scored on whichever GPU type is idle when the fills are done, after the same script passes its rank gate on dev on that type. `experiments/stage3/score_dev2.py` is written for this and refuses a second scoring; it has not run on a GPU, and dev-2 is not scored.

## 2026-12-20

- **Stage 2 merged** into `main` (PR #4), with the dev comparison against FLUX. Stage 3 continues on branch `stage3-design`.
- **Stage-3 design, round 1 (jmacd867):**
  - Q1: the main question is robustness to unseen occlusion shapes, with stage 2's fairness problems fixed in the same runs.
  - Q3: equal steps, 3 seeds, checkpoints picked on held-out hotels and reported on dev, timing against FLUX.
  - Q5: keep designing, but don't finalize the spec yet.
  - Q6: fill harm and fill help in every dev table.
  - Q7: retrieval-augmented feature inpainting with fill confidence, jmacd867's idea of discounting the guessed patches.
  - Q8: multi-guess inpainting as a secondary arm.
  - Q9: the occlusion-trained encoder as the base encoder.
  - Q10: a dev-2 split, scored once.
  - Q11, after an arXiv review and a full-text read of DFPC, FRT and NFR (occluded person re-ID already completes queries from gallery neighbours): the headline is the clean-photo-supervised feature fill with fill confidence, and retrieval augmentation is an input credited to them.
  - See [ADR 0004](../docs/adr/0004-stage-3-shape-robustness-and-retrieval-augmented-fill.md).
- **Stage-3 design, round 2 (jmacd867):**
  - Q12: mixed training shapes (silhouettes, COCO objects, brush strokes), and rectangles as a weak baseline.
  - Q13: VOC-A picks checkpoints; VOC-B and dev report.
  - Q14: a fill-colour test first; jmacd867's idea is a colour that hardly appears in hotel rooms, since the backend can repaint the hole.
  - Q15: 40k steps per run.
  - Q16: 4 GPUs by day, all 6 overnight and at weekends if idle (winter break).
  - Q17 to Q20: jmacd867's permanence idea. Portable objects masked first, a training-free portable test on dev, and a copy-paste clutter arm only if portables hurt.
- **Stage-3 design, round 3 (jmacd867):** Q21, phase 1 is `occl-mixed`, `occl-people` and `occl-rect` × 3 seeds. Q22, phase 2 is `fill`, `fill-conf`, `fill-conf-ret` and `dfpc-layer` on a frozen `occl-mixed` (Q23). Q24, order of work with check-ins A to D. Q25, spec agreed: [`specs/stage3.md`](specs/stage3.md).

## 2026-12-19

- Merged PR #2 and PR #3 (stage 0, clean-reference check, stage-1 dev results). Stage 2 continues on branch `stage2-design`.
- Real names replaced by GitHub usernames or role labels across the repo (it is public); local map in gitignored `data/people.env`.
- **Stage-2 design, round 1 (jmacd867):** skip the stage-1 gate and park text prompts (may run on dev later); main claim = match or beat FLUX + hotel encoder without inpainting; Hotels-50K's released training silhouettes (`people_crops`); hole filled with black or random colours/pixels in training; query side only, gallery frozen; loss = distillation to the clean vector + retrieval loss; select on the baselines author's held-out non-test hotels, dev only for the FLUX comparison; contribution = feature-space inpainting; required baselines = black-mask, FLUX, occlusion-trained encoder without the mask, plain mask token; no GPU-hour cap, within reason. See ADR 0001 update, ADR 0002 update, ADR 0003.
- **Stage-2 design, round 2 (jmacd867):** all recommendations accepted (Q11 to Q19): hole fill one third each black / random colour / noise; predicted features enter at block k ∈ {4, 8, 12} with the first k blocks on visible patches only; ~4-block predictor, encoder frozen; three-term loss (block-k patch features, clean vector, retrieval); silhouette placement rules; the baselines author's training data and preprocessing; matched baselines; compute rules (≤ 48 h per job, ≥ 2 GPUs free); text prompts drafted only. Spec: [`specs/stage2.md`](specs/stage2.md).
- **Round 3 (jmacd867):** a patch is hidden if any pixel is in the hole; order of work with two check-ins (pasted-silhouette grid before training, held-out results before dev); the 10 text prompts approved as drafted.
- **Stage 2 started (Claude, jmacd867 away until ~13:00 with "use your best judgement"):** training silhouettes downloaded; their training took 5.1 h (best at pass 13 of 16); silhouette sizing switched to area (approved with the check-in grid); held-out check made `high`-sized; all three methods smoke-tested; 4 runs of 5 h launched at 10:17 (occlusion-trained, mask-token, inpainting k = 8 and 12; k = 4 queued). Live status in the gitignored `data/stage2/STATUS.md`.
- Hotels-50K paper (Evaluation Protocol; Results > Models): test occlusions are MS-COCO person silhouettes, the largest up to 85% of image height; training silhouettes are released separately and do not overlap the test ones; the paper trained with silhouette masking (ablation: medium R@10 9.2 → 14.1).

## 2026-12-18 (overnight, Claude alone; jmacd867 approved the jobs)

- **s1-03:** The baselines author's hotel-trained DINOv3 on the dev split. At `high`, FLUX (40.9 R@10) is significantly ahead of mask-aware pooling (38.3) and visible-token encoding (36.5); black-mask 34.2, clean 44.5. This reverses the plain-DINOv2 picture; plain DINOv3 shows no difference either way, so it is the hotel training. Dev numbers match the baselines author's test numbers for clean and black-mask (R@1 32.0 / 20.7 vs 32.3 / 20.2).
- **s1-03b:** hiding a patch only when more than half of it is hole does not change that.
- **s1-05:** combining FLUX's and visible-token encoding's rankings per query gives no significant gain.
- **s1-04** (several FLUX fills per query; 4,000 extra fills, ~7.7 A100-hours): the seed barely changes average results (hotel encoder R@10 40.8 to 41.3) but flips about 1 query in 10; the mean of 5 fills adds +0.7 R@10 (+1.2 with mask-aware pooling); disagreement between fills predicts misses better than mask area (AUROC 0.60 vs 0.52).

## 2026-12-18 (afternoon)

- **Moved to gpu3** (2× A100 80GB, 4× RTX A4000). Stage 0 repeated there with identical results; data, weights and outputs now live in the repo's gitignored `data/` folder. The baselines author's project and his copy of the Hotels-50K test set are readable on gpu3 (paths in the gitignored `data/paths.env`, read by `experiments/local_paths.py`).
- **The WashU collaborator's message** (Slack): (1) fix the information loss inside the model rather than by editing the photo; the mask itself can be the steering signal, and inpainting adds a synthetic-to-real gap. He guessed modern inpainters help in easy settings because photos look newer. (2) Inpainting is uncertain: different fills of the same hole can disagree, and that uncertainty could inform the representation.
- **austin-carnahan, on production TraffickCam:** the backend receives the photo with the hidden region erased to white **plus a separate mask**. A custom inpainter built some years ago fills it, by default, and the filled photo is searched. Victim pixels never leave the investigator's browser. Investigators are believed to hide only victims; austin-carnahan suggested erasing clutter (clothes, luggage) might also focus results. No aggregate mask statistics exist (99% sure); worth asking the wider TCAM team.
- **jmacd867 showed the app's masking tools:** Select (click an object to hide it), Brush, crop, rotate, and brightness/contrast/saturation filters.
- **Checked "filled beats clean at low occlusion":** it is file compression, not inpainting ([`results/clean-reference-check.md`](results/clean-reference-check.md)). The baselines author had found the issue first and made `true_paste`. Across all levels, no composited fill beats the real pixels. The baselines author's 2026-12-11 daily update relays the WashU collaborator's idea as high-quality *filled regions* helping encoders trained on older data; that version is not supported, since no filled region beats the real pixels. jmacd867 asked the WashU collaborator to confirm. The same update records the WashU collaborator suggesting the test also be run with the ResNet50 that TraffickCam deploys.
- **Visible-token encoding checked on VOC mosaics:** works exactly, but no advantage over filling on plain DINOv2 ([`results/steervit-stage0.md`](results/steervit-stage0.md), step 4).
- **Decisions (jmacd867):**
  - Q1: add mask-aware pooling and visible-token encoding as rows in the stage-1 grid.
  - Q2: stage 2 trains a **mask-conditioned adapter** (no object labels needed), with text prompts as a second arm.
  - Q3: we test the WashU collaborator's "looks newer" idea ourselves (the baselines author is away until January). The CPU checks answer it for filled regions, which is the version the baselines author's 2026-12-11 update relays; whole-photo regeneration is untested and lower priority.
  - Q4: uncertainty across several FLUX fills per query becomes a stage 1.5 add-on on a dev subset.
  - D1 to D6: a **dev split** of 1,000 hotel-disjoint TraffickCam test images (one per hotel, seed 20261218, official masks), `true_paste` as the clean query, query types `true_paste`, black, white and FLUX (plus the production inpainter if available), built with the baselines author's pipeline code. Only an id-only manifest goes in git, because the repo is public.
- **s1-01** (dev, plain DINOv2, no prompt): at `high`, mask-aware pooling and pooled visible-token encoding nearly close the gap from the black-mask query to the clean query (R@10 5.4 → 7.3 / 7.7, clean 7.8). See `runs/steerable-vit/RUNS.md`.
- FLUX.1-Fill-dev weights downloaded to `data/models` (gated licence accepted by jmacd867).
- **s1-02** (dev, `high`): FLUX-filled [CLS] R@10 6.2 vs black-mask 5.3; mask-aware pooling 7.3 and pooled visible-token encoding 7.7 match or beat FLUX without inpainting (not significant on 1,000 queries); clean 7.7. [`results/steervit-stage1.md`](results/steervit-stage1.md).
- **s1-02, all levels:** dev FLUX fills done for `low` and `medium` (about 5.5 A100-hours for all 3,000). No setting differs at `low` or `medium`; only `high` separates. At `high`, pooled visible-token encoding and FLUX succeed on different queries (45 vs 25 queries only one of them finds; 891 of 1,000 missed by both and by black [CLS]). Example panels in `data/stage1/examples/` (not in git).
- Built the dev split: [`experiments/stage1/build_dev_split.py`](../experiments/stage1/build_dev_split.py). Its mask areas match the baselines author's 2,000 queries (median 1.0%, 14.0%, 26.4% vs 1.0%, 14.2%, 27.0%).

## 2026-12-18

- Design session for the steering study (jmacd867 with Claude). Decisions, recorded in [`status.md`](status.md) and [`plan.md`](plan.md):
  - steering means SteerViT text-prompt steering; mask-based methods are mask-aware pooling, kept as a comparison;
  - stage 1 on SteerViT's released DINOv2 adapter, stage 2 (our own DINOv3 adapter) only if stage 1 works;
  - one fixed prompt per run, applied to query and gallery alike;
  - the stage-1 grid is run by hand, not by an agent loop;
  - attention is measured from the last block's [CLS] row, heads averaged, as in SteerViT's Fig. 6;
  - never release dataset photos, or images made from them, to the general public.
- Checked: SteerViT code is public (github.com/manugaurdl/SteerViT). Adapter weights are on Hugging Face (JonaRuthardt/SteerViT) for DINOv2, MAE and SigLIP, but not DINOv3. The DINOv2-base adapter is research-only, and its config loads plain DINOv2 ViT-B/14 (no registers) at 336 px.
- Added [`GLOSSARY.md`](../GLOSSARY.md).

## 2026-12-17

- The baselines author posted the baselines (`OVERVIEW.md`, `baselines.md`). Copies are in [`results/`](results/). `baselines.md` is the file they showed the WashU collaborator during a visit to WashU.
- The baselines author added SOP and Landmarks (easier than hotels, "not much improvement"), and fine-tuned the DINO encoder on hotels with the inpainters unchanged: significant gap closing, as the WashU collaborator suspected. They read this as a stronger push toward the steerable ViT direction.
- abby621 agreed, and is still excited about training the inpainting and retrieval together, but wants the steerable ViT evaluated first as the more straightforward path.
- The baselines author will have limited time over winter and will look at this more once the semester starts.
- austin-carnahan agreed that idle abby-lambda GPUs can be used for training; he will use one himself at times.

## 2026-12-16

- `#tcam-inpainting` created by abby621. Team added. The WashU collaborator (MVRL, WashU) joined as an external mentor.

## 2026-12-08

- Repo scaffolding merged to `main` (PR #1): issue and PR templates, Dependabot, pre-commit with ruff, agent docs. Source: git history.
