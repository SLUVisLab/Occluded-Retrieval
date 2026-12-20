# Status

_Last updated: 2026-12-20_

## Done

- **Baselines across inpainters and encoders.** Pre-trained inpainters (Telea, LaMa, MAT, SDXL inpaint, ObjectClear, FLUX.1 Fill) were run on occluded queries and scored with CLIP-L, OpenCLIP-H, SigLIP2, DINOv3-B, and a hotel-trained DINOv3-B.
  - Datasets: Hotels-50K (photo to photo, 2,000 queries, 24,554 gallery photos), Stanford Online Products (60,502 gallery), Google Landmarks v2 (37,829 gallery), and COCO 1k (text to photo, gallery occluded).
  - Occlusion levels: `high` (median 27% of the photo hidden) and `medium` (median 14%). Hotels-50K's own occlusion masks were pasted onto the other datasets.
  - Results: [`results/overview.md`](results/overview.md), [`results/hotels-50k-baselines.md`](results/hotels-50k-baselines.md).
- **Encoder fine-tuning check.** The baselines author fine-tuned the DINOv3 encoder on the hotels set with the inpainters unchanged and saw a significant gap closing, as the WashU collaborator had suspected. This is the "hotel-trained DINOv3-B" row in the results.
- **Repo set up.** Issue and PR templates, Dependabot, pre-commit (ruff), agent docs, [`GLOSSARY.md`](../GLOSSARY.md).
- **Steering study designed** (2026-12-18). See [`plan.md`](plan.md) and the decisions below.
- **Stage 0 done** on abby-lambda and repeated on gpu3: checkpoint verified, SteerViT Fig. 6 reproduced, visible-token encoding checked ([`results/steervit-stage0.md`](results/steervit-stage0.md)).
- **Clean-reference check** (CPU): "filled beats clean at low occlusion" is file compression ([`results/clean-reference-check.md`](results/clean-reference-check.md)).
- **Dev split built:** 1,000 hotel-disjoint queries ([`experiments/stage1/build_dev_split.py`](../experiments/stage1/build_dev_split.py)).

## Findings

- FLUX.1 Fill is the best inpainter on Hotels-50K at `high` occlusion for every encoder tested. ObjectClear is second. SDXL and MAT are sometimes worse than LaMa.
- SOP and Landmarks are easier than hotels (R@1 is much higher), and FLUX or LaMa is best there. The baselines author's summary: they "weren't as difficult as the hotel set so there wasn't much improvement". Those tables use encoders without hotel training only.
- **First stage-1 result (s1-01, dev, plain DINOv2, no prompt):** at `high`, averaging only the visible patches nearly closes the black-mask gap. R@10 goes from 5.4 (black-mask [CLS]) to 7.3 (mask-aware pooling) and 7.7 (visible-token encoding, pooled), against 7.8 for the clean query; both gains are significant. Visible-token [CLS] gains nothing, and white ≈ black. **Against FLUX (s1-02, `high`):** FLUX-filled [CLS] reaches 6.2, so both mask methods match or beat FLUX (+1.1 and +1.5, intervals include zero), and adding the mask to a FLUX-filled query does not help. At `low` and `medium` nothing differs (all settings within 0.8 R@10 points), so on plain DINOv2 the methods only separate at `high`. See [`results/steervit-stage1.md`](results/steervit-stage1.md).
- **On the hotel-trained DINOv3, FLUX beats the mask methods at `high` (s1-03, dev).** R@10: black-mask 34.2, FLUX 40.9, mask-aware pooling 38.3, visible-token encoding 36.5, clean 44.5; both mask methods are significantly below FLUX, whichever rule decides which patches are hidden. Plain DINOv2 and plain DINOv3 show no such difference, so hotel training is what makes the filled content useful. Without an inpainter, mask-aware pooling still recovers 40% of the gap. Combining FLUX's ranking with visible-token encoding's adds nothing significant (s1-05). Several FLUX fills per query (s1-04): averaging 5 adds about a point at 5× the cost; disagreement between fills flags queries likely to be missed better than mask size does. This points stage 2 at what the mask-conditioned adapter must beat: FLUX + the hotel encoder, not the black-mask query.
- **Stage 2, held-out hotels (500 queries, black occlusion mask covering 15% to 45%, R@10):** frozen encoder 49.2 with no fix, 52.2 on the FLUX-filled query, 54.6 clean. Trained on the hotel DINOv3 for 5 h each: feature-space inpainting on the frozen encoder `fi-k4` / `fi-k8` / `fi-k12` 52.8 / 52.0 / 52.8; `fi-ft-k8` (the inpainter plus a fine-tuned encoder) 54.6; `masktoken` 54.8; the occlusion-trained encoder `occl` 56.0; its clean-training control `occl-clean` 52.0. The three inpainters tie FLUX (+0.6, −0.2, +0.6; intervals include zero). `occl` beats `occl-clean` by +4.0 [+2.0, +6.0], so occlusion training, not extra fine-tuning, is most of the gain, and `occl` is +3.2 [+1.6, +5.0] above `fi-k12`. Giving the model the occlusion mask did not help in this comparison, but `occl` is 11× larger than the inpainters.
- **Stage 2, unseen shapes (the same 500 photos, occlusion masks from 1,190 PASCAL VOC person outlines):** every trained model's R@10 gain over the frozen encoder falls, by 1.0 to 3.2 points: `occl` +6.8 → +4.0 [+1.8, +6.4], `masktoken` +5.6 → +2.6, `fi-ft-k8` +5.4 → +2.8, `occl-clean` +2.8 → +1.8. The three inpainters are no longer significantly above the frozen encoder (`fi-k12` +3.6 → +1.2 [−1.0, +3.4]).
- **Stage 2, dev against FLUX (1,000 dev queries, `high`, black-mask query, R@10, run once on 2026-12-20, no checkpoint chosen on dev):** frozen black-mask 34.2, frozen on the FLUX fill 40.8, `occl` 42.4, `masktoken` 39.5, `fi-ft-k8` 39.4, `fi-k4` / `fi-k8` / `fi-k12` 37.4 / 37.3 / 37.1, `occl-clean` 37.2. Against FLUX: `occl` +1.6 [−0.2, +3.4] (level), `fi-ft-k8` −1.4 [−3.2, +0.4] and `masktoken` −1.3 [−3.1, +0.5] (level), the three inpainters −3.4 / −3.5 / −3.7 (significantly below). At `medium`, `occl` is +2.3 [+0.9, +3.7] above FLUX. So the main claim holds for the baselines, not for feature-space inpainting: `fi-k12` is −5.3 [−7.1, −3.6] and `fi-ft-k8` −3.0 [−4.6, −1.5] against `occl`. `occl` is +5.2 [+3.3, +7.1] over `occl-clean`. The hidden-patch models ignore the fill colour; `occl` loses 1.7 with a white hole, which is what the TraffickCam app shows.
- **Stage 2, open problems:** (1) *Shape overfitting:* training and held-out occlusion masks use the same 6,485 silhouettes, and the VOC test cannot separate memorised shapes from selection and noise (`occl-clean`'s gain also fell, 2.8 → 1.8). (2) *Unequal steps:* runs are matched on time, so the inpainters ran 23,544 to 29,616 steps on RTX A4000s and the baselines 53,484 to 56,934 on A100s. (3) *No repeat seeds:* each run is one seed. (4) *Optimistic held-out selection:* the 500 held-out queries and their occlusion masks both choose the checkpoint and produce the table; dev is the unselected check. (5) *No timing:* no run time against FLUX was logged.
- **No composited fill beats the real pixels**, at any level or encoder (405 paired comparisons). The low-occlusion "fill beats clean" result the WashU collaborator pointed to is file compression. The WashU collaborator's idea, as the baselines author's 2026-12-11 update relays it (high-quality filled regions help encoders trained on older data), is therefore not supported; awaiting the WashU collaborator's confirmation. Regenerating the *whole* photo is untested and lower priority.
- **Hotels-50K's original clean files are not a fair reference.** They are compressed differently from the occluded files, which shifts R@100 by up to 2.6 points for some encoders. Use `true_paste` (real pixels put back into the occluded file), as the baselines author's `headroom.md` does.
- **In production, the mask is known.** The TraffickCam backend receives the photo erased to white plus a separate mask, and fills it with a custom inpainter by default (austin-carnahan). Mask-based methods are therefore deployable, and that inpainter is the real baseline.
- On plain DINOv2, a filled hole barely changes the visible patches' features, and visible-token encoding gives no advantage over filling (VOC mosaics, 25% hidden).
- The encoder matters more than the inpainter: hotel training moves clean-query R@1 from 7.0 to 32.3.
- With the hotel-trained encoder, FLUX closes about 76% of the gap between the black-mask and clean queries at `high` occlusion (20.2 → 29.4, ceiling 32.3). The remaining 2.9 R@1 points are near the ±2-point 95% interval for 2,000 queries, so showing a gain needs paired tests, R@10, or more queries.

## Decided

- **Stage 2 starts now, text prompts parked** (2026-12-19). The stage-1 gate is dropped: plain-encoder results did not carry over to the hotel encoder. Stage 2 trains a query-side, mask-conditioned module on the hotel DINOv3 whose main claim is to match or beat FLUX without inpainting; the contribution is **feature-space inpainting**. Decisions in [ADR 0002](../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md) (update) and [ADR 0003](../docs/adr/0003-feature-space-inpainting.md). Text prompts may still run on dev as a side experiment.

- **Steering first.** Evaluate steering before jointly training the inpainter and the retrieval model. The baselines author said the fine-tuning result strengthens the case for it (previously discussed with the WashU collaborator), and abby621 agreed (Slack, 2026-12-17). abby621 is still interested in joint training afterwards.
- **Steering means SteerViT**: a text prompt changes what a frozen ViT's summary vector is about. **Mask-aware pooling and visible-token encoding are full rows in the stage-1 grid** (Q1, 2026-12-18), not side comparisons.
- **Stage 2 trains a mask-conditioned adapter** (Q2, 2026-12-18): the occlusion mask is an extra input, trained so the occluded query's vector lands near its clean query's. It needs no object labels. Text prompts are a second arm. See [ADR 0002](../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md).
- **Clean query = `true_paste`** for every Hotels-50K comparison.
- **Dev split** (D1 to D6, 2026-12-18): 1,000 TraffickCam test images from gallery hotels that none of the baselines author's 2,000 test queries belong to, one per hotel, seed 20261218, official masks. Query types: `true_paste`, black, white, FLUX, and the production inpainter if we can get it.
- **Later add-ons:** uncertainty across several FLUX fills per query (stage 1.5, Q4). Erasing clutter as well as victims is a possible later idea (austin-carnahan).
- **Two stages** (2026-12-18). Stage 1 uses SteerViT's released, research-only DINOv2 ViT-B/14 adapter. Stage 2 trains our own adapter on the hotel-trained DINOv3 (the stage-1 gate was dropped on 2026-12-19, see above). No SteerViT adapter exists for DINOv3. See [ADR 0001](../docs/adr/0001-steering-stage-1-on-dinov2.md).
- **Prompts are fixed for the whole dataset** and applied to query and gallery alike. At most about 10, chosen on dev, all reported.
- **Evaluation:** the Hotels-50K protocol. Training on any training-split photo, gallery photos included, is allowed. Training, tuning or model selection on test queries or their masks is not. Test is scored at most 3 times for the whole steering study, with a paired bootstrap against FLUX + the same encoder.
- **Compute:** gpu3 since 2026-12-18 (2× A100 80GB, 4× RTX A4000 16GB). Idle GPUs only, never preempt anyone, keep 2 GPUs free; long jobs go on the A4000s. No GPU-hour cap since 2026-12-19 (was 300); any single job finishes within 48 h, at most both A100s plus two A4000s at once, at least 2 GPUs always free. FLUX can run here, so we make the dev split's filled queries ourselves; the 2,000 test queries' fills come from the baselines author. (abby-lambda's 2080 Tis were used for stage 0.)
- **Data release:** never release dataset photos, or images made from them, to the general public. Government and university compute is fine.

## Next

- [x] Stage 2, per [`specs/stage2.md`](specs/stage2.md): done through the dev comparison against FLUX (2026-12-20). Trained and selected on held-out hotels, scored once on dev; test untouched. Write-up: [`experiments/stage2/README.md`](../experiments/stage2/README.md).
- [ ] Stage 3: being designed, nothing decided. Focus: robustness to occlusion shapes no model trained on, with fair runs (equal training steps, 3 seeds, checkpoints picked on held-out hotels and reported on dev, timing against FLUX).
- [x] Text prompts on dev (s1-06): the best prompt lifts every query about 5 R@10 points but doesn't fix the hole; see [`experiments/stage1/README.md`](../experiments/stage1/README.md).

- [x] Find the baselines author's evaluation code, split and filled queries on gpu3 (read-only to us; paths in `data/paths.env`).
- [x] Define dev and test: test = the baselines author's 2,000 queries; dev = 1,000 hotel-disjoint queries (built).
- [x] Update the stage-1 spec and ADR 0001 with Q1 to Q4, D1 to D6 and austin-carnahan's answers; ADR 0002 for the mask-conditioned stage 2.
- [x] The proposed stage-1 gate to stage 2 was dropped (ADR 0002); prompt texts were approved. Still open: squash vs pad, copying the baselines author's test set.
- [x] Make the dev split's `true_paste`, black and white queries; FLUX weights downloaded (none existed on gpu3).
- [x] Dev FLUX fills for `high`; compared against the mask methods (s1-02).
- [x] Dev FLUX fills for `medium` and `low`; all levels scored (s1-02): no differences at `low` or `medium`.
- [x] Combine FLUX and visible-token rankings per query (s1-05): no significant gain.
- [x] Repeat the mask-method comparison with the hotel-trained DINOv3 (s1-03): FLUX wins at `high`.
- [x] Several FLUX fills per query (s1-04, stage 1.5): averaging 5 fills adds about a point; disagreement between fills flags likely misses (AUROC 0.60, better than mask area).
- [x] Ask the WashU collaborator what he meant by "look newer" (jmacd867, 2026-12-18; awaiting reply).
- [ ] Maybe: add the ResNet50 TraffickCam deploys as an encoder (the WashU collaborator's suggestion, relayed in the baselines author's 2026-12-11 update).
- [ ] Ask austin-carnahan which model the production inpainter is and whether we can run it.
- [ ] Maybe: ask the TCAM team whether mask statistics could be collected (area, Select vs Brush, how often a mask is used). Summary numbers only.
- [x] Turn the team's object list into the generic and descriptive prompts.
- [x] Stage 0 steps 1-2: checkpoint verified on a 2080 Ti and SteerViT Fig. 6 reproduced ([`results/steervit-stage0.md`](results/steervit-stage0.md)).
- [ ] Stage 0 step 3: occluded-room testbed on ADE20K + COCO silhouettes. (Possibly unnecessary now that the hotel dev split exists; decide before running.)
- [x] Run the SteerViT stage-1 grid ([`specs/steervit-stage1.md`](specs/steervit-stage1.md)): s1-01 to s1-06.
- The baselines author has limited availability over winter and plans to look at this more extensively once the semester starts.

## People

- The baselines author: ran the baselines.
- abby621: created `#tcam-inpainting` and is advising.
- The WashU collaborator (MVRL, WashU PhD student; works with abby621 on vision-language alignment and retrieval): mentoring the project; added to the channel 2026-12-16.
- austin-carnahan: runs abby-lambda; knows the production TraffickCam pipeline.
- Also in `#tcam-inpainting`: PranaviKolouju, nexhis, jmacd867.
