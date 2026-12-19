# Status

_Last updated: 2026-12-18_

## Done

- **Baselines across inpainters and encoders.** Pre-trained inpainters (Telea, LaMa, MAT, SDXL inpaint, ObjectClear, FLUX.1 Fill) were run on occluded queries and scored with CLIP-L, OpenCLIP-H, SigLIP2, DINOv3-B, and a hotel-trained DINOv3-B.
  - Datasets: Hotels-50K (photo to photo, 2,000 queries, 24,554 gallery photos), Stanford Online Products (60,502 gallery), Google Landmarks v2 (37,829 gallery), and COCO 1k (text to photo, gallery occluded).
  - Occlusion levels: `high` (median 27% of the photo hidden) and `medium` (median 14%). Hotels-50K's own occlusion masks were pasted onto the other datasets.
  - Results: [`results/overview.md`](results/overview.md), [`results/hotels-50k-baselines.md`](results/hotels-50k-baselines.md).
- **Encoder fine-tuning check.** The baselines author fine-tuned the DINOv3 encoder on the hotels set with the inpainters unchanged and saw a significant gap closing, as the WashU collaborator had suspected. This is the "hotel-trained DINOv3-B" row in the results.
- **Repo set up.** Issue and PR templates, Dependabot, pre-commit (ruff), agent docs, [`GLOSSARY.md`](../GLOSSARY.md).
- **Steering study designed** (2026-12-18). See [`plan.md`](plan.md) and the decisions below.

## Findings

- FLUX.1 Fill is the best inpainter on Hotels-50K at `high` occlusion for every encoder tested. ObjectClear is second. SDXL and MAT are sometimes worse than LaMa.
- SOP and Landmarks are easier than hotels (R@1 is much higher), and FLUX or LaMa is best there. The baselines author's summary: they "weren't as difficult as the hotel set so there wasn't much improvement". Those tables use encoders without hotel training only.
- The encoder matters more than the inpainter: hotel training moves clean-query R@1 from 7.0 to 32.3.
- With the hotel-trained encoder, FLUX closes about 76% of the gap between the black-mask and clean queries at `high` occlusion (20.2 → 29.4, ceiling 32.3). The remaining 2.9 R@1 points are near the ±2-point 95% interval for 2,000 queries, so showing a gain needs paired tests, R@10, or more queries.

## Decided

- **Steering first.** Evaluate steering before jointly training the inpainter and the retrieval model. The baselines author said the fine-tuning result strengthens the case for it (previously discussed with the WashU collaborator), and abby621 agreed (Slack, 2026-12-17). abby621 is still interested in joint training afterwards.
- **Steering means SteerViT**: a text prompt changes what a frozen ViT's summary vector is about. Mask-based alternatives are called mask-aware pooling and are kept as a comparison.
- **Two stages** (2026-12-18). Stage 1 uses SteerViT's released, research-only DINOv2 ViT-B/14 adapter. Stage 2 trains our own adapter on the hotel-trained DINOv3, only if stage 1 shows prompts move attention off the occluded region. No SteerViT adapter exists for DINOv3. Recorded as ADR 0001 on the `steervit-stage1-spec` branch.
- **Prompts are fixed for the whole dataset** and applied to query and gallery alike. At most about 10, chosen on dev, all reported.
- **Evaluation:** the Hotels-50K protocol. Training on any training-split photo, gallery photos included, is allowed. Training, tuning or model selection on test queries or their masks is not. Test is scored at most 3 times for the whole steering study, with a paired bootstrap against FLUX + the same encoder.
- **Compute:** abby-lambda's 4× RTX 2080 Ti (11 GB, fp16 or fp32, no bf16). Idle GPUs only, never preempt anyone, keep one free when austin-carnahan needs it (agreed with austin-carnahan, 2026-12-17). Cap: 300 GPU-hours, reviewed when spent. FLUX cannot practically run here, so filled queries come precomputed from the baselines author.
- **Data release:** never release dataset photos, or images made from them, to the general public. Government and university compute is fine.

## Next

- [ ] Get the baselines author's evaluation code and precomputed filled queries into this project; download Hotels-50K to `/data/datasets/hotels50k`; re-run the baselines to check they match. (In progress, jmacd867.)
- [ ] Get the exact query and gallery split, and define dev and test. (Waiting on the baselines author.)
- [ ] Turn the team's object list into the generic and descriptive prompts.
- [ ] Run the SteerViT stage-1 grid by hand (spec on the `steervit-stage1-spec` branch).
- The baselines author has limited availability over winter and plans to look at this more extensively once the semester starts.

## People

- The baselines author: ran the baselines.
- abby621: created `#tcam-inpainting` and is advising.
- The WashU collaborator (MVRL, WashU): mentoring the project; added to the channel 2026-12-16.
- austin-carnahan: runs abby-lambda; shares its GPUs.
- Also in `#tcam-inpainting`: PranaviKolouju, nexhis, jmacd867.
