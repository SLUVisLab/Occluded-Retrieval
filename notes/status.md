# Status

_Last updated: 2026-12-17_

## Done

- **Baselines across in-painters and encoders.** Pre-trained in-painters (Telea, LaMa, MAT, SDXL inpaint, ObjectClear, FLUX.1 Fill) were run on occluded queries and scored with CLIP-L, OpenCLIP-H, SigLIP2, DINOv3-B, and a hotel-trained DINOv3-B.
  - Datasets: Hotels-50K (photo to photo, 2,000 queries, 24,554 gallery photos), Stanford Online Products (60,502 gallery), Google Landmarks v2 (37,829 gallery), and COCO 1k (text to photo, gallery masked).
  - Masks: large (median 27% of the photo hidden) and medium (median 14%). Hotels-50K's own masks were pasted onto the other datasets.
  - Results: [`results/overview.md`](results/overview.md), [`results/hotels-50k-baselines.md`](results/hotels-50k-baselines.md).
- **Encoder fine-tuning check.** Gihwan fine-tuned the DINOv3 encoder on the hotels set with the in-painters unchanged and saw a significant gap closing, as Eric had suspected. This is the "hotel-trained DINOv3-B" row in the results.
- **Repo set up.** Issue and PR templates, Dependabot, pre-commit (ruff), agent docs.

## Findings

- FLUX.1 Fill is the best in-painter on Hotels-50K at large masks for every encoder tested. ObjectClear is second. SDXL and MAT are sometimes worse than LaMa.
- SOP and Landmarks are easier than hotels (R@1 is much higher), and FLUX or LaMa is best there. Gihwan's summary: they "weren't as difficult as the hotel set so there wasn't much improvement". Those tables use encoders without hotel training only.
- The encoder matters more than the in-painter: hotel training moves clean R@1 from 7.0 to 32.3.
- With the hotel-trained encoder, FLUX closes about 76% of the black-to-clean gap at large masks (20.2 → 29.4, ceiling 32.3). The remaining 2.9 R@1 points are near the ±2-point 95% interval for 2,000 queries, so showing a gain needs paired tests, R@10, or more queries.

## Decided

- **Evaluate a steerable ViT encoder first**, before jointly training the in-painter and the retrieval model. Gihwan said the fine-tuning result strengthens the case for the steerable ViT direction (previously discussed with Eric), and Abby agreed (Slack, 2026-12-17). Abby is still interested in training the in-painting and retrieval together afterwards, and sees the steerable ViT as the more straightforward path if it works.

## Next

- [ ] Write up what "steerable ViT" means for this project and how it will be evaluated on occluded queries (not yet written down anywhere in this repo).
- [ ] Open GitHub Issues for the next experiments and link them here.
- [ ] Decide whether the evaluation protocol in [`plan.md`](plan.md) is set up as described (held-out test queries, scoring code outside the training environment).
- [ ] Bring the evaluation and in-painting code into this repo, or point to where it lives.
- Gihwan has limited availability over winter and plans to look at this more extensively once the semester starts.

## People

- Gihwan Jung: ran the baselines.
- Abby Stylianou: created `#tcam-inpainting` and is advising.
- Eric (MVRL, WashU): mentoring the project; added to the channel 2026-12-16.
- Also in `#tcam-inpainting`: Austin Carnahan, Pranavi Kolouju, Nexhi Sula, Jimmy MacDonald.
