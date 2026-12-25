# Occluded-Retrieval

**Image retrieval when the query photo has part of the scene hidden.**

Image search often receives query photos where part of the scene is hidden: by a person, by an object, or by a region masked for privacy. The usual fix has two separate steps. A pre-trained inpainter fills the hidden region, then a retrieval model searches with the filled photo. Because the two are trained apart, the inpainter learns to look realistic, not to help search. On large regions a diffusion inpainter can invent content that was never there, which pulls the search toward the wrong match.

This project asks how much of the lost accuracy can be recovered, and how: by **inpainting** the hidden region, by **steering** the encoder toward what is still visible, or by training the inpainter and the retrieval model **together**. The main application is hotel image search (Hotels-50K / TraffickCam).

**Status (Dec 2026):** baselines and stages 0 to 3 are done, with the code and one README per stage in [`experiments/`](experiments/). Stage 4, a small learned fill, is under way: two of its three planned versions have been scored, on dev only (see below). See [`notes/status.md`](notes/status.md). Terms are defined in [`GLOSSARY.md`](GLOSSARY.md).

## What we know so far

Recall at 1 (R@1, %) on Hotels-50K: 2,000 queries against a 24,554-photo gallery, at the dataset's `high` occlusion level (a median 27% of the photo hidden). The black-mask query is the floor and the clean query is the ceiling.

| encoder | black-mask query | LaMa | ObjectClear | FLUX.1 Fill | clean query |
| --- | --- | --- | --- | --- | --- |
| OpenCLIP-H | 0.9 | 4.4 | 6.3 | **8.8** | 10.4 |
| DINOv3-B (hotel-trained) | 20.2 | 22.8 | 26.1 | **29.4** | 32.3 |

- **Filling beats leaving it black**, and FLUX.1 Fill is the best inpainter on Hotels-50K at `high` occlusion for every encoder we tried.
- **The encoder matters more than the inpainter.** Training DINOv3 on hotels lifts clean-query R@1 from 7.0 to 32.3.
- **Little headroom is left for inpainting** once the encoder is trained on hotels: FLUX closes about 76% of the gap between the black-mask and clean queries. The remaining 2.9 points are close to the ±2-point confidence interval at 2,000 queries.

What each stage added. The stage results are R@10 at the `high` occlusion level unless stated, on a separate dev split of 1,000 hotel-disjoint queries, with paired 95% intervals in brackets. No stage has been scored on the 2,000 test queries. Stages 0 to 3 each have a README in [`experiments/`](experiments/); the stage-4 results are in its spec, [`notes/specs/stage4.md`](notes/specs/stage4.md).

- **Stage 0:** the SteerViT tools were checked on public data, and the paper's Fig. 6 was reproduced.
- **Stage 1:** training-free mask methods tie FLUX on plain encoders but lose to it on the hotel-trained encoder (s1-03: FLUX 40.9 vs mask-aware pooling 38.3 R@10 at `high`).
- **Stage 2, on dev:** the occlusion-trained encoder (the Hotels-50K paper's 2019 occlusion training, arXiv 1901.11397, re-run on the hotel DINOv3, query side only) matches FLUX at `high` (+1.6 [−0.2, +3.4] R@10) and beats it at `medium` (+2.3 [+0.9, +3.7]), with no pixel inpainting. Black et al. (IJCV 2021) made this comparison on Hotels-50K with a ResNet-18 and 2019-era inpainters and found inpainting ahead, so this is a re-test with a different outcome, not a new comparison. Feature-space inpainting does not: frozen, it is 3.4 to 3.7 below FLUX at `high` (−3.7 for `fi-k12`); fine-tuned, it is level with FLUX (−1.4 [−3.2, +0.4]) but below the occlusion-trained encoder. On unseen PASCAL VOC person shapes (held-out hotels), every trained model's gain over the frozen encoder falls, by 1.0 to 3.2 R@10 points (about half for most).
- **Stage 3:** the same occlusion training, with equal steps, 3 seeds and three mixes of occlusion-mask shapes. Its gain carries over to shapes no model trained on, and the shape used in training hardly matters, as Black et al. (IJCV 2021) had found. On dev it is again about level with FLUX at `high` (+0.5 to +1.8, significant in 1 of 9 runs). The main claims were then checked once on 838 new queries (dev-2), and six of seven held. There, averaged over the seeds, occlusion training gains +8.0 [+6.0, +10.1] over the frozen encoder. The **sum** of the mean-mask query (hidden region in the photo's mean color) and one FLUX fill gains another +2.1 [+0.9, +3.4], but is level with the fill alone. Adding a fill instead of replacing the photo has precedents (MoDE, arXiv 2505.04306; DAR, arXiv 2501.15379). Patch re-ranking on top of the sum did not hold at `medium` (+0.9 [−0.04, +1.9]). The planned feature-space inpainting runs are parked: on dev, even a perfect guess would add only 4.0 points.
- **Stage 4, under way, on dev only:** can a much smaller **learned fill**, made for one fixed encoder and free to look unnatural, do what FLUX does? The idea is abby621's; the nearest earlier work is GFIH (doi 10.1007/s13042-022-01723-3), for occluded faces. On the frozen encoder, one learned texture for all photos gains +2.8 [+1.0, +4.6] over the mean-mask query. A FLUX fill gains +4.7 [+2.6, +6.8] and is still ahead, by +1.9 [+0.2, +3.6]. Fills that adapt to the photo are not shown to beat that one texture. None of these fills, made for the frozen encoder, helps the occlusion-trained ones, and a fill made for those did not help them either (−0.6 [−1.3, +0.2]). One fill for all photos is a re-test (OVSeg, arXiv 2210.04150; Xu et al., arXiv 2112.14757). Nothing has been confirmed on new queries yet.

Full tables for all encoders, occlusion levels and datasets (Hotels-50K, Stanford Online Products, Google Landmarks v2, COCO) are in [`notes/results/`](notes/results/).

## Where this is going

1. **Done: stages 0 to 2.** Stage 0 checked the SteerViT tools. Stage 1 tested training-free use of the occlusion mask. Stage 2 trained query-side modules on the hotel-trained DINOv3 and compared them with FLUX. The stage-1 gate on stage 2 was dropped, and stage 2 became mask-conditioned ([ADR 0002](docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md), [ADR 0003](docs/adr/0003-feature-space-inpainting.md)). SteerViT text prompts are parked.
2. **Done: stage 3.** The results are above and in the [stage-3 README](experiments/stage3/README.md). A write-up as an update of Black et al. (IJCV 2021) comes next, with no further training. The trained feature fill of [ADR 0004](docs/adr/0004-stage-3-shape-robustness-and-retrieval-augmented-fill.md) is parked. Spec: [`notes/specs/stage3.md`](notes/specs/stage3.md).
3. **Now: stage 4, a learned fill.** Cheapest version first: one fill for every photo (rung 1), then a fill per photo (rung 2), then a small generator (rung 3). Rungs 1 and 2 are scored on dev; rung 3 is running and has no results yet. The designs of rungs 2 and 3 are provisional, and which queries will confirm the result is not decided. Spec: [`notes/specs/stage4.md`](notes/specs/stage4.md).
4. **Later:** joint training of the inpainter and the retrieval model.

The first plan, the reasoning and the open questions are in [`notes/plan.md`](notes/plan.md). Each stage's own plan is in [`notes/specs/`](notes/specs/).

## Repository layout

```
GLOSSARY.md   Project vocabulary. Use these terms in code, notes and issues.
notes/        Project notes: status, plan, baseline results, discussion log
experiments/  Experiment code, one README per stage: steervit_stage0, baseline_checks, stage1, stage2,
              stage3. stage4 has no README yet; its results are in notes/specs/stage4.md
runs/         The run log of stages 0 and 1
docs/         Repo conventions, agent docs, and decision records (docs/adr/)
docs/figures/ Credited example figures (docs/figures/stage0/CREDITS.md)
.github/      Issue and PR templates, Dependabot
```

## Contributing

- Work is tracked in [GitHub Issues](https://github.com/SLUVisLab/Occluded-Retrieval/issues). Triage labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`.
- Install the pre-commit hooks once per clone (ruff, whitespace and YAML checks, a guard against large files and private keys):

  ```bash
  pip install pre-commit
  pre-commit install
  ```

- Keep datasets and model weights out of git.
- **Never release dataset photos to the general public.** This covers Hotels-50K and TraffickCam photos and anything made from them: filled queries, attention heatmaps, example grids. Public demos (such as the SteerViT Hugging Face demo) take only public photos from outside the dataset. Government and university compute is fine.

## References

- Black, Keshavarz, Souvenir. *Evaluation of Image Inpainting for Classification and Retrieval.* WACV 2020. The study this project updates.
- Black, Keshavarz, Souvenir. *Evaluation of Inpainting and Augmentation for Censored Image Queries.* IJCV 2021. The journal version. It also compares inpainting with occlusion-augmented training on Hotels-50K (the 2019 person-silhouette recipe is one arm) and finds inpainting ahead. Our stage 2 and stage 3 re-test that comparison.
- Stylianou et al. *Hotels-50K: A Global Hotel Recognition Dataset.* AAAI 2019.
- Stylianou, Norling-Ruggles, Souvenir, Pless. *Indexing Open Imagery to Create Tools to Fight Sex Trafficking.* AIPR 2015. [doi:10.1109/aipr.2015.7444535](https://doi.org/10.1109/aipr.2015.7444535). The start of TraffickCam: a prototype of the phone app, a hotel photo database and two baseline matching methods.
- Stylianou, Schreier, Souvenir, Pless. *TraffickCam: Crowdsourced and Computer Vision Based Approaches to Fighting Sex Trafficking.* AIPR 2017. [doi:10.1109/aipr.2017.8457947](https://doi.org/10.1109/aipr.2017.8457947). Describes the phone app and the search website.
- Stylianou, Souvenir, Pless. *TraffickCam: Explainable Image Matching For Sex Trafficking Investigations.* AAAI Fall Symposium 2019. [arXiv 1910.03455](https://arxiv.org/abs/1910.03455)
- Ruthardt, Gaur, Ramanan, Tapaswi, Asano. *Steerable Visual Representations* (SteerViT). ECCV 2026. [arXiv 2604.02327](https://arxiv.org/abs/2604.02327)
- Inpainters compared: Telea (2004), LaMa (Suvorov et al., WACV 2022), MAT (Li et al., CVPR 2022), SDXL inpainting (Podell et al., 2023), ObjectClear (2025), FLUX.1 Fill (Black Forest Labs, 2024).
- Everingham, Van Gool, Williams, Winn, Zisserman. *The PASCAL Visual Object Classes (VOC) Challenge.* IJCV 2010. We use the VOC 2012 release for the stage-0 checks and the unseen-shape test.
- Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014. We use COCO 2017 photos under CC BY for the stage-0 figures; credits are in [`docs/figures/stage0/CREDITS.md`](docs/figures/stage0/CREDITS.md).
- Encoders compared: CLIP (Radford et al., ICML 2021) and OpenCLIP, SigLIP 2 (Tschannen et al., 2025), DINOv2 (Oquab et al., 2023), DINOv3 (Siméoni et al., 2025).

## License

[MIT](LICENSE)
