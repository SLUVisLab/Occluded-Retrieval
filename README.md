# Occluded-Retrieval

**Image retrieval when the query photo has part of the scene hidden.**

Image search often receives query photos where part of the scene is hidden: by a person, by an object, or by a region masked for privacy. The usual fix has two separate steps. A pre-trained inpainter fills the hidden region, then a retrieval model searches with the filled photo. Because the two are trained apart, the inpainter learns to look realistic, not to help search. On large regions a diffusion inpainter can invent content that was never there, which pulls the search toward the wrong match.

This project asks how much of the lost accuracy can be recovered, and how: by **inpainting** the hidden region, by **steering** the encoder toward what is still visible, or by training the inpainter and the retrieval model **together**. The main application is hotel image search (Hotels-50K / TraffickCam).

**Status (Dec 2026):** baselines are done. Next is a SteerViT steering study (see below). There is no experiment code in this repo yet. See [`notes/status.md`](notes/status.md). Terms are defined in [`GLOSSARY.md`](GLOSSARY.md).

## What we know so far

Recall at 1 (R@1, %) on Hotels-50K: 2,000 queries against a 24,554-photo gallery, at the dataset's `high` occlusion level (a median 27% of the photo hidden). The black-mask query is the floor and the clean query is the ceiling.

| encoder | black-mask query | LaMa | ObjectClear | FLUX.1 Fill | clean query |
| --- | --- | --- | --- | --- | --- |
| OpenCLIP-H | 0.9 | 4.4 | 6.3 | **8.8** | 10.4 |
| DINOv3-B (hotel-trained) | 20.2 | 22.8 | 26.1 | **29.4** | 32.3 |

- **Filling beats leaving it black**, and FLUX.1 Fill is the best inpainter on Hotels-50K at `high` occlusion for every encoder we tried.
- **The encoder matters more than the inpainter.** Training DINOv3 on hotels lifts clean-query R@1 from 7.0 to 32.3.
- **Little headroom is left for inpainting** once the encoder is trained on hotels: FLUX closes about 76% of the gap between the black-mask and clean queries. The remaining 2.9 points are close to the ±2-point confidence interval at 2,000 queries.

Full tables for all encoders, occlusion levels and datasets (Hotels-50K, Stanford Online Products, Google Landmarks v2, COCO) are in [`notes/results/`](notes/results/).

## Where this is going

1. **Now: steering with SteerViT.** SteerViT lets a text prompt decide what a frozen ViT's summary vector is about. Stage 1 uses the released DINOv2 adapter to test whether a prompt such as "headboard, carpet, wall art" moves the encoder's attention off the hidden region, and whether that helps retrieval. Stage 2, only if stage 1 works, trains our own adapter on the hotel-trained DINOv3.
2. **Later:** joint training of the inpainter and the retrieval model.

The plan, the reasoning and the open questions are in [`notes/plan.md`](notes/plan.md).

## Repository layout

```
GLOSSARY.md  Project vocabulary. Use these terms in code, notes and issues.
notes/       Project notes: status, plan, baseline results, discussion log
docs/        Repo conventions, agent docs, and decision records (docs/adr/)
.github/     Issue and PR templates, Dependabot
```

Code and experiment configs will be added as the project moves past baselines.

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
- Stylianou et al. *Hotels-50K: A Global Hotel Recognition Dataset.* AAAI 2019.
- Ruthardt, Gaur, Ramanan, Tapaswi, Asano. *Steerable Visual Representations* (SteerViT). ECCV 2026. [arXiv 2604.02327](https://arxiv.org/abs/2604.02327)
- Inpainters compared: Telea (2004), LaMa (Suvorov et al., WACV 2022), MAT (Li et al., CVPR 2022), SDXL inpainting (Podell et al., 2023), ObjectClear (2025), FLUX.1 Fill (Black Forest Labs, 2024).
- Encoders compared: CLIP (Radford et al., ICML 2021) and OpenCLIP, SigLIP 2 (Tschannen et al., 2025), DINOv2 (Oquab et al., 2023), DINOv3 (Siméoni et al., 2025).

## License

[MIT](LICENSE)
