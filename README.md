# Occluded-Retrieval

**Image retrieval when the query photo has a hole in it.**

Image search often receives query photos where part of the scene is hidden: by a person, by an object, or by a region masked for privacy. The usual fix has two separate steps. A pre-trained in-painter fills the hole, then a retrieval model searches with the filled photo. Because the two are trained apart, the in-painter learns to look realistic, not to help search. On large holes a diffusion in-painter can invent content that was never there, which pulls the search toward the wrong match.

This project asks how much in-painting can improve retrieval on occluded queries, and whether training the in-painter and the retrieval model **together** can beat the best off-the-shelf pipeline. The main application is hotel image search (Hotels-50K / TraffickCam), and the same setup applies to privacy-preserving visual search.

**Status (Dec 2026):** baselines are done and the next step is being chosen. There is no training code in this repo yet. See [`notes/status.md`](notes/status.md).

## What we know so far

Recall at 1 (R@1, %) on Hotels-50K: 2,000 queries against a 24,554-photo gallery, using the masks that ship with the dataset. A large mask hides a median 27% of the photo. `black mask` is the floor and `clean` (the unmasked photo) is the ceiling.

| encoder | black mask | LaMa | ObjectClear | FLUX.1 Fill | clean |
| --- | --- | --- | --- | --- | --- |
| OpenCLIP-H | 0.9 | 4.4 | 6.3 | **8.8** | 10.4 |
| DINOv3-B (hotel-trained) | 20.2 | 22.8 | 26.1 | **29.4** | 32.3 |

- **Filling the hole beats leaving it black**, and FLUX.1 Fill is the best in-painter on Hotels-50K at large masks for every encoder we tried.
- **The encoder matters more than the in-painter.** Training DINOv3 on hotels lifts clean R@1 from 7.0 to 32.3.
- **Little headroom is left for in-painting** once the encoder is trained on hotels: FLUX closes about 76% of the black-to-clean gap. The remaining 2.9 points are close to the ±2-point confidence interval at 2,000 queries.

Full tables for all encoders, mask sizes and datasets (Hotels-50K, Stanford Online Products, Google Landmarks v2, COCO) are in [`notes/results/`](notes/results/).

## Where this is going

1. **Next:** evaluate a steerable ViT encoder on occluded queries, the more straightforward path if it works.
2. **Then:** joint training of the in-painter and the retrieval model.

The reasoning, the full plan and the open questions are in [`notes/plan.md`](notes/plan.md).

## Repository layout

```
notes/      Project notes: status, plan, baseline results, discussion log
docs/       Repo conventions and agent docs
.github/    Issue and PR templates, Dependabot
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

## References

- Black, Keshavarz, Souvenir. *Evaluation of Image Inpainting for Classification and Retrieval.* WACV 2020. The study this project updates.
- Stylianou et al. *Hotels-50K: A Global Hotel Recognition Dataset.* AAAI 2019.
- In-painters compared: Telea (2004), LaMa (Suvorov et al., WACV 2022), MAT (Li et al., CVPR 2022), SDXL inpainting (Podell et al., 2023), ObjectClear (2025), FLUX.1 Fill (Black Forest Labs, 2024).
- Encoders compared: CLIP (Radford et al., ICML 2021) and OpenCLIP, SigLIP 2 (Tschannen et al., 2025), DINOv3 (Siméoni et al., 2025).

## License

[MIT](LICENSE)
