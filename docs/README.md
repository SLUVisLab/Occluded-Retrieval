# Occluded-Retrieval

**Joint training of in-painting and retrieval for occluded image search.**

Image search often gets query photos where part of the scene is hidden: by a person, by an object, or by a region masked for privacy. The usual fix is two separate steps. A pre-trained in-painter fills the hole, then a retrieval model searches with the filled photo. The two are trained apart, so the in-painter learns to look realistic, not to be useful for search. When the hole is large, a diffusion in-painter can invent content (furniture that was never there, for example), which pulls the search toward the wrong match.

We train the in-painter and the retrieval model **together**, so the in-painter learns to fill holes in ways that keep retrieval accurate, and the retrieval model adapts to what the in-painter produces. Applications include hotel image search (Hotels-50K / TraffickCam) and privacy-preserving visual search.

## Starting point

Black, Keshavarz & Souvenir, *Evaluation of Image Inpainting for Classification and Retrieval* (WACV 2020), showed that filling the hole helps retrieval more than leaving it masked, and that reconstruction quality (PSNR/SSIM) is a poor guide to retrieval quality. We repeat that evaluation with current in-painters and encoders, then try to beat the best off-the-shelf pipeline.

## Baselines so far

Recall at 1 (R@1, %): the share of queries whose first result is from the correct hotel. Hotels-50K, 2,000 queries, 24,554 gallery photos, using the masks that come with the dataset. Large masks hide a median 27% of the photo; medium masks hide 14%. `clean` is the uncensored photo, the upper limit for any in-painter.

| encoder | mask | black mask | Telea | LaMa | MAT | SDXL | ObjectClear | FLUX.1 Fill | clean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpenCLIP-H | large | 0.9 | 1.9 | 4.4 | 3.5 | 5.0 | 6.3 | **8.8** | 10.4 |
| DINOv3-B (hotel-trained) | large | 20.2 | 21.6 | 22.8 | 19.6 | 22.8 | 26.1 | **29.4** | 32.3 |
| DINOv3-B (hotel-trained) | medium | 26.8 | 27.1 | 27.6 | 25.7 | 25.9 | 28.9 | **30.3** | 32.4 |

Full results, with CLIP-L, SigLIP2, generic DINOv3, R@10/R@100 and three more datasets (Stanford Online Products, Google Landmarks v2, COCO text-to-image), are in [`OVERVIEW.md`](OVERVIEW.md) and [`baselines.md`](baselines.md).

What the baselines show:

- **FLUX.1 Fill is the best in-painter** on Hotels-50K for every encoder at large masks, and ObjectClear is second. SDXL and MAT are sometimes worse than LaMa, so "diffusion" alone is no guarantee.
- **The encoder matters more than the in-painter.** Training DINOv3 on hotels raises clean R@1 from 7.0 to 32.3. No in-painter comes close to that gap.
- **The headroom left for in-painting is small.** With the hotel-trained encoder, FLUX already closes 76% of the gap between the black mask and the clean photo at large masks. That leaves 2.9 R@1 points, and the 95% confidence interval on a single R@1 near 30% with 2,000 queries is about ±2 points. Showing a gain will need paired significance tests, R@10 as well as R@1, or more queries.

## Plan

1. **Baselines** *(done, above)*: pre-trained in-painters × encoders × datasets.
2. **Bounds**: the black mask is the floor, `clean` is the ceiling, and the best in-painter per query is an oracle ceiling for "pick a better off-the-shelf in-painter".
3. **Encoder-only baseline**: train the retrieval model on masked photos with no in-painter, so the encoder learns to ignore the hole. Joint training has to beat this, or the in-painter adds cost for nothing.
4. **In-painter fine-tuning on synthetic masks**: paste masks onto clean photos to get pairs (masked photo, true photo) for free.
5. **Joint fine-tuning**: train the in-painter on a retrieval loss (the filled photo's embedding should match the clean photo's embedding and not other hotels'), plus a pixel term so the fill still looks like a room. Then unfreeze the encoder.

**Success** means beating the best pre-trained pipeline (currently FLUX.1 Fill + hotel-trained DINOv3) and the encoder-only baseline on held-out queries, with a significant difference.

## Evaluation protocol

- Splits: training queries, development queries (for tuning) and **held-out test queries**. Nobody tunes on the test queries.
- The test queries and the scoring code live outside the training environment (a separate eval server or a read-only container mount). The eval code is checked against a stored hash before any result is reported.
- Test results are computed once per finished method, not once per experiment, and we report every run, not just the best seed.

## Open questions

- **Joint training through a diffusion model is expensive.** FLUX.1 Fill has about 12B parameters, and backpropagating through many denoising steps is costly. Options: LoRA fine-tuning, backpropagating through only the last few steps, a distilled few-step model, or a feed-forward in-painter (LaMa or MAT) as the jointly trained model.
- **Does the encoder have to change?** If the encoder is fine-tuned, the whole gallery must be re-embedded. Fine-tuning only the in-painter keeps the gallery embeddings valid.
- **Will a retrieval-trained in-painter still look like a room?** Trained only on retrieval, it may learn to paint patterns the encoder likes rather than plausible scenes. The pixel term is there to guard against that, and the trade-off should be measured.

## References

- Black, Keshavarz, Souvenir. *Evaluation of Image Inpainting for Classification and Retrieval.* WACV 2020.
- Stylianou et al. *Hotels-50K: A Global Hotel Recognition Dataset.* AAAI 2019.
- Stylianou, Souvenir, Pless. *Visualizing Deep Similarity Networks.* WACV 2019. Its region search gives the same ranking as mask-aware pooling.
- Black, Stylianou, Pless, Souvenir. *Visualizing Paired Image Similarity in Transformer Networks.* WACV 2022.
- Stylianou, Souvenir, Pless. *TraffickCam: Explainable Image Matching For Sex Trafficking Investigations.* 2019.
- Xuan, Stylianou, Liu, Pless. *Hard Negative Examples are Hard, but Useful.* ECCV 2020. The retrieval loss used in training.
- Xuan, Stylianou, Pless. *Improved Embeddings with Easy Positive Triplet Mining.* WACV 2020.
- Liu, Xuan, Zhang, Stylianou, Pless. *Visualizing How Embeddings Generalize.* ICML 2019 workshop.
- Bhavanasi, Stylianou. *Hotel Recognition Using Object Ensembles.* AIPR 2023.
- Telea. *An Image Inpainting Technique Based on the Fast Marching Method.* 2004.
- Suvorov et al. *Resolution-robust Large Mask Inpainting with Fourier Convolutions* (LaMa). WACV 2022.
- Li et al. *MAT: Mask-Aware Transformer for Large Hole Image Inpainting.* CVPR 2022.
- Podell et al. *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis.* 2023.
- ObjectClear: object removal with its shadows and reflections. 2025.
- Black Forest Labs. *FLUX.1 Fill.* 2024.
- Radford et al. *CLIP.* ICML 2021 · OpenCLIP · Tschannen et al. *SigLIP 2.* 2025 · Siméoni et al. *DINOv3.* 2025.
