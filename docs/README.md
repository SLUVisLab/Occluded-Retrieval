# Occluded-Retrieval

**Image retrieval when the query photo has part of the scene hidden.**

Image search often gets query photos where part of the scene is hidden: by a person, by an object, or by a region masked for privacy. The usual fix is two separate steps. A pre-trained inpainter fills the hidden region, then a retrieval model searches with the filled query. The two are trained apart, so the inpainter learns to look realistic, not to be useful for search. When much of the photo is hidden, a diffusion inpainter can invent content (furniture that was never there, for example), which pulls the search toward the wrong match.

The long-term goal is to train the inpainter and the retrieval model **together**, so the inpainter learns to fill hidden regions in ways that keep retrieval accurate, and the retrieval model adapts to what the inpainter produces. The work so far comes before that: stages 2 and 3 trained the query side, and stage 4 trains a small learned fill for one fixed encoder. Results are on the [front page](../README.md) and in [`notes/status.md`](../notes/status.md). Applications include hotel image search (Hotels-50K / TraffickCam) and privacy-preserving visual search.

## Starting point

Black, Keshavarz & Souvenir, *Evaluation of Image Inpainting for Classification and Retrieval* (WACV 2020), showed that filling the hidden region helps retrieval more than leaving it hidden, and that reconstruction quality (PSNR/SSIM) is a poor guide to retrieval quality. We repeat that evaluation with current inpainters and encoders, then try to beat the best off-the-shelf pipeline.

## Baselines so far

Recall at 1 (R@1, %): the share of queries whose first result is from the correct hotel. Hotels-50K, 2,000 queries, 24,554 gallery photos, using the occlusion masks that come with the dataset. At the `high` occlusion level they hide a median 27% of the photo, at `medium` 14%. `clean` is the clean query, the upper limit for any inpainter.

| encoder | occlusion level | black-mask query | Telea | LaMa | MAT | SDXL | ObjectClear | FLUX.1 Fill | clean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpenCLIP-H | `high` | 0.9 | 1.9 | 4.4 | 3.5 | 5.0 | 6.3 | **8.8** | 10.4 |
| DINOv3-B (hotel-trained) | `high` | 20.2 | 21.6 | 22.8 | 19.6 | 22.8 | 26.1 | **29.4** | 32.3 |
| DINOv3-B (hotel-trained) | `medium` | 26.8 | 27.1 | 27.6 | 25.7 | 25.9 | 28.9 | **30.3** | 32.4 |

Full results, with CLIP-L, SigLIP2, generic DINOv3, R@10/R@100 and three more datasets (Stanford Online Products, Google Landmarks v2, COCO text-to-image), are in [`notes/results/overview.md`](../notes/results/overview.md) and [`notes/results/hotels-50k-baselines.md`](../notes/results/hotels-50k-baselines.md).

What the baselines show:

- **FLUX.1 Fill is the best inpainter** on Hotels-50K for every encoder at `high`, and ObjectClear is second. SDXL and MAT are sometimes worse than LaMa, so "diffusion" alone is no guarantee.
- **The encoder matters more than the inpainter.** Training DINOv3 on hotels raises clean R@1 from 7.0 to 32.3. No inpainter comes close to that gap.
- **The headroom left for inpainting is small.** With the hotel-trained encoder, FLUX already closes 76% of the gap between the black-mask and the clean query at `high`. That leaves 2.9 R@1 points, and the 95% confidence interval on a single R@1 near 30% with 2,000 queries is about ±2 points. Showing a gain will need paired significance tests, R@10 as well as R@1, or more queries.

## Plan

1. **Baselines** *(done, above)*: pre-trained inpainters × encoders × datasets.
2. **Bounds**: the black-mask query is the floor, the clean query is the ceiling, and the best inpainter per query is an oracle ceiling for "pick a better off-the-shelf inpainter".
3. **Encoder-only baseline** *(done in stages 2 and 3)*: train the retrieval model on occluded photos with no inpainter, so the encoder learns to cope with the hidden region. Joint training has to beat this, or the inpainter adds cost for nothing.
4. **Inpainter fine-tuning on synthetic occlusion masks**: paste them onto clean photos to get pairs (occluded photo, clean photo) for free.
5. **Joint fine-tuning**: train the inpainter on a retrieval loss (the filled query's embedding should match the clean query's embedding and not other hotels'), plus a pixel term so the fill still looks like a room. Then unfreeze the encoder.

**Success** means beating the best pre-trained pipeline (currently FLUX.1 Fill + hotel-trained DINOv3) and the encoder-only baseline on held-out queries, with a significant difference.

## Evaluation protocol

- Splits: training queries, development queries (for tuning) and **held-out test queries**. Nobody tunes on the test queries.
- *Proposed, not yet set up:* the test queries and the scoring code live outside the training environment (a separate eval server or a read-only container mount), and the eval code is checked against a stored hash before any result is reported.
- Test results are computed once per finished method, not once per experiment, and we report every run, not just the best seed.

## Open questions

- **Joint training through a diffusion model is expensive.** FLUX.1 Fill has about 12B parameters, and backpropagating through many denoising steps is costly. Options: LoRA fine-tuning, backpropagating through only the last few steps, a distilled few-step model, or a feed-forward inpainter (LaMa or MAT) as the jointly trained model.
- **Does the encoder have to change?** If the gallery side is fine-tuned too, the whole gallery must be re-embedded. Fine-tuning only the inpainter, or only the query side as in stages 2 and 3, keeps the gallery embeddings valid.
- **Will a retrieval-trained inpainter still look like a room?** Trained only on retrieval, it may learn to paint patterns the encoder likes rather than plausible scenes. The pixel term is there to guard against that, and the trade-off should be measured.

## References

- Black, Keshavarz, Souvenir. *Evaluation of Image Inpainting for Classification and Retrieval.* WACV 2020.
- Black, Keshavarz, Souvenir. *Evaluation of Inpainting and Augmentation for Censored Image Queries.* IJCV 2021.
- Stylianou et al. *Hotels-50K: A Global Hotel Recognition Dataset.* AAAI 2019.
- Stylianou, Souvenir, Pless. *Visualizing Deep Similarity Networks.* WACV 2019. Its region search gives the same ranking as mask-aware pooling.
- Black, Stylianou, Pless, Souvenir. *Visualizing Paired Image Similarity in Transformer Networks.* WACV 2022.
- Stylianou, Norling-Ruggles, Souvenir, Pless. *Indexing Open Imagery to Create Tools to Fight Sex Trafficking.* AIPR 2015. [doi:10.1109/aipr.2015.7444535](https://doi.org/10.1109/aipr.2015.7444535). The start of TraffickCam: a prototype of the phone app, a hotel photo database and two baseline matching methods.
- Stylianou, Schreier, Souvenir, Pless. *TraffickCam: Crowdsourced and Computer Vision Based Approaches to Fighting Sex Trafficking.* AIPR 2017. [doi:10.1109/aipr.2017.8457947](https://doi.org/10.1109/aipr.2017.8457947). Describes the phone app and the search website.
- Stylianou, Souvenir, Pless. *TraffickCam: Explainable Image Matching For Sex Trafficking Investigations.* 2019.
- Xuan, Stylianou, Liu, Pless. *Hard Negative Examples are Hard, but Useful.* ECCV 2020. The retrieval loss used in training.
- Xuan, Stylianou, Pless. *Improved Embeddings with Easy Positive Triplet Mining.* WACV 2020.
- Liu, Xuan, Zhang, Stylianou, Pless. *Visualizing How Embeddings Generalize.* ICML 2019 workshop.
- Vo, Hays. *Generalization in Metric Learning: Should the Embedding Layer be the Embedding Layer?* WACV 2019.
- Williford, May, Byrne. *Explainable Face Recognition.* ECCV 2020.
- Bhavanasi, Stylianou. *Hotel Recognition Using Object Ensembles.* AIPR 2023.
- Black, Souvenir. *Fine-Grained Few-Shot Classification with Part Matching.* CVPR 2025 workshops.
- Messou. *Handling Invalid Pixels in Convolutional Neural Networks.* MS thesis, Virginia Tech, 2020.
- Huber, Boutros, Kirchbuchner, Damer. *Mask-invariant Face Recognition through Template-level Knowledge Distillation.* FG 2021. A frozen teacher sees the clean image, the student the masked one.
- Budnik, Avrithis. *Asymmetric Metric Learning for Knowledge Transfer.* 2020. Trains the query encoder against a fixed gallery encoder.
- Zhong et al. *Random Erasing Data Augmentation.* 2017.
- Singh, Lee. *Hide-and-Seek: Forcing a Network to be Meticulous for Weakly-supervised Object and Action Localization.* ICCV 2017.
- Sárándi, Linder, Arras, Leibe. *How Robust is 3D Human Pose Estimation to Occlusion?* IROS 2018 workshop.
- Lin et al. *Microsoft COCO: Common Objects in Context.* 2014.
- Everingham et al. *The Pascal Visual Object Classes (VOC) Challenge.* IJCV 2010.
- Hou et al. *Feature Completion for Occluded Person Re-Identification.* TPAMI 2021.
- Wang et al. *Feature Completion Transformer for Occluded Person Re-identification.* TMM.
- Assran et al. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA). ICCV 2023.
- Jain et al. *Missingness Bias in Model Debugging.* ICLR 2022.
- Covert, Kim, Lee. *Learning to Estimate Shapley Values with Vision Transformers.* ICLR 2023.
- Fan et al. *MoDE: Mixture of Diffusion Experts for Any Occluded Face Recognition.* 2025.
- Long et al. *Diffusion Augmented Retrieval: A Training-Free Approach to Interactive Text-to-Image Retrieval* (DAR). 2025.
- Kachuee et al. *Generative Imputation and Stochastic Prediction.* 2019.
- Long et al. *When Should Retrieval Trust Its Imagination? From Generated Visual Queries to Retrieval Utility.* 2026.
- Cronen-Townsend et al. *A Language Modeling Framework for Selective Query Expansion.*
- Huang, Chang. *Causality ≠ Decodability, and Vice Versa: Lessons from Interpreting Counting ViTs.* 2025.
- Izadi et al. *Causal Attribution via Activation Patching.* NeurIPS 2026.
- Chum et al. *Total Recall: Automatic Query Expansion with a Generative Feature Model for Object Retrieval.* ICCV 2007.
- Phan, Nguyen. *DeepFace-EMD: Re-ranking Using Patch-wise Earth Mover's Distance Improves Out-Of-Distribution Face Identification.* CVPR 2022.
- Khattab, Zaharia. *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT.* SIGIR 2020. The MaxSim score.
- Telea. *An Image Inpainting Technique Based on the Fast Marching Method.* 2004.
- Suvorov et al. *Resolution-robust Large Mask Inpainting with Fourier Convolutions* (LaMa). WACV 2022.
- Yu et al. *Free-Form Image Inpainting with Gated Convolution* (DeepFill v2). ICCV 2019.
- Li et al. *MAT: Mask-Aware Transformer for Large Hole Image Inpainting.* CVPR 2022.
- Podell et al. *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis.* 2023.
- ObjectClear: object removal with its shadows and reflections. 2025.
- Black Forest Labs. *FLUX.1 Fill.* 2024.
- Radford et al. *CLIP.* ICML 2021 · OpenCLIP · Tschannen et al. *SigLIP 2.* 2025 · Siméoni et al. *DINOv3.* 2025.
