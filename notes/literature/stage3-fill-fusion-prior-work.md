# Stage 3 prior-work search: fill fusion, several fills, selectors, re-ranking

*2026-12-21. Scope: who already did what the stage-3 training-free probes found (findings 1 to 7 below), starting with the Hotels-50K line of work. This extends [`stage3-arxiv-review.md`](stage3-arxiv-review.md) and does not repeat it. The search was done in two passes on the same day; the second pass ran the searches the first one left open. What is still unchecked is in section 5 and section 6. How each paper was checked is in the `Read` column: **full** = full text opened and read end to end; **part** = full text opened, searched by keyword, and the named sections read; **abs** = abstract page only; **fetch** = page read through a summarising fetch tool, so wording is a paraphrase unless a quote was checked against the page text. "Not found" below never means "new": it means not found in the searches listed.*

Terms used here. **Hole vector**: the vector of the occluded query with the occlusion mask painted a flat colour, from the occlusion-trained encoder. **Fill vector**: the vector of the filled query (FLUX.1 Fill). Other terms follow the glossary.

The findings checked (dev split, 1,000 queries, occlusion level `high`, Recall@10; hole vector 42.2, clean query 46.2):

1. Add, don't replace: fill vector alone +0.6; normalised sum of hole vector and fill vector +1.7.
2. Several fills: mean of five FLUX fill vectors added to the hole vector +2.4; cheap non-generative fills add nothing.
3. No selector: no label-free signal predicts when the filled query retrieves better (AUROC about 0.5).
4. Ignoring the hole: mask-aware pooling helps the frozen encoder (+3.1), does nothing for the occlusion-trained encoder; blocking occluded tokens in attention hurts it (−4 to −5).
5. Oracle ceiling: true tokens at the occluded positions give the full clean score at block 4, 8 or 12.
6. Query expansion hurts (−3 to −6) when top-1 is right about 28% of the time.
7. Late-interaction re-ranking of the top 100 gains about +1.6, and as much on clean queries.

Added after the first pass, for context: the sum in finding 1 gains nothing at small occlusions, +0.6 at medium and +1.7 at large. Combined with patch re-ranking it reaches +2.5.

## 1. Verdicts

A precedent that was found and read is firm. A "not found" part is never firm: it covers only the searches in the log. Each verdict below says which kind it is.

**Finding 1, add don't replace: `close precedent` (firm).**
- *Fill, then search* is published in the Hotels-50K line itself. Black et al., 2020 (WACV) filled the Hotels-50K person-shaped masks with eight inpainters and searched with the filled query. On an encoder not trained with occlusions, top-10 went from .225 (masked) to .270 (DF-Net), with .300 for the clean query (Table 3). This is firm.
- *Inpainting versus occlusion training* on Hotels-50K is Black et al., 2021 (IJCV), now read in full. Inpainted queries go only to the baseline encoder and masked queries only to the occlusion-trained encoders. The two routes are never combined. At `high`, top-10 is .015 masked, .025 with human-shaped occlusion training (the 2019 recipe), .028 with the best augmentation, .033 with the best inpainter, .072 clean (Table 5). This is firm.
- *Fill adds little once the encoder is trained on occlusions* has a close precedent in faces. Borges et al., 2021 (2109.09083) tested inpainted inputs on a regular and on an occlusion-robust (CutMix-trained) classifier. For the robust one: "the inpainting did worsen the robust classifier's performance for some masks", and inpainting "was not always helpful and its behavior is heavily dependent on the classifier's robustness" (Section IV). Differences: faces, classification, CutMix instead of silhouette pasting, a 2019 GAN-era inpainter.
- *Keeping the occluded image next to its fills* is published for faces. MoDE (Fan et al., 2025, 2505.04306) keeps the occluded face as "expert" E0 next to n diffusion repaints "in order to retain the identity information". The fusion is in **score space**: `S = Σ w(x_i) s(x_i)` over i = 0..n, a softmax-gated weighted sum of similarity matrices (Eq. 7 and 8). For unit-length vectors, a fixed-weight sum of cosine scores ranks the gallery exactly as the same weighted sum of vectors does, so the score-space and vector-space versions differ only in the learned, per-query weights. MoDE was also added to FFR-Net, a recogniser built for occluded faces, and gained +3.6, +5.8 and +5.2 top-1 (Table I). So "add fills on top of an occlusion-specific encoder" is published too, for faces.
- *Original plus completed features* in a trained re-ID network: FCFormer (2303.01656) uses "the features from three branches" at test time, which include the occluded-image features and the completed features. Feature completion, not an inpainted image.
- *Sum of the original query vector and generated-image vectors* has close precedents in other domains. DAR (Long et al., 2025, SIGIR, 2501.15379) builds the query as `F = α t + β Σ i_k`, the text vector plus the vectors of K diffusion-generated images, training-free, against a fixed gallery (Eq. 4). HyDE (Gao et al., 2022, 2212.10496) averages the query vector with the vectors of N generated documents (text retrieval). Imagine and Seek (Li et al., 2025, CVPR, 2411.16752) merges a generated proxy image with the query image features (composed retrieval).
- Counter-evidence to credit: PAT++ (2507.15888) averaged or concatenated original and diffusion-generated vectors for query expansion in object re-ID and reports "consistent performance degradation". ADaFuSE (2603.21886) says plain addition degrades up to 55.62% of samples. Long et al., 2026 (2601.20391) say "unweighted addition degrades fused search" under one training regime.
- Not found: the normalised sum of an occluded-image vector and an inpainted-image vector for scene or hotel retrieval against a frozen gallery; inpainted queries on an occlusion-trained encoder in the hotel setting (confirmed absent from Black et al., 2021); a gain that grows with the size of the hole.

**Finding 2, several fills: `close precedent` (firm).**
- MoDE does this for occluded faces: "MoDE reconstructs the occluded image and produces n repainted images" (Fig. 2). Its ablation "Baseline + RF" is "multiple repainted faces (RF), which were subsequently fused by averaging" and gains +5.5 top-1 on Occ-CelebA (Table III). Gains "stabilize upon reaching a threshold of four to five experts" (Section IV-D). This is the same idea in face recognition and must be credited. The paper, now read end to end, does not state whether the averaging ablation includes the occluded face. The wording points to repaints only: the average is over "multiple repainted faces", it "viewed all repainted images as equal", and only the MoDE row is said to integrate "occluded faces and multiple repainted faces" (Section IV-C). It also does not say whether that average is over vectors or scores.
- DAR sums K = 3 generated-image vectors; one image gives +6.43% Hits@10 and three give +7.61%, then it saturates (Section 5.3). Khan et al., 2025 (BMVC, 2509.00177) generate 5 images per text query "by changing the seed values" (FLUX included), with average pooling as the baseline aggregator. HyDE averages N sampled documents.
- The general idea is older than MoDE. Kachuee et al. (TPAMI, 1905.09340) impute the missing part of an image N times with a stochastic generator and combine the predictions over the imputations. With rectangular holes on CIFAR-10, N = 128 beats N = 1 by 0.4 points at 20% missing and by 2.4 to 3.2 points at 70 to 90% missing (Table 3). They say the benefit increases with the missing rate, as ours does with hole size. Classification by voting, not retrieval, and the classifier is trained on imputed images.
- Borges et al., 2021 name it as future work: "use an ensemble strategy to combine results of multiple inpainted versions of each image".
- Not found: averaging the vectors of several stochastic inpaintings of one occluded photo for image-to-image retrieval; the control that cheap non-generative fills, averaged the same way, add nothing.

**Finding 3, no selector: `close precedent` for the question and for a negative result (firm); our exact test not found (provisional).**
- Long et al., 2026 (2601.20391), on diffusion-generated proxies for text-to-image retrieval, report "a largely negative practical finding for learned post-generation routing, showing that internal gates act at chance level" and that "learned selectors fail to consistently beat pseudorandom hash dispersion". Proxies judged to conflict with the query helped "nearly as often as conflict-free proxies (50% versus 56%)". Their reason: top rivals gain "94–97% as much" similarity as the target. Differences: text queries, learned selectors, not an occluded photo.
- iQPP (Poesina et al., 2023, SIGIR, 2302.10126): for image queries, "most predictors do not generalize across evaluation scenarios".
- Evidence the other way: MoDE's learned ID-Gate beats plain averaging (+3.2 top-1); ADaFuSE's learned gate beats addition; Kim et al., 2020 (2010.11422) learn to predict which test-time augmentation suits an input.
- The question is old in text retrieval. Cronen-Townsend et al. (CIIR) on selective query expansion: "nearly equal numbers of queries are helped and hurt by the technique". They test the overlap of the top 100 before and after expansion, the same kind of signal as our top-10 overlap. "bad-to-expand queries usually have low overlap scores", but some good-to-expand queries score the same. Their best method beats always expanding on some collections and loses on others (Table 1).
- Chifu et al., 2025 (2504.01101): query performance prediction used to choose between rankers "offers only marginal gains", and dense predictors do not fix this for dense retrieval.
- For image restoration, TaskGuard (2609.08011) learns to accept or reject one restored image for a frozen detector. On unseen degradations it cuts the share of harmful restorations from 18.3% to 11.6% while keeping 98.8% of the always-restore AP. It is learned, for detection, and does not test inpainting. This is evidence **against** a general "no selector is possible" claim. SafeRestore (2609.03475) explicitly does not claim "that adaptive routing outperforms simpler policies on the present evidence". Guo et al., 2026 (2609.13791) learn a classifier that skips restoration; it does not beat restoring everything on the verification metric in their Table 6 (63.3 against 63.5).
- Not found: a test of label-free signals (agreement between fills, hole-fill similarity, mask area, top-1 score or margin, top-10 overlap) for predicting when an inpainted query retrieves better.

**Finding 4, ignoring the hole: `close precedent` for both halves (firm).**
- Frozen encoder: Jain et al., 2022 (ICLR, 2204.08945) show that for ViTs one can "simply drop the corresponding tokens" and that this "substantially mitigates missingness bias" compared with blacking out pixels. Classification, tokens dropped at the input, not at the final pooling.
- Occlusion-trained encoder, same dataset: Messou, 2020 (MS thesis) trained on Hotels-50K with the 2019 person-mask recipe and swapped in mask-aware convolutions. "Partial convolution is close to the normal convolution, but cannot outperform it." A CNN and convolutions, not a ViT and pooling, but the same conclusion on the same data.
- Attention blocking: Covert et al., 2023 (ICLR, 2206.05282) find "training with random masking is important for models to properly handle partial information" when held-out tokens are masked in attention. This fits our drop, but they do not test an occlusion-augmented model.
- Retrieval, frozen ViT backbone: Rajabi et al., 2023 (2308.13671) leave out the patches covered by people and cars on Paris6K and Oxford5K. With their large ViT the change is small on the original datasets (75.0 to 75.15 and 53.05 to 53.24, Table 1). Patches are removed at the input, and a linear classifier is trained on top.
- See also the visibility-weighted pooling papers in the existing review (PVPM, RGANet, FROM).
- Not found: mask-aware pooling compared across a frozen and an occlusion-trained ViT in one study; attention blocking measured on an occlusion-trained retrieval encoder.

**Finding 5, oracle ceiling: the method is `published`; the retrieval result is `not found` (provisional).** Corrected from the first pass, which said only "not found".
- Copying activations from a clean run into a corrupted run, layer by layer, is **activation patching** (also called causal tracing). It has been used on ViTs. In a ViT fine-tuned for counting, 2510.09794 patches the tokens of a removed object back in from the clean image; this flips the answer "only when the patching is performed in early layers". CAAP (2603.13652) inserts one patch's activations into a blank image over intermediate layers. 2608.10758 does causal tracing in the vision encoders of vision-language models.
- Contrast to note: the counting study finds the effect in early layers only, while ours holds at block 4, 8 and 12. The models and tasks differ, so this is not a contradiction, but it should be discussed.
- Feature-completion re-ID papers were checked for an oracle row. The ablation tables of FCFormer (2303.01656, Tables V and IX) and RFC (2106.12733, Table 8) have none, and neither text contains "oracle" or "upper bound".
- Not found: patching all occluded positions with clean tokens to get a ceiling for occluded retrieval.

**Finding 6, query expansion hurts at low precision: `published` (firm).** Chum et al., 2007 (ICCV), Section 5.3: "Query expansion baseline (qeb). This method does worse than not using query expansion at all, as expected. Blindly choosing the top m documents for expansion does not take into account whether or not any of the top m are correct, so the method suffers from serious drift." They add that queries with many true positives in the first results "perform much better than those with fewer initial true positives". Gordo et al., 2020 (2007.08019): "if k is larger than the number of relevant images, topic drift will degrade the results significantly". Ours is a re-test.

**Finding 7, late-interaction re-ranking: `published` as a technique (firm); "the same gain on clean queries" is contradicted in faces and not found elsewhere (provisional).**
- Training-free patch re-ranking on frozen foundation-model features is an established baseline. ILIAS (2502.11748, CVPR 2025) re-ranks with Chamfer similarity, taking the maximum over gallery descriptors, which is MaxSim: SigLIP mAP@1k 19.6 to 22.9 (Table 4). ELViS (2603.28603, ICLR 2026) reports that plain Chamfer often hurts: DINOv2 average 39.8 to 37.6, and 48.2 when optimal transport is added (Table 1).
- DeepFace-EMD (Phan and Nguyen, CVPR 2022, 2112.04016) re-ranks the top 100 by patch-wise distance without training, on frozen face encoders. It finds "the largest improvement" for cropped or masked queries "while obtaining similar results on in-distribution images". That is the **opposite** of our "as much on clean queries". The authors note only 1.4% headroom on clean faces, so a ceiling effect may explain the difference. It also helps on top of an encoder fine-tuned on masked faces (41.64 to 46.21, Section 4.3).
- **Combining fills with patch re-ranking is published for faces.** MoDE Table I, Occ-LFW top-1: baseline 22.2, patch re-ranking 30.2, MoDE 35.9, both 47.5. "we find the largest improvement when using both MoDE and Deepface-EMD, indicating that the two modules do not conflict." This is the precedent for our +2.5 combination.
- Shortlist re-ranking with local features more widely: Patch-NetVLAD (2103.01486), Reranking Transformers (2103.12236), R2Former (2304.03410), AMES (2408.03282). MaxSim is ColBERT's score (existing review); FILIP (2111.07783) and ColPali (2407.01449) apply it to image patches.
- "Beyond the CLS Token" (BMVC 2022) also re-ranks with pretrained ViT patch tokens. Its code repository was opened, the paper was not (see gaps).

## 2. Tables by angle

### A. The Hotels-50K line of work

| Paper | arXiv id or URL | What it does | How close to our finding | Read |
|---|---|---|---|---|
| Hotels-50K (Stylianou et al., 2019, AAAI) | 1901.11397 | Dataset; test queries with MS-COCO person-shaped masks at four levels; baseline trained with person-silhouette masks pasted on training images. No inpainting, no fusion, no test-time use of the mask ("inpaint" occurs 0 times). | Owns the occlusion-trained encoder recipe. Does not cover findings 1 to 7. | full |
| Evaluation of Image Inpainting for Classification and Retrieval (Black et al., 2020, WACV) | https://openaccess.thecvf.com/content_WACV_2020/papers/Black_Evaluation_of_Image_Inpainting_for_Classification_and_Retrieval_WACV_2020_paper.pdf | Fills Hotels-50K `medium` masks with 8 inpainters, searches with the filled query on an encoder trained without mask augmentation. Top-1/10/100: clean .164/.300/.495, masked .110/.225/.407, DF-Net .141/.270/.460, PIC-Net .082/.178/.339 (Table 3). | Owns "fill, then search" on this dataset. PIC-Net, the one multi-output inpainter, scored below masked; no averaging over outputs is described. | full |
| Evaluation of Inpainting and Augmentation for Censored Image Queries (Black et al., 2021, IJCV) | https://doi.org/10.1007/s11263-020-01403-1 | Compares 12 inpainters with 6 occlusion-augmentation arms (random erasing, human-shaped occlusions = the 2019 recipe, cutout with batch duplication, irregular holes at 20/40/60%) on Places2 and Hotels-50K; faces (CelebA) with inpainting only. ResNet-18, 512-D. Full Hotels-50K numbers in section 3. | Owns the comparison "inpainting versus occlusion training" on Hotels-50K. Inpainted queries are scored only on the baseline encoder; the two routes are never combined. No fusion, no averaging of several fills, no selector. | full |
| Code for the IJCV paper (README) | https://github.com/sblack15/CensoredImageQueries | Lists 12 inpainters and "training scripts to train the ResNet-18 models using occluded images". | Confirms the two arms. | full (README) |
| Interview on TraffickCam (IEEE Spectrum, 26 Nov 2025) | https://spectrum.ieee.org/traffickcam-human-trafficking-hotel-ai | States that the deployed search erases, then fills with an inpainting model, and credits the Black et al. team. | Public statement that fill-then-search is in use. | page text searched, quotes checked |
| Handling Invalid Pixels in Convolutional Neural Networks (Messou, 2020, MS thesis, Virginia Tech) | http://hdl.handle.net/10919/98619 | Partial and gated convolutions on Hotels-50K, trained with the 2019 person-mask recipe. Neither beats normal convolution. | Close to finding 4 (occlusion-trained half), same dataset. Outside the dataset authors' group. | part (abstract, Section 4.3, conclusions) |
| TraffickCam: Explainable Image Matching (Stylianou et al., 2019, AAAI FSS) | 1910.03455 | Search platform; investigators mask off sensitive content before search. No inpainting ("inpaint" 0 hits). | None. | part |
| The 2021 Hotel-ID Competition Dataset (Kamath et al., 2021, FGVC8) | 2106.05746 | Dataset paper. Says investigative images are "highly occluded"; no masks, no inpainting in the text. | None. | part |
| Revisiting Hotels-50K and Hotel-ID (Feizi et al., 2022) | 2207.10200 | Harder splits. No occlusion handling. | None. | part |
| Hotel Recognition via Latent Image Embedding (Tseytlin and Makarov, 2021) | 2106.08042 | Loss design. No occlusion handling. | None. | part |
| QuARI (Xing et al., 2025, NeurIPS) | 2505.21647 | Query-specific linear map of gallery features. No occlusion or inpainting (0 hits). | None for findings 1 to 7. A query-side adaptation method to know about. | part |
| Computer Vision for Multimedia Geolocation in Human Trafficking Investigation (Bamigbade et al., 2024) | 2402.15448 | Review; cites Black et al., 2020. | Adds no further inpainting-for-hotels work. | part |
| Hotels-50K repository README | https://github.com/GWUvision/Hotels-50K | Test folders by occlusion level, one mask per test image, and "a set of people shaped occlusions which aren't used in the test set". | Confirms the released training silhouettes. | full (README) |
| FGVC9 Hotel-ID 2022 competition page | https://sites.google.com/view/fgvc9/competitions/hotel-id-for-human-trafficking | Task description only; no mention of masks or inpainting on this page. | None. | fetch |
| Hotel-ID 2021 solution write-ups | https://github.com/michal-nahlik/kaggle-hotel-id-2021 ; https://joatom.github.io/blog/posts/2021-05-28-hotel/index.html | Two entrants' solutions. The first lists CoarseDropout among its augmentations. Neither mentions inpainting. | None for findings 1 to 7. | fetch |
| Learning about Large Scale Image Search: Lessons from Global Scale Hotel Recognition (Stylianou, 2018, PhD thesis) | https://doi.org/10.7936/6xsj-ys38 | Hotel recognition, dataset, visualisation, object-focused search. The record page does not mention inpainting; the PDF could not be opened. | Unknown beyond the record page. | fetch (record page) |

### B. Fusing features of an occluded image and its completed version

| Paper | arXiv id or URL | What it does | How close to our finding | Read |
|---|---|---|---|---|
| MoDE: Mixture of Diffusion Experts for Any Occluded Face Recognition (Fan et al., 2025) | 2505.04306 | n diffusion repaints plus the occluded face; features from a shared, existing recogniser; a learned identity gate weights each one's similarity scores (score space, Eq. 8). Plug-in for existing recognisers, including the occlusion-specific FFR-Net and patch re-ranking with DeepFace-EMD. | Closest to findings 1 and 2, and to the combination with finding 7. Differs: faces; learned gate. Whether the averaging ablation includes the occluded face is not stated; the wording points to repaints only. | full |
| Towards robustness under occlusion for face recognition (Borges et al., 2021) | 2109.09083 | Inpainting (PICNet, one output per image) versus CutMix training, and inpainting on top of the CutMix model. | Close to finding 1 (fill on a robust model can hurt). Names multi-output ensembling as future work. | part (Sections III-A, IV, V) |
| Does Generative Face Completion Help Face Recognition? (Mathai et al., 2019, ICB) | 1906.02858 | Completion then recognition. Helps "under mild occlusions, though exhibits less benefits for strong occlusions". | Precedent for small gains from replacement at large occlusions. No fusion. | part |
| Robust Ensemble Person Re-ID via Orthogonal Fusion with Occlusion Handling (Ferdous and Li, 2024) | 2404.00107 | Concatenates the feature map of the original image with that of MAE-reconstructed images (three mask strategies), then pools. Trained end to end. | Fuses original and reconstructed features, several reconstructions. Differs: trained network, random masks rather than the true occlusion, no frozen gallery. | part |
| Look Through Masks (Li et al., 2020, ACM MM) | 2409.12385 | GAN completion, then a student recogniser distilled for completed faces. | Replace, not add. | part |
| Recovery-Based Occluded Face Recognition by Identity-Guided Inpainting (Li et al., 2024, Sensors) | https://pmc.ncbi.nlm.nih.gov/articles/PMC10819780/ | Recognises the inpainted face only. Notes an earlier identity-preserving method "failed to improve performance on large-size occlusions". | Replace, not add; supports weak gains at large occlusions. | fetch |
| HiMFR (Hosen and Islam, 2022) | 2209.08930 | Detect mask, inpaint, recognise. | Replace, not add. | abs |
| D-Feat Occlusions (Mallick et al., 2025) | 2504.06432 | Fine-tunes on inpainted images and augments classifier features with diffusion features. | Training-side use of fills; not query-side fusion. | abs |
| pix2gestalt (Ozguroglu et al., 2024) | 2401.14398 | Diffusion amodal completion; says it improves existing recognition methods under occlusion. | Complete-then-recognise with diffusion. No fusion. | abs |
| PAT++ (Pereira and Jeevan, 2025) | 2507.15888 | Diffusion-generated views of the query for training and for query expansion in object re-ID; vectors fused by averaging or concatenation. Reports consistent degradation. | Opposite outcome to finding 1 in a neighbouring task. | part |
| FCFormer (Wang et al., TMM) | 2303.01656 | Completes occluded features; at test time uses features from three branches, occluded and completed included. | Original plus completed features in a trained re-ID network. No inpainted image, no oracle row. | part |
| VRSTC (Hou et al., 2019, CVPR) | 1907.08427 | Fills occluded regions of video frames, then trains and tests the re-ID network on the filled frames. MARS top-1 86.1 to 88.5 (Table 1). | Replace, not add. The encoder is trained on fills. | part |

Retrieval-augmented completion in re-ID (DFPC, FRT, NFR) and feature completion (FCFormer, RFC) are in the existing review, section A and the full-text check.

### C. Averaging over several stochastic completions or generations

| Paper | arXiv id or URL | What it does | How close to our finding | Read |
|---|---|---|---|---|
| MoDE (Fan et al., 2025) | 2505.04306 | See B. Averaging ablation +5.5 top-1; saturates at four to five repaints. | Closest to finding 2. | full |
| Generative Imputation and Stochastic Prediction (Kachuee et al., TPAMI) | 1905.09340 | N stochastic imputations of the missing image region; predictions combined over them. N = 128 against N = 1 on CIFAR-10: 84.0/83.6 at 20% missing, 59.1/56.7 at 70%, 46.0/42.8 at 80%, 32.1/29.4 at 90% (Table 3). | Several stochastic fills beat one, more so for larger holes. Classification, small images. | part |
| Diffusion Augmented Retrieval (Long et al., 2025, SIGIR) | 2501.15379 | Training-free; query = weighted text vector plus the sum of K = 3 diffusion-image vectors; fixed gallery. 1 image +6.43%, 3 images +7.61% Hits@10. | Same arithmetic as findings 1 and 2, with a text anchor instead of an occluded photo. | part (Section 3.4, 4, 5.3) |
| Category-level Text-to-Image Retrieval Improved (Khan et al., 2025, BMVC) | 2509.00177 | 5 images per text query by varying the seed (SD, FLUX); average pooling baseline and a learned aggregator; text and image similarities mixed by a learned weight; encoders frozen. | Multi-seed averaging plus keeping the original query. Text queries. | part |
| HyDE (Gao et al., 2022) | 2212.10496 | Averages the encoder vectors of N generated documents, with the query as one more hypothesis. | Text-retrieval precedent for findings 1 and 2. | part (Section 3.2) |
| Borges et al., 2021 | 2109.09083 | See B. One PICNet output used; ensembling several is future work. | States the idea, does not test it. | part |
| Can One-Shot Test-Time Data Augmentation Help with Generalization? (Bai et al., 2026) | 2602.00114 | Diffusion-generated variants of one test image for classification. | Generative test-time augmentation; not retrieval, not inpainting. | abs |
| DiffTPT (Feng et al., 2023, ICCV) | 2308.06038 | Diffusion-generated views for test-time prompt tuning, with a similarity filter. | Same family; includes a filter. | abs |
| Learning Test-time Augmentation for Content-based Image Retrieval (Tursun et al., 2020) | 2002.01642 | Weighted average of features from transformed copies of the image, policy learned. | Embedding averaging for retrieval with classical transforms. | part |
| FlipReID (Ni and Rahtu, 2021) | 2105.05639 | States that common re-ID systems average the vectors of an image and its mirror image at test time. | Standard practice of averaging query vectors. | part |

### D. Inpaint, then retrieve or recognise

| Paper | arXiv id or URL | What it does | How close to our finding | Read |
|---|---|---|---|---|
| Black et al., 2020 and 2021 | see A | See A. Also: "metrics typically used to evaluate inpainting performance ... do not necessarily correspond to improved classification or retrieval, especially in the case of person-shaped masked regions". | The reference for this angle. | see A |
| Empty Cities (Bescos et al., 2019, ICRA) | 1809.10239 | Removes dynamic objects by GAN inpainting; pilot place-recognition test with global descriptors shows closer descriptors after inpainting. | Inpainting helps place recognition, small pilot. | part |
| Empty Cities, journal version (Bescos et al., 2020) | 2010.07646 | Adds odometry, place recognition and mapping tests. | Same. | part |
| Image-Based Place Recognition Using Semantic Segmentation and Inpainting to Remove Dynamic Objects (Liu et al., 2020) | https://pmc.ncbi.nlm.nih.gov/articles/PMC7340885/ | Segments cars and people, fills with EdgeConnect, searches with frozen CNN features. Precision rises in 11 of 12 cases, e.g. Oxford RobotCar with VGG19 90.78 to 98.58. | Fill, then search, with a frozen encoder. No comparison with plain masking, no fusion. | fetch |
| Mathai et al., 2019; Borges et al., 2021; Li et al., 2024 | see B | Faces: helps at mild occlusion, less or negative at large occlusion or on robust models. | See B. | see B |

Hallucination and object-removal papers are in the existing review, section H.

### E. Composing or fusing query embeddings

| Paper | arXiv id or URL | What it does | How close to our finding | Read |
|---|---|---|---|---|
| DAR; Khan et al.; HyDE | see C | See C. | See C. | see C |
| Imagine and Seek (Li et al., 2025, CVPR) | 2411.16752 | Training-free; generates a proxy image and merges proxy, query image and text features; balances text and proxy similarities. | Add a generated image to the query rather than replace it. Composed retrieval. | part |
| ADaFuSE (Zhang et al., 2026) | 2603.21886 | Learned gate to replace DAR's plain addition; says addition degrades up to 55.62% of samples. | Says plain addition is not always safe; a learned gate helps there. | part (abstract, Sections 1, 3.1) |
| When Should Retrieval Trust Its Imagination? (Long et al., 2026) | 2601.20391 | Studies when to fuse a generated proxy, fall back, or skip generation. | Closest to finding 3. | part (abstract, Section 1, related work) |
| Multiple queries for large scale specific object retrieval (Arandjelović and Zisserman, 2012, BMVC) | https://bmva-archive.org.uk/bmvc/2012/BMVC/paper092/paper092.pdf | Averages the representations of several query images into one query (Joint-Avg) and compares with score-level fusion. | Classic precedent for averaging several query vectors; real images, not generated. | part |
| PAT++ | see B | Negative result for generated-image query expansion. | See B. | part |

Query expansion and multi-vector queries are in the existing review, sections D and F.

### F. Prior statements matching findings 3 to 7

| Paper | arXiv id or URL | What it does | How close to our finding | Read |
|---|---|---|---|---|
| Long et al., 2026 | 2601.20391 | Learned selectors for generated proxies "act at chance level". | Finding 3, other domain. | part |
| iQPP (Poesina et al., 2023, SIGIR) | 2302.10126 | Benchmark for predicting image-query difficulty; predictors do not generalise. | Finding 3, general background. | abs |
| Learning Loss for Test-Time Augmentation (Kim et al., 2020, NeurIPS) | 2010.11422 | Predicts per-input loss of each augmentation and picks. | Counter-example to finding 3 (learned, classification). | abs |
| A Language Modeling Framework for Selective Query Expansion (Cronen-Townsend et al.) | https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=481 | Predicts per query when not to expand; tests result-list overlap, clarity and model comparison against a per-query best choice. | Finding 3 in text retrieval: same question, one same signal (overlap), mixed success. | part |
| Uncovering the Limitations of Query Performance Prediction (Chifu et al., 2025) | 2504.01101 | Prediction-driven choice between rankers gives "only marginal gains". | Finding 3, negative, text retrieval. | part |
| TaskGuard (Pham, 2026) | 2609.08011 | Learned accept/reject decision for one restored image before a frozen detector; harmful restorations fall from 18.3% to 11.6%. | Counter-example to finding 3 (learned, detection, not inpainting). | part |
| SafeRestore (Yang and Wang, 2026) | 2609.03475 | Chooses among restored candidates or review; makes no claim that routing beats simpler policies. | Finding 3, neutral. | part |
| Restore What Matters (Guo et al., 2026) | 2609.13791 | Learned classifier that decides whether to restore a face video. | Finding 3, learned; mixed result. | part |
| Better Aggregation in Test-Time Augmentation (Shanmugam et al., 2020) | 2011.11156 | Augmentation "can change many correct predictions into incorrect predictions"; learned weights help. | Background for fill harm and fill help. | abs |
| Missingness Bias in Model Debugging (Jain et al., 2022, ICLR) | 2204.08945 | Dropping ViT tokens beats blacking out pixels. | Finding 4, frozen half. | part |
| Learning to Estimate Shapley Values with Vision Transformers (Covert et al., 2023, ICLR) | 2206.05282 | Attention masking of held-out tokens needs training with random masking. | Finding 4, attention half. | part |
| Intriguing Properties of Vision Transformers (Naseer et al., 2021, NeurIPS) | 2105.10497 | ViTs stay accurate when many patches are dropped. | Background for finding 4. | abs |
| Enhancing Landmark Detection in Cluttered Real-World Scenarios (Rajabi et al., 2023) | 2308.13671 | Leaves out ViT patches covered by people and cars; Paris6K and Oxford5K. | Finding 4, frozen half; small gains. | part |
| Causality ≠ Decodability (2025) | 2510.09794 | Activation patching between clean and object-removed images in a counting ViT. | Finding 5: same intervention, different task; effect in early layers only. | part |
| Causal Attribution via Activation Patching (Izadi et al., NeurIPS 2026) | 2603.13652 | Inserts one patch's activations into a blank image to score its importance. | Finding 5: same tool, used for attribution. | part |
| Where To Look? Causal Tracing of Vision Encoders in VLM (Kumar et al.) | 2608.10758 | Restores clean activations in a corrupted image, by layer and token. | Finding 5: same tool, vision-language models. | part |
| DeepFace-EMD (Phan and Nguyen, 2022, CVPR) | 2112.04016 | Training-free patch re-ranking of the top 100; largest gain on occluded queries, similar results on clean ones. | Finding 7: same technique, opposite clean-query outcome. | part |
| ILIAS (Kordopatis-Zilos et al., 2025, CVPR) | 2502.11748 | Chamfer re-ranking on foundation-model patches, 19.6 to 22.9 mAP@1k; expansion with five neighbours drops to 14.3. | Finding 7; also supports finding 6. | part |
| ELViS (Suma et al., 2026, ICLR) | 2603.28603 | Learned re-ranker; reports plain Chamfer as a baseline that often hurts. | Finding 7, counter-evidence for plain MaxSim. | part |
| Beyond the CLS Token, code (BMVC 2022) | https://github.com/cazhang/vit-reranking | Re-ranking on patch tokens with optional optimal transport. | Finding 7. Paper itself not read. | fetch (repository page) |
| Messou, 2020 | see A | Mask-aware convolutions do not beat plain ones on Hotels-50K with mask training. | Finding 4, occlusion-trained half. | part |
| Total Recall (Chum et al., 2007, ICCV) | https://www.robots.ox.ac.uk/~vgg/publications/2007/Chum07b/chum07b.pdf | Query expansion without verification "does worse than not using query expansion at all". | Finding 6, published. | part (Sections 1, 5.3) |
| Attention-Based Query Expansion Learning (Gordo et al., 2020, ECCV) | 2007.08019 | Average query expansion degrades fast when neighbours include negatives. | Finding 6. Already in the existing review. | part |
| Patch-NetVLAD (Hausler et al., 2021, CVPR) | 2103.01486 | Patch-level descriptors matched by RANSAC or a fast spatial score to re-rank a shortlist. | Finding 7. | part |
| Reranking Transformers (Tan et al., 2021, ICCV) | 2103.12236 | Learned re-ranker over local and global features. | Finding 7. | abs |
| R2Former (Zhu et al., 2023, CVPR) | 2304.03410 | Learned re-ranking on transformer tokens for place recognition. | Finding 7. | abs |
| AMES (Suma et al., 2024, ECCV) | 2408.03282 | Learned re-ranker; fewer descriptors stored per gallery image than per query. No "Chamfer", "MaxSim" or "training-free" in the text. | Finding 7, and the asymmetric storage question. | part |
| FILIP (Yao et al., 2021) | 2111.07783 | Token-wise maximum similarity between image patches and words. | MaxSim on patches. | abs |
| ColPali (Faysse et al., 2024, ICLR 2025) | 2407.01449 | Late interaction over page-image patch embeddings. | MaxSim on patches. | abs |

No paper was found that runs the finding-5 oracle for retrieval. The three activation-patching papers use the same intervention for other purposes.

## 3. The Hotels-50K line of work: what it already covers

**The 2019 paper (1901.11397), read in full.**

- Why masks: "Often the region of the images containing the victim is masked for privacy and legal reasons. Algorithms for recognition in this context must be robust to large occlusions".
- Test masks: "the images are augmented with increasingly larger "people-shaped" masks. The masks are generated using silhouettes from 'people' regions in the MS-COCO semantic labels dataset ... There are four levels of masking (none, low, medium high) ... the largest masks can occupy up to 85% of the height of the image."
- Training recipe: "Images from the batch are randomly selected and rotated between -35 and 35 degrees, cropped between 60% and 100% of the original size, modified with color and brightness, and masked with person shaped silhouettes, similar to process used for the test data. The set of masks applied in training do not overlap with those used to generated the Hotels-50K test data and will be made available."
- Result: "The data augmentation steps do not have an impact on the performance in the un-occluded cases, but in the medium occlusion case ... the benefits of the data augmentation steps are apparent, increasing the top-K accuracy by more than 50% for K = 10." Table 4, `medium`, K = 10: 9.2 without augmentation, 14.1 with. The ablation removes all augmentation steps together; the mask step is not isolated.
- Table 2, its method, top-10 by level: none 17.6, low 16.4, medium 14.1, high 10.5.
- What it does not do: no inpainting, no fill, no fusion of vectors, no use of the mask at test time, no re-ranking or query expansion. The gallery is encoded with the same network; a frozen gallery with a query-side-only change is not discussed.

**Black et al., 2020 (WACV), read in full.** This paper has a co-author in common with the 2019 paper. It says of the 2019 paper: "They assumed the query images will contain solid color masks and, during training, randomly apply masks to the training images as data augmentation." It tests the other route: fill, then search, with an encoder trained without masks. On Hotels-50K `medium` (17,150 queries, 1,027,871 gallery images): "we observe that the top-performing infill approaches perform on par with the unaltered image and much better than the masked images." It claims "the first quantitative evaluation of inpainting approaches for image classification and search". It also notes that "The best censoring approach for image search may not necessarily correspond with the most visually-appealing inpainting method".

**Black et al., 2021 (IJCV), read in full.** Page numbers are the journal's.

- Design (Fig. 5, p. 984): "*Inpainted*, the inpainted masked image provided to the baseline network and *Augmented*, the masked image provided to the augmented network." For Hotels-50K (p. 989): "For the data augmentation methods, the masked image serves as input and the features computed from the respective model serve as the gallery set. For the inpainting methods, the inpainted image serves as the query and the features computed from the baseline model serve as the gallery."
- So an inpainted query is **never** scored on an occlusion-trained encoder, and the two routes are never combined. Each augmented encoder also re-encodes the gallery, so this is not a frozen-gallery setting. The paper does not name the combination as future work.
- Setup: ResNet-18, triplet loss, 512-D, 40,000 iterations; 17,150 test images; masks cover "roughly 14% and 27% of the image area" at `medium` and `high`. `low` is not tested.
- PIC-Net "enables the user to generate multiple inpaintings for the same input" (p. 981). No use of more than one is described.

Table 5, top-k accuracy on Hotels-50K. Clean query ("Original"): .031 / .072 / .178.

| Arm | Encoder | `medium` k = 1 / 10 / 100 | `high` k = 1 / 10 / 100 |
|---|---|---|---|
| Masked | baseline | .012 / .034 / .099 | .004 / .015 / .054 |
| Navier-Stokes | baseline | .017 / .045 / .123 | .005 / .017 / .056 |
| Fast Marching | baseline | .017 / .044 / .125 | .005 / .018 / .064 |
| PatchMatch | baseline | .020 / .051 / .136 | .011 / .030 / .092 |
| Planar Structure Guidance | baseline | .019 / .051 / .134 | .010 / .028 / .089 |
| GLCIC | baseline | .014 / .039 / .113 | .005 / .020 / .066 |
| Contextual Attention | baseline | .017 / .045 / .124 | .007 / .021 / .073 |
| GMCNN | baseline | .015 / .040 / .114 | .007 / .020 / .070 |
| EdgeConnect | baseline | .018 / .047 / .127 | .007 / .024 / .080 |
| DF-Net | baseline | .023 / .054 / .139 | .013 / .033 / .098 |
| Gated Convolution | baseline | .020 / .053 / .140 | .011 / .030 / .097 |
| StructureFlow | baseline | .020 / .052 / .136 | .011 / .032 / .100 |
| PIC-Net | baseline | .009 / .025 / .078 | .002 / .011 / .042 |
| Random Erasing | own | .018 / .044 / .112 | .006 / .019 / .063 |
| Human-shaped occlusions (2019 recipe) | own | .013 / .041 / .112 | .007 / .025 / .079 |
| Cutout, batch duplication | own | .016 / .039 / .104 | .007 / .020 / .062 |
| Irregular holes 20% | own | .017 / .044 / .115 | .009 / .024 / .078 |
| Irregular holes 40% | own | .018 / .044 / .120 | .008 / .028 / .079 |
| Irregular holes 60% | own | .015 / .037 / .099 | .005 / .019 / .064 |

What the authors conclude:

- "The gap between the inpainting and data augmentation approaches was lower for Hotels-50k compared to Places2. The best performing data augmentation method, Irreg-40, outperformed the diffusion-based inpainting methods, some of the learning-based methods, and performed on par with the patch-based methods" (p. 991). "Diffusion-based" here means classical pixel diffusion (2001 and 2004), not diffusion models.
- "the specific strategies used for augmentation were less relevant than including some robustness to occlusions at all for this domain" (p. 991).
- "Across all the experiments, modern learning-based inpainting methods were the best option for mitigating the effects of image censoring, sometimes by quite a wide margin." Inpainting methods "can be used with any image search engine as they do not require access or modification to the training process and/or stored features. Without exception, image inpainting should be the preferred approach to censoring image regions" (p. 994).
- "Notably, the retrieval performance of PIC-Net on the Hotels-50k images was even worse than that of the masked image. The inpainted artifacts may have negatively affected the feature representation more than the constant black mask" (p. 994). A bad fill can be worse than the hole.
- On mask shape: "It is inconclusive whether matching the training masks to the expected queries, batch duplication, or the combination of both was the key factor" (p. 995). The human-shaped recipe did not beat irregular holes on human-shaped test masks. This matters for the shape study.
- Table 7 (p. 995), for search engines: if it is "Unknown how input might be masked", "Train model using data augmentation strategies for a broad range of mask types". If there is a "Known mask and/or integrated masking tools", "Inpaint query image using DL-based method". Ours is the second case.

How to compare with our numbers: do not compare absolute values. Their clean top-10 is .072, on 50,000 hotels with a ResNet-18; the same authors' 2020 paper has .300 for clean queries on the same dataset. Only the ordering of the arms carries over.

**IEEE Spectrum interview, 26 November 2025.** The TraffickCam developer says: "We trained the first version by pasting in people-shaped blobs to try and get the network to ignore the erased portion." Then, crediting the team behind Black et al.: "if you actually use AI in-painting—you actually fill in that blob with a sort of natural-looking texture—you actually do a lot better on the search than if you leave the erased blob in there." And: "The next thing that we do is that we actually then go and use an AI in-painting model to fill that back in."

**What this means for our findings.**

- The occlusion-trained encoder is the 2019 recipe (already recorded in the log).
- "Fill the occlusion mask with an inpainter, then search" is Black et al., 2020, and is the deployed workflow.
- "Inpainting compared with occlusion training on Hotels-50K" is Black et al., 2021. Their best inpainter beats their best occlusion-trained encoder (top-10 .054 against .044 at `medium`, .033 against .028 at `high`). Any stage result of ours where the occlusion-trained encoder matches or beats a filled query is a re-test with a different outcome on a 2025 ViT and a 2024 diffusion inpainter. It must be set against their Table 5.
- Neither route alone recovers the clean score in their table. That leaves the combination open, but they do not say so.
- Not seen in this line (the 2019, 2020 and 2021 papers read in full): filled queries on an occlusion-trained encoder; summing the hole vector and fill vectors; several fills; a selector; the oracle; query expansion; patch re-ranking.

## 4. What we could honestly claim, and how to word it

1. "Training on pasted person silhouettes makes the encoder robust to the occlusion mask." **Someone else's** (Stylianou et al., 2019).
2. "Filling the mask with an inpainter and searching with the filled query helps an encoder that was not trained on occlusions." **Someone else's** (Black et al., 2020; Black et al., 2021).
3. "On an occlusion-trained 2025 ViT, replacing the hole vector with a FLUX fill vector gains almost nothing (+0.6)." **Re-test of prior work in a new setting.** Cite Black et al., 2021 for the comparison of the two routes (each on its own encoder; inpainting won), and Borges et al., 2021 for the same pattern in faces. Wording: "Prior work compared inpainting and occlusion training as alternatives. We apply the fill on top of the occlusion-trained encoder and find it adds little."
4. "Adding the fill vector to the hole vector works better than replacing it (+1.7)." **Re-test of prior work in a new setting.** Cite MoDE first (keeps the occluded face next to the repaints, also on an occlusion-specific recogniser; score-space fusion with a learned gate), DAR (query vector plus generated-image vectors, training-free), HyDE. Also cite PAT++ and ADaFuSE, which report that plain addition can hurt. Wording: "As in MoDE for faces and DAR for text queries, we keep the original query vector and add the vector of the generated image."
5. "Averaging five stochastic fills gains more (+2.4)." **Re-test of prior work in a new setting.** Cite MoDE first (averaging ablation, saturation at four to five) and Kachuee et al. (several imputations beat one, more so for larger holes), then DAR and Khan et al., 2025. Borges et al., 2021 proposed it.
6. "Cheap non-generative fills, averaged the same way, gain nothing." No precedent found for this control in the searches listed. Word it as a control, not a headline. Note that Black et al., 2021 found cheap classical fills do help when they **replace** the mask on an encoder without occlusion training.
7. "No label-free signal tells us when the fill helps." **Re-test of prior work in a new setting**, with the same negative outcome as Long et al., 2026 for generated text-to-image proxies. Cite Cronen-Townsend et al. for the question and the overlap signal. Say that learned gates or selectors do help in MoDE, ADaFuSE and TaskGuard, so the claim is limited to the label-free signals we tried.
8. "Mask-aware pooling helps a frozen ViT but not an occlusion-trained one; attention blocking hurts the latter." **Re-test of prior work in a new setting.** Cite Jain et al., 2022 (drop tokens rather than black them out), Messou, 2020 (same result with mask-aware convolutions on Hotels-50K), Covert et al., 2023 (attention masking needs matching training).
9. "True tokens at the occluded positions recover the clean score at any depth." **Known method, new setting.** Call it activation patching and cite 2510.09794 and 2603.13652. No precedent was found for using it as a ceiling for occluded retrieval. Present it as a diagnostic.
10. "Query expansion hurts when the first results are mostly wrong." **Someone else's** (Chum et al., 2007; Gordo et al., 2020). We only confirm it here.
11. "Patch-token re-ranking gains about +1.6, the same on clean queries, so it is not an occlusion fix." The technique is **someone else's** (DeepFace-EMD, ILIAS, Patch-NetVLAD, ColBERT). The clean-query observation must be set against DeepFace-EMD, which reports the opposite for faces. Limit it to our data.
12. "The sum of fills and patch re-ranking add up (+2.5)." **Re-test of prior work in a new setting.** MoDE reports the same for faces (MoDE plus DeepFace-EMD).
13. "The gain of the sum grows with the size of the hole." **Re-test in a new setting** for the general pattern: Kachuee et al. report it for several imputations against one. Mathai et al., 2019 report the opposite for replacing the face with one completion.
14. The setting itself (frozen gallery, query side only, known mask, 2025 ViT, 2024 diffusion inpainter) is where anything of ours lies. Say it that way: "We re-test known ideas under these constraints."

## 5. Not found / gaps / could not check

- **IJCV 2021 (Black et al.): closed.** Read in full from a copy supplied by the project owner. No open copy was found.
- **Could not open, so left out of the tables** (found by search only):
  - "Beyond the CLS Token: Image Reranking using Pretrained Vision Transformers" (BMVC 2022). Three proceedings addresses gave 404. Only the code repository page was read. An index summary says local patch similarity with an optimal transport solver improves retrieval without re-training. Likely close to finding 7.
  - "Occlusion-Aware Face Retrieval: Identity Restoration through Generative Inpainting" (ACM). Publisher and university pages gave 403. An index summary describes a benchmark of inpainting for occluded face retrieval. **Worth opening by hand**: closest title to findings 1 and 2 that is still unread.
  - "Hotel Recognition Using Object Ensembles" (AIPR 2023). Index abstract only: one model per object type, tested on highly occluded Hotel-ID 2022 images; the victim "may occlude a very large portion of the image". The abstract does not mention inpainting.
  - "Context or Clutter? Efficiently Matching Objects Across Scenes" (ICMR 2024). 403. Index abstract only: a study of how much context annotators need. Not related to findings 1 to 7.
  - "Inpainting Semantic and Depth Features to Improve Visual Place Recognition in the Wild" (IEEE Access, 2024). 403. Index abstract only: inpaints depth and semantic maps to remove dynamic objects; no fusion mentioned.
  - "Retrieving images with missing regions by fusion of content and semantic features" (Multimedia Tools and Applications, 2024). Not opened. An index summary says it combines a GAN inpainter with feature fusion for queries with missing regions. **Worth opening by hand** for finding 1: it is unclear whether it fuses occluded and completed features.
  - "Generative face inpainting hashing for occluded face retrieval" (2023). 403. Index summary: inpaint, then hash the reconstructed face. Replace, not add.
  - "Latent diffusion-guided feature inpainting for occluded person reidentification with hybrid re-ranking" (IEEE TCSVT, 2026). Searched by title, not located.
  - "Research on partial occluded face recognition based on diffusion models and deep feature completion" (2026, cites MoDE). Searched by title, not located.
  - "Sampling variability ranks reconstruction error in lacquerware image inpainting" (Research Square preprint). Page gave the title only. Its title suggests agreement between fills does predict pixel error, which is relevant to finding 3.
- **Citing lists.** Hotels-50K citing papers were listed again from Semantic Scholar and by an OpenAlex text search. No new title mentions inpainting, occlusion or masks beyond those above. Papers citing Black et al., 2021: one, an editorial. Papers citing MoDE: four, none opened. The second-pass lookup for Black et al., 2020 used a wrong DOI, so the first-pass list (15 titles) still stands. Google Scholar, which lists more, was not checked.
- **Theses.** The 2018 thesis (Stylianou): record page read, PDF not served (403). The 2022 item, "Hotel Recognition to Combat Human Trafficking": title seen in a citing list, no page located. A 2021 thesis from the University of León that mentions Hotels-50K: 403.
- **Kaggle.** Two 2021 write-ups read, no inpainting. No 2022 write-up with text could be opened. The 2022 test images are described as highly occluded, so its winning solutions may use masks; this is unchecked.
- **Year not confirmed.** The copy of Cronen-Townsend et al. that was read prints no year.
- **Not found in what was searched:** the sum of an occluded-image vector and inpainted-image vectors for scene retrieval; multi-fill averaging for image-to-image retrieval; label-free selectors for inpainted queries; an oracle token-replacement study for retrieval; inpainted queries on an occlusion-trained hotel encoder.
- Parts marked `abs` or `fetch` may hide details that change how close they are.

## 6. Search status

| Item | Status | Still open |
|---|---|---|
| Angle A, Hotels-50K line | **Done, except closed pages.** The 2019, 2020 and 2021 papers are read in full. | AIPR 2023 paper, 2018 and 2022 theses, Hotel-ID 2022 write-ups, Google Scholar citing list. |
| Angle B, occluded plus completed features | Done for the listed searches. MoDE read end to end, VRSTC and FCFormer opened. | ACM face-retrieval paper, the 2024 missing-regions paper, the TCSVT 2026 paper. |
| Angle C, several stochastic completions | Done for the listed searches. Older precedent found (Kachuee et al.). | Medical imaging and tabular imputation were not searched in depth. |
| Angle D, inpaint then retrieve or recognise | Done for the listed searches. One more place-recognition paper read. | IEEE Access 2024 full text. No landmark or product retrieval study with inpainted queries was found. |
| Angle E, composing query embeddings | Done for the listed searches. | Nothing specific. |
| Finding 1 | Precedent firm. | The two papers marked "worth opening by hand" in section 5. |
| Finding 2 | Precedent firm. | Same. |
| Finding 3 | Precedent firm for the question and for one negative result. Counter-example found. | Whether agreement between fills predicts retrieval error, in any domain. |
| Finding 4 | Precedent firm for each half. | A single study that compares both encoders was not found. |
| Finding 5 | Method published. Retrieval ceiling not found. | Activation patching literature was searched with one query only. |
| Finding 6 | Done. Published. ILIAS (Table 4) adds a recent confirmation. | None. |
| Finding 7 | Technique published, and combined with fills in MoDE. | BMVC 2022 paper. A retrieval study outside faces that splits the re-ranking gain by occlusion. |

## 7. Search log

Web search (general engine), queries as run:

- Hotels-50K hotel recognition inpainting masked person occlusion retrieval
- TraffickCam hotel image retrieval inpainting erase victim masked region diffusion
- "Hotel-ID" human trafficking hotel recognition occlusion mask inpainting arXiv
- Hotel-ID 2022 FGVC9 competition occlusion red mask test images solution inpainting OR "mask augmentation"
- hotel room image retrieval "inpainting" person removed query "Hotels-50K" OR "TraffickCam" diffusion 2024 OR 2025 OR 2026
- "Evaluation of Inpainting and Augmentation for Censored Image Queries" pdf
- "Handling Invalid Pixels in Convolutional Neural Networks" thesis Virginia Tech retrieval masked regions Hotels-50K
- "Hotel Recognition Using Object Ensembles" AIPR 2023 abstract
- occluded person re-identification image completion inpainting then fuse features of occluded and completed image concatenation
- masked face recognition unmasking GAN inpainting "fusion" masked and unmasked embeddings improves OR degrades verification
- diffusion de-occlusion person re-identification occluded generate holistic image feature fusion arXiv
- face de-occlusion inpainting "does not improve" face recognition study occluded faces inpainting effect on recognition performance
- average embeddings over multiple diffusion inpainting samples occluded image recognition retrieval "multiple imputation" OR "multiple completions" OR "multiple hypotheses"
- generative test-time augmentation diffusion model generate variations average features classification retrieval "test-time augmentation" diffusion
- pluralistic image completion multiple inpainting outputs ensemble classification occluded object recognition averaging predictions over inpaintings
- missing data deep generative imputation multiple imputations average predictions classifier images "marginalize" inpainting samples occlusion robustness
- generative query expansion image retrieval diffusion generated images fuse query embedding with generated image embedding "query expansion" text-to-image OR composed retrieval
- visual place recognition dynamic objects removal inpainting localization recall "inpainting" people cars removed helps OR hurts place recognition evaluation
- "multiple queries" image retrieval average query features "joint average" OR "average query" test-time augmentation embedding averaging instance retrieval flips multi-scale
- query expansion hurts image retrieval low precision top-ranked false positives "query drift" average query expansion fails when initial results wrong
- "Diffusion Augmented Retrieval" training-free interactive text-to-image retrieval arXiv 2025
- "Imagine and Seek" composed image retrieval imagined proxy arXiv CVPR 2025 fuse query proxy features
- text-to-image retrieval generate images from text query diffusion then average generated image embeddings with text embedding "generated images" query expansion retrieval improves arXiv
- vision transformer occlusion: exclude occluded patch tokens from pooling or attention mask vs occlusion data augmentation training comparison re-identification OR face recognition OR retrieval
- late interaction MaxSim patch tokens re-ranking image retrieval ViT local features "re-ranking" instance retrieval DINOv2 ColBERT-style image-to-image
- "Inpainting Semantic and Depth Features to Improve Visual Place Recognition in the Wild" arXiv
- occluded person re-identification oracle upper bound replace occluded features with ground-truth holistic features "upper bound" feature completion analysis
- occluded query image retrieval inpainting then combine descriptors of masked image and inpainted image fusion "image retrieval" occlusion removal query-side
- occluded person re-identification diffusion model inpainting complete occluded pedestrian image then re-identification 2024 2025 arXiv "de-occlusion"
- vision transformer attention masking occluded patches at inference without retraining hurts accuracy "attention mask" tokens removed ViT missing patches fine-tune with masking required
- diversity of diffusion inpainting samples as uncertainty predicts downstream error OR hallucination "inpainting" sample agreement confidence recognition does not correlate
- "Latent diffusion-guided feature inpainting for occluded person reidentification"
- oracle experiment ground-truth features of occluded region inserted into transformer layers upper bound retrieval OR re-identification "oracle" masked tokens replaced with clean image tokens
- inpainting hallucinated content harms image matching OR retrieval OR localization "inpainting" removed objects descriptors degrade "hallucinat" evaluation downstream recognition study diffusion inpainting classification accuracy
- Chamfer similarity OR "MaxSim" ViT patch features training-free re-ranking image-to-image instance retrieval "patch tokens" DINO local similarity rerank top-k
- diffusion generated views of query image test-time augmentation image-to-image retrieval average embeddings generated variations "query augmentation" place recognition OR instance retrieval
- "Beyond the CLS Token: Image Reranking using Pretrained Vision Transformers" BMVC 2022 pdf

Second pass (2026-12-21):

- "Evaluation of Inpainting and Augmentation for Censored Image Queries" Black Keshavarz Souvenir full text open access repository NSF PAR (and three variants: thesis, university repository or CORE, author publication page)
- "Hotel Recognition Using Object Ensembles" AIPR 2023 pdf Hotels-50K occlusion
- "Context or Clutter? Efficiently Matching Objects Across Scenes" ICMR 2024 pdf
- doctoral thesis hotel recognition human trafficking images deep metric learning 2018 dissertation; 2022 thesis hotel recognition Hotels-50K occlusion inpainting (two variants); "Hotel Recognition to Combat Human Trafficking" thesis 2022
- Kaggle Hotel-ID 2022 FGVC9 solution mask inpainting occlusion augmentation (two variants)
- "Beyond the CLS Token: Image Reranking using Pretrained Vision Transformers" (two variants)
- Chamfer similarity local descriptors ViT training-free re-ranking instance-level image retrieval ILIAS OR "DINOv2" arXiv
- patch-level re-ranking occluded queries versus unoccluded queries gain comparison person re-identification earth mover's distance
- VRSTC occlusion-free video person re-identification completion CVPR 2019 arXiv
- diffusion inpainting occluded person re-identification fuse features original occluded and completed image 2025 2026 arXiv
- "Latent diffusion-guided feature inpainting for occluded person reidentification with hybrid re-ranking"
- masked face recognition ensemble masked and unmasked (inpainted) face embeddings fusion score GAN mask removal combined with original
- masked face recognition cropping occluded region versus mask augmentation training comparison periocular ViT
- occluded image retrieval combine embedding of occluded image and generated completed image late fusion training-free
- "Occlusion-Aware Face Retrieval: Identity Restoration through Generative Inpainting"
- "Retrieving images with missing regions by fusion of content and semantic features"
- "Generative face inpainting hashing for occluded face retrieval"
- "Research on partial occluded face recognition based on diffusion models and deep feature completion"
- multiple imputation image classification inpainting samples average prediction missing pixels generative model classifier arXiv
- supervised deep learning missing data average predictions over imputations supMIWAE
- posterior sampling diffusion inverse problem downstream classification average over multiple reconstructions
- diffusion inpainting multiple samples occluded object recognition average embeddings CLIP OR DINO amodal completion ensemble 2025 2026 arXiv
- generative query expansion image-to-image retrieval diffusion generated views query embedding average instance retrieval place recognition novel view synthesis
- person re-identification test time flip horizontal average features original and flipped image
- landmark retrieval occlusion removal inpainting query image tourists removed recall evaluation
- fashion OR product retrieval occluded query inpainting completion then retrieve diffusion embedding
- visual place recognition dynamic occlusion people inpainting query versus masking descriptors recall
- "Image-Based Place Recognition Using Semantic Segmentation and Inpainting to Remove Dynamic Objects" PMC
- inpainting removed objects hallucination harms local feature matching visual localization evaluation masking keypoints versus inpainting
- selective query expansion predict when to expand query performance prediction
- query performance prediction dense neural retrieval predictors fail generalize arXiv
- predict when image inpainting or restoration helps recognition per-image selection original versus restored
- variance across diffusion inpainting samples uncertainty predicts downstream classification error
- visual place recognition vision transformer mask dynamic objects attention mask tokens inference pretrained descriptor pooling exclude
- occluded person re-identification upper bound oracle "ground-truth" clean features completion
- activation patching vision transformer occluded image patch tokens replaced with clean run tokens

Citation indexes:

- Semantic Scholar API, citations of arXiv:1901.11397 (39 entries).
- OpenAlex API, works citing both records of Hotels-50K (44 entries, 38 with index abstracts, screened for inpaint/occlu/mask/eras/censor); works citing Black et al., 2020 (15) and Black et al., 2021 (1).
- Unpaywall, OpenAlex and Semantic Scholar for an open copy of the IJCV paper: none.
- Second pass: Semantic Scholar citations of 1901.11397, 2505.04306, 2501.15379 and Black et al., 2021 (titles only); OpenAlex text search for "Hotels-50K" (34 entries).

Primary pages opened: arxiv.org abstract and PDF for every arXiv id in the tables; the CVF open-access PDF (WACV 2020); the Oxford VGG PDF (Total Recall); the BMVA archive PDF (BMVC 2012); the Virginia Tech repository record and PDF; the two GitHub READMEs; the first author's project page for the IJCV paper; the IJCV paper (full text, copy supplied by the project owner); the PubMed Central pages (Sensors 2024; Liu et al., 2020); the CIIR publications PDF (selective query expansion); the IEEE Spectrum article; the FGVC9 competition page.
