# Stage 3 literature review (arXiv)

*2026-12-20. Scope: focused arXiv scan for the stage-3 plan (shape-varied occlusion training, retrieval-augmented feature fill, per-patch fill confidence, multi-guess heads, query-expansion baseline). Every paper below was opened on its arxiv.org/abs page; summaries and numbers come from those abstract pages only (not full texts) unless noted. Not exhaustive.*

## Top takeaways for stage 3

1. **Retrieval-augmented completion of occluded queries already exists in person re-ID.** DFPC (2211.14742) fills pruned query features from gallery neighbours with one transformer layer over query + neighbour patch tokens; FRT (2301.01879) and NFR (2105.07345) do the same with a transformer / graph network. Our contribution cannot be "neighbours help"; it has to be the frozen-gallery asymmetric setting, a known-mask feature guesser, and confidence gating (see Novelty check).
2. **Self-confirmation is a real, acknowledged risk.** DFPC says too large a K raises the risk of picking wrong neighbours, and offers only empirical robustness. Learned query expansion (aQE, GQE) and attentive feedback (2511.17255) are the established ways to weight neighbours; use them as baselines and as design hints for gating on neighbour agreement.
3. **Query expansion is a mandatory baseline.** Attention-based QE (2007.08019), graph QE (2112.02666) and SuperGlobal's top-image refinement (2308.06954) are the learned/cheap variants to compare against.
4. **Confidence weighting is common in re-ID, but on visibility, not on fill quality.** PVPM (2004.00230), RGANet (2309.03558) and FROM (2108.09468) weight or mask parts by estimated visibility. Weighting by *how trustworthy the guessed feature is* did not turn up.
5. **Mask-shape mismatch is a known failure mode.** RePaint (2201.09865) states that methods trained on one mask distribution handle unseen mask types poorly; MCR (2509.10259) reports mask-shape bias in diffusion object removal. This supports varied-shape training and a held-out shape-bank test.
6. **Winner-take-all heads need collapse care.** Annealed MCL (2407.15580) says plain WTA can settle in a poor local minimum; use annealing or a relaxed-WTA term, and check head usage. Rupprecht et al. (1612.00197) is the standard reference for the relaxed loss and explicitly names occluded joints as an ambiguity source.
7. **Hallucination has a reference-free metric candidate.** OmniPaint's CFD (2503.08677) is described as scoring object hallucination and context consistency without a reference; ASUKA (2601.15368) and CLIPAway (2406.09368) are removal-oriented fixes to cite when explaining why we moved to feature space.
8. **Asymmetric training against a fixed gallery has a clear lineage.** BCT (2003.11942) and BT² (2211.03989) are the baselines for "train only the query side"; our occlusion fine-tune fits this frame.

## A. Occlusion-aware completion / visibility in re-ID and face recognition

| Paper | arXiv | What | Clue for us |
|---|---|---|---|
| Dynamic Feature Pruning and Consolidation for Occluded Person Re-Identification (Ye et al., 2022, AAAI-24) | 2211.14742 | Sparse encoder drops occluder tokens; kNN in a gallery memory; a consolidation module uses neighbours to compensate the pruned features. Reports +8.6% mAP / +6.0% Rank-1 over prior SOTA on Occluded-Duke (abstract). | Closest prior art to retrieval-augmented fill. From the html: single transformer layer, self-attention over query + neighbour patch tokens, 100 candidates re-scored to K; acknowledges wrong-neighbour risk without a gate. |
| Learning Feature Recovery Transformer for Occluded Person Re-identification (Xu et al., TIP 2022) | 2301.01879 | Recovery transformer over the query's gallery nearest neighbours' feature sets, chosen by visibility-graph similarity. | Same idea, earlier. Abstract only read; fusion details unknown. |
| Neighbourhood-guided Feature Reconstruction for Occluded Person Re-Identification (Yu et al., 2021) | 2105.07345 | Finds similar gallery samples from visible-part features, rebuilds the full-body feature with an outlier-removable GNN. 64.2% mAP / 67.6% Rank-1 on Occluded-DukeMTMC (abstract). | The "outlier-removable" graph is a wrong-neighbour mitigation to borrow. |
| Feature Completion Transformer for Occluded Person Re-identification (Wang et al., TMM) | 2303.01656 | Fills missing semantics in feature space with learnable-token decoder and holistic/occluded pairs. | Trains against the holistic feature, like our feature guesser; no retrieval. |
| Feature Completion for Occluded Person Re-Identification (Hou et al., TPAMI) | 2106.12733 | Region Feature Completion block: spatial module predicts occluded-region features from visible ones, temporal module refines. | Same spirit as our guesser; video setting. |
| Pose-guided Visible Part Matching for Occluded Person ReID (Gao et al., CVPR 2020) | 2004.00230 | Pose-guided attention pooling plus a learned part-visibility predictor with graph-matching pseudo-labels. | Visibility-weighted pooling baseline for our mask-aware pooling. |
| Region Generation and Assessment Network for Occluded Person Re-Identification (He et al., TIFS 2023) | 2309.03558 | Per-region reliability scores so occluded regions count less in matching. | Per-region confidence at match time; ours would be fill confidence. |
| End2End Occluded Face Recognition by Masking Corrupted Features (Qiu et al., TPAMI) | 2108.09468 | Learns masks that remove corrupted CNN features; trained on a synthetic-occlusion face set. | Occlusion synthesis plus feature masking in one network; masking baseline. |
| Occlusion-Robust FAU Recognition by Mining Latent Space of Masked Autoencoders (Jiang et al., 2022) | 2212.04029 | Maps pretrained-MAE latent features to action-unit features, skipping pixel reconstruction. | Latent-space completion instead of pixels, supports our feature-space route. |

## B. Synthetic occluders and mask-shape generalisation

| Paper | arXiv | What | Clue for us |
|---|---|---|---|
| Random Erasing Data Augmentation (Zhong et al., 2017) | 1708.04896 | Blanks a random rectangle during training; helps classification, detection and re-ID. | Rectangles are the weak shape baseline for the varied-shape study. |
| Hide-and-Seek (Singh et al., ICCV 2017) | 1704.04232 | Randomly hides patches in training so the net uses other parts. | Early patch-hiding precedent; no mask-shape analysis. |
| Dynamic Patch-aware Enrichment Transformer for Occluded Person Re-Identification (Zhang et al., 2024) | 2402.10435 | Token selection plus occlusion augmentation built on SAM segments. | Segment-based occluders, close to our silhouette bank; a template for a more varied bank. |
| DPM++: Dynamic Masked Metric Learning for Occluded Person Re-identification (Tan et al., 2026) | 2605.06637 | Picks reliable identity features per occluded image; makes occluded samples by transferring salient patches. | Recent per-sample masked metric; compare with mask-aware pooling. |
| Parallel Augmentation and Dual Enhancement for Occluded Person Re-identification (Wang et al., ICASSP 2024) | 2210.05438 | Generates more suitable occluded training samples. | Augmentation-design reference. |
| RePaint (Lugmayr et al., 2022) | 2201.09865 | Abstract: most methods are trained for one mask distribution and handle unseen mask types poorly; RePaint targets arbitrary masks. | Cite as evidence for the train/test shape gap. |
| Resolution-robust Large Mask Inpainting with Fourier Convolutions (Suvorov et al., WACV 2022) | 2109.07161 | LaMa; trains with large masks. | Mask-generator reference. Its generator is in the paper body, not read here. |
| Free-Form Image Inpainting with Gated Convolution (Yu et al., ICCV 2019) | 1806.03589 | Free-form masks; gated convolutions that learn per-location feature weighting. | Brush-mask generator precedent; the gating is a conceptual cousin of fill confidence. |
| Mask Consistency Regularization in Object Removal (Yuan et al., 2025) | 2509.10259 | Trains with dilated/reshaped masks and asks outputs to agree; targets mask-shaped fills. | Mask-shape bias exists in diffusion removal; consistency over mask variants is a cheap regulariser. |
| Hotels-50K (Stylianou et al., 2019) / Revisiting Hotels-50K and Hotel-ID (Feizi et al., 2022) | 1901.11397 / 2207.10200 | Dataset papers; the first has a baseline with problem-specific augmentation, the second adds harder splits. | Domain context; the second finds rankings change across difficulty settings. |

## C. Masked feature prediction in latent space

| Paper | arXiv | What | Clue for us |
|---|---|---|---|
| Masked Autoencoders Are Scalable Vision Learners (He et al., 2021) | 2111.06377 | Reconstruct hidden patches; v3 adds robustness evaluation. | Template for our decoder-style guesser. |
| I-JEPA (Assran et al., ICCV 2023) | 2301.08243 | Predicts target-region representations from a context region, no pixel decoding. | Closest to "predict features, not pixels" at train time; not used at inference on real holes. |
| data2vec (Baevski et al., 2022) | 2202.03555 | Predicts contextualised latent targets of the full input from a masked view. | Alternative target (teacher features) to the clean-photo features. |
| Masked Feature Prediction (Wei et al., 2021) | 2112.09133 | Predicts features (HOG works well) of hidden regions. | Feature-target ablation. |
| Test-Time Training with Masked Autoencoders (Gandelsman et al., 2022) | 2209.07522 | Per-input self-supervised tuning with an MAE objective under distribution shift. | Test-time adaptation to the specific query is a possible extra, at query-side cost. |
| Understanding Masked Image Modeling via Learning Occlusion Invariant Feature (Kong et al., 2022) | 2208.04164 | Argues MIM learns occlusion-invariant features. | Explains why an MAE-style initialisation may help occlusion. |

No paper found that uses latent masked prediction to fill real holes in a retrieval query, other than the re-ID completion papers in A.

## D. Retrieval-augmented completion, query expansion, self-confirmation

| Paper | arXiv | What | Clue for us |
|---|---|---|---|
| Attention-Based Query Expansion Learning (Gordo et al., ECCV 2020) | 2007.08019 | Learns how to combine top-ranked images into a new query with self-attention. | Learned-QE baseline; attention weights over neighbours are a gating signal. |
| Learning Query Expansion over the Nearest Neighbor Graph (Klein et al., BMVC 2021) | 2112.02666 | Graph QE aggregates over an extended neighbourhood. | Wider neighbourhoods; graph structure as a filter against wrong neighbours. |
| Global Features are All You Need for Image Retrieval and Reranking (Shao et al., ICCV 2023) | 2308.06954 | SuperGlobal: refines query and top-ranked features with global features only. | Cheap re-ranking baseline needing no training. |
| A Little More Like This (Khaertdinov et al., WACV 2026) | 2511.17255 | Relevance feedback for text-to-image retrieval; attentive feedback summariser reduces query drift. | Names the drift problem, shows attentive summarising helps (text-to-image setting). |
| Texture Memory-Augmented Deep Patch-Based Image Inpainting (Xu et al., 2020) | 2009.13240 | Retrieval from a patch memory built from the same image, trained end-to-end. | Retrieval inside inpainting; memory is intra-image, not a gallery. |
| TransRef (Liu et al., Neurocomputing 2025) | 2306.11528 | Reference-guided inpainting with a second photo of the scene. | Cross-attention from the hole to a reference; needs a known-correct reference. |
| Retrieval Augmented Classification for Long-Tail Visual Recognition (Long et al., 2022) | 2202.11233 | Retrieval branch over pre-encoded images. | Retrieval memory for recognition, with a fixed memory. |
| Semi-Parametric Neural Image Synthesis (Blattmann et al., NeurIPS 2022) / KNN-Diffusion (Sheynin et al., 2022) | 2204.11824 / 2204.02849 | Generators conditioned on retrieved neighbours; swap the database without retraining. | Swappable-database property mirrors our frozen gallery. |

**Self-confirmation.** DFPC reports tolerance to wrong neighbours empirically (modest drop at larger K) and says that with no true match it uses the closest negatives. No explicit gate. Candidate mitigations: keep the original visible-patch pooled feature in the final score, weight neighbours by agreement or rank margin (aQE/GQE-style), cap N small, and train with deliberately wrong neighbours.

## E. Uncertainty and confidence

| Paper | arXiv | What | Clue for us |
|---|---|---|---|
| Probabilistic Face Embeddings (Shi et al., ICCV 2019) | 1904.09658 | Each face is a distribution; uncertainty improves matching and flags unreliable matches. | Variance-weighted matching without retraining the mean. |
| Modeling Uncertainty with Hedged Instance Embedding (Oh et al., ICLR 2019) | 1810.00319 | Stochastic embeddings via variational information bottleneck; motivated by occluded or blurry inputs. | Occlusion named as the use case; gives per-example uncertainty. |
| Data Uncertainty Learning in Face Recognition (Chang et al., CVPR 2020) | 2003.11339 | Learns feature and uncertainty jointly. | Joint learning avoids the PFE two-stage setup. |
| Reliability-Aware Prediction via Uncertainty Learning for Person Image Retrieval (Dou et al., 2022) | 2210.13440 | Data and model uncertainty to judge retrieval reliability; down-weights low-quality training samples. | Reliability score per query, relevant to our "flag uncertain queries" goal. |
| RGANet (He et al., TIFS 2023) | 2309.03558 | See A. | Confidence-weighted aggregation across regions. |

## F. Multiple hypotheses and multi-vector queries

| Paper | arXiv | What | Clue for us |
|---|---|---|---|
| Stochastic Multiple Choice Learning (Lee et al., 2016) | 1606.07839 | WTA-style oracle loss for diverse ensembles. | Original MCL recipe. |
| Learning in an Uncertain World: Multiple Hypotheses (Rupprecht et al., ICCV 2017) | 1612.00197 | Meta-loss for multi-hypothesis heads; occluded joints among the ambiguity sources. | Relaxed-WTA reference for dead heads. |
| Annealed Multiple Choice Learning (Perera et al., NeurIPS 2024) | 2407.15580 | Annealing to widen exploration when WTA gets stuck. | Use for head-collapse fix; log winner frequency per head. |
| Polysemous Visual-Semantic Embedding (Song et al., CVPR 2019) | 1906.04402 | Several diverse embeddings per instance, MIL training. | Multi-embedding query, min-distance matching. |
| ColBERT (Khattab et al., SIGIR 2020) | 2004.12832 | Late interaction of separately encoded query and document. | Set-based, query-side-only multi-vector scoring pattern (text). |
| Retrieval with Multiple Query Vectors through Anomalous Pattern Detection (Tchangmena A Nken, 2026) | 2605.01965 | Retrieves with sets of query vectors; gains mostly up to about eight. | Support for a small K of guesses. |

## G. Asymmetric and backward-compatible retrieval

| Paper | arXiv | What | Clue for us |
|---|---|---|---|
| Towards Backward-Compatible Representation Learning (Shen et al., CVPR 2020) | 2003.11942 | New embeddings usable against old gallery via an influence loss with the old classifier. | Baseline recipe; our fixed gallery is the old model. |
| BT²: Backward-compatible Training with Basis Transformation (Zhou et al., ICCV 2023) | 2211.03989 | Adds dimensions via a learnable orthonormal transform. | Capacity/compatibility trade-off. |
| Structure Similarity Preservation Learning for Asymmetric Image Retrieval (Wu et al., 2024) | 2403.00648 | Light query model keeps similarities to shared anchors consistent with the gallery model. | Anchor-based regulariser alternative. |
| Asymmetric Feature Fusion for Image Retrieval (Wu et al., 2024) | 2403.00671 | Fuses gallery-side features; query model trained jointly. | Only the query-side training half applies to us. |
| Privacy-Preserving Model Upgrades with Bidirectional Compatible Training (Su et al., 2022) | 2204.13919 | Updates old gallery embeddings; finds compatibility-loss weight matters. | Loss-weighting sensitivity for our feature-matching loss. |

## H. Hallucination and object-removal inpainting

| Paper | arXiv | What | Clue for us |
|---|---|---|---|
| OmniPaint (Yu et al., 2025) | 2503.08677 | Removal/insertion model; CFD is a reference-free metric of context consistency and object hallucination. | Candidate name and recipe for the "new object invented" measure. |
| Aligned Stable Inpainting (Wang et al., 2026) | 2601.15368 | ASUKA adapts pre-trained inpainters with reconstruction priors to suppress hallucinated objects; proposes a benchmark. | Evaluation protocol not visible on the abstract page; read the paper before copying. |
| Mask Consistency Regularization in Object Removal (Yuan et al., 2025) | 2509.10259 | Targets spurious content and mask-shaped fills. | Names the two FLUX failure modes we saw. |
| CLIPAway (Ekin et al., 2024) | 2406.09368 | Steers diffusion toward background with CLIP embeddings, plug-in. | Training-free prompt-side fix to try on FLUX. |

## Novelty check

- **Retrieval-augmented feature completion for occluded queries: partially done.** DFPC (2211.14742), FRT (2301.01879), NFR (2105.07345) complete or reconstruct an occluded query's features from gallery neighbours (person re-ID). DFPC is closest: neighbours' patch tokens plus a [cls] average go through one transformer layer to produce the final feature. Differences we can claim, pending full-text checks: (i) a frozen, never-re-indexed gallery with only the query side trained (DFPC trains its own sparse encoder and consolidation module with ID and triplet losses; whether its gallery encoder is frozen is not stated), (ii) a known occlusion mask driving a MAE-style feature guesser rather than attention-based token pruning, (iii) hotel scenes rather than person crops, (iv) a second search after the fill. I read abstracts for FRT and NFR and the html for DFPC only.
- **Confidence-weighted feature fill: not found.** Nearest are visibility/reliability weighting (PVPM, RGANet, FROM, DPM++) and uncertainty embeddings (PFE, HIB, DUL). None weights a *guessed* patch between ignore and full fill inside pooling and attention. This verdict covers only what I searched.
- **Multi-guess heads with disagreement as a flag:** MCL machinery exists (aMCL, Rupprecht); I found no retrieval paper using head disagreement to flag uncertain occluded queries.

## Baselines we should add

1. Query expansion: average of query + top-N (α-weighted), then the learned variants aQE (2007.08019) and, if cheap, SuperGlobal refinement (2308.06954).
2. DFPC-style consolidation (neighbour patch tokens + query tokens through one transformer layer) as the nearest retrieval-augmented baseline.
3. Visibility-weighted pooling (PVPM/RGANet-style) = our confidence 0 case.
4. Rectangle random erasing (1708.04896) as the weak shape baseline in the shape study.
5. BCT-style compatibility loss against the fixed gallery encoder for the query-side fine-tune.
6. Single-head vs multi-head WTA with and without annealing.

## Not found / gaps

- Classical α-QE and database-side augmentation are not on arXiv; not cited.
- No paper evaluating train/test occlusion-shape mismatch for *recognition or retrieval* (only inpainting evidence: RePaint, MCR). Our held-out shape-bank result would be new evidence.
- No quantitative hallucination metric with a protocol I could confirm on an abstract page (CFD is named; ASUKA's metric not visible).
- No latent masked-prediction paper aimed at retrieval queries with real holes.
- Full texts for FRT, NFR and ASUKA were not read; behaviours beyond the abstract are unverified.

## Full-text check: DFPC, FRT, NFR (2026-12-20)

The three closest papers were read in full (the DFPC supplement included). Quotes were spot-checked against the PDF text. Page numbers are PDF pages of the arXiv versions.

| | DFPC (2211.14742) | FRT (2301.01879) | NFR (2105.07345) |
| --- | --- | --- | --- |
| Occlusion | Detected: token pruning by [cls] attention (p.1) | Detected: pose keypoints, part zeroed if visibility < 0.2 (p.3) | Detected: Mask-RCNN human masks (p.2-3) |
| Gallery encoder | Pre-trained ViT-B/16, same structure, no pruning (p.5); locked in Fig. 1 | Same extractor; neighbour features "not updated during the whole process" (p.5) | Same feature network; frozen or not, not stated |
| Neighbours | 100 by cosine, then K = 10 (Occluded-Duke) or 5 by cosine + EMD (p.5); training set as gallery during training (p.1) | 5 nearest by visibility-graph matching (p.5) | Per visible part, K nearest above a similarity threshold, intersected (p.3) |
| Fusion and output | One transformer layer over query + neighbour patch tokens gives a new [cls] vector, ID + triplet loss (p.4-5) | Transformer over 4 part tokens with visibility embedded gives recovered part features (p.5) | Outlier-aware GNN per part; all parts rebuilt and concatenated (p.2, p.4) |
| Wrong neighbours | None explicit; K = 14 costs 1.1 mAP (p.11) | Learned per-neighbour weights, e.g. 0.05 for a wrong one (Fig. 8, p.10) | Per-neighbour outlier confidence; removing it costs 1.3 mAP (p.6) |
| Gain from the neighbour step | Rank-1 / mAP 68.6 / 60.1 to 75.8 / 71.6 (Table 3) | 56.5 / 48.6 to 69.5 / 59.8 (Table VI) | mAP / Rank-1 44.0 / 59.1 to 64.2 / 67.6 (Table 4) |
| Cost | 0.43 ms per image; 12.28 G memory for gallery patch tokens (Table 8) | 0.12 ms per image (p.9) | Not stated |

**What they share with our plan:** a first search, then fusing the neighbours' features with the query's, then searching with the new vector. That part is not new.

**What none of the three does:**
- They take the occlusion mask as given (all three detect it).
- They predict the hidden patches' features against a clean-photo target. None has such a target, because real occlusions have no ground truth.
- They apply a per-patch confidence to *reconstructed* features in pooling and attention. FRT embeds visibility at the input only; NFR's confidence is per neighbour.
- They use several guesses whose disagreement flags uncertain queries.

**Dependence on gallery size.** FRT's gain grows with gallery images per identity: Rank-1 / mAP 45.2 / 47.1 with 3 images, 70.7 / 61.3 with 15 (Fig. 7, p.9). NFR assumes an unoccluded image of the same person exists (p.1).
