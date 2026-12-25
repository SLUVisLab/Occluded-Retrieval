# Learned infill for a known encoder: prior-work search

*2026-12-22. Scope: who already trained, or proposed to train, what goes into the hidden region so that a known embedding model searches best. The idea is `abby621`'s: a small learned infill, specific to the encoder, that need not look natural; the encoder is frozen first, and later the fill and the encoder are trained together. This extends [`stage3-arxiv-review.md`](stage3-arxiv-review.md) and [`stage3-fill-fusion-prior-work.md`](stage3-fill-fusion-prior-work.md) and does not repeat them. How each paper was checked is in the `Read` column: **full** = full text read end to end; **part** = full text opened, searched by keyword, and the named sections read; **abs** = abstract page only; **fetch** = page read through a summarising fetch tool; **index** = search-engine or index summary only, so treat it as a lead and not as evidence. Updated on 2026-12-25 with ID-GAN and two papers of this research group, all read in full from copies supplied by the project owner.*

Terms follow the glossary. **Encoder**: the image embedding model that turns a photo into a vector. **Frozen**: its weights do not change. **Hole**: the region painted over. **Clean query**: the same photo with nothing hidden.

The five design options checked:

1. One learned fill for all photos (a colour, texture or pattern), optimised through the frozen encoder.
2. A fill per photo, made by a tiny network that reads the visible pixels; colour or texture, not realistic.
3. A small inpainting generator trained through the frozen encoder with an embedding-matching or retrieval loss, with or without a pixel loss.
4. No trained model: optimise the hole's pixels for each query, through the frozen encoder, at search time.
5. Train the inpainter and the encoder together.

"Not found" never means "new". It covers only the searches in section 8, and a short search is weak evidence.

## 1. What came out

- **This research group did not propose the idea in any paper read here.** The nearest sentence is in Black et al., WACV 2020: the best fill for search "may not necessarily correspond with the most visually-appealing inpainting method". That supports the idea and must be credited. It is an observation about existing inpainters, not a proposal to train one.
- **Option 3 is published, for faces and for street photos.** GFIH (Yang et al., 2023) is occluded *retrieval* with a frozen encoder, a fixed gallery and a loss that adds an embedding term to the inpainting terms. Sun et al., 2023 do the same for matching street photos to a satellite gallery.
- **The size of the gain differs a lot between those two.** Over the same generator without the embedding loss, GFIH gains +.007 to +.017 mAP. Sun et al. gain +7.3 points Recall@1. In GFIH most of the gain comes from filling the hole at all.
- **One such fill was tested on recognisers that it was not trained through, and its gain carried over.** ID-GAN (Ge et al., 2020) trains an inpainter through one face recogniser. Compared with the same inpainter without its identity loss, four other recognisers gain 0.4 to 1.4 points as well. A triplet form of that loss helped only the recogniser used in training, and lowered the other four. All of its fills had to look like real faces. See section 3.
- **Everyone found in option 3 still wants the fill to look real.** No paper found trains a hole fill for retrieval and drops the realism goal. Outside inpainting this has been done: Haris et al., 2018 train super-resolution with the detection loss only and get almost all of the gain, with visibly bad images.
- **Option 1 has one success and one failure, both with frozen CLIP on masked crops.** Learned *tokens* in the masked patches helped (OVSeg, +4.7 mIoU). Learned *pixels* and a single mask token failed to train in Xu et al., 2022.
- **No learned fill was found on an occlusion-trained encoder, on hotel rooms, or trained through a DINO-family encoder.** The nearest is an optimised whole image matched to a DINOv3 vector (section 6).

## 2. Section A: this research group

Every group paper available was searched for: an inpainter trained for retrieval, a fill chosen for the encoder, joint training, and learning what to put in the hole.

| Paper | Read | What it says that bears on the idea | Proposes the idea? |
|---|---|---|---|
| Black, Keshavarz and Souvenir, WACV 2020 (10.1109/wacv45572.2020.9093362) | part: abstract, method, discussion, conclusion | p. 1066: "The best censoring approach for image search may not necessarily correspond with the most visually-appealing inpainting method; it may also depend on the problem domain." It also notes that the best method, DF-Net, "was the only learning-based method evaluated that did not employ adversarial loss". | **No, but the nearest.** Existing inpainters are compared "as a pre-processing step". None is trained for retrieval. The conclusion names no future work of this kind |
| Black, Keshavarz and Souvenir, IJCV 2021 (10.1007/s11263-020-01403-1) | full, in an earlier pass; the discussion, recommendations and conclusion again for this one | p. 994: inpainting methods can be used "with any image search engine as they do not require access or modification to the training process and/or stored features". p. 994, on why fills can lose: "The inpainted artifacts may have negatively affected the feature representation more than the constant black mask". p. 996, for people and faces: "the training strategy appears to be the determining factor", meaning the inpainter should be trained on masks like those in the queries | **No.** The first quote is the opposite design: an inpainter that knows nothing about the encoder. p. 996 also says that for indoor scenes "inpainting metrics on typical benchmarks serve as a reasonable proxy for retrieval performance", which is evidence *against* needing an encoder-specific fill |
| Stylianou et al., AIPR 2015 (10.1109/aipr.2015.7444535) | full | PDF p. 5, future work: with a CNN "it is less clear how to encourage the search to focus on the background. This is an interesting area of future work." | No. Names the problem, not this answer |
| Stylianou, Schreier, Souvenir and Pless, AIPR 2017 (10.1109/aipr.2017.8457947) | full | PDF p. 6, future work: "our training images can be rotated, cropped, and have regions masked off" | No. This is occlusion training |
| Hotels-50K, AAAI 2019 (1901.11397); WACV 2019 (1901.00536); TraffickCam, 2019 (1910.03455) | part: conclusions and keyword search | Nothing on a trained fill or joint training | No |
| Later group papers: 1909.07464, 2007.12749, 2505.21647, 2601.17535, two WACV papers (2022, 2024) and one CVPR workshop paper (2025) | part: keyword search only | No future-work sentence on inpainting, occlusion or fills | No |
| Bhavanasi and Stylianou, "Hotel Recognition Using Object Ensembles", AIPR 2023 (10.1109/aipr60534.2023.10440661) | full | p. 4: "we leave the occlusions untouched in both the full image and object-centric approaches". One hotel classifier per object type, on crops of the visible objects. Inpainting and filling are not mentioned | No |
| Gallai and Stylianou, "imgs2imgs", AIPR proceedings, 2026 (10.1007/978-3-032-18474-0_38) | full | Makes the same edit to an object in two photos of one scene, with existing models and no training. It starts from the original pixels. No hidden region and no search | No |
| IEEE Spectrum article on the deployed system, 26 November 2025 (https://spectrum.ieee.org/traffickcam-human-trafficking-hotel-ai) | full, in an earlier pass | The deployed search erases the region, then fills it with an inpainting model that produces natural-looking texture | No mention of a fill tuned to the encoder |

**Reading.** The group owns the comparison (fill against mask, eight inpainters, on Hotels-50K), the finding that image-quality scores do not always track search quality, and occlusion training. It does not own, in anything read here, an inpainter trained through the encoder. Items by the group that could not be read are listed at the end.

## 3. Section B: inpainting trained through a recognition or retrieval network

"Natural?" asks whether the output is meant to look real.

| Paper | Read | Setting and what is learned | Recogniser frozen? | Natural? | Headline result | Missing for our setting |
|---|---|---|---|---|---|---|
| **GFIH.** Yang, Tian, Ng, Wang, Gao and Kwong, "Generative face inpainting hashing for occluded face retrieval", IJMLC 2023 (10.1007/s13042-022-01723-3) | full | **Occluded face retrieval.** Generator trained with adversarial + reconstruction + "hash bits" loss: the code of the filled photo is pulled to the code of the clean photo (Eq. 4, 5). The hole starts as "constant mean value" | **Yes.** Network and gallery codes "remain unchanged during the whole generator learning process" | Yes, "realistic and coherent" | mAP, CelebA-1K, 128 bits: see the table below | Aligned faces at 128x128, small CNN hash codes, no occlusion-trained encoder, no unrealistic fill |
| **Sun et al.** Sun, Ma, Guo, Zou, Song, Lin and Yu, "Coarse-to-fine Task-driven Inpainting for Geoscience Images", IEEE TCSVT 2023 (2211.11059; 10.1109/tcsvt.2023.3276719) | part: method, losses, experiments, conclusion | **Occluded street photo to a clean satellite gallery (CVUSA)**, plus scene recognition and segmentation. Inpainter trained with L1 + LPIPS + GAN + task loss | **Yes**, "pre-trained on clean images", used only in training | Yes | CVUSA R@1: clean 82.34, occluded 24.55, their inpainter without the task loss 68.20, with it 75.46, full method 75.69. PSNR hardly moves (28.47, 28.34, 28.37) | Task loss is classification over places, not vector matching; no foundation ViT; no occlusion-trained encoder; no person-shaped hole |
| VRSTC. Hou, Ma, Chang, Gu, Shan and Chen, CVPR 2019 (1907.08427) | part | Video person re-identification. Completion network trained with reconstruction + adversarial + identity-guider loss | Yes while the inpainter trains; the re-ID network is then retrained on filled frames | Yes | Rank-1 on MARS 86.1 to 88.5 for the whole method. The realism losses "only slightly improve the performance"; the identity guider adds more | Neighbouring video frames can show the hidden part; the re-ID network is trained and tested on the filled dataset, so the encoder is not the original one |
| ID-GAN. Ge, Li, Zhao and Zeng, "Occluded Face Recognition in the Wild by Identity-Diversity Inpainting", IEEE TCSVT 2020 (10.1109/tcsvt.2020.2967754) | full | Occluded face verification: do two photos show the same person? Inpainter trained with pixel + face-structure + two adversarial losses + a loss through a face recogniser (VGGFace). That loss pulls the features of the filled photo to those of the same photo unoccluded, at two layers, and adds a term on the distance to the mean feature of that person | **Not stated.** "Pre-trained"; no update of it is described, but the paper never says that it is frozen | Yes, "photorealistic and identity-preserving" | Accuracy with the recogniser used in training: occluded 83.20, without the identity loss 92.50, with it 93.58, unoccluded 98.95. Four other recognisers: see the table below | Faces with one white 48x48 square at 128x128; no gallery; never without the pixel and realism losses |
| Li, Zhang, Wang, Zhang and Zhang, "Recovery-Based Occluded Face Recognition by Identity-Guided Inpainting", Sensors 2024 (10.3390/s24020394) | part | Inpainter trained with identity + reconstruction + attribute + GAN losses through ArcFace trained on unoccluded faces | Yes | Yes | LFW verification, 64x64 block: occluded 85.28; standard inpainter 91.92; plus cosine identity loss 92.19; theirs 94.13. On random masks the cosine loss *lowered* it, 95.00 to 93.80 | Faces, verification |
| Zhao, Chen, Xing, Li, Bessinger, Liu, Zuo and Yang, BMVC 2018 (1807.08772) | part | Face completion with a VGG-Face feature loss against a reference photo of the person | Yes | Yes | Not extracted | Needs a reference photo |
| Santos, Santiago and Marques, 2026 (2605.16696) | part | Adapter on frozen Stable Diffusion 1.5, identity losses through frozen ArcFace | Yes | Yes | Not extracted | Faces; large generator |
| IReFace. Mahmoud, Abdalla, Kasem and Kang, Mathematics 2026 (10.3390/math14234498) | fetch | Face inpainting with an identity loss through a frozen recogniser | Yes | Yes | Not extracted | No retrieval |
| Bescos, Cadena and Neira, "Empty Cities", IEEE T-RO 2020 (2010.07646; 10.1109/TRO.2020.3031267) | part | Removes cars and people from street scenes for localisation. Adds a loss on hand-made ORB features | Fixed feature, not a trained encoder | Yes | The loss gives "slightly worse inpainting results according to L1, PSNR and SSIM metrics, but renders this approach more useful for both localization and mapping" | Feature loss is not the retrieval encoder |
| Teper, Açıkalın, Gündoğmuş and Şahin, AICCC 2025 (10.1145/3789982.3790067) | part for this pass | Occluded face retrieval with off-the-shelf inpainters | Yes | Yes | p. 360 asks for "identity-aware training objectives, adaptive embedding strategies, or joint optimization of inpainting and retrieval components"; p. 361 names training inpainters with identity constraints | **Names options 3 and 5 as future work**, for faces |

**GFIH, the comparison that matters.** Context Encoder (CE) has almost the same generator without the hash loss ("similar to the CE model except the loss functions"), so the last step isolates the embedding loss as well as a published table can.

| Occlusion (CelebA-1K, 128 bits, mAP) | No fill | CE fill | GFIH fill | Gain from the embedding loss |
|---|---|---|---|---|
| hat | .090 | .226 | .237 | +.011 |
| glasses | .149 | .258 | .270 | +.012 |
| face mask | .189 | .368 | .385 | +.017 |
| hat + glasses | .056 | .132 | .147 | +.015 |
| glasses + mask | .079 | .185 | .192 | +.007 |
| hat + mask | .042 | .248 | .255 | +.007 |
| real masks (MFRD) | .083 | .351 | .363 | +.012 |

A stronger general inpainter (MAT) sometimes beats GFIH on the smaller CelebA-1H set: .402 against .345 for hat + glasses, and .471 against .436 for glasses + mask.

**ID-GAN, the comparison across recognisers.** Accuracy in % on 6,000 pairs of LFW photos (Table III, p. 9). The inpainter was trained through VGGFace only.

| Recogniser | Occluded | Without the identity loss | With it | Gain | Triplet loss instead | Unoccluded |
|---|---|---|---|---|---|---|
| VGGFace, used in training | 83.20 | 92.50 | 93.58 | +1.08 | 92.63 | 98.95 |
| CenterLoss | 74.32 | 87.77 | 88.68 | +0.91 | 86.98 | 99.28 |
| SphereFace | 75.42 | 85.00 | 86.02 | +1.02 | 84.57 | 99.42 |
| VGGFace2 | 89.15 | 96.12 | 96.53 | +0.41 | 95.52 | 99.53 |
| ArcFace | 85.80 | 95.06 | 96.47 | +1.41 | 94.47 | 99.82 |

As in GFIH, most of the gain comes from filling the hidden region at all (7 to 13 points). Three limits. No repeated runs or intervals are given. It is unclear what the version without the identity loss still contains: p. 5 describes the feature comparison with the unoccluded photo as a perceptual loss and the identity-diversity loss as an extra on top, while p. 9 says that this version "is trained without identity concerning loss". So the table may not isolate the embedding loss of option 3. And the recognition loss has a small weight (0.0002, against 1 for the pixel loss and 300 for each adversarial loss).

Two neighbours repair something other than the pixels. Boutros, Damer, Kirchbuchner and Kuijper (2103.01716, abs) put a small network *after* a fixed face recogniser and repair the vector. PhiJEPA (Yamada and Tsai, 2611.27516, part) completes the hidden tokens of a frozen encoder, and reports that "DINOv2-B benefits little from either tested completion method".

## 4. Section C: learned fills that are not meant to look natural

### One pattern for all images (option 1)

| Paper | Read | What is learned | Network frozen? | Headline result | Missing for our setting |
|---|---|---|---|---|---|
| **OVSeg.** Liang, Wu, Dai, Li, Zhao, Zhang, Zhang, Vajda and Marculescu, CVPR 2023 (2210.04150) | part: Sections 3.3, 4.3, A.5 | Learned tokens, one per position, that replace fully masked patches ("mask prompt tuning") | **Yes**, CLIP | ADE-150 mIoU 21.8 to 26.5 with the learned tokens alone; full fine-tuning 28.8; both 29.6 (Table 3) | Tokens, not pixels. The *background* is masked, not an occluder. Classification of crops, not retrieval |
| **Xu et al.** Xu, Zhang, Wei, Lin, Cao, Hu and Bai, ECCV 2022 (2112.14757), supplement Section 3.1, Table 12 | part | Five background fills for frozen CLIP: keep, zero, dataset mean, learnable pixels, mask token | **Yes** | hIoU: keep 9.3, zero 17.2, mean 18.3, **learnable pixels "Failed", mask token "Failed"**. Learned fills are "very unstable and usually leads to negative impact" | Same as above. A direct warning for option 1 in pixel space |
| Optimal ablation. Li and Janson, 2024 (2409.09951) | part | The constant that changes a model's output least when it replaces a component. This is the aim of option 1, written as a formula | Yes | By construction, no worse than mean, zero or resampled values on the data it is fitted to (Prop. 2.3) | Inside language models, not pixels or retrieval |
| Ren, Zhou, Chen and Zhang, ICLR 2023 (2105.10719) | part | "Baseline values" that stand for a missing input; on CIFAR-10 a learned colour per 4x4 cell (Appendix G.8) | Yes | Used to explain a network, not to raise accuracy | Different objective |
| Bahng, Jahanian, Sankaranarayanan and Isola, "Exploring Visual Prompts", 2022 (2203.17274) | part | One pixel pattern added to every image | Yes, CLIP | A fixed-position frame beats patches at random positions (Fig. 6) | **Warning for us: our holes move.** Adds to an image, does not fill a hole |
| Salman, Ilyas, Engstrom, Vemprala, Madry and Kapoor, "Unadversarial Examples", 2020 (2012.12235) | part | Patches and textures that make an object easier to recognise | Yes | A patch 20 times smaller than the image adds 26.3 points of ImageNet accuracy | Patches are **per class**, chosen knowing the label. A search query has no known hotel |
| Wang, Yin, Hu, Liu, Tao, Qin, Liu and Tao, "Defensive Patches", CVPR 2022 (2204.06213) | part | Helpful patches per class | Yes | More than 20% accuracy gain | Same limit |

Related and only named here: Elsayed, Goodfellow and Sohl-Dickstein, "Adversarial Reprogramming" (1806.11146, index), and Jia et al., "Visual Prompt Tuning" (2203.12119, index).

### A pattern per image (option 2)

| Paper | Read | What is learned | Network frozen? | Missing for our setting |
|---|---|---|---|---|
| BlackVIP. Oh, Hwang, Lee, Lim, Jung, Jung, Choi and Song, CVPR 2023 (2303.14773) | part | A small network makes an input-dependent pixel pattern | Yes, black box | Added over the whole image, no hole; classification |
| Cai, Ye, Feng, Qi and Liu, "Sample-specific Masks", 2024 (2406.03150) | abs | A small ConvNet weights a shared pattern for each image | Yes | Same |
| Prompt Generation Networks. Loedeman, Stol, Han and Asano, BMVC 2024 (2210.06466) | index | A network makes input-dependent prompts | Yes | Same |
| Le Morvan, Josse, Scornet and Varoquaux, NeurIPS 2021 (2106.00311) | part: Section 4 | Theory. For a fixed predictor, a fill exists that makes prediction optimal. It is generally not the most likely content, and it can be hard to learn because it may jump (Section 4.3) | Yes, and joint | Numbers in a table, not images. **This is the published argument for "the best fill need not look natural"** |

### What the fill colour does to a DINO encoder

Meivar and Avidan, "Object-Only Is Not Context-Free", WACV 2027 (2611.01962, part) test hand-made fills behind a cut-out object in retrieval. The encoder "folds this fill back" into the object's vector. Changing the fill (grey, zero, blur, shuffled pixels) barely changes which backbone is best, but it does change the scores. For DINOv2-G and DINOv3-L, a blurred fill keeps 9 to 12 points more than grey, but the gain vanishes when the same pixels are shuffled, so it comes from the real surround showing through. We do not have that inside a hole. The paper gives no score change for one flat colour against another, and nothing is learned.

### Pixels rewritten for privacy

Ren, Lee and Ryoo, "Learning to Anonymize Faces for Privacy Preserving Action Detection", ECCV 2018 (1803.11556, part) train a network to rewrite face pixels so that identity is lost "with minimal effect on action detection performance". It is the closest paper found to "hide on purpose, then choose the pixels for the task". The network sees the original face and the detector is trained in the same loop. No retrieval.

## 5. Section D: restoration trained for a downstream task

| Paper | Read | What is learned | Downstream frozen? | Natural? | Headline result |
|---|---|---|---|---|---|
| **Jenicek and Chum, "No Fear of the Dark", ICCV 2019** (1908.08999) | part | **Retrieval.** A network normalises lighting before the retrieval CNN; contrastive loss | **All three regimes compared**: frozen, only the encoder trained, joint with alternating updates | No need | mAP average / Tokyo 24/7: baseline 69.9 / 79.4; encoder fine-tuned with no normaliser 71.1 / 83.5; normaliser trained through the frozen encoder 71.0 / 83.2; joint 72.1 / 86.5; **hand-made CLAHE + trained encoder 72.4 / 87.0** |
| Haris, Shakhnarovich and Ukita, "Task-Driven Super Resolution", 2018 (1803.11316) | part | Super-resolution through a detector | Yes | Compared | VOC mAP at 4x: pixel loss only 53.6; **detection loss only 61.0** (PSNR falls from 26.67 to 17.02); pixel loss + small detection loss 62.2 |
| Son, Kang, Kim, Cho and Kwak, URIE, ECCV 2020 (2007.08979) | part | Small enhancer trained with the recognition loss | Yes | **No**, trained for recognition "instead of perceptual quality" | Corrupted ImageNet, ResNet-50: +14.5 points on seen and +7.4 on unseen corruptions; the same network with a pixel loss +3.9 and +0.2 |
| Liu, Wang, Zhou, Shen, Kang, Shelhamer and Darrell, IEEE TPAMI (1910.09185) | part | Image processing with a recognition loss, or by matching the recogniser's outputs on the clean image (Eq. 4) | Yes | Yes | Super-resolution, ImageNet: plain 52.6, recognition loss 61.8, output matching without labels 61.3. The gain carries over to other networks |
| Liu, Wen, Liu, Wang and Huang, IJCAI 2018 (1706.04284) | part | Denoiser with pixel + task loss | Yes | Yes | VGG top-1 at noise level 60: separate 50.1, with the task loss 59.2 |
| Kim, Oh and Lee, SR4IR, CVPR 2024 (2404.01692) | part | Super-resolution and recogniser, alternating | Each in turn | Yes | Not extracted |
| Talebi and Milanfar, "Learning to Resize", ICCV 2021 (2103.09950) | part | Resizer trained jointly with the classifier | No, joint | **No**: images "do not necessarily give better visual quality, but instead improve task performance" | Not extracted |
| Diamond, Sitzmann, Julca-Aguilar, Boyd, Wetzstein and Heide, "Dirty Pixels", ACM TOG 2021 (1701.06487; 10.1145/3446918) | part | Image processing and classifier end to end | No, joint | **No** | Lower PSNR and SSIM, better accuracy |
| Li, Ge, Zhang and Li, "Look Through Masks", ACM MM 2020 (2409.12385) | part | **Faces under masks.** GAN completion, plus a recogniser adapted to completed faces by distillation from a frozen teacher | Teacher frozen, student trained | Yes | Not extracted |

Also seen: Anoosheh et al., night-to-day translation for localisation (1809.09767, abs); Pang et al., ICE, one input corrector for many frozen models (2612.05649, abs); Lee et al., TaskTok (2606.26615, index); Sharma et al. (1710.07558, index).

## 6. Section E: optimising the pixels at search time

| Paper | Read | What is optimised | Network frozen? | What it needs or shows |
|---|---|---|---|---|
| **Santurkar, Tsipras, Tran, Ilyas, Engstrom and Madry, "Image Synthesis with a Single (Robust) Classifier", 2019** (1906.09453) | part: Section 3.2 and Fig. 12 | **The image, per photo, by gradient steps through a classifier, with a penalty that keeps the pixels outside the hole** (Eq. 3) | Yes, but it must be an adversarially trained classifier | Needs the class label, which "can typically be accurately predicted by the classifier itself". The goal is a plausible picture; no recognition or search gain is measured |
| Tolias, Radenovic and Chum, "Query with a Flower to Retrieve the Tower", ICCV 2019 (1908.09163) | part | The whole query image, so that its vector matches that of a *different*, hidden query | Yes, retrieval CNNs | Search works almost as well as with the real query. **Needs the clean query's vector**, which we never have. For us it is an upper bound |
| Gupta, Adami and Dolson, 2026 (2611.31344) | part | A meaningless-looking image matched to a query's vector | Yes, DINOv3 included | Shows that content need not look natural for a DINOv3 search. Also needs the clean vector; about 80 minutes per image without gradients |
| Xiu, Lu, Chen and Li, PredErase, 2026 (2609.00956) | part | The latents of a frozen FLUX.2 fill model, per image, towards features that a frozen I-JEPA **predicts** for the hole | Yes | The only answer found to "what is the target when no clean photo exists". Goal is realistic removal; no retrieval |
| Xing, Zhao and Sebe, CVPR 2025 (2503.03613) | part | A small change to the test image, no labels | Yes, CLIP | For robustness to attacks, not holes |
| Chen and Wu, TTT-Embed, 2026 (2608.12569) | abs | A small vector added to the query's vector | Yes, and the index too | The vector is changed, not the pixels |

Test-time training with masked autoencoders (2209.07522) is in the older review. Bansal et al., "Universal Guidance" (2302.07121, index) is the general recipe for steering a diffusion model with a fixed network.

**The snag for option 4.** Matching the clean query's vector is impossible at search time, because the clean query is what is hidden. Any objective has to be a stand-in: the encoder's own guess (Santurkar et al.), a predicted feature (PredErase), or the top search results. The last one is query expansion, which already hurt in this project's stage-3 probes.

## 7. What this means for each option

- **Option 1.** Cheap to test, with a clear published warning. Compare against the mean colour, which was the best hand-made fill in Xu et al. too. If pixels fail to train, OVSeg suggests learning tokens instead, but this project has already tried a learned mask token with LoRA adapters, so a token version adds little.
- **Option 2.** The part that was not found is the combination: a tiny network, a hole, a fill allowed to look wrong, and retrieval. Each ingredient is published. Credit Le Morvan et al. for the argument and URIE for "train for the recogniser, not the eye".
- **Option 3.** Credit GFIH and Sun et al. first, in any write-up, and ID-GAN, which is earlier but verifies faces and has no gallery. What a hotel experiment could add is the comparison they do not make: embedding loss only, pixel loss only, both; and all of it on an occlusion-trained encoder. The control that matters is the same generator without the embedding loss, because in GFIH that control already has most of the gain. ID-GAN shows a second test worth making: score the same fills through encoders that they were not trained through.
- **Option 4.** Run it first as a ceiling, using the clean vector as the target (Tolias et al.). It says how much any fill could recover through this encoder. It is not a usable search method in that form.
- **Option 5.** For retrieval, joint training beat the frozen version by about one point of average mAP in Jenicek and Chum, and a hand-made step did as well. In OVSeg, training both at once (29.0) was slightly worse than fine-tuning first and learning the fill second (29.6). With a fixed gallery, only the query-side encoder may change, or the gallery must be encoded again.

## 8. Search log

About 30 web searches on 2026-12-22, technical terms and paper titles only. Themes: inpainting with a retrieval, identity, descriptor or matching loss through a frozen network; task-driven, task-aware and recognition-aware inpainting; joint inpainting and re-identification; learnable fill value, mask token or background colour for frozen CLIP and DINO; optimal replacement colour; visual prompts and per-image prompt generators; unadversarial and defensive patches; privacy fills with small task impact; place recognition with inpainting; shoeprint and fingerprint inpainting; restoration with a retrieval loss; test-time optimisation of hidden pixels or of the query; diffusion guided by a frozen encoder; dissertations by the authors of the two Black et al. papers.

Citation lists: OpenAlex for Black et al., 2020 (14 citing titles), GFIH (4) and Sun et al. (16); Semantic Scholar for Black et al., 2021 (1). Author lists: arXiv for three of the group's senior authors and OpenAlex since 2021, screened by title and abstract. No abstract mentions a trained fill.

Added on 2026-12-25: two searches for an open copy of GEARS (title; authors and topic). None found.

Correction for the older note: `stage3-fill-fusion-prior-work.md` lists GFIH as not opened (403). It is open access as PMC9715423 and was read in full here. It is a closer precedent than that entry suggests.

## 9. Verdicts

Rule used. **Someone else's**: a paper was read that does this to a hidden region, for retrieval, through a frozen encoder. **Re-test in a new setting**: papers were read that do this to a hidden region, or do it for retrieval, but not both. **Not found in this search**: no paper found puts this kind of fill in a hidden region, for any task.

| Option | Nearest prior work | Verdict |
|---|---|---|
| 1. One learned fill for all photos | OVSeg (2210.04150): learned tokens in masked patches, frozen CLIP, worked. Xu et al. (2112.14757): learned pixels in the masked region, frozen CLIP, failed. Optimal ablation (2409.09951) for the aim of changing the encoder's output least | **re-test in a new setting**. Not found for retrieval |
| 2. A per-photo, unrealistic fill from a tiny network | BlackVIP (2303.14773) for the per-image pattern; URIE (2007.08979) and Jenicek and Chum (1908.08999) for a whole-photo corrector trained through a frozen classifier or retrieval encoder; Le Morvan et al. (2106.00311) for the theory | **not found in this search**. Every ingredient is published, so claim only the combination |
| 3. A small inpainter trained through the frozen encoder | GFIH (10.1007/s13042-022-01723-3) for occluded retrieval with a frozen encoder and fixed gallery; Sun et al. (2211.11059) for street-to-satellite retrieval. Earlier, for verifying faces and with a recogniser that is not said to be frozen: ID-GAN (10.1109/tcsvt.2020.2967754) | **someone else's**. On hotels it is a re-test. The version with *no* pixel or realism loss was not found for inpainting, ID-GAN included; it exists for super-resolution (1803.11316) |
| 4. Optimising the hole's pixels per query at search time | Santurkar et al. (1906.09453) for the hole and the frozen classifier; Tolias et al. (1908.09163) for pixels optimised through a retrieval network; PredErase (2609.00956) for a predicted target | **re-test in a new setting**. A search gain from it on occluded queries was not found, and there is no true target at search time |
| 5. Training the inpainter and the encoder together | Jenicek and Chum (1908.08999) for retrieval, lighting instead of holes; Look Through Masks (2409.12385) for occluded faces, in stages; Teper et al., 2025 name it as future work | **re-test in a new setting** |

## 10. What was not checked

- **Group items not read:** "GEARS: Generative Edit Agent for Retrieval and Synthesis" (Robbins, McPeak and Pless, AIPR proceedings, 2026, 10.1007/978-3-032-18474-0_5), which has no readable abstract; the 2018 thesis. No dissertation by the first two authors of Black et al. was found. The first author's index record mixes several people and was not screened.
- **Relevant papers seen only in an index:** shoeprint inpainting for matching (10.1016/j.ins.2022.03.080); Semenkov et al., IEEE Access 2024 (10.1109/access.2024.3350038); TaskTok (2606.26615); Prompt Generation Networks (2210.06466); a survey of prompt-based adaptation (2510.13219); latent anonymisation (2511.08666).
- **Areas not searched properly:** patents, Google Scholar citing lists, medical, fingerprint and iris inpainting, and non-English work.
- **Depth:** most papers were read in part, so a relevant ablation in an appendix could have been missed. "Not extracted" means the result was not copied, not that there is none.
- **Strength of "not found":** option 2 and the no-realism version of option 3 rest on about 30 web searches in one day. Search again before claiming either one.
