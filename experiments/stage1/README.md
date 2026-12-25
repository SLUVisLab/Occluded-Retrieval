# Experiment 1: Using the occlusion mask or a prompt instead of repainting

_Called **stage 1** in the folder names, run ids and notes. Finished on December 19, 2026. Measured on the dev split only; the test queries are untouched._

## Premise

Experiment 1 is the first experiment on Hotels-50K photos. It asks whether a frozen image encoder can be stopped from relying on the hidden part of an occluded query, either by using the occlusion mask or by using a text prompt, and whether either approach can match repainting the hidden part with FLUX.

## What is an occluded query?

TraffickCam is a system for finding the hotel in which a photo of a trafficking victim was taken ([Stylianou et al., 2015](https://doi.org/10.1109/aipr.2015.7444535); [Stylianou et al., 2017](https://doi.org/10.1109/aipr.2017.8457947); [Stylianou et al., 2019](https://arxiv.org/abs/1910.03455)). Travelers contribute photos of their hotel rooms through a phone app, and investigators search them, along with other public hotel photos, on a separate website. Before searching, an investigator masks anything sensitive in the photo, above all the victim, so part of the query photo is missing. Hotels-50K is a public dataset of hotel-room photos built for this task ([Stylianou et al., AAAI 2019](https://arxiv.org/abs/1901.11397)), and its test set imitates the masked person by giving each occluded test photo an **occlusion mask**: an image the same size as the photo in which every pixel is marked as either hidden or visible. The occlusion masks come in three sizes, `low`, `medium` and `high`, according to how much of the photo they hide.

The simplest occluded query, known as the **black-mask query**, is the dataset's own occluded file, in which the hidden pixels are painted black. This causes trouble for a Vision Transformer, which cuts a photo into small square patches and lets every patch attend to every other. Nothing tells the encoder that the black patches are missing rather than a dark wall or a black couch. They shape the embedding like any other part of the room, and through attention they also leak into the visible patches.

## Methods compared

There are two broad ways to deal with the hidden region: repaint it before the photo reaches the encoder, or fix the loss of information inside the encoder. Experiment 1 also tests a third option, steering the encoder with a text prompt. This is where these approaches first meet on hotel photos in this project, and the result decided what every later experiment would have to beat.

```mermaid
flowchart LR
    Q["Occluded photo<br/>+ occlusion mask"] --> K["Leave the hidden<br/>patches black"]
    Q --> F["FLUX repaints<br/>the hidden part"]
    Q --> D["Remove the<br/>hidden patches"]

    K --> E1["Frozen encoder"]
    F --> E2["Frozen encoder"]
    D --> E3["Frozen encoder"]

    E1 -->|"average all patches"| R1["Black-mask query<br/>(nothing done)"]
    E1 -->|"average only the<br/>visible patches"| R2["Mask-aware pooling"]
    E2 -->|"average all patches"| R3["Inpainting with FLUX"]
    E3 -->|"average what is left"| R4["Visible-token encoding"]

    R1 & R2 & R3 & R4 --> S["Search the gallery"]
```

_Where each method acts, shown for the hotel-trained encoder, whose retrieval vector is an average of its patches. Text prompts act inside the encoder and are not drawn._

### Inpainting with FLUX

The first approach repaints the hidden region in a process known as inpainting. The lab member who ran the project's first experiment, called *the baselines author* in this repo, compared several inpainters and found that FLUX.1 Fill, a large text-guided image generator, is the best one for this task ([tables](../../notes/results/hotels-50k-baselines.md)). We call that first experiment the baseline experiment. FLUX is asked to fill the hidden region with "an empty hotel room", and only pixels inside the occlusion mask change. The result looks like a complete photo, but the filled region is invented: it shows a plausible room rather than the real one. Generating it takes about 6.6 seconds per query on an A100.

### Using the occlusion mask inside the encoder

The second approach, suggested by a collaborator at WashU, fixes the loss of information inside the encoder instead of editing the photo. Experiment 1 tests two training-free ways of doing this with the occlusion mask:

- **Mask-aware pooling** runs the encoder on the black-mask query as usual, but when the final patch outputs are averaged into the retrieval vector, the patches that fall inside the occlusion mask are left out.
- **Visible-token encoding** removes those patches before the encoder runs, so the encoder only ever processes real pixels and the visible patches cannot attend to the hidden ones at all.

Neither method changes the encoder's weights. The occlusion mask only decides which patches go in or which are averaged. A patch counts as hidden if any of its pixels is inside the occlusion mask.

Neither idea is ours:

- **Mask-aware pooling is a region search, which was published in 2019.** [Stylianou, Souvenir and Pless (WACV 2019)](https://arxiv.org/abs/1901.00536) showed that when an encoder averages its patch outputs, the similarity of two photos splits exactly into one part per region. They then searched with a chosen region by adding up only its parts. If the chosen region is everything except the hidden region, the ranking is the same as with mask-aware pooling. [Black, Stylianou, Pless and Souvenir (WACV 2022)](https://openaccess.thecvf.com/content/WACV2022/papers/Black_Visualizing_Paired_Image_Similarity_in_Transformer_Networks_WACV_2022_paper.pdf) extended this to Vision Transformers, including one of the same size as ours trained on Hotels-50K.
- **Visible-token encoding is the same idea as token dropping** in [Jain et al. (ICLR 2022)](https://arxiv.org/abs/2204.08945), who showed for image classification that a Vision Transformer handles missing regions better when their patches are dropped than when they are painted black.

The two WACV papers used regions to find particular objects and to explain matches. What Experiment 1 adds is using a region to leave out an occlusion, and comparing that with repainting it.

![Animation in two rows. With mask-aware pooling, all patches enter the encoder, the visible patches read the hidden ones, and the hidden outputs are then left out of the average. With visible-token encoding, the hidden patches are removed before the encoder, so no patch reads a hidden one.](../../docs/figures/stage1/mask_methods.svg)

_The two mask methods on a drawn example, for an encoder whose retrieval vector is an average of its patches. Inside the encoder, only the links between neighboring patches are drawn; in reality every patch can read every other._

### Steering with a text prompt

The third approach uses SteerViT from [Experiment 0](../steervit_stage0/README.md). Instead of using the occlusion mask, it steers the encoder toward the parts of the room that a text prompt names, such as "the carpet and flooring pattern", in the hope that the embedding then leans less on whatever is hidden. The same prompt is applied to every query and every gallery photo, so that their vectors stay comparable.

Focusing a hotel search on particular objects is not new either. Bhavanasi and Stylianou (["Hotel Recognition Using Object Ensembles"](https://doi.org/10.1109/aipr60534.2023.10440661), AIPR 2023) trained a separate model for each type of object, partly because the victim can hide much of the photo. A text prompt is a way to choose the object without training a model for it.

## Setup

### Dev split

Experiment 1 is measured on a development (dev) split of 1,000 occluded Hotels-50K test photos, one per hotel. Retrieval in Hotels-50K works by searching each query photo against a **gallery**: a collection of photos whose hotel is already known, so the hotels of the best-matching gallery photos are the answer. The gallery used here is the baseline experiment's, 24,554 clean photos from 3,466 hotels.

The dev photos are not taken from the gallery itself. They come from the Hotels-50K test set, and only from hotels that also appear in the gallery, so every query has a right answer to find. The baseline experiment's 2,000 test queries come from 1,589 of those hotels, and the dev split uses only the other 1,877. This keeps the two sets completely separate, so settings chosen on the dev split cannot have been tuned to a hotel that is later tested. That leaves 5,864 candidate photos. From the 1,877 hotels, 1,000 were picked at random, and then one photo was picked at random from each (seed 20261218).

The occlusions themselves are not sampled by us. Every Hotels-50K test photo already comes with three official occluded versions, one for each level, each with its own occlusion mask. In each version a silhouette-shaped region of the room is hidden, standing in for the person an investigator would mask. Each dev photo is used at all three levels, so the same 1,000 rooms are scored every time. Because the photos were chosen at random, the occlusion-mask sizes match those of the test queries:

| Median share of the photo hidden | `low` | `medium` | `high` |
| --- | --- | --- | --- |
| Dev split (1,000 queries) | 1.0% | 14.0% | 26.4% |
| Test queries (2,000) | 1.0% | 14.2% | 27.0% |

Before use, each occlusion mask is grown by 5 pixels at its edges, as in the baseline experiment, so that it also covers the halo of compression artifacts around the silhouette.

### Scoring

Each query is searched against the gallery, and the main score is recall at 10 (R@10): the share of queries for which a photo from the right hotel appears in the top ten results. R@1 and R@100 are defined the same way. Every difference between methods comes with a 95% confidence interval from a paired bootstrap, which re-draws the same 1,000 queries many times to see how much the difference moves by chance. An interval that excludes zero is called significant. At R@10 these intervals are about ±1.5 to ±2 points, so smaller differences cannot be told apart from chance.

### Reference queries

Each method is judged against two reference queries. The floor is the black-mask query: the occluded photo with nothing done to it. The ceiling is a **clean query**, made by pasting the real pixels back into the hidden region of the occluded file. The original unoccluded files are not used for this, because they were compressed differently from the occluded files and so differ from them by more than just the hidden region (see the [baseline checks](../baseline_checks/README.md)). Each method is reported as the share of the distance from floor to ceiling that it closes. For example, a method that scores halfway between the two closes 50% of the gap.

A third reference, the **white-mask query**, paints the hidden region white instead of black, which is how TraffickCam's search website shows a hidden region. It runs alongside the black-mask query to check whether a conclusion depends on the color used to paint the hidden region.

### Encoders

Experiment 1 uses three frozen encoders, meaning that none of them is trained any further. All three are Vision Transformers of the same size (ViT-B); they differ in how they were trained.

**Plain DINOv2 ViT-B/14** is the model SteerViT is built on, and cuts each photo into patches of 14 × 14 pixels. It was trained on a broad collection of general images, with no hotel training, and its scores are low: below 8% R@10 for every query type when no prompt is used. It is included because SteerViT's prompts can only be tested on it. Its normal retrieval vector is the [CLS] token, a summary token that the encoder computes alongside the patches. Photos are resized to 336 × 336 pixels for it, which slightly squashes them rather than cropping them.

**The hotel-trained encoder** from the baseline experiment is the one that matters most. It is a DINOv3 ViT-B/16, with patches of 16 × 16 pixels, that was fine-tuned on photos from the Hotels-50K training hotels, none of which are test or dev hotels. It makes its retrieval vector in two steps. First, it averages the final outputs of its patches into a single vector of 768 numbers. Then it passes that average through a linear layer, a single learned weight matrix with no activation function, which reduces it to 512 numbers.

This encoder takes no text, so the early and late fusion described in Experiment 0 do not apply to it. The two mask methods do follow the same split, though. Mask-aware pooling uses the occlusion mask late: every block of the encoder runs on the full photo, so the hidden patches still affect the visible ones through attention, and they are only left out of the final average. Visible-token encoding uses the occlusion mask early: the hidden patches are removed before the first block, so they never affect anything. Photos are prepared for this encoder the same way as in the baseline experiment. The short side is resized to 224 pixels, and the center 224 × 224 square is kept.

**Plain DINOv3 ViT-B/16**, with no hotel training, is prepared the same way as the hotel-trained one and serves as a control. The two DINOv3 models have the same architecture and see the same pixels. They differ only in hotel training, which includes the final linear layer. A result that changes between them therefore comes from hotel training.

### Checks on the setup

Before trusting any comparison, we checked three things:

- **The scale is right.** On the hotel-trained encoder at `high`, R@1 on the dev split is 32.0 for clean queries and 20.7 for black-mask queries. The baselines author measured 32.3 and 20.2 on the test queries. These are different queries, so this confirms the scale and is not an exact reproduction.
- **Visible-token encoding is exact.** Keeping every patch gives the encoder's normal output, up to the rounding of half-precision (fp16) numbers.
- **The hidden patches really are gone.** With visible-token encoding on plain DINOv2, clean and black-mask queries score identically at every level, as they must if the encoder never sees the hidden region.

## Results

Names such as s1-03 refer to the list of runs in the [run index](#run-index) below. The results focus on `high`, because that is where the methods separate. At `low` and `medium`, neither FLUX nor a mask method beats the black-mask query significantly at R@10, on plain DINOv2 or on the hotel-trained encoder. Two differences do show at `medium` on the hotel-trained encoder: visible-token encoding is significantly *worse* than doing nothing (−2.0 [−3.7, −0.4]), and FLUX is ahead at R@1 (+2.4 [+0.9, +3.9]).

### Without hotel training, using the occlusion mask is as good as repainting

On plain DINOv2, both mask methods recover most of what the occlusion costs. They land slightly above FLUX, whichever way FLUX's vector is made, but not by enough to rule out chance.

| Query | How the vector is made | R@1 | R@10 | R@10 vs. black-mask |
| --- | --- | --- | --- | --- |
| Black-mask | [CLS] | 2.3 | 5.3 | (floor) |
| FLUX-filled | [CLS] | 3.3 | 6.2 | +0.9 [−0.3, +2.2] |
| FLUX-filled | average of all patches | 4.1 | 6.7 | +1.4 [−0.2, +2.9] |
| Black-mask | average of all patches | 3.6 | 6.2 | +0.9 [−0.6, +2.4] |
| Black-mask | mask-aware pooling | 4.1 | 7.3 | +2.0 [+0.4, +3.6] |
| Black-mask | visible-token encoding, [CLS] | 2.2 | 5.3 | +0.0 [−1.0, +1.0] |
| Black-mask | visible-token encoding, averaged | 3.8 | 7.7 | +2.4 [+0.8, +4.0] |
| Clean | [CLS] | 4.4 | 7.7 | +2.4 [+1.1, +3.7] |

_Plain DINOv2, `high`, 1,000 dev queries (run s1-02). Against FLUX with [CLS], mask-aware pooling is +1.1 [−0.4, +2.7] and averaged visible-token encoding is +1.5 [−0.1, +3.1]. Against FLUX with averaged patches, they are +0.6 [−0.5, +1.7] and +1.0 [−0.1, +2.1]._

How the vector is made matters as much as the occlusion mask. Removing the hidden patches does nothing for the [CLS] vector, but helps when the visible patches are averaged.

### With hotel training, FLUX wins clearly

On the encoder that matters, FLUX beats both mask methods at `high`:

| Query | How the vector is made | `low` | `medium` | `high` | `high`, vs. FLUX | Gap closed at `high` |
| --- | --- | --- | --- | --- | --- | --- |
| Black-mask | normal | 44.4 | 41.8 | 34.2 | −6.7 [−8.9, −4.6] | (floor) |
| White-mask | normal | 44.0 | 40.0 | 34.0 | −6.9 [−9.2, −4.7] | none |
| Black-mask | visible-token encoding | 44.0 | 39.8 | 36.5 | −4.4 [−6.4, −2.4] | 22% |
| Black-mask | mask-aware pooling | 44.0 | 42.9 | 38.3 | −2.6 [−4.5, −0.7] | 40% |
| FLUX-filled | mask-aware pooling | 43.9 | 42.8 | 40.6 | −0.3 [−1.4, +0.8] | 62% |
| **FLUX-filled** | **normal** | 44.2 | 42.5 | **40.9** | | **65%** |
| Clean | normal | 44.3 | 43.9 | 44.5 | +3.6 [+2.0, +5.2] | (ceiling) |

_Hotel-trained DINOv3, R@10, 1,000 dev queries (run s1-03)._

FLUX closes 65% of the gap between the black-mask and clean queries, against 40% for mask-aware pooling and 22% for visible-token encoding. The occlusion mask is still worth using when no inpainter is available: mask-aware pooling gains 4.1 points [+2.3, +5.9] over the black-mask query and generates nothing.

Three controls test how far this conclusion holds:

- **Hotel training widens FLUX's lead.** On plain DINOv3, which sees the same pixels, FLUX (10.1) and the mask methods (9.7 each) do not differ significantly. With hotel training, FLUX's lead over visible-token encoding grows by 4.0 points [+1.5, +6.5]. Its lead over mask-aware pooling grows by 2.2 [−0.2, +4.6], which could still be chance. A plausible reading, which we did not test, is that an encoder trained on hotel rooms can make use of the plausible room FLUX paints, while a generic encoder gets little from it.
- **It does not depend on how hidden patches are counted.** The rule above marks 52% of patches as hidden at `high`, so the mask methods throw away many real pixels. Hiding a patch only when more than half of it is inside the occlusion mask lowers that to 40%, and FLUX still wins (−2.3 for mask-aware pooling and −2.6 for visible-token encoding, both significant; run s1-03b).
- **It depends a little on the color of the hidden region.** On the white-mask query, mask-aware pooling scores 39.2, and its distance to FLUX is no longer significant (−1.7 [−3.6, +0.2], against −2.6 on the black-mask query). White also costs the untouched query 1.8 points [−3.1, −0.5] more than black at `medium`.

One row of the table hints at how FLUX helps. Averaging only the visible patches scores 40.6 on a FLUX-filled query, but 38.3 on a black-mask query (+2.3 [+0.5, +4.1]). The patches being averaged show the same real pixels in both cases, so part of FLUX's help reaches the *visible* patches, which attend to the filled region inside the encoder. The painted patches themselves add only another 0.3. A mask method that ignores the hidden region cannot get this help. On plain DINOv2 the effect is reversed (6.2 against 7.3), so it holds for the hotel-trained encoder only. This observation led directly to the method tested in [Experiment 2](../stage2/README.md).

### FLUX is stable on average, but not for every query

FLUX starts from random noise, so each run paints a different room. To see how much that matters, each `high` query was filled five times on the hotel-trained encoder (run s1-04).

- **The average barely moves.** One fill scores between 40.8 and 41.3, depending on the random seed.
- **Individual queries do move.** 45.9% of queries are found with at least one of the five fills, but only 36.4% with all five. About one query in ten depends on the luck of the draw.
- **Averaging the five fills' vectors gains little,** at five times the cost. It scores 41.7, which is not a significant gain over one fill (+0.7 [−0.3, +1.7]). Combined with mask-aware pooling the gain is small but significant (41.8, +1.2 [+0.3, +2.2]).
- **Disagreement between fills is a warning sign.** For the quarter of queries whose five vectors disagree most, R@10 is 28.0, against about 49 for the half that agree most. Agreement predicts a miss better than the size of the occlusion mask does, although modestly (AUROC 0.60 against 0.52, where 0.5 is a coin flip and 1 is perfect).

We also tried combining the FLUX ranking with the visible-token ranking, because on plain DINOv2 the two succeeded on different queries. On the hotel-trained encoder this adds nothing significant (at `high`, +0.7 [−0.6, +2.0] at best; run s1-05).

### The best prompts help all queries, not occluded ones in particular

Ten fixed prompts were tested with SteerViT on plain DINOv2 (run s1-06): three general ones (G) and seven that name specific objects (D). The table shows R@10 at `high`, using the [CLS] vector, which is the one that SteerViT steers. Intervals are changes from no prompt on the same kind of query, and are given where the change is significant.

| Prompt | Clean | Black-mask | FLUX-filled |
| --- | --- | --- | --- |
| No prompt | 7.7 | 5.3 | 6.3 |
| G1 "a hotel room" | 7.5 | 6.0 | 6.9 |
| G2 "the furniture and decor of a hotel room" | 9.1 | 7.0 (+1.7 [+0.1, +3.3]) | 8.4 (+2.1 [+0.5, +3.7]) |
| G3 "the walls, floor and furniture of the room" | 9.1 | 7.3 (+2.0 [+0.4, +3.6]) | 8.7 (+2.4 [+0.7, +4.2]) |
| D1 "the bed and headboard" | 9.7 (+2.0 [+0.4, +3.6]) | 6.8 | 9.0 (+2.7 [+1.2, +4.3]) |
| D2 "the lamps and artwork on the wall" | 10.8 (+3.1 [+1.3, +5.0]) | 7.4 (+2.1 [+0.4, +3.9]) | 8.8 (+2.5 [+0.8, +4.2]) |
| D3 "the window and curtains" | 8.5 | 5.9 | 7.7 |
| D4 "the nightstand and lamp" | 10.5 (+2.8 [+0.9, +4.7]) | 6.2 | 8.6 (+2.3 [+0.6, +4.0]) |
| **D5 "the carpet and flooring pattern"** | **12.5** (+4.8 [+2.7, +7.0]) | **9.9** (+4.6 [+2.7, +6.6]) | **12.3** (+6.0 [+4.0, +8.1]) |
| D6 "the desk, chair and TV" | 6.8 | 5.0 | 6.6 |
| D7 "the bathroom sink, mirror and shower" | 7.0 | 5.3 | 6.5 |

The best prompt, about the carpet, lifts black-mask queries by 4.6 points. It also lifts clean queries by 4.8 and FLUX-filled queries by 6.0. If the prompt were making up for the hidden part, it should help occluded queries more than clean ones, and it does not. It makes plain DINOv2 better at telling hotels apart in general. A black-mask query with this prompt does beat a FLUX-filled query without one (+3.6 [+1.6, +5.7]), but with the same prompt on both, FLUX stays ahead (the black-mask query is at −2.4 [−3.9, −1.0]).

The choice of prompt matters. G1, D3, D6 and D7 give no significant gain on any kind of query at `high`, and D6 and D7 significantly hurt black-mask queries at `medium`.

### What this decided

Repainting with FLUX, on the hotel-trained encoder, became the result to beat: 40.9 R@10 at `high`, against a ceiling of 44.5. Using the occlusion mask without any training is not enough, so Experiment 2 trains something. The prompts were run later, as a side experiment, and did not change that decision.

## What the results do not show

- **These are dev results.** Nothing in Experiment 1 was scored on the 2,000 test queries, and our scoring code has not been checked by reproducing one of the baselines author's test scores.
- **The carpet prompt's score is optimistic.** It was picked after looking at ten prompts on the same queries, and that run's log entry was written after the results were in. It was also only tested on plain DINOv2, so it says nothing about prompts on a hotel-trained encoder.
- **The DINOv2 comparison with FLUX is undecided.** 1,000 queries are too few to separate them, and the scores are so low that the differences are small in absolute terms.
- **The encoder families do not see the same pixels.** Photos are squashed for DINOv2 and cropped for DINOv3.
- **Attention was not measured.** The original plan included the share of attention that falls on the hidden patches. It was dropped when the plan for Experiment 2 changed ([ADR 0001](../../docs/adr/0001-steering-stage-1-on-dinov2.md)).
- **Some options were not tried:** other inpainters, TraffickCam's own inpainter, and merging the FLUX ranking with the mask-aware-pooling ranking.

## Reproducing the experiment

### Run index

`s1` means stage 1, and a letter marks a variant of the same run. The full log is in [`RUNS.md`](../../runs/steerable-vit/RUNS.md), the complete tables are in [`notes/results/steervit-stage1.md`](../../notes/results/steervit-stage1.md), and the plan is in [`notes/specs/steervit-stage1.md`](../../notes/specs/steervit-stage1.md).

| Run | What it does | Encoder | GPU time |
| --- | --- | --- | --- |
| s1-01 | Mask methods on clean, black-mask and white-mask queries | plain DINOv2 | ~0.1 h (A100) |
| s1-02 | The same, plus FLUX-filled queries | plain DINOv2 | ~0.3 h (A4000), plus ~5.5 h for 3,000 fills (A100) |
| s1-03 | The same comparison on the encoder that matters, with its control | hotel-trained and plain DINOv3 | ~0.15 h (A4000) |
| s1-03b | s1-03 with the stricter rule for hidden patches | hotel-trained DINOv3 | < 0.1 h (A4000) |
| s1-04 | Four more FLUX fills per `high` query | hotel-trained DINOv3, plain DINOv3 and DINOv2 | ~7.7 h (2 A100), ~0.1 h (A4000) |
| s1-05 | FLUX and visible-token rankings combined | all three | < 0.05 h (A4000), then CPU |
| s1-06 | Ten text prompts | SteerViT on DINOv2 | ~0.6 h (A4000) |

### Environment and data

Use the environment from [Experiment 0](../steervit_stage0/README.md#environment), plus `diffusers`, `accelerate`, `sentencepiece`, `protobuf`, `pandas`, `opencv-python-headless` and `matplotlib`. Versions used: torch 2.14.1+cu126, timm 1.0.32, transformers 4.57.6, diffusers 0.39.0.

Model weights go to `data/models/`. FLUX.1-Fill-dev is gated, so accept its license on Hugging Face first. Plain DINOv3 loads through `timm`; whether its weights need a license was not checked.

Paths to the photos are read from `data/paths.env` (the names are explained in [`local_paths.py`](../local_paths.py)):

| Script | Variables |
| --- | --- |
| `build_dev_split.py` | `INPAINT_RETRIEVAL_DIR`, `H50K_TEST_DIR` |
| `make_dev_queries.py`, `run_flux_fill.py` | none (they read `data/dev/dev_1k.csv`) |
| `mask_methods_dev.py`, `steer_prompts_dev.py`, `fill_analysis_dev.py`, `show_examples.py` | `INPAINT_RETRIEVAL_DIR` |
| `hotel_encoder_dev.py` | `INPAINT_RETRIEVAL_DIR`, `IPR_OUTPUTS_DIR` |

### Commands

Run from the repo root. `mask_methods_dev.py` and `steer_prompts_dev.py` pick an idle GPU by themselves. `run_flux_fill.py` and `hotel_encoder_dev.py` do not: they take the first GPU even if it is busy, so set `CUDA_VISIBLE_DEVICES` for them.

```bash
# 1. dev split and query types (CPU)
python experiments/stage1/build_dev_split.py            # data/dev/dev_1k.csv, manifests/dev_1k_ids.csv; expect 1,000 queries, median area 1.0 / 14.0 / 26.4 %
python experiments/stage1/make_dev_queries.py           # true_paste, black, white queries and FLUX inputs under data/dev/

# 2. FLUX fills, seed 0 (A100; about 5.5 h for 3,000 queries; resumable)
python experiments/stage1/run_flux_fill.py fill
python experiments/stage1/run_flux_fill.py finalize

# 3. s1-01, s1-02: plain DINOv2 (a few minutes on one GPU; the first run caches the gallery vectors in data/stage1/s1-01/)
python experiments/stage1/mask_methods_dev.py --run s1-01
python experiments/stage1/mask_methods_dev.py --run s1-02 --qtypes true_paste,black,white,flux_fill

# 4. s1-03, s1-03b: hotel DINOv3 and plain DINOv3 (about 0.15 h on an A4000)
python experiments/stage1/hotel_encoder_dev.py --run s1-03
python experiments/stage1/hotel_encoder_dev.py --run s1-03b --encoders dinov3_h50k --levels medium,high --qtypes black,flux_fill --hide-frac 0.5

# 5. s1-04: four more fills, then the analysis (about 7.7 h on 2 A100)
python experiments/stage1/run_flux_fill.py fill --levels high --seeds 1,2,3,4
python experiments/stage1/run_flux_fill.py finalize --levels high --seeds 1,2,3,4
python experiments/stage1/hotel_encoder_dev.py --run s1-04 --levels high --qtypes black,flux_fill,flux_fill_s1,flux_fill_s2,flux_fill_s3,flux_fill_s4
python experiments/stage1/mask_methods_dev.py --run s1-04-dinov2 --levels high --qtypes black,flux_fill,flux_fill_s1,flux_fill_s2,flux_fill_s3,flux_fill_s4 --save-embeddings
python experiments/stage1/fill_analysis_dev.py seeds --out s1-04          # CPU; writes data/stage1/s1-04/seeds.json

# 6. s1-05: combining rankings (CPU after the embeddings)
python experiments/stage1/mask_methods_dev.py --run s1-05-dinov2 --qtypes black,flux_fill --save-embeddings
python experiments/stage1/fill_analysis_dev.py fuse --dinov2-run s1-05-dinov2 --dinov3-run s1-03 --out s1-05   # writes data/stage1/s1-05/fuse.json

# 7. s1-06: SteerViT prompts (about 0.6 h on an A4000; gallery vectors cached per prompt, so a stopped run resumes)
python experiments/stage1/steer_prompts_dev.py             # data/stage1/s1-06/results.csv, 297 rows; ends with DONE
```

The exact flags for s1-03b, s1-04 and s1-05 were not recorded. They are inferred from the scripts and output folders, so compare the numbers with the ones above after running.

Most runs write `results.csv`, `summary.json` and `ranks.npz` under `data/stage1/<run>/`, with one subfolder per encoder for the DINOv3 runs. Two runs of the same setting can differ by 0.1 to 0.2 points, because half precision breaks ties between equally close photos differently. That is why the FLUX score appears as 6.2 in one table and 6.3 in another.

Everything under `data/` stays out of git, because the repo is public and those folders contain dataset photos or images made from them.

## Files

| File | What it does |
| --- | --- |
| `build_dev_split.py` | Builds the dev split. Writes `data/dev/dev_1k.csv` (with paths, gitignored) and `manifests/dev_1k_ids.csv`. |
| `make_dev_queries.py` | Makes the clean (`true_paste`), black-mask and white-mask queries, and the inputs for FLUX. |
| `run_flux_fill.py` | Runs FLUX.1 Fill with the baselines author's settings (28 steps, guidance 30, seed 0). `fill` generates, `finalize` pastes the result into the occluded photo, `--seeds` makes extra fills. |
| `mask_methods_dev.py` | The mask methods on plain DINOv2. Its scoring and bootstrap code is shared by the other scripts. |
| `hotel_encoder_dev.py` | The same comparison on the hotel-trained and plain DINOv3. `--hide-frac` sets the rule for hidden patches. |
| `fill_analysis_dev.py` | Analyses of saved vectors: agreement between fills (s1-04) and combined rankings (s1-05). |
| `steer_prompts_dev.py` | The text prompts (s1-06). |
| `readme_figure.py` | Draws the animated figure of the two mask methods above, without using any dataset photo. |
| `show_examples.py` | Example panels of queries and their results. They contain dataset photos and stay in `data/`. |
| `manifests/dev_1k_ids.csv` | The dev split as image ids, hotel ids and occlusion-mask areas, with no paths. |
