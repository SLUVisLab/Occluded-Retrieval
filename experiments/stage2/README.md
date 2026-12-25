# Experiment 2: Filling in features instead of pixels

_Called **stage 2** in the folder names and notes. Finished on December 20, 2026. Models were chosen on held-out hotels and scored once on the dev split; the test queries are untouched._

## Premise

TraffickCam is a system for finding the hotel in which a photo of a trafficking victim was taken ([Stylianou et al., 2015](https://doi.org/10.1109/aipr.2015.7444535); [Stylianou et al., 2017](https://doi.org/10.1109/aipr.2017.8457947); [Stylianou et al., 2019](https://arxiv.org/abs/1910.03455)). Travelers contribute photos of their hotel rooms through a phone app, and investigators search them, along with other public hotel photos, on a separate website. Before searching, an investigator masks anything sensitive in the photo, above all the victim, so the search has to work with part of the photo hidden. The hidden part is called the **occlusion mask**. An image encoder turns the photo into a vector, and that vector is compared with a **gallery** of photos whose hotels are known. Hotels-50K, a public dataset built for this task, provides test photos with person-shaped occlusion masks at three levels, called `low`, `medium` and `high`, which hide a median of about 1%, 14% and 26% of the photo.

The usual fix is to repaint the hidden region before searching. The best inpainter we know for this is FLUX.1 Fill, a large image generator that takes about 6.8 seconds per photo. Experiment 2 asks whether a small trained module can recover what the occlusion mask hides **without repainting the photo**, well enough to match or beat FLUX.

[Experiment 1](../stage1/README.md) left a gap. With an encoder trained on hotel photos, a photo with a `high` occlusion mask painted black (the **black-mask query**) finds the right hotel in its top ten 34.2% of the time. This score is called R@10. The same photo with nothing hidden (the **clean query**) reaches 44.5. Repainting the hidden part with FLUX reaches 40.9, while the best training-free use of the occlusion mask reaches only 38.3. Using the occlusion mask was not enough on its own, so Experiment 2 trains something.

The short answer is that our proposed method did not beat FLUX. A simpler and older idea did better: fine-tuning the encoder on photos with occlusion masks pasted on, which matches FLUX without repainting anything.

## What is feature-space inpainting?

An inpainter such as FLUX fills the hidden region with **pixels**. The encoder then turns those pixels into **features**, the vectors of numbers it uses to describe each patch of the photo. Search only ever uses the features. Feature-space inpainting skips the pixels and predicts the features directly: given the visible patches, a small module guesses what the encoder would have written for the hidden patches if it had seen the whole photo.

This is the method we designed for this project. The general idea is not new: Hou et al. (TPAMI, [arXiv 2106.12733](https://arxiv.org/abs/2106.12733)) and Wang et al. ([arXiv 2303.01656](https://arxiv.org/abs/2303.01656)) predict the features of hidden regions to recognize partly hidden people, and I-JEPA (ICCV 2023, [arXiv 2301.08243](https://arxiv.org/abs/2301.08243)) predicts features instead of pixels to pretrain an encoder. What we test is whether it works for hotel search, with a frozen encoder and an unchanged gallery. There were four reasons to try it:

- **It fixes the loss of information inside the encoder,** as a collaborator at WashU suggested, instead of editing the photo.
- **It keeps what makes FLUX useful.** Experiment 1 showed that part of FLUX's help reaches the visible patches, which attend to the filled region inside the encoder. Methods that ignore the hidden region cannot get that help.
- **It invents nothing visible.** There are no painted pixels that an investigator could mistake for evidence.
- **It needs no labels.** The training target is the encoder's own output on the same photo without the occlusion mask.

The encoder is a stack of 12 blocks. The first *k* blocks run on the visible patches only. The predictor then guesses the block-*k* features of the hidden patches, and the remaining blocks run on the visible and guessed patches together.

```mermaid
flowchart TD
    Q["Occluded photo + occlusion mask"] -->|"visible patches only"| B1["Encoder blocks 1 to k<br/>(frozen)"]
    B1 -->|"features of the<br/>visible patches"| P["Predictor (trained)<br/>guesses the features of<br/>the hidden patches"]
    B1 -->|"features of the<br/>visible patches"| B2["Encoder blocks k+1 to 12<br/>(frozen)<br/>visible + guessed patches"]
    P -->|"guessed features"| B2
    B2 --> A["Average + linear layer<br/>= query vector"]
    A --> S["Search the gallery"]

    classDef trained fill:#fdebd8,stroke:#d08a3e,color:#4a2c0a
    class P trained
```

## Methods compared

Every method starts from the same hotel-trained encoder and changes only the **query side**. The gallery keeps that encoder's vectors, so a gallery that is already in use never has to be encoded again. We call it the **frozen encoder**, because it is used exactly as it was trained by *the baselines author*, the lab member who ran the project's first experiment.

| Name | What is trained | Trained parameters | Is it told where the occlusion mask is? |
| --- | --- | --- | --- |
| `fi-k4`, `fi-k8`, `fi-k12` | Feature-space inpainting after block 4, 8 or 12 (**our method**) | 7.69M | Yes |
| `fi-ft-k8` | The same at block 8, with the encoder fine-tuned as well | 93.72M | Yes |
| `masktoken` | A plain alternative to guessing | 7.08M | Yes |
| `occl` | The whole encoder, on photos with occlusion masks | 86.03M | No |
| `occl-clean` | The whole encoder, on photos without occlusion masks | 86.03M | No |

### Feature-space inpainting

Three versions differ only in where the guess enters the encoder: after block 4, 8 or 12. At block 12 the predictor guesses the final features directly. A fourth version, `fi-ft-k8`, also fine-tunes the encoder, to see whether that is what helps.

### A plain mask token

`masktoken` replaces every hidden patch with the same learned vector, which tells the encoder "something is missing here" without guessing what. Small add-on layers (LoRA) let the encoder adapt to it. It has about as many trained parameters as the predictor, so comparing the two shows whether guessing the features is worth more than marking the hidden region.

### Occlusion training

`occl` fine-tunes the whole encoder on photos with person silhouettes pasted on. It is never told where the occlusion mask is; it simply learns to give an occluded photo nearly the same vector as the clean one.

Training on pasted silhouettes is not our idea. It is the recipe of the [Hotels-50K paper](https://arxiv.org/abs/1901.11397) (Stylianou et al., AAAI 2019), which also released the training silhouettes we use. We include it as a baseline and re-test it on a 2025 encoder. Unlike in that paper, only the query side is trained, and the target is the frozen encoder's vector of the clean photo. Both of these choices are published too, and we know the two papers only in part: Huber et al. (FG 2021, [arXiv 2112.05646](https://arxiv.org/abs/2112.05646)) train a network on masked faces to match a pre-trained network's vectors of the unmasked faces, and Budnik and Avrithis ([arXiv 2006.16331](https://arxiv.org/abs/2006.16331)) train the encoder of the queries against a gallery encoded by a fixed one.

### Clean training, as a control

`occl-clean` repeats the `occl` recipe on photos with nothing hidden. Any fine-tuning might improve the encoder a little, so the difference between `occl` and `occl-clean` is the part that comes from training on occlusion masks.

## Setup

### Four separate sets of hotels

A model can look good simply because it was tuned on the photos it is scored on. Four sets of photos, with no hotels shared between training and evaluation, guard against that:

| Set | Size | Used for |
| --- | --- | --- |
| Training photos | 195,140 photos from 23,076 hotels | Training |
| Held-out hotels | 500 queries, one per hotel, against the other photos of 3,000 hotels (21,331 photos including the queries) | Choosing which checkpoint of each model to keep |
| Dev split | 1,000 queries against the 24,554-photo gallery, as in Experiment 1 | The comparison with FLUX, scored once |
| Test queries | 2,000 queries | Not used |

### How a training example is made

Each training photo gets an occlusion mask made from one of the 6,485 silhouettes that Hotels-50K released for training, which are different from the silhouettes on its test photos. 80% of photos get one silhouette, 10% get two and 10% get none. Each covers between 0.5% and 50% of the photo, at a random position. The hidden region is filled with black, one random color or random noise, a third of the time each, so that no model can rely on one color. A patch counts as hidden if any of its pixels is in the occlusion mask.

### What the models are trained to do

All methods share the same two goals, and the inpainters have a third:

1. **Match the clean photo.** The occluded photo's vector should be close to the vector the frozen encoder gives the same photo without the occlusion mask.
2. **Find the right hotel.** It should be closer to another photo of the same hotel than to the most similar photo of any other hotel. This is the selectively contrastive triplet loss of Xuan, Stylianou, Liu and Pless (["Hard negative examples are hard, but useful"](https://arxiv.org/abs/2007.12749), ECCV 2020), which the baselines author also used to train the encoder.
3. **Guess the features** (inpainters only). The predicted features should match the frozen encoder's features of the real patches.

Each model trained for 5 hours. It was scored on the held-out queries every 1,000 steps and after every pass over the hotels, 71 to 171 times per run, and the checkpoint with the best R@1 + R@10 was kept.

### Held-out queries

Each of the 500 held-out queries has one fixed black silhouette, drawn to cover 15% to 45% of the photo. Parts that fall outside the frame are cut off, so the median occlusion mask covers 19%, which is closer to `medium` than to `high` in the number of patches it hides. The silhouettes come from the same collection used in training. That raises a question: did a model learn to cope with occlusion masks, or did it only memorize those shapes? To find out, the same 500 photos were scored again with 1,190 **person outlines from PASCAL VOC**, a public dataset whose shapes no model saw in training.

### Scoring and reference queries

The score is recall at 10 (R@10), the share of queries for which a photo from the right hotel appears in the top ten results. R@1 and R@100 are defined the same way. Differences come with a 95% interval from a paired bootstrap over the same queries, and an interval that excludes zero is unlikely to be chance. With 500 held-out queries these intervals are about ±2 points.

Three reference queries, all scored with the frozen encoder, frame every table:

- **the floor**, the black-mask query with nothing done to it;
- **the bar to beat**, the same query with its hidden region repainted by FLUX;
- **the ceiling**, the clean query.

### Checks on the setup

- **The code does what it says.** `check_model.py` confirms that blocking the hidden patches equals removing them. It also confirms that the inpainters, and `masktoken` before training, reproduce the frozen encoder when nothing is hidden.
- **The split matches the baselines author's.** According to the project's records, the frozen encoder's clean held-out score (39.6 R@1, 54.6 R@10) equals the one in the original training log.
- **Saved models are the ones that were scored.** The held-out evaluation first reproduces each score logged during training, and the dev evaluation first reproduces the frozen encoder's scores from Experiment 1. Both stop if they cannot.

## Results

### On held-out hotels, occlusion training comes first

| Query or method | R@1 | R@10 | R@100 | R@10 vs. nothing done | R@10 vs. FLUX |
| --- | --- | --- | --- | --- | --- |
| _Frozen, nothing done_ | 34.4 | 49.2 | 63.2 | (floor) | −3.0 [−5.4, −0.6] |
| _Frozen, FLUX-filled_ | 37.4 | 52.2 | 64.6 | +3.0 [+0.6, +5.4] | (bar to beat) |
| _Frozen, clean query_ | 39.6 | 54.6 | 67.0 | +5.4 | +2.4 [+0.4, +4.4] |
| `fi-k4` | 37.6 | 52.8 | 65.6 | +3.6 [+1.6, +5.8] | +0.6 [−1.2, +2.4] |
| `fi-k8` | 37.6 | 52.0 | 65.6 | +2.8 [+0.4, +5.2] | −0.2 [−2.2, +1.8] |
| `fi-k12` | 37.8 | 52.8 | 65.6 | +3.6 [+1.2, +6.0] | +0.6 [−1.2, +2.4] |
| `fi-ft-k8` | 41.2 | 54.6 | 67.4 | +5.4 [+3.2, +7.6] | +2.4 [+0.4, +4.6] |
| `masktoken` | 40.4 | 54.8 | 66.8 | +5.6 [+3.4, +7.8] | +2.6 [+0.8, +4.6] |
| `occl` | **42.2** | **56.0** | **67.6** | +6.8 [+4.6, +9.2] | +3.8 [+2.0, +5.8] |
| `occl-clean` | 36.6 | 52.0 | 64.4 | +2.8 [+1.4, +4.4] | −0.2 [−2.4, +2.0] |

_500 held-out queries, silhouettes from the training collection._

- **Our method ties FLUX.** All three frozen-encoder versions beat doing nothing, none beats FLUX, and it makes no measurable difference where the guess enters the encoder.
- **Guessing the features was not worth more than marking the hidden region.** The plain mask token, with about as many trained parameters, is 2.0 points [+0.6, +3.6] above our best inpainter.
- **Occlusion training does better.** `occl` is 3.2 points [+1.6, +5.0] above our best inpainter, and 3.8 above FLUX.
- **Most of that gain comes from the occlusion masks.** `occl` beats its clean-trained control by 4.0 points [+2.0, +6.0]. The control itself gains 2.8 over doing nothing, so about 40% of `occl`'s gain is general fine-tuning.
- **Fine-tuning the encoder along with the predictor adds nothing over `occl`** (`fi-ft-k8` is −1.4 [−2.8, 0.0] against it).

These scores flatter every trained model, because the same 500 queries were used to pick each checkpoint. The next two results do not reuse the training shapes, and the last one does not reuse the queries either.

### On shapes no model has seen, every gain shrinks

| Method | Gain in R@10 over the frozen encoder, training shapes | Gain, unseen VOC outlines |
| --- | --- | --- |
| `occl` | +6.8 | +4.0 [+1.8, +6.4] |
| `fi-ft-k8` | +5.4 | +2.8 [+0.4, +5.2] |
| `masktoken` | +5.6 | +2.6 [+0.2, +5.2] |
| `occl-clean` | +2.8 | +1.8 [+0.2, +3.4] |
| `fi-k8` | +2.8 | +1.4 [−0.8, +3.8] |
| `fi-k12` | +3.6 | +1.2 [−1.0, +3.4] |
| `fi-k4` | +3.6 | +0.4 [−1.8, +2.6] |

The new outlines are no harder for the frozen encoder (49.4 R@10 against 49.2), yet every trained model gains less on them. `occl` loses about 40% of its gain and stays first. The three frozen-encoder inpainters are no longer significantly better than doing nothing.

Memorized shapes are not the whole explanation. `occl-clean` never saw a silhouette, and its gain fell too, so part of the drop may come from choosing checkpoints on the training shapes, or from noise. Separating these causes is the starting point of [Experiment 3](../stage3/README.md).

### On the dev split, occlusion training does best and our method falls short of FLUX

This is the fairest comparison, because neither the queries nor their occlusion masks played any part in choosing the models. It was run once, plus a repeat in a different number format that gave the same picture.

| Query or method | `low` | `medium` | `high` | `high`, vs. FLUX |
| --- | --- | --- | --- | --- |
| _Frozen, nothing done_ | 44.4 | 41.8 | 34.2 | −6.6 [−8.8, −4.5] |
| _Frozen, FLUX-filled_ | 44.1 | 42.4 | 40.8 | (bar to beat) |
| _Frozen, clean query_ | 44.3 | 43.9 | 44.5 | |
| `fi-k4` | 43.8 | 40.8 | 37.4 | −3.4 [−5.4, −1.4] |
| `fi-k8` | 44.0 | 41.0 | 37.3 | −3.5 [−5.3, −1.7] |
| `fi-k12` | 44.0 | 40.6 | 37.1 | −3.7 [−5.6, −1.8] |
| `fi-ft-k8` | 45.8 | 42.8 | 39.4 | −1.4 [−3.2, +0.4] |
| `masktoken` | 45.4 | 42.7 | 39.5 | −1.3 [−3.1, +0.5] |
| `occl` | **46.6** | **44.7** | **42.4** | +1.6 [−0.2, +3.4] |
| `occl-clean` | 45.3 | 43.0 | 37.2 | −3.6 [−5.7, −1.5] |

_R@10, black-mask query, 1,000 dev queries. FLUX scored 40.9 in Experiment 1 and 40.8 here, a difference of a single query._

- **Feature-space inpainting falls short of FLUX.** With a frozen encoder it is 3.4 to 3.7 points below, which is significant. With a fine-tuned encoder it is level with FLUX, but 3.0 points [−4.6, −1.5] below `occl`.
- **Occlusion training matches FLUX at `high` and beats it at `medium`** (+2.3 [+0.9, +3.7]), with no repainting at all. The lead at `medium` holds for the black-mask query but not for the white-mask one (+1.1 [−0.5, +2.7]).
- **It replaces the repainting step rather than beating it.** The FLUX row uses the frozen encoder. If the clean-trained control searches with FLUX-filled queries, it scores 42.6 at `high`, the same as `occl` without them (difference −0.2 [−1.9, +1.5]).
- **Marking the hidden region again beats guessing its content.** `masktoken` is 2.4 points [+1.2, +3.7] above `fi-k12`.
- **The occlusion masks are what matter.** At `high`, `occl` beats its clean-trained control by 5.2 points [+3.3, +7.1].
- **At `low`, much of the gain is general.** The fine-tuned models also score 1 to 2 points higher on clean queries there, so they are partly just better encoders. `occl` still leads its control by 1.3 points [+0.2, +2.5].
- **`occl` scores 1.7 points lower [−2.9, −0.6] on the white-mask query,** which is how TraffickCam's search website shows it. Most of that comes from the file, not the color. The black version is the dataset's own compressed file; when we paint the hidden region black ourselves, in the same way as the white one, the gap is only 0.6 [−0.5, +1.8] (measured in Experiment 3). The methods that are told where the occlusion mask is do not care about its color.

### What this decided

The main claim we set out to test, that a small module on a frozen encoder can match or beat FLUX, does not hold on the dev split. With the encoder fine-tuned as well, our method is level with FLUX but below plain occlusion training. The older recipe does what we had hoped our method would do. Experiment 3 therefore builds on the occlusion-trained encoder, and first asks whether its gain survives on occlusion masks of any shape.

### How this compares with earlier work

The main ideas in this experiment are not new. What is ours is the setting and the particular design:

| Part of this experiment | Earlier work |
| --- | --- |
| Occlusion training on pasted person silhouettes | Stylianou et al. (AAAI 2019), the Hotels-50K paper |
| Predicting the features of the hidden region from the visible ones | Hou et al. (TPAMI, arXiv 2106.12733) and Wang et al. (arXiv 2303.01656), for recognizing partly hidden people |
| Predicting features instead of pixels | I-JEPA (Assran et al., ICCV 2023), for pretraining an encoder |
| The loss that pulls photos of the same hotel together | Xuan, Stylianou, Liu and Pless (ECCV 2020) |
| Comparing inpainting with occlusion training on Hotels-50K | Black et al. (IJCV 2021) |

Our version of feature-space inpainting differs in where it is used: on hotel photos, with a known occlusion mask, inside a frozen encoder, and against a gallery that is never encoded again. We know the two person-recognition papers and I-JEPA mainly from their abstracts, so this is not a claim that nobody has done it before.

The last row is the closest to our results. Black et al. (IJCV 2021) made that comparison with a ResNet-18 encoder and inpainters from around 2019, and found inpainting ahead. We re-test that comparison with a 2025 encoder and a 2024 diffusion inpainter and get a different outcome: the two are level at `high`, and occlusion training is ahead at `medium`. Their setting also differs in its gallery and test set, so we cannot say which change is responsible.

## What the results do not show

- **There are no test results.** The 2,000 test queries have not been scored.
- **Each model was trained once.** Without repeat runs, we cannot say how much of a difference between two models is luck. Experiment 3 trains each model three times.
- **Training was not equal.** Every model had 5 hours, but the three frozen-encoder inpainters ran on slower GPUs and took 23,544 to 29,616 steps, against 51,671 to 56,934 for the others. Their scores were nearly flat after the first few thousand steps, so more training may not have helped, but this was not tested.
- **The models differ in size.** `occl` trains 11 times as many parameters as the inpainters. The fair match for the inpainters is `masktoken`.
- **Being told where the occlusion mask is was not isolated.** `occl`, which is not told, beats `masktoken`, which is, but the two also differ in size.
- **Passing the ceiling is not the same as seeing through the occlusion mask.** On held-out hotels `occl` scores above the frozen encoder's clean query, partly because it is also better on clean queries.
- **VOC outlines are not hotel silhouettes.** They include cropped, posed and partly hidden people, and part of the drop could come from that.
- **FLUX was run slightly differently on the held-out photos,** on a square crop rather than the baselines author's 4:3 frame.
- **The three goals were weighted equally.** The plan was to choose the weights on the held-out hotels, but no such search is on record.

## Reproducing the experiment

The plan is in [`notes/specs/stage2.md`](../../notes/specs/stage2.md), and the decisions are in [ADR 0002](../../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md) and [ADR 0003](../../docs/adr/0003-feature-space-inpainting.md). The raw run records are in `data/stage2/STATUS.md` and `data/stage2/logs/`, which are not in git, so this README is the public copy of the numbers.

### Environment and data

Use the environment from [Experiment 0](../steervit_stage0/README.md#environment), plus `pandas` and `pillow`, and for FLUX also `diffusers`, `accelerate`, `sentencepiece` and `protobuf`. Versions used: torch 2.14.1+cu126, torchvision 0.29.1, timm 1.0.32, pandas 2.3.3, numpy 2.2.6, diffusers 0.39.0. Choose the GPU with `CUDA_VISIBLE_DEVICES`. On the lab machines, use idle GPUs only, leave at least two free, and keep every job under 48 hours.

These paths are read from `data/paths.env`:

| Variable | What it points to |
| --- | --- |
| `INPAINT_RETRIEVAL_DIR` | The baselines author's project: training index, gallery list and code |
| `H50K_DATA_DIR` | The Hotels-50K metadata |
| `IPR_OUTPUTS_DIR` | The hotel-trained encoder's checkpoint |

Three more things are expected under `data/`:

- the Hotels-50K training silhouettes, in `data/datasets/hotels50k_people_crops/`. They were downloaded by hand and the URL was not recorded, so take them from the Hotels-50K release;
- PASCAL VOC 2012, in `data/datasets/pascal_voc/`;
- FLUX.1-Fill-dev, in `data/models/`. It is gated, so accept its license on Hugging Face first.

### Commands

```bash
# 0. correctness checks (one GPU); every check line must print OK, exit 0
python experiments/stage2/check_model.py

# 1. silhouette caches (CPU)
python experiments/stage2/silhouettes.py cache         # 6,485 training silhouettes -> data/datasets/hotels50k_people_crops/silhouettes.npz
python experiments/stage2/silhouettes.py cache_voc     # 1,190 VOC person outlines -> data/datasets/pascal_voc/person_silhouettes.npz

# 2. (optional) check-in grid of pasted photos; written under data/, made from dataset photos, never commit or share
python experiments/stage2/checkin_grid.py

# 3. frozen held-out gallery vectors and frozen scores (45 s); expect clean 39.6 / 54.6 in data/stage2/heldout_frozen.json
python experiments/stage2/train.py prep

# 4. training, 5 h each; one GPU per run; best.pt, log.jsonl, args.json under data/stage2/runs/<name>/
python experiments/stage2/train.py run --method occl --name occl --workers 12                      # A100, ~13.4 GB
python experiments/stage2/train.py run --method masktoken --name masktoken --workers 12            # A100
python experiments/stage2/train.py run --method inpaint --k 12 --name fi-k12 --workers 12          # A4000
python experiments/stage2/train.py run --method inpaint --k 8 --name fi-k8 --workers 12
python experiments/stage2/train.py run --method inpaint --k 4 --name fi-k4 --workers 12
python experiments/stage2/train.py run --method occl --clean_train --name occl-clean --workers 12  # control, A100
python experiments/stage2/train.py run --method inpaint_ft --k 8 --name fi-ft-k8 --workers 12      # A100, ~15.3 GB

# 5. FLUX on the 500 held-out queries (A100, 6.8 s per image, about 57 min; resumable)
python experiments/stage2/flux_heldout.py              # 500 PNGs in data/stage2/flux_heldout/, ends with FLUX DONE

# 6. held-out evaluation of every run with a best.pt, with FLUX rows (minutes on one GPU; no timing was logged)
python experiments/stage2/eval_heldout.py --workers 12   # data/stage2/heldout_eval/{ranks.npz, results.json}; one "OK" line per run, ends with EVAL DONE
#    expect, R@1 / R@10 black: frozen 34.4 / 49.2, FLUX 37.4 / 52.2, occl 42.2 / 56.0, fi-k12 37.8 / 52.8, occl-clean 36.6 / 52.0

# 7. unseen shapes (after step 1); writes data/stage2/heldout_eval_voc/
python experiments/stage2/eval_heldout.py --voc --workers 12
#    expect frozen black 34.8 / 49.4, occl 40.2 / 53.4, fi-k12 36.4 / 50.6
```

The dev comparison is `python experiments/stage2/eval_dev.py`. It first reproduces Experiment 1's frozen and FLUX scores, and stops if they differ by more than 0.15 points. There is no script for scoring the test queries yet.

Training is not repeatable to the last digit, because the time budget lets a faster machine take more steps, and the random crops, occlusion masks and fill colors are not controlled by the seed. Expect the same ranking of methods, not the same decimals.

## Files

| Script | What it does |
| --- | --- |
| `train.py` | `prep` encodes the held-out gallery; `run` trains one method and keeps its best checkpoint. |
| `model.py` | The frozen encoder and the four kinds of trained model. |
| `data.py` | The training and held-out splits, training pairs with pasted silhouettes, and the held-out queries. |
| `silhouettes.py` | Loads, places and fills the training silhouettes and the VOC outlines. |
| `check_model.py` | The exactness checks on `model.py`. |
| `flux_heldout.py` | Repaints the 500 held-out queries with FLUX. |
| `eval_heldout.py` | Scores every model on the held-out queries; `--voc` uses the unseen outlines. |
| `eval_dev.py` | Scores every model once on the dev split, against FLUX. |
| `checkin_grid.py` | Draws a grid of training photos with pasted occlusion masks, to check them by eye. It contains dataset photos: never commit or share it. |

## Full numbers

The tables above carry the story. These are the remaining numbers, kept here because the raw records are not public.

**Training runs.** Each ran for 5 hours. The last column is the checkpoint that was kept.

| Run | GPU | Steps | Best step | Held-out R@1 / R@10 |
| --- | --- | --- | --- | --- |
| `occl` | A100 | 54,348 | 25,360 | 42.2 / 56.0 |
| `masktoken` | A100 | 53,484 | 45,000 | 40.4 / 54.8 |
| `fi-k12` | A4000 | 29,616 | 18,720 | 37.8 / 52.8 |
| `fi-k8` | A4000 | 26,167 | 20,360 | 37.6 / 52.0 |
| `fi-k4` | A4000 | 23,544 | 9,000 | 37.6 / 52.8 |
| `occl-clean` | A100 | 56,934 | 39,360 | 36.6 / 52.0 |
| `fi-ft-k8` | A100 | 51,671 | 34,720 | 41.2 / 54.6 |

**Training settings.** AdamW (weight decay 0.05), learning rate 1e-4, or 1e-5 for the encoder where it is trained, 500-step warm-up, then a cosine schedule. Each step uses 64 hotels × 2 photos from different visits, with the baselines author's augmentations (random crop of 40 to 100% of the photo, flip, color changes). The first goal is measured as 1 − cosine similarity, and the third as a layer-normalized mean squared error. The predictor has 4 transformer blocks, and `masktoken` uses LoRA of rank 128 on every block. All runs use seed 0.

**Dev split at `high`, by kind of query** (R@1 / R@10):

| Model | Clean | Black | White | FLUX-filled |
| --- | --- | --- | --- | --- |
| frozen encoder | 32.0 / 44.5 | 20.8 / 34.2 | 19.5 / 34.0 | 27.7 / 40.8 |
| `fi-k4` | 32.0 / 44.5 | 23.9 / 37.4 | 23.4 / 37.5 | 24.0 / 37.4 |
| `fi-k8` | 32.0 / 44.5 | 23.8 / 37.3 | 24.3 / 37.1 | 23.8 / 37.3 |
| `fi-k12` | 32.0 / 44.5 | 23.9 / 37.1 | 24.4 / 36.9 | 23.9 / 37.1 |
| `fi-ft-k8` | 32.7 / 46.0 | 27.3 / 39.4 | 27.3 / 39.5 | 27.2 / 39.5 |
| `masktoken` | 32.6 / 45.9 | 27.2 / 39.5 | 27.1 / 39.4 | 27.1 / 39.4 |
| `occl` | 32.7 / 46.0 | 28.6 / 42.4 | 26.6 / 40.7 | 28.9 / 42.7 |
| `occl-clean` | 32.9 / 46.3 | 23.1 / 37.2 | 21.4 / 36.1 | 28.8 / 42.6 |

**Held-out hotels, clean queries** (R@1 / R@10, and the R@10 gain over the frozen encoder):

| Model | Clean query | Gain |
| --- | --- | --- |
| frozen encoder, and all three `fi-k*` | 39.6 / 54.6 | none (identical by design) |
| `occl` | 40.6 / 56.0 | +1.4 [+0.4, +2.6] |
| `masktoken` | 41.0 / 55.6 | +1.0 [0.0, +2.0] |
| `fi-ft-k8` | 41.6 / 56.4 | +1.8 [+0.6, +3.2] |
| `occl-clean` | 41.4 / 55.4 | +0.8 [−0.6, +2.2] |

**Unseen VOC outlines** (R@1 / R@10): frozen 34.8 / 49.4, `occl` 40.2 / 53.4, `masktoken` 38.2 / 52.0, `fi-ft-k8` 39.8 / 52.2, `occl-clean` 36.0 / 51.2, `fi-k12` 36.4 / 50.6, `fi-k8` 35.8 / 50.8, `fi-k4` 35.0 / 49.8. On these outlines `occl` beats `occl-clean` by +2.2 [+0.2, +4.2] R@10.

**Other held-out comparisons** (R@10):

| Comparison | Difference |
| --- | --- |
| `masktoken` − `fi-k12` | +2.0 [+0.6, +3.6] |
| `fi-ft-k8` − `fi-k12` | +1.8 [0.0, +3.6] |
| `fi-k12` − `fi-k8` | +0.8 [−0.6, +2.2] |
| `fi-k4` − `fi-k8` | +0.8 [−1.0, +2.6] |
| `occl` − frozen clean query | +1.4 [−0.6, +3.4] |

**Inpainters on FLUX-filled held-out queries** (R@1 / R@10): `fi-k4` 38.4 / 52.8, `fi-k8` 36.6 / 51.8, `fi-k12` 37.2 / 53.0. None differs significantly from the frozen encoder on the same queries.

**One known mismatch.** `train.py prep`, the spec and `STATUS.md` give the frozen encoder's black-silhouette R@10 as 49.4; the evaluation gives 49.2, a difference of one query. This README uses 49.2, the value that is paired with the other rows.
