# Experiment 3: Holes of any shape, and what a fill can still add

_Called **stage 3** in the folder names and notes. As of December 21, 2026: every result below was measured on held-out hotels or the dev split. The final check on a second dev split has not been scored, and the test queries are untouched._

## Premise

TraffickCam is a system for finding the hotel in which a photo of a trafficking victim was taken ([Stylianou et al., 2019](https://arxiv.org/abs/1910.03455)). Travelers contribute photos of their hotel rooms through a phone app, and investigators search them, along with other public hotel photos, on a separate website. Before searching, an investigator masks anything sensitive in the photo, above all the victim, so the search has to work with a hole in it. An image encoder turns the photo into a vector, and that vector is compared with a **gallery** of photos whose hotels are known. One way to deal with the hole is to repaint it first. The best inpainter we know for this is FLUX.1 Fill, a large image generator that takes 6.5 to 6.8 seconds per photo.

[Experiment 2](../stage2/README.md) found that repainting can be avoided: an encoder fine-tuned on photos with person-shaped holes does as well as FLUX. Experiment 3 asks two questions about that encoder.

1. **Does it cope with holes of any shape?** It lost about 40% of its gain on person outlines it had never seen. Real investigators hide whatever is in the photo, and no two holes are the same. Part 1 tests whether training on more varied shapes fixes this.
2. **Can filling the hole still add anything?** Part 2 measures how much room is left on top of this encoder, before any time is spent training something new.

In short, the shape used in training turns out to matter very little, and there is little room left. Even a perfect guess of the hidden part would add only 4 points. What helped most was to *add* the vector of a FLUX fill to the vector of the occluded photo, instead of replacing one with the other. Comparing photos patch by patch also helped, but about as much on clean photos.

## What is occlusion training?

When part of a photo is hidden, its vector shifts and the search drifts toward the wrong hotels. **Occlusion training** fine-tunes the encoder on photos with holes pasted on, until an occluded photo gets nearly the same vector as the clean one. The encoder is never told where the hole is.

This is not a new method. Training on pasted silhouettes is the recipe of the [Hotels-50K paper](https://arxiv.org/abs/1901.11397) (Stylianou et al., AAAI 2019). Hotels-50K is the public dataset we use throughout, and the paper also released the person silhouettes we train with. What Experiment 3 adds is a re-test in a new setting: a 2025 encoder (DINOv3), trained on the query side only to match its own vectors of clean photos, against a 2024 diffusion inpainter (FLUX.1 Fill).

Three terms are used throughout:

- **The frozen encoder** is a DINOv3 trained on hotel photos by *the baselines author*, the lab member who ran the project's first experiment. We use it exactly as they trained it. The gallery is always encoded with it, so a gallery that is already in use never has to be encoded again.
- **The hole query** is the occluded photo with its hole painted one flat color, and nothing else done to it.
- **The clean query** is the same photo with nothing hidden.

## Part 1: Does the shape of the training holes matter?

### Methods compared

On TraffickCam's search website, investigators hide things in two ways: they click an object to select it, or they paint over it with a brush. An encoder that has only seen standing people cut out of photos might fail on either. We trained the same encoder on three mixes of holes, which differ in nothing else:

| Name | Holes it is trained on | Why |
| --- | --- | --- |
| `occl-mixed` | 40% person silhouettes, 30% object outlines, 30% thick brush strokes | Imitates both tools on the website |
| `occl-people` | Person silhouettes only | The recipe of Experiment 2 and of the Hotels-50K paper |
| `occl-rect` | Rectangles only | A deliberately weak baseline |

Each mix was trained three times with different random seeds. The spread between seeds shows how much a score moves by luck alone, and a difference between mixes that is smaller than that spread is not a difference.

### Setup

#### Teacher and student

Training uses two copies of the frozen encoder. The **teacher** never changes and only ever sees clean photos. The **student** is trained: it sees the same photo with a hole painted on, and learns to produce the vector that the teacher gives the clean photo.

#### How a training example is made

The training photos are those of Experiment 2: 195,140 photos from 23,076 hotels, none of which are used for evaluation. Every time a photo is drawn it gets a fresh hole, so no input repeats exactly.

```mermaid
flowchart TD
    H["Pick a hotel, then 2 of its photos"] --> C["Clean photo, 224 x 224"]
    C --> N["Draw 0, 1 or 2 holes<br/>(10% / 80% / 10% of photos)<br/>with shapes from the mix"]
    N --> Z["Scale each hole to<br/>0.5% to 50% of the photo"]
    Z --> F["Fill the holes, 1 in 5 each:<br/>mean color, white, black,<br/>one random color, or noise"]
    F --> O["Occluded photo"]
    C --> T["Teacher (frozen)"]
    O --> S["Student (trained)"]
    T --> TV["Target vector"]
    S --> QV["Query vector"]
    QV <-.->|"should match"| TV

    classDef trained fill:#fdebd8,stroke:#d08a3e,color:#4a2c0a
    class S trained
```

The object outlines come from 29,924 objects of 79 types in the public COCO dataset (no people), blurred into blobs so that only the rough shape remains. The brush strokes are generated. The varied fill colors stop the student from learning that one particular color means "hole".

#### What the student is trained to do

The student has two goals, unchanged from Experiment 2:

- **Match the clean photo.** Its vector for the occluded photo should point the same way as the teacher's vector for the clean one.
- **Find the right hotel.** Its vector should be closer to the *other* photo of the same hotel than to the most similar photo of any other hotel in the batch. This is the selectively contrastive triplet loss of Xuan, Stylianou, Liu and Pless (["Hard negative examples are hard, but useful"](https://arxiv.org/abs/2007.12749), ECCV 2020).

A worked example, with photos A and B taken on two visits to the same hotel:

1. The student's vector for occluded A has a similarity of 0.93 to the teacher's vector for clean A. The first loss is 1 − 0.93 = 0.07.
2. Its similarity to the teacher's vector for photo B is 0.62, and its similarity to the closest photo of any other hotel, the impostor, is 0.55. The right hotel wins, so the second loss is a gentle push to widen the gap: softplus((0.55 − 0.62) / 0.1) ≈ 0.40.
3. If the impostor had scored 0.66 instead, it would have beaten the right hotel. In that case the loss is simply the impostor's similarity, 0.66, so all of the training signal goes into pushing the impostor away.

Every run takes exactly 40,000 steps of 64 hotels × 2 photos. In Experiment 2 the models had equal time, which gave the faster GPUs more training.

#### Choosing a checkpoint without fooling ourselves

If the same photos and holes both pick the best checkpoint and produce the final score, the score is too good. Each step here therefore uses different data:

| Data | Holes | Used for |
| --- | --- | --- |
| 500 held-out queries | VOC-A: 590 person outlines from PASCAL VOC | Picking the best checkpoint of each run |
| The same 500 photos | VOC-B: 600 other person outlines | Reporting |
| Dev split: 1,000 queries from other hotels | The dataset's official silhouettes | Reporting |
| Dev-2: 838 queries from yet other hotels | The dataset's official silhouettes | One final check, not scored yet |

No model trains on any VOC shape. The held-out queries search the other photos of 3,000 hotels that were kept out of training (21,331 photos including the queries). The dev queries search the same 24,554-photo gallery as in Experiment 1, with holes of three official sizes: `low`, `medium` and `high`, which hide a median of 1.0%, 14.0% and 26.4% of the photo. The encoder sees only the central square of the photo, where a `high` hole covers a larger share, a median of 39%. The held-out holes are smaller, with a median of 19%.

#### Scoring

The score is recall at 10 (R@10): the share of queries for which a photo from the right hotel appears in the top ten results. Differences come with a 95% interval from a paired bootstrap over the same queries, and an interval that excludes zero is unlikely to be chance. For trained models, tables show the mean over the three seeds, ± their standard deviation. "3 of 3 seeds" means that the interval excluded zero in all three runs. The three runs share the same queries, so this shows that a result does not depend on the training seed; it is not three independent confirmations.

#### Choosing the color of the hole

What color should the hole be before the photo is encoded? A test without any training settled this. Painting it with the photo's own **mean color** scores 2.1 points [+0.7, +3.6] above white on the frozen encoder at `high`. Black and a color that is rare in hotel photos score slightly below white. Mean color is therefore the main setting, and white and black were always scored alongside it, so that no method wins because of its fill color. The color was chosen on the same dev queries that are used for reporting, so dev-2 is the unbiased check.

All holes here are painted onto the clean photo in memory. Experiment 2 used the dataset's own black files, whose compression alone moves scores by about 1 point. The scores of the two experiments are therefore not directly comparable: with nothing done, the frozen encoder scores 34.2 at `high` there and 36.1 here.

### Results

#### Every trained encoder beats doing nothing, whatever its training shapes

| Model | Held-out, unseen person outlines | Dev `low` | Dev `medium` | Dev `high` |
| --- | --- | --- | --- | --- |
| Frozen, hole query | 49.0 | 43.6 | 41.3 | 36.1 |
| Frozen, FLUX-filled query | not run | 44.1 | 42.4 | 40.8 |
| `occl-mixed` | 54.3 ± 0.6 | 46.0 ± 0.2 | 44.1 ± 0.3 | 42.2 ± 0.4 |
| `occl-people` | 54.3 ± 0.3 | 46.2 ± 0.1 | 44.3 ± 0.1 | 42.0 ± 0.1 |
| `occl-rect` | 54.3 ± 0.3 | 46.0 ± 0.2 | 43.7 ± 0.3 | 41.4 ± 0.2 |
| _Frozen, clean query_ | 54.4 | 44.3 | 43.9 | 44.5 |
| _`occl-mixed`, clean query_ | 56.1 ± 0.6 | 46.3 ± 0.4 | 45.7 ± 0.4 | 46.2 ± 0.7 |

_R@10, holes painted in the photo's mean color._

- **All nine runs beat the frozen encoder on every set of queries and with every fill color.** The gain is 4.6 to 5.6 points on held-out hotels and 5.2 to 6.5 points at dev `high`.
- **Varied shapes bring nothing over person silhouettes.** `occl-mixed` and `occl-people` are tied everywhere.
- **Rectangles are slightly worse, and clearly so only with large holes.** `occl-rect` is 0.6 to 0.8 points behind at `high`, where the ranges of the three seeds do not overlap.
- **The encoders hold their own against FLUX.** They are ahead at `low` (+1.8 to +2.2, significant in 9 of 9 runs) and `medium` (+1.0 to +2.1, 6 of 9), and about level at `high` (+0.5 to +1.8, 1 of 9). With white or black holes they are also level with FLUX at `high` (−0.7 to +1.0, none significant).
- **They are far cheaper.** Encoding a query takes 12.9 ms on an A100, against 6.5 to 6.8 seconds for one FLUX fill.

#### Holes that are not shaped like people

All the holes above are person outlines, so the same 500 held-out photos were scored again with two other sets of holes: outlines of everyday objects (1,857 shapes from 19 VOC classes), and free-form scribbles made with the published algorithm of DeepFill v2 ([arXiv 1806.03589](https://arxiv.org/abs/1806.03589)), with our own settings. No model trained on these exact shapes, although `occl-mixed` trained on similar kinds.

| Holes | Frozen | `occl-mixed` | `occl-people` | `occl-rect` |
| --- | --- | --- | --- | --- |
| Object outlines | 50.4 | 53.3 ± 0.1 | 53.6 ± 0.4 | 53.1 ± 0.3 |
| Free-form scribbles | 48.0 | 53.1 ± 0.3 | 52.9 ± 0.6 | 52.1 ± 0.4 |

_R@10, mean color. Compare within a row: the object holes are smaller (median 18% of the photo) than the scribbles (26%)._

The answer is the same. Every run beats the frozen encoder, and the encoder trained only on people copes with objects and scribbles as well as the one that trained on them. Rectangles are again slightly behind, most clearly on scribbles.

#### What Part 1 says

**Occlusion training carries over to shapes it has not seen, and the shape used in training hardly matters.** Black et al. (IJCV 2021) reported the same on Hotels-50K with an older encoder: "the specific strategies used for augmentation were less relevant than including some robustness to occlusions at all for this domain". Our result confirms theirs on a 2025 encoder.

Not all of the gain is about holes. The trained encoders are also better on clean photos (44.5 → 46.2 at dev `high`). The comparison that isolates the holes is in Experiment 2, where the same training without holes came out 5.2 points behind.

## Part 2: Can a fill still add anything?

### Why we measured before training

The encoder cuts a photo into 196 patches and passes them through 12 blocks. In each block, every patch can read all the others, which is called attention. After the last block, the outputs of all patches are averaged into the photo's vector. These outputs are called features, and hidden patches have them too.

The original plan was to train a module that guesses the features the hidden patches should have had, on top of `occl-mixed`, in 12 further runs. Before starting, we looked at how much such a module could win. At dev `high`, the hole query scores 42.2 and the same encoder on the clean photo scores 46.2. **Even a perfect guess can therefore add only about 4 points.**

So we first ran a set of tests that need no training. All of them use the three finished `occl-mixed` encoders on the dev split. The settings were fixed before each test ran, and each script first had to reproduce the scores of Part 1 exactly.

### Results

All tables show R@10 with holes in the photo's mean color, averaged over the three seeds. "Gain" is relative to the hole query, and "seeds" counts the runs whose 95% interval excludes zero.

#### A perfect guess would be worth 4 points

What if a module could guess the hidden patches perfectly? We can test that by cheating: run the encoder on the clean photo, copy the features of the hidden patches, and insert them into the run on the occluded photo.

| Dev `high` | R@10 | Gain | Seeds |
| --- | --- | --- | --- |
| Hole query | 42.2 | | |
| True features inserted after block 4 / 8 / 12 | 46.3 / 46.2 / 46.3 | +4.0 / +4.0 / +4.0 | 3 of 3 each |
| Clean query | 46.2 | +4.0 | 3 of 3 |

At `high`, a perfect guess recovers everything the hole costs, whichever block it is inserted after. On held-out hotels, inserting it later recovers less (see [Full details](#full-details)). With smaller holes there is less to win: +1.6 at `medium`. Any real module would guess imperfectly and get less.

#### The trained encoder should not ignore the hole

In Experiment 1, leaving the hidden patches out of the final average helped the frozen encoder. For the trained encoder it does not:

| Dev `high` | R@10 | Gain | Seeds |
| --- | --- | --- | --- |
| Hidden patches left out of the final average | 41.8 | −0.5 | 0 of 3 |
| Hidden patches also blocked from attention, left out of the average | 38.2 | −4.0 | 3 of 3 |
| Hidden patches blocked from attention, normal average | 37.6 | −4.7 | 3 of 3 |

The frozen encoder behaves differently: leaving the hidden patches out of its average gains 3.1 points [+1.5, +4.8], while the two versions that block them from attention score about the same as its plain hole query. After occlusion training, the hidden positions no longer hurt the average, and the visible patches have come to rely on them. Blocking them from attention now costs 4 to 5 points.

#### No signal we tried tells us when a fill will help

Replacing the hole query with a FLUX fill gives 42.8, only 0.6 points more (0 of 3 seeds). That average hides movement in both directions: the fill finds the right hotel for 40 queries that the hole query misses, and loses it for 34 others. If we could tell the two cases apart, we could use the fill only when it helps.

We tested eight signals that are available without knowing the answer, such as how much several fills agree with each other, how large the hole is, and how confident the search looks. They were tested against the average of five fills, on a scale where 0.5 is a coin flip and 1 is perfect. None works:

- For whether the fill ranks the right hotel higher, they score between 0.47 and 0.52.
- For whether it moves the right hotel into or out of the top ten, they score between 0.39 and 0.60. Only about 75 queries per seed qualify, and no signal is reliable across the three seeds.

Some of them do predict whether a query will succeed at all (0.76 to 0.80), but not whether filling it helps.

#### Adding a fill works better than replacing the photo with it

Choosing between the two vectors gains little, but using both works. We add the vector of the hole query to the vector of the filled query and search once with the sum:

| Dev `high` | R@10 | Gain | Seeds |
| --- | --- | --- | --- |
| One FLUX fill, replacing the hole query | 42.8 | +0.6 | 0 of 3 |
| Best of five per-query rules (a weighted sum with the five-fill average) | 43.5 | +1.2 | 3 of 3 |
| Five FLUX fills averaged, replacing the hole query | 44.0 | +1.7 | 2 of 3 |
| **Hole query + one FLUX fill** | **44.0** | **+1.7** | 3 of 3 |
| **Hole query + five FLUX fills** | **44.6** | **+2.4** | 3 of 3 |
| Hole query + a cheap fill (flat colors, noise or a mirrored copy) | 42.0 to 42.3 | −0.3 to +0.1 | 0 of 3 |

The sum with five fills recovers 2.4 of the 4.0 points available. The cheap fills are a control: if simply averaging any two versions of the photo helped, they would gain too, and they do not. FLUX contributes something the encoder lacks.

The advantage of adding over replacing is clear only when all levels are taken together. Compared directly with the fill alone at `high`, the sum is +1.2 with one fill (1 of 3 seeds) and +0.6 with five (0 of 3). Pooled over the three levels, with one fill, it is +0.6 (3 of 3).

The sum is also the safer choice. With one fill it helps 30 queries and harms 13, against 40 and 34 when the fill replaces the photo. The cost is the FLUX fill itself, 6.5 to 6.8 seconds each.

**The gain grows with the size of the hole:**

| Level | Hole query | One FLUX fill | Sum | Clean query | Gain of the sum | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| `low` | 46.0 | 45.8 | 45.9 | 46.3 | −0.1 | 0 of 3 |
| `medium` | 44.1 | 43.9 | 44.7 | 45.7 | +0.6 | 1 of 3 |
| `high` | 42.2 | 42.8 | 44.0 | 46.2 | +1.7 | 3 of 3 |

At `low` even the clean photo is only 0.3 points better, so there is nothing to recover. "Add, don't replace" is not a universal rule either. If only the very first result counts (R@1), the fill alone does as well as the sum at `medium` (+1.9 against +1.6).

#### Comparing patches helps, but not because of the hole

Another way to use more of the photo is **re-ranking**: take the 100 best results and compare them with the query again, patch by patch instead of by a single vector.

| Query | Dev `high` | Dev `medium` |
| --- | --- | --- |
| Hole query | 42.2 | 44.1 |
| Hole query + re-ranking | 43.8 | 45.1 |
| Sum with one FLUX fill | 44.0 | 44.7 |
| Sum with one FLUX fill + re-ranking | **44.7** | **46.1** |

Re-ranking gains about as much on clean photos as on occluded ones (+1.8 against +1.6 in its best setting), so it improves search in general rather than repairing the hole. It also needs the patch features of every gallery photo, about 7.4 GB here. Combined with the sum it reaches +2.5 at `high` and +2.0 at `medium` (3 of 3 seeds each). At `high` the two overlap, since their separate gains would add up to +3.3. At `medium` they do not (+1.6 added up, +2.0 together).

A related trick, **query expansion**, averages the query with its top results and searches again. It hurts by 2.8 to 5.6 points. The first result is right for only 28% of queries, so the average mostly pulls in wrong hotels.

#### What Part 2 says

**The 12 planned training runs were parked.** This does not show that a trained guesser would fail. It shows that the most it could win is about 4 points, and that a simple sum with five FLUX fills already gets more than half of that.

## How this compares with earlier work

We searched the literature for each finding before reporting it. Almost all of them have precedents, so they are best read as re-tests in a new setting: hotel photos, a gallery that stays fixed, a 2025 encoder and a 2024 inpainter. The full search is in the [prior-work note](../../notes/literature/stage3-fill-fusion-prior-work.md).

| Finding | Earlier work |
| --- | --- |
| Occlusion training makes the encoder robust | Stylianou et al. (AAAI 2019), the Hotels-50K paper |
| The training shape hardly matters | Black et al. (IJCV 2021), on Hotels-50K |
| Occlusion training compared with inpainting | Black et al. (IJCV 2021), who found **inpainting ahead** |
| Adding the fill instead of replacing the photo | MoDE (arXiv 2505.04306) for occluded faces; DAR (arXiv 2501.15379) for text queries |
| Several fills beat one | MoDE; Kachuee et al. (arXiv 1905.09340) |
| No signal predicts when a fill helps | A similar negative result for generated images in text-to-image search (arXiv 2601.20391) |
| Adding fills and re-ranking patches together | MoDE with DeepFace-EMD, for occluded faces |
| The perfect-guess test | A known diagnostic called activation patching (arXiv 2510.09794, 2603.13652) |
| Leaving the hidden patches out of the average | The region search of Stylianou, Souvenir and Pless (WACV 2019), see [Experiment 1](../stage1/README.md#using-the-mask-inside-the-encoder) |
| The loss that pulls photos of the same hotel together | Xuan, Stylianou, Liu and Pless (ECCV 2020) |
| Ignoring the hole helps a frozen encoder but not a trained one | Jain et al. (ICLR 2022) for the first half; Messou (MS thesis, 2020) for the second, on Hotels-50K |
| Query expansion hurts when the first results are often wrong | Chum et al. (ICCV 2007) |
| Patch re-ranking of the top 100 | DeepFace-EMD (arXiv 2112.04016), which found it helps occluded faces more than clean ones, unlike here |

The third row is the one place where the outcome differs on the same dataset. At `high`, Black et al. report a top-10 accuracy of .033 for the best inpainter against .028 for the best occlusion training, with .072 for clean photos. Here the two are about level. Their encoder (ResNet-18), inpainters (from around 2019), gallery (about a million photos, encoded again for each model) and test set all differ from ours, so we cannot say which change is responsible.

## What the results do not show

- **There is no final confirmation yet.** Everything was measured on held-out hotels or the dev split. Dev-2 and the test queries have not been scored.
- **No hole was drawn on the real website.** Whether the generated brush strokes and scribbles resemble what investigators draw is unknown.
- **TraffickCam's own inpainter was not tried.** All filled queries use FLUX.
- **The five-fill result exists only at `high`,** because five fills per query were made only for that level.
- **Rows marked "best" are optimistic,** because the best setting was read off the same dev queries.
- **The held-out photos are reused.** The outlines used for reporting are new, but the 500 photos are the same ones that picked the checkpoints. The dev split has no such overlap.
- **Hiding guest belongings remains an open question.** We also wanted to know whether portable items such as luggage mislead the search. Two attempts to detect them automatically failed: one found items in only 27 of 1,000 photos and visibly missed others, and the other mostly flagged fixtures such as headboards. The idea is set aside until some photos are labeled by hand.

## Where the experiment stands

Three steps are agreed and not finished:

1. **Test the sum with cheap inpainters.** Telea (a classical method) and LaMa (a small neural network) need no diffusion model. If one of them gives the same gain, the method becomes practical. The scripts exist, and no result is reported yet.
2. **Score dev-2 once.** The FLUX fills for its 838 queries are prepared first, and the list of rows is fixed before anything is scored.
3. **Write up Experiment 3** as an update of Black et al. (IJCV 2021), with no further training.

## Reproducing the experiment

The plan and every decision are in [`notes/specs/stage3.md`](../../notes/specs/stage3.md), where decisions are numbered Q1, Q2 and so on; the design record is [ADR 0004](../../docs/adr/0004-stage-3-shape-robustness-and-retrieval-augmented-fill.md). The raw run records are in `data/stage3/STATUS.md` and `data/stage3/logs/`, which are not in git.

### Environment and data

Use the environment and data of [Experiment 2](../stage2/README.md#environment-and-data). Paths come from `data/paths.env` through [`local_paths.py`](../local_paths.py), and outputs go to `data/stage3/`.

The commands use the project's own names for a few things. "Check-in A" was a review of the training holes before any training, "check-in C" is the scoring of Part 1, and Q34, Q40 and Q42 are the decisions behind the later tests.

### Commands

```bash
# 1. shape banks (CPU): COCO objects, VOC-A / VOC-B split, then the check-in A stats
python experiments/stage3/shapes.py cache_coco
python experiments/stage3/shapes.py voc_split
python experiments/stage3/shapes.py stats

# 2. dev-2 split (ids in experiments/stage3/manifests/dev2_ids.csv) and its query images
python experiments/stage3/build_dev2_split.py
python experiments/stage3/build_dev2_split.py make_queries

# 3. check-in A grids: written under data/, made from dataset photos, never commit or share
python experiments/stage3/checkin_grid.py

# 4. pre-checks (one GPU each)
python experiments/stage3/precheck_colour.py
python experiments/stage3/precheck_portable.py

# 5. phase 1: 9 runs, one GPU each (about 3.6 h on an A100 with --workers 20, 9.6 h on an A4000)
python experiments/stage3/train.py --mix mixed --seed 0 --workers 20
#    ... and mixed / people / rect x seeds 0, 1, 2
#    smoke test: --steps 100 --val_every 50 --name smoke-mixed

# 6. check-in C: frozen + every run with a best.pt; stops if the gate (dev high, white, R@10 34.0) fails
python experiments/stage3/eval_phase1.py

# 7. unseen non-person holes (Q34): the VOC object bank, masks-only sheets (local), then scoring
python experiments/stage3/shapes_q34.py bank_a
python experiments/stage3/shapes_q34.py sheets
python experiments/stage3/eval_shapes.py

# 8. training-free probes (Q40): one GPU, a few minutes each; each stops unless it reproduces check-in C's ranks.
#    probe_select and probe_blend need the five FLUX fills of dev high (stage 1, run s1-04)
python experiments/stage3/probe_fill.py      # oracle fill at blocks 0 / 4 / 8 / 12; ignoring the hole
python experiments/stage3/probe_select.py    # when does a FLUX fill help: signals, AUROC, pre-set rules
python experiments/stage3/probe_rerank.py    # patch-level re-ranking of the top 100; query expansion
python experiments/stage3/probe_blend.py     # control: cheap fills, number of FLUX fills, weight curve (after probe_select)
python experiments/stage3/probe_levels.py    # Q42: the hole + fill sum at low / medium / high (after probe_blend)
python experiments/stage3/probe_stack.py     # Q42: the sum together with patch re-ranking (after probe_rerank and probe_blend)
```

## Files

| File | Used for | What it does |
| --- | --- | --- |
| [`shapes.py`](shapes.py) | Part 1 | All the hole shapes and fills, the VOC-A / VOC-B split, and statistics about the holes |
| [`train.py`](train.py) | Part 1 | Trains one encoder: `--mix` picks the shapes, `--seed` the random seed |
| [`phase1_common.py`](phase1_common.py) | Part 1 | Shared code: held-out queries, painting holes, loading encoders |
| [`eval_phase1.py`](eval_phase1.py) | Part 1 | Scores all nine runs on the held-out hotels and the dev split |
| [`shapes_q34.py`](shapes_q34.py), [`eval_shapes.py`](eval_shapes.py) | Part 1 | Makes and scores the object outlines and free-form scribbles |
| [`precheck_colour.py`](precheck_colour.py) | Part 1 | The test that picked the hole color |
| [`precheck_portable.py`](precheck_portable.py) | Set aside | The two attempts to detect guest belongings |
| [`checkin_grid.py`](checkin_grid.py) | Part 1 | Draws example holes on training photos. They contain dataset photos: never commit or share them |
| [`probe_fill.py`](probe_fill.py) | Part 2 | The perfect guess, and ignoring the hole |
| [`probe_select.py`](probe_select.py) | Part 2 | Signals and rules for when a fill helps |
| [`probe_blend.py`](probe_blend.py) | Part 2 | Adding fills to the hole query, with the cheap-fill control |
| [`probe_levels.py`](probe_levels.py) | Part 2 | The sum at `low`, `medium` and `high` |
| [`probe_rerank.py`](probe_rerank.py) | Part 2 | Patch re-ranking and query expansion |
| [`probe_stack.py`](probe_stack.py) | Part 2 | The sum and re-ranking together |
| `make_cheap_fills.py`, `probe_inpainters.py` (not committed yet) | Next step | Fill the dev queries with Telea and LaMa, and test them in the sum. Not reported yet |
| [`build_dev2_split.py`](build_dev2_split.py) | Final check | Builds the dev-2 split and its queries |
| `run_flux_fill_dev2.py` (not committed yet) | Final check | Makes the FLUX fills for dev-2; it scores nothing |
| [`manifests/dev2_ids.csv`](manifests/dev2_ids.csv) | Final check | The dev-2 split as ids, with no paths |

## Full details

These are the remaining details and numbers, kept here because the raw records are not public.

**Training settings.** AdamW, learning rate 1e-5 for the encoder and 1e-4 for its final layer, 500-step warm-up, then a cosine schedule to zero, with gradients clipped at 1.0. 40,000 steps come to about 26 passes over the photos. A run takes about 3.6 hours on an A100 or 9.6 hours on an A4000.

**Holes as drawn.** Over 10,000 samples, the sources of `occl-mixed` came out at 40% silhouettes, 30% objects and 29% brush strokes. The hidden area was 0.8% / 4.6% / 25% of the photo at the 10th, 50th and 90th percentiles. Brush strokes are at least 3% of the image side wide (median 21 pixels of 224).

**Overfitting.** The training loss keeps falling (the first loss goes from 0.088 at 5,000 steps to 0.069 at 40,000), while the held-out score rises quickly and then stays flat (about 53 R@10 from 5,000 steps on, 54.2 at the end, for `occl-mixed` seed 0). The later steps buy little, but do no harm.

**What counts as hidden in Part 2.** A patch counts as hidden if any of its pixels differs between the hole query and the clean photo. At `high` that is 106.6 of 196 patches on average.

**The perfect guess with the hole blocked first.** If the hidden patches are also kept out of attention until the true features are inserted, as the inpainter in Experiment 2 does, the scores after block 4 / 8 / 12 drop to 46.0 / 45.1 / 45.6. On held-out hotels (VOC-B), where the clean query is 1.8 points ahead, the perfect guess gains 1.9 / 1.0 / 0.7.

**Re-ranking settings.** The rows in the table use one setting that was named before the run: the encoder's output space, gallery patches from the frozen encoder, only the visible patches of the hole image, and the global score plus the patch score. The best of the 12 settings tried scores 43.9 at `high`. If the gallery is encoded again with the trained encoder, which this project avoids, the best is 44.7.

**The sum over all three levels.** R@10 +0.7 (2 of 3 seeds) and R@1 +0.8 (3 of 3) over the hole query. Against the fill alone, the sum is +0.6 at R@10 (3 of 3) and tied at R@1. The other four FLUX fills, added one at a time at `high`, gain +1.4 to +2.0.

**The sum and re-ranking, one on top of the other.** Re-ranking adds +0.8 at `high` (0 of 3) and +1.4 at `medium` (2 of 3) to the sum. The sum adds +0.9 (1 of 3) and +1.0 (2 of 3) to re-ranking.
