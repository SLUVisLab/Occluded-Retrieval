# Experiment 3: Occlusion masks of any shape, and what a fill can still add

_Called **stage 3** in the folder names and notes. Finished on December 22, 2026. Parts 1 and 2 were measured on held-out hotels or the dev split. The [final check](#the-final-check-one-scoring-on-new-queries) on new queries was scored once: six of its seven comparisons held and one did not. The test queries are untouched._

## Premise

TraffickCam is a system for finding the hotel in which a photo of a trafficking victim was taken ([Stylianou et al., 2015](https://doi.org/10.1109/aipr.2015.7444535); [Stylianou et al., 2017](https://doi.org/10.1109/aipr.2017.8457947); [Stylianou et al., 2019](https://arxiv.org/abs/1910.03455)). Travelers contribute photos of their hotel rooms through a phone app, and investigators search them, along with other public hotel photos, on a separate website. Before searching, an investigator masks anything sensitive in the photo, above all the victim, so the search has to work with part of the photo hidden. The hidden part is called the **occlusion mask**. An image encoder turns the photo into a vector, and that vector is compared with a **gallery** of photos whose hotels are known. One way to deal with it is to repaint the hidden region first, as Black et al. (WACV 2020) did on Hotels-50K, the dataset we use. Its test photos come with person-shaped occlusion masks at three levels, `low`, `medium` and `high`, which hide a median of about 1%, 14% and 26% of the photo. The best inpainter we know for this is FLUX.1 Fill (Black Forest Labs, 2024), a large image generator that takes 6.5 to 6.8 seconds per photo.

[Experiment 2](../stage2/README.md) found that repainting can be avoided: an encoder fine-tuned on photos with person-shaped occlusion masks does as well as FLUX. Experiment 3 asks two questions about that encoder.

1. **Does it cope with occlusion masks of any shape?** It lost about 40% of its gain on person outlines it had never seen. Real investigators hide whatever is in the photo, and no two occlusion masks are the same. Part 1 tests whether training on more varied shapes fixes this.
2. **Can filling the hidden region still add anything?** Part 2 measures how much room is left on top of this encoder, before any time is spent training something new.

In short, the shape used in training turns out to matter very little, and there is little room left. Even a perfect guess of the hidden part would add only 4 points at `high` to R@10, the share of queries that find the right hotel in the top ten. What helped most was to *add* the vector of a FLUX fill to the vector of the occluded query. Comparing photos patch by patch also helped, but about as much on clean queries. Two much cheaper inpainters, Telea and LaMa, gave no gain that we could detect when used the same way.

The [final check](#results-on-the-new-queries), on queries we had not looked at before, confirmed six of the seven comparisons we had fixed for it. It did not confirm the gain from comparing patches at the `medium` level. It also did not show again that adding the fill beats replacing the photo with it, a comparison that was not among the seven.

## What is occlusion training?

When part of a photo is hidden, its vector shifts and the search drifts toward the wrong hotels. **Occlusion training** fine-tunes the encoder on photos with occlusion masks pasted on, until an occluded photo gets nearly the same vector as the clean one. The encoder is never told where the occlusion mask is.

This is not a new method. Training on pasted silhouettes is the recipe of the [Hotels-50K paper](https://arxiv.org/abs/1901.11397) (Stylianou et al., AAAI 2019). Hotels-50K is the public dataset we use throughout, and the paper also released the person silhouettes we train with. What Experiment 3 adds is a re-test in a new setting: a 2025 encoder (DINOv3) and a 2024 diffusion inpainter (FLUX.1 Fill).

The way we train is also published, though not by the Hotels-50K group as far as we found. Huber et al. (FG 2021, [arXiv 2112.05646](https://arxiv.org/abs/2112.05646)) train a face recognizer on masked faces to match the vectors that a second, pre-trained network gives the same faces without the mask. Budnik and Avrithis ([arXiv 2006.16331](https://arxiv.org/abs/2006.16331)) train only the encoder of the queries, against a gallery encoded by a fixed one. We combine the two ideas.

Three terms are used throughout:

- **The frozen encoder** is a DINOv3 ([Siméoni et al., 2025](https://arxiv.org/abs/2508.10104)) trained on hotel photos by *the baselines author*, the lab member who ran the project's first experiment. We use it exactly as they trained it. The gallery is always encoded with it, so a gallery that is already in use never has to be encoded again.
- **The mean-mask query** is the occluded query with its hidden region painted in the photo's own mean color, and nothing else done to it. The **black-mask** and **white-mask** queries are the same with black or white.
- **The clean query** is the same photo with nothing hidden.

## Part 1: Does the shape of the occlusion masks in training matter?

### Methods compared

On TraffickCam's search website, investigators hide things in two ways: they click an object to select it, or they paint over it with a brush. Stylianou et al. (AIPR 2017) already show the brush; that paper does not mention clicking. An encoder that has only seen standing people cut out of photos might fail on either. We trained the same encoder on three mixes of occlusion masks, which differ in nothing else:

| Name | Occlusion masks it is trained on | Why |
| --- | --- | --- |
| `occl-mixed` | 40% person silhouettes, 30% object outlines, 30% thick brush strokes | Imitates both tools on the website |
| `occl-people` | Person silhouettes only | The recipe of Experiment 2 and of the Hotels-50K paper |
| `occl-rect` | Rectangles only | A deliberately weak baseline, in the style of Random Erasing (Zhong et al., [arXiv 1708.04896](https://arxiv.org/abs/1708.04896)) |

Each mix was trained three times with different random seeds. The spread between seeds shows how much a score moves by luck alone, and a difference between mixes that is smaller than that spread is not a difference.

### Setup

#### Teacher and student

Training uses two copies of the frozen encoder. The **teacher** never changes and only ever sees clean photos. The **student** is trained: it sees the same photo with an occlusion mask painted on, and learns to produce the vector that the teacher gives the clean photo.

#### How a training example is made

The training photos are those of Experiment 2: 195,140 photos from 23,076 hotels, none of which are used for evaluation. Every time a photo is drawn it gets a fresh occlusion mask, so no input repeats exactly.

```mermaid
flowchart TD
    H["Pick a hotel, then 2 of its photos"] --> C["Clean photo, 224 x 224"]
    C --> N["Draw 0, 1 or 2 occlusion masks<br/>(10% / 80% / 10% of photos)<br/>with shapes from the mix"]
    N --> Z["Scale each one to<br/>0.5% to 50% of the photo"]
    Z --> F["Paint them, 1 in 5 each:<br/>mean color, white, black,<br/>one random color, or noise"]
    F --> O["Occluded photo"]
    C --> T["Teacher (frozen)"]
    O --> S["Student (trained)"]
    T --> TV["Target vector"]
    S --> QV["Query vector"]
    QV <-.->|"should match"| TV

    classDef trained fill:#fdebd8,stroke:#d08a3e,color:#4a2c0a
    class S trained
```

The object outlines come from 29,924 objects of 79 types in the public COCO dataset ([Lin et al., 2014](https://arxiv.org/abs/1405.0312); no people), blurred into blobs so that only the rough shape remains. The brush strokes are generated in the style of the masks that two inpainters were trained on, DeepFill v2 ([arXiv 1806.03589](https://arxiv.org/abs/1806.03589)) and LaMa ([arXiv 2109.07161](https://arxiv.org/abs/2109.07161)). The varied fill colors stop the student from learning that one particular color means "hidden".

#### What the student is trained to do

The student has two goals, unchanged from Experiment 2:

- **Match the clean photo.** Its vector for the occluded photo should point the same way as the teacher's vector for the clean one.
- **Find the right hotel.** Its vector should be closer to the *other* photo of the same hotel than to the most similar photo of any other hotel in the batch. This is the selectively contrastive triplet loss of Xuan, Stylianou, Liu and Pless (["Hard negative examples are hard, but useful"](https://arxiv.org/abs/2007.12749), ECCV 2020). We use it in an asymmetric form, as Budnik and Avrithis do with other losses: the student's vector is compared with the teacher's vectors. We also divide the similarities by a temperature of 0.1, which the original does not have.

A worked example, with photos A and B taken on two visits to the same hotel:

1. The student's vector for occluded A has a similarity of 0.93 to the teacher's vector for clean A. The first loss is 1 − 0.93 = 0.07.
2. Its similarity to the teacher's vector for photo B is 0.62, and its similarity to the closest photo of any other hotel, the impostor, is 0.55. The right hotel wins, so the second loss is a gentle push to widen the gap: softplus((0.55 − 0.62) / 0.1) ≈ 0.40.
3. If the impostor had scored 0.66 instead, it would have beaten the right hotel. In that case the loss is simply the impostor's similarity, 0.66, so all of the training signal goes into pushing the impostor away.

Every run takes exactly 40,000 steps of 64 hotels × 2 photos. Two photos per hotel is also the setup of the ECCV 2020 paper. In Experiment 2 the models had equal time, which gave the faster GPUs more training.

#### Choosing a checkpoint without fooling ourselves

If the same photos and occlusion masks both pick the best checkpoint and produce the final score, the score is too good. Each step here therefore uses different data:

| Data | Occlusion masks | Used for |
| --- | --- | --- |
| 500 held-out queries | VOC-A: 590 person outlines from PASCAL VOC ([Everingham et al., 2010](https://doi.org/10.1007/s11263-009-0275-4)) | Picking the best checkpoint of each run |
| The same 500 photos | VOC-B: 600 other person outlines | Reporting |
| Dev split: 1,000 queries from other hotels | The dataset's official silhouettes | Reporting |
| Dev-2: 838 queries from yet other hotels | The dataset's official silhouettes | [One final check](#the-final-check-one-scoring-on-new-queries), scored once |

No model trains on any VOC shape. The held-out queries search the other photos of 3,000 hotels that were kept out of training (21,331 photos including the queries). The dev queries search the same 24,554-photo gallery as in Experiment 1, with the official occlusion masks at three levels: `low`, `medium` and `high`, which hide a median of 1.0%, 14.0% and 26.4% of the photo. The encoder sees only the central square of the photo, where a `high` occlusion mask covers a larger share, a median of 39%. The held-out occlusion masks are smaller, with a median of 19%.

#### Scoring

The score is recall at 10 (R@10): the share of queries for which a photo from the right hotel appears in the top ten results. R@1 and R@100 are defined the same way. The Hotels-50K paper reports the same measure as "top-K accuracy". Differences come with a 95% interval from a paired bootstrap over the same queries, and an interval that excludes zero is unlikely to be chance. For trained models, tables show the mean over the three seeds, ± their standard deviation. "3 of 3 seeds" means that the interval excluded zero in all three runs. The three runs share the same queries, so this shows that a result does not depend on the training seed; it is not three independent confirmations.

#### Choosing the color of the hidden region

What color should the hidden region be before the photo is encoded? A test without any training settled this. Painting it with the photo's own **mean color** scores 2.1 points [+0.7, +3.6] above white on the frozen encoder at `high`. Black and a color that is rare in hotel photos score slightly below white. Mean color is therefore the main setting, and white and black were always scored alongside it, so that no method wins because of its fill color. The color was chosen on the same dev queries that are used for reporting, so the dev scores may be slightly too good. The final check used mean color on queries that played no part in the choice, but it did not compare the colors again.

Painting a hidden region in a mean color is a known choice: Hide-and-Seek (Singh and Lee, ICCV 2017, [arXiv 1704.04232](https://arxiv.org/abs/1704.04232)) and Random Erasing use the mean of the whole dataset, while we use the photo's own.

All occlusion masks here are painted onto the clean query in memory. Experiment 2 used the dataset's own black files, whose compression alone moves scores by about 1 point. The scores of the two experiments are therefore not directly comparable: with nothing done, the frozen encoder scores 34.2 at `high` there and 36.1 here.

### Results

#### Every occlusion-trained encoder beats doing nothing, whatever its training shapes

| Model | Held-out, unseen person outlines | Dev `low` | Dev `medium` | Dev `high` |
| --- | --- | --- | --- | --- |
| Frozen encoder, mean-mask query | 49.0 | 43.6 | 41.3 | 36.1 |
| Frozen encoder, FLUX-filled query | not run | 44.1 | 42.4 | 40.8 |
| `occl-mixed` | 54.3 ± 0.6 | 46.0 ± 0.2 | 44.1 ± 0.3 | 42.2 ± 0.4 |
| `occl-people` | 54.3 ± 0.3 | 46.2 ± 0.1 | 44.3 ± 0.1 | 42.0 ± 0.1 |
| `occl-rect` | 54.3 ± 0.3 | 46.0 ± 0.2 | 43.7 ± 0.3 | 41.4 ± 0.2 |
| _Frozen encoder, clean query_ | 54.4 | 44.3 | 43.9 | 44.5 |
| _`occl-mixed`, clean query_ | 56.1 ± 0.6 | 46.3 ± 0.4 | 45.7 ± 0.4 | 46.2 ± 0.7 |

_R@10. The occlusion-trained encoders are scored on the mean-mask query, except in the last row._

- **All nine runs beat the frozen encoder on every set of queries and with every fill color.** The gain is 4.6 to 5.6 points on held-out hotels and 5.2 to 6.5 points at dev `high`.
- **Varied shapes bring nothing over person silhouettes.** `occl-mixed` and `occl-people` are tied everywhere.
- **Rectangles are slightly worse, and clearly so only at `high`.** `occl-rect` is 0.6 to 0.8 points behind there, and the ranges of the three seeds do not overlap.
- **The encoders hold their own against FLUX.** They are ahead at `low` (+1.8 to +2.2, significant in 9 of 9 runs) and `medium` (+1.0 to +2.1, 6 of 9), and about level at `high` (+0.5 to +1.8, 1 of 9). On white-mask and black-mask queries they are also level with FLUX at `high` (−0.7 to +1.0, none significant).
- **They are far cheaper.** Encoding a query takes 12.9 ms on an A100, against 6.5 to 6.8 seconds for one FLUX fill.

#### Occlusion masks that are not shaped like people

All the occlusion masks above are person outlines, so the same 500 held-out photos were scored again with two other sets of occlusion masks: outlines of everyday objects (1,857 shapes from 19 VOC classes), and free-form scribbles made with the published algorithm of DeepFill v2 ([arXiv 1806.03589](https://arxiv.org/abs/1806.03589)), with our own settings. No model trained on these exact shapes, although `occl-mixed` trained on similar kinds.

| Occlusion masks | Frozen encoder | `occl-mixed` | `occl-people` | `occl-rect` |
| --- | --- | --- | --- | --- |
| Object outlines | 50.4 | 53.3 ± 0.1 | 53.6 ± 0.4 | 53.1 ± 0.3 |
| Free-form scribbles | 48.0 | 53.1 ± 0.3 | 52.9 ± 0.6 | 52.1 ± 0.4 |

_R@10, mean color. Compare within a row: the object outlines are smaller (median 18% of the photo) than the scribbles (26%)._

The answer is the same. Every run beats the frozen encoder, and the encoder trained only on people copes with objects and scribbles as well as the one that trained on them. Rectangles are again slightly behind, most clearly on scribbles.

#### What Part 1 says

**Occlusion training carries over to shapes it has not seen, and the shape used in training hardly matters.** Black et al. (IJCV 2021) reported the same on Hotels-50K with an older encoder: "the specific strategies used for augmentation were less relevant than including some robustness to occlusions at all for this domain". Our result confirms theirs on a 2025 encoder. The order of the shapes differs, though. Their best occlusion masks for training, at `high`, were built from small rectangles and came out slightly ahead of silhouettes, while our rectangles are slightly behind. Nor does this hold for every task: in human pose estimation, Sárándi et al. (2018, [arXiv 1808.09316](https://arxiv.org/abs/1808.09316)) trained on one shape and tested on others, and there the training shape mattered.

Not all of the gain is about occlusion. The occlusion-trained encoders are also better on clean queries (44.5 → 46.2 at dev `high`). The comparison that isolates the effect of the occlusion masks is in Experiment 2, where the same training without occlusion masks came out 5.2 points behind.

## Part 2: Can a fill still add anything?

### Why we measured before training

The encoder cuts a photo into 196 patches and passes them through 12 blocks. In each block, every patch can read all the others, which is called attention. After the last block, the outputs of all patches are averaged into the photo's vector. These outputs are called features, and hidden patches have them too.

The original plan was **feature-space inpainting**: to train a module that guesses the features the hidden patches should have had, on top of `occl-mixed`, in 12 further runs. Before starting, we looked at how much such a module could win. At dev `high`, the mean-mask query scores 42.2 and the same encoder on the clean query scores 46.2. **Even a perfect guess can therefore add only about 4 points.**

So we first ran a set of tests that need no training. Each one takes the three finished `occl-mixed` encoders, changes one thing about the query or the search, and scores the dev queries again:

1. **[Perfect guess](#a-perfect-guess-would-be-worth-4-points).** If the true features of the hidden patches are inserted, how much is there to win?
2. **[Mask-aware pooling and visible-token encoding](#mask-aware-pooling-and-visible-token-encoding-do-not-help-the-occlusion-trained-encoder).** Do the two mask methods of Experiment 1 help this encoder too?
3. **[Choosing when to fill](#no-signal-we-tried-tells-us-when-a-fill-will-help).** Can we tell in advance which queries a FLUX fill will help?
4. **[Adding the fill](#adding-a-flux-fill-to-the-mean-mask-query-gains-about-2-points).** Is it better to add the vector of a fill to that of the mean-mask query than to replace one with the other? Two follow-ups ask whether [cheap inpainters](#cheap-inpainters-do-not-give-the-same-gain) give the same gain, and [where in the photo](#the-gain-seems-to-come-from-what-the-fill-paints-into-the-hidden-region) the gain comes from.
5. **[Comparing patches](#comparing-patches-helps-but-not-because-of-the-occlusion).** Does it help to compare the best 100 results with the query again, patch by patch? The same section tests averaging the query with its top results.

The settings were fixed before each test ran. As a safety check, each script first had to score queries with known results again, and it stopped unless every one of them got the same rank as before. This catches mistakes in how the photos, the encoders and the gallery are loaded, but not mistakes in the part that is new.

### Results

All tables show R@10, averaged over the three seeds, with the hidden region in the photo's mean color. "Gain" is relative to the mean-mask query, and "seeds" counts the runs whose 95% interval excludes zero.

#### A perfect guess would be worth 4 points

What if a module could guess the hidden patches perfectly? We can test that by cheating: run the encoder on the clean query, copy the features of the hidden patches, and insert them into the run on the occluded query. This is a known diagnostic called activation patching, used on Vision Transformers in [arXiv 2510.09794](https://arxiv.org/abs/2510.09794) and [arXiv 2603.13652](https://arxiv.org/abs/2603.13652). We use it to find the ceiling for a retrieval task.

| Dev `high` | R@10 | Gain | Seeds |
| --- | --- | --- | --- |
| Mean-mask query | 42.2 | | |
| True features inserted after block 4 / 8 / 12 | 46.3 / 46.2 / 46.3 | +4.0 / +4.0 / +4.0 | 3 of 3 each |
| Clean query | 46.2 | +4.0 | 3 of 3 |

At `high`, a perfect guess recovers everything the occlusion mask costs, whichever block it is inserted after. On held-out hotels, inserting it later recovers less (see [Full details](#full-details)). With less of the photo hidden, there is less to win: +1.6 at `medium`. Any real module would guess imperfectly and get less.

#### Mask-aware pooling and visible-token encoding do not help the occlusion-trained encoder

[Experiment 1](../stage1/README.md#using-the-occlusion-mask-inside-the-encoder) tested two ways of using the occlusion mask inside the encoder. **Mask-aware pooling** leaves the hidden patches out of the final average. **Visible-token encoding** does that too, and also stops the visible patches from reading the hidden ones. There, mask-aware pooling helped the frozen encoder. Neither method helps the occlusion-trained one.

Visible-token encoding changes two things at once, so on its own it cannot show which of them matters. We therefore also ran the missing combination, in which the visible patches cannot read the hidden ones, but the average still includes all 196 patches:

| R@10 at dev `high` | Hidden patches count in the average | Hidden patches left out of the average |
| --- | --- | --- |
| **Visible patches can read them** | Mean-mask query: **42.2** | Mask-aware pooling: **41.8** (−0.5, 0 of 3 seeds) |
| **Visible patches cannot read them** | The missing combination: **37.6** (−4.7, 3 of 3) | Visible-token encoding: **38.2** (−4.0, 3 of 3) |

_In brackets: the gain over the mean-mask query. About 107 of the 196 patches are hidden. Experiment 1 removes the hidden patches before the encoder, while here they are blocked from attention, which gives the same vector for visible-token encoding._

- **Going down a column, the score drops by 3.5 to 4.7 points.** Stopping the visible patches from reading the hidden ones is what hurts. After occlusion training, they have come to rely on what is at the hidden positions.
- **Going across a row, it changes by only 0.5 to 0.7 points,** down in the first row and up in the second. Whether the hidden patches count in the average hardly matters.

The frozen encoder behaves differently. Mask-aware pooling gains 3.1 points [+1.5, +4.8], while both combinations in the second row score about the same as its plain mean-mask query. Without occlusion training, the hidden patches do hurt the average.

#### No signal we tried tells us when a fill will help

Replacing the mean-mask query with a FLUX fill gives 42.8, only 0.6 points more (0 of 3 seeds). That average hides movement in both directions: the fill finds the right hotel for 40 queries that the mean-mask query misses (**fill help**), and loses it for 34 others (**fill harm**). If we could tell the two cases apart, we could use the fill only when it helps. Cronen-Townsend et al. asked the same question about expanded queries in text search, and Long et al. ([arXiv 2601.20391](https://arxiv.org/abs/2601.20391)) about generated images in text-to-image search, where learned selectors did no better than chance.

We tested eight signals that are available without knowing the answer, such as how much several fills agree with each other, how much of the photo is hidden, and how confident the search looks. They were tested against the average of five fills, on a scale where 0.5 is a coin flip and 1 is perfect. None works:

- For whether the fill ranks the right hotel higher, they score between 0.47 and 0.52.
- For whether it moves the right hotel into or out of the top ten, they score between 0.39 and 0.60. Only about 75 queries per seed qualify, and no signal is reliable across the three seeds.

Some of them do predict whether a query will succeed at all (0.76 to 0.80), but not whether filling it helps.

We also tried five rules, fixed beforehand, that use such signals to choose between the two vectors for each query, or to decide how much the fill counts. The best of them gains 1.2 points at `high`, less than simply adding the fills, as the next section shows.

#### Adding a FLUX fill to the mean-mask query gains about 2 points

Choosing between the two vectors gains little, but using both works. We add the vector of the mean-mask query to the vector of the filled query and search once with the sum. Adding instead of replacing is not our idea: MoDE ([arXiv 2505.04306](https://arxiv.org/abs/2505.04306)) keeps the occluded face next to its repainted versions, and DAR ([arXiv 2501.15379](https://arxiv.org/abs/2501.15379)) adds the vectors of generated images to a text query.

![Two rows with invented scores. In the first, only the filled query is searched, and a wrong hotel comes first with 0.62, ahead of the right hotel with 0.58. In the second, the vectors of the mean-mask query and the filled query are added. The right hotel then comes first with 0.60 + 0.58 = 1.18, although each query on its own ranks a different wrong hotel first.](../../docs/figures/stage3/sum_of_vectors.svg)

_A drawn example of how adding can help. The scores are invented, and the chair stands for something FLUX made up._

In the example, each query on its own is fooled, but by a different wrong hotel. The right hotel is a close second both times, so it comes first in the sum. This works because searching with the sum ranks the gallery exactly as adding up the two similarity scores would. We have not tested whether this is why the sum helps on the real queries.

The results:

| Dev `high` | R@10 | Gain | Seeds |
| --- | --- | --- | --- |
| One FLUX fill, replacing the mean-mask query | 42.8 | +0.6 | 0 of 3 |
| Best of five per-query rules (a weighted sum with the five-fill average) | 43.5 | +1.2 | 3 of 3 |
| Five FLUX fills averaged, replacing the mean-mask query | 44.0 | +1.7 | 2 of 3 |
| **Mean-mask query + one FLUX fill** | **44.0** | **+1.7** | 3 of 3 |
| **Mean-mask query + five FLUX fills** | **44.6** | **+2.4** | 3 of 3 |
| Mean-mask query + a control fill (flat colors, noise or a mirrored copy) | 42.0 to 42.3 | −0.3 to +0.1 | 0 of 3 |

The sum with five fills recovers 2.4 of the 4.0 points available. The control fills test one thing: if simply averaging any two versions of the photo helped, they would gain too, and they do not. FLUX contributes something the encoder lacks.

The advantage of adding over replacing is clear only when all levels are taken together. Compared directly with the fill alone at `high`, the sum is +1.2 with one fill (1 of 3 seeds) and +0.6 with five (0 of 3). Pooled over the three levels, with one fill, it is +0.7 (3 of 3).

**This advantage did not appear again on the new queries of the [final check](#results-on-the-new-queries).** There the sum and the fill alone are level, both at `high` (48.2 against 48.1) and pooled over the levels (−0.1 [−0.6, +0.4]). What did hold there is the gain of the sum over the mean-mask query. Whether adding beats replacing is therefore open.

The sum is also the safer choice. With one fill it helps 30 queries and harms 13, against 40 and 34 when the fill replaces the photo. On the new queries it again harms fewer (9 against 20), but it also helps fewer (27 against 36). The cost is the FLUX fill itself, 6.5 to 6.8 seconds each.

**The gain grows with the occlusion level:**

| Level | Mean-mask query | One FLUX fill | Sum | Clean query | Gain of the sum | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| `low` | 46.0 | 45.8 | 45.9 | 46.3 | −0.1 | 0 of 3 |
| `medium` | 44.1 | 43.9 | 44.7 | 45.7 | +0.6 | 1 of 3 |
| `high` | 42.2 | 42.8 | 44.0 | 46.2 | +1.7 | 3 of 3 |

At `low` even the clean query is only 0.3 points better, so there is nothing to recover. "Add, don't replace" is not a universal rule either. If only the very first result counts (R@1), the fill alone does as well as the sum at `medium` (+1.9 against +1.6).

#### Cheap inpainters do not give the same gain

A FLUX fill takes about 6.5 seconds on an A100, a large data-center GPU. If a cheaper inpainter gave the same gain, the sum would be practical. We tried two. **Telea** ([2004](https://doi.org/10.1080/10867651.2004.10487596)) is a classical method that spreads the colors at the edge of the hidden region inward. **LaMa** (Suvorov et al., WACV 2022) is a neural network that fills the hidden region in a single pass. Telea takes 0.21 seconds per photo at `medium` and 0.36 at `high`, on one CPU thread. LaMa takes about 0.10 seconds on an RTX A4000, a much smaller GPU than the A100. The three times come from different hardware, so they only show the order of magnitude.

| Dev `high` | R@10 | Gain | Seeds |
| --- | --- | --- | --- |
| Mean-mask query | 42.2 | | |
| Telea fill, replacing the mean-mask query | 39.5 | −2.7 | 3 of 3 |
| LaMa fill, replacing the mean-mask query | 39.4 | −2.8 | 3 of 3 |
| Mean-mask query + Telea fill | 42.1 | −0.2 | 0 of 3 |
| Mean-mask query + LaMa fill | 42.5 | +0.2 | 0 of 3 |
| **Mean-mask query + one FLUX fill** | **44.0** | **+1.7** | 3 of 3 |

_Measured on an A100. The FLUX row was measured again next to the others._

- **On the occlusion-trained encoder, only the FLUX sum gains.** Used alone, the cheap fills are worse than leaving the hidden region one flat color. Added to the mean-mask query, they change nothing that we could detect. The interval of each run is about ±1 point, so a smaller gain could be hidden.
- **At `medium` the picture is similar.** At R@10 no sum gains clearly (FLUX +0.6, 1 of 3 seeds). At R@1 the FLUX sum gains 1.6 points (3 of 3), against −0.1 for Telea and +0.4 for LaMa (0 of 3 each).
- **The frozen encoder does profit from cheap fills.** At `high`, its sum gains 6.1 points [+4.4, +7.8] with FLUX, 3.6 [+2.1, +5.1] with LaMa and 1.7 [+0.3, +3.1] with Telea. Both cheap sums stay below the FLUX sum. Without occlusion training, there is more left for a fill to repair.

Searching Hotels-50K with a Telea fill is a re-test: Black et al. (WACV 2020 and IJCV 2021) did it under the name "Fast Marching", and on their encoders, which were not trained with occlusion masks, it scored above the occluded query. On our frozen encoder it is level with the mean-mask query at `high` (−0.4 [−2.3, +1.4]). We did not find the sum with a Telea or LaMa fill in earlier work, but the sum itself is not our idea (see [How this compares with earlier work](#how-this-compares-with-earlier-work)).

Because the cheap fills showed no gain, neither is among the main claims of the [final check](#the-final-check-one-scoring-on-new-queries). LaMa was scored there once more as a secondary comparison, with the same outcome, and Telea was left out.

#### The gain seems to come from what the fill paints into the hidden region

Why does the sum work when the fill alone does not? One guess is that a filled query leans too much on its painted-in pixels, and that adding the mean-mask query merely dilutes them. We can test this, because a match score can be taken apart. The encoder averages the outputs of the 196 patches and passes the average through one linear layer. The score of a match is therefore a sum with one share per query patch, and computing the shares takes only the gallery vector that is already stored. For example, if a match scores 0.40 and the filled patches supply 0.20 of it, half of the match rests on painted-in pixels.

This way of splitting a score is not ours. It is the region decomposition of Stylianou, Souvenir and Pless ([WACV 2019](https://arxiv.org/abs/1901.00536)), which Black et al. (WACV 2022) extended to Vision Transformers. We apply it to queries filled by FLUX. "Filled patches" are the patches that contain any part of the hidden region.

We ran two tests with this. The first gives the filled patches less weight in the average of the filled query. The second asks which patches of the fill the sum needs. The encoder still processes the whole filled photo, but only some of its 196 patch outputs are averaged before the result is added to the mean-mask query:

- **The whole fill** averages all 196. This is the [sum used so far](#adding-a-flux-fill-to-the-mean-mask-query-gains-about-2-points).
- **Its filled patches only** averages the patches that contain painted pixels, about 103 at `high`. This is the part that the mean-mask query does not have.
- **Its visible patches only** averages the other 93, which show the same real pixels as in the mean-mask query.

![The filled query goes through the encoder once. Its patch outputs are then averaged in three ways, and each average is added to the vector of the mean-mask query. All 196 outputs give an R@10 of 44.0, only the filled patches 44.1, and only the visible patches 43.2.](../../docs/figures/stage3/sum_which_patches.svg)

_The second test. The room is drawn, the scores are real._

**The visible patches have the same pixels in both photos, but not the same outputs.** Take the patch in the top left corner. The encoder never handles it alone: in each of the 12 blocks, it reads all the other patches. In the mean-mask query some of those are a flat color, and in the filled query they show what FLUX painted. On the occlusion-trained encoder, the outputs of such a patch in the two photos therefore drift apart: by 0% before the first block, 4% after it, 18% after block 6 and 41% at the end. They still stay close, with a similarity of 0.90, against 0.47 for two different visible patches of the same photo.

_Measured on 100 dev queries at `high`. The three seeds agree. The percentages are the length of the difference between the two outputs, relative to the output in the mean-mask query. About 4% of the visible patches are left out, because their pixels differ slightly._

Averaging in the visible patches of the fill therefore mostly repeats what the mean-mask query already has. That gives the painted patches less weight, but the table below shows no loss from it.

Both tests together:

| Dev `high` | R@10 | Gain | Seeds |
| --- | --- | --- | --- |
| Mean-mask query | 42.2 | | |
| FLUX fill alone, filled patches weighted 0 / 0.25 / 0.5 / 0.75 | 42.3 / 42.9 / 43.3 / 43.0 | +0.1 / +0.7 / +1.0 / +0.8 | 0 of 3 each |
| FLUX fill alone, all patches weighted 1 | 42.8 | +0.6 | 0 of 3 |
| Mean-mask query + visible patches of the fill | 43.2 | +1.0 | 1 of 3 |
| **Mean-mask query + filled patches of the fill** | **44.1** | **+1.9** | 3 of 3 |
| **Mean-mask query + the whole fill** | **44.0** | **+1.7** | 3 of 3 |

_Measured on an A100, with one FLUX fill per query._

- **Turning the filled patches down does not replace the sum.** No weight gives a gain that holds across the seeds.
- **The filled patches alone bring as much as the whole fill.** The difference of 0.2 points is a tie (0 of 3 seeds), so leaving out the visible patches of the fill costs nothing we could detect. The gain therefore seems to come from the content that FLUX puts in the hidden region, which fits the finding that cheap inpainters do not give it. This is not proven. The sum with only the visible patches is 0.7 points below the full sum, but clearly so in only 1 of 3 seeds. At `medium`, neither half gains clearly (0 of 3 each). The halves are also not fully separate, because attention lets each patch read all the others.
- **Painted patches count as much as real ones.** They supply about 52% of the score of the top match at `high` and 32% at `medium`, almost exactly their share of the area (a ratio of about 0.99). This holds for the frozen and the occlusion-trained encoders alike.
- **That share does not tell us when to trust a fill.** As a signal for whether the fill ranks the right hotel higher at `high`, it is a coin flip on the occlusion-trained encoders (0.50, on the scale where 0.5 is chance), like the eight signals above. On the frozen encoder it reaches 0.60, about what the size of the hidden region alone gives (0.58).

On the frozen encoder at `high`, every weight gains about the same (+4.6 to +5.0), and the sum still gains most (+6.1).

These are many comparisons with no correction for their number, so a single "1 of 3" should not be leaned on. In a short search we did not find an earlier measurement of how much of a retrieval score comes from an inpainted region, but we read only a few papers for this.

#### Comparing patches helps, but not because of the occlusion

Another way to use more of the photo is **re-ranking**: take the 100 best results and compare them with the query again, patch by patch instead of by a single vector.

| Query | Dev `high` | Dev `medium` |
| --- | --- | --- |
| Mean-mask query | 42.2 | 44.1 |
| Mean-mask query + re-ranking | 43.8 | 45.1 |
| Sum with one FLUX fill | 44.0 | 44.7 |
| Sum with one FLUX fill + re-ranking | **44.7** | **46.1** |

Re-ranking gains about as much on clean queries as on occluded ones (+1.8 against +1.6 in its best setting), so it improves search in general rather than repairing the occlusion. It also needs the patch features of every gallery photo, about 7.4 GB here. Combined with the sum it reaches +2.5 at `high` and +2.0 at `medium` (3 of 3 seeds each). At `high` the two overlap, since their separate gains would add up to +3.3. At `medium` they do not (+1.6 added up, +2.0 together).

On the new queries of the [final check](#results-on-the-new-queries), the combination held at `high` (+3.5) but not at `medium` (+0.9, 1 of 3 seeds).

A related trick, **query expansion**, averages the query with its top results and searches again. It hurts by 2.8 to 5.6 points. The first result is right for only 28% of queries, so the average mostly pulls in wrong hotels.

#### What Part 2 says

**The 12 planned training runs were parked.** This does not show that a trained guesser would fail. It shows that the most it could win is about 4 points, and that a simple sum with five FLUX fills already gets more than half of that.

## Side check: is the layer before the last one better for search?

This check is not about occlusion. It asks whether the encoder's vector is taken from the right place. The averaged patch outputs are 768 numbers, and a final linear layer turns them into the 512 numbers we search with. Vo and Hays (WACV 2019, [arXiv 1803.03310](https://arxiv.org/abs/1803.03310)) proposed searching with features from before that last layer. Liu, Xuan, Zhang, Stylianou and Pless (ICML 2019 workshop, [arXiv 1909.07464](https://arxiv.org/abs/1909.07464)) compared the two layers and cite Vo and Hays.

Their reason is overfitting. The last layer is closest to the training loss, so it can fit the training classes too tightly and then do worse on new ones. Liu et al. show this on car photos. With one of their training methods (semi-hard negatives), the last layer scores higher on the car types seen in training (R@1 94.3 against 91.9), but much lower on new car types (60.6 against 80.2).

We re-tested the idea on our frozen encoder, and **the outcome is the opposite: the earlier layer is worse.**

| Frozen encoder, R@10 | Dev `medium`: 512 numbers | 768 numbers | Difference | Dev `high`: 512 numbers | 768 numbers | Difference |
| --- | --- | --- | --- | --- | --- | --- |
| Clean query | 43.9 | 39.4 | −4.5 [−6.2, −2.8] | 44.5 | 39.9 | −4.6 [−6.4, −2.9] |
| Mean-mask query | 41.3 | 37.3 | −4.0 [−5.8, −2.2] | 36.1 | 33.5 | −2.6 [−4.7, −0.6] |
| FLUX-filled query | 42.4 | 38.7 | −3.7 [−5.4, −2.1] | 40.8 | 37.8 | −3.0 [−4.7, −1.3] |

_Measured on an A100._

At R@1, the measure used in both papers, the earlier layer is clearly worse in five of the six comparisons, by 2.1 to 4.7 points. The sixth, the mean-mask query at `high`, is a tie (−0.1 [−1.6, +1.5]).

The test is fair on the main point. The papers' claim is about new classes, and none of the dev or gallery hotels were among the hotels that the frozen encoder was trained on.

This changes the gallery, which this project otherwise avoids: its photos have to be encoded again to get their 768 numbers. Encoding them again does not explain the loss. On an A100 the new 512-number vectors are almost the same as the stored ones (a similarity of at least 0.99997), and searching with them changes the number of hits by at most one query in any row. On an RTX A4000 they were identical to the stored ones, bit for bit.

The three `occl-mixed` encoders also do worse with the earlier layer, in all 18 comparisons, but they are not a clean test. Occlusion training also changed their final layer, so their 768 numbers are no longer lined up with those of the gallery, which come from the frozen encoder.

The check does not say why the published advantage does not carry over. We see three possible reasons, and have tested none of them:

- **Much more training data.** The car dataset has 98 training classes, while the frozen encoder was trained on about 23,000 hotels and 195,000 photos. Vo and Hays themselves guess that the problem shrinks when the training set is larger. We find this reason the most likely.
- **A different kind of network.** Both papers used convolutional networks, and ours is a Vision Transformer.
- **How the frozen encoder was picked.** Its best checkpoint was chosen by the score of its 512 numbers on held-out hotels, which slightly favors the last layer.

The check covers one encoder and one split.

## Side check: does it matter if the hidden area is split into several regions?

Almost every dev query (95.8% at `medium`, 96.6% at `high`) has one connected hidden region, but an investigator may hide two or three things in one photo. This check asks whether the encoders cope when the same hidden area is split into several separate regions. It needs no training and no fills, and it was run on the dev split after the final check.

**How the queries were made.** For each dev query we took its own silhouette, made 1, 2 or 3 copies, shrank the copies so that together they hide the same area as the original, and placed them at random, at least 16 pixels apart. The set with one copy was made the same way, so that the sets differ only in the number of regions. A query is used only if all of its sets could be made. At `medium` that leaves 964 of the 1,000 queries. At `high` only 288 have room for three copies, and they are easier queries than the rest: with their original occlusion masks they reach 48.6, against 39.7 for the other 712. Some silhouettes are in two parts themselves (39 of the 964 at `medium`, 7 of the 288 at `high`); leaving these queries out does not change the outcome.

**What was fixed beforehand.** Splitting "changes the result" only if all three `occl-mixed` seeds move in the same direction, each with a 95% interval that excludes zero, at R@10 and compared with the set that has one region.

| Level | Regions | Queries | Patches touched | R@10 | Change against one region | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| `medium` | 1 | 964 | 32.3% | 43.6 | | |
| `medium` | 2 | 964 | 36.6% | 43.9 | +0.2 [−1.0, +1.5] | 0 of 3 |
| `medium` | 3 | 964 | 39.7% | 44.2 | +0.5 [−0.9, +1.9] | 0 of 3 |
| `high` | 1 | 288 | 42.9% | 48.0 | | |
| `high` | 3 | 288 | 51.1% | 45.8 | −2.2 [−4.9, +0.5] | 0 of 3 |

_R@10 and the change are means over the three `occl-mixed` seeds. "Patches touched" is the share of the encoder's 196 patches that contain any hidden pixel. The hidden area is the same within a level: 21.9% of what the encoder sees at `medium` and 30.3% at `high`._

- **At `medium`, splitting makes no detectable difference,** and a loss of more than about 1 point is unlikely.
- **At `high`, the check is inconclusive.** All three seeds lean down (−1.7, −2.8 and −2.1), none of them clearly, and with 288 queries a loss of up to 5 points cannot be ruled out. R@1 and R@100 do not lean the same way (+0.5 and +2.4).
- **Two things change together.** The same area in more regions touches more patches, so the check could not tell which of the two a drop came from.
- **Moving the silhouette alone changes nothing we can detect:** −0.4 [−1.7, +0.9] at `medium` and −0.6 [−2.9, +1.7] at `high`, compared with the original occlusion masks.
- The frozen encoder and the encoders trained on other shapes show the same picture: no interval excludes zero.

Fills were to be added only if splitting changed the result, so none were made. We had left out two regions at `high` because we expected two large shapes to fit apart only rarely. That was wrong: a separate count, not made by the scripts listed below, found room for two copies in 468 queries, against 288 for three.

Black et al. (WACV 2020 and IJCV 2021) tested several scattered rectangles on Places2. The IJCV 2021 paper says that the size, shape and distribution of the hidden region play a role. It bases this on how the inpainters rank on scattered rectangles (Places2) and on person shapes (Hotels-50K), two tests that also differ in dataset and measure. We know of no study that varies the number of regions while the hidden area stays the same, but we have not searched for one systematically.

## The final check: one scoring on new queries

_The [results](#results-on-the-new-queries) are at the end of this section._

All of Part 2 was measured on the same 1,000 dev queries, which we have looked at many times. With so many comparisons, some of the gains may be luck. **Dev-2** is the check on that: 838 queries, one per hotel, from hotels that are not in dev, the held-out hotels, the test queries or the training photos. They search the same gallery, and their occlusion masks are about as large as on dev (a median of 1.0%, 14.4% and 26.6% of the photo).

Dev-2 was scored **once**, on December 22, 2026. The comparisons and the rule for each were written down before any result existed, so that we could not pick the ones that happened to work.

### What has to hold

| | Claim, measured in R@10 | Result on dev | It holds on dev-2 if | Chance of passing |
| --- | --- | --- | --- | --- |
| 1 | The occlusion-trained encoder beats the frozen one on the mean-mask query, at `high` | +6.1 (3 of 3 seeds) | 3 of 3 seeds gain | 100% |
| 2a | Training on varied shapes or on people only makes no visible difference, at `high` | 42.2 and 42.0, seed ranges overlap | The seed ranges overlap | 92% |
| 2b | Training on rectangles is worse than both, at `high` | 41.4, every seed below every seed of the others | The same is true | **36%** |
| 3 | Mean-mask query + one FLUX fill beats the mean-mask query, at `high` | +1.7 (3 of 3) | 3 of 3 seeds gain | **43%** |
| 4 | Mean-mask query + five FLUX fills beats the mean-mask query, at `high` | +2.4 (3 of 3) | 3 of 3 seeds gain | 79% |
| 5 | Mean-mask query + one FLUX fill + re-ranking beats the mean-mask query, at `medium` and at `high` | +2.0 and +2.5 (3 of 3 each) | 3 of 3 seeds gain, read separately for each level | 74% and 73% |

_Claims 1, 3, 4 and 5 use the three `occl-mixed` encoders. A seed gains if its 95% interval lies above zero. The last column is explained below._

A claim that misses its rule is reported as **not confirmed**, together with its numbers. That does not prove the effect is absent, because a real effect can miss these rules too. The last column shows how easily. It assumes that the dev results are exactly right, draws 838 queries at random from the dev queries 10,000 times, and counts how often each rule holds. For example, claim 3 passes in only 43% of the draws: missing it would say little about whether the gain is real. Claims 4 and 5 pass in about three of four draws or more, so a miss there means more, but still not much on its own.

These chances are probably a little too high, because gains that were picked for looking good on dev tend to be smaller on new queries. They were computed on December 22 at 8:24 in the morning, before dev-2 was scored, and they change nothing in the rules.

Some rows were scored only for reference and have no rule: the clean queries, the FLUX fill alone, LaMa alone and added to the mean-mask query, and re-ranking without a fill. The last one was added on December 22, before any score existed. It shows how much of claim 5 comes from the re-ranking alone.

### Making the fills on smaller GPUs

Dev-2 needed 5,866 FLUX fills: one per query at each of the three levels, and four more per query at `high`. The A100s were in use, so the fills were made on four RTX A4000s. FLUX does not fit on one of these 16 GB cards with our settings, so its transformer was split across two. No setting of the inpainter was changed.

We compared both kinds of fill on six dev queries. They are almost the same, but not identical: inside the hidden region, the pixels differ by 0.47 on average, on a scale of 0 to 255. Two fills made with different random seeds differ by 7.5.

### Safeguards before the scoring

1. **Remake 24 random fills.** Each pair of cards made two fills at a time, which could in principle have spoiled one without an error message. The 24 were made again one at a time and had to match the originals byte for byte. This can catch a fault that affects many fills (more than about 12% of them), not a rare one.
2. **Score dev again with the final script.** It had to give exactly the same ranks as before wherever ranks from the same GPU type existed. Where they did not, the scoring would have been called off if one of the claims above had moved by more than 0.2 points on dev.
3. **Score dev-2.** The script refuses to run if the code has changed since step 2 or if any input is missing, and it refuses to score a second time.

All three passed. The 24 remade fills matched the originals byte for byte. On dev, the final script gave exactly the saved ranks in all 163 comparisons that had ranks from the same GPU type, an A100. Only the LaMa rows had none, and they stayed within 0.07 points of their numbers from the RTX A4000. No input was missing.

### Results on the new queries

Dev-2 was scored on December 22, 2026, on an A100. **Six of the seven comparisons held. The one that did not is re-ranking on top of the sum at `medium`.**

| | Claim, measured in R@10 | Dev | Dev-2 | Dev-2, each seed | By the rule | Averaged over the seeds |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | The occlusion-trained encoder beats the frozen one, at `high` | +6.1 | **+8.0** | +7.9, +8.1, +8.0 | Holds (3 of 3) | +8.0 [+6.0, +10.1] |
| 2a | Varied shapes and people only make no visible difference, at `high` | 42.2 and 42.0 | 46.1 and 46.6 | 45.9 to 46.2 and 46.2 to 46.9 | Holds, the ranges share one value | |
| 2b | Rectangles are worse than both, at `high` | 41.4 | 45.2 | 45.0 to 45.5 | Holds | |
| 3 | Mean-mask query + one FLUX fill, at `high` | +1.7 | **+2.1** | +2.1, +1.9, +2.3 | Holds (3 of 3) | +2.1 [+0.9, +3.4] |
| 4 | Mean-mask query + five FLUX fills, at `high` | +2.4 | **+2.4** | +2.4, +2.5, +2.3 | Holds (3 of 3) | +2.4 [+1.2, +3.6] |
| 5 | Mean-mask query + one FLUX fill + re-ranking, at `high` | +2.5 | **+3.5** | +3.9, +3.3, +3.2 | Holds (3 of 3) | +3.5 [+2.1, +5.0] |
| 5 | The same at `medium` | +2.0 | +0.9 | +1.0, +1.3, +0.5 | **Not confirmed** (1 of 3) | +0.9 [−0.04, +1.9] |

_The last column is a second reading that was also fixed before the scoring: the gain averaged over the three seeds, with one 95% interval. It supports a claim if the whole interval lies above zero. The column before it is the rule that decides._

- **The occlusion-trained encoder and the sums with FLUX fills held.** Claims 1, 3, 4 and 5 at `high` passed with all three seeds, and each gain is at least as large as on dev. Claims 2b and 3 were the two most likely to miss by chance, and both held.
- **Re-ranking on top of the sum is not confirmed at `medium`.** It gains 0.9 points, with one seed of three, and the averaged interval just includes zero. At R@1 the same comparison gains 3.2 points with all three seeds, but R@10 was the measure fixed beforehand, so the claim counts as not confirmed. Re-ranking without any fill shows the same pattern: +1.6 at `high` (3 of 3) and +0.2 at `medium` (0 of 3) at R@10, but +2.1 at `medium` at R@1 (3 of 3). At `medium`, then, re-ranking moved right hotels to the very top without bringing more of them into the first ten.
- **The training shapes kept their order, but only just.** Claim 2a held by the smallest possible margin: the two seed ranges share a single value, and people-only training is now slightly ahead of varied shapes, the reverse of dev. As on dev, this shows no difference between the two, which is not the same as showing that they are equal. Rectangles were lowest again: their best seed is 4 queries, of 838, below the worst seed of the other two.

**The rows without a rule** are these, at `high`:

| Query, dev-2 `high`, R@10 | Frozen encoder | Occlusion-trained encoder |
| --- | --- | --- |
| Mean-mask query | 38.1 | 46.1 |
| LaMa fill alone | 40.9 | 43.8 |
| Mean-mask query + LaMa fill | 42.1 | 46.0 |
| One FLUX fill alone | 45.6 | 48.1 |
| Mean-mask query + one FLUX fill | 45.5 | 48.2 |
| Mean-mask query + five FLUX fills | 46.5 | 48.4 |
| Mean-mask query + re-ranking | 43.9 | 47.6 |
| Mean-mask query + one FLUX fill + re-ranking | 47.1 | 49.6 |
| Clean query | 50.6 | 51.8 |

_The occlusion-trained column is the mean of the three `occl-mixed` seeds._

- **Occlusion training alone is again level with FLUX on the frozen encoder** (46.1 against 45.5 and 45.6), as in Experiment 2. This comparison has no test here.
- **There is more room than on dev.** The clean query is 5.7 points above the mean-mask query on the occlusion-trained encoder, against 4.0 on dev. The sum with five fills recovers 2.4 of them.
- **LaMa again gives the occlusion-trained encoder nothing:** −0.1 at `high`, and +0.6 at `medium` with one seed of three. On the frozen encoder its sum gains 4.1 points, against 7.4 for FLUX.
- **The gain of the sum again grows with the level:** +0.1 at `low`, +0.8 at `medium` (1 of 3 seeds) and +2.1 at `high`.
- **The sum did not beat the fill alone this time.** At `high` they are level, 48.2 against 48.1, where the sum led by 1.2 on dev. Pooled over the three levels, the difference is +0.7 [+0.2, +1.1] on dev and −0.1 [−0.6, +0.4] on dev-2. We made this comparison only after seeing the scores, so it describes dev-2 and tests nothing. What the final check confirms is that the sum beats the mean-mask query. Whether [adding beats replacing](#adding-a-flux-fill-to-the-mean-mask-query-gains-about-2-points) is open again.

The second reading and the comparison with the fill alone come from [`second_reading_dev2.py`](second_reading_dev2.py). It reads the saved ranks and scores nothing again. Dev-2 has now been looked at, so anything further read from it is a description and no longer a fresh check.

## What this decided

- **Occlusion training is the method to build on, and the training shape matters little.** It needs no inpainter at search time, and its gain held on the new queries. Only rectangles are slightly behind.
- **The 12 planned runs of feature-space inpainting stay parked.** On dev at `high` there was too little room for them, for the reasons given at the end of [Part 2](#what-part-2-says). The new queries left more room, 5.7 points, of which the sum with five FLUX fills got 2.4.
- **On the occlusion-trained encoder, a fill can still add about 2 points at `high`, but of the inpainters we tried only FLUX does.** On the frozen encoder, cheap fills gain too when they are added to the mean-mask query, but less than FLUX. FLUX is a very large model, with about 12 billion parameters. Experiment 4 therefore asks whether a fill from a much smaller model, trained for one fixed encoder, can gain as much as a FLUX fill. The idea is from GitHub user abby621. Experiment 4 starts with the frozen encoder, where a fill has more to win: at dev `high`, the occlusion mask costs that encoder 8.4 points, against 4.0 for the occlusion-trained one. The plan and the first results are in [`notes/specs/stage4.md`](../../notes/specs/stage4.md).

This closes Experiment 3. Its results will be written up as an update of Black et al. (IJCV 2021).

## How this compares with earlier work

We searched the literature for the main findings before reporting them. The side check on several hidden regions was not searched systematically. Almost all of them have precedents, so they are best read as re-tests in a new setting: hotel photos, a gallery that stays fixed, a 2025 encoder and a 2024 inpainter. The full search is in the [prior-work note](../../notes/literature/stage3-fill-fusion-prior-work.md).

| Finding | Earlier work |
| --- | --- |
| Occlusion training makes the encoder robust | Stylianou et al. (AAAI 2019), the Hotels-50K paper. Stylianou et al. (AIPR 2017) had named masking off regions of the training photos as future work |
| A student that sees the occluded photo matches a frozen teacher that sees the clean one, and searches the teacher's gallery | Huber et al. (FG 2021, arXiv 2112.05646), for masked faces; Budnik and Avrithis (arXiv 2006.16331), for the fixed gallery |
| The training shape hardly matters | Black et al. (IJCV 2021), on Hotels-50K. Sárándi et al. (arXiv 1808.09316) found that it does matter in human pose estimation |
| Filling the hidden region, then searching with the filled query | Black et al. (WACV 2020), on Hotels-50K; with Telea, also Black et al. (IJCV 2021) |
| Occlusion training compared with inpainting | Black et al. (IJCV 2021), who found **inpainting ahead** |
| Adding the fill instead of replacing the photo | MoDE (arXiv 2505.04306) for occluded faces; DAR (arXiv 2501.15379) for text queries. On hotel photos, Bhavanasi and Stylianou ([AIPR 2023](https://doi.org/10.1109/aipr60534.2023.10440661)) add up the class scores of several object crops of one occluded photo, without a fill |
| Adding a Telea or LaMa fill to the photo's vector | Not found in our search. The sum itself has the precedents of the row above |
| Several fills beat one | MoDE; Kachuee et al. (arXiv 1905.09340) |
| No signal predicts when a fill helps | A similar negative result for generated images in text-to-image search (arXiv 2601.20391). Cronen-Townsend et al. asked the same question for text search, and also tried the overlap of result lists as a signal |
| Adding fills and re-ranking patches together | MoDE with DeepFace-EMD, for occluded faces |
| The perfect-guess test | A known diagnostic called activation patching (arXiv 2510.09794, 2603.13652) |
| The loss that pulls photos of the same hotel together | Xuan, Stylianou, Liu and Pless (ECCV 2020) |
| Mask-aware pooling helps a frozen encoder but not an occlusion-trained one | The method is the region search of Stylianou, Souvenir and Pless (WACV 2019), which Black et al. (WACV 2022) extended to Vision Transformers, see [Experiment 1](../stage1/README.md#using-the-occlusion-mask-inside-the-encoder). For the trained half, Messou (MS thesis, 2020) saw the same on Hotels-50K with mask-aware convolutions. Stylianou et al. (AIPR 2015) had already named the underlying problem, getting a CNN search to focus on the background of the photo, as future work |
| Splitting a match score into one share per patch | Stylianou, Souvenir and Pless (WACV 2019); Black et al. (WACV 2022), for Vision Transformers |
| Painted-in patches supply a share of the score equal to their area | Not found in a short search. The split itself has the precedents of the row above. The nearest we found is Williford et al. (ECCV 2020, arXiv 2008.00916), who inpaint parts of faces to test methods that explain face matches |
| Visible-token encoding | Jain et al. (ICLR 2022), who drop the patches; Covert et al. (ICLR 2023), who find that hiding patches from attention needs training with random masking |
| Query expansion hurts when the first results are often wrong | Chum et al. (ICCV 2007) |
| Patch re-ranking of the top 100 | DeepFace-EMD (arXiv 2112.04016), which found it helps occluded faces more than clean ones, unlike here. The patch score is the MaxSim of ColBERT (SIGIR 2020, arXiv 2004.12832). Black and Souvenir (CVPR 2025 workshops) match parts of hotel photos with a learned model |
| Searching with the layer before the last one | Vo and Hays (WACV 2019, arXiv 1803.03310), who proposed it; Liu, Xuan, Zhang, Stylianou and Pless (ICML 2019 workshop, arXiv 1909.07464), who compared the two layers. **Here it is worse** |

We read the Hotels-50K paper, the AIPR 2015 and AIPR 2017 papers on TraffickCam, the AIPR 2023 paper on object crops, the two papers on inpainting by Black et al., the WACV 2019 paper and MoDE in full. We read most of the others only in part, among them the two papers on the layer before the last one, and we know ColBERT, DINOv3 and Telea's own paper only from abstracts or index entries. A name in this table therefore means that the paper has the idea, not that it was the first. The note says how each one was read, except for Vo and Hays and Williford et al., which were added later. Of Williford et al. we read only part.

The comparison of occlusion training with inpainting is the one place where the main outcome differs on the same dataset. At `high`, Black et al. report a top-10 accuracy of .033 for the best inpainter against .028 for the best occlusion training, with .072 for clean queries. Here the two are about level. Their encoder (ResNet-18), inpainters (from around 2019), gallery (about a million photos, encoded again for each model) and test set all differ from ours, so we cannot say which change is responsible.

## What the results do not show

- **The final check is one look at 838 queries.** It covers only the [seven comparisons](#what-has-to-hold) fixed beforehand, of which it confirmed six. Everything else in Parts 1 and 2 was measured on held-out hotels or the dev split alone. Dev-2 has now been seen, so it cannot serve as a fresh check again, and the test queries have not been scored.
- **No occlusion mask was drawn on the real website.** Whether the generated brush strokes and scribbles resemble what investigators draw is unknown. Stylianou et al. (AIPR 2017) show a few example censored images, each with one connected hidden region, mostly a thick rounded blob. The paper does not make clear who drew those, and we have not compared ours with them.
- **TraffickCam's own inpainter was not tried.** The filled queries use FLUX and, as cheap alternatives, Telea and LaMa.
- **The cheap inpainters were tried in one setting only.** They worked at the same image size as FLUX, not at the photo's own size. Telea was scored on the dev split only.
- **The split of the score rests on one FLUX fill per query,** on the dev split only, and on many comparisons without a correction for their number.
- **Several hidden regions were tested in one way only:** copies of one silhouette, at least 16 pixels apart, on the dev split. At `high` the result is inconclusive, on 288 of the easier queries.
- **The layer check covers one encoder and one split.** It does not contradict the published results on other encoders and datasets.
- **The five-fill result exists only at `high`,** because five fills per query were made only for that level.
- **Rows marked "best" are optimistic,** because the best setting was read off the same dev queries.
- **The held-out photos are reused.** The outlines used for reporting are new, but the 500 photos are the same ones that picked the checkpoints. The dev split has no such overlap.
- **Hiding portable objects remains an open question.** We also wanted to know whether portable objects such as luggage mislead the search. Two attempts to detect them automatically failed: one found items in only 27 of 1,000 photos and visibly missed others, and the other mostly flagged fixtures such as headboards. Both used Grounding DINO, which Bhavanasi and Stylianou (AIPR 2023) had already used on hotel photos to find beds, lamps, artwork and other parts of the room. The idea is set aside until some photos are labeled by hand. Stylianou et al. (AIPR 2017) observed, from example results and without measuring it, that features from generic pretrained networks often seem to focus on "clutter" in the app photos, while those of their hotel-trained network do not.

## Reproducing the experiment

The plan and every decision are in [`notes/specs/stage3.md`](../../notes/specs/stage3.md), where decisions are numbered Q1, Q2 and so on; the design record is [ADR 0004](../../docs/adr/0004-stage-3-shape-robustness-and-retrieval-augmented-fill.md). The raw run records are in `data/stage3/STATUS.md` and `data/stage3/logs/`, which are not in git.

### Environment and data

Use the environment and data of [Experiment 2](../stage2/README.md#environment-and-data). Paths come from `data/paths.env` through [`local_paths.py`](../local_paths.py), and outputs go to `data/stage3/`.

The scripts also read files that the commands of the first two experiments make:

- from [Experiment 1](../stage1/README.md#commands), steps 1, 2, 4 and 5: the dev split, its queries and its FLUX fills in `data/dev/`, and the gallery vectors in `data/stage1/s1-03/`;
- from [Experiment 2](../stage2/README.md#commands): the silhouette caches, the held-out gallery vectors, the `occl` checkpoint and the dev ranks in `data/stage2/dev_eval/`.

Four more things are needed:

- the Hotels-50K test photos, in the folder named by `H50K_TEST_DIR` in `data/paths.env`, for the dev-2 queries;
- COCO 2017, for the object outlines. Only `annotations/instances_train2017.json` is read, from the folder named by `COCO_DIR` in `data/paths.env`;
- LaMa, for the cheap fills: the `big-lama` checkpoint and an environment of its own, both in `data/third_party/lama/`. The versions are at the top of [`make_cheap_fills.py`](make_cheap_fills.py);
- Grounding DINO and SAM, only for `precheck_portable.py`, which downloads them itself.

### Which GPU the numbers come from

The encoders run in half precision (fp16), and the same script gives slightly different results on different GPU types. The numbers of Part 2 and of the two side checks come from an A100, except the comparison of the outputs of the visible patches, which ran on a CPU in full precision (fp32). Three tests were first measured on an RTX A4000 and then run again on an A100: the cheap inpainters, the split of the score and the layer check. No conclusion changed. No difference moved by more than 0.3 points. Two counts of seeds changed, both for R@10 at `high`. With the filled patches weighted 0.5, the gain over the mean-mask query went from 1 of 3 seeds to 0 of 3. With them weighted 0.75, the difference from weighting all patches 1, which no table here shows, went from 0 of 3 to 1 of 3. When we ran the unchanged scripts on the A4000, only 97.0% to 98.8% of the queries got exactly the same rank as on the A100. The largest shift was 4 positions, and recall moved by at most 0.2 points.

This matters because the Part 2 scripts stop unless they reproduce earlier ranks exactly. On another GPU type, first make reference ranks on that same type, as in step 9 below. We first tried to allow small differences instead. That check failed on 4 of 26 known rows before any new row was seen, so we dropped it rather than loosen it.

The FLUX fills of the dev queries come from A100s, and those of dev-2 from RTX A4000s. Dev-2 was scored on an A100, after the script had passed its check on dev on that GPU type.

### Commands

The commands use the project's own names for a few things. "Check-in A" was a review of the training occlusion masks, done before any model was trained, and "check-in C" is the scoring of Part 1. Q34, Q40, Q42, Q43, Q47 and Q48 are the decisions behind the later tests, and Q53 is the one behind the check on several hidden regions. Q44 and Q49 to Q52 are the decisions behind the final check, and Q49 holds the exact definition of each claim.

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

# 7. unseen non-person occlusion masks (Q34): the VOC object bank, masks-only sheets (local), then scoring
python experiments/stage3/shapes_q34.py bank_a
python experiments/stage3/shapes_q34.py sheets
python experiments/stage3/eval_shapes.py

# 8. training-free probes (Q40): one GPU, a few minutes each; each stops unless it reproduces check-in C's ranks,
#    so use the GPU type that made them (an A100 for our numbers).
#    probe_select and probe_blend need the five FLUX fills of dev high (stage 1, run s1-04)
python experiments/stage3/probe_fill.py      # perfect guess at blocks 0 / 4 / 8 / 12; mask-aware pooling, visible-token encoding
python experiments/stage3/probe_select.py    # when does a FLUX fill help: signals, AUROC, pre-set rules
python experiments/stage3/probe_rerank.py    # patch-level re-ranking of the top 100; query expansion
python experiments/stage3/probe_blend.py     # control fills, number of FLUX fills, weight curve (after probe_select)
python experiments/stage3/probe_levels.py    # Q42: the mean-mask + fill sum at low / medium / high (after probe_blend)
python experiments/stage3/probe_stack.py     # Q42: the sum together with patch re-ranking (after probe_rerank and probe_blend)

# 9. cheap inpainters (Q43): fill dev medium and high, then score alone and in the sum.
#    LaMa needs its own environment and checkpoint, see the top of make_cheap_fills.py
python experiments/stage3/make_cheap_fills.py telea      # CPU
python experiments/stage3/make_cheap_fills.py lama       # GPU, run with LaMa's own environment
python experiments/stage3/make_cheap_fills.py finalize   # paste the fills into the occluded photos
python experiments/stage3/probe_inpainters.py            # on an A100, against the saved A100 ranks
#    on any other GPU type: make reference ranks on that type first, then pass them with --ref-dir
python experiments/stage3/eval_phase1.py --runs occl-mixed-s0,occl-mixed-s1,occl-mixed-s2 --out ../probes/a4000_reference/phase1
python experiments/stage3/probe_levels.py --limit 1000 --out a4000_reference/levels
python experiments/stage3/probe_inpainters.py --ref-dir data/stage3/probes/a4000_reference --out inpainters_a4000

# 10. where the match score comes from (Q47), and the layer before the last one (Q48): one GPU each.
#     probe_prehead always needs --ref-dir. On an A100, first link the saved A100 results into one folder.
#     It keeps one re-encoded gallery, and stops if that gallery was made on another GPU type
mkdir -p data/stage3/probes/a100_reference
ln -s ../../phase1_eval/phase1 data/stage3/probes/a100_reference/phase1
ln -s ../levels data/stage3/probes/a100_reference/levels
python experiments/stage3/probe_reliance.py
python experiments/stage3/probe_prehead.py --ref-dir data/stage3/probes/a100_reference
#     on any other GPU type, both need the reference ranks of step 9. --out keeps the A100 results from being
#     overwritten. If the folder data/stage3/probes/prehead holds an A100 gallery, rename it first: probe_prehead
#     then encodes the gallery again
python experiments/stage3/probe_reliance.py --ref-dir data/stage3/probes/a4000_reference --out reliance_a4000
python experiments/stage3/probe_prehead.py --ref-dir data/stage3/probes/a4000_reference
python experiments/stage3/probe_same_pixels.py    # CPU, 1 to 3 minutes: same pixels, different outputs

# 11. fills for the final check (Q44, Q49). `plan` shows what is left, and a stopped run resumes.
#     On two A4000s this command takes about 21 s per FLUX fill. We ran two pairs, each with two lists of units
#     joined by a +, which makes one fill every 9 s. An A100 holds the whole model: leave out FLUX_OFFLOAD
python experiments/stage3/run_flux_fill_dev2.py plan
CUDA_VISIBLE_DEVICES=0,1 FLUX_OFFLOAD=split2 python experiments/stage3/run_flux_fill_dev2.py units 0:high 0:medium 0:low 1:high 2:high 3:high 4:high
python experiments/stage3/run_flux_fill_dev2.py finalize --levels high,medium,low --seeds 0
python experiments/stage3/run_flux_fill_dev2.py finalize --levels high --seeds 1,2,3,4
python experiments/stage3/make_cheap_fills.py lama --split dev2        # run with LaMa's own environment
python experiments/stage3/make_cheap_fills.py finalize --split dev2
#     optional: does FLUX give the same fills on two 16 GB cards? Six dev queries
CUDA_VISIBLE_DEVICES=0,1 python experiments/stage3/check_flux_a4000.py run --mode split2
python experiments/stage3/check_flux_a4000.py compare

# 12. the final check: remake 24 fills, check the inputs, validate on dev, then score dev-2 once
CUDA_VISIBLE_DEVICES=0,1 FLUX_OFFLOAD=split2 python experiments/stage3/spotcheck_dev2_fills.py run
python experiments/stage3/score_dev2.py --split dev2 --check-inputs    # computes no score
python experiments/stage3/score_dev2.py --split dev                    # on an A100
#     on an A4000 instead, with the reference ranks of step 9. --out keeps the A100 ranks from being overwritten.
#     Without A100 ranks, leave out --out: pass_chance_dev2 and second_reading_dev2 read the folder score_dev2/dev
python experiments/stage3/score_dev2.py --split dev --ref-dir data/stage3/probes/a4000_reference --out dev_a4000
python experiments/stage3/pass_chance_dev2.py                          # CPU, seconds: how often each rule would hold; run before the scoring
python experiments/stage3/score_dev2.py --split dev2 --score-dev2-once
python experiments/stage3/score_dev2.py --split dev2 --report          # prints the saved result again, scores nothing
python experiments/stage3/second_reading_dev2.py                       # CPU, seconds: the gains averaged over the seeds, from the saved ranks

# 13. several hidden regions (Q53): occlusion masks on the CPU (a few minutes), then scoring on an A100 (about 2 minutes).
#     The scoring needs the dev ranks that score_dev2.py --split dev saves on an A100 (step 12)
python experiments/stage3/make_several_holes.py --workers 24
python experiments/stage3/eval_several_holes.py
```

## Files

| File | Used for | What it does |
| --- | --- | --- |
| [`shapes.py`](shapes.py) | Part 1 | All the occlusion-mask shapes and their colors, the VOC-A / VOC-B split, and statistics about them |
| [`train.py`](train.py) | Part 1 | Trains one encoder: `--mix` picks the shapes, `--seed` the random seed |
| [`phase1_common.py`](phase1_common.py) | Part 1 | Shared code: held-out queries, painting occlusion masks, loading encoders |
| [`eval_phase1.py`](eval_phase1.py) | Part 1 | Scores all nine runs on the held-out hotels and the dev split |
| [`shapes_q34.py`](shapes_q34.py), [`eval_shapes.py`](eval_shapes.py) | Part 1 | Makes and scores the object outlines and free-form scribbles |
| [`precheck_colour.py`](precheck_colour.py) | Part 1 | The test that picked the color of the hidden region |
| [`precheck_portable.py`](precheck_portable.py) | Set aside | The two attempts to detect portable objects |
| [`checkin_grid.py`](checkin_grid.py) | Part 1 | Draws example occlusion masks on training photos. They contain dataset photos: never commit or share them |
| [`probe_fill.py`](probe_fill.py) | Part 2 | The perfect guess, mask-aware pooling and visible-token encoding |
| [`probe_select.py`](probe_select.py) | Part 2 | Signals and rules for when a fill helps |
| [`probe_blend.py`](probe_blend.py) | Part 2 | Adding fills to the mean-mask query, with the control fills |
| [`probe_levels.py`](probe_levels.py) | Part 2 | The sum at `low`, `medium` and `high` |
| [`probe_rerank.py`](probe_rerank.py) | Part 2 | Patch re-ranking and query expansion |
| [`probe_stack.py`](probe_stack.py) | Part 2 | The sum and re-ranking together |
| [`make_cheap_fills.py`](make_cheap_fills.py) | Part 2, final check | Fills the dev queries with Telea and LaMa, and the dev-2 queries with LaMa |
| [`probe_inpainters.py`](probe_inpainters.py) | Part 2 | Scores the Telea, LaMa and FLUX fills, alone and added to the mean-mask query |
| [`probe_reliance.py`](probe_reliance.py) | Part 2 | Splits match scores into shares per patch, and tests the filled patches with less weight or on their own |
| [`probe_same_pixels.py`](probe_same_pixels.py) | Part 2 | Measures how much the outputs of the visible patches differ between the mean-mask query and the filled query |
| [`probe_prehead.py`](probe_prehead.py) | Side check | Searches with the layer before the last one |
| [`build_dev2_split.py`](build_dev2_split.py) | Final check | Builds the dev-2 split and its queries |
| [`check_flux_a4000.py`](check_flux_a4000.py) | Final check | Tests whether FLUX runs on 16 GB cards, how fast, and whether the fills are the same |
| [`readme_figure_sum.py`](readme_figure_sum.py) | Part 2 | Draws the two figures about the sum, without using any dataset photo |
| [`run_flux_fill_dev2.py`](run_flux_fill_dev2.py) | Final check | Makes the FLUX fills for dev-2; it scores nothing |
| [`spotcheck_dev2_fills.py`](spotcheck_dev2_fills.py) | Final check | Makes 24 of those fills again and compares the files |
| [`score_dev2.py`](score_dev2.py) | Final check | Checks itself on dev, then scores dev-2 once |
| [`pass_chance_dev2.py`](pass_chance_dev2.py) | Final check | Estimates from the dev results how often each claim would pass its rule |
| [`second_reading_dev2.py`](second_reading_dev2.py) | Final check | Reads the saved ranks: the gains averaged over the seeds, and the sum compared with the fill alone |
| [`make_several_holes.py`](make_several_holes.py), [`eval_several_holes.py`](eval_several_holes.py) | Side check | Splits each dev query's hidden area into 1, 2 or 3 regions, and scores the mean-mask queries |
| [`manifests/dev2_ids.csv`](manifests/dev2_ids.csv) | Final check | The dev-2 split as ids, with no paths |

## Full details

These are the remaining details and numbers, kept here because the raw records are not public.

**Training settings.** AdamW, learning rate 1e-5 for the encoder and 1e-4 for its final layer, 500-step warm-up, then a cosine schedule to zero, with gradients clipped at 1.0. 40,000 steps come to about 26 passes over the photos. A run takes about 3.6 hours on an A100 or 9.6 hours on an A4000.

**Occlusion masks as drawn.** Over 10,000 samples, the sources of `occl-mixed` came out at 40% silhouettes, 30% objects and 29% brush strokes. The hidden area was 0.8% / 4.6% / 25% of the photo at the 10th, 50th and 90th percentiles. Brush strokes are at least 3% of the image side wide (median 21 pixels of 224).

**Overfitting.** The training loss keeps falling (the first loss goes from 0.088 at 5,000 steps to 0.069 at 40,000), while the held-out score rises quickly and then stays flat (about 53 R@10 from 5,000 steps on, 54.2 at the end, for `occl-mixed` seed 0). The later steps buy little, but do no harm.

**What counts as hidden in Part 2.** A patch counts as hidden if any of its pixels differs between the mean-mask query and the clean query. At `high` that is 106.6 of 196 patches on average.

**The perfect guess with the hidden patches blocked first.** If the hidden patches are also kept out of attention until the true features are inserted, as the inpainter in Experiment 2 does, the scores after block 4 / 8 / 12 drop to 46.0 / 45.1 / 45.6. On held-out hotels (VOC-B), where the clean query is 1.8 points ahead, the perfect guess gains 1.9 / 1.0 / 0.7.

**Re-ranking settings.** The rows in the table use one setting that was named before the run: the encoder's output space, gallery patches from the frozen encoder, only the visible patches of the mean-mask query, and the global score plus the patch score. The best of the 12 settings tried scores 43.9 at `high`. If the gallery is encoded again with the occlusion-trained encoder, which this project avoids, the best is 44.7.

**The sum over all three levels.** R@10 +0.7 (2 of 3 seeds) and R@1 +0.8 (3 of 3) over the mean-mask query. Against the fill alone, the sum is +0.6 at R@10 (3 of 3) and tied at R@1. The other four FLUX fills, added one at a time at `high`, gain +1.4 to +2.0.

**Cheap inpainter settings.** Telea uses a radius of 5. LaMa is the published `big-lama` model, run once per photo in full precision (fp32). Both work at the image size used for FLUX, and only the hidden region is taken from their output, as with FLUX. At `high`, averaged over the seeds, the Telea sum is 1.9 points below the FLUX sum at R@10 (3 of 3) and the LaMa sum 1.5 (2 of 3). On the frozen encoder the differences are 4.4 [2.7, 6.1] and 2.5 [1.0, 4.0].

**The sum and re-ranking, one on top of the other.** Re-ranking adds +0.8 at `high` (0 of 3) and +1.4 at `medium` (2 of 3) to the sum. The sum adds +0.9 (1 of 3) and +1.0 (2 of 3) to re-ranking.

**The split of the score.** A patch counts as filled if any pixel of the official occlusion mask falls in it. That is 102.6 of 196 patches on average at `high` (52.3%) and 63.3 at `medium` (32.3%). The linear layer also adds a small constant to every score, which belongs to no patch (−0.0004 or closer to zero on average). The shares and this constant add up to the score to within about 0.0001. The weights tested were 0, 0.25, 0.5, 0.75 and 1.

**The three signals from the split.** They are the filled patches' share of the top match's score, that share divided by their share of the area, and the first signal averaged over the top ten. For whether the fill ranks the right hotel higher, they score 0.50, 0.50 and 0.50 on the occlusion-trained encoders at `high`, and 0.55, 0.49 and 0.56 at `medium`, where no seed's interval excludes 0.5. On the frozen encoder at `high` the first scores 0.60 [0.54, 0.66]. The 0.58 for the size of the hidden region comes from the earlier test on an A100, against the average of five fills.

**Where the sum's margin comes from.** We also split the margin between the best photo of the right hotel and the best photo of a wrong one. It is hard to read, because most margins are negative. Where the sum helps at `high`, the filled patches of the fill lose almost nothing to the wrong hotel, while the same patches of the mean-mask query lose a lot. Those queries were picked because the sum helps, so some of this contrast is built in.

**FLUX on 16 GB cards.** The six dev queries are at `high`, with one random seed. The vectors that the frozen encoder gives the A4000 and the A100 fill have an average similarity of 0.9988, against 0.947 for two A100 fills with different seeds. On one card, half of the transformer has to be copied over from the computer's memory during each step, and a fill takes 29.7 seconds. More cards working this way were no faster, because the four share one connection to that memory. With the transformer split across two cards, nothing has to be copied. A pair then makes two fills at a time, one about every 18 seconds, and two pairs together make one about every 9 seconds. Both ways give byte-identical files.
