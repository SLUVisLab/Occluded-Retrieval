# Baseline checks: can a filled query beat the real photo?

_Two short checks on the baseline experiment's saved results, run between Experiment 0 and Experiment 1. Finished on December 18, 2026. They use no GPU and train nothing._

## Premise

This project searches for a hotel using a photo of one of its rooms, when part of that photo is hidden. The photos come from Hotels-50K, a public dataset of hotel-room photos. A lab member, called *the baselines author* in this repo, ran the first experiment, which we call the baseline experiment. They took photos with a part hidden, repainted the hidden part with several inpainters, and searched with the result ([tables](../../notes/results/hotels-50k-baselines.md)). When only a sliver of the photo was hidden, some repainted photos scored higher than the original, untouched photo. That is surprising: an inpainter can only guess what was there, while the original photo shows it.

One explanation was that modern inpainters create high-quality regions that help encoders trained on older data. This idea came from a collaborator at WashU, as relayed by the baselines author. If it were true, repainting could beat even the real pixels, and the later experiments would have to be designed around that. These checks ask two questions before any GPU time is spent on it:

1. Is the gain real, and does it come from the repainted region?
2. Does any inpainter beat the real pixels, at any size of hidden region, for any encoder?

The gain is real for two encoders, but it comes from how the files were saved, not from the repainted region. And no inpainter reliably beats the real pixels. This decides which photo counts as the "clean" reference in later experiments.

## What is in a Hotels-50K test photo?

Each test photo comes as several separate JPEG files: the original, unoccluded photo, and three occluded versions in which a person-shaped silhouette has been pasted on in black. The versions are called `low`, `medium` and `high`, and hide a median of 1.0%, 14.2% and 27.0% of the photo.

Every time a photo is saved as a JPEG, its pixels change a little. The occluded versions were saved again after the silhouette was pasted on, so a clean file and an occluded file differ in **two** ways: the silhouette, and the compression. Comparing a repainted photo with the clean file therefore mixes up two effects.

The baselines author found this problem and made a fairer reference, called `true_paste`. It takes the occluded file and puts the real pixels back where the silhouette was. The result shows the same room as the clean file, but with the occluded file's compression.

```mermaid
flowchart LR
    C["Clean file"] -->|"paste silhouette,<br/>save again"| O["Occluded file"]
    O -->|"inpainter guesses<br/>the hidden pixels"| F["Filled query"]
    O -->|"real pixels<br/>put back"| T["true_paste"]
    F -.->|"fair comparison:<br/>same file, only the<br/>hidden region differs"| T
    F -.->|"unfair comparison:<br/>the compression<br/>differs too"| C
```

This gives a clean test. If a filled query beats the clean file, but `true_paste`, which involves no inpainting at all, gains just as much, then the gain comes from the file and not from the fill.

## Setup

### Queries and gallery

Both checks reuse the baseline experiment's saved rankings, so nothing is encoded again. Its 2,000 test queries are each searched against a **gallery** of 24,554 photos from 3,466 hotels, whose hotels are known.

### Conditions

Each query was searched in several versions, called conditions:

- **Real pixels:** the original clean file, and `true_paste`.
- **Hidden region left flat:** black, gray, or the photo's mean color.
- **Hidden region repainted:** Telea (a classical method with no learned model), LaMa, MAT, SDXL, ObjectClear and FLUX.1 Fill.

The inpainters' output is composited, meaning that only pixels inside the occlusion mask change. If better-looking filled regions really helped, the only way for that to show would be a score above `true_paste`.

### Encoders

Five encoders turn the photos into vectors for the search: CLIP-L, OpenCLIP-H, SigLIP2, plain DINOv3-B, and the baselines author's DINOv3-B fine-tuned on hotel photos.

### Scoring

The score is recall at K (R@K): the share of queries for which a photo from the right hotel appears in the top K results, for K = 1, 10 and 100. Every difference is measured on the same 2,000 queries and comes with a 95% confidence interval from a paired bootstrap, which re-draws the queries 10,000 times to see how much the difference moves by chance. An interval that excludes zero is unlikely to be chance.

## Results

### Check 1: the gain comes from the file, not the fill

OpenCLIP-H and SigLIP2 are the encoders whose filled queries had significantly beaten the clean file at `low`. The gain appears only at R@100. The table shows it for these two and for the hotel-trained encoder, in points above the original clean file:

| Encoder | FLUX | Telea | `true_paste` (no inpainting) |
| --- | --- | --- | --- |
| OpenCLIP-H | +2.15 [+1.0, +3.3] | +1.75 [+0.6, +2.9] | +2.25 [+1.1, +3.4] |
| SigLIP2 | +2.65 [+1.55, +3.75] | +1.6 [+0.4, +2.8] | +2.65 [+1.6, +3.7] |
| DINOv3-B, hotel-trained | +0.3 [−0.4, +1.0] | +0.1 [−0.65, +0.85] | +0.05 [−0.6, +0.7] |

For OpenCLIP-H and SigLIP2 the gain is real, but `true_paste` gains just as much as FLUX with no inpainting at all. Telea gains too, and a classical method cannot make anything look newer. Against `true_paste` directly, FLUX is a tie: 35.7 against 35.8 for OpenCLIP-H, and 33.2 against 33.2 for SigLIP2.

### Check 2: no fill beats the real pixels

The second check compares every condition with `true_paste` at the same level. That makes 405 comparisons (5 encoders × 3 levels × 9 conditions × 3 values of K). Even if every fill were exactly as good as the real pixels, roughly 10 of them would come out significantly ahead by chance. This is only a rough guide, because the same queries recur in many comparisons. Only 1 does: Telea on plain DINOv3-B at `low`, by +0.25 points at R@1.

The larger the hidden region, the further the fills fall behind. At R@10, FLUX is the best fill at `medium` and `high` for every encoder, and this is how it compares with the real pixels (points relative to `true_paste`):

| Encoder | `low` | `medium` | `high` |
| --- | --- | --- | --- |
| CLIP-L | −0.3 [−0.8, +0.15] | −1.0 [−1.85, −0.15] | −2.15 [−3.1, −1.2] |
| OpenCLIP-H | −0.35 [−0.75, +0.05] | −0.6 [−1.5, +0.3] | −2.75 [−3.85, −1.65] |
| SigLIP2 | −0.2 [−0.6, +0.2] | −1.3 [−2.15, −0.4] | −2.8 [−3.9, −1.7] |
| DINOv3-B, plain | +0.1 [−0.1, +0.3] | −0.75 [−1.3, −0.25] | −1.0 [−1.65, −0.35] |
| DINOv3-B, hotel-trained | −0.2 [−0.75, +0.35] | −0.9 [−1.85, +0.05] | −2.55 [−3.7, −1.4] |

### What this changes

**Every later comparison on the dataset's occluded files uses `true_paste` as its clean query, never the original clean file.** At R@100 the original files understate the real pixels by up to 2.65 points, which flatters inpainting. At R@1 the bias can go the other way (OpenCLIP-H at `low`: −0.85 [−1.65, −0.1]). The real pixels also remain a sensible ceiling, since no fill we tested reliably beats them. The idea that high-quality filled regions help encoders trained on older data is not supported by these results.

## What the results do not show

- **Why the occluded files retrieve better is unknown.** Their compression may be closer to that of the gallery photos, or their size may differ. This was not checked.
- **Regenerating the whole photo is untested.** Only the hidden region was repainted here, so a "newer look" across the whole photo could not show up.
- **The idea may have been meant differently.** It reached us through the baselines author's update, and the collaborator has not yet confirmed that reading.
- **A tie is not proof of equality.** At `low`, "no difference" means that none was detected on 2,000 queries.

## Reproducing the checks

### Run index

`c` means a check on existing results. The full log is in [`RUNS.md`](../../runs/steerable-vit/RUNS.md), and a longer write-up is in [`notes/results/clean-reference-check.md`](../../notes/results/clean-reference-check.md). That note rounds to one decimal; the CSV files the scripts write are the source for the numbers here.

| Run | Check | Script |
| --- | --- | --- |
| c-01 | 1: every condition against the original clean file | `low_occlusion_gap.py` |
| c-02 | 2: every condition against `true_paste` | `fill_vs_true_paste.py` |

### Environment and data

Use the environment from [Experiment 0](../steervit_stage0/README.md#environment). The scripts need only `numpy` and no GPU.

Set `INPAINT_RETRIEVAL_DIR`, the baselines author's project folder, in `data/paths.env` or in the environment. The scripts read `manifests/queries_2k.csv`, `manifests/gallery.csv` and `results/knn/*.csv` from it and never write to it.

### Commands

```bash
python experiments/baseline_checks/low_occlusion_gap.py     # writes data/checks/low_occlusion_gap.csv (450 rows) and prints the low-occlusion table; seconds
python experiments/baseline_checks/fill_vs_true_paste.py    # writes data/checks/fill_vs_true_paste.csv (405 rows) and prints conditions above true_paste; seconds
```

The first script should print `2000 queries, 10000 paired bootstrap resamples`. The second should print the single Telea row described above as the only interval above zero.

## Files

| Script | What it does |
| --- | --- |
| `low_occlusion_gap.py` | Check 1. Re-scores the saved rankings against the original clean file, for every encoder, condition, level and K. Also holds the loading code that the second script reuses. |
| `fill_vs_true_paste.py` | Check 2. The same comparison with `true_paste` as the reference. |
