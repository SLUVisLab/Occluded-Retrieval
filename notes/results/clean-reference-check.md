# Does filling beat the clean query at low occlusion?

_Checked 2026-12-18 by Jimmy with Claude, on CPU, from Gihwan's saved per-query results. Code: [`experiments/finn_baseline_checks/low_occlusion_gap.py`](../../experiments/finn_baseline_checks/low_occlusion_gap.py). Full table (all encoders, levels and k): `data/checks/low_occlusion_gap.csv`._

**Credit:** Gihwan found the underlying issue first. His `headroom.md` already replaces the Hotels-50K clean files with `true_paste` as the fair clean reference. This check only shows that the same issue explains the low-occlusion result below.

## The question

In [`hotels-50k-baselines.md`](hotels-50k-baselines.md), several filled queries score *above* the clean query at `low` occlusion (median 1% of the photo hidden) on R@100, for OpenCLIP-H and SigLIP2. Eric suggested in Slack (2026-12-18) that modern inpainters may help because they make photos look newer. We wanted to know whether the gap was real before spending GPU time on that idea.

## What Hotels-50K's files are

Each test photo comes as separate JPEG files: the clean photo, and for each occlusion level, the photo with a black person silhouette pasted on and **saved again**. Every JPEG save changes the pixels a little, so the clean file and an occluded file differ in two ways: the silhouette, and the compression.

`true_paste` (Gihwan) takes the occluded file and puts the real pixels back where the silhouette was. It shows the same content as the clean photo, with the occluded file's compression.

## Result

Paired bootstrap over the same 2,000 queries (10,000 resamples), `low` occlusion, R@100, in points above the original clean file. `*` = 95% interval excludes zero.

| Encoder | FLUX | Telea | `true_paste` |
| --- | --- | --- | --- |
| OpenCLIP-H | +2.1* | +1.8* | +2.2* |
| SigLIP2 | +2.6* | +1.6* | +2.6* |
| DINOv3-B, hotel-trained | +0.3 | +0.1 | +0.1 |

- The gain is real for two encoders, but `true_paste`, which has **no inpainting at all**, gains just as much. So the gain comes from the file, not from the fill.
- FLUX against `true_paste`: 35.7 vs 35.8 (OpenCLIP-H), 33.2 vs 33.2 (SigLIP2). No sign that FLUX makes photos look newer.
- Telea, which cannot make anything look newer, also gains. That fits the file explanation too.
- Why the occluded files' compression retrieves better is not known: it could be closer to how gallery photos were compressed, or a size difference. Not checked.

## What it means

- **Compare against `true_paste`, never the original clean files.** The original files bias comparisons by up to about 2.6 points, in the direction that flatters inpainting. Stage 1 uses `true_paste` as its clean query.
- `baselines.md`, which Eric saw, still uses the original clean files; `headroom.md` does not.
- Eric's "looks newer" hypothesis is not supported at `low` occlusion. It is untested at `medium` and `high`, where the fill covers far more of the photo.
