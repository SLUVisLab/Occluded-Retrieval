# Does filling beat the clean query at low occlusion?

_Checked 2026-12-18 by jmacd867 with Claude, on CPU, from the baselines author's saved per-query results. Code: [`experiments/baseline_checks/low_occlusion_gap.py`](../../experiments/baseline_checks/low_occlusion_gap.py). Full table (all encoders, levels and k): `data/checks/low_occlusion_gap.csv`._

**Credit:** The baselines author found the underlying issue first. His `headroom.md` already replaces the Hotels-50K clean files with `true_paste` as the fair clean reference. This check only shows that the same issue explains the low-occlusion result below.

## The question

In [`hotels-50k-baselines.md`](hotels-50k-baselines.md), several filled queries score *above* the clean query at `low` occlusion (median 1% of the photo hidden) on R@100, for OpenCLIP-H and SigLIP2. The WashU collaborator suggested in Slack (2026-12-18) that modern inpainters may help because they make photos look newer. We wanted to know whether the gap was real before spending GPU time on that idea.

## What Hotels-50K's files are

Each test photo comes as separate JPEG files: the clean photo, and for each occlusion level, the photo with a black person silhouette pasted on and **saved again**. Every JPEG save changes the pixels a little, so the clean file and an occluded file differ in two ways: the silhouette, and the compression.

`true_paste` (the baselines author) takes the occluded file and puts the real pixels back where the silhouette was. It shows the same content as the clean photo, with the occluded file's compression.

## Result

Paired bootstrap over the same 2,000 queries (10,000 resamples), `low` occlusion, R@100, in points above the original clean file. `*` = 95% interval excludes zero.

| Encoder | FLUX | Telea | `true_paste` |
| --- | --- | --- | --- |
| OpenCLIP-H | +2.1* | +1.8* | +2.2* |
| SigLIP2 | +2.6* | +1.6* | +2.6* |
| DINOv3-B, hotel-trained | +0.3 | +0.1 | +0.1 |

- The gain is real for two encoders, but `true_paste`, which has **no inpainting at all**, gains just as much. So the gain comes from the file, not from the fill.
- FLUX against `true_paste`: 35.7 vs 35.8 (OpenCLIP-H), 33.2 vs 33.2 (SigLIP2). The filled region adds nothing beyond what the real pixels give.
- Telea, which cannot make anything look newer, also gains. That fits the file explanation too.
- Why the occluded files' compression retrieves better is not known: it could be closer to how gallery photos were compressed, or a size difference. Not checked.

## What it means

- **Compare against `true_paste`, never the original clean files.** The original files bias comparisons by up to about 2.6 points, in the direction that flatters inpainting. Stage 1 uses `true_paste` as its clean query.
- Which files use which reference: `baselines.md` (2026-12-11, the file the WashU collaborator saw) uses the original clean files. `headroom.md` and `OVERVIEW.md` (2026-12-16) use `true_paste` for Hotels-50K, though `OVERVIEW.md`'s text still calls its `clean` column "the original photo". Only `baselines.md` has a `low` level, so it is the only posted table where a fill beats clean.
- **What the WashU collaborator meant.** The baselines author's daily update of 2026-12-11 (`#updates`) relays it: retrieval with the latest diffusion fills "surpass[es] the clean baseline in some cases", and "The WashU collaborator assumes this is because the inpainting models create high quality regions that baseline retrieval models, which are trained from older data, may benefit from." So the idea is about the **filled regions**, compared against the original clean files in `baselines.md`. Not yet confirmed with the WashU collaborator directly (jmacd867 asked him on 2026-12-18).

## Follow-up: every fill against `true_paste`, all levels

Code: [`experiments/baseline_checks/fill_vs_true_paste.py`](../../experiments/baseline_checks/fill_vs_true_paste.py). Every condition against `true_paste` at the same level, 5 encoders, R@1/10/100: 405 paired bootstraps.

- One comparison lies above `true_paste` (Telea, plain DINOv3-B, `low`, R@1, +0.2), about what chance alone gives across 405 tests.
- At `medium` and `high`, the best fill (always FLUX) is 0.6 to 2.8 points **below** `true_paste` at R@10.
- So within composited fills, no filled region beats the real pixels at any level.
- **For the WashU collaborator's idea as the baselines author relayed it** (high-quality filled regions help encoders trained on older data): not supported. The filled regions never beat the real pixels, and the "surpasses clean" cases are the compression effect above.
- **Still open, lower priority:** whether regenerating the *whole* photo changes retrieval. That is not what the relayed idea says, and it would need FLUX run without compositing.
