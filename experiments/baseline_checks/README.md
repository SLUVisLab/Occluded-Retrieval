# Baseline checks: do filled queries really beat the clean query?

Two CPU-only re-examinations of the baselines author's saved results on the 2,000 Hotels-50K test queries. No new encoding and no GPU. Write-up: [`notes/results/clean-reference-check.md`](../../notes/results/clean-reference-check.md). Run log: [`runs/steerable-vit/RUNS.md`](../../runs/steerable-vit/RUNS.md), rows c-01 and c-02.

## Run ids at a glance

`c` means a check on the baselines author's existing results. These are CPU only and train no new model.

| Id | What it asks, in plain words | Script | Answer |
| --- | --- | --- | --- |
| c-01 | At the `low` level, FLUX-filled queries score above the clean photo. Is that real? | `low_occlusion_gap.py` | No: re-saving the file does the same, so it is file compression, not inpainting |
| c-02 | Does any filled query beat the real pixels (`true_paste`), at any level, for any encoder? | `fill_vs_true_paste.py` | No: 1 of 405 comparisons, about what chance gives |

## 1. Question

**What it tests.** In the baselines author's tables, several filled queries score *above* the clean query at the `low` occlusion level on R@100 (OpenCLIP-H, SigLIP2). Is that gap real, and if it is, does it come from the inpainted region? Then, more generally: does any fill beat the real pixels at any level?

**Why it was asked.** The WashU collaborator's idea, as the baselines author's 2026-12-11 update relays it, is that modern inpainters create "high quality regions" that encoders trained on older data may benefit from (the cause given: filled photos look newer). Our stage-1 and stage-2 design depended on whether filling can ever beat the real pixels, and we wanted to know before spending GPU time on that idea. `notes/results/clean-reference-check.md` has the quotes and the context. The baselines author had already found the underlying compression issue and made `true_paste` for it; these checks confirm that it explains the low-occlusion result and extend it to all levels.

## 2. Setup

- **Data:** the baselines author's 2,000 Hotels-50K test queries against a 24,554-photo gallery (3,466 hotels), at `low`, `medium` and `high` occlusion (median hidden area 1.0%, 14.2%, 27.0% of the photo, `notes/results/hotels-50k-baselines.md`). These are saved per-query top-100 rankings; nothing is re-encoded.
- **Encoders (5):** `clip_l14`, `openclip_h14`, `siglip2_so400m`, `dinov3_b16` (no hotel training), `dinov3_b16_h50k` (the baselines author's hotel-trained DINOv3-B).
- **Conditions:** the original clean file; `true_paste` (the real pixels put back into the occluded file); `masked_black`, `masked_gray`, `masked_mean`; and the fills `telea`, `lama`, `mat`, `sdxl_inpaint`, `objectclear`, `flux_fill`.
- **Metric:** rank of the first same-hotel gallery photo within the top 100, reported as R@1, R@10 and R@100 (called `hotel@K` in the baselines author's files). Differences are in percentage points, from a paired bootstrap over the same 2,000 queries, 10,000 resamples, 95% interval (percentile), seed 0.

## 3. How it was isolated

- **Same queries, paired.** Every comparison uses the same 2,000 queries, so the difference is measured per query and the interval is for that difference, not for two separate scores.
- **Two references, to separate the file from the fill.** A Hotels-50K clean file and an occluded file are separate JPEG files. Each save changes the pixels slightly, so "clean file" and "occluded file" differ by the silhouette *and* by compression. `true_paste` takes the occluded file and puts the real pixels back where the occlusion mask was: the same content as the clean file, with the occluded file's compression. If a fill beats the clean file, but `true_paste` (which has no inpainting at all) gains just as much, the gain comes from the file, not the fill (c-01).
- **A fill that cannot make anything look newer.** Telea (classical, no learned model) also gains at `low`, which fits the file explanation (c-01).
- **A strict test of the "high-quality regions" idea.** The baselines author's fills are composited: only pixels inside the occlusion mask change. So the only way a better-looking fill can show up is as a score above `true_paste`, the real pixels in the same file. c-02 compares every condition against `true_paste` at the same level (c-02).
- **Count of comparisons.** c-02 makes 405 paired comparisons (5 encoders × 3 levels × 9 conditions × 3 values of k), so about 10 intervals would lie above zero by chance alone (2.5% of 405) even if every fill equalled `true_paste`. We found 1, so one lone hit says nothing by itself. The comparisons are correlated (the same queries recur), so this is a rough guide only.
- **The code reads the baselines author's rankings read-only**, so the numbers can be rechecked against his files.

## 4. Runs and results

| Run | Script and command | Headline result (source) |
| --- | --- | --- |
| c-01 | `low_occlusion_gap.py`, `python experiments/baseline_checks/low_occlusion_gap.py` | At `low`, R@100, in points above the original clean file (`data/checks/low_occlusion_gap.csv`): OpenCLIP-H: FLUX +2.15 [+1.0, +3.3], Telea +1.75 [+0.6, +2.9], `true_paste` +2.25 [+1.1, +3.4]. SigLIP2: FLUX +2.65 [+1.55, +3.75], Telea +1.6 [+0.4, +2.8], `true_paste` +2.65 [+1.6, +3.7]. Hotel-trained DINOv3-B: FLUX +0.3 [−0.4, +1.0], Telea +0.1 [−0.65, +0.85], `true_paste` +0.05 [−0.6, +0.7] |
| c-02 | `fill_vs_true_paste.py`, `python experiments/baseline_checks/fill_vs_true_paste.py` | 405 comparisons against `true_paste` at the same level (`data/checks/fill_vs_true_paste.csv`): 1 has an interval above zero (Telea, plain DINOv3-B, `low`, R@1, +0.25 [+0.05, +0.5]). At `medium` and `high`, R@10, the best fill for every encoder is FLUX and is 0.6 to 2.8 points below `true_paste`. At `low`, R@100, FLUX against `true_paste`: OpenCLIP-H 35.7 vs 35.8 (−0.1 [−0.5, +0.3]), SigLIP2 33.2 vs 33.2 (0.0 [−0.4, +0.4]) |

CPU time: seconds to a minute or two (the scripts only read ranking files and bootstrap).

The notes and `RUNS.md` quote the same numbers rounded to one decimal (for example +2.1 and +2.6 for FLUX in c-01, +0.2 for the one c-02 hit); the CSV files carry two decimals and are the source here. The notes round the half-points down (2.15 → 2.1, 2.25 → 2.2, 2.65 → 2.6); nothing below depends on the difference.

At `high`, R@10, FLUX against `true_paste` (c-02, `data/checks/fill_vs_true_paste.csv`): CLIP-L −2.15 [−3.1, −1.2], OpenCLIP-H −2.75 [−3.85, −1.65], SigLIP2 −2.8 [−3.9, −1.7], plain DINOv3-B −1.0 [−1.65, −0.35], hotel-trained DINOv3-B −2.55 [−3.7, −1.4]. At `medium`, R@10, the FLUX gaps are −0.6 to −1.3.

## 5. What the evidence shows, and what it doesn't

**Shows**
- **The "fill beats clean at `low`" gap is real for two encoders but comes from the file, not the fill** (c-01). For OpenCLIP-H and SigLIP2, `true_paste`, with no inpainting, gains as much as FLUX (+2.25 vs +2.15; +2.65 vs +2.65), and FLUX against `true_paste` is a tie (c-02). Telea gains too.
- **Compare against `true_paste`, not the original clean files.** The original files bias comparisons by up to about 2.6 points in the direction that flatters inpainting (c-01). Stage 1 and 2 use `true_paste` as the clean query. `baselines.md` (2026-12-17) uses the original clean files and is the only posted table with a `low` level.
- **No composited fill beats the real pixels, at any level or encoder** (c-02: 1 of 405 above `true_paste`, within what chance alone would give, and +0.25 R@1 is tiny). At `medium` and `high` every fill is below.
- **So the idea as the baselines author relayed it** (high-quality filled regions help encoders trained on older data) **is not supported by these results.**

**Does not show**
- **Why the occluded files' compression retrieves better is not known.** It could be closer to how the gallery photos were compressed, or a size difference. Not checked.
- **Whole-photo regeneration is untested.** These fills are composited, so a "newer look" of the whole photo cannot show up. Regenerating the whole photo with FLUX without compositing would need a separate run. This is not what the relayed idea says, and it is lower priority.
- **The WashU collaborator's own meaning is not confirmed.** The idea comes via the baselines author's update; jmacd867 asked the WashU collaborator on 2026-12-18 and the reply is pending.
- The checks use the baselines author's saved rankings and fills as they are. They test his pipeline's output, not every possible way of using an inpainter.
- A non-significant interval (for example FLUX against `true_paste` at `low`) means no difference was detected on 2,000 queries, not that the difference is zero; the intervals are about ±0.4 to ±1.1 points.

## 6. Reproduce

**Environment:** the uv venv from [`experiments/steervit_stage0/README.md`](../steervit_stage0/README.md), plus `numpy` (both scripts use only the standard library and numpy). No GPU.

**`data/paths.env` variable:** `INPAINT_RETRIEVAL_DIR`, the baselines author's inpaint-retrieval project. The scripts read `manifests/queries_2k.csv`, `manifests/gallery.csv` and `results/knn/*.csv` from it (read-only). The variable can also be set in the environment (`experiments/local_paths.py`).

```bash
python experiments/baseline_checks/low_occlusion_gap.py     # writes data/checks/low_occlusion_gap.csv (450 rows) and prints the low-occlusion table; seconds
python experiments/baseline_checks/fill_vs_true_paste.py    # writes data/checks/fill_vs_true_paste.csv (405 rows) and prints conditions above true_paste; seconds
```

Expected: `2000 queries, 10000 paired bootstrap resamples` from the first script; the second prints the one Telea / plain DINOv3-B / `low` / R@1 row as the only interval above zero. Both ran on 2026-12-18 on CPU (RUNS.md).

## 7. Files

| Script | What it does |
| --- | --- |
| `low_occlusion_gap.py` | Re-scores the baselines author's per-query rankings and puts paired bootstrap intervals on (condition − original clean file) for every encoder, condition, level and k. Also holds the loaders reused by the second script. |
| `fill_vs_true_paste.py` | Same bootstrap with `true_paste` at the same level as the reference, for every other condition. |
