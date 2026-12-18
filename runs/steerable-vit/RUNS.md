# Runs: steering study

One row per run, written before the run (idea, expectation, what would count against it) and completed after. Never delete a row. Numbers only; images and embeddings live under `data/` (gitignored; `/data/projects/occluded-retrieval/` on abby-lambda).

## Stage 0 (public data)

| id | date | run by | what | expected | against the idea | result | GPU time | commit | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s0-01 | 2026-12-18 | hand (Claude) | Smoke test: load `steervit_dinov2_base.pth` on a 2080 Ti, check keys, fp16/fp32 speed | Loads with no missing adapter keys; fits in 11 GB | Missing adapter keys, OOM, or no sm_75 support | Plain DINOv2 ViT-B/14 (no registers) @336; 0 missing adapter keys; fp16 cosine 0.99999 vs fp32; 235 img/s prompted (b64, fp16), ~5 GB; 1.7 min per prompt for a 24,554 gallery | < 0.1 h | see git log | unused `textPE.weight` in checkpoint is an untrained init; ignored by released code |
| s0-02 | 2026-12-18 | hand (Claude) | Reproduce SteerViT Fig. 6: 363 VOC2012-val mosaics, final-block [CLS] attention PR-AUC | Within a few points of DINOv2 14.3 / SteerViT 50.2 | SteerViT not clearly above DINOv2, or both far from the paper | DINOv2 15.6 to 20.4, SteerViT 49.0 to 57.5 across 8 protocol variants; gap 33 to 37 (paper 35.9). Closest: no sink removal, half rule, trapezoid: 15.6 / 49.0 | < 0.1 h | see git log | Reproduced. See `notes/results/steervit-stage0.md` |
| s0-03 | 2026-12-18 | hand (Claude) | Repeat s0-01 on gpu3 (A100 80GB, uv env, data under `data/`) | Same keys and gates as s0-01; faster | Any key, gate or fp16 difference from s0-01 | Identical keys and gates; 0 missing adapter keys; fp16 cosine 0.99999; 656 img/s prompted (b64, fp16), ~5 GB; 0.6 min per prompt for a 24,554 gallery | < 0.1 h | see git log | Expired HF token on gpu3 caused a 401 on a public repo; renewed |
| s0-04 | 2026-12-18 | hand (Claude) | Repeat s0-02 (Fig. 6) on gpu3, to view heatmaps there | Same 16 numbers as s0-02 | Any difference from s0-02 | Identical in all 16 variants; closest variant 15.6 / 49.0 | < 0.1 h | see git log | PNGs in `data/stage0/fig6/examples/` |
| s0-05 | 2026-12-18 | hand (Claude) | Visible-token encoding on plain DINOv2: 363 VOC mosaics, one tile hidden; vs black, white, mean fills | Exact when nothing is dropped; dropping keeps [CLS] and visible patches closer to clean than filling | Inexact forward pass, or dropping clearly worse than filling | Exact (max diff 0.0). [CLS] cosine to clean 0.835 dropped vs 0.832 to 0.838 filled; visible-patch cosine 0.956 vs 0.959 to 0.961; R@1 [CLS] 94.8 vs 94.8 to 95.6; pooled visible patches 100 for all | < 0.1 h | see git log | No advantage on DINOv2 at 25% hidden; proxy too easy for pooling. See `notes/results/steervit-stage0.md` step 4 |

## Checks on existing results (CPU)

| id | date | run by | what | result | notes |
| --- | --- | --- | --- | --- | --- |
| c-01 | 2026-12-18 | hand (Claude) | Paired bootstrap of every condition against the original clean files, from Gihwan's per-query results | At `low`, R@100: FLUX +2.1 / +2.6 over clean (OpenCLIP-H / SigLIP2), but `true_paste` (no fill) +2.2 / +2.6 | File compression, not inpainting. Gihwan found the issue first. See `notes/results/clean-reference-check.md` |
