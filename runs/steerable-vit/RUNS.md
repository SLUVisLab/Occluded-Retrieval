# Runs: steering study

One row per run, written before the run (idea, expectation, what would count against it) and completed after. Never delete a row. Numbers only; images and embeddings live under `data/` (gitignored; `/data/projects/occluded-retrieval/` on abby-lambda).

## Stage 0 (public data)

| id | date | run by | what | expected | against the idea | result | GPU time | commit | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s0-01 | 2026-12-18 | hand (Claude) | Smoke test: load `steervit_dinov2_base.pth` on a 2080 Ti, check keys, fp16/fp32 speed | Loads with no missing adapter keys; fits in 11 GB | Missing adapter keys, OOM, or no sm_75 support | Plain DINOv2 ViT-B/14 (no registers) @336; 0 missing adapter keys; fp16 cosine 0.99999 vs fp32; 235 img/s prompted (b64, fp16), ~5 GB; 1.7 min per prompt for a 24,554 gallery | < 0.1 h | see git log | unused `textPE.weight` in checkpoint is an untrained init; ignored by released code |
| s0-02 | 2026-12-18 | hand (Claude) | Reproduce SteerViT Fig. 6: 363 VOC2012-val mosaics, final-block [CLS] attention PR-AUC | Within a few points of DINOv2 14.3 / SteerViT 50.2 | SteerViT not clearly above DINOv2, or both far from the paper | DINOv2 15.6 to 20.4, SteerViT 49.0 to 57.5 across 8 protocol variants; gap 33 to 37 (paper 35.9). Closest: no sink removal, half rule, trapezoid: 15.6 / 49.0 | < 0.1 h | see git log | Reproduced. See `notes/results/steervit-stage0.md` |
| s0-03 | 2026-12-18 | hand (Claude) | Repeat s0-01 on gpu3 (A100 80GB, uv env, data under `data/`) | Same keys and gates as s0-01; faster | Any key, gate or fp16 difference from s0-01 | Identical keys and gates; 0 missing adapter keys; fp16 cosine 0.99999; 656 img/s prompted (b64, fp16), ~5 GB; 0.6 min per prompt for a 24,554 gallery | < 0.1 h | see git log | Expired HF token on gpu3 caused a 401 on a public repo; renewed |
