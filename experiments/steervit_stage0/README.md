# Stage 0: do the SteerViT tools work, on public data

Stage 0 checks the tool that stage 1 uses (SteerViT) against the paper's published numbers, on the paper's own public dataset (PASCAL VOC), before any Hotels-50K photo is involved. Write-up with all tables: [`notes/results/steervit-stage0.md`](../../notes/results/steervit-stage0.md). Run log: [`runs/steerable-vit/RUNS.md`](../../runs/steerable-vit/RUNS.md), rows s0-01 to s0-05.

## Run ids at a glance

Each run has an id: `s0` means stage 0, then the run number. A check repeated on a second machine gets a new number.

| Id | What it asks, in plain words | Script | Answer |
| --- | --- | --- | --- |
| s0-01 | Does the released SteerViT checkpoint load with every add-on weight, and how fast is it? (RTX 2080 Ti) | `smoke_test.py` | Yes: 0 missing add-on weights |
| s0-02 | Does our attention measurement match the paper's? Reproduce SteerViT Fig. 6: VOC photos tiled 2 × 2, prompt a class name, check that attention lands on that object | `mosaic_fig6.py` | Yes: 15.6 / 49.0 vs the paper's 14.3 / 50.2 |
| s0-03 | s0-01 again, on gpu3 (A100) | `smoke_test.py` | Same, about 3× faster |
| s0-04 | s0-02 again, on gpu3 | `mosaic_fig6.py` | Same numbers |
| s0-05 | Does visible-token encoding (hidden patches removed before the encoder) work, and does it beat filling the hole? | `visible_tokens.py` | Works exactly; no better than filling |

## 1. Question

**The tool.** SteerViT is a published image encoder: a DINOv2 ViT-B/14 with small cross-attention add-ons ("adapters") that let a text prompt steer which image patches the image's summary vector attends to. We use the authors' released checkpoint (`steervit_dinov2_base.pth`, research-only licence). Stage 1 uses it to ask whether steering away from a hidden region helps retrieval.

**What stage 0 checks.** Three things, each a way stage 1 could silently go wrong:

1. **The checkpoint loads correctly and is fast enough.** No adapter weight is silently missing (a missing adapter would make "SteerViT" plain DINOv2 without any error), and a gallery of 24,554 photos can be re-encoded per prompt at a reasonable cost (runs s0-01, s0-03).
2. **Our attention measurement matches the paper's.** We reproduce SteerViT's Fig. 6: PR-AUC of the final-block [CLS] attention against the prompted object's patches on 363 PASCAL VOC mosaics. The paper reports 14.3 for DINOv2 and 50.2 for SteerViT; we got 15.6 and 49.0 (runs s0-02, s0-04). If our measurement disagreed with the paper's, a stage-1 statement such as "the prompt moved attention off the occluded region" could not be trusted.
3. **Visible-token encoding runs exactly, and how it compares with filling.** Visible-token encoding removes the hidden patches before the encoder runs. It is one of the occlusion-mask methods in stage 1, so we check that it is implemented correctly and that it behaves sensibly next to filling the hidden region (run s0-05).

**Why public data.** The paper's numbers were measured on VOC mosaics, so VOC is the only place where a mismatch with the paper can be detected. Doing it before Hotels-50K also means a tool bug cannot be mistaken for a retrieval result.

## 2. Setup

- **Data:** PASCAL VOC 2012 (public). Fig. 6: the 1,449 segmentation-val images, shuffled (seed 0) and grouped in fours into **363 mosaics** (2 × 2). Visible-token check: the same 363 mosaics with one tile (25% of the picture) hidden. No Hotels-50K data, no gallery of hotel photos.
- **Encoders:** SteerViT's released DINOv2-base adapter on `vit_base_patch14_dinov2.lvd142m` (plain DINOv2 ViT-B/14, no register tokens, 336 × 336 input, 24 × 24 patch grid), and the same backbone with no text (plain DINOv2). Text encoder: frozen RoBERTa-Large, as released.
- **Metrics (not the stage-1/2 retrieval metric):**
  - Fig. 6: PR-AUC of final-block [CLS]-to-patch attention against the prompted class's patches, per (mosaic, class), averaged. Intervals are per-mosaic 95% bootstrap.
  - Visible-token check: cosine of the [CLS] vector and of the visible patches' features to the clean mosaic's, and R@1 (a mosaic query, with one tile hidden, against a gallery of the 363 mosaics with their four photos moved to new positions, so a match needs content, not identical pixels). This R@1 is a small proxy, not the hotel metric.
- Stage 1 and 2 report R@1/R@10/R@100 (rank of the first same-hotel gallery photo within the top 100) with a paired bootstrap of 10,000 resamples at 95%. Stage 0 does not, because it has no hotels.

### What the checks look like

These examples were made with the same stage-0 code (`readme_figures.py`) on four CC BY 2.0 photos from COCO. They are **not** the PASCAL VOC photos that were scored: VOC records no photographer or licence, so its photos can't be republished. Photo credits are in [`docs/figures/stage0/CREDITS.md`](../../docs/figures/stage0/CREDITS.md). Each figure is a single mosaic, so it illustrates the method and is not a result.

**Check 2, attention.** Four photos are tiled 2 × 2. Each column prompts one class. The green outline shows where that class is, and the heatmap shows where the final-block [CLS] attention goes. Plain DINOv2 (middle row) spreads its attention; SteerViT prompted with the class name (bottom row) moves it onto the object.

![Attention of plain DINOv2 and SteerViT on a 2 x 2 mosaic of a dog, a cat, a bird and a train](../../docs/figures/stage0/fig6_example.png)

**Check 3, a hidden tile.** One tile is hidden: filled black, white or the mean colour, or removed before the encoder (visible-token encoding). Each panel gives how close the resulting [CLS] vector stays to the clean mosaic's.

![The same mosaic with the cat tile hidden four ways, with each version's cosine to the clean mosaic](../../docs/figures/stage0/hidden_tile_example.png)

## 3. How it was isolated

- **Same pipeline, two encoders.** DINOv2 and SteerViT go through identical mosaic construction, attention extraction and scoring, so the gap between them (33 to 37 points across variants, paper 35.9) is the adapters' effect.
- **Protocol choices the paper leaves open are reported as variants, not picked.** The paper does not state the VOC split, tile padding, prompt template, head pooling, sink removal, patch rule or PR-AUC formula. `mosaic_fig6.py` fixes one choice for each and reports 8 variants per model (sink removal on/off × patch rule "half"/"any" × PR-AUC as average precision or trapezoid). The headline row is the variant closest to the paper, and the other variants are shown next to it so the spread is visible.
- **Missing-key check.** `smoke_test.py` compares the checkpoint's keys with the model's: 42 adapter keys, 0 missing adapter keys, and one unused key (`textPE.weight`, which looks like an untrained initialisation and is never used by the released code).
- **fp16 against fp32** on the same inputs (cosine at least 0.99999), so the fp16 speed used in stage 1 does not change the vectors.
- **Repeated on a second machine.** Runs s0-01 and s0-02 (one RTX 2080 Ti) were repeated as s0-03 and s0-04 (one A100 80GB, the stage-1 machine). Keys and gates are identical and all 16 Fig. 6 numbers are identical.
- **Exactness test for visible-token encoding.** Dropping no tokens must reproduce the normal forward pass: maximum absolute difference 0.0.
- **Fill colours as controls.** Black, white (as the TraffickCam app shows hidden regions) and mean-colour fills are compared with dropping, so a result cannot depend on one arbitrary fill.

## 4. Runs and results

All commands run from `experiments/steervit_stage0/`. Numbers: [`RUNS.md`](../../runs/steerable-vit/RUNS.md) (s0-01 to s0-05), [`notes/results/steervit-stage0.md`](../../notes/results/steervit-stage0.md), and the raw files `data/stage0/smoke_test.json`, `data/stage0/fig6/summary.json`, `data/stage0/visible_tokens/summary.json`.

| Run | Script and command | Headline result | GPU time |
| --- | --- | --- | --- |
| s0-01 | `smoke_test.py` (RTX 2080 Ti, a lab machine) | 0 missing adapter keys; fp16 cosine 0.99999 vs fp32; 235 img/s with a prompt (batch 64, fp16), about 5 GB; 1.7 min per prompt for 24,554 photos | < 0.1 h |
| s0-02 | `mosaic_fig6.py` (RTX 2080 Ti) | Closest variant (no sink removal, half rule, trapezoid): DINOv2 15.6, SteerViT 49.0 (paper 14.3 / 50.2). Across 8 variants: DINOv2 15.6 to 20.4, SteerViT 49.0 to 57.5, gap 33 to 37 (paper 35.9) | < 0.1 h |
| s0-03 | `smoke_test.py` (A100 80GB, gpu3) | Same keys and gates as s0-01; 656 img/s with a prompt (batch 64, fp16), about 5 GB; 0.6 min per prompt for 24,554 photos | < 0.1 h |
| s0-04 | `mosaic_fig6.py` (A100) | Identical to s0-02 in all 16 variants | < 0.1 h |
| s0-05 | `visible_tokens.py` (RTX A4000) | Exact (max difference 0.0). [CLS] cosine to clean 0.835 dropped vs 0.832 to 0.838 filled; visible-patch cosine 0.956 vs 0.959 to 0.961; R@1 with [CLS] 94.8 dropped vs 94.8 to 95.6 filled; visible patches averaged: 100 for every fill | < 0.1 h |

Fig. 6 variants (final-block [CLS] attention PR-AUC, `notes/results/steervit-stage0.md` step 2; per-mosaic 95% intervals about ±0.7 for DINOv2 and ±1.3 for SteerViT; chance level 4.0 for the half rule and 6.5 for the any rule):

| Sinks removed | Patch rule | PR-AUC formula | DINOv2 | SteerViT | Gap |
| --- | --- | --- | --- | --- | --- |
| no | half | trapezoid | 15.6 | 49.0 | 33.4 |
| no | half | average precision | 17.2 | 51.8 | 34.6 |
| no | any | average precision | 18.7 | 54.8 | 36.1 |
| yes (SteerViT API default) | half | average precision | 19.6 | 55.8 | 36.2 |
| yes | any | average precision | 20.4 | 57.5 | 37.1 |
| paper | | | 14.3 | 50.2 | 35.9 |

Other numbers from the smoke test (`data/stage0/smoke_test.json`, A100): a prompt moves the global feature a lot (mean cosine 0.32 between prompted and unprompted vectors of the same image), and encoding the gallery once per prompt takes 0.6 min, so about 11 minutes for 18 prompts.

## 5. What the evidence shows, and what it doesn't

**Shows**
- The checkpoint is complete and is plain DINOv2 plus 6 cross-attention adapters (blocks 1, 3, 5, 7, 9, 11) (s0-01, s0-03). Speed is not a constraint for stage 1 (s0-03).
- Our attention measurement reproduces the paper (s0-02, s0-04): the closest variant is within 1.3 points of both published numbers, and every variant gives SteerViT a 33 to 37 point lead over DINOv2 against 35.9 in the paper. The remaining spread comes from protocol choices the paper leaves open, not from the attention extraction.
- Two practical consequences used in stage 1: SteerViT's own sink suppression raises every score by about 2 to 3 points, so attention numbers should be reported with and without it; and SteerViT's `get_transforms()` centre-crops, which would shift pixels off their occlusion masks, so stage 1 resizes the whole photo and uses `normalize_only()` from `common.py`.
- Visible-token encoding is implemented correctly (s0-05, exactness check).

**Does not show**
- **No claim about hotels or occlusion.** Fig. 6 measures where attention goes on mosaics, not whether retrieval improves. Whether a prompt helps an occluded hotel query was tested later (stage 1, run s1-06).
- **Visible-token encoding showed no advantage over filling here.** On plain DINOv2 a filled hidden region barely changes the visible patches' features (cosine 0.96 for every fill), and dropping the hidden patches is no closer to the clean mosaic than filling it. This is one proxy: a square tile of an unrelated photo is not a person-shaped occlusion mask in a room, and DINOv2 is not one of the CLIP-style encoders where the black-mask query hurts most in the baselines author's results.
- **The retrieval proxy is too easy to rank pooling methods.** Averaging the visible patches reaches R@1 100 for every fill, against about 95 for [CLS]; it separates [CLS] from pooling but cannot separate fills from each other.
- **The reproduction is approximate.** It is not the paper's exact protocol, which is not published; "reproduced" means the same size of effect under reasonable choices, not identical numbers.
- An early observation, not a result: in the example mosaics, plain DINOv2 puts very little attention on the black padding bands, so a black-mask region may not hold attention the way we feared. The occluded-room test that would check this (ADE20K with COCO silhouettes) was not run.

## 6. Reproduce

**Environment** (uv, as used on gpu3; stage 0 needs no `data/paths.env` variables, only public data and the public checkpoint):

```bash
git clone https://github.com/manugaurdl/SteerViT.git data/third_party/SteerViT
git -C data/third_party/SteerViT checkout d385b7c
export UV_CACHE_DIR=$PWD/data/uv-cache      # the home folder is too slow for unpacking torch
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -e data/third_party/SteerViT
uv pip install scikit-learn matplotlib opencv-python-headless pillow numpy
```

Versions in the working environment: torch 2.14.1+cu126, timm 1.0.32, transformers 4.57.6, scikit-learn 1.7.2.

**Data and weights.** Everything that is not code goes under `data/` at the repo root (gitignored), or wherever `OCCLUDED_RETRIEVAL_DATA` points:

```text
data/
├── models/          # HF cache (HF_HUB_CACHE): SteerViT checkpoint, RoBERTa-Large, DINOv2
├── datasets/        # pascal_voc/VOCdevkit/VOC2012 (public PASCAL VOC 2012 trainval)
├── third_party/     # SteerViT source, pinned
├── uv-cache/        # UV_CACHE_DIR
└── stage0/          # outputs: smoke_test.json, fig6/, visible_tokens/
```

Check for existing copies of the three models (SteerViT checkpoint from Hugging Face `JonaRuthardt/SteerViT`, `roberta-large`, DINOv2 ViT-B/14) in shared lab model folders before downloading. On gpu3 none were there on 2026-12-18. On gpu3 an expired Hugging Face token caused a 401 on a public repo (s0-03, `RUNS.md`); renew or clear the token if that happens.

**Run** (each script picks an idle GPU and refuses to start if that would leave fewer than `GPUS_KEPT_FREE`, default 2, idle; set `CUDA_VISIBLE_DEVICES` to choose one yourself):

```bash
cd experiments/steervit_stage0
python smoke_test.py       # expect: 0 missing adapter keys, fp16 cosine 0.99999, ~656 img/s prompted on an A100; < 0.1 h
python mosaic_fig6.py      # expect: closest variant DINOv2 15.6, SteerViT 49.0 (16 numbers, identical across machines); < 0.1 h
python visible_tokens.py   # expect: max difference 0.0; [CLS] cosine to clean 0.832 / 0.838 / 0.838 / 0.835 (black / white / mean / dropped); a few minutes on one RTX A4000 (< 0.1 h)
```

Outputs go to `data/stage0/`, not git. The Fig. 6 heatmap PNGs in `data/stage0/fig6/examples/` are made from public VOC photos but are kept out of git like every other image.

## 7. Files

| Script | What it does |
| --- | --- |
| `smoke_test.py` | Loads the released DINOv2-base adapter, verifies the checkpoint keys, measures fp16/fp32 agreement, speed and memory. |
| `mosaic_fig6.py` | Reproduces SteerViT's Fig. 6 (MOSAIC PR-AUC) on PASCAL VOC 2012 mosaics, 8 protocol variants per model. |
| `visible_tokens.py` | Visible-token encoding on VOC mosaics: exactness, effect of a fill on the visible patches, and the small retrieval proxy. |
| `common.py` | Data paths, idle-GPU selection (keeps `GPUS_KEPT_FREE` idle), checkpoint loading with a key check, mask-safe preprocessing (`normalize_only`). |
