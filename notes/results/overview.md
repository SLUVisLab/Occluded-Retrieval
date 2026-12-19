# Results overview

> Imported from `OVERVIEW.md`, posted by the baselines author in `#tcam-inpainting` on 2026-12-17. The tables are unchanged. Left out: the example-image galleries (the images are not in this repo) and the list of files it links to (`headroom.md`, the `baselines.csv` files, `coco1k/t2i.md`, `scripts/overview.py`). Those live with the evaluation code, which is not in this repo yet. This is a copy; the evaluation code is the source of truth. Its "large masks" are the dataset's `high` occlusion level (see [`GLOSSARY.md`](../../GLOSSARY.md)).
>
> **Note (2026-12-18):** for Hotels-50K, the `clean` column below is **`true_paste`** (the real pixels put back into the occluded file), not the original photo as the text says. The baselines author's `scripts/overview.py` takes `true_paste` for Hotels-50K, and the numbers match it (e.g. OpenCLIP-H, large masks: 10.4 here, 10.9 for the original clean file). For SOP, Landmarks and COCO, `clean` is the original photo. See [`clean-reference-check.md`](clean-reference-check.md).

All numbers are **R@1 (%)**, recall at 1: the share of queries whose first result is correct (same as top-1 accuracy). **Bold** = best inpainter.
`clean` = the original photo, the upper limit for any inpainter.
Large masks hide about 27% of the photo and medium about 14% (medians on Hotels-50K). Only methods that were run are shown.

[Hotels-50K](#hotels-50k) · [SOP](#sop-products) · [Landmarks](#landmarks) · [COCO](#coco-1k)

## Hotels-50K

Photo to photo. Correct = same hotel. 2,000 queries, 24,554 gallery photos. Masks come with the dataset.

### Large masks: R@1 (%)

| encoder | black mask | Telea | LaMa | MAT | SDXL | ObjectClear | FLUX | clean |
|---|---|---|---|---|---|---|---|---|
| CLIP-L | 0.4 | 0.7 | 1.7 | 1.2 | 1.5 | 2.8 | **3.9** | 6.0 |
| OpenCLIP-H | 0.9 | 1.9 | 4.4 | 3.5 | 5.0 | 6.3 | **8.8** | 10.4 |
| SigLIP2 | 1.1 | 2.8 | 4.5 | 3.1 | 2.6 | 6.2 | **7.7** | 10.4 |
| DINOv3-B (no hotel training) | 2.8 | 2.8 | 4.9 | 4.3 | 4.7 | 5.0 | **5.9** | 7.0 |
| DINOv3-B (hotel-trained) | 20.2 | 21.6 | 22.8 | 19.6 | 22.8 | 26.1 | **29.4** | 32.3 |

### Medium masks: R@1 (%)

| encoder | black mask | Telea | LaMa | MAT | SDXL | ObjectClear | FLUX | clean |
|---|---|---|---|---|---|---|---|---|
| CLIP-L | 1.0 | 1.4 | 3.0 | 2.3 | 2.0 | 4.5 | **4.8** | 5.7 |
| OpenCLIP-H | 3.0 | 4.5 | 6.9 | 6.8 | 6.9 | 8.6 | **9.3** | 10.3 |
| SigLIP2 | 2.0 | 5.0 | 6.5 | 4.8 | 4.1 | 8.8 | **9.2** | 10.6 |
| DINOv3-B (no hotel training) | 5.3 | 5.7 | 6.3 | 6.2 | 6.0 | **6.6** | 6.5 | 7.0 |
| DINOv3-B (hotel-trained) | 26.8 | 27.1 | 27.6 | 25.7 | 25.9 | 28.9 | **30.3** | 32.4 |

## SOP (products)

Photo to photo. Correct = same product. 2,000 queries, 60,502 gallery photos. Hotels-50K masks pasted on the queries.

### Large masks: R@1 (%)

| encoder | black mask | Telea | LaMa | ObjectClear | FLUX | clean |
|---|---|---|---|---|---|---|
| CLIP-L | 19.6 | 22.7 | 39.8 | 38.0 | **48.0** | 60.8 |
| OpenCLIP-H | 39.7 | 41.3 | 53.5 | 50.1 | **58.3** | 69.9 |
| SigLIP2 | 52.5 | 62.9 | 66.0 | 60.9 | **67.8** | 76.3 |
| DINOv3-B (no hotel training) | 45.1 | 45.5 | 52.5 | 49.2 | **53.4** | 57.0 |

### Medium masks: R@1 (%)

| encoder | black mask | Telea | LaMa | clean |
|---|---|---|---|---|
| CLIP-L | 31.8 | 38.2 | **53.1** | 60.8 |
| OpenCLIP-H | 56.1 | 58.4 | **63.7** | 69.9 |
| SigLIP2 | 63.7 | 71.4 | **73.8** | 76.3 |
| DINOv3-B (no hotel training) | 54.9 | 54.4 | **56.0** | 57.0 |

## Landmarks

Photo to photo. Correct = same landmark. 2,000 queries, 37,829 gallery photos. Hotels-50K masks pasted on the queries.

### Large masks: R@1 (%)

| encoder | black mask | Telea | LaMa | ObjectClear | FLUX | clean |
|---|---|---|---|---|---|---|
| CLIP-L | 17.0 | 17.8 | 25.7 | 26.4 | **28.2** | 38.1 |
| OpenCLIP-H | 21.3 | 23.6 | 28.8 | 28.4 | **31.6** | 40.2 |
| SigLIP2 | 18.8 | 29.2 | **34.1** | 32.9 | 33.5 | 43.6 |
| DINOv3-B (no hotel training) | 18.7 | 18.7 | 24.9 | 24.8 | **27.0** | 32.0 |

### Medium masks: R@1 (%)

| encoder | black mask | Telea | LaMa | clean |
|---|---|---|---|---|
| CLIP-L | 25.1 | 27.1 | **34.4** | 38.1 |
| OpenCLIP-H | 31.2 | 32.8 | **36.1** | 40.2 |
| SigLIP2 | 28.2 | 37.4 | **39.9** | 43.6 |
| DINOv3-B (no hotel training) | 26.9 | 27.5 | **29.8** | 32.0 |

## COCO 1k

Text to photo, so not comparable with the others. Correct = the caption's own photo. 5,000 captions, 1,000 gallery photos. Here the **gallery** is masked, with Hotels-50K masks pasted on. Masks of real people behave differently (see `coco1k/t2i.md` in the evaluation code).

### Large masks: R@1 (%)

| encoder | black mask | Telea | LaMa | MAT | SDXL | ObjectClear | FLUX | clean |
|---|---|---|---|---|---|---|---|---|
| CLIP-L | 37.5 | 39.8 | 44.0 | 41.9 | 39.6 | 44.5 | **47.9** | 56.6 |
| OpenCLIP-H | 43.9 | 50.5 | 53.9 | 52.1 | 51.4 | 55.6 | **60.6** | 68.4 |
| SigLIP2 | 58.0 | 62.9 | 63.7 | 61.4 | 57.8 | 62.4 | **65.2** | 74.0 |

### Medium masks: R@1 (%)

| encoder | black mask | Telea | LaMa | MAT | SDXL | ObjectClear | FLUX | clean |
|---|---|---|---|---|---|---|---|---|
| CLIP-L | 43.9 | 47.6 | 51.1 | 49.4 | 46.7 | 50.8 | **52.9** | 56.6 |
| OpenCLIP-H | 55.4 | 60.5 | 63.4 | 61.5 | 60.9 | 63.7 | **65.6** | 68.4 |
| SigLIP2 | 64.9 | 69.6 | 70.3 | 69.1 | 66.9 | 69.4 | **70.4** | 74.0 |
