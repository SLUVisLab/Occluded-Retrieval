# Hotels-50K baselines (R@1, R@10, R@100)

> Imported from `baselines.md` (tables unchanged, one marked note added), posted by the baselines author in `#tcam-inpainting` on 2026-12-17. This is the file shown to the WashU collaborator during a visit to WashU. It is a copy; the evaluation code is the source of truth. In this file `hotel@K` means recall at K, so `hotel@1` is R@1.

## Baselines (2k queries, 24.5k-image gallery)

Hotel top-K accuracy (%). **Bold** = best per column, excluding clean (the upper bound).

Occlusion level = how much of the image the mask hides, measured as the **fraction of image pixels** covered (before the 5 px dilation). The levels come with the dataset; these are the measured areas:

| level | 10th pct | median | 90th pct |
|---|---|---|---|
| low | 0.2% | 1.0% | 2.5% |
| medium | 8.9% | 14.2% | 21.6% |
| high | 17.8% | 27.0% | 38.4% |

_Note added when importing:_ the `high` level here appears to be the "large" masks in the overview (both have a median of about 27% of the photo hidden).

### clip_l14

| condition | low hotel@1 | low hotel@10 | low hotel@100 | medium hotel@1 | medium hotel@10 | medium hotel@100 | high hotel@1 | high hotel@10 | high hotel@100 |
|---|---|---|---|---|---|---|---|---|---|
| clean | 6.2 | 11.1 | 20.0 | 6.2 | 11.1 | 20.0 | 6.2 | 11.1 | 20.0 |
| masked_black | 3.9 | 7.4 | 17.2 | 1.0 | 3.1 | 9.8 | 0.4 | 1.9 | 7.0 |
| telea (classical) | 5.3 | 9.3 | 19.8 | 1.4 | 4.2 | 12.2 | 0.7 | 2.5 | 9.0 |
| lama (feed-forward) | 5.6 | 10.3 | **20.6** | 3.0 | 7.5 | 17.3 | 1.7 | 4.9 | 12.5 |
| mat (feed-forward) | 5.7 | 10.0 | **20.6** | 2.3 | 6.2 | 16.2 | 1.2 | 4.2 | 12.2 |
| sdxl_inpaint (diffusion) | 4.9 | 9.2 | 19.1 | 2.0 | 5.9 | 14.7 | 1.5 | 4.4 | 12.2 |
| objectclear (diffusion) | **6.1** | **10.4** | 20.4 | 4.5 | 9.2 | **20.1** | 2.8 | 7.3 | 16.7 |
| flux_fill (diffusion, flow-matching) | 6.0 | 10.3 | **20.6** | **4.8** | **9.6** | 19.9 | **3.9** | **8.7** | **18.3** |

### openclip_h14

| condition | low hotel@1 | low hotel@10 | low hotel@100 | medium hotel@1 | medium hotel@10 | medium hotel@100 | high hotel@1 | high hotel@10 | high hotel@100 |
|---|---|---|---|---|---|---|---|---|---|
| clean | 10.9 | 19.6 | 33.6 | 10.9 | 19.6 | 33.6 | 10.9 | 19.6 | 33.6 |
| masked_black | 8.7 | 17.9 | 32.5 | 3.0 | 9.2 | 21.9 | 0.9 | 4.0 | 14.6 |
| telea (classical) | 9.8 | 19.4 | 35.3 | 4.5 | 12.8 | 25.6 | 1.9 | 6.2 | 17.2 |
| lama (feed-forward) | 9.9 | 20.0 | 35.2 | 6.9 | 15.9 | 30.9 | 4.4 | 10.7 | 23.5 |
| mat (feed-forward) | 9.8 | 19.9 | 35.2 | 6.8 | 14.7 | 28.9 | 3.5 | 8.7 | 20.8 |
| sdxl_inpaint (diffusion) | 9.9 | 19.4 | 35.3 | 6.9 | 15.9 | 30.7 | 5.0 | 12.4 | 25.4 |
| objectclear (diffusion) | **10.1** | **20.1** | 35.5 | 8.6 | 18.4 | 34.0 | 6.3 | 14.4 | 28.2 |
| flux_fill (diffusion, flow-matching) | 9.9 | 20.0 | **35.7** | **9.3** | **20.2** | **35.2** | **8.8** | **18.1** | **33.7** |

### siglip2_so400m

| condition | low hotel@1 | low hotel@10 | low hotel@100 | medium hotel@1 | medium hotel@10 | medium hotel@100 | high hotel@1 | high hotel@10 | high hotel@100 |
|---|---|---|---|---|---|---|---|---|---|
| clean | 10.1 | 18.9 | 30.6 | 10.1 | 18.9 | 30.6 | 10.1 | 18.9 | 30.6 |
| masked_black | 6.7 | 13.6 | 25.8 | 2.0 | 5.2 | 15.1 | 1.1 | 3.1 | 9.8 |
| telea (classical) | 10.1 | 18.9 | 32.1 | 5.0 | 12.2 | 24.6 | 2.8 | 8.0 | 18.8 |
| lama (feed-forward) | 10.0 | 19.1 | 33.0 | 6.5 | 14.2 | 27.1 | 4.5 | 10.3 | 20.8 |
| mat (feed-forward) | 9.9 | 19.1 | 32.1 | 4.8 | 11.2 | 23.7 | 3.1 | 7.1 | 17.1 |
| sdxl_inpaint (diffusion) | 9.7 | 17.3 | 30.3 | 4.1 | 9.7 | 21.2 | 2.6 | 6.9 | 16.7 |
| objectclear (diffusion) | **10.6** | 19.1 | 33.1 | 8.8 | 16.6 | 29.1 | 6.2 | 12.7 | 24.9 |
| flux_fill (diffusion, flow-matching) | **10.6** | **19.2** | **33.2** | **9.2** | **17.6** | **31.3** | **7.7** | **16.4** | **29.9** |
