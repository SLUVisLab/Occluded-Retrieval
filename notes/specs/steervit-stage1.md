# Spec: steering and mask methods, stage 1

_Status: draft, updated 2026-12-18 (afternoon). Owner: jmacd867. Terms follow [`GLOSSARY.md`](../../GLOSSARY.md). Decisions behind this spec: [`status.md`](../status.md), [`log.md`](../log.md), [ADR 0001](../../docs/adr/0001-steering-stage-1-on-dinov2.md), [ADR 0002](../../docs/adr/0002-stage-2-adapter-conditioned-on-the-mask.md)._

Fill every `[TODO: ...]` before running. Paths written `$NAME` are machine-specific: set them in the environment or in `data/paths.env` (see `experiments/local_paths.py`). Items marked **proposed** still need jmacd867's agreement.

## Question

Can a frozen encoder be kept from relying on the hidden region of a query, either by a text prompt (steering) or by using the occlusion mask directly, and does that improve retrieval?

1. **Mechanism:** with a descriptive prompt (room objects such as headboard, carpet, wall art), does the share of [CLS] attention landing on occluded patches go down, compared with no prompt?
2. **Retrieval:** do steering, mask-aware pooling or visible-token encoding raise R@1, R@10 and R@100 for black-mask, white-mask and filled queries?
3. **Fill vs ignore:** on a filled query, does a prompt pull attention *toward* content the inpainter invented? Does pooling only the real pixels of a filled query beat using all of it?
4. **Text vs mask:** do the training-free mask methods match or beat text steering? The answer shapes stage 2 (ADR 0002).

Stage 1 decides whether stage 2 (a mask-conditioned adapter on the hotel-trained DINOv3) is worth its cost. It is not meant to beat the hotel-trained baselines: plain DINOv2 has no hotel training, so its R@1 will be low.

## Stage 0 (public data)

Results: [`results/steervit-stage0.md`](../results/steervit-stage0.md). Code: `experiments/steervit_stage0/`.

1. _(done)_ Load the released checkpoint; verify it is plain DINOv2 and measure speed. abby-lambda and gpu3 agree exactly.
2. _(done)_ Reproduce SteerViT Fig. 6. Reproduced: DINOv2 15.6 / SteerViT 49.0 against the paper's 14.3 / 50.2.
3. _(undecided)_ Occluded-room testbed on ADE20K with COCO silhouettes. Possibly unnecessary now that the hotel dev split exists.
4. _(done)_ Visible-token encoding on VOC mosaics: exact, but no advantage over filling on plain DINOv2.

## Inputs

| Input | Where | Status |
| --- | --- | --- |
| Hotels-50K test photos and official occlusion masks | `$H50K_TEST_DIR` (the baselines author's copy) | Readable. `[TODO: decide whether to copy it into data/ in case the baselines author's scratch is cleaned]` |
| Test queries (2,000) and gallery (24,554 photos, 3,466 hotels) | `$INPAINT_RETRIEVAL_DIR/manifests/{queries_2k,gallery}.csv` | Readable |
| **Dev split** (1,000 queries) | ids: [`experiments/stage1/manifests/dev_1k_ids.csv`](../../experiments/stage1/manifests/dev_1k_ids.csv); with paths: `data/dev/dev_1k.csv` | Built 2026-12-18 |
| Evaluation code | The baselines author's `ipr/metrics.py` (port of Hotels-50K `retrieval.py`), commit `1a96979` | Copy the function, note the source |
| Test queries' filled versions (FLUX and others) | `$IPR_OUTPUTS_DIR/queries/` | Readable |
| Dev queries' query types | `data/dev/queries/{true_paste,black,white,flux_fill}/{low,medium,high}/` | `[TODO: make]` |
| Production inpainter | Ask austin-carnahan which model, and whether we can run it | Open |
| Prompt candidates | The 18 OpenHotels `object_type` classes | `[TODO: write the prompt texts]` |
| SteerViT code | `data/third_party/SteerViT`, commit `d385b7c` | Installed |
| SteerViT adapter `steervit_dinov2_base.pth` | `data/models/` (HF `JonaRuthardt/SteerViT`) | Downloaded; research-only |

**Before any steering run**, check that our scoring reproduces one of the baselines author's numbers on the 2,000 test queries from his saved results, for example DINOv3-B without hotel training on `true_paste` queries. If it doesn't match, stop and resolve it.

## Model

- Backbone: `vit_base_patch14_dinov2.lvd142m` (timm), plain DINOv2 ViT-B/14 without registers, at **336 × 336**: a 24 × 24 grid of 14-pixel patches. Verified on load (stage 0).
- Text encoder: RoBERTa-Large, frozen, as shipped with SteerViT.
- **No prompt** means the same backbone with no SteerViT adapters applied (`texts=None`).
- Precision: fp16 (identical to fp32 to cosine 0.99999 in stage 0).
- The retrieval vector is the final [CLS] token, or the mean of visible patch outputs for mask-aware pooling; L2-normalised; ranked by cosine similarity.

## Preprocessing

- **Do not use SteerViT's `get_transforms()`**: it centre-crops, which shifts pixels off their masks. Resize the whole photo to 336 × 336 and normalise (`normalize_only` in `experiments/steervit_stage0/common.py`). `[TODO: squash vs pad for 4:3 photos; decide on dev]`
- **The occlusion mask goes through the identical geometric transform** (nearest neighbour), so it lines up with the patches.
- Masks are dilated by 5 px before use, as in the baselines author's pipeline (covers the JPEG halo around the silhouette).
- **Clean query = `true_paste`**: the real pixels put back into the occluded file, so compression matches. Never the original clean files ([`results/clean-reference-check.md`](../results/clean-reference-check.md)).
- Black-mask query: hidden pixels set to 0 in RGB before normalisation. White-mask query: set to 255.
- Gallery photos are clean, encoded with the same prompt setting as the queries they are compared against.

## Grid

Primary: occlusion level `high`. Secondary: `medium`. `low` only as a sanity row.

| Query type | No prompt | Generic prompt | Descriptive prompt(s) | Mask-aware pooling | Visible-token encoding |
| --- | --- | --- | --- | --- | --- |
| Clean (`true_paste`) | ✓ | ✓ | ✓ | n/a | n/a |
| Black-mask | ✓ | ✓ | ✓ | ✓ | ✓ |
| White-mask | ✓ | ✓ | ✓ | ✓ | ✓ |
| FLUX-filled | ✓ | ✓ | ✓ | ✓ (real pixels only) | ✓ (real pixels only) |
| Production-inpainter-filled | if available | | | if available | |

- Mask methods run without a prompt. Combining a prompt with a mask method is an optional extra if a cell looks promising.
- Mask methods give identical results for black and white queries when the hole is fully removed; the white row checks how much the fill colour matters for the other columns.
- **Generic prompt:** `[TODO: confirm, default "a hotel room"]`.
- **Descriptive prompts:** from the 18 OpenHotels object types. Chosen and compared on dev only; `[TODO: cap on the number tried]`. Every prompt tried is reported, including those dropped.
- The gallery is re-encoded once per prompt (24,554 photos, about 0.6 min on an A100). Mask methods use the plain gallery.

## Measures

All on dev unless stated.

**Retrieval** (a query is correct if a result is from the same hotel):
- R@1, R@10, R@100.
- Paired bootstrap over queries, 10,000 resamples, 95%, for (a) each setting vs no prompt on the same query type, and (b) each setting vs FLUX-filled with no prompt.

**Attention** (last block, [CLS] row, heads averaged, over the 576 patch tokens; SteerViT's Fig. 6 method):
- **Masked-attention share:** the fraction of [CLS] attention on occluded patches, under three patch rules: **any** of the patch hidden (default), at least **half**, or **all**. Zero by construction for visible-token encoding.
- **Visible PR-AUC:** PR-AUC of the attention map against the visible region, at patch level.
- **Artifact tokens:** per image, patches whose last-block output norm is above Q3 + 3 × IQR of that image's patch norms (Darcet et al., arXiv 2309.16588). Report the share of attention on them, and the masked-attention share with and without them.
- Each attention measure as a per-query mean with a 95% bootstrap interval, and as a paired difference against no prompt.

**Heatmaps:**
- 16 dev queries, chosen once with a fixed seed. Store the id list in `runs/steerable-vit/heatmap_queries.txt`.
- Per query, a panel of query type × setting, attention upsampled with nearest neighbour, mask outlined, artifact tokens marked.
- **Heatmaps are images made from dataset photos: never commit them and never share them publicly.** Save them to `data/stage1/heatmaps/`.

## Logging

- One row per run in `runs/steerable-vit/RUNS.md`, written with the expected result and what would count against the idea **before** running. Never delete a row.
- Only numbers and text go in git (the repo is public). Embeddings, heatmaps, filled photos and anything else derived from dataset photos go under `data/stage1/` or `data/dev/`.

## Test set

Stage 1 uses **dev only**. The study's 3 test submissions are kept for a finished stage-2 method. If a stage-1 result is to be reported externally, take that decision to abby621 first.

## Gate to stage 2 (proposed)

Take the results to abby621. Recommend stage 2 (the mask-conditioned adapter of ADR 0002) if, on dev at `high`:

1. some training-free method (a prompt or a mask method) significantly raises R@10 over the black-mask query with no prompt (95% paired bootstrap), showing that steering the encoder away from the hole helps at all; **and**
2. a gap remains to the clean (`true_paste`) query that a trained method could close.

Report the attention measures either way. If attention moves but retrieval doesn't, plain DINOv2 may be the limit, which is a question for stage 2, not a failure of stage 1.

## Compute and rules

- gpu3. Rough estimate: a few GPU-hours for the grid (mostly gallery re-encoding), plus a few A100-hours for the dev split's FLUX fills. Counts against the 300 GPU-hour cap.
- Idle GPUs only. Check `nvidia-smi` before each launch, never preempt another user's process, keep 2 GPUs free, and put long jobs on the A4000s.
- Before downloading any model weights, check that they are not already on the machine (`/lab/vislab/models`, lab members' caches).
- Never upload dataset photos, filled queries or heatmaps to the SteerViT demo or any public service.
- Hotels-50K protocol: no tuning or model selection on test queries or their masks.

## Out of scope

- Training any adapter (stage 2) and any inpainter training.
- Uncertainty across several fills per query (stage 1.5, after this grid).
- The multi-prompt index and shortlist re-ranking ([`plan.md`](../plan.md)).
- Other inpainters (LaMa, ObjectClear, ...), unless FLUX results raise a question they would answer.
- Erasing clutter as well as victims (austin-carnahan's idea), and crop, rotate or colour filters.

## Risks

- **Low baseline numbers.** Plain DINOv2 has no hotel training; differences may be inside the noise, so R@10, R@100 and paired tests carry the result.
- **A large hidden region is very prominent** and may hold attention whatever the prompt says.
- **Invented content.** On filled queries a prompt may pull attention toward objects painted into the hole (question 3).
- **Coarse prompts can hurt.** On the paper's personal-object task, "mug" scored slightly below plain DINOv2.
- **Patch size.** Objects under one 14-pixel patch can't be pulled into [CLS].
- **The baselines author's files live in his scratch and project folders**, which we cannot write to and he could move.

## Done when

- [ ] Our scoring reproduces a known number of the baselines author's.
- [ ] The dev split's query types exist (`true_paste`, black, white, FLUX).
- [ ] Every grid cell is filled at `high` (and `medium`) on dev, with retrieval and attention measures and bootstrap intervals.
- [ ] Heatmap panels for the 16 fixed queries are saved under `data/stage1/heatmaps/`.
- [ ] Artifact tokens have been checked and reported.
- [ ] A short write-up in `notes/results/steervit-stage1.md` (numbers only, no images) answers the four questions and makes the stage-2 recommendation for abby621.
