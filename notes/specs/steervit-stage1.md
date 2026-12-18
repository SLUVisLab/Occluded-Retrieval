# Spec: SteerViT steering, stage 1

_Status: draft, 2026-12-18. Owner: Jimmy. Terms follow [`GLOSSARY.md`](../../GLOSSARY.md). Decisions behind this spec: [`status.md`](../status.md), [ADR 0001](../../docs/adr/0001-steering-stage-1-on-dinov2.md)._

Fill every `[TODO: ...]` before running.

## Question

Does steering with a text prompt move a frozen ViT's [CLS] attention off the occluded region of a query, and does that improve retrieval?

1. **Mechanism:** with a descriptive prompt (room objects such as headboard, carpet, wall art), does the share of [CLS] attention landing on occluded patches go down, compared with no prompt?
2. **Retrieval:** does steering raise R@1, R@10 and R@100 for black-mask queries and FLUX-filled queries?
3. **Fill vs ignore:** on a FLUX-filled query, does the prompt pull attention *toward* content the inpainter invented in the hidden region?

Stage 1 decides whether stage 2 (our own adapter on the hotel-trained DINOv3) is worth its cost. It is not meant to beat the hotel-trained baselines: plain DINOv2 has no hotel training, so its R@1 will be low.

## Stage 0 (public data, before Hotels-50K arrives)

Checks the tools on public data. Results: [`results/steervit-stage0.md`](../results/steervit-stage0.md). Code: `experiments/steervit_stage0/`.

1. _(done 2026-12-18)_ Load the released checkpoint on a 2080 Ti; verify it is plain DINOv2 and measure speed.
2. _(done 2026-12-18)_ Reproduce SteerViT Fig. 6 (MOSAIC PR-AUC) to validate the attention measurement. Reproduced: DINOv2 15.6 / SteerViT 49.0 against the paper's 14.3 / 50.2.
3. _(next, together)_ Occluded-room testbed: ADE20K room scenes with COCO person silhouettes pasted at `low` / `medium` / `high` coverage; black-mask, LaMa-filled and clean queries × no / generic / descriptive prompt; attention measures only (no retrieval).

## Inputs

| Input | Where | Status |
| --- | --- | --- |
| Hotels-50K photos and occlusion masks | `/data/datasets/hotels50k` | In progress (Jimmy) |
| Query and gallery split (2,000 queries, 24,554 gallery photos) | `[TODO: path]` | Waiting on Gihwan |
| Dev / test split of the queries | `[TODO: path]` | Waiting on the split |
| Gihwan's evaluation code | `[TODO: repo or path]` | In progress (Jimmy) |
| Precomputed FLUX.1 Fill filled queries, `high` and `medium` | `/data/projects/[TODO: project]/fills/flux/` | Ask Gihwan |
| Object list for the descriptive prompts | `[TODO]` | Jimmy has it |
| SteerViT code | [github.com/manugaurdl/SteerViT](https://github.com/manugaurdl/SteerViT) | Public, MIT per README |
| SteerViT adapter `steervit_dinov2_base.pth` | [huggingface.co/JonaRuthardt/SteerViT](https://huggingface.co/JonaRuthardt/SteerViT) | Public, research-only |

**Before any steering run**, re-score plain DINOv2 and check that the evaluation code reproduces one of Gihwan's published numbers on the 2,000 queries, for example DINOv3-B without hotel training on clean queries = 7.0 R@1. If it doesn't match, stop and resolve it with Gihwan.

## Model

- Backbone: `vit_base_patch14_dinov2.lvd142m` (timm), plain DINOv2 ViT-B/14 without registers, at **336 × 336**: a 24 × 24 grid of 14-pixel patches. This is what SteerViT's `configs/default.yaml` loads. Confirm the released `.pth` matches it on first load.
- Text encoder: RoBERTa-Large, frozen, as shipped with SteerViT.
- **No prompt** means the same backbone with no SteerViT adapters loaded, not SteerViT with an empty prompt.
- Precision: fp16 or fp32. The RTX 2080 Ti has no bf16.
- The retrieval vector is the final [CLS] token, L2-normalised; ranking is by cosine similarity.

## Preprocessing

- Every photo goes through SteerViT's own preprocessing (resize, crop, normalise) to 336 × 336.
- **The occlusion mask goes through the identical geometric transform**, resampled with nearest neighbour, so that it lines up with the patches. A misaligned mask silently corrupts every attention number.
- A black-mask query sets the occluded pixels to 0 in RGB **before** normalisation.
- Gallery photos are clean. They are encoded with the same prompt setting as the queries they are compared against (same prompt on both sides).

## Grid

Primary: occlusion level `high`. Secondary: `medium`.

| | No prompt (plain DINOv2) | Generic prompt | Descriptive prompt(s) |
| --- | --- | --- | --- |
| Black-mask query | ✓ | ✓ | ✓ |
| FLUX-filled query | ✓ | ✓ | ✓ |
| Clean query | ✓ | ✓ | ✓ |

- **Generic prompt:** `[TODO: confirm, default "a hotel room"]`.
- **Descriptive prompts:** built from the object list. At most about 10 prompts in total across the study, chosen and compared on dev only. Every prompt tried is reported, including those dropped.
- The gallery is re-encoded once per prompt (24,554 photos).
- Optional ablation, only if time allows: steer the query only, keeping plain-DINOv2 gallery vectors.

## Measures

All on dev unless stated.

**Retrieval** (Gihwan's evaluation code, a query is correct if a result is from the same hotel):
- R@1, R@10, R@100.
- Paired bootstrap over queries, 10,000 resamples, 95%, for (a) each prompt vs no prompt on the same query type, and (b) each setting vs FLUX-filled with no prompt.

**Attention** (last transformer block, [CLS] row of the self-attention matrix, heads averaged, over the 576 patch tokens; the method of SteerViT's Fig. 6):
- **Masked-attention share:** the fraction of [CLS] attention on occluded patches. Reported under three patch rules: a patch counts as occluded if **any** of it is hidden (the default), if at least **half** is, or if **all** of it is.
- **Visible PR-AUC:** PR-AUC of the [CLS] attention map against the visible region (the complement of the occlusion mask), at patch level. Higher means attention stays off the hidden region.
- **Artifact tokens:** plain DINOv2 is known to put large attention on a few high-norm background patches (Darcet et al., *Vision Transformers Need Registers*, arXiv 2309.16588). Per image, flag patches whose last-block output norm is above Q3 + 3 × IQR of that image's patch norms. Report the share of [CLS] attention on them, and the masked-attention share both with and without them.
- Report each attention measure as a per-query mean with a 95% bootstrap interval, and as a paired difference against no prompt.

**Heatmaps:**
- 16 dev queries, chosen once with a fixed seed. Store the list in `runs/steerable-vit/heatmap_queries.txt`.
- For each: a 3 × 3 panel (query type × prompt setting) with the attention map upsampled to pixels using nearest neighbour, so patch edges stay visible. The occlusion mask is outlined and artifact tokens are marked.
- **Heatmaps are images made from dataset photos: never commit them to git and never share them publicly.** Save them to `/data/projects/[TODO: project]/steervit-stage1/heatmaps/`.

## Logging

- One row per run in `runs/steerable-vit/RUNS.md` (create it on first run). Write the row, with the expected result and what would count against the idea, **before** running.
- Columns: run id, date, run by (hand or loop), occlusion level, query type, prompt setting and exact prompt text, R@1, R@10, R@100, masked-attention share (any / half / all), visible PR-AUC, artifact share, GPU time, git commit, notes.
- Never delete a row, including failed runs.
- Only numbers and text go in git. Embeddings, heatmaps and anything else derived from dataset photos go under `/data/projects/[TODO: project]/steervit-stage1/`.

## Test set

Stage 1 uses **dev only**. The study's 3 test submissions are kept for a finished stage-2 method. If a stage-1 result is to be reported externally, take that decision to Abby first.

## Gate to stage 2

Take the results to Abby. Recommend stage 2 if, on dev at `high`:

1. a descriptive prompt lowers the masked-attention share on black-mask queries compared with no prompt (95% paired bootstrap, under the "any" rule, with artifact tokens excluded), **and**
2. that prompt does not lower R@10 on black-mask queries compared with no prompt.

If the attention moves but retrieval doesn't improve, still report it. The plain DINOv2 encoder may be the limit, and that is a question for stage 2, not a failure of stage 1.

## Compute and rules

- Rough estimate: well under 10 GPU-hours for the whole grid, mainly gallery re-encoding (about 25k photos per prompt). Counts against the 300 GPU-hour cap.
- Idle GPUs only. Check `nvidia-smi` before each launch, never preempt another user's process, and leave one GPU free when Austin needs it.
- Never upload dataset photos, filled queries or heatmaps to the SteerViT Hugging Face demo or any public service. Test the demo with public photos from outside the dataset only.
- Follow the Hotels-50K protocol: no tuning or model selection on test queries or their masks.

## Out of scope

- Training any adapter (stage 2), DINOv3, mask-aware pooling, and any inpainter training.
- The multi-prompt index and shortlist re-ranking (see future directions in [`plan.md`](../plan.md)).
- Other inpainters (LaMa, ObjectClear, ...). Add them later only if FLUX-filled results raise a question they would answer.

## Risks

- **Low baseline numbers.** DINOv3 without hotel training reached only 7.0 R@1 on clean queries, and plain DINOv2 will likely be similar. Differences may be inside the noise, so R@10 and R@100 and paired tests carry the retrieval result.
- **A large black region is very prominent** and may hold attention whatever the prompt says.
- **Invented content.** On FLUX-filled queries, a prompt may pull attention toward objects painted into the hidden region. That is question 3, not a bug.
- **Coarse prompts can hurt.** On the paper's personal-object task, the generic prompt "mug" scored slightly below plain DINOv2.
- **Patch size.** Objects under one 14-pixel patch can't be pulled into [CLS] by any prompt.

## Done when

- [ ] The evaluation code reproduces a known baseline number.
- [ ] All 9 cells of the grid are filled at `high` (and at `medium`), on dev, with retrieval and attention measures and bootstrap intervals.
- [ ] Heatmap panels for the 16 fixed queries are saved under `/data/projects/`.
- [ ] Artifact tokens have been checked and reported.
- [ ] A short write-up in `notes/results/steervit-stage1.md` (numbers only, no images) answers the three questions and makes the stage-2 recommendation for Abby.
