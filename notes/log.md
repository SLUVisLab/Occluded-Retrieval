# Log

Newest first. Source is the `#tcam-inpainting` Slack channel unless noted.

## 2026-12-18

- Design session for the steering study (jmacd867 with Claude). Decisions, recorded in [`status.md`](status.md) and [`plan.md`](plan.md):
  - steering means SteerViT text-prompt steering; mask-based methods are mask-aware pooling, kept as a comparison;
  - stage 1 on SteerViT's released DINOv2 adapter, stage 2 (our own DINOv3 adapter) only if stage 1 works;
  - one fixed prompt per run, applied to query and gallery alike;
  - the stage-1 grid is run by hand, not by an agent loop;
  - attention is measured from the last block's [CLS] row, heads averaged, as in SteerViT's Fig. 6;
  - never release dataset photos, or images made from them, to the general public.
- Checked: SteerViT code is public (github.com/manugaurdl/SteerViT). Adapter weights are on Hugging Face (JonaRuthardt/SteerViT) for DINOv2, MAE and SigLIP, but not DINOv3. The DINOv2-base adapter is research-only, and its config loads plain DINOv2 ViT-B/14 (no registers) at 336 px.
- Added [`GLOSSARY.md`](../GLOSSARY.md).

## 2026-12-17

- The baselines author posted the baselines (`OVERVIEW.md`, `baselines.md`). Copies are in [`results/`](results/). `baselines.md` is the file they showed the WashU collaborator during a visit to WashU.
- The baselines author added SOP and Landmarks (easier than hotels, "not much improvement"), and fine-tuned the DINO encoder on hotels with the inpainters unchanged: significant gap closing, as the WashU collaborator suspected. They read this as a stronger push toward the steerable ViT direction.
- abby621 agreed, and is still excited about training the inpainting and retrieval together, but wants the steerable ViT evaluated first as the more straightforward path.
- The baselines author will have limited time over winter and will look at this more once the semester starts.
- austin-carnahan agreed that idle abby-lambda GPUs can be used for training; he will use one himself at times.

## 2026-12-16

- `#tcam-inpainting` created by abby621. Team added. The WashU collaborator (MVRL, WashU) joined as an external mentor.

## 2026-12-08

- Repo scaffolding merged to `main` (PR #1): issue and PR templates, Dependabot, pre-commit with ruff, agent docs. Source: git history.
