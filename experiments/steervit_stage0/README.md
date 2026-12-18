# SteerViT stage 0

Checks the SteerViT tools on public data before stage 1 uses them on Hotels-50K. Results: [`notes/results/steervit-stage0.md`](../../notes/results/steervit-stage0.md).

| Script | What it does |
| --- | --- |
| `smoke_test.py` | Loads the released DINOv2-base adapter, verifies the checkpoint, measures fp16/fp32 speed and memory. |
| `mosaic_fig6.py` | Reproduces SteerViT's Fig. 6 (MOSAIC PR-AUC) on PASCAL VOC 2012 mosaics. |
| `common.py` | Data paths, idle-GPU selection (keeps `GPUS_KEPT_FREE` idle), checkpoint loading with a key check, mask-safe preprocessing. |

## Data folder

Everything that is not code goes under `data/` at the repo root (gitignored), or wherever `OCCLUDED_RETRIEVAL_DATA` points:

```text
data/
├── models/          # HF cache (HF_HUB_CACHE): SteerViT checkpoint, RoBERTa-Large, DINOv2
├── datasets/        # pascal_voc/VOCdevkit/VOC2012 (public)
├── third_party/     # SteerViT source, pinned
├── uv-cache/        # UV_CACHE_DIR: home NFS is too slow for unpacking torch
└── stage0/          # outputs: smoke_test.json, fig6/
```

Check for existing weights before downloading: on gpu3, none of the three models were in `/lab/vislab/models` or the lab members' caches (2026-12-18).

## Environment (gpu3)

```bash
git clone https://github.com/manugaurdl/SteerViT.git data/third_party/SteerViT
git -C data/third_party/SteerViT checkout d385b7c
export UV_CACHE_DIR=$PWD/data/uv-cache
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -e data/third_party/SteerViT
```

On abby-lambda the same steps ran in a conda env (`~/envs/steervit`) with torch 2.14.1+cu126, timm 1.0.32, transformers 4.57.6.

## Data

- PASCAL VOC 2012 trainval: `data/datasets/pascal_voc/VOCdevkit/VOC2012` (public).

## Run

```bash
cd experiments/steervit_stage0
python smoke_test.py
python mosaic_fig6.py
```

Each script picks an idle GPU itself and refuses to start if that would leave fewer than `GPUS_KEPT_FREE` (default 2) idle. Set `CUDA_VISIBLE_DEVICES` to choose one yourself. Outputs go to `data/stage0/`, not git.
