# SteerViT stage 0

Checks the SteerViT tools on public data before stage 1 uses them on Hotels-50K. Results: [`notes/results/steervit-stage0.md`](../../notes/results/steervit-stage0.md).

| Script | What it does |
| --- | --- |
| `smoke_test.py` | Loads the released DINOv2-base adapter, verifies the checkpoint, measures fp16/fp32 speed and memory. |
| `mosaic_fig6.py` | Reproduces SteerViT's Fig. 6 (MOSAIC PR-AUC) on PASCAL VOC 2012 mosaics. |
| `common.py` | Idle-GPU selection (keeps one GPU free), checkpoint loading with a key check, mask-safe preprocessing. |

## Environment (abby-lambda)

```bash
source /opt/miniforge3/etc/profile.d/conda.sh
conda create -y -p ~/envs/steervit python=3.10
conda activate ~/envs/steervit
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # includes sm_75 (2080 Ti)
git clone https://github.com/manugaurdl/SteerViT.git ~/coding/InPainting/third_party/SteerViT
pip install -e ~/coding/InPainting/third_party/SteerViT
```

Tested with torch 2.14.1+cu126, timm 1.0.32, transformers 4.57.6, SteerViT at commit `d385b7c`. Model weights download to `/data/models` (set machine-wide by `HF_HUB_CACHE`).

## Data

- PASCAL VOC 2012 trainval: `/data/datasets/pascal_voc/VOCdevkit/VOC2012` (public).

## Run

```bash
cd experiments/steervit_stage0
python smoke_test.py
python mosaic_fig6.py
```

Each script picks an idle GPU itself and refuses to start if that would leave no GPU free. Set `CUDA_VISIBLE_DEVICES` to choose one yourself. Outputs go to `/data/projects/occluded-retrieval/stage0/`, not git.
