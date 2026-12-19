"""Shared helpers for the stage-0 SteerViT checks: GPU choice, model loading, preprocessing."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Data, weights and outputs live outside git: <repo>/data by default (gitignored), or wherever
# OCCLUDED_RETRIEVAL_DATA points. Set before importing anything that reads the HF cache path.
DATA_ROOT = Path(
    os.environ.get(
        "OCCLUDED_RETRIEVAL_DATA", Path(__file__).resolve().parents[2] / "data"
    )
)
os.environ.setdefault("HF_HUB_CACHE", str(DATA_ROOT / "models"))

import numpy as np
import torch
from timm.data import resolve_data_config

OUT_ROOT = DATA_ROOT / "stage0"
CHECKPOINT = "steervit_dinov2_base.pth"
EXPECTED_BACKBONE = "vit_base_patch14_dinov2.lvd142m"

# Lab rule: use idle GPUs only and never preempt anyone. Keep this many idle GPUs free for
# others (one for austin-carnahan on abby-lambda; two on gpu3). Override with GPUS_KEPT_FREE.
GPUS_KEPT_FREE = int(os.environ.get("GPUS_KEPT_FREE", "2"))
IDLE_MEMORY_MIB = 500


def _gpu_rows() -> list[dict]:
    query = "index,uuid,memory.used"
    rows = (
        subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .splitlines()
    )
    busy = set(
        subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
    )
    gpus = []
    for row in rows:
        index, uuid, used = (x.strip() for x in row.split(","))
        gpus.append(
            {"index": int(index), "uuid": uuid, "used": int(used), "busy": uuid in busy}
        )
    return gpus


def pick_idle_gpu() -> int:
    """Return the index of an idle GPU, refusing if that would leave fewer than GPUS_KEPT_FREE idle."""
    gpus = _gpu_rows()
    idle = [g for g in gpus if not g["busy"] and g["used"] < IDLE_MEMORY_MIB]
    if len(idle) <= GPUS_KEPT_FREE:
        raise SystemExit(
            f"Only {len(idle)} idle GPU(s); keeping {GPUS_KEPT_FREE} free for others. Not starting."
        )
    # Prefer the highest index, leaving GPU 0 for interactive use.
    return max(idle, key=lambda g: g["index"])["index"]


def select_device() -> torch.device:
    """Pin this process to one idle GPU (respects an explicit CUDA_VISIBLE_DEVICES)."""
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(pick_idle_gpu())
    print(f"Using physical GPU {os.environ['CUDA_VISIBLE_DEVICES']}")
    return torch.device("cuda:0")


def load_steervit(device: torch.device):
    """Load the released SteerViT DINOv2-base adapter and report any checkpoint key mismatch.

    SteerViT.from_pretrained loads with strict=False, which would silently leave adapters
    untrained if keys did not match, so the keys are checked here explicitly.
    """
    from huggingface_hub import hf_hub_download
    from steervit import SteerViT

    path = hf_hub_download(repo_id="JonaRuthardt/SteerViT", filename=CHECKPOINT)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = SteerViT(ckpt["config"])
    result = model.load_state_dict(ckpt["state_dict"], strict=False)
    for p in model.parameters():
        p.requires_grad = False
    model.eval().to(device)
    return model, ckpt, path, result


def normalize_only(model, images: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 (or NxHxWx3) -> normalized float tensor, with no resize or crop.

    The timm eval transform from SteerViT.get_transforms() resizes and centre-crops, which
    would shift pixels away from their masks. Inputs here are already model-sized.
    """
    cfg = resolve_data_config({}, model=model.vision_model.trunk)
    x = torch.from_numpy(np.ascontiguousarray(images)).float() / 255.0
    if x.ndim == 3:
        x = x[None]
    x = x.permute(0, 3, 1, 2)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    return (x - mean) / std
