"""Stage 0, step 1: load SteerViT on a 2080 Ti, verify the checkpoint, measure memory and speed.

Usage: python experiments/steervit_stage0/smoke_test.py
Writes results to /data/projects/occluded-retrieval/stage0/smoke_test.json and prints them.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from common import (
    EXPECTED_BACKBONE,
    OUT_ROOT,
    load_steervit,
    normalize_only,
    select_device,
)

ADAPTER_PARTS = ("gated_cross_attn", "connector", "lin_seg_head")


def timed_encode(model, images, texts, autocast_dtype, repeats=3):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    with torch.autocast(
        "cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None
    ):
        model.get_global_features(images, texts=texts)  # warm-up
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            feats = model.get_global_features(images, texts=texts)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    return (
        feats.float(),
        images.shape[0] / min(times),
        torch.cuda.max_memory_allocated() / 2**20,
    )


def main():
    device = select_device()
    model, ckpt, path, load = load_steervit(device)
    trunk = model.vision_model.trunk
    cfg = ckpt["config"]
    # The released checkpoint's config holds OmegaConf containers; turn them into plain types.
    from omegaconf import OmegaConf

    cfg = json.loads(
        json.dumps(cfg, default=lambda o: OmegaConf.to_container(o, resolve=True))
    )

    adapter_keys = [k for k in ckpt["state_dict"] if any(s in k for s in ADAPTER_PARTS)]
    report = {
        "checkpoint_path": path,
        "checkpoint_config_vision": cfg["vision_encoder"],
        "checkpoint_config_text": cfg["text_encoder"],
        "backbone_is_expected": cfg["vision_encoder"]["model_name"]
        == EXPECTED_BACKBONE,
        "num_prefix_tokens": trunk.num_prefix_tokens,
        "num_register_tokens": getattr(trunk, "num_reg_tokens", 0),
        "patch_size": model.patch_size,
        "resolution": model.image_size[0],
        "grid": model.image_size[0] // model.patch_size,
        "cross_attn_blocks": [
            i for i, b in enumerate(trunk.blocks) if b.gated_cross_attn is not None
        ],
        "gate_values_tanh": {
            i: round(float(b.gated_cross_attn.attn_gate.tanh()), 4)
            for i, b in enumerate(trunk.blocks)
            if b.gated_cross_attn is not None
        },
        "state_dict_keys": len(ckpt["state_dict"]),
        "adapter_keys_in_checkpoint": len(adapter_keys),
        "missing_keys": len(load.missing_keys),
        # Backbone and text-encoder weights come from timm / transformers, so only adapter keys matter.
        "missing_adapter_keys": [
            k for k in load.missing_keys if any(s in k for s in ADAPTER_PARTS)
        ],
        "unexpected_keys": load.unexpected_keys,
        "trainable_adapter_params_M": round(
            sum(
                p.numel()
                for n, p in model.named_parameters()
                if any(s in n for s in ADAPTER_PARTS)
            )
            / 1e6,
            2,
        ),
        "gpu": torch.cuda.get_device_name(0),
    }

    # Speed and memory: random images are fine for throughput.
    side = model.image_size[0]
    rng = np.random.default_rng(0)
    speed = {}
    for batch in (32, 64):
        imgs = normalize_only(
            model, rng.integers(0, 256, (batch, side, side, 3), dtype=np.uint8)
        ).to(device)
        for name, dtype in (("fp32", None), ("fp16", torch.float16)):
            for prompt_name, texts in (
                ("no_prompt", None),
                ("prompt", ["a hotel room"] * batch),
            ):
                try:
                    _, ips, mem = timed_encode(model, imgs, texts, dtype)
                    speed[f"b{batch}_{name}_{prompt_name}"] = {
                        "img_per_s": round(ips, 1),
                        "peak_mem_MiB": round(mem),
                    }
                except torch.cuda.OutOfMemoryError:
                    speed[f"b{batch}_{name}_{prompt_name}"] = "OOM"
                    torch.cuda.empty_cache()
    report["speed"] = speed

    # fp16 vs fp32 agreement on the global feature (cosine), with a prompt.
    imgs = normalize_only(
        model, rng.integers(0, 256, (16, side, side, 3), dtype=np.uint8)
    ).to(device)
    f32, _, _ = timed_encode(
        model, imgs, ["headboard, carpet, wall art"] * 16, None, repeats=1
    )
    f16, _, _ = timed_encode(
        model, imgs, ["headboard, carpet, wall art"] * 16, torch.float16, repeats=1
    )
    report["fp16_vs_fp32_min_cosine"] = round(
        float(F.cosine_similarity(f32, f16).min()), 5
    )

    # Does the prompt change the global feature at all? (Adapters loaded and active.)
    f_none, _, _ = timed_encode(model, imgs, None, None, repeats=1)
    report["prompt_vs_no_prompt_mean_cosine"] = round(
        float(F.cosine_similarity(f_none, f32).mean()), 4
    )

    # Gallery-encoding estimate: 24,554 photos per prompt at the best fp16 prompted speed.
    best = max(
        v["img_per_s"]
        for k, v in speed.items()
        if isinstance(v, dict) and k.endswith("fp16_prompt")
    )
    report["est_minutes_per_prompt_24554_gallery"] = round(24554 / best / 60, 1)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "smoke_test.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
