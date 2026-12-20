"""Stage-2 models on the baselines author's hotel-trained DINOv3 ViT-B/16 (notes/specs/stage2.md).

All query encoders return an L2-normalised 512-d vector comparable with the frozen gallery.

- Hotel: the frozen encoder (backbone + 768 -> 512 head); `vector(x)` is its normal retrieval
  vector (average of the final, normed patch tokens, then the head).
- FeatureInpainter(k): blocks 1..k run on the visible patches only (hidden patches are blocked
  as attention keys, which for the visible patches equals removing the hidden ones); a small
  predictor turns the block-k features of the visible patches, plus a learned mask token at
  each hidden position, into predicted block-k features of the hidden patches; blocks k+1..12
  then run on all patches as usual. Only the predictor is trained. k = 12 predicts the final
  features directly.
- MaskTokenAdapter: hidden patch embeddings replaced by one learned token at the input, LoRA on
  every block's qkv and proj; the rest frozen.
- OcclusionTrained: a full copy of the encoder fine-tuned on occluded photos, never given the mask.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from timm.models.eva import EvaBlock
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import local_path

ARCH = "vit_base_patch16_dinov3.lvd1689m"


class Hotel(nn.Module):
    def __init__(self):
        super().__init__()
        ck = local_path("IPR_OUTPUTS_DIR") / "encoder_h50k" / "best.pt"
        sd = torch.load(ck, map_location="cpu", weights_only=True)
        self.backbone = timm.create_model(ARCH, pretrained=False, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, sd["dim"])
        res = self.load_state_dict(sd["model"], strict=True)
        assert not res.missing_keys and not res.unexpected_keys, res
        bb = self.backbone
        assert not getattr(bb, "rope_mixed", False) and isinstance(bb.fc_norm, nn.Identity)
        self.npt = bb.num_prefix_tokens

    def embed(self, x):
        """Tokens after the patch embedding (prefix tokens first) and the RoPE table."""
        bb = self.backbone
        t, rope = bb._pos_embed(bb.patch_embed(x))
        return bb.norm_pre(t), rope

    def blocks(self, t, rope, start, end, key_mask=None):
        """Blocks start..end-1. key_mask: (B, N) bool, True = may be attended to."""
        am = None if key_mask is None else key_mask[:, None, None, :]
        for blk in self.backbone.blocks[start:end]:
            t = blk(t, rope=rope, attn_mask=am)
        return t

    def readout(self, t):
        """Final tokens -> normalised retrieval vector (average of the normed patch tokens)."""
        bb = self.backbone
        return F.normalize(self.head(bb.fc_norm(bb.norm(t)[:, self.npt :].mean(1))).float(), dim=-1)

    def forward_tokens(self, x, upto=None):
        """Clean forward; returns (tokens after block `upto` or None, final tokens)."""
        t, rope = self.embed(x)
        mid = None
        for i, blk in enumerate(self.backbone.blocks):
            t = blk(t, rope=rope)
            if upto is not None and i + 1 == upto:
                mid = t
        return mid, t

    def vector(self, x):
        return self.readout(self.forward_tokens(x)[1])


def frozen(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


class Predictor(nn.Module):
    def __init__(self, enc_dim=768, dim=384, depth=4, heads=6, npt=5, block_kw=None):
        super().__init__()
        self.inp = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.mask_token, std=0.02)
        kw = dict(block_kw or {})
        self.blocks = nn.ModuleList(
            [EvaBlock(dim, heads, num_prefix_tokens=npt, **kw) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, enc_dim)

    def forward(self, t, hidden, rope, npt):
        """t: (B, npt + P, 768) block-k tokens (hidden rows ignored); hidden: (B, P) bool."""
        z = self.inp(t)
        p = z[:, npt:]
        p = torch.where(hidden[..., None], self.mask_token.to(p.dtype), p)
        z = torch.cat([z[:, :npt], p], 1)
        for blk in self.blocks:
            z = blk(z, rope=rope)
        return self.out(self.norm(z[:, npt:]))  # (B, P, 768) predictions for every patch


def block_kwargs(enc: Hotel) -> dict:
    """Settings of the encoder's attention that the predictor's blocks must share (RoPE layout)."""
    a = enc.backbone.blocks[0].attn
    return {"rotate_half": getattr(a, "rotate_half", False), "qkv_fused": hasattr(a, "qkv")}


class FeatureInpainter(nn.Module):
    """train_enc=True (method inpaint_ft): the encoder is a trainable copy, fine-tuned with the
    predictor, so the inpainter gets the same general retrieval training as the
    occlusion-trained encoder."""

    def __init__(self, enc: Hotel, k: int, dim=384, depth=4, train_enc=False):
        super().__init__()
        self.k, self.train_enc = k, train_enc
        if train_enc:
            self.enc = copy.deepcopy(enc).train()
            for p in self.enc.parameters():
                p.requires_grad_(True)
        else:
            self.enc = frozen(enc)
        self.pred = Predictor(dim=dim, depth=depth, npt=enc.npt, block_kw=block_kwargs(enc))

    def forward(self, x, hidden, return_pred=False):
        enc, npt = self.enc, self.enc.npt
        with torch.set_grad_enabled(self.train_enc and torch.is_grad_enabled()):
            t, rope = enc.embed(x)
            keys = torch.cat([hidden.new_ones(hidden.shape[0], npt), ~hidden], 1)
            t = enc.blocks(t, rope, 0, self.k, key_mask=keys)
        pred = self.pred(t, hidden, rope, npt)
        patches = torch.where(hidden[..., None], pred.to(t.dtype), t[:, npt:])
        t = torch.cat([t[:, :npt], patches], 1)
        t = enc.blocks(t, rope, self.k, len(enc.backbone.blocks))
        v = enc.readout(t)
        return (v, pred) if return_pred else v


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float | None = None):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(r, base.in_features) / base.in_features**0.5)
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = (alpha or r) / r

    def forward(self, x):
        return self.base(x) + (x @ self.a.t().to(x.dtype)) @ self.b.t().to(x.dtype) * self.scale


class MaskTokenAdapter(nn.Module):
    def __init__(self, enc: Hotel, r: int = 128):
        super().__init__()
        self.enc = frozen(enc)
        self.mask_token = nn.Parameter(torch.zeros(enc.backbone.num_features))
        nn.init.normal_(self.mask_token, std=0.02)
        for blk in enc.backbone.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, r)
            blk.attn.proj = LoRALinear(blk.attn.proj, r)

    def forward(self, x, hidden):
        enc, npt = self.enc, self.enc.npt
        t, rope = enc.embed(x)
        p = torch.where(hidden[..., None], self.mask_token.to(t.dtype), t[:, npt:])
        t = enc.blocks(torch.cat([t[:, :npt], p], 1), rope, 0, len(enc.backbone.blocks))
        return enc.readout(t)


class OcclusionTrained(nn.Module):
    def __init__(self, enc: Hotel):
        super().__init__()
        self.enc = copy.deepcopy(enc).train()
        for p in self.enc.parameters():
            p.requires_grad_(True)

    def forward(self, x, hidden=None):  # never uses the mask
        return self.enc.vector(x)


def n_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
