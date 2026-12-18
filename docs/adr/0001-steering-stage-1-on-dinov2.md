# Steering stage 1 runs on plain DINOv2, not the hotel-trained DINOv3

The baselines use a hotel-trained DINOv3-B, but SteerViT's adapter weights exist only for DINOv2 (and MAE and SigLIP), not DINOv3. Training our own DINOv3 adapter is estimated at about 84 H100 GPU-hours, far more on the lab's RTX 2080 Ti cards. So the first steering study uses SteerViT's released, research-only DINOv2 ViT-B/14 adapter to answer the cheaper question first: does a prompt move [CLS] attention off the occluded region at all? Its retrieval numbers are not comparable with the hotel-trained baselines, and a TraffickCam deployment would need SteerViT's commercial adapter or our own.

**Status:** accepted, 2026-12-18. Stage 1 on DINOv2 still holds (no DINOv3 adapter has been released). Updated the same day: stage 2 is now a mask-conditioned adapter, see [ADR 0002](0002-stage-2-adapter-conditioned-on-the-mask.md); and the cost argument has weakened, because gpu3's A100s replace the 2080 Tis.

## Consequences

- Stage 1 compares steering against plain DINOv2 on the same queries, not against the hotel-trained DINOv3 numbers.
- Stage 2 (our own adapter on the hotel-trained DINOv3, now mask-conditioned per ADR 0002) is only started if stage 1 passes the gate in `notes/specs/steervit-stage1.md`.
