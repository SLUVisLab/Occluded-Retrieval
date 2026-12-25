"""Q34 shape banks: holes that are not person-shaped (notes/specs/stage3.md, Q34). Training-free test;
nothing here is used for training or for choosing a checkpoint.

(a) `voc_b_objects.npz`: non-person PASCAL VOC 2012 object outlines, only from the images of
    VOC's segmentation `val.txt` (the images VOC-B uses), same instance filter as stage 2's
    `cache_voc` (at least 2,000 pixels, tight box at least 60 px high), no class above 15% of
    the bank. Same format as `Silhouettes` (plus an extra `classes` array), so
    `Silhouettes(path)` loads it and stage 2's `place` sizes it.
(b) Free-form brush strokes from a published generator, not `shapes.brush_mask`: Algorithm 1 of
    J. Yu, Z. Lin, J. Yang, X. Shen, X. Lu, T. Huang, "Free-Form Image Inpainting with Gated
    Convolution" (DeepFill v2), arXiv:1806.03589 (ICCV 2019): a random start point, a random
    number of vertices, each with a random turning angle (reversed on alternate vertices) and a
    random length, one random brush width per stroke, a line segment per vertex with a filled
    circle at the joint, and a random left-right / top-bottom flip at the end. The paper gives
    no numbers for maxVertex, maxLength, maxBrushWidth, maxAngle; the values below are my
    choice for a 224 px frame (see `FF`). The paper's mask has no area control, so strokes
    (new start point, new width, a chain of vertices) are added until the target area is
    reached and the last segment is shortened by bisection to land just above it.
    `FreeFormQueries` draws the target area per query exactly like stage 2's `ValQueries.hole`
    (log-uniform 15% to 45% of the frame, generator seeded by query position).

  python experiments/stage3/shapes_q34.py bank_a    # VOC-B non-person objects -> voc_b_objects.npz
  python experiments/stage3/shapes_q34.py sheets    # masks-only 48-mask grids -> <DATA_ROOT>/stage3/checkin/
  python experiments/stage3/shapes_q34.py area_b    # achieved-area distribution of the free-form bank
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase1_common import HeldOutQueries, splits  # noqa: F401  (sets up sys.path)
from shapes import OUT
from silhouettes import VOC, Silhouettes

VOC_B_OBJECTS = OUT / "voc_b_objects.npz"
CHECKIN = OUT / "checkin"
RES = 224
MIN_PIXELS, MIN_HEIGHT = 2000, 60  # stage 2's cache_voc filter
MAX_CLASS_SHARE = 0.15
VOC_CLASSES = (
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor",
)  # fmt: skip
PERSON = VOC_CLASSES.index("person")
A_LO, A_HI = 0.15, 0.45

# Free-form generator parameters (224 px frame); my choice, the paper gives none.
FF = {
    "max_vertex": 8,  # vertices per stroke: uniform 1..8
    "max_length": 60,  # px, segment length uniform 10..60
    "min_width": 10,  # px, brush width uniform 10..30, one per stroke
    "max_width": 30,
    "max_angle": 4.0,  # rad, turning angle uniform 0.01..4.0; 2 pi - angle on alternate vertices
}


# ---------------------------------------------------------------- (a) VOC-B non-person objects


def cache_objects(seed: int = 0) -> None:
    """VOC val.txt non-person instances -> voc_b_objects.npz (see module docstring)."""
    from PIL import Image

    val = set((VOC / "ImageSets" / "Segmentation" / "val.txt").read_text().split())
    train = set((VOC / "ImageSets" / "Segmentation" / "train.txt").read_text().split())
    assert val and not val & train
    masks, ids, cls_of = [], [], []
    for stem in sorted(val):
        f = VOC / "SegmentationObject" / f"{stem}.png"
        obj = np.asarray(Image.open(f))
        cls = np.asarray(Image.open(VOC / "SegmentationClass" / f.name))
        for k in np.unique(obj):
            if k in (0, 255):
                continue
            a = obj == k
            c = int(np.bincount(cls[a]).argmax())
            if c in (0, PERSON, 255) or a.sum() < MIN_PIXELS:
                continue
            ys, xs = np.nonzero(a)
            a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            if a.shape[0] < MIN_HEIGHT:
                continue
            masks.append(a)
            ids.append(f"{stem}:{k}")
            cls_of.append(c)
    cls_of = np.array(cls_of)
    counts = np.bincount(cls_of, minlength=len(VOC_CLASSES))
    keep = _cap_classes(cls_of, np.random.default_rng(seed))
    print("instances passing the filter, per class:")
    for c in np.flatnonzero(counts):
        print(
            f"  {VOC_CLASSES[c]:<12}{counts[c]:4d} -> kept {int((cls_of[keep] == c).sum()):4d}"
        )
    shapes = np.array([masks[i].shape for i in keep])
    bits = np.concatenate([masks[i].ravel() for i in keep])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        VOC_B_OBJECTS,
        ids=np.array([ids[i] for i in keep]),
        shapes=shapes,
        bits=bits,
        classes=np.array([VOC_CLASSES[cls_of[i]] for i in keep]),
    )
    n = len(keep)
    share = np.bincount(cls_of[keep]).max() / n
    print(
        f"{n} outlines from {len({ids[i].split(':')[0] for i in keep})} val images, largest "
        f"class share {100 * share:.1f}% -> {VOC_B_OBJECTS}"
    )
    assert share <= MAX_CLASS_SHARE + 1e-9


def _cap_classes(cls: np.ndarray, rng) -> np.ndarray:
    """Indices (sorted) of a random subsample with no class above MAX_CLASS_SHARE of the result:
    the largest per-class cap c with min(n_k, c) / sum_j min(n_j, c) <= the share for every k."""
    counts = np.bincount(cls)
    counts = counts[counts > 0]
    for cap in range(int(counts.max()), 0, -1):
        kept = np.minimum(counts, cap)
        if kept.max() / kept.sum() <= MAX_CLASS_SHARE:
            break
    keep = []
    for k in np.unique(cls):
        idx = np.flatnonzero(cls == k)
        keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    return np.sort(np.concatenate(keep))


# ---------------------------------------------------------------- (b) DeepFill v2 free-form strokes


def _segment(m: np.ndarray, p0, p1, width: int) -> None:
    import cv2

    cv2.line(m, (round(p0[0]), round(p0[1])), (round(p1[0]), round(p1[1])), 1, width)
    cv2.circle(m, (round(p1[0]), round(p1[1])), width // 2, 1, -1)  # smooth joint


def free_form_mask(
    H: int, W: int, area_frac: float, rng, params: dict = FF
) -> np.ndarray:
    """HxW bool mask from DeepFill v2's Algorithm 1 (arXiv:1806.03589), with strokes added until
    at least area_frac of the frame is covered; the last segment is shortened by bisection so the
    area lands just above the target. Vertices may leave the frame (as in the original)."""
    target = area_frac * H * W
    m = np.zeros((H, W), np.uint8)
    for _ in range(2000):  # strokes; far more than any target needs
        x, y = rng.uniform(0, W), rng.uniform(0, H)  # start point
        width = int(rng.integers(params["min_width"], params["max_width"] + 1))
        for i in range(int(rng.integers(1, params["max_vertex"] + 1))):
            ang = 0.01 + rng.uniform(0, params["max_angle"])
            if i % 2 == 0:
                ang = 2 * np.pi - ang  # reverse mode
            ln = rng.uniform(10, params["max_length"])
            p0 = np.array([x, y])
            p1 = p0 + ln * np.array([np.sin(ang), np.cos(ang)])
            t = m.copy()
            _segment(t, p0, p1, width)
            if np.count_nonzero(t) >= target:
                lo, hi = 0.0, 1.0
                for _ in range(8):
                    mid = (lo + hi) / 2
                    t = m.copy()
                    _segment(t, p0, p0 + mid * (p1 - p0), width)
                    lo, hi = (lo, mid) if np.count_nonzero(t) >= target else (mid, hi)
                t = m.copy()
                _segment(t, p0, p0 + hi * (p1 - p0), width)
                m = t
                if rng.random() < 0.5:
                    m = m[:, ::-1]
                if rng.random() < 0.5:
                    m = m[::-1]
                return m.astype(bool)
            m = t
            x, y = p1
    raise RuntimeError("free_form_mask: target area not reached")


class FreeFormQueries(HeldOutQueries):
    """Held-out queries (stage 2's photos and gallery) whose fixed hole is a free-form mask of
    log-uniform 15% to 45% of the frame, generator seeded by query position (as ValQueries.hole)."""

    def __init__(self, paths, fill_name: str, seed: int = 12345):
        super().__init__(paths, Silhouettes(VOC_B_OBJECTS), fill_name, seed=seed)

    def hole(self, i):
        rng = np.random.default_rng([self.seed, i])
        area = float(np.exp(rng.uniform(np.log(A_LO), np.log(A_HI))))
        return free_form_mask(RES, RES, area, rng)


def objects_queries(paths, fill_name: str):
    """Held-out queries with a bank-(a) hole."""
    return HeldOutQueries(paths, Silhouettes(VOC_B_OBJECTS), fill_name)


def _holes(kind: str, n: int, seed: int = 12345) -> list[np.ndarray]:
    paths = [None] * n
    ds = (
        FreeFormQueries(paths, "mean", seed)
        if kind == "b"
        else objects_queries(paths, "mean")
    )
    return [ds.hole(i) for i in range(n)]


# ---------------------------------------------------------------- sheets, stats


def sheets(n: int = 48, cols: int = 8) -> None:
    """Masks-only PNG grids (no photos) of the first n held-out holes of each bank."""
    from PIL import Image

    CHECKIN.mkdir(parents=True, exist_ok=True)
    for kind, name in (("a", "voc_b_objects"), ("b", "freeform_deepfill")):
        holes = _holes(kind, n)
        rows = -(-n // cols)
        pad = 4
        sheet = np.full(
            (rows * (RES + pad) + pad, cols * (RES + pad) + pad), 128, np.uint8
        )
        for i, h in enumerate(holes):
            r, c = divmod(i, cols)
            y, x = pad + r * (RES + pad), pad + c * (RES + pad)
            sheet[y : y + RES, x : x + RES] = np.where(h, 255, 0)
        out = CHECKIN / f"q34_masks_{name}.png"
        Image.fromarray(sheet).save(out)
        areas = [h.mean() for h in holes]
        print(
            f"{out}  ({n} masks, area {100 * min(areas):.1f}%..{100 * max(areas):.1f}%)"
        )


def area_b(n: int = 500) -> None:
    holes = _holes("b", n)
    a = np.array([h.mean() for h in holes])
    print(
        f"free-form bank, {n} held-out queries: area % p10/median/p90 "
        f"{np.percentile(a, 10) * 100:.1f} / {np.median(a) * 100:.1f} / {np.percentile(a, 90) * 100:.1f}, "
        f"min {a.min() * 100:.1f}, max {a.max() * 100:.1f}"
    )
    rng = np.random.default_rng(1)
    t = np.exp(rng.uniform(np.log(A_LO), np.log(A_HI), 500))
    got = np.array([free_form_mask(RES, RES, x, rng).mean() for x in t])
    print(
        f"overshoot over target, percentage points: median {np.median(got - t) * 100:.2f}, "
        f"max {(got - t).max() * 100:.2f}, min {(got - t).min() * 100:.2f}"
    )
    print(f"generator parameters: {FF}")
    ao = np.array([h.mean() for h in _holes("a", n)])
    print(
        f"objects bank, {n} held-out queries: area % p10/median/p90 "
        f"{np.percentile(ao, 10) * 100:.1f} / {np.median(ao) * 100:.1f} / {np.percentile(ao, 90) * 100:.1f}"
    )


if __name__ == "__main__":
    cmd = sys.argv[1:] or [""]
    if cmd[0] == "bank_a":
        cache_objects()
    elif cmd[0] == "sheets":
        sheets()
    elif cmd[0] == "area_b":
        area_b()
    else:
        raise SystemExit(__doc__)
