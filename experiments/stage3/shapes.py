"""Stage-3 occlusion shapes: COCO objects, brush strokes, rectangles, VOC-A / VOC-B, and the mixer.

The training shapes of notes/specs/stage3.md (Q12, Q13). Every source plugs into the stage-2
area-based placement: each hole covers a log-uniform 0.5% to 50% of the frame, with 10% of photos
getting none and 10% two holes, flips, and at least half of an object inside the frame.

- `people`: the 6,485 Hotels-50K training silhouettes (stage 2's bank)
- `coco`: COCO 2017 train non-person instance masks (stand-in for the app's Select tool)
- `brush`: free-form strokes in the style of LaMa / DeepFill v2 (the app's Brush tool)
- `rect`: axis-aligned rectangles with a random aspect ratio (random-erasing baseline)

  python experiments/stage3/shapes.py cache_coco   # COCO train instances -> coco_objects.npz
  python experiments/stage3/shapes.py voc_split    # VOC person outlines -> VOC-A / VOC-B banks
  python experiments/stage3/shapes.py stats        # area / source distributions, 10,000 samples

Outputs go under <DATA_ROOT>/stage3/ (gitignored).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "stage2"))
from local_paths import DATA_ROOT, local_path
from silhouettes import VOC, VOC_CACHE, Silhouettes, place

OUT = DATA_ROOT / "stage3"
COCO_CACHE = OUT / "coco_objects.npz"
VOC_A = OUT / "voc_a.npz"
VOC_B = OUT / "voc_b.npz"

AMIN, AMAX = 0.005, 0.50
MIN_PIXELS, MIN_SHORT = 2000, 40  # COCO instance filter
MAX_BANK, MAX_CLASS_SHARE = 30_000, 0.10
MAX_SIDE = 256  # cached masks are shrunk to at most this on the long side
MIXES = {
    "mixed": {"people": 0.4, "coco": 0.3, "brush": 0.3},
    "people": {"people": 1.0},
    "rect": {"rect": 1.0},
    "coco": {"coco": 1.0},
    "brush": {"brush": 1.0},
}
FILLS = ("mean", "white", "black", "colour", "noise")


# ---------------------------------------------------------------- COCO object bank


def _rasterise(polys: list[list[float]]) -> np.ndarray | None:
    """Tight-cropped bool mask of one COCO polygon instance (no pycocotools needed)."""
    from PIL import Image, ImageDraw

    pts = np.concatenate([np.asarray(p, float).reshape(-1, 2) for p in polys])
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if w < 2 or h < 2:
        return None
    im = Image.new("1", (int(w), int(h)), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        q = np.asarray(p, float).reshape(-1, 2) - (x0, y0)
        if len(q) >= 3:
            d.polygon([tuple(v) for v in q], fill=1)
    a = np.asarray(im, bool)
    ys, xs = np.nonzero(a)
    if not len(ys):
        return None
    return a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _shrink(a: np.ndarray) -> np.ndarray:
    s = MAX_SIDE / max(a.shape)
    if s >= 1:
        return a
    h, w = max(2, round(a.shape[0] * s)), max(2, round(a.shape[1] * s))
    ys = ((np.arange(h) + 0.5) * a.shape[0] / h).astype(int)
    xs = ((np.arange(w) + 0.5) * a.shape[1] / w).astype(int)
    return a[ys][:, xs]


def balanced_sample(cls: np.ndarray, total: int, max_share: float, rng) -> np.ndarray:
    """Indices of at most `total` items with no class above max_share of the result: a per-class
    cap c (found by bisection) takes min(n_k, c) items of each class, uniformly at random."""
    classes, counts = np.unique(cls, return_counts=True)
    cap_hi = int(total * max_share)
    lo, hi = 1, cap_hi
    while lo < hi:  # largest cap whose total stays within `total`
        mid = (lo + hi + 1) // 2
        if np.minimum(counts, mid).sum() <= total:
            lo = mid
        else:
            hi = mid - 1
    cap = lo
    keep = []
    for k in classes:
        idx = np.flatnonzero(cls == k)
        keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    return np.sort(np.concatenate(keep))


def cache_coco(seed: int = 0) -> None:
    import json

    root = local_path("COCO_DIR")
    print("reading COCO train instances ...", flush=True)
    with open(root / "annotations" / "instances_train2017.json") as f:
        d = json.load(f)
    names = {c["id"]: c["name"] for c in d["categories"]}
    cand = []
    total_nonperson = 0
    for a in d["annotations"]:
        if (
            a["iscrowd"]
            or not isinstance(a["segmentation"], list)
            or a["category_id"] == 1
        ):
            continue
        total_nonperson += 1
        bw, bh = a["bbox"][2], a["bbox"][3]
        if a["area"] >= MIN_PIXELS and min(bw, bh) >= MIN_SHORT:
            cand.append(a)
    del d
    print(
        f"{total_nonperson} non-person polygon instances, {len(cand)} pass the size filter"
    )
    rng = np.random.default_rng(seed)
    cls = np.array([a["category_id"] for a in cand])
    keep = balanced_sample(cls, MAX_BANK, MAX_CLASS_SHARE, rng)
    shapes, packed, ids, cids = [], [], [], []
    for n, i in enumerate(keep):
        a = cand[i]
        m = _rasterise(a["segmentation"])
        if m is None or m.sum() < 100:
            continue
        m = _shrink(m)
        shapes.append(m.shape)
        packed.append(np.packbits(m.ravel()))
        ids.append(a["id"])
        cids.append(a["category_id"])
        if n % 5000 == 0:
            print(" ", n, len(keep), flush=True)
    sizes = np.array([len(p) for p in packed])
    OUT.mkdir(parents=True, exist_ok=True)
    cids = np.array(cids)
    uniq = np.unique(cids)
    np.savez_compressed(
        COCO_CACHE,
        ann_ids=np.array(ids),
        shapes=np.array(shapes),
        offsets=np.concatenate([[0], np.cumsum(sizes)]),
        packed=np.concatenate(packed),
        class_ids=cids,
        class_names=np.array([names[u] for u in uniq]),
        class_index=np.searchsorted(uniq, cids),
    )
    print(f"cached {len(ids)} COCO object masks of {len(uniq)} classes -> {COCO_CACHE}")


SMOOTH_SIGMA = 0.04  # of the mask's short side


def smooth_blob(m: np.ndarray, sigma_frac: float = SMOOTH_SIGMA) -> np.ndarray:
    """Gaussian blur (sigma = sigma_frac of the tight box's short side) and threshold at 0.5,
    then re-crop: a blob without the object's fine detail. The blur is relative to the mask,
    so it is the same after any later scaling; `place` scales by the smoothed mask's own
    fill share, so area targeting stays right. If thin parts would vanish (under half the
    area left) the blur is halved, down to the raw mask."""
    import cv2

    short = min(m.shape)
    for k in (1.0, 0.5, 0.25):
        sig = sigma_frac * short * k
        pad = int(3 * sig) + 1
        f = cv2.GaussianBlur(
            np.pad(m, pad).astype(np.float32),
            (0, 0),
            sig,
            borderType=cv2.BORDER_CONSTANT,
        )
        b = f > 0.5
        if b.sum() >= 0.5 * m.sum():
            ys, xs = np.nonzero(b)
            return b[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return m


class PackedBank:
    """Masks stored bit-packed (cache_coco format); unpacked on access."""

    def __init__(self, path: Path = COCO_CACHE):
        z = np.load(path)
        self.shapes = z["shapes"]
        self.offsets = z["offsets"]
        self.packed = z["packed"]
        self.class_index = z["class_index"]
        self.class_names = [str(s) for s in z["class_names"]]

    def __len__(self) -> int:
        return len(self.shapes)

    def __getitem__(self, i: int) -> np.ndarray:
        h, w = self.shapes[i]
        raw = self.packed[self.offsets[i] : self.offsets[i + 1]]
        return np.unpackbits(raw, count=int(h) * int(w)).reshape(h, w).astype(bool)

    def class_of(self, i: int) -> str:
        return self.class_names[self.class_index[i]]

    def blob(self, i: int) -> np.ndarray:
        """Mask i smudged into a blob (see smooth_blob)."""
        return smooth_blob(self[i])


# ---------------------------------------------------------------- brush strokes and rectangles


def _stroke(m: np.ndarray, p0, p1, width: int) -> None:
    import cv2

    cv2.line(m, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 1, width)
    cv2.circle(m, (int(p1[0]), int(p1[1])), width // 2, 1, -1)


def _brush(H: int, W: int, area_frac: float, rng) -> tuple[np.ndarray, list[int], bool]:
    """(mask, stroke widths in px, thin?) for brush_mask."""
    import cv2

    target = area_frac * H * W
    m = np.zeros((H, W), np.uint8)
    side = min(H, W)
    minw = max(3, round(0.03 * side))  # about 7 px at 224
    scale = np.sqrt(target)
    thin = target < 0.08 * H * W and rng.random() < 0.25
    widths: list[int] = []

    def walk(x, y, width, n_seg, len_lo, len_hi):
        """Add a random walk of segments to m; True once the target is reached (the last
        segment is shortened by bisection so the area lands just above it)."""
        nonlocal m
        ang = rng.uniform(0, 2 * np.pi)
        widths.append(width)
        for _ in range(n_seg):
            ang += rng.uniform(-1.2, 1.2)
            ln = rng.uniform(len_lo, len_hi)
            p0 = np.array([x, y])
            p1 = np.array(
                [
                    np.clip(x + ln * np.cos(ang), -0.05 * W, 1.05 * W),
                    np.clip(y + ln * np.sin(ang), -0.05 * H, 1.05 * H),
                ]
            )
            t = m.copy()
            _stroke(t, p0, p1, width)
            if np.count_nonzero(t) >= target:
                lo, hi = 0.0, 1.0
                for _ in range(7):
                    mid = (lo + hi) / 2
                    t = m.copy()
                    _stroke(t, p0, p0 + mid * (p1 - p0), width)
                    lo, hi = (lo, mid) if np.count_nonzero(t) >= target else (mid, hi)
                t = m.copy()
                _stroke(t, p0, p0 + hi * (p1 - p0), width)
                m = t
                return True
            m = t
            x, y = p1
        return False

    if thin:  # one thin stroke, still at or above the minimum width
        width = int(minw * rng.uniform(1.0, 1.5))
        done = walk(
            rng.uniform(0, W), rng.uniform(0, H), width, 60, 0.12 * side, 0.45 * side
        )
    else:  # several thick overlapping strokes that fill a region
        base = float(np.clip(scale * rng.uniform(0.2, 0.45), minw, 0.30 * side))
        cx, cy = rng.uniform(0.1 * W, 0.9 * W), rng.uniform(0.1 * H, 0.9 * H)
        spread = max(0.2 * scale, minw)
        done = False
        for _ in range(40):
            x = float(np.clip(cx + rng.normal(0, spread), 0, W))
            y = float(np.clip(cy + rng.normal(0, spread), 0, H))
            width = max(minw, int(base * rng.uniform(0.7, 1.3)))
            seg = max(0.4 * scale, 1.5 * width)
            if walk(x, y, width, int(rng.integers(1, 4)), 0.4 * seg, 1.2 * seg):
                done = True
                break
    if not done:  # strokes left the frame, or heavy overlap: dilate until the target
        for k in range(1, 60):
            if np.count_nonzero(m) >= target:
                break
            m = cv2.dilate(
                m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
            )
    return m.astype(bool), widths, bool(thin)


def brush_mask(H: int, W: int, area_frac: float, rng) -> np.ndarray:
    """Free-form brush mask (HxW bool) of about area_frac of the frame, as the app's Brush
    paints over a person: mostly several thick overlapping strokes that fill a blob-like
    region (stroke width at least 3% of the short side), about 1 in 4 small holes a single
    thinner stroke (at least the same minimum width). The last segment is shortened by
    bisection, so the realised area lands just above the target."""
    return _brush(H, W, area_frac, rng)[0]


def rect_mask(
    H: int, W: int, area_frac: float, rng, amax_ratio: float = 3.0
) -> np.ndarray:
    """Axis-aligned rectangle of area_frac of the frame, aspect (w/h) log-uniform in
    [1/amax_ratio, amax_ratio], fully inside the frame."""
    ar = float(np.exp(rng.uniform(-np.log(amax_ratio), np.log(amax_ratio))))
    area = area_frac * H * W
    h = np.sqrt(area / ar)
    w = area / h
    if h > H:
        h, w = H, area / H
    if w > W:
        w, h = W, area / W
    h, w = max(1, round(h)), max(1, round(w))
    y0 = int(rng.integers(0, H - h + 1))
    x0 = int(rng.integers(0, W - w + 1))
    m = np.zeros((H, W), bool)
    m[y0 : y0 + h, x0 : x0 + w] = True
    return m


# ---------------------------------------------------------------- mixer


@dataclass
class Part:
    source: str  # people | coco | brush | rect
    target: float  # the area fraction asked for
    area: float  # the area fraction that landed in the frame
    cls: str = ""  # COCO class name


@dataclass
class Sample:
    hole: np.ndarray
    parts: list[Part] = field(default_factory=list)


class ShapeSampler:
    """Per photo: 10% no hole, 10% two, else one (stage 2); per hole a source drawn from `mix`
    (a mode name of MIXES or a {source: weight} dict), an area log-uniform in [amin, amax],
    placed by stage 2's `place` (objects) or drawn directly (brush, rect)."""

    def __init__(
        self,
        mix="mixed",
        people: Silhouettes | None = None,
        coco: PackedBank | None = None,
        amin=AMIN,
        amax=AMAX,
        p_none=0.10,
        p_two=0.10,
    ):
        self.mix = MIXES[mix] if isinstance(mix, str) else dict(mix)
        self.sources = list(self.mix)
        self.probs = np.array([self.mix[s] for s in self.sources], float)
        self.probs /= self.probs.sum()
        self.people = (
            people
            if people is not None
            else (Silhouettes() if "people" in self.mix else None)
        )
        self.coco = (
            coco if coco is not None else (PackedBank() if "coco" in self.mix else None)
        )
        self.amin, self.amax, self.p_none, self.p_two = amin, amax, p_none, p_two

    def one(
        self, H: int, W: int, rng, source: str | None = None, area: float | None = None
    ):
        """(hole, Part) for one hole; source and area are drawn unless given."""
        src = source or self.sources[rng.choice(len(self.sources), p=self.probs)]
        a = (
            area
            if area is not None
            else float(np.exp(rng.uniform(np.log(self.amin), np.log(self.amax))))
        )
        cls = ""
        if src == "people":
            hole = place(
                self.people.masks[rng.integers(len(self.people))], H, W, a, rng
            )
        elif src == "coco":
            i = int(rng.integers(len(self.coco)))
            cls = self.coco.class_of(i)
            hole = place(self.coco.blob(i), H, W, a, rng)
        elif src == "brush":
            hole = brush_mask(H, W, a, rng)
        elif src == "rect":
            hole = rect_mask(H, W, a, rng)
        else:
            raise ValueError(src)
        return hole, Part(src, a, float(hole.mean()), cls)

    def __call__(self, H: int, W: int, rng) -> Sample:
        r = rng.random()
        n = 0 if r < self.p_none else (2 if r < self.p_none + self.p_two else 1)
        s = Sample(np.zeros((H, W), bool))
        for _ in range(n):
            hole, part = self.one(H, W, rng)
            s.hole |= hole
            s.parts.append(part)
        return s


def fill(img: np.ndarray, hole: np.ndarray, rng, fills=FILLS) -> tuple[np.ndarray, str]:
    """Fill the hole of img (HxWx3 uint8) with one entry of `fills`, chosen uniformly:
    "white", "black", "colour" (one random colour), "noise" (random pixels), "mean" (the
    mean colour of the photo's visible pixels), or "#rrggbb". Returns (image, name used)."""
    out = img.copy()
    name = fills[rng.integers(len(fills))]
    n = int(hole.sum())
    if name == "white":
        out[hole] = 255
    elif name == "black":
        out[hole] = 0
    elif name == "colour":
        out[hole] = rng.integers(0, 256, 3, dtype=np.uint8)
    elif name == "noise":
        out[hole] = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    elif name == "mean":
        vis = img[~hole] if not hole.all() else img.reshape(-1, 3)
        out[hole] = vis.mean(0).astype(np.uint8)
    elif name.startswith("#") and len(name) == 7:
        out[hole] = [int(name[i : i + 2], 16) for i in (1, 3, 5)]
    else:
        raise ValueError(name)
    return out, name


# ---------------------------------------------------------------- VOC-A / VOC-B


def voc_split() -> None:
    """Split the cached VOC person outlines by VOC 2012's own segmentation train / val lists."""
    z = np.load(VOC_CACHE)
    ids = z["ids"]
    shapes = z["shapes"]
    n = shapes.prod(1)
    ends = np.cumsum(n)
    bits = z["bits"]
    stems = np.array([str(i).split(":")[0] for i in ids])
    lists = {
        "a": set(
            (VOC / "ImageSets" / "Segmentation" / "train.txt").read_text().split()
        ),
        "b": set((VOC / "ImageSets" / "Segmentation" / "val.txt").read_text().split()),
    }
    assert not lists["a"] & lists["b"]
    OUT.mkdir(parents=True, exist_ok=True)
    for key, path in (("a", VOC_A), ("b", VOC_B)):
        sel = np.flatnonzero(np.array([s in lists[key] for s in stems]))
        flat = np.concatenate([bits[ends[i] - n[i] : ends[i]] for i in sel])
        np.savez_compressed(path, ids=ids[sel], shapes=shapes[sel], bits=flat)
        print(
            f"VOC-{key.upper()}: {len(sel)} outlines from {len(set(stems[sel]))} images -> {path}"
        )
    assert not set(stems[np.isin(stems, list(lists["a"]))]) & set(
        stems[np.isin(stems, list(lists["b"]))]
    )
    left = [s for s in set(stems) if s not in lists["a"] and s not in lists["b"]]
    print(
        f"{len(ids)} outlines in the stage-2 cache; in neither list: {len(left)} images"
    )


# ---------------------------------------------------------------- stats


def stats(n: int = 10_000, size: int = 224) -> None:
    rng = np.random.default_rng(0)
    for mix in ("mixed", "people", "rect"):
        s = ShapeSampler(mix)
        n_holes, src, areas, per_src = [], {}, [], {}
        for _ in range(n):
            smp = s(size, size, rng)
            n_holes.append(len(smp.parts))
            for p in smp.parts:
                src[p.source] = src.get(p.source, 0) + 1
                per_src.setdefault(p.source, []).append(p.area)
                areas.append(p.area)
        tot = sum(src.values())
        pct = lambda a: [
            round(100 * float(np.percentile(a, q)), 1) for q in (1, 10, 50, 90, 99)
        ]
        print(
            f"== mix {mix}: {n} photos, holes/photo 0:{n_holes.count(0)} 1:{n_holes.count(1)} 2:{n_holes.count(2)}"
        )
        print("  source share:", {k: round(v / tot, 3) for k, v in src.items()})
        print("  in-frame area % (p1/10/50/90/99), all:", pct(areas))
        for k, v in per_src.items():
            print(
                f"    {k:7s} n={len(v):5d} area % p1/10/50/90/99:",
                pct(v),
                "min/max %:",
                round(100 * min(v), 2),
                round(100 * max(v), 1),
            )
    r = np.random.default_rng(1)
    w, thin, ratio = [], [], []
    for _ in range(n):
        a = float(np.exp(r.uniform(np.log(AMIN), np.log(AMAX))))
        m, ws, t = _brush(size, size, a, r)
        w += ws
        thin.append(t)
        ratio.append(m.mean() / a)
    print(
        f"brush ({n} draws, {size}px): stroke width px min/p10/50/90/max "
        f"{[int(np.percentile(w, q)) for q in (0, 10, 50, 90, 100)]}, "
        f"thin single strokes {100 * np.mean(thin):.1f}%, "
        f"realised/target median {np.median(ratio):.2f}, p99 {np.percentile(ratio, 99):.2f}"
    )
    if COCO_CACHE.exists():
        b = PackedBank()
        keep = [
            smooth_blob(b[i]).sum() / b[i].sum() for i in r.integers(len(b), size=2000)
        ]
        print(
            f"COCO smoothing: area kept median {np.median(keep):.2f}, "
            f"p1 {np.percentile(keep, 1):.2f}, p99 {np.percentile(keep, 99):.2f}"
        )
        c = np.bincount(b.class_index, minlength=len(b.class_names))
        top = np.argsort(-c)[:5]
        print(
            f"COCO bank: {len(b)} masks, {len(b.class_names)} classes, largest share "
            f"{c.max() / len(b):.3f}, top: {[(b.class_names[i], int(c[i])) for i in top]}, "
            f"smallest class: {int(c[c > 0].min())}"
        )


if __name__ == "__main__":
    cmd = sys.argv[1:] or [""]
    if cmd[0] == "cache_coco":
        cache_coco()
    elif cmd[0] == "voc_split":
        voc_split()
    elif cmd[0] == "stats":
        stats()
    else:
        raise SystemExit(__doc__)
