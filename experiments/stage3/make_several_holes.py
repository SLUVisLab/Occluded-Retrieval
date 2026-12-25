"""Several holes, the masks (notes/specs/stage3.md, Q53, Q55): dev queries whose hidden area is split into 1, 2
or 3 separate holes. CPU, no metric. Scored by eval_several_holes.py.

  python experiments/stage3/make_several_holes.py              # every dev query, medium and high
  python experiments/stage3/make_several_holes.py --limit 20 --out several_holes_smoke

Everything is done in the encoder's view: the 224 x 224 centre crop of the resized photo.
Silhouette: the part of the query's own (dilated) hole that is in that view, as one shape. A hole with several
connected regions is kept whole, with its regions at their distances, and is marked `multi`.
k holes: k equal copies of the silhouette, each side about 1 / sqrt(k) of the original's. Of the whole-pixel sizes
within 2 px of that, the one that keeps the proportions best while the total area is at most TOL / 2 off the
original's; if there is none, the one with the closest area, dropped if more than TOL off. Copies are not flipped
or turned. k = 1 is the silhouette itself, pixel for pixel.
Placement: every copy fully inside the view, at least GAP visible pixels between any two copies along x or
along y, so no 16 px patch touches two of them. Positions are drawn uniformly and independently for all copies
at once, and the first draw that keeps the gaps is used: every allowed arrangement is equally likely. If TRIES
draws find nothing, `place_tight` goes through all arrangements and draws one of them, so "no room" means that
none exists. The generator is seeded by (SEED, photo id, level, k).
A query that fails for one k is dropped from every set of that level.
The mask is then written at the photo's own size, so it is painted and resized like the original dev hole
query; reading it back through the eval transform must give the same 224 px mask.

To add a set with other shapes (one person and one object): add its name to SETS and its shapes to `shapes_of`.
`place_apart` takes any list of shapes (without the exact search, which is for equal copies only).

Writes <DATA_ROOT>/stage3/probes/<--out>/: holes/<level>_<set>/<id>.png, holes.csv (one row per query, level
and set), masks.json (the facts printed here), sheet_<level>.png (masks only, no photos).
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
from phase1_common import DEV, OUT, RES, SEED, hidden_patches
from PIL import Image

from hotel_encoder_dev import MASK_T  # after phase1_common, which sets up sys.path
from silhouettes import resize_nearest

SETS = {"medium": ("k1", "k2", "k3"), "high": ("k1", "k3")}
GAP = 16  # visible pixels between two copies, at 224 px
TOL = 0.01  # largest allowed |area - original area| / original area
TRIES = 2_000_000
BIG = 0.005  # a region counts as "big" from this share of the view (as in the hole counts behind Q53)


# ---------------------------------------------------------------- the encoder's view
def view_index(H: int, W: int):
    """For each row and column of an HxW photo: its row / column in the 224 px view, -1 outside the view
    (torchvision's Resize(224) + CenterCrop(224), nearest)."""
    short = min(H, W)
    assert short >= RES, (H, W)
    out = []
    for n in (H, W):
        m = RES if n == short else int(RES * n / short)
        i = ((np.arange(n) + 0.5) * m / n).astype(int) - int(round((m - RES) / 2.0))
        out.append(np.where((i >= 0) & (i < RES), i, -1))
    return out


def view(hole: np.ndarray) -> np.ndarray:
    """HxW hole -> the 224 px hole the encoder's patches see."""
    return np.asarray(MASK_T(Image.fromarray(hole.astype(np.uint8) * 255))) > 127


def to_photo(hole224: np.ndarray, H: int, W: int) -> np.ndarray:
    """The HxW hole whose view is hole224."""
    ys, xs = view_index(H, W)
    full = hole224[ys][:, xs]
    full[ys < 0] = False
    full[:, xs < 0] = False
    assert (view(full) == hole224).all(), (
        "the hole changes on the way through the eval transform"
    )
    return full


def tight(a: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(a)
    return a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


# ---------------------------------------------------------------- shapes
def shrink(sil: np.ndarray, fine: np.ndarray, k: int) -> np.ndarray:
    """`sil` (224 px scale) at 1 / k of its area. Sampled from `fine`, the same shape at the photo's scale."""
    target = sil.sum() / k
    h0, w0 = (n / np.sqrt(k) for n in sil.shape)
    best = None
    for h in range(max(1, round(h0) - 2), round(h0) + 3):
        for w in range(max(1, round(w0) - 2), round(w0) + 3):
            a = resize_nearest(fine, h, w)
            off = abs(int(a.sum()) - target) / target
            stretch = abs(np.log((h / h0) / (w / w0)))  # change of the aspect ratio
            key = (0, stretch, off) if off <= TOL / 2 else (1, off, stretch)
            if best is None or key < best[0]:
                best = (key, a)
    return best[1]


def shapes_of(name: str, sil: np.ndarray, fine: np.ndarray) -> list[np.ndarray]:
    """The shapes of one set, together as large as `sil`."""
    k = int(name[1:])
    return [sil] if k == 1 else [shrink(sil, fine, k)] * k


# ---------------------------------------------------------------- placement
def clash(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(2 RES + 1)^2 bool table over the offset (corner of b minus corner of a) + RES: True if b would come
    within GAP pixels of a."""
    grown = cv2.dilate(
        np.pad(a, GAP).astype(np.uint8), np.ones((2 * GAP + 1, 2 * GAP + 1), np.uint8)
    )
    size = [p + q for p, q in zip(grown.shape, b.shape)]
    f = np.fft.rfft2(grown, size) * np.conj(np.fft.rfft2(b.astype(np.uint8), size))
    corr = np.fft.irfft2(f, size)  # [d mod size] = overlap of grown with b shifted by d
    ok = [
        np.arange(-b.shape[i] + 1, grown.shape[i]) for i in (0, 1)
    ]  # any other offset: apart
    ok = [d[np.abs(d - GAP) <= RES] for d in ok]
    out = np.zeros((2 * RES + 1, 2 * RES + 1), bool)
    out[np.ix_(ok[0] - GAP + RES, ok[1] - GAP + RES)] = (
        corr[np.ix_(ok[0] % size[0], ok[1] % size[1])] > 0.5
    )
    return out


def place_tight(shape: np.ndarray, rng):
    """Corners of three copies of `shape`, or None if they cannot be placed. Any arrangement can be moved up until
    its top copy is at y = 0, so those with copy 1 at (0, x) are counted for every x, one is drawn, and it is
    moved down at random (accepted in proportion to its room to move, so that arrangements stay about equally
    likely)."""
    ry, rx = (RES - n + 1 for n in shape.shape)
    # free[d + (ry - 1, rx - 1)]: may a copy sit at offset d from another one?
    free = ~clash(shape, shape)[RES - ry + 1 : RES + ry, RES - rx + 1 : RES + rx]
    size = (3 * ry, 3 * rx)
    f = np.fft.rfft2(free, size)

    def seen_from(y, x):
        """Corners that keep the gap to a copy at (y, x)."""
        return free[ry - 1 - y : 2 * ry - 1 - y, rx - 1 - x : 2 * rx - 1 - x]

    def ways(x):
        """For each corner of copy 3: the allowed corners of copy 2, with copy 1 at (0, x)."""
        v = seen_from(0, x)
        n = np.fft.irfft2(np.fft.rfft2(v, size) * f, size)[
            ry - 1 : 2 * ry - 1, rx - 1 : 2 * rx - 1
        ]
        return np.rint(n) * v

    total = np.array([ways(x).sum() for x in range(rx)])
    if not total.any():
        return None
    while True:
        x = rng.choice(rx, p=total / total.sum())
        w = ways(x).ravel()
        c = divmod(int(rng.choice(w.size, p=w / w.sum())), rx)
        both = np.argwhere(seen_from(0, x) & seen_from(*c))
        p = np.array([(0, x), both[rng.integers(len(both))], c])
        spare = ry - p[:, 0].max()
        if rng.random() < spare / ry:
            p[:, 0] += rng.integers(spare)
            return p


def place_apart(shapes: list[np.ndarray], rng):
    """(corners (n, 2) of the shapes in the view, or None; how they were found). See the module docstring."""
    n = len(shapes)
    room = np.array([[RES - s.shape[0] + 1, RES - s.shape[1] + 1] for s in shapes])
    if (room < 1).any():
        return None, ""
    tables = {
        (i, j): clash(shapes[i], shapes[j])
        if (i, j) == (0, 1) or shapes[i] is not shapes[j]
        else None
        for i in range(n)
        for j in range(i + 1, n)
    }
    done = 0
    while done < TRIES:
        m = 20_000 if done == 0 else 1_000_000
        p = rng.integers(0, room, size=(m, n, 2))
        good = np.ones(m, bool)
        for (i, j), t in tables.items():
            t = tables[0, 1] if t is None else t
            d = p[:, j] - p[:, i] + RES
            good &= ~t[d[:, 0], d[:, 1]]
        if good.any():
            return p[good.argmax()], "random"
        done += m
    if n == 3 and all(s is shapes[0] for s in shapes):
        return place_tight(shapes[0], rng), "exact"
    return None, ""


def draw(shapes, corners) -> np.ndarray:
    """The 224 px hole, after checking the gaps on the pixels themselves."""
    out = np.zeros((RES, RES), bool)
    near = np.zeros((RES, RES), bool)
    for s, (y, x) in zip(shapes, corners):
        one = np.zeros((RES, RES), bool)
        one[y : y + s.shape[0], x : x + s.shape[1]] = s
        assert one.sum() == s.sum() and not (one & near).any(), "copies too close"
        out |= one
        near |= (
            cv2.dilate(one.astype(np.uint8), np.ones((2 * GAP + 1,) * 2, np.uint8)) > 0
        )
    return out


# ---------------------------------------------------------------- one query
def regions(hole: np.ndarray) -> np.ndarray:
    """Areas of the 8-connected regions, as shares of the view."""
    st = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)[2]
    return st[1:, cv2.CC_STAT_AREA] / hole.size


def make(item, out):
    """One query at one level -> its rows of holes.csv; writes the masks of the sets that could be placed."""
    iid, lvl, path = item
    full = np.asarray(Image.open(path).convert("L")) > 127
    H, W = full.shape
    orig = view(full)
    ys, xs = view_index(H, W)
    fine = full[ys >= 0][:, xs >= 0]
    base = {"image_id": iid, "level": lvl, "multi": int(len(regions(orig)) > 1)}

    def facts(hole):
        r = regions(hole)
        return {
            "area": float(hole.mean()),
            "patches": float(hidden_patches(hole).float().mean()),
            "regions": len(r),
            "big_regions": int((r >= BIG).sum()),
        }

    rows = [{**base, "set": "orig", "status": "ok", **facts(orig)}]
    if not orig.any():
        return rows + [
            {**base, "set": s, "status": "nothing hidden in the view"}
            for s in SETS[lvl]
        ]
    oy, ox = (int(np.nonzero(orig.any(a))[0].min()) for a in (1, 0))
    sil = tight(orig)
    for name in SETS[lvl]:
        shapes = shapes_of(name, sil, tight(fine))
        row = {**base, "set": name}
        off = sum(int(s.sum()) for s in shapes) / int(orig.sum()) - 1
        if abs(off) > TOL:
            rows.append({**row, "status": "area off"})
            continue
        rng = np.random.default_rng(
            [SEED, int(iid), zlib.crc32(lvl.encode()), zlib.crc32(name.encode())]
        )
        corners, how = place_apart(shapes, rng)
        if corners is None:
            rows.append({**row, "status": "no room"})
            continue
        hole = draw(shapes, corners)
        f = out / "holes" / f"{lvl}_{name}" / f"{iid}.png"
        Image.fromarray(to_photo(hole, H, W).astype(np.uint8) * 255).save(f)
        rows.append(
            {
                **row,
                "status": "ok",
                **facts(hole),
                "area_off": off,
                "scale": float(np.sqrt(shapes[0].size / sil.size)),
                "stretch": float(np.divide(*shapes[0].shape) / np.divide(*sil.shape)),
                "box": "x".join(map(str, shapes[0].shape)),
                "placed_by": how,
                "corners": " ".join(f"{y},{x}" for y, x in corners),
                "moved": float(np.hypot(corners[0][0] - oy, corners[0][1] - ox))
                if name == "k1"
                else "",
            }
        )
    return rows


# ---------------------------------------------------------------- the facts, and a look at the masks
def sheet(out, lvl, ids, n=12):
    """Masks only: one column per query, one row per set."""
    pad, step = 4, RES // 2
    cell = step + pad
    img = np.full((cell * len(SETS[lvl]) + pad, cell * n + pad), 128, np.uint8)
    for c, iid in enumerate(ids[:n]):
        for r, name in enumerate(SETS[lvl]):
            hole = (
                np.asarray(Image.open(out / "holes" / f"{lvl}_{name}" / f"{iid}.png"))
                > 127
            )
            y, x = pad + r * cell, pad + c * cell
            img[y : y + step, x : x + step] = view(hole)[::2, ::2] * 255
    Image.fromarray(img).save(out / f"sheet_{lvl}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument(
        "--out", default="several_holes", help="folder under <DATA_ROOT>/stage3/probes"
    )
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = OUT / "probes" / args.out
    with open(DEV / "dev_1k.csv") as f:
        ids = [r["image_id"] for r in csv.DictReader(f)][: args.limit or None]
    items = []
    for lvl, names in SETS.items():
        for name in names:
            (out / "holes" / f"{lvl}_{name}").mkdir(parents=True, exist_ok=True)
        with open(DEV / "queries" / "true_paste" / lvl / "manifest.csv") as f:
            m = {r["image_id"]: r["hole"] for r in csv.DictReader(f)}
        items += [(i, lvl, m[i]) for i in ids]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(partial(make, out=out), items, chunksize=8))

    rows = []
    for rs in res:
        kept = int(all(r["status"] == "ok" for r in rs))
        rows += [{**r, "kept": kept} for r in rs]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "holes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    facts = {
        "gap_px": GAP,
        "area_tolerance": TOL,
        "tries": TRIES,
        "seed": SEED,
        "n": len(ids),
        "levels": {},
    }
    for lvl, names in SETS.items():
        at = [r for r in rows if r["level"] == lvl]
        orig = [r for r in at if r["set"] == "orig"]
        kept = [r for r in orig if r["kept"]]
        why = {
            name: dict(
                Counter(
                    r["status"] for r in at if r["set"] == name and r["status"] != "ok"
                )
            )
            for name in names
        }
        L = facts["levels"][lvl] = {
            "kept": len(kept),
            "dropped": len(orig) - len(kept),
            "dropped_why": why,
            "multi_kept": sum(r["multi"] for r in kept),
            "multi_dropped": sum(r["multi"] for r in orig)
            - sum(r["multi"] for r in kept),
            "orig_area_kept": float(np.mean([r["area"] for r in kept])),
            "orig_area_dropped": float(
                np.mean([r["area"] for r in orig if not r["kept"]] or [np.nan])
            ),
            "sets": {},
        }
        print(
            f"== {lvl}: {len(kept)} of {len(orig)} queries kept, {L['dropped']} dropped {why}; several regions in "
            f"the original: {L['multi_kept']} kept, {L['multi_dropped']} dropped; original hidden area: kept "
            f"{100 * L['orig_area_kept']:.1f}%, dropped {100 * L['orig_area_dropped']:.1f}%"
        )
        for name in ("orig", *names):
            s = [r for r in at if r["set"] == name and r["kept"]]
            off = 100 * np.abs([r.get("area_off", 0) for r in s])
            v = L["sets"][name] = {
                "area": float(np.mean([r["area"] for r in s])),
                "patches": float(np.mean([r["patches"] for r in s])),
                "regions": {
                    str(k): c
                    for k, c in sorted(Counter(r["regions"] for r in s).items())
                },
                "big_regions": {
                    str(k): c
                    for k, c in sorted(Counter(r["big_regions"] for r in s).items())
                },
                "area_off_pct_mean_median_max": [
                    float(off.mean()),
                    float(np.median(off)),
                    float(off.max()),
                ],
            }
            print(
                f"  {name:<5} hidden area {100 * v['area']:.2f}%  patches touched {100 * v['patches']:.2f}%  area off "
                f"the original, relative: mean {off.mean():.2f}%, median {np.median(off):.2f}%, max {off.max():.2f}%  "
                f"regions {v['regions']}  of at least {100 * BIG}% {v['big_regions']}"
            )
        L["placed_by"] = {
            name: dict(
                Counter(r["placed_by"] for r in at if r["set"] == name and r["kept"])
            )
            for name in names
        }
        print(f"  placed by: {L['placed_by']}")
        moved = np.array([r["moved"] for r in at if r["set"] == "k1" and r["kept"]])
        L["k1_moved_px"] = {
            "p10_median_p90": [float(x) for x in np.percentile(moved, [10, 50, 90])],
            "under_16px": int((moved < 16).sum()),
            "zero": int((moved == 0).sum()),
        }
        print(f"  k1 against the original position, px of 224: {L['k1_moved_px']}")
        sheet(out, lvl, [r["image_id"] for r in kept])
    (out / "masks.json").write_text(json.dumps(facts, indent=1))
    print("MASKS DONE")


if __name__ == "__main__":
    main()
