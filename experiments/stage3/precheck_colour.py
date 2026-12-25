"""Stage-3 fill-colour pre-check (decision Q14 in notes/specs/stage3.md). Training-free.

Which colour should fill the hole in an occluded query? Candidates: white, black, the rarest
colour in hotel photos, and the photo's mean colour (of the visible pixels).

1. Rare colours. A fixed-seed sample of Hotels-50K *training* photos (the baselines author's
   encoder training index, the stage-2 split; never held-out, dev or test photos), after the eval
   transform (short side 224, bicubic, centre crop). A 32 x 32 x 32 RGB histogram gives, for any
   colour, the fraction of pixels within RADIUS (RGB units, 0..255) of it. Candidates are the
   reasonably saturated colours (HSV saturation and value above fixed thresholds) on a 17^3 RGB
   grid; many have no pixel at all within RADIUS, so they are ranked by the distance to the
   nearest colour that really occurs. The most distant one is the candidate "rare"; the
   10 rarest listed are at least SPREAD apart. How common white and black are is reported the
   same way (fraction within RADIUS).
2. Dev scoring. Each query is the true_paste photo with exactly the official hole pixels set to
   the fill (full resolution, before the eval transform), then the hidden patches as in stage 1/2
   (a 16 px patch is hidden if any hole pixel falls in it). Scored with the frozen hotel encoder
   and the stage-2 occlusion-trained encoder (`occl`) against stage 2's gallery, metric and paired
   bootstrap (10,000 resamples, seed 0), 1,000 dev queries at low / medium / high.
   Gate: frozen + white and frozen + the baselines author's own black query image (fill
   `black_official`, scored in the same run) at `high` must reproduce stage 2's dev numbers
   (R@10 34.0 and 34.2) within 0.15, else the script stops before saving anything. Our own
   black (exactly 0 in the hole, fill `black`) is not the same image: the official one is a
   JPEG, whose hole pixels are not all 0, and it scores about a point higher; that gap is
   printed as GATE-INFO. All "vs black" numbers use our exact black.
3. Tables per encoder and level: R@1, R@10 (and R@100); each fill minus white (95% interval);
   fill harm / fill help against black (queries black finds in the top 10 that the fill misses,
   and the reverse).

  python precheck_colour.py                # everything (set CUDA_VISIBLE_DEVICES to one idle GPU)
  python precheck_colour.py --limit 40     # smoke test, saves nothing
  python precheck_colour.py --skip-hist    # reuse the saved colour histogram

Writes <DATA_ROOT>/stage3/precheck_colour/{rare_colours.json, hist32.npy, ranks.npz,
results.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "stage1"))
sys.path.insert(0, str(HERE.parent / "stage2"))
from data import EVAL, splits
from eval_heldout import load_run
from hotel_encoder_dev import (
    DEV,
    GALLERY_RUN,
    GRID,
    IMG_T,
    LEVELS,
    MASK_T,
    N_BOOT,
    PATCH,
    SEED,
    first_hit_ranks,
    found,
)
from local_paths import DATA_ROOT, local_path
from model import Hotel

OUT = DATA_ROOT / "stage3" / "precheck_colour"
NB = 32  # histogram bins per channel
RADIUS = 24.0  # "within a small distance": RGB distance, 0..255 units (3 histogram bins)
MIN_SAT, MIN_VAL = 0.5, 0.3  # "reasonably saturated" (HSV)
OCCUPIED = 1e-6  # a histogram bin is a colour that occurs if it holds this share of all pixels
SPREAD = 48.0  # the 10 rarest colours listed are at least this far apart (RGB units)
N_PHOTOS, PHOTO_SEED = 5000, 0
FILLS = ("white", "black", "rare", "mean", "black_official")
GATE_LEVEL, GATE_TOL = "high", 0.15
# frozen R@10 at high, stage-2 dev_eval (fp16). `black_official` is the baselines author's own
# black query image (a JPEG: the hole is not exactly 0), which is what stage 2 scored as "black".
GATE = {"black_official": 34.2, "white": 34.0}
STAGE2_NAME = {"black_official": "black", "white": "white"}
KS = (1, 10, 100)
MODELS = ("frozen", "occl")


# ---------------------------------------------------------------- 1. rare colours


class HistPhotos(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = np.asarray(EVAL(Image.open(self.paths[i]).convert("RGB")))
        b = (a.reshape(-1, 3) // (256 // NB)).astype(np.int64)
        idx = (b[:, 0] * NB + b[:, 1]) * NB + b[:, 2]
        return torch.from_numpy(np.bincount(idx, minlength=NB**3).astype(np.int64))


def bin_centres():
    c = (np.arange(NB) + 0.5) * (256 / NB)
    return np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)  # bin order r, g, b


def near_fraction(counts, centres, points, radius):
    """Fraction of pixels (histogram `counts` at `centres`) within `radius` of each of `points`."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c = torch.from_numpy(centres).float().to(dev)
    n = torch.from_numpy(counts).float().to(dev)
    out = []
    for i in range(0, len(points), 2048):
        p = torch.from_numpy(points[i : i + 2048]).float().to(dev)
        out.append(((torch.cdist(p, c) <= radius).float() @ n / n.sum()).cpu())
    return torch.cat(out).numpy()


def rare_colours(workers, limit):
    tr, _, _ = splits()
    paths = tr.sample(N_PHOTOS, random_state=PHOTO_SEED).path.tolist()
    if limit:
        paths = paths[:limit]
    counts = np.zeros(NB**3, dtype=np.int64)
    for b in DataLoader(HistPhotos(paths), batch_size=50, num_workers=workers):
        counts += b.sum(0).numpy()
    centres = bin_centres()
    # candidates: a 17^3 grid over RGB (0, 16, ..., 255, so the cube corners are included)
    g = np.round(np.linspace(0, 255, 17)).astype(int)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    hsv = np.array([colorsys.rgb_to_hsv(*(c / 255)) for c in grid])
    cand = grid[(hsv[:, 1] >= MIN_SAT) & (hsv[:, 2] >= MIN_VAL)]
    chsv = np.array([colorsys.rgb_to_hsv(*(c / 255)) for c in cand])
    frac = near_fraction(counts, centres, cand, RADIUS)
    # Many saturated colours have no pixel at all within RADIUS, so rank them by how far the
    # nearest colour that really occurs is (a bin holding at least OCCUPIED of all pixels)
    occ = counts / counts.sum() >= OCCUPIED
    dist = torch.cdist(torch.from_numpy(cand).float(), torch.from_numpy(centres[occ]).float())
    nearest = dist.min(1).values.numpy()
    rows = []
    for j in np.argsort(-nearest, kind="stable"):
        if all(np.linalg.norm(cand[j] - np.array(r["rgb"])) >= SPREAD for r in rows):
            rows.append({"rgb": cand[j].tolist(), "nearest_common_colour": round(float(nearest[j]), 1),
                         "fraction_within_radius": float(frac[j]),
                         "hsv": [round(float(v), 3) for v in chsv[j]]})
        if len(rows) == 10:
            break
    ref = {}
    for name, p in (("white", (255, 255, 255)), ("black", (0, 0, 0))):
        f = near_fraction(counts, centres, np.array([p]), RADIUS)[0]
        exact = counts[((p[0] // (256 // NB)) * NB + p[1] // (256 // NB)) * NB + p[2] // (256 // NB)]
        ref[name] = {"fraction_within_radius": float(f),
                     "fraction_in_extreme_bin": float(exact / counts.sum())}
    res = {"n_photos": len(paths), "photo_seed": PHOTO_SEED, "n_pixels": int(counts.sum()),
           "bins_per_channel": NB, "radius": RADIUS, "min_saturation": MIN_SAT,
           "min_value": MIN_VAL,
        "occupied_share": OCCUPIED, "rarest": rows, "reference": ref, "rare": rows[0]["rgb"]}
    return res, counts


# ---------------------------------------------------------------- 2. dev scoring


class FillQueries(Dataset):
    """true_paste photo + official hole -> the four fills, each (3, 224, 224), and the hidden patches."""

    def __init__(self, paths, holes, black_paths, rare):
        self.paths, self.holes, self.black_paths, self.rare = paths, holes, black_paths, rare

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = np.array(Image.open(self.paths[i]).convert("RGB"))
        hole_img = Image.open(self.holes[i]).convert("L")
        h = np.asarray(hole_img) > 127
        assert h.shape == a.shape[:2], (h.shape, a.shape)
        vis = a[~h]
        colours = {"white": (255, 255, 255), "black": (0, 0, 0), "rare": self.rare,
                   "mean": tuple(int(v) for v in np.round(vis.mean(0)))}
        xs = []
        for f in FILLS:
            if f == "black_official":
                xs.append(IMG_T(Image.open(self.black_paths[i]).convert("RGB")))
                continue
            b = a.copy()
            b[h] = colours[f]
            xs.append(IMG_T(Image.fromarray(b)))
        m = np.asarray(MASK_T(hole_img)) > 127
        hidden = m.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).ravel() > 0.0
        return torch.stack(xs), torch.from_numpy(hidden)


def load_level(q_ids, lvl, rare, workers):
    with open(DEV / "queries" / "true_paste" / lvl / "manifest.csv") as f:
        m = {r["image_id"]: r for r in csv.DictReader(f)}
    with open(DEV / "queries" / "black" / lvl / "manifest.csv") as f:
        blk = {r["image_id"]: r for r in csv.DictReader(f)}
    ds = FillQueries(
        [m[i]["path"] for i in q_ids],
        [m[i]["hole"] for i in q_ids],
        [blk[i]["path"] for i in q_ids],
        rare,
    )
    xs, hs = [], []
    for x, h in DataLoader(ds, batch_size=50, num_workers=workers):
        xs.append(x)
        hs.append(h)
    return torch.cat(xs), torch.cat(hs)


def make_encoder(name):
    """f(x, hidden) -> (B, 512) normalised vectors."""
    if name == "frozen":
        m = Hotel().cuda().eval()
        return lambda x, hidden: m.vector(x)
    m, _ = load_run(name)
    return lambda x, hidden: m(x, hidden)


@torch.no_grad()
def vectors(f, x, hidden, bs=100):
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", torch.float16):
            out.append(f(x[i : i + bs].cuda(), hidden[i : i + bs].cuda()).float())
    v = torch.cat(out)
    assert torch.isfinite(v).all(), "non-finite query vectors"
    return v


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="smoke test on the first N photos/queries; saves nothing")
    ap.add_argument("--skip-hist", action="store_true", help="reuse the saved histogram result")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t_all = time.time()

    # 1. rare colours
    t0 = time.time()
    if args.skip_hist and (OUT / "rare_colours.json").exists():
        rc = json.loads((OUT / "rare_colours.json").read_text())
    else:
        rc, counts = rare_colours(args.workers, args.limit)
        if not args.limit:
            OUT.mkdir(parents=True, exist_ok=True)
            np.save(OUT / "hist32.npy", counts)
            (OUT / "rare_colours.json").write_text(json.dumps(rc, indent=1))
    rare = tuple(rc["rare"])
    print(f"RARE COLOURS: {rc['n_photos']} training photos, {rc['n_pixels']} pixels, "
          f"{NB} bins/channel, 'within' = RGB distance <= {RADIUS:g}, "
          f"saturated = HSV S >= {MIN_SAT}, V >= {MIN_VAL}; ranked by distance to the nearest "
        f"colour holding >= {OCCUPIED:g} of pixels", flush=True)
    for i, r in enumerate(rc["rarest"], 1):
        print(f"  rare {i:2d}: RGB {tuple(r['rgb'])}  HSV {r['hsv']}  "
              f"nearest occurring colour {r['nearest_common_colour']} away; "
              f"within radius {100 * r['fraction_within_radius']:.5f}% of pixels", flush=True)
    for name, r in rc["reference"].items():
        print(f"  {name}: within radius {100 * r['fraction_within_radius']:.2f}% of pixels; "
              f"in the extreme histogram bin {100 * r['fraction_in_extreme_bin']:.2f}%", flush=True)
    print(f"CANDIDATE rare = RGB {rare} ({time.time() - t0:.0f} s)", flush=True)

    # 2. dev scoring
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
    gvec = torch.from_numpy(np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")).cuda()
    assert gvec.shape == (len(gal), 512), gvec.shape
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    if args.limit:
        dev = dev[: args.limit]
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    encoders = {m: make_encoder(m) for m in MODELS}
    print(f"{len(dev)} queries; fills {FILLS}; encoders {MODELS}; fp16", flush=True)

    ranks = {}
    levels = [GATE_LEVEL] + [lv for lv in ("medium", "low") if lv in LEVELS]
    for lvl in levels:
        t0 = time.time()
        x, hidden = load_level(q_ids, lvl, rare, args.workers)
        print(f"{lvl}: queries built, {time.time() - t0:.0f} s", flush=True)
        for name in MODELS:
            t0 = time.time()
            for k, fill in enumerate(FILLS):
                v = vectors(encoders[name], x[:, k], hidden)
                ranks[(name, lvl, fill)] = first_hit_ranks(v, gvec, q_hotel, g_hotel)
            print(f"{lvl} {name} scored, {time.time() - t0:.0f} s", flush=True)
        if lvl == GATE_LEVEL:
            ref = np.load(DATA_ROOT / "stage2" / "dev_eval" / "ranks.npz")
            ok = True
            for fill, want in GATE.items():
                got = round(100 * found(ranks[("frozen", lvl, fill)], 10).mean(), 1)
                same = float((ranks[("frozen", lvl, fill)] == ref[f"frozen|{lvl}|{STAGE2_NAME[fill]}"][: len(dev)]).mean())
                good = abs(got - want) <= GATE_TOL
                ok &= good
                print(f"GATE frozen {fill} {lvl} R@10: got {got}, stage-2 dev_eval {want}, "
                      f"identical ranks in {100 * same:.1f}% of queries -> {'OK' if good else 'FAIL'}", flush=True)
            got = round(100 * found(ranks[("frozen", lvl, "black")], 10).mean(), 1)
            print(f"GATE-INFO frozen black (exact 0 fill) {lvl} R@10: {got}, against the official "
                  f"black image's {round(100 * found(ranks[('frozen', lvl, 'black_official')], 10).mean(), 1)}",
                  flush=True)
            if not ok and not args.limit:
                raise SystemExit("GATE FAILED: no other level scored, nothing saved")
        del x, hidden

    # 3. tables
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(dev), size=(N_BOOT, len(dev)))
    rows = []

    def row(tag, lvl, model, fill, ref_fill, metric, value, lo="", hi=""):
        rows.append({"comparison": tag, "level": lvl, "model": model, "fill": fill,
                     "ref_fill": ref_fill, "metric": metric, "value": value, "lo": lo, "hi": hi})

    for lvl in levels:
        for name in MODELS:
            for fill in FILLS:
                r = ranks[(name, lvl, fill)]
                for k in KS:
                    row("score", lvl, name, fill, "", f"R@{k}", round(100 * found(r, k).mean(), 1))
            for fill in FILLS:
                if fill == "white":
                    continue
                for k in (1, 10):
                    d = found(ranks[(name, lvl, fill)], k) - found(ranks[(name, lvl, "white")], k)
                    lo, hi = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
                    row("minus_white", lvl, name, fill, "white", f"R@{k}",
                        round(100 * d.mean(), 1), round(lo, 1), round(hi, 1))
            b10 = found(ranks[(name, lvl, "black")], 10)
            for fill in FILLS:
                if fill == "black":
                    continue
                f10 = found(ranks[(name, lvl, fill)], 10)
                row("harm_vs_black", lvl, name, fill, "black", "R@10", int(((b10 == 1) & (f10 == 0)).sum()))
                row("help_vs_black", lvl, name, fill, "black", "R@10", int(((b10 == 0) & (f10 == 1)).sum()))

    def get(tag, lvl, name, fill, metric):
        return next(r for r in rows if (r["comparison"], r["level"], r["model"], r["fill"], r["metric"])
                    == (tag, lvl, name, fill, metric))

    print("\nR@1 / R@10 by encoder, level, fill")
    for lvl in levels:
        for name in MODELS:
            print(f"{lvl:<7}{name:<7}" + "".join(
                f" {f}: {get('score', lvl, name, f, 'R@1')['value']:5.1f}/{get('score', lvl, name, f, 'R@10')['value']:5.1f}"
                for f in FILLS))
    print("\nFill minus white, percentage points [95% paired bootstrap]")
    for lvl in levels:
        for name in MODELS:
            for fill in FILLS[1:]:
                cells = []
                for k in (1, 10):
                    g = get("minus_white", lvl, name, fill, f"R@{k}")
                    cells.append(f"R@{k} {g['value']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}]")
                print(f"{lvl:<7}{name:<7}{fill:<6}" + "   ".join(cells))
    print("\nFill harm / fill help vs black (queries of 1,000; R@10)")
    for lvl in levels:
        for name in MODELS:
            print(f"{lvl:<7}{name:<7}" + "   ".join(
                f"{f}: harm {get('harm_vs_black', lvl, name, f, 'R@10')['value']}"
                f" / help {get('help_vs_black', lvl, name, f, 'R@10')['value']}"
                for f in FILLS if f != "black"))

    if args.limit:
        print("smoke test: nothing saved")
        print("PRECHECK DONE (smoke)")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "ranks.npz", image_ids=np.array(q_ids), **{"|".join(k): r for k, r in ranks.items()})
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps({
        "fills": FILLS, "rare_rgb": rare, "models": MODELS, "levels": levels, "n_queries": len(dev),
        "precision": "fp16", "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
        "gate": {"level": GATE_LEVEL, "R@10_stage2": GATE,
                 "R@10_got": {f: round(100 * found(ranks[("frozen", GATE_LEVEL, f)], 10).mean(), 1) for f in GATE}},
        "rare_colours": rc, "rows": rows}, indent=1))
    print(f"PRECHECK DONE, {time.time() - t_all:.0f} s total", flush=True)


if __name__ == "__main__":
    main()
