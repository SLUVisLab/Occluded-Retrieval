"""Stage-3 portable-object pre-check (spec decisions Q17 to Q19, rerun v2 per Q30).

Do portable objects hurt retrieval? Training-free, query side only, on the 1,000 dev queries at
every occlusion level.

  python precheck_portable.py                    # segment, eyeball sheets, score
  python precheck_portable.py --steps segment    # masks and the eyeball sheets only
  python precheck_portable.py --limit 20         # smoke test (nothing is saved)

v1 (kept under <DATA_ROOT>/stage3/precheck_portable/) used one 17-term prompt at box threshold 0.35
and found portables in 2.7% of dev photos. v2 changes the detector and the query pixels:

1. Segment. Grounding DINO (`IDEA-Research/grounding-dino-base`) is prompted once per Q18 term (17
   separate prompts, run as a batch of the same image) plus a "person" prompt, on each dev photo's
   original unoccluded photo (`clean_path`, one run per unique photo), at box threshold 0.25 and
   text threshold 0.25. Boxes over 40% of the photo are dropped (a whole bed or wall mis-detected),
   as is any portable box whose IoU with a person box is above 0.5 or that lies more than 80% inside
   one (a person's clothes, or a photographer in a mirror). SAM (`facebook/sam-vit-huge`) turns each
   kept box into a mask; the union is the photo's binary "portable" mask. Both are the Hugging Face
   `transformers` implementations, weights cached in <DATA_ROOT>/models.
2. Eyeball sheets: the same 50 fixed-seed dev photos as v1, plus 20 more with detections (fixed
   seed), portable masks outlined and labelled, under <DATA_ROOT>/stage3/precheck_portable_v2/check/.
   Dataset photos: they stay in data/, never committed.
3. Score. Queries are painted in memory on the clean photo, never from the official JPEG black or
   white images: (a) the person hole only, (b) the person hole plus the portable pixels outside it.
   Fills: mean (the mean colour of the pixels outside the hole, the stage-3 headline fill, the same
   colour in both arms), white, black. Encoders: the frozen hotel encoder and the stage-2 `occl`
   encoder. Gallery, hole-to-patch mapping, metric and paired bootstrap (10,000 resamples, seed 0)
   are those of stage 2's eval_dev.py, imported from it.
   Gate first, printed separately: frozen + the official black query at `high` must reproduce R@10
   34.2 within 0.15 (fp16, as eval_dev's gate), else the script stops.

An "affected" query is one whose portable mask covers at least AFFECTED_MIN of the photo outside the
person hole. Fill harm of hiding = queries found at top 10 without hiding and lost with it; fill help
= the reverse.

Writes <DATA_ROOT>/stage3/precheck_portable_v2/{masks.npz, detections.json, check/, ranks.npz,
results.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage2"))
sys.path.insert(0, str(HERE.parent / "stage1"))
sys.path.insert(0, str(HERE.parent))
from eval_dev import (
    GATE,
    GATE_LEVEL,
    GATE_TOL,
    PRECISION,
    load_queries,
    make_encoder,
    vectors,
)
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

OUT = DATA_ROOT / "stage3" / "precheck_portable_v2"
MODELS_DIR = DATA_ROOT / "models"
DINO, SAM = "IDEA-Research/grounding-dino-base", "facebook/sam-vit-huge"

VOCAB = [
    "suitcase", "bag", "backpack", "laptop", "phone", "clothes", "towel", "bathrobe", "shoes",
    "toiletries", "bottle", "cup", "glass", "food", "alarm clock", "power strip", "paper",
]  # fmt: skip
PERSON = "person"
BOX_THRESHOLD, TEXT_THRESHOLD = 0.25, 0.25
MAX_BOX_FRAC = 0.40  # drop boxes larger than this share of the photo
PERSON_IOU, PERSON_INSIDE = (
    0.5,
    0.8,
)  # drop a portable box that overlaps a person this much
MAX_BOXES = 40
DINO_BATCH = 6  # prompts per forward pass (the same image repeated)
N_CHECK, CHECK_SEED = 50, 0  # the same 50 photos as v1
N_CHECK_DET, CHECK_DET_SEED = 20, 1  # extra photos that have detections
AFFECTED_MIN = 0.001  # portable area outside the person hole, as a share of the photo
FILLS = ("mean", "white", "black")  # the headline fill first
FILL_VALUE = {"white": 255, "black": 0}
MODELS = ("frozen", "occl")
KS = (1, 10, 100)


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 1. segmentation
def box_overlap(a, b):
    """(IoU, share of box a inside box b) for boxes (x0, y0, x1, y1)."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9), inter / max(area_a, 1e-9)


def segment(dev_ids, dev_paths, device):
    from transformers import (
        AutoProcessor,
        GroundingDinoForObjectDetection,
        SamModel,
        SamProcessor,
    )

    t0 = time.time()
    dproc = AutoProcessor.from_pretrained(DINO, cache_dir=MODELS_DIR)
    dino = GroundingDinoForObjectDetection.from_pretrained(DINO, cache_dir=MODELS_DIR)
    dino = dino.to(device).eval()
    sproc = SamProcessor.from_pretrained(SAM, cache_dir=MODELS_DIR)
    sam = SamModel.from_pretrained(SAM, cache_dir=MODELS_DIR).to(device).eval()
    log(f"segmenters loaded, {time.time() - t0:.0f} s")
    terms = [*VOCAB, PERSON]
    tok = dproc.tokenizer([f"{t}." for t in terms], padding=True, return_tensors="pt")

    masks, dets = {}, {}
    for n, (i, path) in enumerate(zip(dev_ids, dev_paths)):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        inp = dproc(images=img, text=f"{PERSON}.", return_tensors="pt")
        cand = []  # (box, score, term) over all prompts
        for s in range(0, len(terms), DINO_BATCH):
            ids = {k: v[s : s + DINO_BATCH].to(device) for k, v in tok.items()}
            b = ids["input_ids"].shape[0]
            with torch.no_grad():
                out = dino(
                    pixel_values=inp.pixel_values.to(device).expand(b, -1, -1, -1),
                    pixel_mask=inp.pixel_mask.to(device).expand(b, -1, -1),
                    **ids,
                )
            res = dproc.post_process_grounded_object_detection(
                out,
                ids["input_ids"],
                threshold=BOX_THRESHOLD,
                text_threshold=TEXT_THRESHOLD,
                target_sizes=[(h, w)] * b,
            )
            for k, r in enumerate(res):
                for box, score, label in zip(r["boxes"], r["scores"], r["text_labels"]):
                    if label.strip():
                        cand.append(
                            ([float(v) for v in box], float(score), terms[s + k])
                        )
        persons = [c for c in cand if c[2] == PERSON]
        rec = [
            {"box": [round(v, 1) for v in c[0]], "score": round(c[1], 3), "term": PERSON,
             "status": "person_box"}
            for c in persons
        ]  # fmt: skip
        kept = []
        for box, score, term in cand:
            if term == PERSON:
                continue
            d = {
                "box": [round(v, 1) for v in box],
                "score": round(score, 3),
                "term": term,
            }
            if (box[2] - box[0]) * (box[3] - box[1]) > MAX_BOX_FRAC * w * h:
                d["status"] = "size"
            elif any(
                (o := box_overlap(box, p[0]))[0] > PERSON_IOU or o[1] > PERSON_INSIDE
                for p in persons
            ):
                d["status"] = "person"
            else:
                d["status"] = "kept"
                kept.append((box, d))
            rec.append(d)
        kept.sort(key=lambda t: -t[1]["score"])
        for _, d in kept[MAX_BOXES:]:
            d["status"] = "cap"
        kept = kept[:MAX_BOXES]
        m = np.zeros((h, w), bool)
        if kept:
            sin = sproc(img, input_boxes=[[b for b, _ in kept]], return_tensors="pt")
            with torch.no_grad():
                emb = sam.get_image_embeddings(sin["pixel_values"].to(device))
                so = sam(
                    image_embeddings=emb,
                    input_boxes=sin["input_boxes"].to(device),
                    multimask_output=False,
                )
            pm = sproc.post_process_masks(
                so.pred_masks.cpu(), sin["original_sizes"], sin["reshaped_input_sizes"]
            )[0]  # (boxes, 1, h, w) bool
            m = pm[:, 0].any(0).numpy()
        masks[i], dets[i] = m, rec
        if n % 50 == 0:
            log(f"  segmented {n}/{len(dev_ids)}  ({time.time() - t0:.0f} s)")
    del dino, sam
    torch.cuda.empty_cache()
    return masks, dets


def detection_stats(masks, dets):
    """Detection share and labels before (kept + person-filtered) and after the person filter."""
    ids = list(masks)

    def count(statuses):
        by_det, by_photo, with_any = Counter(), Counter(), 0
        for i in ids:
            seen = {d["term"] for d in dets[i] if d["status"] in statuses}
            with_any += bool(seen)
            by_det.update(d["term"] for d in dets[i] if d["status"] in statuses)
            by_photo.update(seen)
        return {
            "photos_with_detection": with_any,
            "share_photos": round(with_any / len(ids), 4),
            "detections": sum(by_det.values()),
            "top_labels_by_detections": by_det.most_common(),
            "top_labels_by_photos": by_photo.most_common(),
        }

    area = [masks[i].mean() for i in ids if masks[i].any()]
    n_status = Counter(d["status"] for i in ids for d in dets[i])
    return {
        "n_photos": len(ids),
        "boxes_by_status": dict(n_status),
        "before_person_filter": count({"kept", "person", "cap"}),
        "after_person_filter": count({"kept"}),
        "photos_with_portable_mask": len(area),
        "median_portable_area_share": round(float(np.median(area)), 4)
        if area
        else None,
    }


# ---------------------------------------------------------------- 2. eyeball sheets
def outline(mask, width=3):
    m = Image.fromarray(mask.astype(np.uint8) * 255)
    k = 2 * width + 1
    return (np.asarray(m.filter(ImageFilter.MaxFilter(k))) > 0) & ~(
        np.asarray(m.filter(ImageFilter.MinFilter(k))) > 0
    )


STATUS_COLOUR = {
    "kept": (255, 255, 0),
    "person": (255, 0, 255),  # portable box dropped for overlapping a person
    "person_box": (0, 200, 255),
}


def sheets(dev_ids, dev_paths, masks, dets, d):
    d.mkdir(parents=True, exist_ok=True)
    rand = sorted(
        int(p)
        for p in np.random.default_rng(CHECK_SEED).choice(
            len(dev_ids), N_CHECK, replace=False
        )
    )
    cand = [
        p
        for p in range(len(dev_ids))
        if p not in set(rand)
        and any(x["status"] in ("kept", "person") for x in dets[dev_ids[p]])
    ]
    dpick = sorted(
        int(p)
        for p in np.random.default_rng(CHECK_DET_SEED).choice(
            cand, min(N_CHECK_DET, len(cand)), replace=False
        )
    )

    def panel(p):
        i = dev_ids[p]
        a = np.asarray(Image.open(dev_paths[p]).convert("RGB")).copy()
        a[outline(masks[i], 2)] = (255, 0, 0)
        im = Image.fromarray(a)
        dr = ImageDraw.Draw(im)
        for dt in dets[i]:
            if dt["status"] not in STATUS_COLOUR:
                continue
            x0, y0, x1, y1 = dt["box"]
            dr.rectangle([x0, y0, x1, y1], outline=STATUS_COLOUR[dt["status"]], width=1)
            dr.text(
                (x0 + 2, y0 + 2),
                f"{dt['term']} {dt['score']:.2f}",
                fill=STATUS_COLOUR[dt["status"]],
            )
        dr.text(
            (4, 4), f"{i}  portable {100 * masks[i].mean():.1f}%", fill=(0, 255, 255)
        )
        im.save(d / f"{i}.png")
        return im.resize((480, round(480 * im.height / im.width)))

    cols, rows = 3, 2
    for name, pick in (("random", rand), ("detected", dpick)):
        panels = [panel(p) for p in pick]
        for s in range(0, len(panels), cols * rows):
            chunk = panels[s : s + cols * rows]
            hmax = max(p.height for p in chunk)
            sheet = Image.new("RGB", (cols * 480, rows * hmax), (30, 30, 30))
            for k, p in enumerate(chunk):
                sheet.paste(p, ((k % cols) * 480, (k // cols) * hmax))
            sheet.save(d / f"sheet_{name}_{s // (cols * rows) + 1:02d}.png")
    log(
        f"eyeball sheets: {len(rand)} random + {len(dpick)} with detections -> {d} "
        "(yellow = kept, magenta = dropped as a person's, cyan = person)"
    )


# ---------------------------------------------------------------- 3. scoring
class PaintedQueries(Dataset):
    """The clean photo with the person hole painted in memory, optionally also the portable pixels
    outside it, then eval_dev's transforms and hole-to-patch mapping. Fill `mean` is the mean
    colour of the pixels outside the hole (the same colour in both arms)."""

    def __init__(self, paths, holes, portable, fill):
        self.paths, self.holes, self.portable, self.fill = paths, holes, portable, fill

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = np.asarray(Image.open(self.paths[i]).convert("RGB")).copy()
        hole_img = Image.open(self.holes[i]).convert("L")
        hole = np.asarray(hole_img) > 127
        if self.fill == "mean":
            vis = a[~hole]
            colour = np.rint(vis.mean(0)).astype(np.uint8) if len(vis) else 128
        else:
            colour = FILL_VALUE[self.fill]
        a[hole] = colour
        if self.portable is not None:
            a[self.portable[i] & ~hole] = colour
        hidden = np.asarray(MASK_T(hole_img)) > 127
        hidden = (
            hidden.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).ravel() > 0.0
        )
        return IMG_T(Image.fromarray(a)), torch.from_numpy(hidden)


def hole_path(i, lvl):
    return DEV / "inpaint_inputs" / lvl / "masks" / f"{i}.png"


def build_queries(q_ids, q_paths, lvl, fill, portable, workers):
    ds = PaintedQueries(
        q_paths,
        [hole_path(i, lvl) for i in q_ids],
        None if portable is None else [portable[i] for i in q_ids],
        fill,
    )
    xs, hs = [], []
    for x, h in DataLoader(ds, batch_size=50, num_workers=workers):
        xs.append(x)
        hs.append(h)
    return torch.cat(xs), torch.cat(hs)


def outside_hole_area(q_ids, masks, lvl):
    out = []
    for i in q_ids:
        hole = np.asarray(Image.open(hole_path(i, lvl)).convert("L")) > 127
        out.append((masks[i] & ~hole).mean())
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="segment,score")
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--precision", default="fp16", choices=list(PRECISION))
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="smoke test on the first N queries; saves nothing",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="redo the segmentation even if masks.npz exists",
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    steps, levels = args.steps.split(","), args.levels.split(",")
    dtype = PRECISION[args.precision]
    device = torch.device("cuda")
    t_start = time.time()

    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    if args.limit:
        dev = dev[: args.limit]
    q_ids = [r["image_id"] for r in dev]
    q_paths = [r["clean_path"] for r in dev]
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    log(
        f"{len(dev)} dev queries; levels {levels}; thresholds box {BOX_THRESHOLD}, "
        f"text {TEXT_THRESHOLD}; one prompt per term ({len(VOCAB)} + person)"
    )

    # one photo per query across levels: the hole masks and the clean photo must have one size
    bad = 0
    for r in dev:
        size = Image.open(r["clean_path"]).size
        bad += sum(
            Image.open(hole_path(r["image_id"], lvl)).size != size for lvl in LEVELS
        )
    log(f"hole masks of a different size than the clean photo: {bad}")
    assert bad == 0, "hole masks do not match the clean photo size"

    OUT.mkdir(parents=True, exist_ok=True)
    mpath, dpath = OUT / "masks.npz", OUT / "detections.json"
    if mpath.exists() and dpath.exists() and not args.force and not args.limit:
        z = np.load(mpath)
        masks = {i: z[i] for i in q_ids}
        dets = json.loads(dpath.read_text())["detections"]
        log(f"masks loaded from {mpath}")
    else:
        masks, dets = segment(q_ids, q_paths, device)
        if not args.limit:
            np.savez_compressed(mpath, **masks)
            dpath.write_text(
                json.dumps(
                    {"terms": VOCAB, "box_threshold": BOX_THRESHOLD,
                     "text_threshold": TEXT_THRESHOLD, "max_box_frac": MAX_BOX_FRAC,
                     "person_iou": PERSON_IOU, "person_inside": PERSON_INSIDE,
                     "detections": dets}
                )
            )  # fmt: skip
    ds = detection_stats(masks, dets)
    for k in ("before_person_filter", "after_person_filter"):
        log(
            f"DETECTION {k} "
            + json.dumps({a: b for a, b in ds[k].items() if not a.startswith("top")})
        )
        log(
            f"TOP LABELS {k} (detections) "
            + json.dumps(ds[k]["top_labels_by_detections"])
        )
        log(f"TOP LABELS {k} (photos) " + json.dumps(ds[k]["top_labels_by_photos"]))
    log(
        "DETECTION other "
        + json.dumps({k: v for k, v in ds.items() if not isinstance(v, dict)})
    )
    log("BOXES by status " + json.dumps(ds["boxes_by_status"]))
    if not args.limit:
        sheets(q_ids, q_paths, masks, dets, OUT / "check")
    if "score" not in steps:
        log("EXIT-STEP segment only")
        return

    # ---- scoring
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
    gvec = torch.from_numpy(
        np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")
    ).to(device)
    assert gvec.shape == (len(gal), 512), gvec.shape

    enc = {m: make_encoder(m, device) for m in MODELS}

    def rank(m, x, hidden):
        return first_hit_ranks(
            vectors(enc[m], x, hidden, dtype), gvec, q_hotel, g_hotel
        )

    # gate: the frozen encoder reproduces s1-03 on the official black query at `high`
    if GATE_LEVEL in levels:
        x, hid = load_queries(q_ids, GATE_LEVEL, "black", args.workers)
        got = round(100 * found(rank("frozen", x, hid), 10).mean(), 1)
        ok = abs(got - GATE["black"]) <= GATE_TOL
        log(
            f"GATE {GATE_LEVEL} official black R@10 frozen: got {got}, s1-03 {GATE['black']} "
            f"-> {'OK' if ok else 'FAIL'}"
        )
        if not ok and not args.limit:
            raise SystemExit(
                "GATE FAILED: the frozen encoder does not reproduce s1-03; nothing scored"
            )
        del x, hid

    ranks, affected = {}, {}
    for lvl in levels:
        area_out = outside_hole_area(q_ids, masks, lvl)
        affected[lvl] = area_out >= AFFECTED_MIN
        log(
            f"{lvl}: affected queries {int(affected[lvl].sum())}/{len(q_ids)}; "
            f"any portable pixel outside the hole in {int((area_out > 0).sum())}"
        )
        for fill in FILLS:
            for hide in (0, 1):
                t0 = time.time()
                x, hid = build_queries(
                    q_ids, q_paths, lvl, fill, masks if hide else None, args.workers
                )
                for m in MODELS:
                    ranks[(m, lvl, fill, hide)] = rank(m, x, hid)
                log(f"  {lvl} {fill} hide={hide} scored, {time.time() - t0:.0f} s")
                del x, hid

    # ---- tables
    n = len(q_ids)
    boot_all = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    rows = []
    for m in MODELS:
        for lvl in levels:
            for fill in FILLS:
                r0, r1 = ranks[(m, lvl, fill, 0)], ranks[(m, lvl, fill, 1)]
                for subset, sel in (
                    ("all", np.ones(n, bool)),
                    ("affected", affected[lvl]),
                ):
                    k_n = int(sel.sum())
                    if subset == "all":
                        boot = boot_all
                    else:
                        boot = np.random.default_rng(SEED).integers(
                            0, max(k_n, 1), size=(N_BOOT, max(k_n, 1))
                        )
                    for k in KS:
                        f0, f1 = found(r0, k)[sel], found(r1, k)[sel]
                        d = f1 - f0
                        lo, hi = (
                            np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
                            if k_n
                            else (np.nan, np.nan)
                        )
                        rows.append({
                            "model": m, "level": lvl, "fill": fill, "subset": subset, "n": k_n,
                            "metric": f"R@{k}",
                            "without": round(100 * f0.mean(), 1) if k_n else "",
                            "with_hiding": round(100 * f1.mean(), 1) if k_n else "",
                            "diff": round(100 * d.mean(), 1) if k_n else "",
                            "lo": round(lo, 1), "hi": round(hi, 1),
                            "lost": int(((f0 == 1) & (f1 == 0)).sum()),
                            "gained": int(((f0 == 0) & (f1 == 1)).sum()),
                        })  # fmt: skip
    if args.limit:
        log("smoke test: nothing saved")
    else:
        np.savez(
            OUT / "ranks.npz",
            image_ids=np.array(q_ids),
            **{
                f"{m}|{lvl}|{fill}|{'hide' if h else 'keep'}": r
                for (m, lvl, fill, h), r in ranks.items()
            },
        )
        with open(OUT / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        (OUT / "summary.json").write_text(
            json.dumps(
                {"detection": ds, "affected_min_area_share": AFFECTED_MIN,
                 "affected_queries": {lvl: int(a.sum()) for lvl, a in affected.items()},
                 "precision": args.precision,
                 "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                 "gate_R@10_black_high": GATE["black"], "rows": rows},
                indent=1,
            )
        )  # fmt: skip

    log(
        "\nR@10 without -> with hiding portables (diff [95% CI]); lost/gained = found@10 lost/gained by hiding"
    )
    for r in rows:
        if r["metric"] != "R@10":
            continue
        head = f"  {r['model']:<7} {r['level']:<7} {r['fill']:<6} {r['subset']:<9} n={r['n']:<5}"
        if not r["n"]:
            log(head)
            continue
        log(
            f"{head} {r['without']} -> {r['with_hiding']}  "
            f"({r['diff']:+} [{r['lo']:+}, {r['hi']:+}])  lost {r['lost']} gained {r['gained']}"
        )
    log(f"total {time.time() - t_start:.0f} s")
    log("PRECHECK DONE")


if __name__ == "__main__":
    main()
