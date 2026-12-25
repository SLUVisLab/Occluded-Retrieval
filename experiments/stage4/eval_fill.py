"""Stage 4, rung 1: score the nine learned fills on the held-out hotels and on dev (notes/specs/stage4.md, Q65 to
Q71). Reporting only: nothing is tuned here, and the readings below were fixed before any dev number existed.

  python experiments/stage4/eval_fill.py                        # on an A100 or an RTX A4000, a few minutes
  python experiments/stage4/eval_fill.py --limit 40 --out smoke # code path only: gate reported, not enforced

Queries, gallery, preprocessing, fp16 autocast, metric and paired bootstrap (10,000 resamples, seed 0) are those of
stage 3's score_dev2.py, imported. Encoders: `frozen` and occl-mixed-s0 to -s2, always against the frozen gallery.

Rows on dev, `medium` and `high`:
  h             mean-mask query                 f_flux   one FLUX fill (the saved dev fills)
  c             clean query                     colour-s*, texture-s*, token-s*   the learned fills, unchanged
  mean_colour   sanity: the colour rows' own code, given each photo's mean colour; must equal h exactly
  mean_texture  each photo's mean colour, put in the way a texture is; shows what that step alone changes

How a fill gets into a dev query. Its occlusion mask has the size of the photo, not of the encoder's input.
- Colour: painted into the hidden region at the photo's own size, then resized and cropped, exactly as the mean-mask
  query is made (the same function, shapes.fill).
- Texture: it lives in the encoder's 224-pixel frame. The mean-mask query is resized and cropped first; then the
  hidden region, taken through the same resize and crop (nearest neighbour, MASK_T), shows the texture. Starting from
  the mean-mask query and not from the clean photo matters: resizing blends neighbouring pixels, so the clean photo
  would leak a trace of the hidden region across its edge.
- Token: the input is the mean-mask query, and every patch with any hidden pixel (the same MASK_T region) is
  replaced after the patch embedding. In the occl-mixed encoders the token is inserted as it is.

GATE, before any new number is computed: the ranks of h, f_flux and c on all four encoders and both levels, and of
the frozen encoder's mean-mask and clean query on the held-out hotels (VOC-B), must equal the ranks saved on this
GPU type in 100% of queries. Otherwise the script stops.

Held-out hotels, scored first: the 500 queries with VOC-A occlusion masks (which picked the checkpoints) and with
VOC-B (which picked nothing). THE KIND for the comparison with FLUX is the one with the best R@10 on VOC-B, averaged
over the three seeds (ties: VOC-A). It is printed before any dev row.

THE READINGS, R@10, each with one paired-bootstrap interval over the queries:
  1  gain (Q71): per query, the hit averaged over the three fill seeds minus the hit of h. It counts if the whole
     interval lies above zero. "x of 3 seeds" = per-seed intervals above zero, printed beside it.
  2  is rung 1 enough (Q65): dev `high`, frozen encoder, f_flux minus the picked kind, read the same way. The other
     two kinds are secondary.
  3  transfer (Q68): gains over h on the occl-mixed encoders, averaged over fill seeds and encoder seeds, next to
     f_flux; and every fill seed x encoder seed on its own.

Writes <DATA_ROOT>/stage4/eval/<--out>/{ranks.npz, results.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from itertools import combinations

import numpy as np
import torch
from learned_fill import (
    KINDS,
    OUT,
    SEEDS,
    encode_filled,
    held_out,
    load_fill,
    run_name,
    weights_hash,
)

# isort: split
# (learned_fill comes first: it puts stage 3's folder on sys.path)
from eval_phase1 import DTYPE, KS, dev_level
from hotel_encoder_dev import MASK_T
from phase1_common import (
    DEV,
    GAL,
    GALLERY_RUN,
    IMG_T,
    N_BOOT,
    SEED,
    encode,
    first_hit,
    first_hit_ranks,
    found,
    hidden_patches,
    load_encoder,
    local_path,
    splits,
    voc_bank,
)
from phase1_common import OUT as STAGE3_OUT
from PIL import Image
from probe_inpainters import compare, cstr
from probe_levels import dstr, interval
from shapes import fill as paint_fill
from torch.utils.data import DataLoader, Dataset

LEVELS = ("medium", "high")
MIXED = tuple(f"occl-mixed-s{s}" for s in range(3))
ENCODERS = ("frozen", *MIXED)
FILLS = {k: tuple(run_name(k, s) for s in SEEDS) for k in KINDS}
GATE_ROWS = ("h", "f_flux", "c")
ROWS = (
    *GATE_ROWS,
    "mean_colour",
    "mean_texture",
    *(r for rs in FILLS.values() for r in rs),
)
DESC = {
    "h": "mean-mask query",
    "f_flux": "one FLUX fill",
    "c": "clean query",
    "mean_colour": "sanity: mean colour, colour's way",
    "mean_texture": "mean colour, texture's way",
    "colour": "learned colour",
    "texture": "learned texture",
    "token": "learned token",
}
# GPU type -> (dev ranks, their keys for h / f_flux / c, held-out ranks), all saved by stage 3's scripts
PROBES = STAGE3_OUT / "probes"
REFS = {
    "NVIDIA A100 80GB PCIe": (
        PROBES / "score_dev2" / "dev",
        dict(zip(GATE_ROWS, GATE_ROWS)),
        STAGE3_OUT / "phase1_eval" / "phase1",
    ),
    "NVIDIA RTX A4000": (
        PROBES / "a4000_reference" / "levels",
        {"h": "h", "f_flux": "f0", "c": "c"},
        PROBES / "a4000_reference" / "phase1",
    ),
}


class DevFills(Dataset):
    """Dev query i -> the photo painted with each given colour and with its own mean colour (len + 1, 3, 224, 224),
    its hidden region (1, 224, 224) and hidden patches (196) in the encoder's frame, its mean colour (3, uint8)."""

    def __init__(self, paths, holes, colours):
        self.paths, self.holes, self.colours = paths, holes, colours

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = np.array(Image.open(self.paths[i]).convert("RGB"))
        mask = Image.open(self.holes[i]).convert("L")
        hole = np.asarray(mask) > 127
        own = a[~hole].mean(0).astype(np.uint8)
        painted = [
            paint_fill(a, hole, np.random.default_rng(0), (f"#{r:02x}{g:02x}{b:02x}",))[
                0
            ]
            for r, g, b in (*self.colours, own)
        ]
        small = np.asarray(MASK_T(mask)) > 127
        return (
            torch.stack([IMG_T(Image.fromarray(p)) for p in painted]),
            torch.from_numpy(small)[None],
            hidden_patches(small),
            torch.from_numpy(own),
        )


def dev_inputs(q_ids, lvl, colours, workers):
    """Everything the rows of one level need, as CPU tensors (photos in fp16, as stage 3)."""
    d = dev_level(q_ids, lvl, workers)
    with open(DEV / "queries" / "true_paste" / lvl / "manifest.csv") as f:
        m = {r["image_id"]: r for r in csv.DictReader(f)}
    ds = DevFills([m[i]["path"] for i in q_ids], [m[i]["hole"] for i in q_ids], colours)
    painted, hole, hidden, own = [], [], [], []
    for a, b, c, e in DataLoader(ds, batch_size=50, num_workers=workers):
        painted.append(a.half())
        hole.append(b)
        hidden.append(c)
        own.append(e)
    painted = torch.cat(painted)
    x = {"h": d["mean"], "f_flux": d["flux"], "c": d["clean"]}
    x.update({r: painted[:, k].contiguous() for k, r in enumerate(FILLS["colour"])})
    x["mean_colour"] = painted[:, -1].contiguous()
    return x, torch.cat(hole), torch.cat(hidden), torch.cat(own)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=int, default=0, help="first N dev queries (smoke)")
    ap.add_argument(
        "--out", default="rung1", help="folder under <DATA_ROOT>/stage4/eval"
    )
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    if gpu not in REFS:
        raise SystemExit(f"REFUSED: no saved reference ranks from an {gpu}")
    ref_dir, ref_key, held_ref = REFS[gpu]
    for d in (ref_dir, held_ref):
        assert json.loads((d / "summary.json").read_text())["gpu"] == gpu, d
    out = OUT / "eval" / args.out
    t0 = time.time()

    # ---- inputs
    fills = {r: load_fill(r) for rs in FILLS.values() for r in rs}
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        g_hotel = np.array([int(r["hotel_id"]) for r in csv.DictReader(f)])
    gvec = torch.from_numpy(
        np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")
    ).cuda()
    assert gvec.shape == (len(g_hotel), 512), gvec.shape
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))[: args.limit or None]
    n = len(dev)
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    colours = [fills[r][0].rgb8()[0, 0].tolist() for r in FILLS["colour"]]
    inputs = {lvl: dev_inputs(q_ids, lvl, colours, args.workers) for lvl in LEVELS}
    _, _, val = splits()
    paths = val[val["query"]].path.to_numpy()
    held_gal = torch.from_numpy(np.load(GAL)).float()
    held = {b: held_out(paths, voc_bank(b.lower()), args.workers) for b in ("A", "B")}
    print(
        f"dev {n} queries, held-out {len(paths)}, on {gpu}, fp16; inputs built, {time.time() - t0:.0f} s",
        flush=True,
    )

    # ---- the gate: known rows only, no new number
    rank, vecs, encs = (
        {},
        {},
        {},
    )  # rank: (encoder, level, row) -> first-hit rank (0 = not in the top 100)

    def dev_rank(e, lvl, row, v):
        rank[e, lvl, row] = first_hit_ranks(v, gvec, q_hotel, g_hotel)
        if e == "frozen":
            vecs[lvl, row] = v

    ref, good = np.load(ref_dir / "ranks.npz"), []

    def gate(label, new, old):
        same = bool((new == old).all())
        good.append(same)
        print(
            f"GATE {label:<32} {cstr(compare(new, old))} -> {'OK' if same else 'FAIL'}",
            flush=True,
        )

    for e in ENCODERS:
        encs[e] = load_encoder(e)[0].__self__
        for lvl in LEVELS:
            for row in GATE_ROWS:
                dev_rank(
                    e, lvl, row, encode(encs[e].vector, inputs[lvl][0][row], DTYPE)
                )
                gate(
                    f"{e} {lvl} {row}",
                    rank[e, lvl, row],
                    ref[f"{e}|{lvl}|{ref_key[row]}"][:n],
                )
    frozen = encs["frozen"]
    held_rank = {}
    for q, key in (("mean", "h"), ("clean", "c")):
        for b in held:
            held_rank[b, key] = first_hit(
                encode(frozen.vector, held[b][q], DTYPE), val, held_gal
            )
        gate(
            f"frozen held-out VOC-B {key}",
            held_rank["B", key],
            np.load(held_ref / "ranks.npz")[f"frozen|held||{q}"],
        )
    print(
        f"GATE {sum(good)} of {len(good)} rows with 100% identical ranks, references from an {gpu}"
    )
    if not all(good) and not args.limit:
        raise SystemExit("GATE FAILED: nothing scored")

    sha = weights_hash(frozen)
    assert all(ck["encoder_sha256"] == sha for _, ck in fills.values()), (
        "a fill was trained through other weights"
    )
    print(
        f"frozen encoder sha256 {sha[:16]}: the same as in all {len(fills)} training runs"
    )

    # ---- held-out hotels, and the kind that is compared with FLUX
    def rec(r):
        return [100 * float(found(r, K).mean()) for K in KS]

    def cells(v):
        return " / ".join(f"{x:5.1f}" for x in v)

    for r, (f, _) in fills.items():
        for b, q in held.items():
            v = encode_filled(f, frozen, q["clean"], q["hole"], q["hidden"], DTYPE)
            held_rank[b, r] = first_hit(v, val, held_gal)
    print("\n=== HELD-OUT HOTELS, 500 queries, frozen encoder. R@1 / R@10 / R@100")
    print(
        f"  {'row':<14}{'VOC-A (picked the checkpoints)':<34}{'VOC-B (picked nothing)'}"
    )
    for r in ("h", "c", *fills):
        note = (
            f"   best.pt step {fills[r][1]['step']}, logged VOC-A {fills[r][1]['val']}"
            if r in fills
            else ""
        )
        print(
            f"  {r:<14}{cells(rec(held_rank['A', r])):<34}{cells(rec(held_rank['B', r]))}{note}"
        )
    held_mean = {}
    for k, rs in FILLS.items():
        held_mean[k] = {
            b: float(np.mean([rec(held_rank[b, r])[1] for r in rs])) for b in held
        }
        print(
            f"  {k:<8} R@10 averaged over the seeds: VOC-A {held_mean[k]['A']:.2f}, VOC-B {held_mean[k]['B']:.2f}"
        )
    picked = max(KINDS, key=lambda k: (round(held_mean[k]["B"], 6), held_mean[k]["A"]))
    others = [k for k in KINDS if k != picked]
    print(f"KIND PICKED on the held-out hotels for the comparison with FLUX: {picked}")

    # ---- dev, the new rows
    for e, enc in encs.items():
        for lvl, (x, hole, hidden, own) in inputs.items():
            for row in ("mean_colour", *FILLS["colour"]):
                dev_rank(e, lvl, row, encode(enc.vector, x[row], DTYPE))
            for row in (*FILLS["texture"], *FILLS["token"]):
                dev_rank(
                    e,
                    lvl,
                    row,
                    encode_filled(fills[row][0], enc, x["h"], hole, hidden, DTYPE),
                )
            f = fills[FILLS["colour"][0]][0]  # for its normalisation only
            c = ((own.float()[:, :, None, None] / 255).cuda() - f.mean) / f.std
            y = torch.where(hole.cuda(), c, x["h"].cuda().float()).half().cpu()
            dev_rank(e, lvl, "mean_texture", encode(enc.vector, y, DTYPE))
    print("\n=== SANITY")
    sane = []
    for e in ENCODERS:
        for lvl, (x, *_) in inputs.items():
            px = torch.equal(x["mean_colour"], x["h"])
            same = bool((rank[e, lvl, "mean_colour"] == rank[e, lvl, "h"]).all())
            sane.append(px and same)
            print(
                f"  {e:<14} {lvl:<7} mean colour, colour's way, against h: {'identical pixels' if px else 'PIXELS DIFFER'}, "
                f"{'identical ranks' if same else 'RANKS DIFFER'}; texture's way against h: "
                f"{cstr(compare(rank[e, lvl, 'mean_texture'], rank[e, lvl, 'h']))}"
            )
    if not all(sane):
        raise SystemExit(
            "SANITY FAILED: the colour rows are not made like the mean-mask query"
        )

    # ---- numbers
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    table, summary = (
        [],
        {
            "held_out": {},
            "recall": {},
            "gain": {},
            "flux_minus_fill": {},
            "transfer": {},
        },
    )
    for (b, r), rk in held_rank.items():
        summary["held_out"][f"VOC-{b}|{r}"] = rec(rk)
    for (e, lvl, r), rk in rank.items():
        summary["recall"][f"{e}|{lvl}|{r}"] = rec(rk)
        table += [
            ["recall", e, lvl, r, f"R@{K}", v, "", ""] for K, v in zip(KS, rec(rk))
        ]

    def hit(e, lvl, rows, K=10):
        """Per query: the hit at K averaged over the given rows (one row, or the seeds of a fill)."""
        rows = (rows,) if isinstance(rows, str) else rows
        return np.mean([found(rank[e, lvl, r], K) for r in rows], 0)

    def diff(d, kind, e, lvl, name):
        t = interval(d, boot)
        table.append([kind, e, lvl, name, "R@10", 100 * float(d.mean()), t[1], t[2]])
        return t

    print(f"\n=== DEV, {n} queries. R@1 / R@10 / R@100 (percent)")
    for e in ENCODERS:
        for lvl in LEVELS:
            print(f"-- {e}, {lvl}")
            for r in ("h", *KINDS, "f_flux", "c", "mean_colour", "mean_texture"):
                rs = FILLS.get(r, (r,))
                a = np.array([rec(rank[e, lvl, s]) for s in rs])
                line = f"  {r:<14}{DESC[r]:<36}{cells(a.mean(0))}"
                if len(rs) > 1:
                    line += f"   (R@10 seeds {', '.join(f'{v:.1f}' for v in a[:, 1])}, std {a[:, 1].std(ddof=1):.1f})"
                print(line)

    note = f"percentage points [95% paired bootstrap, {N_BOOT} resamples, seed {SEED}]; * = the interval excludes 0"
    print(
        f"\n=== READING 1, gain over the mean-mask query (Q71), frozen encoder, R@10, {note}"
    )
    for lvl in LEVELS:
        h = hit("frozen", lvl, "h")
        for k in KINDS:
            t = diff(hit("frozen", lvl, FILLS[k]) - h, "gain", "frozen", lvl, k)
            s = [
                diff(hit("frozen", lvl, r) - h, "gain", "frozen", lvl, r)
                for r in FILLS[k]
            ]
            up = sum(bool(v[3] and v[1] >= 0) for v in s)
            down = sum(bool(v[3] and v[2] <= 0) for v in s)
            verdict = (
                "GAINS" if t[3] and t[1] >= 0 else "LOSES" if t[3] else "no gain shown"
            )
            print(
                f"  {lvl:<7}{k:<8}{dstr(t)}  {verdict:<14} {up} of 3 seeds above 0, {down} below: "
                + "  ".join(map(dstr, s))
            )
            summary["gain"][f"{lvl}|{k}"] = {
                "value": t,
                "seeds": s,
                "above_0": up,
                "below_0": down,
                "verdict": verdict,
            }
        for r in ("f_flux", "c", "mean_texture"):
            t = diff(hit("frozen", lvl, r) - h, "gain", "frozen", lvl, r)
            print(f"  {lvl:<7}{r:<13}{dstr(t)}  (for reference)")
            summary["gain"][f"{lvl}|{r}"] = {"value": t}

    print(
        f"\n=== READING 2, is rung 1 enough (Q65): FLUX fill minus learned fill, frozen encoder, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        for k in (picked, *others):
            t = diff(
                hit("frozen", lvl, "f_flux") - hit("frozen", lvl, FILLS[k]),
                "flux_minus_fill",
                "frozen",
                lvl,
                k,
            )
            s = [
                diff(
                    hit("frozen", lvl, "f_flux") - hit("frozen", lvl, r),
                    "flux_minus_fill",
                    "frozen",
                    lvl,
                    r,
                )
                for r in FILLS[k]
            ]
            main_row = lvl == "high" and k == picked
            print(
                f"  {lvl:<7}{k:<8}{dstr(t)}  {'<< DECIDES' if main_row else 'secondary '}  seeds: "
                + "  ".join(map(dstr, s))
            )
            summary["flux_minus_fill"][f"{lvl}|{k}"] = {
                "value": t,
                "seeds": s,
                "decides": main_row,
            }
            if main_row:
                ahead = t[3] and t[1] >= 0
                summary["rung_2_needed"] = bool(ahead)
                print(
                    "     -> "
                    + (
                        "FLUX is still ahead: rung 2 is needed"
                        if ahead
                        else "FLUX is not shown to be ahead: the work stops at rung 1"
                    )
                )

    print(
        f"\n=== READING 3, transfer (Q68): gain over h on the occl-mixed encoders, R@10, {note}"
    )
    for lvl in LEVELS:
        for k in ("f_flux", *KINDS):
            rs = FILLS.get(k, (k,))
            t = diff(
                np.mean([hit(e, lvl, rs) - hit(e, lvl, "h") for e in MIXED], 0),
                "transfer",
                "occl-mixed",
                lvl,
                k,
            )
            print(f"  {lvl:<7}{k:<8}{dstr(t)}")
            one = {}
            for r in rs:
                one[r] = [
                    diff(hit(e, lvl, r) - hit(e, lvl, "h"), "transfer", e, lvl, r)
                    for e in MIXED
                ]
                print(
                    f"      {r:<11} on encoder s0, s1, s2: "
                    + "  ".join(map(dstr, one[r]))
                )
            summary["transfer"][f"{lvl}|{k}"] = {"value": t, "each": one}

    # ---- what was learned (description, no reading)
    print("\n=== WHAT WAS LEARNED")
    learned = {}
    for k, rs in FILLS.items():
        p = [next(iter(fills[r][0].state_dict().values())).float().cpu() for r in rs]
        pairs = list(combinations(range(len(rs)), 2))
        q = [vecs["high", r] for r in rs]
        same = [float((q[i] * q[j]).sum(-1).mean()) for i, j in pairs]
        if k == "token":
            own = [round(float(v.norm()), 3) for v in p]
            alike = [
                round(float(torch.cosine_similarity(p[i], p[j], 0)), 4)
                for i, j in pairs
            ]
            text = f"norms {own}, cosine between seeds {alike}"
        else:
            own = [[round(c, 1) for c in (255 * v.mean((1, 2))).tolist()] for v in p]
            text = f"mean RGB {own}"
            if k == "texture":
                spread = [round(float(255 * v.std()), 1) for v in p]
                alike = [
                    round(float(np.corrcoef(p[i].flatten(), p[j].flatten())[0, 1]), 4)
                    for i, j in pairs
                ]
                text += f", standard deviation of the pixels {spread}, correlation between seeds {alike}"
            else:
                alike = [
                    round(255 * float((p[i] - p[j]).abs().max()), 1) for i, j in pairs
                ]
                text += f", largest channel difference between seeds {alike}"
        learned[k] = {"own": own, "between_seeds": alike, "query_cosine_high": same}
        print(
            f"  {k:<8}{text}; dev high, cosine between the seeds' filled queries {[round(s, 4) for s in same]}"
        )
    summary["learned"] = learned
    print(
        "  similarity of the query's vector to the clean query's, frozen encoder (what the training raises):"
    )
    summary["cosine_to_clean"] = {}
    for lvl in LEVELS:
        cos = {r: float((vecs[lvl, r] * vecs[lvl, "c"]).sum(-1).mean()) for r in ROWS}
        summary["cosine_to_clean"][lvl] = cos
        by = {
            k: np.mean([cos[r] for r in FILLS.get(k, (k,))])
            for k in ("h", *KINDS, "f_flux")
        }
        print(f"    {lvl:<7}" + "  ".join(f"{k} {v:.4f}" for k, v in by.items()))

    # ---- save
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "ranks.npz",
        **{"|".join(k): v for k, v in rank.items()},
        **{f"frozen|held_VOC-{b}|{r}": v for (b, r), v in held_rank.items()},
    )
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kind", "encoder", "level", "row", "metric", "value", "lo", "hi"])
        w.writerows(table)
    info = {
        "gpu": gpu,
        "precision": "fp16",
        "n_dev": n,
        "limit": args.limit,
        "gate": {"rows": len(good), "identical": sum(good)},
        "encoder_sha256": sha,
        "picked_kind": picked,
        "held_out_R@10_mean": held_mean,
        "runs": {
            r: {"step": ck["step"], "val": ck["val"], "args": ck["args"]}
            for r, (_, ck) in fills.items()
        },
        "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
        **summary,
    }
    (out / "summary.json").write_text(json.dumps(info, indent=1))
    print(
        "\nEVAL DONE" + (f" (smoke: first {n} queries)" if args.limit else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()
