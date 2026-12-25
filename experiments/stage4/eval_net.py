"""Stage 4, rung 2: score the fills that depend on the photo, and their pixel-loss controls, on the held-out hotels and
on dev (notes/specs/stage4.md, "Rung 2: design"). Reporting only: nothing is tuned here, and the readings below were
fixed before any dev number of rung 2 existed. Dev is scored once: the script refuses to write over its results.

  python experiments/stage4/eval_net.py              # on the GPU type that scored rung 1 (an A100), minutes
  python experiments/stage4/eval_net.py --smoke 40   # code path only: first 40 dev queries, the runs named smoke2-*

Queries, gallery, preprocessing, fp16 autocast, metric and paired bootstrap (10,000 resamples, seed 0) are rung 1's
(eval_fill.py, imported). Encoders: `frozen` and occl-mixed-s0 to -s2, always against the frozen gallery.

Rows on dev, `medium` and `high`: the mean-mask query (h), the four kinds of fill_net.py and their controls trained
on a pixel loss (`-px`), three seeds each, rung 1's learned texture, one FLUX fill, the clean query (c).

How a fill gets into a dev query: in the encoder's 224-pixel frame, as rung 1's texture. The dev mean-mask query is
made at the photo's own size, then resized and cropped; the hidden region goes through the same resize and crop
(nearest neighbour, MASK_T); fill_net.make_filled(), the function used in training, does the rest, with rounding. The
mean-mask queries are stored in fp16, so they are first put back on their whole 8-bit levels, which is exact. The fill
is always made with the frozen encoder, also when an occl-mixed encoder scores the filled query.

GATE, before any new number is computed, 100% of queries identical or the script stops: rung 1's own gate (h, FLUX
fill and clean query on all four encoders and both levels, and the frozen encoder's held-out rows), and rung 1's
learned textures recomputed here against the ranks saved by rung 1.
SANITY, enforced: a zero residual through the path above gives the mean-mask query's pixels and ranks.

Held-out hotels, scored before any new dev row: the 500 queries with VOC-A occlusion masks (which picked the
checkpoints) and with VOC-B (which picked nothing). THE KIND compared with FLUX is the one of the four kinds, not the
controls, with the best R@10 on VOC-B averaged over its seeds (ties: VOC-A).

THE READINGS, R@10, each with one paired-bootstrap interval over the queries, a hit averaged over the three seeds:
  1  gain of each kind over h, `medium` and `high`, frozen encoder (Q71).
  2  FLUX fill minus the picked kind, `high`, frozen encoder (Q65): decides whether rung 3 is needed.
  3  transfer (Q68): gain over h on the occl-mixed encoders, averaged over fill seeds and encoder seeds.
  4  the picked kind minus rung 1's learned texture, `high`, frozen encoder; the other kinds beside it.
  5  each kind minus its pixel-loss control (Q66), and each kind with a network minus `resid`.
"x of 3 seeds": each seed of the kind on its own, against the other side as it is in the main reading (averaged over
its own seeds in readings 4 and 5), counted if its whole interval lies above zero.

Writes <DATA_ROOT>/stage4/eval/rung2/{ranks.npz, results.csv, summary.json, picks.npz}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from itertools import combinations

import numpy as np
import torch
from fill_net import (
    KINDS,
    NETS,
    RUNS2,
    K,
    NetFill,
    fill_queries,
    load_net,
    make_filled,
    pick_queries,
    region_colour,
    run_name,
)
from learned_fill import (
    OUT,
    SEEDS,
    encode_filled,
    held_out,
    load_fill,
    weights_hash,
)

from train_net import SETTINGS, TEXTURE_LR

# isort: split
# (fill_net and learned_fill come first: they put stage 3's folder on sys.path)
from eval_fill import (
    ENCODERS,
    GATE_ROWS,
    LEVELS,
    MIXED,
    REFS,
    dev_inputs,
)
from eval_fill import FILLS as RUNG1
from eval_phase1 import DTYPE, KS
from phase1_common import (
    DEV,
    GAL,
    GALLERY_RUN,
    N_BOOT,
    SEED,
    encode,
    first_hit,
    first_hit_ranks,
    found,
    load_encoder,
    local_path,
    splits,
    voc_bank,
)
from probe_inpainters import compare, cstr
from probe_levels import dstr
from probe_levels import interval as stage3_interval

TEXTURES = RUNG1["texture"]  # rung 1's runs texture-s0 to -s2
CONTROLS = tuple(f"{k}-px" for k in KINDS)
GROUPS = (*KINDS, *CONTROLS)
FILLS = {
    g: tuple(run_name(g.removesuffix("-px"), s, g.endswith("-px")) for s in SEEDS)
    for g in GROUPS
}
ROWSETS = {**FILLS, "texture": TEXTURES}  # row in the tables -> its seeds
DESC = {
    "h": "mean-mask query",
    "resid": "residual texture",
    "colournet": "colour shift per photo",
    "texnet": "shift + mix of textures per photo",
    "texenc": "as texnet, from the encoder's vector",
    **{f"{k}-px": f"control: {k}, pixel loss" for k in KINDS},
    "texture": "rung 1's learned texture",
    "f_flux": "one FLUX fill",
    "c": "clean query",
}


def zero_fill(kind: str) -> NetFill:
    """A fill whose residual is zero: untrained network (last layer zero), textures set to zero."""
    f = NetFill(kind).cuda().eval()
    with torch.no_grad():
        for p in f.texture_parameters():
            p.zero_()
    return f


def interval(d, boot):
    """Stage 3's interval() -> (value, lo, hi, excludes 0), with "excludes 0" decided in whole numbers. The hits here are
    averages over seeds and encoders, so thirds or ninths; their rounding error can move a bound of exactly 0."""
    val, lo, hi, _ = stage3_interval(d, boot)
    nine = np.rint(9 * d).astype(np.int64)
    assert np.allclose(nine, 9 * d)
    a, b = np.percentile(nine[boot].sum(1), [2.5, 97.5])
    return val, lo, hi, bool(a > 0 or b < 0)


def corr(a, b) -> float:
    return float(np.corrcoef(a.flatten().numpy(), b.flatten().numpy())[0, 1])


@torch.no_grad()
def milliseconds(fn, reps: int) -> float:
    """Milliseconds per call on this GPU, after a warm-up."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / reps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", type=int, default=0, help="first N dev queries only")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    if gpu not in REFS:
        raise SystemExit(f"REFUSED: no saved reference ranks from an {gpu}")
    ref_dir, ref_key, held_ref = REFS[gpu]
    for d in (ref_dir, held_ref, OUT / "eval" / "rung1"):
        assert json.loads((d / "summary.json").read_text())["gpu"] == gpu, d
    out = OUT / "eval" / ("rung2-smoke" if args.smoke else "rung2")
    if (out / "ranks.npz").exists() and not args.smoke:
        raise SystemExit(f"REFUSED: dev is scored once, and {out.name} has results")
    t0 = time.time()

    # ---- inputs
    fills = {}
    for g, rs in FILLS.items():
        for r in rs:
            name = f"smoke2-{g}" if args.smoke else r
            fills[r] = load_net(name)
            a = fills[r][1]["args"]
            assert run_name(a["kind"], 0, a["pixel"]) == run_name(
                g.removesuffix("-px"), 0, g.endswith("-px")
            ), (r, a)
            end = json.loads((RUNS2 / name / "log.jsonl").read_text().splitlines()[-1])
            assert end["event"] == "end" and end["encoder_unchanged"], name
            assert end["encoder_grads"] == 0, name
            assert args.smoke or a["seed"] == int(r.split("-")[1][1:]), (r, a)
    if not args.smoke:  # a kind and its control: the same settings, and the picked ones
        for r, (_, ck) in fills.items():
            a = ck["args"]
            assert (a["lr"], a["steps"]) == SETTINGS[a["kind"]], (r, a)
            assert (a["texture_lr"], a["p"], a["workers"]) == (TEXTURE_LR, 64, 12), a
    rung1 = {r: load_fill(r) for r in (*TEXTURES, *RUNG1["colour"])}
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        g_hotel = np.array([int(r["hotel_id"]) for r in csv.DictReader(f)])
    gvec = torch.from_numpy(
        np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")
    ).cuda()
    assert gvec.shape == (len(g_hotel), 512), gvec.shape
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))[: args.smoke or None]
    n = len(dev)
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    # rung 1's function also paints its three colours; they are not used here
    colours = [rung1[r][0].rgb8()[0, 0].tolist() for r in RUNG1["colour"]]
    inputs = {lvl: dev_inputs(q_ids, lvl, colours, args.workers) for lvl in LEVELS}
    _, _, val = splits()
    paths = val[val["query"]].path.to_numpy()
    held_gal = torch.from_numpy(np.load(GAL)).float()
    held = {b: held_out(paths, voc_bank(b.lower()), args.workers) for b in ("A", "B")}
    print(
        f"dev {n} queries, held-out {len(paths)}, on {gpu}, fp16; inputs built, {time.time() - t0:.0f} s",
        flush=True,
    )

    # ---- the gate: known rows only
    rank, vecs, good = {}, {}, []
    encs = {e: load_encoder(e)[0].__self__ for e in ENCODERS}
    frozen = encs["frozen"]

    def dev_rank(e, lvl, row, v):
        rank[e, lvl, row] = first_hit_ranks(v, gvec, q_hotel, g_hotel)
        if e == "frozen":
            vecs[lvl, row] = v

    def gate(label, new, old):
        same = bool((new == old).all())
        good.append(same)
        print(
            f"GATE {label:<36} {cstr(compare(new, old))} -> {'OK' if same else 'FAIL'}",
            flush=True,
        )

    ref = np.load(ref_dir / "ranks.npz")
    ref1 = np.load(OUT / "eval" / "rung1" / "ranks.npz")
    for e in ENCODERS:
        for lvl, (x, hole, hidden, _) in inputs.items():
            for row in GATE_ROWS:
                dev_rank(e, lvl, row, encode(encs[e].vector, x[row], DTYPE))
                gate(
                    f"{e} {lvl} {row}",
                    rank[e, lvl, row],
                    ref[f"{e}|{lvl}|{ref_key[row]}"][:n],
                )
            for r in TEXTURES:
                v = encode_filled(rung1[r][0], encs[e], x["h"], hole, hidden, DTYPE)
                dev_rank(e, lvl, r, v)
                gate(f"{e} {lvl} {r}", rank[e, lvl, r], ref1[f"{e}|{lvl}|{r}"][:n])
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
    for r in TEXTURES:
        for b, q in held.items():
            v = encode_filled(
                rung1[r][0], frozen, q["clean"], q["hole"], q["hidden"], DTYPE
            )
            held_rank[b, r] = first_hit(v, val, held_gal)
            gate(
                f"frozen held-out VOC-{b} {r}",
                held_rank[b, r],
                ref1[f"frozen|held_VOC-{b}|{r}"],
            )
    print(
        f"GATE {sum(good)} of {len(good)} rows with 100% identical ranks, references from an {gpu}"
    )
    if not all(good) and not args.smoke:
        raise SystemExit("GATE FAILED: nothing scored")
    sha = weights_hash(frozen)
    assert all(ck["encoder_sha256"] == sha for _, ck in fills.values()), (
        "a fill was trained through other weights"
    )
    print(
        f"frozen encoder sha256 {sha[:16]}: the same as in all {len(fills)} training runs"
    )

    # ---- sanity: a zero residual through rung 2's path
    zero = {k: zero_fill(k) for k in KINDS}

    def levels_back(x):
        """The fp16 mean-mask queries on their exact 8-bit levels, as float32 CPU tensors."""
        z = zero["resid"]
        return torch.cat([z.snap(b.cuda().float()).cpu() for b in x.split(100)])

    def filled(f, lvl):
        """The dev queries of one level with this fill, stored as fp16 like every dev query, on the GPU."""
        return fill_queries(f, frozen, exact[lvl], inputs[lvl][1]).half().cuda()

    print("\n=== SANITY, a zero residual through rung 2's path against h")
    exact, sane = {}, []
    for lvl, (x, hole, _, own) in inputs.items():
        exact[lvl] = levels_back(x["h"])
        h = x["h"].cuda()
        same = [torch.equal(exact[lvl].half().cuda(), h)]
        same += [torch.equal(filled(zero[k], lvl), h) for k in KINDS]
        c = torch.cat(
            [
                region_colour(a.cuda(), b.cuda())
                for a, b in zip(exact[lvl].split(100), hole.split(100))
            ]
        )
        seen = 255 * (c[..., None, None] - zero["resid"].levels[:, :1, None])
        seen = (seen * zero["resid"].std).round()[..., 0, 0].cpu()
        painted = 100 * float((seen == own).all(1).float().mean())
        y = filled(zero["resid"], lvl)
        for e, enc in encs.items():
            v = first_hit_ranks(encode(enc.vector, y, DTYPE), gvec, q_hotel, g_hotel)
            ok = bool((v == rank[e, lvl, "h"]).all())
            sane.append(ok and all(same))
            print(
                f"  {e:<14} {lvl:<7} {'identical pixels, all kinds' if all(same) else f'PIXELS DIFFER {same}'}, "
                f"{'identical ranks' if ok else 'RANKS DIFFER'}"
            )
        print(
            f"  {lvl}: hidden region {100 * hole.float().mean():.1f}% of what the encoder sees; the mean colour read "
            f"off the query is the painted one in {painted:.1f}% of queries"
        )
    if not all(sane):
        raise SystemExit("SANITY FAILED: a zero residual is not the mean-mask query")

    # ---- held-out hotels, and the kind that is compared with FLUX
    def rec(r):
        return [100 * float(found(r, k).mean()) for k in KS]

    def cells(v):
        return " / ".join(f"{x:5.1f}" for x in v)

    for r, (f, _) in fills.items():
        for b, q in held.items():
            y = fill_queries(f, frozen, q["mean"], q["hole"])
            held_rank[b, r] = first_hit(encode(frozen.vector, y, DTYPE), val, held_gal)
    print("\n=== HELD-OUT HOTELS, 500 queries, frozen encoder. R@1 / R@10 / R@100")
    print(
        f"  {'row':<17}{'VOC-A (picked the checkpoints)':<34}{'VOC-B (picked nothing)'}"
    )
    for r in ("h", "c", *TEXTURES, *fills):
        ck = fills[r][1] if r in fills else None
        note = (
            f"   best.pt step {ck['step']}, logged VOC-A {ck['val']}, loss {ck['val_loss']}, pixel loss {ck['val_px']}"
            if ck
            else ""
        )
        print(
            f"  {r:<17}{cells(rec(held_rank['A', r])):<34}{cells(rec(held_rank['B', r]))}{note}"
        )
    held_mean = {}
    for g, rs in ROWSETS.items():
        held_mean[g] = {
            b: float(np.mean([rec(held_rank[b, r])[1] for r in rs])) for b in held
        }
        print(
            f"  {g:<13} R@10 averaged over the seeds: VOC-A {held_mean[g]['A']:.2f}, VOC-B {held_mean[g]['B']:.2f}"
        )
    picked = max(KINDS, key=lambda k: (round(held_mean[k]["B"], 6), held_mean[k]["A"]))
    others = [k for k in KINDS if k != picked]
    print(
        f"KIND PICKED on the held-out hotels for the comparison with FLUX: {picked}",
        flush=True,
    )

    # ---- dev, the new rows
    change = {}
    for r, (f, _) in fills.items():
        for lvl in LEVELS:
            y = filled(f, lvl)
            for e, enc in encs.items():
                dev_rank(e, lvl, r, encode(enc.vector, y, DTYPE))
            hole = inputs[lvl][1].cuda().expand_as(y)
            std, lo = f.std.cpu().cuda(), f.levels[:, :1, None]
            px = 255 * (y.float() - lo) * std
            d = (px - 255 * (inputs[lvl][0]["h"].cuda().float() - lo) * std).abs()
            change[lvl, r] = {
                "mean_change_levels": round(float(d[hole].mean()), 1),
                "at_0_or_255_pct": round(
                    100 * float(((px < 0.5) | (px > 254.5))[hole].float().mean()), 1
                ),
            }
            del y, hole, px, d
    # saved before any reading is printed: dev is scored once, whatever happens below
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "ranks.npz",
        **{"|".join(k): v for k, v in rank.items()},
        **{f"frozen|held_VOC-{b}|{r}": v for (b, r), v in held_rank.items()},
    )
    print(
        f"\ndev rows encoded and ranks saved, {time.time() - t0:.0f} s since the start",
        flush=True,
    )

    # ---- numbers
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    table = []
    summary = {
        k: {}
        for k in (
            "held_out",
            "recall",
            "gain",
            "flux_minus_fill",
            "transfer",
            "minus_texture",
            "minus_control",
            "minus_resid",
        )
    }
    for (b, r), rk in held_rank.items():
        summary["held_out"][f"VOC-{b}|{r}"] = rec(rk)
    for (e, lvl, r), rk in rank.items():
        summary["recall"][f"{e}|{lvl}|{r}"] = rec(rk)
        table += [
            ["recall", e, lvl, r, f"R@{k}", v, "", ""] for k, v in zip(KS, rec(rk))
        ]

    def hit(e, lvl, row, k=10):
        """Per query: the hit at k of one row, averaged over its seeds if it has any."""
        return np.mean([found(rank[e, lvl, r], k) for r in ROWSETS.get(row, (row,))], 0)

    def read(d, reading, e, lvl, name):
        t = interval(d, boot)
        table.append([reading, e, lvl, name, "R@10", 100 * float(d.mean()), t[1], t[2]])
        return t

    def reading(key, e, lvl, a, b, sign=1):
        """The kind `a` against row `b`: the difference, and each seed of `a` on its own. sign -1: b minus a."""
        h = hit(e, lvl, b)
        name = f"{a} - {b}" if sign > 0 else f"{b} - {a}"
        t = read(sign * (hit(e, lvl, a) - h), key, e, lvl, name)
        s = [
            read(sign * (hit(e, lvl, r) - h), key, e, lvl, name.replace(a, r, 1))
            for r in ROWSETS.get(a, ())
        ]
        up = sum(bool(v[3] and v[1] >= 0) for v in s)
        down = sum(bool(v[3] and v[2] <= 0) for v in s)
        summary[key][f"{lvl}|{a}"] = {
            "value": t,
            "seeds": s,
            "above_0": up,
            "below_0": down,
        }
        tail = (
            f"  {up} of 3 seeds above 0, {down} below: " + "  ".join(map(dstr, s))
            if s
            else "  (for reference)"
        )
        return t, tail

    print(f"\n=== DEV, {n} queries. R@1 / R@10 / R@100 (percent)")
    for e in ENCODERS:
        for lvl in LEVELS:
            print(f"-- {e}, {lvl}")
            for r in ("h", *GROUPS, "texture", "f_flux", "c"):
                a = np.array([rec(rank[e, lvl, s]) for s in ROWSETS.get(r, (r,))])
                line = f"  {r:<14}{DESC[r]:<38}{cells(a.mean(0))}"
                if len(a) > 1:
                    line += f"   (R@10 seeds {', '.join(f'{v:.1f}' for v in a[:, 1])}, std {a[:, 1].std(ddof=1):.1f})"
                print(line)

    note = f"percentage points [95% paired bootstrap, {N_BOOT} resamples, seed {SEED}]; * = the interval excludes 0"

    def verdict(t, up="GAINS", down="LOSES", none="no gain shown"):
        return none if not t[3] else up if t[1] >= 0 else down

    print(
        f"\n=== READING 1, gain over the mean-mask query (Q71), frozen encoder, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        for g in (*GROUPS, "texture", "f_flux", "c"):
            t, tail = reading("gain", "frozen", lvl, g, "h")
            print(f"  {lvl:<7}{g:<14}{dstr(t)}  {verdict(t):<14}{tail}")

    print(
        f"\n=== READING 2, is rung 2 enough (Q65): FLUX fill minus the kind, frozen encoder, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        for g in (picked, *others, *CONTROLS, "texture"):
            t, tail = reading("flux_minus_fill", "frozen", lvl, g, "f_flux", -1)
            decides = lvl == "high" and g == picked
            summary["flux_minus_fill"][f"{lvl}|{g}"]["decides"] = decides
            print(
                f"  {lvl:<7}{g:<14}{dstr(t)}  {'<< DECIDES' if decides else 'secondary '}{tail}"
            )
            if decides:
                ahead = bool(t[3] and t[1] >= 0)
                summary["rung_3_needed"] = ahead
                print(
                    "     -> "
                    + (
                        "FLUX is still ahead: rung 3 is needed"
                        if ahead
                        else "FLUX is not shown to be ahead: the work stops at rung 2"
                    )
                )

    print(
        f"\n=== READING 3, transfer (Q68): gain over h on the occl-mixed encoders, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        for g in ("f_flux", *GROUPS, "texture"):

            def over(row):
                """Gain of one row over h, averaged over the three encoders."""
                return np.mean([hit(e, lvl, row) - hit(e, lvl, "h") for e in MIXED], 0)

            t = read(over(g), "transfer", "occl-mixed", lvl, g)
            s = [
                read(over(r), "transfer", "occl-mixed", lvl, r)
                for r in ROWSETS.get(g, ())
            ]
            up = sum(bool(v[3] and v[1] >= 0) for v in s)
            down = sum(bool(v[3] and v[2] <= 0) for v in s)
            each = {
                r: [
                    read(hit(e, lvl, r) - hit(e, lvl, "h"), "transfer", e, lvl, r)
                    for e in MIXED
                ]
                for r in ROWSETS.get(g, (g,))
            }
            summary["transfer"][f"{lvl}|{g}"] = {
                "value": t,
                "seeds": s,
                "above_0": up,
                "below_0": down,
                "each": each,
            }
            tail = f"{up} of 3 fill seeds above 0, {down} below" if s else ""
            print(f"  {lvl:<7}{g:<14}{dstr(t)}  {tail}")
            for r, v in each.items():
                print(
                    f"      {r:<16} on encoder s0, s1, s2: " + "  ".join(map(dstr, v))
                )

    print(
        f"\n=== READING 4, rung 2 minus rung 1's learned texture, frozen encoder, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        for g in (picked, *others):
            t, tail = reading("minus_texture", "frozen", lvl, g, "texture")
            main_row = lvl == "high" and g == picked
            print(
                f"  {lvl:<7}{g:<14}{dstr(t)}  {'<< picked kind' if main_row else 'secondary     '}{tail}"
            )

    print(
        f"\n=== READING 5a, each kind minus its pixel-loss control (Q66), frozen encoder, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        for g in KINDS:
            t, tail = reading("minus_control", "frozen", lvl, g, f"{g}-px")
            print(
                f"  {lvl:<7}{g:<14}{dstr(t)}  {verdict(t, 'AHEAD', 'BEHIND', 'no difference shown'):<20}{tail}"
            )
    print(
        f"\n=== READING 5b, each kind with a network minus `resid`, frozen encoder, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        for g in NETS:
            t, tail = reading("minus_resid", "frozen", lvl, g, "resid")
            print(
                f"  {lvl:<7}{g:<14}{dstr(t)}  {verdict(t, 'AHEAD', 'BEHIND', 'no difference shown'):<20}{tail}"
            )

    # ---- what was learned (description, no reading)
    print(
        "\n=== WHAT WAS LEARNED (dev `high`; dc and textures in 8-bit levels, 255 = the whole range)"
    )
    r1 = {r: rung1[r][0].pixels.detach().float().cpu() for r in TEXTURES}
    learned, picks = {}, {}
    for g, rs in FILLS.items():
        for r in rs:
            f, ck = fills[r]
            d = {
                "trained_numbers": sum(p.numel() for p in f.parameters()),
                "step": ck["step"],
                **{lvl: change[lvl, r] for lvl in LEVELS},
            }
            dc, w = pick_queries(f, frozen, exact["high"], inputs["high"][1])
            if dc is not None:
                picks[f"{r}|dc"] = dc.numpy()
                d["dc_min"] = [round(v, 1) for v in (255 * dc.min(0).values).tolist()]
                d["dc_max"] = [round(v, 1) for v in (255 * dc.max(0).values).tolist()]
                d["dc_mean"] = [round(v, 1) for v in (255 * dc.mean(0)).tolist()]
                d["dc_std"] = [round(v, 1) for v in (255 * dc.std(0)).tolist()]
            if w is not None:
                picks[f"{r}|w"] = w.numpy()
                ent = -(w * w.clamp(min=1e-12).log()).sum(1) / math.log(K)
                top = torch.bincount(w.argmax(1), minlength=K).float() / len(w)
                d["mix_entropy_mean"] = round(float(ent.mean()), 3)
                d["mix_entropy_range"] = [
                    round(float(ent.min()), 3),
                    round(float(ent.max()), 3),
                ]
                d["mix_mean_weights"] = [round(v, 3) for v in w.mean(0).tolist()]
                d["mix_weight_std_over_photos"] = [
                    round(v, 3) for v in w.std(0).tolist()
                ]
                d["mix_largest_weight_mean"] = round(float(w.max(1).values.mean()), 3)
                d["share_of_photos_led_by"] = [round(v, 3) for v in top.tolist()]
            if f.texture_parameters():
                t = f.textures.detach().float().cpu()
                d["texture_std"] = [round(255 * float(v.std()), 1) for v in t]
                d["texture_mean_rgb"] = [
                    [round(c, 1) for c in (255 * v.mean((1, 2))).tolist()] for v in t
                ]
                if len(t) > 1:
                    pairs = [corr(t[i], t[j]) for i, j in combinations(range(K), 2)]
                    d["texture_corr_mean_min_max"] = [
                        round(float(v), 3)
                        for v in (np.mean(pairs), min(pairs), max(pairs))
                    ]
                # one texture stands for the run: R, or the average mix over the dev queries
                one = t[0] if w is None else torch.einsum("k,kchw->chw", w.mean(0), t)
                d["average_mix_std"] = round(255 * float(one.std()), 1)
                d["corr_with_rung1_textures"] = [
                    round(corr(one, v), 3) for v in r1.values()
                ]
            learned[r] = d
            print(f"  {r}")
            for a, b in d.items():
                print(f"      {a:<28}{b}")
        q = [vecs["high", r] for r in rs]
        same = [
            round(float((q[i] * q[j]).sum(-1).mean()), 4)
            for i, j in combinations(range(len(rs)), 2)
        ]
        learned[f"{g}|cosine_between_seeds_high"] = same
        print(
            f"  {g}: cosine between the seeds' filled queries at dev `high` {same}",
            flush=True,
        )
    summary["learned"] = learned
    print(
        "  similarity of the query's vector to the clean query's, frozen encoder (what the embedding loss raises):"
    )
    summary["cosine_to_clean"] = {}
    for lvl in LEVELS:
        cos = {
            r: float((v * vecs[lvl, "c"]).sum(-1).mean())
            for (a, r), v in vecs.items()
            if a == lvl
        }
        summary["cosine_to_clean"][lvl] = cos
        print(
            f"    {lvl:<7}"
            + "  ".join(
                f"{g} {np.mean([cos[r] for r in ROWSETS.get(g, (g,))]):.4f}"
                for g in ("h", *GROUPS, "texture", "f_flux")
            )
        )

    # ---- extra cost at search time
    print(f"\n=== EXTRA COST AT SEARCH TIME, milliseconds per query on an {gpu}")
    x, hole = exact["high"].cuda(), inputs["high"][1].cuda()
    summary["milliseconds_per_query"] = {}

    def encoder_pass(m):
        with torch.autocast("cuda", DTYPE):
            frozen.vector(x[:m])

    big = min(100, n)
    rows = {"encoder (the search itself)": encoder_pass}
    for k in KINDS:
        f = fills[FILLS[k][0]][0]
        rows[k] = lambda m, f=f: make_filled(f, frozen, x[:m], hole[:m], True)
    for name, fn in rows.items():
        ms = [milliseconds(lambda: fn(m), 50) / m for m in (1, big)]
        summary["milliseconds_per_query"][name] = [round(v, 3) for v in ms]
        print(
            f"  {name:<30} one at a time {ms[0]:7.3f}, in batches of {big} {ms[1]:7.3f}"
        )

    # ---- save the rest
    np.savez(out / "picks.npz", **picks)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kind", "encoder", "level", "row", "metric", "value", "lo", "hi"])
        w.writerows(table)
    info = {
        "gpu": gpu,
        "precision": "fp16",
        "n_dev": n,
        "smoke": args.smoke,
        "gate": {"rows": len(good), "identical": sum(good)},
        "sanity": {"rows": len(sane), "identical": sum(sane)},
        "encoder_sha256": sha,
        "picked_kind": picked,
        "held_out_R@10_mean": held_mean,
        "runs": {
            r: {k: ck[k] for k in ("step", "val", "val_loss", "val_px", "args")}
            for r, (_, ck) in fills.items()
        },
        "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
        **summary,
    }
    (out / "summary.json").write_text(json.dumps(info, indent=1))
    print(
        "\nEVAL DONE" + (f" (smoke: first {n} queries)" if args.smoke else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()
