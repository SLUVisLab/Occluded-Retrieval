"""Stage 4, second encoder: score the nine fills trained through the occlusion-trained encoders, on the held-out
hotels and on dev (notes/specs/stage4.md, "Second encoder: design"). Reporting only: nothing is tuned here. Dev is
scored once: the script refuses to write over its results.

  python experiments/stage4/eval_enc2.py              # on the GPU type that scored rung 2 (an A100), minutes
  python experiments/stage4/eval_enc2.py --rehearse   # the whole script with rung 2's `resid` in place of the new fills

Queries, gallery, preprocessing, fp16 autocast, metric and paired bootstrap (10,000 resamples, seed 0) are those of
rungs 1 and 2 (eval_fill.py, eval_net.py). The gallery is the frozen encoder's for every encoder.

The fills are `resid-m<e>-s<f>`: trained through occl-mixed-s<e> with fill seed f (train_enc2.py). A fill of this kind
is a fixed texture, so no encoder is needed to make the filled query, only to score it. Its OWN encoder is the one it
was trained through; the three other encoders are OTHER encoders, and no table mixes the two.

GATE, before any new number is computed, 100% of queries identical or the script stops: the ranks saved by rung 2 of
the mean-mask query (h), the FLUX fill, the clean query (c), rung 2's `resid` and its pixel-loss control `resid-px`
(three seeds each), on all four encoders, `medium` and `high`; and rung 2's held-out rows of the frozen encoder.

Held-out hotels, printed before any new dev row: the 500 queries with VOC-A occlusion masks (which picked the
checkpoints) and with VOC-B (which picked nothing), each fill on its own encoder.

THE READINGS, R@10, each with one paired-bootstrap interval over the queries:
  1  gain over h, on the fill's own encoder. A query's hit is averaged over the nine (encoder, fill seed) pairs first.
  2  the same fills minus rung 2's `resid`, on the same encoders. `resid` is averaged over its three seeds.
  3  description only: gain over h on the encoders a fill was not trained through.
For scale, beside reading 1: the FLUX fill, the clean query, `resid` and `resid-px` minus h on the same encoders.

--rehearse needs no new fill and reads no new number: every dev row it makes is known, and must come out as saved.
Writes <DATA_ROOT>/stage4/eval/enc2/{ranks.npz, results.csv, summary.json}, or enc2-rehearsal/.
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch
from fill_net import RUNS2, NetFill, fill_queries, run_name
from learned_fill import OUT, SEEDS, held_out, weights_hash
from train_enc2 import MIXED, RUNS_ENC2, enc2_name
from train_net import SETTINGS, TEXTURE_LR

# isort: split
# (fill_net and learned_fill come first: they put stage 3's folder on sys.path)
from eval_fill import ENCODERS, GATE_ROWS, LEVELS, REFS, dev_inputs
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

RUNG2 = {
    "resid": tuple(run_name("resid", s) for s in SEEDS),
    "resid-px": tuple(run_name("resid", s, True) for s in SEEDS),
}
KNOWN = (*GATE_ROWS, *RUNG2["resid"], *RUNG2["resid-px"])
NEW = {(e, s): enc2_name(e, s) for e in MIXED for s in SEEDS}  # -> run
OWN = {r: e for (e, _), r in NEW.items()}  # run -> the encoder it was trained through
DESC = {
    "h": "mean-mask query",
    "f_flux": "one FLUX fill",
    "c": "clean query",
    "resid": "rung 2, trained through the frozen encoder",
    "resid-px": "its pixel-loss control, no encoder",
}
DEN = 18  # every reading is an average over at most 18 (fill, encoder) pairs


def interval(d, boot):
    """Stage 3's interval() -> (value, lo, hi, excludes 0), with "excludes 0" decided in whole numbers, as in
    eval_net.py: rounding errors can move a bound of exactly 0."""
    val, lo, hi, _ = stage3_interval(d, boot)
    whole = np.rint(DEN * d).astype(np.int64)
    assert np.allclose(whole, DEN * d)
    a, b = np.percentile(whole[boot].sum(1), [2.5, 97.5])
    return val, lo, hi, bool(a > 0 or b < 0)


def load_run(folder, name: str):
    """A finished run in `folder` -> (fill with its best checkpoint, checkpoint), after checking how it ended."""
    ck = torch.load(folder / name / "best.pt", map_location="cpu", weights_only=False)
    end = json.loads((folder / name / "log.jsonl").read_text().splitlines()[-1])
    assert end["event"] == "end" and end["encoder_unchanged"], name
    assert end["encoder_grads"] == 0 and ck["step"] > 0, name
    a = ck["args"]
    assert a["name"] == name and a["kind"] == "resid", (name, a)
    assert (a["lr"], a["steps"]) == SETTINGS["resid"], (name, a)
    assert (a["texture_lr"], a["p"], a["workers"]) == (TEXTURE_LR, 64, 12), (name, a)
    assert (a["val_every"], a["warmup"]) == (200, 100), (name, a)
    f = NetFill("resid")
    f.load_state_dict(ck["state"], strict=True)
    return f.cuda().eval(), ck


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rehearse", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    ref_dir = OUT / "eval" / "rung2"
    if (
        gpu not in REFS
        or gpu != json.loads((ref_dir / "summary.json").read_text())["gpu"]
    ):
        raise SystemExit(f"REFUSED: rung 2 has no saved ranks from an {gpu}")
    out = OUT / "eval" / ("enc2-rehearsal" if args.rehearse else "enc2")
    if (out / "ranks.npz").exists() and not args.rehearse:
        raise SystemExit(f"REFUSED: dev is scored once, and {out.name} has results")
    t0 = time.time()

    # ---- the encoders and the fills
    encs = {e: load_encoder(e)[0].__self__ for e in ENCODERS}
    sha = {e: weights_hash(m) for e, m in encs.items()}
    assert len(set(sha.values())) == len(ENCODERS), sha
    old = {r: load_run(RUNS2, r) for rs in RUNG2.values() for r in rs}
    for r, (_, ck) in old.items():
        assert ck["args"]["pixel"] == r.endswith("-px"), r
        assert ck["encoder_sha256"] == sha["frozen"], r
        assert ck["args"]["seed"] == int(r.split("-")[1][1:]), r
    if args.rehearse:
        new = {r: old[run_name("resid", s)] for (_, s), r in NEW.items()}
    else:
        new = {r: load_run(RUNS_ENC2, r) for r in OWN}
        for (e, s), r in NEW.items():
            ck = new[r][1]
            assert ck["args"]["seed"] == s and not ck["args"]["pixel"], r
            assert ck["encoder_sha256"] == sha[e], f"{r} not trained through {e}"
    print(
        f"{'REHEARSAL with rung 2 fills: ' if args.rehearse else ''}{len(new)} fills on {gpu}, fp16"
    )
    for e in ENCODERS:
        print(f"  {e:<14} sha256 {sha[e][:16]}")

    # ---- inputs
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        g_hotel = np.array([int(r["hotel_id"]) for r in csv.DictReader(f)])
    gvec = torch.from_numpy(
        np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")
    ).cuda()
    assert gvec.shape == (len(g_hotel), 512), gvec.shape
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    n = len(dev)
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    # rung 1's function also paints three colours; they are not used here
    inputs = {
        lvl: dev_inputs(q_ids, lvl, [(0, 0, 0)] * 3, args.workers) for lvl in LEVELS
    }
    _, _, val = splits()
    paths = val[val["query"]].path.to_numpy()
    held_gal = torch.from_numpy(np.load(GAL)).float()
    held = {b: held_out(paths, voc_bank(b.lower()), args.workers) for b in ("A", "B")}
    print(
        f"dev {n} queries, held-out {len(paths)}; inputs built, {time.time() - t0:.0f} s",
        flush=True,
    )

    # ---- how a query is filled and scored
    snap = old["resid-s0"][0].snap  # the same for every fill
    exact = {  # the fp16 mean-mask queries on their exact 8-bit levels
        lvl: torch.cat(
            [snap(b.cuda().float()).cpu() for b in inputs[lvl][0]["h"].split(100)]
        )
        for lvl in LEVELS
    }
    rank, cosine, held_rank, good = {}, {}, {}, []

    def score_dev(row, lvl, x):
        """One row on all four encoders: first-hit ranks, and the similarity to the clean query's vector."""
        for e, enc in encs.items():
            v = encode(enc.vector, x, DTYPE)
            rank[e, lvl, row] = first_hit_ranks(v, gvec, q_hotel, g_hotel)
            if row == "c":
                clean_vec[e, lvl] = v
            cosine[e, lvl, row] = float((v * clean_vec[e, lvl]).sum(-1).mean())

    def filled(f, lvl):
        """The dev queries of one level with this fill, stored in fp16 like every dev query. No encoder at hand."""
        return fill_queries(f, None, exact[lvl], inputs[lvl][1]).half()

    def score_held(e, b, row, x):
        held_rank[e, b, row] = first_hit(
            encode(encs[e].vector, x, DTYPE), val, held_gal
        )

    def filled_held(f, b):
        return fill_queries(f, None, held[b]["mean"], held[b]["hole"])

    # ---- the gate: known rows only
    ref = np.load(ref_dir / "ranks.npz")

    def gate(label, a, b):
        same = a.shape == b.shape and bool((a == b).all())
        good.append(same)
        print(
            f"GATE {label:<36} {cstr(compare(a, b))} -> {'OK' if same else 'FAIL'}",
            flush=True,
        )

    clean_vec = {}
    for lvl in LEVELS:
        for row in ("c", *(r for r in KNOWN if r != "c")):
            x = filled(old[row][0], lvl) if row in old else inputs[lvl][0][row]
            score_dev(row, lvl, x)
            for e in ENCODERS:
                gate(f"{e} {lvl} {row}", rank[e, lvl, row], ref[f"{e}|{lvl}|{row}"])
    for b in held:
        for e in ENCODERS:
            score_held(e, b, "h", held[b]["mean"])
            score_held(e, b, "c", held[b]["clean"])
        for r, (f, _) in old.items():
            y = filled_held(f, b)
            for e in ENCODERS:
                score_held(e, b, r, y)
        for r in ("h", "c", *old):
            gate(
                f"frozen held-out VOC-{b} {r}",
                held_rank["frozen", b, r],
                ref[f"frozen|held_VOC-{b}|{r}"],
            )
    print(
        f"GATE {sum(good)} of {len(good)} rows with 100% identical ranks, references from an {gpu}"
    )
    if not all(good):
        raise SystemExit("GATE FAILED: nothing scored")

    # ---- held-out hotels, before any new dev row
    def rec(r):
        return [100 * float(found(r, k).mean()) for k in KS]

    def cells(v):
        return " / ".join(f"{x:5.1f}" for x in v)

    for r, (f, _) in new.items():
        for b in held:
            score_held(OWN[r], b, r, filled_held(f, b))
    print(
        f"\n=== HELD-OUT HOTELS, {len(paths)} queries, each new fill on the encoder it was trained through. "
        "R@1 / R@10 / R@100"
    )
    print(f"  {'':<17}{'VOC-A (picked the checkpoints)':<34}VOC-B (picked nothing)")
    for e in MIXED:
        print(f"-- {e}")
        for r in ("h", "c", *RUNG2["resid"], *(r for r in new if OWN[r] == e)):
            line = f"  {r:<17}{cells(rec(held_rank[e, 'A', r])):<34}{cells(rec(held_rank[e, 'B', r]))}"
            if r in new:
                ck = new[r][1]
                line += f"   best.pt step {ck['step']}, logged VOC-A {ck['val']}, loss {ck['val_loss']}"
            elif r in old:
                line += "   (trained through the frozen encoder)"
            print(line)
    held_mean = {
        b: {
            "h": float(np.mean([rec(held_rank[e, b, "h"])[1] for e in MIXED])),
            "c": float(np.mean([rec(held_rank[e, b, "c"])[1] for e in MIXED])),
            "resid": float(
                np.mean(
                    [rec(held_rank[e, b, r])[1] for e in MIXED for r in RUNG2["resid"]]
                )
            ),
            "new_own": float(
                np.mean([rec(held_rank[e, b, r])[1] for r, e in OWN.items()])
            ),
        }
        for b in held
    }
    for b, v in held_mean.items():
        print(
            f"  VOC-{b}, R@10 averaged over the three encoders and the fill seeds: "
            + ", ".join(f"{k} {x:.2f}" for k, x in v.items()),
            flush=True,
        )

    # ---- dev, the new rows
    for r, (f, _) in new.items():
        for lvl in LEVELS:
            score_dev(r, lvl, filled(f, lvl))
    # saved before any reading is printed: dev is scored once, whatever happens below
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "ranks.npz",
        **{"|".join(k): v for k, v in rank.items()},
        **{f"{e}|held_VOC-{b}|{r}": v for (e, b, r), v in held_rank.items()},
    )
    print(
        f"\ndev rows encoded and ranks saved, {time.time() - t0:.0f} s since the start",
        flush=True,
    )
    if args.rehearse:  # every "new" row is one of rung 2's
        for (_, s), r in NEW.items():
            for e in ENCODERS:
                for lvl in LEVELS:
                    k = f"{e}|{lvl}|{run_name('resid', s)}"
                    assert (rank[e, lvl, r] == ref[k]).all(), (e, lvl, r)
        print("REHEARSAL: all new rows equal rung 2's saved ranks")

    # ---- tables
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    table = []
    for (e, lvl, r), rk in rank.items():
        table += [
            ["recall", e, lvl, r, f"R@{k}", v, "", ""] for k, v in zip(KS, rec(rk))
        ]

    def mean_rec(e, lvl, rows):
        a = np.array([rec(rank[e, lvl, r]) for r in rows])
        s = f"{cells(a.mean(0))}"
        if len(a) > 1:
            s += f"   (R@10 {', '.join(f'{v:.1f}' for v in a[:, 1])})"
        return s

    print(f"\n=== DEV, {n} queries. R@1 / R@10 / R@100 (percent), averaged over seeds")
    for e in ENCODERS:
        for lvl in LEVELS:
            print(f"-- scored by {e}, {lvl}")
            print("   known rows")
            for r in ("h", "resid", "resid-px", "f_flux", "c"):
                print(f"    {r:<12}{DESC[r]:<46}{mean_rec(e, lvl, RUNG2.get(r, (r,)))}")
            own = [r for r in new if OWN[r] == e]
            if own:
                print("   trained through this encoder")
                print(f"    {own[0][:8] + '-s*':<58}{mean_rec(e, lvl, own)}")
            print("   trained through another encoder")
            for m in MIXED:
                if m != e:
                    rows = [r for r in new if OWN[r] == m]
                    print(
                        f"    {rows[0][:8] + '-s*':<12}{'trained through ' + m:<46}{mean_rec(e, lvl, rows)}"
                    )

    # ---- readings
    def hit(e, lvl, row, k=10):
        """Per query: the hit at k of one row; rung 2's `resid` and `resid-px` averaged over their seeds."""
        return np.mean([found(rank[e, lvl, r], k) for r in RUNG2.get(row, (row,))], 0)

    def gain(pairs, lvl, base):
        """Per query: hit of a row minus hit of `base` on the same encoder, averaged over (row, encoder) pairs."""
        d = np.stack([hit(e, lvl, r) - hit(e, lvl, base) for r, e in pairs])
        assert d.shape == (len(pairs), n)
        return d.mean(0)

    summary = {"reading_1": {}, "scale": {}, "reading_2": {}, "reading_3": {}}

    def read(key, name, pairs, lvl, base, enc_label):
        d = gain(pairs, lvl, base)
        t = interval(d, boot)
        v = 100 * float(d.mean())
        table.append([key, enc_label, lvl, f"{name} - {base}", "R@10", v, *t[1:3]])
        summary[key][f"{lvl}|{name}|{enc_label}"] = t
        return t

    def verdict(t):
        return "no difference shown" if not t[3] else "ABOVE" if t[1] >= 0 else "BELOW"

    def block(key, base, lvl):
        """A reading on the fills' own encoders: all nine runs, each encoder, each run."""
        t = read(key, "resid-m*", list(OWN.items()), lvl, base, "own")
        runs = {r: read(key, r, [(r, e)], lvl, base, e) for r, e in OWN.items()}
        up = sum(bool(v[3] and v[1] >= 0) for v in runs.values())
        down = sum(bool(v[3] and v[2] <= 0) for v in runs.values())
        summary[key][f"{lvl}|runs_above_0"], summary[key][f"{lvl}|runs_below_0"] = (
            up,
            down,
        )
        print(
            f"  {lvl:<7}ALL NINE RUNS   {dstr(t)}  {verdict(t)}; {up} of 9 runs above 0, {down} below"
        )
        for e in MIXED:
            rows = [r for r in new if OWN[r] == e]
            v = read(key, f"{rows[0][:8]}-s*", [(r, e) for r in rows], lvl, base, e)
            print(
                f"         {e:<16}{dstr(v)}  fill seeds 0, 1, 2: "
                + "  ".join(dstr(runs[r]) for r in rows)
            )

    note = f"percentage points [95% paired bootstrap, {N_BOOT} resamples, seed {SEED}]; * = the interval excludes 0"
    print(
        f"\n=== READING 1, gain over the mean-mask query on the encoder the fill was trained through, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        block("reading_1", "h", lvl)
        for r in ("f_flux", "c", "resid", "resid-px"):
            t = read("scale", r, [(r, e) for e in MIXED], lvl, "h", "occl-mixed")
            each = [read("scale", r, [(r, e)], lvl, "h", e) for e in MIXED]
            print(
                f"         for scale: {r:<9}{dstr(t)}  encoders s0, s1, s2: "
                + "  ".join(map(dstr, each))
            )
    print(
        f"\n=== READING 2, the same fills minus rung 2's resid (trained through the frozen encoder), same encoders, "
        f"R@10, {note}"
    )
    for lvl in ("high", "medium"):
        block("reading_2", "resid", lvl)
    print(
        f"\n=== READING 3, description only: gain over the mean-mask query on encoders the fill was NOT trained "
        f"through, R@10, {note}"
    )
    for lvl in ("high", "medium"):
        cross = [(r, e) for r in new for e in MIXED if e != OWN[r]]
        assert len(cross) == DEN
        t = read("reading_3", "resid-m*", cross, lvl, "h", "other occl-mixed")
        print(f"  {lvl:<7}the two other occl-mixed encoders, 18 pairs  {dstr(t)}")
        t = read(
            "reading_3", "resid-m*", [(r, "frozen") for r in new], lvl, "h", "frozen"
        )
        print(f"  {lvl:<7}the frozen encoder, 9 runs                   {dstr(t)}")
        t = read("scale", "resid", [("resid", "frozen")], lvl, "h", "frozen")
        print(
            f"         for scale: rung 2's resid on the frozen encoder, its own  {dstr(t)}"
        )
        for m in MIXED:
            rows = [r for r in new if OWN[r] == m]
            each = {
                e: read(
                    "reading_3",
                    f"{rows[0][:8]}-s*",
                    [(r, e) for r in rows],
                    lvl,
                    "h",
                    e,
                )
                for e in ENCODERS
                if e != m
            }
            print(
                f"         {rows[0][:8]}-s*  "
                + "  ".join(f"on {e} {dstr(v)}" for e, v in each.items())
            )

    # ---- description
    print(
        "\n=== similarity of the query's vector to the clean query's, same encoder (what the training raises)"
    )
    sim = {}
    for lvl in ("high", "medium"):
        for e in ENCODERS:
            rows = {r: [r] for r in ("h", "f_flux")}
            rows |= {k: list(v) for k, v in RUNG2.items()}
            if e in MIXED:
                rows["new, own encoder"] = [r for r in new if OWN[r] == e]
            rows["new, other encoder"] = [r for r in new if OWN[r] != e]
            v = {
                k: float(np.mean([cosine[e, lvl, r] for r in rs]))
                for k, rs in rows.items()
            }
            sim[f"{e}|{lvl}"] = v
            print(
                f"  {lvl:<7}{e:<14}" + "  ".join(f"{k} {x:.4f}" for k, x in v.items())
            )
    tex = {
        r: f.textures.detach().cpu().flatten().numpy()
        for r, (f, _) in {**old, **new}.items()
    }
    names = [*RUNG2["resid"], *new]
    corr = np.corrcoef(np.stack([tex[r] for r in names]))
    print("  correlation between the textures, " + ", ".join(names))
    for r, c in zip(names, corr):
        print(f"    {r:<12}" + " ".join(f"{x:5.2f}" for x in c))

    # ---- save the rest
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kind", "encoder", "level", "row", "metric", "value", "lo", "hi"])
        w.writerows(table)
    info = {
        "gpu": gpu,
        "precision": "fp16",
        "rehearsal": args.rehearse,
        "n_dev": n,
        "gate": {"rows": len(good), "identical": sum(good)},
        "encoder_sha256": sha,
        "trained_through": OWN,
        "held_out": {f"{e}|VOC-{b}|{r}": rec(v) for (e, b, r), v in held_rank.items()},
        "held_out_R@10_mean": held_mean,
        "recall": {"|".join(k): rec(v) for k, v in rank.items()},
        "runs": {
            r: {k: ck[k] for k in ("step", "val", "val_loss", "val_px", "args")}
            for r, (_, ck) in new.items()
        },
        "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
        "cosine_to_clean": sim,
        "texture_correlation": {"rows": names, "values": corr.round(3).tolist()},
        **summary,
    }
    (out / "summary.json").write_text(json.dumps(info, indent=1))
    print("\nEVAL DONE" + (" (rehearsal)" if args.rehearse else ""), flush=True)


if __name__ == "__main__":
    main()
