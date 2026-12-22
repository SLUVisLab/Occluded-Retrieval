"""The single dev-2 scoring (notes/specs/stage3.md, Q44, Q49 to Q52), and its validation on dev.
(Training-free, reporting only; the rows and comparisons below are fixed by Q49 and Q51, nothing is tuned.)

  python score_dev2.py --split dev                             # validation on an A100 (saved A100 ranks)
  python score_dev2.py --split dev --ref-dir <DATA_ROOT>/stage3/probes/a4000_reference   # on an A4000
  python score_dev2.py --split dev --limit 8 --cpu --out smoke # code path only, no GPU
  python score_dev2.py --split dev2 --check-inputs             # files, ids and shapes; no metric; no GPU
  python score_dev2.py --split dev2 --score-dev2-once          # the one scoring
  python score_dev2.py --split dev2 --report                   # reprint a finished scoring from its ranks

Queries, gallery, preprocessing, fp16 autocast, metric and paired bootstrap (10,000 resamples, seed 0) are
those of eval_phase1 / probe_levels / probe_blend / probe_stack / probe_inpainters: their functions are
imported, only the folder with the queries changes. Unit vectors per model and level:
  h          hole query, mean-colour fill painted in memory        c        clean query
  f_flux     one FLUX fill (seed 0)       s_flux    norm(h + f_flux)
  f_lama     LaMa fill                    s_lama    norm(h + f_lama)
  s_flux5    norm(h + mean of five FLUX fills), `high` only (probe_blend's blend5)
  s_flux_rr  first search with s_flux, its top 100 re-ranked by probe_stack's PRIMARY row (head space,
             frozen gallery patches, visible patches of the hole image, global cosine + patch score)
  h_rr       first search with h, its top 100 re-ranked in the same way (Q51: reference row, no pass rule)
Models: frozen and occl-{mixed,people,rect}-s{0,1,2}; the fill rows and h_rr on frozen and occl-mixed only.

`--split dev`: every rank that has a saved counterpart made on the same GPU type must be identical in 100%
of queries, for all models, before any number is printed. The phase1 and levels references (--ref-dir, or
the saved A100 ones) must come from this GPU type. Rows with no same-card counterpart are not gated: they
are printed next to the saved number of the other card. A pass is recorded per GPU type together with a hash
of the project code used. (Intervals of row 1 can differ by 0.1 from check-in C's table, which drew its dev
resamples after the held-out ones; the saved column here is recomputed from saved ranks with this script's
draw.)

`--split dev2` runs once. It needs --score-dev2-once, all inputs, a dev pass on this GPU type with the same
code, and no marker. Ranks are computed without printing any metric, saved, and the marker SCORED.json is
created (exclusively) BEFORE the first metric is printed. A crash before that leaves no marker: run again.
After that, scoring is refused; --report rebuilds the tables from the saved ranks.

Writes <DATA_ROOT>/stage3/probes/score_dev2/{<--out>,dev2}/{ranks.npz, results.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if "--cpu" in sys.argv or "--check-inputs" in sys.argv or "--report" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch: these modes use no GPU

import eval_phase1
import numpy as np
import torch
from eval_phase1 import DTYPE, KS, dev_level
from hotel_encoder_dev import MASK_T
from phase1_common import (
    DEV,
    GALLERY_RUN,
    HERE,
    LEVELS,
    N_BOOT,
    OUT,
    RUNS,
    SEED,
    encode,
    found,
    hidden_patches,
    load_encoder,
    load_queries,
    local_path,
)
from PIL import Image
from probe_blend import vectors as blend_vectors
from probe_inpainters import A100_REF, compare, cstr
from probe_levels import dstr, interval
from probe_rerank import (
    TOP,
    GalleryImages,
    feats_of,
    first_rank,
    maxsim,
    orderings,
    query_feats,
)
from probe_select import FLUX_QT, MODELS, norm, to_rank
from probe_stack import PRIMARY, diff_stats
from torch.overrides import TorchFunctionMode
from torch.utils.data import DataLoader, Dataset

eval_dev = sys.modules["eval_dev"]  # stage 2's module, whose load_queries is used
EXPERIMENTS = HERE.parent
ROOT = OUT / "probes" / "score_dev2"
DEV2_OUT = ROOT / "dev2"
MARKER = DEV2_OUT / "SCORED.json"

# split -> (folder, manifest, id-only manifest in git)
SPLITS = {
    "dev": (
        DEV,
        "dev_1k.csv",
        EXPERIMENTS / "stage1" / "manifests" / "dev_1k_ids.csv",
    ),
    "dev2": (OUT / "dev2", "dev2.csv", HERE / "manifests" / "dev2_ids.csv"),
}
GROUPS = {
    "frozen": ("frozen",),
    **{
        f"occl-{x}": tuple(f"occl-{x}-s{s}" for s in range(3))
        for x in ("mixed", "people", "rect")
    },
}
ALL_MODELS = tuple(m for ms in GROUPS.values() for m in ms)
SHAPES = ("occl-mixed", "occl-people", "occl-rect")
assert set(MODELS) == {"frozen", *GROUPS["occl-mixed"]}  # the models with fill rows
RR_LEVELS = ("high", "medium")  # probe_stack's levels
LAMA_LEVELS = ("medium", "high")
QUERY_SETS = (  # every query folder and level that is read
    *(("true_paste", lvl) for lvl in LEVELS),
    *(("flux_fill", lvl) for lvl in LEVELS),
    *((qt, "high") for qt in FLUX_QT[1:]),
    *(("lama", lvl) for lvl in LAMA_LEVELS),
)
DESC = {
    "h": "hole, mean fill",
    "f_flux": "one FLUX fill alone",
    "s_flux": "hole + one FLUX fill",
    "s_flux5": "hole + five FLUX fills",
    "s_flux_rr": "hole + one FLUX fill, re-ranked",
    "h_rr": "hole, re-ranked, no fill",
    "f_lama": "LaMa fill alone",
    "s_lama": "hole + LaMa fill",
    "c": "clean query (reference)",
}
# (Q49 row or Q51, a, b, model of b: None = the same model, groups, levels, levels that count for occl-mixed)
COMPARISONS = (
    (1, "h", "h", "frozen", SHAPES, LEVELS, ("high",)),
    (3, "s_flux", "h", None, ("occl-mixed", "frozen"), LEVELS, ("high",)),
    (4, "s_flux5", "h", None, ("occl-mixed", "frozen"), ("high",), ("high",)),
    (
        5,
        "s_flux_rr",
        "h",
        None,
        ("occl-mixed", "frozen"),
        ("medium", "high"),
        ("medium", "high"),
    ),
    (6, "c", "h", None, tuple(GROUPS), LEVELS, ()),
    (6, "f_flux", "h", None, ("occl-mixed", "frozen"), LEVELS, ()),
    (7, "f_lama", "h", None, ("occl-mixed", "frozen"), LAMA_LEVELS, ()),
    (7, "s_lama", "h", None, ("occl-mixed", "frozen"), LAMA_LEVELS, ()),
    (7, "s_lama", "s_flux", None, ("occl-mixed", "frozen"), LAMA_LEVELS, ()),
    ("Q51", "h_rr", "h", None, ("occl-mixed", "frozen"), ("medium", "high"), ()),
)
DIFF_KS = (10, 1)  # R@10 counts, R@1 is printed as secondary


class OnCPU(TorchFunctionMode):
    """Smoke test and input check: the imported helpers name "cuda"; run them on the CPU instead."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func is torch.Tensor.cuda:
            return args[0]
        if str(kwargs.get("device", "")).startswith("cuda"):
            kwargs["device"] = "cpu"
        return func(*args, **kwargs)


# ---------------------------------------------------------------- provenance
def code_hash():
    """One hash over every module of this repo that is loaded (this file included)."""
    files = {Path(__file__).resolve()}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and Path(f).resolve().is_relative_to(EXPERIMENTS):
            files.add(Path(f).resolve())
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(str(f.relative_to(EXPERIMENTS)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def provenance(gpu):
    def git(*a):
        return subprocess.run(
            ["git", "-C", str(HERE), *a], capture_output=True, text=True, check=True
        ).stdout

    return {
        "git_commit": git("rev-parse", "HEAD").strip(),
        "uncommitted": git("status", "--porcelain", "--", str(EXPERIMENTS)).split("\n")[
            :-1
        ],
        "code_sha256": code_hash(),
        "gpu": gpu,
        "torch": torch.__version__,
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }


def write_json(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def validation_file(gpu):
    return ROOT / f"validated_{gpu.replace(' ', '_')}.json"


# ---------------------------------------------------------------- inputs
def use_split(split):
    """Point the imported loaders at the split's folder; return its rows."""
    root, manifest, _ = SPLITS[split]
    assert load_queries.__globals__ is eval_dev.__dict__
    assert dev_level.__globals__ is eval_phase1.__dict__
    eval_phase1.DEV = eval_dev.DEV = root
    with open(root / manifest) as f:
        return list(csv.DictReader(f))


def query_manifest(split, qt, lvl):
    with open(SPLITS[split][0] / "queries" / qt / lvl / "manifest.csv") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def gallery():
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    gvec = np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")
    assert gvec.shape == (len(gal), 512), gvec.shape
    return gal, np.array([int(r["hotel_id"]) for r in gal]), gvec


class SamePhoto(Dataset):
    """Does query i open, and equal the true_paste photo outside the hole? ('' = yes)"""

    def __init__(self, items):
        self.items = items  # (id, query path, true_paste path, hole path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, path, clean, hole = self.items[i]
        try:
            a = np.asarray(Image.open(path).convert("RGB"))
            b = np.asarray(Image.open(clean).convert("RGB"))
            h = np.asarray(Image.open(hole).convert("L")) > 127
        except OSError as e:
            return f"{iid}: {type(e).__name__}"
        if a.shape != b.shape or h.shape != a.shape[:2]:
            return f"{iid}: sizes differ"
        if not h.any():
            return f"{iid}: empty hole"
        return "" if (a[~h] == b[~h]).all() else f"{iid}: differs outside the hole"


def check_inputs(split, workers):
    """Every input of a full scoring. Returns the list of problems. Computes no similarity and no metric."""
    bad = []
    root, manifest, ids_file = SPLITS[split]

    def note(ok, text):
        print(f"  {'ok     ' if ok else 'MISSING'} {text}", flush=True)
        if not ok:
            bad.append(text)

    print(f"INPUTS of {split}", flush=True)
    rows = use_split(split)
    ids = [r["image_id"] for r in rows]
    with open(ids_file) as f:
        listed = [(r["image_id"], r["hotel_id"]) for r in csv.DictReader(f)]
    note(
        len(set(ids)) == len(ids)
        and listed == [(r["image_id"], r["hotel_id"]) for r in rows],
        f"{manifest}: {len(ids)} unique queries, ids and hotels as in {ids_file.name}",
    )
    gal, g_hotel, gvec = gallery()
    note(
        bool(np.isfinite(gvec).all()), f"gallery vectors {gvec.shape}, all rows finite"
    )
    with ThreadPoolExecutor(32) as ex:  # a slow network disk
        on_disk = sum(ex.map(os.path.exists, [r["path"] for r in gal]))
    note(on_disk == len(gal), f"gallery photos: {on_disk} of {len(gal)} on disk")
    hotels = set(g_hotel.tolist())
    note(
        all(int(r["hotel_id"]) in hotels for r in rows),
        "ground truth: every query's hotel is in the gallery",
    )
    note(
        not {r["image_id"] for r in gal} & set(ids),
        "no query photo is in the gallery",
    )
    clean = {}
    for qt, lvl in QUERY_SETS:
        d = root / "queries" / qt / lvl
        if not (d / "manifest.csv").exists():
            raw = root / "raw" / qt / lvl
            made = len({p.stem for p in raw.glob("[!.]*.png")} & set(ids))
            note(
                False,
                f"queries/{qt}/{lvl}: no manifest (raw fills made: {made} of {len(ids)})",
            )
            continue
        m = query_manifest(split, qt, lvl)
        if qt == "true_paste":
            clean[lvl] = m
        if set(m) != set(ids):
            note(False, f"queries/{qt}/{lvl}: {len(set(m) ^ set(ids))} ids differ")
            continue
        wrong = [
            i
            for i in ids
            if Path(m[i]["path"]).stem != i
            or not Path(m[i]["path"]).is_relative_to(d)
            or m[i]["hole"] != clean[lvl][i]["hole"]
        ]
        if wrong:
            note(False, f"queries/{qt}/{lvl}: {len(wrong)} manifest rows off")
            continue
        items = [(i, m[i]["path"], clean[lvl][i]["path"], m[i]["hole"]) for i in ids]
        errs = [
            e
            for b in DataLoader(SamePhoto(items), batch_size=32, num_workers=workers)
            for e in b
            if e
        ]
        note(
            not errs,
            f"queries/{qt}/{lvl}: {len(ids) - len(errs)} of {len(ids)} photos open and match their "
            f"clean photo outside the hole{'; first problem ' + errs[0] if errs else ''}",
        )
        if not errs:
            shape = tuple(load_queries(ids[:2], lvl, qt, 0)[0].shape)
            if shape != (2, 3, 224, 224):
                note(False, f"queries/{qt}/{lvl}: encoder input {shape}")
    for name in ALL_MODELS:
        ck = RUNS / name / "best.pt"
        if name != "frozen" and not ck.exists():
            note(False, f"encoder {name}: no best.pt")
            continue
        vec, state = load_encoder(name)
        step = f", step {state['step']}" if state else ""
        note(True, f"encoder {name} loads{step}")
        del vec, state
    print(f"INPUTS {split}: {len(bad)} problem(s)", flush=True)
    return bad


# ---------------------------------------------------------------- ranks
def five_fill_sum(v):
    """probe_blend's blend5; the query sets it does not use are filled with h."""
    unused = {k: v["h"] for k in ("hb", "hw", "hc0", "hc1", "hn0", "hn1", "hflip")}
    return blend_vectors({**unused, **v})["blend5"]


def visible_patches(split, q_ids, lvl):
    """(n, 196) bool, True = no hole pixel in the patch (as probe_rerank / probe_stack)."""
    m = query_manifest(split, "true_paste", lvl)
    holes = [
        np.asarray(MASK_T(Image.open(m[i]["hole"]).convert("L"))) > 127 for i in q_ids
    ]
    return ~np.stack([hidden_patches(h).numpy() for h in holes])


def compute_ranks(split, rows, workers):
    """{(model, level, row): ranks}. Prints progress only, never a metric."""
    t0 = time.time()
    q_ids = [r["image_id"] for r in rows]
    q_hotel = np.array([int(r["hotel_id"]) for r in rows])
    n = len(rows)
    gal, g_hotel, gvec = gallery()
    gvec = torch.from_numpy(gvec).cuda()
    x = {}
    for lvl in LEVELS:
        d = dev_level(q_ids, lvl, workers)  # clean, mean, white, black, flux
        x[lvl] = {"h": d["mean"], "c": d["clean"], "f_flux": d["flux"]}
        del d
        if lvl in LAMA_LEVELS:
            x[lvl]["f_lama"] = load_queries(q_ids, lvl, "lama", workers)[0].half()
    for k, qt in enumerate(FLUX_QT[1:], 1):
        x["high"][f"f{k}"] = load_queries(q_ids, "high", qt, workers)[0].half()
    assert all(len(t) == n for d in x.values() for t in d.values())
    vis = {lvl: visible_patches(split, q_ids, lvl) for lvl in RR_LEVELS}
    print(f"queries built: {n} per set, {time.time() - t0:.0f} s", flush=True)

    @torch.no_grad()
    def search(q):  # as first_hit_ranks
        v, i = (q.to(gvec.device).half() @ gvec.T).topk(TOP, dim=1)
        return v.float().cpu().numpy(), i

    space, _, _, ordering = PRIMARY
    rank, qf, first, need = {}, {}, {}, []
    for name in ALL_MODELS:
        vec, _ = load_encoder(name)
        fills = name in MODELS
        for lvl in LEVELS:
            sets = x[lvl] if fills else {k: x[lvl][k] for k in ("h", "c")}
            v = {k: encode(vec, xx, DTYPE) for k, xx in sets.items()}
            if fills:
                v["s_flux"] = norm(v["h"] + v["f_flux"])
                if "f_lama" in v:
                    v["s_lama"] = norm(v["h"] + v["f_lama"])
                if lvl == "high":
                    v["s_flux5"] = five_fill_sum({**v, "f0": v["f_flux"]})
            for row in DESC:
                if row not in v:
                    continue
                score, top = search(v[row])
                rank[name, lvl, row] = to_rank(top.cpu().numpy(), q_hotel, g_hotel)
                if fills and lvl in RR_LEVELS and row in ("h", "s_flux"):
                    # both first searches, so the gallery batches are those of probe_stack
                    need.append(top.cpu().numpy().ravel())
                    first[name, lvl, row] = (score, top)
            if fills and lvl in RR_LEVELS:
                qf[name, lvl] = query_feats(vec.__self__, x[lvl]["h"])[space]
        del vec, v
        torch.cuda.empty_cache()
        print(f"{name} encoded and searched, {time.time() - t0:.0f} s", flush=True)

    # patch re-ranking of the h and s_flux first searches, frozen gallery patches
    ids = np.unique(np.concatenate(need))
    u8 = torch.cat(
        list(
            DataLoader(
                GalleryImages([gal[i]["path"] for i in ids]),
                batch_size=128,
                num_workers=workers,
            )
        )
    )
    enc = load_encoder("frozen")[0].__self__
    step = 2000  # a multiple of feats_of's batch of 100, so the batches do not change
    gf = None  # filled in parts and in one space only, to fit a 16 GB card
    for s in range(0, len(ids), step):
        part = u8[s : s + step]
        f = feats_of(enc, lambda a, b, part=part: part[a:b], len(part))[space]
        if gf is None:
            gf = torch.empty(len(ids), *f.shape[1:], dtype=f.dtype, device="cuda")
        gf[s : s + step] = f
    pos = torch.full((len(gal),), -1, dtype=torch.long, device="cuda")
    pos[torch.from_numpy(ids).cuda()] = torch.arange(len(ids), device="cuda")
    print(f"gallery patches: {len(ids)} photos, {time.time() - t0:.0f} s", flush=True)
    for (name, lvl, row), (score, top) in first.items():
        cand = pos[top]
        assert (cand >= 0).all()
        s_vis, _ = maxsim(qf[name, lvl], gf, cand, torch.from_numpy(vis[lvl]).cuda())
        order = orderings(score, s_vis.cpu().numpy(), vis[lvl].any(1))[ordering]
        hit = g_hotel[top.cpu().numpy()] == q_hotel[:, None]
        rank[name, lvl, f"{row}_rr"] = first_rank(hit, order)
    print(f"re-ranked, {time.time() - t0:.0f} s", flush=True)
    return rank


# ---------------------------------------------------------------- saved dev ranks
def saved_ranks(ref_dir):
    """Saved dev ranks: ({gpu: {(model, level, row): [(source, ranks)]}}, GPU of the phase1 / levels gate
    references). Only the folder of a file says which script made it; its summary.json names the GPU."""
    probes = OUT / "probes"
    gate = {k: ref_dir / k for k in A100_REF} if ref_dir is not None else dict(A100_REF)
    folders = [*gate.items(), *A100_REF.items()]
    for kind, names in (
        ("blend", ("blend",)),
        ("stack", ("stack",)),
        ("inpainters", ("inpainters", "inpainters_a4000")),
    ):
        folders += [(kind, probes / x) for x in names]
        if ref_dir is not None:
            folders.append((kind, ref_dir / kind))

    def key(kind, m, lvl, row):
        if kind == "phase1":
            q = {"h": "mean", "c": "clean", "f_flux": "flux"}.get(row)
            return q and f"{m}|dev|{lvl}|{q}"
        if kind == "levels":
            q = {"h": "h", "c": "c", "f_flux": "f0", "s_flux": "sum1"}.get(row)
            return q and f"{m}|{lvl}|{q}"
        if kind == "blend":
            q = {
                "h": "h",
                "c": "c",
                "f_flux": "f0",
                "s_flux": "B_h1",
                "s_flux5": "B_h5",
            }.get(row)
            return q and lvl == "high" and f"{m}|{q}"
        if kind == "stack":
            q = {
                "h": "H|||||",
                "s_flux": "S|||||",
                "s_flux_rr": "|".join(("S", "hole", *PRIMARY)),
                "h_rr": "|".join(("H", "hole", *PRIMARY)),
            }.get(row)
            return q and f"{m}|{lvl}|{q}"
        return f"{m}|{lvl}|{row}"

    out, seen = {}, set()
    for kind, d in folders:
        if d.resolve() in seen or not (d / "ranks.npz").exists():
            continue
        seen.add(d.resolve())
        gpu = json.loads((d / "summary.json").read_text())["gpu"]
        z = np.load(d / "ranks.npz")
        for m in ALL_MODELS:
            for lvl in LEVELS:
                for row in DESC:
                    k = key(kind, m, lvl, row)
                    if k and k in z.files:
                        out.setdefault(gpu, {}).setdefault((m, lvl, row), []).append(
                            (d.name, z[k])
                        )
    gate_gpu = {
        k: json.loads((d / "summary.json").read_text())["gpu"] for k, d in gate.items()
    }
    return out, gate_gpu


def gate(rank, saved, gate_gpu, n):
    """Identical ranks in 100% of queries, for every rank saved on the gate's GPU type."""
    ok = True
    for (m, lvl, row), r in rank.items():
        for src, ref in saved[gate_gpu].get((m, lvl, row), []):
            res = compare(r, ref[:n])
            same = bool((r == ref[:n]).all())
            ok &= same
            print(
                f"GATE {m:<14} {lvl:<6} {row:<9} vs {src} ({gate_gpu}): {cstr(res)} -> {'OK' if same else 'FAIL'}",
                flush=True,
            )
    open_ = [k for k in rank if k not in saved[gate_gpu]]
    print(
        f"NOT GATED, no saved ranks from an {gate_gpu}: {len(open_)} rows", flush=True
    )
    for m, lvl, row in open_:
        for gpu, d in saved.items():
            for src, ref in d.get((m, lvl, row), []):
                print(
                    f"  {m:<14} {lvl:<6} {row:<9} vs {src} ({gpu}, information): "
                    f"{cstr(compare(rank[m, lvl, row], ref[:n]))}",
                    flush=True,
                )
    return ok


# ---------------------------------------------------------------- numbers
def report(rank, n, out, info, saved=None, gpu=None):
    """Print every Q49 and Q51 row and write results.csv and summary.json. With `saved` (dev), each number is
    followed by the one from the saved ranks, from this GPU type where both sides exist, else another."""
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    table, summary = [], {"headline": {}, "recall": {}, "diff": {}}

    def old(*keys):
        """(gpu, ranks of each key) from one GPU type, or None."""
        for g in sorted(saved or {}, key=lambda g: g != gpu):
            if all(k in saved[g] for k in keys):
                return g, [saved[g][k][0][1][:n] for k in keys]
        return None

    def rec(r, K):
        return 100 * float(found(r, K).mean())

    def diff(a, b, K, row):
        d = found(a, K) - found(b, K)
        return (diff_stats if row in ("s_flux_rr", "h_rr") else interval)(d, boot)

    def tag(g):
        return "" if g == gpu else f" on {g}"

    print(f"\n=== RECALL, {n} queries. R@1 / R@10 / R@100 (percent)")
    for lvl in LEVELS:
        for grp, models in GROUPS.items():
            print(f"-- {lvl}, {grp}")
            for row, desc in DESC.items():
                if (models[0], lvl, row) not in rank:
                    continue
                a = np.array([[rec(rank[m, lvl, row], K) for K in KS] for m in models])
                for m, vals in zip(models, a):
                    for K, v in zip(KS, vals):
                        table.append(["recall", m, lvl, row, "", f"R@{K}", v, "", ""])
                cells = " / ".join(f"{v:5.1f}" for v in a.mean(0))
                line = f"  {row:<10}{desc:<33}{cells}"
                if len(models) > 1:
                    sd = a.std(0, ddof=1)[1]
                    line += f"   (R@10 std {sd:.1f}, seeds {', '.join(f'{v:.1f}' for v in a[:, 1])})"
                o = old(*[(m, lvl, row) for m in models])
                if o:
                    b = np.array([[rec(r, K) for K in KS] for r in o[1]]).mean(0)
                    line += (
                        "   saved "
                        + " / ".join(f"{v:.1f}" for v in b)
                        + f"{tag(o[0])}, change "
                        + " / ".join(f"{v:+.2f}" for v in a.mean(0) - b)
                    )
                print(line)
                summary["recall"][f"{grp}|{lvl}|{row}"] = a.tolist()

    print(
        f"\n=== PAIRED DIFFERENCES, percentage points [95% paired bootstrap, {N_BOOT} resamples, seed {SEED}]; "
        "* = the interval excludes 0; x/3 = seeds whose interval excludes 0"
    )
    verdicts = {}
    for q49, a, b, bm, grps, levels, counts in COMPARISONS:
        name = f"{a} - {'frozen ' if bm else ''}{b}"
        print(f"-- {q49 if q49 == 'Q51' else f'Q49 row {q49}'}: {name}")
        for lvl in levels:
            for grp in grps:
                models = GROUPS[grp]
                for K in DIFF_KS:
                    pairs = [((m, lvl, a), (bm or m, lvl, b)) for m in models]
                    t = [diff(rank[p], rank[q], K, a) for p, q in pairs]
                    for m, (v, lo, hi, ex) in zip(models, t):
                        table.append(
                            ["diff", m, lvl, a, bm or b, f"R@{K}", v, lo, hi, int(ex)]
                        )
                    mean = float(np.mean([v[0] for v in t]))
                    up = sum(bool(v[3] and v[0] > 0) for v in t)
                    down = sum(bool(v[3] and v[0] < 0) for v in t)
                    head = grp == "occl-mixed" and lvl in counts and K == 10
                    line = (
                        f"  {lvl:<7}{grp:<12}R@{K:<3}"
                        + "  ".join(dstr(v) for v in t)
                        + (f"  mean {mean:+.2f}, {up + down}/3" if len(t) > 1 else "")
                        + ("  << COUNTS" if head else "")
                    )
                    o = [old(p, q) for p, q in pairs]
                    if all(o):
                        s = [diff(*r, K, a) for _, r in o]
                        line += (
                            f"   saved {np.mean([v[0] for v in s]):+.2f}"
                            + (
                                f", {sum(v[3] for v in s)}/3"
                                if len(s) > 1
                                else f" [{s[0][1]:+.1f}, {s[0][2]:+.1f}]"
                            )
                            + tag(o[0][0])
                        )
                    print(line)
                    summary["diff"][f"row{q49}|{name}|{lvl}|{grp}|R@{K}"] = {
                        "seeds": t,
                        "mean": mean,
                        "above_0": up,
                        "below_0": down,
                    }
                    if head:
                        verdicts[f"{q49} ({lvl})"] = (
                            up == 3,
                            f"{name}, occl-mixed, {lvl}, R@10: mean {mean:+.2f}, interval above 0 in {up}/3",
                        )

    # Q49 row 2: the shapes against each other, as check-in C read them (seed means and seed ranges)
    hits = {
        g: [int(found(rank[m, "high", "h"], 10).sum()) for m in GROUPS[g]]
        for g in SHAPES
    }
    mixed, people, rect = (hits[g] for g in SHAPES)
    txt = "; ".join(
        f"{g} {100 * np.mean(v) / n:.2f} ({', '.join(f'{100 * h / n:.1f}' for h in v)})"
        for g, v in hits.items()
    )
    verdicts["2a (high)"] = (
        min(mixed) <= max(people) and min(people) <= max(mixed),
        f"seed ranges of occl-mixed and occl-people overlap, h, high, R@10: {txt}",
    )
    verdicts["2b (high)"] = (
        max(rect) < min(mixed + people),
        "every occl-rect seed is below every occl-mixed and occl-people seed, h, high, R@10 (same values)",
    )
    print("\n=== HEADLINE (the comparisons registered in Q49)")
    for k in sorted(verdicts):
        ok, text = verdicts[k]
        print(f"  row {k:<12} {'HOLDS        ' if ok else 'DOES NOT HOLD'} {text}")
        summary["headline"][k] = {"holds": bool(ok), "text": text}

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "kind",
                "model",
                "level",
                "row",
                "ref",
                "metric",
                "value",
                "lo",
                "hi",
                "excludes_0",
            ]
        )
        w.writerows(r + [""] * (10 - len(r)) for r in table)
    write_json(
        out / "summary.json",
        {
            **info,
            "n": n,
            "precision": "fp16",
            "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
            "rows": DESC,
            **summary,
        },
    )


def save_ranks(out, rank):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".ranks.{os.getpid()}.npz"
    np.savez(tmp, **{"|".join(k): v for k, v in rank.items()})
    tmp.replace(out / "ranks.npz")
    return hashlib.sha256((out / "ranks.npz").read_bytes()).hexdigest()


# ---------------------------------------------------------------- the two splits
def refuse_if_scored():
    if MARKER.exists():
        m = json.loads(MARKER.read_text())
        raise SystemExit(
            f"REFUSED: dev-2 was already scored ({m['time']}, {m['gpu']}, commit {m['git_commit'][:7]}). "
            "It is scored once. --report reprints the saved result."
        )


def score_dev2(args):
    if not args.score_dev2_once:
        raise SystemExit(
            "REFUSED: dev-2 is scored once; pass --score-dev2-once to do it"
        )
    refuse_if_scored()
    gpu = torch.cuda.get_device_name()
    vf = validation_file(gpu)
    if not vf.exists():
        raise SystemExit(f"REFUSED: no dev validation on an {gpu} (Q46, Q50)")
    if json.loads(vf.read_text())["code_sha256"] != code_hash():
        raise SystemExit(f"REFUSED: the code changed since the dev validation on {gpu}")
    if check_inputs("dev2", args.workers):
        raise SystemExit("REFUSED: inputs incomplete, nothing scored")
    info = {**provenance(gpu), "split": "dev2"}
    print(f"dev-2 on {gpu}, commit {info['git_commit']}, {info['time']}", flush=True)
    rows = use_split("dev2")
    rank = compute_ranks("dev2", rows, args.workers)
    # Up to here nothing about the result was printed: a crash can simply be run again.
    info["ranks_sha256"] = save_ranks(DEV2_OUT, rank)
    info["ranks_saved"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    with open(MARKER, "x") as f:  # exclusive: a second process stops here
        f.write(json.dumps(info, indent=1))
        f.flush()
        os.fsync(f.fileno())
    report(rank, len(rows), DEV2_OUT, info)
    print("DEV-2 SCORED", flush=True)


def report_dev2():
    if not MARKER.exists():
        raise SystemExit("REFUSED: dev-2 has not been scored, nothing to report")
    info = json.loads(MARKER.read_text())
    data = (DEV2_OUT / "ranks.npz").read_bytes()
    if hashlib.sha256(data).hexdigest() != info["ranks_sha256"]:
        raise SystemExit("REFUSED: ranks.npz is not the file the marker was made for")
    z = np.load(DEV2_OUT / "ranks.npz")
    rank = {tuple(k.split("|")): z[k] for k in z.files}
    print(f"REPRINT of the scoring of {info['time']} on {info['gpu']}, not a new one")
    report(rank, len(next(iter(rank.values()))), DEV2_OUT, info)


def validate_dev(args):
    gpu = "CPU" if args.cpu else torch.cuda.get_device_name()
    saved, ref_gpu = saved_ranks(args.ref_dir)
    print(f"dev on {gpu}; gate references {ref_gpu}", flush=True)
    if not args.limit and set(ref_gpu.values()) != {gpu}:
        raise SystemExit(
            f"REFUSED: the gate needs references made on an {gpu}, see --ref-dir"
        )
    rows = use_split("dev")
    if args.limit:
        rows = rows[: args.limit]
    n = len(rows)
    out = ROOT / args.out
    rank = compute_ranks("dev", rows, args.workers)
    ok = gate(rank, saved, ref_gpu["phase1"], n)
    if not ok and not args.limit:
        raise SystemExit("GATE FAILED: nothing scored")
    print(
        f"GATE {'passed' if ok else 'FAILED (smoke run: not enforced)'}",
        flush=True,
    )
    info = {
        **provenance(gpu),
        "split": "dev",
        "limit": args.limit,
        "gate_ok": ok,
        "gate_reference_gpu": ref_gpu,
    }
    save_ranks(out, rank)
    report(rank, n, out, info, saved, gpu if not args.limit else ref_gpu["phase1"])
    if args.limit:
        print(
            f"smoke test: first {n} queries, saved under --out {args.out}; not a validation"
        )
    else:
        write_json(validation_file(gpu), info)
        print(f"VALIDATED on {gpu}: dev-2 may be scored on this GPU type", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", required=True, choices=list(SPLITS))
    ap.add_argument("--check-inputs", action="store_true", help="no metric, no GPU")
    ap.add_argument("--score-dev2-once", action="store_true")
    ap.add_argument(
        "--report", action="store_true", help="dev2: reprint from the saved ranks"
    )
    ap.add_argument(
        "--ref-dir",
        type=Path,
        default=None,
        help="dev: phase1/ and levels/ ranks made on this GPU type; default: the saved A100 files",
    )
    ap.add_argument("--limit", type=int, default=0, help="dev only: first N queries")
    ap.add_argument("--cpu", action="store_true", help="dev with --limit only")
    ap.add_argument(
        "--out", default="dev", help="dev: folder under stage3/probes/score_dev2"
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.split == "dev2" and (
        args.limit or args.cpu or args.ref_dir or args.out != "dev"
    ):
        ap.error("--limit, --cpu, --ref-dir and --out are for --split dev")
    if args.split == "dev" and (args.score_dev2_once or args.report):
        ap.error("--score-dev2-once and --report are for --split dev2")
    if args.split == "dev" and (ROOT / args.out).resolve() == DEV2_OUT.resolve():
        ap.error("--out dev2 is reserved")
    if args.cpu and not args.limit:
        ap.error("--cpu needs --limit")

    if args.check_inputs:
        with OnCPU():
            bad = check_inputs(args.split, args.workers)
        if args.split == "dev2":
            print(
                f"scored marker: {'PRESENT' if MARKER.exists() else 'none'}; dev validations: "
                f"{[p.stem for p in ROOT.glob('validated_*.json')] or 'none'}"
            )
        if bad:
            raise SystemExit("INPUTS INCOMPLETE:\n  " + "\n  ".join(bad))
        print("INPUTS COMPLETE")
    elif args.split == "dev2":
        report_dev2() if args.report else score_dev2(args)
    elif args.cpu:
        with OnCPU():
            validate_dev(args)
    else:
        validate_dev(args)


if __name__ == "__main__":
    main()
