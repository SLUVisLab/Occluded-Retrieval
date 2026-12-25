"""Probe: does searching with the layer before the final linear layer beat the encoder's own retrieval vector?
(Training-free, reporting only; the rows and the differences below are fixed, nothing is tuned.)

The idea is not ours. Taking retrieval features from the layer before the embedding layer is from Vo and
Hays, "Generalization in Metric Learning: Should the Embedding Layer be the Embedding Layer?" (WACV 2019,
arXiv 1803.03310). Liu, Xuan, Zhang, Stylianou and Pless, "Visualizing How Embeddings Generalize" (ICML 2019
workshop, arXiv 1909.07464), compare the two layers and cite Vo and Hays for the idea. Here every test hotel
is unseen in training, and the retrieval vector comes after a final 768 -> 512 linear layer. This is a RE-TEST
of both papers on a ViT hotel encoder that someone else trained (the baselines author's encoder).

  python experiments/stage3/probe_prehead.py --ref-dir <DATA_ROOT>/stage3/probes/a4000_reference
  python experiments/stage3/probe_prehead.py --ref-dir ... --limit 20 --out prehead_smoke

Run with the repo's .venv python on one GPU. With m = mean of the final patch tokens, the vectors are
  post     normalize(head(fc_norm(m))), the 512-d retrieval vector, against the stored gallery
  post_re  the same query vectors against the gallery re-encoded here (information)
  pre      normalize(fc_norm(m)), the 768-d input of the head, against the re-encoded gallery's `pre`
(normalize(m) would be a fourth row, but fc_norm is the identity in this encoder, so it equals `pre`; asserted.)
The gallery always comes from the frozen encoder. It is encoded with stage 1's code (order, preprocessing,
batch 128, fp16) and cached in <DATA_ROOT>/stage3/probes/prehead/; the stored gallery is only read.
Queries: dev medium / high; c = clean, h = hole with the mean-colour fill, f = FLUX fill (seed 0). Same
preprocessing, fp16 autocast, fp16 search and metric as probe_inpainters (helpers imported).
Models: frozen, and the occlusion-trained occl-mixed-s0/1/2 as query encoders. Their head was trained along
with the backbone and their loss only saw the 512-d output, so nothing directly kept their `pre` space aligned
with the frozen gallery's: their `pre` rows test that alignment as well as the layer. Two information
lines measure it: the relative change of the head, and the cosine of trained and frozen clean-query vectors.
Gate (a full run stops before any analysis unless it passes; with --limit it is only reported): every
`post` row reproduces the reference ranks in 100% of queries. The reference must come from this GPU type.
Output: R@1 / R@10 / R@100; paired bootstrap (10,000 resamples, seed 0, 95%) of pre - post; the occlusion
gap c - h at R@10 in both spaces (frozen); mean +- std over the three seeds. As a numerical check, not a
row, the searches are repeated in fp32 on the same vectors: cosines in `pre` may be packed more tightly, and
fp16 ties would then cost it more. Writes <DATA_ROOT>/stage3/probes/<--out>/{results.csv, ranks.npz, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from eval_phase1 import DTYPE, KS, dev_level
from hotel_encoder_dev import Encoder, Photos
from phase1_common import (
    DEV,
    GALLERY_RUN,
    N_BOOT,
    OUT,
    SEED,
    encode,
    found,
    load_encoder,
    local_path,
)
from probe_levels import dstr, interval, seed_line
from probe_select import MODELS, SEEDED, norm, to_rank
from torch.utils.data import DataLoader

LEVELS = ("medium", "high")
QUERIES = {"c": "clean", "h": "mean", "f": "flux"}  # -> key of dev_level
SPACES = ("post", "post_re", "pre")
DIM = 512
GDIR = OUT / "probes" / "prehead"  # gallery cache, whatever --out is


def gated(name, lvl):
    """(query type, reference file, key) of every gated `post` row of one model and level."""
    rows = [
        ("c", "phase1", f"{name}|dev|{lvl}|clean"),
        ("h", "phase1", f"{name}|dev|{lvl}|mean"),
        ("f", "levels", f"{name}|{lvl}|f0"),
    ]
    if name == "frozen":
        rows.append(("f", "phase1", f"frozen|dev|{lvl}|flux"))
    return rows


@torch.no_grad()
def gallery(paths, stored, gpu):
    """{post_re, pre}: fp16 CPU tensors of the frozen encoder, cached; plus the cache's info record."""
    files = {k: GDIR / f"gallery_{k}.npy" for k in ("post_re", "pre")}
    info_file = GDIR / "gallery_info.json"
    if info_file.exists():  # written last
        info = json.loads(info_file.read_text())
        print("gallery: cached arrays reused", flush=True)
    else:
        GDIR.mkdir(parents=True, exist_ok=True)
        enc = Encoder("dinov3_h50k", torch.device("cuda"))
        assert isinstance(enc.bb.fc_norm, torch.nn.Identity), enc.bb.fc_norm
        out = {k: [] for k in files}
        t0 = time.time()
        # batch size as encode_gallery (it changes fp16 rounding); the worker count does not matter
        for i, (x, _) in enumerate(DataLoader(Photos(paths), 128, num_workers=16)):
            m = enc.tokens(x)[:, enc.npt :].mean(1)
            out["post_re"].append(enc.readout(m).half().cpu())
            out["pre"].append(norm(enc.bb.fc_norm(m)).half().cpu())
            if i % 40 == 0:
                print(f"  gallery {i * 128}/{len(paths)}", flush=True)
        for k, f in files.items():
            np.save(f, torch.cat(out[k]).numpy())
        info = {"gpu": gpu, "seconds": round(time.time() - t0, 1), "n": len(paths)}
        info_file.write_text(json.dumps(info))
    g = {k: torch.from_numpy(np.load(f)) for k, f in files.items()}
    assert g["post_re"].shape == stored.shape and g["pre"].shape == (len(paths), 768)
    assert all(torch.isfinite(v).all() for v in g.values())
    assert info["gpu"] == gpu, info
    cos = (norm(g["post_re"]) * norm(stored)).sum(1)
    info["cos_post_re_vs_stored"] = {
        "min": round(float(cos.min()), 6),
        "mean": round(float(cos.mean()), 6),
        "share_identical_arrays": round(
            float((g["post_re"] == stored).all(1).float().mean()), 4
        ),
    }
    print(
        f"gallery re-encoded on {info['gpu']} in {info['seconds']} s, {info['n']} photos; `post_re` versus the "
        f"stored gallery: {info['cos_post_re_vs_stored']}",
        flush=True,
    )
    return g, info


def both(E):
    """x -> (B, 512 + 768): E.vector(x), and the normalised input of its head, from one forward pass."""
    assert isinstance(E.backbone.fc_norm, torch.nn.Identity), E.backbone.fc_norm

    def vec(x):
        t = E.forward_tokens(x)[1]
        m = E.backbone.norm(t)[:, E.npt :].mean(1)
        return torch.cat([E.readout(t).float(), norm(E.backbone.fc_norm(m))], 1)

    return vec


def trained_info(E, F0, ck):
    """What a run trained, and how far its head moved from the frozen one."""
    keys = [k.removeprefix("enc.") for k in ck["state"]]
    a, b = (dict(m.named_parameters()) for m in (E, F0))

    def moved(ks):
        num = sum(float((a[k] - b[k]).float().pow(2).sum()) for k in ks)
        return (num / sum(float(b[k].float().pow(2).sum()) for k in ks)) ** 0.5

    return {
        "trained_tensors": len(keys),
        "all_tensors": len(b),
        "trained_backbone_tensors": sum(k.startswith("backbone.") for k in keys),
        "trained_head": sorted(k for k in keys if k.startswith("head.")),
        "rel_change_head_weight": round(moved(["head.weight"]), 4),
        "rel_change_backbone": round(
            moved([k for k in b if k.startswith("backbone.")]), 4
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--limit", type=int, default=0, help="first N queries only (smoke test)"
    )
    ap.add_argument(
        "--out", default="prehead", help="folder under <DATA_ROOT>/stage3/probes"
    )
    ap.add_argument(
        "--ref-dir",
        type=Path,
        required=True,
        help="reference ranks (phase1/, levels/) made on this GPU type",
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    ref_gpu = {
        k: json.loads((args.ref_dir / k / "summary.json").read_text())["gpu"]
        for k in ("phase1", "levels")
    }
    print(
        f"GPU {gpu}; gate reference {args.ref_dir.name} (made on an {ref_gpu['phase1']}); fp16; "
        f"models {list(MODELS)}; dev {list(LEVELS)}",
        flush=True,
    )
    assert set(ref_gpu.values()) == {gpu}, (ref_gpu, gpu)
    ref = {k: np.load(args.ref_dir / k / "ranks.npz") for k in ref_gpu}

    # ---- inputs
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
    stored = torch.from_numpy(
        np.load(GALLERY_RUN / "dinov3_h50k" / "gallery_normal.npy")
    )
    assert stored.shape == (len(gal), DIM), stored.shape
    g, ginfo = gallery([r["path"] for r in gal], stored, gpu)
    g = {"post": stored.cuda(), **{k: v.cuda() for k, v in g.items()}}
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    if args.limit:
        dev = dev[: args.limit]
    n = len(dev)
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    t0 = time.time()
    x = {}
    for lvl in LEVELS:
        d = dev_level(q_ids, lvl, args.workers)
        x[lvl] = {q: d[k] for q, k in QUERIES.items()}
        assert all(len(t) == n for t in x[lvl].values())
    print(
        f"queries built, {time.time() - t0:.0f} s: dev {n} queries x {len(LEVELS)} levels x {len(QUERIES)} sets",
        flush=True,
    )

    @torch.no_grad()
    def search(q, gv, dtype):
        sims = q.half().to(dtype) @ gv.to(dtype).T
        return to_rank(sims.topk(100, dim=1).indices.cpu().numpy(), q_hotel, g_hotel)

    # ---- per model: encode, rows, gate
    rank, rank32 = {}, {}  # (model, level, query type, space) -> ranks
    trained, cos_frozen, clean0 = {}, {}, {}
    gate_ok, F0 = True, None
    for name in MODELS:
        t0 = time.time()
        bound, ck = load_encoder(name)
        E = bound.__self__  # the Hotel module behind load_encoder's vector function
        if name == "frozen":
            F0 = E
        else:
            trained[name] = trained_info(E, F0, ck)
            print(f"TRAINED {name}: {trained[name]}", flush=True)
        vec = both(E)
        for lvl in LEVELS:
            for q, xx in x[lvl].items():
                v = encode(vec, xx, DTYPE)
                v = {"post": v[:, :DIM], "pre": v[:, DIM:]}
                if q == "c":
                    if name == "frozen":
                        clean0[lvl] = v
                    else:
                        cos_frozen[f"{name}|{lvl}"] = c = {
                            s: round(float((v[s] * clean0[lvl][s]).sum(1).mean()), 4)
                            for s in v
                        }
                        print(
                            f"ALIGNMENT {name} {lvl}: mean cosine with the frozen encoder's clean-query vector {c}"
                        )
                for s in SPACES:
                    qv = v["pre" if s == "pre" else "post"]
                    rank[(name, lvl, q, s)] = search(qv, g[s], torch.float16)
                    rank32[(name, lvl, q, s)] = search(qv, g[s], torch.float32)
        for lvl in LEVELS:
            for q, src, key in gated(name, lvl):
                same = float((rank[(name, lvl, q, "post")] == ref[src][key][:n]).mean())
                gate_ok &= same == 1.0
                print(
                    f"GATE {name:<14} {lvl:<6} {q} post vs {key} ({src}): identical ranks in "
                    f"{100 * same:.1f}% of queries -> {'OK' if same == 1.0 else 'FAIL'}",
                    flush=True,
                )
        print(f"{name} encoded and searched, {time.time() - t0:.0f} s", flush=True)
    if not gate_ok and not args.limit:  # all models are gated first
        raise SystemExit("GATE FAILED: nothing scored")
    print(
        f"GATE {'passed' if gate_ok else 'FAILED (smoke run: not enforced)'}",
        flush=True,
    )

    # ---- numbers
    boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))

    def hit(key, K, r=rank):
        return found(r[key], K).astype(float)

    R = {key: [round(100 * hit(key, K).mean(), 1) for K in KS] for key in rank}
    DF = {
        (m, lvl, q, K): interval(
            hit((m, lvl, q, "pre"), K) - hit((m, lvl, q, "post"), K), boot
        )
        for m in MODELS
        for lvl in LEVELS
        for q in QUERIES
        for K in KS
    }
    GAP = {
        (lvl, s): interval(
            hit(("frozen", lvl, "c", s), 10) - hit(("frozen", lvl, "h", s), 10), boot
        )
        for lvl in LEVELS
        for s in ("post", "pre")
    }
    H32 = {  # hit-count change when the search runs in fp32
        key: [int(hit(key, K, rank32).sum() - hit(key, K).sum()) for K in KS]
        for key in rank
    }

    # ---- print
    for m in MODELS:
        for lvl in LEVELS:
            print(
                f"\n=== {m}, dev {lvl}, {n} queries. R@1 / R@10 / R@100 (percent)   [fp32 search: change in hits]"
            )
            for q in QUERIES:
                for s in SPACES:
                    a, b, c = R[(m, lvl, q, s)]
                    print(
                        f"  {q}  {s:<8}{a:5.1f} / {b:5.1f} / {c:5.1f}   {H32[(m, lvl, q, s)]}"
                    )
                print(
                    f"  {q}  pre - post  "
                    + "   ".join(f"R@{K} {dstr(DF[(m, lvl, q, K)])}" for K in KS)
                )
    print(
        f"(differences in percentage points [95% paired bootstrap over queries, {N_BOOT} resamples, seed {SEED}]; "
        "* = interval excludes 0)"
    )
    print("\n=== OCCLUSION GAP, frozen encoder: c - h at R@10")
    for (lvl, s), t in GAP.items():
        print(f"  dev {lvl:<6} {s:<5}{dstr(t)}")
    seed_ms, lines = {}, []
    for lvl in LEVELS:
        print(
            f"\n=== dev {lvl}, occl-mixed: mean +- std (ddof 1) over {len(SEEDED)} seeds. R@1 / R@10 / R@100"
        )
        for q in QUERIES:
            for s in SPACES:
                a = np.array([R[(m, lvl, q, s)] for m in SEEDED])
                mu, sd = seed_ms[(lvl, q, s)] = (a.mean(0), a.std(0, ddof=1))
                cells = " / ".join(f"{i:5.1f}+-{j:3.1f}" for i, j in zip(mu, sd))
                print(
                    f"  {q}  {s:<8}{cells}   (R@10 seeds {', '.join(f'{t:.1f}' for t in a[:, 1])})"
                )
            for K in KS:
                line = seed_line(
                    f"{q} pre-post R@{K}", [DF[(m, lvl, q, K)] for m in SEEDED]
                )
                lines.append(f"dev {lvl}{line}")
                print(line)

    # ---- save
    out = OUT / "probes" / args.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "kind",
                "model",
                "level",
                "query",
                "row",
                "metric",
                "value",
                "lo",
                "hi",
                "excludes_0",
            ]
        )
        for (m, lvl, q, s), vals in R.items():
            for K, val in zip(KS, vals):
                w.writerow(["recall", m, lvl, q, s, f"R@{K}", val, "", "", ""])
        for (m, lvl, q, K), (val, lo, hi, ex) in DF.items():
            w.writerow(["diff", m, lvl, q, "pre-post", f"R@{K}", val, lo, hi, int(ex)])
        for (lvl, s), (val, lo, hi, ex) in GAP.items():
            w.writerow(["gap", "frozen", lvl, "c-h", s, "R@10", val, lo, hi, int(ex)])
    np.savez(out / "ranks.npz", **{"|".join(k): v for k, v in rank.items()})
    stat = ("value", "lo", "hi", "excludes_0")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "models": list(MODELS),
                "levels": list(LEVELS),
                "n": n,
                "gpu": gpu,
                "precision": "fp16",
                "gate_ok": bool(gate_ok),
                "gate": "identical ranks in 100% of queries, every post row",
                "reference": args.ref_dir.name,
                "reference_gpu": ref_gpu,
                "gallery": ginfo,
                "fc_norm": "Identity",
                "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": 95},
                "trained": trained,
                "clean_query_cosine_with_frozen": cos_frozen,
                "recall": {
                    "|".join(k): dict(zip(map(str, KS), v)) for k, v in R.items()
                },
                "fp32_search_hit_change": {"|".join(k): v for k, v in H32.items()},
                "diff_pre_minus_post": {
                    f"{m}|{lvl}|{q}|R@{K}": dict(zip(stat, t))
                    for (m, lvl, q, K), t in DF.items()
                },
                "occlusion_gap_R@10_frozen": {
                    "|".join(k): dict(zip(stat, t)) for k, t in GAP.items()
                },
                "seed_mean_std": {
                    "|".join(k): {
                        f"R@{K}": [round(float(mu[i]), 2), round(float(sd[i]), 2)]
                        for i, K in enumerate(KS)
                    }
                    for k, (mu, sd) in seed_ms.items()
                },
                "summary_lines": lines,
            },
            indent=1,
        )
    )
    if args.limit:
        print(
            f"smoke test: first {args.limit} queries, results saved under --out {args.out}"
        )
    print("PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
