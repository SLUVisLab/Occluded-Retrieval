"""Score stage-2 checkpoints on the 500 held-out queries: clean, black silhouette, and FLUX-filled
(when flux_heldout.py has made the fills). Held-out data only; never dev or test.

  python eval_heldout.py                     # every run in <DATA_ROOT>/stage2/runs with a best.pt
  python eval_heldout.py --runs occl,fi-k8

For each query the rank of the first same-hotel gallery photo (top 100), with the gallery and the
exclusions of train.recall() (the query's own visit and the other queries removed). Clean queries
go in with nothing hidden. The black-silhouette numbers must reproduce each run's logged best
validation score; the script stops if they do not.

Paired bootstrap (10,000 resamples, 95%) of R@1 and R@10 against the frozen encoder on the same
query type, and against the frozen encoder on the FLUX-filled query (the bar to beat).
Writes <DATA_ROOT>/stage2/heldout_eval/{ranks.npz, results.json}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Hotel
from silhouettes import VOC_CACHE, Silhouettes
from train import GAL, OUT, build, heldout_vectors

from data import ValQueries, hidden_patches, splits, to_tensor

FLUX_DIR = OUT / "flux_heldout"
EVAL_DIR = OUT / "heldout_eval"
N_BOOT = 10_000


class FluxQueries(Dataset):
    """FLUX-filled held-out queries (224 x 224 PNGs from flux_heldout.py) with their holes."""

    def __init__(self, vq: ValQueries):
        self.vq = vq

    def __len__(self):
        return len(self.vq)

    def __getitem__(self, i):
        a = np.array(Image.open(FLUX_DIR / f"q{i:03d}.png").convert("RGB"))
        x = to_tensor(a)
        return x, x, hidden_patches(self.vq.hole(i))


def first_hit(qv, val, gal):
    qi = torch.from_numpy(np.flatnonzero(val["query"].to_numpy())).cuda()
    h = torch.from_numpy(val.hotel_id.to_numpy()).cuda()
    v = torch.from_numpy(val.groupby(["hotel_id", "visit"]).ngroup().to_numpy()).cuda()
    S = qv.cuda() @ gal.cuda().T
    S[v[qi][:, None] == v[None]] = -2
    S[:, qi] = -2
    hit = (h[S.topk(100, dim=1).indices] == h[qi][:, None]).cpu().numpy()
    return np.where(hit.any(1), hit.argmax(1) + 1, 0)


def found(r, k):
    return ((r > 0) & (r <= k)).astype(float)


def load_run(name):
    d = OUT / "runs" / name
    args = json.loads((d / "args.json").read_text())
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    teacher = Hotel()
    model = build(args["method"], args["k"], teacher)
    res = model.load_state_dict(ck["state"], strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    missing_trainable = [k for k in ck["state"] if k in res.missing_keys]
    assert not missing_trainable, missing_trainable
    return model.cuda().eval(), ck["val"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--voc", action="store_true",
                    help="unseen shapes: held-out holes from PASCAL VOC person outlines (writes heldout_eval_voc/)")
    args = ap.parse_args()
    runs = args.runs.split(",") if args.runs else sorted(
        p.parent.name for p in (OUT / "runs").glob("*/best.pt")
    )
    _, _, val = splits()
    gal = torch.from_numpy(np.load(GAL)).float()
    sils = Silhouettes(VOC_CACHE) if args.voc else None
    vq = ValQueries(val[val["query"]].path.to_numpy(), fill_mode="black", sils=sils)
    out_dir = OUT / "heldout_eval_voc" if args.voc else EVAL_DIR
    have_flux = not args.voc and all((FLUX_DIR / f"q{i:03d}.png").exists() for i in range(len(vq)))
    sets = {"clean": vq, "black": vq} | ({"flux": FluxQueries(vq)} if have_flux else {})
    print(f"runs {runs}; query types {list(sets)}", flush=True)

    ranks = {}
    for name in ["frozen", *runs]:
        if name == "frozen":
            model, logged = Hotel().cuda().eval(), None
            encode = lambda b, clean, m=model: m.vector(b[0 if clean else 1].cuda())
        else:
            model, logged = load_run(name)
            def encode(b, clean, m=model):
                hid = torch.zeros_like(b[2]) if clean else b[2]
                return m(b[0 if clean else 1].cuda(), hid.cuda())
        for qt, ds in sets.items():
            qv = heldout_vectors(lambda b, qt=qt, f=encode: f(b, qt == "clean"), ds, workers=args.workers)
            ranks[(name, qt)] = first_hit(qv, val, gal)
        if logged is not None and not args.voc:
            got = [round(100 * found(ranks[(name, "black")], k).mean(), 1) for k in (1, 10)]
            ok = all(abs(g - lg) < 0.25 for g, lg in zip(got, logged))
            print(f"{name}: black R@1/R@10 {got}, logged best {logged} {'OK' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                raise SystemExit(f"{name}: does not reproduce its logged validation score")
        del model
        torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(vq), size=(N_BOOT, len(vq)))

    def cmp(r, ref):
        out = {}
        for k in (1, 10):
            d = found(r, k) - found(ref, k)
            lo, hi = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
            out[f"R@{k}"] = [round(100 * d.mean(), 1), round(lo, 1), round(hi, 1)]
        return out

    rows = []
    for (name, qt), r in ranks.items():
        row = {"run": name, "query": qt, **{f"R@{k}": round(100 * found(r, k).mean(), 1) for k in (1, 10, 100)}}
        row["vs_frozen_same_query"] = cmp(r, ranks[("frozen", qt)])
        if have_flux:
            row["vs_frozen_flux"] = cmp(r, ranks[("frozen", "flux")])
        rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "ranks.npz", **{f"{n}|{q}": r for (n, q), r in ranks.items()})
    (out_dir / "results.json").write_text(json.dumps(rows, indent=1))
    print("\nrun            query   R@1   R@10  R@100   R@10 vs frozen same query")
    for row in rows:
        d = row["vs_frozen_same_query"]["R@10"]
        line = f"{row['run']:<14} {row['query']:<6} {row['R@1']:5.1f} {row['R@10']:6.1f} {row['R@100']:6.1f}   {d[0]:+5.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"
        if have_flux:
            f = row["vs_frozen_flux"]["R@10"]
            line += f"   vs frozen FLUX {f[0]:+5.1f} [{f[1]:+.1f}, {f[2]:+.1f}]"
        print(line)
    print("EVAL DONE")


if __name__ == "__main__":
    main()
