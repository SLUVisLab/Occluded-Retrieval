"""Example panels for s1-02: what the query looks like and what each setting retrieves.

For a few dev queries at one level, one PNG each: the clean (true_paste), black-mask (with
the hidden patches marked) and FLUX-filled versions of the query, then the top-5 gallery
photos for black-mask [CLS], FLUX-filled [CLS] and visible-token encoding (pooled). Results
from the query's own hotel get a green border.

Queries are picked from s1-02's saved ranks so the settings disagree: visible-token hits
where black [CLS] misses, FLUX hits where visible-token misses, and one where all miss.

**The panels are made from dataset photos: they stay in <DATA_ROOT>/stage1/examples/, never
in git and never shared publicly.** Runs on CPU.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_paths import DATA_ROOT, local_path
from mask_methods_dev import GRID, PATCH, RES, Encoder, Photos, l2

DEV = DATA_ROOT / "dev"
TOPK = 5


def pick(ranks, lvl, rng):
    def hit(key):
        r = ranks[f"{lvl}|{key}"]
        return (r > 0) & (r <= 10)

    black, flux, vt = hit("black|cls"), hit("flux_fill|cls"), hit("black|vt_pool")
    groups = {
        "visible-token hits, black [CLS] misses": np.flatnonzero(vt & ~black),
        "FLUX hits, visible-token misses": np.flatnonzero(flux & ~vt),
        "all three miss": np.flatnonzero(~vt & ~flux & ~black),
    }
    chosen = []
    for name, idx in groups.items():
        n = 3 if name.startswith("visible") else 2 if name.startswith("FLUX") else 1
        for i in rng.choice(idx, size=min(n, len(idx)), replace=False):
            chosen.append((int(i), name))
    return chosen, {k: len(v) for k, v in groups.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="high")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    lvl = args.level

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranks = np.load(DATA_ROOT / "stage1" / "s1-02" / "ranks.npz")
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
    gdir = DATA_ROOT / "stage1" / "s1-01"
    g_cls = torch.from_numpy(np.load(gdir / "gallery_cls.npy")).float()
    g_pool = torch.from_numpy(np.load(gdir / "gallery_pool.npy")).float()

    def manifest(qt):
        with open(DEV / "queries" / qt / lvl / "manifest.csv") as f:
            return {r["image_id"]: r for r in csv.DictReader(f)}

    m = {qt: manifest(qt) for qt in ("true_paste", "black", "flux_fill")}
    chosen, counts = pick(ranks, lvl, np.random.default_rng(args.seed))
    print("queries per group:", counts)

    enc = Encoder(torch.device("cpu"))
    out_dir = DATA_ROOT / "stage1" / "examples" / lvl
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, why in chosen:
        row = dev[i]
        iid, hotel = row["image_id"], int(row["hotel_id"])
        hole = m["black"][iid]["hole"]
        x_black, hidden = Photos([m["black"][iid]["path"]], [hole])[0]
        x_flux, _ = Photos([m["flux_fill"][iid]["path"]], [hole])[0]
        t_black = enc.tokens(x_black[None])[0]
        t_flux = enc.tokens(x_flux[None])[0]
        keep = torch.nonzero(~hidden).squeeze(1)
        t_vt = enc.tokens(x_black[None], keep=keep)[0]
        settings = {
            "black-mask [CLS]": (l2(t_black[0]), g_cls),
            "FLUX-filled [CLS]": (l2(t_flux[0]), g_cls),
            "visible-token, pooled": (l2(t_vt[1:].mean(0)), g_pool),
        }

        fig, axes = plt.subplots(4, TOPK, figsize=(TOPK * 2.6, 4 * 2.3))
        for ax in axes.ravel():
            ax.axis("off")
        views = [
            ("clean (true_paste)", m["true_paste"][iid]["path"], False),
            ("black-mask, hidden patches", m["black"][iid]["path"], True),
            ("FLUX-filled", m["flux_fill"][iid]["path"], False),
        ]
        for c, (title, path, grid) in enumerate(views):
            img = np.asarray(Image.open(path).convert("RGB").resize((RES, RES)))
            axes[0, c].imshow(img)
            if grid:
                h = hidden.numpy().reshape(GRID, GRID)
                overlay = np.zeros((RES, RES, 4))
                overlay[..., 0] = 1.0
                overlay[..., 3] = 0.35 * np.kron(h, np.ones((PATCH, PATCH)))
                axes[0, c].imshow(overlay)
            axes[0, c].set_title(title, fontsize=9)
        axes[0, 3].text(
            0,
            0.5,
            f"dev query {iid}\nhotel {hotel}\n{lvl} occlusion\n\n{why}",
            fontsize=9,
            va="center",
        )
        for r, (name, (q, g)) in enumerate(settings.items(), start=1):
            top = (g @ q).topk(TOPK).indices.numpy()
            rank = int(
                ranks[
                    f"{lvl}|"
                    + {
                        "black-mask [CLS]": "black|cls",
                        "FLUX-filled [CLS]": "flux_fill|cls",
                        "visible-token, pooled": "black|vt_pool",
                    }[name]
                ][i]
            )
            for c, gi in enumerate(top):
                ax = axes[r, c]
                img = Image.open(gal[gi]["path"]).convert("RGB")
                img.thumbnail((300, 300))
                ax.imshow(img)
                ok = g_hotel[gi] == hotel
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_edgecolor("limegreen" if ok else "lightgray")
                    s.set_linewidth(4 if ok else 1)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.axis("on")
            first = (
                f"first correct at rank {rank}"
                if rank
                else "no correct hotel in top 100"
            )
            axes[r, 0].set_title(f"{name}: {first}", fontsize=9, loc="left")
        fig.tight_layout()
        p = out_dir / f"query_{iid}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        print(f"wrote {p}  ({why})")


if __name__ == "__main__":
    main()
