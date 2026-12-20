"""SteerViT text prompts on the dev split (run s1-06; the parked side experiment in the stage-2 spec).

Each prompt is a fixed prompt: the same text steers every query and every gallery photo, so
steered vectors stay comparable. Prompts G1-G3 and D1-D7 are the list jmacd867 approved (Q22);
"none" runs SteerViT with no text, which is plain DINOv2 and should match s1-01 / s1-02.

Query types true_paste (clean reference), black, flux_fill; levels low, medium, high. Settings:
- cls: the final [CLS] token (SteerViT's own global feature)
- pool_all: mean of all final patch tokens
- pool_visible: mean of the final patch tokens the hole does not touch (mask-aware pooling)
Gallery vectors are cls for cls and pool_all for both pooled settings.

Photos are squashed to 336 x 336 as in s1-01; a patch is hidden if any pixel is in the hole.
Scoring and the paired bootstrap follow mask_methods_dev.py. Every row is compared against the
same query type and setting with no prompt, and against the FLUX-filled [CLS] query with no
prompt (the bar to beat).

Writes <DATA_ROOT>/stage1/s1-06/{gallery_<prompt>.npz, results.csv, summary.json, ranks.npz}.
Gallery vectors are cached per prompt, so a stopped run resumes.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steervit_stage0"))
import common  # sets HF_HUB_CACHE before huggingface_hub is imported

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from local_paths import DATA_ROOT, local_path
from mask_methods_dev import KS, N_BOOT, SEED, Photos, first_hit_ranks, found
from timm.data import resolve_data_config
from torch.utils.data import DataLoader

PROMPTS = {
    "none": None,
    "G1": "a hotel room",
    "G2": "the furniture and decor of a hotel room",
    "G3": "the walls, floor and furniture of the room",
    "D1": "the bed and headboard",
    "D2": "the lamps and artwork on the wall",
    "D3": "the window and curtains",
    "D4": "the nightstand and lamp",
    "D5": "the carpet and flooring pattern",
    "D6": "the desk, chair and TV",
    "D7": "the bathroom sink, mirror and shower",
}
LEVELS = ("low", "medium", "high")
QTYPES = ("true_paste", "black", "flux_fill")
DEV = DATA_ROOT / "dev"
OUT = DATA_ROOT / "stage1" / "s1-06"


def l2(x):
    return F.normalize(x.float(), dim=-1)


class Steer:
    def __init__(self, device):
        self.model, _, _, load = common.load_steervit(device)
        assert not [k for k in load.missing_keys if "gated_cross_attn" in k]
        assert self.model.image_size[0] == 336
        cfg = resolve_data_config({}, model=self.model.vision_model.trunk)
        self.mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
        self.device = device

    @torch.no_grad()
    def tokens(self, x_uint8, text):
        x = (x_uint8.to(self.device).float() / 255 - self.mean) / self.std
        texts = None if text is None else [text] * x.shape[0]
        with torch.autocast("cuda", dtype=torch.float16):
            t = self.model(x, texts)
        return t.float()


def encode(st, paths, holes, text, batch=128):
    out = {k: [] for k in ("cls", "pool_all", "pool_visible")}
    dl = DataLoader(Photos(paths, holes), batch_size=batch, num_workers=16)
    for x, hidden in dl:
        t = st.tokens(x, text)
        out["cls"].append(l2(t[:, 0]).half().cpu())
        out["pool_all"].append(l2(t[:, 1:].mean(1)).half().cpu())
        vis = (~hidden).to(t.device).float()
        pv = (t[:, 1:] * vis[..., None]).sum(1) / vis.sum(1, keepdim=True).clamp(min=1)
        out["pool_visible"].append(l2(pv).half().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    args = ap.parse_args()
    prompts = args.prompts.split(",")
    OUT.mkdir(parents=True, exist_ok=True)

    device = common.select_device()
    st = Steer(device)

    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    manifests = {}
    for qt in QTYPES:
        for lvl in LEVELS:
            with open(DEV / "queries" / qt / lvl / "manifest.csv") as f:
                m = {r["image_id"]: r for r in csv.DictReader(f)}
            manifests[(qt, lvl)] = m

    ranks = {}
    for pid in prompts:
        text = PROMPTS[pid]
        t0 = time.time()
        gf = OUT / f"gallery_{pid}.npz"
        if gf.exists():
            z = np.load(gf)
            g = {"cls": torch.from_numpy(z["cls"]), "pool": torch.from_numpy(z["pool"])}
        else:
            v = encode(st, [r["path"] for r in gal], None, text)
            g = {"cls": v["cls"], "pool": v["pool_all"]}
            np.savez(gf, cls=g["cls"].numpy(), pool=g["pool"].numpy())
        g = {k: v.to(device) for k, v in g.items()}
        print(f"[{pid}] gallery {len(gal)} photos, {time.time() - t0:.0f} s", flush=True)
        for qt in QTYPES:
            for lvl in LEVELS:
                m = manifests[(qt, lvl)]
                vecs = encode(st, [m[i]["path"] for i in q_ids], [m[i]["hole"] for i in q_ids], text)
                for setting, v in vecs.items():
                    gv = g["cls"] if setting == "cls" else g["pool"]
                    ranks[(pid, lvl, qt, setting)] = first_hit_ranks(v.to(device), gv, q_hotel, g_hotel)
        r10 = {
            lvl: round(100 * found(ranks[(pid, lvl, "black", "cls")], 10).mean(), 1) for lvl in LEVELS
        }
        print(f"[{pid}] done in {time.time() - t0:.0f} s; black [CLS] R@10 {r10}", flush=True)
        np.savez(
            OUT / "ranks.npz",
            image_ids=np.array(q_ids),
            **{"|".join(key): r for key, r in ranks.items()},
        )

    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(dev), size=(N_BOOT, len(dev)))

    def compare(r, ref):
        res = {}
        for k in KS:
            d = found(r, k) - found(ref, k)
            lo, hi = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
            res[k] = (round(100 * d.mean(), 1), f"[{lo:+.1f}, {hi:+.1f}]")
        return res

    rows = []
    for (pid, lvl, qt, setting), r in ranks.items():
        row = {"prompt": pid, "text": PROMPTS[pid] or "", "level": lvl, "query": qt, "setting": setting}
        for k in KS:
            row[f"R@{k}"] = round(100 * found(r, k).mean(), 1)
        refs = {}
        if "none" in prompts:
            refs["noprompt"] = ranks[("none", lvl, qt, setting)]
            refs["flux_cls"] = ranks[("none", lvl, "flux_fill", "cls")]
        for name, ref in refs.items():
            for k, (d, ci) in compare(r, ref).items():
                row[f"vs_{name}@{k}"] = d
                row[f"ci_{name}@{k}"] = ci
        rows.append(row)
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps({"prompts": PROMPTS, "rows": rows}, indent=2))

    for lvl in LEVELS:
        print(f"\n{lvl}: R@10 (vs no prompt; vs FLUX [CLS] no prompt)")
        for r in rows:
            if r["level"] == lvl and r["query"] == "black" or r["level"] == lvl and r["prompt"] == "none":
                line = f"  {r['prompt']:<5} {r['query']:<11} {r['setting']:<13} {r['R@10']:5.1f}"
                if "vs_noprompt@10" in r:
                    line += f"  {r['vs_noprompt@10']:+5.1f} {r['ci_noprompt@10']}"
                    line += f"  {r['vs_flux_cls@10']:+5.1f} {r['ci_flux_cls@10']}"
                print(line)
    print("DONE")


if __name__ == "__main__":
    main()
