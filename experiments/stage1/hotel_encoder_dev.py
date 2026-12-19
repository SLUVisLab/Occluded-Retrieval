"""The baselines author's hotel-trained DINOv3 (and plain DINOv3) with and without the mask, on the dev split.

Run s1-03 (and s1-04 for the extra FLUX seeds). Same dev queries, gallery, metric and paired
bootstrap as mask_methods_dev.py, but with DINOv3 ViT-B/16 as the baselines author evaluates it: resize the
short side to 224 (bicubic), center-crop 224, fp16. The dilated hole goes through the same
resize and crop (nearest); a 16 px patch is hidden if any of its pixels is in the hole
(--hide-frac 0, the default), or, as a sensitivity check, if more than that fraction of it is.

Encoders:
- dinov3_h50k: The baselines author's fine-tune on Hotels-50K training hotels that are not test hotels
  (scripts/train_encoder.py in inpaint-retrieval): the average of the final patch tokens,
  then a 768 -> 512 linear head.
- dinov3: the same backbone without hotel training and without a head (control).

Settings (all without a prompt; "head" is the linear head, identity for plain DINOv3):
- normal: head(mean of all final patch tokens), the model's own retrieval vector
- cls: head(final [CLS] token), for reference only (the head was trained on the average)
- pool_visible: head(mean of the final patch tokens the hole does not touch), mask-aware pooling
- vt_normal / vt_cls: visible-token encoding. Hidden patch tokens, and the same rows of the
  rotary position embedding, are dropped before the blocks; the 5 prefix tokens are kept.

The gallery uses normal for every setting except cls / vt_cls, which use the gallery's cls.
Embeddings are saved: <DATA_ROOT>/stage1/<run>/<encoder>/{gallery_*.npy, q_<level>_<qtype>.npz}
(the gallery is cached in s1-03 and reused by later runs).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import DATA_ROOT, local_path

ARCH = "vit_base_patch16_dinov3.lvd1689m"
RES, PATCH = 224, 16
GRID = RES // PATCH
LEVELS = ("low", "medium", "high")
QTYPES = ("true_paste", "black", "white", "flux_fill")
ENCODERS = ("dinov3_h50k", "dinov3")
SETTINGS = ("normal", "cls", "pool_visible", "vt_normal", "vt_cls")
KS = (1, 10, 100)
N_BOOT, SEED = 10_000, 0
DEV = DATA_ROOT / "dev"
GALLERY_RUN = DATA_ROOT / "stage1" / "s1-03"

IMG_T = T.Compose(
    [
        T.Resize(RES, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(RES),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)
MASK_T = T.Compose(
    [T.Resize(RES, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(RES)]
)


class Photos(Dataset):
    def __init__(self, paths, holes=None, hide_frac=0.0):
        self.paths, self.holes, self.hide_frac = paths, holes, hide_frac

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = IMG_T(Image.open(self.paths[i]).convert("RGB"))
        if self.holes is None:
            return x, torch.zeros(GRID * GRID, dtype=torch.bool)
        h = np.asarray(MASK_T(Image.open(self.holes[i]).convert("L"))) > 127
        hidden = h.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).ravel() > self.hide_frac
        return x, torch.from_numpy(hidden)


class Encoder:
    def __init__(self, name, device):
        if name == "dinov3_h50k":
            ck = local_path("IPR_OUTPUTS_DIR") / "encoder_h50k" / "best.pt"
            sd = torch.load(ck, map_location="cpu", weights_only=True)
            self.bb = timm.create_model(ARCH, pretrained=False, num_classes=0)
            head = torch.nn.Linear(self.bb.num_features, sd["dim"])
            model = torch.nn.ModuleDict({"backbone": self.bb, "head": head})
            res = model.load_state_dict(sd["model"], strict=True)
            assert not res.missing_keys and not res.unexpected_keys, res
            self.info = {"epoch": sd["epoch"], "val_r1": sd["val_r1"]}
        else:
            self.bb = timm.create_model(ARCH, pretrained=True, num_classes=0)
            head = torch.nn.Identity()
            self.info = {}
        self.head = head.to(device).eval().half()
        self.bb = self.bb.to(device).eval().half()
        assert not getattr(self.bb, "rope_mixed", False)
        self.npt = self.bb.num_prefix_tokens
        self.device = device

    @torch.no_grad()
    def tokens(self, x, keep=None):
        """Final tokens. keep: indices of patches to keep (batch of one), or None for all."""
        m = self.bb
        t, rope = m._pos_embed(m.patch_embed(x.to(self.device).half()))
        if keep is not None:
            assert t.shape[0] == 1
            t = torch.cat([t[:, : self.npt], t[:, self.npt :][:, keep]], dim=1)
            rope = rope[keep]
        t = m.norm_pre(t)
        for blk in m.blocks:
            t = blk(t, rope=rope)
        return m.norm(t)

    @torch.no_grad()
    def readout(self, pooled):
        return F.normalize(self.head(self.bb.fc_norm(pooled)).float(), dim=-1)


def encode_gallery(enc, paths):
    out = {"normal": [], "cls": []}
    dl = DataLoader(Photos(paths), batch_size=128, num_workers=16)
    for i, (x, _) in enumerate(dl):
        t = enc.tokens(x)
        out["normal"].append(enc.readout(t[:, enc.npt :].mean(1)).half().cpu())
        out["cls"].append(enc.readout(t[:, 0]).half().cpu())
        if i % 40 == 0:
            print(f"  gallery {i * 128}/{len(paths)}", flush=True)
    return {k: torch.cat(v) for k, v in out.items()}


def encode_queries(enc, paths, holes, hide_frac=0.0):
    out = {k: [] for k in SETTINGS}
    hidden_frac = []
    dl = DataLoader(Photos(paths, holes, hide_frac), batch_size=64, num_workers=16)
    for x, hidden in dl:
        t = enc.tokens(x)
        p = t[:, enc.npt :]
        out["normal"].append(enc.readout(p.mean(1)))
        out["cls"].append(enc.readout(t[:, 0]))
        vis = (~hidden).to(t.device).half()
        out["pool_visible"].append(
            enc.readout((p * vis[..., None]).sum(1) / vis.sum(1, keepdim=True))
        )
        for j in range(x.shape[0]):  # visible-token encoding: different length per image
            keep = torch.nonzero(~hidden[j]).squeeze(1).to(enc.device)
            tj = enc.tokens(x[j : j + 1], keep=keep)
            out["vt_normal"].append(enc.readout(tj[:, enc.npt :].mean(1)))
            out["vt_cls"].append(enc.readout(tj[:, 0]))
        hidden_frac.append(hidden.float().mean(1))
    return {k: torch.cat(v).cpu() for k, v in out.items()}, torch.cat(hidden_frac)


def first_hit_ranks(q, g, q_hotel, g_hotel):
    sims = q.to(g.device).half() @ g.T
    top = sims.topk(100, dim=1).indices.cpu().numpy()
    hits = g_hotel[top] == q_hotel[:, None]
    return np.where(hits.any(1), hits.argmax(1) + 1, 0)


def found(r, k):
    return ((r > 0) & (r <= k)).astype(float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="s1-03")
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--qtypes", default=",".join(QTYPES))
    ap.add_argument("--hide-frac", type=float, default=0.0, help="0: any hole pixel hides a patch")
    args = ap.parse_args()
    encoders, levels = args.encoders.split(","), args.levels.split(",")
    qtypes = args.qtypes.split(",")
    out_root = DATA_ROOT / "stage1" / args.run
    device = torch.device("cuda")

    with open(local_path("INPAINT_RETRIEVAL_DIR") / "manifests" / "gallery.csv") as f:
        gal = list(csv.DictReader(f))
    g_hotel = np.array([int(r["hotel_id"]) for r in gal])
    with open(DEV / "dev_1k.csv") as f:
        dev = list(csv.DictReader(f))
    q_hotel = np.array([int(r["hotel_id"]) for r in dev])
    q_ids = [r["image_id"] for r in dev]
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(dev), size=(N_BOOT, len(dev)))

    for ename in encoders:
        enc = Encoder(ename, device)
        out = out_root / ename
        out.mkdir(parents=True, exist_ok=True)
        gdir = GALLERY_RUN / ename
        gdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if all((gdir / f"gallery_{k}.npy").exists() for k in ("normal", "cls")):
            g = {k: torch.from_numpy(np.load(gdir / f"gallery_{k}.npy")) for k in ("normal", "cls")}
        else:
            g = encode_gallery(enc, [r["path"] for r in gal])
            for k, v in g.items():
                np.save(gdir / f"gallery_{k}.npy", v.numpy())
        print(f"{ename}: gallery {len(gal)} photos, {time.time() - t0:.0f} s {enc.info}", flush=True)
        g = {k: v.to(device) for k, v in g.items()}

        ranks, hidden_share = {}, {}
        for lvl in levels:
            for qt in qtypes:
                with open(DEV / "queries" / qt / lvl / "manifest.csv") as f:
                    m = {r["image_id"]: r for r in csv.DictReader(f)}
                vecs, hf = encode_queries(
                    enc,
                    [m[i]["path"] for i in q_ids],
                    [m[i]["hole"] for i in q_ids],
                    args.hide_frac,
                )
                np.savez(
                    out / f"q_{lvl}_{qt}.npz",
                    image_ids=np.array(q_ids),
                    **{k: v.half().numpy() for k, v in vecs.items()},
                )
                hidden_share[lvl] = float(hf.mean())
                for setting, v in vecs.items():
                    gv = g["cls"] if setting in ("cls", "vt_cls") else g["normal"]
                    ranks[(lvl, qt, setting)] = first_hit_ranks(v, gv, q_hotel, g_hotel)
                print(f"{ename} {lvl}/{qt} done", flush=True)

        refs = [(n, qt) for n, qt in (("black", "black"), ("flux", "flux_fill")) if qt in qtypes]
        rows = []
        for (lvl, qt, setting), r in ranks.items():
            row = {"encoder": ename, "level": lvl, "query": qt, "setting": setting}
            for k in KS:
                row[f"R@{k}"] = round(100 * found(r, k).mean(), 1)
            for name, ref_qt in refs:
                ref = ranks[(lvl, ref_qt, "normal")]
                for k in KS:
                    d = found(r, k) - found(ref, k)
                    lo, hi = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
                    row[f"vs_{name}@{k}"] = round(100 * d.mean(), 1)
                    row[f"ci_{name}@{k}"] = f"[{lo:+.1f}, {hi:+.1f}]"
            rows.append(row)
        np.savez(
            out / "ranks.npz",
            image_ids=np.array(q_ids),
            **{"|".join(key): r for key, r in ranks.items()},
        )
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        (out / "summary.json").write_text(
            json.dumps({"hidden_patch_share": hidden_share, "info": enc.info, "rows": rows}, indent=2)
        )
        print(f"\n{ename}: hidden patch share", {k: round(v, 3) for k, v in hidden_share.items()})
        for lvl in levels:
            head = "".join(f"   R@10 vs {n} normal    " for n, _ in refs)
            print(f"\n{ename} {lvl}:  query/setting              R@1   R@10  R@100{head}")
            for r in rows:
                if r["level"] == lvl:
                    line = (
                        f"  {r['query']:<13} {r['setting']:<12} {r['R@1']:5.1f} {r['R@10']:6.1f}"
                        f" {r['R@100']:6.1f}"
                    )
                    for name, _ in refs:
                        line += f"   {r[f'vs_{name}@10']:+5.1f} {r[f'ci_{name}@10']}"
                    print(line, flush=True)
        del enc
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
