"""Correctness checks for model.py (fp32, one GPU). Exits non-zero on failure.

1. Blocking hidden patches as attention keys == removing them (for the visible patches),
   up to fp32 rounding relative to the largest feature.
2. FeatureInpainter with nothing hidden == the frozen encoder's vector, for every k.
3. MaskTokenAdapter at init with nothing hidden == the frozen encoder's vector.
4. Hotel.vector == the baselines author's DinoEmbedder.encode_image (normalised).
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_paths import local_path
from model import FeatureInpainter, Hotel, MaskTokenAdapter, n_trainable

torch.manual_seed(0)
dev = torch.device("cuda")
enc = Hotel().to(dev).eval()
x = torch.randn(4, 3, 224, 224, device=dev)
ok = True


def check(name, d, tol):
    global ok
    print(f"{name}: max diff {d:.2e} {'OK' if d < tol else 'FAIL'}")
    ok &= d < tol


with torch.no_grad():
    # 1
    hidden = torch.zeros(4, 196, dtype=torch.bool, device=dev)
    hidden[:, 60:110] = True
    hidden[1, ::3] = True
    t, rope = enc.embed(x)
    keys = torch.cat([hidden.new_ones(4, enc.npt), ~hidden], 1)
    a = enc.blocks(t, rope, 0, 12, key_mask=keys)
    d, mx = 0.0, 0.0
    for j in range(4):
        keep = torch.nonzero(~hidden[j]).squeeze(1)
        tj = torch.cat([t[j : j + 1, : enc.npt], t[j : j + 1, enc.npt :][:, keep]], 1)
        b = enc.blocks(tj, rope[keep], 0, 12)
        d = max(d, (a[j, enc.npt :][keep] - b[0, enc.npt :]).abs().max().item())
        d = max(d, (a[j, : enc.npt] - b[0, : enc.npt]).abs().max().item())
        mx = max(mx, b.abs().max().item())
    # relative: a few DINOv3 tokens reach ~1e4, so fp32 rounding alone gives ~5e-3 absolute
    check("1 key mask == drop (relative)", d / mx, 1e-5)
    # 2
    none = torch.zeros(4, 196, dtype=torch.bool, device=dev)
    ref = enc.vector(x)
    for k in (4, 8, 12):
        fi = FeatureInpainter(enc, k).to(dev)
        check(f"2 inpainter k={k}, nothing hidden", (fi(x, none) - ref).abs().max().item(), 1e-5)
    print("   predictor trainable params:", n_trainable(fi))
    # 4
    sys.path.insert(0, str(local_path("INPAINT_RETRIEVAL_DIR")))
    from ipr import encoders  # the baselines author's code, read-only

    de = encoders.DinoEmbedder(dim=512, pretrained=False).to(dev).eval()
    sd = torch.load(local_path("IPR_OUTPUTS_DIR") / "encoder_h50k" / "best.pt", map_location="cpu", weights_only=True)
    de.load_state_dict(sd["model"])
    check("4 Hotel.vector == encode_image", (F.normalize(de.encode_image(x), dim=-1) - ref).abs().max().item(), 1e-5)
    # 3 (last: it patches the encoder's blocks in place)
    mt = MaskTokenAdapter(enc).to(dev)
    check("3 mask-token adapter at init", (mt(x, none) - ref).abs().max().item(), 1e-5)
    print("   mask-token adapter trainable params:", n_trainable(mt))

sys.exit(0 if ok else 1)
