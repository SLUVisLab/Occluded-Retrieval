"""Can FLUX.1 Fill run on a 16 GB card with the dev settings, how fast, and are the fills the same?

A measurement on dev `high` queries (first ids in sorted order, seed 0). It calls stage 1's own
fill() and finalize(), so every setting is theirs; only where the weights sit changes:

  model       diffusers enable_model_cpu_offload (one whole component on the GPU at a time)
  group_leaf  diffusers enable_group_offload, leaf level, CUDA streams
  group_block the same with whole transformer blocks; prompt encoded once
  hybrid      every n-th transformer block (--every) stays in pinned CPU memory and is copied over
              ahead of its turn, the rest stays on the GPU; prompt encoded once
  split2      the transformer blocks are split over two GPUs and stay there, only activations move;
              VAE on the first; prompt encoded once. While one GPU works the other is idle, so a
              second pass runs two fills at a time (two threads, each with its own scheduler).

"Prompt encoded once": the prompt is the same for every fill, so its embeddings are computed on the
GPU by the pipeline's encode_prompt, then the text encoders are dropped.

  run --mode M   (split2 needs two visible GPUs and writes split2 and split2_w2)
                 -> <DATA_ROOT>/stage3/probes/flux_a4000_check/<mode>/{raw,queries,timing.json}
  compare        each mode against the dev fills made on an A100; writes compare.json
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1"))
import run_flux_fill as m

DEV = m.DATA_ROOT / "dev"
OUT = m.DATA_ROOT / "stage3" / "probes" / "flux_a4000_check"
MODES = ("model", "group_leaf", "group_block", "hybrid", "split2")


def stream_blocks(blocks, device="cuda") -> None:
    """Keep these blocks in pinned CPU memory; copy each to the GPU while earlier ones compute."""
    side = torch.cuda.Stream()
    cpu = []
    for b in blocks:
        for p in b.parameters():
            p.data = p.data.pin_memory()
        assert not list(b.buffers())
        cpu.append([(p, p.data) for p in b.parameters()])
    ready: dict[int, object] = {}
    done: list = []  # events: the GPU has finished an offloaded block

    def load(k):
        with torch.cuda.stream(side):
            for p, src in cpu[k]:
                p.data = src.to(device, non_blocking=True)
            ready[k] = side.record_event()

    def before(k):
        def hook(*_):
            if k not in ready:
                load(k)
            torch.cuda.current_stream().wait_event(ready.pop(k))
            for p, _src in cpu[k]:
                p.data.record_stream(torch.cuda.current_stream())

        return hook

    def after(k):
        def hook(*_):
            for p, src in cpu[k]:
                p.data = src
            done.append(torch.cuda.current_stream().record_event())
            if len(done) > 1:  # else Python runs ahead and queues more blocks than fit
                done.pop(0).synchronize()
            nxt = (k + 1) % len(blocks)
            if nxt not in ready:
                load(nxt)

        return hook

    for k, b in enumerate(blocks):
        b.register_forward_pre_hook(before(k))
        b.register_forward_hook(after(k))


def split_blocks(tr) -> None:
    """Half the double blocks and half the single blocks on each GPU, in four runs: 0, 1, 0, 1."""

    def on(x, dev):
        if torch.is_tensor(x):
            return x.to(dev)
        return type(x)(on(y, dev) for y in x) if isinstance(x, (tuple, list)) else x

    def fetch(
        dev,
    ):  # a block's inputs come to its GPU; no-op when they are there already
        def hook(_mod, args, kwargs):
            return on(args, dev), {k: on(v, dev) for k, v in kwargs.items()}

        return hook

    for blocks in (tr.transformer_blocks, tr.single_transformer_blocks):
        for i, b in enumerate(blocks):
            dev = f"cuda:{int(i >= (len(blocks) + 1) // 2)}"
            b.to(dev)
            b.register_forward_pre_hook(fetch(dev), with_kwargs=True)
    for name, mod in tr.named_children():
        if name not in ("transformer_blocks", "single_transformer_blocks"):
            mod.to("cuda:0")
    tr.norm_out.register_forward_pre_hook(fetch("cuda:0"), with_kwargs=True)
    assert {p.device.type for p in tr.parameters()} == {"cuda"}


def place(pipe, mode: str, every: int) -> dict:
    """Put the weights where `mode` wants them; returns prompt arguments that replace `prompt`."""
    if mode == "model":
        pipe.enable_model_cpu_offload()
        return {}
    group = {
        "onload_device": torch.device("cuda"),
        "offload_device": torch.device("cpu"),
        "use_stream": True,
        "record_stream": True,
    }
    if mode == "group_leaf":
        pipe.enable_group_offload(offload_type="leaf_level", **group)
        return {}
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    with torch.no_grad():
        emb, pooled, _ = pipe.encode_prompt(
            prompt=m.PROMPT, prompt_2=None, device="cuda", max_sequence_length=512
        )
    pipe.text_encoder = pipe.text_encoder_2 = None
    gc.collect()
    torch.cuda.empty_cache()
    pipe.vae.to("cuda")
    tr = pipe.transformer
    if mode == "split2":
        split_blocks(tr)
    elif mode == "group_block":
        tr.enable_group_offload(
            offload_type="block_level", num_blocks_per_group=1, **group
        )
    else:
        blocks = [*tr.transformer_blocks, *tr.single_transformer_blocks]
        away = blocks[every - 1 :: every]
        ids = {id(p) for b in away for p in b.parameters()}
        for t in [*tr.parameters(), *tr.buffers()]:
            if id(t) not in ids:
                t.data = t.data.to("cuda")
        stream_blocks(away)
    return {"prompt": None, "prompt_embeds": emb, "pooled_prompt_embeds": pooled}


class Timed:
    """Stands in for the pipeline inside stage 1's fill(): same call, timed."""

    def __init__(self, pipe, mode, every):
        self.pipe, self.sec = pipe, []
        self.swap = place(pipe, mode, every)
        torch.cuda.synchronize()

    def twin(self):
        """A second pipeline on the same weights, with its own scheduler, for another thread."""
        parts = dict(self.pipe.components)
        parts["scheduler"] = type(self.pipe.scheduler).from_config(
            self.pipe.scheduler.config
        )
        new = object.__new__(Timed)
        new.pipe, new.sec, new.swap = type(self.pipe)(**parts), [], self.swap
        return new

    def to(self, _device):
        return self

    def set_progress_bar_config(self, **kw):
        self.pipe.set_progress_bar_config(**kw)

    def __call__(self, **kw):
        assert kw["prompt"] == m.PROMPT and kw["max_sequence_length"] == 512
        t = time.time()
        res = self.pipe(**{**kw, **self.swap})
        torch.cuda.synchronize()
        self.sec.append(time.time() - t)
        print(f"  {self.sec[-1]:.1f} s", flush=True)
        return res


def in_threads(pipe: Timed, jobs) -> list[Timed]:
    """Run each job (a function that calls stage 1's fill) in a thread with its own pipeline."""
    from diffusers import FluxFillPipeline

    pipes = [pipe] + [pipe.twin() for _ in jobs[1:]]
    mine = threading.local()
    FluxFillPipeline.from_pretrained = lambda *_a, **_kw: mine.pipe
    # fill() puts the process id in its temporary file name: make that differ per thread
    m.os = SimpleNamespace(getpid=threading.get_ident)

    def work(k):
        mine.pipe = pipes[k]
        jobs[k]()

    with ThreadPoolExecutor(len(jobs)) as ex:
        for f in [ex.submit(work, k) for k in range(len(jobs))]:
            f.result()
    return pipes


def manifest(n: int) -> None:
    """The first n dev `high` ids, as the manifest that finalize() reads under m.DEV."""
    with open(DEV / "queries" / "black" / "high" / "manifest.csv") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["image_id"])[:n]
    black = m.DEV / "queries" / "black" / "high"
    black.mkdir(parents=True, exist_ok=True)
    with open(black / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_split(n: int) -> None:
    from diffusers import FluxFillPipeline

    t = time.time()
    pipe = FluxFillPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-Fill-dev", torch_dtype=torch.bfloat16
    )
    pipe = Timed(pipe, "split2", 0)
    load = time.time() - t
    # pass 2 makes twice as many fills, for a steadier rate
    for name, workers, num in (("split2", 1, n), ("split2_w2", 2, 2 * n)):
        m.DEV = OUT / name
        manifest(num)
        pipe.sec = []
        t = time.time()
        pipes = in_threads(
            pipe,
            [
                lambda rev=k == 1, num=num: m.fill(["high"], 28, 30.0, [0], num, rev)
                for k in range(workers)
            ],
        )
        wall = time.time() - t
        m.finalize(["high"], [0])
        res = {
            "mode": name,
            "gpu": [torch.cuda.get_device_name(d) for d in (0, 1)],
            "load_s": load,
            "sec": [p.sec for p in pipes],
            "wall_per_fill": wall / num,
            "peak_alloc_gib": [
                torch.cuda.max_memory_allocated(d) / 2**30 for d in (0, 1)
            ],
            "peak_reserved_gib": [
                torch.cuda.max_memory_reserved(d) / 2**30 for d in (0, 1)
            ],
        }
        (m.DEV / "timing.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), flush=True)


def run(mode: str, n: int, every: int) -> None:
    from diffusers import FluxFillPipeline

    name = f"{mode}{every}" if mode == "hybrid" else mode
    real, box = FluxFillPipeline.from_pretrained, {}

    def patched(*a, **kw):
        t = time.time()
        box["pipe"] = Timed(real(*a, **kw), mode, every)
        box["load"] = time.time() - t
        return box["pipe"]

    FluxFillPipeline.from_pretrained = patched
    m.DEV = OUT / name  # outputs; the inputs (m.INP) stay the dev inputs
    manifest(n)
    m.fill(["high"], 28, 30.0, [0], n)
    m.finalize(["high"], [0])
    sec = box["pipe"].sec
    res = {
        "mode": name,
        "gpu": torch.cuda.get_device_name(),
        "load_s": box["load"],
        "sec": sec,
        "mean_after_first": float(np.mean(sec[1:])),
        "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    (m.DEV / "timing.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def compare() -> None:
    from hotel_encoder_dev import Encoder, Photos

    def rgb(p):
        return np.asarray(Image.open(p).convert("RGB")).astype(float)

    enc = Encoder("dinov3_h50k", "cuda")

    def vec(p):
        x = Photos([p])[0][0][None]
        return enc.readout(enc.tokens(x)[:, enc.npt :].mean(1))[0]

    def pair(a, b, hole):
        d = (rgb(a) - rgb(b))[hole]
        mse = float((d**2).mean())
        return {
            "mad": float(np.abs(d).mean()),
            "psnr": 10 * np.log10(255**2 / mse) if mse else float("inf"),
            "cos": float(vec(a) @ vec(b)),
        }

    out = {}
    ref = DEV / "queries"
    for d in sorted(p.parent for p in OUT.glob("*/timing.json")):
        rows = []
        for p in sorted((d / "queries" / "flux_fill" / "high").glob("*.png")):
            hole = (
                np.asarray(Image.open(m.INP / "high" / "masks" / p.name).convert("L"))
                > 127
            )
            a100 = ref / "flux_fill" / "high" / p.name
            raws = [r / "raw/flux_fill/high" / p.name for r in (d, DEV)]
            row = {"id": p.stem, **pair(p, a100, hole)}
            row["raw_identical"] = bool(np.array_equal(rgb(raws[0]), rgb(raws[1])))
            # yardstick: two A100 fills of the same query with different seeds
            row["other_seed"] = pair(ref / "flux_fill_s1" / "high" / p.name, a100, hole)
            rows.append(row)
            o = row["other_seed"]
            print(
                f"{d.name} {p.stem}: mad {row['mad']:.2f} psnr {row['psnr']:.1f} "
                f"cos {row['cos']:.4f} identical {row['raw_identical']} | seed 1 vs 0 on "
                f"A100: mad {o['mad']:.2f} psnr {o['psnr']:.1f} cos {o['cos']:.4f}"
            )
        out[d.name] = rows
    (OUT / "compare.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("--mode", choices=MODES, default="hybrid")
    ap.add_argument(
        "--every", type=int, default=2, help="hybrid: offload 1 in n blocks"
    )
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "run" and a.mode == "split2":
        run_split(a.n)
    elif a.cmd == "run":
        run(a.mode, a.n, a.every)
    else:
        compare()
