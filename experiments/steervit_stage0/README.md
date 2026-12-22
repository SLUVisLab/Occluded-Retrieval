# Experiment 0: Recreating SteerViT on public data

_Called **stage 0** in the folder names, run ids and notes. Finished on December 18, 2026._

## Premise

Experiment 0 recreates the published results of SteerViT on the paper's own dataset, before touching any Hotels-50K photo.

[Experiment 1](../stage1/README.md) uses SteerViT to search with photos from Hotels-50K, a public dataset of hotel-room photos in which the task is to name the hotel, after a part of each photo has been hidden. If the tool were set up wrongly, that experiment would still produce numbers, and nothing would show that they were meaningless. Checking the tool first on public data, where the right answer is already published, means that a bug cannot be mistaken for a finding about hotels.

## What is SteerViT?

SteerViT ([Ruthardt et al., 2026](https://arxiv.org/abs/2604.02327)) aims to solve an issue that most Vision Transformers (ViTs) have. A ViT cuts a photo into small square patches and summarizes them in a single vector, the [CLS] embedding, which is what gets compared when searching. That embedding is dominated by the most prominent object in the image, even though the individual patches still describe the rest of the scene.

Vision-language models such as CLIP cannot fix this, because they encode the image and the text separately and only let them interact after the image embedding is finished. This is known as **late fusion**, and it means the text cannot change what the image embedding captured. The authors test this on CORE, a benchmark in which a small, non-prominent object (e.g., a fruit bowl in a kitchen) is painted into photos of the same kind of scene. Given one photo and the object's name, the model must retrieve another photo that contains the same object. One in five candidate photos does, so random chance is 20%. Adding CLIP's text embedding of the object's name to its image embedding improves accuracy by only 0.02 percentage points over the image embedding alone (44.2%): by the time the text arrives, the small object has already been drowned out.

SteerViT instead injects the text into the image encoder itself, which is known as **early fusion**. A frozen RoBERTa model encodes the prompt, and lightweight gated cross-attention layers are inserted between the blocks of a frozen ViT (in this case DINOv2 ViT-B/14). Each image patch can then read the words that are relevant to it, and the remaining frozen layers and the [CLS] token build the representation around the prompted object.

```mermaid
flowchart TD
    TXT["Text prompt<br/>'olive oil bottle'"] --> ROB["RoBERTa-Large<br/>text encoder"]
    ROB --> MLP["MLP adapter<br/>2 layers, 1024 to 768"]
    IMG["Image<br/>14 x 14 px patches"] --> EMB["Patch embedding<br/>patch tokens + CLS"]
    EMB --> B1
    MLP -->|"prompt words (K, V)"| CA

    subgraph UNIT["x 6"]
        B1["ViT block"] -->|"patches (Q)"| CA["Gated cross-attention"]
        CA -->|"times tanh(α)"| ADD(("+"))
        B1 -->|"patches pass through"| ADD
        ADD --> B2["ViT block"]
    end

    B2 --> CLS["CLS embedding<br/>used for search"]
    B2 --> HEAD["Linear head<br/>training loss only"]

    classDef frozen fill:#e8f0fb,stroke:#5b7db1,color:#1b2a41
    classDef trained fill:#fdebd8,stroke:#d08a3e,color:#4a2c0a
    classDef out fill:#e3f4e6,stroke:#4f9a5f,color:#17351d
    class ROB,EMB,B1,B2 frozen
    class MLP,CA,HEAD trained
    class CLS out
```

_Blue parts are frozen, orange parts are trained, and green is the output used for search. The shaded unit repeats six times, for 12 ViT blocks in total._

Only three parts are trained. The paper gives about 21M added parameters:

- **The MLP adapter** sits outside the ViT and runs once per prompt. It resizes RoBERTa's 1024-wide word vectors to the ViT's width (768), so that they can serve as keys and values.
- **Six gated cross-attention layers** sit inside the ViT, one in every other block. In each one the patches ask (Q) and the prompt's words are read (K, V). Each patch's read-out is multiplied by tanh(α) and added onto that patch, where α is a single learned number per layer. It starts at 0, so training starts from a working DINOv2.
- **The linear head** computes the training loss, which scores how well the patches that show the prompted object are found. It is used only during training and is not part of the retrieval pipeline.

This brings CORE accuracy up to 96.0%, compared with 43.7% for the plain DINOv2 it is built on. Most of that gain comes from training the text layers at all: when the authors apply them only after the last ViT layer, CORE still reaches 93.3%. Early fusion matters most for fine-grained identity, which the authors test on the Personal Object Discrimination Suite (PODS). There the target is one specific physical object, such as one particular white mug rather than mugs in general. When the prompt describes the object in detail, applying the same text conditioning only after the last ViT layer drops performance from 58.1 to 36.6 PR-AUC (area under the precision-recall curve; higher is better). With a coarse prompt such as "mug", the advantage disappears.

## Setup

Experiment 0 trains nothing. It runs three checks, two on the authors' released checkpoint and one on the plain DINOv2 it is built on. Each guards against a way the later experiments could go wrong without raising an error.

PASCAL VOC 2012, a public photo dataset with labeled objects, is used throughout. The paper's numbers were measured on it, so it is the only place where a mismatch with the paper can be detected.

### Check 1: does the checkpoint load completely?

A missing cross-attention weight would silently turn SteerViT back into plain DINOv2, so the first check compares every weight in the checkpoint with every weight the model expects. It also confirms that running in half precision (fp16) does not change the embeddings, and that encoding is fast enough. Experiment 1 compares each query with a **gallery** of 24,554 hotel photos, and the whole gallery has to be encoded again for every prompt. This check ran on an RTX 2080 Ti and was repeated on the A100 used in later experiments.

### Check 2: does our measurement of attention match the paper's?

The second check recreates the paper's Figure 6. Following the paper, photos are tiled four at a time into 363 mosaics in a 2 × 2 grid, so that several objects compete for attention in every image. We use the 1,449 images of VOC 2012's segmentation validation set. SteerViT is then prompted with the name of each object class in a mosaic, and the attention from the [CLS] token to each patch in the final block is scored against the patches that actually show that object, using PR-AUC. The paper reports 14.3 for plain DINOv2 and 50.2 for SteerViT.

![Attention of plain DINOv2 and SteerViT on a 2 x 2 mosaic of a dog, a cat, a bird and a train](../../docs/figures/stage0/fig6_example.png)

_Each column prompts one class, outlined in green. Plain DINOv2 (middle row) gives the same attention map whatever the class. SteerViT (bottom row) moves its attention clearly onto the dog and the train, but not onto the cat or the bird. This single mosaic of credited COCO photos only illustrates the method and is not one of the scored VOC mosaics ([credits](../../docs/figures/stage0/CREDITS.md))._

The paper leaves several details unstated. For three of them we report every combination, eight variants per model, rather than picking one:

- whether to remove **attention sinks**, a few background patches that absorb attention regardless of content;
- whether a patch counts as showing the object when half of it does ("half") or when any pixel does ("any");
- which of two standard formulas turns the curve into a single PR-AUC number (trapezoid or average precision).

Four others were fixed and not varied: the VOC split, padding each photo to a square with black bars, using the plain class name as the prompt, and averaging the attention heads.

### Check 3: does visible-token encoding work?

Visible-token encoding removes the patches of a hidden region before the encoder runs. Experiment 1 uses it to deal with occluded photos, so it is tested here first, on plain DINOv2 without prompts. One tile of each mosaic (25% of the picture) is hidden, either by filling it with black, white or the mean color, or by dropping its patches, and each version is compared with the clean mosaic.

![The same mosaic with the cat tile hidden four ways, with each version's cosine to the clean mosaic](../../docs/figures/stage0/hidden_tile_example.png)

_One tile hidden four ways. Each panel gives how close the resulting [CLS] vector stays to the clean mosaic's, where 1 means identical. Same credited photos as above._

Three things are measured:

- how close the [CLS] vector stays to the clean mosaic's (cosine similarity);
- how close the vectors of the visible patches stay to theirs;
- a small retrieval test, in which each mosaic with a hidden tile must find its own clean mosaic among all 363. The gallery mosaics have their four photos moved to new positions, so a match needs the content rather than identical pixels. The score is recall at 1 (R@1), the share of queries whose first result is right.

## Results

### The checkpoint is complete, and speed is not a concern

All 42 of the checkpoint's cross-attention and adapter weights load, and the six gated layers sit in every other block, as described in the paper. The only leftover weight (`textPE.weight`) is never used by the authors' code. Running in fp16 leaves the embeddings practically unchanged, matching full precision to a cosine similarity of 0.99999.

On the A100, SteerViT encodes 656 prompted images per second, so re-encoding the hotel gallery takes about 0.6 minutes per prompt, or about 11 minutes for the 18 object types the lab considered as prompts. The 2080 Ti manages 235 images per second, or 1.7 minutes per prompt. These are encoder speeds only, and loading the photos adds to them. The prompt clearly changes the embedding: the prompted and unprompted vectors of the same image have a mean cosine similarity of only 0.32. Both similarities were measured on 16 images of random noise, not on photos.

### Our attention measurement reproduces the paper

In the variant whose scores land closest to the paper's, plain DINOv2 scores 15.6 and SteerViT scores 49.0, within 1.3 points of the published 14.3 and 50.2.

| Sinks removed | Patch rule | PR-AUC formula | DINOv2 | SteerViT | SteerViT's lead |
| --- | --- | --- | --- | --- | --- |
| no | half | trapezoid | **15.6** | **49.0** | 33.4 |
| no | half | average precision | 17.2 | 51.8 | 34.6 |
| no | any | trapezoid | 17.7 | 53.3 | 35.6 |
| no | any | average precision | 18.7 | 54.8 | 36.1 |
| yes | half | trapezoid | 18.3 | 53.9 | 35.6 |
| yes | half | average precision | 19.6 | 55.8 | 36.2 |
| yes | any | trapezoid | 19.6 | 56.7 | 37.1 |
| yes | any | average precision | 20.4 | 57.5 | 37.1 |
| _paper_ | | | _14.3_ | _50.2_ | _35.9_ |

The absolute numbers move with the scoring choices, but SteerViT's lead over DINOv2 stays between 33 and 37 points, against 35.9 in the paper. The size of the effect does not depend on the three choices we varied. All 16 numbers came out identical on the second machine. For scale, random attention would score 4.0 under the "half" rule and 6.5 under the "any" rule, and the per-mosaic 95% intervals are about ±0.7 for DINOv2 and ±1.3 for SteerViT.

### Visible-token encoding works, but has no advantage here

Dropping no patches reproduces the normal output exactly (maximum difference 0.0), so the method is implemented correctly. It does not do better than simply filling the tile:

| Measure | Black | White | Mean color | Patches dropped |
| --- | --- | --- | --- | --- |
| [CLS] similarity to the clean mosaic | 0.832 | 0.838 | 0.838 | 0.835 |
| Visible patches' similarity to the clean mosaic's | 0.960 | 0.961 | 0.959 | 0.956 |
| Retrieval R@1, using [CLS] | 94.8 | 95.6 | 95.6 | 94.8 |
| Retrieval R@1, averaging the visible patches | 100 | 100 | 100 | 100 |

On plain DINOv2, a hidden tile barely disturbs the visible patches, whatever it is filled with.

### Two lessons for the later experiments

1. **Report attention with and without sink removal.** SteerViT removes attention sinks by default, and in our table that alone raises every score, by 1.7 to 4.9 points.
2. **Do not use the authors' preprocessing with occlusion masks.** It crops the center of each photo, which would shift pixels away from their occlusion masks. The SteerViT runs of Experiment 1 resize the whole photo instead.

## What the results do not show

- **Nothing about hotels or occlusion.** Check 2 measures where attention goes on mosaics, not whether retrieval improves. Experiment 1 tests prompts on occluded hotel photos.
- **The reproduction is approximate.** The paper does not publish its exact protocol, so "reproduced" means the same size of effect under reasonable choices, not identical numbers.
- **Check 3 is a weak stand-in for the real problem.** A square tile of an unrelated photo is not a person-shaped occlusion mask in a room, and DINOv2 is not one of the CLIP-style encoders that a black region hurts most. Its retrieval test is also too easy: averaging the visible patches scores 100 for every fill, so it cannot tell the fills apart.
- **One planned check was not run.** An occluded-room test on public data (ADE20K rooms with COCO silhouettes) would have shown whether a black region holds attention. In the example mosaics, plain DINOv2 puts very little attention on the black bars around the photos, but that is an observation, not a result.

## Reproducing the experiment

### Run index

`s0` means stage 0. Each run took under 0.1 GPU-hours. The full log is in [`RUNS.md`](../../runs/steerable-vit/RUNS.md), and a longer write-up is in [`notes/results/steervit-stage0.md`](../../notes/results/steervit-stage0.md).

| Run | Check | Script | Machine |
| --- | --- | --- | --- |
| s0-01, s0-03 | 1: checkpoint, precision, speed | `smoke_test.py` | RTX 2080 Ti, then A100 80GB |
| s0-02, s0-04 | 2: Figure 6 | `mosaic_fig6.py` | RTX 2080 Ti, then A100 80GB |
| s0-05 | 3: visible-token encoding | `visible_tokens.py` | RTX A4000 |

### Environment

The later experiments reuse this environment. Run from the repo root:

```bash
git clone https://github.com/manugaurdl/SteerViT.git data/third_party/SteerViT
git -C data/third_party/SteerViT checkout d385b7c
export UV_CACHE_DIR=$PWD/data/uv-cache      # the home folder is too slow for unpacking torch
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -e data/third_party/SteerViT
uv pip install scikit-learn matplotlib opencv-python-headless pillow numpy
```

Versions used: torch 2.14.1+cu126, timm 1.0.32, transformers 4.57.6, scikit-learn 1.7.2.

### Data and weights

Everything that is not code goes under `data/` at the repo root, which is gitignored, or wherever `OCCLUDED_RETRIEVAL_DATA` points:

```text
data/
├── models/          # HF cache (HF_HUB_CACHE): SteerViT checkpoint, RoBERTa-Large, DINOv2
├── datasets/        # pascal_voc/VOCdevkit/VOC2012 (public PASCAL VOC 2012 trainval)
├── third_party/     # SteerViT source, pinned
├── uv-cache/        # UV_CACHE_DIR
└── stage0/          # outputs: smoke_test.json, fig6/, visible_tokens/
```

The three models are the SteerViT checkpoint (`JonaRuthardt/SteerViT` on Hugging Face, research-only license), `roberta-large` and DINOv2 ViT-B/14. Check the shared lab model folders for copies before downloading. If Hugging Face returns a 401 for a public model, renew or clear an expired token.

### Commands

Each script picks an idle GPU, and refuses to start if that would leave fewer than `GPUS_KEPT_FREE` (default 2) idle. Set `CUDA_VISIBLE_DEVICES` to choose one yourself.

```bash
cd experiments/steervit_stage0
python smoke_test.py       # expect: 0 missing adapter keys, fp16 cosine 0.99999, ~656 img/s prompted on an A100; < 0.1 h
python mosaic_fig6.py      # expect: closest variant DINOv2 15.6, SteerViT 49.0 (16 numbers, identical across machines); < 0.1 h
python visible_tokens.py   # expect: max difference 0.0; [CLS] cosine to clean 0.832 / 0.838 / 0.838 / 0.835 (black / white / mean / dropped); a few minutes on one RTX A4000 (< 0.1 h)
```

Outputs go to `data/stage0/`. Images stay out of git, including the ones made from public VOC photos, because VOC records no photographer or license to credit.

## Files

| Script | What it does |
| --- | --- |
| `smoke_test.py` | Check 1: loads the released checkpoint, verifies its keys, and measures fp16 agreement, speed and memory. |
| `mosaic_fig6.py` | Check 2: recreates Figure 6 on VOC mosaics, with eight scoring variants per model. |
| `visible_tokens.py` | Check 3: visible-token encoding on VOC mosaics, compared with three fills. |
| `readme_figures.py` | Makes the two example figures above from four credited COCO photos (needs `COCO_DIR`). |
| `common.py` | Shared pieces: data paths, idle-GPU selection, checkpoint loading with a key check, and preprocessing that keeps photos aligned with their occlusion masks (`normalize_only`). |
