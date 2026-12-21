# Stage 3: unseen occlusion shapes, then a confidence-weighted feature fill

Stage 2's best query encoder (`occl`, the whole hotel encoder fine-tuned on photos with person silhouettes pasted on) lost about half its gain on person outlines it had never seen. Stage 3 first asks whether training on more varied shapes fixes that (phase 1), then builds a feature fill with **fill confidence** on top of the best encoder (phase 2). **Status: phase 1 is done and scored on held-out hotels and dev (check-in C, 2026-12-21; section 6). Four training-free probes and one control reported on 2026-12-21 (section 6). After them the trained phase-2 runs were parked (Q41), and the one positive result got three follow-up checks (Q42): all three are in (section 6 and the literature note). The test set and dev-2 are untouched.** Spec and every decision: [`notes/specs/stage3.md`](../../notes/specs/stage3.md). Design record: [ADR 0004](../../docs/adr/0004-stage-3-shape-robustness-and-retrieval-augmented-fill.md). Run records are in the gitignored `data/stage3/STATUS.md` and `data/stage3/logs/`.

## Run names at a glance

Phase-1 runs are named `occl-<mix>-s<seed>`. `occl` means occlusion-trained, as in stage 2. Occlusion training is the recipe of the Hotels-50K paper (AAAI 2019, arXiv 1901.11397), which trained its network on photos with person-silhouette occlusions and released the training silhouettes we use. We re-test that 2019 recipe on a 2025 encoder (the hotel-trained DINOv3; DINOv3 was released in August 2025), on the query side only, and against 2024 diffusion inpainting (FLUX.1 Fill), none of which existed in 2019. The mix is where the training holes come from; the seed (0, 1, 2) fixes every random choice, so each mix is trained three times.

| Name | Training holes, in plain words | Knows where the hole is? |
| --- | --- | --- |
| `occl-mixed-s0..2` | 40% person silhouettes, 30% COCO object outlines blurred into blobs, 30% thick brush strokes | No |
| `occl-people-s0..2` | Person silhouettes only, as in stage 2 | No |
| `occl-rect-s0..2` (weak baseline) | Rectangles only (random erasing) | No |
| `smoke-mixed`, `smoke-rect` | 100- and 30-step smoke tests of the trainer, not results | No |

Phase 2 (parked, Q41) was to train `fill`, `fill-conf`, `fill-conf-ret` and `dfpc-layer` on a frozen `occl-mixed`.

## 1. Question

Real investigators hide whatever is in the photo, with the app's Select tool (click an object) or Brush tool (paint over it), and no two holes are the same. An encoder that only learned the 6,485 training silhouettes' shapes would look good on held-out photos with those shapes and fail on real ones. Stage 2's unseen-shape test showed exactly that pattern: every trained method's gain roughly halved on PASCAL VOC person outlines.

Phase 1 asks: **does training on varied shapes (silhouettes + objects + brush) keep the gain on shapes no model has seen, compared with silhouettes only and with rectangles?** Phase 2 asks whether a clean-photo-supervised feature fill, weighted by how confident it is, adds to the best phase-1 encoder.

## 2. How the code works

In plain words: there are two copies of the baselines author's hotel-trained DINOv3. The **teacher** is frozen and only ever sees clean photos; its vectors are also the gallery's vectors. The **student** is trained: it sees the same photo with a hole painted on, is never told where the hole is, and learns to produce the vector the teacher gives the clean photo, while still telling hotels apart.

### The whole experiment

```mermaid
flowchart TD
    subgraph P1["Phase 1: train.py, 9 runs = 3 mixes x 3 seeds"]
        MIX["--mix: mixed / people / rect"] --> TR["train.py main<br/>40,000 steps"]
        SEED["--seed 0, 1, 2"] --> TR
        TR -->|"every 1,000 steps"| VAL["validate<br/>500 held-out photos<br/>fixed VOC-A hole, mean fill"]
        VAL -->|"best R@1 + R@10 so far?"| BEST["best.pt"]
        VAL --> LAST["last.pt + log.jsonl"]
    end

    BEST --> GATE
    subgraph CC["Check-in C: eval_phase1.py, reports only, tunes nothing"]
        GATE{"Gate: frozen + white,<br/>dev high R@10 = 34.0?"} -->|no| STOP["stop"]
        GATE -->|yes| EV["score each best.pt"]
        EV --> HO["(a) held-out 500<br/>VOC-B holes, never selected on<br/>fills: mean / white / black / clean"]
        EV --> DEV["(b) dev 1,000<br/>official holes, low / medium / high<br/>same fills + FLUX row"]
        HO --> REP["vs frozen, vs FLUX, fill harm/help,<br/>mean and spread over seeds, timing"]
        DEV --> REP
    end

    REP --> NEXT["Phase 2 after jmacd867's go-ahead:<br/>fill / fill-conf / fill-conf-ret / dfpc-layer<br/>on frozen occl-mixed"]
```

### How one training example is made

`ShapePairs.__getitem__` in [`train.py`](train.py), with `ShapeSampler` and `fill` in [`shapes.py`](shapes.py).

```mermaid
flowchart TD
    H["Hotel i"] --> RNG["Random generator seeded by<br/>(seed, epoch, i)<br/>same draws whatever the worker count"]
    RNG --> PICK["Pick 2 photos of hotel i,<br/>from different visits if possible"]
    PICK --> AUG["load + augment<br/>stage 2's crop / flip / colour, 224 px"]
    AUG --> CLEAN["clean photo"]
    AUG --> SS["ShapeSampler<br/>how many holes?"]
    SS -->|"10%"| N0["no hole"]
    SS -->|"80%"| N1["one hole"]
    SS -->|"10%"| N2["two holes, merged"]
    N1 --> SRC
    N2 --> SRC
    SRC{"source by --mix<br/>mixed = 40 / 30 / 30"} -->|"people"| PPL["Hotels-50K training silhouette"]
    SRC -->|"coco"| COCO["COCO object outline,<br/>blurred into a blob"]
    SRC -->|"brush"| BR["thick overlapping<br/>brush strokes"]
    SRC -->|"rect (occl-rect only)"| RC["rectangle"]
    PPL --> AREA["size: area 0.5% to 50%<br/>log-uniform"]
    COCO --> AREA
    BR --> AREA
    RC --> AREA
    AREA --> HOLE["hole mask, 224 x 224 true/false"]
    N0 --> HOLE
    HOLE --> FILL{"fill: 1/5 each"}
    CLEAN --> FILL
    FILL --> F1["mean colour of visible pixels"]
    FILL --> F2["white"]
    FILL --> F3["black"]
    FILL --> F4["one random colour"]
    FILL --> F5["random noise pixels"]
    F1 --> OCC["occluded photo<br/>painted in memory, no JPEG"]
    F2 --> OCC
    F3 --> OCC
    F4 --> OCC
    F5 --> OCC
```

The two photos of one hotel matter for the retrieval loss: each is the other's right answer.

### One training step

The inner loop of `main` in [`train.py`](train.py). The loss `sct_asym` and the model wrapper `OcclusionTrained` are stage 2's, imported unchanged.

```mermaid
flowchart TD
    B["Batch: 64 hotels x 2 photos<br/>= 128 clean + 128 occluded"] --> T
    B --> S
    T["Teacher: frozen hotel DINOv3<br/>sees CLEAN photos"] --> G["g: 128 target vectors<br/>no gradient"]
    S["Student: OcclusionTrained<br/>whole encoder trainable<br/>sees OCCLUDED photos, never the mask"] --> Q["q: 128 query vectors"]
    Q --> D["Distillation: dist = 1 - cos(q_A, g_A)<br/>same photo: be the clean vector"]
    G --> D
    Q --> R["Retrieval: sct_asym<br/>q_A vs g of the OTHER photo of A's hotel = sp<br/>q_A vs closest wrong-hotel g = sn"]
    G --> R
    R --> HARD{"sn >= sp?<br/>an impostor is as close<br/>as the real hotel"}
    HARD -->|"yes"| L1["loss = sn<br/>push the impostor away"]
    HARD -->|"no"| L2["loss = softplus((sn - sp) / 0.1)<br/>widen the margin a bit more"]
    D --> SUM["loss = dist + ret"]
    L1 --> SUM
    L2 --> SUM
    SUM --> OPT["backward, clip grads at 1.0<br/>AdamW: backbone lr 1e-5, head lr 1e-4<br/>warm-up 500 steps, then cosine to 0"]
    OPT --> S
```

**A worked example.** Photo A and photo B are two visits to hotel 7.
- Distillation: if the student's vector for occluded A and the teacher's vector for clean A have cosine 0.93, `dist = 0.07`.
- Retrieval, easy case: q_A against g_B gives sp = 0.62; the closest photo of any other hotel gives sn = 0.55. The real hotel wins, and the loss is `softplus((0.55 − 0.62)/0.1) = softplus(−0.7) ≈ 0.40`, a small push to widen the gap.
- Retrieval, hard case: if the impostor scored sn = 0.66, it beats the real hotel; the loss is then 0.66, all aimed at pushing it down. The logged `hard` is the share of photos in this case (about 0.65 during phase 1, normal for this loss, since the batch always holds the closest impostor).

**Reading notes.**
- `hidden_patches(hole)` is computed but unused in phase 1, since the student never gets the mask; phase 2's feature fill uses it.
- Selection uses VOC-A holes with mean fill. `val_sil` (training silhouettes) is only logged, never used to pick a checkpoint.
- The gallery is never re-encoded: the teacher's clean vectors are both the training target and the gallery index.

## 3. Setup

- **Encoder and gallery:** the baselines author's hotel-trained DINOv3 ViT-B/16, as in stage 2. Query side only; the gallery keeps the frozen vectors.
- **Training data:** stage 2's split, 195,140 Hotels-50K training photos of 23,076 non-test hotels (3,000 hotels held out). 40,000 steps × 128 photos = 5.1 M photo draws, about 26 passes over the photos; every draw gets a fresh augmentation, hole and fill, so no input repeats exactly.
- **Training holes (`shapes.py`):** per photo 10% none, 80% one, 10% two; area log-uniform 0.5% to 50% of the frame. Sources: the 6,485 Hotels-50K training silhouettes; 29,924 COCO object masks of 79 classes (no people; each class at most 10% of the bank), Gaussian-blurred and thresholded into blobs; synthetic brush strokes at least 3% of the image side wide (median 21 px at 224 px), mostly overlapping strokes that cover a region. Check-in A stats over 10,000 draws: sources 40 / 29 / 30%, hidden area p10 / median / p90 0.8 / 4.6 / 25%.
- **Fills:** 1/5 each mean colour, white, black, one random colour, random pixels, painted in memory. The official JPEG black and white dev images are never used: their compression alone moved R@10 by about 1 point.
- **Training:** stage 2's `occl` recipe (above), fixed 40,000 steps with 500-step warm-up and cosine, bf16, 3 seeds per mix. Equal steps for every run, not equal time.
- **Selection:** every 1,000 steps, 500 held-out TraffickCam queries (one per held-out hotel; gallery 21,331 held-out photos), each with one fixed hole from **VOC-A** (590 PASCAL VOC person outlines), 15% to 45% of the frame, mean fill. `best.pt` = best R@1 + R@10.
- **Results (check-in C, `eval_phase1.py`):** (a) the same 500 held-out photos with **VOC-B** holes (600 other VOC outlines, never selected on), fills mean / white / black, plus clean; (b) the 1,000 dev queries, official holes at `low` / `medium` / `high`, the same fills, plus FLUX + frozen encoder. Paired bootstrap over queries (10,000 resamples, seed 0) against the frozen encoder and against FLUX; fill harm and fill help; mean and spread over seeds; encoder timing.

## 4. How it was isolated, and the overfitting risks

- **Only the holes change between mixes.** Same photos, steps, seeds, losses, fills and selection for all 9 runs; the three mixes differ in `--mix` alone.
- **Three seeds per mix** show how much a run moves by chance alone. A difference between mixes smaller than the spread between seeds of one mix is not a difference.
- **Overfitting to training photos.** Watched on the held-out curve: training loss keeps falling (distillation 0.088 at 5k steps → 0.069 at 40k), while the held-out score rises fast and then stays flat (VOC-A R@10 about 53 from 5k steps on, 54.2 at 40k for seed 0). Flat, not falling, means the student is not getting worse on unseen hotels, but the later steps buy little.
- **Overfitting to the selection set.** `best.pt` is the best of 40 checks on the same 500 queries, so its VOC-A score is optimistic (picking the luckiest of many noisy scores). With 500 queries one query is 0.2 points and an R@10 interval is about ±2 points. That is why VOC-A numbers are never reported as results.
- **What is independent of selection.** VOC-B uses different shapes but the **same 500 photos and gallery** as VOC-A, so it removes shape bias but not photo bias. **Dev** (1,000 queries, other hotels, official holes) is fully independent. **Dev-2** (838 queries) is scored once for the final stage-3 table, and **test** (2,000 queries) at most 3 times at the very end.
- **Unseen shapes kept apart.** No model trains on VOC; VOC-A only selects, VOC-B only reports, split by VOC 2012's own segmentation train (VOC-A) and val (VOC-B) image lists, which share no image (`shapes.py voc_split`).
- **Fill fairness.** The fill reaches only encoders that see hole pixels, and every table shows mean, white and black, so no method wins on fill choice.

## 5. Pre-checks (training-free, dev)

- **Fill colour (Q14, Q29; `precheck_colour.py`).** Frozen encoder at `high`, R@10 against white: the photo's mean colour +2.1 [+0.7, +3.6], the rarest hotel colour (RGB 159, 0, 255) −0.7, black −0.8. Stage 2's `occl` stays within ±0.6 of white for every fill. Mean colour is the headline fill.
- **Portable objects (Q19, Q30, Q31; `precheck_portable.py`).** Two runs with Grounding DINO + SAM. v1 found portables in only 27 of 1,000 photos, with visible misses; v2 flagged 96.5% of photos, mostly fixtures, and hiding them cost 3.4 to 7.9 R@10. Neither measures portables, so the clutter arm is parked.

## 6. Results

### Phase 1 (check-in C, 2026-12-21; `eval_phase1.py`)

All 9 runs finished (exit 0). The gate passed (frozen + white at dev `high`, R@10 34.0, identical ranks to the colour pre-check), and every `best.pt` reproduced its logged selection score. Source: `data/stage3/logs/checkin_c_eval.log`.

R@10, hole filled with the photo's mean colour; trained rows are the mean over 3 seeds ± the spread over seeds:

| Model | Held-out, VOC-B person holes (500) | Dev `low` | Dev `medium` | Dev `high` |
| --- | --- | --- | --- | --- |
| frozen | 49.0 | 43.6 | 41.3 | 36.1 |
| frozen + FLUX | — | 44.1 | 42.4 | 40.8 |
| `occl-mixed` | 54.3 ± 0.6 | 46.0 ± 0.2 | 44.1 ± 0.3 | 42.2 ± 0.4 |
| `occl-people` | 54.3 ± 0.3 | 46.2 ± 0.1 | 44.3 ± 0.1 | 42.0 ± 0.1 |
| `occl-rect` | 54.3 ± 0.3 | 46.0 ± 0.2 | 43.7 ± 0.3 | 41.4 ± 0.2 |
| clean photo, frozen | 54.4 | 44.3 | 43.9 | 44.5 |
| clean photo, `occl-mixed` | 56.1 ± 0.6 | 46.3 ± 0.4 | 45.7 ± 0.4 | 46.2 ± 0.7 |

- **Every run beats the frozen encoder on every set and fill** (each run's 95% paired-bootstrap interval excludes zero): +4.6 to +5.6 on held-out and +5.2 to +6.5 at dev `high` with mean fill, +7.3 to +8.6 at dev `high` with black fill.
- **Against FLUX + the frozen encoder** (mean fill, per run): +1.8 to +2.2 at `low` (9 of 9 intervals exclude zero), +1.0 to +2.1 at `medium` (6 of 9), +0.5 to +1.8 at `high` (1 of 9).
- **`mixed` ties `people`.** Both lead `rect` by 0.6 to 0.8 at dev `high` (the seed ranges do not overlap; 1.0 with white fill). At `medium` the gap is smaller and the seeds overlap.
- **Timing** (A100, fp16): the encoder takes 12.9 ms per query at batch 1 and 0.5 ms at batch 100, against 6.5 to 6.8 s per query for FLUX.

### Unseen holes that are not person-shaped (Q34, 2026-12-21; `eval_shapes.py`)

Every hole above is a person outline. Two more banks, on the same 500 held-out photos, never trained or selected on: 1,857 outlines of VOC's 19 non-person classes (from VOC val images), and free-form strokes from DeepFill v2's published generator (arXiv 1806.03589, Algorithm 1; area 15% to 45%). The gate reproduced `eval_phase1.py` exactly. Source: `data/stage3/logs/eval_shapes.log`.

R@10, mean fill, mean over 3 seeds ± spread:

| Holes | frozen | `occl-mixed` | `occl-people` | `occl-rect` |
| --- | --- | --- | --- | --- |
| VOC objects | 50.4 | 53.3 ± 0.1 | 53.6 ± 0.4 | 53.1 ± 0.3 |
| Free-form strokes | 48.0 | 53.1 ± 0.3 | 52.9 ± 0.6 | 52.1 ± 0.4 |

- Every run beats the frozen encoder on both banks with every fill (all intervals exclude zero).
- `mixed` ties `people` here too: of 18 paired comparisons (3 seeds × 3 fills × 2 banks), 1 interval excludes zero, and not consistently across seeds.
- `rect` is lowest, most clearly on free-form strokes (3 of 9 paired comparisons against `mixed` exclude zero).
- Object holes are clipped smaller (median 18% of the frame) than free-form ones (26%), so compare within a row.

### What the evidence shows, and what it doesn't

- **Occlusion training transfers across hole shapes.** An encoder trained with person silhouettes copes with object-shaped and scribbled holes as well as one that trained on them. Varied training shapes buy nothing measurable; rectangles cost a little. Black et al. (IJCV 2021) reported the same on Hotels-50K with a ResNet-18: "the specific strategies used for augmentation were less relevant than including some robustness to occlusions at all for this domain". Ours is a re-test on a 2025 encoder with held-out shape banks.
- **This is the Hotels-50K recipe, not a new method** (see "Run names at a glance"). What is measured here is that it holds on a 2025 encoder, query side only, and matches a 2024 diffusion inpainter at a fraction of the cost.
- **The comparison with inpainting is not new either.** Black et al. (IJCV 2021) compared inpainting with occlusion-augmented training on Hotels-50K, the 2019 silhouette recipe included, and found inpainting ahead at both levels (top-10 at `high`: best inpainter .033, silhouette training .025, best augmentation .028, masked .015, clean .072). They conclude that "image inpainting should be the preferred approach". Here the two are about level. Their setting differs in the encoder (ResNet-18), the inpainters (2019-era), the gallery (re-encoded by each trained model, about a million images) and the test set, so we cannot say which difference changes the order. They never score a filled query on an occlusion-trained encoder and never combine the two, which is what the probes below do.
- **Part of the gain is general.** The trained encoders also score higher on clean photos (dev `high`: 44.5 → 46.2), so the comparison that isolates occlusion is stage 2's `occl` against `occl-clean` (+5.2 at dev `high`).
- **Not shown:** anything on the test set or dev-2; holes drawn with the real app; whether the brush and free-form generators resemble what investigators draw.

### Headroom, read from the saved ranks (dev `high`, R@10; analysis, not a result)

- A perfect fill can add at most +4.0 on `occl-mixed` (hole 42.2, the same encoder on the clean photo 46.2).
- On stage 2's `occl`, a FLUX-filled query scores 42.7 against 42.4 for the hole query: FLUX helps 42 queries and harms 39. A per-query oracle would reach 46.6; the same oracle over two trivial fills reaches about 43.5.
- The right hotel is in the top 100 for 57.9% of queries, against 42.2% in the top 10.

So phase 2 went on hold for four training-free probes (spec Q40); their results follow.

### Training-free probes (Q40, 2026-12-21; `probe_*.py`)

Four probes and one control on the phase-1 checkpoints: no training, dev and held-out only, every row fixed before it ran. Each script stops unless it reproduces check-in C's saved ranks for 100% of queries. The table is dev `high`, R@10, `occl-mixed` (mean of 3 seeds). The last column counts the seeds whose 95% paired interval against the hole query excludes zero.

| Probe | Query | R@10 | vs hole query | Seeds |
| --- | --- | --- | --- | --- |
| | Hole query, mean fill | 42.2 | | |
| | Clean query, same encoder | 46.2 | +4.0 | 3 of 3 |
| 1. Oracle fill | The true clean-photo tokens put into the hidden positions after block 4 / 8 / 12 | 46.3 / 46.2 / 46.3 | +4.0 / +4.0 / +4.0 | 3 of 3 each |
| | The same, with the hidden patches blocked from attention up to the insert | 46.0 / 45.1 / 45.6 | +3.8 / +2.9 / +3.3 | 3 of 3 each |
| 2. Ignore the hole | Hidden patches left out of the final average | 41.8 | −0.5 | 0 of 3 |
| | Hidden patches blocked from attention: visible-only average / normal average | 38.2 / 37.6 | −4.0 / −4.7 | 3 of 3 each |
| 3. When does a fill help? | One FLUX fill | 42.8 | +0.6 | 0 of 3 |
| | Mean of five FLUX fills' vectors | 44.0 | +1.7 | 2 of 3 |
| | Hole vector + one FLUX fill's vector | 44.0 | +1.7 | 3 of 3 |
| | Hole vector + mean of five FLUX fills | 44.6 | +2.4 | 3 of 3 |
| | Best of five pre-set rules that pick or weight per query | 43.5 | +1.2 | 3 of 3 |
| Control | Hole vector + cheap fills (black, white, random colour, noise) or a mirrored copy; five rows | 42.0 to 42.3 | −0.3 to +0.1 | 0 of 3 each |
| 4. Re-ranking | Top 100 re-ranked on patch features, gallery patches from the frozen encoder (best of 12 rows, read off dev) | 43.9 | +1.6 | 2 of 3 |
| | The same with the gallery re-encoded by the trained encoder, so no longer query-side (best of 12 rows) | 44.7 | +2.5 | 3 of 3 |
| | Query expansion with the top 1, 3, 5 or 10 neighbours | 36.7 to 39.5 | −5.6 to −2.8 | 3 of 3 each |

In probes 1 and 2 a patch counts as hidden if any of its pixels differs between the hole query and the clean photo (the hole plus the resize bleed: 106.6 of 196 patches on average at `high`). "Hole vector + fill vector" is the normalised sum of the two query vectors, one search.

- **The room is small, and where the fill enters does not matter at `high`.** A perfect fill is worth +4.0 at dev `high`, +1.6 at `medium` and +1.8 on held-out VOC-B. At `high` it is the same after block 4, 8 or 12 (Q35); on held-out it is +1.9 / +1.0 / +0.7 (500 queries, seed spread about 0.6). Blocking the hidden patches before the insert, as stage 2's feature inpainter does, loses up to about a point.
- **The trained encoder already uses the hole positions.** Leaving them out of the average changes nothing measurable, and blocking them costs 4 to 5 points. On the frozen encoder leaving them out gains +3.1 [+1.5, +4.8]. So a fill-confidence weight can only protect against a bad guess here; any gain has to come from a guess that beats what the encoder already writes there.
- **Nothing tested predicts when a fill helps.** Eight label-free signals of six kinds (agreement between fills, similarity of the hole and fill vectors, hole area, top-1 score and margin for each vector, top-10 overlap) score AUROC 0.47 to 0.52 for "the fill ranks the right hotel higher" (0.5 is chance). The score-based signals do predict whether a query succeeds at all (0.76 to 0.80), with or without the fill. Every picking rule ends below the plain sum.
- **A FLUX fill adds something the encoder lacks, on top of the hole vector.** One fill alone is level with the hole query. Summed with the hole vector it gains +1.7 (the other four fills, one at a time: +1.4 to +2.0), and five fills gain +2.4, which is 2.4 of the 4.0 points available. Cheap fills summed the same way gain nothing, so this is not an averaging effect. Cost: 6.5 to 6.8 s per fill on an A100.
- **Patch re-ranking is not an occlusion fix.** With frozen gallery patches its best row gains +1.8 on clean queries against +1.6 on hole queries, and visible-only and all-patch matching swap places between `high` and `medium`. It needs gallery patch features (about 7.4 GB for this gallery at 16-bit).
- **Query expansion hurts.** The right hotel is at rank 1 for 28% of queries, so averaging in the top neighbours mostly pulls the query toward a wrong hotel.
- **Not shown:** dev-2 or the test set; the five-fill rows at `low` and `medium` (five fills exist only for `high`); the app's own inpainter in place of FLUX. Rows marked "best of" are read off dev, so they are optimistic.

### Follow-up checks on the hole + fill sum (Q42, 2026-12-21; `probe_levels.py`, `probe_stack.py`)

Two more training-free checks with the same gates. "Sum" is the normalised sum of the hole vector and one FLUX fill's vector. `occl-mixed`, mean of 3 seeds; "seeds" counts the seeds whose 95% paired interval excludes zero. **The prior-work search (Q42) is in: [`notes/literature/stage3-fill-fusion-prior-work.md`](../../notes/literature/stage3-fill-fusion-prior-work.md). It lists close precedents for adding the fill vector, for several fills and for combining them with patch re-ranking (MoDE, arXiv 2505.04306, for occluded faces; DAR, arXiv 2501.15379, for text queries), so these rows are re-tests in a new setting, not new.**

Does the sum hold at smaller holes? (Only one FLUX fill exists at `low` and `medium`.)

| Level | Hole query R@10 | One FLUX fill | Sum | Clean | Sum − hole, R@10 | Seeds | Sum − hole, R@1 | Seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `low` | 46.0 | 45.8 | 45.9 | 46.3 | −0.1 | 0 of 3 | −0.1 | 0 of 3 |
| `medium` | 44.1 | 43.9 | 44.7 | 45.7 | +0.6 | 1 of 3 | +1.6 | 3 of 3 |
| `high` | 42.2 | 42.8 | 44.0 | 46.2 | +1.7 | 3 of 3 | +1.1 | 1 of 3 |
| All three, photos resampled | | | | | +0.7 | 2 of 3 | +0.8 | 3 of 3 |

Do the sum and patch re-ranking add up? One re-ranking row was named before the run: `head` space, gallery patches from the frozen encoder, visible patches of the hole image, global score plus patch score.

| Query | Dev `high` R@10 | Dev `medium` R@10 |
| --- | --- | --- |
| Hole query | 42.2 | 44.1 |
| Hole query + re-ranking | 43.8 | 45.1 |
| Sum | 44.0 | 44.7 |
| Sum + re-ranking | 44.7 | 46.1 |

- **The sum's gain grows with the hole.** Nothing at `low`, where the clean photo itself is only +0.3 ahead; clear at R@10 only at `high`.
- **"Add, don't replace" is not uniform.** At `medium` the fill alone matches the sum at R@1 (+1.9 against +1.6 over the hole query). Over the three levels the sum beats the fill alone by +0.6 at R@10 (3 of 3 seeds) and ties it at R@1.
- **The sum does less harm than the fill alone.** At `high` it helps 30 queries and harms 13 at R@10; the fill alone helps 40 and harms 34.
- **The sum and re-ranking overlap.** Together they beat the hole query by +2.5 at `high` and +2.0 at `medium` (3 of 3 seeds each), against +3.3 if the separate gains at `high` simply added. Re-ranking on top of the sum adds +0.8 at `high` (0 of 3) and +1.4 at `medium` (2 of 3); the sum on top of re-ranking adds +0.9 (1 of 3) and +1.0 (2 of 3).

## 7. Reproduce

Commands from the repo root. Data paths come from `data/paths.env` through `experiments/local_paths.py`; outputs go under `<DATA_ROOT>/stage3/`.

```bash
# 1. shape banks (CPU): COCO objects, VOC-A / VOC-B split, then the check-in A stats
python experiments/stage3/shapes.py cache_coco
python experiments/stage3/shapes.py voc_split
python experiments/stage3/shapes.py stats

# 2. dev-2 split (ids in experiments/stage3/manifests/dev2_ids.csv) and its query images
python experiments/stage3/build_dev2_split.py
python experiments/stage3/build_dev2_split.py make_queries

# 3. check-in A grids: written under data/, made from dataset photos, never commit or share
python experiments/stage3/checkin_grid.py

# 4. pre-checks (one GPU each)
python experiments/stage3/precheck_colour.py
python experiments/stage3/precheck_portable.py

# 5. phase 1: 9 runs, one GPU each (about 3.6 h on an A100 with --workers 20, 9.6 h on an A4000)
python experiments/stage3/train.py --mix mixed --seed 0 --workers 20
#    ... and mixed / people / rect x seeds 0, 1, 2
#    smoke test: --steps 100 --val_every 50 --name smoke-mixed

# 6. check-in C: frozen + every run with a best.pt; stops if the gate (dev high, white, R@10 34.0) fails
python experiments/stage3/eval_phase1.py

# 7. unseen non-person holes (Q34): the VOC object bank, masks-only sheets (local), then scoring
python experiments/stage3/shapes_q34.py bank_a
python experiments/stage3/shapes_q34.py sheets
python experiments/stage3/eval_shapes.py

# 8. training-free probes (Q40): one GPU, a few minutes each; each stops unless it reproduces check-in C's ranks.
#    probe_select and probe_blend need the five FLUX fills of dev high (stage 1, run s1-04)
python experiments/stage3/probe_fill.py      # oracle fill at blocks 0 / 4 / 8 / 12; ignoring the hole
python experiments/stage3/probe_select.py    # when does a FLUX fill help: signals, AUROC, pre-set rules
python experiments/stage3/probe_rerank.py    # patch-level re-ranking of the top 100; query expansion
python experiments/stage3/probe_blend.py     # control: cheap fills, number of FLUX fills, weight curve (after probe_select)
python experiments/stage3/probe_levels.py    # Q42: the hole + fill sum at low / medium / high (after probe_blend)
python experiments/stage3/probe_stack.py     # Q42: the sum together with patch re-ranking (after probe_rerank and probe_blend)
```

## 8. Files

| File | What it does |
| --- | --- |
| [`shapes.py`](shapes.py) | Hole shapes (COCO blobs, brush, rectangles, silhouettes), `ShapeSampler`, `fill`, the VOC-A / VOC-B split, sampler stats |
| [`train.py`](train.py) | Phase-1 trainer |
| [`phase1_common.py`](phase1_common.py) | Shared pieces: imports from stage 2, held-out queries with VOC holes, in-memory paint, encoder loading |
| [`eval_phase1.py`](eval_phase1.py) | Check-in C scoring on held-out VOC-B and dev |
| [`shapes_q34.py`](shapes_q34.py), [`eval_shapes.py`](eval_shapes.py) | Q34: non-person VOC object outlines and DeepFill v2 free-form strokes, and their scoring on the held-out photos |
| [`probe_fill.py`](probe_fill.py) | Q40 probes 1 and 2: oracle fill at each block, and ignoring the hole |
| [`probe_select.py`](probe_select.py), [`probe_blend.py`](probe_blend.py) | Q40 probe 3 and its control: when a FLUX fill helps, and summing hole and fill vectors |
| [`probe_rerank.py`](probe_rerank.py) | Q40 probe 4: patch-level re-ranking of the top 100, and query expansion |
| [`probe_levels.py`](probe_levels.py), [`probe_stack.py`](probe_stack.py) | Q42 follow-ups: the hole + fill sum at every level, and the sum together with patch re-ranking |
| [`build_dev2_split.py`](build_dev2_split.py) | The dev-2 split |
| [`checkin_grid.py`](checkin_grid.py) | Check-in A grids (local only) |
| [`precheck_colour.py`](precheck_colour.py), [`precheck_portable.py`](precheck_portable.py) | Training-free pre-checks |
| [`manifests/dev2_ids.csv`](manifests/dev2_ids.csv) | Dev-2 ids only (the repo is public) |
