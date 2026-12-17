# Plan

_Last updated: 2026-12-17. Drafted from the project's first write-up and updated with the Slack discussion of 2026-12-17._

## Starting point

Black, Keshavarz & Souvenir, *Evaluation of Image Inpainting for Classification and Retrieval* (WACV 2020), showed that filling the hole helps retrieval more than leaving it masked, and that reconstruction quality (PSNR/SSIM) is a poor guide to retrieval quality. We repeat that evaluation with current in-painters and encoders, then try to beat the best off-the-shelf pipeline.

## Steps

1. **Baselines** _(done)_: pre-trained in-painters × encoders × datasets. See [`results/`](results/).
2. **Bounds**: the black mask is the floor, `clean` is the ceiling, and the best in-painter per query is an oracle ceiling for "pick a better off-the-shelf in-painter".
3. **Steerable ViT** _(next; decided 2026-12-17)_: evaluate a steerable ViT encoder on occluded queries before going further. Details are not written down yet. See [`status.md`](status.md).
4. **Encoder-only baseline**: train the retrieval model on masked photos with no in-painter, so the encoder learns to ignore the hole. Joint training has to beat this, or the in-painter adds cost for nothing.
5. **In-painter fine-tuning on synthetic masks**: paste masks onto clean photos to get pairs (masked photo, true photo) for free.
6. **Joint fine-tuning**: train the in-painter on a retrieval loss (the filled photo's embedding should match the clean photo's embedding and not other hotels'), plus a pixel term so the fill still looks like a room. Then unfreeze the encoder.

**Success** means beating the best pre-trained pipeline (currently FLUX.1 Fill + hotel-trained DINOv3) and the encoder-only baseline on held-out queries, with a significant difference.

## Evaluation protocol (proposed)

This is the intended protocol. Check it against what is actually set up before relying on it.

- Splits: training queries, development queries (for tuning) and **held-out test queries**. Nobody tunes on the test queries.
- The test queries and the scoring code live outside the training environment (a separate eval server or a read-only container mount). The eval code is checked against a stored hash before any result is reported.
- Test results are computed once per finished method, not once per experiment, and every run is reported, not just the best seed.
- Report R@1 and R@10, with paired significance tests. With 2,000 queries the 95% interval on an R@1 near 30% is about ±2 points.

## Open questions

- **What exactly is the steerable ViT experiment?** Which model, how it is steered toward the visible region, and what it is compared against.
- **Joint training through a diffusion model is expensive.** FLUX.1 Fill has about 12B parameters, and backpropagating through many denoising steps is costly. Options: LoRA fine-tuning, backpropagating through only the last few steps, a distilled few-step model, or a feed-forward in-painter (LaMa or MAT) as the jointly trained model.
- **Does the encoder have to change?** If the encoder is fine-tuned, the whole gallery must be re-embedded. Fine-tuning only the in-painter keeps the gallery embeddings valid.
- **Will a retrieval-trained in-painter still look like a room?** Trained only on retrieval, it may learn to paint patterns the encoder likes rather than plausible scenes. The pixel term is there to guard against that, and the trade-off should be measured.
- **Is there enough headroom?** With the hotel-trained encoder, FLUX already closes about 76% of the black-to-clean gap at large masks. See [`status.md`](status.md).
