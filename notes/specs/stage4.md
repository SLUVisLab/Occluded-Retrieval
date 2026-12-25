# Stage 4: a learned fill for one fixed encoder

_Status: **rungs 1 and 2 and the second encoder scored on dev; rung 3 designed and started on 2026-12-25**. Claude designed rung 2, rung 3 and the second encoder's runs, and jmacd867 can overrule them. Q59 to Q72 are jmacd867's decisions from the design rounds, numbered on from stage 3. Owner: jmacd867. The idea is abby621's. Prior work: [`learned-infill-prior-work.md`](../literature/learned-infill-prior-work.md). Stage-3 results: [`experiments/stage3/README.md`](../../experiments/stage3/README.md). Terms follow [`GLOSSARY.md`](../../GLOSSARY.md). Called Experiment 4 in the READMEs. The results of both rungs are below._

## Question

A FLUX fill helps the search, but FLUX has about 12 billion parameters. Can a much smaller **learned fill**, trained for one known, frozen encoder and free to look unnatural, give the same gain?

Starting point (stage 3, dev, `high`, R@10):

| Query | Frozen encoder | `occl-mixed` encoders |
| --- | --- | --- |
| Mean-mask query | 36.1 | 42.2 |
| One FLUX fill | 40.8 | 42.8 |
| Clean query | 44.5 | 46.2 |

On the frozen encoder an occlusion mask costs 8.4 points and the FLUX fill wins back 4.7 of them. That 4.7 is what a learned fill has to match.

## Decisions

| # | Decision |
| --- | --- |
| Q59 | A learned fill for one fixed encoder is the next stage after the stage-3 write-up (jmacd867, 2026-12-22; the idea is abby621's). The size of FLUX is the problem it answers, not its speed. The "no more training" of stage 3 (Q45) applies to stage 3 only. |
| Q60 | **Encoder.** First the frozen hotel-trained DINOv3 with its existing gallery, which abby621 confirmed is fine as the fixed encoder for a proof of concept. The occlusion-trained encoder comes second, because a fill has less to win there (4.0 points against 8.4). Every number is specific to the encoder it was measured on. |
| Q61 | **Cheapest version first**, in rungs. (1) One learned fill for every photo, so that no model runs at search time. (2) A tiny network that picks a colour or texture for each photo from its visible pixels. (3) A small generator that paints content. Rungs 1 and 2 come first. |
| Q65 | **When a rung is enough.** On dev `high`, frozen encoder, R@10, the next rung is built only if the FLUX fill still beats the current rung with a paired interval that excludes zero. Otherwise the work stops at that rung. |
| Q62 | **Objective.** The filled query's vector is pulled to the clean query's vector, through the frozen encoder, with no "look natural" term at first. A loss on the pixels beside it, which abby621's proposal also had, is a later variant. This is the first loss of Experiment 2, so the two are comparable. |
| Q66 | **A control for that objective.** Every trained fill is compared with the same model trained on a pixel loss alone, so that a gain can be attributed to matching the clean query's vector. In GFIH (doi 10.1007/s13042-022-01723-3) that loss added little over the same generator without it. |
| Q64 | **Data.** The stage-3 split: train on the training hotels with the `occl-mixed` mask sampler, pick settings on the held-out hotels, compare on dev. |
| Q67, Q70 | **What rung 1 trains.** Three fills, three seeds each: one colour (3 numbers); one texture (a full-size image, shown only inside the hidden region); one token (a vector that replaces the hidden patches inside the frozen encoder, the form that worked in OVSeg, arXiv 2210.04150). They are compared on dev at `medium` and `high` with the mean-mask query, the FLUX fill and the clean query. For rung 1 the mean-mask query doubles as the control of Q66, because a colour trained on a pixel loss alone is the average hidden colour. The token differs from the plain mask token of Experiment 2, which also adapted the encoder. |
| Q68 | **A transfer row.** Every fill trained through the frozen encoder is also scored, unchanged, on the three `occl-mixed` encoders, next to the FLUX fill. Known limits: those encoders are fine-tuned from the same DINOv3, so this is the easy case of transfer, and the FLUX fill alone gains only 0.6 points there, so the row can mostly show harm. A test on another architecture needs its own gallery and comes only if a rung looks promising. |
| Q71 | **The rule that decides.** The gain in R@10 averaged over the three seeds, with one paired-bootstrap interval over the queries (10,000 resamples, seed 0, 95%). A gain counts if the whole interval lies above zero. "3 of 3 seeds" is reported beside it. Reason: on 838 queries the 3-of-3 rule would have missed a true gain of the size of stage 3's about half the time. |
| Q72 | **The confirmation set stays undecided** until a rung beats the mean-mask query on dev. Dev-2 has been seen once, and no hotels are left to build a third set. The choice will be between dev-2 again, with that caveat, and one of the three scores of the test set. Nothing is scored on either before jmacd867 decides. |

## Credit

Taken from the prior-work note, which rests on about 30 searches with most papers read in part. "Not found" is weak evidence.

| Part | Status | Nearest earlier work |
| --- | --- | --- |
| The idea of a fill made for one known encoder | abby621's proposal | Nearest: GFIH (doi 10.1007/s13042-022-01723-3), which trained a fill through a frozen encoder against a fixed gallery, for occluded faces. Black et al. (WACV 2020) note that the best fill for search need not be the best-looking one. No paper of the Hotels-50K group that was read proposes training one |
| Rung 1, one learned fill for all photos | Re-test | OVSeg (arXiv 2210.04150): learned tokens worked. Xu et al. (arXiv 2112.14757): learned pixels failed to train. Both with a frozen CLIP, not search |
| Rung 2, a fill per photo from a tiny network | Not found as a whole | Each ingredient is published. BlackVIP (arXiv 2303.14773): a small network makes a pattern for each image. URIE (arXiv 2007.08979) and Jenicek and Chum (arXiv 1908.08999): a network corrects the whole photo for a frozen classifier or a frozen retrieval encoder. Le Morvan et al. (arXiv 2106.00311): in theory, and for tables of numbers, the best fill need not be the likeliest content. The tag of each kind is in "Rung 2: design" |
| Rung 3, a small inpainter trained through a frozen encoder | Someone else's | GFIH, for occluded face search; Sun et al. (arXiv 2211.11059), for street photos against a satellite gallery. Earlier, ID-GAN (Ge et al., IEEE TCSVT 2020, doi 10.1109/tcsvt.2020.2967754), for telling whether two face photos show the same person; its recogniser is pre-trained but not said to be frozen |
| Training the fill and the encoder together | Re-test | Jenicek and Chum (arXiv 1908.08999), for lighting |
| Occlusion training, behind the `occl-mixed` encoders | Re-test | Stylianou et al. (AAAI 2019, arXiv 1901.11397), the Hotels-50K paper, with person silhouettes only. Sources of the other shapes and of the training scheme: section 8 of the [stage-3 prior-work note](../literature/stage3-fill-fusion-prior-work.md) |
| Filling the hidden region of a hotel photo, then searching with the filled query | Re-test | Black et al. (WACV 2020), on Hotels-50K |

## Results, rung 1 (2026-12-22)

Scored once on dev, on an A100, by `experiments/stage4/eval_fill.py`. The measurement is ours; the three methods are re-tests (see Credit).

- **Checks.** The scoring script first reproduced the saved ranks of the mean-mask query, the FLUX fill and the clean query in 26 of 26 rows, 100% identical. The frozen encoder's sha256 was the same before and after all 26 training runs (17 for the settings search, 9 final), and no encoder weight had a gradient. The readings below were recomputed from the saved ranks with separate code, with the same values.
- **Settings**, picked on the held-out hotels (500 queries, VOC-A occlusion masks), seed 0: learning rate 0.1 for the colour and the token, 0.01 for the texture started from grey; 2,000 steps of 128 photos; Adam; the best check by R@1 + R@10. The texture is 224 × 224 and the token goes in after the patch embedding. The margins between settings were within noise.
- **Kind compared with FLUX:** the texture, picked on the held-out hotels with VOC-B occlusion masks, which picked nothing else (R@10 averaged over seeds: colour 49.6, texture 52.3, token 51.5; mean-mask query 49.0, clean query 54.4).

Dev, `high`, frozen encoder, R@10, averaged over the three seeds of each learned fill:

| Query | R@10 | Gain over the mean-mask query [95% interval] | Seeds above zero |
| --- | --- | --- | --- |
| Mean-mask query | 36.1 | | |
| Learned colour | 34.3 | −1.8 [−3.1, −0.5] | 0 of 3 (3 below) |
| Learned token | 38.0 | +1.9 [+0.1, +3.8] | 1 of 3 |
| Learned texture | 38.9 | +2.8 [+1.0, +4.6] | 3 of 3 |
| One FLUX fill | 40.8 | +4.7 [+2.6, +6.8] | |
| Clean query | 44.5 | +8.4 [+6.2, +10.7] | |

1. **Gain (Q71).** At `high` the texture and the token gain by the deciding rule, and one shared colour loses to each photo's own mean colour. At `medium` no kind shows a gain (colour −0.4 [−1.4, +0.7], texture +0.2 [−1.0, +1.4], token −0.4 [−1.8, +0.9]); the FLUX fill does not either on the frozen encoder (+1.1 [−0.5, +2.7]), and the clean query is only 2.6 points above the mean-mask query there.
2. **Is rung 1 enough (Q65)?** No. FLUX fill minus texture at `high` is +1.9 [+0.2, +3.6], so the FLUX fill is still ahead and rung 2 is needed by the rule. The texture wins back 2.8 of the 8.4 points, the FLUX fill 4.7.
3. **Transfer (Q68).** The learned fills do not carry over to the `occl-mixed` encoders. Gain over their mean-mask query at `high`, averaged over fill seeds and encoder seeds: colour −0.6 [−1.3, +0.1], texture −1.0 [−2.0, −0.1], token −2.4 [−3.7, −1.2]; the FLUX fill +0.6 [−1.0, +2.1]. At `medium` the token loses 1.5 [−2.5, −0.5] and the other intervals include zero. This is the limit stated in advance below, measured.

What limits these readings:

- **Two verdicts are close calls.** The unrounded lower bounds are +0.07 (the token's gain) and +0.20 (FLUX minus texture), on 1,000 queries. Six gains were read without a correction for that.
- **The three seeds share the same queries.** "3 of 3" says the training seed does not matter; it is not three confirmations.
- **Dev only.** There is no confirmation set yet (Q72).
- **How the texture is put in is not what gains.** Each photo's mean colour put in the texture's way gives −0.8 [−1.6, +0.0] against the mean-mask query at `high`.
- **For scale:** the `occl-mixed` encoders with the plain mean-mask query reach 42.2, above every frozen-encoder row here except the clean query. Comparing occlusion training with filling on Hotels-50K is Black et al. (IJCV 2021).

## Rung 2: design (set without a design round)

On 2026-12-22 jmacd867 asked for Experiment 4 to continue without a design round, to use idle GPUs. **Every choice in this section was made by Claude, not by jmacd867, and can be overruled.** The decisions above (Q59 to Q72) are unchanged and bind rung 2.

What rung 1 says about rung 2: one shared colour loses to each photo's own mean colour, so a fill should adapt to the photo; one shared texture gains although its colour does not adapt. Rung 2 therefore keeps the photo's own mean colour as the starting point and learns what to add to it.

**The fill.** Inside the hidden region, the fill is the mean-mask query's own pixel plus a learned residual, kept in the valid pixel range. A zero residual gives back the mean-mask query exactly, so every kind starts at the mean-mask query. Nothing under the occlusion mask is an input: the fill is computed from the mean-mask query and the occlusion mask only.

| Kind | Residual added to the photo's mean colour | Trained | Extra cost at search time |
| --- | --- | --- | --- |
| `resid` | one residual texture, the same for every photo | the texture (150,528 numbers) | none |
| `colournet` | one colour shift per photo, picked by a tiny network | the network | one pass of the tiny network |
| `texnet` | a colour shift per photo plus a per-photo mix of 8 shared residual textures, both picked by the tiny network | the network and the 8 textures | one pass of the tiny network |
| `texenc` | as `texnet`, but picked by a small network on the frozen encoder's vector of the mean-mask query | that network and the 8 textures | one more pass of the frozen encoder |

- **The tiny network** of `colournet` and `texnet`: about four convolution layers and two linear layers on the mean-mask query and the occlusion mask, a few hundred thousand weights, no batch normalisation. Its last layer starts at zero.
- **`resid` has no network.** It is the reference that shows whether a network is needed once the photo's own mean colour is kept.
- **`texenc` goes beyond the wording of Q61** ("from its visible pixels"): it reads the visible pixels through the frozen encoder. It is included because the encoder runs at search time anyway.
- **No per-photo token.** Q61 names a colour or a texture, and a network that predicts tokens for the hidden patches is the feature inpainting of Experiment 2.

**Training** as in rung 1: the frozen encoder, the loss 1 minus the cosine similarity to the clean query's vector, the training hotels, the `occl-mixed` mask sampler (Q64), 64 hotels x 2 photos per step, Adam, three seeds per kind. Settings (the network's learning rate, the number of steps) are picked on the held-out hotels with VOC-A occlusion masks, on seed 0, by the rule of rung 1. The textures keep rung 1's picked learning rate.

**The control of Q66.** Each kind is also trained on a pixel loss alone (the mean absolute difference between the fill and the true hidden pixels), three seeds, with the settings of its kind. Its checkpoint is the one with the lowest held-out pixel loss, so that the search score plays no part in the control.

**Scoring** as in rung 1: the same gate first; held-out hotels with VOC-B occlusion masks pick the one kind that is compared with the FLUX fill; dev is scored once. The fill is applied in the encoder's 224-pixel frame on top of the mean-mask query. Readings, R@10, each with the interval of Q71:

1. Gain of each kind over the mean-mask query, `medium` and `high`, frozen encoder (Q71).
2. Is rung 2 enough: FLUX fill minus the picked kind, `high`, frozen encoder (Q65). This decides whether rung 3 is needed.
3. Transfer to the three `occl-mixed` encoders (Q68). The fill is made exactly as for the frozen encoder; only the encoder that scores the filled query changes.
4. Rung 2 against rung 1: the picked kind minus rung 1's learned texture, `high`.
5. Each kind minus its pixel-loss control (Q66), and each network kind minus `resid`.

Nine gains over the mean-mask query and several further comparisons are read, with no correction for their number. Only reading 2 decides anything.

**Credit, to be checked before any update goes out.** A shared pattern added to an input and a small network that makes a per-input pattern are both published ideas (universal perturbations; visual prompts, Bahng et al., arXiv 2203.17274; input-dependent prompts, BlackVIP, arXiv 2303.14773). The prior-work search found no paper that uses them as a fill for a hidden region in retrieval through a frozen encoder, and "not found" is weak. Each kind needs its own tag (ours, re-test, someone else's) before it appears in a lab update. The tags below are Claude's proposals of 2026-12-25; jmacd867 has not confirmed any.

| Kind | Tag | What it rests on |
| --- | --- | --- |
| `resid` | re-test (proposed) | One pattern for every photo, like rung 1's texture, so the prior-work note's verdict on that applies. Xu et al. (arXiv 2112.14757) tried learned pixels for the blanked-out part of an image, which failed to train. Bahng et al. learned one pattern added to every image. Both with a frozen CLIP, not search |
| `colournet` | ours, the combination only (proposed) | No fill like it was found for a hidden region. The parts are published: a small network that makes a pattern for each image (BlackVIP), and a network trained through a frozen classifier (URIE) or a frozen retrieval encoder (Jenicek and Chum) |
| `texnet` | ours, the combination only (proposed) | As `colournet`. Nearest for the mix of shared textures: Cai et al. (arXiv 2406.03150, only the abstract read), where a small network weights a shared pattern for each image |
| `texenc` | ours, the combination only (proposed) | As `texnet`. BlackVIP's small network also reads the vector of a frozen encoder (its Section 4.1) |

"Ours" is a judgement call. It rests on a search that found no such fill, and the prior-work note says to search again before claiming one. GFIH already trains a generator through a frozen encoder to fill the hidden region of each photo for search, though its fill is meant to look real. Seen as simpler versions of GFIH, the three kinds with a network are re-tests.

## Results, rung 2 (2026-12-22)

Scored once on dev, on an A100, by `experiments/stage4/eval_net.py`. The measurement is ours; the credit tags of the kinds are proposed, not confirmed (see the credit note above).

- **Checks.** The scoring script first reproduced known ranks in 56 of 56 rows, 100% identical: rung 1's 26 rows and 30 rows of rung 1's learned textures. A zero residual through rung 2's code gave the mean-mask query's pixels and ranks on all four encoders at both levels. The frozen encoder's sha256 was the same before and after all 39 training runs (15 for the settings search, 24 final), and no encoder weight had a gradient. A fresh helper reviewed the four scripts before any search run and found no defect that would give a wrong number. The readings below were recomputed from the saved ranks twice with separate code, with the same values.
- **One bug, found after the scoring by the separate recomputation.** A rounding error made "the interval excludes zero" true for an upper bound of exactly zero. Three counts of single seeds in the transfer reading were wrong; no value, bound or verdict was. The decision is now made in whole numbers and the saved summary was corrected from the saved ranks. Dev was not scored again.
- **Settings**, picked on the held-out hotels (500 queries, VOC-A occlusion masks), seed 0, by rung 1's rule: `resid` 2,000 steps; `colournet` network learning rate 0.0003 and 6,000 steps; `texnet` 0.0003 and 2,000 steps; `texenc` 0.003 and 2,000 steps. One query is 0.2 points there, and most margins between settings were smaller than a point.
- **Kind compared with FLUX: `resid`, by a tie-break.** R@10 on the held-out hotels with VOC-B occlusion masks, averaged over seeds: `resid` 52.13, `texenc` 52.13, `texnet` 51.93, `colournet` 49.47; rung 1's texture 52.33; mean-mask query 49.0. The tie rule looks at VOC-A: `resid` 52.47, `texenc` 52.40.

Dev, `high`, frozen encoder, R@10, averaged over the three seeds of each learned fill:

| Query | R@10 | Gain over the mean-mask query [95% interval] | Seeds above zero | Minus its pixel-loss control |
| --- | --- | --- | --- | --- |
| Mean-mask query | 36.1 | | | |
| `colournet` | 34.9 | −1.2 [−2.0, −0.4] | 0 of 3 (2 below) | +0.4 [−0.5, +1.3] |
| `texnet` | 38.7 | +2.6 [+0.9, +4.4] | 3 of 3 | +3.6 [+2.0, +5.3] |
| `resid` | 39.1 | +3.0 [+1.3, +4.7] | 3 of 3 | +3.9 [+2.4, +5.4] |
| `texenc` | 39.2 | +3.1 [+1.4, +4.9] | 3 of 3 | +4.0 [+2.4, +5.6] |
| Rung 1's learned texture | 38.9 | +2.8 [+1.0, +4.6] | 3 of 3 | |
| One FLUX fill | 40.8 | +4.7 [+2.6, +6.8] | | |
| Clean query | 44.5 | +8.4 [+6.2, +10.7] | | |

1. **Gain (Q71).** At `high` the three kinds with a texture gain and `colournet` loses. At `medium` no kind shows a gain (`resid` +0.3 [−0.9, +1.4], `colournet` −0.6 [−1.3, +0.2], `texnet` +0.2 [−0.9, +1.4], `texenc` +0.1 [−1.0, +1.3]).
2. **Is rung 2 enough (Q65)?** By the rule no, and only just. FLUX fill minus `resid` at `high` is +1.7 [+0.1, +3.3], with an unrounded lower bound of +0.07 and 1 of 3 seeds. For `texenc`, which tied with `resid` on the held-out hotels, it is +1.6 [−0.1, +3.3], and the FLUX fill is not shown to be ahead. So "rung 3 is needed" is a close call.
3. **Transfer (Q68).** No kind helps on the `occl-mixed` encoders. Gain over their mean-mask query at `high`: `resid` −1.0 [−2.0, +0.0], `colournet` −0.4 [−0.8, −0.0], `texnet` −0.7 [−1.7, +0.3], `texenc` −0.8 [−1.8, +0.3]; the FLUX fill +0.6 [−1.0, +2.1].
4. **Rung 2 against rung 1.** No difference shown. `resid` minus rung 1's texture at `high` is +0.2 [−0.4, +0.8]; `texnet` −0.2 [−0.8, +0.5]; `texenc` +0.3 [−0.2, +0.8]. `colournet` is 4.0 [2.3, 5.6] behind.
5. **The two controls.**
   - **Embedding loss against pixel loss (Q66).** The embedding loss is ahead for every kind with a texture (last column of the table). For `colournet` no difference is shown. No pixel-loss control beats the mean-mask query, and `colournet`'s control loses 1.6 [0.7, 2.5] to it although its colour is closer to the hidden pixels. Getting closer to the hidden pixels does not make a better query here. This agrees with Black et al. (WACV 2020), who compared existing inpainters and found that a more accurate reconstruction does not necessarily mean better retrieval. Their IJCV 2021 paper repeats that, but also calls such scores a reasonable guide for indoor scenes (p. 996).
   - **Network against no network.** Nothing shown. `texnet` minus `resid` is −0.4 [−1.0, +0.2] and `texenc` minus `resid` +0.1 [−0.5, +0.7].

What was learned. Trained through the encoder, `resid` is the same kind of picture as rung 1's texture, a dense fine coloured pattern. In `texnet` and `texenc` the eight textures ended nearly identical (mean pixel correlation 0.92 to 0.97), and `texnet`'s colour shift hardly varies between photos (standard deviation 1 to 3 of 255 levels). Both kinds therefore ended close to `resid`. The cosine similarity to the clean query's vector at `high` is 0.613 for the mean-mask query, 0.743 for `resid`, 0.739 for rung 1's texture and 0.828 for the FLUX fill.

What limits these readings:

- **"A network adds nothing" is weaker than it looks, because of how Claude set the kinds up.** The eight textures start as faint noise with equal weights for every photo, so every training step pushes all eight the same way and they have little chance to grow apart. The reading shows that this set-up found no use for the photo, not that no per-photo fill could.
- **The deciding row hangs on a tie-break** between two kinds that do not differ measurably. Corrected for even two comparisons its interval would include zero.
- **`colournet` was picked on noise.** Its held-out scores never left the mean-mask query's.
- **The pixel-loss controls may be undertrained.** Eight of twelve were best at their last step.
- **Dev was read before the scoring.** The scoring script was tried on the first 40 and the first 100 dev queries with throwaway fills of 300 steps. No number from those tries was used.
- **The same 1,000 queries as rung 1**, three seeds on the same queries, many comparisons without a correction, and no confirmation set (Q72).
- **Two departures from the design.** `texenc` reads the frozen encoder's vector at full precision, because at reduced precision the same photo got a different fill alone and in a batch. Training ran on two card types; all scoring ran on one A100.
- **Cost.** `texenc` runs the encoder a second time for every query. The other kinds add less than 2 ms per query.

## Rung 2, follow-up check (set by Claude; its planned reading is void)

Run 2026-12-23 on idle GPUs. **This check and every choice in it are Claude's, not jmacd867's.** It used the held-out hotels only; dev was not read.

**The question.** Can several textures help once they are able to grow apart (the first limit above)? Each photo used exactly one of K textures, chosen by a fixed rule: the nearest of K cluster centres of the frozen encoder's vector of the mean-mask query. So each texture was trained only on its own photos. K was 1, 8 and 32, three seeds each. All started from the trained `resid` texture and trained 6,000 more steps. K = 1 was the reference.

**Credit.** One texture per cluster of photos is close to Huang et al., "Diversity-Aware Meta Visual Prompting" (CVPR 2023, arXiv 2303.08138), the nearest work we know of. It clusters a dataset, trains one visual prompt per cluster for a frozen model, starts them all from one shared prompt, and picks the prompt for a new image by its distance to each cluster. Only the abstract was read; it mentions neither a hidden region nor search.

**The planned reading says nothing, because of a flaw in Claude's set-up.** The checkpoint rule let the start count, and the start was already `resid`'s best of 11 checks on the same held-out queries. All nine runs picked it. The planned comparison on the held-out hotels with VOC-B occlusion masks therefore compared `resid` with itself: every difference is exactly zero. Trained, specialised textures were never scored on VOC-B.

What the training logs show instead. This is a description on the held-out hotels with VOC-A occlusion masks, not a planned reading, and it has no intervals:

- **The textures did grow apart.** At the last step their mean pixel correlation was 0.43 for K = 8 and 0.39 for K = 32, against 0.92 to 0.97 in rung 2.
- **More textures gave a higher loss, not a lower one**, at every check in every seed, on the held-out hotels and on the training photos.
- **At the last step the search scores were level.** Against K = 1, R@10 was +0.3 for K = 8 and −0.2 for K = 32.
- **A lower loss did not mean a better search.** K = 1's held-out loss fell from 0.1222 to 0.1187 over the 6,000 steps while its R@1 / R@10 went from 37.3 / 52.5 to 36.5 / 51.9.

How to read it. Nothing here speaks for a per-photo choice of texture, and nothing rules it out: one training recipe, no settings search, and a larger K also means fewer training photos per texture. Rung 2's reading "no network is shown to add anything" keeps its limit. Scoring the last step of the nine runs on VOC-B would give the intervals this check was meant to give; it has not been done, because it would be a choice made after seeing the numbers above.

Checks: the scoring reproduced the held-out ranks of the mean-mask query, the clean query and `resid` in 10 of 10 rows; the frozen encoder was unchanged in all nine runs; a separate helper recomputed every number of the report from the saved files with its own code, with no mismatch.

## Second encoder: design (set without a design round)

Q60 puts the occlusion-trained encoder second and leaves open when. On 2026-12-25 jmacd867 asked for the idle GPUs to be used and for the work to go on. **Every choice in this section and the next was made by Claude, not by jmacd867, and can be overruled.** Q59 to Q72 are unchanged and bind both.

**The question.** Rung 2's fills do not help on the `occl-mixed` encoders (`resid` −1.0 [−2.0, +0.0] at `high`). There are two explanations. A fill may help only the encoder it was trained through, or a fill of this kind may have nothing to win on an encoder that has already learned to cope with the hidden region. Training the fill through the `occl-mixed` encoders tells the two apart.

**The runs.** `resid`, with rung 2's code and settings (learning rate 0.01, 2,000 steps, no new search), through each of the three `occl-mixed` encoders, three fill seeds each: nine runs. The target is the clean query's vector from the same encoder. The encoder does not change, and the gallery keeps the frozen encoder's vectors. The start of a run cannot be picked as its checkpoint.

**Readings.** Dev is scored once, after the usual gate. R@10 at `medium` and `high`, averaged over the three encoders and the three fill seeds, each with the interval of Q71:

1. The gain over the mean-mask query, on the encoder the fill was trained through.
2. The same fill minus rung 2's `resid`, which was trained through the frozen encoder, on the `occl-mixed` encoders. This is what training through the right encoder is worth.
3. For description only: each fill on the encoders it was not trained through (the two other `occl-mixed` encoders and the frozen one).

**Known in advance.** There is little to win. At `high` the clean query is 4.0 points above the mean-mask query on these encoders, and the FLUX fill gains 0.6 [−1.0, +2.1]. The settings were picked for the frozen encoder. No result here decides anything.

## Second encoder: results (2026-12-25)

Scored once on dev, on an A100, by `experiments/stage4/eval_enc2.py`. The gate gave 88 of 88 known rows back with identical ranks, and the readings were recomputed from the saved ranks by separate code. R@10, averaged over the nine runs:

| Reading | `high` | `medium` |
| --- | --- | --- |
| Mean-mask query / new fill / clean query | 42.2 / 41.7 / 46.2 | 44.1 / 43.9 / 45.7 |
| 1. New fill minus the mean-mask query, own encoder | −0.6 [−1.3, +0.2] | −0.2 [−0.8, +0.4] |
| 2. New fill minus rung 2's `resid`, same encoders | +0.4 [−0.2, +1.0] | +0.2 [−0.2, +0.6] |
| 3. New fill on the two other `occl-mixed` encoders, minus the mean-mask query | −0.6 [−1.3, +0.2] | −0.2 [−0.8, +0.4] |
| 3. New fill on the frozen encoder, minus the mean-mask query | −4.2 [−5.8, −2.7] | −1.8 [−3.0, −0.5] |

- **No gain is shown on the occlusion-trained encoders, even when the fill is trained through them.** So this run does not show that `resid` failed there because it was trained through the wrong encoder. It does not rule that out either, see the last point.
- **A fill is tied to its kind of encoder.** The new fills do as well on the other `occl-mixed` encoders as on their own, but they hurt the frozen encoder.
- **Whether there is nothing to win, or the training did not find it, stays open.** A check added after the scoring compared each final texture with no texture at all, which is the mean-mask query. On training photos the texture's loss was slightly higher (by 0.0008 to 0.0009, from about 0.054), so the training ended a little worse than doing nothing. The settings were picked for the frozen encoder, and only this one kind of fill was tried.

## Rung 3: design (set without a design round)

By Q65 rung 3 is needed, on a close call. The same note on who chose what holds here.

**The question.** Does a small generator that paints content for each photo reach the FLUX fill on the frozen encoder?

**Two generators**, against about 12 billion weights for FLUX:

| Kind | What it is | Weights | Where training starts |
| --- | --- | --- | --- |
| `unet` | a small U-Net that adds a residual to the mean-mask query, trained from nothing | about 8 million | the mean-mask query |
| `lama` | LaMa (Suvorov et al., WACV 2022), a published inpainter, trained further | 51 million | LaMa's own fill |

`unet` shows what a small network can learn from the training hotels alone. `lama` starts out knowing how to continue a background. LaMa without further training is a row of its own (`lama0`), because a gain of `lama` only counts as learned if it is above that. In stage 3 LaMa's fills were level with the mean-mask query on the frozen encoder at `high` (+0.5 [−1.4, +2.4]).

**Three objectives**, three seeds each, so 18 final runs:

- the embedding loss alone (Q62);
- the pixel loss alone, the control of Q66;
- the sum of the two with equal weight, the later variant that Q62 leaves room for.

The prior-work note names the comparison of these three as what a test on hotels could add to GFIH and Sun et al., who trained small inpainters through a frozen encoder first.

**The fill** follows rung 2: the encoder's 224-pixel frame, on top of the mean-mask query. Nothing under the occlusion mask is an input, no pixel outside the hidden region changes, and filled pixels are rounded to 8 bits for every check and score.

**Changed on 2026-12-25, before the final runs and before any fill of rung 3 was scored on dev (Claude's choice).** A generator now sees a hidden region that is one pixel wider than the real one on every side, in training and in scoring alike. Its fill still goes only into the real hidden region. The reason is a difference between the queries that a review of the scoring code found:

- Dev queries are painted at the photo's own size and then made smaller, so the ring of pixels just outside the hidden region is a blend of the photo and the mean colour. On dev at `high` it is 6.1 levels (of 255) away from the photo on average, and the next ring 0.4. Training and held-out queries are painted at 224 pixels and have no such ring.
- Both generators read the pixels around the hidden region, so on dev they would have met something they never saw in training.
- It matters. On the held-out queries with VOC-B occlusion masks, painted the way dev is, LaMa without further training falls from an R@10 of 51.6 to 49.0 (−2.6 [−4.6, −0.8]), which is what the mean-mask query scores there. With the wider region it reaches 51.2. This has a small price: on the held-out queries without the ring it now scores 50.8 instead of 51.6.

One smaller difference stays: the mean colour painted on dev is that of the whole photo, and in training that of the 224-pixel crop. `unet` sees that colour, LaMa does not.

Every kind also gets a held-out row that is painted the way dev is. It is there for description and picks nothing. Rung 1's fills and rung 2's `resid` do not look at the photo around the hidden region, so this does not touch them.

**Training** follows rung 2: the training hotels, the `occl-mixed` mask sampler, 128 photos per step, Adam, the same schedule. The learning rate is picked per generator on the held-out hotels with VOC-A occlusion masks, on seed 0 and the embedding loss, in runs of 2,000 steps: 0.0003, 0.001 and 0.003 for `unet`, 0.00001, 0.00003 and 0.0001 for `lama`. All three objectives then use it. The final runs take 10,000 steps with a check every 1,000. The start is logged but cannot be picked as a checkpoint, which was the flaw of rung 2's follow-up check.

**Scoring.** The gate first. The held-out hotels with VOC-B occlusion masks then pick the one kind that is compared with the FLUX fill, out of four: each generator with the embedding loss or with both losses. Ties go to VOC-A, then to the smaller generator. Dev is scored once, and no new fill is scored on any dev query before that. Readings, R@10, each with the interval of Q71:

1. The gain of each kind, and of `lama0`, over the mean-mask query, `medium` and `high`, frozen encoder (Q71).
2. Is rung 3 enough: the FLUX fill minus the picked kind, `high`, frozen encoder (Q65).
3. Transfer to the three `occl-mixed` encoders (Q68).
4. Rung 3 against rung 2: the picked kind minus `resid`, `high`.
5. What the training adds: `lama` minus `lama0`, and for each generator the three objectives against each other.
6. Secondary: the **sum** of the mean-mask query and the fill, for the picked kind, `resid`, `lama0` and the FLUX fill. In stage 3 the sum did better than the fill alone on this encoder: 42.2 for FLUX and 39.7 for LaMa at `high`, so the sum with an untrained LaMa is already about where rung 2's picked fill, `resid`, is on its own (39.1). The learned fills have not been read this way yet.

**Expected for reading 3** (Claude; written on 2026-12-25 while the learning rates were still being searched, before any fill of rung 3 was scored on dev). The kinds trained with the pixel loss should lose less on the `occl-mixed` encoders than the kinds trained with the embedding loss alone. This is a guess. In ID-GAN, read in full that day, the gain of a fill trained through one recogniser carried over to four others, and its fills always had to look like real faces. The textures of rungs 1 and 2 did not have to look natural, and they did not carry over. The paper does not test whether that is the reason. Our case also differs: the `occl-mixed` encoders already cope with hidden regions, so even the FLUX fill gains little there. The guess changes no run and decides nothing.

**What it decides.** Only reading 2 decides anything. Rung 3 is the last rung of Q61, so what follows it, whatever the outcome, is jmacd867's decision.

**Known in advance.** 10,000 steps is short for a generator, so a best check at the last step will be reported as a sign of too little training. The learning rate is picked on the embedding loss only. Many comparisons are read without a correction for their number. The fills are painted at 224 pixels, not at the photo's own size. On dev the blended ring around the hidden region therefore stays in the filled query, as it did for rung 2, while the FLUX fill was pasted in at the photo's own size and has no such ring.

## Known limits, stated in advance

- **A learned fill is tied to its encoder.** jmacd867 raised this: patterns learned through one model, such as adversarial patches, can do poorly on other models. The other side, added on 2026-12-25: Liu et al. (arXiv 1910.09185) trained whole-image processing, such as super-resolution, through one recognition network, and the gain carried over to other networks. ID-GAN found the same for an inpainter: trained through one face recogniser, its identity loss also helped four others. A triplet form of that loss helped only the recogniser used in training. Q68 measures only the easy case.
- **One learned fill cannot know the photo.** Rung 1 can at best find the least distracting fill.
- **There is no fresh confirmation set** (Q72).

## Left to implementation, reported at the first check-in

- Training steps, learning rate and batch size; the size of the texture; where the token enters the encoder; how the held-out hotels pick a checkpoint.
- Scoring follows the same-card rule of stage 3: a script first reproduces known ranks on the GPU type it then scores on.
- Which of rung 1's three fills is compared with the FLUX fill for Q65: the kind with the best R@10 on the held-out hotels, so that the choice is not made on dev. This was set when rung 1 was built, not by jmacd867, and can be overruled.

## Not decided

- Whether jmacd867 accepts the designs of rung 2, rung 3 and the second encoder's runs, which Claude set.
- What follows rung 3.
- The confirmation set (Q72). It is due, because two rungs have beaten the mean-mask query on dev. Claude's suggestion is to wait for rung 3, so that one scoring covers the whole stage.
- Whether the occlusion-trained encoder gets more than the one kind of fill tried in "Second encoder: results", which showed no gain.
