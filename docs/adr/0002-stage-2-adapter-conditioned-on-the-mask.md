# Stage 2 trains an adapter conditioned on the occlusion mask, not on text

Stage 2 was going to train a SteerViT-style text adapter on the hotel-trained DINOv3. Two facts changed that. First, the occlusion mask is known at search time: the TraffickCam backend receives the photo erased to white plus a separate mask (austin-carnahan, 2026-12-18), and the WashU collaborator pointed out that the mask itself can be the steering signal. Second, training a text adapter needs to know where each named object is in each photo, and our labelled hotel photos (OpenHotels) carry one GPT-4o label per image, which is what pushed us toward mosaics. A mask-conditioned adapter needs no object labels at all: paste a silhouette or brush mask on a training photo, give the adapter the mask, and train the occluded query's vector to land near the clean photo's vector from the frozen encoder. The labels are free and exact, and the gallery is encoded once with the plain encoder, with no index per prompt.

**Status:** accepted, 2026-12-18 (jmacd867). Text prompts stay as a second arm (parked 2026-12-19).

**Update 2026-12-19 (jmacd867, stage-2 design round 1).** Stage 1 showed the training-free mask methods leave a gap on the hotel-trained DINOv3: FLUX R@10 40.9 at `high` on dev, mask-aware pooling 38.3, visible-token encoding 36.5, clean 44.5 (s1-03). Decided:
- **Main claim:** match or beat FLUX + the hotel encoder without inpainting at search time. The adapter on FLUX-filled queries is a secondary row.
- **Query side only:** the gallery keeps the frozen hotel encoder's vectors, so a deployed gallery is never re-indexed.
- **Loss:** distillation to the frozen encoder's clean-photo vector, plus the hotel encoder's own retrieval loss against frozen gallery-side vectors.
- **Training masks:** the person silhouettes Hotels-50K released for training (`people_crops`, disjoint from the test masks), pasted on training photos. No test masks or test-mask statistics.
- **Hole fill during training:** black or random colours or pixels (details in round 2).
- **Model selection** on the baselines author's 3,000 held-out non-test hotels with pasted silhouettes; the dev split only for the comparison with FLUX; test only at the end.
- **Required baselines in every table:** black-mask query; FLUX + frozen encoder; the encoder fine-tuned on silhouette-masked photos *without* the mask as input (does conditioning on the mask matter at all?); a plain mask-token adapter.
- **The architecture to contribute:** feature-space inpainting, see [ADR 0003](0003-feature-space-inpainting.md).

## Considered options

- **Text-conditioned adapter (SteerViT recipe):** needs object locations; our single-label data forces mosaics, and a mosaic's other tiles may contain unlabelled copies of the prompted object. Every prompt needs its own gallery index.
- **Mask-conditioned adapter:** chosen. Deployable because the mask reaches the backend; trainable on train-split photos alone.
- **No adapter, training-free mask methods only** (mask-aware pooling, visible-token encoding): tested in stage 1 first; stage 2 is only worth it if they leave a gap.

## Consequences

- Training masks should look like real ones: person silhouettes as in Hotels-50K (its released training set, `people_crops`), later also brush blobs and object-shaped masks like the TraffickCam app's Select and Brush tools.
- Training uses train-split photos only, never test queries or their masks.
- The OpenHotels object labels and the 20-image gold standard matter only for the text arm.
- The production inpainter fills the hole before search, so the adapter should also be tried on filled queries plus their mask (which pixels are invented).
