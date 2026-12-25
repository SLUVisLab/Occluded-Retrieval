# Occluded Retrieval

Image retrieval when part of the query photo is hidden, and whether inpainting or a steered encoder recovers the lost accuracy.

## Queries

**Query**:
A photo searched against the gallery to find photos of the same hotel.
_Avoid_: probe, test image

**Gallery**:
The set of photos a query is ranked against, each encoded once by the frozen encoder. Not a mosaic: a query is compared with every gallery photo, not shown several photos at once.
_Avoid_: database, index

**Occlusion mask**:
The region of a query photo that is hidden. In Hotels-50K it is a person-shaped silhouette from MS-COCO that comes with the dataset; in TraffickCam the investigator draws it, and it travels with the query as a separate input.
_Avoid_: mask (on its own), hole, censored region. For the area of the photo it covers, write "hidden region".

**Occlusion level**:
How much of the photo an occlusion mask hides, as the dataset labels it: `low`, `medium` or `high`.
_Avoid_: large, small, mask size

**Occluded query**:
A query photo with its occlusion mask applied, before any fill or steering.
_Avoid_: masked query, censored query

**Black-mask query**:
An occluded query with the hidden region set to black; the floor baseline.
_Avoid_: black fill, masked photo, masked_black

**White-mask query**:
An occluded query with the hidden region set to white, as TraffickCam's search website shows it.
_Avoid_: white fill, masked_white

**Mean-mask query**:
An occluded query with the hidden region set to the photo's own mean color; the main occluded query from stage 3 on.
_Avoid_: hole query, mean fill

**Filled query**:
An occluded query after an inpainter has filled the hidden region.
_Avoid_: inpainted photo, restored photo

**Clean query**:
The original, unoccluded query photo; the ceiling baseline, the most any fill can reach under a given encoder.
_Avoid_: clean photo, uncensored photo, original

**Dev split**:
Queries used to try out and choose settings, drawn from hotels that no test query belongs to, so that choosing never touches the test set.
_Avoid_: validation set, val, tuning set

**Dev-2 split**:
A second set of dev queries, built the same way from hotels in neither the dev split nor the test queries, scored once for a stage's final table.
_Avoid_: reserve set, second dev, val2

**Held-out hotels**:
The hotels the baselines author kept out of encoder training; their queries pick checkpoints, never report final numbers.
_Avoid_: validation set, val

**Usable query**:
A TraffickCam photo from a hotel that also has a photo from a different visit, so the right answer is never a near-duplicate from the same session.
_Avoid_: valid query

## Encoders

**Frozen encoder**:
The baselines author's hotel-trained DINOv3, used exactly as trained, with no further training by us; the gallery is always encoded with it. "Frozen" describes the encoder, never the inpainter.
_Avoid_: frozen (on its own), base model, original encoder

**Base encoder**:
The encoder a feature-space inpainting module is plugged into: the frozen encoder in stage 2, the occlusion-trained encoder in stage 3.
_Avoid_: backbone (on its own)

## Measures

**Fill harm**:
The queries that a query without a fill (black-mask in stages 1 and 2, mean-mask in stage 3) finds in its top 10 and a filled query, from any inpainter, pixel or feature, then misses.
_Avoid_: hallucination rate, invented objects

**Fill help**:
The queries a filled query finds in its top 10 that the same query without a fill misses; the mirror of fill harm.
_Avoid_: recovered queries

## Filling

**Inpainting**:
Filling an occlusion mask with guessed pixels; an **inpainter** is a model or algorithm that does it.
_Avoid_: in-painting, in-painter

**Sum**:
The normalized vector of an occluded query added to that of its filled query, searched with once, so the fill is added instead of replacing the photo. With several fills, their vectors are averaged first.
_Avoid_: blend, fusion (used for how a prompt enters an encoder), hole + fill sum

**Learned fill**:
A fill trained for one fixed encoder, so that the filled query's vector comes close to the clean query's; it does not have to look natural. It can be the same for every photo or made for each one.
_Avoid_: learned infill, encoder-aware fill, adversarial fill

## Steering

**Steering**:
Using a text prompt to change what a frozen image encoder's summary vector is about, by boosting the patches that match the prompt (SteerViT).
_Avoid_: steerable ViT (as the name of the idea), attention steering

**Prompt**:
A fixed text applied to every query and every gallery photo alike, so steered vectors stay comparable.
_Avoid_: query (a query is a photo), caption

**Generic prompt**:
A prompt naming the scene as a whole, such as "hotel room".

**Descriptive prompt**:
A prompt naming specific objects from the team's fixed object list, such as headboard, carpet or wall art.

**Mask-aware pooling**:
Building the summary vector from the visible patches only, averaging the encoder's output for each patch the occlusion mask leaves visible; a mask-based alternative to steering.
_Avoid_: steering, token masking

**Visible-token encoding**:
Removing the hidden patches before the encoder runs, so it never sees the occlusion mask's region at all; a mask-based alternative to steering. Blocking them from attention in every block and leaving them out of the average gives the same vector.
_Avoid_: token dropping, masking (on its own)

**Mask-conditioned adapter**:
A small trained add-on that gives a frozen encoder the occlusion mask as an extra input, trained so that an occluded query's vector lands near its clean query's vector. Only the query side changes; the gallery keeps the frozen encoder's vectors.
_Avoid_: mask steering, mask prompt

**Feature-space inpainting**:
Filling an occlusion mask inside the encoder instead of in the photo: a trained module predicts the features the hidden patches would have had on the clean query, from the visible patches.
_Avoid_: feature hallucination, latent inpainting

**Perfect guess**:
A test that gives the hidden patches of an occluded query the features they have on its clean query; the ceiling for feature-space inpainting. It needs the clean query, so it is never a method.
_Avoid_: oracle fill, perfect fill

**Retrieval-augmented feature inpainting**:
Feature-space inpainting that, when guessing the hidden patches, also looks at the top-ranked gallery photos from a first search with the occluded query.
_Avoid_: RAG, query expansion

**Query expansion**:
The training-free retrieval trick of averaging a query's vector with its top-ranked gallery vectors and searching again; the baseline retrieval-augmented feature inpainting must beat.
_Avoid_: re-ranking (a different step)

**Re-ranking**:
Comparing the top 100 photos of a first search with the query again, patch by patch, and putting them in a new order. It can only move photos that the first search already found.
_Avoid_: query expansion (a different step), second search

**Fill confidence**:
A weight between 0 and 1 on each guessed hidden patch saying how much it counts next to the real visible patches; 0 is mask-aware pooling, 1 is a full feature fill.
_Avoid_: discount, gate

**Multi-guess inpainting**:
Feature-space inpainting that makes several different guesses for the hidden patches instead of one average guess; how much the guesses disagree is a sign the query is uncertain.
_Avoid_: ensemble (separately trained models), sampling

**Occlusion-trained encoder**:
An encoder fine-tuned on photos with pasted occlusion masks but never given the mask itself; the control that shows whether giving a model the mask matters.
_Avoid_: augmented encoder, robust encoder

**Training silhouette**:
A person-shaped occlusion mask that Hotels-50K released for training, disjoint from the masks on its test photos.
_Avoid_: training mask (on its own), people crop

**Shape bank**:
A fixed collection of occlusion-mask shapes that masks are drawn from, such as the training silhouettes or PASCAL VOC person outlines.
_Avoid_: mask set, silhouette set

**Unseen shapes**:
Occlusion masks drawn from a shape bank that no model being compared was trained on.
_Avoid_: out-of-distribution masks, new masks

**Permanence**:
Whether an object belongs to the room itself (`fixed`), stays put across bookings but can be moved (`semi_fixed`), or is a transient guest item (`portable`); defined as in the lab's LightWeightModelSelection project.
_Avoid_: persistence, movability

**Portable object**:
A transient guest item in a query photo, such as clothes, luggage or a laptop, that can mislead retrieval because it changes between bookings.
_Avoid_: clutter (on its own), guest items

**Mosaic**:
Four photos stitched into a 2×2 grid, so that no single photo's main object dominates and a prompt has to pick one out.
_Avoid_: collage, grid image
