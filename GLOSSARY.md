# Occluded Retrieval

Image retrieval when part of the query photo is hidden, and whether inpainting or a steered encoder recovers the lost accuracy.

## Queries

**Query**:
A photo searched against the gallery to find photos of the same hotel.
_Avoid_: probe, test image

**Gallery**:
The set of photos a query is ranked against.
_Avoid_: database, index

**Occlusion mask**:
The region of a query photo that is hidden, given as a person-shaped silhouette from MS-COCO that comes with the dataset.
_Avoid_: mask (on its own), hole, censored region

**Occlusion level**:
How much of the photo an occlusion mask hides, as the dataset labels it: `low`, `medium` or `high`.
_Avoid_: large, small, mask size

**Occluded query**:
A query photo with its occlusion mask applied, before any fill or steering.
_Avoid_: masked query, censored query

**Black-mask query**:
An occluded query with the hidden region set to black; the floor baseline.
_Avoid_: black fill, masked photo, masked_black

**Filled query**:
An occluded query after an inpainter has filled the hidden region.
_Avoid_: inpainted photo, restored photo

**Clean query**:
The original, unoccluded query photo; the ceiling baseline, the most any fill can reach under a given encoder.
_Avoid_: clean photo, uncensored photo, original

## Filling

**Inpainting**:
Filling an occlusion mask with guessed pixels; an **inpainter** is a model or algorithm that does it.
_Avoid_: in-painting, in-painter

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
Using the occlusion mask inside the encoder to leave out or down-weight hidden patches; the mask-based alternative to steering.
_Avoid_: steering, token masking

**Mosaic**:
Four photos stitched into a 2×2 grid, so that no single photo's main object dominates and a prompt has to pick one out.
_Avoid_: collage, grid image
