# Credits for the stage-0 example figures

The photos behind `fig6_example.png` and `hidden_tile_example.png` come from the COCO 2017 validation set
(`val2017`). COCO records a licence per image, and these four are licence id 4, "Attribution License" (CC BY 2.0).
For each one, the licence, title and author were checked on the live Flickr photo page on 2026-12-20.

Each photo is licensed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
For all four: *Resized, padded, tiled and overlaid with attention maps.*

| Mosaic tile | COCO id | Title | Author (Flickr) | Photo page | Licence |
|---|---|---|---|---|---|
| top-left (dog) | 331075 | "Beach Dog" | [Eric Sonstroem](https://www.flickr.com/photos/sonstroem/) | <https://www.flickr.com/photos/sonstroem/9178299324/> | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| top-right (cat) | 163155 | "The cat next door" | [Pierre-Selim](https://www.flickr.com/photos/pierre-selim/) | <https://www.flickr.com/photos/pierre-selim/6277328008/> | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| bottom-left (bird) | 56545 | "Rainforest bird" | [Princess Ruto](https://www.flickr.com/photos/36302473@N03/) | <https://www.flickr.com/photos/36302473@N03/9470927378/> | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| bottom-right (train) | 508482 | "METZ " still "" | [hakzelf](https://www.flickr.com/photos/87079797@N02/) | <https://www.flickr.com/photos/87079797@N02/7987831442/> | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |

Changes made to each photo: *Resized, padded, tiled and overlaid with attention maps.* The photos were
centre-padded with black to a square, resized to 168 px, tiled 2 × 2, and in places overlaid with heatmaps,
outlines, or a flat colour or hatched block over one tile.

## Captions

**`fig6_example.png`.** Example photos run through the same code as stage 0, not the PASCAL VOC photos that were
scored. Four CC BY photos are tiled as a 2 × 2 mosaic (each centre-padded to a square and resized to 168 px).
Each column prompts one class. Top row: the mosaic with that class's outline (patches at least 50% the class).
Middle row: final-block [CLS] attention of plain DINOv2 (the same map for every column). Bottom row: the same
attention for SteerViT prompted with the class name. "PR-AUC" is average precision of the heatmap against the
outlined patches, for this one mosaic only; it is an illustration, not a result.

**`hidden_tile_example.png`.** Example photos run through the same code as stage 0, not the PASCAL VOC photos that
were scored. The top-right tile of the mosaic is hidden four ways: filled black, filled white, filled with the
mean colour, and dropped before the encoder (visible-token encoding; the hatched block marks the dropped
patches). Each title gives the cosine between the [CLS] vector of that version and the clean mosaic's, for this
one mosaic only; the stage-0 numbers averaged over the VOC mosaics are in `notes/results/steervit-stage0.md`.

## Reproducing

`experiments/steervit_stage0/readme_figures.py` makes both figures from the four COCO ids above, using the stage-0
code (`common.py`, `mosaic_fig6.py`, `visible_tokens.py`). It needs `COCO_DIR` (a COCO 2017 folder with `val2017/`
and `annotations/instances_val2017.json`) set in the environment or in `data/paths.env`.
