# 1.8.7: the prediction map in engiNIR-PRINT's window

Status: planned 2026-12-06 from engiNIR-PRINT's request of 2026-12-06 (the first run on
real layers: 2091 × 312 pixels, five tablets on Teflon, "PLS 3 LV, SNV", the template
excluding pixels above DModX 0.95). User decision 2026-12-06: with regions, (a) the
stats and the diagnostics scales are computed inside them. Built on `print-1.8.7` (2026-12-06), A, B and C with the viewer's Dim outside ROIs.

Each item is needed by the viewer's Predict workspace too, so it belongs in engiNIR (the
split rule of `plans/print-support.md`). The rules of the 1.8.5 work hold: every change
gets a test that fails when its fault is injected; nothing reads or computes more than
it needs; contract changes come with the code.

## What is there already

- **Excluded pixels in gray: the viewer has them, `show_maps` does not.** The Predict
  workspace grays the Prediction layer's pixels above the exclusion limit (Display
  "Gray excluded pixels", on by default; payload `removed_limit`, `grey_removed`,
  `viewer/_prediction.py` `update_data`). It computes the mask in the widget, from the
  DModXPS map and `prediction.dmodx_limit_at(level)`. `show_maps` passes neither, and
  a caller with arrays only cannot get the limit at another level than 0.95.
- **The exclusion rule** lives in `prediction/_rois.roi_prediction_statistics`: a
  pixel is removed when its prediction is finite and its DModXPS is strictly above
  `dmodx_limit_at(level)`; `None` resolves to `default_exclusion` (the model's own
  setting), `False` to no exclusion (`Prediction.roi_statistics`). A model without
  projection data excludes nothing (warning).
- **The jump between layers** (item C): `update_data` removes the color bar and makes a
  new one each time (`fig.colorbar(..., fraction=0.046, pad=0.04)`, which steals space
  from the map's axes), with `extend="both"` only on the Prediction layer, and a label
  that changes with the layer. `maybe_tight_layout` sees new label space and lays the
  figure out again. The map's axes move on every layer change, in the viewer too.

## A. The excluded pixels: one rule, one mask

**Library.**

```python
Prediction.excluded_pixels(exclude_dmodx: float | bool | None = None) -> np.ndarray
```

- A bool image `(frames, rows)` in the orientation of `Prediction.map`, True where a
  pixel is left out at that setting.
- `None`: the model's own setting; `False`: all False; a level in (0, 1): the pixels
  above the DModX limit at that level. A level outside (0, 1) is refused, as
  `roi_statistics` refuses it.
- No projection data: all False, with the warning `roi_statistics` gives.

Both callers use one function, `excluded_mask(y, dmodx, limit)` in `prediction/_rois.py`:
`roi_prediction_statistics` takes its `removed` from it, so the mask and the tablet
values cannot drift apart. The limit at a level comes from the same place
(`dmodx_limit_at`); `Prediction` gets the model's `limit_args` the way
`roi_prediction` already does. Cost: one comparison over the map, no read.

**Widget.**

```python
PredictionMapWidget.show_maps(..., excluded: np.ndarray | None = None)
```

- A bool image of the prediction's shape (else `ValueError`), subsampled with the
  preview step like the maps.
- Drawn on the Prediction layer as the viewer draws its excluded pixels
  (`GUIDE_COLOR`, the same gray). The Prediction interval layer is not fed by
  `show_maps`, so nothing changes there.
- The stats line adds `| excluded: N pixels (x %)`, counted on the full mask (not the
  preview), inside `regions` when they are given (item B).

The viewer's Predict workspace moves to the same path: its payload carries the mask
from `excluded_mask` instead of `removed_limit`, so the viewer and engiNIR-PRINT draw
from one rule.

**For engiNIR-PRINT:** a bool mask per layer compresses to almost nothing in `job.h5`
(gzip or Blosc; mostly False). Alternatively it can store the level and recompute
the mask from the stored DModXPS map; that would need `excluded_mask` public, and
the request asks for the mask, so it stays internal.

## B. Dim everything outside given regions

```python
PredictionMapWidget.show_maps(..., regions: Sequence[GridCell] | None = None)
```

- Pixels outside every cell are covered on every layer with the panel background at
  70 % opacity (so they show at about 30 %). One overlay image, drawn once per layer,
  of the preview's shape. Cells are inclusive frame and row ranges in the map's
  pixels; a cell outside the map is refused, as `roi_statistics` refuses it.
- **What is computed inside the regions (user decision 2026-12-06: (a)):**
  - **(a) Chosen:** the stats line, the excluded count and the counts above the
    0.95 limits are inside the regions, and say so ("inside 5 regions"). The color
    scale of the DModXPS and T²PS layers comes from the pixels inside the regions:
    on a print bed the background's DModXPS is far above a tablet's and would squeeze
    every tablet into the bottom of the scale. The Prediction layer keeps its range
    (`color_range`, or the map's range when none is given, then from the regions too).
    The hover readout is per pixel, so it is the same either way.
  - (b) Everything stays computed on all pixels, as the request allows; only the drawing
    dims. Simpler, but the diagnostics layers are hard to read on a print bed.
- **The viewer:** the Display menu gets "Dim outside ROIs" (off by default), with the
  prediction ROIs of the shown dataset as the regions. Off keeps today's map.

## C. The plot keeps its size across layers

- The color bar gets its own axes, made once with the figure (a fixed `cax` beside the
  map axes). A layer change redraws into it (`fig.colorbar(image, cax=...)`) instead of
  removing it and taking space from the map anew.
- The same `extend` on every layer (`"both"`, the arrows empty when a layer has no
  values outside its range), so the bar's length does not change.
- The layout is fitted once per payload and on a canvas resize, not on a layer change:
  `maybe_tight_layout` keyed on the payload, with label space reserved for the widest
  label of the layers. The map's axes position is then the same for every layer of
  one `show_maps` call and of one viewer prediction.

## Contract and docs

- headless-workflow: `Prediction.excluded_pixels`, with its rule shared with
  `roi_statistics`.
- viewer-workspace-ui: `show_maps(excluded=, regions=)`, what is computed inside the
  regions, the Display menu entry, and the map's fixed axes across layers.
- `docs/api/viewer.rst`, `docs/user_guide/viewer.rst`, `docs/viewer_architecture.md`
  (kept in sync); `docs/api` for `Prediction.excluded_pixels`; CHANGELOG; coverage
  rows.

## Tests

- `excluded_pixels` equals the pixels `roi_statistics` removes inside every cell, at
  `None` (a model with its own exclusion and one without), `False` and 0.9; a level of
  1.5 is refused. Fault: a mask computed with `>=` or without the finite check fails it.
- `show_maps(excluded=)` grays exactly the masked pixels of the Prediction layer and
  counts them; a mask of another shape is refused.
- `show_maps(regions=)`: the pixels outside are dimmed on every layer; the Prediction
  color range is unchanged; with (a), the stats and the DModXPS scale come from inside
  the regions. Fault: dimming inside instead of outside.
- The map axes' position (`ax.get_position()`) and the color bar's are the same for
  Prediction, DModXPS and T²PS, in `show_maps` and in the viewer. Fault: the color bar
  made per layer again.
- The viewer: "Gray excluded pixels" draws the same pixels as before (from the shared
  mask); "Dim outside ROIs" dims outside the prediction ROIs.

## Order and release

C first (smallest, and it changes the drawing code A and B add to), then A, then B. One
branch `print-1.8.7`, one PR. After the release a reply to engiNIR-PRINT like
`plans/print-1.8.6-reply.md`.
