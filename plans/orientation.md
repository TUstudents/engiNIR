# 1.9.0: a dataset's display orientation (flips)

Status: planned 2026-12-09 from the user's request of the same day; built
2026-12-09 on branch `orientation`; released in 1.9.0 (2026-12-10). Decisions
(user, 2026-12-09):

- the orientation is a **display setting** of a dataset: the raw cube, ROI bounds and
  pixels, models and every library array stay in recorded order;
- **flips only**: flip left/right and flip top/bottom (both: 180°); no 90° rotation,
  frames stay on x and rows on y;
- **Preferences** hold the default for new datasets; each dataset keeps its own flags,
  changeable later;
- the hover readout and the axis ticks show **recorded** frame and row numbers (a
  flipped axis runs right to left or bottom to top);
- the ROI grid names its cells **as displayed**: A1 is the operator's top-left;
- **engiNIR-PRINT is supported** in the same release.

The rules of the 1.8.x work hold: every change gets a test that fails when its fault is
injected; nothing reads or computes more than it needs; contract changes come with the
code.

## Why display-only

The scan's recorded order (frames along the stage, rows across it) is what the files,
the ROI bounds, the models, the CSVs and engiNIR-PRINT's records use. The operator sees
the tray mirrored or turned. Flipping only the drawing keeps every stored object valid,
and a wrong choice costs nothing to correct: no new ids, no re-import, no refit.

## A. The dataset's orientation (library and file)

- **Fields:** `DatasetRecord.flip_frames: bool = False` (frames run right to left on
  screen) and `DatasetRecord.flip_rows: bool = False` (rows run bottom to top).
- **File:** two attributes on `/datasets/{id}`, `@flip_frames` and `@flip_rows`; a
  missing attribute reads `False`. The format stays `enginir-1.7`, as with `@label`
  in 1.6. **Checked 2026-12-09:** 1.8.8 opens a project whose dataset has the two
  attributes (its log says "Ignoring unknown field(s)"), and keeps them through a
  label edit; so older versions show such a project unflipped, and nothing breaks.
- **A label, not identity:** like `label`, mutable in place by its own writer
  (`project_store.save_dataset_orientation`), never part of the content a re-save or
  `copy_model` compares (project-schema §5: the list of labels and locations).
- **API:**
  - `Project.add_dataset(..., flip_frames=False, flip_rows=False)`;
  - `Dataset.flip_frames`, `Dataset.flip_rows` (read);
  - `Dataset.set_orientation(*, flip_frames: bool, flip_rows: bool) -> Dataset`.
- **Nothing else changes:** `spatial_bounds`, `Prediction.map`, `dmodx_map`,
  `excluded_pixels`, `roi_statistics`, CSV exports and `false_color_image` stay in
  recorded order. The docs say so wherever an image is returned.

## B. The viewer

**Choosing it.**

- **Add Dataset:** two checkboxes, "Flip left/right" and "Flip top/bottom", starting
  from Preferences. Opened from Predict, the default is the model's calibration
  datasets' orientation when they all agree, else Preferences.
- **Later:** **Project > Dataset Orientation...** (the same two checkboxes; the browser
  has no context menu, so the item sits beside Rename Dataset) →
  `ProjectState.set_dataset_orientation` → `Dataset.set_orientation`, written behind
  like a label.
- **Preferences:** "Data and paths" gets "New datasets: Flip left/right, Flip
  top/bottom", with the note "How Add Dataset starts; each dataset keeps its own".

**Drawing it: axis direction, not arrays.** Each surface inverts its axes instead of
flipping data, so mouse positions map back to recorded pixels by the plot libraries'
own transforms, and ROI drawing, selection and hover need no coordinate code.

| Surface | How |
|---|---|
| Spatial image (`FalseColorCanvas`, pyqtgraph) | `invertX(flip_frames)`, `invertY(not flip_rows)` (today always `invertY(True)`) |
| ROI outlines, grid preview, drawn ROIs | follow the view (recorded coordinates) |
| Sensor frame and spatial profile | rows linked to the image: `invertY` the same as the image |
| Prediction map, DModXPS, T²PS, interval (matplotlib) | `set_xlim`/`set_ylim` reversed after `imshow`; the home view keeps it |
| Project ROIs mosaic | each tile's small image flipped as an array (`np.flip` of the tile's RGB, cheap), and the tiles placed in their displayed order in the spatial layout |
| PNG/SVG exports (print copies) | drawn as displayed |
| CSV exports, the readout | recorded frame and row |

Datasets of one project may differ; each surface takes the shown dataset's flags. The
prediction map of a scan takes the predicted dataset's flags (payload `flip`).

**The ROI grid names cells as displayed.** `roi_grid(..., flip_frames=False,
flip_rows=False)`: the grid covers the same pixels, but cell `(row 0, column 0)`, A1,
is the displayed top-left one, i.e. the cell at the largest frames when
`flip_frames`, at the largest rows when `flip_rows`. `origin` stays the recorded
smallest corner of the grid's rectangle (the axes show recorded numbers), so a
grid's pixels do not depend on the flags, only its names and `order`. The grid
dialog passes the shown dataset's flags; Skip clicks pick cells by displayed
position. Stored ROIs keep their grid position as displayed when created.

## C. engiNIR-PRINT

PRINT's layers are scans, not project datasets, so the widgets take the flags as
arguments; PRINT keeps its choice in its template.

```python
canvas.set_image(image, flip_frames=True, flip_rows=False)      # FalseColorCanvas
canvas.show_cells(layout)                                         # drawn as displayed
maps.show_maps(..., flip_frames=True, flip_rows=False)            # PredictionMapWidget
layout = roi_grid(..., flip_frames=True, flip_rows=False)         # A1 at the operator's top-left
```

- `FalseColorCanvas.set_orientation(*, flip_frames, flip_rows)` as well, for a canvas
  whose image stays.
- `cell_hovered` and `hovered` keep giving names and recorded frame and row.
- **Optional helper:** `Model.calibration_orientation` → the flags of the model's
  calibration datasets when they all agree, else `None`, so PRINT can default its
  template to what the calibration showed. Only if PRINT wants it.

## Contract and docs

- **project-schema §5:** `flip_frames`, `flip_rows` as labels (mutable in place, not
  compared); the list of labels for `copy_model`.
- **project-dataset-attachment:** Add Dataset's flips and their default.
- **headless-workflow:** `add_dataset(flip_*)`, `Dataset.set_orientation`;
  `roi_grid(flip_*)`.
- **viewer-workspace-ui:** display orientation on every spatial surface, recorded
  coordinates in readouts and CSVs, the Preferences default, the public widgets'
  arguments.
- **roi-target:** grid names as displayed.
- **Docs:** `docs/hdf5_format.md` (two attributes),
  `docs/user_guide/viewer.rst` (Add Dataset, Orientation..., Preferences),
  `docs/user_guide/workflows.rst`, `docs/api/viewer.rst` (the widget arguments),
  `docs/viewer_architecture.md`; CHANGELOG; coverage rows.

## Tests

- **Library:** the flags are stored, read back, changed in place by
  `set_orientation` without touching any other attribute or pixel; a missing
  attribute reads `False`; a re-save and `copy_model` treat a different
  orientation as the same object. Faults: the flags compared as content, a
  missing attribute refused.
- **`roi_grid`:** with each flag, the same pixels as without; A1 at the displayed
  top-left; `order` and `skip` follow the displayed position. Fault: names not
  mirrored.
- **Canvas:** a drag on a flipped canvas stores the ROI at the same recorded
  bounds as the same drag area on an unflipped one, mirrored; the readout gives
  recorded frame and row. Fault: the drawing flipped but the mouse mapping not.
- **Sensor frame and spatial profile:** rows run the same way as the image's.
- **Prediction map:** the axes reversed per flag on every layer; the map keeps
  its place across layers (the 1.8.7 test); `show_maps(flip_*)` the same.
- **Mosaic:** tiles flipped and placed as displayed.
- **Preferences:** the default reaches Add Dataset; changing it does not change
  existing datasets.
- **Compatibility:** a project of 1.8.8 (no attributes) opens unflipped.

## Order and release

A (library and file), then `roi_grid`, then
the canvas and its linked panels, the prediction map, the mosaic, then Add Dataset,
Orientation... and Preferences, then PRINT's widget arguments. One branch
`orientation`, one PR, release 1.9.0 (a new feature in the file and the API). After the
release, a note to engiNIR-PRINT like the 1.8.8 reply.
