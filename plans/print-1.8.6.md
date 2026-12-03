# 1.8.6: engiNIR-PRINT's remaining asks

Status: items 1 and 2 released in 1.8.6 (2026-12-03). Item 2 done (3d32942) and item 1 done 2026-12-02 (branch
`print-1.8.6`; the viewer menu entry left out); item 3 waits for the measurement. The public widgets (piece 4 of `plans/print-support.md`)
shipped in 1.8.1 (`plans/print-widgets.md`). engiNIR-PRINT's report on 1.8.1 lists three
asks as "later, not blocking"; the user decided 2026-12-02 to take them into 1.8.6:
`copy_model`, `false_color_image(wavelengths=)`, and the false-color image's time on a
network drive (3.6 s per layer from WSL, against 0.17 s locally). The job file as an
engiNIR group stays a 2.0 item (`plans/v2.0.md`).

The rules of the 1.8.5 work hold: each change gets a test that fails when its fault is
injected; nothing reads or writes more than it needs (projects and scans live on network
drives); contract changes come with the code.

## 1. `Project.copy_model`: a model and what it was made from, into another project

engiNIR-PRINT copies a model into its job file by following every id it finds with h5py
(its gap G17). A public copy replaces that, and the viewer can use it to hand one model to
a production line without the whole project.

```python
project.copy_model(model, path, *, rois=True) -> Model
# model: a Model, its name or its id (as the other Project methods take them)
# path: a new file (created as an enginir-1.7 project) or an existing project
# returns the copied model, in the target project
```

**What is copied.** The model run and its chain: its calibration set, input contract and
recipe, the target, the datasets of the calibration set with their reference corrections
(the ones its ROIs use, and each dataset's active one), and with `rois=True` the
calibration ROIs (pixels and reference snapshots) and their target values. Nothing else
of the source project: other models, predictions, other datasets and their ROIs stay.

**`rois=False`**, a copy that only predicts: no ROI and no target value. The calibration
set then lists ROIs the target does not hold, which the reader already allows for a
model ("its models remain usable for prediction, but it cannot be changed or refitted",
`project/_validation._check_sample_set`), so the copy opens and predicts, and refit is
refused with that message. A model's ROI pixels can be most of a project's size; a line
needs none of them. Recommended default: `rois=True` (the whole provenance, refit works),
with `rois=False` for a line.

**Identity (user decision 2026-12-02: keep ids).** Every copied object keeps its stable
id. An object already in the target with the same id is reused when its content is the
same and refused otherwise, as every writer does (schema contract, Content immutability
of stable ids), so copying a model twice, or two models of one calibration set, writes
each object once. Before anything is written, every id is checked, so a refused copy
writes nothing.

**Cheap.** The groups are copied inside HDF5 (`h5py` `copy`, the library's object copy):
compressed chunks go from file to file as they are, never decompressed into memory, and
the copy reads each object once. The content check of an object already in the target
compares attributes and array shapes and dtypes, not pixels: ids are random UUIDs, a same
id means the same origin, and stored objects never change under their id. One write
lock on the target, through the target's write queue (small edits of a window open on it
reach the file first).

**What changes in the copy.** The target's `project_meta` stays its own (a new file gets
a new `project_id`); `FileWriter` and `updated_at` as every write. A dataset's
`relative_path` is display data relative to the project file: it is recomputed for the
target's folder (empty when the data file is on another drive); `source_path` stays.

**The viewer.** Model > Copy to Project... (choose the model, choose or create the file,
"with ROIs" checked by default), as a large write behind the progress window. Optional
for 1.8.6; one menu entry over the library call.

**Contract.** headless-workflow (the operation, its parameters, identity and what a copy
without ROIs can do), project-schema (a copy keeps ids; an existing id with other content
is refused). Coverage row.

**Tests.**
- A copy into a new file opens, lists the model with the same id, predicts a scan to the
  same map as the source (bitwise), and with `rois=True` refits to the same metrics.
- `rois=False`: the copy predicts the same map; refit is refused with the stale-ROI
  message; the file holds no ROI pixels (its size is a fraction of the source's).
- Copying the same model twice, or two models of one calibration set: each object is
  written once.
- An object of the target with a copied id and other content: refused, nothing written.
- The copy reads no ROI pixels into memory (spy on the readers; fault injection: a copy
  through numpy).

## 2. `false_color_image(path, *, wavelengths=)`

For a file without wavelengths, a caller with the camera's wavelength table now picks the
bands nearest 1650, 1300 and 1050 nm itself. `wavelengths=` takes the axis instead: an
array of the file's band count, a `WavelengthTable` or a table name (as `add_dataset`
takes `wavelength_table=`). The bands are chosen as for a file with wavelengths
(`false_color_bands`). `bands=` and `wavelengths=` together are refused; a table of
another band count is refused. Docs in the function and `docs/api`; CHANGELOG.

Tests: with the Kestreleye table the image equals the one with the bands given by
index; the refusals; nothing else read.

## 3. The false-color image on a network drive (engiNIR-PRINT's G26)

**Where the time goes.** A stream file's chunks are blocks of whole frames with all bands
(the camera writes it so). Reading three bands therefore reads, and decompresses, every
chunk of the file: the same bytes as the prediction. On a local disk that is 0.17 s; over
a network drive from WSL it is 3.6 s per layer, the time to move the file. No reader can
take less from such a file: only fewer frames (dropped in 1.8.1: the image keeps every
pixel) or not reading it a second time.

**Fix: the image from the prediction's pass.** A line predicts every layer and shows its
false-color image; the prediction already reads every chunk. `Model.predict(path, *,
false_color=False)`: with `True` the runtime keeps the three bands of each raw chunk it
converts anyway (rows × frames × 3 float32: 2 MB for a 2100 × 312 layer) and stretches
them at the end, as `false_color_image` does; `prediction.false_color_image` holds the
result. One read of the file for both. `false_color_image(path)` stays for a scan that is
not predicted. Same bands, same stretch: one function for both (`stretch_rgb`).

**First, measure.** Before the fix, a benchmark (`benchmarks/`, `ENGINIR_PERF=1`) times
the image and the prediction of one layer, each alone and the two in a row, locally and
on a network path: open, chunk reads, decompression. It confirms that the second read is
the cost (and not, e.g., HDF5's open over the network, which the block cache of 1.8.3
already shortened for projects but not for scans). Needs the user's network drive or the
Kestreleye PC; engiNIR-PRINT records the result in its G26.

**Contract.** prediction-runtime (the optional image of a prediction, from the same raw
chunks, before the reference correction). Tests: the image from `predict(...,
false_color=True)` equals `false_color_image(path)` (bitwise); the file is read once
(count the chunk reads; fault injection: a second pass).

## Order and release

1, 2 and 3 are independent; 2 is the smallest. Order: 2, 1, then 3 after the measurement.
One branch, `print-1.8.6`; one PR per item if a diff grows past what one review can read.
After the release, a reply to engiNIR-PRINT like `plans/print-1.8.1-reply.md`: the new
calls, `enginir>=1.8.6`, and that its G17 h5py copy and its nearest-band step can go.

## Not in 1.8.6

- The `/print` job file as an engiNIR group (2.0).
- Automatic grid placement (engiNIR-PRINT's G12; image recognition).
- Opening scans without HDF5 file locking (only if the Kestreleye PC shows a problem).
