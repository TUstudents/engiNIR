# 1.8.5: the rest of the review of 2026-11-29

Status: planned 2026-12-01. Phase A done 2026-12-01 (branch `review-1.8.5`); B and C
open. 1.8.4 fixed the top seven findings. This plan covers
the remaining findings that are real. Each fix gets a test that fails when its
fault is injected (AGENTS.md). One branch, `review-1.8.5`; one PR per phase if
the diff grows past what one review can read.

All four findings that were not re-checked before 1.8.4 turned out to be real
(checked in the code 2026-12-01; see phase B).

## Phase A: data that is stored wrong or read wrong (library)

1. **Arrays of 16 values or fewer** (`MAX_ATTRIBUTE_VECTOR`). The writer stores
   them as attributes, but some readers and updaters expect a dataset:
   - Set Wavelengths refuses datasets of 16 bands or fewer
     (`project_store.py`, the wavelength update near `target["wavelengths"]`);
   - `Prediction.map` raises `KeyError` for a prediction of 16 pixels or
     fewer saved through `Project.save_prediction_run`.

   Fix: one helper that reads a vector stored either way (the migrator's
   `x_mean` fix in 1.8.4 is the third case), and one that replaces it either
   way. Tests on both sides of the threshold: 12 and 24 bands, 8 and 72 pixels.
2. **The reader accepts incomplete objects** that fail later when used:
   - a prediction without `y_pred`;
   - an ROI with embedded references but no `reference_spectra`;
   - an MSC model without its `msc` state;
   - a model whose projection does not match its bands (`check_file`
     accepts it, `predict` fails);
   - a non-numeric `pixel_rmsee`, which aborts the prediction while it
     builds the optional uncertainty output.

   Fix: refuse each one when the project is opened, with a
   `ProjectRelationshipError` (or `EnginirIOError`) that names the object.
   The exception is `pixel_rmsee`: it is optional, so drop the intervals with a
   warning and keep the point predictions. Contract: project-schema, required
   members; add rows to `coverage.md`.
3. **ROI bounds that disagree with the stored pixel count** are saved and opened,
   then fail when the band image is reshaped. Fix: check
   `(y1-y0)*(x1-x0) == n_pixels` (with the dataset's binning) in the ROI model's
   validation.
4. **`make_roi` with a per-band reference `(bands,)`** slices the wrong axis
   (`_workflow.py`, `make_roi`). Fix: slice the spatial axis only when the
   reference has one.
5. **`reload()` keeps the old resolved data-file path** after another handle has
   used Locate. Fix: clear the resolved-path cache in `reload()` and in
   `update_from`.
6. **Refit after Set Wavelengths:** a model fitted on band numbers cannot be
   refitted once the dataset has wavelengths. Fix: refit selects bands by index
   when the run's axis was band numbers (or by the run's stored axis), and
   reports the axis change as a warning (as prediction does, G18).
7. **Retired model through a stale handle:** `check_file` and `predict` read
   the retired flag from the file (one attribute) before they run, so a model
   retired by another handle is refused. Done: in the same read as the model's
   arrays, no extra open. The rename part needs no fix: in the stale handle
   the model never left the active list (a handle is a snapshot until
   `reload()`).
8. **The ROI iterator holds the read lock while suspended.** Done
   differently: one open per ROI costs a file open each on a network drive, so
   it reads batches of up to 64 MB (one open for a usual project) and yields
   with the file closed. This removes the deadlock with a queued writer.
9. **Small items:**
   - The Linux mount parser garbles non-ASCII paths (`/mnt/Größe`), and that
     decides the network-drive cache and backup policy. Fix: decode the octal
     escapes in `/proc/self/mountinfo` as bytes, then as UTF-8.
   - Migration renames a sample called `precalibrated_import`. Fix: rewrite
     enum attributes only.
   - The staged prediction writer finalizes an incomplete map. Only
     `enginir.io` callers can do this; engiNIR's own path checks the row
     count. Fix: compare the rows written with the rows expected in
     `finalize`.

## Phase B: viewer

1. **Two windows on one project after a large write** (compaction, ROI or
   model save). Window B's small edit arrives while A is writing. When A's
   write ends, A mirrors its stale project and pushes it to B
   (`ProjectState._written` → `_take_objects_of`). The reread A needed comes
   only later, by timer, and B now shows the stale value. Fix: in
   `write_in_background.finished`, when `_reread_needed`, reload A's project
   before `_written()` pushes it. Test: two `ProjectState`s, an edit in B
   during A's write, both show the new value at the end.
2. **The write-progress window blocks every window**
   (`_write_progress.py`, an application-wide event filter). Fix: block input
   only for widgets whose `window()` is the writing window (or one of its
   dialogs). Test: a click in a second window is delivered while the first
   window writes.
3. **The Add Dataset preview** plots a reference file of another band count
   and raises `ValueError` (`_data_files.py`, `check_references`). Fix: compare
   the band counts and show "has N bands, the file has M" as an invalid
   reference (OK disabled); likewise for shared references.
4. **Model checks overstate the ROIs that can be predicted.**
   `predict.rois_ready` counts every prediction ROI, but `roi_prediction`
   refuses some (another source format, a missing correction). Fix: keep
   `prediction.refused` in the `_OUTSIDE` cache, count only the ROIs that can
   be predicted, and add an attention check `predict.rois_refused` that names
   the refused ROIs and their reasons.
5. **`open_viewer(path, project)` with a binned dataset** loads the file
   unbinned, then reports a shape mismatch and can attach that cube. Fix: read
   the project first, look up the registered dataset of `path`, and load the
   file with its binning, as the window's Open does.
6. **The calibration range follows live target edits.** Fix: take the range
   from the run's stored calibration values, not from current assignments.
7. **Duplicate labels in the dataset and model pickers.** Fix: the dialogs
   return ids. Two equal labels get the file name (dataset) or the fit date
   (model) added.
8. **Small items:**
   - ENVI files without wavelengths get band numbers, as in the headless
     import, and prediction preflight accepts the unchanged file;
   - `[]` or `null` in the theme settings falls back to the defaults;
   - the prediction progress bar is determinate when totals are known;
   - a grid name pattern such as `{row.x}` is an input error, not an
     `AttributeError`.

## Phase C: numerical APIs

1. **`cross_validate` with a splitter whose test sets do not cover every
   sample exactly once** (`ShuffleSplit`): refuse with a message that names the
   rule, or collect predictions per test index. Recommended: refuse. The
   contract's metrics assume a partition; this is a public API change, so
   note it in the CHANGELOG.
2. **Kennard–Stone with identical spectra** returns `[0, 0]`. Fix: exclude the
   diagonal from the first pair and never select an index twice. With all
   distances zero, take the first `n` indices in order.
3. **T² counts** require T² and DModX to be finite together. Fix: give each
   statistic its own denominator.
4. **The F-test guard uses RMSECV²** where the contract says PRESS. Fix: use
   PRESS. The result changes only when RMSECV is around 1e-5. Test with the
   review's numbers.
5. **Band-range text** rounds endpoints to 6 significant digits and does not
   parse negative exponents. Fix: write with `repr` precision (shortest
   round-trip) and accept `1e-08-5e-08`.

## Not planned (intended, irrelevant in practice, or for 1.9)

- **SIMCA `uint64` labels above 2⁶³:** document it; the rejection value needs a
  signed type.
- **ENVI false-color reads the whole cube:** a performance item for 1.9 (read
  three bands per frame block).
- **Pasting a trailing blank row:** this is intended (spreadsheets end a column
  with a newline).

## Order and release

Do A, then B, then C, each with its tests. Run all four gates per phase. Write
the CHANGELOG entries under Unreleased. Contract changes: project-schema
(required members, A2) and possibly validation (C1). Update `coverage.md` with
each contract change. Release 1.8.5 when A and B are done. C can follow in the
same release if it is ready.
