# 1.8.5: the rest of the review of 2026-11-29

Status: planned 2026-12-01. Phases A and B done 2026-12-01 (branch `review-1.8.5`);
C open. 1.8.4 fixed the top seven findings. This plan covers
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

Checked in the code 2026-12-01. The rule from phase A holds here too: no fix adds a read of
the project or of a data file where an id, a shape, a header or a cached value settles it,
and every cache is keyed by what cannot change under it (an id, or a path with its
modification time and size).

1. **Two windows on one project after a large write** (compaction, ROI or
   model save). Window A writes in the background. Meanwhile B makes a small
   edit, and B's `_written` calls `A._take_objects_of(B)`, which only sets
   `_reread_needed` because A is writing. When A's write ends,
   `write_in_background.finished` calls `A._written()`. That mirrors A's
   project, which lacks B's edit, and pushes it to B through
   `B._take_objects_of(A)` → `B.project.update_from(A.project)`. B then shows
   the old value. A reads the file again only later, by timer.
   - Fix: in `finished`, when `_reread_needed`, call `self.project.reload()`
     (then clear the flag) before `_written()`. A then holds both writes, and
     what it pushes to B is the file's state.
   - Cost: one read of the project's objects (block cache, about 50 reads),
     only when another window wrote during a large write; otherwise nothing
     changes. Merging the two workspaces instead would need a three-way
     merge (deleted objects), which is not worth it for a rare case.
   - Test: two `ProjectState`s on one file. B sets a value while A's large
     write is held on an event. Release it; A, B and `Project.open` all show
     the new value. Fault-injected: without the reload, B shows the old value.
2. **The write-progress window blocks every window.** The filter in
   `_write_progress.py` is application-wide and swallows input for every
   widget that is not part of its dialog.
   - Fix: swallow an input event only when its widget's `window()` is the
     writing window or a dialog whose parent chain leads to it; Close stays
     ignored for the writing window only.
   - Cost: one parent walk per input event while a write runs, as now.
   - Test (offscreen): a click on a button of a second window reaches it
     while the first window writes; a click in the writing window does not.
     Fault-injected: the old filter.
3. **The Add Dataset preview raises on a reference with a different band
   count.** `check_references` plots the reference's mean against the file's
   wavelengths outside its `try`, so a reference file of another band count
   raises `ValueError` from matplotlib. The same applies to shared references.
   - Fix: compare the reference's band count with `self._header.n_bands`
     before plotting, and show "dark.h5 has 100 bands, the file has 176" as an
     invalid reference (OK disabled).
   - Cost: for a reference file, read its header first (no pixels) and
     refuse before loading it. Also cache the loaded reference and its mean
     per `(path, mtime_ns, size)`, so switching the choice back and forth
     does not read the file again (today every `check_references` reloads
     it).
   - Test: a reference file of another band count shows the message, OK is
     disabled and nothing raises; fault-injected: no band check.
4. **Model checks overstate the ROIs that can be predicted.**
   `predict.rois_ready` counts every prediction ROI, although `roi_prediction`
   refuses some (another source format, a missing correction) and lists them
   in `RoiPrediction.refused` with reasons.
   - Fix: keep the refused ROIs and their reasons in the `_OUTSIDE` cache
     entry next to the outside ones (the prediction is already run there).
     `predict.rois_ready` counts only the others. A new attention check,
     `predict.rois_refused`, names the refused ROIs, gives the first reason
     and offers "Go to ROI".
   - Cost: none extra. The cache is filled by the same prediction, and its
     key (project file, model id, ROI id) stays valid: pixels and models never
     change under their ids.
   - Test: a project with one prediction ROI of a format the model refuses;
     the ready check names one ROI fewer and the refused check names it.
     Fault-injected: the old count.
5. **`open_viewer(path, project)` with a binned dataset** loads the file
   unbinned, reports a shape mismatch and can attach that cube.
   - Fix: read the project's metadata first (`load_project_store`, which the
     attach step reads anyway), find the registered dataset of `path`
     (`is_data_file_of`), load the file with that dataset's binning, and pass
     the same store to the attach step, which does not read it again.
   - Cost: less than now: one project read instead of two, and the cube is
     read binned. Unbinned it is k² times larger in memory, and it was read
     only to be refused.
   - Test: `open_viewer(scan, project)` for a dataset registered with binning
     2 shows the binned cube with no mismatch dialog. Fault-injected: the old
     order.
6. **The calibration range follows live target edits.**
   `PredictionView._map_extras` takes the colour range from the current
   target values of the model's calibration set, so editing a value to 75
   changes the range of a model fitted on 1–6.
   - Fix: take the range from the model's stored `cv_outputs/y_true_roi`
     (the values it was fitted on).
   - Cost: up to 16 ROIs it is an attribute already in memory; above, one
     small dataset read (a float per ROI), cached per model run id for the
     process, as `_guidance._OUTSIDE` is (a model never changes under its
     id). A model fitted in this session has it in memory.
   - Test: fit on 1–6, then set one value to 75; the map's range stays 1–6.
     Fault-injected: the live values.
7. **Duplicate labels in the pickers.** Four `QInputDialog.getItem` pickers
   (Add ROIs dataset, model choice, Remove dataset, Name dataset) return the
   chosen text and take the first id with that label. Two datasets labelled
   alike by hand, or two models of one name (from two handles), make the
   second unreachable, and Remove dataset can then remove the wrong one.
   - Fix: one helper, `_choose_id(title, prompt, ids, labels, current)`. It
     makes repeated labels unique: datasets get their file name, models
     their fit date, then " (2)", " (3)" if still equal. It returns the id at
     the chosen index. The four pickers use it.
   - Cost: none (labels come from the mirror).
   - Test: two datasets with one label; choosing the second removes the
     second. Fault-injected: `labels.index`.
8. **Small items:**
   - **ENVI files without wavelengths.** The reader returns an empty axis
     (`_wavelengths_in_nm`), while registration stores band numbers, so the
     preflight refuses the unchanged file and the viewer and false colour
     fail on the empty axis. Fix: return `np.arange(bands)` with
     `x_units="band_index"` and a warning, as the HDF5 reader does. Test: an
     ENVI file without `wavelength` registers, opens in the viewer, and
     `check_file` accepts it unchanged. No extra read: the header is read
     anyway.
   - **Theme settings that are valid JSON but not an object** (`[]`,
     `null`) crash `_theme._load_preference` on `.get`. Fix: anything but a
     dict means the default. Test: both values.
   - **The prediction progress bar is busy even when totals are known.**
     `_on_prediction_progress` calls `set_busy`. Fix: call
     `BusyStatusWidget.set_progress` with the event's completed and total
     (it already handles both modes). Test: an event 3/10 gives a bar at
     3 of 10.
   - **A grid name pattern such as `{row.x}`** raises `AttributeError`
     (`{column:x}` with a string gives `ValueError`, already caught). Fix:
     catch `AttributeError` and `TypeError` with the others in the pattern
     check, so the dialog shows "not valid". Test: `{row.x}` and
     `{column!z}`.

Docs: `docs/user_guide/viewer.rst`, `docs/api/viewer.rst` and
`docs/viewer_architecture.md` for items 2, 4 and 7, which users see (keep
the three in sync, AGENTS.md); the guidance check `predict.rois_refused` in
the guidance docs. The viewer-workspace-ui contract gets the narrower
progress-window rule (2) and the unique picker labels (7); coverage rows for
each.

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
