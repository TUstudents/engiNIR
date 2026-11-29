# The viewer on a network drive (1.8.2)

Status: planned 2026-11-27; P0-P7 done 2026-11-29 (branch `network-speed`), released in 1.8.2;
P8 done 2026-11-29 (branch `roi-block-reads`), from the user's 1.8.2 log. Follow-up: `plans/project-io.md`. From the user's report of 2026-11-26
(1.8.1 on Windows, project and scans on the network drive `Z:`): Add Dataset
takes long before the scan is shown, new ROIs stay gray for about half a
minute, the Model step is slow at first and later too, and editing values in
the ROI table stutters.

## What was measured

A harness (offscreen viewer; 3 scans of 700 x 312 x 176 uint16, Blosc; 96 ROIs
of 40 x 40; one PLS model) counted the real file opens per action, the bytes
read and the longest UI freeze, on local disk and on `/mnt/c` (slow per-call
I/O, a stand-in for a share). The user's log of 2026-11-26 gave the times on
`Z:`.

| Action | Opens (UI / background) | `/mnt/c` | User's log on `Z:` |
|---|---|---|---|
| Show a dataset (230 MB scan) | 1 / 0 | 0.9 s | 35-38 s, each time it is shown |
| Store an ROI grid (32 ROIs; user: 5) | 32 / 288 | UI frozen 1.8 s, background 7.7 s | 5.8 s per ROI, UI thread (29 s per grid) |
| Sample label or ROI job edit | 1 / 256 | 5.8 s background | 1-4 s per ROI in the background |
| Add Dataset | 5 / 512 | 11.6 s background | (behind the scan read) |
| Value edit, or any step switch | 4-5 / 0 per model | 0.2-0.3 s UI | stutters |
| Saving a fitted model | | | 6-11 s |

Not the cause: the lazy library loading of 1.7.6. After the warm-up no step
imports a module (measured for Data, ROIs, Model, Predict, Values); the user's
warm-up had ended two minutes before the project was created. No lock
contention between a background job and a UI write (0.02 s measured), except
for the one-call scan read below.

## Causes

1. **A scan is read in one h5py call** (`hdf5_io._read_frames`:
   `dataset[()]`). h5py runs every call under one process-wide lock, so for
   the whole read (35 s on the user's share) every h5py call on the UI thread
   waits: a value save in the log was written 52 s after the one before, 3 ms
   before the scan load ended. Measured on `/mnt/c`: a tiny read on another
   thread waited the full 1.06 s of a whole-cube read.
2. **The verdict and the checks read each model's diagnostics on the UI
   thread, again and again.** `Model._changed_values` reads `cv_outputs` and the
   whole `diagnostics` group (per-pixel scores, T², DModX: 2.6 MB in the
   harness, 13 MB stored for the user's 4 models) to compare two small arrays.
   It runs for every checks refresh (each value, ROI, target or model change),
   once per model for the Models panel, and 4-5 times per step switch for the
   verdict line (`_update_verdict_row`). Since 1.6.0 (2026-11-16).
3. **The Project ROIs tab recomputes the spectra summary of every ROI** after
   any ROI or dataset change, including sample labels, jobs and new datasets
   (twice), though stored spectra never change; 2 file opens and all pixels per
   ROI (`roi_spectrum_summaries`). The tile loader opens the file once per ROI.
4. **Small HDF5 chunks.** Arrays are written with a compression filter and no
   chunk shape, so h5py picks about 27 KB chunks: 1238 pixels x 11 bands for
   ROI spectra, 256 chunks per ROI (user's project: 15 ROIs, 52 MB stored);
   8236 x 1 for model scores. That looked like the reason for 5.8 s per ROI,
   but the laptop's run disproved it: 1 MB chunks write no faster (2.72 s against
   3.09 s); the connection's 1.6 MB/s is the limit. `save_rois` also opens the
   file twice per ROI, on the UI thread, so the window waits for every write.
5. **UI work per edit, independent of the drive (0.3 s locally):** the ROI table
   reloads 3 times, `data_file_labels` is recomputed about 500 times (once per
   cell), `value_colormap()` is rebuilt for every tile outline, and the means
   plot is drawn again.
6. **Log noise read as errors:** the Fit form's readiness probe calls
   `plan_sample_set`, which logs `ERROR No selected ROI has a value for target
   ...` and, after every value edit, `WARNING Skipping N ROI(s) without a value
   ...` with every id. Nothing failed.

## Phases

Each phase ends with the four gates and a harness run; numbers go into the
"Results" section below.

### P0. Measurement on the user's computer

The share in the log delivers about 6 MB/s; from this computer it delivers
229 MB in 1.4 s, so the speeds differ by machine. Add
`benchmarks/io_check.py` (no viewer, no Qt): for a given scan and a copy of a
project on the share, time reading the scan in one call and in blocks,
writing one ROI and reading one model's diagnostics. The user runs it on the
laptop with the installed Python before P1 and after P4.

### P1. Read scans in blocks (cause 1) - done 2026-11-29

- `hdf5_io._read_frames` (whole file or a frame slice, any step) fills one
  preallocated array in blocks of about 2 MB uncompressed (`_BLOCK_BYTES`),
  in whole chunks along the frame axis (19 frames of the Kestreleye scan).
  Sized by bytes, not frames: on the laptop's 1.1 MB/s, 256 frames (about
  14 MB stored) would still hold the lock for about 12 s; 2 MB is about 1 s.
  Same result, same dtype, one copy.
- `load_hdf5(..., progress=)` and `load_spectra(..., progress=)` report
  `(frames_read, total)` per block (`load_spectra` passes it to block readers
  only: HDF5). The viewer's data file job shows "Loading dataset: name (40 %)"
  in the status bar through `LoadingProgressRelay`.
- Tests: `test_io.py::test_a_scan_is_read_in_blocks_of_whole_chunks_with_its_progress`
  (several reads of at most one block, whole chunks; full, stepped and
  reversed selections equal NumPy's; progress up to the total; a CSV reports
  none) and `test_window.py::test_a_loading_dataset_shows_how_much_of_it_is_read`.
  Faults injected, each caught: one call; blocks not aligned to chunks;
  `load_spectra` not passing progress; progress passed to every reader; the
  viewer not passing progress.
- Also fixed: `test_bands.py::test_the_range_dialog_turns_regions_into_ranges`
  took `qtbot=None` instead of `qapp` and aborted when run alone.

### P2. A model's checks read its CV outputs, once (cause 2) - done 2026-11-29

- `Model._stored_cv_outputs()` reads a model run's `cv_outputs` (per-ROI
  vectors) once per session and keeps them on the `Project`
  (`Project._cv_outputs`, by model run id; a stored run never changes and
  retiring deletes per-pixel diagnostics only, so nothing invalidates an
  entry). `_changed_values` (checks, verdicts, `Model.refit`) and
  `_guidance._diagnostics` both use it, so `cv_outputs` is read once, not once
  per user; the other stored results the checks need (component curve, a few
  per-ROI diagnostics) were already read once through `_guidance._STORED`.
- The Model page keeps the model results it read across ROI and sample-set
  changes (`_invalidate_diagnostics_payload` rebuilds only the payload); a
  model change (new, renamed, retired) still reads them again.
- Tests: `test_guidance.py::test_the_checks_read_each_models_values_once_and_never_its_pixel_diagnostics`
  and `test_modeling_view.py::test_an_roi_edit_does_not_read_the_shown_models_results_again`.
  Faults injected, each caught: no cache; reading the whole diagnostics;
  `_guidance` reading `cv_outputs` itself; an ROI change dropping the Model
  page's results; a model change keeping them.

### P3. Summaries and tiles only for new ROIs (cause 3) - done 2026-11-29

- `ProjectRoisView` keeps each ROI's summary (or why it has none) for the
  session under (ROI id, signal unit, recipe, reference correction id,
  wavelength axis) and computes only the missing ones; a sample label, job or
  dataset change reads nothing. With MSC or EMSC (`recipe.requires_fitting`)
  all shown ROIs are read and nothing is kept, as before.
- `roi_spectrum_summaries` reads in batches of about 4 MB of stored spectra
  (`_READ_BATCH_BYTES`), one open for the spectra and one for the reference
  snapshots per batch (1.8.1: two per ROI). The tile loader reads per band
  triple in batches of the same size (`_TILE_BATCH_BYTES`), one open each.
  A 7 MB ROI of the laptop's project is read alone, so an edit waits for one
  ROI read at most (P7); small ROIs are read together.
- Tests: `test_project_rois.py::test_the_summaries_read_small_rois_together_and_give_the_same_spectra`
  and `::test_the_tab_reads_only_rois_it_has_not_summarized_yet` (opening:
  one summary call and one tile read; a label or job change: none; a new ROI:
  only it; MSC: all, and all again for a new ROI). Faults injected, each
  caught: no cache; MSC ignored; tiles one per ROI; summaries one per ROI.

### P4. Large writes in a job behind a progress window (cause 4) - done 2026-11-29

The laptop's run (Results, P0) showed the chunk size does not matter there:
writing one 7 MB ROI took 2.72 s with h5py's chunks and 3.09 s with 1 MB
chunks. Writes are limited by the connection (about 1.6 MB/s), so no layout
makes a 5-ROI grid or a model save fast; what changed is that the window
waits for them. The chunk change is dropped. One open per grid is dropped
too: storing an ROI opens the file once (the "two opens per ROI" of the first
measurement counted h5py's `File` wrappers), so a grid in one open would
save about 70 ms per ROI of 3-4 s (2 %).

Decided 2026-11-29: the large writes run in a background job behind a
modal progress window.

- `ProjectState.write_in_background(window=, text=, write=, on_done=,
  on_error=)`: `write` calls the usual ProjectState writers (and so
  `Project.save_*`) in a job. In that thread their `_written()` and change
  signals (through `_emit`) are kept and replayed once on the UI thread when
  the write ends, also after a failure, so no widget reacts and the mirror is
  never updated from the worker; then `write_finished`, then `on_done` or
  `on_error`. `writing` is set meanwhile; a second large write is refused.
  A write that ends after its window closed calls nothing of the window.
- `_write_progress.WriteProgress`: an application event filter swallows input
  (mouse, keys, wheel, shortcuts, context menu, drop) except to the progress
  window, and refuses closing the window; the progress window (no Cancel)
  appears after 0.4 s, so a fast local write shows none.
- Callers: storing a grid (`EDAView.open_roi_grid_dialog`), a drawn ROI
  (`EDAView.on_training_roi_selected`; its value is assigned after the
  write), saving a fitted model (`ModelingView._on_fit_model_success`),
  Compact Project (`HSIViewer.compact_project`, which returns whether it
  started).
- Held back while writing: `HSIViewer.refresh_checks` (runs at
  `write_finished`), `ProjectRoisView.rebuild`, `_load_next_tiles` and
  `_compute_spectra` (resume at `write_finished`). Other triggers need input
  (step switches, edits) or the deferred signals.
- Small edits stay on the UI thread.
- Viewer contract: new part "Large writes"; coverage row.
- Tests: `tests/test_large_writes.py` (a drawn ROI written in a job; no input,
  no close, no checks or Project ROIs read, no second write meanwhile; the
  progress window; the signals once afterwards with the mirror on the UI
  thread; a failed write says why and leaves the window usable). Faults
  injected, each caught: the write on the UI thread; input not blocked;
  signals not deferred; the mirror not deferred; checks not held back; the
  window closable; `writing` left set after a failure. Tests that store ROIs
  through the viewer wait for the write (`tests/_qt.wait_for_writes`).

### P5. Less UI work per edit (cause 5) - done 2026-11-29

- The ROI table's filter setters reload only when the filter changed (every
  edit refreshes the filter choices, which set the same filters again):
  one reload per edit instead of three.
- `ProjectState.data_file_full_labels` is computed in `_sync` with the short
  labels (`data_file_full_label` asked it per table cell: about 500 times
  per edit).
- `_value_color` takes the color map; `_color_outlines` and the print
  rendering build it once per recoloring instead of once per tile. The public
  `value_colormap()` still returns a new map (callers may change theirs).
- The Project ROIs means plot redraws only when its values (of the target
  shown), summaries (`_summaries_version`), prediction ROIs, signal label,
  message or names changed; the pixel plot only when the selection, its
  summary or the signal label changed. A hidden tab draws when it is shown.
- Tests: `test_roi_table.py::test_one_value_edit_reloads_the_table_once_and_labels_its_files_once`,
  `test_project_rois.py::test_the_plots_redraw_only_when_what_they_show_changed`.
  Faults injected, each caught: the filters always reload; the full labels
  per cell; the color map per tile; the means plot always redrawn; the
  pixel plot always redrawn; a hidden tab draws; a hidden tab never draws
  once shown.

### P6. No false errors in the log (cause 6) - done 2026-11-29

- The selection rules of `plan_sample_set` moved into `_plan_sample_set`,
  which returns the sample set (with the ROIs left out for lack of a value)
  or the reason there is none, and logs nothing. `plan_sample_set` (and so
  `resolve_sample_set` and `build_sample_set`) logs and raises as before.
- New shared rule `enginir._workflow.preview_sample_set(rois=,
  target_assignments=, target_id=, target_name=)`: the sample set a fit would
  use, or the reason as text, logging nothing. The Fit page's readiness
  (`ModelingView.fit_readiness`) uses it. Not a raise without logging: the
  log-before-raising rule stays for every raise.
- Tests: `test_workflow.py::test_previewing_the_sample_set_logs_nothing_and_says_what_a_fit_would_refuse`
  (same words as the refusal of a fit; a fit still logs the skipped ROIs) and
  `test_modeling_view.py::test_asking_whether_a_fit_is_possible_logs_nothing`.
  Faults injected, each caught: the preview logs; the viewer asks
  `resolve_sample_set` again; a fit no longer logs the skipped ROIs.

### P7. A write while a background job reads fails (found 2026-11-29) - done 2026-11-29

HDF5 refuses to open a file for writing while the same process has it open
read-only: `OSError: Unable to synchronously open file (file is already open
for read-only)`. The Project ROIs tiles and spectra jobs and the
prediction-ROI checks job open the project read-only, so a value, sample
label or ROI job edited at that moment was not stored ("Target values not
stored: ..." in the log and on screen). Found by a P2 test that edited right
after the Model step was shown (it failed once in the full suite too); a
timing race, likely on the laptop, where the background reads keep the file
open for about 30 s after each ROI change. Not seen in the user's log of
2026-11-26.

- `enginir/io/_file_access.py`: one readers-writer lock per file in the
  process (`reading(path)`, `writing(path)`; paths compared after `abspath`
  and `normcase`, no network round trip). Reads share it; a write waits for
  the reads open now, and new reads of other threads wait behind a waiting
  write (no starvation); the writing thread may read and write inside its
  write; a thread that reads and asks to write gets a `RuntimeError` at once
  instead of a deadlock. A wait over 0.5 s is logged.
- Every project open goes through it: `project_store._open_project` (read
  and write), the direct reads (`load_roi_spectra_batch`,
  `load_roi_spectra_matrix`, `load_roi_spectra_dtypes`, now `_read_file`),
  `create_project`, `compact_project` (the write held for the whole rewrite
  and the replace), `_migrate` and `_guidance._diagnostics`. Not the welcome
  window's recent-files check (`viewer/_files.py`): it imports h5py alone for
  a fast start, and a collision there only shows a project as no project once.
- The UI thread now waits for a read in progress instead of failing: at most
  one ROI read today (about 2 s on the laptop). P3's batched reads must stay
  short for the same reason (bounded batches, not all ROIs in one open).
- Tests: `tests/test_file_access.py` (an edit during another thread's read is
  stored after it; a read waits for a write; a new read waits behind a waiting
  write; read-then-write in one thread raises; reads nest inside a write) and
  `test_modeling_view.py::test_an_roi_edit_does_not_read_the_shown_models_results_again`
  without its waits (it edits and renames while the background reads run).
  Faults injected, each caught: no lock; reads not behind a waiting write;
  no error for read-then-write (hangs until the timeout); the writer not
  allowed to read inside its write (hangs until the timeout).

### P8. Read ROI pixels in blocks (found 2026-11-29 in the 1.8.2 log) - done 2026-11-29

The user's 1.8.2 log on `Z:`: after the project opened, the Project ROIs tab
read its 15 ROIs in the background (65 s, 7 MB each). While it did, Add
Dataset made three small reads of the new scan (its header, 5 reference
frames, the header again), and each took about 6 s: h5py runs one call at a
time per process, and each ROI was read in one call (`f[key][()]`), so each
small read waited for a whole ROI. The cause of P1, in the ROI readers.

- `enginir/io/_blocks.py`: `read_rows(dataset, rows, progress, columns=,
  out=)` and `block_rows`, moved from `hdf5_io` (P1) so the project store can
  use them too (`hdf5_io` imports `project_store`). About 2 MB uncompressed
  per call, in whole chunks along axis 0 (a 7 MB ROI with h5py's chunks of
  1238 rows: 4 reads of 4952 rows).
- `load_roi_spectra_batch`, `load_roi_spectra_matrix` (filling the stacked
  matrix in place instead of `read_direct`) and `load_roi_band_images` read
  through it.
- Not changed: the file lock (P7) is still held for a whole batch of ROIs,
  so a write waits for the ROI being read (2.9 s in the log, a reference
  correction stored during Add Dataset). Releasing it between blocks would
  close and reopen the file per block.
- Test: `test_project_file.py::test_roi_pixels_are_read_chunk_by_chunk_by_every_reader`
  (each reader, one chunk per read, same pixels). Faults injected, each
  caught: the batch read in one call, the matrix with `read_direct`, the band
  images in one call.

## Order and release

P1, P2 and P6 first (small, the largest effect on the user's log), then P7
(before P3), P3, P4, P5. One release, 1.8.2, with a CHANGELOG entry; the measurements go into this
plan. Viewer docs where behavior shows: the progress of a scan read, the
progress window of large writes, and a "Projects on a network drive" note in
the user guide (a slow connection; a local copy of the project and its scans
is much faster, and moved data files are found). The viewer contract gains
the one-thread rule of P4; no frozen rule changes (ROI spectra stay stored as
recorded, stored objects are never overwritten, the format stays
`enginir-1.7`).

## Guard tests

Besides the tests per phase, a test module `tests/test_file_access.py` counts
real file opens (`h5py.File` with a path) per viewer action on a small
project, as the harness did: opening a project, a value edit, a sample label
edit, a step switch, a new grid, Add Dataset. Bounds, not timings, so they
are stable on every CI platform; each bound is checked by injecting the
fault it guards.

## Open

- Reading the project's objects cold took 11 s on the laptop (9.7 s in the
  1.8.2 viewer's log): counted and measured 2026-11-29 (about 950 reads on
  220 pages; 5.2 s through a 64 KB block cache); continued in
  `plans/project-io.md` (I2, I9).
- ~~The first ROI store into the fresh copy took 36.6 s, the second 3.8 s.~~
  Explained 2026-11-29: not the network or the write cache (the copy flushed
  in 0.5 s, still 10.2 s against 2.6 s), but the imports. Checking the stored
  ROI imported `enginir.project`, whose `_fit_spec` took `LIMIT_LEVEL` from
  `enginir.validation` (scikit-learn, SciPy, pandas: 1,242 modules) and whose
  hydration imported every preprocessing transformer. Fixed: `LIMIT_LEVEL`
  in `enginir._levels`, the recipe loads the transformers in `build_steps`,
  `enginir.preprocessing` loads its names on first use; guarded by
  `test_startup.py::test_reading_and_writing_a_project_file_loads_no_scientific_stack`
  (faults injected, each caught: the fit spec from `validation`, the recipe
  or the package importing a transformer). The viewer's warm-up loads these
  modules anyway; `from enginir import Project` still loads them.
- A cold read in blocks against a cold read in one call, and one open against
  one open per ROI, cold on both sides: the second laptop run, with the fixed
  script (`--other-scan`).

## Results

### After 1.8.2 (Windows, `Z:`, 2026-11-29): block cache, edits

`benchmarks/io_check.py` with `--other-project`, both projects 70 MB, 15 ROIs,
4 models:

| | 1.8.2 | 64 KB block cache |
|---|---|---|
| Read the project's objects, cold | 12.1 s (v1), 9.2 s (v2); 922-947 reads on 217-221 pages of 4 KB | 5.2 s (v2); 44 reads, 2.9 MB |
| Edit a sample label (median of 5) | 0.81-0.83 s; 24 reads on 10 pages, 7 writes | 0.89-0.92 s |
| First / second ROI store (7 MB) | 10.6 / 3.8 s and 10.2 / 2.6 s (the imports, see Open) | |

The block cache halves a project's open; an edit is its writes and the open,
not its reads (for the edit queue of the I/O review). The paged copy (72 MB,
+3 %) was read cold after 1.8.3 and gave no gain over the block cache
(`plans/project-io.md`, I9, dropped).


### P0 (2026-11-27): `benchmarks/io_check.py`

Reads go to the scan and the project themselves (read-only, before anything
caches them); writes go to a copy next to the project, deleted at the end.
Run on the laptop (PowerShell; name the Python, see backlog 14):

```
uv run --python 3.13 --with enginir==1.8.1 python io_check.py <scan.h5> <project.h5>
```

Baseline from the development computer (WSL, the same `Z:` share, the user's
70 MB project (15 ROIs, 4 models) and a 2071-frame scan):

| Step | Time |
|---|---|
| Scan, one call, cold | 1.45 s; another h5py call waited 1.45 s |
| Scan, 256-frame blocks, cold | 0.27 s; longest wait 0.01 s |
| Every ROI's spectra (15 ROIs, 105 MB), one open per ROI / one open | 0.66 s / 0.17 s |
| One model's CV outputs and diagnostics / CV outputs only | 0.01-0.08 s / 0.00 s |
| Store one ROI (7 MB) with the library, second time | 0.19 s (first: 1.06 s with imports) |
| Write one ROI, h5py's chunks (1238 x 11) / 1 MB chunks (2978 x 176) | 0.15 s / 0.17 s |

From this computer the share is fast (80 MB/s copy), so the laptop's log
(36 s per scan, 5.8 s per ROI) is the laptop's connection. The one-call read
blocking every other h5py call (P1) shows on any drive.

### P5 (2026-11-29)

Five value edits (profiled, Python only): 3.25 s before, 2.07 s after
(table reload, labels, color map, plots); per edit about 0.3 s became
about 0.1 s. The longest UI freeze per edit in the harness barely moved
(0.19-0.26 s against 0.22-0.29 s): the rest is Qt painting the table and the
window, and the checks refresh after every change. On the laptop the
seconds per edit were the file reads, removed by P2, P3 and P7.

### P3 (2026-11-29)

Harness (local disk, 3 scans, 128 ROIs of 40 x 40 or 30 x 30, one model),
background file opens:

| Action | Before P3 | P3 |
|---|---|---|
| Open the project | 288 | 43 |
| Store a 32-ROI grid | 288 | 9 |
| Sample label edit | 256 | 0 |
| ROI job edit | 260 | 4 (the prediction-ROI checks) |
| Add Dataset | 513 | 1 |

What counts on the laptop is the bytes: a label or job edit read every
ROI's pixels again (about 64 MB here, about 30 s for the laptop's 15 ROIs);
now nothing.

### P2 (2026-11-29)

Harness (local disk, 3 scans, 128 ROIs, one PLS model), UI-thread file opens:

| Action | 1.8.1 | P2 |
|---|---|---|
| One value edit | 4 (3 for the model's diagnostics) | 1 (the save) |
| A step switch (ROIs, Model, Values) | 4-5 | 0 |
| Model step, second time | 0.27 s | 0.04 s |

On the laptop each removed read was 1.2-2.2 s per model (Results, P0 fair).

### P1 (2026-11-29)

`load_hdf5` of a 2100 x 312 x 176 uint16 cube, one frame per chunk, Blosc, on
`/mnt/c`, with another thread reading a tiny HDF5 file meanwhile:

| | Read | Longest wait of the other h5py call |
|---|---|---|
| One call (1.8.1) | 1.11 s | 1.06 s |
| 2 MB blocks | 1.16 s | 0.03 s |

On the laptop the wait goes from the whole read (98 s) to about one block
(about 1 MB stored, about 1 s); not yet measured there.

### P0 on the laptop, fair comparison (Windows, `Z:`, 2026-11-29, second run)

Run with `--other-scan`: each method reads different data, both cold. This
is the baseline to compare the fixes against.

| Step | 1.8.1 | Fixed way |
|---|---|---|
| Scan read, cold (scan A one call / scan B 256-frame blocks) | 63.6 s, 1.8 MB/s; another h5py call waited 63.5 s | 51.4 s, 2.3 MB/s; waited up to 7.0 s |
| ROI spectra, cold (7 ROIs one open each / 8 ROIs one open) | 22.1 s for 49 MB (0.45 s/MB) | 15.4 s for 56 MB (0.28 s/MB) |
| A model's checks data, cold | 1.2-2.2 s (CV outputs and diagnostics) | 0.08-0.12 s (CV outputs only) |
| Read the project's objects | 9.7 s | (open) |
| Store one 7 MB ROI, second time | 3.0 s | |
| Write one ROI: h5py's chunks / 1 MB chunks | 3.11 s | 3.37 s |

What it adds to the first run:

- **P1:** a cold read is bound by the connection either way (about 2 MB/s);
  blocks are not slower. The wait of another h5py call is one block: 7 s
  for 256 frames (about 14 MB stored), which is why P1 reads 2 MB blocks
  (about 1 MB stored, about 0.5 s here).
- The "warm" one-call read of scan A took 53.5 s: reading scan B (119 MB) in
  between had evicted it from the cache, so the cache holds about one scan.
  Afterwards the blocks read of scan A was warm (0.59 s).
- **P2:** 15-25 times less per model, cold.
- **P3:** one open reads about 1.6 times faster per MB than one open per ROI;
  not reading the ROIs again at all remains the main gain (about 30 s per
  sample label, job or dataset change in 1.8.1).
- **P4:** chunk size again makes no difference (3.11 s against 3.37 s).
- The first store into the fresh copy took 18.9 s (36.6 s in the first run)
  and the second 3.0 s. Likely the copy's write-behind (36 s at 1.9 MB/s)
  still being flushed; not something the viewer does.

### P0 on the user's laptop (Windows, `Z:`, 2026-11-29)

| Step | Time |
|---|---|
| Scan (2086 frames, 109 MB stored), one call, cold | 98.0 s (1.1 MB/s); another h5py call waited 97.9 s |
| The same scan in blocks, then in one call, warm | 0.5-0.7 s; waits 0.06 s (blocks) and 0.37 s (one call) |
| Open and close the project file (median of 20) | 0.07 s |
| Read the project's objects (15 ROIs, 4 models), cold | 10.95 s |
| Every ROI's spectra (105 MB), one open per ROI, cold | 31.1 s |
| One model's CV outputs and diagnostics, cold | 1.4-2.5 s (0.07 s for the retired model) |
| One model's CV outputs only (after the read above) | 0.08-0.12 s |
| Copy the project (70 MB) | 43.3 s (1.6 MB/s) |
| Store one ROI (7 MB): first / second | 36.6 s / 3.8 s |
| Write one ROI: h5py's chunks / 1 MB chunks | 2.72 s / 3.09 s |

What it settles:

- **P1:** during a cold one-call read every other h5py call waits for all of
  it: 98 s of frozen window; in blocks the wait is one block (0.06 s).
- **P2:** a model's whole diagnostics cost 1.4-2.5 s per read on this
  connection, on the UI thread, several times per step switch and edit; the
  CV outputs alone about 0.1 s, and once per model with the cache.
- **P3:** reading every ROI's pixels cold takes about 30 s, and 1.8.1 does it
  again after each sample label, job or dataset change; each ROI is one h5py
  call of about 2 s, so the UI also waits up to 2 s at a time meanwhile.
  Computing only new ROIs is what matters; one open against one per ROI was
  not compared fairly (the second read was warm).
- **P4:** chunk size makes no difference; writes are bound by the connection
  (about 1.6 MB/s), so the chunk change is dropped (P4 revised).
- The connection itself is slow (1.1-1.6 MB/s, 70 ms per open), so a project
  and its scans on a local disk are about 100 times faster; engiNIR finds
  moved data files.
