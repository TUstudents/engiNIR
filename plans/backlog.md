# Backlog

Status: open points left after the review of every plan (2026-11-22;
updated 2026-11-23). Not
planned; each item gets its decisions before work starts. Pixel binning has
its own plan (`plans/pixel-binning.md`), reading and saving projects on a
slow drive too (`plans/project-io.md`), and the 2.0 items are in
`plans/v2.0.md`. The plans of finished work were deleted; `git log` has them
(last commit that contained them: `ab26a81`).

## Features

1. **Click a point of the component curve to fit with that many components**
   (from the component-selection plan). Fit Again opens the settings with
   another number, but the curve is not clickable.
2. **Store the wavelength table's camera as `sensor_name`** (reserved in the
   v3 contracts for calibration transfer in 2.0).
3. **Change the reference correction of a registered dataset from the viewer.**
   The library replaces it; the viewer asks only when a new ROI would need a
   new one. Check that it is still wanted.
4. **Leave-one-data-file-out validation** (needs its own contract decision,
   because cross-validation groups are per ROI).
5. **PCA, T² and Q of the ROI means on the Project ROIs tab.**
6. **Kernel leftovers:** MSC and EMSC recipes on the sums (they keep the
   pipeline path), one diagnostics pass instead of three for the final model,
   and fit progress naming its phase.
7. **Glossary entries** for Kennard-Stone, hold-out and ROI grid (and check
   "dark and white reference").
8. **Packaging:** a signed Windows installer, opening `.h5` by double-click,
   a Linux `.desktop` entry.

## Housekeeping

9. **`save_dataset_ref`** (23 places) names a `DatasetRecord`, not a
   "dataset ref"; it is public API (`enginir.io`, user guide), so a rename
   needs an alias and a deprecation, not a cleanup.
10. **Tests:**
    - five near-twin project builders remain;
    - mutation survivors worth a test: `_exclusion` residual helpers and
      budget comparisons, `_components` adjusted R² and RMSEE denominators,
      `wavelength_tables` header parsing, `metrics._validated_pair`;
    - coverage holes: `_inspector` 63 %, `_canvas` 73 %, `spc_io` 72 %;
    - slow: `test_closing_a_project_viewer_exits_without_a_crash` 9.6 s;
    - about 1000 references to private widget attributes in the viewer tests
      (a design change, not a cleanup).

## Needs a real machine

11. **Windows novice walkthrough:** one-line install, Start menu, taskbar pin
    and icon, update, uninstall.
12. **Windows startup measurement:** cold and warm, with the `Startup timing`
    log lines (per warm-up step since `plans/cold-start.md`). First result
    (2026-11-22, 1.7.4): warm 0.8 s to the welcome window, warm-up 3.7 s;
    cold 19.3 s and 31.3 s. Per step on a second machine, fresh install:
    `plans/cold-start.md` (SciPy 12 of 20 s; half small files, half native).
    A start after a reboot on the work laptop is not recorded yet.
13. **Rare flakiness, not reproduced since:** a hang in garbage collection, a
    hang of the two-window tests, a Qt `commitData` warning when editing the
    ROI table, a stall of the full run. A fault in any later CI run reopens
    `G37`. **Two new stalls on 2026-11-24 (1.8.1):** CI `gates (3.13)` on
    tag `v1.8.1` hung 90 s in
    `test_window.py::test_every_menu_shortcut_is_unique_and_go_to_opens_each_step`
    at `_viewer.py` `_on_workspace_tab_changed`, the `QDockWidget.raise_()` of
    the Models dock when Go To switches from Values (ROI table in front) to
    Model; the rerun and the same commit on `main` passed. Locally the full
    run hung in `test_project_rois.py::test_the_view_button_switches_layout_and_stretch`
    inside a pyqtgraph resize, and the per-test timeout did not end the
    process (killed after 24 min; the file passed 5 times alone). Both under
    `QT_QPA_PLATFORM=offscreen`, both in plain Qt calls, neither reproduced.
    Next: find out whether raising a tabified dock can block outside
    offscreen too (the real window on Windows), and why the 60 s
    `pytest-timeout` (method `thread`, already set) did not end the local run.
    **Answered 2026-11-29 (1.8.4):** the main thread was stuck in a Qt call that
    keeps the GIL, so pytest-timeout's Python timer thread never ran (the
    Windows log of 2026-11-23: its `Timer.wait` still waiting at 90 s, when
    faulthandler printed the stacks). `tests/_watchdog.py` now ends such a run
    30 s after the test's timeout with faulthandler's C timer (checked with a
    regex that holds the GIL: without it the run was not ended). The cause of
    the blocking Qt calls is still unknown; each new stack the watchdog prints
    is a lead (a worker thread ending while the main thread is in Qt is
    common to the `dialog.close()` case). The CI failures of the docs (an
    unreachable intersphinx inventory) and of the band-range test (closing
    the dialog while its load ended) are handled in the same change.
    **First stack from the watchdog (2026-11-29, local full run, Linux,
    offscreen):** the main thread in `QApplication.setStyle("Fusion")`
    (`_theme.apply_qt_theme`, from
    `test_theme.py::test_icons_and_properties_take_the_colours_of_a_new_theme`);
    the other threads were about 15 idle write-queue threads (waiting in
    `_write_queue._run`) and one thread without a Python frame (Qt's own or a
    job's QThread ending). No Python worker held anything, so the wait is
    inside Qt. The run ended after 90 s; the rerun passed (804) and the file
    passed alone three times. Next lead: what `setStyle` waits for while a
    thread without Python frames runs (a QThread finishing, the offscreen
    platform's font database).
    **Second stack (2026-12-02, CI `gates (3.14)` on PR 35, phase D commit
    aa1d4a0):** the main thread in `QMenu(self)` of `PlotPanel.__init__`
    (`_plot_panel.py`, building the unopened model pages in
    `test_plot_panels.py::test_export_plots_writes_every_model_plot_including_unopened_pages`);
    again about 11 idle write-queue threads and one `QThread` without Python
    frames. 3.12, 3.13, Windows and macOS passed the same commit, which did not
    touch the plot panels. Both stacks: a widget being created (style, menu)
    while a Qt thread runs; a common lead is Qt's style or font setup waiting
    for that thread.

14. **Python 3.15:** h5py 3.16.0 has no cp315 wheels (2026-11-24), so
    `uv tool install enginir` on a machine whose newest Python is 3.15 tried to
    build h5py and failed (no `libhdf5.so`). The install docs now name
    `--python 3.13`. `requires-python = ">=3.12,<3.15"` does not help: uv
    ignores upper bounds of `requires-python` (tested 2026-11-24, uv 0.13.5:
    a capped wheel served from an index with `data-requires-python` was
    installed on 3.15 as "compatible"), and `uv tool install` does not read a
    package's lock or `.python-version`. When h5py ships cp315 wheels, add
    3.15 to the CI matrix.

15. **From engiNIR-PRINT (report of 2026-11-25), for 1.9 or 2.0; PRINT does not
    wait.** PRINT records each job as an engiNIR project holding the job's model
    and its provenance chain plus a group of its own (`Project.open` warns once
    about the unknown group; the copied model predicts as the original). Today
    PRINT copies the chain with h5py by following ids from the model run, so it
    depends on the file format.
    - `Project.copy_model(model_run_id, path)`: write a model run with its
      provenance chain into a new or existing project; also lets the viewer hand
      a model to a line without the whole project (relates to the 2.0 method
      file).
    - A job-file group in engiNIR (PRINT's group is laid out like engiNIR's
      objects), so the viewer could open a printing job.
    - `false_color_image(..., wavelengths=)` for files without wavelengths,
      instead of band indices.
    PRINT sets `HDF5_USE_FILE_LOCKING=FALSE` itself, so no lock-free open is
    needed in engiNIR unless the check on the Kestreleye PC finds a problem.
    PRINT's note that `docs/hdf5_format.md` and the schema contract still say
    `viewer-v3` and `calibrations/` was checked: both describe `enginir-1.7`
    and `reference_corrections/` (old names appear only in the migration
    notes), so it read an older copy.

## Done since the review

- **Kestreleye wavelength tables** (was 9): built in 1.7.2 (Add Dataset's
  Wavelengths, Set Wavelengths, `wavelength_table=`); the item was stale.
- **Dead code** (was 10): removed before 1.7.5.
- **`contracts/coverage.md`** (was 11): every cited name checked against
  1.7.6 (2026-11-23); seven replaced by their successors. A cited test,
  `test_on_the_training_scan_the_statistics_are_the_training_ones`, had been
  deleted with the test reduction although it alone pinned T²PS = T² and
  DModXPS = DModX / v on the training scan; restored.
- **`docs/api/io.rst`** (was 12): `file_format`, `EnginirIOError` and
  `FILE_SCHEMA_VERSION` documented.
- **Citations of deleted plans** (was 13): dropped from code, tests, docs and
  contracts (dates and versions kept); the CHANGELOG keeps them as history.
- **Stale names** (was 14): "precalibrated" is "already corrected" (the
  migration keeps the old stored value's name); the `phase5`/`phase6` test
  helpers and file names are renamed.
