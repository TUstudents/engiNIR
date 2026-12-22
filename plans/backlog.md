# Backlog

Status: open points left after the review of every plan (2026-11-22;
updated 2026-11-23 and 2026-12-09). Not planned; each item gets its decisions
before work starts. The 2.0 items are in `plans/v2.0.md`; what engiNIR builds
for engiNIR-PRINT follows the split rule of `plans/print-support.md`. The
plans of finished work were deleted; `git log` has them (last commits that
contained them: `ab26a81`, and `ac842a8` for the plans of 1.7.5 to 1.8.7:
cold start, pixel binning, menu polish, network speed, project I/O, the
review of 1.8.5, the PRINT widgets and the PRINT requests of 1.8.6 and
1.8.7).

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
    log lines (per warm-up step since 1.7.6). First result
    (2026-11-22, 1.7.4): warm 0.8 s to the welcome window, warm-up 3.7 s;
    cold 19.3 s and 31.3 s. Per step on a second machine, fresh install:
    SciPy 12 of 20 s, half of it small files, half native libraries.
    A start after a reboot on the work laptop is not recorded yet.
13. **Hangs inside plain Qt calls: found and fixed (2026-12-22, 1.10).** Since 1.7
    test runs hung now and then in `QPushButton()`, `QMenu()`, `setStyle()`,
    `dialog.close()` or `QDockWidget.raise_()`, on Linux and Windows. gdb showed
    the cause: `worker.deleteLater` deleted a job's worker on its own thread,
    where Qt holds a signal lock while PyQt waits for the GIL; the main thread held
    the GIL and waited for that lock. The worker now stays on the main
    thread (`_jobs._JobThread`). Before, 7 of 7 stress processes hung
    within 250 jobs; after, none in 90 000. A new hang needs a new stack:
    `gdb -p PID -batch -ex "thread apply all bt"`. Not explained by this and not
    seen again: a hang in garbage collection and a Qt `commitData` warning when
    editing the ROI table.

14. **Python 3.15:** h5py 3.16.0 has no cp315 wheels (2026-11-24), so
    `uv tool install enginir` on a machine whose newest Python is 3.15 tried to
    build h5py and failed (no `libhdf5.so`). The install docs now name
    `--python 3.13`. `requires-python = ">=3.12,<3.15"` does not help: uv
    ignores upper bounds of `requires-python` (tested 2026-11-24, uv 0.13.5:
    a capped wheel served from an index with `data-requires-python` was
    installed on 3.15 as "compatible"), and `uv tool install` does not read a
    package's lock or `.python-version`. When h5py ships cp315 wheels, add
    3.15 to the CI matrix.

15. **Slow network drive, on the real share** (from the project I/O work of
    1.8.3, 2026-11-29):
    - whether HDF5's file locking works on the Windows share (two processes
      opening one project for writing);
    - a real-viewer run on `Z:`: Add Dataset while the Project ROIs tab reads
      (the log's waits should be under 1 s);
    - the measured paged copy `Teflon_demo_v1.paged.h5` (72 MB) on `Z:` can be
      deleted.

## Done since the review

- **engiNIR-PRINT's report of 2026-11-25** (was 15): `Project.copy_model` and
  `false_color_image(..., wavelengths=)` built in 1.8.6; the job-file group
  stays a 2.0 item (`plans/v2.0.md`); a lock-free open was not needed.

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
