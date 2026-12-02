# 1.8.5: the rest of the review of 2026-11-29

Status: planned 2026-12-01. Phases A, B and C done 2026-12-01 (merged, PR #34);
C1 decided by the user: refuse (a). Phase D (the whole-repo review of 2026-12-02)
decided and done 2026-12-02 (branch `review-1.8.5-d`); phase E (the second
review) decided and done 2026-12-02 (same branch). 1.8.4 fixed the top seven findings. This plan covers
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

Checked in the code 2026-12-01. Every fix is in memory (no file access), at most linear in
the samples (the Kennard–Stone search stays as it is), and changes nothing for valid
inputs: the same results, bit for bit, on every existing test.

1. **`cross_validate` with a splitter whose test parts are not a partition**
   (`validation/cross_val.py`). Predictions are put in input order by
   `argsort(concatenate(test_indices))`. With `ShuffleSplit` (test indices
   `[2, 2, 0]`) one sample is missing and one appears twice, so the result
   pairs the predictions with the wrong `y_true`, and the metrics are wrong
   with no warning.
   - **Decision needed.** G35 (review of 1.6.0) recorded the user's decision
     that "`cross_validate` keeps accepting any splitter in function mode".
     That was about which splitters are allowed, not about mispairing, but
     either fix below touches it:
     - **(a) Refuse (recommended).** After the loop, refuse unless every sample
       is in exactly one test part (`np.bincount(test, minlength=n)` all 1;
       O(n), no extra pass over X). The message names the rule and the
       samples missing or repeated. KFold, GroupKFold, LOGO, LOO,
       `RoundRobinGroups` and the stratified ones still pass, so "any
       splitter" still holds for the splitters that do cross-validation.
       ShuffleSplit and other repeated or partial splitters are refused.
       Contract: G35 gets the rule "the test parts must cover every sample
       exactly once".
     - **(b) Accept and report honestly.** Keep any splitter. Return
       `y_pred` only for the samples predicted, averaged over repeats, with
       `test_index` and `n_predictions`, and compute the metrics over those
       samples. This changes the return value ("in input order") for those
       splitters only and needs more code and docs.
   - Test (either): ShuffleSplit with a repeat and a miss. (a) raises naming
     both; (b) gives the metrics of the predicted samples, checked against a
     hand computation. Every existing splitter gives the same result as
     before. Fault-injected: the old pairing.
2. **Kennard–Stone selects one sample twice with identical spectra.**
   `_farthest_pair` keeps the first maximum of each distance block. With all
   distances 0 that is `(0, 0)`, the diagonal, so the result is `[0, 0]`. The
   later steps cannot repeat a sample (selected ones are set to −∞).
   - Fix: exclude the diagonal in each block (fill the block's diagonal
     entries with −1: a view, O(block rows)). With all distances 0 the pair is
     `(0, 1)`, and the selection continues in index order.
   - Test: 5 identical spectra, `n_select=3` gives `[0, 1, 2]` with no
     repeat; 2 identical and 3 distinct spectra select no index twice;
     results on the existing data unchanged. Fault-injected: no diagonal
     mask.
3. **T² counts drop to zero when DModX is undefined.**
   `DiagnosticsSummary.add` counts a pixel only when both T² and DModX are
   finite. With K − A < 1 (a 2-band, 2-component model) DModX is NaN
   everywhere, so 72 of 72 pixels above T²Crit are reported as 0.
   - Fix: one denominator per statistic: `n_pixels` (T² finite) and
     `n_pixels_dcrit` (DModX finite, a new key). The shares use their own
     counts. "Within limits" means not above any limit that is defined.
   - Cost: two boolean masks per chunk instead of one.
   - Test: the review's 2-band, 2-component PCR on 72 pixels reports 72
     above T²Crit, share 1.0, and DModX "not defined". A model with both
     statistics gives the same counts as before. Fault-injected: the joint
     mask.
4. **The F-test guard uses RMSECV² where the contract says PRESS**
   (`validation/components.py`; sample-set-model-run contract §7.4: "when
   PRESS(a*) < 10⁻¹⁰"). PRESS = R · RMSECV², so with 20 ROIs and RMSECV
   7.1e-6 / 7.0e-6 the guard fires in the code (choice 2) but not under the
   contract (choice 1).
   - Fix: the component curve also stores `press` (already computed in
     `_components.py`, one float per component), and `choose_components` uses
     `curve["press"]`. A curve stored before has no `press`, so it falls back
     to `n_samples · RMSECV²` (the fold groups; equal to R when ROIs are the
     groups) with no log line; a refit stores `press`.
   - Test: the review's numbers choose 1; a curve without `press` gives the
     fallback; every existing component test unchanged. Fault-injected: the
     old guard.
5. **Band-range text.** `format_ranges` writes `{:g}` (6 significant digits),
   so 1000.12123 becomes 1000.12 and a round trip loses the band. And
   `parse_ranges` splits at the first "-" after the first character, so
   `1e-08-5e-08` is split inside the exponent.
   - Fix: write each endpoint with `{:g}` when that reads back exactly,
     otherwise with `repr` (shortest round-trip text), so the usual
     `1100-1350` stays as it is. Parse each part with one regular expression
     (number, dash, number, exponents allowed).
   - Test: `format_ranges`/`parse_ranges` round-trip random endpoints
     exactly; `1e-08-5e-08` parses; every existing range text (docs, stored
     recipe summaries) formats as before. Fault-injected: `{:g}`, the old
     split.

Docs and contracts: `cross_validate`'s docstring and G35 (1), the
`DiagnosticsSummary` keys in the prediction-runtime contract and
`docs/hdf5_format.md` if the summary is stored (3), §7.4 unchanged (the code
follows it, 4), and the docstrings of `format_ranges`/`parse_ranges` (5);
coverage rows and CHANGELOG.

## Phase D: the whole-repo review of 2026-12-02

An agent reviewed `main` at 508eee4 (after PR #34). It found five problems that the
phases above do not cover; findings 1 and 2 were also confirmed in the code, and the
agent's probes reproduced 1, 2, 3 and 5. The user decided 2026-12-02 (asked one by one):

1. **References given with a float data file are dropped.** `make_reference_correction`
   (`_workflow.py`) takes `already_corrected` for every float file and never looks at
   `dark`/`white` or the levels. A float32 cube of raw counts added with reference frames
   is then read as absorbance (counts of about 2000), with no warning; `Model.predict` with
   `dark=`/`white=` takes the same path. **Decision: refuse.** References, reference frames,
   `references_from` or detector levels for a float file raise, saying that the file's values
   are taken as already corrected and to give `unit="DN"` (keep counts) or leave the
   references out. Checked before anything is read beyond the header. Contract:
   dataset-reference-correction (a float file takes no reference context).
2. **A map prediction that finishes after another project was opened** puts the old
   project's ROI results into the new one: the job's `done` (`viewer/_prediction.py`) calls
   `_set_roi_predictions` although `_on_prediction_success` dropped the map. Fix:
   `_on_prediction_success` returns whether it kept the result and `done` stops if not.
   Test: the 1.8.4 ROI test, for the map job (the agent's copy fails today).
3. **A model fitted with measured references accepts a file corrected with the default
   levels** (128/3100): the input contract records only "has reference context"; in the
   example project 5.81 instead of 6.25. **Decision: warn**, no contract change. The input
   contract cannot tell arrays from levels, so the check uses what the model's own reference
   correction was: when the model's calibration ROIs were corrected with reference arrays and
   the file's correction uses levels (default or given), `check_file` and `predict` log a
   warning and the result carries it (as the wavelength warning does). Cheap: the model's
   corrections are in memory.
4. **One NaN in an already-corrected cube fails the whole prediction or ROI**
   (`project/_signal_domain._raw_matrix`). **Decision: not valid pixels.** Non-finite input
   pixels give a NaN prediction and NaN diagnostics and are left out of every statistic, as
   non-finite outputs already are; an ROI with no valid pixel is refused with its name; the
   count of such pixels is in the prediction's telemetry and logged once. For a fit, an ROI
   pixel that is not finite is refused as before (training data stay complete). Contract:
   prediction-runtime (input pixels that are not finite).
5. **Predict ROIs opens the project about twice per ROI** (`prediction/_rois.py`: one
   `load_roi_spectra_batch` and one `iter_roi_reference_spectra` per ROI; 25 ROIs: 56 opens).
   Fix: one batch read of the spectra and one of the references for all chosen ROIs, as the
   fit does. Test: count the opens (at most a constant).

Also decided for 1.8.5: **a second review of what the agent did not reach**: the cost of
the guidance checks (`_guidance.py`), the viewer's window and state code (`_viewer.py`,
`_state.py` object handover, `_project_rois.py`, `_modeling.py`), the SPC/SPA readers,
`models/ml.py`, SIMCA/LDA, and docs and API reference drift. Its findings are decided the
same way before they are fixed.

Not decided for 1.8.5 (clear refusals today): semicolon / decimal-comma CSV, packed (PAC)
JCAMP.

## Phase E: the second review of 2026-12-02 (areas not reached before)

A second agent reviewed what the first did not reach (guidance cost, viewer window and
state code, SPC/SPA readers, ML models, SIMCA/LDA, docs). Its finding 1 (a refused ROI
added later turned the model into one without the rule, so `predict.rois_outside`
vanished) was a regression of PR #34 and is fixed in phase D. The user decided the rest
2026-12-02:

1. **SPA reader:** rewrite it to the key-directory layout that OMNIC readers document
   (key directory at offset 304; key 2 the header, key 3 the data; points, first and last
   X in the header), with a clear refusal for a layout it does not know. Done; checked
   against four OMNIC files of SpectroChemPy's test data (spectrochempy_data,
   `testdata/irdata`: two absorbance spectra, a single-beam spectrum, an interferogram),
   which the old reader refused as truncated or misread. Not vendored: that repository
   has no license file; the tests write the same layout.
2. **SIMCA labels:** `fit` refuses a class label equal to the rejection value (`-1` for
   numbers, `"unknown"` for text) and says which value to avoid.
3. **SIMCA limits:** document now that with small classes (20–30 samples) fewer new
   same-class samples are accepted than the nominal level (simulated: 66–86 % at 95 %);
   choose and validate a corrected limit for 1.9.
4. **Clear fixes for 1.8.5:**
   - `model.distance` weights each ROI's share above DCrit by all its pixels, not only
     the kept ones (with DModX exclusion the share was understated, so the check and the
     verdict could read better than they are);
   - SPC files with a Raman shift axis (`fxtype` 13) keep the axis unconverted (it is
     relative to the laser line, not an absolute wavenumber);
   - SPC multi-spectrum files scale each spectrum by its own `subexp` (as `spc.h`
     describes); a float flag with 16-bit values is refused with an `SPCError`;
   - a data file that finishes loading after another project was opened is dropped
     (with a project check, as the other jobs have), not a `KeyError`;
   - ROI predictions read only the diagnostics they need (`roi_share_above_dcrit`,
     `roi_scores`), not the per-pixel arrays;
   - `enable_logging`/`disable_logging` get their own API sections, and their links
     resolve; the contract's Guidance table lists the `set_wavelengths` fix of
     `data.no_wavelengths`.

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
