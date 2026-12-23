# Headless workflow contract v3

## Status

- Version: `v3`
- Status: active contract for engiNIR 2.0; the file format `enginir-2.0` is the
  only format engiNIR reads and writes (project-schema contract, Compatibility policy)
- Scope: the Qt-free public API surface for project-backed scientific
  workflows — creation, persistence, hydration, calibration-set building, model
  fitting, and prediction from scripts and Jupyter notebooks

## Goal

engiNIR is a library first. The viewer is one client of the scientific
services, not their owner. This contract freezes the boundary that makes the
complete v3 workflow — create project, register data, persist ROIs, define
targets, build calibration sets, fit models, predict — usable without any Qt
dependency, so notebook and script workflows are first-class and cannot be
broken by viewer refactors.

## Problem this contract solves

Without a headless contract, the system cannot answer reliably:

- which operations must work without a running QApplication
- whether scientific validity rules live in reusable services or only inside
  viewer widgets and state objects
- whether progress and cancellation callbacks require Qt types
- whether a project written from a notebook is identical to one written from
  the viewer

The failure mode is drift: workflow logic accumulating in Qt-side classes
until the library can no longer run its own scientific workflow headless.

## Core decisions

- the packages `enginir.io`, `enginir.project`, `enginir.modeling`,
  `enginir.prediction`, `enginir.preprocessing`, `enginir.models`, and
  `enginir.validation` must not import Qt, directly or transitively
- `enginir.viewer` is the only Qt boundary; importing the top-level `enginir`
  package must not pull in Qt
- every scientific validity rule must be enforceable without Qt: typed model
  validation, relationship validation, and service preflights are the
  authorities; viewer widgets may only add convenience and presentation
- a project file written headless and a project file written through the
  viewer are the same v3 project; there are no viewer-only persisted fields
- service callbacks (progress, cancellation) use plain Python callables and
  value objects, never Qt signal/slot types

## The headless surface

The v3 headless workflow composes a project facade over four layers. Function
lists name the current public entry points; additions are allowed, removals or
Qt-contamination are contract violations.

### 0. Project facade (`enginir.Project`)

`Project` is the primary user entry point. It runs the complete workflow with
the objects a scientist works with — datasets, ROIs, targets, models,
predictions — and creates the bookkeeping objects (reference corrections, calibration sets,
input contracts, recipes as stored objects, provenance) itself. Its rules are
defined in [Project Facade Rules](#project-facade-rules). The layers below
remain public for advanced use; the facade adds no rule they do not enforce
and writes nothing they would reject.

### 1. Persistence (`enginir.io.project_store`)

- `create_project` initializes an empty v3 workspace
- `load_project_store` is the canonical metadata-first reader
- object writers persist first-class objects (`save_dataset_record`,
  `save_reference_correction`, `save_training_roi`, `save_roi_samples`,
  `save_roi_roles`,
  `save_target_definition`,
  `save_target_assignment`, `save_preprocessing_recipe`,
  `save_input_contract`, `save_calibration_set`, `save_model`,
  `save_prediction_run`)
- lazy loaders hydrate heavy arrays on demand (`load_roi_spectra`,
  `load_roi_spectra_batch`, `load_roi_spectra_matrix`,
  `iter_roi_reference_spectra`, `load_model_artifact_refs`,
  `load_model_prediction_artifact`, `load_prediction_run_artifact_refs`,
  `load_prediction_spatial_map_preview`)
- staged prediction artifact writes (`initialize_prediction_run_artifacts`,
  `open_prediction_run_artifact_writer`,
  `finalize_prediction_run_artifacts`, `discard_prediction_run_artifacts`,
  and `discard_staged_predictions` for staging groups left by a crash;
  `project-schema-contract_v3.md` §7)
- spectral file loading (`enginir.io`: `load_spectra` and the per-format loaders)

### 2. Typed domain (`enginir.project`)

- the typed first-class objects and their validating constructors
- `hydrate_project_store` builds a validated `ProjectWorkspace` from a raw
  store
- `validate_project_relationships` enforces the id graph
- the input-contract checks (`check_input_contract_compatibility`,
  `check_reference_correction_compatibility`) and
  `transform_spectra_to_input_contract`, which converts raw spectra under a
  reference correction context identically for calibration and prediction

### 3. Modeling service (`enginir.modeling`)

- `build_calibration_set` constructs labeled pixel/ROI arrays under the frozen v3
  semantics
- `fit_model` fits, cross-validates ROI-grouped, aggregates, and returns
  the persisted-shape `ModelRecord` plus in-memory results
- `aggregate_calibration_set_predictions` exposes the ROI aggregation used for
  primary metrics

### 4. Prediction service (`enginir.prediction`)

- `preflight_prediction` runs the compatibility checks and resolves runtime
  state
- `predict_with_model` executes the chunked runtime contract
- `make_dataset_record` creates prediction dataset identity

## Project facade rules

### Entry points

- `Project.create(path)` creates an empty project. An existing file at `path`
  is refused (`ExistingFileError`) and stays as it is; `overwrite=True` replaces
  it with everything in it. The viewer passes it after its save dialog asked
  (decided 2026-12-22; before 1.9.7 the file was emptied without a word).
  `Project.open(path)` opens
  an existing one and validates it completely (`hydrate_project_store`)
- `project.add_dataset(path, *, dark=None, white=None, unit="Absorbance")`
  registers a dataset with its reference correction and returns a dataset handle
- `project.add_target(name, *, unit, classes=None)` defines a target; with `classes` its
  values are names from this list, to which `project.add_class` adds
  (`roi-target-contract_v3.md`)
- `dataset.add_roi(name, *, frames, rows, values=None)` stores an ROI cut from
  the dataset, with its target values (`{target name: value}`)
- `dataset.add_rois_from_rows(name=None, sample=True, values=None)` makes the rows
  of a table ROIs; `project.import_values(path, ...)` matches a table of values with
  the ROIs, writes nothing and returns a `ValueImport`, whose `apply(several=...)`
  writes (`roi-target-contract_v3.md`)
- `project.fit(target=None, *, recipe, model=None, name=None, cv=None, fit_spec=None,
  unit=None, **hyperparameters)` builds the calibration set, fits and cross-validates, and
  returns a model handle. Without `model` the target decides: PLS for numbers, PLS-DA for
  classes, PCA without a target; `PLS`, `PCR` and `O-PLS` are the types for numbers.
  `project.compute_fit(...)` does the same and writes nothing, `project.save_fit(...)`
  stores its result. `unit` is the signal the model works in
  (`"Absorbance"`, `"Reflectance"`, `"DN"`); default the unit of the ROIs'
  reference corrections, so reflectance data fitted in absorbance are what the
  viewer's Signal choice gives (decided 2026-12-12, engiNIR 1.9.3). The input
  contract comes from one shared rule, `training_input_contract`, used by the
  viewer too: every ROI is checked, an ROI that cannot give `unit` or needs
  another input contract is refused with its name (`propose_bands` takes
  `unit` as well). `fit_spec` (a `FitSpec` or a mapping with the keys
  of `calibration-set-model-contract_v3.md` §7) gives full control; keys it
  leaves out take their defaults. `cv` is the short form of the fold rule
  (`"auto"`, an integer fold count, `"logo"`; `None` means `"auto"` unless a
  `fit_spec` gives the folds) and is refused together with a `fit_spec`
  that sets the folds. The complete specification is stored with
  the run
- `model.refit(*, name=None)` fits the model again on its stored calibration set,
  recipe, input contract, hyperparameters and fit specification and stores
  the new run (`calibration-set-model-contract_v3.md`, Refitting a stored model)
- `project.fit(..., n_components="auto")` chooses the number of components
  from the component curve with `fit_spec={"components": {"rule": ...,
  "max": ...}}` (default rule `one_se`); every PLS/PCR model has the curve
  (`model.component_curve`: a dict of arrays and the suggestions) and the
  calibration diagnostics
  (`calibration-set-model-contract_v3.md` §7.4, §7.5)
- `project.set_sample(roi, label)` sets the sample label of an ROI (name or
  object); `None` or an empty or blank text removes it
  (`roi-target-contract_v3.md`). The typed, id-based form is
  `project.save_roi_samples([(roi_id, label)])`; the viewer's `ProjectState`
  writes labels only through it. `project.fit(..., fit_spec={"folds":
  {"group_by": "sample"}})` holds the ROIs of one sample out together
  (`calibration-set-model-contract_v3.md` §4.1); `model.refit()` uses the
  groups stored with the run and warns when current labels or values would
  group differently
- `model.contributions(roi, of="score", *, component=1, compared_with=None)` and
  `prediction.contributions(frame, row, ...)` give the contribution of every band to a
  score, T², DModX or the predicted value; `project.compare_models(models)` gives two to
  five models of one target side by side (`model-workspace-diagnostics-contract_v3.md`).
  Both write nothing
- a change to which a reason belongs (`project-schema-contract_v3.md` §8) takes `reason=` or
  runs inside `with project.because(reason):`; without one it is made with a warning in
  the log. `project.audit_trail()` lists the entries,
  `project.verify_audit_trail()` says why the trail does not hold together (empty: it
  does)
- `model.classes`, `model.class_report()` and `prediction.class_map()` for a PLS-DA;
  `model.permutation_test(n)`, `model.cv_anova()` and `model.jack_knife()` for the evidence
  (`calibration-set-model-contract_v3.md` §9, §10); `model.report(path)` writes one HTML
  file (`method-contract_v3.md`, Reports)
- `enginir.Method.load(path)` with `validate()` and `run(scan)`, and the command
  `enginir` (`method-contract_v3.md`); `project.result` is the outcome a result file holds
- `model.predict(source, *, dark=None, white=None, unit=None, checksum=False, progress=None,
  cancel=None)` predicts a data file or data in memory (`prediction-runtime-contract_v3.md`,
  Data in memory) and returns an in-memory `Prediction` (`enginir.Prediction`: `map`, `y_pred`,
  `dmodx_map`, `t2_map`, `diagnostics` with limits and summary,
  `limits` (the model's `ModelLimits`),
  `provenance`, and `interval_map(level=0.95)`, the pixel prediction
  interval's half-width as an image, NaN outside the model, `None` without
  the interval inputs; `prediction-runtime-contract_v3.md`, Prediction
  Intervals); it writes nothing to the project (the file is not
  registered, the prediction not stored) and logs one entry
  (`prediction-runtime-contract_v3.md`, Result handling). Persisting a
  prediction is a low-level operation (`enginir.io.project_store`).
  `unit` is what an already corrected (floating-point) file at an
  unregistered path holds; default what the model's calibration files held
  (`calibration_file_unit`, from their reference corrections; no array is
  read); refused, naming `unit=`, when they held different units; refused for
  raw counts, which are converted to the model's unit; at a registered path
  it must agree with the registration. Before 1.9.3 such a file was taken to
  hold the model's unit (dataset-reference-correction contract §2; review of
  1.9.1). `model.check_input(source, ..., unit=None)` answers the same
- `model.predict_rois(rois=None, *, exclude_dmodx=None)` predicts the
  prediction ROIs (all, or the given ones) from the project file alone and
  returns per-ROI results (`prediction-runtime-contract_v3.md`, Prediction
  ROIs), each with its mean interval's half-width at 0.95 (`interval`);
  `exclude_dmodx` a level, `False` for none, `None` the model's own
  setting. `model.roi_prediction(rois).statistics(exclude_dmodx=...)` recalculates them for
  another exclusion without predicting again. `project.set_role(roi, role)` marks an
  ROI (by id: `project.save_roi_roles([(roi_id, role)])`; `"excluded"` takes a `reason`);
  `scan.add_roi(..., role="prediction")` creates one
- read access: `project.datasets`, `project.rois`, `project.targets`,
  `project.models`, `project.predictions`, keyed by name (datasets by path,
  predictions by id; `project.predictions` lists only predictions persisted
  by low-level writers, as `StoredPrediction` handles). When names of a kind repeat, its name-keyed mapping is
  an error listing the repeated names and their ids instead of silently
  keeping one; `project.workspace` holds every collection keyed by id;
  handles expose their typed object (`.ref`) and the essentials (`model.metrics`,
  `model.diagnostics`)

### Band proposal

- `project.propose_bands(target, *, recipe=None, model="PLS",
  n_intervals=20, max_steps=None, fit_spec=None, progress=None,
  cancel=None)` proposes band ranges by forward interval PLS (iPLS; PCR
  with `model="PCR"`) and returns a `BandProposal` (`ranges`, the RMSECV (per ROI)
  after each step with its standard error, `nested_rmsecv`,
  `all_bands_rmsecv`, the intervals and the chosen number of components per
  step). It writes nothing to the project and logs one entry
- the search works on the recipe's axis after Savitzky-Golay (a band
  selection already in `recipe` is ignored), split into `n_intervals`
  contiguous intervals as `numpy.array_split` of its band indices (the
  first K mod n intervals get one band more); 2 ≤ `n_intervals` ≤ K, and
  `max_steps=None` means `n_intervals`
- a candidate is the recipe with `bands_keep` = the chosen intervals plus
  one more; preprocessing runs on the whole spectrum after Savitzky-Golay,
  as in a fit, so stateful preprocessing is fitted once per fold and
  reused for every candidate. Its number of components is chosen by the
  component rule of `fit_spec` (default `one_se`) with
  Amax = min(the `fit_spec` maximum, or the default of
  `calibration-set-model-contract_v3.md` §7.4 with the fold groups and rank
  limit of the current calibration part, the candidate's band count); a
  `fixed` number is capped at that Amax with a warning. The RMSECV (per ROI) and SE
  of a candidate are the §7.4 values at that number
- forward: step 0 is the mean predictor (the calibration-fold mean of y,
  its RMSECV (per ROI) and SE by §7.4); each step adds the interval whose candidate
  has the lowest RMSECV (per ROI) (ties: the lower interval index). The search stops
  when that RMSECV (per ROI) is not lower than the current RMSECV (per ROI) minus the current
  SE (the one-SE idea), when `max_steps` intervals are chosen, or when
  every interval is chosen. Each proposed range is [λ of its first band,
  λ of its last band] of a run of adjacent chosen intervals
- the RMSECV (per ROI) of every candidate uses the run's fold scheme (`fit_spec`
  folds and fold groups, ROI-grouped; `calibration-set-model-contract_v3.md`
  §4.1) on ROI means, with stateful preprocessing fitted inside the folds,
  like a fit; the pixel subsample of `fit_spec` is applied once before the
  search; no DModX exclusion is used in the search, the outer refits or
  `all_bands_rmsecv`, so `all_bands_rmsecv` can differ from a run's RMSECV (per ROI).
  `propose_bands` refuses fewer than 3 fold groups
- nested validation: for each outer fold of that scheme, the whole search
  runs on the outer calibration ROIs only, with inner folds built from them
  by the same rule (k = min(F, inner fold groups)); the chosen ranges are
  fitted on those ROIs with the number of components of the inner
  search's last step and predict the held-out ROIs; `nested_rmsecv` is the
  RMSECV (per ROI) of these held-out predictions. It estimates the error of the
  whole procedure (selection included) and is reported next to
  `all_bands_rmsecv`, the RMSECV (per ROI) of the recipe without a band selection.
  The proposed `ranges` come from the search on all ROIs
- the proposal only proposes: a fit with the ranges is an ordinary fit
  with `bands_keep`, and a refit never searches again
- cost: about `n_intervals` × steps × (outer folds + 1) × inner folds × the
  component curve's fits; `progress(done, total)` reports candidate
  evaluations and `cancel()` returning true stops with a cancellation error

### Names and ids

- every object has a generated stable id; ids are its only identity and what
  the project file links by (`project-schema-contract_v3.md` §2–3). Names
  are display labels: mutable, and they may repeat within a project, for
  example ROIs from two datasets with the same file name
- addressing objects by name is a convenience of this facade (`Project`,
  `Dataset`, `Model`) for scripts and interactive work. It is not a
  reproducible reference: a renamed or reused name refers to another object
- every facade function that takes a name also takes the object itself
  (`TrainingROI`, `TargetDefinition`, `Model`) or its id as a keyword
  (`roi_id=`, `target_id=`, `model_id=`). A string argument is always a
  name and an id keyword always an id, so neither is taken for the other.
  Scripts that must be reproducible use objects or ids
- looking up a name that several objects share is an error that lists their
  ids; it never picks one
- the facade refuses a name it is asked to create when that name already
  exists for that kind (`Dataset.add_roi`, `Dataset.add_rois`,
  `Project.add_target`, `Project.fit(name=)`), so a script can find what it
  created by name. The typed, id-based layer (`Project.save_*`) and the
  viewer do not check names (`viewer-workspace-ui-contract_v3.md`,
  Identity in the viewer)
- the name-based calls released in 1.0 stay supported
- `recipe` is a `PreprocessingRecipe` (whose constructor has defaults for
  every field) or a mapping; a mapping is the persisted form
  (`project-schema-contract_v3.md`, Object identity rules §4) and must have every field
- `fit` names a model `"{model} {n} LV, {recipe summary}"` for PLS and
  `"{model} {n} PC, {recipe summary}"` for PCR and PCA; an O-PLS reads
  `"O-PLS 1 + {n − 1} LV, …"` (e.g.
  `"PLS 2 LV, SNV"`; the summary names AsLS, marks a Savitzky-Golay
  filter that keeps its edges and ends with `bands` when a band selection
  is set) unless `name` is given, adding ` (2)`, ` (3)`, … when the
  name exists

### Derived objects

- **Dataset**: identity comes from the absolute file path, compared
  independent of slash style; adding a path that is already registered
  returns the existing dataset after checking that the file still has the
  registered format, shape and (if the file states one) modality; wavelength
  values are metadata, not a gate (`dataset-reference-correction-contract_v3.md`)
- **Reference correction** of a new dataset, or of a registered one when references
  or levels are given (without them it keeps its active one, in the unit asked for;
  `dataset-reference-correction-contract_v3.md`): built from the arguments exactly
  as the viewer builds it:
  - `unit="DN"`: mode `raw_dn`, no references
  - floating-point data: mode `already_corrected` (the data are already
    reflectance or absorbance)
  - `dark`/`white` given (files or arrays; 3-D cubes are averaged over frames):
    mode `dark_white_reference` with the reference spectra
  - otherwise: mode `dark_white_reference` with the file's `black_level` and
    `white_level` metadata, else the instrument levels
    `DEFAULT_BLACK_LEVEL = 128` and `DEFAULT_WHITE_LEVEL = 3100` (the EVK Helios
    white balance; 3500 before engiNIR 1.7.3). The viewer prefills the levels of
    Edit > Preferences, which start at these

  A reference correction with the same content as an existing one of that dataset is
  reused (`ReferenceCorrection.same_content_as`), never duplicated; the one used
  becomes the dataset's active reference correction
- **ROI**: `frames` and `rows` are inclusive `(first, last)` index ranges, the
  `spatial_bounds` convention; spectra, dark/white reference pixels and
  provenance are taken from the dataset and its active reference correction
- **Calibration set**: `fit` (and `propose_bands`) builds it from every calibration
  ROI with a value for the target, for a PCA from every calibration ROI (prediction and
  excluded ROIs are never included; with
  only prediction ROIs valued, the fit is refused saying how many were left
  out)
  (`build_calibration_set`) and reuses an existing calibration set with the same ROIs,
  target and recipe
- **Recipe**: stored under an id derived from its content, so identical
  recipes are stored once
- **Input contract**: derived with `InputContract.for_training_data`
  from the calibration datasets and reference corrections; `fit` refuses ROIs whose
  datasets or reference corrections would need different input contracts
- **Prediction**: `predict` resolves the dataset and its reference correction as
  `add_dataset` does, with the model's signal unit as `unit`, but in memory
  only (a registered file reuses its stored reference correction read-only), then
  runs `preflight_prediction` and `predict_with_model` without
  persisting; nothing is written to the project

- **Copied model** (`Project.copy_model(model, path, rois=True)`, decided
  2026-12-02 for engiNIR-PRINT, 1.8.6): a model and its chain go into another
  project (an existing one, or a new file created as a project): its calibration
  set, input contract, recipe and target, the calibration set's datasets with the
  reference corrections its ROIs use and each dataset's active one, and with
  `rois` the calibration ROIs and their target values; nothing else of the
  source. Every object keeps its id (`project-schema-contract_v3.md`, Object
  identity rules §5): one the target has already is reused when it is the same
  object and refused otherwise, and a target name the target has under another
  id is refused, all before the first write. `rois=False` gives a model that
  predicts but is not refitted there (its calibration set lists ROIs the target
  lacks). A retired model is not copied. A copied dataset's `relative_path` is
  recomputed for the target's folder. The groups are copied by HDF5 as stored,
  so no pixel passes through memory

### Writes and failures

- every call validates and computes everything it can before its first write;
  a call that fails there leaves the project file and the `Project` unchanged
- writes happen in dependency order (dataset, reference correction, recipe, calibration set, input contract, model; for low-level persistence also prediction
  run), each one atomic; a failure
  during writing can leave complete, valid objects that nothing references
  yet, never a broken reference
- after a successful call, the `Project` in memory equals what
  `Project.open` would read from the file, without the heavy artifact arrays,
  which are read on demand; single-object writes update memory without
  rereading the file

### Guidance: checks and verdicts

`Project.checks()`, `Model.checks()` and `Model.verdict()` say what a project
needs next. They are the only place where these judgements are made: the
viewer, scripts and reports show their results and add none of their own.

- **Read-only.** They change neither the project file nor the `Project` in
  memory, and they need no dataset file. `Project.checks()` looks whether the
  dataset files are found (as `find_data_file` does) unless called with
  `files=False`, and predicts the prediction ROIs from the project file (for
  `predict.rois_outside`) unless called with `predict=False`. The prediction
  is cached per project file, model and ROI, which never change under their
  ids.
- **A check** has a stable id, the workflow step it belongs to (`data`,
  `rois`, `values`, `model`, `predict`), a severity, one sentence in the terms
  of the terminology contract, the ids of the ROIs, datasets, target and model
  it refers to, and optionally a fix.
- **Severities:** `ok` (done), `info` (worth knowing), `attention` (look at
  it), `blocking` (the next step cannot run). A check is *open* when it is
  `attention` or `blocking`.
- **A fix** is a description, not an execution: an action name, a button
  label and arguments. The caller decides whether and how to run it.
  Actions: `add_dataset`, `locate_dataset`, `add_roi`, `add_target`,
  `edit_values`, `edit_samples`, `select_roi`, `fit`, `fit_again`, `refit`,
  `show_page`, `predict_rois`, `set_wavelengths`.
- **Order:** by step, in the order above; within a step in a fixed order, so
  two calls on an unchanged project return equal lists.

Checks (id, severity when not `ok`):

| Id | Condition | Severity | Fix |
|---|---|---|---|
| `data.none` | no dataset | attention | `add_dataset` |
| `data.result` | the file is the result of a method run: method, version, state, time and status, naming the limits that are not met | attention when one is not met | |
| `data.files_missing` / `data.files_found` | dataset files not found / all found | attention | `locate_dataset` |
| `data.no_wavelengths` | datasets whose ROIs have the band index 0 … n − 1 as wavelengths; when exactly one wavelength table fits a band count, it is named | info | `set_wavelengths` with that table and its datasets (none without one) |
| `rois.none` / `rois.present` | datasets but no ROI / counts per role | attention | `add_roi` |
| `values.no_target` | calibration ROIs but no target | attention | `add_target` |
| `values.missing` / `values.complete` | calibration ROIs without a value for a target; blocking with fewer than 2 values | attention or blocking | `edit_values` |
| `values.constant` | at least 2 calibration ROIs with a value for a target, all the same one: no model can be fitted | blocking | `edit_values` |
| `values.differ_within_sample` | ROIs with one sample label and different values; the ROIs that differ from the majority are named, all of them without a majority | attention | `select_roi` |
| `model.none` | no model, and a target with at least 2 values | info | `fit` |
| `model.validation.<code>` | each stored fold warning of the model (`calibration-set-model-contract_v3.md` §7.4) | attention | `fit_again` with `group_by = sample` when every ROI of the calibration set has a sample label, else `edit_samples` |
| `model.validation.sample_split` | ROIs with one sample label (of today) were held out in different folds; computed from the stored folds, so also for models of earlier versions; names these ROIs (1.10.2) | attention | `fit_again` with `group_by = sample` |
| `model.rois_deleted` | the calibration set lists deleted ROIs | attention | |
| `model.values_changed` | current values differ from the values the model was fitted with (compared to float32 precision, relative 1e-6) | attention | `refit` (none after a deletion) |
| `model.rois_added` | calibration ROIs with a value that the model does not use | info | `fit` |
| `model.distance` | share of calibration pixels above the DModX limit (0.95 level), weighted by pixels; attention above three times the expected share (15 % at 0.95; decided 2026-11-19), naming the datasets above the overall share | attention | `show_page` Distance |
| `model.components` | components beyond the structure ceiling: attention; otherwise ok when the chosen number is the most suggested one of the selection rules, else info | attention or info | `show_page` Components |
| `model.supported_components` | components without score variance (below `1e-10` of the total X variance, prediction-runtime contract): more than the data support (`calibration-set-model-contract_v3.md` §7); T² and the prediction intervals are NaN for such a model; names the supported count (decided 2026-12-12, engiNIR 1.9.2). A model fitted before 1.9.3 may have lost a real, small variance to the absolute cutoff of then: the check says so (1.9.3) | attention | `refit` with `n_components` the supported count; before 1.9.3, the model's own count |
| `model.calibration_size` | fewer calibration samples than ASTM E1655 asks for the model's components: 24 for up to three (§17.4), 6 (A + 1) above (§17.5); a sample is a sample label, else an ROI, never a pixel (decided 2026-12-12, engiNIR 1.9.3). A designed calibration set can do with fewer (§17.6), so it is attention, not blocking; it lowers "Good" as every open check does | attention | `refit` with `n_components` = n ÷ 6 − 1 when at least 24 samples; none below (add samples) |
| `model.calibration_set` | ROIs and pixels of the fit | | |
| `predict.no_rois` / `predict.rois_ready` | models exist; no prediction ROI / the number the newest model can predict (none when it refuses them all); when predicted with the newest model and none is outside, "all lie within" it | info | `predict_rois` with the newest model |
| `predict.rois_refused` | prediction ROIs the newest model refuses (another source format, a reference correction it cannot use), with the first one's reason; from the same cached prediction (decided 2026-12-01, review) | attention | `select_roi` (the first one named) |
| `predict.rois_outside` | prediction ROIs outside the newest model by `RoiStatistics.outside_model` (prediction-runtime contract, Prediction ROIs); none for a model without calibration shares at 0.95 | attention | `select_roi` (the first one named) |

Not a check: reflectance clipped by the reference correction. Values above
the white reference are light reflected directly from the surface (specular
reflection, glare); they need no action, and the DModX exclusion removes
those pixels (decided 2026-11-18). The conversion still counts and logs them
(dataset-reference-correction contract).

## Callback contract

Required behavior:

- prediction progress is reported through a plain callable receiving
  `PredictionProgressEvent` value objects, as defined by
  `prediction-runtime-contract_v3.md`
- cancellation is requested through a plain boolean-returning callable;
  cancellation raises `CancelledError` and discards staged artifacts
- no service signature may require a Qt type; the viewer adapts callables to
  signals on its side of the boundary (`_jobs.py`), never the reverse

## Notebook rules

Required behavior:

- metadata-first project inspection must work in a notebook without loading
  ROI spectra or prediction arrays (`load_project_store` defaults)
- heavy arrays are pulled explicitly through the lazy loaders when needed
- plotting uses the matplotlib functions in `enginir.visualization`; no
  workflow step requires the viewer for visual inspection
- long-running fits and predictions must be usable synchronously (blocking
  call with callbacks); background threading is a caller decision, not a
  service requirement

## Viewer relationship

- `enginir.viewer.open_viewer` and `enginir.viewer.open_project` are Qt entry
  points and are not part of the headless surface
- `ProjectState` is a Qt-side wrapper around `Project`: it delegates every
  workflow operation to it and adds only Qt signals and presentation state; it
  holds no workflow rule of its own
- workflow rules defined by the other v3 contracts (attachment validation,
  eager writes, placeholder rules) bind headless callers exactly as they bind
  the viewer

## Required tests

- importing the headless packages must not import Qt (asserted in a clean
  interpreter)
- the end-to-end v3 workflow — create, persist, hydrate, build, fit, predict —
  must have test coverage that never constructs a QApplication
- the facade rules (names, derived objects, failures) each have a test, and
  the documented workflow example runs as a test

## Public surface and stability

Decided 2026-12-23 for 2.0: other programs build on engiNIR, so what they may rely on is
stated.

- **Stable through 2.x** (changed or removed only in 3.0): every name in `__all__` of
  `enginir`, `enginir.errors`, `enginir.io`, `enginir.preprocessing`, `enginir.models`,
  `enginir.validation` and `enginir.visualization`; `Project`, `Method` and the objects they
  return with their public members, `ModelLimits`, `RoiPrediction` and its results included;
  and the widgets of `enginir.viewer` that the viewer contract names
- **Advanced:** `enginir.io.project_store`, the services of `enginir.modeling` and
  `enginir.prediction`, the constructors of the typed objects of `enginir.project`,
  `Project.save_*` with the other id-based members of `Project`, and `Prediction.result`.
  For tools that keep their own bookkeeping; a minor release may change them, and the
  changelog says so
- **Internal:** every module and name that starts with `_`, and the rest of `enginir.viewer`
- a minor release may add names, parameters with a default, fields of a result and members
  of an enumeration-like text (a new model type); a program must not rely on their absence
- every type that a public member of `Project`, `Dataset`, `Model`, `Prediction` or
  `StoredPrediction` takes or returns can be imported from a public package
- an argument that names an ROI, a target, a model or a dataset takes the object or its name
  (a dataset: its path); an argument `..._id` takes an id. Without a name, `project.model()`
  is the only active model and an error when there are none or several
- long calls take `progress(done, total)` and `cancel() -> bool`

## Errors

Decided 2026-12-23 for 2.0: `enginir.errors`.

- every error about an input, a file or a project is an `EnginirError`, and also the built-in
  error of its kind: `InvalidInputError` and its subclasses `DataFileError`,
  `ProjectFormatError`, `ProjectRelationshipError` and `IncompatibleInputError` are a
  `ValueError`, `NotFoundError` a `KeyError`, `MissingFileError` a `FileNotFoundError`,
  `ExistingFileError` a `FileExistsError`, `DamagedFileError` an `OSError`, `CancelledError` a
  `RuntimeError`. The text is meant to be shown
- a call that no input can make right (a name and an id at once) is a `TypeError`; errors of the
  operating system and of HDF5 keep their class
- the record in the log is engiNIR's own, whoever called: silent while logging is off, in
  engiNIR's log file while it is on

## Out of scope for v3

- a stable plugin or extension API
- remote/async execution services
- notebook widgets or IPython display integrations
- command-line tools beyond the viewer launcher, `enginir-migrate` and `enginir`
  (`method-contract_v3.md`)

## Acceptance criteria

This contract is implemented correctly when:

- the complete scientific workflow runs from a plain Python script with Qt
  absent
- the headless packages import without Qt in a clean interpreter
- projects produced headless and through the viewer are indistinguishable v3
  files
- progress and cancellation work with plain callables
- no scientific validity rule exists only in a viewer widget or `ProjectState`
- a complete workflow (create, add dataset, add target, add ROIs, fit,
  predict) takes one call per step through `Project`, with no hand-built ids,
  timestamps, provenance or bookkeeping objects
