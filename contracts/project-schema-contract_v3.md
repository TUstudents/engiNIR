# Project schema contract v3

## Status

- Version: `v3`
- Status: active contract for engiNIR 2.0; the file format `enginir-2.0` is the
  only format engiNIR reads and writes (Compatibility policy)
- Scope: project-level persistence structure, object ids, relationships, required HDF5 groups, the compatibility policy

## Goal

Define the concrete project-level schema contract that ties together:

- dataset identity and reference correction
- persisted ROIs
- target definitions and assignments
- preprocessing recipes
- calibration sets
- models
- prediction runs
- the audit trail

This contract exists so the project file becomes the persistent scientific
workspace, not just a loose container of ROI blobs and model artifacts.

## Core decisions

- the project file is the authoritative persistence boundary for v3
- all first-class scientific objects are persisted inside the project file
- all first-class objects have stable ids
- references between objects must use ids, not user-facing names
- schema version is explicit and required
- metadata-only project hydration must be possible without loading heavy ROI or
  model/prediction artifact arrays into RAM
- the project schema must reflect the frozen contracts already defined in:
  - `dataset-reference-correction-contract_v3.md`
  - `project-dataset-attachment-contract_v3.md`
  - `roi-target-contract_v3.md`
  - `calibration-set-model-contract_v3.md`
  - `prediction-runtime-contract_v3.md`

## Problem this contract solves

Without a project schema contract, the system cannot reliably answer:

- which dataset a ROI came from
- which reference correction context was used for ROI extraction
- which target a model was fit against
- which preprocessing recipe and input contract a model requires
- which prediction run used which model and which dataset-local reference correction

The result would be a project file that stores data, but does not preserve the
scientific relationships needed for reproducibility.

## Project definition

A v3 project is a versioned file that persists the minimum scientific objects
required for:

- ROI-centric data collection
- explicit target assignment
- reproducible model fitting
- reproducible prediction

The project file must be sufficient to reconstruct:

- dataset references used by the project
- active reference correction records for those datasets
- persisted ROIs and their provenance
- target definitions and assignments
- preprocessing recipes
- calibration sets
- models
- prediction runs

v3 workflow note:

- the project file may exist as an empty scientific workspace before any
  dataset is attached to a viewer window
- creating a project must not implicitly create a dataset, reference correction, or ROI
- viewer workflow rules for project-only versus dataset-attached mode are
  defined in `project-dataset-attachment-contract_v3.md`

## First-class objects in v3

The following are first-class persisted objects:

- `ProjectMeta`
- `DatasetRecord`
- `ReferenceCorrection`
- `TrainingROI`
- `TargetDefinition`
- `TargetAssignment`
- `PreprocessingRecipe`
- `InputContract`
- `CalibrationSet`
- `ModelRecord`
- `PredictionRun`

These objects are persisted independently and connected by ids.

## Empty project rule

An empty project is valid in v3.

That means a newly created project may legally contain:

- `project_meta`
- empty top-level object groups
- no datasets
- no reference corrections
- no ROIs
- no targets
- no calibration sets
- no models
- no predictions

Required invariant:

- project creation initializes workspace structure only
- project creation must not infer scientific data from placeholder viewer state

## Object identity rules

### 1. Project identity

Required fields of `/project_meta`:

| Field | Value | Written |
|---|---|---|
| `project_id` | the project's stable id | once, at creation |
| `FileSchemaVersion` | `enginir-2.0`, the file format | once, at creation |
| `FileCreator` | `engiNIR <version>`, the software that created the file | once, at creation |
| `FileWriter` | `engiNIR <version>`, the software that last wrote the file | by every write |
| `created_at` | timestamp of creation | once, at creation |
| `updated_at` | timestamp of the last write | by every write |

Required invariants:

- every project file declares exactly one `FileSchemaVersion`; the reader
  requires the value `enginir-2.0` (Compatibility policy)
- `FileSchemaVersion` names the format, not the software: it changes only
  when a field becomes required, is removed or changes meaning. A new
  optional field does not change it (Schema validation and extra-field
  policy). Every engiNIR 2.x writes `enginir-2.0`; what a later 2.x adds that an
  earlier one would misread is named in `required_features` (Compatibility
  policy)
- `/project_meta/required_features/` names what a reader must know to read the
  project: one attribute per feature, its value the engiNIR version that brought
  it. It is empty in 2.0
- the compression of an array (gzip, Blosc) is the writer's choice and not
  part of the format; a reader decodes every compression engiNIR has
  written and registers the filters it needs itself (`hdf5plugin`). engiNIR
  1.7.3 writes Blosc-Zstandard
- `<version>` is the installed package version (`enginir.__version__`),
  never typed in; a development build is written as it is (e.g.
  `1.5.1.dev3+g1234abc`). `FileCreator` and `FileWriter` are informational:
  they are shown and logged, and never decide whether a file is read
- `FileWriter` and `updated_at` are set together after every successful
  write; a failed write changes neither, and reading changes nothing
- every stored timestamp (`created_at`, `updated_at`, the objects'
  `created_at`, `import_timestamp` and `assigned_at`) is ISO 8601 in UTC
  with an explicit offset and microseconds
  (`2026-11-12T09:56:05.852000+00:00`); the reader refuses a timestamp
  that does not parse or has no offset

The three CamelCase names are deliberate (decided 2026-11-12); every other
stored name is snake_case.

### 2. Stable ids

Every first-class object must have a stable id persisted in the project.

Examples:

- `dataset_id`
- `reference_correction_id`
- `roi_id`
- `target_id`
- `recipe_id`
- `input_contract_id`
- `calibration_set_id`
- `model_id`
- `prediction_run_id`

Required invariant:

- object references inside the project must use ids, not user-facing labels

### 3. Labels versus ids

User-facing names remain mutable and non-authoritative.

Examples:

- ROI `name`
- target `name`
- model display name

Required invariant:

- changing a user-facing label must not change object identity

### 4. Preprocessing recipe identity and schema

A persisted preprocessing recipe is an executable scientific value object.
Its stable `recipe_id` is the `{recipe_id}` path component under `/recipes`;
the id is not duplicated inside the recipe payload.

Every persisted recipe requires these eight fields:

- `filter`: one of `none`, `sg_smooth`, `sg_d1`, or `sg_d2`
- `sg_window`: odd integer greater than or equal to 3
- `sg_polyorder`: integer greater than or equal to 1 and less than `sg_window`
- `snv`: boolean
- `msc`: boolean
- `emsc`: boolean
- `detrend`: boolean
- `detrend_order`: non-negative integer

All eight fields are required even when a switch is false or `filter` is
`none`. Python defaults are construction conveniences, not missing-field
defaults for persisted projects.

The recipe also has these fields, all required as well. A field that has
no effect is normalized to its default before the id is computed, so equal
recipes have equal content and ids:

- `sg_edges`: `drop` or `interp`, how a Savitzky-Golay filter treats the
  first and last ⌊`sg_window`/2⌋ bands. `drop` removes them (the spectra get
  K − 2⌊`sg_window`/2⌋ bands, as in SIMCA); `interp` keeps them, extrapolated
  by the polynomial of the first and last window. New recipe objects
  default to `drop`. Without a Savitzky-Golay filter the field has no
  effect and is normalized to `drop`.
- `asls` (boolean), `asls_lambda` (positive real), `asls_p` (real,
  0 < p < 0.5), `asls_iterations` (integer ≥ 1): asymmetric least-squares
  baseline correction. With `asls` false the other three have no effect and
  are normalized to their defaults (10000, 0.001, 10). `asls_lambda` and
  `asls_p` are finite and normalized to float (float64 attributes),
  `asls_iterations` to int, before the id is computed, so `10000` and
  `10000.0` give the same recipe and id.
- `bands_keep`, `bands_exclude`: lists of inclusive `[low, high]` ranges on
  the recipe's axis after the Savitzky-Golay step, in the unit `bands_unit`
  (wavelengths, wavenumbers, or for data with neither the band numbers of the
  dataset, i.e. the input index 0 … K − 1, so dropping edges does not renumber).
  A band is
  selected when it lies in a keep range (or the keep list is empty) and in
  no exclude range. λ is the axis value as stored (float32 for an input
  contract) converted to float64; a band lies in a range when
  low − τ ≤ λ ≤ high + τ, with τ = 10⁻³ times the smallest band spacing of
  the axis (10⁻⁶ for a single band), so a typed bound equal to a stored
  float32 wavelength matches it. Normalized before the id is computed,
  independent of any axis: each pair ordered (low ≤ high), the ranges
  sorted by low, a range merged with the previous one when its low ≤ the
  previous high (exact float64 comparison; ranges one band apart stay
  separate), values finite and float. Stored as float64 datasets of shape
  (n, 2); an empty list is a dataset of shape (0, 2). Empty lists select
  every band.
- `bands_unit`: the unit of the ranges (Spectral axes). A fit stores the unit of its
  input contract's axis and converts ranges given in nm for spectra in cm⁻¹ and the
  other way round (`PreprocessingRecipe.in_unit`); ranges in a unit that does not
  convert are refused. An empty string without ranges, and in a converted project for
  ranges no model was fitted with (engiNIR 2.0). It counts for the id only with ranges,
  so a recipe without them keeps the id of engiNIR 1.x

Reading: a recipe missing any field is refused with a logged error, and so
is an `sg_edges` value other than `drop` or `interp`. Writers store every
field normalized (a field without effect holds its default); the reader
checks that every field is present and allowed, not that it is normalized.
"The same content" below compares the normalized stored recipe with the
normalized new one. A recipe given to the API as a mapping is the persisted
form and must have every field.

The execution order is AsLS, Savitzky-Golay, SNV, MSC, EMSC, detrending,
then band selection for the enabled steps. AsLS fits, for every spectrum z, the
baseline b that minimizes Σᵢ wᵢ(zᵢ − bᵢ)² + λ Σᵢ ((Δ²b)ᵢ)², i.e. solves
(W + λDᵀD) b = W z, with Δ² (D) the second difference over the band index
(unit spacing; wavelength values are not used) and weights from the
previous solve (start: all 1). Exactly `asls_iterations` solves are done
(no early stop); the step returns z − b. When the signal unit is
`Absorbance` (peaks point up, the baseline lies under the spectrum) the
weights are p where zᵢ > bᵢ and 1 − p otherwise; for `Reflectance` and `DN`
(absorption bands are dips, the baseline lies over the spectrum) the step
is AsLS of −z, negated: weights p where zᵢ < bᵢ and 1 − p otherwise. A
recipe with AsLS cannot be applied without a signal unit. The signal unit
is the model's (its input contract), so fitting and prediction use the same
direction. λ is applied as given, not rescaled with the band count; the
stiffness grows roughly with K⁴, so a camera with more bands needs a larger
λ. AsLS runs on the full input axis (before Savitzky-Golay); input and
output are float32, the solver works in float64. AsLS and Savitzky-Golay
act on each spectrum alone (stateless).

Band selection is the last step: SNV, MSC and EMSC references and Detrend
see every band after Savitzky-Golay, and the selection keeps the selected
columns (stateless, no effect on the MSC or EMSC state). A range that
selects no band of the axis is logged as a warning, once per range and
axis in a session (fit, prediction or replay); a recipe that selects no
band is refused when it is applied, and a fit refuses a given (fixed)
number of components larger than the selected band count. The selected
axis may have gaps.

A recipe with `sg_edges = drop` or a band selection changes the number of
bands: its output axis is the input axis without the dropped and the
unselected bands (`output_wavelengths`, with the input band indices
`output_band_indices`).
SNV, MSC and EMSC references and Detrend use the axis after Savitzky-Golay
(fewer bands only with `sg_edges = drop`); the model (coefficients,
loadings, `x_mean`, `x_std`, `rotations`, stored `wavelengths` of
`prediction_model` and `diagnostics`), K in the DModX, s0, DCrit and DModXPS
formulas (as SIMCA's K = 86 of 100 bands for a 15-point window),
preprocessed ROI spectrum summaries and plots, and prediction use the
output axis after band selection; the input contract keeps the input bands.

Recipe timestamps and other additional recipe parameters are not part of
the v3 recipe schema. They follow the project extra-field policy: warn and
discard. A future executable parameter requires a new explicit contract rather
than being silently retained.

Recipe identity is content-stable. Once `/recipes/{recipe_id}` exists, saving
the same normalized content is idempotent, but changing any executable field
under that id is forbidden. Changed preprocessing requires a new `recipe_id` so
existing calibration sets, models, and prediction runs cannot be reinterpreted.

### 5. Content immutability of stable ids

The recipe rule generalizes: a stable id must not silently change its
scientific content. Writers enforce, per object:

- a copy into another project (`Project.copy_model`, 1.8.6) keeps each object's
  id; an object the target has already is the same object when its attributes
  are equal, but for labels and locations (names, sample labels, ROI roles, a
  dataset's paths, label, display orientation, wavelength table and active
  reference correction, a
  model's retirement), and its arrays have the same shapes and dtypes (pixels
  are not compared: ids are random, a same id is the same origin); else the copy
  is refused before anything is written

- re-saving an existing id with identical persisted content is an idempotent
  no-op and always allowed
- re-saving an existing id with changed content is rejected with a logged
  error, except for the mutable label fields (`TrainingROI.name`,
  `TargetDefinition.name`, `ModelRecord.name`), which may change freely without
  affecting identity; an empty `ModelRecord.name` means no name
- `TrainingROI.sample` (an empty string means no label) is also a label, but
  it is set, changed or cleared only by its own writer (`save_roi_samples`), in place; re-saving an
  ROI never changes or removes it (a re-save whose `sample` differs from the
  stored one is changed content)
- `TrainingROI.role` (`calibration` | `prediction` | `excluded`) is set when the
  ROI is created; afterwards only `save_roi_roles` changes it, in place; a re-save
  whose `role` differs from the stored one is changed content. `excluded_reason`
  is stored with `excluded` and removed with it (engiNIR 2.0)
- changed scientific content requires a new id

Explicit exceptions, each already governed by its own contract rule:

- `ReferenceCorrection`: replacing a dataset's single active reference correction
  stores a new object and moves the dataset's
  `active_reference_correction_id`; the old one stays for its ROIs (`dataset-reference-correction-contract_v3.md`).
  Replacing it together with the ROIs stores new ROIs under new ids and removes
  the ones they replace, in one write and only while nothing uses them (engiNIR 1.10)
- `TargetAssignment`: updating the value of an existing `(roi_id, target_id)`
  pair is the documented editing model (`roi-target-contract_v3.md`)
- prediction staging: `initialize`/`write`/`finalize`/`discard` mutate the
  staged group under `/staging/` (§7); a finalized run in `/predictions` and
  the one-shot prediction writer are immutable like other objects
- `DatasetRecord.source_path` and `relative_path`, and with them the size and time of
  the file (`source_size_bytes`, `source_modified_at`): the path is a location, not
  identity. They may be updated after `Locate File...` has verified the
  file against the dataset and against the stored raw pixels of its ROIs
  (`project-dataset-attachment-contract_v3.md`, Missing and moved files)
- `DatasetRecord.flip_frames`, `flip_rows`: how a dataset is shown (frames
  right to left, rows bottom to top), display data like `label`: stored only
  when set, a missing or malformed one reads `False`; changed in place only
  by `save_dataset_orientation` (`Dataset.set_orientation`), never compared
  by a re-save or a copy, and nothing else of the dataset, its ROIs or models
  changes with them (decided 2026-12-09, 1.9.0; `project-dataset-attachment`,
  Display orientation)
- `DatasetRecord.frame_size_mm`, `row_size_mm`: the size of a pixel along and across the
  scan, display data like the flips: both stored or neither, a missing or malformed size
  reads as not known; changed in place only by `save_dataset_pixel_size`
  (`Dataset.set_pixel_size`), never compared by a re-save or a copy (1.10.1;
  `project-dataset-attachment`, Pixel size)
- `DatasetRecord.label`: a short display name the user gives a dataset
  ("Layer 7"); a mutable name like every name, set by `Dataset.set_label`,
  shown instead of the file name where datasets are listed (engiNIR 1.6)
- `DatasetRecord.sensor_name`: the camera, named by the user; optional, set by
  `save_dataset_sensor` (`Dataset.set_camera`), never compared by a re-save or a
  copy (engiNIR 2.0)
- `TargetDefinition.classes`: classes are added at the end of a class target's list
  (`Project.add_class`); a stored class never moves, changes or goes, because a
  value is its position in the list (engiNIR 2.0)
- the wavelength axis of a dataset whose file stores no wavelengths, and of
  its ROIs: `Dataset.set_wavelengths` replaces band numbers 0 … n − 1 with
  the wavelengths of a wavelength table in nm and records the table's name and id
  on the dataset (`wavelength_table`, `wavelength_table_id`). Only band
  numbers are replaced, all of the dataset's ROIs together, and pixels,
  values and every other field stay. Models keep the axis of their input
  contract (`project-dataset-attachment-contract_v3.md`, Files without
  wavelengths; engiNIR 1.7.2)
- `TargetAssignment` removal: deleting the assignment of a `(roi_id,
  target_id)` pair returns it to "no value" (`roi-target-contract_v3.md`)
- **retiring a model** (decided 2026-11-22, engiNIR 1.7.7; direction ICH Q14:
  a model is a record and is never removed) is the one change of a stored
  model's content. `Model.retire(reason)` sets `retired_at`, `retired_reason`
  (§8; may be empty) and `retired_enginir` and, in the same write, deletes the
  model's per-pixel diagnostics: the training scores (`x_scores_` for PLS,
  `scores_` for PCR), `t2` and `dmodx` of every calibration pixel under
  `artifact_refs/diagnostics`, named, never chosen by their length. The
  predictive core (`prediction_model`), the metrics, the per-band and per-ROI
  diagnostics, the cross-validation outputs, the exclusion record, the
  calibration set, the input contract and the recipe stay. A retired model
  stays retired (no reactivation); it is not listed with the active models,
  predicts nothing (`Model.predict`, `predict_rois` refuse it) and is not
  checked; `refit` gives the same model again as a new model. The fields are
  absent on an active model, so active models keep their content.
  The format stayed `enginir-1.7` (decided 2026-11-23): engiNIR 1.7.6 and
  older ignore the three fields with a logged warning ("Ignoring unknown
  field(s)") and treat a retired model as active, so they list it and predict
  with it. Retirement is enforced from engiNIR 1.7.7 on
- **removing a dataset** (decided 2026-11-22, engiNIR 1.7.7):
  `Project.remove_dataset` deletes a dataset and its reference corrections in
  one write, only when no ROI, calibration set, stored prediction or
  prediction being written (`/staging`, from 1.9.2) refers to it (refused
  naming them; nothing is written). A prediction is staged and stored only
  while its dataset is in the file (a stored prediction without its dataset
  stops the project from opening; decided 2026-12-12). The data file is never
  touched; the file can be added again, e.g. with other references or another
  binning (a dataset's binning still never changes)
- **compacting** (decided 2026-11-23, engiNIR 1.7.7): HDF5 does not shrink a
  file when data are deleted. `Project.compact` copies every group, array and
  attribute as stored into a new file beside the project, checks that it opens
  in the current format and replaces the project in one rename; the content is
  unchanged. Nothing changes if it fails

## Required object relationships

These references are mandatory in v3.

### Dataset and reference correction

- `ReferenceCorrection.dataset_id -> DatasetRecord.dataset_id`

v3 rule:

- one dataset has exactly one active reference correction spec in v3
- identical executable reference correction content for the same dataset should resolve to
  one reference correction id instead of repeated duplicate records

v3 identity rule:

- reference correction ids must be unique across the whole project, not only within one
  dataset subtree, because ROIs and prediction runs refer to reference corrections by
  `reference_correction_id` alone
- the reader rejects a project where two dataset subtrees persist the same
  reference correction id
- the writer refuses such a write before it happens: saving a reference
  correction under an id of another dataset, under an unknown dataset, or with
  different content under a stored id is refused; saving identical content
  again only makes it the active one
- a persisted dataset `active_reference_correction_id` must reference an existing
  reference correction owned by that dataset; the reader validates this during
  hydration

### ROI relationships

- `TrainingROI.dataset_id -> DatasetRecord.dataset_id`
- `TrainingROI.reference_correction_id -> ReferenceCorrection.reference_correction_id`

### Target relationships

- `TargetAssignment.roi_id -> TrainingROI.roi_id`
- `TargetAssignment.target_id -> TargetDefinition.target_id`

### Calibration-set relationships

- `CalibrationSet.roi_ids -> TrainingROI.roi_id[]`
- `CalibrationSet.target_id -> TargetDefinition.target_id`; empty for the calibration set
  of a PCA, which has no target (engiNIR 2.0)
- `CalibrationSet.preprocessing_recipe_id -> PreprocessingRecipe.recipe_id`
- `CalibrationSet.dataset_ids -> DatasetRecord.dataset_id[]`

v3 coverage invariant:

- `dataset_ids` must contain the `dataset_id` of every included ROI that
  resolves in the project; validation rejects a calibration set whose live ROI
  references a dataset missing from `dataset_ids`

### Model relationships

- `ModelRecord.calibration_set_id -> CalibrationSet.calibration_set_id`
- `ModelRecord.input_contract_id -> InputContract.input_contract_id`
- `ModelRecord.fit_spec/folds/groups` has one entry per ROI of its calibration set's
  `roi_ids`, and its values are well-formed fold-group indices
  (`calibration-set-model-contract_v3.md` §7); a run that breaks this is
  rejected when the project is read

v3 note:

- the selected target and recipe are reached through the calibration set

### Prediction-run relationships

- `PredictionRun.dataset_id -> DatasetRecord.dataset_id`
- `PredictionRun.reference_correction_id -> ReferenceCorrection.reference_correction_id`
- `PredictionRun.model_id -> ModelRecord.model_id`
- `PredictionRun.input_contract_id -> InputContract.input_contract_id`
- `PredictionRun.preprocessing_recipe_id -> PreprocessingRecipe.recipe_id`
- a prediction run's input contract equals its model's, and its recipe equals
  the recipe of the model's calibration set; a run naming another one is
  rejected when the project is read

## Required top-level project structure

v3 requires these top-level groups:

```text
/
  project_meta/
  datasets/
  targets/
  target_assignments/
  recipes/
  input_contracts/
  rois/
  calibration_sets/
  models/
  predictions/
  transfers/
  audit_trail/
```

Required invariants:

- all top-level groups exist even if some are empty; `/predictions` stays
  empty unless a script stores a prediction (Open questions §1); `/transfers`
  is empty in 2.0, room for the calibration transfers of 2.1
- one optional group, `/result/`, exists in the result file of a method run
  only (`method-contract_v3.md`); it is written once and never changed. The file is
  otherwise a project like any other: it can be changed, and its audit trail records it
- one optional top-level group, `/staging/`, holds staged prediction writes
  that are not finalized yet (§7); it is not an extra field

## Hydration and memory rules

The schema must support two distinct read patterns in v3:

1. metadata hydration
2. heavy array hydration

Required v3 rule:

- project/browser/Properties/workspace open must be metadata-first by default

That means the canonical reader must support loading:

- ROI metadata without materializing `/rois/{roi_id}/spectra`
- ROI metadata without materializing `/rois/{roi_id}/reference_spectra/*`
- model/prediction metadata without materializing nested `artifact_refs` arrays

Examples of heavy arrays that may remain disk-backed until explicitly needed:

- ROI `spectra`
- ROI-local dark/white `reference_spectra`
- model CV outputs
- fitted model numeric arrays
- prediction `y_pred`
- prediction `preview_map` or other display-oriented map pyramids

Required invariant:

- metadata-only inspection or mutation must not require those arrays to be read
  eagerly

Allowed v3 implementation pattern:

- one metadata-first reader plus explicit lazy-load helpers for heavy arrays
- large prediction artifact helpers that can read bounded slices/chunks without
  hydrating the complete output array
- integrity checks over stored array shape and dtype during metadata-first
  open, using HDF5 dataset metadata only; the reader must reject ROI groups
  whose stored spectra, wavelengths, or reference correction-reference shapes
  contradict their metadata, without materializing the arrays

## v3 HDF5 shape basis

The minimum object layout is:

```text
project.h5
|
+-- /project_meta/
|   +-- @project_id
|   +-- @FileSchemaVersion   "enginir-2.0"
|   +-- @FileCreator         "engiNIR <version>"
|   +-- @FileWriter          "engiNIR <version>"
|   +-- @created_at
|   +-- @updated_at
|   +-- /required_features/  @{feature} = the engiNIR version that brought it (empty in 2.0)
|
+-- /datasets/{dataset_id}/
|   +-- @source_path
|   +-- @relative_path       (display data; "" when not computable)
|   +-- @source_size_bytes   (size and modification time of the file when it was added or
|   +-- @source_modified_at   located, UTC; absent when not known)
|   +-- @label               (display data; the user's short name, "" for none)
|   +-- @wavelength_table    (display data; the wavelength table's name, "" for none)
|   +-- @wavelength_table_id (display data; its content id, "" for none)
|   +-- @binning             (content; k for k x k binning, stored only when above 1)
|   +-- @sensor_name         (optional; the camera, set by the user)
|   +-- @source_format
|   +-- @source_modality
|   +-- @cube_shape
|   +-- @n_bands
|   +-- @import_timestamp
|   +-- wavelengths
|   +-- @wavelength_unit     nm | cm-1 | raman_shift | band_index | unknown (Spectral axes)
|   +-- @wavelength_unit_in_file  (display data; what the file calls its unit)
|   +-- /loader_metadata/
|   +-- /reference_corrections/{reference_correction_id}/
|       +-- @mode
|       +-- @output_signal_unit
|       +-- @black_level
|       +-- @white_level
|       +-- /dark_ref_source/    link to the file: @path, @relative_path, @first_frame,
|       |                          @last_frame, @note, @size_bytes, @modified_at
|       +-- /white_ref_source/   the same
|       +-- dark_ref_data        averaged over the frames, (rows, bands) or (bands,)
|       +-- white_ref_data
|       +-- @created_at
|
+-- /rois/{roi_id}/
|   +-- @dataset_id
|   +-- @reference_correction_id
|   +-- @name
|   +-- @sample              optional sample label (mutable)
|   +-- @role                 calibration | prediction | excluded (mutable, save_roi_roles)
|   +-- @excluded_reason     stored only with role excluded
|   +-- @source_file
|   +-- @n_pixels
|   +-- @created_at
|   +-- @spatial_bounds
|   +-- wavelengths
|   +-- @wavelength_unit
|   +-- spectra
|   +-- /reference_spectra/
|       +-- dark             one spectrum per sensor row of the ROI, (rows, bands)
|       +-- white
|   +-- /provenance/
|
+-- /targets/{target_id}/
|   +-- @name
|   +-- @unit
|   +-- @value_type          float | class
|   +-- classes              class targets only: the names, in order (mutable at the end)
|   +-- @missing_value_policy
|   +-- @created_at
|
+-- /target_assignments/{target_id}/{roi_id}
|   +-- @value
|   +-- @assigned_at
|
+-- /recipes/{recipe_id}/
|   +-- @filter
|   +-- @sg_window
|   +-- @sg_polyorder
|   +-- @snv
|   +-- @msc
|   +-- @emsc
|   +-- @detrend
|   +-- @detrend_order
|   +-- @sg_edges, @asls, @asls_lambda, @asls_p, @asls_iterations (Object identity rules §4)
|   +-- bands_keep, bands_exclude (float64 (n, 2) datasets, n ≥ 0, Object identity rules §4)
|   +-- @bands_unit          ("" without ranges)
|
+-- /input_contracts/{input_contract_id}/
|   +-- input-contract fields / attrs
|
+-- /calibration_sets/{calibration_set_id}/
|   +-- @target_id
|   +-- @observation_unit
|   +-- @target_level
|   +-- @grouping_unit
|   +-- @validation_unit
|   +-- @weighting_policy
|   +-- @reporting_level
|   +-- @roi_aggregation
|   +-- @preprocessing_recipe_id
|   +-- roi_ids
|   +-- dataset_ids
|   +-- @created_at
|
+-- /models/{model_id}/
|   +-- @calibration_set_id
|   +-- @input_contract_id
|   +-- @model_type
|   +-- @name                optional display name
|   +-- hyperparameters
|   +-- cv_spec
|   +-- fit_spec
|   +-- software            engiNIR, numpy, scipy, scikit-learn versions of the fit
|   +-- metrics
|   +-- fitted artifacts
|   +-- @created_at
|   +-- @retired_at          stored only on a retired model (ISO 8601), with
|   +-- @retired_reason      the reason ("" when none was given) and
|   +-- @retired_enginir     the engiNIR version that retired it
|
+-- /predictions/{prediction_run_id}/
    +-- @dataset_id
    +-- @reference_correction_id
    +-- @model_id
    +-- @input_contract_id
    +-- @preprocessing_recipe_id
    +-- @created_at
    +-- /artifact_refs/
        +-- @source_path
        +-- @output_dtype
        +-- @prediction_shape
        +-- @spatial_shape
        +-- @spatial_map_shape
        +-- @output_axis
        +-- @output_index
        +-- @output_names
        +-- @chunk_size
        +-- @n_chunks
        +-- @completed_chunks
        +-- @clip_low_count
        +-- @clip_high_count
        +-- y_pred
        +-- preview_map (optional)

/transfers/                    (empty in 2.0)

/audit_trail/                  (§8)
    +-- entries                one JSON text per change, only appended
    +-- hashes                 its SHA-256, 64 characters per entry
    +-- @last_hash

/staging/{prediction_run_id}/  (optional; a staged prediction write, §7)
/result/                       (optional; a method run, method-contract_v3.md)
```

Prediction runtime metadata (source path, dtype, shapes, output-axis
selection, chunking counters, clipping telemetry) is persisted as attributes on
`/artifact_refs/`, alongside the artifact datasets. There is no separate
`/runtime/` subgroup in v3. The attribute table, with the core attributes a
stored prediction must have and the optional telemetry, is in
`docs/hdf5_format.md` §3.9; the attributes shown above are examples.

`y_pred` is the prediction data array; `spatial_map_shape` gives its
spatial interpretation. No second `spatial_map` copy is stored.

## Required schema semantics

### 1. Project metadata

`/project_meta/` must store:

- project identity
- `FileSchemaVersion`, `FileCreator` and `FileWriter`
- timestamps

This is mandatory (Object identity rules §1).

### 2. Dataset-local reference correction storage

Reference correction must live under the dataset that owns it.

v3 requirement:

- reference correction is not a project-global free-floating object

Therefore:

- `/calibration/` at project root is not the target v3 contract shape

### 3. Explicit target storage

Target definitions and assignments must be independent objects.

v3 requirement:

- the schema must not depend on a single `@y_value` stored directly on each ROI as the core target model

### 4. Explicit calibration-set semantics

Calibration-set semantics must be stored directly.

v3 requirement:

- the schema must persist `observation_unit`, `target_level`, `grouping_unit`, `validation_unit`, `weighting_policy`, `reporting_level`, and `roi_aggregation`

### 5. Models are not just fitted arrays

Model artifacts alone are not enough.

v3 requirement:

- a model must persist the references and semantics needed to interpret those artifacts
- reading a model for navigation or summary display must not require eager
  hydration of all fitted numeric artifacts

### 6. Prediction provenance must be explicit

A prediction map is not meaningful without provenance.

v3 requirement:

- every prediction run must reference:
  - prediction dataset
  - applied reference correction
  - model
  - input contract
  - preprocessing recipe
- reading a prediction run for navigation or summary display must not require
  eager hydration of `y_pred`
- a completed prediction run must store runtime/artifact metadata sufficient to
  interpret output shape, dtype, target/unit, source path, and chunking strategy
  without reading the output datasets
- a completed multi-output prediction run stores output-axis metadata, so the
  UI can select a target/output explicitly (telemetry; a run without it is
  shown without an output selector)
- wavelength metadata may be stored for diagnostics, but completed prediction
  runs do not need wavelength proof to be considered valid
- a completed corrected prediction run stores its reflectance clipping counts
  (0 when nothing was clipped)
- failed or partial prediction output must not be indistinguishable from a
  finalized prediction run

### 7. Staged prediction writes

A stored prediction (low-level persistence only, Open questions §1) is
either written in one operation or staged:

- a staged write refuses an id that already exists in `/predictions` or
  `/staging`; one writer at a time works on a project file
- the staged write path creates `/staging/{prediction_run_id}/`, writes the
  artifact datasets and chunks there, and finalizes by moving the group to
  `/predictions/{prediction_run_id}/` (a rename inside the file) after all
  required artifact writes and metadata succeeded; the writer counts the
  rows it wrote, and finalizing refuses a run with rows missing, which stays
  staged (decided 2026-12-01)
- `/predictions` therefore only ever holds complete runs; there is no
  lifecycle status attribute
- a failed or canceled staged write deletes its staging group
- a staging group left by a crash or power loss does not stop the project
  from opening: the reader ignores `/staging/` apart from one logged warning
  per group; only `discard_staged_predictions(path)` deletes such groups. It
  never touches `/predictions`, so it can never remove a finished run, and
  it is a write (it updates `FileWriter` and `updated_at`)
- nothing outside the staging writers reads `/staging/`

### 8. Audit trail

Every change of a project is recorded in the file, with who, when, what and why
(decided 2026-12-22, engiNIR 2.0).

- one entry per change, appended by the write that makes the change, so both are
  stored or neither; a change to the same value is none
- an entry holds: `number` (from 1), `at` (UTC), `user` (the account name),
  `computer` (its name in the network), `enginir`, `action` (`created`, `added`, `changed`, `removed`,
  `retired`, `converted`), `kind` and `object_id` of the object with its `name`
  then, `field`, `old`, `new` and `reason`. A later engiNIR may add fields: a reader
  passes over the ones it does not know
- recorded: the project's creation and conversion; datasets added and removed,
  their data file, active reference correction, wavelength table and camera;
  ROIs added, removed or made again, their role, name and
  sample label; targets, their classes and every target value; models added, renamed, retired; stored
  predictions; a method's result; objects copied from another project, with the
  id of that project
- not recorded: recipes, input contracts, calibration sets and reference
  corrections of their own, which never change and are named by the model, ROI or
  dataset that is recorded; and what changes no result: a dataset's label,
  display orientation and pixel size, compacting, and `/staging/`
- **a reason belongs** to changing or removing a target value that a stored model,
  active or retired, was fitted with, to excluding an ROI, to removing an ROI a
  model was fitted with, and to retiring a model. The viewer asks for it and changes
  nothing without one. A script gives `reason=` or works inside
  `Project.because(reason)`; without one the change is made, the entry's reason is empty
  and the log warns (decided 2026-12-23). Any other change may have a reason. Which
  changes these are is the library's rule (`value_change_needing_reason`,
  `removal_needing_reason`), not the viewer's
- `hashes` holds for each entry the SHA-256 of the hash before (64 zeros for the
  first) followed by the entry's text as stored; `@last_hash` repeats the last one. `Project.verify_audit_trail` names the first
  entry that was changed, moved or removed. Who can write the file can also write
  a new chain: protecting the file is the task of the storage, and engiNIR says so
  (`docs/user_guide/regulatory.rst`)
- entries are never changed or removed, neither by compacting nor by conversion; a
  project converted from an earlier format begins with one `converted` entry, for
  what happened before was not recorded
- engiNIR has no accounts and no signatures; the account name is that of the
  operating system

## Required serialization rules

### Arrays

Persist as datasets:

- wavelengths
- spectra
- dark/white references
- ROI ids where array form is useful
- dataset ids where array form is useful
- fitted numeric artifacts
- prediction vectors/maps/previews

A field is stored one way, whatever its length (decided 2026-12-23): the vectors whose
length is given by what they are (`FIXED_VECTORS`: the cube, map and source shapes and
`spatial_bounds`) are attributes, every other array is a dataset, also one with a single
value or none. (`enginir-1.7` stored vectors of up to 16 values as attributes.)

Every numeric dataset has a Fletcher-32 checksum per chunk (decided 2026-12-23), so HDF5
refuses to read an array of which a bit was damaged. The objects are written in the file layout
of HDF5 1.10 (decided 2026-12-23), whose object headers have checksums too: damage to an
attribute (a target value, a name, an ROI's position) or to a group is refused as well. The text
of a string dataset has none; that of the audit trail is covered by its hashes. The error names
the object and says to open a backup or another copy. The file itself has the header of HDF5
1.8: that of 1.10 marks a file as open for writing, and a program that dies while it writes
would leave a project that no program opens. Another program needs HDF5 1.10 (2016) or later.
The checksum is not a signature: a value written by another program has a valid one, and
engiNIR keeps no hash of the content.

v3 hydration rule:

- the existence of these datasets does not imply they must be loaded during
  metadata-first project open

### Scalars and small metadata

Persist as attributes where practical:

- ids
- timestamps
- enums
- units
- modes
- simple numeric metadata

### Structured metadata

Persist in dedicated subgroups or JSON-encoded fields when structure is non-trivial.

Examples:

- `loader_metadata`
- `hyperparameters`
- `cv_spec`
- `metrics`

v3 requirement:

- structure must be reconstructable without relying on implicit Python objects or pickled state

## Spectral axes

Decided 2026-12-23 (engiNIR 2.0).

- every stored axis (`wavelengths` of a dataset, an ROI, an input contract, a model's
  `prediction_model` and `diagnostics`) has its unit beside it, `wavelength_unit`:

  | Value | The axis |
  |---|---|
  | `nm` | wavelengths. Other lengths (µm, mm, Å) are converted when the file is read |
  | `cm-1` | wavenumbers, as the file gives them; not converted to nm |
  | `raman_shift` | cm⁻¹ from the laser line; never compared with wavenumbers |
  | `band_index` | the band numbers 0 … n − 1 of a file with neither |
  | `unknown` | the numbers of a file in any other unit |

- a dataset keeps the file's own name for its unit in `wavelength_unit_in_file`
- values are float32, in the band order of the file; an axis may run downwards
- axes are compared by `SpectralAxis.same_as` only: of one unit within 10⁻⁶, in nm and in
  cm⁻¹ as wavelengths within the rounding of float32 (3 · 10⁻⁷ of the value). A file in
  cm⁻¹ and one in nm with the same bands have the same axis: they can be one calibration
  set, and a model predicts either. An `unknown` axis is compared by its numbers
- an input contract, and with it a model and its band ranges, has the unit of the first
  calibration ROI
- plots, readouts and exports show an axis in its own unit

## Schema validation and extra-field policy

The reader reads only the format `enginir-2.0` (Compatibility policy).

Required read behavior:

1. scan the project structure before hydrating scientific objects
2. require `FileSchemaVersion = "enginir-2.0"`; refuse any other value, or
   its absence, before reading anything else. Then refuse a project whose
   `required_features` name one that this engiNIR does not know, naming the engiNIR
   version it needs
3. require every top-level group and every core field (Core and display
   data, below)
4. validate enum, shape, dtype, identity, and relationship invariants of the
   core
5. log and raise for a missing, malformed, or incompatible core field
6. log unknown extra groups, datasets, and attributes as warnings
7. ignore unknown extras rather than interpreting, copying, merging, or
   promoting them into current objects or artifact metadata

The scan applies at each schema object boundary: the root, project metadata,
and every identified dataset, reference correction, ROI, target, assignment, recipe,
input contract, calibration set, model, and prediction run. `/staging/` is
not scanned (§7). A field that
the current object schema does not declare is an extra at that boundary.

Declared structured fields are values, not additional object-schema
boundaries. Their internal keys remain extensible where their owning contract
permits it. Examples include `loader_metadata`, `hyperparameters`, `cv_spec`,
`metrics`, `artifact_refs`, and ROI provenance preview details. Their contents
must not be promoted to fields on the owning object.

### Core and display data

The reader is strict where a missing value would change a result, and
tolerant where a value is only shown.

**Core:** the reader refuses the project when one of these is missing or
malformed:

- `/project_meta` (Object identity rules §1)
- every id and every reference between objects
- datasets and their reference corrections (with `active_reference_correction_id`)
- ROIs: spectra, wavelengths and their unit, `spatial_bounds`, `n_pixels`, reference
  snapshots, `role`, `dataset_id`, `reference_correction_id`; the bounds hold
  exactly `n_pixels` pixels (an ROI is a rectangle of its dataset's binned
  cube), and an ROI whose reference correction has reference spectra has its
  `reference_spectra` (decided 2026-12-01)
- targets and target values
- every recipe field (Object identity rules §4)
- input contracts
- calibration sets
- models: `model_type`, `hyperparameters`, `fit_spec`, `software`, and the
  executable model in `artifact_refs/prediction_model` (coefficients,
  intercept, wavelengths and their unit, target names, projection data with the limits at
  SIMCA's 0.95 level `dcrit_095` and `t2_crit_095`, and the MSC/EMSC state its
  recipe needs, per step; `dcrit_099` and `t2_crit_099` are display data);
  the members are checked by name when the project opens, and their shapes by shape alone: the per-band vectors,
  the coefficients and the projection have one band count, the projection and
  `score_variances` one component count (decided 2026-12-01). The arrays are
  read when the model is used
- stored predictions: their references, `y_pred` (refused at open when
  missing, decided 2026-12-01), its shapes and dtype
  (`docs/hdf5_format.md` §3.9)

**Display data:** metrics, the component curve, the calibration
diagnostics, shares above the limits, coverage, `cv_spec` and `cv_outputs`,
the telemetry of stored predictions, and a dataset's `relative_path`, `label`,
`wavelength_table`, `wavelength_table_id` and `wavelength_unit_in_file`. A missing or malformed display
value never stops a project from opening: the reader logs it, and the
viewer shows "–" (or "not available") in its place and never fails on it.

**Undefined values.** Writers always write every field. A value that is not
defined in a given case is stored as "not defined": NaN for numbers (e.g.
`s0`, `dcrit_095` and `dcrit_099` when K − A < 1, `rmsee` when R − 1 − A < 1, the
two-component T²Crit when A < 2), an empty string for text, an empty array
for arrays (e.g. `artifact_refs/exclusion` without DModX exclusion).
Readers and the viewer treat NaN as "not defined", never as a number;
Python `None` is written the same way.

Extra-field tolerance covers additions, never older files. In particular:

- a file with another `FileSchemaVersion` is refused, whatever it contains
- there are no aliases for earlier field names or values
- a missing core field is refused; nothing is filled from a default. A model
  without `hyperparameters/algorithm` was written before engiNIR 1.6; it is
  shown as such and predicts from its stored arrays
  (`calibration-set-model-contract_v3.md` §7)
- objects are never transformed during project open
- writes emit only the current format and do not preserve unknown extras
- warning messages identify the project location and extra field names; repeated
  validation of the same location should be coalesced to avoid log flooding

A later engiNIR 2.x may add groups and fields: one that an earlier 2.x can pass over
without a wrong result needs nothing else; any other is named in `required_features`.

The executable model of a ModelRecord is stored exclusively in
`artifact_refs/prediction_model`. When the referenced recipe enables `MSC` or
`EMSC`, the payload must contain the required `preprocessing_state`. It is
core: the reader refuses a project whose model lacks it, and prediction
preflight also refuses an in-memory model without it; the state is never
refitted on prediction data.

Reference correction content hashes are derived comparison aids, not persisted
scientific fields in v3. Reference correction identity is determined from the canonical
executable fields; implementations may compute hashes in memory to accelerate
comparison but must not make a stored hash authoritative over that content.

## Required invariants

- `FileSchemaVersion` is `enginir-2.0`, and `FileCreator`, `FileWriter` and
  the timestamps follow Object identity rules §1
- every persisted id is unique within its object namespace
- all inter-object references resolve to an existing object
- every ROI references an existing dataset and reference correction
- every target assignment references an existing ROI and target
- every calibration set references existing ROIs, a target (none for a PCA), and a recipe
- the audit trail has one entry for every recorded change (§8), and its chain holds
- every model references an existing calibration set and input contract
- every prediction run references an existing dataset, reference correction, model, input contract, and recipe; the input contract and recipe are those of its model
- `/predictions` holds only complete runs, with unique ids; a staged write
  lives under `/staging/` until it is finalized (§7)
- wavelength metadata differences do not invalidate an otherwise completed
  prediction run

## Out of scope for v3

These are intentionally deferred:

- reading an earlier project format (Compatibility policy: none); `enginir-migrate`
  converts an `enginir-1.7` or `enginir-1.5` project into a new file
- multiple active reference correction variants per dataset
- project-external object registries as a requirement
- object-level version timelines beyond the audit trail (§8), user accounts and
  electronic signatures
- distributed or split project storage
- non-HDF5 backends

## Open questions after this decision

These remain open after the v3 project-schema contract.

### 1. Exact encoding of structured metadata

Resolved for v3:

- structured fields (`loader_metadata`, `hyperparameters`, `cv_spec`,
  `metrics`, `artifact_refs`, ROI `provenance`) persist as nested HDF5 groups:
  scalars and short strings become attributes, arrays become datasets, nested
  mappings become subgroups; undefined values follow Core and display data
  (NaN, empty string, empty array)
- no JSON blobs and no pickled Python state are used for these fields
- `hyperparameters` holds constructor keyword arguments for the normalized
  `model_type` backend, so the estimator is reconstructable as
  `Backend(**hyperparameters)`
- `cv_spec` persists what ran: the ROI-grouped CV `type`
  (`RoundRobinGroups`, `GroupKFold` or `LeaveOneGroupOut`), the requested
  strategy, the fold and group counts, and the frozen
  grouping/validation/reporting semantics
- `/predictions/{prediction_run_id}/` is optional: it is written only by the
  low-level writers when a script asks for it; the facade and the viewer do
  not store predictions or register predicted scans as datasets
  (`prediction-runtime-contract_v3.md`, Result handling)
- `fit_spec` persists what was requested: fold rule and fold groups (with
  the group index of every ROI as used), pixel subsample (count, seed,
  checksum) and DModX exclusion
  (`calibration-set-model-contract_v3.md` §7); every model has it
- scaling of X and Y is a constructor argument of the backend and lives in
  `hyperparameters` (`x_scaling`, and `y_scaling` for PLS)
- `software` persists the versions of engiNIR, numpy, scipy and
  scikit-learn that fitted the model (`calibration-set-model-contract_v3.md`
  §7)
- `metrics` persists ROI-aggregated primary metrics and `pixel_*`-prefixed
  secondary per-pixel diagnostics
- the concrete key tables are documented in `docs/hdf5_format.md` and must be
  kept in sync with the modeling service

### 2. Update semantics

Resolved for v3:

- updates follow the content-immutability rule in Object identity rules §5:
  idempotent re-saves and label-only changes overwrite in place; changed
  scientific content requires a new id
- reference correction replacement, target-assignment value updates, the
  ROI `role` and `sample` labels, and prediction staging are the documented
  in-place exceptions
- an ROI's `sample` label is a label-only change: it is set, changed or
  removed in place by `save_roi_samples`, never the ROI's other content
- only the audit trail is append-only (§8)

### 3. Compatibility policy

Decided for engiNIR 1.5 (2026-11-12): the reader is not backward
compatible. Decided for engiNIR 1.7 (2026-11-18) and kept in 2.0: a conversion
from the earlier formats.

- engiNIR 2.0 reads and writes only the format `enginir-2.0`, and every later
  engiNIR 2.x reads every project of an earlier 2.x directly; a later major version
  converts it (decided 2026-12-23). The tests keep one project per release
- in the other direction, an engiNIR 2.x opens a project of a later 2.x unless the
  project needs a feature it does not know (`required_features`): then the message says
  "needs engiNIR X.Y or later"
- the format is named by `FileSchemaVersion`; a file with any other value, or without the field,
  is refused before anything else is read, with one logged message naming
  the file's format and, when present, its `FileWriter`
- the reader has no reading rule for fields of earlier formats and repairs
  nothing
- an `enginir-1.7` (engiNIR 1.7 to 1.10) or `enginir-1.5` project (engiNIR 1.5.1
  to 1.6.1) is converted by the
  command `enginir-migrate SOURCE TARGET` (`enginir.io.migrate_project`),
  and the refusal message of such a file names the command. The conversion
  writes every object into a new file in the layout of `enginir-2.0` (New in format
  `enginir-2.0`, below), after an `enginir-1.5` project was brought to the names of
  `enginir-1.7`, and never changes the source; the audit trail begins with one
  `converted` entry (§8). It keeps `project_id`, `FileCreator`, `created_at` and every
  object id, value and array, and copies a root group of another program as it is; staged
  predictions are left out with a warning. It ends by reading the new file with the reader and removes it if that
  fails. The viewer offers the conversion when such a project is opened, with a new
  name next to the old file, which stays as it is
- a project of any earlier format must be created again
- an `enginir-2.0` project may contain extra fields; the reader warns and
  ignores them (Schema validation and extra-field policy)

#### New in format `enginir-2.0`

The groups `/audit_trail` and `/transfers`, the role `excluded`, class targets,
calibration sets without a target, the model types `OPLS`, `PCA` and `PLS-DA`, a
dataset's `sensor_name`, the optional group `/result`, `required_features`, checksums, the
unit of every spectral axis, and the size and time of linked files.

Renamed, in the file and in Python (decided 2026-12-23), because each now has the name
the viewer and the guides use (`terminology_v3.md`):

| `enginir-1.7` | `enginir-2.0` |
|---|---|
| `/sample_sets/`, `sample_set_id` | `/calibration_sets/`, `calibration_set_id` |
| `/signal_domains/`, `signal_domain_id` | `/input_contracts/`, `input_contract_id` |
| `/model_runs/`, `model_run_id` | `/models/`, `model_id` |
| ROI `@job` | `@role` |

Stored differently:

- `reference_spectra` of an ROI: one spectrum per sensor row, where 1.x stored one per
  pixel. A reference is averaged over its frames, so all pixels of a row have the same
  one. The conversion compares them first and stops when they differ
- the source of a dark or white reference: a link with path and frames, where 1.x stored
  the text `<path> frames <first>-<last>`. The conversion takes the text apart; size and
  time of the file are not known then
- vectors of up to 16 values: datasets, no longer attributes

The conversion takes the unit of an axis from the dataset's metadata: `nm` for a file
1.x converted, `cm-1` for an ENVI file whose wavenumbers a dataset kept (added before
engiNIR 1.9.7), `band_index` for band numbers. ROIs, input contracts and models get that of
the dataset with the same axis, `unknown` when there is none. Axes stored in nm stay in nm,
so models and their band ranges are unchanged.

#### Renamed in format `enginir-1.7`

In `enginir-1.5`, "calibration" named the reference correction in the file,
which clashed with model calibration (`terminology_v3.md`). The conversion
renames:

| `enginir-1.5` | `enginir-1.7` |
|---|---|
| group `datasets/{id}/calibrations/` | `datasets/{id}/reference_corrections/` |
| dataset `@active_calibration_id` | `@active_reference_correction_id` |
| ROI and prediction run `@calibration_id` | `@reference_correction_id` |
| ROI group `calibration_refs/` | `reference_spectra/` |
| input contract `@required_calibration_mode` | `@required_correction_mode` |
| input contract `@calibrated_input_allowed` | `@corrected_input_allowed` |
| mode value `precalibrated_import` (reference correction `@mode`, input contract `@required_correction_mode`) | `already_corrected` |

The limits change level (decided 2026-11-19):
`enginir-1.7` uses SIMCA's 0.95 level. The conversion adds `dcrit_095` and
`t2_crit_095` to every model's `prediction_model` and `diagnostics`,
computed from its `n_train`, band count and components with the fit's
formulas (`calibration-set-model-contract_v3.md` §7.2, §7.5), and renames the per-ROI
shares `roi_share_above_dcrit` and `roi_share_above_t2crit` (taken at 0.99)
to `roi_share_above_dcrit_099` and `roi_share_above_t2crit_099`. Projects
written by 1.7.0rc1 or rc2 lack the 0.95 limits and are refused; they are
not converted. Nothing else changes.

## Acceptance criteria

This contract is implemented correctly when:

- the project file declares `FileSchemaVersion = "enginir-2.0"`, `FileCreator`
  and `FileWriter`; older files, and later ones that need more than this engiNIR knows,
  are refused up front with what to do
- every array has a checksum, every spectral axis its unit
- dataset identity and reference correction live inside the project file
- persisted ROIs are keyed by stable `roi_id`
- targets and target assignments are first-class persisted objects
- calibration sets are first-class persisted objects
- models and prediction runs store explicit references to the objects they depend on
- reference correction is dataset-owned and targets are explicit objects, not a
  project-global reference correction or one anonymous ROI `y_value`
- duplicate explicit prediction reference corrections can be detected by persisted
  reference correction content identity
- prediction runtime metadata records output-axis and clipping telemetry needed
  to interpret disk-backed artifacts without loading them
