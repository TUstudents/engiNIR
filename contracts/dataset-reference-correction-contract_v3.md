# Dataset reference correction contract v3

## Status

- Version: `v3`
- Status: active contract for engiNIR 2.0; the file format `enginir-2.0` is the
  only format engiNIR reads and writes (project-schema contract, Compatibility policy)
- Scope: raw `.eiff` import, reference correction ownership, input-contract compatibility, prediction-time reuse

## Goal

Define the concrete contract for:

- dataset identity at raw `.eiff` import time
- reference correction ownership
- signal conversion to reflectance or absorbance
- how saved models express their required input contract
- how prediction datasets are checked and processed against that requirement

This contract exists to prevent ambiguity between:

- dataset-owned reference correction state
- model-owned preprocessing
- prediction-time pipeline reuse

## Core decision

Reference correction ownership belongs to the dataset at EIFF import time.

That means:

- reference correction is created when a raw dataset is imported
- reference correction is attached to the dataset reference, not to the project as a free-floating global
- a model does not own the calibration dataset's dark/white arrays as universal assets
- a model owns the required input contract that future datasets must satisfy
- a prediction run records which dataset-local reference correction context was actually applied

## Problem this contract solves

The scientist workflow begins with:

1. load raw `.eiff`
2. choose dark and white references
3. convert to reflectance or absorbance
4. inspect and draw ROIs
5. fit a model
6. apply the model to a new raw `.eiff`

Without a reference correction contract, the system cannot answer reliably:

- what exactly the calibration spectra represented
- whether a prediction dataset is compatible
- whether a model expects Raw counts (DN), reflectance, or absorbance
- whether a prediction used dataset-local reference correction or stale calibration-session state

## Contract summary

There are three separate but linked objects:

1. `DatasetRecord`
   Owns dataset identity.
2. `ReferenceCorrection`
   Owned by the dataset.
3. `InputContract`
   Owned by the model.

The model references an input contract.
The prediction run references both:

- the model
- the reference correction spec actually applied to the prediction dataset

Memory-aware v3 rule:

- reference correction/input-contract checks should operate on metadata whenever possible
  and must not require eager loading of unrelated heavy model/prediction
  artifact arrays
- prediction execution, progress, chunking, practical memory discipline, and
  artifact handoff
  are governed by `prediction-runtime-contract_v3.md`

Workflow note:

- viewer/project attachment rules are defined in
  `project-dataset-attachment-contract_v3.md`
- `DatasetRecord` and `ReferenceCorrection` may only be created from real attached
  dataset context, never from placeholder viewer bootstrap state

## Domain objects

## 1. DatasetRecord

Represents one imported raw dataset.

Required fields:

- `dataset_id`
- `source_path`
- `source_format`
- `source_modality`
- `cube_shape`
- `n_bands`
- `wavelengths`
- `loader_metadata`
- `import_timestamp`
- `wavelength_unit`

Display field:

- `relative_path`: the data file's path relative to the folder of the
  project file, with `/` separators; empty when it cannot be computed (on
  Windows, a data file on another drive than the project). Written with
  the dataset and by `Locate File...`; used to find a moved data file
  (`project-dataset-attachment-contract_v3.md`, Missing and moved files)

Required invariants:

- one imported raw dataset maps to one dataset id
- `source_format` for this contract version is at least `eiff`
- `cube_shape` must use the canonical viewer shape
- `len(wavelengths) == n_bands`
- `wavelengths` keep the numbers of the file in its band order, with their unit in
  `wavelength_unit`: a file in cm⁻¹ stays in cm⁻¹ (decided 2026-12-23, engiNIR 2.0; 1.x
  stored 10⁷ / ν in nm). Only micrometers become nm. The units, and how two axes are
  compared, are in `project-schema-contract_v3.md`, Spectral axes. The viewer shows a file
  the same way. A dataset converted from 1.x keeps its axis in nm and is still recognized
  as its file in cm⁻¹
- the data file's size and modification time are stored when it is added or located
  (`source_size_bytes`, `source_modified_at`). When the file is found in a later session
  and one of them differs (the time by more than 2 s), the log and the check
  `data.files_changed` say so; nothing is refused, for a copy can have another time
  (decided 2026-12-23)
- `source_path` must be non-empty for newly imported viewer datasets
- placeholder viewer cubes must not be promoted into `DatasetRecord`

`source_format` vocabulary in v3:

- a lowercase file-format key inferred from the source extension; known values
  are `eiff`, `hdf5`, `envi`, and `csv`; unknown extensions persist as their
  bare lowercase suffix
- compatibility comparisons normalize case and whitespace; there are no
  aliases for earlier values

`source_modality` vocabulary in v3:

- an opaque acquisition-modality token; compatibility comparisons use exact
  string equality with no normalization
- writers propagate `source_modality` from loader metadata when present and
  default to `NIR` otherwise
- tokens must remain stable within one project, because input contracts copy
  the calibration dataset's modality and prediction compares them verbatim

Recommended future fields:

- `sensor_name`
- `acquisition_id`
- `content_hash`
- `wavelength_hash`

## 2. ReferenceCorrection

Represents the reference correction context attached to one dataset.

Required fields:

- `reference_correction_id`
- `dataset_id`
- `mode`
- `output_signal_unit`
- `created_at`

Declared conditional fields (always written; populated only when the mode's
executable-context rules below require or permit them, otherwise "not
defined": NaN, an empty string or an empty array,
`project-schema-contract_v3.md`, Core and display data):

- `dark_ref_source`
- `white_ref_source`
- `dark_ref_data`
- `white_ref_data`
- `black_level`
- `white_level`

Allowed `mode` values in v3:

- `raw_dn`
- `dark_white_reference`
- `already_corrected`

Allowed `output_signal_unit` values in v3:

- `DN`
- `Reflectance`
- `Absorbance`

String comparison rule:

- persisted and user-entered signal-unit values must be normalized to canonical
  v3 values before compatibility checks
- casing differences such as `reflectance` versus `Reflectance` must not change
  compatibility semantics

Required invariants:

- every `ReferenceCorrection` belongs to exactly one `DatasetRecord`
- in v3, a dataset has exactly one active `ReferenceCorrection`
- each ROI extraction and prediction run must reference exactly one applied reference correction spec
- `output_signal_unit` must be explicit
- `dark_white_reference` mode requires compatible dark and white references or explicit fallback levels
- `Absorbance` is derived from corrected reflectance, never directly from Raw counts (DN)
- `ReferenceCorrection` must be created only for a real dataset context, not for placeholder viewer state

Executable reference correction-context rule in v3:

- `raw_dn` stores no dark/white reference context and must use
  `output_signal_unit = DN`
- `already_corrected` stores no dark/white reference context and must use
  `output_signal_unit = Reflectance` or `Absorbance`
- `dark_white_reference` must use exactly one executable context:
  - embedded `dark_ref_data` + `white_ref_data`
  - or scalar `black_level` + `white_level`
- `dark_white_reference` must not mix embedded arrays with scalar fallback levels
- `dark_ref_source` and `white_ref_source` are links to the files the references were read
  from (`FileLink`): `path`, `relative_path`, `first_frame` and `last_frame` (absent for a
  whole file), `note`, `size_bytes` and `modified_at`. They are provenance-only: the averaged
  spectra are stored, so the files are not needed again; if
  present, they must be paired and accompany embedded reference arrays, not a
  scalar-level reference correction

v3 rule:

- the UI may expose reference correction edits, but every committed reference correction state must become an explicit `ReferenceCorrection`, not mutable anonymous widget state
- replacing reference correction in v3 updates the dataset's single active reference correction spec rather than keeping multiple active variants
- a prediction does not write its reference correction (in-memory by default,
  `prediction-runtime-contract_v3.md` §Result handling); before low-level
  persistence writes an explicit prediction reference correction, the executable
  content must be compared against existing dataset-local reference corrections and
  reused when it matches

Reference correction content identity in v3:

- compare `mode`, canonical `output_signal_unit`, scalar levels, reference
  presence, reference provenance, and reference data/content hashes
- identical scalar `black_level` and `white_level` reference corrections for the same
  dataset must not create duplicate `dark_white_reference` records
- identical embedded dark/white references for the same dataset must not create
  duplicate `dark_white_reference` records

Reflectance clipping rule:

- `dark_white_reference` conversion produces reflectance clipped to `[1e-6,
  1.0]` in v3
- the lower bound avoids invalid absorbance/log inputs; the upper bound caps
  over-bright pixels
- prediction runtime must count, log, and surface low-side and high-side clipped
  values
- calibration-side conversion (ROI spectra transformed into the model's input contract during model fitting) must also count clipped values and log a
  warning with the totals when any value was clipped; persisting calibration-side
  clip telemetry is not required in v3
- future contract versions may move the clip range into explicit
  `ReferenceCorrection` fields, but v3 implementations must not clip silently

## 3. InputContract

Represents the input contract a saved model requires before preprocessing.

This is model-owned, not dataset-owned.

Required fields:

- `input_contract_id`
- `input_format`
- `source_modality`
- `required_signal_unit`
- `required_correction_mode`
- `requires_dark_ref`
- `requires_white_ref`
- `corrected_input_allowed`
- `n_bands`
- `wavelengths`
- `wavelength_tolerance_nm`
- `band_mapping_policy`
- `output_dtype`
- `created_at`

Allowed `band_mapping_policy` value in v3:

- `exact`

v3 band-mapping rule:

- no interpolation, regridding, or automatic band remapping is supported
- `exact` assumes band count and band order are already aligned by the
  import/modeling workflow
- `band_mapping_policy` is a strict compatibility declaration in v3, not an
  executable interpolation strategy
- the field is kept, with its one value, for a future remapping contract
  (calibration transfer); any other value is refused on read
- defer interpolation/regridding to a later contract version

Required invariants:

- every saved model references exactly one input contract
- a prediction dataset must satisfy the input contract before model preprocessing is applied
- `required_signal_unit` is the signal state the estimator expects at fit and predict time
- `InputContract` does not own raw dark/white arrays
- `output_dtype` must be canonical `float32` in v3
- non-`float32` output dtypes are rejected during prediction preflight unless a
  future backend contract explicitly expands this field

Wavelength metadata rule:

- wavelengths are retained for display, diagnostics, and rough import/load
  sanity checks
- wavelength values are not repeatedly compared as a prediction-time hard gate
  after a dataset/model have been accepted
- saved model artifacts persist their own wavelength axis for diagnostics, but
  prediction does not fail solely because that metadata differs numerically

Executable field semantics in v3:

- a prediction reference correction satisfies the contract's reference correction requirement
  when its `mode` equals `required_correction_mode`, or when its `mode` is
  `already_corrected` and `corrected_input_allowed` is true
- `corrected_input_allowed` therefore permits an already-corrected import to
  substitute for the reference correction mode the model was fitted with, provided the reference correction can
  still produce `required_signal_unit`; current writers set it true exactly
  when the calibration reference correction mode was `already_corrected`
- `requires_dark_ref` and `requires_white_ref` are additional preflight gates
  for non-`already_corrected` prediction reference corrections: when set, the
  reference correction must carry the corresponding reference context (embedded
  reference arrays, reference source provenance, or scalar levels); both
  checks are skipped when the prediction reference correction is `already_corrected`
- `wavelength_tolerance_nm` is the tolerance of the prediction-time
  wavelength warning (`prediction-runtime-contract_v3.md`, Input contract at runtime); it never gates prediction; current writers emit `0.0`
  (any difference above float noise warns)

## Separation of responsibilities

### Dataset owns

- raw source identity
- imported wavelengths
- reference correction specs created from that dataset

### ReferenceCorrection owns

- how that dataset was transformed from raw sensor values into a defined signal unit

### Model owns

- the required input contract
- the preprocessing recipe to apply after reference correction
- fitting and validation provenance

### Prediction run owns

- which dataset was predicted
- which reference correction spec was applied to that dataset
- which model was used
- which preprocessing recipe was applied

## Workflow semantics

## 1. Import raw `.eiff`

On raw `.eiff` import, the system must create a `DatasetRecord`.

Minimum outputs:

- `dataset_id`
- canonical cube representation
- wavelengths
- source metadata

Required v3 rule:

- import/attach paths in UI, CLI, and public API must use the same
  project-attachment validation semantics when binding a dataset-backed window
  to an existing project
- metadata-only attachment checks must avoid eager loading of ROI spectra or
  unrelated heavy prediction/model artifact arrays

## 2. Select reference correction

When the user chooses how a dataset is corrected (dark/white references,
detector levels, or raw counts), the system must create or update an explicit
`ReferenceCorrection` for that dataset.

Signal units of a reference correction:

- the project always stores the spectra of every ROI as recorded. Raw
  counts are stored with what converts them: the ROI's reference snapshot,
  or the reference correction's scalar `black_level`/`white_level`. Raw
  counts (DN), reflectance and absorbance are views of those counts,
  computed when needed, never a stored replacement; a `already_corrected`
  ROI stores the corrected values it was imported with
- for `dark_white_reference`, `output_signal_unit` is the working signal: the
  signal Explore starts with and the one `Project.fit` fits in when no other
  is chosen (`Project.fit(..., unit=)`, since 1.9.3). It is not asked when a
  dataset is added; it is `Absorbance`.
  Reflectance and absorbance can both be produced from the counts at any
  time; the shown signal is chosen in Explore and in the Fit settings
- for `raw_dn`, `output_signal_unit` is `DN`: without references or levels,
  the counts give no other signal
- for `already_corrected`, `output_signal_unit` states what the file holds
  (`Reflectance` or `Absorbance`); this is the only case in which the UI asks
  for it, and Raw counts (DN) are unavailable because there are no counts
- predicting an already corrected file at an unregistered path, what it holds
  is `Model.predict(..., unit=)`, by default what the model's calibration
  files held (`calibration_file_unit`: the `output_signal_unit` of the
  calibration ROIs' reference corrections, when they agree), never the
  model's own unit; without a default the file is refused, naming `unit=`.
  The viewer's Add Dataset from Predict starts its unit at the same default
  (decided 2026-12-12, engiNIR 1.9.3; before, an absorbance model of
  reflectance files read a copy of its own calibration file as absorbance,
  review of 1.9.1)
- `viewable_signal_units` gives these signals per reference correction; Explore offers
  only them for the shown dataset
- a floating-point file is `already_corrected`, and `raw_dn` keeps the counts:
  neither takes reference context. References, reference frames,
  `references_from` or detector levels given for them are refused before any
  pixel is read, never dropped (decided 2026-12-02, review: float raw counts
  given with reference frames were silently read as absorbance)

The active viewer state must reference that reference correction spec.

The reference correction is chosen when a dataset is added to a project
(`project-dataset-attachment-contract_v3.md`, Adding a dataset). The dark and
white references of `dark_white_reference` come from one of these sources:

- **another file**: averaged over all its frames, or over a frame range of it
  (decided 2026-12-22, engiNIR 1.10), giving one reference spectrum per row
  and band
- **a frame range of the dataset itself**, such as a white tile or
  shutter-closed frames scanned in the same image: averaged over those frames
- **another dataset of the project**: its reference arrays are copied
  into a new `ReferenceCorrection` of the new dataset; reference corrections stay
  dataset-local

Required behavior:

- `dark_ref_source` and `white_ref_source` record the file, its frames, size and time;
  they read as `white.eiff` or `tray03.eiff frames 0-20`. For copied references they keep
  the original source, or name the dataset when its own references were given as arrays
- the library and the UI warn, and never refuse, when averaged frames of a
  reference do not show it in every camera row: a row is darker than in the row's
  brightest white frame (dark: brighter than in its darkest) by more than 5 % of the
  counts between dark and white (`UNEVEN_FRAME_SHARE`). Rows are compared with
  themselves only, since they respond differently to light. The warning names the
  longest run of frames that are even in every row, e.g. those a round white
  standard covers completely
- before a reference is accepted, the UI shows its mean spectrum, its mean across
  the camera rows and the share of saturated values
- scalar `black_level`/`white_level` remain the fallback without references
- the levels are, in this order: those given, those of the file, the defaults
  (128 / 3100; in the viewer those of the preferences). An ENVI file of
  integers with a `reflectance scale factor` other than 1 has the levels 0 and
  that factor, which give its reflectance; its pixels are read and stored as
  recorded. A floating-point file with such a factor is refused when it is
  added or predicted at an unregistered path, since its values would be taken
  as corrected and be too large by the factor
- a registered dataset keeps the levels its file gave when it was added
  (`loader_metadata`): a dataset added before 1.9.7, which did not read the
  factor, keeps its correction and is not reported (decided 2026-12-22)
- adding a registered dataset again without references or levels keeps its
  active reference correction; another unit keeps its references or levels
  (decided 2026-12-22, engiNIR 1.9.7; before, the default levels became
  active). Levels given explicitly replace references

Adding a registered dataset again with another reference correction applies to
ROIs drawn afterwards only:

- existing ROIs keep the reference correction and the reference snapshot they were
  drawn with
- the UI must say so before the change, with the number of affected ROIs

Replacing the reference correction of a dataset together with its ROIs
(`Dataset.replace_reference_correction`, `Project > Reference Correction...`;
decided 2026-12-22, engiNIR 1.10):

- refused, naming them, while a model (also a retired one), a calibration set or a
  stored prediction uses the dataset: its record would no longer hold what it was
  made from
- otherwise every ROI of the dataset is made again with the new correction, under a
  new id: raw spectra, bounds, name, target values, sample label, job and grid
  position are kept, the reference snapshot and the provenance are new, and the ROI
  it replaces is removed
- one write: a failure leaves the project as it was
- the UI starts with the sources of the present correction and asks before the
  change, with the number of ROIs

## 3. Draw ROIs

When a calibration ROI is persisted, the ROI provenance must record:

- `dataset_id`
- `reference_correction_id`
- signal unit used at extraction time
- preview context as informational provenance if shown in the UI

v3 storage rule:

- raw ROI spectra are persisted as truth
- reference correction and signal unit are stored as provenance, not as a replacement for raw ROI values

## 4. Fit model

When a model is fit, the system must persist:

- the reference corrections (`reference_correction_id`) of the calibration datasets,
  through the calibration set's ROIs
- the model's `InputContract`
- the `PreprocessingRecipe`

Required fitted-preprocessing behavior:

- if the saved preprocessing recipe contains stateful fitted steps such as
  `MSC` or `EMSC`, the persisted model pipeline must also persist the fitted
  preprocessing state required to reproduce prediction after project reload
- if that fitted preprocessing state is not yet persisted, reopened-project
  prediction must reject those recipe variants explicitly rather than silently
  refitting them on prediction data

The fit pipeline is:

1. start from raw ROI spectra
2. interpret them in the saved dataset/reference correction context
3. transform into the required input contract
4. apply the preprocessing recipe
5. fit the estimator

## 5. Predict on new raw `.eiff`

When a new dataset is predicted (nothing is written to the project by
default; `prediction-runtime-contract_v3.md` §Result handling):

1. describe the file as a `DatasetRecord` in memory (a registered file uses its
   stored one)
2. create/select the `ReferenceCorrection` in memory (a registered file reuses its
   stored active reference correction read-only)
3. if dataset-associated reference correction defaults already exist, reuse them by default
4. compare the dataset + reference correction state to the model's `InputContract`
5. if compatible, allocate the in-memory result maps
6. load and process bounded chunks
7. for each chunk, convert to the required signal unit
8. for each chunk, apply the saved preprocessing recipe
9. for each chunk, run prediction and the applicability diagnostics and
   write the outputs into the result maps
10. return the result and write one log entry; only low-level persistence
    writes the `DatasetRecord`, the `ReferenceCorrection` and a `PredictionRun`
    with both model and applied reference correction references

v3 default behavior:

- when a prediction dataset already has associated reference correction defaults, the system reuses them by default
- when no dataset-associated defaults exist, the user must select or define the required reference correction explicitly
- the user may override them explicitly
- with low-level persistence, explicit overrides are content-deduplicated
  against existing dataset-local reference corrections before a new reference correction id is
  created
- the system must never silently reuse calibration-dataset dark/white references as prediction defaults
- stateful fitted preprocessing must either be reproduced from persisted
  calibration-side state or be blocked explicitly on reopened prediction runs
- prediction must expose visible progress for preflight, loading, reference correction,
  preprocessing, predicting, writing, and finalization phases
- large prediction datasets must not require complete in-memory copies of raw
  input, corrected signal, preprocessed signal, full `y_pred`, and full
  `spatial_map` at the same time
- full-sensor dark/white references must be applied in the active chunk context
  rather than tiled over the complete prediction cube
- flattened prediction spectra may use `DatasetRecord.cube_shape` to align
  reference correction references when an explicit spatial shape is not supplied
- reflectance clipping counts must be preserved in prediction runtime metadata
  or an equivalent persisted run summary

## Compatibility rules

Scalar `black_level`/`white_level` satisfy `requires_dark_ref` and
`requires_white_ref` as reference arrays do. They are not the same correction:
when a file corrected with levels is predicted by a model whose calibration ROIs
were corrected with measured reference arrays, the prediction runs and warns
(`reference_levels_warning`; logged, and kept in the prediction's provenance as
`reference_warning`; decided 2026-12-02, review).

Prediction must be blocked or warned when any of these fail:

- source format incompatible with model contract
- source modality incompatible with model contract
- required signal unit cannot be produced
- required reference correction mode is not satisfied
- required dark reference is missing
- required white reference is missing
- `n_bands` mismatch
- band mapping policy would be violated
- output dtype other than canonical `float32`

## v3 compatibility policy

For v3, prediction compatibility should be strict about executable contracts and
pragmatic about wavelength metadata.

Required behavior:

- same band count
- same required signal unit
- same expected reference correction mode

Rejected in v3:

- automatic band interpolation
- automatic wavelength remapping
- silent use of calibration dark/white references on new datasets

## Persistence requirements

`DatasetRecord` and `ReferenceCorrection` must be persisted inside the project file.

v3 persistence decision:

- dataset identity travels with the project
- reference correction provenance travels with the project
- no external registry is required for contract compliance

This contract therefore requires the following information to be serializable
inside the project file.

## Required persisted dataset information

- `dataset_id`
- `source_path`
- `source_format`
- `source_modality`
- `cube_shape`
- `n_bands`
- `wavelengths`
- `loader_metadata`
- `import_timestamp`

## Required persisted reference correction information

- `reference_correction_id`
- `dataset_id`
- `mode`
- `output_signal_unit`
- `created_at`
- `black_level` / `white_level` (nullable, per the executable-context rules)
- dark reference presence and source (nullable, per the executable-context rules)
- white reference presence and source (nullable, per the executable-context rules)

## Required persisted model input-contract information

- `input_contract_id`
- `input_format`
- `source_modality`
- `required_signal_unit`
- `required_correction_mode`
- `requires_dark_ref`
- `requires_white_ref`
- `corrected_input_allowed`
- `n_bands`
- `wavelengths`
- `wavelength_tolerance_nm`
- `band_mapping_policy`
- `output_dtype`
- `created_at`

## Required persisted prediction provenance

- `prediction_run_id`
- `prediction_dataset_id`
- `applied_reference_correction_id`
- `model_id`
- `input_contract_id`
- `preprocessing_recipe_id`
- artifact metadata sufficient to interpret disk-backed prediction outputs
  without hydrating the full arrays
- runtime metadata sufficient to audit chunking/progress behavior, including
  chunk axis, chunk size, output dtype, and spatial shape where available
- output-axis metadata sufficient to select a target/output when the model emits
  more than one prediction value per spectrum
- reflectance clipping telemetry when reference correction clipped values

## v3 HDF5 shape basis

v3 requires project-internal groups shaped like:

```text
/datasets/{dataset_id}/
/datasets/{dataset_id}/reference_corrections/{reference_correction_id}/
/models/{model_id}/
/models/{model_id}/artifact_refs/prediction_model/
/predictions/{prediction_run_id}/
  /artifact_refs/
    y_pred
    spatial_map
    preview_map
```

The canonical object layout and field tables are owned by
`project-schema-contract_v3.md` and documented concretely in
`docs/hdf5_format.md`; the field lists in this contract must stay consistent
with them.

v3 note:

- reference corrections live only under their owning dataset; a root `/calibration`
  group is rejected by the project reader
- extra fields, including a root `/models` group, are ignored with a
  warning; canonical project models remain exclusively under
  `/models`, and no legacy field is treated as an alias or migration source

## Required UI behavior

The UI must make these distinctions legible:

- importing a raw dataset creates dataset identity
- choosing dark/white defines dataset reference correction
- reusing dataset-associated reference correction defaults is a dataset-local action
- fitting a model freezes a required input contract
- predicting on a new dataset uses that dataset's own reference correction context, not whatever happened to be active during calibration

The UI must not imply:

- that model preprocessing alone is enough to reproduce the pipeline
- that reference correction is a global project setting independent of dataset
- that calibration dark/white references are silently reused for prediction
- that stateful preprocessing can be recreated from prediction data without
  persisted calibration-side state

## Out of scope for v3

These are intentionally deferred:

- calibration transfer between instruments
- wavelength interpolation contracts
- multi-sensor compatibility contracts
- migration of pre-v3 project calibration data
- non-EIFF raw import semantics beyond the same abstract shape

## Open questions after this decision

These remain open even with reference correction ownership fixed.

### 1. Prediction-time reference correction UX

Decision:

- when a new prediction dataset is imported, the system reuses dataset-associated defaults if they already exist

Still to specify:

- how the UI exposes override versus reuse
- whether reuse is automatic on import or suggested as the preferred default selection

### 2. Dataset and reference correction storage location

Decision:

- `DatasetRecord` and `ReferenceCorrection` are persisted inside the project file

Resolved:

- a moved or renamed file is mapped back with `Locate File...`. It is
  verified against the `DatasetRecord` and the stored raw ROI pixels, then
  `source_path` is updated (`project-dataset-attachment-contract_v3.md`).

Still to specify:

- whether any optional external cache or registry is allowed as a secondary optimization

### 3. Multiple reference correction specs per dataset

Decision:

- one dataset has only one active reference correction spec in v3

Out of scope for v3:

- reference correction history
- multiple saved reference correction variants
- named reference correction presets per dataset

Possible later-version extension:

- later contract versions may support multiple reference correction variants, but this is explicitly not part of v3

## Acceptance criteria

This contract is implemented correctly when:

- importing raw `.eiff` creates a stable dataset reference
- reference correction is explicit and attached to that dataset
- dataset identity and reference correction records are stored inside the project file
- ROI provenance records the applied dataset reference correction context
- saved models declare the required input contract
- prediction on a new dataset records the dataset-local reference correction context actually used
- prediction is blocked when the new dataset cannot satisfy the saved model's input contract
- repeated explicit reference correction choices with identical executable content reuse
  an existing dataset-local reference correction id
- `float32` is the only supported v3 prediction output dtype
- reflectance clipping telemetry is logged and persisted or surfaced
- model artifact wavelength metadata is not a prediction-time hard failure when
  band count/source/reference correction/recipe checks pass
