# Method contract v3

## Status

- Version: `v3`
- Status: active contract for engiNIR 2.0 (decided 2026-12-22)
- Scope: the method file, its validation, routine runs, the result file and the reports

## Goal

A routine measurement must be done the same way every time: one fixed model, the same
reference correction, the same places on the scan, the same limits. A **method** writes this
down in one file that a person can read and sign, and a program can run.

## Core decisions

- a method is for routine work and automation. The viewer does not need one, and nothing in
  the viewer or the library requires one
- a method names a stored model by its id; it fits nothing and changes nothing in the
  project. Another model is another version of the method
- a method judges by its own limits. A limit that is not met is reported next to the
  values and never hides them
- a result file is complete on its own and is never overwritten
- approval, signatures and the protection of files belong to the quality system and the
  storage; engiNIR has no accounts

## The method file

TOML, UTF-8. A relative path starts at the folder of the file.

| Table | Entries |
|---|---|
| `[method]` | `name`, `version` (both required, text), `state` (required: `draft`, `validated` or `retired`), `description` |
| `[model]` | `project` (path), `id` (the model id); both required |
| `[scan]` | `cameras` (names of the accepted cameras), `unit`, `wavelength_table` |
| `[reference_correction]` | `dark`, `white` (files), `dark_frames`, `white_frames` (first and last frame), `black_level`, `white_level`; the rules of `Model.predict` |
| `[roi_grid]` | `rows`, `columns`, `size` (required in the table), `origin`, `spacing`, `empty` (positions such as `"A3"`), `names` (pattern); the rules of the ROI grid (`roi-target-contract_v3.md`). Without the table the whole scan is one ROI |
| `[limits.validation]` | `rmsep`, `bias` (in the target's unit), `balanced_accuracy` (%), `samples` (number) |
| `[limits.run]` | `outside_pixels` (%), `outside_rois` (number), `saturated_pixels` (%), `clipped_values` (%), `white_change` (%) |

- an unknown table or entry, a missing required one and a value of another kind are
  refused, naming them: a misspelled limit must not go unnoticed
- `state` is what the file says; engiNIR refuses only to run a `retired` method. The
  SHA-256 of the file identifies its content

## Validation

`Method.validate()` predicts the prediction ROIs of the model's project that have a value of
the model's target, and compares:

- RMSEP (per ROI) and |bias|, for a PLS-DA the balanced accuracy; an ROI without a class
  counts as wrong
- the number of independent samples: ROIs with the same sample label are one
- **only independent samples count.** An ROI whose sample label a calibration ROI of the
  model has too is left out and named
- an ROI the model refuses makes the validation fail

Nothing is written unless a report is asked for.

## Run

`Method.run(scan)` predicts a scan as `Model.predict` does, with the method's reference
correction, and the ROIs of the grid from the scan's pixels. It compares with
`[limits.run]`:

| Figure | Meaning |
|---|---|
| Camera | the name given to the run, else the dataset's, else the one in the file; a scan from a camera that is not accepted is refused, and one that does not say is reported |
| Pixels outside the model | share of the ROIs' pixels above DCrit or T²Crit at 0.95 |
| ROIs mostly outside the model | ROIs with more than half of their pixels outside |
| Saturated pixels | share of the ROIs' pixels with a band at the largest count of the detector; not known for corrected data |
| Values clipped by the reference correction | share of the scan's values |
| Change of the white reference | difference of the mean white minus dark to that of the calibration's references, in % |

- a limit that is set and cannot be checked is **not met**, with the reason; a figure without
  a limit is reported as not checked
- the status is `limits met`, `limits not met` or `no limits set`

## The result file

`<scan>.result.h5`, or the name given; an existing file is refused. It is written under
another name and renamed when it is complete, so a file with the name of a result is one.

It is a project in the current format (`project-schema-contract_v3.md`) with a copy of the
model and what it refers to (without the calibration ROIs), the scan's dataset record and
reference correction, the ROIs of the grid with their pixels, the stored prediction, an audit
trail, and the group `/result`:

| Member | Content |
|---|---|
| `@status` | the status |
| `@method`, `@method_sha256` | the text of the method file and its hash |
| `@method_name`, `@method_version`, `@method_state` | from the file |
| `@created_at` | UTC |
| `@limits` | JSON: per figure `name`, `value`, `limit`, `unit`, `met`, `note` |
| `@files` | JSON: the scan's files with size, time and SHA-256 |
| `rois/` | one array per column, a row per ROI: `name`, `roi_id`, `mean`, `interval`, `sd`, `median`, `p05`, `p95`, `n_pixels`, `n_removed`, `mean_dmodx`, `mean_t2`, `share_outside`, `assigned_class` |

- the ROIs, target values and names of the file can be changed like in every project (decided
  2026-12-23); the table in `/result` stays as the run wrote it, and the audit trail records
  the change
- `/result` is written once (`save_result`). Other programs may add members to it; engiNIR
  ignores the ones it does not know
- `Project.result` gives the group; `Project.checks()` says that the project is a result
  and with what status (`data.result`). The viewer opens it like every project

## Command line

`enginir validate METHOD [--report HTML] [--permutations N]` and
`enginir run METHOD SCAN [--output H5] [--camera NAME] [--report HTML]`. The figures go to
the terminal, one per line. Exit code 0: every limit is met, or none is set; 2: a limit is not
met; 1: an error, with one line on the error output.

## Reports

- one HTML file with its pictures inside, which prints to PDF; no network is needed to read it
- the report of a model (`Model.report`; viewer: Model > Model Report...) has the verdict and
  checks, data and references, settings, validation, evidence, plots, versions, ids and the
  changes of the audit trail that have a reason and concern the model. That of a validation
  adds its figures, limits and ROIs, that of a run the scan and the values per ROI
- a report shows what is stored and what the library's checks say; it judges nothing itself

## Out of scope

- approval workflow, accounts, electronic signatures
- fitting or changing a model by a method
- several models or targets in one method
- watching folders and controlling a camera

## Acceptance criteria

- a run by the command line, by Python and a prediction in the viewer give the same values for the
  same ROIs
- the exit codes follow the status
- a method with an unknown entry is refused before anything is read
- an existing result is never changed, and an interrupted run leaves no file with the
  name of a result
- a sample that is in the calibration never counts in a validation
