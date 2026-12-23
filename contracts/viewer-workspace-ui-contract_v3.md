# Viewer workspace UI contract v3

## Status

- Version: `v3`
- Status: active contract for engiNIR 2.0; the file format `enginir-2.0` is the
  only format engiNIR reads and writes (project-schema contract, Compatibility policy)
- Scope: viewer workspace structure, phase-specific panels and controls, global status/progress behavior, project-only vs dataset-attached behavior

## Goal

Define the concrete UI contract for the v3 viewer workspace so that:

- phase navigation is intentional rather than accidental
- each workflow phase exposes the right plots, diagrams, and controls
- project-only and dataset-attached states are visible and enforced consistently
- long-running services show progress while the UI remains responsive
- future UI refactors do not reintroduce ambiguous mixed workflows

This contract exists because the viewer is now a scientific workspace UI, not
just a generic image shell with extra buttons.

## Core decisions

- the viewer has three first-class workflow workspaces:
  - `Explore`
  - `Model`
  - `Predict`
- the primary navigation is the workflow strip (engiNIR 1.6): it opens the
  three workspaces, whose own tab bar is not shown
- workspace structure is contract-level behavior, not a styling detail
- each workspace has one primary task and one primary content region
- global context must remain visible regardless of workspace
- a project object browser is always available
- project-only mode is valid for inspection, but not for dataset-derived actions
- long-running service actions must never block the UI thread
- heavy workspace redraws must be scoped to visible surfaces only

## Problem this contract solves

Without an explicit workspace UI contract, the system cannot answer reliably:

- which controls belong to exploration vs modeling vs prediction
- which plots must be visible in each phase
- whether a project-only window may expose ROI/model/prediction actions
- where service status and progress belong
- whether a layout change is a harmless redesign or a behavior regression

The result is recurring UI ambiguity:

- unrelated controls appearing together in one dock
- invalid workflows being discoverable only through backend failures
- missing progress feedback during fitting and prediction
- project-only vs dataset-attached state being unclear

## Domain summary

The UI is built around five distinct concepts:

1. `Global Viewer Context`
   State that must remain visible across all workspaces.
2. `Project Browser`
   Persistent navigation and inspection of project-owned objects.
3. `Explore Workspace`
   Dataset inspection, signal selection, preprocessing preview, ROI creation/export.
4. `Model Workspace`
   Target selection, calibration-set build, input-contract choice, model fit.
5. `Predict Workspace`
   Saved model selection, dataset choice, compatibility-aware prediction.

The UI contract is separate from the persistence/modeling contracts, but must
honor them.

## Dependencies

This contract depends on:

- `project-dataset-attachment-contract_v3.md`
- `dataset-reference-correction-contract_v3.md`
- `roi-target-contract_v3.md`
- `calibration-set-model-contract_v3.md`
- `prediction-runtime-contract_v3.md`

If those contracts and this document conflict, workflow validity wins over
legacy UI convenience.

## Top-level workspace model

v3 requires exactly three explicit user-visible workspaces:

1. `Explore`
2. `Model`
3. `Predict`

Required implementation form (engiNIR 1.6):

- the **workflow strip** under the menu bar: the steps `Data`, `ROIs`,
  `Values`, `Model`, `Predict`, with an arrow between them (they are done
  in this order). `Data`, `ROIs` and `Values` open the
  `Explore` workspace (its Dataset page, its Project ROIs page, the latter
  with the ROI table in front); `Model` and `Predict` open their
  workspaces. The strip
  marks the shown step and the state of every step (see Guidance). There
  is no `Report` step before there is a report (engiNIR 2.0, the method
  file's report; user decision 2026-11-16); exporting the plots of a
  workspace is a menu item.

Accepted labels:

- `Explore`, `Model`, `Predict` for the workspaces; the step names above for
  the strip

Alternative labels are not part of the v3 contract unless a future contract
revision replaces them.

Forbidden implementation forms:

- burying all phase controls in one undifferentiated controls dock without an
  explicit active-workspace concept
- exposing `Model` and `Predict` as merely optional button clusters inside the
  `Explore` control area
- using free-form docking or layout presets as the primary navigation model
- making the active workspace implicit

Rationale:

- the strip names the workflow a novice follows and shows where they are;
  an expert jumps to any step
- the user should always know which phase they are in
- free-form dock arrangements are too weak as the primary contract because they
  do not define task hierarchy

## Global viewer context

The following must remain visible in all workspaces:

- current project identity or `none`

and, where the shown step has them (engiNIR 1.6; before, in every
workspace, also where they meant nothing):

- current dataset identity or `none`, and the current signal unit: Data,
  ROIs, Values
- current cursor position (frame, row, band): the Dataset page only, whose
  image has the crosshair. The position is the pixel under the cursor: pixel
  *f* covers *f* to *f* + 1 on the image, and so do the corners of a drawn
  ROI and the rows of the sensor frame and the spatial profile beside it
  (engiNIR 1.9.8; before, the nearest pixel edge, half a pixel off)
- the model shown, its target and its calibration set: Model
- the shown map, its signal, model and target: Predict

v3 accepted presentation:

- one compact global status strip
- the workflow strip names the open project and the model shown at its
  right end, in every step

If the viewer is in project-only mode, that strip must make the missing dataset
state obvious.

## Global frame layout

v3 requires one stable high-level frame shared by all workspaces (engiNIR
1.6):

1. the menu bar, holding every action (File, Edit, View, Project, ROI, Model,
   Predict, Help); there is no toolbar of actions
2. the workflow strip
3. left: the project browser (`Project`) above `Properties` of the selection
4. center: the pages of the workspace, with no bar above them
5. right: the `Settings` dock with every setting of the workspace (View,
   Fit or Prediction settings) in one column that never runs out sideways,
   its main action at the foot
6. bottom: `Checks`, `ROI table`, `Models` and `Log` as tabs; while the
   ROI table is the front tab the panel takes about 40 % of the window's
   height (a table of all ROIs needs the rows), otherwise its low default;
   leaving the Values step, by the strip or a workspace tab, brings
   `Models` to the front on Model and `Checks` everywhere else
7. the status strip

Docks keep their places: they can be resized and closed, not floated or
moved. The window is designed for 1920 × 1080 and keeps
every function at 1536 × 864; smaller screens use the interface scale
(Edit > Preferences).

This is a behavioral contract, not a pixel-perfect styling rule.

The user must not need to rediscover the basic window anatomy when switching
workspaces.

## Project browser

v3 requires a persistent project browser in the left column or left sidebar.

Required object groups (engiNIR 1.6), each with its count:

- `Datasets`
- `Reference corrections`
- `ROIs`
- `Targets`
- `Target values`
- `Models`: each active model shows its calibration set and its input contract
  beneath it; calibration sets and input contracts that no model uses
  follow the models, marked "(no model)"
- `Retired models` (engiNIR 1.7.7): the retired models, the reason and date in
  the tooltip; Properties shows the date, the engiNIR version, the reason and
  what was kept. A retired model is not in the Models panel or in Predict's
  choices; selected, the Model page shows its metrics and per-band plots (its
  per-pixel plots are empty)
- `Predictions`: the predictions stored by the low-level writers (the viewer
  stores none; Result handling of `prediction-runtime-contract_v3.md`)

Minimum required behavior:

- selecting an object shows it in `Properties`, the dock below the browser:
  names first, ids last, and the ids complete in its tooltip; a section
  shows the number and the first names of its objects, active and retired
  models apart (engiNIR 1.9.8)
- the project itself shows its file format and software: `FileSchemaVersion`,
  `FileCreator`, `FileWriter`, `created_at` and `updated_at`
- every time the viewer shows is UTC, as stored, and says so
  (`2026-12-22 14:05 UTC`; decided 2026-12-22, engiNIR 1.9.7; before, the
  Models panel showed UTC without saying so and Properties local time)
- opening a project of an earlier format that can be converted
  (`project-schema-contract_v3.md`, Compatibility policy) offers the conversion into a new
  file next to it, and opens that; a copy made before is offered instead of a second one
  (engiNIR 2.0)
- opening a file of any other format shows one message naming its format (and
  `FileWriter`, when present) and saying that the project must be created
  again with this version; the file is not changed and stays in the recent
  list
- the browser works in project-only mode
- the browser does not itself create scientific objects implicitly
- items show names, not ids (an id is in the item's tooltip and in
  Properties); a reference correction shows its dataset and what it is
  ("tablets_1.h5: dark/white references", "…: detector levels 128 / 3100");
  items are sorted by name, ROIs by dataset and then name in natural order
  ("T2" before "T10") (decided 2026-11-16)

Model > **Rename Model…** and **Retire Model…** (the model selected on the
Model page preselected; Retire asks for the reason and says what is
removed and that it cannot be undone), Project > **Remove Dataset…** (a
confirmation names the file; refusals name what refers to the dataset) and
File > **Compact Project…** (shows the sizes before and after) act through the
library (`calibration-set-model-contract_v3.md` §6.1,
`project-dataset-attachment-contract_v3.md` Removing a dataset,
`project-schema-contract_v3.md` §5; engiNIR 1.7.7).

Records (engiNIR 2.0, `project-schema-contract_v3.md` §8):

- a change that needs a reason asks for it, saying what changes; several changes of one
  action ask once. Cancel changes nothing. An empty reason is not accepted
- ROI > **Exclude ROI...** excludes the selected ROI; the ROI table's column "Set" does the
  same and shows the reason in its tooltip
- Project > **Audit Trail...** shows the entries, newest first, with a filter and whether the
  trail holds together, and exports them to Excel or CSV with their hashes. It has no way to
  change one
- a result file (`method-contract_v3.md`) opens like every project; the Checks tab says
  that it is a result, with its status

Forbidden behavior:

- hiding the project object graph behind modal dialogs only
- requiring users to remember ids without a persistent object list

## Window modes

The UI must reflect the workflow states defined by
`project-dataset-attachment-contract_v3.md`:

### Dataset-only

Allowed:

- Explore inspection
- project creation/open-and-attach workflows

Forbidden:

- persisted ROI/model/prediction actions before a project is attached

### Project-only

Allowed:

- inspect project-owned ROIs, targets, calibration sets, models, predictions
- navigate across `Explore`, `Model`, and `Predict` workspaces if those views
  are inspection-safe

Required UI behavior:

- dataset-derived controls must be disabled or hidden
- the reason must be visible in the UI, not only in a backend error

Required message shape:

- a short actionable hint that names the missing precondition (an attached
  dataset) and the blocked action class
- reference phrasing, currently used by the implementation:
  `Attach a dataset to draw ROIs or run dataset-backed actions.`
- the exact wording is not contract-frozen; the presence, placement, and
  actionability of the hint are

### Project-attached + dataset-attached

Allowed:

- full workflow

Required UI behavior:

- all workspace controls may be enabled subject to their own local preconditions

## Window lifetime

Decided 2026-11-18:

- a window that the user closes is deleted; it keeps no data (cube,
  references, caches) after the deletion
- a closed window receives no refresh: a write in another window on the same
  project does not reload it
- a background job that finishes after its window closed calls nothing; its
  thread still finishes
- closing a window while its fit or prediction runs asks first ("A model is
  being fitted. Stop it and close the window?"); No keeps the window and the
  job, Yes stops the job after its current step (a fit between its steps, a
  prediction after its chunk) and closes; nothing of it is stored (decided
  2026-12-12, engiNIR 1.9.2). Since 1.9.3 a fit also stops between the folds
  of its component curve and cross-validation (and between the rounds of its
  DModX exclusion), and a map prediction between the ROIs it predicts after
  its map
- opening or creating another project in the window asks the same ("… Stop
  it and open another project?"); No keeps the project and the job (decided
  2026-12-12, engiNIR 1.9.3)
- a job's result is shown only in the project object it was started in: a
  project opened or created meanwhile, even at the same path (New Project
  replaces the file), drops it with a message (1.9.3; before, compared by
  path)
- at exit, running jobs are waited for as long as one of them ends every
  60 s; one that hangs (a read on a network drive) is given up and logged
  (1.9.3; before, 10 s in all)
- closing a window never closes another one, and every open window stays
  alive until it is closed (no window depends on another to stay alive)

## Large writes

Decided 2026-11-29: on a slow network
drive storing ROIs, saving a fitted model and compacting a project take
seconds to minutes; on the UI thread they froze the window, and Windows
offers to close a window that has not answered for 5 s.

- storing an ROI or a grid of ROIs, saving a fitted model (its recipe,
  calibration set, input contract and model) and Compact Project run in a
  background job (`ProjectState.write_in_background`), through
  `Project.save_*` as every write
- a `Project` is used by one thread at a time: while a large write runs, the
  window reads nothing from the project (the checks, the Project ROIs tiles
  and summaries wait), its mirror and change signals wait, and no second
  large write starts; they run once when the write has ended, also after a
  failure, so the window shows what was stored
- the window keeps painting but takes no input and cannot be closed; after a
  short delay (0.4 s) a progress window says what is written; it has no
  Cancel (a single ROI or model write cannot stop half way). Only the
  writing window (with its dialogs and menus) is blocked: other windows take
  input as usual (decided 2026-12-01, review)
- another window that writes to the same project meanwhile (a small edit) is
  not undone: when the large write ends, the writing window reads the project
  again before it hands its objects to the other windows (decided 2026-12-01,
  review); if that read fails, the error is shown, the write's end runs as
  usual and the window's copy is not handed on
- a failed write shows its error; the window is usable afterwards

## Choosing an object by its label

A dialog that asks for a dataset or a model by its label acts on the object
chosen, never on the first of a label: repeated labels are told apart in the
list, a dataset's by its file name, a model's by when it was fitted, then by a
number (decided 2026-12-01, review: two datasets named alike by hand, two
models given the same default name by two windows).

## Small edits

Decided 2026-11-29: on a slow network drive
each small edit opened, wrote and closed the project on the UI thread, about
0.8 s per edit, so typing a column of values froze the window per value.

- target values, sample labels, ROI roles, dataset names and model names are
  checked against the project and shown at once; their file write follows
  in the background (`Project.writing_behind`), through `Project.save_*` as
  every write
- one write queue per project file in the process, shared by its windows:
  edits reach the file in the order they were made, whichever window made
  them
- nothing in the process overtakes or misses a queued edit: every other
  write to the project file and every read of its objects (opening, reading
  again, a large write) waits for the queued edits first; ROI pixels and
  stored model arrays, which edits never change, are read without waiting
- a failed write stops the queue: the edits queued behind it are not
  written; every window on the project reads it again (so it shows what the
  file holds) and says which edits were not stored
- closing a window waits for the project's queued edits; after a short delay
  (0.4 s) a progress window says that the last edits are written
- when the process exits (a script), every queue is written to its end; a
  queue is given up only when none of its edits ended for 60 s (a drive that
  hangs), and its edits not written are named in the log (decided 2026-12-12,
  engiNIR 1.9.2; before, 60 s in all). The backup a session's first write
  makes first (Backups) is copied in blocks, and each block counts as
  progress, so a long copy is not taken for a drive that hangs (1.9.3)
- a batch of edits (a pasted column, several rows) is one write
- other writes (adding datasets, targets, removals, retiring a model) are
  written at once, after the queued edits

## Backups and the local cache

Decided 2026-11-29: HDF5 has no
journal, so a write cut off by a lost network connection can damage the whole
project file; and every session read the ROI pixels of a network project again.

- a project on a network drive (Windows: a UNC path or a network drive;
  Linux and macOS: an SMB, NFS, AFP, WebDAV or SSH mount; WSL's `/mnt/*`
  counts as local) is copied to `~/.enginir/backups/<project id>/<file
  name> <path digest>/` before the viewer's first write of a session; the
  last 3 backups of each project file are kept (copies of a project share its
  id; before 1.9.3 one file's sessions could delete the other's last good
  backup); a project on a local disk is not backed up
- the backup is a consistent project (no write of the process meanwhile); a
  small edit's backup is made by the write queue, a large write's by its job,
  any other write's on a helper thread behind a progress window ("Backing up
  the project before the first change…"); a failed backup is logged and the
  write goes on
- the ROI pixels of a network project are kept in `~/.enginir/cache` (at most
  400 MB, least recently used first) and read from there in later sessions; a
  copy whose shape or dtype differs from the stored ROI is read again; Edit >
  Preferences > Performance shows the cache's size and clears it; neither the
  cache nor the backups are part of the project format

## Identity in the viewer

Stable ids are the only identity of project objects
(`project-schema-contract_v3.md` §2–3); names are labels. In the viewer, the
`enginir-viewer` tool and the `enginir.viewer` module:

- every selection, link, write and export refers to objects by id: the
  browser, the ROI table, the Project ROIs tab, the canvas, the Model plots,
  the Fit settings and the Predict workspace carry ids, never names
- the viewer never resolves a name to an object; it does not call the
  name-based facade functions (`Project.roi`, `.target`, `.model`,
  `set_value`, `fit`, `Dataset.add_roi`, …), which exist for scripts
  (`headless-workflow-contract_v3.md`, Names and ids)
- names are display text and may repeat; the viewer creates and stores ROIs
  whose names repeat other ROIs' names without asking
- ROI > **Find ROI…** lists ROIs that share a name with their dataset (and
  their position, when the dataset is the same too) and says when no ROI has
  the name typed (engiNIR 1.9.8)
- a dataset is shown by its file name; when several datasets of the
  project share a file name, each is shown as `file name (folder)`, with the
  full path as tooltip. This label is used wherever a dataset is shown: the
  dataset list, the ROI table, the Project ROIs tab, the Fit settings, the
  browser and messages
- where ROI names may repeat, each ROI is told apart by more than its name:
  the ROI table shows its dataset label, the mosaic groups ROIs by dataset,
  the browser's tooltip gives the dataset label and the id, `Properties`
  shows id and dataset, and Model plots select ROIs by id
- every export of ROI data carries the ROI id next to its name, including
  Explore's ROI spectra export

A test scans `enginir.viewer` and fails on calls of the name-based facade
functions.

## Workspace contracts

Each workspace has:

- one primary task
- one primary action area
- one preferred visual emphasis

The goal is not to expose every control everywhere. The goal is to expose the
right controls and views at the right phase.

## 1. Explore workspace

Purpose:

- inspect the datasets of the project
- choose signal/preprocessing/axis settings
- create and review ROIs, including all ROIs stored in the project

Primary task:

- move from raw dataset context to validated ROI selection

Every spatial view shows the dataset in its display orientation
(`project-dataset-attachment-contract_v3.md`, Display orientation): the axes
run reversed, the ticks, readouts and clicks keep recorded frames and rows.

Primary content region, as two tabs:

1. `Dataset`: the spatial image of the shown dataset, with the ROI
   rectangles of that dataset only
2. `Project ROIs`: all ROIs stored in the project, redrawn from the project
   file without any dataset (the ROI mosaic)

Secondary content region:

- in `Dataset`: sensor frame, spectral profile, spatial profile, histogram
- in `Project ROIs`: the mean spectra of the shown ROIs and the pixel spectra
  of the selected ROI, both in the current signal unit and preprocessing
  preview, converted with each ROI's own stored references

Required visual elements:

- spatial image
- histogram
- sensor-frame view
- spatial profile
- spectral profile
- ROI mosaic: one tile per stored ROI, grouped by dataset, with name and
  current target value; tiles in a compact grid (ROI grid positions, else
  scan order) or at their scan positions; both as the dataset is shown now:
  a grid drawn while its dataset was shown otherwise keeps its names, its
  places are mirrored to match, read from its positions against its bounds
  (decided 2026-12-10, 1.9.1); text in mosaic units in reserved
  room, so it never covers a tile; columns wide enough for the labels of
  narrow tiles (up to 14 characters); the blocks beside each other in as
  many columns as fill the view's shape best (one in a narrow view); outlines in the value color of the ROI
  mean spectra; contrast stretched over all tiles or per dataset
- ROI mean spectra colored by the current target value, each on its own
  dataset's wavelengths; the CSV has one row per wavelength of any ROI (`nan`
  where an ROI has none). MSC and EMSC learn one reference per wavelength axis,
  as a calibration set has one axis (engiNIR 1.9.7)
- pixel spectra of the selected ROI

Required controls:

- project open/new
- add dataset (with its reference correction) and choose the shown dataset
- signal unit selection
- preprocessing preview controls
- axis controls
- ROI creation, single and as a grid (the grid dialog opens with the defaults of
  ROI > ROI Grid Defaults... and shows the cells on the image, outside cells in red); both dialogs have a **Prediction only**
  checkbox that sets the ROIs' `role` and remembers the last choice per dataset (user settings); prediction ROIs are marked in the ROI table (the Set
  column), the browser, the mosaic (dashed outline) and the ROI spectra
  (dashed lines, still colored by value); counts of ROIs with a value name
  calibration and prediction ROIs separately
- ROI table (sample labels and target values; while the session has per-ROI
  prediction results, read-only columns per model: mean, SD, % excluded,
  % above DCrit, residual, never stored; a header click sorts the rows,
  numbers by value, empty cells last, and an edit never moves its row; the
  Dataset column shows the data file's name without its folder, with the
  full label as tooltip, and the rows stay grouped by data file even when
  file names repeat; no column is pinned)
- ROI export

The spatial image shows one of these, chosen in the view settings (decided 2026-12-22,
engiNIR 1.10.1); the choice is kept when another dataset is shown:

- false color (the default): three raw bands
- a band: the selected band in the chosen signal and preprocessing. MSC and EMSC learn one
  reference for the whole image (the sensor frame: one per frame)
- a band area: the area of the chosen signal between two wavelengths above the straight
  line that joins them, without preprocessing
- the similarity to an ROI: the correlation, -1 to 1, of each pixel's spectrum with the mean
  spectrum of an ROI of the project (of any dataset with the same wavelengths), in the chosen
  signal and preprocessing
- a PCA score: one component of a PCA of the centered spectra, in the chosen signal and
  preprocessing, of the pixels in the dataset's ROIs or of the whole scan, with its R²X
- all but the false colors have a color bar, a readout under the cursor, all values in the
  CSV, and per ROI of the dataset mean, SD, min and max as read-only columns of the ROI
  table, never stored. The frames the references were taken from do not count for the
  colors. The spectral profile shows the spectrum compared with, or the loading, on an
  axis of its own. `Dataset.image` gives the same values. They are calculated in a
  background job; a newer choice replaces an older one. A choice the
  data cannot give keeps the false colors and says why

Required behavior:

- a project with ROIs opens on `Project ROIs`; that tab works in project-only
  mode and with every dataset missing
- `Dataset` shows the spatial image, the sensor frame and the spatial
  profile side by side, sharing the image's row axis (zoom, pan and the
  selected row line up in all three; the spatial profile is upright, value
  along x), and the spectral profile below; the sensor frame's x axis is the
  spectral axis of the settings (wavelengths or bands). They are part of the
  page, not docks: the Settings column is never covered or narrowed by a
  plot (decided 2026-11-16)
- the docks that show the dataset at the cursor (histogram, band
  image) are shown only in `Dataset`; in `Project ROIs`, Model and Predict
  they are hidden, and returning to `Dataset` restores the ones the user had
  shown
- the ROI table is shown with `Project ROIs` (a tab of the bottom panel)
  and not in `Dataset`; opened there, it is the bottom panel's tab in
  front. The user's choice per tab is kept; Model and Predict leave it as it
  is. It shows the ROIs of the page (the shown dataset in `Dataset`, the
  tab's dataset filter in `Project ROIs`, all datasets in Model and
  Predict)
- selecting an ROI in the mosaic, the ROI table, the browser or a Model plot
  selects it everywhere; opening an ROI from the mosaic shows its dataset in
  `Dataset` with the ROI highlighted
- mosaic tiles and ROI spectra load off the UI thread; the first tiles appear
  before all ROIs are read
- the mosaic and the ROI spectra are plot panels (Plot panel policy)
- the signal selection (Raw counts (DN), Reflectance, Absorbance) shows the signal in use
  and enables only the signals the shown dataset's reference correction can give
  (`dataset-reference-correction-contract_v3.md`, Signal units of a reference correction); a
  disabled signal says why. A signal the user chose is kept when another dataset is shown, as long as that file can give it; otherwise the file's
  working signal is shown
- the preprocessing, the axis units and the pixel size also stay when another
  dataset is shown: the frame, the ROI spectra and the Fit settings use what the
  controls show. So do the bands of the last fit, until another project is
  opened. Preprocessing that does not fit the shown dataset is left out of the
  frame, and the panel says why

Required browser emphasis:

- ROIs
- datasets
- reference corrections

Forbidden controls in Explore:

- model fit controls
- prediction dataset/model selection controls

v3 note:

- ROI creation belongs here, not in Modeling

## 2. Model workspace

Purpose:

- define targets
- assign target values
- fit models (the fit builds or reuses the calibration set)

Primary task:

- move from labeled ROIs to one validated model

Primary content region:

- model summaries and diagnostics

Secondary content region:

- target coverage
- calibration-set summary
- retained ROI context

Required visible information:

- selected target
- current calibration set or `none`
- current active model or `none`; the model shown is the selected one, else
  the active one, else the latest fitted, among the models of the selected
  target, whatever their calibration set (models of one target may differ
  in preprocessing or ROIs); `none` only when the target has no model
- service status for the fit (with its calibration-set build)

Required controls:

- target selection/creation
- target assignment and sample label editing (the ROI table)
- fit model: the Fit settings in the Settings dock (engiNIR 1.6; no
  dialog: **Fit Model** fits with what they show and stays in view under
  the scrolling settings; the settings are in foldable parts (Data,
  Preprocessing, Bands, Model, Validation, Fitting; a folded part shows a
  one-line summary of what it holds); they show the settings of the
  selected model until they are edited, also after a project is opened,
  and keep those a model was just fitted with; edited settings stay when
  another model is selected and a line says that they changed; **Load
  Model Settings** shows the selected model's settings again; the
  preprocessing follows a change of the Explore preview in the settings
  that changed there and in no other (opening a dataset, which switches
  the preview's signal unit, leaves a shown model's preprocessing), never
  the reverse: a fit takes its preprocessing and signal unit from the settings
  alone, also when it shows its bands in Explore; its input contract comes
  from the rule of `Project.fit`, `training_input_contract`, which checks
  every ROI, not only the first, since 1.9.3) with target, signal unit,
  preprocessing, model,
  components (a number, or **Auto** with a rule, the noise guard (on by
  default) and a maximum: `calibration-set-model-contract_v3.md` §7.4; the
  Fit settings warn, before fitting, when the chosen
  grouping gives fewer than 7 fold groups or a dataset's ROIs share one
  target value while they are held out in different folds (the fold
  warnings of §7.4; the Fit settings show this line only while they differ
  from the settings of the model shown, whose own check says it otherwise),
  cross-validation and which
  ROIs are held out together (each
  ROI, same sample label, same target value;
  `calibration-set-model-contract_v3.md` §4.1; "Auto" names the folds it
  makes for the calibration set, e.g. "Auto (7 folds)"), and a Fitting group: pixels
  per ROI with seed (at most the smallest calibration ROI with a value), X and Y scaling
  (Y for PLS only), and DModX pixel exclusion with level, rounds, the
  largest share per ROI and unweighted or modeling-power weighted
  residuals (§7); it builds or reuses the calibration set of all calibration ROIs
  with a value for the target, from all datasets; the counts, fold
  warnings and readiness consider calibration ROIs only
- the model types are PLS, PCR, O-PLS, PCA and PLS-DA (engiNIR 2.0). Those that do not fit
  the target are shown disabled with the reason; choosing a class target chooses PLS-DA.
  A PCA disables the target and what cross-validation needs. The Fit settings show only
  what the type has; a fit runs through `Project.compute_fit` in the background and
  `Project.save_fit`
- a new target has a kind, numbers with a unit or classes with their names
- **Load Model Settings** fills the Fit settings with every choice of the
  selected model (target, signal unit, preprocessing, model, components,
  scaling, folds, pixel subsample with its full seed range, exclusion, and
  the numerical algorithm), e.g. to fit with another number of components;
  the signal unit is the model's, not the one Explore shows; the stored
  recipe's AsLS fields and `sg_edges` are kept (the Fit settings have no
  controls for them and cannot add AsLS; a recipe with AsLS is labeled
  "AsLS"). The fields show every value the fit specification and the recipe
  allow, so a model fitted by a script keeps its settings; what does not fit
  the data is refused by the fit with the reason (engiNIR 1.9.7)
- "● Changed since the last fit" compares the Fit settings with those the
  last fit started with; the settings stay editable while a fit runs, and an
  edit made meanwhile shows as a change (decided 2026-12-12, engiNIR 1.9.2;
  before, the settings were taken when the fit ended)
- Savitzky-Golay in the Fit settings and in Explore drops the edge bands
  (`sg_edges = drop`, the default of new recipes); in the Explore preview
  of preprocessed spectra (spectrum, sensor frame, histogram) the dropped
  bands are missing (blank), so band indices stay those of the dataset;
  the Project ROIs spectra are drawn on the recipe's output axis
- band selection (engiNIR 1.4): the Fit settings have **Keep**
  and **Exclude** band ranges (`project-schema-contract_v3.md`, Object identity rules §4) as
  editable text (`1100-1350, 1500-2300`), in the unit of the calibration ROIs' axis (nm,
  cm⁻¹, or band numbers without either), and a **Select on Plot...** dialog (also Model > **Select Bands on
  Plot...**): the mean spectrum of the
  calibration set's ROIs on the recipe's axis after Savitzky-Golay, with the
  selected model's VIP (PLS) or coefficients as a guide when one is
  selected, where dragged regions become keep or exclude ranges. The mean
  spectrum is that of the calibration ROIs the fit would use, never of
  prediction ROIs. The
  common NIR water bands (1400-1500 and 1900-2000 nm, in the unit of the ranges) are offered as
  suggestions and added to Exclude only when clicked, never automatically.
  **Load Model Settings** keeps the stored ranges. In the Explore preview,
  unselected bands are missing (blank) like dropped Savitzky-Golay edges
- **Propose...** in the Bands part of the Fit settings, or Model > **Propose Bands...** (PLS and PCR, engiNIR 1.4) runs the forward iPLS proposal with nested validation
  (`headless-workflow-contract_v3.md`, Band proposal) on the chosen
  target and recipe, with its cost estimate, progress and cancel; it shows
  the proposed ranges, the RMSECV (per ROI) over the steps, the nested RMSECV (per ROI) and the
  RMSECV (per ROI) with all bands, and can put the ranges into the Fit settings as keep
  ranges. Cancel, `Esc` and closing the dialog stop a running search. The
  proposal is not stored
- `Properties` shows how a model was fitted: folds and fold groups,
  pixel subsample, scaling, exclusion settings, excluded pixels per ROI,
  flagged ROIs and DCrit, and the software versions of the fit
  (`software`)

Required browser emphasis:

- targets
- calibration sets
- models

Required preconditions surfaced in UI before running:

- project open
- at least one ROI
- selected target
- enough labeled ROIs for the chosen validation strategy, with the count of
  labeled ROIs per dataset
- compatible input-contract/reference correction context

Forbidden controls in Model:

- ROI drawing controls
- raw dataset import/open controls that are unrelated to model preparation
- prediction execution controls

v3 note:

- Explore plots may remain accessible as secondary context, but must not remain
  the dominant visual focus of this workspace

## 3. Predict workspace

Purpose:

- choose saved models, by name
- choose prediction ROIs (Predict ROIs) or a project dataset (Predict map)
- run prediction and read the per-ROI results

Primary task:

- predict the tablets (prediction ROIs) of one or all datasets with one or
  more models, and inspect the per-ROI results and the map

Primary content region:

- prediction result visualization

Secondary content region:

- model/dataset/reference correction compatibility summary
- prediction metadata and run summary

Required visible information:

- active or selected model; before any is chosen or fitted in the session, the
  one fitted last that is not retired
- the latest results of this session or `none`: the per-ROI table of the
  last Predict ROIs and the map of the last Predict map (predictions are
  not stored; earlier stored predictions in a project are not shown)
- service status for prediction

Required controls:

- **Predict ROIs**: one or more models (by name) on the prediction ROIs of
  one dataset or of all datasets (`prediction-runtime-contract_v3.md`,
  Prediction ROIs); needs only the project file
- **Predict map**: one model on one project dataset, every pixel, with
  the per-ROI results of that file's prediction ROIs; a map of a file
  without prediction ROIs drops earlier per-ROI results and says so (map
  and per-ROI results always describe the same dataset). The file list
  names each file with its whole folder and its number of prediction ROIs
- the dataset is a project dataset; **Add Dataset...** opens the Add
  dataset dialog (reference correction chosen there, never copied silently
  from the calibration datasets; the dialog shows the reference correction
  the model was fitted with, and for an already corrected file starts its
  unit at what the calibration files held, 1.9.3). The dialog checks each
  choice of model and file without reading the model (its stored artifact
  is checked when the project opens; before 1.9.3 every change read it, on
  the UI thread). There is no
  free path, dataset id or reference correction field in the prediction dialog
- the dialog shows the chain read-only, from the model: the dataset's
  reference correction, the model's signal unit, its recipe and the model; an
  incompatible file is refused before running, with the reason
- **Exclude pixels above the DModXPS limit** with its level, defaulting to the
  model's fit specification, and the resulting DCrit per model; the per-ROI
  results follow without predicting again
- display settings of the session (not stored): the color scale (calibration
  range, or own low and high limits; the map's ⋯ menu sets the same and
  refuses anything but two numbers, with a decimal point or comma), ROI
  outlines and grayed excluded pixels on the map, **Dim outside ROIs** (off by
  default; the prediction ROIs of the shown dataset as the map's regions, see
  below), and the histogram's pixels (the ROI pixels or the whole map)
- the Settings dock (`Prediction settings`) holds the controls and the
  progress, not the summary's
  status texts

Required prediction-map interaction:

- map axes must match the main spatial image orientation: `Frame` on x and
  `Row` on y
- a color scale/legend must be visible for numeric prediction values; the
  scale is the target's range in the model's calibration values, values outside
  in their own colors, or limits the user sets (Prediction settings or ⋯ menu);
  the color bar and the CSV record the scale
- the prediction ROIs of the shown dataset are drawn on the map with their
  mean; with the exclusion on, excluded pixels are grayed (the pixels of the
  exclusion rule, `prediction._rois.excluded_mask`, at the chosen level)
- with regions (Dim outside ROIs, or `show_maps(regions=)`), the pixels outside
  every region are faded on every layer (the panel background at 70 %
  opacity over them); the stats line ("inside N regions"), the counts above
  the limits and of excluded pixels, and the scales of the layers without a
  given range (DModXPS, T²PS, Prediction interval, a Prediction layer without
  a range) are computed inside the regions; the hover readout is per pixel
  (decided 2026-12-06: a print bed's background would squeeze the tablets
  into one end of a diagnostics scale)
- with the model's `limit_args` (the viewer's map has them; `show_maps(limit_args=)`),
  the DModXPS color bar has a level scale on its map side, labelled
  "level": ticks at 50, 90, 95 and 99 %, each at its DCrit (95 % at the
  stored DCrit), a level outside the bar's range or nearer than 4 % of the
  range to one already marked left out (95 % first, then 50, 99 and 90 %);
  the hover readout gives a pixel's level (`dmodx_level`). The gap between
  map and bar is then wider for every layer of that map; without
  `limit_args` the map is as before (decided 2026-12-09, 1.8.8, asked by
  engiNIR-PRINT)
- shares in the stats line are written with one decimal (`99.8 %`),
  `0 %` and `100 %` only when exact, `< 0.1 %` and `> 99.9 %` next to them
- the map and its color bar keep their size and place when the layer
  changes: the color bar is made once per map and redrawn in place, with the
  same arrows on every layer (empty where nothing is outside the scale), and
  the margins are fitted once per map and canvas size over the labels of
  every layer it has (decided 2026-12-06)
- a per-ROI plot (a plot panel): each ROI's mean with its 5–95 % range,
  the value at each mean and the target value when present, ROIs in name
  order; a ring marks a tablet outside its model, exactly the ROIs of
  `enginir.prediction.unusual_rois` (a larger share of pixels above DCrit
  (0.95) than 90 % of the model's calibration ROIs; like for like; the shares
  and the excluded counts are in the ROI table and the CSV); a bar selects
  its ROI; with several models, one bar per ROI and
  model, grouped by ROI and colored by model. Its CSV is the per-ROI table
  in long format, one row per ROI and model (ROI name and id, dataset,
  model name and id, pixels, excluded, mean, median, SD, 5 %, 95 %, mean
  DModXPS and T²PS, shares above the limits, target value, residual), with the
  exclusion and its level, and RMSEP (per ROI), bias and *n* per model, as metadata
- the pixel histogram shows the kept pixels of the prediction ROIs (all
  pixels of the map when the dataset has no prediction ROI, or when the
  user chooses the whole map)
- the summary has one headline naming what is shown (the dataset and the
  model, never ids) and the groups Prediction ROIs (RMSEP (per ROI) and bias per
  model, refused ROIs), chain, scan and applicability; no group repeats the
  headline, and the per-ROI values are in the ROI table
- the global status line on Predict names the shown map's dataset, the
  signal and recipe, the model and the target; hovering a map pixel shows
  its true frame and row, the prediction (and whether it is outside the
  color scale), DModXPS against DCrit and the exclusion limit, T²PS and the
  prediction ROI under it; hovering a tablet in the per-ROI plot shows its
  values
- multi-output prediction artifacts must expose an explicit target/output
  selector before the map is rendered
- a layer selector shows the prediction, the distance to the model (DModXPS)
  or Hotelling T² (T²PS); on these two the pixels above the 0.95 limit are
  marked and the share above is shown (`prediction-runtime-contract_v3.md`,
  Applicability diagnostics)
- a **Class** layer (PLS-DA, engiNIR 2.0) shows the class of each pixel in the colors of
  the classes, empty outside the model; it is the first shown for such a model, with the
  share of each class below the map. The ROI outlines carry the class, the plot per ROI shows
  the share of its pixels per class and its class, and the distribution the pixels per class
- a Prediction interval layer shows the ± half-width of each pixel's 0.95
  prediction interval (`prediction-runtime-contract_v3.md`, Prediction
  Intervals) with its own color scale over the shown half-widths; pixels without an interval
  are drawn as outside the model, and the summary gives the median
  half-width and the share without an interval. The layer is offered only
  when the model has the interval inputs (otherwise the reason is shown).
  The hover readout adds the half-width ("± 0.42 (95 %)") on every layer,
  or "no interval (outside the model)"; the per-ROI mean intervals are not
  shown (library only)
- the Predict workspace writes nothing to the project: predictions and
  per-ROI results are not stored; the plot panels export them. A scan to
  predict is a project dataset the user added beforehand
- pan and zoom must be available for the prediction map
- the map is a plot panel (see Plot panel policy). Its CSV export is the
  displayed output as a matrix, with one CSV row per row of the scan and one
  column per frame.
- a subsampled preview labels its axes and hover readout with the true frame and
  row indices; the CSV holds the complete map
- clicking or hovering the map must expose frame, row, and predicted value
- a click marks a pixel, and `Why?` in the map's header then shows its contributions in
  a window of their own (model-workspace-diagnostics, Contributions)
- map interaction must not hydrate unrelated heavy artifacts
- repeated map refreshes for unchanged payloads must be no-ops

Recommended prediction-map interaction:

- link prediction-map frame/row selection to the main spatial image crosshair
- show ROI overlays when ROI geometry exists for the displayed dataset
- use a downsampled preview for very large maps and load full-resolution data on
  demand

Required browser emphasis:

- models
- prediction runs
- datasets

Required preconditions surfaced in UI before running:

- project open
- at least one model
- compatible dataset/reference correction/input contract
- supported prediction output dtype
- recipe-aware predictor or saved artifact path capable of replaying the recipe
- persisted calibration-side preprocessing state when the recipe contains `MSC`,
  `EMSC`, or future stateful transforms
- explicit output selection when a model emits multiple prediction targets

Forbidden controls in Predict:

- ROI drawing (prediction ROIs are drawn in Explore)
- target assignment editing
- model fit controls

## Guidance

engiNIR 1.6 guides the user with what the library computes
(`headless-workflow-contract_v3.md`, Guidance; model-workspace-diagnostics,
Verdict). The viewer shows; it judges nothing of its own.

- **Workflow strip:** per step `done` (a tick), `open` or `blocked` with
  the number of open checks in a round badge (the tooltip says that these
  are open checks, listed in the Checks tab), or not started (the name
  alone; no step numbers).
- **Checks** (bottom tab): every check of `Project.checks()`, open ones
  first, with where it applies and its fix as a button; two or more passed
  checks are one row ("n checks passed") that unfolds; the tab title
  counts the open checks. A new open check brings the tab to the front
  (switchable in Preferences). The checks that need no prediction are shown
  at once (`checks(predict=False)`); the prediction-ROI checks
  (`predict.rois_outside`) come from a background job and replace the
  Predict step's checks when it ends; a result of an earlier refresh is
  dropped.
- **No guide bar** (user decision 2026-11-16): a bar above the pages
  repeated the first line of the Checks tab and cost height. The verdict
  of the shown model (`Model.verdict()`) is the first line of the Model
  page's fit summary: the level with its icon, the whole sentence as
  tooltip; its reasons are the model's checks.
- **Said once:** what a check says is in the Checks tab;
  the Model page's summary and Properties do not repeat it, and Properties
  does not repeat the figures of merit of the Model page. The Settings
  dock repeats no menu-only action (no Project buttons in View settings;
  target selection is the Target row of the Fit settings).
- **Models** (bottom tab): one row per model with type, components, RMSECV
  (per ROI), Q², RPD, validation, the verdict and when it was fitted.
- **Fixes** run the viewer's own actions, pre-filled: open a step, select an
  ROI, load a model's settings with another hold-out rule, show a
  diagnostics page, predict.
- **Empty pages** invite the next action (one sentence and its buttons)
  instead of showing empty axes; the welcome screen offers the example
  project first.

## Preferences

Edit > Preferences: Appearance (theme, interface scale, the switches for
bringing Checks to the front and for the plot help),
Data and paths (the folders every project and dataset file dialog starts
in, ignored when missing; the drive mapping of stored paths shown as
applied, not set), Fitting defaults, Prediction defaults, Plots and export,
Performance, Logging, Keyboard. View > Theme changes the same setting as
Appearance; "Follow the system" is looked up at every start; a stored value
the dialog does not offer is shown and kept (engiNIR 1.9.8). Preferences belong to the user, never to a
project: defaults only pre-fill the settings docks, and a model stores what
it was fitted with.

## Plot and diagram policy

v3 requires that the visible scientific panels match the active workspace.

This does not require destroying and recreating widgets on every switch.
It does require that the visible hierarchy changes by workspace.

### Explore

Must prioritize:

- spatial image
- sensor frame
- spectral profile
- spatial profile
- histogram

The preprocessing has the same names and groups in Explore and in the Fit
settings: Smoothing and derivatives, Scatter correction (SNV, MSC, EMSC),
Baseline (Detrend) (engiNIR 1.9.8). An ROI tile whose pixels cannot be read
is tried once each time Project ROIs is opened, with one message.

### Model

Must prioritize:

- model diagnostics
- target/calibration-set/model summaries
- fit readiness / validation context

Minimum acceptable v3 state:

- if full diagnostics are not yet implemented, the workspace must still give
  visual priority to model-related summaries and statuses over Explore plots

### Predict

Must prioritize:

- prediction status
- model/dataset/reference correction context
- prediction result visualization

Minimum acceptable v3 state:

- if full result dashboards are not yet implemented, the workspace must still
  give visual priority to prediction-related summaries and statuses over
  Explore plots

## Plot panel policy

This section applies to every scientific plot in the viewer. That includes the
Explore plots and the spatial image, the Model diagnostics, the prediction map,
and every plot added later.

### Panel

Each plot is shown in its own plot panel with a header. The header contains:

- the plot title (the title is not drawn a second time inside the plot)
- a help control (**?**) when the plot has a help text; required for the
  Model diagnostics (`model-workspace-diagnostics-contract_v3.md`)
- a maximize/restore control
- an export menu

### Legends and empty plots

- a legend or a list of values covers no data and is not cut off at
  1536 × 864
- a panel without data shows a sentence, no axes (engiNIR 1.9.8)

### Maximize

- In a grid of panels, maximize makes the panel fill the workspace's primary
  content region in place.
- In an Explore dock, maximize enlarges the dock to the main-window area.
- Restore uses the same control, a double-click on the header, or `Esc`. A
  docked panel returns to its dock position.
- Maximize and restore must not change:
  - the active workspace
  - the selected objects
  - the data shown by other panels
- Restoring must not redraw panels whose payload is unchanged.

### Export

Every plot panel offers these exports:

- **PNG** at 300 dpi or more, and **SVG**:
  - The export contains the same data, the current axis limits and the
    axis directions as the panel (a dataset shown flipped is exported
    flipped; decided 2026-12-10, 1.9.1).
  - It is rendered in a print style (light background, dark text), whatever
    the screen theme.
- **CSV** of the plotted data: one row per point, bin or band, exactly as drawn,
  and for images and maps a matrix of every frame and row, also where the screen
  shows a subsampled preview (decided 2026-12-22, 1.10.1).
  - Column names carry units where the plot has units.
  - ROI rows carry both the ROI name and its stable id.
  - The file starts with `# key: value` provenance lines:
    - always: the plot id, the enginir version, the export time (ISO 8601) and
      the project id
    - when they apply: the dataset id, the signal unit, and the calibration-set,
      recipe, model and prediction-run ids
    - for model plots also: the component count and the CV scheme

`File > Export Plots...` writes PNG and CSV of every plot of the active
workspace that shows data into one folder:

- Files are named by plot id, and plots without data are listed as skipped.
- Pages that were not opened yet are included.
- Replacing files, or writing more than 1 000 000 values in total, needs
  confirmation first.

- **Excel** (`.xlsx`, 1.10.1): the same table, with the provenance on a second sheet, written
  in a background job. Refused, naming CSV, when the table is larger than a sheet; a text
  is never a formula.

ROI spectra are exported by `Project.export_roi_spectra`, as CSV or Excel: pixels or ROI
means, in a signal and with a preprocessing that the file names; ROIs that cannot give the
signal are left out and named. The ROI table exports what it shows.

Required behavior:

- export of an empty plot is disabled, with the reason visible
- an export of more than 1 000 000 values asks for confirmation before writing
- export failures are user-visible errors and are logged
- export never writes into the project file and never changes project objects

### Layout

- In `Model` and `Predict`, the primary content region is a fixed grid of plot
  panels. The grid may be organized in named pages, shown as sub-tabs inside
  the workspace.
- Panels snap into the slots their page defines. Free-floating plot windows
  are not the layout model, and the workflow strip remains the primary
  navigation.
- Users can maximize and export panels. They cannot change which plot occupies
  which slot (see the model diagnostics contract, non-goals).
- The maximized panel of each workspace page is UI state. It is stored in
  the user settings, never in the project file, and `Reset Layout` restores
  the defaults.
- A maximized dock and the active page are not stored: a dock maximize is
  transient, and a new model opens the `Fit` page.

### Redraw

- A page builds its panels the first time it is shown.
- A panel redraws only while visible, and only when its payload changed.
- Changing one plot (for example its mode or output selection) must not redraw
  the other panels.

### Extensibility

A new plot is added as a plot-panel definition. It must provide:

- its rendering
- its empty state
- PNG/SVG export
- CSV export

A test that iterates over all registered plots verifies this.

## Public widgets

Decided 2026-11-24: other Qt applications,
such as a status window on a production line, show scans, layouts and
predictions with the viewer's widgets, so a tablet looks and reads the same
in the viewer and on the line.

- a dataset's display orientation (decided 2026-12-09, 1.9.0): the widgets
  take it as arguments, for scans that are not project datasets:
  `FalseColorCanvas.set_image(rgb, flip_frames=, flip_rows=)` and
  `set_orientation`, `PredictionMapWidget.show_maps(..., flip_frames=,
  flip_rows=)`, and `roi_grid(..., flip_frames=, flip_rows=)` for cell names
  as shown; arrays, cells, clicks, `cell_hovered` and `hovered` keep recorded
  frames and rows; `FalseColorCanvas.view_box` (the pyqtgraph view: mouse
  mode, shown direction) is public since 1.9.1
- `enginir.viewer` exports `apply_theme`, `theme_tokens`, `value_colormap`,
  `heat_colormap`, `PredictionMapWidget` and `FalseColorCanvas`; `enginir`
  exports `false_color_image` (Qt-free). These names and the members listed
  in the API reference follow semantic versioning; every other viewer name is
  internal.
- `apply_theme(app, dark=None)` uses the user's saved mode; an explicit mode
  is applied without changing the saved choice.
- `PredictionMapWidget.show_maps` shows maps given as arrays (prediction,
  DModXPS, T²PS, their 0.95 limits, the unit and a color range) exactly as the
  Predict workspace shows a prediction: the same layers, limit overlay and
  counts above the limits, through the same rendering. `excluded=` (a bool
  image of the prediction's shape, e.g. `Prediction.excluded_pixels`) is
  grayed on the Prediction layer as the viewer grays excluded pixels and
  counted in the stats line; `regions=` (`GridCell`s) fades the pixels outside
  them as above, the counts made on the full arrays; a cell outside the map,
  a mask of another shape or not bool is refused (decided 2026-12-06, 1.8.7).
  `limit_args=` (*N*, *K*, *A*, e.g. `Prediction.limit_args`) adds the level
  scale above; *N*, *K*, *A* without a DModX limit are refused.
- `FalseColorCanvas.show_cells` outlines layout cells (`GridCell`) in the
  image's pixels, optionally colored per cell; `cell_hovered` names the cell
  under the cursor (`""` outside every cell). The ROI grid dialog's preview
  draws its cells with the same function.
- `false_color_image(path)` is the image the Explore workspace shows for the
  scan (the same bands and stretch), read in blocks of frames from the file
  opened read-only; a file without wavelengths needs its three `bands`, or
  its axis as `wavelengths=` (an array, a wavelength table or its name), on
  which the bands nearest 1650, 1300 and 1050 nm are chosen (decided
  2026-12-02, 1.8.6)
- Layouts are not project objects: an application keeps the `roi_grid`
  parameters of its layout itself and shifts it by changing `origin`.

## Long-running service contract

The following actions are long-running service actions in v3:

- fit model (including building its calibration set)
- run prediction

Required behavior:

- start work off the UI thread
- keep the UI responsive
- show visible in-progress status
- show an indeterminate or determinate progress animation
- prevent duplicate concurrent submission of the same action from the same view
- surface failures as user-visible errors

Required visible status shape:

- a phase-local service status line
- a visible busy indicator while the action runs

Recommended v3 pattern:

- phase-local indeterminate progress bar
- short status text such as:
  - `Fitting model...`
  - `Running prediction...`

Additional prediction requirement:

- prediction should use determinate progress when chunk totals are known
- prediction status must expose at least these phases:
  - `Preflight`
  - `Loading`
  - `Reference correction` (phase `correcting`)
  - `Preprocessing`
  - `Predicting`
  - `Writing`
  - `Finalizing`
  - `Rendering`
- prediction failures must preserve the failed phase in the user-visible error
  or service status

Forbidden behavior:

- freezing the whole window during model fit or prediction
- silent background failure
- requiring users to inspect logs to learn whether the action is still running
- showing only a single undifferentiated `Running prediction...` status for a
  long chunked prediction job

v3 performance rules for long-running actions:

- the primary workspace summary page must mirror the same busy/progress state as
  the local workflow controls
- repeated status refreshes should be coalesced rather than redrawing the same
  workspace page immediately for every signal

## Action availability contract

Each workspace must expose only actions that are valid in the current window mode.

Required invariant:

- invalid actions must be either:
  - disabled with an explanatory hint, or
  - hidden when their presence would imply an invalid workflow

Forbidden invariant:

- a clearly invalid action remaining fully enabled and failing only after a long
  backend path

## Preflight visibility contract

Before launching a long-running action, the UI must surface the relevant
readiness state in the active workspace.

Examples:

- number of labeled ROIs for the selected target
- whether the selected validation strategy is possible
- whether the chosen reference correction can satisfy the requested signal unit
- whether a model exists and is compatible for prediction
- whether prediction can replay the preprocessing recipe before a worker is
  launched
- whether the selected reference correction will clip reflectance values, after the run
  has enough data to report counts

v3 rule:

- readiness may be shown as short status lines, warnings, or inline validation
- it must not be hidden only in backend exceptions or logs
- preflight-detectable prediction failures must be shown before job submission,
  including bare-estimator predictors, unsupported dtypes, missing stateful
  preprocessing state, and executable dataset/reference correction/model incompatibilities

## Redraw and visibility contract

v3 requires explicit redraw discipline for heavy UI surfaces.

Required behavior:

- only the active workspace may redraw its heavy primary widget
- hidden Explore dock panels should defer expensive rebuilds until shown again
- repeated shell refresh requests should be coalesced into one event-loop refresh
- unchanged diagnostics/map payloads should be treated as no-op redraws
- Predict map rendering must prefer preview or sliced artifact reads over
  hydrating complete large prediction arrays

Allowed v3 behavior:

- default-visible Explore panels may perform one initial build before the main
  window is shown so guides and labels exist immediately after viewer
  construction
- small prediction maps may be fully materialized for interaction when they fit
  the configured preview threshold

Forbidden behavior:

- redrawing Model diagnostics and Predict map surfaces while those workspaces
  are hidden
- recomputing hidden Explore plots on every frame/row/band/unit change
- forcing full-figure redraws for identical payloads

## Navigation contract

Switching workspaces must preserve:

- current project
- current dataset attachment
- current cursor/frame/row/band
- selected target where applicable
- active model where applicable

Switching workspaces must not:

- implicitly create datasets, reference corrections, ROIs, calibration sets, models, or predictions
- silently reset the current scientific context

## Simplicity principle

v3 favors progressive disclosure over maximal simultaneous visibility.

Required interpretation:

- power comes from clear phase separation and persistent context
- power does not require showing every control and every plot at once

Therefore:

- one active workspace must have a clear primary focus
- secondary panels are allowed
- “everything visible at once” is not a valid success criterion

## v3 minimum acceptance criteria

The UI satisfies this contract only if all of the following are true:

- there is an explicit visible active-workspace concept
- the active workspace is one of `Explore`, `Model`, or `Predict`
- top-level navigation is the workflow strip (Data, ROIs, Values, Model,
  Predict), which opens the three workspaces
- there is a persistent project browser
- project-only vs dataset-attached state is visible
- dataset-derived actions are disabled or blocked before invalid execution
- fitting and prediction show non-blocking in-progress feedback
- prediction preflight blocks recipe/predictor/dtype/source/reference correction
  incompatibilities before launching a long-running job
- multi-output prediction maps require an explicit output selection and never
  silently show only the first output
- prediction run summaries surface reference correction clipping telemetry when clipping
  occurred
- the global status strip remains visible across all workspaces
- Explore, Model, and Predict controls are not collapsed into one
  undifferentiated phase-less control area
- the active workspace has a clear primary content region
- every scientific plot is a plot panel that can be maximized and restored and
  exported as PNG, SVG and CSV, with the CSV provenance header

## Out of scope for v3

- final visual styling/theme decisions
- exact typography and iconography
- advanced docking persistence rules
- multi-window coordination semantics beyond current project/dataset attachment rules
- a final dedicated modeling-diagnostics dashboard
- a final dedicated prediction-results dashboard

Those may evolve, but they must not violate the workspace/action rules above.
