# Viewer architecture

Developer reference for the `src/enginir/viewer/` module.

---

## File inventory

| File | Responsibility |
|------|----------------|
| `__init__.py` | Public API: `open_viewer()`, `open_project()`, resolved on first use (see Startup) |
| `_open.py` | `open_viewer`, `open_project` and the startup loaders behind them |
| `_files.py` | `_is_project_file` (h5py imported on use) |
| `_warmup.py` | `start_warmup`: imports the library and the main window while the welcome window waits (see Startup) |
| `_startup_clock.py` | The time since the operating system started the process, for the `Startup timing` log lines |
| `__main__.py` | Launcher `main` of `enginir-viewer` (GUI script: no console on Windows) and `enginir-viewer-console`; without a console, its messages and a failed start go to a message box; `--install-shortcut` / `--remove-shortcut` |
| `_windows_shell.py` | Windows Start menu and desktop shortcuts through the shell's COM interfaces with `ctypes` (no Qt, no extra package): target the windowless launcher, the engiNIR icon and the taskbar id `WINDOWS_APP_ID`, which the running viewer also sets |
| `_app.py` | QApplication singleton, platform choice (Wayland on WSLg, X11 on other mixed sessions), application icon (on Windows with its own taskbar app id, `WINDOWS_APP_ID` from `_windows_shell`, so the taskbar shows the engiNIR icon instead of grouping the window under python.exe), the application-wide event filter (dialog centering; on WSLg Wayland, combo popups release their native window after hiding, because WSLg keeps an unmapped popup on screen, microsoft/wslg#1522) |
| `_theme.py` | The colour tokens of the dark and light theme (`TOKENS`), the categorical data colours (`SERIES`), the value and heat colour maps; the Qt palette and style sheet are generated from the tokens; `preferred_dark` is the theme to start with (the desktop's with "Follow the system"). No other viewer module writes a colour (`tests/test_theme.py`) |
| `_icons.py` | The line icons (Tabler Icons, MIT, `_resources/icons/`) rendered in a theme colour |
| `_workflow_strip.py` | `WorkflowStrip`: the steps Data → ROIs → Values → Model → Predict under the menu bar (arrows between them, open checks in a round badge), their state from `Project.checks()`; navigation only |
| `_bottom_panels.py` | `ChecksPanel` (the library's checks with fix buttons) and `ModelsPanel` (models with figures of merit and the library's verdict), tabs of the bottom panel |
| `_preferences.py` | `Preferences` (stored per user in `preferences.json`, never in a project), `PreferencesDialog` (Edit > Preferences: Appearance, Data and paths, Fitting defaults, Prediction defaults, Plots and export, Performance, Logging, Keyboard); the interface scale (`QT_SCALE_FACTOR`) and BLAS threads act through the environment; Performance shows the local cache's size with Clear Cache (`enginir._local_cache`) |
| `_state.py` | `ViewerState` (UI) + `ProjectState` (Qt adapter over `enginir.Project`) |
| `_write_progress.py` | `WriteProgress`: while a large write runs (`ProjectState.write_in_background`), input to the writing window (its widgets, dialogs, menus and actions; not other windows) and closing it are blocked and, after 0.4 s, a progress window says what is written |
| `_canvas.py` | `FalseColorCanvas` (pyqtgraph image surface, crosshair, ROI draw/selection, layout cells with `show_cells`; public). `set_orientation` shows a dataset flipped by inverting the view's axes (`invertX`, `invertY`), so pyqtgraph maps clicks back to recorded pixels; a position is the pixel under the cursor (`floor`), and the crosshair sits at its middle; without an image a sentence replaces the axes (`_show_axes`); labels sit at each outline's shown top-left corner (`_place_labels`); the sensor frame and spatial profile follow the row direction through `link_rows` (`sigStateChanged`) |
| `_panels.py` | Explore plots: Histogram and Spectrum (matplotlib); Sensor Frame (pyqtgraph `_ImagePanel`); Spatial Profile (pyqtgraph, upright) |
| `_viewer.py` | `HSIViewer(QMainWindow)`: menus (every action; no toolbar), the workflow strip, Project and Properties on the left, the Settings dock on the right (the workspace controls; the Model workspace's fit settings are the embedded fit form), the bottom panel (Checks, ROI table, Models, Log as tabs), status strip, workspace host; `run_fix` runs the fix a check offers |
| `_welcome.py` | Launcher window with recent files list (drawn without file access; checked in a job) and startup routing |
| `_windows.py` | The registry of open top-level windows (`keep_open`, `open_windows`); see Window lifetime |
| `_recent.py` | MRU file list (`~/.config/enginir/recent.json`): each entry's path and kind (project or dataset); `check` (in a job) tells which exist |
| `_spatial_image.py` | `SpatialImage` (calculates the chosen band, band area, similarity or PCA score with `enginir._image_maps` in a job and gives it to the canvas) and `ImageSettings`, its group in the View settings |
| `_table_import.py` | `RowsGroup` (Add Dataset > Make the rows ROIs), `ImportValuesDialog` (ROI table > Import Values...) and their `TargetColumns`; the rules are in `enginir._tables` |
| `_contribution_plots.py`, `_compare_plots.py` | the plots of the Contributions and Compare pages; `ContributionBar` (which ROI, compared with what), `PixelContributions` ("Why?" of a map pixel) |
| `_kind_plots.py` | what the Model plots show for a PCA and a PLS-DA (title, help, drawing and table by plot id) |
| `_evidence_plots.py` | the Evidence page: its plots and `EvidenceBar`, which starts the tests of `Model.permutation_test`, `cv_anova` and `jack_knife` in a job |
| `_report_dialog.py` | Model > Model Report...: the optional parts of the report that `Model.report` writes |
| `_audit_trail.py` | `AuditTrailDialog` (Project > Audit Trail...) and `ask_reason`, which `ProjectState.ask_reason` calls when the library says that a change needs a reason |
| `_convert.py` | asks to convert a project of an earlier format when it is opened, and opens the copy |
| `_explain.py` | `Explanations`: reads what these pages show in background jobs, the newest request wins |
| `_roi_export.py` | `RoiSpectraExportDialog`: signal, rows and preprocessing of the exported ROI spectra |
| `_eda.py` | `EDAView` — signal, preprocessing and ROI controls (project actions are menu items) |
| `_attachment.py` | Project/dataset binding validation |
| `_modeling.py` | `ModelingView` — target (`TargetSelectionDialog` to select, `NewTargetDialog` for name and unit; `HSIViewer.new_target` then opens the ROI table on the new column), target values (ROI table) and the Fit settings: `FitModelDialog`, embedded in the Settings dock (`embed_fit_settings`), not opened as a dialog: foldable parts Data, Preprocessing, Bands, Model, Validation, Fitting (components or Auto with a rule; pixel subsample, scaling, DModX exclusion → `FitSpec` and hyperparameters), the selected model's settings until they are edited, and the actions (`take_fit_footer`: changed line, Load Model Settings, Fit Model) placed under the scrolling settings by the window. Load Model Settings presets the form from a stored run; the preset recipe's AsLS fields and `sg_edges` are kept, as the form has no controls for them, and so is the stored algorithm, which the form adds to its hyperparameters for the same model type. The Bands part (keep/exclude text, water-band menu, Select on Plot, Propose) feeds the recipe and the Explore preview (`ViewerState.bands_keep/bands_exclude`); `workspace_summary` gives the Fit summary (with the signal and preprocessing and the dataset count); `_component_payload` adds curve, loadings, CoeffCS, VIP, selectivity ratio, mean spectrum and calibration distances to the diagnostics payload; `_roi_score_payload` passes the ROI scores the fit stored (`diagnostics/roi_scores`) and never rebuilds them from pixel counts. `_app`'s dialog centring skips the embedded form (it centres windows only) |
| `_model_diagnostics.py` | Model workspace diagnostics surface (Spectral page: coefficients, CoeffCS, loadings, VIP, VIP sorted, selectivity ratio; lines over wavelength break at band-selection gaps) |
| `_band_ranges.py` | `BandRangeDialog` (drag keep/exclude ranges on the mean spectrum of the target's ROIs, loaded in a job, with the selected model's VIP or coefficients as a guide) and `ProposeBandsDialog` (runs `Project.propose_bands` in a job, progress through a polled counter, cancel flag) |
| `_prediction.py` | `PredictionView` (Predict ROIs and Predict map jobs, the ROI predictions of the session and their statistics for the current DModXPS exclusion, recalculated without predicting again) and `PredictionMapWidget` (color scale from the calibration range or user limits, ROI outlines, excluded pixels grayed, the Prediction interval layer of the 95 % pixel prediction intervals; public, with `show_maps` for plain arrays) |
| `_predict_dialogs.py` | `PredictRoisDialog`, `PredictMapDialog` (models by name, the chain read-only, refusal with the reason), the `predict.roi_results` plot spec |
| `_browser.py` | Read-only workspace object tree; retired models in their own section (`retired_models`) |
| `_inspector.py` | Selection-driven metadata display, names first and ids last (`_show` puts the ids in the tooltip too); `fit_summary` describes how a model was fitted, with its stored algorithm (models of engiNIR 1 may name one that no longer exists) (reads the stored exclusion arrays on demand) |
| `_jobs.py` | `BackgroundWorker`, `_CallbackRelay`, `start_background_job`, `BusyStatusWidget` |
| `_loading.py` | Shared wait-cursor/status/progress helpers for startup and open flows |
| `_data_helpers.py` | Dataset-shape and spectral array helpers shared by viewer workflows |
| `_project_rois.py` | `ProjectRoisView` (Explore's Project ROIs tab), `RoiMosaic` (stored ROI pixels as tiles, a `PlotSource`; `mosaic_layout` places them in a compact grid from `grid_cells` (a grid's stored positions, mirrored by `_shown_positions` when the grid was drawn while its dataset was shown otherwise, as read from the positions against the bounds) or at their scan positions, with room for text drawn in mosaic units; outlines in the value color; stretch shared or per dataset; each dataset's tiles flipped by `shown_patch` and placed as it is shown), specs `explore.roi_means`/`explore.roi_pixels` fed by `enginir.modeling.roi_spectrum_summaries`. Tiles arrive in background batches of 40 and are drawn incrementally with the stretch of the first batch, then re-stretched once together; target and value changes update the labels in place (coalesced), without a new layout |
| `_roi_table.py` | `RoiTableModel`/`RoiTableWidget`: sample labels and target values of all ROIs (a Sample column, one column per target), Enter-to-next-row editing, column paste, dataset and missing-value filters; **New Target...** (`new_target_requested`, handled by `HSIViewer.new_target`) and a hint while the project has no target; labels are written through `ProjectState.set_roi_samples` → `Project.save_roi_sample` |
| `_roi_grid.py` | `RoiGridDialog`: a grid of equal ROIs by number, size, origin and spacing (`roi_grid`), empty-position buttons, a live preview on the canvas (outside cells red); `GridDefaultsDialog` (ROI > ROI Grid Defaults...) and the shared `GridGeometryForm` |
| `_grid_settings.py` | `GridDefaults` every new grid starts with, in the user settings (`roi_grid.json`) |
| `_data_files.py` | `AddDataFileDialog` and `DataFileRequest`: the reference correction of a dataset added to a project, or another one for a dataset of the project (`replacing`) (reference files, frame ranges, shared references, levels, raw) and, for a file without wavelengths, the wavelength table and the display orientation (`orientation_boxes`, from Preferences or, from Predict, `HSIViewer._calibration_flips`); `DatasetOrientationDialog` (Project > Dataset Orientation, `HSIViewer.orient_dataset` → `ProjectState.set_dataset_orientation`); `SetWavelengthsDialog` (Project > Set Wavelengths) |
| `_ui_helpers.py` | Shared plot styling and figure-layout helpers; `utc_time` (every time shown is UTC and says so); `DATA_FILE_FILTER` (the file types of all open dialogs); `natural_key` ("T2" before "T10", used by every sorted list of names); `legend_above` (a legend over the axes, in as many columns as fit); `NumberSpin` and `IntegerSpin` (fields that show any value of a wide range unrounded, as wide as the usual values need); `FlowLayout` (rows that wrap) and `CollapsibleSection` (a part of a settings form that folds to its header and a one-line summary); `unique_labels` (repeated labels told apart, for the dataset and model pickers, `HSIViewer._choose_id`: the chosen object, never the first of a label; viewer contract, Choosing an object by its label) |
| `_plot_panel.py` | `PlotSpec`, `PlotTable`, `PlotPanel`: one plot with a header (title, maximize, PNG/SVG/CSV export) |
| `_plot_grid.py` | `PlotGrid`, `PlotPage`, `PlotSlot`: paged plot grids with lazy pages and in-place maximize |
| `_plot_help.py` | `MODEL_PLOT_HELP`: the help text of each Model diagnostics plot (its **?** button); `docs/user_guide/model_plots.rst` carries the same texts, and a test keeps them equal |
| `_plot_registry.py` | Registry of all plots and of the plot pages of each workspace |
| `_layout_settings.py` | Maximized plot per workspace in the user settings (`plot_layout.json`) |
| `_project_settings.py` | Last shown dataset per `project_id` in the user settings (`project_ui.json`) |

---

## Module dependencies

Arrows show import direction (A → B means A imports from B).

```
__init__  → _app, _viewer, _attachment, _recent, io
__main__  → _app, __init__, _welcome, _loading, _windows_shell, io.project_store
_app      → _theme, _windows_shell
_viewer   → _canvas, _panels, _eda, _modeling, _prediction, _state,
            _browser, _inspector, _model_diagnostics, _attachment, _loading, _theme
_eda      → _state, _modeling (NewROIDialog), _attachment, _loading, io
_modeling → _state, _jobs, io.project_store, modeling, prediction, project
_prediction → _state, _jobs, _predict_dialogs, io, prediction, project
_browser  → _state
_inspector → _state, io.project_store, project
_panels   → _state
_canvas   → (no viewer imports — standalone pyqtgraph widget)
_jobs     → (no viewer imports — standalone Qt threading)
_loading  → _jobs
_state    → io, project, preprocessing, prediction
```

Key: `_canvas.py` and `_jobs.py` still have the loosest coupling in the viewer
package and remain the easiest parts to test or reuse independently.

---

## State management

### ViewerState (UI / EDA state)

Owns the loaded hyperspectral cube and all interactive settings:

- `cube` (ndarray, uint16 or float32), `wavelengths`, `meta`
- Current position: `frame`, `row`, `band` (with setters that emit signals)
- Signal unit: `y_unit` ("DN" / "Reflectance" / "Absorbance")
- Preprocessing: `preprocess_filter`, `sg_window`, `sg_polyorder`, `preprocess_snv/msc/emsc/detrend`
- The preprocessing, axis units, pixel size and band ranges are the user's choices: `load_dataset` keeps them and resets only what belongs to the file (position, signal unit, references)
- Dark/white references, reference correction levels
- Image cache: `_image_cache` (invalidated by any setter that affects the image)

**Signals:** `frame_changed(int)`, `row_changed(int)`, `band_changed(int)`, `units_changed()`

**Key methods:**
- `current_frame_image()` → fully processed `float32` `(height, n_bands)` for current frame
- `get_spectrum(row)` → (n_bands,) at row in current frame
- `get_spatial_profile(band)` → (height,) at band in current frame
- `raw_false_colour_rgb()` → raw `float32` preview image for the central spatial canvas
- `has_dataset` → explicit project-only / empty-dataset guard used by the shell

### ProjectState (Qt adapter)

Wraps the `enginir.Project` of the open file: every write goes through
`Project.save_*`, which validates and stores the object; `ProjectState`
mirrors the project's collections for the widgets and emits a Qt signal per
change. It holds no workflow rule: Explore and Predict build datasets,
reference corrections and ROIs with the shared functions of `enginir._workflow`
(`resolve_dataset`, `make_reference_correction`, `resolve_reference_correction`,
`resolve_prediction_reference_correction`, `reference_levels_warning`, `make_roi`).

Runtime collections include:

- `project_path`, `project_meta`
- Collections: `datasets`, `reference_corrections`, `rois`, `targets`, `target_assignments`, `recipes`, `input_contracts`, `calibration_sets`, `models`
- `predictions`: the in-memory `PredictionResult`s of this session (newest last, at most `SESSION_PREDICTIONS` = 3, cleared on a project switch); stored `/predictions` runs are not shown
- `roi_results`: the per-ROI prediction statistics of this session, one `RoiPredictionSummary` per model (`set_roi_results`, signal `roi_results_changed`); `PredictionView` sets them after every recompute and the ROI table shows them as read-only columns; cleared on a project switch, never stored
- `model_registry` (in-memory fitted model objects)

**Signals:** `project_loaded()`, `datasets_changed()`, `reference_corrections_changed()`, `rois_changed()`, `targets_changed()`, `target_assignments_changed()`, `recipes_changed()`, `input_contracts_changed()`, `calibration_sets_changed()`, `models_changed()`, `predictions_changed()`, `model_fitted(str)`, `active_model_changed(str)`, `prediction_completed(str)`, `write_finished()`, `write_failed(str)`

**Key methods:**
- `new_project(path)`, `open_project(path)` — create/load HDF5 project
- `reload()` — re-read the project file. Several windows stay in step without it: every write (`_written`) hands the writer's objects to the other `ProjectState`s of the process on the same project file (`Project.update_from`, no file read), which refresh their views on the next event loop pass; a window in its own large write re-reads the file when it ends, before it hands its objects on (so another window's edit made meanwhile is kept)
- small edits (`set_roi_values`, `set_roi_samples`, `set_roi_roles`, `assign_target_to_roi`, `set_dataset_label`, `rename_model`) run inside `Project.writing_behind(queue)`: checked and mirrored at once, written by the process's write queue of the project file (`enginir._write_queue`, one per file, shared by the windows); every write to the file and every read of its objects waits for it first (`project_store`); a failed write emits `write_failed` after `reload()`; `wait_for_writes(window)` (closing, with a progress window after 0.4 s) and `pending_writes` (viewer contract, Small edits); at exit `wait_for_all_queued_writes` writes every queue to its end and gives one up only when none of its edits ended for 60 s
- a project on a network drive is backed up before the session's first write (`io._backups`, set up in `_set_project`): every writer asks `_require_project(action)`, which makes a due backup on a helper thread behind a progress window, except for small edits (`behind=True`), whose backup the write queue makes (viewer contract, Backups and the local cache)
- `write_in_background(window=, text=, write=, on_done=, on_error=)` — a large write (storing ROIs, saving a fitted model, compacting) in a background job: `writing` is set, the writers' `_written` and change signals are kept and replayed on the UI thread when it ends (also after a failure), then `write_finished`; the checks and the Project ROIs reads wait for it (viewer contract, Large writes)
- `locate_data_file(dataset_id, path)` — `Dataset.locate`: accept a moved file only if its pixels equal the stored ROI pixels, then update `source_path` and `relative_path`
- `find_data_file(dataset_id)`, `data_file(dataset_id)` — `Project.find_data_file`: where a data file is this session (next to the project, stored path, drive mapping), never written; the viewer opens, predicts and marks "(not found)" through it
- `dataset_id_of(path)` — the dataset a path belongs to at any of its candidate paths (`is_data_file_of`)
- `moved_data_files(old, new)` — missing data files that exist after the folder change of one Locate (`moved_path`), for `HSIViewer._locate_moved_data_files`
- `register_dataset(...)`, `set_active_reference_correction(...)`, `add_roi(...)`, `define_target(...)`, `assign_target_to_roi(...)` — store through `Project` + emit
- `add_prediction(result)` — keep a computed prediction for the session (the Predict page's job makes it with `prefer_saved_model=True`, so a model fitted in the session gets the DModXPS and T²PS maps); nothing is written
- Fitting and predicting run in the viewer's jobs (`_jobs.py`); the library services they call are `enginir.modeling.fit_model` and `enginir.prediction.predict_with_model`

---

## Identity

The viewer refers to every project object by id: browser payloads, the ROI
table rows, the Project ROIs tiles, canvas ROI items, Model plot selections
and every write carry ids. It reaches the library's `Project` only through
`ProjectState` and the typed, id-based methods (`save_*`, `remove_*`,
`reload`); the name-based functions and name-keyed views (`Project.roi`,
`.target`, `.model`, `set_value`, `fit`, `project.rois`, …) are for scripts,
and `tests/test_headless_api.py::test_the_viewer_never_addresses_objects_by_name`
fails if the viewer calls them. Names are display text and may repeat; datasets are shown by `ProjectState.data_file_label(dataset_id)`.

## Signal wiring

Wired in `_viewer.py:_wire_signals()`:

**Panel → State:**
```
Sensor Frame panel (`SensorPanel`).row_pick    → ViewerState.set_row
Sensor Frame panel (`SensorPanel`).band_pick   → ViewerState.set_band
SpatialProfilePanel.row_pick  → ViewerState.set_row
SpectrumPanel.band_pick → ViewerState.set_band
```

**Canvas → State:**
```
FalseColorCanvas.clicked → HSIViewer._on_canvas_click → ViewerState.set_frame + set_row
FalseColorCanvas.roi_selected → ProjectBrowser.select_payload
```

**State → UI:**
```
ViewerState.frame_changed → canvas crosshair update, status strip
ViewerState.row_changed   → canvas crosshair update, status strip
ViewerState.band_changed  → status strip
ViewerState.units_changed → status strip
```

**ProjectState / service state → UI (coalesced shell refresh):**
```
project_loaded, rois_changed, targets_changed, target_assignments_changed,
calibration_sets_changed, models_changed, predictions_changed, active_model_changed
ModelingView._service_status.status_changed
PredictionView._service_status.status_changed
```

`HSIViewer.schedule_workspace_content_refresh()` coalesces repeated refresh
requests into one event-loop update, and only the active workspace page redraws
its heavy widgets.

---

## Background jobs

Pattern: `_jobs.py:start_background_job(owner, fn, on_success, on_error, on_finished)`

1. Creates `_CallbackRelay` (parented to `owner` to prevent GC)
2. Creates a `BackgroundWorker`, which stays on the main thread
3. Creates a `_JobThread` that calls `worker.run` and has no event loop
4. Wires: `worker.succeeded → relay.handle_success`, `worker.failed → relay.handle_error`, `thread.finished → relay.handle_finished`, then `deleteLater` of worker and thread, on the main thread
5. Starts thread
6. Returns `(thread, worker, relay)` — caller must store all three

**Used by:** `_modeling.py` (fit model), `_prediction.py` (predict dataset), `_loading.py` (launcher startup jobs)

**No Qt object belongs to a job's thread,** so none is deleted on it. Qt deletes a `QObject` while it holds a lock of the objects connected to it, and calls
their `disconnectNotify`, for which PyQt takes the GIL. The main thread, holding the GIL, needs the
same lock to connect a signal, for example inside `QPushButton()`: both waited forever (until 1.9.8).
`tests/test_window_lifetime.py` checks where worker and thread live and are deleted.

**No job starts while a window is built or shown.** A job that a window starts
while it is built, or just before it is shown, uses
`start_background_job_soon`, which starts it from the event loop once the
current call has returned: the data-file lookup at project open, the
welcome window's recent-files check and the Open Recent menu's check. A
project window hung on macOS in `show()` while such a thread started
(2026-11-19); `tests/test_startup.py` checks the order.

**Error contract:** `BackgroundWorker.run()` catches `Exception`, logs via `logger.error`, emits `failed(str)`. Callers show `QMessageBox` in `on_error` callback.

Both Modeling and Prediction expose `BusyStatusWidget` state in two places:

- the control-panel workflow group
- the primary workspace summary page in `_viewer.py`

Sample-set build and model fit currently use indeterminate progress. Prediction
uses structured service events and switches to determinate chunk progress when
the total is known; the visible phase distinguishes preflight, loading,
reference correction, preprocessing, inference, writing, finalization, and rendering.

Startup and file-open feedback uses `_loading.py`:

- `ViewerBusyContext` centralizes wait cursor, disabled controls, and optional status-bar/status-widget text.
- The welcome screen shows progress in the same `_jobs.BusyStatusWidget` as the workspaces: Qt's native busy bar, or a determinate bar once a `LoadingProgressEvent` carries a total.
- Payloads are read with `_jobs.start_background_job(...)` before Qt widget construction.

The welcome launcher uses this for dataset/project reads so the UI remains
responsive between selecting a file and the main shell appearing. Main-window
open/attach paths use the same busy context for status-bar feedback and wait
cursor coverage around blocking work.

The Checks panel uses a job too. `HSIViewer.refresh_checks` shows
`Project.checks(predict=False)` at once and starts a job for
`_guidance.prediction_roi_checks`, which predicts the prediction ROIs with the
newest model (cached per project file, model and ROI in the library). When
the job ends, `_apply_prediction_checks` replaces the Predict step's checks,
unless a newer refresh came first (`_checks_generation`). The Predict page's
ring is the `unusual` mark that `PredictionView` gives each result row from
`enginir.prediction.unusual_rois`; the viewer compares no shares itself.

---

## Payload protocol

`ProjectBrowser` items store a dict via `Qt.ItemDataRole.UserRole`:

```python
{"kind": "section",            "id": "datasets",    "label": "Datasets"}
{"kind": "dataset",            "id": "<uuid>"}
{"kind": "reference_correction", "id": "<uuid>"}
{"kind": "roi",                "id": "<uuid>"}
{"kind": "target",             "id": "<uuid>"}
{"kind": "target_assignment",  "target_id": "...", "roi_id": "..."}
{"kind": "calibration_set",         "id": "<uuid>"}
{"kind": "input_contract",      "id": "<uuid>"}
{"kind": "model_record",          "id": "<uuid>"}
{"kind": "prediction",         "id": "<uuid>"}
```

Consumers:
- `_inspector.py:show_item()` dispatches via an explicit handler map
- `_viewer.py:_on_project_browser_selection_changed()` routes to canvas, modeling view, prediction view
- `_canvas.py:select_roi()` highlights the ROI overlay

---

## Public widgets

`enginir.viewer` exports a few widgets for other Qt applications (viewer
contract, Public widgets): `apply_theme`, `theme_tokens`, `value_colormap`,
`heat_colormap` (`_theme.py`), `PredictionMapWidget` (`_prediction.py`) and
`FalseColorCanvas` (`_canvas.py`). Only the members listed in
`docs/api/viewer.rst` are public; the viewer's own entry points
(`update_data`, ROI drawing, `set_grid_preview`) stay internal.

- `PredictionMapWidget.show_maps` builds the same payload as the Predict
  workspace (`_map_previews`) from plain arrays, so both render through
  `update_data`. Its excluded mask (`excluded`) and the viewer's
  (`removed_limit`, computed with `prediction._rois.excluded_mask` on the
  shown maps) are drawn by the same code; `regions` (cells, or the viewer's
  prediction ROIs with Dim outside ROIs) fade the rest and scope the numbers.
  `limit_args` (from `PredictionResult.limit_args` in the viewer, the caller's
  in `show_maps`) gives the DModXPS `_LayerView` its `levels`
  (`level_ticks`), drawn by `_show_levels` on a secondary y axis of the color
  bar; the gap between map and bar (`_bar_pad`) is the same for every layer
  of a payload, and a payload with another gap makes a new color bar after
  giving the map back its own grid cell (`_ax_spec`).
- Each layer is drawn from a `_LayerView` (colormap, explicit limits, color
  bar label). The color bar has one mappable for the widget's life, so a
  layer change redraws it in place; `_fit_layout` fits the margins once per
  payload and canvas size over every layer's view, so the map does not move
  when the layer changes.
- `FalseColorCanvas.show_cells` and the grid dialog's preview
  (`set_grid_preview`) draw cells with one helper (`_draw_cell`); hover
  reports the cell under the cursor (`cell_hovered`), pixel `(f, r)`
  covering `[f, f + 1) x [r, r + 1)` as the outlines do.
- `apply_theme` sets the mode without saving it as the user's choice
  (`apply_qt_theme(..., remember=False)`); the viewer's theme toggle saves it.
- The image comes from `enginir.false_color_image` (`_false_color.py`,
  Qt-free); `ViewerState.raw_false_colour_rgb` uses the same stretch
  (`stretch_rgb`), so a scan looks the same in both.

---

## Preprocessing pipeline

`ViewerState.current_frame_image()` applies three stages in order:

```
1. Signal unit:  raw DN  →  Reflectance  →  Absorbance
   - DN: raw float32 passthrough
   - Reflectance: _to_reflectance() (dark/white ref or default levels)
   - Absorbance: -log10(reflectance)

2. Filtering (mutually exclusive):
   - none / sg_smooth / sg_d1 / sg_d2
   - SavitzkyGolay(window, polyorder, deriv)

3. Scatter correction and baseline (stackable, in order):
   - SNV → MSC → EMSC → Detrend
```

Result is cached in `_image_cache`, invalidated by any setter that changes
frame, signal unit, or preprocessing parameters.

## Performance rules

### Memory-aware data flow

- Project open is metadata-first: the default `load_project_store(...)` call keeps ROI spectra and heavy model/prediction artifacts on disk.
- Working spectral arrays in viewer/modeling/prediction paths default to `float32`.
- ROI sample-set construction bulk-loads ROI spectra from one HDF5 file handle instead of reopening the project per ROI.
- Prediction and model artifact arrays are loaded through bounded or explicit on-demand helpers.

### UI responsiveness

- `HSIViewer` only refreshes the active workspace's heavy widget (`ModelDiagnosticsWidget` or `PredictionMapWidget`).
- Repeated shell refresh requests are coalesced through `QTimer.singleShot(0, ...)`.
- Explore dock panels defer rebuilds while hidden, but the default visible Explore panels still perform one initial build so guides and labels exist immediately after viewer construction.
- `HistogramPanel` updates its existing bar artists in place instead of rebuilding the axes on every frame/unit change.
- `ModelDiagnosticsWidget` and `PredictionMapWidget` skip redraws for unchanged payload objects.
- Each plot panel has its own canvas. Changing one plot redraws only that plot. A page draws when it is first shown, and a panel draws only while visible.
- Figure layout is recomputed for a new payload or a new canvas size (`maybe_tight_layout(...)` for in-place panels), not on every redraw.
- `benchmarks/test_plot_performance.py` (opt-in, `ENGINIR_PERF=1`) times the Model diagnostics against the single-figure baseline.
- Welcome-screen startup loads dataset/project payloads in a worker thread and only constructs Qt widgets on the GUI thread after loading completes.

### Startup

The start does little before the first window and nothing against data
paths on the UI thread:

- `import enginir` and `import enginir.viewer` resolve their public names on
  first use (PEP 562 `__getattr__`, with `TYPE_CHECKING` imports for the
  types). The launcher imports only its own modules, the standard library,
  loguru and Qt before the welcome window: no NumPy, scikit-learn, SciPy,
  pandas, h5py, matplotlib or pyqtgraph (`tests/test_startup.py` checks the list in
  a subprocess). A module of the launcher path imports the heavy parts
  inside the function that needs them.
- `_warmup.start_warmup` runs once the welcome window is painted: a job
  imports the non-Qt stack in named steps (`BACKGROUND_STEPS`: NumPy, SciPy,
  scikit-learn, h5py, matplotlib, engiNIR), then an idle `QTimer` imports the
  Qt modules (`UI_MODULES`, among them `_viewer`) one per step on the UI
  thread. Each step logs its time and what it loaded ("warm-up imported scipy
  in 0.58s (644 modules, 104 native, 61 MB native)"), so a cold start's log
  shows whether many small files or large native ones cost the time (since
  1.7.6). pandas is not a dependency: scikit-learn imports it
  whenever it is installed, about 290 modules more on every start. A pick before the warm-up ends first waits for the
  background imports (`_warmup.wait_for_library`, called by the launcher's
  loaders in `__main__`): two threads importing the same packages at once can
  deadlock Python's import locks (seen on Python 3.13.18 and 3.14). For the
  same reason, code outside `enginir.io` imports its names through the
  package (`from ..io import is_band_numbers`), never a submodule first. `run()` waits for running jobs before the
  interpreter exits, so a launcher closed during the warm-up exits cleanly.
- The recent-files list is drawn from `recent.json` alone (path and kind);
  a job (`_recent.check`) tells which files exist, grays out the missing
  ones and stores the kind of entries written before 1.7.1. The **Open
  Recent** menu does the same.
- Opening a project looks up its data files in one job
  (`look_up_data_files`); until it answers, the data-file selector says
  "(checking…)", `refresh_checks` asks `Project.checks(files=False)` and the
  last shown file waits. `ProjectState.data_files_checked` then updates them.
  `Project.find_data_file` keeps each answer for the session.
- The Model step's Fit settings form and the whole Predict page are built
  when first needed (`HSIViewer._ensure_fit_settings`, the
  `_prediction_view` property; D8): showing the step, its menu, a fix that
  leads there. `ModelingView` itself is built with the window, because it
  holds the current target that Explore and the ROI table use. The built
  `PredictionView` takes its placeholder's tab. A page built later gets the
  user's defaults (`_apply_fit_defaults`, `_apply_predict_defaults`), and
  the plots of a late content page get the plot-help setting. Menu items
  that press a button of an unbuilt page take a function that returns the
  button (`_menu_button_action`). An empty project's window builds in
  0.30 s instead of 0.40 s (Linux, warm).
- The Log tab sets its fixed-width font when it is first selected
  (`LogPanel.use_font`, from the dock's `visibilityChanged`), not when the
  window is built and not on show: Qt shows the hidden tabs of a dock area
  too, off-screen. On Windows the first font family besides the UI font
  loads Qt's whole font database (0.94 s in a user's log).
- The log states the time since the operating system started the process
  (`_startup_clock`: `GetProcessTimes` on Windows, `/proc` on Linux, `ps`
  elsewhere) when the launcher runs, when the welcome window is shown, when
  the warm-up ends and when the first main window is shown (`Startup
  timing` lines at INFO).
- The Windows installer compiles the bytecode at install
  (`--compile-bytecode`); the `windows-install` CI job checks it.

### Window size on Wayland

- `HSIViewer._release_minimum_size()` sets the main window layout to
  `SetNoConstraint`: Qt would otherwise make the sum of the docks' minimum
  widths the window's minimum, and a compositor that configures a smaller
  maximized size (WSLg) ends the connection when the buffer is larger. The
  Settings dock content sits in a scroll area for the same reason.
  `tests/test_project_rois.py` checks that no workspace sets a minimum size.

### Window lifetime

A window that closes is deleted (viewer-workspace-ui contract, Window
lifetime):

- `HSIViewer` and `WelcomeWindow` set `WA_DeleteOnClose`: Qt deletes a closed
  window at a safe point of the event loop, never in the middle of a paint.
- `_windows.keep_open` keeps every top-level window's Python object alive
  from its creation until Qt deletes it. Nothing else holds a window: there is
  no "parent" window and no reference in `__main__`. A window that only
  Python's cyclic collector could free would be freed at a random moment,
  possibly while Qt paints another window (the crashes this replaced).
- `HSIViewer.closeEvent` first asks to stop a running fit or prediction
  (`_stop_running_jobs`: `ModelingView` and `PredictionView` report it with
  `running_job()` and stop it with `cancel_running_job()`, the fit through
  `fit_model(cancel=)` between its steps and between its folds
  (`modeling._cancel`: the folds run in cloned estimators, so the fit makes
  its `cancel` visible to its thread with `cancellable` and each fold calls
  `stop_if_cancelled`), a prediction after its chunk and between the ROIs of
  its map job); No ignores the close event. Opening or creating another project
  asks the same (`EDAView.before_project_change`, set by the window to
  `_stop_running_jobs("open another project", "Open Project")`). It then takes the window out of the project refresh
  (`ProjectState.close`: it leaves `_OPEN_STATES` and stops its refresh
  timer) and removes the log sink. The cube, the references and the caches
  are released when Qt has deleted the window (`ViewerState.release_data`,
  the `on_deleted` callback of `keep_open`), not in `closeEvent`: a refresh
  that is already queued may still draw before the deletion.
- Nothing calls a deleted window: background jobs deliver through a relay
  that is a child of the window (Qt disconnects it); PyQt drops a
  `QTimer.singleShot` call whose bound method belongs to a deleted object;
  a deferred call that holds another widget checks `sip.isdeleted` first
  (`_app.release_popup_surface`). Do not connect a lambda that holds a window
  to a signal of a longer-lived object.
- A job's result is taken only by the `Project` object it was started in
  (`ModelingView._job_result_is_stale`, `PredictionView._result_of_another_project`
  compare `ProjectState.project` by identity): New Project at the same path
  is another project.
- `tests/test_window_lifetime.py` checks deletion, the released cube, no
  refresh after closing, the welcome window, and a job that ends after its
  window closed; the `conftest` fixture that destroys a test's windows is a
  safety net for widgets a test never shows or closes.

### Process exit

- `_jobs.wait_for_running_jobs(stall=60)` (`atexit`, and after `app.exec()`)
  waits for every running job as long as one of them ends every `stall`
  seconds, all together (a job ending meanwhile restarts the clock); a job
  that hangs is given up and logged. `_write_queue.wait_for_all_queued_writes`
  does the same for queued edits, counting a backup's copied blocks
  (`note_progress`) as progress.
- At interpreter exit PyQt deletes the remaining top-level Qt objects while walking sip's wrapper table. Python code that runs during those deletions can reallocate the table and crash the process (a sip bug, unfixed in PyQt6-sip 13.13). `_app._remove_dialog_centering` therefore removes the application-wide event filter (dialog centering and the WSLg combo-popup release) in an `atexit` hook that runs before PyQt's cleanup. Do not add another Python event filter on the `QApplication` without removing it the same way; `tests/test_viewer_app.py` checks that a closed project viewer exits cleanly.

---

## Plot panels

Workspace plots follow the Plot panel policy of
`contracts/viewer-workspace-ui-contract_v3.md`. The Model diagnostics are the
first workspace built this way:

- a `PlotSpec` per plot has `render(fig, payload, colors)` and
  `table(payload) -> PlotTable`
- a `PlotPanel` shows one spec under a header (title, maximize, PNG/SVG/CSV
  export)
- a `PlotGrid` lays out the panels on pages (`PlotPage`/`PlotSlot`)

Plots that update their artists in place (the Explore panels in
`_panels.py` and the pyqtgraph `FalseColorCanvas`) are not specs. They
implement `PlotSource` (`plot_table()`, `print_figure()`) and are shown in a
`PlotFrame`:

- The Sensor Frame panel (`_ImagePanel`) and the Spatial Profile
  draw with pyqtgraph and build their print figure by redrawing the shown
  view with matplotlib. The Sensor Frame and the Spatial Profile follow the
  canvas's rows (`link_rows(canvas.view_box)`: a pyqtgraph Y link), so the
  three plots of the Dataset page's top row (`_rows_splitter`) line up.
- The other `_panels.py` panels build their print figure with `print_copy` (a pickled copy of
  the screen figure, recoloured).
- The canvas redraws its current view with matplotlib.
- `PredictionMapWidget` is a source too. Its header controls (layer, output,
  pan, zoom, reset) are added to its frame. The layers are `MAP_LAYERS`
  (Prediction, DModXPS, T²PS, Prediction interval); a diagnostics layer marks the pixels
  above its 0.95 limit and is disabled for a model without projection data.
  Prediction interval is `PredictionResult.half_width(INTERVAL_LEVEL)` (computed in
  `_map_previews`, with `interval_summary` for the median and the pixels
  without an interval), on its own scale, with the pixels outside the model
  in the marking color; it is disabled for a model without interval inputs.
  It emits `displayed_map_changed` (values, quantity, limit) and
  `hovered(text)` (`describe_pixel`: true frame and row, prediction with its
  ± half-width, DModX against DCrit and the removal limit, T², ROI), which the window shows in its status line;
  `PlotPanel.roi_hovered` does the same for the per-ROI plot
  (`PredictionView.roi_hover_text`). On Predict the idle status line is
  `PredictionView.status_text()`. The `predict.histogram`
  spec draws `PredictionView.histogram_payload(shown)`: the kept pixels of
  the prediction ROIs per model when there are ROI results (following the
  exclusion), else the shown map, with its limit.
- `PlotPageWidget` lays out frames that are not specs in slots, with the same
  maximize as `PlotGrid`. The Predict page uses it for the map and the
  histogram.
- The dock frames give their header to the dock as its title bar.
  `HSIViewer` handles maximize for the Explore page and for the docks.
- The Sensor Frame and Spatial Profile are frames of the Dataset page
  (`_sensor_frame`, `_spatial_frame`), shown or hidden with the View menu
  switches in `_page_plot_actions` and maximized within the page like the
  image and the spectrum (`_apply_explore_page_layout`). The data-file docks
  (the Histogram) are shown only on Explore's Dataset tab. `_sync_data_file_docks()` runs on
  every workspace and Explore tab change; the user's choice per dock lives in
  `_explore_plot_visibility` and is recorded from `isHidden()` (a dock behind
  another dock's tab is not visible but still shown). The ROI table follows
  the Explore tab the same way (`_sync_roi_table()`, choice per tab in
  `_roi_table_visibility`: shown on Project ROIs, hidden on Dataset);
  Model and Predict leave it as it is. The table is a tab of
  the bottom panel. The table's dataset
  filter follows the page (`_roi_table_data_file()`).

`ModelDiagnosticsWidget` wraps the grid of the `"Model"` workspace, with the
`Fit` and `Spectral` pages. It hands the same diagnostics payload to every
plot, and `ModelingView.workspace_diagnostics_provenance()` supplies the CSV
provenance lines.

Drawing rules:

- `render` draws with the `colors` it is given: the screen theme on screen,
  `print_colors()` for exports. It never sets an axes title, because the
  header shows the title.
- When the payload has no data for its plot, `render` draws an empty-state
  message with `draw_placeholder`, and `table` returns an empty `PlotTable`.
  That disables export.
- `render` returns `RoiPoints` for clickable ROI points. The panel turns a
  click into `roi_selected`.
- A panel draws only while visible, and only for a new payload object. A
  page is built the first time it is shown.

Workspace export and layout state:

- `HSIViewer.workspace_plot_frames()` lists the plots of the current
  workspace. For Model it calls `PlotGrid.all_panels()`, which builds unopened
  pages without switching to them.
- `export_workspace_plots(folder)` writes `<plot_id>.png`/`.csv` for each
  plot that shows data.
- `_layout_settings.py` keeps the maximized plot of each workspace in
  `plot_layout.json` in the config directory (Explore page, Model grid,
  Predict page; not floating docks). `reset_layout()` clears it.

## Adding a new plot

1. Write `render` and `table` for the payload the workspace already builds,
   and wrap them in a `PlotSpec` with a unique `plot_id` (`"<workspace>.<name>"`).
2. Register it with `register_plot(...)` and add a `PlotSlot` to the
   workspace's pages in the module that owns the workspace (for example
   `_model_diagnostics.py`).
3. Add a payload with data for the workspace to `_PAYLOADS` in
   `tests/test_plot_panels.py`, if the workspace is new. That test then
   checks the new plot:
   - the empty state
   - PNG, SVG and CSV export
   - no title inside the plot
   - every CSV value is drawn
4. Use `style_axes(ax, colors)` and `draw_placeholder(ax, message, colors)`,
   not local theme constants.
