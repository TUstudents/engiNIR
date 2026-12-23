enginir.viewer
==============

.. autofunction:: enginir.viewer.ensure_app
.. autofunction:: enginir.viewer.run
.. autofunction:: enginir.viewer.open_viewer
.. autofunction:: enginir.viewer.open_project

Start the viewer with :func:`open_viewer` (a scan, optionally with dark and
white references and a project) or :func:`open_project` (a project on its
own; :func:`open_viewer` also detects a project file). :func:`ensure_app`
and :func:`run` start Qt from a script. The user guide (:doc:`/user_guide/viewer`)
describes the workspaces.

Widgets for other applications
------------------------------

These names let another Qt application (e.g. a status window on a
production line) show scans, layouts and predictions with the viewer's
widgets and look. They follow semantic versioning: they change only in a
major release. Every other class on this page is internal and may change in
any release. Apply the theme before creating the widgets.

.. autofunction:: enginir.viewer.apply_theme
.. autofunction:: enginir.viewer.theme_tokens
.. autofunction:: enginir.viewer.value_colormap
.. autofunction:: enginir.viewer.heat_colormap

.. autoclass:: enginir.viewer.PredictionMapWidget
   :no-members:

.. automethod:: enginir.viewer.PredictionMapWidget.show_maps
.. automethod:: enginir.viewer.PredictionMapWidget.clear
.. autoattribute:: enginir.viewer.PredictionMapWidget.hovered
.. autoproperty:: enginir.viewer.PredictionMapWidget.layer
.. automethod:: enginir.viewer.PredictionMapWidget.set_layer
.. automethod:: enginir.viewer.PredictionMapWidget.header_widgets
.. automethod:: enginir.viewer.PredictionMapWidget.reset_view

.. autodata:: enginir.viewer._prediction.MAP_LAYERS

.. autoclass:: enginir.viewer.FalseColorCanvas
   :no-members:

.. automethod:: enginir.viewer.FalseColorCanvas.set_image
.. automethod:: enginir.viewer.FalseColorCanvas.set_orientation
.. autoproperty:: enginir.viewer.FalseColorCanvas.orientation
.. automethod:: enginir.viewer.FalseColorCanvas.clear_image
.. automethod:: enginir.viewer.FalseColorCanvas.reset_view
.. autoproperty:: enginir.viewer.FalseColorCanvas.view_box
.. automethod:: enginir.viewer.FalseColorCanvas.show_cells
.. automethod:: enginir.viewer.FalseColorCanvas.clear_cells
.. automethod:: enginir.viewer.FalseColorCanvas.cell_at
.. autoattribute:: enginir.viewer.FalseColorCanvas.cell_hovered

The images of :class:`FalseColorCanvas` come from
:func:`enginir.false_color_image`, or any ``(rows, frames, 3)`` float array
in [0, 1].

The viewer's building blocks
----------------------------

The classes below are the viewer's building blocks, documented for
developers. ``HSIViewer`` is the main window; the Explore, Model and Predict
workspaces are ``EDAView``, ``ModelingView`` and ``PredictionView``. All of
them read from ``ViewerState`` (the open scan, cursor and processing) and
``ProjectState`` (the project). To script the workflow, use
:class:`enginir.Project` instead (:doc:`/api/workflow`).

Launcher and Windows shortcuts
------------------------------

``enginir-viewer`` (a GUI script: no console window on Windows) and
``enginir-viewer-console`` run ``enginir.viewer.__main__.main``. Without a
console, ``--help``, ``--version``, usage errors and a failed start are
shown in a message box. ``--install-shortcut`` (``--desktop``) and
``--remove-shortcut`` call the functions below.

.. autofunction:: enginir.viewer._windows_shell.install_shortcuts
.. autofunction:: enginir.viewer._windows_shell.remove_shortcuts
.. autofunction:: enginir.viewer._windows_shell.write_shortcut
.. autofunction:: enginir.viewer._windows_shell.read_shortcut
.. autofunction:: enginir.viewer._windows_shell.launcher_path

Window shell and guidance
-------------------------

The workflow strip, the bottom panels and the verdict line of the fit summary show what
:meth:`enginir.Project.checks` and :meth:`enginir._workflow.Model.verdict`
return. ``HSIViewer.run_fix`` runs the fix a check offers;
``HSIViewer.refresh_checks`` recomputes them (after every project change,
debounced).

.. autoclass:: enginir.viewer._workflow_strip.WorkflowStrip
   :members: step_clicked, set_current, set_states, state, set_context

.. autoclass:: enginir.viewer._bottom_panels.ChecksPanel
   :members: fix_requested, check_activated, set_checks, checks, row_checks, open_count,
      passed_folded, set_passed_shown

.. autoclass:: enginir.viewer._bottom_panels.ModelsPanel
   :members: model_selected, set_models

.. autofunction:: enginir.viewer._bottom_panels.verdict_mark

Preferences
-----------

.. autoclass:: enginir.viewer._preferences.Preferences
   :no-index:

.. autoclass:: enginir.viewer._preferences.PreferencesDialog
   :members: values, set_values

.. autofunction:: enginir.viewer._preferences.load
.. autofunction:: enginir.viewer._preferences.save

The example project
-------------------

.. autofunction:: enginir._example.create_example_project

WelcomeWindow
-------------

.. autoclass:: enginir.viewer._welcome.WelcomeWindow
   :members: file_selected, project_selected, project_created, example_requested

Loading helpers
---------------

.. automodule:: enginir.viewer._loading
   :no-members:

.. autoclass:: enginir.viewer._jobs.BusyStatusWidget
   :members: set_idle, set_busy, set_progress, snapshot

.. autoclass:: enginir.viewer._loading.ViewerBusyContext
   :members: begin, end

Recent files
------------

.. autofunction:: enginir.viewer._recent.config_dir
.. autofunction:: enginir.viewer._recent.load
.. autofunction:: enginir.viewer._recent.add
.. autofunction:: enginir.viewer._recent.remove

ViewerState
-----------

.. autoclass:: enginir.viewer.ViewerState
   :members:
   :undoc-members:
   :exclude-members: staticMetaObject, frame_changed, row_changed, band_changed, units_changed

ProjectState
------------

``ProjectState`` is the viewer's Qt adapter over :class:`enginir.Project`.
It mirrors the project's collections, keyed by stable id (``datasets``,
``active_reference_correction_ids``, ``reference_corrections``, ``rois``, ``targets``,
``target_assignments``, ``recipes``, ``input_contracts``, ``calibration_sets``,
``models``), stores every change through the project and emits a signal
for it. ``predictions`` holds the predictions of the session in memory (the
last three; they are never written to the project). It holds no workflow rule of its own. When one
window writes, every other window of the process on the same project takes
the written objects from memory (no file read) and refreshes on the next
event-loop pass. Small edits (target values, sample labels, ROI roles, dataset
and model names) are shown at once and written behind, in order, by the
project's write queue (``wait_for_writes``, ``pending_writes``); a failed one
emits ``write_failed`` after the project was read again. Large writes (storing
ROIs, saving a fitted model, compacting) run in a background job behind a
progress window (``write_in_background``); while ``writing`` is set the window
reads nothing from the project and takes no input (other windows do), and
``write_finished`` is emitted when it ends. A window that another window wrote
to meanwhile reads the project again before it hands its objects on.

.. autoclass:: enginir.viewer.ProjectState
   :members: new_project, open_project, reload, write_in_background, wait_for_writes, pending_writes, locate_data_file, set_dataset_wavelengths, replace_reference_correction, register_dataset, set_active_reference_correction, define_target, assign_target_to_roi, add_roi, register_recipe, register_input_contract, create_calibration_set, register_model, add_prediction, remove_roi
   :exclude-members: staticMetaObject, project_loaded, datasets_changed, reference_corrections_changed, rois_changed, targets_changed, target_assignments_changed, recipes_changed, input_contracts_changed, calibration_sets_changed, models_changed, predictions_changed, model_fitted, active_model_changed, prediction_completed, write_finished, write_failed

EDA view
--------

.. automodule:: enginir.viewer._eda
   :no-members:

.. autoclass:: enginir.viewer._eda.EDAView
   :no-members:

Modeling view
-------------

.. automodule:: enginir.viewer._modeling
   :no-members:

.. autoclass:: enginir.viewer._modeling.ModelingView
   :no-members:

.. autoclass:: enginir.viewer._modeling.NewROIDialog
   :members: roi_name, target_value

.. autoclass:: enginir.viewer._modeling.TargetSelectionDialog
   :members: target_name, target_unit, selected_target_id

.. autoclass:: enginir.viewer._modeling.NewTargetDialog
   :members: target_name, target_unit, repeats_name, validation_error

.. autoclass:: enginir.viewer._modeling.FitModelDialog
   :members: target_id, recipe, set_recipe, model_type, n_components, signal_unit, cv,
      group_by, hyperparameters, fit_spec, apply_model, embed, section

.. autoclass:: enginir.viewer._ui_helpers.CollapsibleSection
   :members: toggled, set_expanded, set_summary

Band ranges
-----------

.. automodule:: enginir.viewer._band_ranges
   :no-members:

.. autoclass:: enginir.viewer._band_ranges.BandSource
   :no-members:

.. autoclass:: enginir.viewer._band_ranges.BandRangeDialog
   :members: add_region, clear_regions, ranges

.. autoclass:: enginir.viewer._band_ranges.ProposeBandsDialog
   :no-members:

Inspector
---------

.. autofunction:: enginir.viewer._inspector.fit_summary

Prediction view
---------------

.. automodule:: enginir.viewer._prediction
   :no-members:

.. autoclass:: enginir.viewer._prediction.PredictionView
   :no-members:

.. autofunction:: enginir.viewer._prediction.describe_reference_correction

.. automodule:: enginir.viewer._predict_dialogs
   :no-members:

.. autoclass:: enginir.viewer._predict_dialogs.PredictRoisDialog
   :members: model_ids, dataset_id

.. autoclass:: enginir.viewer._predict_dialogs.PredictMapDialog
   :members: model_id, dataset_id

.. autoclass:: enginir.viewer._predict_dialogs.ModelChoice
   :no-members:


Panels
------

.. autoclass:: enginir.viewer._panels.HistogramPanel
   :no-members:

.. autoclass:: enginir.viewer._panels.SensorPanel
   :no-members:

.. autoclass:: enginir.viewer._panels.SpatialProfilePanel
   :no-members:

.. autoclass:: enginir.viewer._panels.SpectrumPanel
   :no-members:

Workspace surfaces
------------------

.. automodule:: enginir.viewer._model_diagnostics
   :no-members:

.. autoclass:: enginir.viewer._model_diagnostics.ModelDiagnosticsWidget
   :no-members:

.. autofunction:: enginir.viewer._model_diagnostics.roi_t2_ellipse

``PredictionMapWidget`` (above) draws the Predict workspace's map; the
workspace passes it a payload (``update_data``).

.. autodata:: enginir.viewer._prediction.INTERVAL_LEVEL

Plot panels
-----------

.. automodule:: enginir.viewer._plot_panel
   :no-members:

.. autoclass:: enginir.viewer._plot_panel.PlotSpec
   :no-members:

.. autoclass:: enginir.viewer._plot_panel.PlotTable
   :no-members:

.. autoclass:: enginir.viewer._plot_panel.PlotFrame
   :no-members:

.. autoclass:: enginir.viewer._plot_panel.PlotPanel
   :no-members:

.. autofunction:: enginir.viewer._plot_panel.print_copy

.. automodule:: enginir.viewer._plot_grid
   :no-members:

.. autoclass:: enginir.viewer._plot_grid.PlotGrid
   :no-members:

.. autoclass:: enginir.viewer._plot_grid.PlotPageWidget
   :no-members:

.. automodule:: enginir.viewer._plot_registry
   :no-members:

HSIViewer
---------

.. autoclass:: enginir.viewer._viewer.HSIViewer
   :members: show, export_csv, export_workspace_plots, workspace_plot_frames, reset_layout,
             add_data_file, show_data_file, wait_for_data_file, apply_shown_reference_correction,
             locate_data_file, set_wavelengths, use_registered_axis, change_reference_correction, show_roi_table, open_roi

Datasets
--------

.. automodule:: enginir.viewer._data_files
   :no-members:

.. autoclass:: enginir.viewer._data_files.AddDataFileDialog
   :no-members:

.. autoclass:: enginir.viewer._data_files.DataFileRequest
   :members: add_dataset_kwargs

Project ROIs
------------

.. automodule:: enginir.viewer._project_rois
   :no-members:

.. autoclass:: enginir.viewer._project_rois.ProjectRoisView
   :no-members:

.. autoclass:: enginir.viewer._project_rois.RoiMosaic
   :no-members:

.. autofunction:: enginir.viewer._project_rois.mosaic_layout

.. autoclass:: enginir.viewer._project_rois.MosaicLayout
   :no-members:

.. autofunction:: enginir.viewer._project_rois.grid_cells

ROI table
---------

.. automodule:: enginir.viewer._roi_table
   :no-members:

.. autoclass:: enginir.viewer._roi_table.RoiTableWidget
   :members: show_data_file, focus_target, select_roi, paste_clipboard

.. autofunction:: enginir.viewer._roi_table.parse_value

ROI grid
--------

.. automodule:: enginir.viewer._roi_grid
   :no-members:

.. autoclass:: enginir.viewer._roi_grid.RoiGridDialog
   :members: set_values, set_grid, toggle_cell, redraw_preview, make_defaults

.. autoclass:: enginir.viewer._roi_grid.GridDefaultsDialog
   :no-members:

.. autoclass:: enginir.viewer._grid_settings.GridDefaults
   :no-members:

.. autofunction:: enginir.viewer._grid_settings.load_grid_defaults

.. autofunction:: enginir.viewer._grid_settings.save_grid_defaults

Project browser and inspector
-----------------------------

.. automodule:: enginir.viewer._browser
   :no-members:

.. autoclass:: enginir.viewer._browser.ProjectBrowser
   :no-members:

.. automodule:: enginir.viewer._inspector
   :no-members:

.. autoclass:: enginir.viewer._inspector.ProjectInspector
   :no-members:
