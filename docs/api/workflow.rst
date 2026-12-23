enginir.Project
===============

:class:`Project` runs the project workflow in one call per step: register
datasets, define targets, store ROIs with target values, fit models and
predict. It creates reference corrections, calibration sets, input contracts, stored recipes
and provenance itself; see :doc:`/user_guide/workflows` for a complete
example.

.. automodule:: enginir._workflow
   :no-members:

Project
-------

.. autoclass:: enginir.Project
   :members:

Dataset
-------

.. autoclass:: enginir._workflow.Dataset
   :members:

Model
-----

.. autoclass:: enginir._workflow.Model
   :members:

Prediction
----------

.. autoclass:: enginir._workflow.Prediction
   :members:

StoredPrediction
----------------

.. autoclass:: enginir._workflow.StoredPrediction
   :members:

Tables and values from files
----------------------------

:meth:`enginir._workflow.Dataset.add_rois_from_rows` makes the rows of a table ROIs;
:meth:`enginir.Project.import_values` matches a table of target values with the ROIs and
returns:

.. autoclass:: enginir._tables.ValueImport
   :members:

.. autoclass:: enginir._tables.ValueChange
   :members:

Contributions and comparison
----------------------------

What :meth:`enginir._workflow.Model.contributions` and
:meth:`enginir.Project.compare_models` return:

.. autoclass:: enginir._contributions.Contribution
   :members:

.. autoclass:: enginir._contributions.Explanation
   :members:

.. autoclass:: enginir._comparison.ModelComparison
   :members:

.. autoclass:: enginir._comparison.ComparedModel
   :members:

Audit trail
-----------

:meth:`enginir.Project.audit_trail` returns:

.. autoclass:: enginir.io._audit.AuditEntry
   :no-members:

.. autoexception:: enginir.ReasonRequiredError

Fits that are not stored yet
----------------------------

.. autoclass:: enginir._workflow.ComputedFit
   :no-members:

Checks and verdicts
-------------------

:meth:`enginir.Project.checks`, :meth:`enginir._workflow.Model.checks` and
:meth:`enginir._workflow.Model.verdict` say what a project needs next: which
steps are done, what needs attention and how a model stands. They read the
project and change nothing.

.. code-block:: python

   for check in project.checks():
       print(check.step, check.severity, check.message)

   verdict = project.model("PLS 6 LV, SNV").verdict()
   print(verdict.level, verdict.summary)

.. autoclass:: enginir._guidance.Check
   :members:

.. autoclass:: enginir._guidance.Fix
   :members:

.. autoclass:: enginir._guidance.Verdict
   :members:

.. autofunction:: enginir._guidance.project_checks
.. autofunction:: enginir._guidance.model_checks

.. autofunction:: enginir._guidance.figure_text
.. autofunction:: enginir._guidance.model_verdict
.. autofunction:: enginir._guidance.e1655_minimum

Shared rules
------------

The viewer and :class:`Project` resolve datasets and reference corrections, build
ROIs, and find the calibration set and input contract of a fit with these functions, so a project written from a script and one written
in the viewer follow the same rules.

.. autofunction:: enginir._workflow.resolve_dataset

.. autofunction:: enginir._workflow.make_reference_correction

.. autofunction:: enginir._workflow.resolve_reference_correction

.. autofunction:: enginir._workflow.resolve_prediction_reference_correction

.. autofunction:: enginir._workflow.reference_levels_warning

.. autofunction:: enginir._workflow.make_roi

.. autofunction:: enginir._workflow.resolve_sample_set

.. autofunction:: enginir._workflow.preview_sample_set

.. autofunction:: enginir._workflow.resolve_signal_domain

.. autofunction:: enginir._workflow.training_signal_domain

.. autofunction:: enginir._workflow.training_signal_domain_problem

.. autofunction:: enginir._workflow.signal_unit_problem

.. autofunction:: enginir._workflow.calibration_file_unit

.. autofunction:: enginir._workflow.calibration_orientation

.. autofunction:: enginir._workflow.recipe_id_for

.. autofunction:: enginir._workflow.check_data_file_location

.. autofunction:: enginir._workflow.is_data_file_of

.. autofunction:: enginir._workflow.data_file_labels

.. autofunction:: enginir.read_header

.. autofunction:: enginir.read_frames

.. autofunction:: enginir.false_color_image

.. autofunction:: enginir.roi_grid

.. autoclass:: enginir.GridCell
   :no-members:

Data files across platforms
---------------------------

.. automodule:: enginir.project._data_paths
   :no-members:

.. autoclass:: enginir.project._data_paths.DataFileCandidate
   :no-members:

.. autofunction:: enginir.project._data_paths.data_file_candidates

.. autofunction:: enginir.project._data_paths.stored_path

.. autofunction:: enginir.project._data_paths.drive_mapped

.. autofunction:: enginir.project._data_paths.wsl_mount_root

.. autofunction:: enginir.project._data_paths.relative_data_path

.. autofunction:: enginir.project._data_paths.moved_path

Reference correction defaults
-----------------------------

.. autodata:: enginir._workflow.DEFAULT_BLACK_LEVEL

.. autodata:: enginir._workflow.DEFAULT_WHITE_LEVEL
