enginir.project
===============

The typed objects of a project and their validators: datasets, their
reference corrections, ROIs, targets and values, input contracts, calibration sets, models and prediction runs. :class:`enginir.Project` creates and stores them;
use this package directly for advanced work on project files.

.. automodule:: enginir.project
   :no-members:

.. automodule:: enginir.project._models
   :no-members:

.. automodule:: enginir.project._validation
   :no-members:

.. automodule:: enginir.project._hydration
   :no-members:

ProjectWorkspace
----------------

.. autoclass:: enginir.project.ProjectWorkspace
   :members:

hydrate_project_store
---------------------

.. autofunction:: enginir.project.hydrate_project_store

``hydrate_project_store()`` converts the metadata-first dictionary returned by
``load_project_store()`` into current typed objects and validates all id-based
relationships without importing Qt.

DatasetRecord
-------------

.. autoclass:: enginir.project.DatasetRecord
   :members:

``DatasetRecord`` validates that the cube band dimension, ``n_bands``, and
``wavelengths`` length agree.

ReferenceCorrection
-------------------

.. autoclass:: enginir.project.ReferenceCorrection
   :members:

``ReferenceCorrection`` checks on construction that it describes one executable
reference correction. For ``dark_white_reference`` this means exactly one of:
embedded dark/white arrays or scalar black/white levels.

FileLink
--------

.. autoclass:: enginir.project.FileLink
   :members: frames

TrainingROI
-----------

.. autoclass:: enginir.project.TrainingROI
   :members:

``TrainingROI`` stores metadata and derives its canonical HDF5 spectra path
from ``roi_id``. The raw ROI spectra remain the scientific truth and are loaded
on demand from the project file.

TargetDefinition
----------------

.. autoclass:: enginir.project.TargetDefinition
   :members:

TargetAssignment
----------------

.. autoclass:: enginir.project.TargetAssignment
   :members:

InputContract
-------------

.. autoclass:: enginir.project.InputContract
   :members:

CalibrationSet
--------------

.. autoclass:: enginir.project.CalibrationSet
   :members:

``CalibrationSet`` fixes the modeling semantics:
``observation_unit=pixel``, ``target_level=roi``, ``grouping_unit=roi``,
``validation_unit=roi``, ``weighting_policy=per_pixel_unweighted``,
``reporting_level=roi``, and ``roi_aggregation=mean``.

ModelRecord
-----------

.. autoclass:: enginir.project.ModelRecord
   :members:

FitSpec
-------

.. autoclass:: enginir.project.FitSpec
   :members:

The stored form and its rules are in ``calibration-set-model-contract_v3.md``
§7 and :doc:`/hdf5_format` (``fit_spec/``).

PredictionRun
-------------

.. autoclass:: enginir.project.PredictionRun
   :members:

ProjectRelationshipError
------------------------

.. autoexception:: enginir.project.ProjectRelationshipError

validate_project_relationships
------------------------------

.. autofunction:: enginir.project.validate_project_relationships

The validator checks id-based references between first-class project objects
and logs failures before raising ``ProjectRelationshipError``.

Input contract
--------------

.. automodule:: enginir.project._input_contract
   :no-members:

.. autofunction:: enginir.project.transform_spectra_to_input_contract

.. autofunction:: enginir.project.check_input_contract_compatibility

.. autofunction:: enginir.project.check_reference_correction_compatibility

.. autofunction:: enginir.project.viewable_signal_units

.. autoclass:: enginir.project.ReferenceCorrectionStats
   :members:

.. autoexception:: enginir.project.InputContractCompatibilityError
