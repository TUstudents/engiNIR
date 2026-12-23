"""Typed objects of the engiNIR project workspace (headless, Qt-free).

A project records datasets with their reference corrections, ROIs with their reference
target values, preprocessing recipes, calibration sets, fitted models and
prediction runs. :mod:`enginir.io.project_store` reads and writes them as
plain dicts; this package turns those dicts into validated objects
(:func:`hydrate_project_store`) and checks the references between them
(:func:`validate_project_relationships`). :func:`transform_spectra_to_input_contract`
converts raw spectra into the input contract of a model, identically for
calibration and prediction. The normative specification is in
``contracts/*_v3.md`` and ``docs/workspace_domain_model.md``.
"""

from ._fit_spec import FitSpec
from ._models import (
    ReferenceCorrection,
    DatasetRecord,
    FileLink,
    ModelRecord,
    PredictionRun,
    CalibrationSet,
    InputContract,
    TargetAssignment,
    TargetDefinition,
    TrainingROI,
)
from ._input_contract import (
    ReferenceCorrectionStats,
    InputContractCompatibilityError,
    check_reference_correction_compatibility,
    check_input_contract_compatibility,
    transform_spectra_to_input_contract,
    viewable_signal_units,
)
from ._validation import ProjectRelationshipError, validate_project_relationships
from ._hydration import ProjectWorkspace, hydrate_project_store

__all__ = [
    "FileLink",
    "ReferenceCorrection",
    "FitSpec",
    "ReferenceCorrectionStats",
    "DatasetRecord",
    "ModelRecord",
    "PredictionRun",
    "ProjectRelationshipError",
    "ProjectWorkspace",
    "CalibrationSet",
    "InputContractCompatibilityError",
    "InputContract",
    "TargetAssignment",
    "TargetDefinition",
    "TrainingROI",
    "check_reference_correction_compatibility",
    "check_input_contract_compatibility",
    "hydrate_project_store",
    "transform_spectra_to_input_contract",
    "validate_project_relationships",
    "viewable_signal_units",
]
