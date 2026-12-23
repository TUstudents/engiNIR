"""Calibration sets and models from project ROIs (headless, Qt-free).

:func:`build_calibration_set` collects labelled ROI pixels; :func:`fit_model`
cross-validates (ROI-grouped) and fits a PLS or PCR model on them and
describes the result as a :class:`~enginir.project.ModelRecord`.
:func:`propose_bands` proposes band ranges by forward interval PLS with
nested validation.
"""

from ._classes import ClassReport, class_report
from ._evidence import CvAnova, JackKnife, PermutationTest
from ._bands import BandProposal, BandProposalCancelledError, BandStep, propose_bands
from ._service import (
    FitCancelledError,
    ModelResult,
    RoiSpectrumSummary,
    CalibrationSetData,
    aggregate_calibration_set_predictions,
    build_calibration_set,
    fit_model,
    fold_warning_text,
    fold_warnings,
    plan_calibration_set,
    predicted_fold_warnings,
    roi_spectrum_summaries,
    roi_to_input_contract,
    stored_hyperparameters,
)

__all__ = [
    "ClassReport",
    "CvAnova",
    "JackKnife",
    "PermutationTest",
    "class_report",
    "BandProposal",
    "BandProposalCancelledError",
    "BandStep",
    "FitCancelledError",
    "ModelResult",
    "RoiSpectrumSummary",
    "CalibrationSetData",
    "aggregate_calibration_set_predictions",
    "build_calibration_set",
    "fit_model",
    "fold_warning_text",
    "fold_warnings",
    "plan_calibration_set",
    "predicted_fold_warnings",
    "propose_bands",
    "roi_spectrum_summaries",
    "roi_to_input_contract",
    "stored_hyperparameters",
]
