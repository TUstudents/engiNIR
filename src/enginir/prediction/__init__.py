"""Applying saved models to new datasets (headless, Qt-free).

:func:`predict_with_model` predicts a whole dataset chunk by chunk and can
stream the predictions into the project file; :func:`preflight_prediction`
performs its checks without predicting. The input contract checks and
conversion it relies on live in :mod:`enginir.project`.
"""

from ._rois import (
    RoiPixels,
    RoiPrediction,
    RoiPredictionSummary,
    RoiStatistics,
    predict_rois,
)
from ._limits import ModelLimits
from ._uncertainty import IntervalInputs, RoiScoreStatistics, mean_half_width, pixel_half_width
from ._service import (
    DEFAULT_CHUNK_SIZE, PredictionCancelCallback, PredictionPreflight, PredictionProgressCallback,
    PredictionProgressEvent, PredictionResult, make_dataset_record, predict_with_model,
    preflight_prediction,
)

__all__ = [
    "IntervalInputs",
    "ModelLimits",
    "RoiScoreStatistics",
    "mean_half_width",
    "pixel_half_width",
    "RoiPixels",
    "RoiPrediction",
    "RoiPredictionSummary",
    "RoiStatistics",
    "predict_rois",
    "DEFAULT_CHUNK_SIZE",
    "PredictionCancelCallback",
    "PredictionPreflight",
    "PredictionProgressCallback",
    "PredictionProgressEvent",
    "PredictionResult",
    "make_dataset_record",
    "predict_with_model",
    "preflight_prediction",
]
