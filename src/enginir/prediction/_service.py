"""Applying a saved model run to a dataset.

:func:`predict_with_model_run` checks that the dataset and its reference correction can
produce the spectra the model was trained on, then streams the dataset in
chunks of frames. Every chunk is converted to the model's signal domain
(:func:`enginir.project.transform_spectra_to_signal_domain`), preprocessed with
the model's recipe and predicted. Predictions are returned as arrays and/or
written chunk by chunk into the project file, so whole cubes never need to fit
in memory. Results equal one-shot prediction up to float32 rounding (blocked
matrix products differ in the last bits).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from enginir._checks import check_integer, log_and_raise
from enginir._logging import get_logger

from ..io import (
    SpectralData,
    bin_frame_chunks,
    file_format,
    iter_eiff_frame_chunks,
    iter_envi_frame_chunks,
    iter_hdf5_frame_chunks,
    load_spectra,
)
from ..io._binning import binned_frames, binned_shape
from ..io._no_data import ignore_value, pixels_without_data
from ..io.project_store import (
    discard_prediction_run_artifacts,
    finalize_prediction_run_artifacts,
    has_prediction_run,
    initialize_prediction_run_artifacts,
    load_model_run_prediction_artifact,
    open_prediction_run_artifact_writer,
)
from ..preprocessing import PreprocessingRecipe
from ._uncertainty import (
    DEFAULT_LEVEL,
    IntervalInputs,
    check_level,
    interval_inputs,
    pixel_half_width,
)
from ._diagnostics import (
    DiagnosticsSummary,
    Projection,
    chunk_diagnostics,
    file_records,
    log_prediction,
    projection_of,
)
from ..preprocessing._pipeline import (
    restore_fitted_preprocessing_steps,
    transform_preprocessing_steps,
)
from ..project import (
    ReferenceCorrection,
    ReferenceCorrectionStats,
    DatasetRecord,
    ModelRun,
    PredictionRun,
    SignalDomainContract,
    check_signal_domain_compatibility,
    transform_spectra_to_signal_domain,
)
from ..project._ids import new_id, now_iso

logger = get_logger(__name__)

_WORKING_DTYPE = np.float32
#: Default number of frames per prediction chunk.
DEFAULT_CHUNK_SIZE = 512
# Used when neither the caller nor the loader metadata names a modality.
_DEFAULT_SOURCE_MODALITY = "NIR"


class PredictionCancelledError(RuntimeError):
    """The prediction was cancelled through its ``cancel_callback``."""


@dataclass(frozen=True, slots=True)
class PredictionProgressEvent:
    """Progress report of a running prediction.

    Attributes
    ----------
    phase : str
        ``"preflight"``, ``"loading"``, ``"correcting"``, ``"preprocessing"``,
        ``"predicting"``, ``"writing"`` or ``"finalizing"``. Every chunk passes
        through ``"loading"`` to ``"writing"``, so an error can be attributed
        to the phase of the last event.
    message : str
        Human-readable description.
    completed, total : int
        Chunks done and total (``total`` 0 while unknown).
    unit : str
        Unit of ``completed``/``total`` (``"chunk"``, or empty while unknown).
    indeterminate : bool
        ``True`` while progress cannot be quantified.
    """

    phase: str
    message: str
    completed: int = 0
    total: int = 0
    unit: str = ""
    indeterminate: bool = True


PredictionProgressCallback = Callable[[PredictionProgressEvent], None]
PredictionCancelCallback = Callable[[], bool]


@dataclass(slots=True)
class PredictionPreflight:
    """Runtime state resolved once per prediction by :func:`preflight_prediction`.

    Attributes
    ----------
    predictor : object or None
        In-memory predictor (includes preprocessing), or ``None`` to replay
        the saved model.
    model_blob : dict or None
        Saved ``prediction_model`` artifact when ``predictor`` is ``None``.
    preprocessing_steps : list
        Fitted recipe steps applied before a saved model.
    wavelengths : numpy.ndarray
        Wavelength axis of the model.
    n_chunks, chunk_size : int
        Number of chunks and frames per chunk.
    spatial_shape : tuple of int
        ``(n_frames, height)`` of the dataset (``height`` is 1 for spectra
        matrices).
    n_rows : int
        Number of predicted spectra, ``n_frames * height``.
    projection : Projection or None
        The model's projection data for DModXPS and T²PS, or ``None`` (a run
        fitted before engiNIR 1.3: no applicability diagnostics).
    wavelength_warning : str or None
        Why the scan's wavelength axis differs from the model's, or ``None``
        (see :func:`wavelength_mismatch`; a warning, never a gate).
    """

    predictor: Any | None
    model_blob: dict[str, Any] | None
    preprocessing_steps: list[tuple[str, Any]]
    wavelengths: np.ndarray
    n_chunks: int
    chunk_size: int
    spatial_shape: tuple[int, int]
    n_rows: int
    projection: Projection | None = None
    wavelength_warning: str | None = None


@dataclass(slots=True)
class PredictionResult:
    """Outcome of :func:`predict_with_model_run`.

    Attributes
    ----------
    dataset, reference correction : DatasetRecord, ReferenceCorrection
        The predicted dataset and the reference correction used.
    prediction_run : PredictionRun
        Metadata of the run (stored in the project when
        ``artifacts_persisted``).
    y_pred : numpy.ndarray of float32 or None
        Prediction per spectrum, ``(n_rows,)`` or ``(n_rows, n_outputs)``;
        ``None`` unless ``return_arrays`` was set.
    spatial_map : numpy.ndarray of float32 or None
        ``y_pred`` viewed as ``(n_frames, height[, n_outputs])``.
    artifacts_persisted : bool
        Whether the predictions were written into the project file.
    t2, dmodx : numpy.ndarray of float32 or None
        T²PS and DModXPS per spectrum (``None`` for a model without projection
        data, or without ``return_arrays``).
    diagnostics : dict or None
        Limits (0.95) and summary of the applicability diagnostics
        (prediction-runtime contract).
    intervals : IntervalInputs or None
        What the model run stores for prediction intervals (``None``
        without them); see :meth:`half_width`.
    limit_args : tuple of int or None
        ``(N, K, A)`` of the model's DModX limits, as
        ``RoiPrediction.limit_args`` (``None`` without projection data);
        :func:`~enginir.validation.dmodx_limit` and
        :func:`~enginir.validation.dmodx_level` take them.
    provenance : dict
        Model run id and name, data file(s) with size and modification time
        (and SHA-256 on request), reference correction, clipping counts and time; the
        content of the prediction's log entry.
    """

    dataset: DatasetRecord
    reference_correction: ReferenceCorrection
    prediction_run: PredictionRun
    y_pred: np.ndarray | None
    spatial_map: np.ndarray | None
    artifacts_persisted: bool = False
    t2: np.ndarray | None = None
    dmodx: np.ndarray | None = None
    diagnostics: dict[str, Any] | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    intervals: IntervalInputs | None = None
    limit_args: tuple[int, int, int] | None = None

    def diagnostic_map(self, values: np.ndarray | None) -> np.ndarray | None:
        """``t2`` or ``dmodx`` as an image, shaped like ``spatial_map``'s first two axes."""
        if values is None or self.spatial_map is None:
            return None
        return values.reshape(self.spatial_map.shape[:2])

    def half_width(self, level: float = DEFAULT_LEVEL) -> np.ndarray | None:
        """Half-width of each pixel's prediction interval at ``level`` (NaN outside the model).

        ``None`` without the interval inputs, the diagnostics or a
        single-output prediction (prediction-runtime contract, Prediction
        Intervals).
        """
        check_level(level)
        if self.t2 is None or self.dmodx is None or self.y_pred is None \
                or self.y_pred.ndim != 1:
            return None
        return pixel_half_width(self.t2, self.dmodx, self.intervals, level=level, y=self.y_pred)


@dataclass(frozen=True, slots=True)
class _InputChunk:
    raw_matrix: np.ndarray
    spatial_shape: tuple[int, int] | None
    row_start: int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def preflight_prediction(
    *,
    project_path: str,
    model_run: ModelRun,
    signal_domain: SignalDomainContract,
    recipe: PreprocessingRecipe,
    dataset: DatasetRecord,
    reference_correction: ReferenceCorrection,
    model_registry: dict[str, Any],
    chunk_size: int | None = None,
    prediction_run_id: str | None = None,
    preprocessing_recipe_id: str | None = None,
    prefer_saved_model: bool = False,
    n_frames: int | None = None,
    load_model: bool = True,
) -> PredictionPreflight:
    """Check that a prediction can run and resolve the state shared by all chunks.

    Everything that can be checked without reading the data is checked here:
    signal-domain compatibility, that the signal domain is the model run's, an
    in-memory predictor's recipe steps, the saved model artifact and its
    fitted preprocessing state, and that ``prediction_run_id`` is unused.

    Parameters
    ----------
    project_path:
        Project file holding the model run.
    model_run, signal_domain, recipe:
        The model and the signal domain and preprocessing it was trained with.
    dataset, reference_correction:
        Dataset to predict and its reference correction.
    model_registry:
        In-memory predictors by model-run id (e.g. models fitted in this
        session); other model runs are replayed from the saved artifact.
    chunk_size:
        Frames per chunk; default ``min(n_frames, 512)``.
    prediction_run_id:
        Id the new prediction run will get; must not exist in the project.
    preprocessing_recipe_id:
        When replaying a saved model, the recipe and this id (if given) must
        match the recipe of the stored calibration set.
    prefer_saved_model:
        Use the saved model instead of an in-memory predictor when the saved
        one has projection data, so that the prediction gets the
        applicability diagnostics (what the viewer does for models fitted in
        the session). An in-memory predictor alone gives no diagnostics.
    n_frames:
        The frames predicted, when they are a selection of the file's
        (``loader_kwargs={"frames": ...}`` of :func:`predict_with_model_run`);
        default the dataset's.
    load_model:
        ``False`` checks the inputs without reading the stored model (a
        project's models are checked from their attributes when it opens):
        for a check asked often, e.g. on every change of a dialog. The
        returned preflight then has no predictor and cannot predict.

    Raises
    ------
    SignalDomainCompatibilityError
        If the dataset or reference correction does not fit the model.
    ValueError
        If ``chunk_size`` is not positive, the prediction run id is taken, an
        in-memory predictor does not apply the recipe's preprocessing, the
        supplied recipe differs from the stored model's, or the saved model
        artifact is incomplete or does not fit the band count.
    KeyError
        If the saved model artifact is missing.
    """
    if signal_domain.signal_domain_id != model_run.signal_domain_id:
        log_and_raise("Input contract '{}' is not the one of model '{}' ('{}')",
                      signal_domain.signal_domain_id, model_run.model_run_id,
                      model_run.signal_domain_id)
    check_signal_domain_compatibility(dataset=dataset, reference_correction=reference_correction,
                                      signal_domain=signal_domain)
    if prediction_run_id is not None and has_prediction_run(project_path, prediction_run_id):
        log_and_raise("Prediction run '{}' already exists in {}; use a new id",
                      prediction_run_id, project_path)
    height = dataset.cube_shape[1]
    n_frames = dataset.cube_shape[0] if n_frames is None else int(n_frames)
    if chunk_size is None:
        chunk_size = max(1, min(n_frames, DEFAULT_CHUNK_SIZE))
    chunk_size = check_integer(chunk_size, "chunk_size", minimum=1)
    n_chunks = max(1, -(-n_frames // chunk_size))

    wavelengths = np.asarray(signal_domain.wavelengths, dtype=_WORKING_DTYPE)
    steps = recipe.build_steps(wavelengths, signal_unit=signal_domain.required_signal_unit)
    # The model sees the recipe's output bands (fewer with sg_edges="drop" or a
    # band selection).
    model_bands = int(recipe.output_wavelengths(wavelengths).shape[0])

    def saved_model() -> dict[str, Any]:
        return load_model_run_prediction_artifact(
            project_path, model_run.model_run_id, active=True, recipe=recipe,
            preprocessing_recipe_id=preprocessing_recipe_id)

    predictor = None if not load_model else model_registry.get(model_run.model_run_id)
    model_blob = None
    if load_model and predictor is None:
        model_blob = saved_model()
    elif predictor is not None and prefer_saved_model:
        # The saved model with projection data replaces the in-memory
        # predictor: the same affine model, and its preprocessed spectra give
        # the applicability diagnostics.
        try:
            saved = saved_model()
        except KeyError:
            saved = None
        if projection_of(saved) is not None:
            predictor, model_blob = None, saved
    if predictor is not None:
        if not hasattr(predictor, "predict"):
            log_and_raise("In-memory predictor of model '{}' has no predict()",
                          model_run.model_run_id)
        _check_recipe_aware(predictor, steps, model_run.model_run_id)
    elif model_blob is not None:
        _check_model_blob(model_blob, model_bands, model_run.model_run_id)
        if recipe.requires_fitting:
            steps = restore_fitted_preprocessing_steps(
                steps, recipe=recipe, state=model_blob.get("preprocessing_state")
            )
            # MSC/EMSC see every band after Savitzky-Golay, before a band selection.
            state_bands = recipe.n_bands_before_selection(wavelengths.shape[0])
            for name, transformer in steps:
                if name not in ("msc", "emsc"):
                    continue
                n_features = getattr(transformer, "n_features_in_", state_bands)
                if n_features != state_bands:
                    log_and_raise("Saved {} state of model '{}' has {} bands, the recipe "
                                  "needs {}", name.upper(), model_run.model_run_id, n_features,
                                  state_bands)
    logger.info("Prediction preflight: {} chunks of {} frames, cube shape {}", n_chunks,
                chunk_size, dataset.cube_shape)
    return PredictionPreflight(
        predictor=predictor,
        model_blob=model_blob,
        preprocessing_steps=steps,
        wavelengths=wavelengths,
        n_chunks=n_chunks,
        chunk_size=chunk_size,
        spatial_shape=(n_frames, height),
        n_rows=n_frames * height,
        projection=projection_of(model_blob),
        wavelength_warning=wavelength_mismatch(dataset.wavelengths, signal_domain.wavelengths,
                                               signal_domain.wavelength_tolerance_nm),
    )


def _check_recipe_aware(predictor: Any, steps: list[tuple[str, Any]], model_run_id: str) -> None:
    """Reject in-memory predictors that would skip the recipe's preprocessing."""
    if not steps or getattr(predictor, "recipe_aware", False):
        return
    named_steps = getattr(predictor, "named_steps", None)
    if named_steps is None:
        log_and_raise("In-memory predictor of model '{}' is not recipe-aware; use a "
                      "Pipeline or an adapter that applies the recipe's preprocessing",
                      model_run_id, depth=2)
    missing = [name for name, _ in steps if name not in named_steps]
    if missing:
        log_and_raise("In-memory pipeline of model '{}' lacks the recipe step(s) {}",
                      model_run_id, missing, depth=2)


def _is_real_axis(wavelengths: np.ndarray) -> bool:
    """``False`` for an empty axis or the band-index fallback 0, 1, …, n − 1 of loaders."""
    axis = np.asarray(wavelengths, dtype=np.float64).reshape(-1)
    return axis.size > 0 and not np.array_equal(axis, np.arange(axis.size, dtype=np.float64))


def wavelength_mismatch(scan: np.ndarray, model: np.ndarray, tolerance_nm: float = 0.0
                        ) -> str | None:
    """Why a scan's wavelength axis differs from a model's, or ``None``.

    Compared only when both are real axes of the same length (not empty, not
    the band-index fallback); a difference above ``max(tolerance_nm, 1e-6)``
    nm at any band is reported with the largest one. This is a warning,
    never a prediction gate (prediction-runtime contract, G18).
    """
    scan_axis = np.asarray(scan, dtype=np.float64).reshape(-1)
    model_axis = np.asarray(model, dtype=np.float64).reshape(-1)
    if scan_axis.size != model_axis.size or not (_is_real_axis(scan_axis)
                                                 and _is_real_axis(model_axis)):
        return None
    difference = np.abs(scan_axis - model_axis)
    worst = int(np.argmax(difference))
    if difference[worst] <= max(float(tolerance_nm), 1e-6):
        return None
    return (f"wavelengths differ from the model's by up to {difference[worst]:.4g} nm "
            f"(band {worst}: {scan_axis[worst]:.6g} nm, model {model_axis[worst]:.6g} nm)")


def _check_model_blob(blob: dict[str, Any], n_bands: int, model_run_id: str) -> None:
    """Check that a saved prediction model has coefficients for ``n_bands`` bands."""
    missing = [key for key in ("coef_", "intercept_") if key not in blob]
    if missing:
        log_and_raise("Saved prediction model of model '{}' lacks {}", model_run_id,
                      missing, depth=2)
    coef_shape = np.shape(blob["coef_"])
    if len(coef_shape) not in (1, 2) or coef_shape[0] != n_bands:
        log_and_raise("Saved prediction model of model '{}' has coefficients of shape {} "
                      "for {} bands", model_run_id, coef_shape, n_bands, depth=2)
    for key in ("x_mean", "x_std"):  # projection data (applicability diagnostics)
        if key in blob and np.size(blob[key]) != n_bands:
            log_and_raise("Saved prediction model of model '{}' has {} of {} bands for {} "
                          "bands", model_run_id, key, np.size(blob[key]), n_bands, depth=2)


def valid_rows(raw: np.ndarray, ignore: float | None) -> tuple[np.ndarray, np.ndarray | None]:
    """``raw`` with its rows without data replaced, and the mask of those rows.

    A pixel without data (:mod:`enginir.io._no_data`: a value that is not finite, or the
    file's ``ignore`` value in every band) is not valid (prediction-runtime contract): its
    row is filled with a valid row of the chunk so the shared conversion and preprocessing
    run unchanged, and the caller sets its outputs to NaN. ``None`` without a copy when
    every row has data.
    """
    invalid = pixels_without_data(raw, ignore)
    if invalid is None:
        return raw, None
    filled = raw.copy()
    filled[invalid] = 1 if invalid.all() else raw[invalid.argmin()]
    return filled, invalid


def predict_with_model_run(
    *,
    project_path: str,
    model_run: ModelRun,
    signal_domain: SignalDomainContract,
    recipe: PreprocessingRecipe,
    dataset: DatasetRecord,
    reference_correction: ReferenceCorrection,
    model_registry: dict[str, Any],
    data_path: str | None = None,
    spectral_data: SpectralData | None = None,
    preprocessing_recipe_id: str,
    prediction_run_id: str | None = None,
    created_at: str | None = None,
    loader_kwargs: dict[str, Any] | None = None,
    progress_callback: PredictionProgressCallback | None = None,
    cancel_callback: PredictionCancelCallback | None = None,
    chunk_size: int | None = None,
    persist_artifacts: bool = False,
    return_arrays: bool = True,
    checksum: bool = False,
    prefer_saved_model: bool = False,
    reference_warning: str | None = None,
) -> PredictionResult:
    """Predict a whole dataset with a model run.

    Parameters
    ----------
    project_path, model_run, signal_domain, recipe, dataset, reference_correction, model_registry:
        As for :func:`preflight_prediction`.
    data_path:
        Data file to read; default ``dataset.source_path``.
    spectral_data:
        Already loaded data. A header-only load (empty ``X``) only supplies
        metadata; the data are then streamed from ``data_path``.
    preprocessing_recipe_id:
        Id of ``recipe`` in the project.
    prediction_run_id, created_at:
        Id and timestamp of the new prediction run (generated by default).
    loader_kwargs:
        Passed to the data reader (e.g. ``frames=`` or ``spectra_key=``).
        ``frames`` is a slice of the file's frames (of binned frames for a
        binned dataset) of an HDF5 or EIFF file; ``dataset`` may describe the
        whole file or the selection. A selection is predicted in memory only:
        a stored prediction covers its whole dataset.
    progress_callback:
        Called with :class:`PredictionProgressEvent` objects.
    cancel_callback:
        Polled after every progress step; returning ``True`` cancels.
    chunk_size:
        Frames per chunk; see :func:`preflight_prediction`.
    persist_artifacts:
        Write the run and its predictions into the project file, chunk by
        chunk. Nothing remains in the project if the prediction fails or is
        cancelled.
    return_arrays:
        Keep the predictions in memory and return them.
    checksum:
        Add the SHA-256 of the data file to the provenance (reads the file
        once more).
    prefer_saved_model:
        See :func:`preflight_prediction`.
    reference_warning:
        A warning about the reference correction (e.g. from
        :func:`enginir._workflow.reference_levels_warning`): logged and kept in the
        provenance as ``reference_warning``.

    Returns
    -------
    PredictionResult

    Raises
    ------
    PredictionCancelledError
        If ``cancel_callback`` returned ``True``.
    SignalDomainCompatibilityError, ValueError, KeyError
        See :func:`preflight_prediction`.

    Notes
    -----
    Contiguous frame ranges of EIFF and HDF5 files are read chunk by chunk.
    Other formats, and frame selections with a step, are read completely
    before chunking (logged as a warning).
    """
    loader_kwargs = dict(loader_kwargs or {})
    data_path = data_path or dataset.source_path
    run_id = prediction_run_id or new_id()
    n_frames = (None if spectral_data is not None and np.shape(spectral_data.X)[0] > 0
                else _selected_frames(data_path, dataset, loader_kwargs, persist_artifacts))
    progress = _Progress(progress_callback, cancel_callback)
    progress.report("preflight", "Validating prediction inputs")
    preflight = preflight_prediction(
        project_path=project_path,
        model_run=model_run,
        signal_domain=signal_domain,
        recipe=recipe,
        dataset=dataset,
        reference_correction=reference_correction,
        model_registry=model_registry,
        chunk_size=chunk_size,
        prediction_run_id=run_id if persist_artifacts else None,
        preprocessing_recipe_id=preprocessing_recipe_id,
        prefer_saved_model=prefer_saved_model,
        n_frames=n_frames,
    )
    progress.total = preflight.n_chunks
    run_payload = {
        "dataset_id": dataset.dataset_id,
        "reference_correction_id": reference_correction.reference_correction_id,
        "model_run_id": model_run.model_run_id,
        "signal_domain_id": model_run.signal_domain_id,
        "preprocessing_recipe_id": preprocessing_recipe_id,
        "created_at": created_at or now_iso(),
    }
    stats = ReferenceCorrectionStats()
    invalid_pixels = 0  # input pixels without data (no prediction)
    ignore = ignore_value(dataset.loader_metadata)
    with _PredictionOutputs(
        project_path=project_path if persist_artifacts else None,
        prediction_run_id=run_id,
        run_payload=run_payload,
        preflight=preflight,
        keep_arrays=return_arrays,
        base_metadata=_artifact_metadata(project_path, data_path, preflight, dataset,
                                         model_run),
    ) as outputs:
        chunks = _iter_input_chunks(data_path, spectral_data, dataset, loader_kwargs,
                                    preflight.chunk_size)
        while True:
            step = f"chunk {progress.completed + 1} of {preflight.n_chunks}"
            if progress.completed < preflight.n_chunks:
                progress.report("loading", f"Loading {step}")
            chunk = next(chunks, None)
            if chunk is None:
                break
            progress.report("correcting", f"Applying the reference correction to {step}")
            raw, invalid = valid_rows(chunk.raw_matrix, ignore)
            if invalid is not None:
                invalid_pixels += int(invalid.sum())
            signal = transform_spectra_to_signal_domain(
                raw,
                dataset=dataset,
                reference_correction=reference_correction,
                signal_domain=signal_domain,
                spatial_shape=chunk.spatial_shape,
                stats=stats,
                check_compatibility=False,
                valid_rows=None if invalid is None else ~invalid,
            )
            row_start = chunk.row_start
            del chunk, raw  # the raw block is not needed after reference correction
            progress.report("preprocessing", f"Preprocessing {step}")
            X_ready = _preprocess_chunk(signal, preflight)
            del signal  # one working chunk at a time (X_ready may be signal itself)
            progress.report("predicting", f"Predicting {step}")
            y_chunk = _predict_chunk(X_ready, preflight)
            diagnostics = (None if preflight.projection is None
                           else chunk_diagnostics(X_ready, preflight.projection))
            del X_ready
            if invalid is not None:  # not valid pixels: no prediction, no diagnostics
                y_chunk = np.asarray(y_chunk, dtype=np.float32).copy()
                y_chunk[invalid] = np.nan
                if diagnostics is not None:
                    diagnostics[0][invalid] = np.nan
                    diagnostics[1][invalid] = np.nan
            progress.report("writing", f"Writing {step}")
            outputs.add(row_start, y_chunk, diagnostics)
            progress.completed += 1
            del y_chunk
        progress.report("finalizing", "Finalizing prediction artifacts")
        artifact_refs = outputs.finish(stats)
    prediction_run = PredictionRun(
        prediction_run_id=run_id, artifact_refs=artifact_refs, **run_payload
    )
    summary = outputs.diagnostics_summary()
    if invalid_pixels:
        logger.warning("{}: {} pixel(s) have no data (values that are not finite, or the file's "
                       "data ignore value); they are not valid and get no prediction", data_path,
                       invalid_pixels)
    for warning in (preflight.wavelength_warning, reference_warning):
        if warning is not None:
            logger.warning("{}: {} (model {}); predicted anyway", data_path, warning,
                           model_run.name or model_run.model_run_id)
    provenance = {
        "model_run_id": model_run.model_run_id, "model_name": model_run.name,
        "files": file_records(data_path, checksum=checksum),
        "reference_correction_id": reference_correction.reference_correction_id, "correction_mode": reference_correction.mode,
        "clip_low_count": stats.clip_low_count, "clip_high_count": stats.clip_high_count,
        "wavelength_warning": preflight.wavelength_warning,
        "reference_warning": reference_warning,
        "invalid_input_pixels": invalid_pixels,
        "created_at": run_payload["created_at"],
    }
    log_prediction(provenance, summary)
    progress.report("finalizing", f"Finalized prediction {run_id}", check_cancel=False)
    return PredictionResult(
        dataset=dataset,
        reference_correction=reference_correction,
        prediction_run=prediction_run,
        y_pred=outputs.y_pred,
        spatial_map=outputs.spatial_map,
        artifacts_persisted=persist_artifacts,
        t2=outputs.t2,
        dmodx=outputs.dmodx,
        diagnostics=summary,
        provenance=provenance,
        intervals=(None if preflight.projection is None
                   else interval_inputs(model_run.metrics, preflight.model_blob)),
        limit_args=(None if preflight.projection is None
                    else (int((preflight.model_blob or {}).get("n_train", 0)) or 1,
                          int(preflight.projection.x_mean.size),
                          int(preflight.projection.n_components))),
    )


#: Spectral axis units converted to nm for a project (the factor, or None for 1e7 / x).
_AXIS_UNITS_TO_NM: dict[str, float | None] = {
    "nm": 1.0, "nanometers": 1.0, "um": 1000.0, "micrometers": 1000.0, "µm": 1000.0,
    "cm-1": None, "1/cm": None,
}


def spectral_axis_in_nm(wavelengths: Any, meta: Mapping[str, Any] | None,
                        *, source: str = "") -> tuple[np.ndarray, dict[str, Any]]:
    """The spectral axis of loaded data in nm, and its metadata saying so.

    A project's wavelengths are in nm (``DatasetRecord.wavelengths``). An axis in
    wavenumbers (``meta["x_units"] == "cm-1"``) becomes 10⁷ / ν, one in
    micrometers is multiplied by 1000; the band order is kept, so a wavenumber
    axis becomes a decreasing wavelength axis. Other units (``"unknown"``,
    band indices) are kept as they are. The returned metadata says
    ``x_units="nm"`` and keeps the file's unit as ``x_units_in_file``, so a
    second call changes nothing.
    """
    values = np.asarray(wavelengths, dtype=np.float64)
    meta = dict(meta or {})
    units = str(meta.get("x_units") or "nm").strip().lower()
    if units not in _AXIS_UNITS_TO_NM or units == "nm":
        return values, meta
    factor = _AXIS_UNITS_TO_NM[units]
    if factor is None:
        if values.size and not np.all(values > 0):
            log_and_raise("{}: a wavenumber axis must be positive to convert it to nm",
                          source or "spectral data")
        values = 1e7 / values
    else:
        values = values * factor
    logger.info("{}: spectral axis converted from {} to nm", source or "spectral data", units)
    meta["x_units_in_file"] = meta.get("x_units")
    meta["x_units"] = "nm"
    return values, meta


def build_dataset_ref_from_spectral_data(
    *,
    data_path: str,
    spectral_data: SpectralData,
    dataset_id: str | None = None,
    source_format: str | None = None,
    source_modality: str | None = None,
    import_timestamp: str | None = None,
) -> DatasetRecord:
    """Describe a newly loaded dataset as a :class:`~enginir.project.DatasetRecord`.

    The format defaults to the loader's ``meta["format"]`` (or the file
    extension), the modality to ``meta["source_modality"]`` or ``"NIR"``.
    The wavelengths are converted to nm (:func:`spectral_axis_in_nm`);
    wavelengths that do not match the band count are replaced by band
    indices (with a warning).
    """
    cube_shape = spectral_data.cube_shape
    n_bands = cube_shape[2]
    axis, meta = spectral_axis_in_nm(spectral_data.wavelengths, spectral_data.meta,
                                     source=str(data_path))
    wavelengths = axis.astype(np.float32)
    if wavelengths.shape != (n_bands,):
        logger.warning("{}: {} wavelengths for {} bands; using band indices", data_path,
                       wavelengths.size, n_bands)
        wavelengths = np.arange(n_bands, dtype=np.float32)
    return DatasetRecord(
        dataset_id=dataset_id or new_id(),
        source_path=str(data_path),
        source_format=source_format or str(meta.get("format") or file_format(data_path)),
        source_modality=source_modality
        or str(meta.get("source_modality") or "")
        or _DEFAULT_SOURCE_MODALITY,
        cube_shape=cube_shape,
        n_bands=n_bands,
        wavelengths=wavelengths,
        loader_metadata=dict(meta),
        import_timestamp=import_timestamp or now_iso(),
    )


# ---------------------------------------------------------------------------
# Chunked input
# ---------------------------------------------------------------------------


def _iter_input_chunks(
    data_path: str,
    spectral_data: SpectralData | None,
    dataset: DatasetRecord,
    loader_kwargs: dict[str, Any],
    chunk_size: int,
) -> Iterator[_InputChunk]:
    """Yield the dataset in chunks of ``chunk_size`` frames (rows of a spectra matrix).

    Image files are streamed; chunks may arrive in any order and are placed
    by their ``row_start``.
    """
    height = dataset.cube_shape[1]
    blocks: Iterator[tuple[int, np.ndarray]]
    source_format = dataset.source_format.lower()
    # A binned dataset reads k times the frames per chunk and bins them (pixels already in
    # memory, ``spectral_data.X``, are the dataset's own and are not binned again).
    k = dataset.binning
    frames = binned_frames(loader_kwargs.get("frames"), k)
    if spectral_data is not None and np.shape(spectral_data.X)[0] > 0:
        blocks = _blocks_of_array(np.asarray(spectral_data.X), chunk_size, height)
        k = 1
    elif source_format == "hdf5":
        blocks = iter_hdf5_frame_chunks(
            data_path, chunk_size=chunk_size * k, frames=frames,
            spectra_key=str(loader_kwargs.get("spectra_key", "spectra")),
        )
    elif source_format == "eiff":
        blocks = iter_eiff_frame_chunks(data_path, chunk_size=chunk_size * k, frames=frames)
    elif source_format == "envi":
        blocks = iter_envi_frame_chunks(data_path, chunk_size=chunk_size * k)
    else:
        # Point-spectrum formats (CSV, SPC, SPA, JCAMP) hold no image cube.
        X = np.asarray(load_spectra(data_path, **loader_kwargs).X)
        blocks = _blocks_of_array(X, chunk_size, height)
    n_bands = dataset.cube_shape[2]
    for offset, block in bin_frame_chunks(blocks, k,
                                          ignore=ignore_value(dataset.loader_metadata)):
        # The file must still be the registered dataset: a block of another height or
        # band count would be placed into a map of the wrong shape.
        if (block.ndim == 3 and block.shape[1:] != (height, n_bands)) \
                or (block.ndim == 2 and block.shape[1] != n_bands):
            log_and_raise("{} has blocks of shape {}, the dataset {}: not predicted",
                          data_path, block.shape[1:], dataset.cube_shape[1:])
        rows_per_frame = height if block.ndim == 3 else 1
        chunk = _flat_chunk(block, offset * rows_per_frame, height)
        del block
        yield chunk


def _selected_frames(data_path: str, dataset: DatasetRecord, loader_kwargs: Mapping[str, Any],
                     persist: bool) -> int | None:
    """The number of frames ``loader_kwargs["frames"]`` selects, ``None`` without a selection.

    Counted from the file's header, so ``dataset`` may describe the whole file
    (a registered dataset) or the selection. Frames of a binned dataset are
    binned frames.
    """
    frames = loader_kwargs.get("frames")
    if frames is None:
        return None
    if not isinstance(frames, slice):
        log_and_raise("frames selects frames with a slice, e.g. slice(0, 100); got {!r}",
                      frames, depth=2)
    if persist:
        log_and_raise("A stored prediction covers its whole dataset: predict a selection of "
                      "frames in memory (persist_artifacts=False)", depth=2)
    if dataset.source_format.lower() not in ("hdf5", "eiff"):
        log_and_raise("frames selects frames of HDF5 and EIFF files, not of {} files",
                      dataset.source_format, depth=2)
    k = dataset.binning
    header = load_spectra(data_path, header_only=True,
                          **{**loader_kwargs, "frames": binned_frames(frames, k)})
    return binned_shape(header.cube_shape, k)[0]


def _blocks_of_array(X: np.ndarray, chunk_size: int,
                     height: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(first row, view)`` of ``chunk_size`` frames; a flat matrix is cut at whole frames."""
    rows_per_chunk = chunk_size * height if X.ndim == 2 else chunk_size
    for first in range(0, X.shape[0], rows_per_chunk):
        yield first, X[first:first + rows_per_chunk]


def _flat_chunk(block: np.ndarray, row_start: int, height: int) -> _InputChunk:
    """Flatten a block of frames ``(frames, height, bands)`` to rows ``(rows, bands)``."""
    if block.ndim == 3:
        n_frames, block_height, n_bands = block.shape
        return _InputChunk(block.reshape(n_frames * block_height, n_bands),
                           (n_frames, block_height), row_start)
    if block.ndim == 2:
        layout = (block.shape[0] // height, height) if block.shape[0] % height == 0 else None
        return _InputChunk(block, layout, row_start)
    log_and_raise("Prediction input must be 2-D or 3-D, got shape {}", block.shape, depth=2)


def _preprocess_chunk(signal: np.ndarray, preflight: PredictionPreflight) -> np.ndarray:
    """Apply the saved recipe; an in-memory predictor preprocesses by itself."""
    if preflight.predictor is not None:
        return signal
    return transform_preprocessing_steps(signal, preflight.preprocessing_steps)


def _predict_chunk(X: np.ndarray, preflight: PredictionPreflight) -> np.ndarray:
    """Predict one chunk; a single output column is returned as a vector."""
    if preflight.predictor is not None:
        y = np.asarray(preflight.predictor.predict(X), dtype=_WORKING_DTYPE)
    else:
        blob = preflight.model_blob or {}
        coef = np.asarray(blob["coef_"], dtype=_WORKING_DTYPE)
        y = X @ coef + np.asarray(blob["intercept_"], dtype=_WORKING_DTYPE)
    return y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y


# ---------------------------------------------------------------------------
# Outputs and progress
# ---------------------------------------------------------------------------


class _PredictionOutputs:
    """Collects chunk predictions in memory and/or in staged project artifacts.

    Used as a context manager: if the block raises (including cancellation),
    staged artifacts are discarded so that no half-written run remains.
    """

    def __init__(
        self,
        *,
        project_path: str | None,
        prediction_run_id: str,
        run_payload: dict[str, Any],
        preflight: PredictionPreflight,
        keep_arrays: bool,
        base_metadata: dict[str, Any],
    ) -> None:
        self._project_path = project_path
        self._run_id = prediction_run_id
        self._run_payload = run_payload
        self._preflight = preflight
        self._keep_arrays = keep_arrays
        self._metadata = base_metadata
        #: The predictions to store, written in one short write at the end: the project is
        #: not held open for writing while the run lasts (engiNIR 1.9.3).
        self._to_store: np.ndarray | None = None
        self._staged = False
        self._rows_written = 0
        self._chunks = 0
        self._min = np.inf
        self._max = -np.inf
        self.y_pred: np.ndarray | None = None
        self.spatial_map: np.ndarray | None = None
        self.t2: np.ndarray | None = None
        self.dmodx: np.ndarray | None = None
        projection = preflight.projection
        self._summary = (None if projection is None else
                         DiagnosticsSummary(t2_crit=projection.t2_crit, dcrit=projection.dcrit))

    def __enter__(self) -> _PredictionOutputs:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is not None and self._staged and self._project_path is not None:
            discard_prediction_run_artifacts(self._project_path, self._run_id)

    def add(self, row_start: int, y_chunk: np.ndarray,
            diagnostics: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        """Store one chunk of predictions (and diagnostics) starting at ``row_start``."""
        if self._chunks == 0:
            self._start(tuple(int(dim) for dim in y_chunk.shape[1:]))
        if self.y_pred is not None:
            self.y_pred[row_start:row_start + y_chunk.shape[0]] = y_chunk
        if diagnostics is not None:
            t2, distance = diagnostics
            if self._keep_arrays:
                if self.t2 is None or self.dmodx is None:
                    self.t2 = np.full(self._preflight.n_rows, np.nan, dtype=_WORKING_DTYPE)
                    self.dmodx = np.full(self._preflight.n_rows, np.nan, dtype=_WORKING_DTYPE)
                self.t2[row_start:row_start + t2.shape[0]] = t2
                self.dmodx[row_start:row_start + distance.shape[0]] = distance
            if self._summary is not None:
                self._summary.add(np.asarray(y_chunk), t2, distance)
        if self._to_store is not None and self._to_store is not self.y_pred:
            self._to_store[row_start:row_start + y_chunk.shape[0]] = y_chunk
        finite = y_chunk[np.isfinite(y_chunk)]
        if finite.size:
            self._min = min(self._min, float(finite.min()))
            self._max = max(self._max, float(finite.max()))
        self._rows_written += y_chunk.shape[0]
        self._chunks += 1

    def _start(self, output_shape: tuple[int, ...]) -> None:
        preflight = self._preflight
        y_shape = (preflight.n_rows, *output_shape)
        map_shape = (*preflight.spatial_shape, *output_shape)
        n_outputs = int(np.prod(output_shape)) if output_shape else 1
        self._metadata.update(
            prediction_shape=y_shape,
            n_outputs=n_outputs,
            spatial_shape=preflight.spatial_shape,
            spatial_map_shape=map_shape,
        )
        if n_outputs > 1:
            self._metadata["output_axis"] = output_shape
        else:
            self._metadata["output_index"] = 0
        if self._keep_arrays:
            self.y_pred = np.empty(y_shape, dtype=_WORKING_DTYPE)
            self.spatial_map = self.y_pred.reshape(map_shape)
        if self._project_path is not None:
            # y_pred is stored; spatial_map is its reshape by spatial_map_shape.
            initialize_prediction_run_artifacts(
                self._project_path,
                self._run_id,
                {**self._run_payload, "artifact_refs": dict(self._metadata)},
                y_pred_shape=y_shape,
            )
            self._staged = True
            self._to_store = (self.y_pred if self.y_pred is not None
                              else np.empty(y_shape, dtype=_WORKING_DTYPE))

    def diagnostics_summary(self) -> dict[str, Any] | None:
        """Limits and summary of the applicability diagnostics, or ``None``."""
        return None if self._summary is None else self._summary.as_dict()

    def finish(self, stats: ReferenceCorrectionStats) -> dict[str, Any]:
        """Check completeness, finalize staged artifacts and return the artifact metadata."""
        if self._rows_written != self._preflight.n_rows:
            log_and_raise("Prediction produced {} spectra, expected {}", self._rows_written,
                          self._preflight.n_rows)
        if self._to_store is not None and self._project_path is not None:
            with open_prediction_run_artifact_writer(self._project_path, self._run_id) as writer:
                writer.write_chunk(row_start=0, y_pred_chunk=self._to_store)
        metadata = dict(self._metadata)
        metadata.update(
            completed_chunks=self._chunks,
            clip_low_count=stats.clip_low_count,
            clip_high_count=stats.clip_high_count,
            near_zero_denominator_count=stats.near_zero_denominator_count,
        )
        if np.isfinite(self._min):
            metadata.update(prediction_min=self._min, prediction_max=self._max)
        if self._project_path is not None:
            finalize_prediction_run_artifacts(self._project_path, self._run_id, metadata)
        elif self.y_pred is not None:
            # spatial_map is y_pred reshaped by spatial_map_shape; it is not stored twice.
            metadata["y_pred"] = self.y_pred
        return metadata


def _artifact_metadata(
    project_path: str,
    data_path: str,
    preflight: PredictionPreflight,
    dataset: DatasetRecord,
    model_run: ModelRun,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "source_path": str(data_path),
        "output_dtype": "float32",
        "chunk_axis": "frames" if dataset.cube_shape[1] > 1 else "rows",
        "chunk_size": preflight.chunk_size,
        "n_chunks": preflight.n_chunks,
    }
    # The target names travel with the prediction model: in the replayed artifact, in the
    # artifact_refs of a run fitted in this session, or else on disk (a hydrated model run
    # predicted with an in-memory predictor is metadata-only).
    model = preflight.model_blob or model_run.artifact_refs.get("prediction_model")
    if model is None:
        try:
            model = load_model_run_prediction_artifact(project_path, model_run.model_run_id)
        except KeyError:  # an in-memory model run that was never saved
            model = {}
    target_names = model.get("target_names")
    if target_names is not None and len(target_names):
        metadata["output_names"] = [str(name) for name in target_names]
    return metadata


class _Progress:
    """Reports progress events and checks for cancellation after each one."""

    def __init__(
        self,
        callback: PredictionProgressCallback | None,
        cancel_callback: PredictionCancelCallback | None,
    ) -> None:
        self._callback = callback
        self._cancel_callback = cancel_callback
        self.completed = 0
        self.total = 0

    def report(self, phase: str, message: str, *, check_cancel: bool = True) -> None:
        """Send a progress event; raise ``PredictionCancelledError`` if cancelled."""
        if self._callback is not None:
            self._callback(PredictionProgressEvent(
                phase=phase,
                message=message,
                completed=self.completed,
                total=self.total,
                unit="chunk" if self.total else "",
                indeterminate=self.total <= 0,
            ))
        if check_cancel and self._cancel_callback is not None and self._cancel_callback():
            logger.info("Prediction canceled during {}", phase)
            raise PredictionCancelledError(f"Prediction canceled during {phase}")


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "PredictionCancelCallback",
    "PredictionCancelledError",
    "PredictionPreflight",
    "PredictionProgressCallback",
    "PredictionProgressEvent",
    "PredictionResult",
    "build_dataset_ref_from_spectral_data",
    "spectral_axis_in_nm",
    "predict_with_model_run",
    "preflight_prediction",
    "wavelength_mismatch",
]
