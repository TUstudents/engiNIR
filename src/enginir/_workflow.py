"""The project workflow in a few calls: datasets, ROIs, targets, models, predictions.

:class:`Project` creates the bookkeeping objects (reference corrections, calibration sets,
input contracts, stored recipes, provenance) itself and writes everything
through the validated project store. Its rules are the "Project Facade Rules"
of ``contracts/headless-workflow-contract_v3.md``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import fields, replace
from functools import partial
from pathlib import Path
from typing import Any, ContextManager, NamedTuple, NoReturn, TypeGuard

import numpy as np

from ._checks import log_and_raise
from .errors import EnginirError, MissingFileError, NotFoundError
from ._comparison import ModelComparison, compare_models
from ._contributions import Contribution, Explanation, explain, explained_share
from ._grid import GridCell, roi_grid
from ._guidance import Check, Verdict, model_checks, model_verdict, project_checks
from ._image_maps import Band, BandArea, PcaScore, Similarity, scan_image
from ._logging import get_logger
from ._report import write_model_report
from ._tables import (
    RowROI,
    ValueChange,
    ValueImport,
    match_values,
    row_columns,
    rows_as_rois,
)
from ._write_queue import WriteQueue, wait_for_queued_writes
from .io import bin_rows, file_format, load_spectra, save_csv, save_xlsx
from .io._binning import bin_spectral_data, check_binning
from ._axis import SpectralAxis, project_axis, unit_in_file
from .io.envi_io import reflectance_scale_factor
from .io._no_data import check_calibration_pixels, ignore_value, pixels_without_data
from .io import _audit
from .io import project_store as store
# Through the package, never a submodule first: a thread importing a submodule while
# another runs the package's __init__ deadlocks Python's import locks.
from .io import SpectralData, WavelengthTable, wavelength_table
from .io import hdf5_io  # through the package (see above)
from .io._audit import AuditEntry
from .io._value_table import ValueTable
from .modeling import (
    BandProposal,
    fit_model,
    plan_calibration_set,
    propose_bands,
    roi_spectrum_summaries,
    stored_hyperparameters,
)
from .modeling._classes import ClassReport, class_report, fit_class_run
from .modeling._evidence import (
    CvAnova,
    JackKnife,
    PermutationTest,
    cv_anova,
    jack_knife,
    permutation_test,
    project_inputs,
)
from .modeling._unsupervised import fit_pca_run, plan_pca_set
from .modeling._service import _plan_calibration_set, fold_groups, roi_pixel_spectra
from .prediction import (
    PredictionProgressEvent,
    PredictionResult, make_dataset_record, predict_with_model, preflight_prediction,
)
from .preprocessing import PreprocessingRecipe
from .project import (
    ReferenceCorrection,
    DatasetRecord,
    FileLink,
    FitSpec,
    ModelRecord,
    PredictionRun,
    ProjectWorkspace,
    CalibrationSet,
    InputContract,
    TargetAssignment,
    TargetDefinition,
    TrainingROI,
    hydrate_project_store,
    transform_spectra_to_input_contract,
    validate_project_relationships,
)
from .project._models import MODEL_TYPE_NAMES, MODEL_TYPES, pixel_size
from .project._data_paths import (
    STORED,
    DataFileCandidate,
    data_file_candidates,
    file_change,
    file_stamp,
    relative_data_path,
    stored_path,
)
from .project._ids import new_id, now_iso
from .project._models import check_roi_role, sample_label
from .prediction._diagnostics import projection_of
from .prediction._service import _preprocess_chunk as preprocess_chunk
from .prediction._service import valid_rows
from .prediction._rois import (
    ModelPixels,
    RoiPrediction,
    RoiPredictionSummary,
    model_pixels,
    outside_model,
    pixel_classes,
    predict_rois,
    reference_values,
)
from .prediction._limits import ModelLimits, model_limits

logger = get_logger(__name__)

__all__ = ["DEFAULT_BLACK_LEVEL", "DEFAULT_WHITE_LEVEL", "Dataset", "GridCell", "Model",
           "Prediction", "Project", "StoredPrediction", "calibration_file_unit", "calibration_orientation",
           "check_data_file_location", "data_file_labels",
           "file_axis", "is_data_file_of",
           "make_reference_correction", "make_roi", "read_frames", "read_header",
           "recipe_for_fit", "recipe_id_for", "resolve_reference_correction", "resolve_dataset",
           "reference_levels_warning", "resolve_prediction_reference_correction",
           "resolve_calibration_set", "resolve_input_contract", "roi_grid", "signal_unit_problem",
           "training_input_contract", "training_input_contract_problem"]

# Re-exported: the default levels live in a light module (Preferences reads them).
from ._levels import DEFAULT_BLACK_LEVEL, DEFAULT_WHITE_LEVEL  # noqa: E402

# Loaders that can read a frame range or only the header instead of the whole cube.
_FRAME_FORMATS = ("eiff", "hdf5")
#: Formats whose header (shape, wavelengths, dtype) is read without the pixels.
_HEADER_FORMATS = ("eiff", "hdf5", "envi")


class ComputedFit(NamedTuple):
    """A fitted model that is not stored yet (:meth:`Project.compute_fit`)."""

    run: ModelRecord
    calibration_set: CalibrationSet
    input_contract: InputContract
    recipe: PreprocessingRecipe


class Project:
    """A project file and the workflow on it.

    Create one with :meth:`create` or :meth:`open`. Every object has a
    stable id, its only identity and what links the objects in the file.
    Names are labels and may repeat. For convenience, ROIs, targets and
    models can be addressed by name and datasets by file path; reproducible
    scripts pass the objects themselves or look them up by id
    (``project.roi(roi_id=...)``), because a renamed or reused name refers
    to another object.

    Examples
    --------
    >>> project = Project.create("tablets.h5")                       # doctest: +SKIP
    >>> scan = project.add_dataset("scan.eiff", dark="dark.eiff", white="white.eiff")
    >>> project.add_target("API content", unit="% w/w")
    >>> scan.add_roi("tablet 1", frames=(0, 4), rows=(0, 9), values={"API content": 1.0})
    >>> model = project.fit("API content", recipe=PreprocessingRecipe(snv=True),
    ...                     n_components=2)
    >>> model.metrics["rmsecv"]
    >>> model.predict("new_scan.eiff").map
    """

    def __init__(self, path: str | os.PathLike[str], *,
                 store_contents: dict[str, Any] | None = None) -> None:
        self.path = os.path.abspath(os.fspath(path))
        #: Where each dataset's data file was found this session (None: not found).
        self._found: dict[str, DataFileCandidate | None] = {}
        self._changed_files: dict[str, str] = {}
        #: Per model: its ``cv_outputs`` (per-ROI vectors), read once for the checks.
        #: A stored model never changes (retiring it removes per-pixel diagnostics
        #: only), so nothing invalidates an entry.
        self._cv_outputs: dict[str, dict[str, Any]] = {}
        #: Per model: the share of each band it explains (``Model.contributions``), read
        #: from the calibration spectra once.
        self._explained: dict[str, np.ndarray] = {}
        #: Per model: its limits (:attr:`Model.limits`), read once.
        self._limits: dict[str, ModelLimits] = {}
        #: The group ``result``, ``{}`` when the file has none; ``None``: not read yet.
        self._result: dict[str, Any] | None = None
        #: While :meth:`_writing_behind` runs: the queue that writes small edits to the file.
        self._write_behind: WriteQueue | None = None
        self._reload(store_contents)

    @contextmanager
    def _writing_behind(self, queue: WriteQueue) -> Iterator[Project]:
        """Within the block, small edits are validated and kept at once and written by
        ``queue`` (:func:`enginir._write_queue.write_queue` of this file) afterwards.

        For a window, whose edits must not wait for a slow drive: target values
        (:meth:`save_assignments`), sample labels, ROI roles, dataset labels and model
        names. Other writes are written at once, as outside the block. A failed write
        is reported to the queue's listeners, which read the project again
        (viewer-workspace-ui contract, Writes).
        """
        previous, self._write_behind = self._write_behind, queue
        try:
            yield self
        finally:
            self._write_behind = previous

    def _write(self, description: str, write: Callable[..., Any], *args: Any,
               **kwargs: Any) -> None:
        """Run a small edit's file write now, or hand it to the write-behind queue."""
        if self._write_behind is None:
            write(*args, **kwargs)
            return
        reason = _audit.current_reason()  # the queue writes in a thread of its own

        def write_later() -> None:
            with _audit.because(reason):
                write(*args, **kwargs)

        self._write_behind.submit(description, write_later)

    @staticmethod
    def because(reason: str) -> ContextManager[None]:
        """Within the block, every change is recorded in the audit trail with ``reason``.

        Give one when you change a target value that a model was fitted with, exclude an ROI,
        remove one that a model used or retire a model: here, or as their ``reason=``. The
        viewer insists on it; a script is only warned in the log.

        Examples
        --------
        >>> with project.because("assay repeated, sheet of 3 March"):        # doctest: +SKIP
        ...     project.set_value("tablet 7", "API content", 4.9)
        """
        return _audit.because(reason)

    @staticmethod
    def _reason_for(reason: str | None, change: str) -> str:
        """The reason given for ``change``, here or by :meth:`because`; ``""`` without one, with
        a warning (project-schema contract §8)."""
        text = " ".join(str(reason or "").split()) or _audit.current_reason()
        if not text:
            logger.warning("{} is recorded without a reason in the audit trail: give reason=, or "
                           "use project.because(...)", change)
        return text

    def _models_with_value(self, roi_id: str, target_id: str | None = None) -> list[str]:
        """The names of the models, retired ones too, fitted with this ROI (and target)."""
        ws = self.workspace
        sets = {calibration_set_id for calibration_set_id, calibration_set in ws.calibration_sets.items()
                if roi_id in calibration_set.roi_ids
                and target_id in (None, calibration_set.target_id)}
        return [self._model_name(run) for run in ws.models.values()
                if run.calibration_set_id in sets]

    @property
    def result(self) -> dict[str, Any] | None:
        """What a method run stored in this file, or ``None`` when it is no result of
        ``enginir run``.

        A dict with the status, the method, the limits and the table per ROI. Read once."""
        if self._result is None:
            self._result = store.load_result(self.path) or {}
        return self._result or None

    def audit_trail(self) -> list[AuditEntry]:
        """Every change of the project, oldest first: who, when, what, old and new value and
        the reason (project-schema contract §8). Read from the file on every call."""
        wait_for_queued_writes(self.path)
        return store.load_audit_trail(self.path)[0]

    def verify_audit_trail(self) -> str:
        """Why the audit trail does not hold together, ``""`` when it does.

        Finds entries that were changed, moved or removed one by one. It cannot find a trail
        that was written anew as a whole.
        """
        wait_for_queued_writes(self.path)
        return store.load_audit_trail(self.path)[1]

    @classmethod
    def create(cls, path: str | os.PathLike[str], *, overwrite: bool = False) -> Project:
        """Create an empty project file.

        An existing file at ``path`` raises :class:`FileExistsError` and is not
        changed; ``overwrite=True`` replaces it with everything in it.
        """
        store.create_project(path, overwrite=overwrite)
        return cls(path)

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> Project:
        """Open an existing project file and validate it completely."""
        return cls(path)

    def __repr__(self) -> str:
        ws = self.workspace
        return (f"Project({self.path!r}: {len(ws.datasets)} datasets, {len(ws.rois)} ROIs, "
                f"{len(ws.targets)} targets, {len(ws.models)} models, "
                f"{len(ws.predictions)} predictions)")

    # -- reading ---------------------------------------------------------------

    @property
    def datasets(self) -> dict[str, Dataset]:
        """Datasets by absolute file path."""
        return {ref.source_path: Dataset(self, ref) for ref in self.workspace.datasets.values()}

    @property
    def rois(self) -> dict[str, TrainingROI]:
        """ROIs by name; an error if names repeat (``workspace.rois`` is by id)."""
        return _by_name(self.workspace.rois.values(), "ROI", "roi_id")

    @property
    def targets(self) -> dict[str, TargetDefinition]:
        """Targets by name; an error if names repeat (``workspace.targets`` is by id)."""
        return _by_name(self.workspace.targets.values(), "target", "target_id")

    @property
    def models(self) -> dict[str, Model]:
        """Active models by name; an error if names repeat (``workspace.models`` is by
        id). Retired models are in :attr:`retired_models`."""
        runs = _by_name([run for run in self.workspace.models.values() if not run.retired_at],
                        "model", "model_id", key=self._model_name)
        return {name: Model(self, run) for name, run in runs.items()}

    @property
    def retired_models(self) -> dict[str, Model]:
        """Retired models by name (see :meth:`Model.retire`)."""
        runs = _by_name([run for run in self.workspace.models.values() if run.retired_at],
                        "model", "model_id", key=self._model_name)
        return {name: Model(self, run) for name, run in runs.items()}

    @property
    def predictions(self) -> dict[str, StoredPrediction]:
        """Predictions by id."""
        return {run_id: StoredPrediction(self, run)
                for run_id, run in self.workspace.predictions.items()}

    def roi(self, name: str | None = None, *, roi_id: str | None = None) -> TrainingROI:
        """Return the ROI called ``name``, or the ROI with ``roi_id``.

        A name several ROIs share is an error listing their ids; the id is
        the reproducible reference.
        """
        if _by_id_or_name(name, roi_id, "ROI"):
            return _with_id(self.workspace.rois, roi_id, "ROI")
        return _one_named(self.workspace.rois.values(), str(name), "ROI")

    def target(self, name: str | None = None, *,
               target_id: str | None = None) -> TargetDefinition:
        """Return the target called ``name``, or the target with ``target_id``."""
        if _by_id_or_name(name, target_id, "target"):
            return _with_id(self.workspace.targets, target_id, "target")
        return _one_named(self.workspace.targets.values(), str(name), "target")

    def model(self, name: str | None = None, *, model_id: str | None = None) -> Model:
        """Return the model called ``name``, or the one with ``model_id``; without either, the
        project's only active model (as in a file made by :meth:`copy_model`)."""
        if name is None and model_id is None:
            active = [run for run in self.workspace.models.values() if not run.retired_at]
            if len(active) != 1:
                log_and_raise("{} has {} active models; say which one: {}", self.path, len(active),
                              ", ".join(repr(self._model_name(run)) for run in active) or "none",
                              error=NotFoundError)
            return Model(self, active[0])
        if _by_id_or_name(name, model_id, "model"):
            return Model(self, _with_id(self.workspace.models, model_id, "model"))
        runs = [run for run in self.workspace.models.values()
                if self._model_name(run) == name]
        return Model(self, _only(runs, str(name), "model", id_field="model_id"))

    def dataset(self, path: str | os.PathLike[str] | None = None, *,
                dataset_id: str | None = None) -> Dataset:
        """Return the dataset registered for the file ``path``, or the one with ``dataset_id``."""
        if (path is None) == (dataset_id is None):
            log_and_raise("Give the dataset's path or its dataset_id, not both or neither",
                          error=TypeError)
        if dataset_id is not None:
            return Dataset(self, _with_id(self.workspace.datasets, dataset_id, "dataset"))
        ref = self._dataset_ref(os.path.abspath(os.fspath(str(path))))
        if ref is None:
            log_and_raise("No dataset is registered for {}", path, error=NotFoundError)
        return Dataset(self, ref)

    def _roi_of(self, roi: str | TrainingROI) -> TrainingROI:
        """``roi`` itself when it is an ROI of this project, else the ROI with that name."""
        if isinstance(roi, TrainingROI):
            return _with_id(self.workspace.rois, roi.roi_id, "ROI")
        return self.roi(roi)

    def _target_of(self, target: str | TargetDefinition) -> TargetDefinition:
        if isinstance(target, TargetDefinition):
            return _with_id(self.workspace.targets, target.target_id, "target")
        return self.target(target)

    # -- writing ---------------------------------------------------------------

    def add_dataset(
        self,
        path: str | os.PathLike[str],
        *,
        dark: str | os.PathLike[str] | np.ndarray | None = None,
        white: str | os.PathLike[str] | np.ndarray | None = None,
        unit: str | None = None,
        dark_frames: tuple[int, int] | None = None,
        white_frames: tuple[int, int] | None = None,
        references_from: str | os.PathLike[str] | None = None,
        black_level: float | None = None,
        white_level: float | None = None,
        wavelength_table: str | os.PathLike[str] | WavelengthTable | None = None,
        name: str | None = None,
        binning: int | None = None,
        flip_frames: bool | None = None,
        flip_rows: bool | None = None,
    ) -> Dataset:
        """Register a data file with its reference correction.

        Parameters
        ----------
        path:
            Spectra or image file in any format :func:`enginir.io.load_spectra`
            reads. A file that is already registered is checked against its
            registration and reused.
        dark, white:
            Reference spectra: files or arrays, ``(height, n_bands)``; cubes
            are averaged over frames. Without them, raw counts of a new file
            are corrected with the file's ``black_level`` and ``white_level``
            metadata, or :data:`DEFAULT_BLACK_LEVEL` and
            :data:`DEFAULT_WHITE_LEVEL`; a registered file keeps its active
            reference correction.
        unit:
            Signal to work with: ``"Absorbance"``, ``"Reflectance"`` or
            ``"DN"`` (raw counts). Floating-point files are taken as already
            corrected and in this unit. ``None`` is absorbance, or the unit of the
            active reference correction when a registered file is added without
            references or levels; another unit then keeps its references and levels.
        dark_frames, white_frames:
            Inclusive ``(first, last)`` frames to average into the dark or white
            reference: of the file given as ``dark`` or ``white``, or without one
            of this file, e.g. a white tile or shutter-closed frames scanned in
            the same image. A warning says when some of the frames do not show the
            reference in every camera row, e.g. the edges of a round standard.
        references_from:
            A registered data file whose dark and white references this file
            uses too (one reference set for a session). Its arrays are copied
            into this file's own reference correction. Not combined with the other
            reference arguments.
        black_level, white_level:
            Detector levels for raw counts corrected without references,
            instead of the file's metadata or the defaults. Not combined with
            references; ``white_level`` must exceed ``black_level``.
        wavelength_table:
            For a file that stores no wavelengths (band numbers only, e.g. a
            Kestreleye ``stream_hsi.h5``): a table's name, CSV path or
            :class:`~enginir.io.WavelengthTable` (:func:`enginir.io.wavelength_tables`).
            Its wavelengths, name and id are copied into the dataset; the
            table must have the file's band count. Without it such a file
            keeps band numbers (:meth:`Dataset.set_wavelengths` gives them
            later).
        name:
            The dataset's name ("Layer 7"), shown instead of its file name and
            used by ``{name}`` in ROI grid names; ``None`` keeps the current one
            (a new dataset has none), ``""`` removes it. The same as
            :meth:`Dataset.set_label` afterwards; stored as ``DatasetRecord.label``
            (``@label`` in the project file, the field's name since 1.6).
        binning:
            Average ``k x k`` blocks of frames and rows (``k`` in
            :data:`enginir.io.BINNING_FACTORS`) on every read of the file, before
            any reference correction; ROIs, references and models then work on
            the binned pixels. ``None`` keeps a registered file's binning (a new
            one gets none). Fixed when the file is added: a file has one binning
            in a project. Reference frames (``dark_frames``, ``white_frames``)
            stay frames of the file as stored.
        flip_frames, flip_rows:
            How the dataset is shown: frames running right to left, rows running
            bottom to top (both: turned 180°), so the image looks as the samples
            do to the operator. Display only: pixels, ROI bounds and every array
            stay in recorded order. ``None`` keeps a registered file's setting (a
            new one is not flipped); the same as :meth:`Dataset.set_orientation`
            afterwards.

        Returns
        -------
        Dataset

        Notes
        -----
        The dataset and its reference correction are validated completely before
        either is written. Re-registering a file with other references, levels or
        another unit makes that reference correction the active one; ROIs drawn before
        keep theirs. To go back from references to detector levels, give
        ``black_level`` and ``white_level``.
        """
        dataset, reference_correction, new_dataset, new_reference_correction = self._resolve_dataset(
            path, dark=dark, white=white, unit=unit, dark_frames=dark_frames,
            white_frames=white_frames, references_from=references_from,
            black_level=black_level, white_level=white_level, wavelength_table=wavelength_table,
            binning=binning)
        if name is not None and new_dataset:
            dataset = replace(dataset, label=str(name).strip())
        if new_dataset:
            dataset = replace(dataset, flip_frames=bool(flip_frames),
                              flip_rows=bool(flip_rows))
        self._write_dataset(dataset, reference_correction, new_dataset, new_reference_correction)
        added = Dataset(self, self.workspace.datasets[dataset.dataset_id])
        if name is not None and not new_dataset and added.record.label != str(name).strip():
            added.set_label(str(name))  # a registered dataset: its mutable name
        if not new_dataset and (flip_frames is not None or flip_rows is not None):
            frames = added.flip_frames if flip_frames is None else bool(flip_frames)
            rows = added.flip_rows if flip_rows is None else bool(flip_rows)
            if (frames, rows) != (added.flip_frames, added.flip_rows):
                added.set_orientation(flip_frames=frames, flip_rows=rows)
        return added

    def add_target(self, name: str, *, unit: str = "", classes: Sequence[str] | None = None,
                   missing_value_policy: str = "allowed") -> TargetDefinition:
        """Define a property to model, e.g. ``add_target("API content", unit="% w/w")``.

        With ``classes``, e.g. ``add_target("Supplier", classes=["A", "B"])``, its values are
        names, for a PLS-DA model. More can be added later (:meth:`add_class`).

        Parameters
        ----------
        name:
            Target name, new in the project.
        unit:
            Unit of the values, shown with every number.
        classes:
            The names a value can have; without them the values are numbers.
        missing_value_policy:
            ``"allowed"`` (default) or ``"forbidden_for_modeling"``, a note stored with the
            target. A fit leaves ROIs without a value out either way.
        """
        self._require_new_name(self.workspace.targets.values(), name, "target")
        target = TargetDefinition(target_id=new_id(), name=name, unit=unit,
                                  value_type="float" if classes is None else "class",
                                  classes=None if classes is None else list(classes),
                                  missing_value_policy=missing_value_policy,
                                  created_at=now_iso())
        self.save_target(target)
        return target

    def add_class(self, target: str | TargetDefinition, name: str) -> TargetDefinition:
        """Add a class to a class target. Classes are never renamed or removed: models and
        values refer to them by position."""
        target_ref = self._target_of(target)
        if not target_ref.is_class:
            log_and_raise("Target '{}' has numbers, not classes", target_ref.name)
        updated = replace(target_ref, classes=[*(target_ref.classes or []), str(name).strip()])
        store.save_target_classes(self.path, target_ref.target_id, updated.classes or [])
        self.workspace.targets[target_ref.target_id] = updated
        return updated

    def set_sample(self, roi: str | TrainingROI, label: str | None) -> None:
        """Set the sample label of ``roi`` (name or object); ``None`` or blank text removes it.

        ROIs with equal labels are one physical sample: with
        ``fit_spec={"folds": {"group_by": "sample"}}`` they are held out
        together. The label never changes the ROI itself.
        """
        self.save_roi_samples([(self._roi_of(roi).roi_id, label)])

    def set_role(self, roi: str | TrainingROI, role: str, *, reason: str | None = None) -> None:
        """Set the role of ``roi`` (name or object): ``"calibration"``, ``"prediction"`` or
        ``"excluded"``.

        A prediction ROI is a sample to predict (``model.predict_rois()``), an excluded
        one is left out of models and of the RMSEP; neither enters a calibration set,
        whatever target values it has. ``reason`` says why an ROI is excluded and is stored
        with it.
        """
        self.save_roi_roles([(self._roi_of(roi).roi_id, role)], reason=reason)

    def set_value(self, roi: str | TrainingROI, target: str | TargetDefinition,
                  value: float | str | None, *, reason: str | None = None) -> None:
        """Set (or replace) the reference value of ``target`` for ``roi``; ``None`` removes it.

        For a target with classes, ``value`` is the name of one.

        ``reason`` goes to the audit trail; give one when a model was fitted with the value.

        ``roi`` and ``target`` are names or the objects themselves
        (reproducible: e.g. ``project.roi(roi_id=...)``).
        """
        roi_ref, target_ref = self._roi_of(roi), self._target_of(target)
        if value is None:
            self.save_assignments([], remove=[(roi_ref.roi_id, target_ref.target_id)],
                                  reason=reason)
            return
        assignment = TargetAssignment(roi_id=roi_ref.roi_id, target_id=target_ref.target_id,
                                      value=_stored_value(target_ref, value),
                                      assigned_at=now_iso())
        self.save_assignments([assignment], reason=reason)

    def propose_bands(
        self,
        target: str | TargetDefinition,
        *,
        recipe: PreprocessingRecipe | Mapping[str, Any] | None = None,
        model: str = "PLS",
        n_intervals: int = 20,
        max_steps: int | None = None,
        fit_spec: FitSpec | Mapping[str, Any] | None = None,
        progress: Callable[[int, int], None] | None = None,
        cancel: Callable[[], bool] | None = None,
        unit: str | None = None,
        **hyperparameters: Any,
    ) -> BandProposal:
        """Propose band ranges for ``target`` by forward interval PLS, validated nested.

        The search runs on the recipe's axis after Savitzky-Golay (a band
        selection in ``recipe`` is ignored), split into ``n_intervals``
        intervals; each step adds the interval that lowers the RMSECV most
        and the search stops when the gain is within one standard error. The
        whole search is repeated inside every outer fold, so
        ``nested_rmsecv`` estimates the error of the procedure including the
        selection; compare it with ``all_bands_rmsecv``. Nothing is written
        to the project (``headless-workflow-contract_v3.md``, Band proposal).

        Parameters
        ----------
        target, recipe, model, unit, fit_spec, **hyperparameters:
            As for :meth:`fit`; the folds, fold groups, pixel subsample and
            component rule of ``fit_spec`` are used (no DModX exclusion).
            Without a number of components the rule chooses it.
        n_intervals:
            Number of contiguous intervals (2 to the band count).
        max_steps:
            Largest number of intervals to choose (default: all).
        progress, cancel:
            ``progress(done, total)`` after each candidate (``total`` is an
            upper bound); ``cancel()`` returning ``True`` stops with
            :class:`~enginir.errors.CancelledError`.

        Returns
        -------
        BandProposal
            ``ranges`` (for ``PreprocessingRecipe(bands_keep=...)``),
            ``steps``, ``intervals``, ``nested_rmsecv``, ``all_bands_rmsecv``
            and ``n_components``.

        Examples
        --------
        >>> proposal = project.propose_bands("API", recipe=PreprocessingRecipe(snv=True))
        ... # doctest: +SKIP
        >>> project.fit("API", recipe=PreprocessingRecipe(snv=True, bands_keep=proposal.ranges),
        ...             n_components=proposal.n_components)  # doctest: +SKIP
        """
        ws = self.workspace
        if fit_spec is not None and FitSpec.coerce(fit_spec).groups:
            log_and_raise("fit_spec folds/groups is written by the fit; leave it out and choose "
                          "folds/group_by instead")
        target_ref = self._target_of(target)
        recipe_obj = recipe_for_fit(recipe, ws.rois, ws.target_assignments,
                                    None if target_ref is None else target_ref.target_id)
        recipe_id = _recipe_id(recipe_obj)
        recipes = {**ws.recipes, recipe_id: recipe_obj.to_dict()}
        if target_ref is None:
            planned = plan_pca_set(rois=ws.rois, preprocessing_recipe_id=recipe_id)
            calibration_set = _existing(ws.calibration_sets.values(), planned, _same_calibration_set)
        else:
            calibration_set, _new = resolve_calibration_set(
                rois=ws.rois, target_assignments=ws.target_assignments,
                target_id=target_ref.target_id, recipe_id=recipe_id, calibration_sets=ws.calibration_sets,
                target_name=target_ref.name)
        domain = resolve_input_contract(self._training_input_contract(calibration_set, unit),
                                       ws.input_contracts)
        return propose_bands(
            project_path=self.path, calibration_set=calibration_set, datasets=ws.datasets,
            reference_corrections=ws.reference_corrections, rois=ws.rois,
            target_assignments=ws.target_assignments, recipes=recipes,
            input_contracts={**ws.input_contracts, domain.input_contract_id: domain},
            input_contract_id=domain.input_contract_id, model_type=model,
            hyperparameters=hyperparameters, n_intervals=n_intervals, max_steps=max_steps,
            fit_spec=fit_spec, progress=progress, cancel=cancel)

    def fit(
        self,
        target: str | TargetDefinition | None = None,
        *,
        recipe: PreprocessingRecipe | Mapping[str, Any] | None = None,
        model: str | None = None,
        name: str | None = None,
        cv: int | str | None = None,
        fit_spec: FitSpec | Mapping[str, Any] | None = None,
        unit: str | None = None,
        cancel: Callable[[], bool] | None = None,
        **hyperparameters: Any,
    ) -> Model:
        """Fit and cross-validate a model of ``target`` on every ROI with a value for it.

        Parameters
        ----------
        target:
            Target name, or the :class:`~enginir.project.TargetDefinition`.
        recipe:
            Preprocessing (default: none).
        model:
            ``"PLS"``, ``"PCR"`` or ``"O-PLS"`` for a target with numbers, ``"PLS-DA"``
            for one with classes, ``"PCA"`` without a target. ``None`` (default): PLS,
            PLS-DA or PCA, as the target calls for.
        name:
            Model name (default: e.g. ``"PLS 2 LV, SNV"``).
        cv:
            Cross-validation over ROIs, the short form of the fold rule:
            ``"auto"`` (default: 7 round-robin folds), a number of
            round-robin folds, or ``"logo"`` (leave one ROI out).
        fit_spec:
            Full control of the fit (:class:`~enginir.project.FitSpec` or a
            mapping with the keys of ``calibration-set-model-contract_v3.md``
            §7), e.g. ``{"pixels": {"per_roi": 50, "seed": 1}}`` or
            ``{"folds": {"group_by": "sample"}}`` (hold the ROIs of one sample
            out together, see :meth:`set_sample`); keys left out take their
            defaults. Not combined with ``cv`` when it sets the folds;
            ``folds/groups`` is written by the fit and refused here. The
            complete specification is stored with the model.
        unit:
            The signal the model works in: ``"Absorbance"``, ``"Reflectance"``
            or ``"DN"`` (raw counts, for data without reference correction).
            Default: the unit of the data's reference corrections. Reflectance
            and absorbance convert into each other (e.g. an absorbance model of
            reflectance files).
        cancel:
            Asked between the steps of the fit; ``True`` stops it with a
            :class:`~enginir.errors.CancelledError`, and nothing is stored.
        **hyperparameters:
            Estimator parameters: ``n_components`` (a number, or ``"auto"`` to choose it by a
            rule), ``x_scaling``, ``y_scaling``.

        Returns
        -------
        Model
            The stored model.
        """
        return self.save_fit(self.compute_fit(
            target, recipe=recipe, model=model, name=name, cv=cv, fit_spec=fit_spec, unit=unit,
            cancel=cancel, **hyperparameters))

    def compute_fit(
        self,
        target: str | TargetDefinition | None = None,
        *,
        recipe: PreprocessingRecipe | Mapping[str, Any] | None = None,
        model: str | None = None,
        name: str | None = None,
        cv: int | str | None = None,
        fit_spec: FitSpec | Mapping[str, Any] | None = None,
        unit: str | None = None,
        cancel: Callable[[], bool] | None = None,
        **hyperparameters: Any,
    ) -> ComputedFit:
        """Fit a model as :meth:`fit` does and store nothing; :meth:`save_fit` stores the result.

        ``target``, ``recipe``, ``model``, ``name``, ``cv``, ``fit_spec``, ``unit``, ``cancel`` and the
        ``hyperparameters`` are those of :meth:`fit`. A window can so compute in the background and
        write when it suits.
        """
        ws = self.workspace
        if fit_spec is not None and FitSpec.coerce(fit_spec).groups:
            log_and_raise("fit_spec folds/groups is written by the fit; leave it out and choose "
                          "folds/group_by instead")
        if fit_spec is not None and FitSpec.coerce(fit_spec).components_selected:
            log_and_raise("fit_spec components/selected is written by the fit; pass "
                          "n_components='auto' or a number instead")
        target_ref = None if target is None else self._target_of(target)
        model_type = self._fit_model_type(model, target_ref)
        recipe_obj = recipe_for_fit(recipe, ws.rois, ws.target_assignments,
                                    None if target_ref is None else target_ref.target_id)
        recipe_id, recipe_dict = _recipe_id(recipe_obj), recipe_obj.to_dict()
        if name is not None:
            self._require_new_name(ws.models.values(), name, "model", key=self._model_name)
        recipes = {**ws.recipes, recipe_id: recipe_dict}

        # The fit reads the spectra; the calibration set itself needs none.
        if target_ref is None:
            planned = plan_pca_set(rois=ws.rois, preprocessing_recipe_id=recipe_id)
            calibration_set = _existing(ws.calibration_sets.values(), planned, _same_calibration_set)
        else:
            calibration_set, _new = resolve_calibration_set(
                rois=ws.rois, target_assignments=ws.target_assignments,
                target_id=target_ref.target_id, recipe_id=recipe_id, calibration_sets=ws.calibration_sets,
                target_name=target_ref.name)
        domain = resolve_input_contract(self._training_input_contract(calibration_set, unit),
                                       ws.input_contracts)
        inputs: dict[str, Any] = dict(
            project_path=self.path, calibration_set=calibration_set, datasets=ws.datasets,
            reference_corrections=ws.reference_corrections, rois=ws.rois, recipes=recipes,
            input_contracts={**ws.input_contracts, domain.input_contract_id: domain},
            input_contract_id=domain.input_contract_id, hyperparameters=hyperparameters,
            fit_spec=fit_spec, cancel=cancel)
        if model_type == "PCA":
            run = fit_pca_run(**inputs)
        elif target_ref is not None and model_type == "PLS-DA":
            run = fit_class_run(classes=target_ref.classes or [], cv=cv,
                                target_assignments=ws.target_assignments, **inputs)
        else:
            run = fit_model(target_assignments=ws.target_assignments, model_type=model_type,
                                cv=cv, target_name="" if target_ref is None else target_ref.name,
                                **inputs).model_record
        run = replace(run, name=name or self.default_model_name(run, recipe_obj))
        return ComputedFit(run, calibration_set, domain, recipe_obj)

    @staticmethod
    def _fit_model_type(model: str | None, target: TargetDefinition | None) -> str:
        """The model type of a fit: the one asked for, or what the target calls for."""
        if target is None:
            wanted = "PCA"
        else:
            wanted = "PLS-DA" if target.is_class else "PLS"
        if model is None:
            return wanted
        text = str(model).strip().upper().replace("O-PLS", "OPLS").replace("PLSDA", "PLS-DA")
        if text not in MODEL_TYPES:
            log_and_raise("Unknown model type {!r}; use one of {}", model,
                          ", ".join(MODEL_TYPE_NAMES.values()), depth=2)
        if target is None and text != "PCA":
            log_and_raise("A {} model needs a target; only a PCA has none",
                          MODEL_TYPE_NAMES[text], depth=2)
        if target is not None and (text == "PCA" or target.is_class != (text == "PLS-DA")):
            log_and_raise("Target '{}' {}: fit {}, not {}", target.name,
                          "has classes" if target.is_class else "has numbers",
                          "PLS-DA" if target.is_class else "PLS, PCR or O-PLS (PCA without a "
                                                           "target)", MODEL_TYPE_NAMES[text],
                          depth=2)
        return text

    def save_fit(self, fitted: ComputedFit) -> Model:
        """Store a model of :meth:`compute_fit` with its calibration set, input contract and
        recipe, those the project does not have yet. Everything is validated before anything is
        written."""
        run, calibration_set, domain, recipe = fitted
        ws, recipe_id = self.workspace, calibration_set.preprocessing_recipe_id
        validate_project_relationships(
            datasets=ws.datasets, reference_corrections=ws.reference_corrections, rois=ws.rois,
            targets=ws.targets, target_assignments=ws.target_assignments.values(),
            recipes={**ws.recipes, recipe_id: recipe.to_dict()},
            input_contracts={domain.input_contract_id: domain},
            calibration_sets={calibration_set.calibration_set_id: calibration_set},
            models={run.model_id: run}, predictions={},
        )
        # In dependency order.
        if recipe_id not in ws.recipes:
            self.save_recipe(recipe_id, recipe)
        if calibration_set.calibration_set_id not in ws.calibration_sets:
            self.save_calibration_set(calibration_set)
        if domain.input_contract_id not in ws.input_contracts:
            self.save_input_contract(domain)
        self.save_model(run)
        logger.info("Fitted model '{}': {}", run.name, _summary(run.metrics))
        return Model(self, self.workspace.models[run.model_id])

    # -- typed objects (advanced) ----------------------------------------------
    #
    # Each method validates one complete object against the project, writes it
    # and rereads the project. The viewer stores everything through these.

    def save_dataset(self, dataset: DatasetRecord) -> None:
        """Store a dataset.

        A new dataset gets its ``relative_path`` to the project file here, so
        a moved project still finds it (attachment contract, Missing and
        moved files).
        """
        if dataset.dataset_id not in self.workspace.datasets and not dataset.relative_path:
            dataset = replace(dataset, relative_path=relative_data_path(self.path,
                                                                        dataset.source_path))
        store.save_dataset_record(self.path, dataset.dataset_id, dataset.to_dict())
        self.workspace.datasets[dataset.dataset_id] = dataset

    def save_reference_correction(self, reference_correction: ReferenceCorrection) -> None:
        """Store a reference correction of a stored dataset and make it the dataset's active one.

        The links to the files of a new one get their paths from this project's folder.
        """
        if reference_correction.reference_correction_id not in self.workspace.reference_corrections:
            reference_correction = replace(reference_correction, **{
                name: replace(link, relative_path=relative_data_path(self.path, link.path))
                for name in ("dark_ref_source", "white_ref_source")
                if (link := getattr(reference_correction, name)) is not None})
        store.save_reference_correction(self.path, reference_correction.dataset_id,
                                    reference_correction.reference_correction_id, reference_correction.to_dict())
        self.workspace.reference_corrections[reference_correction.reference_correction_id] = reference_correction
        self.workspace.active_reference_correction_ids[reference_correction.dataset_id] = reference_correction.reference_correction_id

    def save_target(self, target: TargetDefinition) -> None:
        """Store a target definition."""
        store.save_target_definition(self.path, target.target_id, target.to_dict())
        self.workspace.targets[target.target_id] = target

    def save_assignments(self, assignments: Sequence[TargetAssignment], *,
                         remove: Sequence[tuple[str, str]] = (),
                         reason: str | None = None) -> None:
        """Store several reference values and delete others (``remove``: ``(roi_id,
        target_id)`` pairs) in one write; all are validated before any is written.

        ``reason`` goes to the audit trail; give one when a model was fitted with a value."""
        assignments = list(assignments)
        removed = [(str(roi_id), str(target_id)) for roi_id, target_id in remove]
        if assignments:
            self._validate(target_assignments=assignments)
        reason = self._reason_for_values(
            [(a.roi_id, a.target_id, a.value) for a in assignments]
            + [(roi_id, target_id, None) for roi_id, target_id in removed], reason)
        with _audit.because(reason):
            self._write(_edits(len(assignments), "target value") if not removed else
                        f"{_edits(len(assignments), 'target value')} and "
                        f"{_edits(len(removed), 'removal')}",
                        store.save_target_assignments, self.path,
                        [(a.target_id, a.roi_id, a.to_dict()) for a in assignments],
                        removed=[(target_id, roi_id) for roi_id, target_id in removed])
        for assignment in assignments:
            self.workspace.target_assignments[(assignment.roi_id, assignment.target_id)] = \
                assignment
        for key in removed:
            self.workspace.target_assignments.pop(key, None)

    def value_change_needing_reason(self, changes: Iterable[tuple[str, str, float | None]]
                                    ) -> str | None:
        """The first change of ``(roi_id, target_id, value)`` that needs a reason, in words:
        another value (or none) where a model was fitted with the stored one."""
        for roi_id, target_id, value in changes:
            stored = self.workspace.target_assignments.get((roi_id, target_id))
            if stored is None or stored.value == value:
                continue
            models = self._models_with_value(roi_id, target_id)
            if models:
                roi, target = self.workspace.rois[roi_id], self.workspace.targets[target_id]
                return (f"Changing the value of '{target.name}' for ROI '{roi.name}', which "
                        f"model '{models[0]}' was fitted with,")
        return None

    def _reason_for_values(self, changes: Iterable[tuple[str, str, float | None]],
                           reason: str | None) -> str | None:
        change = self.value_change_needing_reason(changes)
        return reason if change is None else self._reason_for(reason, change)

    def removal_needing_reason(self, roi_id: str) -> str | None:
        """Why removing this ROI needs a reason, in words; ``None`` when no model used it."""
        models = self._models_with_value(roi_id)
        return f"Removing an ROI that model '{models[0]}' was fitted with" if models else None

    def save_roi(self, roi: TrainingROI, spectra: np.ndarray, *,
                 dark_ref_spectra: np.ndarray | None = None,
                 white_ref_spectra: np.ndarray | None = None) -> None:
        """Store an ROI of a stored dataset and reference correction with its spectra.

        A calibration ROI with pixels without data is refused (ROI/target contract).

        Parameters
        ----------
        roi:
            The ROI, e.g. from :func:`make_roi`.
        spectra:
            Its raw pixels ``(n_pixels, n_bands)``, as recorded.
        dark_ref_spectra, white_ref_spectra:
            The references of each sensor row, when its correction uses reference spectra.
        """
        self._validate(rois={roi.roi_id: roi}, target_assignments=[])
        self._check_pixels(roi, spectra)
        store.save_training_roi(self.path, roi.roi_id, roi.to_dict(), spectra,
                                dark_ref_spectra=dark_ref_spectra,
                                white_ref_spectra=white_ref_spectra)
        self.workspace.rois[roi.roi_id] = roi

    def _check_pixels(self, roi: TrainingROI, spectra: np.ndarray) -> None:
        """Refuse a calibration ROI with pixels without data, which a fit could not use."""
        if roi.role == "calibration":
            check_calibration_pixels(roi.name or roi.roi_id, np.asarray(spectra), ignore_value(
                self.workspace.datasets[roi.dataset_id].loader_metadata))

    def save_roi_roles(self, changes: Sequence[tuple[str, str]], *,
                      reason: str | None = None) -> None:
        """Set the roles of several stored ROIs (``(roi_id, role)``) in one write; all are
        checked before any is written. ``reason`` is stored with excluded ROIs. An ROI with pixels
        without data cannot become a calibration ROI; its pixels are read only when its file can have such pixels."""
        ws = self.workspace
        excluding = [roi_id for roi_id, role in changes if role == "excluded"]
        if excluding:
            reason = self._reason_for(reason, "Excluding an ROI")
        updated = {roi_id: replace(_with_id(ws.rois, roi_id, "ROI"), role=check_roi_role(role),
                                   excluded_reason=reason if role == "excluded" else None)
                   for roi_id, role in changes}
        for roi_id, roi in updated.items():
            if (roi.role == "calibration" and ws.rois[roi_id].role != "calibration"
                    and (ws.reference_corrections[roi.reference_correction_id].mode
                         == "already_corrected"
                         or ignore_value(ws.datasets[roi.dataset_id].loader_metadata) is not None)):
                self._check_pixels(roi, store.load_roi_spectra(self.path, roi.spectra_storage_key))
        with _audit.because(reason):
            self._write(_edits(len(updated), "ROI role"), store.save_roi_roles, self.path,
                        [(roi_id, roi.role) for roi_id, roi in updated.items()],
                        excluded_reason=reason or "" if excluding else "")
        self.workspace.rois.update(updated)

    def save_roi_samples(self, changes: Sequence[tuple[str, str | None]]) -> None:
        """Set (or remove) the sample labels of several stored ROIs (``(roi_id, label)``) in
        one write; all are checked before any is written."""
        updated = {roi_id: replace(_with_id(self.workspace.rois, roi_id, "ROI"),
                                   sample=sample_label(sample)) for roi_id, sample in changes}
        self._write(_edits(len(updated), "sample label"), store.save_roi_samples, self.path,
                    [(roi_id, roi.sample) for roi_id, roi in updated.items()])
        self.workspace.rois.update(updated)

    def save_rois(self, rois: Sequence[tuple[TrainingROI, np.ndarray, tuple[np.ndarray,
                                                                        np.ndarray] | None]],
                  assignments: Sequence[TargetAssignment] = (), *,
                  targets: Sequence[TargetDefinition] = ()) -> None:
        """Store several ROIs (with spectra and reference snapshots), their target values and
        new ``targets`` completely or not at all.

        Every ROI and assignment is validated before anything is written; ROI
        ids must be new and differ from each other. Names are labels and are
        not checked (headless-workflow contract, Names and ids). All of it is one
        write of the file; if it fails, the project stays as it was (ROI/target
        contract, ROI grid).
        """
        ws = self.workspace
        ids = [roi.roi_id for roi, _spectra, _refs in rois]
        repeated = sorted({roi_id for roi_id in ids if ids.count(roi_id) > 1 or roi_id in ws.rois})
        if repeated:
            log_and_raise("ROI ids already exist or repeat within the batch: {}", repeated)
        for target in targets:
            self._require_new_name(ws.targets.values(), target.name, "target")
        self._validate(rois={roi.roi_id: roi for roi, _spectra, _refs in rois},
                       targets={target.target_id: target for target in targets},
                       target_assignments=list(assignments))
        for roi, spectra, _refs in rois:  # all of them, before the first is written
            self._check_pixels(roi, spectra)
        store.save_batch(
            self.path, targets=[target.to_dict() for target in targets],
            rois=[(roi.to_dict(), spectra, refs) for roi, spectra, refs in rois],
            assignments=[(a.target_id, a.roi_id, a.to_dict()) for a in assignments])
        ws.targets.update({target.target_id: target for target in targets})
        ws.rois.update({roi.roi_id: roi for roi, _spectra, _refs in rois})
        ws.target_assignments.update({(a.roi_id, a.target_id): a for a in assignments})

    def save_recipe(self, recipe_id: str, recipe: PreprocessingRecipe | Mapping[str, Any]) -> None:
        """Store a preprocessing recipe under ``recipe_id``."""
        recipe_dict = _as_recipe(recipe).to_dict()
        store.save_preprocessing_recipe(self.path, recipe_id, recipe_dict)
        self.workspace.recipes[recipe_id] = recipe_dict

    def save_input_contract(self, input_contract: InputContract) -> None:
        """Store an input contract."""
        store.save_input_contract(self.path, input_contract.input_contract_id,
                                          input_contract.to_dict())
        self.workspace.input_contracts[input_contract.input_contract_id] = input_contract

    def save_calibration_set(self, calibration_set: CalibrationSet) -> None:
        """Store a calibration set; all its ROIs must exist."""
        ws = self.workspace
        # Strict for the new calibration set, stale calibration sets already stored are allowed.
        validate_project_relationships(
            datasets=ws.datasets, reference_corrections=ws.reference_corrections, rois=ws.rois,
            targets=ws.targets, target_assignments=ws.target_assignments.values(),
            recipes=ws.recipes, input_contracts=ws.input_contracts,
            calibration_sets={calibration_set.calibration_set_id: calibration_set}, models={}, predictions={})
        self._validate(calibration_sets={calibration_set.calibration_set_id: calibration_set})
        store.save_calibration_set(self.path, calibration_set.calibration_set_id, calibration_set.to_dict())
        self.workspace.calibration_sets[calibration_set.calibration_set_id] = calibration_set

    def save_model(self, model_record: ModelRecord) -> None:
        """Store a model of a calibration set whose ROIs all still exist."""
        self.require_current_calibration_set(model_record.calibration_set_id, action="store the model")
        self._validate(models={model_record.model_id: model_record})
        store.save_model(self.path, model_record.model_id, model_record.to_dict())
        # Artifact arrays stay on disk; they are read on demand.
        self.workspace.models[model_record.model_id] = replace(model_record, artifact_refs={})

    def save_prediction_run(self, prediction: PredictionRun) -> None:
        """Store a complete prediction run."""
        self._validate(predictions={prediction.prediction_run_id: prediction})
        store.save_prediction_run(self.path, prediction.prediction_run_id, prediction.to_dict())
        self.workspace.predictions[prediction.prediction_run_id] = replace(
            prediction, artifact_refs={key: value for key, value in prediction.artifact_refs.items()
                                       if key not in ("y_pred", "spatial_map")})

    def copy_model(self, model: str | Model, path: str | os.PathLike[str], *,
                   rois: bool = True) -> Model:
        """Copy a model and what it was made from into another project; return the copy.

        Copied, with their ids: the model, its calibration set, input contract,
        recipe and target, the datasets of the calibration set with the reference
        corrections its ROIs use and each dataset's active one, and with ``rois`` the
        calibration ROIs (pixels and reference snapshots) and their target values.
        Nothing else of this project. ``path`` is an existing project or a new file,
        created as a project.

        ``rois=False`` copies a model that only predicts, without the ROI pixels (most
        of a project's size): the target opens and predicts with it; refitting it there
        is refused, its calibration set naming ROIs the target does not have.

        Objects the target has already are reused when they are the same objects and
        refused otherwise (stable ids are immutable); everything is checked before
        anything is written. The groups are copied by HDF5 (compressed chunks as they
        are). A retired model is not copied: it no longer predicts.

        Parameters
        ----------
        model:
            The model, its name or its id.
        path:
            The target project file.
        rois:
            Copy the calibration ROIs and their target values (default).

        Returns
        -------
        Model
            The copied model, in the target project (read anew).
        """
        ws = self.workspace
        if isinstance(model, Model):
            run = model.record
        elif str(model) in ws.models:
            run = ws.models[str(model)]
        else:
            run = self.model(str(model)).record
        if run.retired_at:
            log_and_raise("Model '{}' is retired; a retired model is not copied (it does not "
                          "predict)", self._model_name(run))
        calibration_set = ws.calibration_sets[run.calibration_set_id]
        roi_ids = [roi_id for roi_id in calibration_set.roi_ids if roi_id in ws.rois] if rois else []
        corrections: dict[str, list[str]] = {
            dataset_id: [ws.active_reference_correction_ids[dataset_id]]
            for dataset_id in calibration_set.dataset_ids
            if dataset_id in ws.active_reference_correction_ids}
        for roi_id in roi_ids:
            roi = ws.rois[roi_id]
            corrections.setdefault(roi.dataset_id, []).append(roi.reference_correction_id)
        target = os.path.abspath(os.fspath(path))
        if not os.path.exists(target):
            store.create_project(target)
        relative = {dataset_id: relative_data_path(target, ws.datasets[dataset_id].source_path)
                    if os.path.isabs(ws.datasets[dataset_id].source_path) else ""
                    for dataset_id in calibration_set.dataset_ids}
        wait_for_queued_writes(self.path)  # this project's last small edits are in the file
        store.copy_project_objects(
            self.path, target,
            {"targets": [calibration_set.target_id] if calibration_set.target_id else [],
             "recipes": [calibration_set.preprocessing_recipe_id],
             "input_contracts": [run.input_contract_id],
             "datasets": list(calibration_set.dataset_ids), "rois": roi_ids,
             "calibration_sets": [calibration_set.calibration_set_id], "models": [run.model_id]},
            corrections=corrections,
            assignments=[(calibration_set.target_id, roi_id) for roi_id in roi_ids
                         if (roi_id, calibration_set.target_id) in ws.target_assignments],
            relative_paths=relative)
        logger.info("Model '{}' ({}) copied into {}{}", self._model_name(run), run.model_id,
                    target, "" if rois else " without its ROIs")
        return Project.open(target).model(model_id=run.model_id)

    def compact(self) -> tuple[int, int]:
        """Rewrite the project file without the space freed by deletions; return the
        sizes before and after.

        Retiring a model, removing a dataset or deleting ROIs frees space inside
        the file, which HDF5 only reuses; compacting gives it back. The content is
        unchanged (every group, array and attribute copied as stored).
        """
        return store.compact_project(self.path)

    def remove_dataset(self, dataset: str | os.PathLike[str] | Dataset) -> None:
        """Remove a dataset that nothing refers to, with its reference corrections.

        The data file on disk is never touched; the file can be added again,
        e.g. with other references or another binning. Refused, naming them,
        while ROIs, calibration sets or stored predictions refer to the
        dataset, so no model's record loses data. Nothing is written when it
        is refused.
        """
        ws = self.workspace
        dataset_id = (dataset if isinstance(dataset, Dataset) else self.dataset(dataset)).record.dataset_id
        record = _with_id(ws.datasets, dataset_id, "dataset")
        rois = sorted(roi.name for roi in ws.rois.values() if roi.dataset_id == dataset_id)
        sets = sorted(calibration_set_id for calibration_set_id, calibration_set in ws.calibration_sets.items()
                      if dataset_id in calibration_set.dataset_ids)
        predictions = sorted(run_id for run_id, run in ws.predictions.items()
                             if run.dataset_id == dataset_id)
        if rois or sets or predictions:
            reasons = [f"its ROIs {', '.join(rois)}" if rois else "",
                       f"calibration set(s) {', '.join(sets)}" if sets else "",
                       f"stored prediction(s) {', '.join(predictions)}" if predictions else ""]
            log_and_raise("Dataset {} is not removed: {} refer to it", record.source_path,
                          "; ".join(reason for reason in reasons if reason))
        store.remove_dataset(self.path, dataset_id)
        ws.datasets.pop(dataset_id)
        ws.active_reference_correction_ids.pop(dataset_id, None)
        for correction_id in [correction_id for correction_id, correction
                              in ws.reference_corrections.items()
                              if correction.dataset_id == dataset_id]:
            del ws.reference_corrections[correction_id]
        logger.info("Removed dataset '{}' ({}) from {}; the file is unchanged",
                    dataset_id, record.source_path, self.path)

    def remove_roi(self, roi: str | TrainingROI, *, reason: str | None = None) -> list[str]:
        """Delete an ROI and its reference values; return the calibration sets still listing it.

        Models of those calibration sets stay usable for prediction, but the
        calibration sets can no longer be refitted; give a ``reason`` then.
        Excluding it (:meth:`set_role`) keeps the models refittable.
        """
        roi_id = self._roi_of(roi).roi_id
        change = self.removal_needing_reason(roi_id)
        if change is not None:
            reason = self._reason_for(reason, change)
        affected = [calibration_set_id for calibration_set_id, calibration_set in self.workspace.calibration_sets.items()
                    if roi_id in calibration_set.roi_ids]
        with _audit.because(reason):
            store.remove_roi_from_project(self.path, roi_id)
        ws = self.workspace
        ws.rois.pop(roi_id, None)
        for key in [key for key in ws.target_assignments if key[0] == roi_id]:
            del ws.target_assignments[key]
        if affected:
            logger.warning("Deleted ROI '{}' is still listed by calibration set(s) {}; their "
                           "models remain usable for prediction, but they cannot be refitted",
                           roi_id, affected)
        return affected

    def export_roi_spectra(self, path: str | os.PathLike[str], *, unit: str | None = None,
                           recipe: PreprocessingRecipe | Mapping[str, Any] | None = None,
                           means: bool = False) -> dict[str, str]:
        """Write the spectra of all ROIs to a CSV file or an Excel workbook (``.xlsx``).

        One row per pixel, or with ``means`` one per ROI, after the ROI's id, its name
        and its data file. :func:`enginir.io.load_csv` reads both.

        Parameters
        ----------
        path:
            The file; its suffix chooses the format.
        unit:
            ``"Absorbance"``, ``"Reflectance"`` or ``"DN"`` (raw counts), every ROI
            corrected with its own references. ``None`` writes the values as stored:
            raw counts, or the values of an already corrected file.
        recipe:
            Preprocessing of the pixels; needs ``unit``. MSC and EMSC learn one
            reference from the mean spectra of the ROIs.
        means:
            Write the mean spectrum of each ROI instead of its pixels.

        Returns
        -------
        dict
            The reason for every ROI left out, by name, e.g. raw counts without
            references asked for absorbance.
        """
        from . import __version__

        ws = self.workspace
        rois = list(ws.rois.values())
        if not rois:
            log_and_raise("No ROIs defined yet.")
        axis, axis_unit = np.asarray(rois[0].wavelengths, dtype=np.float32), rois[0].wavelength_unit
        if not all(roi.axis.same_as(rois[0].axis) for roi in rois):
            log_and_raise("The ROIs have different wavelengths; an export needs the same "
                          "wavelength axis for all of them")
        prepared, skipped = _as_recipe(recipe).in_unit(axis_unit), dict[str, str]()
        if unit is None:
            if prepared != PreprocessingRecipe():
                log_and_raise("Preprocessing needs the signal to start from: give unit=")
            stored = store.load_roi_spectra_batch(self.path, [r.spectra_storage_key for r in rois])
            spectra = {roi.roi_id: np.asarray(stored[roi.spectra_storage_key], dtype=np.float64)
                       for roi in rois}
        else:
            spectra = dict(roi_pixel_spectra(
                self.path, rois, skipped, datasets=ws.datasets,
                reference_corrections=ws.reference_corrections, signal_unit=unit,
                recipe=prepared))
            axis = prepared.output_wavelengths(axis)
        if not spectra:
            log_and_raise("No ROI can be exported: {}", next(iter(skipped.values())))
        if means:
            spectra = {roi_id: pixels.mean(axis=0, dtype=np.float64, keepdims=True).astype(
                pixels.dtype) for roi_id, pixels in spectra.items()}
        labels = data_file_labels(ws.datasets)
        rows = [ws.rois[roi_id] for roi_id, pixels in spectra.items() for _ in range(len(pixels))]
        columns = {"roi_name": [roi.name for roi in rows],
                   "data_file": [labels[roi.dataset_id] for roi in rows]}
        if unit is not None:
            columns |= {"signal": [unit] * len(rows),
                        "preprocessing": [_recipe_label(prepared)] * len(rows)}
        notes = {"project_id": ws.project_meta.get("project_id", ""),
                 "enginir_version": __version__, "exported_at": now_iso(),
                 "signal": unit or "as stored", "preprocessing": _recipe_label(prepared),
                 "rows": "mean spectrum of each ROI" if means else "pixels"}
        excel = os.fspath(path).lower().endswith(".xlsx")
        (partial(save_xlsx, notes=notes) if excel else save_csv)(
            path, np.concatenate(list(spectra.values())), axis, x_units=axis_unit,
            sample_names=[roi.roi_id for roi in rows], columns=columns)
        return {ws.rois[roi_id].name: reason for roi_id, reason in skipped.items()}

    def import_values(self, path: str | os.PathLike[str], *, by: str | None = None,
                      match: str | None = None, dataset: str | bool | None = None,
                      values: Mapping[str, str | tuple[str, str]] | None = None,
                      sample: str | bool | None = None, sheet: str | int = 0,
                      table: ValueTable | None = None) -> ValueImport:
        """Match a table of target values (``.csv``, ``.xlsx``) with the ROIs; writes nothing.

        The result says what would change; its :meth:`~enginir.ValueImport.apply`
        writes that. An empty cell changes nothing. The ROI table exported by the viewer can
        be filled in and read back: only what was changed in it changes in the project.

        Parameters
        ----------
        path:
            The table: a header, then one row per ROI or sample. A title above it is
            passed over. Decimal commas are read.
        by:
            What a row names: ``"roi_id"``, ``"name"`` (of an ROI) or ``"sample"``
            (a sample label: all its ROIs get the value). By default ``"roi_id"`` when
            the table has such a column, else ``"name"``.
        match:
            Header of the column with these names. By default ``roi_id``, else ``ROI`` or
            ``Name``, else the first column.
        dataset:
            Header of a column with the dataset (its name, file name or path), which
            tells ROIs of the same name apart; by default ``Dataset`` when there is one,
            ``False`` for none.
        values:
            ``{header: target}`` of the columns to read: a target's name or id, or
            ``(name, unit)`` for a new target. By default every column named like a
            target, ``API`` or ``API (%)``.
        sample:
            Header of a column with sample labels to set, by default ``Sample``;
            ``False`` leaves the labels alone.
        sheet:
            Worksheet of an Excel file, by name or number.
        table:
            The table of ``path`` when it was read already; nothing is read then.

        Returns
        -------
        ValueImport

        Examples
        --------
        >>> found = project.import_values("lab.xlsx", match="Tablet",         # doctest: +SKIP
        ...                               values={"Assay": "API content"})
        >>> found.changes, found.several, found.unmatched
        >>> found.apply(several=True)   # replicates: every ROI of a name gets the value
        """
        return match_values(self, path, by=by, match=match, dataset=dataset, values=values,
                            sample=sample, sheet=sheet, table=table, write=self._write_import)

    def _write_import(self, found: ValueImport, changes: Sequence[ValueChange],
                      reason: str | None = None) -> int:
        """Store the chosen changes of a value import, with its new targets, in one write."""
        ws, now = self.workspace, now_iso()
        used = {change.header for change in changes}
        made: dict[str, TargetDefinition] = {}
        for header, target in found.targets.items():
            if isinstance(target, tuple) and header in used:
                self._require_new_name(ws.targets.values(), target[0], "target")
                made[header] = TargetDefinition(
                    target_id=new_id(), name=target[0], unit=target[1], value_type="float",
                    missing_value_policy="allowed", created_at=now)
        ids = {header: target if isinstance(target, str) else made[header].target_id
               for header, target in found.targets.items() if header in used}
        assignments = [TargetAssignment(roi_id=change.roi_id, target_id=ids[change.header],
                                        value=float(change.new), assigned_at=now)
                       for change in changes if change.header is not None]
        labelled = {change.roi_id: replace(_with_id(ws.rois, change.roi_id, "ROI"),
                                           sample=sample_label(change.new))
                    for change in changes if change.header is None}
        targets = {target.target_id: target for target in made.values()}
        self._validate(targets=targets, target_assignments=assignments)
        reason = self._reason_for_values([(a.roi_id, a.target_id, a.value)
                                          for a in assignments], reason)
        with _audit.because(reason):
            store.save_batch(
                self.path, targets=[target.to_dict() for target in targets.values()],
                assignments=[(a.target_id, a.roi_id, a.to_dict()) for a in assignments],
                samples=[(roi_id, roi.sample or "") for roi_id, roi in labelled.items()])
        ws.targets.update(targets)
        ws.target_assignments.update({(a.roi_id, a.target_id): a for a in assignments})
        ws.rois.update(labelled)
        return len(assignments) + len(labelled)

    def checks(self, *, files: bool = True, predict: bool = True) -> list[Check]:
        """What is done and what needs attention, per step of the workflow.

        One :class:`~enginir.Check` per item, in the order data,
        ROIs, values, model, predict: its severity (``ok``, ``info``,
        ``attention``, ``blocking``), a sentence, the ROIs, datasets, target
        or model it refers to and, where one exists, the
        :class:`~enginir.Fix` that resolves it. Nothing is
        changed. ``files=False`` skips looking for the dataset files;
        ``predict=False`` skips predicting the prediction ROIs, which
        ``predict.rois_outside`` needs (the first call per model and ROI
        predicts, later ones use a cache) (headless-workflow contract, Guidance).
        """
        return project_checks(self, files=files, predict=predict)

    def compare_models(self, models: Sequence[str | Model]) -> ModelComparison:
        """Two to five models of one target side by side, from what they store.

        For each its RMSECV by components, scaled coefficients and the target values with
        their cross-validated predictions per ROI. ``notes`` say when the models have
        different ROIs, values or folds. Nothing is ranked, no spectra are read.

        Parameters
        ----------
        models:
            Names or objects. Models of different targets are refused.

        Returns
        -------
        ModelComparison
        """
        return compare_models([model if isinstance(model, Model) else self.model(model)
                               for model in models])

    def missing_rois(self, calibration_set_id: str) -> list[str]:
        """Ids of deleted ROIs a calibration set still lists."""
        calibration_set = self.workspace.calibration_sets.get(calibration_set_id)
        return [] if calibration_set is None else [roi_id for roi_id in calibration_set.roi_ids
                                              if roi_id not in self.workspace.rois]

    def require_current_calibration_set(self, calibration_set_id: str, *, action: str) -> None:
        """Refuse ``action`` on a calibration set that lists deleted ROIs."""
        missing = self.missing_rois(calibration_set_id)
        if missing:
            log_and_raise("Cannot {}: calibration set '{}' lists deleted ROI(s) {}; its models "
                          "remain usable for prediction, but it cannot be altered or refit "
                          "until recreated", action, calibration_set_id, missing, depth=2)

    def _validate(self, **objects: Any) -> None:
        """Check the references of ``objects`` together with everything stored."""
        ws = self.workspace
        graph: dict[str, Any] = dict(
            datasets=ws.datasets, reference_corrections=ws.reference_corrections, rois=ws.rois,
            targets=ws.targets, target_assignments=ws.target_assignments.values(),
            active_reference_correction_ids=ws.active_reference_correction_ids, recipes=ws.recipes,
            input_contracts=ws.input_contracts, calibration_sets=ws.calibration_sets,
            models=ws.models, predictions=ws.predictions,
            allow_stale_calibration_set_rois=True)
        for key, value in objects.items():
            if key in ("target_assignments",):
                # A new value of a (roi, target) pair replaces the stored one: updating
                # a value is the documented editing model (roi-target contract).
                merged = dict(ws.target_assignments)
                merged.update({(a.roi_id, a.target_id): a for a in value})
                graph[key] = list(merged.values())
            elif isinstance(value, dict) and key != "active_reference_correction_ids":
                graph[key] = {**graph[key], **value}
            else:
                graph[key] = value
        validate_project_relationships(**graph)

    # -- internals -------------------------------------------------------------

    def reload(self) -> None:
        """Read the project file again, e.g. after another program wrote to it."""
        self._reload()

    def update_from(self, other: Project) -> None:
        """Take the objects of ``other``, a :class:`Project` of this process on the same file,
        after it wrote, without reading the file.

        Stored objects never change in place (a save replaces them), so the
        objects are shared and only the collections are copied. On a network drive
        this saves a whole read of the project (about 10 s for 70 MB).
        """
        if os.path.normcase(os.path.abspath(other.path)) != \
                os.path.normcase(os.path.abspath(self.path)):
            log_and_raise("Cannot take the objects of {} into {}", other.path, self.path)
        source = other.workspace
        before = self.workspace.datasets
        self.workspace = ProjectWorkspace(**{
            field.name: dict(getattr(source, field.name)) for field in fields(ProjectWorkspace)})
        self._forget_moved_files(before)

    def _reload(self, store_contents: dict[str, Any] | None = None) -> None:
        if store_contents is None:
            store_contents = store.load_project_store(self.path)
        before = self.workspace.datasets if hasattr(self, "workspace") else {}
        self.workspace = hydrate_project_store(store_contents, allow_stale_calibration_set_rois=True)
        self._forget_moved_files(before)
        for ref in self.workspace.datasets.values():
            if ref.wavelength_table:
                hdf5_io.note_wavelength_table(_native_path(stored_path(ref.source_path)))

    def _forget_moved_files(self, before: Mapping[str, DatasetRecord]) -> None:
        """Drop the data files found this session for datasets whose stored paths changed
        (another handle used Locate) or that are gone; the others stay found, unchecked."""
        for dataset_id in list(self._found):
            old, new = before.get(dataset_id), self.workspace.datasets.get(dataset_id)
            if old is None or new is None or (old.source_path, old.relative_path) \
                    != (new.source_path, new.relative_path):
                del self._found[dataset_id]

    def _dataset_ref(self, abs_path: str) -> DatasetRecord | None:
        return next((ref for ref in self.workspace.datasets.values()
                     if is_data_file_of(self.path, ref, abs_path)), None)

    def _registered_file_mismatch(self, ref: DatasetRecord, abs_path: str) -> str | None:
        """Why the file at ``abs_path``, one of ``ref``'s candidate paths, is not its data file.

        At the stored ``source_path`` the header is compared; at any other candidate path
        (next to the project, the mapped drive) also the pixels of the dataset's smallest
        ROI, as :meth:`find_data_file` accepts a moved file (attachment contract, Missing
        and moved files): another scan of the same name and shape is not the dataset.
        """
        found = self._found.get(ref.dataset_id)
        if _same_path(ref.source_path, abs_path) or (
                found is not None and _same_path(found.path, abs_path)):
            return _header_mismatch(ref, abs_path)
        rois = [roi for roi in self.workspace.rois.values() if roi.dataset_id == ref.dataset_id]
        smallest = [min(rois, key=lambda roi: (roi.n_pixels, roi.roi_id))] if rois else []
        return _data_file_mismatch(self.path, ref, smallest, abs_path)

    def find_data_file(self, dataset_id: str) -> DataFileCandidate | None:
        """Where the data file of a dataset is this session, and how it was found; or ``None``.

        Tried in order: ``relative_path`` next to the project file, the stored
        ``source_path``, the stored path mapped between a Windows drive and
        its WSL mount. The stored path is used as it is; any other candidate
        must pass :func:`check_data_file_location` on the dataset's smallest
        ROI. The answer is kept for the session; nothing is written
        (attachment contract, Missing and moved files).
        """
        if dataset_id in self._found:
            return self._found[dataset_id]
        ref = self.workspace.datasets.get(dataset_id)
        if ref is None:
            log_and_raise("Unknown dataset '{}'", dataset_id, error=NotFoundError)
        rois = [roi for roi in self.workspace.rois.values() if roi.dataset_id == dataset_id]
        smallest = [min(rois, key=lambda roi: (roi.n_pixels, roi.roi_id))] if rois else []
        stored = stored_path(ref.source_path)
        found = None
        for candidate in data_file_candidates(self.path, ref.source_path, ref.relative_path):
            if not os.path.isfile(candidate.path):
                continue
            if _same_path(candidate.path, str(stored)):
                found = DataFileCandidate(candidate.path, STORED)
                break
            mismatch = _data_file_mismatch(self.path, ref, smallest, candidate.path)
            if mismatch is None:
                found = candidate
                logger.info("File of dataset '{}' found {}: {} (stored: {})", dataset_id,
                            candidate.how, candidate.path, ref.source_path)
                break
            logger.warning("{} is not the file of dataset '{}': {}", candidate.path,
                           dataset_id, mismatch)
        if found is None:
            logger.info("File of dataset '{}' not found (stored: {})", dataset_id,
                        ref.source_path)
        if found is not None and ref.wavelength_table:
            hdf5_io.note_wavelength_table(found.path)  # read without a "no wavelengths" warning
        self._found[dataset_id] = found
        self._changed_files.pop(dataset_id, None)
        if found is not None and (change := file_change(found.path, ref.source_size_bytes,
                                                        ref.source_modified_at)):
            self._changed_files[dataset_id] = change
            logger.warning("The file {} is not as it was when dataset '{}' was added: {}",
                           found.path, dataset_id, change)
        return found

    def data_file_change(self, dataset_id: str) -> str:
        """How a dataset's data file differs from the one that was added, by size and
        modification time; ``""`` when it does not, is not found or was not recorded.
        Asked once per session."""
        self.find_data_file(dataset_id)
        return self._changed_files.get(dataset_id, "")

    def data_file(self, dataset_id: str) -> str | None:
        """The path of a dataset's data file this session (:meth:`find_data_file`), or ``None``."""
        found = self.find_data_file(dataset_id)
        return None if found is None else found.path

    def _resolve_dataset(self, path, *, dark, white, unit, dark_frames=None, white_frames=None,
                         references_from=None, black_level=None, white_level=None,
                         wavelength_table=None, binning=None, model_axis=None,
                         corrected_unit: str | Callable[[], str] | None = None):
        """Return ``(dataset, reference_correction, dataset_is_new, reference_correction_is_new)``, writing nothing.

        ``model_axis`` (a :class:`~enginir.io.WavelengthTable` of a model's axis): a file
        that stores band numbers only gets it when no ``wavelength_table`` is given and
        the band counts match. ``corrected_unit`` is what an already corrected
        (floating-point) file holds, instead of ``unit``: a unit, or a callable asked
        only for such a file; a unit given for raw counts is refused.
        """
        ws = self.workspace
        levels_given = black_level is not None or white_level is not None
        _refuse_levels_with_references(
            dark=dark, white=white, dark_frames=dark_frames, white_frames=white_frames,
            references_from=references_from, black_level=black_level, white_level=white_level)
        abs_path = _native_path(path)
        registered = self._dataset_ref(abs_path)
        if binning is None:
            k = 1 if registered is None else registered.binning
        else:
            k = check_binning(binning)
            if registered is not None and registered.binning != k:
                log_and_raise("{} is registered with binning {}; a file has one binning in a "
                              "project (asked for {})", abs_path, registered.binning, k)
        if wavelength_table is not None or model_axis is not None:
            hdf5_io.note_wavelength_table(abs_path)  # its band numbers are expected
        data = read_header(abs_path, k)
        if corrected_unit is not None:
            if np.dtype(data.X.dtype).kind == "f":
                unit = corrected_unit() if callable(corrected_unit) else corrected_unit
            elif not callable(corrected_unit):
                _refuse_unit_of_counts(abs_path)
        _refuse_unused_references(abs_path, data, unit, dark=dark, white=white,
                                  dark_frames=dark_frames, white_frames=white_frames,
                                  references_from=references_from, black_level=black_level,
                                  white_level=white_level)
        table = None
        if wavelength_table is not None:
            table = _table_for_file(wavelength_table, data, abs_path)
        elif model_axis is not None and registered is None and _stores_band_numbers(data) \
                and int(data.cube_shape[-1]) == model_axis.n_bands:
            table = model_axis
        named_in_file = unit_in_file(data.meta)
        if table is not None:
            data = data._replace(wavelengths=table.wavelengths.astype(np.float64),
                                 meta={**data.meta, "x_units": "nm"})
        dataset, new_dataset = resolve_dataset(ws.datasets, path, data, project_path=self.path)
        if new_dataset and k > 1:
            dataset = replace(dataset, binning=k)
        if table is not None:
            if new_dataset:
                dataset = replace(dataset, wavelength_table=table.name,
                                  wavelength_table_id=table.table_id,
                                  wavelength_unit_in_file=named_in_file)
                hdf5_io.note_wavelength_table(abs_path)
                logger.info("{} gets the wavelengths of table '{}' ({})", abs_path, table.name,
                            table.table_id)
            elif dataset.wavelength_table_id != table.table_id:
                log_and_raise("{} is registered with {}; give a registered dataset a table with "
                              "Dataset.set_wavelengths", abs_path,
                              f"the table '{dataset.wavelength_table}'" if dataset.wavelength_table
                              else "band numbers" if dataset.wavelength_unit == "band_index"
                              else "its own wavelengths")
        if new_dataset:
            _refuse_unscaled_reflectance(abs_path, data)
        # A registered dataset keeps the levels its file gave when it was added: engiNIR
        # before 1.9.7 did not read the scale factor of an ENVI file.
        file_levels = data.meta if new_dataset else dataset.loader_metadata
        kept = None
        if not levels_given and all(value is None for value in (
                dark, white, dark_frames, white_frames, references_from)):
            # Nothing said about the references of a registered file: its active ones stay.
            kept = ws.reference_corrections.get(
                ws.active_reference_correction_ids.get(dataset.dataset_id, ""))
            if kept is not None and unit in (None, kept.output_signal_unit):
                return dataset, kept, new_dataset, False
        unit = "Absorbance" if unit is None else unit
        sensor = dataset.cube_shape[1:]
        if kept is not None:  # in another unit
            references = ((kept.dark_ref_data, kept.dark_ref_source),
                          (kept.white_ref_data, kept.white_ref_source))
            black_level, white_level = kept.black_level, kept.white_level
        elif references_from is not None:
            if any(value is not None for value in (dark, white, dark_frames, white_frames)):
                log_and_raise("references_from takes both references from another dataset; "
                              "do not combine it with dark, white or reference frames")
            references = self._references_of(references_from, sensor, k)
        else:
            # Reference frames are frames of the file as stored, binned over the rows only:
            # binned frames would mix a dark frame with the sample frames beside it.
            raw_frames = dataset.cube_shape[0] if k == 1 else read_header(abs_path).cube_shape[0]
            read = [self._one_reference(abs_path, file, frames, sensor, raw_frames, label, k)
                    for file, frames, label in ((dark, dark_frames, "dark"),
                                                (white, white_frames, "white"))]
            for warning in reference_frame_warnings(read[0].rows, read[1].rows):
                logger.warning("{}: {}", abs_path, warning)
            references = tuple((reference.data, reference.source) for reference in read)
        (dark_ref, dark_source), (white_ref, white_source) = references
        candidate = make_reference_correction(
            dataset, unit=unit, already_corrected=np.dtype(data.X.dtype).kind == "f",
            dark=dark_ref, white=white_ref, dark_source=dark_source, white_source=white_source,
            black_level=file_levels.get("black_level") if black_level is None else black_level,
            white_level=file_levels.get("white_level") if white_level is None else white_level)
        _check_levels(candidate)
        reference_correction, new_reference_correction = resolve_reference_correction(dataset, ws.reference_corrections, candidate)
        return dataset, reference_correction, new_dataset, new_reference_correction

    @staticmethod
    def _one_reference(abs_path, file, frames, sensor, n_frames, label, binning=1, *, own=None):
        """The dark or white reference from ``file``, from ``frames`` of it, or from
        ``frames`` of the data file ``abs_path`` (frames as stored, ``n_frames`` of them), or
        of the cube ``own`` in memory."""
        if frames is None:
            if file is None:
                return _ReadReference()
            raw = file if isinstance(file, np.ndarray) else load_spectra(file).X
            return _ReadReference(_reference(raw, sensor, label, binning), _source(file),
                                  (row_means(raw), 0))
        if isinstance(file, np.ndarray):
            log_and_raise("The {} reference is an array; {}_frames choose frames of a file",
                          label, label, depth=2)
        path = abs_path
        if file is not None:
            path = os.path.abspath(os.fspath(file))
            n_frames = read_header(path).cube_shape[0]
        first, last = _frame_range(frames, n_frames, label)
        if own is not None and file is None:
            raw = own[first:last + 1]
            return _ReadReference(_reference(raw, sensor, label, binning), None,
                                  (row_means(raw), first))
        raw = read_frames(path, first, last)
        return _ReadReference(_reference(raw, sensor, label, binning),
                              _file_link(path, first_frame=first, last_frame=last),
                              (row_means(raw), first))

    def _references_of(self, path, sensor, binning=1):
        """The dark and white references of another registered data file, with their sources."""
        shared = self.dataset(path)
        source, reference_correction = shared.record, shared.reference_correction
        if source.binning != binning:
            log_and_raise("{} is binned {}, this file {}: their references do not fit",
                          source.source_path, source.binning, binning, depth=2)
        if reference_correction.dark_ref_data is None or reference_correction.white_ref_data is None:
            log_and_raise("{} has no dark and white reference spectra to share",
                          source.source_path, depth=2)
        origin = FileLink(source.source_path, note="references")
        return ((_reference(reference_correction.dark_ref_data, sensor, "dark"),
                 reference_correction.dark_ref_source or origin),
                (_reference(reference_correction.white_ref_data, sensor, "white"),
                 reference_correction.white_ref_source or origin))

    def _write_dataset(self, dataset, reference_correction, new_dataset, new_reference_correction) -> None:
        if new_dataset:
            self.save_dataset(dataset)
        if new_reference_correction or (self.workspace.active_reference_correction_ids.get(dataset.dataset_id)
                               != reference_correction.reference_correction_id):
            self.save_reference_correction(reference_correction)

    def _training_input_contract(self, calibration_set: CalibrationSet,
                                unit: str | None = None) -> InputContract:
        """The one input contract of all calibration ROIs (:func:`training_input_contract`)."""
        ws = self.workspace
        return training_input_contract(calibration_set, ws.rois, ws.datasets, ws.reference_corrections,
                                      unit)

    def _model_name(self, run: ModelRecord) -> str:
        if run.name:
            return run.name
        return _model_size_label(run.model_type, run.hyperparameters.get("n_components"))

    def default_model_name(self, model_record: ModelRecord,
                           recipe: PreprocessingRecipe | None = None) -> str:
        """A free name such as ``"PLS 2 LV, SNV"`` for a model of a stored calibration set.

        ``model_record`` is the model to name, ``recipe`` its preprocessing (default: that of its
        calibration set). A number is added when the name is taken.
        """
        if recipe is None:
            ws = self.workspace
            recipe = PreprocessingRecipe.from_dict(
                ws.recipes[ws.calibration_sets[model_record.calibration_set_id].preprocessing_recipe_id])
        size = _model_size_label(model_record.model_type, model_record.hyperparameters.get("n_components"))
        base = f"{size}, {_recipe_label(recipe)}"
        taken = {self._model_name(run) for run in self.workspace.models.values()}
        name, index = base, 2
        while name in taken:
            name, index = f"{base} ({index})", index + 1
        return name

    @staticmethod
    def _require_new_name(objects, name: str, kind: str, key=lambda obj: obj.name) -> None:
        if not isinstance(name, str) or not name.strip():
            log_and_raise("A {} name must be a non-empty string, got {!r}", kind, name, depth=2)
        name = name.strip()  # as the objects store it (" API " is "API")
        if any(key(obj) == name for obj in objects):
            log_and_raise("A {} called '{}' already exists", kind, name, depth=2)


class Dataset:
    """A registered data file with its active reference correction."""

    def __init__(self, project: Project, record: DatasetRecord) -> None:
        self.project = project
        self.record = record

    def __repr__(self) -> str:
        return f"Dataset({self.path!r}, shape={self.record.cube_shape}, {self.reference_correction.mode})"

    @property
    def path(self) -> str:
        """Where the data file is this session (:meth:`Project.data_file`), else the stored path."""
        return self.project.data_file(self.record.dataset_id) or self.record.source_path

    @property
    def reference_correction(self) -> ReferenceCorrection:
        """The reference correction new ROIs of this dataset are recorded with."""
        ws = self.project.workspace
        return ws.reference_corrections[ws.active_reference_correction_ids[self.record.dataset_id]]

    @property
    def rois(self) -> dict[str, TrainingROI]:
        """The ROIs of this dataset by name; an error if names repeat."""
        return _by_name([roi for roi in self.project.workspace.rois.values()
                         if roi.dataset_id == self.record.dataset_id], "ROI", "roi_id")

    def add_roi(self, name: str, *, frames: tuple[int, int], rows: tuple[int, int],
                values: Mapping[str, float | str] | None = None,
                role: str = "calibration") -> TrainingROI:
        """Store the pixels ``frames`` x ``rows`` as an ROI with its reference values.

        Parameters
        ----------
        name:
            ROI name. This function refuses a name the project already has,
            so a script can find the ROI by it again; ROIs stored otherwise
            (e.g. by the viewer) may repeat names.
        frames, rows:
            Inclusive ``(first, last)`` index ranges.
        values:
            Reference values ``{target name: value}``.
        role:
            ``"calibration"`` (default) or ``"prediction"``: a sample to
            predict (``model.predict_rois()``), never in a calibration set.

        Returns
        -------
        TrainingROI
        """
        project, ws = self.project, self.project.workspace
        project._require_new_name(ws.rois.values(), name, "ROI")
        targets = {target_name: project.target(target_name) for target_name in values or {}}
        n_frames = self.record.cube_shape[0]
        first, last = _index_range(frames, n_frames, "frames")
        roi, spectra, refs = make_roi(self.record, self.reference_correction, name=name,
                                      frames=(first, last), rows=rows,
                                      pixels=read_frames(self.path, first, last,
                                                         self.record.binning), role=role)
        created_at = roi.created_at
        assignments = [TargetAssignment(roi_id=roi.roi_id, target_id=target.target_id,
                                        value=_stored_value(target, values[target_name]),
                                        assigned_at=created_at)
                       for target_name, target in targets.items()] if values else []
        validate_project_relationships(
            datasets=ws.datasets, reference_corrections=ws.reference_corrections, rois={roi.roi_id: roi},
            targets=ws.targets, target_assignments=assignments, recipes={}, input_contracts={},
            calibration_sets={}, models={}, predictions={})

        project.save_rois([(roi, spectra, refs)], assignments)
        return roi

    def locate(self, path: str | os.PathLike[str]) -> Dataset:
        """Record that this data file now lives at ``path`` (it was moved or renamed).

        The file must be this data file: same format, shape, modality and
        wavelengths, and for every ROI its pixels at the ROI's bounds equal
        the stored raw pixels (:func:`check_data_file_location`). Only
        ``source_path`` changes; nothing is written if the check fails.

        Returns
        -------
        Dataset
            This dataset at its new location.
        """
        project, ws = self.project, self.project.workspace
        abs_path = _native_path(path)
        other = project._dataset_ref(abs_path)
        if other is not None and other.dataset_id != self.record.dataset_id:
            log_and_raise("{} is already registered as another dataset of the project",
                          abs_path)
        rois = [roi for roi in ws.rois.values() if roi.dataset_id == self.record.dataset_id]
        check_data_file_location(project.path, self.record, rois, abs_path)
        relative = relative_data_path(project.path, abs_path)
        size, modified_at = file_stamp(abs_path)
        store.relocate_dataset(project.path, self.record.dataset_id, abs_path, relative,
                                   size_bytes=size, modified_at=modified_at)
        self.record = replace(self.record, source_path=abs_path, relative_path=relative,
                              source_size_bytes=size, source_modified_at=modified_at)
        ws.datasets[self.record.dataset_id] = self.record
        project._found[self.record.dataset_id] = DataFileCandidate(abs_path, STORED)
        project._changed_files.pop(self.record.dataset_id, None)
        return self

    def set_label(self, label: str) -> Dataset:
        """Give the dataset a short display name ("Layer 7"); ``""`` shows the file name.

        A label is a mutable name like every name in a project; the dataset
        is identified by its id (project-schema contract §5).
        """
        project, ws = self.project, self.project.workspace
        label = str(label).strip()
        project._write(f"The dataset name '{label}'" if label else "A dataset name's removal",
                       store.save_dataset_label,
                       project.path, self.record.dataset_id, label)
        self.record = replace(self.record, label=label)
        ws.datasets[self.record.dataset_id] = self.record
        return self

    @property
    def flip_frames(self) -> bool:
        """Whether the dataset is shown with its frames running right to left."""
        return self.record.flip_frames

    @property
    def flip_rows(self) -> bool:
        """Whether the dataset is shown with its rows running bottom to top."""
        return self.record.flip_rows

    def set_orientation(self, *, flip_frames: bool, flip_rows: bool) -> Dataset:
        """Set how the dataset is shown, so its image looks as the samples do.

        ``flip_frames`` shows the frames right to left (mirrored left/right),
        ``flip_rows`` the rows bottom to top (mirrored top/bottom); both turn
        the image 180°. Display data like a name (project-schema contract §5):
        pixels, ROI bounds, models and every array stay in recorded order, so
        changing it changes nothing else.
        """
        for flag, value in (("flip_frames", flip_frames), ("flip_rows", flip_rows)):
            if not isinstance(value, (bool, np.bool_)):
                log_and_raise("{} must be True or False, got {!r}", flag, value)
        project, ws = self.project, self.project.workspace
        project._write("The dataset's orientation", store.save_dataset_orientation,
                       project.path, self.record.dataset_id, flip_frames=bool(flip_frames),
                       flip_rows=bool(flip_rows))
        self.record = replace(self.record, flip_frames=bool(flip_frames),
                              flip_rows=bool(flip_rows))
        ws.datasets[self.record.dataset_id] = self.record
        return self

    def set_camera(self, name: str) -> Dataset:
        """Name the camera this file is from (``""`` removes it); a method accepts scans of the
        cameras it names."""
        store.save_dataset_sensor(self.project.path, self.record.dataset_id, str(name).strip())
        self.record = replace(self.record, sensor_name=str(name).strip())
        self.project.workspace.datasets[self.record.dataset_id] = self.record
        return self

    def set_pixel_size(self, *, frame_mm: float | None, row_mm: float | None) -> Dataset:
        """Set the size of a pixel, so images are shown in mm and true proportions.

        ``frame_mm`` is the distance from frame to frame along the scan (belt speed over
        frame rate), ``row_mm`` from row to row across it; of a binned dataset, of its
        binned pixels. ``None`` for both removes the size. Display data like a name:
        pixels, ROI bounds and models stay as they are.
        """
        size = pixel_size(frame_mm, row_mm)
        project, ws = self.project, self.project.workspace
        project._write("The dataset's pixel size", store.save_dataset_pixel_size, project.path,
                       self.record.dataset_id, *size)
        self.record = replace(self.record, frame_size_mm=size[0], row_size_mm=size[1])
        ws.datasets[self.record.dataset_id] = self.record
        return self

    def set_wavelengths(self, table: str | os.PathLike[str] | WavelengthTable) -> Dataset:
        """Give a dataset added with band numbers the wavelengths of a table.

        For a file that stores no wavelengths (e.g. a Kestreleye
        ``stream_hsi.h5``) that was added without a table. The wavelength
        axis of the dataset and of each of its ROIs is replaced by the table's
        (``table``: a name, CSV path or :class:`~enginir.io.WavelengthTable`);
        the table's name and id are recorded. Pixels and values stay. Models
        keep the band-number axis they were fitted with and predict as before;
        a model fitted after this uses nm (give band ranges in nm then).

        Refused unless the dataset and all its ROIs have band numbers and the
        table has the dataset's band count. Giving the same table again
        changes nothing.
        """
        project, ws = self.project, self.project.workspace
        ref = self.record
        table = wavelength_table(table)
        if ref.wavelength_table_id == table.table_id:
            return self
        if ref.wavelength_unit != "band_index":
            log_and_raise("Dataset '{}' already has wavelengths ({:g}-{:g} {}); a wavelength "
                          "table replaces band numbers only", ref.dataset_id,
                          float(ref.wavelengths[0]), float(ref.wavelengths[-1]), ref.axis.symbol)
        if table.n_bands != ref.n_bands:
            log_and_raise("Wavelength table '{}' has {} bands, dataset '{}' has {}", table.name,
                          table.n_bands, ref.dataset_id, ref.n_bands)
        rois = [roi for roi in ws.rois.values() if roi.dataset_id == ref.dataset_id]
        other = [roi.name for roi in rois if roi.wavelength_unit != "band_index"]
        if other:
            log_and_raise("ROI(s) {} of dataset '{}' do not have band numbers; nothing is "
                          "changed", other, ref.dataset_id)
        # The new records first: what they refuse is never written.
        axis = np.array(table.wavelengths, dtype=np.float32)
        record = replace(ref, wavelengths=axis.copy(), wavelength_unit="nm",
                         wavelength_table=table.name, wavelength_table_id=table.table_id)
        new_rois = [replace(roi, wavelengths=axis.copy(), wavelength_unit="nm") for roi in rois]
        store.set_dataset_wavelengths(project.path, ref.dataset_id, table.wavelengths,
                                      table=table.name, table_id=table.table_id,
                                      roi_ids=[roi.roi_id for roi in rois])
        self.record = record
        hdf5_io.note_wavelength_table(self.path)
        ws.datasets[ref.dataset_id] = self.record
        for roi in new_rois:
            ws.rois[roi.roi_id] = roi
        return self

    def image(self, *, wavelength: float | None = None,
              area: tuple[float, float] | None = None,
              similar_to: str | TrainingROI | None = None, component: int | None = None,
              rois: Sequence[str | TrainingROI] = (), unit: str | None = None,
              recipe: PreprocessingRecipe | Mapping[str, Any] | None = None) -> np.ndarray:
        """One value per pixel of the scan, to see where a substance is.

        Give one of ``wavelength``, ``area``, ``similar_to`` and ``component``. The
        viewer's Spatial Image shows the same values. They are relative: two
        substances with bands at the same place cannot be told apart this way.

        Parameters
        ----------
        wavelength:
            The signal at the band nearest this value of the dataset's axis (nm, or cm⁻¹
            for a file in wavenumbers; the band number for a file with neither), after
            ``recipe``.
        area:
            Instead, the area of the signal between two values of that axis above the
            straight line that joins them, without preprocessing.
        similar_to:
            The correlation, -1 to 1, of each pixel's spectrum with the mean spectrum of
            an ROI of the project (also of another scan with the same wavelengths), both
            after ``recipe``. It compares the shape of the spectra, not their size.
        component:
            The score of this component (from 1) of a PCA of the spectra after
            ``recipe``: of the pixels of ``rois``, ROIs of this dataset, or without them
            of the whole scan.
        rois:
            See ``component``.
        unit:
            ``"Absorbance"``, ``"Reflectance"`` or ``"DN"``; by default the working
            signal of the dataset's reference correction.
        recipe:
            Preprocessing of the spectra; MSC and EMSC use one reference for the scan.

        Returns
        -------
        numpy.ndarray
            ``(rows, frames)`` float32 in recorded order, NaN for pixels without data.
        """
        record, correction = self.record, self.reference_correction
        unit = correction.output_signal_unit if unit is None else unit
        domain = None
        if unit != "DN":
            domain = InputContract.for_training_data(
                dataset=record, reference_correction=correction, required_signal_unit=unit)
        elif correction.mode == "already_corrected":
            log_and_raise("{} holds corrected values, no raw counts (DN)", self.path)
        path, ignore = self.path, ignore_value(record.loader_metadata)
        n_frames, height, n_bands = record.cube_shape

        # Other formats are read completely by every read_frames call: read them once.
        whole = (None if file_format(path) in _FRAME_FORMATS
                 else read_frames(path, 0, n_frames - 1, record.binning))

        def corrected(first: int, stop: int, bands: np.ndarray | None) -> np.ndarray:
            raw = (read_frames(path, first, stop - 1, record.binning) if whole is None
                   else whole[first:stop])
            spectra = raw.reshape(-1, n_bands)
            empty = pixels_without_data(spectra, ignore)
            if empty is not None:
                spectra = np.where(empty[:, np.newaxis], 1, spectra).astype(raw.dtype)
            signal = (spectra.astype(np.float32) if domain is None else
                      transform_spectra_to_input_contract(
                          spectra, dataset=record, reference_correction=correction,
                          input_contract=domain, spatial_shape=(stop - first, height)))
            if empty is not None:
                signal[empty] = np.nan
            signal = signal.reshape(stop - first, height, n_bands)
            return signal if bands is None else signal[..., bands]

        axis = np.asarray(record.wavelengths, dtype=np.float64)
        asked: list[Band | BandArea | Similarity | PcaScore] = []
        if wavelength is not None:
            asked.append(Band(int(np.argmin(np.abs(axis - wavelength)))))
        if area is not None:
            asked.append(BandArea(*area))
        if similar_to is not None:
            asked.append(Similarity(roi_mean_spectrum(
                self.project, self.project._roi_of(similar_to), unit, record.axis)))
        if component is not None:
            chosen = [self.project._roi_of(roi) for roi in rois]
            other = [roi.name for roi in chosen if roi.dataset_id != record.dataset_id]
            if other:
                log_and_raise("The PCA takes ROIs of this dataset; {} are of another one", other)
            asked.append(PcaScore(component, tuple(roi.spatial_bounds for roi in chosen)))
        if len(asked) != 1:
            log_and_raise("Give one of wavelength, area, similar_to and component")
        return scan_image(corrected, n_frames, height, axis, asked[0],
                          recipe=_as_recipe(recipe), signal_unit=unit).values

    def reference_correction_users(self) -> list[str]:
        """What keeps the reference correction of this dataset: the models, calibration
        sets without a model and stored predictions that use its pixels."""
        ws, dataset_id = self.project.workspace, self.record.dataset_id
        users = []
        for calibration_set in ws.calibration_sets.values():
            if dataset_id in calibration_set.dataset_ids:
                models = [f"model '{self.project._model_name(run)}'" + (
                    " (retired)" if run.retired_at else "") for run in ws.models.values()
                    if run.calibration_set_id == calibration_set.calibration_set_id]
                users += models or [f"calibration set '{calibration_set.calibration_set_id}'"]
        return users + [f"stored prediction '{run_id}'" for run_id, run in ws.predictions.items()
                        if run.dataset_id == dataset_id]

    def replace_reference_correction(
        self,
        *,
        dark: str | os.PathLike[str] | np.ndarray | None = None,
        white: str | os.PathLike[str] | np.ndarray | None = None,
        unit: str | None = None,
        dark_frames: tuple[int, int] | None = None,
        white_frames: tuple[int, int] | None = None,
        references_from: str | os.PathLike[str] | None = None,
        black_level: float | None = None,
        white_level: float | None = None,
    ) -> Dataset:
        """Correct this dataset and all its ROIs with other references or levels.

        ``dark``, ``white``, ``unit``, ``dark_frames``, ``white_frames``, ``references_from``,
        ``black_level`` and ``white_level`` are those of :meth:`Project.add_dataset`. Unlike adding
        the file again, which changes later ROIs only, every ROI of the dataset is made
        again with the new correction: under a new id, with its name, bounds, raw
        counts, target values, sample label, role and grid position. Without
        parameters the ROIs get the dataset's active correction.

        Refused while a model (also a retired one), a calibration set or a stored
        prediction uses the dataset (:meth:`reference_correction_users`): its record
        would no longer hold what it was made from. Everything is written at once
        or not at all. The data file must be found, since it is read again.
        """
        project, ws = self.project, self.project.workspace
        dataset_id = self.record.dataset_id
        users = self.reference_correction_users()
        if users:
            log_and_raise("The reference correction of {} is not replaced: {} use(s) it",
                          self.path, ", ".join(users))
        path = project.data_file(dataset_id)
        if path is None:
            log_and_raise("The file of dataset {} is not found; locate it first", self.path,
                          error=MissingFileError)
        _dataset, correction, _new, _new_correction = project._resolve_dataset(
            path, dark=dark, white=white, unit=unit, dark_frames=dark_frames,
            white_frames=white_frames, references_from=references_from,
            black_level=black_level, white_level=white_level)
        correction_id, created_at = correction.reference_correction_id, now_iso()
        old = {roi_id: roi for roi_id, roi in ws.rois.items() if roi.dataset_id == dataset_id}
        if (correction_id == ws.active_reference_correction_ids[dataset_id]
                and all(roi.reference_correction_id == correction_id for roi in old.values())):
            return self
        new = {roi_id: replace(
            roi, roi_id=new_id(), reference_correction_id=correction_id, created_at=created_at,
            provenance={**roi.provenance, "reference_correction_id": correction_id,
                        "signal_unit": correction.output_signal_unit, "created_at": created_at})
            for roi_id, roi in old.items()}
        store.replace_dataset_reference_correction(
            project.path, dataset_id, correction_id, correction.to_dict(),
            {roi_id: (roi.roi_id, roi.to_dict()) for roi_id, roi in new.items()},
            lambda roi_id: _roi_references(correction, old[roi_id].spatial_bounds))
        ws.reference_corrections[correction_id] = correction
        ws.active_reference_correction_ids[dataset_id] = correction_id
        ws.rois = {roi.roi_id: roi for roi in (new.get(roi_id, roi)
                                               for roi_id, roi in ws.rois.items())}
        ws.target_assignments = {
            (assignment.roi_id, target_id): assignment
            for (roi_id, target_id), assignment in (
                (key, replace(value, roi_id=new[key[0]].roi_id) if key[0] in new else value)
                for key, value in ws.target_assignments.items())}
        return self

    def add_rois_from_rows(self, *, name: str | None = None, sample: str | bool = True,
                           values: Mapping[str, str | tuple[str, str]] | None = None,
                           role: str = "calibration") -> list[TrainingROI]:
        """Make the rows of this table of spectra (``.csv``, ``.xlsx``) ROIs, all or none.

        Neighboring rows with the same name, label and values are the pixels of one ROI;
        the same name elsewhere in the table is a further ROI with that name (a replicate).
        Values are never averaged. Names may repeat, also with ROIs the project has.

        Parameters
        ----------
        name:
            Header of the column with the ROI names; ``None`` is the first column.
        sample:
            Header of the column with the sample labels; ``True`` (default) takes the
            name, so replicates belong to one sample and can be held out together;
            ``False`` gives no labels.
        values:
            ``{target: header}`` of the columns with target values. A target the project
            does not have is given as ``{name: (header, unit)}``. An empty cell is no value.
        role:
            ``"calibration"`` (default) or ``"prediction"``.

        Returns
        -------
        list of TrainingROI
            In the order of the rows.

        Examples
        --------
        >>> table = project.add_dataset("tablets.xlsx")                       # doctest: +SKIP
        >>> table.add_rois_from_rows(name="Tablet", values={"API": ("Assay", "% w/w")})
        """
        new = {target: spec[1] for target, spec in (values or {}).items()
               if isinstance(spec, tuple)}
        columns = {target: spec[0] if isinstance(spec, tuple) else spec
                   for target, spec in (values or {}).items()}
        rows = rows_as_rois(row_columns(self.path), name=name, sample=sample, values=columns)
        return self._save_row_rois(rows, new, role)

    def _save_row_rois(self, rows: Sequence[RowROI], units: Mapping[str, str],
                       role: str = "calibration") -> list[TrainingROI]:
        """Store the ROIs of table rows, their values and new targets (name to unit)."""
        project, now = self.project, now_iso()
        n_rows, height, _n_bands = self.record.cube_shape
        if rows[-1].last >= n_rows or height != 1:
            log_and_raise("{} no longer has the rows it was added with ({}); it was changed",
                          self.path, n_rows)
        taken = {roi.spatial_bounds[:2] for roi in project.workspace.rois.values()
                 if roi.dataset_id == self.record.dataset_id}
        known = sorted({row.name for row in rows if (row.first, row.last) in taken})
        if known:
            log_and_raise("The rows of {} are ROIs already: {}{}", self.path,
                          ", ".join(known[:5]), " ..." if len(known) > 5 else "")
        targets = {name: TargetDefinition(target_id=new_id(), name=name, unit=unit,
                                          value_type="float", missing_value_policy="allowed",
                                          created_at=now) for name, unit in units.items()}
        ids = {name: targets[name].target_id if name in targets
               else project.target(name).target_id
               for name in {target for row in rows for target in row.values}}
        pixels = read_frames(self.path, 0, n_rows - 1, self.record.binning)
        built, assignments = [], []
        for row in rows:
            roi, spectra, refs = make_roi(
                self.record, self.reference_correction, name=row.name,
                frames=(row.first, row.last), rows=(0, 0),
                pixels=pixels[row.first:row.last + 1], role=role, created_at=now)
            built.append((replace(roi, sample=row.sample), spectra, refs))
            assignments += [TargetAssignment(roi_id=roi.roi_id, target_id=ids[target],
                                             value=value, assigned_at=now)
                            for target, value in row.values.items()]
        project.save_rois(built, assignments, targets=list(targets.values()))
        return [roi for roi, _spectra, _refs in built]

    def add_rois(self, cells: Sequence[GridCell]) -> list[TrainingROI]:
        """Store the cells of an ROI grid (see :func:`roi_grid`), all or none.

        Like :meth:`add_roi`, refuses names the project already has.

        Returns
        -------
        list of TrainingROI
            In the order of ``cells``.
        """
        if not cells:
            log_and_raise("An ROI grid needs at least one cell")
        names = [cell.name for cell in cells]
        for name in names:
            self.project._require_new_name(self.project.workspace.rois.values(), name, "ROI")
        if len(set(names)) != len(names):
            log_and_raise("ROI names repeat within the grid: {}",
                          sorted({name for name in names if names.count(name) > 1}))
        n_frames = self.record.cube_shape[0]
        first = min(_index_range(cell.frames, n_frames, "frames")[0] for cell in cells)
        last = max(_index_range(cell.frames, n_frames, "frames")[1] for cell in cells)
        pixels = read_frames(self.path, first, last, self.record.binning)
        built = [make_roi(self.record, self.reference_correction, name=cell.name, frames=cell.frames,
                          rows=cell.rows, pixels=pixels[cell.frames[0] - first:
                                                        cell.frames[1] - first + 1],
                          grid_cell=cell)
                 for cell in cells]
        self.project.save_rois(built)
        return [roi for roi, _spectra, _refs in built]


class Model:
    """A fitted, cross-validated model."""

    def __init__(self, project: Project, record: ModelRecord) -> None:
        self.project = project
        self.record = record

    def __repr__(self) -> str:
        return f"Model({self.name!r}, {_summary(self.metrics)})"

    @property
    def name(self) -> str:
        """The model's name (a mutable label)."""
        return self.project._model_name(self.record)

    @property
    def id(self) -> str:
        """The model's stable id (``model_id``), which identifies it; the name can change."""
        return self.record.model_id

    @property
    def type(self) -> str:
        """``"PLS"``, ``"PCR"`` or ``"OPLS"`` for a model that predicts a number, ``"PLS-DA"``
        for classes, ``"PCA"`` for scores."""
        return self.record.model_type

    @property
    def limits(self) -> ModelLimits:
        """The limits and settings the model's predictions are judged by.

        Its DModX and T² limits, its own exclusion setting and the inputs of its prediction
        intervals. They can be stored as data
        (:meth:`ModelLimits.to_dict <enginir.prediction.ModelLimits.to_dict>`), so a program can
        keep them with its maps and compute the statistics again later
        (:meth:`RoiPrediction.from_maps <enginir.prediction.RoiPrediction.from_maps>`).
        Read once per session.
        """
        cache, target = self.project._limits, self.target
        if self.id not in cache:
            cache[self.id] = model_limits(project_path=self.project.path, model_record=self.record,
                                          model_name=self.name, target=target)
        # Labels may have changed since: the numbers cannot.
        return replace(cache[self.id], model_name=self.name, target_name=target.name,
                       unit=target.unit or "")

    @property
    def input_contract(self) -> InputContract:
        """What a scan must give the model to be predicted (a copy).

        The number of bands, the wavelength axis, the signal unit, the mode of the reference
        correction and the binning.

        A layout on a scan of a binned model is in binned pixels
        (``input_contract.binning``).
        """
        domain = self.project.workspace.input_contracts[self.record.input_contract_id]
        return replace(domain, wavelengths=np.array(domain.wavelengths, copy=True))

    def rename(self, name: str) -> Model:
        """Give the model another name (a mutable label; the model is its id).

        The name must not be empty or another model's name.
        """
        project, ws = self.project, self.project.workspace
        name = str(name).strip()
        others = [run for run in ws.models.values()
                  if run.model_id != self.record.model_id]
        project._require_new_name(others, name, "model", key=project._model_name)
        project._write(f"The model name '{name}'", store.save_model_name, project.path,
                       self.record.model_id, name)
        self.record = replace(self.record, name=name)
        ws.models[self.record.model_id] = self.record
        return self

    @property
    def retired(self) -> bool:
        """Whether the model is retired (:meth:`retire`)."""
        return bool(self.record.retired_at)

    def retire(self, reason: str | None = None) -> Model:
        """Retire the model: it stays in the project as a record but predicts no more.

        The model, its calibration set, input contract, recipe, metrics and
        predictive core stay; its per-pixel diagnostics (the scores, T² and
        DModX of every calibration pixel, most of a model's size) are deleted.
        A retired model stays retired: :meth:`refit` gives the same model again,
        with its diagnostics, as a new model. ``reason`` is
        stored with the date and the engiNIR version. The file shrinks only
        with :meth:`Project.compact`.
        """
        from . import __version__

        project, ws = self.project, self.project.workspace
        if self.retired:
            log_and_raise("Model '{}' is already retired ({})", self.name,
                          self.record.retired_at)
        retired_at, reason = now_iso(), project._reason_for(reason, "Retiring a model")
        store.retire_model(project.path, self.record.model_id, retired_at=retired_at,
                               reason=reason, enginir_version=__version__)
        self.record = replace(self.record, retired_at=retired_at, retired_reason=reason,
                              retired_enginir=__version__)
        ws.models[self.record.model_id] = self.record
        logger.info("Model '{}' ({}) retired{}", self.name, self.record.model_id,
                    f": {reason}" if reason else "")
        return self

    def _require_active(self, action: str) -> None:
        if self.retired:
            log_and_raise("Model '{}' is retired ({}{}); it does not {}. Refit it for a new "
                          "model", self.name, self.record.retired_at,
                          f": {self.record.retired_reason}" if self.record.retired_reason
                          else "", action, depth=2)

    @property
    def calibration_orientation(self) -> tuple[bool, bool] | None:
        """``(flip_frames, flip_rows)`` of the model's calibration datasets when they are
        all shown alike, else ``None`` (:func:`calibration_orientation`).

        The orientation the viewer starts a scan to predict in; also kept by a model
        copied without ROIs.
        """
        ws = self.project.workspace
        return calibration_orientation(self.record, ws.calibration_sets, ws.datasets)

    @property
    def calibration_range(self) -> tuple[float, float] | None:
        """The lowest and highest reference value the model was fitted on (per ROI), or
        ``None`` without them.

        From the values stored with the fit, not the current target values: editing a
        value later does not change the range of a fitted model. Read once per session.
        ``None`` for models without numbers, PCA and PLS-DA.
        """
        if self.record.model_type in ("PCA", "PLS-DA"):
            return None
        in_memory = (self.record.artifact_refs.get("cv_outputs") or {}).get("y_true_roi")
        outputs = {"y_true_roi": in_memory} if in_memory is not None \
            else self._stored_cv_outputs()  # a model fitted this session has them: no read
        values = np.asarray(outputs.get("y_true_roi", []), dtype=np.float64)
        values = values[np.isfinite(values)]
        return None if values.size == 0 else (float(values.min()), float(values.max()))

    @property
    def metrics(self) -> dict[str, Any]:
        """The figures of merit, by name.

        Per ROI, the reported level, and cross-validated: ``rmsecv``, ``r2`` (Q²), ``bias``,
        ``rpd`` and ``rpiq``; of the fit: ``rmsee`` and ``r2_adj``. The same over single pixels
        with the prefix ``pixel_``. ``interval_coverage_roi`` and ``interval_coverage_pixel`` are
        the shares of held-out predictions inside their 0.95 interval. A PCA has ``r2x`` only; a
        PLS-DA model has ``accuracy``, ``balanced_accuracy``, ``n_wrong_rois``, ``q2`` and
        ``r2x``. All have
        the counts ``n_rois``, ``n_pixels`` and ``n_excluded_pixels``."""
        return dict(self.record.metrics)

    @property
    def target(self) -> TargetDefinition:
        """The target the model predicts; for a PCA, which has none, a stand-in named
        "Scores" that is not in the project."""
        ws = self.project.workspace
        target_id = ws.calibration_sets[self.record.calibration_set_id].target_id
        return ws.targets[target_id] if target_id else _NO_TARGET

    @property
    def classes(self) -> tuple[str, ...]:
        """The classes a PLS-DA model tells apart, in the order of its predictions; empty for
        other models."""
        if self.record.model_type != "PLS-DA":
            return ()
        blob = store.load_model_prediction_artifact(self.project.path,
                                                        self.record.model_id)
        return tuple(str(name) for name in np.asarray(blob["target_names"]).reshape(-1))

    def class_report(self) -> ClassReport:
        """The confusion table of a PLS-DA model, cross-validated and per ROI, with
        sensitivity and specificity per class."""
        if self.record.model_type != "PLS-DA":
            log_and_raise("Model '{}' has no classes; it is {}", self.name,
                          MODEL_TYPE_NAMES[self.record.model_type])
        stored, target = self._stored_cv_outputs(), self.target
        true, given = (np.asarray(stored[key], dtype=np.int64).reshape(-1)
                       for key in ("y_true_roi", "y_pred_roi"))
        present = np.unique(true)
        return class_report([target.value_text(value) for value in present],
                            np.searchsorted(present, true), np.searchsorted(present, given))

    @property
    def recipe(self) -> PreprocessingRecipe:
        """The preprocessing recipe the model was fitted with."""
        ws = self.project.workspace
        return PreprocessingRecipe.from_dict(
            ws.recipes[ws.calibration_sets[self.record.calibration_set_id].preprocessing_recipe_id])

    @property
    def diagnostics(self) -> dict[str, Any]:
        """Cross-validation results and model diagnostics.

        ``roi_ids``, ``y_true_roi`` and ``y_pred_roi`` (measured and
        cross-validated values per ROI), and the stored model diagnostics
        such as coefficients, loadings and scores.
        """
        refs = store.load_model_artifact_refs(self.project.path, self.record.model_id,
                                                  keys=("cv_outputs", "diagnostics"))
        return {**refs.get("diagnostics", {}), **refs.get("cv_outputs", {})}

    @property
    def component_curve(self) -> dict[str, Any] | None:
        """RMSECV, its standard error, Q², Q²(cum), R²X(cum) and R²Y(cum) per number of components.

        Arrays over ``n_components`` 1 … A_max and every rule's suggestion
        (``suggested_one_se``, ``suggested_min_rmsecv``, ``suggested_q2_limit``,
        ``suggested_f_test``, ``suggested_q2_lookahead``); from engiNIR 1.4 also
        ``r2y_cum_roi``, ``rmsee_roi``, ``noise``, ``dw_weights`` and
        ``structure_ceiling``. ``None`` for a model fitted before engiNIR 1.3
        (calibration-set-model contract §7.4).
        """
        refs = store.load_model_artifact_refs(self.project.path, self.record.model_id,
                                                  keys=("component_curve",))
        return refs.get("component_curve") or None

    @property
    def excluded_pixels(self) -> dict[str, np.ndarray]:
        """Pixels left out of the final model by DModX exclusion, per ROI id.

        Indices into each ROI's stored spectra; empty without exclusion
        (calibration-set-model contract §7.2).
        """
        refs = store.load_model_artifact_refs(self.project.path, self.record.model_id,
                                                  keys=("exclusion",))
        exclusion = refs.get("exclusion", {})
        if not exclusion:
            return {}
        roi_ids = [str(roi_id) for roi_id in np.atleast_1d(exclusion["roi_ids"])]
        counts = np.atleast_1d(exclusion["counts"]).astype(int)
        indices = np.atleast_1d(exclusion["pixel_indices"]).astype(np.int64)
        bounds = np.concatenate([[0], np.cumsum(counts)])
        return {roi_id: indices[bounds[i]:bounds[i + 1]] for i, roi_id in enumerate(roi_ids)}

    def checks(self) -> list[Check]:
        """The checks of this model: validation, calibration set, distance, components.

        See :meth:`Project.checks`.
        """
        return model_checks(self)

    def verdict(self) -> Verdict | None:
        """The model in one level: ``good``, ``usable_with_care`` or ``not_usable``; ``None``
        for a PCA, which has no error to judge.

        With one sentence, the reasons and the checks behind it
        (model-workspace-diagnostics contract, Verdict).
        """
        return model_verdict(self)

    def cv_anova(self) -> CvAnova:
        """CV-ANOVA: whether the cross-validated error is smaller than the spread of the target
        values by more than chance (as SIMCA; Eriksson, Trygg and Wold 2008).

        From the stored cross-validation. Samples count, never pixels: with folds by
        sample, the ROIs of a sample with the same value are one. SIMCA counts observations, so its *p* is
        smaller for the same data.
        """
        self._require_numbers("CV-ANOVA")
        stored = self._stored_cv_outputs()
        return cv_anova(np.asarray(stored["y_true_roi"]), np.asarray(stored["y_pred_roi"]),
                        np.asarray(self.record.fit_specification.groups),
                        int(self.record.hyperparameters["n_components"]))

    def permutation_test(self, n_permutations: int = 100, *, seed: int = 0,
                         progress: Callable[[int, int], None] | None = None,
                         cancel: Callable[[], bool] | None = None) -> PermutationTest:
        """Fit and cross-validate again with the target values exchanged between the samples.

        A model that has learnt something loses its Q² then. The calibration spectra are read
        once; every permutation refits every fold with the model's preprocessing, folds and
        number of components. The same ``seed`` gives the same permutations. Uses the
        current target values; nothing is stored.

        Parameters
        ----------
        n_permutations:
            Number of models to fit; 100 is enough for a p of 0.01.
        seed:
            Start of the random numbers.
        progress:
            Called as ``progress(done, total)``.
        cancel:
            Asked before every model; ``True`` stops with a
            :class:`~enginir.errors.CancelledError`.

        Returns
        -------
        PermutationTest
            ``q2`` of the model, ``permuted_q2`` of the others and ``p``, the share that reaches it.
        """
        return permutation_test(n_permutations=n_permutations, seed=seed, progress=progress,
                                cancel=cancel, **self._evidence_inputs())

    def jack_knife(self, level: float = 0.95, *,
                   cancel: Callable[[], bool] | None = None) -> JackKnife:
        """Standard errors and intervals of the scaled coefficients and VIP, from the models of
        the cross-validation folds. The calibration spectra are read once; nothing is stored.

        Parameters
        ----------
        level:
            Probability of the intervals.
        cancel:
            Asked before every fold; ``True`` stops with a
            :class:`~enginir.errors.CancelledError`.
        """
        self._require_numbers("The jack-knife")
        shown = self.diagnostics
        axis = np.asarray(shown["wavelengths"], dtype=np.float64)
        return jack_knife(level=level, wavelengths=axis,
                          wavelength_unit=self.input_contract.wavelength_unit, coef_cs=np.asarray(shown["coef_cs"]),
                          vip=shown.get("vip"), cancel=cancel, **self._evidence_inputs())

    def report(self, path: str | os.PathLike[str], *, permutations: int = 0,
               jack_knife: bool = False) -> Path:
        """Write a report of the model: one HTML file, which prints to PDF.

        Verdict and checks, data and references, settings, cross-validation, CV-ANOVA,
        coefficients, loadings and distances, versions, ids and the changes with a reason.
        All from what is stored; the report judges nothing itself.

        Parameters
        ----------
        path:
            The ``.html`` file; an existing one is replaced.
        permutations:
            Add a permutation test with this many permutations (:meth:`permutation_test`).
        jack_knife:
            Add the intervals of the coefficients (:meth:`jack_knife`).
        """
        return write_model_report(self, path, permutations=permutations, jack_knife=jack_knife)

    def _require_numbers(self, what: str) -> None:
        if self.record.model_type in ("PCA", "PLS-DA"):
            log_and_raise("{} exists for models that predict a number; '{}' is a {}", what,
                          self.name, MODEL_TYPE_NAMES[self.record.model_type], depth=2)

    def _evidence_inputs(self) -> Mapping[str, Any]:
        self.project.require_current_calibration_set(self.record.calibration_set_id,
                                                action="test the model")
        return project_inputs(self.project.path, self.record, self.project.workspace)

    def refit(self, *, name: str | None = None) -> Model:
        """Fit this model again on exactly what it was fitted on, and store the new run.

        Uses the stored calibration set (its ``roi_ids`` and preprocessing recipe),
        input contract, model type, hyperparameters and fit specification, not
        the ROIs that have values now. Folds depend only on the calibration set and
        the pixel subsample only on the seed and the ROI spectra, so unchanged
        data give the same metrics; reference values changed since the fit
        and a different pixel subsample are reported. Refused when an ROI of the
        calibration set was deleted.

        Parameters
        ----------
        name:
            Name of the new model (default: the usual name with ``(2)``, ...).

        Returns
        -------
        Model
            The new model; compare ``refitted.metrics`` with ``self.metrics``.
        """
        project, ws = self.project, self.project.workspace
        calibration_set = ws.calibration_sets[self.record.calibration_set_id]
        project.require_current_calibration_set(calibration_set.calibration_set_id, action="refit the model")
        if name is not None:
            project._require_new_name(ws.models.values(), name, "model",
                                      key=project._model_name)
        changed = self._changed_values(calibration_set)
        if changed:
            logger.warning("Refitting model '{}': {} target value(s) changed since it was "
                           "fitted (ROI ids {}); the metrics will differ", self.name,
                           len(changed), changed[:5])
        spec = self.record.fit_specification
        self._warn_on_group_drift(spec, calibration_set)
        hyperparameters = stored_hyperparameters(self.record.model_type, self.record.hyperparameters)
        algorithm = self.record.hyperparameters.get("algorithm")
        if algorithm is not None and algorithm != hyperparameters["algorithm"]:
            logger.warning("Model '{}' was fitted with {}, which engiNIR 2.0 no longer has; the "
                           "refit uses {}, the same model within rounding", self.name, algorithm,
                           hyperparameters["algorithm"])
        inputs: dict[str, Any] = dict(
            project_path=project.path, calibration_set=calibration_set, datasets=ws.datasets,
            reference_corrections=ws.reference_corrections, rois=ws.rois, recipes=ws.recipes,
            input_contracts=ws.input_contracts, input_contract_id=self.record.input_contract_id,
            hyperparameters=hyperparameters, fit_spec=spec)
        if self.record.model_type == "PCA":
            refitted = fit_pca_run(**inputs)
        elif self.record.model_type == "PLS-DA":
            refitted = fit_class_run(classes=self.target.classes or [],
                                     target_assignments=ws.target_assignments, **inputs)
        else:
            refitted = fit_model(
                target_assignments=ws.target_assignments, model_type=self.record.model_type,
                target_name=self.target.name, **inputs).model_record
        if spec.exclusion == "dmodx":
            self._warn_on_exclusion_drift(refitted)
        drawn = refitted.fit_specification.checksum
        if spec.checksum and drawn != spec.checksum:
            logger.warning("Refit of '{}' drew a different pixel subsample than the model was "
                           "fitted on (checksum {} instead of {}): the stored spectra of an ROI "
                           "changed", self.name, drawn[:12], spec.checksum[:12])
        run = replace(refitted, name=name or project.default_model_name(refitted, self.recipe))
        project.save_model(run)
        again = Model(project, project.workspace.models[run.model_id])
        differences = _metric_differences(self.metrics, again.metrics)
        if differences:
            before = self.record.software or {}
            changed = [f"{package} {before.get(package, '?')} -> {version}"
                       for package, version in (again.record.software or {}).items()
                       if before.get(package) != version]
            logger.warning("Refit of '{}' differs in {}{}", self.name, differences,
                           f"; fitted with other software ({', '.join(changed)})" if changed
                           else "")
        else:
            logger.info("Refit of '{}' reproduced its metrics as '{}'", self.name, again.name)
        return again

    def _warn_on_exclusion_drift(self, refitted: ModelRecord) -> None:
        """Warn about ROIs whose excluded pixels differ from the stored ones (contract §6)."""
        before = self.excluded_pixels
        exclusion = refitted.artifact_refs.get("exclusion", {})
        after: dict[str, np.ndarray] = {}
        start = 0
        for roi_id, count in zip(exclusion.get("roi_ids", []), exclusion.get("counts", [])):
            after[str(roi_id)] = np.asarray(exclusion["pixel_indices"][start:start + int(count)])
            start += int(count)
        differing = sorted(roi_id for roi_id in set(before) | set(after)
                           if not np.array_equal(before.get(roi_id, []), after.get(roi_id, [])))
        if differing:
            logger.warning("Refit of '{}' excluded other pixels than the model in {} ROI(s) "
                           "(ids {}); borderline pixels can change with floating-point "
                           "differences", self.name, len(differing), differing[:5])

    def _warn_on_group_drift(self, spec: FitSpec, calibration_set: CalibrationSet) -> None:
        """Warn when current sample labels or values would group the ROIs differently.

        The refit keeps the stored groups (calibration-set-model contract §6).
        """
        if not spec.groups:
            return
        ws = self.project.workspace
        try:
            now = fold_groups(spec.group_by, calibration_set, ws.rois, ws.target_assignments)
        except (KeyError, ValueError) as exc:
            logger.warning("Refit of '{}' keeps its stored fold groups; the current ones cannot "
                           "be built: {}", self.name, exc)
            return
        if not np.array_equal(now, np.asarray(spec.groups)):
            logger.warning("Refit of '{}' keeps its stored fold groups (by {}); the current "
                           "{} would group the ROIs differently", self.name, spec.group_by,
                           "sample labels" if spec.group_by == "sample" else "target values")

    def _stored_cv_outputs(self) -> dict[str, Any]:
        """The model's ``cv_outputs`` (ROI ids, measured and cross-validated values per ROI),
        read once per session.

        The checks ask for them after every change; reading only this group, not the
        per-pixel diagnostics, keeps that cheap on a network drive.
        """
        run_id = self.record.model_id
        cache = self.project._cv_outputs
        if run_id not in cache:
            refs = store.load_model_artifact_refs(self.project.path, run_id,
                                                      keys=("cv_outputs",))
            cache[run_id] = dict(refs.get("cv_outputs") or {})
        return cache[run_id]

    def _changed_values(self, calibration_set: CalibrationSet) -> list[str]:
        """Ids of ROIs whose current reference value differs from the one the model used."""
        stored = self._stored_cv_outputs()
        if "roi_ids" not in stored or "y_true_roi" not in stored:
            return []
        assignments = self.project.workspace.target_assignments
        changed = []
        for roi_id, used in zip(np.asarray(stored["roi_ids"]).astype(str),
                                np.asarray(stored["y_true_roi"], dtype=float).reshape(-1)):
            now = assignments.get((roi_id, calibration_set.target_id))
            # The values are stored as float32 (about 7 digits); a tighter
            # comparison reports values such as 12/7 as changed.
            if now is None or not np.isclose(now.value, used, rtol=1e-6, atol=1e-12):
                changed.append(str(roi_id))
        return changed

    def predict_rois(self, rois: Sequence[str | TrainingROI] | None = None, *,
                     exclude_dmodx: float | bool | None = None,
                     cancel: Callable[[], bool] | None = None) -> RoiPredictionSummary:
        """Predict the prediction ROIs from the project file alone, with per-ROI statistics.

        Each ROI's stored pixels are converted with its own reference correction (as the
        fit does), preprocessed with the model's recipe and predicted; no data
        file is read and nothing is written (prediction-runtime contract,
        Prediction ROIs). The result is logged once.

        Parameters
        ----------
        rois:
            ROI names or objects; default every prediction ROI of the project.
        exclude_dmodx:
            Leave pixels above the DModX limit at this level out of the
            statistics; ``False`` keeps every pixel; ``None`` (default) takes the
            model's own setting (its fit specification's DModX exclusion).
        cancel:
            Asked before each ROI; ``True`` stops with a
            :class:`~enginir.errors.CancelledError`.

        Returns
        -------
        RoiPredictionSummary
            Per-ROI statistics, RMSEP and bias over ROIs with a value. Call
            :meth:`roi_prediction` and its
            :meth:`~enginir.prediction.RoiPrediction.statistics` to change
            the exclusion without predicting again.
        """
        prediction = self.roi_prediction(rois, cancel=cancel)
        summary = prediction.statistics(exclude_dmodx=exclude_dmodx)
        logger.info("Predicted {} ROI(s) of {} with model '{}' ({}); exclusion {}; {} refused; "
                    "RMSEP (per ROI) {} over {} ROI(s) with a value", len(prediction.pixels),
                    self.project.path, self.name, self.record.model_id,
                    "none" if summary.exclusion is None else f"DModX {summary.exclusion}",
                    len(prediction.refused), summary.rmsep, summary.n_reference)
        return summary

    def roi_prediction(self, rois: Sequence[str | TrainingROI] | None = None, *,
                       cancel: Callable[[], bool] | None = None) -> RoiPrediction:
        """Predict the prediction ROIs and return their pixels, for statistics at any exclusion.

        ``rois`` and ``cancel`` are those of :meth:`predict_rois`. The
        :meth:`~enginir.prediction.RoiPrediction.statistics` of the result need no new prediction.
        """
        self._require_active("predict")
        ws = self.project.workspace
        chosen = ([roi for roi in ws.rois.values() if roi.role == "prediction"] if rois is None
                  else [self.project._roi_of(roi) for roi in rois])
        if not chosen:
            log_and_raise("No prediction ROIs to predict; mark ROIs with role='prediction'")
        prediction = predict_rois(
            project_path=self.project.path, model_record=self.record, limits=self.limits,
            rois=chosen, datasets=ws.datasets, reference_corrections=ws.reference_corrections,
            input_contracts=ws.input_contracts, recipes=ws.recipes,
            calibration_sets=ws.calibration_sets, cancel=cancel or (lambda: False))
        prediction.reference_values = reference_values(ws.target_assignments,
                                                       prediction.limits.target_id)
        return prediction

    def predict(self, source: str | os.PathLike[str] | np.ndarray | SpectralData, *,
                dark: str | os.PathLike[str] | np.ndarray | None = None,
                white: str | os.PathLike[str] | np.ndarray | None = None,
                dark_frames: tuple[int, int] | None = None,
                white_frames: tuple[int, int] | None = None,
                black_level: float | None = None,
                white_level: float | None = None,
                wavelength_table: str | os.PathLike[str] | WavelengthTable | None = None,
                unit: str | None = None,
                checksum: bool = False,
                progress: Callable[[int, int], None] | None = None,
                cancel: Callable[[], bool] | None = None) -> Prediction:
        """Predict the target for every spectrum of a data file, or of data in memory.

        A file and its reference correction are resolved as by
        :meth:`Project.add_dataset`, in the model's signal unit, but nothing
        is written to the project: a registered file reuses its stored
        reference correction unless references or levels are given, a new
        file gets one in memory. Compatibility with the model is checked
        before the data are read. The prediction is logged once (model, data
        file with size and modification time, summary); ``checksum=True``
        adds the SHA-256 of the data file.

        Parameters
        ----------
        source:
            The data file, or data in memory, e.g. straight from an instrument: an array of
            one spectrum ``(n_bands,)``, spectra ``(n, n_bands)`` or a cube ``(frames, rows,
            n_bands)`` with the model's bands, or a :class:`~enginir.io.SpectralData`, whose
            wavelengths are compared with the model's. Integers are raw counts,
            floating-point values are corrected already, as in a file. The predictions are
            those of a file with the same content; a model fitted on binned data bins them.
        dark, white, dark_frames, white_frames, black_level, white_level:
            The reference correction, as for :meth:`Project.add_dataset`:
            reference files or arrays, reference frames of this file or cube (frames
            as stored), or detector levels (which exclude references).
            Without any, the file's own levels or engiNIR's defaults.
        wavelength_table:
            For a new file that stores band numbers only, as for
            :meth:`Project.add_dataset`. Without one, such a file gets the
            model's own wavelength axis when the band counts match (logged).
        unit:
            What an already corrected (floating-point) file holds:
            ``"Reflectance"`` or ``"Absorbance"``. Default: what the model's
            calibration files held (:func:`calibration_file_unit`); a file is
            refused without it when they disagree. Raw counts are converted to
            the model's unit and take no ``unit``.
        checksum:
            Record the SHA-256 of the data file.
        progress:
            Called as ``progress(frames_done, frames)`` while a scan is predicted.
        cancel:
            Asked between the steps of each block of frames; ``True`` stops with a
            :class:`~enginir.errors.CancelledError`.

        Returns
        -------
        Prediction
            The prediction map and vector, the DModXPS and T²PS maps with
            their 0.95 limits and summary, and the provenance.
        """
        self._require_active("predict")
        if checksum and not _is_path(source):
            log_and_raise("checksum=True records the checksum of a file; the data are in memory")
        common, recipe_id, warning, data = self._prediction_inputs(
            source, dark=dark, white=white, dark_frames=dark_frames, white_frames=white_frames,
            black_level=black_level, white_level=white_level, wavelength_table=wavelength_table,
            unit=unit)
        result: PredictionResult = predict_with_model(
            # The file the caller named (a registered dataset may be found there, e.g. at Z:).
            **common, data_path=_source_name(source), spectral_data=data,
            preprocessing_recipe_id=recipe_id, checksum=checksum, reference_warning=warning,
            progress=None if progress is None else _frames_done(
                progress, common["dataset"].cube_shape[0]), cancel=cancel)
        return Prediction(self, result, data)

    def check_input(self, source: str | os.PathLike[str] | np.ndarray | SpectralData, *,
                    dark: str | os.PathLike[str] | np.ndarray | None = None,
                    white: str | os.PathLike[str] | np.ndarray | None = None,
                    dark_frames: tuple[int, int] | None = None,
                    white_frames: tuple[int, int] | None = None,
                    black_level: float | None = None,
                    white_level: float | None = None,
                    wavelength_table: str | os.PathLike[str] | WavelengthTable | None = None,
                    unit: str | None = None,
                    ) -> str | None:
        """Why :meth:`predict` would refuse this source with these choices, or ``None``.

        For checking a setup before scans arrive, e.g. the template of a production line.
        ``source``, the reference choices (``dark``, ``white``, ``dark_frames``,
        ``white_frames``, ``black_level``, ``white_level``), ``wavelength_table`` and ``unit``
        are those of :meth:`predict`, and so are the checks, but nothing is predicted: of a
        file only the header and the named reference frames are read. (A registered file found
        at another than its stored path is also compared by the pixels of its smallest ROI.) A
        retired model refuses everything.

        Returns
        -------
        str or None
            The refusal as :meth:`predict` would raise it, or ``None`` when
            the file would be predicted.
        """
        try:
            self._require_active("predict")
            self._prediction_inputs(
                source, dark=dark, white=white, dark_frames=dark_frames,
                white_frames=white_frames, black_level=black_level, white_level=white_level,
                wavelength_table=wavelength_table, unit=unit)
        except (EnginirError, ValueError, OSError) as exc:
            # The last two: h5py's own errors for a damaged or unreadable file.
            return str(exc)
        logger.info("{} can be predicted with model '{}'", _source_name(source), self.name)
        return None

    def contributions(self, roi: str | TrainingROI, of: str = "score", *, component: int = 1,
                      compared_with: str | TrainingROI | None = None) -> Contribution:
        """Which bands make an ROI different: its contribution plot, as in SIMCA.

        The ROI's mean spectrum, with the model's preprocessing, is compared with the
        average of the calibration or with another ROI, band by band and in the model's
        scaled units; each difference is weighted by what counts for ``of``.

        Parameters
        ----------
        roi:
            Name or object, any ROI of the project whose spectra fit the model.
        of:
            ``"score"`` (of ``component``), ``"t2"``, ``"dmodx"`` or ``"prediction"``. DModX
            weighs the residual of the ROI, whatever it is compared with, and needs
            the calibration spectra, read once per session.
        component:
            The component of a score, from 1.
        compared_with:
            Another ROI; ``None`` is the average of the calibration.

        Returns
        -------
        Contribution
            ``wavelengths``, ``values`` and what they are made of.

        Examples
        --------
        >>> why = model.contributions("tablet 7", of="dmodx")                 # doctest: +SKIP
        >>> why.wavelengths[abs(why.values).argmax()]   # the band that fits worst
        """
        return self.explain_roi(roi, compared_with,
                                dmodx=of == "dmodx").contribution(of, component)

    def explain_roi(self, roi: str | TrainingROI, compared_with: str | TrainingROI | None = None, *,
                    dmodx: bool = True) -> Explanation:
        """An ROI and what it is compared with, for every kind of :meth:`contributions` without
        reading the spectra again.

        Parameters
        ----------
        roi:
            Name or object, any ROI of the project whose spectra fit the model.
        compared_with:
            Another ROI; ``None`` is the average of the calibration.
        dmodx:
            ``False`` leaves out what only the contributions to DModX need: the calibration
            spectra, read once per session.
        """
        rois = self.project._roi_of
        return self._explain(self._roi_mean(rois(roi)), None if compared_with is None
                             else self._roi_mean(rois(compared_with)), dmodx=dmodx)

    def _roi_mean(self, roi: TrainingROI) -> np.ndarray:
        """The mean of an ROI's spectra as the model takes them."""
        refused: dict[str, str] = {}
        for pixels in self._model_pixels([roi], refused):
            valid = pixels.X if pixels.invalid is None else pixels.X[~pixels.invalid]
            return valid.mean(axis=0, dtype=np.float64)
        log_and_raise("ROI '{}' cannot be explained: {}", roi.name, refused[roi.roi_id])

    def _pixel_spectrum(self, name: str, frames: np.ndarray, dataset: DatasetRecord,
                        reference_correction: ReferenceCorrection, frame: int,
                        row: int) -> np.ndarray:
        """One pixel of the predicted data as the model takes it; ``frames`` holds its frame."""
        ws, run = self.project.workspace, self.record
        domain = ws.input_contracts[run.input_contract_id]
        raw = frames[:, np.newaxis, :] if frames.ndim == 2 else frames
        if raw.shape[1:] != tuple(dataset.cube_shape[1:]):
            log_and_raise("{} has frames of shape {}, the prediction {}: it was changed", name,
                          raw.shape[1:], tuple(dataset.cube_shape[1:]))
        flat, invalid = valid_rows(raw.reshape(-1, raw.shape[-1]),
                                   ignore_value(dataset.loader_metadata))
        if invalid is not None and invalid[row]:
            log_and_raise("The pixel at frame {}, row {} has no data", frame, row)
        preflight = preflight_prediction(
            project_path=self.project.path, model_record=run, input_contract=domain,
            recipe=self.recipe, dataset=dataset, reference_correction=reference_correction,
            model_registry={})
        signal = transform_spectra_to_input_contract(
            flat, dataset=dataset, reference_correction=reference_correction,
            input_contract=domain, spatial_shape=(1, dataset.cube_shape[1]),
            check_compatibility=False, valid_rows=None if invalid is None else ~invalid)
        return np.asarray(preprocess_chunk(signal, preflight)[row], dtype=np.float64)

    def _explain(self, spectrum: np.ndarray, compared: np.ndarray | None, *,
                 dmodx: bool) -> Explanation:
        blob = store.load_model_prediction_artifact(self.project.path,
                                                        self.record.model_id)
        projection = projection_of(blob)
        if projection is None:
            log_and_raise("Model '{}' has no projection data (fitted before engiNIR 1.3); refit "
                          "it for contributions", self.name)
        axis = np.asarray(blob["wavelengths"], dtype=np.float64).reshape(-1)
        if axis.size != projection.x_mean.size:
            axis = self.recipe.output_wavelengths(axis)
        return explain(blob, projection,
                       SpectralAxis(axis, self.input_contract.wavelength_unit), spectrum, compared,
                       self._explained_share(projection) if dmodx else None)

    def _explained_share(self, projection: Any) -> np.ndarray | None:
        """The share of each band the model explains; ``None`` when a calibration ROI is gone."""
        project, run_id = self.project, self.record.model_id
        if run_id in project._explained:
            return project._explained[run_id]
        ws = project.workspace
        if project.missing_rois(self.record.calibration_set_id):
            return None
        rois = [ws.rois[roi_id] for roi_id in ws.calibration_sets[self.record.calibration_set_id].roi_ids]
        excluded, refused = self.excluded_pixels, dict[str, str]()

        def fitted() -> Iterator[np.ndarray]:
            for pixels in self._model_pixels(rois, refused):
                kept = np.ones(len(pixels.X), dtype=bool)
                kept[excluded.get(pixels.roi.roi_id, np.empty(0, dtype=np.int64))] = False
                yield pixels.X[kept if pixels.invalid is None else kept & ~pixels.invalid]

        share = explained_share(projection, fitted())
        if refused:
            log_and_raise("The calibration spectra of '{}' cannot be read again: {}", self.name,
                          next(iter(refused.values())))
        project._explained[run_id] = share
        return share

    def _model_pixels(self, rois: Sequence[TrainingROI], refused: dict[str, str]
                      ) -> Iterator[ModelPixels]:
        ws = self.project.workspace
        return model_pixels(
            project_path=self.project.path, model_record=self.record, model_name=self.name,
            rois=rois, datasets=ws.datasets, reference_corrections=ws.reference_corrections,
            input_contracts=ws.input_contracts, recipes=ws.recipes, calibration_sets=ws.calibration_sets,
            refused=refused, incompatible=set(), wavelength_warnings={})

    def _prediction_inputs(self, source: str | os.PathLike[str] | np.ndarray | SpectralData, *,
                           dark, white, dark_frames, white_frames, black_level, white_level,
                           wavelength_table, unit=None
                           ) -> tuple[dict[str, Any], str, str | None, SpectralData | None]:
        """Resolve ``source`` and its reference correction for this model and run the preflight;
        the last is the data to predict, ``None`` for a file."""
        project, ws = self.project, self.project.workspace
        domain = ws.input_contracts[self.record.input_contract_id]
        recipe_id = ws.calibration_sets[self.record.calibration_set_id].preprocessing_recipe_id
        recipe = PreprocessingRecipe.from_dict(ws.recipes[recipe_id])
        if unit is not None:
            unit = _corrected_unit(unit)
        references = dict(dark=dark, white=white, dark_frames=dark_frames,
                          white_frames=white_frames, black_level=black_level,
                          white_level=white_level)
        data = None
        if _is_path(source):
            dataset, reference_correction = self._file_inputs(source, domain, references,
                                                              wavelength_table, unit)
        elif wavelength_table is not None:
            log_and_raise("A wavelength table is for files that store none; give data in memory "
                          "their wavelengths as SpectralData")
        else:
            data, dataset, reference_correction = self._memory_inputs(source, domain, references,
                                                                      unit)
        common: dict[str, Any] = dict(project_path=project.path, model_record=self.record, input_contract=domain,
                      recipe=recipe, dataset=dataset, reference_correction=reference_correction,
                      model_registry={})
        preflight_prediction(**common)
        warning = reference_levels_warning(self.record, ws.calibration_sets, ws.rois,
                                           ws.reference_corrections, reference_correction)
        if warning is not None:
            logger.warning("{}: {} (model '{}')", _source_name(source), warning, self.name)
        return common, recipe_id, warning, data

    def _file_inputs(self, path: str | os.PathLike[str], domain: InputContract,
                     references: dict[str, Any], wavelength_table: Any, unit: str | None
                     ) -> tuple[DatasetRecord, ReferenceCorrection]:
        """The dataset of a file, registered or new, and its reference correction."""
        project, ws = self.project, self.project.workspace
        registered = project._dataset_ref(_native_path(path))
        if registered is not None:
            # A file at a registered path must still be that dataset (attachment contract,
            # Mismatch validation: a non-interactive flow raises).
            mismatch = project._registered_file_mismatch(registered, _native_path(path))
            if mismatch is not None:
                log_and_raise("Not predicted: {}; add the file again under another path, or "
                              "locate the dataset's own file", mismatch)
        if registered is not None and wavelength_table is None \
                and all(value is None for value in references.values()):
            # A registered file is predicted with its own active reference correction, the one its
            # ROIs were recorded with (not a new one from the detector levels).
            dataset = registered
            reference_correction = ws.reference_corrections[ws.active_reference_correction_ids[registered.dataset_id]]
            if unit is not None and reference_correction.mode == "already_corrected" \
                    and unit != reference_correction.output_signal_unit:
                log_and_raise("{} is registered as holding {}, not {}", _native_path(path),
                              reference_correction.output_signal_unit.lower(), unit.lower())
        else:
            axis = np.asarray(domain.wavelengths, dtype=np.float32)
            model_axis = WavelengthTable(name=f"axis of model '{self.name}'", wavelengths=axis) \
                if registered is None and domain.wavelength_unit == "nm" \
                and bool(np.all(np.diff(axis) > 0)) else None
            dataset, reference_correction, _new_dataset, _new_reference_correction = project._resolve_dataset(
                path, **references, unit=domain.required_signal_unit,
                corrected_unit=unit if unit is not None else partial(
                    self._calibration_unit_for, _native_path(path), domain),
                wavelength_table=wavelength_table, model_axis=model_axis,
                binning=None if registered is not None else domain.binning)
        return dataset, reference_correction

    def _memory_inputs(self, source: Any, domain: InputContract, references: dict[str, Any],
                       unit: str | None
                       ) -> tuple[SpectralData, DatasetRecord, ReferenceCorrection]:
        """Data in memory as the model's input contract takes them (binned like the model), and
        a dataset and reference correction that describe them, by the rules of a file."""
        name = _source_name(source)
        data = _spectra_in_memory(source, domain)
        _refuse_unscaled_reflectance(name, data)
        corrected = np.dtype(data.X.dtype).kind == "f"
        if corrected:
            unit = unit or self._calibration_unit_for(name, domain)
        elif unit is not None:
            _refuse_unit_of_counts(name)
        _refuse_levels_with_references(**references)
        _refuse_unused_references(name, data, unit, **references)
        recorded = data
        binning = int(data.meta.get("binning", 1))
        if binning == 1 and domain.binning > 1:
            binning, data = domain.binning, bin_spectral_data(data, domain.binning)
        dataset = replace(
            make_dataset_record(
                data_path=name, spectral_data=data,
                source_format=str(data.meta.get("format") or domain.input_format),
                source_modality=str(data.meta.get("source_modality") or domain.source_modality)),
            binning=binning)
        if _stores_band_numbers(data) and dataset.n_bands == domain.n_bands:  # as for a file
            dataset = replace(dataset, wavelengths=np.array(domain.wavelengths, copy=True),
                              wavelength_unit=domain.wavelength_unit)
        dark, white = (
            self.project._one_reference(name, references[label], references[f"{label}_frames"],
                                        dataset.cube_shape[1:], recorded.X.shape[0], label,
                                        domain.binning, own=recorded.X)
            for label in ("dark", "white"))
        for warning in reference_frame_warnings(dark.rows, white.rows):
            logger.warning("{}: {}", name, warning)
        levels = {key: data.meta.get(key) if references[key] is None else references[key]
                  for key in ("black_level", "white_level")}
        reference_correction = make_reference_correction(
            dataset, unit=unit if corrected and unit else domain.required_signal_unit,
            already_corrected=corrected, dark=dark.data, white=white.data,
            dark_source=dark.source, white_source=white.source, **levels)
        _check_levels(reference_correction)
        return data, dataset, reference_correction

    def _calibration_unit_for(self, path: str, domain: InputContract) -> str:
        """The unit an already corrected file at ``path`` is taken to hold: that of the
        model's calibration files; refused when they disagree (dataset-reference-correction
        contract §2: ``output_signal_unit`` states what the file holds)."""
        ws = self.project.workspace
        if domain.required_correction_mode != "already_corrected":
            return domain.required_signal_unit  # the reference correction check refuses the file
        found = calibration_file_unit(self.record, ws.calibration_sets, ws.rois,
                                      ws.reference_corrections)
        if found is None:
            log_and_raise("{} holds already corrected values, and the calibration files of "
                          "model '{}' do not tell which: give unit='Reflectance' or "
                          "unit='Absorbance'", path, self.name)
        logger.info("{} holds already corrected values; taken as {}, as the calibration "
                    "files of model '{}'", path, found.lower(), self.name)
        return found


class Prediction:
    """A prediction of one model for one data file or data in memory; never stored.

    ``map``/``y_pred`` are the predictions, ``dmodx_map``/``t2_map`` the
    applicability diagnostics (``None`` for a model fitted before engiNIR 1.3:
    refit it), :meth:`interval_map` the prediction intervals,
    ``diagnostics`` the 0.95 limits and the summary, and ``provenance`` the
    record also written to the log.
    """

    def __init__(self, model: Model, result: PredictionResult,
                 data: SpectralData | None = None) -> None:
        self.model = model
        self.result = result
        self._data = data  # what was predicted, when it came from memory

    def __repr__(self) -> str:
        return f"Prediction(model={self.model.name!r}, file={self.result.dataset.source_path!r})"

    @property
    def y_pred(self) -> np.ndarray:
        """Predictions, one per spectrum in file order."""
        return _required(self.result.y_pred)

    @property
    def map(self) -> np.ndarray:
        """Predictions as an image ``(frames, height)`` (with an output axis for several targets)."""
        return _required(self.result.spatial_map)

    @property
    def dmodx_map(self) -> np.ndarray | None:
        """DModXPS per pixel as an image, or ``None`` without projection data."""
        return self.result.diagnostic_map(self.result.dmodx)

    @property
    def t2_map(self) -> np.ndarray | None:
        """T²PS per pixel as an image, or ``None`` without projection data."""
        return self.result.diagnostic_map(self.result.t2)

    def class_map(self) -> np.ndarray:
        """The class of every pixel as an image: its position in :attr:`Model.classes`, -1 for
        a pixel outside the model (above DCrit or T²Crit at 0.95) or without data."""
        if self.model.record.model_type != "PLS-DA":
            log_and_raise("Model '{}' has no classes", self.model.name)
        values = self.map
        limits = self.limits
        outside = outside_model(self.dmodx_map, self.t2_map, limits.dcrit_095, limits.t2_crit_095,
                                values.shape[:2])
        return pixel_classes(values, outside)

    def contributions(self, frame: int, row: int, of: str = "score", *, component: int = 1,
                      compared_with: str | TrainingROI | None = None) -> Contribution:
        """Which bands make a pixel of the map different.

        As :meth:`Model.contributions`, with its ``of``, ``component`` and ``compared_with``, for
        the spectrum at ``frame`` and ``row`` of the predicted scan. A file is read again for it.
        """
        return self.explain_pixel(frame, row, compared_with,
                                  dmodx=of == "dmodx").contribution(of, component)

    def explain_pixel(self, frame: int, row: int,
                      compared_with: str | TrainingROI | None = None, *,
                      dmodx: bool = True) -> Explanation:
        """A pixel of the map and what it is compared with, as :meth:`Model.explain_roi`.

        ``frame`` and ``row`` are its position in :attr:`map`; ``compared_with`` and ``dmodx`` are
        those of :meth:`Model.explain_roi`.
        """
        dataset, model = self.result.dataset, self.model
        n_frames, height = dataset.cube_shape[:2]
        if not (0 <= frame < n_frames and 0 <= row < height):
            log_and_raise("The map has frames 0..{} and rows 0..{}; got frame {}, row {}",
                          n_frames - 1, height - 1, frame, row)
        if self._data is not None:
            name, frames = dataset.source_path, self._data.X[frame:frame + 1]
        else:
            registered = dataset.dataset_id in model.project.workspace.datasets
            name = (model.project.data_file(dataset.dataset_id) if registered else None
                    ) or dataset.source_path
            frames = read_frames(name, frame, frame, dataset.binning)
        spectrum = model._pixel_spectrum(name, frames, dataset, self.result.reference_correction,
                                         frame, row)
        compared = (None if compared_with is None
                    else model._roi_mean(model.project._roi_of(compared_with)))
        return model._explain(spectrum, compared, dmodx=dmodx)

    @property
    def limits(self) -> ModelLimits:
        """The model's limits (:attr:`Model.limits`), e.g. for ``show_maps(limits=)`` of
        :class:`enginir.viewer.PredictionMapWidget`."""
        return self.model.limits

    def interval_map(self, level: float = 0.95) -> np.ndarray | None:
        """Half-width of each pixel's prediction interval at ``level``, as an image.

        The interval is ŷ ± q · s · √(1 + h) with s the model's pixel RMSEE
        and h the leverage from T²PS (ASTM E1655); pixels outside the model
        (above DCrit or T²Crit at 0.95) are NaN. ``None`` when the model has
        no interval inputs (prediction-runtime contract, Prediction
        Intervals). Computed on demand, never stored.
        """
        return self.result.diagnostic_map(self.result.half_width(level))

    @property
    def diagnostics(self) -> dict[str, Any] | None:
        """Limits (``t2_crit_095``, ``dcrit_095``) and summary over the scan."""
        return self.result.diagnostics

    @property
    def provenance(self) -> dict[str, Any]:
        """How the prediction was made, as recorded with the result."""
        return self.result.provenance

    def roi_prediction(self, layout: Sequence[GridCell]) -> RoiPrediction:
        """The pixel predictions inside each cell of ``layout`` (see :meth:`roi_statistics`)."""
        return RoiPrediction.from_maps(self.limits, layout, self.map, dmodx=self.dmodx_map,
                                       t2=self.t2_map)

    def excluded_pixels(self, exclude_dmodx: float | bool | None = None) -> np.ndarray:
        """The pixels left out of the statistics at an exclusion setting, as an image.

        The rule of :meth:`roi_statistics` (one function computes both): a pixel
        is left out when its prediction is finite and its DModXPS is strictly
        above the DModX limit at the level. Inside a cell, the True pixels are
        the ones its statistics do not use. Nothing is read but the model's
        limits.

        Parameters
        ----------
        exclude_dmodx:
            As for :meth:`roi_statistics`: a level in (0, 1); ``False`` leaves
            nothing out; ``None`` (default) the model's own setting.

        Returns
        -------
        numpy.ndarray
            Booleans ``(frames, height)``, the orientation of :attr:`map`;
            all False when nothing is excluded or the model has no projection
            data (warned).
        """
        return self.limits.excluded_pixels(self.map, self.dmodx_map, exclude_dmodx)

    def roi_statistics(self, layout: Sequence[GridCell], *,
                       exclude_dmodx: float | bool | None = None) -> RoiPredictionSummary:
        """Statistics of the predicted pixels inside each cell of ``layout``, e.g. per tablet.

        The same statistics as :meth:`Model.predict_rois` gives for stored
        prediction ROIs, computed by the same function, so a tablet has the
        same value in a script, on a production line and in the viewer.
        Nothing is predicted again and nothing is written.

        Parameters
        ----------
        layout:
            Cells with a unique ``name`` and inclusive ``frames`` and ``rows``
            ranges in the scan's pixels (binned pixels for a binned model):
            :class:`GridCell`, e.g. from :func:`roi_grid`. A cell outside the
            scan is refused.
        exclude_dmodx:
            As for :meth:`Model.predict_rois`: remove pixels above the DModX
            limit at this level; ``False`` keeps every pixel; ``None``
            (default) the model's own setting.

        Returns
        -------
        RoiPredictionSummary
            One row per cell, with the cell's ``name``; no reference values, so no RMSEP. The interval of a cell's mean is
            NaN (a scan prediction keeps no pixel scores).
        """
        summary = self.roi_prediction(layout).statistics(exclude_dmodx=exclude_dmodx)
        logger.info("Statistics of {} cell(s) of {} with model '{}'; exclusion {}",
                    len(summary.rois), self.result.dataset.source_path, self.model.name,
                    "none" if summary.exclusion is None else f"DModX {summary.exclusion}")
        return summary


def _required(values: np.ndarray | None) -> np.ndarray:
    if values is None:
        log_and_raise("The prediction holds no arrays", depth=2)
    return values


class StoredPrediction:
    """A prediction persisted by the low-level writers (``enginir.io.project_store``)."""

    def __init__(self, project: Project, record: PredictionRun) -> None:
        self.project = project
        self.record = record

    def __repr__(self) -> str:
        return f"StoredPrediction({self.record.prediction_run_id!r}, dataset={self.dataset.path!r})"

    @property
    def model(self) -> Model:
        """The model that made the prediction."""
        return Model(self.project, self.project.workspace.models[self.record.model_id])

    @property
    def dataset(self) -> Dataset:
        """The dataset that was predicted."""
        return Dataset(self.project, self.project.workspace.datasets[self.record.dataset_id])

    @property
    def y_pred(self) -> np.ndarray:
        """Predictions, one per spectrum in file order."""
        return self._artifact("y_pred")

    @property
    def map(self) -> np.ndarray:
        """Predictions as an image ``(frames, height)`` (with an output axis for several targets)."""
        return self._artifact("spatial_map")

    def _artifact(self, key: str) -> np.ndarray:
        refs = store.load_prediction_run_artifact_refs(self.project.path,
                                                       self.record.prediction_run_id, keys=(key,))
        return np.asarray(refs[key])


# -- helpers -------------------------------------------------------------------


def read_header(path: str | os.PathLike[str], binning: int = 1) -> SpectralData:
    """Return a file's :class:`~enginir.io.SpectralData` without its pixels where possible.

    EIFF, HDF5 and ENVI files are read header-only: ``cube_shape``,
    wavelengths, metadata and the pixel dtype are known, ``X`` holds no
    frames. Other formats are read completely. ``binning`` gives the binned
    shape (:func:`enginir.io.bin_blocks`).
    """
    path = os.fspath(path)
    if file_format(path) in _HEADER_FORMATS:
        return load_spectra(path, header_only=True, binning=binning)
    return load_spectra(path, binning=binning)


def read_frames(path: str | os.PathLike[str], first: int, last: int,
                binning: int = 1) -> np.ndarray:
    """Return frames ``first..last`` (inclusive) as ``(frames, height, n_bands)``.

    EIFF and HDF5 files read only those frames; other formats are read
    completely and sliced. Values keep the file's dtype; point-spectrum files
    get a height of 1. With ``binning`` the frames are counted in binned frames
    and the pixels are binned (:func:`enginir.io.bin_blocks`).
    """
    path = os.fspath(path)
    if file_format(path) in _FRAME_FORMATS:
        X = load_spectra(path, frames=slice(first, last + 1), binning=binning).X
    else:
        X = load_spectra(path, binning=binning).X[first:last + 1]
    X = np.asarray(X)
    return X[:, np.newaxis, :] if X.ndim == 2 else X


#: Longest folder part of a data file label before it is shortened in the middle.
_LABEL_FOLDER_CHARS = 40


def data_file_labels(datasets: Mapping[str, DatasetRecord], *,
                     shorten: bool = True) -> dict[str, str]:
    """A short, unique display label per dataset id (viewer identity rule).

    A dataset with a label (:meth:`Dataset.set_label`) is shown by it. Otherwise a
    data file is labelled by its file name. When several data files share
    a file name, each gets the folder that tells it apart, e.g.
    ``stream_hsi.h5 (API 10% - nozzle 0.6 mm)``: the parent folder, or more
    of the path where parent folders repeat too. Long folders are shortened
    in the middle unless that would make two labels equal (``shorten=False``
    keeps them whole, for lists with room). Labels are for display only;
    datasets are identified by id.
    """
    # Each stored path by its own syntax: a Windows path read on Linux keeps its folders.
    paths = {dataset_id: list(stored_path(ref.source_path).parts)
             if ref.source_path else [dataset_id] for dataset_id, ref in datasets.items()}
    by_name: dict[str, list[str]] = {}
    for dataset_id, parts in paths.items():
        by_name.setdefault(parts[-1].lower(), []).append(dataset_id)
    labels: dict[str, str] = {}
    named = {dataset_id: ref.label for dataset_id, ref in datasets.items()
             if getattr(ref, "label", "")}
    for ids in by_name.values():
        if len(ids) == 1:
            labels[ids[0]] = paths[ids[0]][-1]
            continue
        depth = 1  # folders above the file needed to tell this group apart
        while depth < max(len(paths[i]) - 1 for i in ids) and len(
                {"/".join(paths[i][-1 - depth:-1]) for i in ids}) < len(ids):
            depth += 1
        folders = {i: "/".join(paths[i][-1 - depth:-1]) for i in ids}
        short = {i: _shorten_middle(folder, _LABEL_FOLDER_CHARS) if shorten else folder
                 for i, folder in folders.items()}
        if len(set(short.values())) < len(ids):
            short = folders
        for i in ids:
            labels[i] = f"{paths[i][-1]} ({short[i]})" if short[i] else paths[i][-1]
    labels.update(named)
    return labels


def _shorten_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = limit - 1
    return f"{text[:keep - keep // 2]}…{text[-(keep // 2):]}"


def check_data_file_location(
    project_path: str | os.PathLike[str],
    dataset: DatasetRecord,
    rois: Iterable[TrainingROI],
    path: str | os.PathLike[str],
) -> None:
    """Check that the file at ``path`` is the data file of ``dataset``; raise ``ValueError`` if not.

    The file must have the registered format, shape, modality (if the file
    states one) and wavelength axis, and for every ROI of ``rois`` its pixels
    at the ROI's ``spatial_bounds`` must equal the raw pixels stored in the
    project. Reads only the frames the ROIs cover; writes nothing.
    """
    abs_path = _native_path(path)
    mismatch = _data_file_mismatch(project_path, dataset, rois, abs_path)
    if mismatch is not None:
        log_and_raise("{}", mismatch)


def file_axis(dataset: DatasetRecord) -> SpectralAxis:
    """The spectral axis the data file of ``dataset`` states itself.

    Band numbers 0 … n − 1 when a wavelength table gave the dataset its
    wavelengths (the file stores none), otherwise the dataset's axis.
    Compare a file with this, never with ``dataset.axis`` directly.
    """
    if dataset.wavelength_table:
        return SpectralAxis(np.arange(dataset.n_bands, dtype=np.float32), "band_index")
    return dataset.axis


def _stores_band_numbers(data: Any) -> bool:
    """Whether a file's header gives band numbers instead of wavelengths."""
    return project_axis(data.wavelengths, data.meta).unit == "band_index"


def _table_for_file(table: Any, data: Any, abs_path: str) -> WavelengthTable:
    """The wavelength table for the file at ``abs_path``: it must store none and fit its bands."""
    table = wavelength_table(table)
    if not _stores_band_numbers(data):
        log_and_raise("{} has its own wavelengths; a wavelength table is for files that store "
                      "none", abs_path, depth=2)
    n_bands = int(data.cube_shape[-1])
    if table.n_bands != n_bands:
        log_and_raise("Wavelength table '{}' has {} bands, {} has {}", table.name, table.n_bands,
                      abs_path, n_bands, depth=2)
    return table


def _header_mismatch(dataset: DatasetRecord, abs_path: str) -> str | None:
    """Why the header of the file at ``abs_path`` is not that of ``dataset``, or ``None``.

    Compares the format, the shape, the modality (if the file states one) and
    the wavelength axis (attachment contract, Mismatch validation); reads no
    pixels for EIFF, HDF5 and ENVI files.
    """
    if not os.path.isfile(abs_path):
        return f"{abs_path} does not exist"
    try:
        header = read_header(abs_path, dataset.binning)
    except (OSError, ValueError, KeyError) as exc:
        return f"{abs_path} cannot be read: {exc}"
    checks = [("format", file_format(abs_path), dataset.source_format),
              ("shape", tuple(int(n) for n in header.cube_shape), tuple(dataset.cube_shape))]
    if header.meta.get("source_modality"):
        checks.append(("modality", header.meta["source_modality"], dataset.source_modality))
    for label, now, then in checks:
        if now != then:
            return (f"{abs_path} is not this dataset: it has {label} {now!r}, the dataset "
                    f"has {then!r}")
    if not project_axis(header.wavelengths, header.meta).same_as(file_axis(dataset)):
        return f"{abs_path} is not this dataset: its wavelengths differ"
    return None


def _data_file_mismatch(project_path: str | os.PathLike[str], dataset: DatasetRecord,
                        rois: Iterable[TrainingROI], abs_path: str) -> str | None:
    """Why the file at ``abs_path`` is not the data file of ``dataset``, or ``None`` if it is."""
    mismatch = _header_mismatch(dataset, abs_path)
    if mismatch is not None:
        return mismatch
    rois = list(rois)
    if not rois:
        logger.warning("Dataset {} has no ROIs; only its format, shape and wavelengths "
                       "were compared", abs_path)
        return None
    first = min(roi.spatial_bounds[0] for roi in rois)
    last = max(roi.spatial_bounds[1] for roi in rois)
    try:
        pixels = read_frames(abs_path, first, last, dataset.binning)
    except (OSError, ValueError, KeyError) as exc:
        return f"{abs_path} cannot be read: {exc}"
    n_bands = dataset.cube_shape[2]
    for roi in rois:
        f0, f1, r0, r1 = roi.spatial_bounds
        found = store.as_roi_storage_array(
            pixels[f0 - first:f1 - first + 1, r0:r1 + 1].reshape(-1, n_bands))
        stored = store.load_roi_spectra(project_path, f"/rois/{roi.roi_id}/spectra")
        # A pixel without data (NaN) is the same pixel in both.
        if found.shape != stored.shape or not np.array_equal(found, stored, equal_nan=True):
            return (f"{abs_path} is not this dataset: the pixels of ROI '{roi.name}' differ "
                    "from the stored ones")
    logger.info("{} matches dataset '{}' ({} ROIs compared)", abs_path, dataset.dataset_id,
                len(rois))
    return None


def recipe_id_for(recipe: PreprocessingRecipe | Mapping[str, Any] | None) -> str:
    """The content-derived id of a preprocessing recipe: the same steps give the same id."""
    return _recipe_id(_as_recipe(recipe))


def recipe_for_fit(recipe: PreprocessingRecipe | Mapping[str, Any] | None,
                   rois: Mapping[str, TrainingROI],
                   target_assignments: Mapping[tuple[str, str], TargetAssignment],
                   target_id: str | None) -> PreprocessingRecipe:
    """The recipe a fit of ``target_id`` stores: its band ranges in the unit of the
    calibration ROIs' axis (:meth:`PreprocessingRecipe.in_unit`). The viewer uses it too."""
    recipe = _as_recipe(recipe)
    first = next((roi for roi_id, roi in rois.items() if roi.role == "calibration"
                  and (target_id is None or (roi_id, target_id) in target_assignments)), None)
    return recipe if first is None else recipe.in_unit(first.wavelength_unit)


def resolve_input_contract(candidate: InputContract,
                          input_contracts: Mapping[str, InputContract]
                          ) -> InputContract:
    """Return the stored input contract with the content of ``candidate``, or ``candidate``.

    Refitting with the same data and signal unit reuses the stored contract
    instead of adding an equal one with a new id.
    """
    return _existing(input_contracts.values(), candidate, _same_input_contract)


def resolve_calibration_set(
    *,
    rois: Mapping[str, TrainingROI],
    target_assignments: Mapping[tuple[str, str], TargetAssignment],
    target_id: str,
    recipe_id: str,
    calibration_sets: Mapping[str, CalibrationSet],
    target_name: str | None = None,
) -> tuple[CalibrationSet, bool]:
    """The calibration set of every ROI with a value for ``target_id``, and whether it is new.

    A stored calibration set with the same ROIs, target and recipe is reused;
    otherwise a new one is returned (not yet stored). No spectra are read.

    Raises
    ------
    ValueError
        If no ROI has a value for the target, or the labelled ROIs have
        different wavelength axes (see :func:`enginir.modeling.plan_calibration_set`).
    """
    planned = plan_calibration_set(rois=dict(rois), target_assignments=dict(target_assignments),
                              target_id=target_id, preprocessing_recipe_id=recipe_id,
                              target_name=target_name)
    stored = _existing(calibration_sets.values(), planned, _same_calibration_set)
    return stored, stored is planned


def preview_calibration_set(
    *,
    rois: Mapping[str, TrainingROI],
    target_assignments: Mapping[tuple[str, str], TargetAssignment],
    target_id: str,
    target_name: str | None = None,
) -> CalibrationSet | str:
    """The calibration set a fit of ``target_id`` would use now, or why there is none, as text.

    The rules of :func:`resolve_calibration_set` (every calibration ROI with a value,
    one wavelength axis), for a display of whether a fit is possible: it logs
    nothing, because asking is not a failed fit. The viewer asks after every
    change; :func:`resolve_calibration_set` logs and raises.
    """
    planned = _plan_calibration_set(rois=dict(rois), target_assignments=dict(target_assignments),
                               target_id=target_id, preprocessing_recipe_id="recipe_preview",
                               roi_ids=None, calibration_set_id=None, created_at=None,
                               target_name=target_name)
    return planned if isinstance(planned, str) else planned[0]


def resolve_dataset(
    datasets: Mapping[str, DatasetRecord],
    path: str | os.PathLike[str],
    data,
    *,
    dataset_id: str | None = None,
    created_at: str | None = None,
    project_path: str | os.PathLike[str] | None = None,
) -> tuple[DatasetRecord, bool]:
    """Return the registered dataset of ``path``, or a new one; and whether it is new.

    With ``project_path``, a registered dataset is also recognized at its other
    candidate paths (:func:`is_data_file_of`), so moving between platforms
    never registers a data file twice.

    ``data`` is the file's :class:`~enginir.io.SpectralData` (a header-only
    load is enough). A registered file must still have its registered
    format, shape and (if the file states one) modality; wavelength values
    are not compared. ``dataset_id`` selects or names the dataset explicitly.
    """
    abs_path = _native_path(path)
    registered = None
    if dataset_id is not None and dataset_id in datasets:
        registered = datasets[dataset_id]
        if not is_data_file_of(project_path, registered, abs_path):
            log_and_raise("Dataset '{}' is registered for {}, not {}", dataset_id,
                          registered.source_path, abs_path)
    else:
        registered = next((ref for ref in datasets.values()
                           if is_data_file_of(project_path, ref, abs_path)), None)
    if registered is None:
        return make_dataset_record(
            data_path=abs_path, spectral_data=data, dataset_id=dataset_id,
            import_timestamp=created_at), True
    # Wavelength values are metadata, not a compatibility gate (see the
    # dataset-reference-correction contract); the modality is compared when the file states it.
    checks = [("format", file_format(abs_path), registered.source_format),
              ("shape", tuple(data.cube_shape), registered.cube_shape)]
    if data.meta.get("source_modality"):
        checks.append(("modality", data.meta["source_modality"], registered.source_modality))
    for label, now, then in checks:
        if now != then:
            log_and_raise("{} has {} {!r}, but it was registered with {!r}", abs_path, label,
                          now, then)
    return registered, False


def make_reference_correction(
    dataset: DatasetRecord,
    *,
    unit: str,
    already_corrected: bool,
    dark: np.ndarray | None = None,
    white: np.ndarray | None = None,
    dark_source: FileLink | str | None = None,
    white_source: FileLink | str | None = None,
    black_level: float | None = None,
    white_level: float | None = None,
    created_at: str | None = None,
) -> ReferenceCorrection:
    """Build the reference correction of ``dataset`` by the contract rules.

    ``unit="DN"`` keeps raw counts; already corrected (floating-point) data are
    imported as they are; otherwise counts are corrected with the dark and
    white reference spectra ``(height, n_bands)`` or, without them, with
    ``black_level``/``white_level`` (default :data:`DEFAULT_BLACK_LEVEL` and
    :data:`DEFAULT_WHITE_LEVEL`).
    """
    if (dark is None) != (white is None):
        log_and_raise("Give both dark and white references, or neither")
    fields: dict[str, Any] = dict(dark_ref_source=None, white_ref_source=None,
                                  dark_ref_data=None, white_ref_data=None,
                                  black_level=None, white_level=None)
    if unit == "DN":
        mode = "raw_dn"
    elif already_corrected:
        mode = "already_corrected"
    else:
        mode = "dark_white_reference"
        if dark is not None and white is not None:
            fields.update(dark_ref_data=np.asarray(dark, dtype=np.float32),
                          white_ref_data=np.asarray(white, dtype=np.float32),
                          dark_ref_source=dark_source, white_ref_source=white_source)
        else:
            fields.update(
                black_level=float(DEFAULT_BLACK_LEVEL if black_level is None else black_level),
                white_level=float(DEFAULT_WHITE_LEVEL if white_level is None else white_level))
    return ReferenceCorrection(reference_correction_id=new_id(), dataset_id=dataset.dataset_id, mode=mode,
                           output_signal_unit=unit, created_at=created_at or now_iso(), **fields)


def _refuse_levels_with_references(*, black_level: float | None, white_level: float | None,
                                   **references: Any) -> None:
    if (black_level is not None or white_level is not None) \
            and any(value is not None for value in references.values()):
        log_and_raise("Detector levels correct without references; do not combine "
                      "black_level/white_level with dark/white references", depth=2)


def _refuse_unit_of_counts(name: str) -> NoReturn:
    log_and_raise("unit= names what already corrected (floating-point) values are; {} holds raw "
                  "counts, which are converted to the model's unit", name, depth=2)


def _refuse_unscaled_reflectance(name: str, data: SpectralData) -> None:
    factor = reflectance_scale_factor(data.meta) if np.dtype(data.X.dtype).kind == "f" else None
    if factor is not None:
        log_and_raise("{} holds floating-point values with 'reflectance scale factor = {:g}' in "
                      "its header; they would be taken as reflectance {:g} times too large. Divide "
                      "the values by the factor, or remove the field if the values are already "
                      "divided", name, factor, factor, depth=2)


def _check_levels(reference_correction: ReferenceCorrection) -> None:
    black, white = reference_correction.black_level, reference_correction.white_level
    if black is not None and white is not None and not white > black:
        log_and_raise("The white level ({:g}) must be above the black level ({:g})", white, black,
                      depth=2)


def _is_path(source: Any) -> TypeGuard[str | os.PathLike[str]]:
    return isinstance(source, (str, os.PathLike))


def _source_name(source: Any) -> str:
    """The absolute path of a file to predict, or what data in memory are called in messages."""
    return _native_path(source) if _is_path(source) else "the scan in memory"


def _spectra_in_memory(source: Any, domain: InputContract) -> SpectralData:
    """``source`` as whole :class:`~enginir.io.SpectralData`: an array has the model's axis."""
    if isinstance(source, np.ndarray):
        source = SpectralData(np.atleast_2d(source), np.asarray(domain.wavelengths),
                              {"x_units": domain.wavelength_unit})
    elif not isinstance(source, SpectralData):
        log_and_raise("Predict a file (its path), a NumPy array or SpectralData, not {}",
                      type(source).__name__, error=TypeError, depth=3)
    X = np.atleast_2d(np.asarray(source.X))
    if X.ndim > 3 or X.dtype.kind not in "uif" or not X.size:
        log_and_raise("Data to predict are spectra (n, n_bands) or a cube (frames, rows, n_bands) "
                      "of numbers, got shape {} of {}", X.shape, X.dtype, depth=3)
    # The shape is that of X: a cut-out of loaded data still names the file's.
    meta = {key: value for key, value in (source.meta or {}).items()
            if key not in ("source_shape", "frames_total")}
    return SpectralData(X, np.asarray(source.wavelengths), meta)


def _frames_done(progress: Callable[[int, int], None], n_frames: int
                 ) -> Callable[[PredictionProgressEvent], None]:
    """The prediction service's events as ``progress(frames_done, frames)``, once per step."""
    last = -1

    def report(event: PredictionProgressEvent) -> None:
        nonlocal last
        done = n_frames * event.completed // event.total if event.total else 0
        if done != last:
            last = done
            progress(done, n_frames)

    return report


def _refuse_unused_references(path: str, data: SpectralData, unit: str | None,
                              **given: Any) -> None:
    """Refuse references or detector levels that the reference correction would not use.

    A floating-point file holds values already corrected, and ``unit="DN"`` keeps raw counts:
    neither takes reference context (dataset-reference-correction contract), and dropping
    what was given silently read raw counts in a float file as absorbance.
    """
    named = [name for name, value in given.items() if value is not None]
    if not named:
        return
    if np.dtype(data.X.dtype).kind == "f":
        log_and_raise("{} holds floating-point values, which are taken as already corrected; "
                      "it takes no {}. Leave them out, or convert the file to raw counts first",
                      path, ", ".join(named), depth=3)
    if unit == "DN":
        log_and_raise("Raw counts (DN) of {} are kept as they are; they take no {}", path,
                      ", ".join(named), depth=3)


def resolve_reference_correction(
    dataset: DatasetRecord,
    reference_corrections: Mapping[str, ReferenceCorrection],
    reference_correction: ReferenceCorrection,
) -> tuple[ReferenceCorrection, bool]:
    """Return the stored reference correction with the content of ``reference_correction``, or it; and whether it is new.

    ``reference_correction`` is moved to ``dataset`` (and given an id if it has none).
    """
    candidate = replace(reference_correction, dataset_id=dataset.dataset_id,
                        reference_correction_id=reference_correction.reference_correction_id or new_id(),
                        created_at=reference_correction.created_at or now_iso())
    existing = next((cal for cal in reference_corrections.values() if cal.same_content_as(candidate)),
                    None)
    return (existing, False) if existing is not None else (candidate, True)


def reference_levels_warning(
    model_record: ModelRecord,
    calibration_sets: Mapping[str, CalibrationSet],
    rois: Mapping[str, TrainingROI],
    reference_corrections: Mapping[str, ReferenceCorrection],
    reference_correction: ReferenceCorrection,
) -> str | None:
    """A warning when a file corrected with detector levels is predicted by a model whose
    calibration ROIs were corrected with measured dark and white references, else ``None``.

    The input contract accepts both (dataset-reference-correction contract): scalar
    levels count as references. They are not the same correction, so predictions can be
    biased (decided 2026-12-02: a warning, not a refusal). In memory only.
    """
    if reference_correction.mode != "dark_white_reference" \
            or reference_correction.dark_ref_data is not None \
            or reference_correction.black_level is None:
        return None
    calibration_set = calibration_sets.get(model_record.calibration_set_id)
    roi_ids = () if calibration_set is None else calibration_set.roi_ids
    measured = any(
        reference_corrections[rois[roi_id].reference_correction_id].dark_ref_data is not None
        for roi_id in roi_ids
        if roi_id in rois and rois[roi_id].reference_correction_id in reference_corrections)
    if not measured:
        return None
    levels = (f"{reference_correction.black_level:g} / {reference_correction.white_level:g}")
    defaults = (reference_correction.black_level == DEFAULT_BLACK_LEVEL
                and reference_correction.white_level == DEFAULT_WHITE_LEVEL)
    return (f"the model was fitted on spectra corrected with measured dark and white "
            f"references; this file is corrected with detector levels {levels}"
            f"{' (the defaults)' if defaults else ''}, so its predictions can be biased")


#: The signals a model can work in (``required_signal_unit``).
SIGNAL_UNITS = ("Absorbance", "Reflectance", "DN")


def signal_unit_problem(reference_correction: ReferenceCorrection, unit: str) -> str | None:
    """Why data with ``reference_correction`` cannot be modelled in ``unit``, or ``None``.

    A model in raw counts (DN) needs raw-count data; data with references,
    detector levels or corrected values are modelled as reflectance or
    absorbance (dataset-reference-correction contract). The viewer asks it
    before building a domain, so a readiness check logs no refused domain.
    """
    if (unit == "DN") == (reference_correction.mode == "raw_dn"):
        return None
    if unit == "DN":
        return ("models on raw counts (DN) need datasets without reference correction; "
                "these ROIs have references, detector levels or corrected values, so "
                "choose Reflectance or Absorbance")
    return (f"these ROIs hold raw counts without references or detector levels, so a "
            f"model in {unit} is not possible; choose Raw counts (DN)")


def training_input_contract(
    calibration_set: CalibrationSet,
    rois: Mapping[str, TrainingROI],
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    unit: str | None = None,
) -> InputContract:
    """The one input contract of every calibration ROI of ``calibration_set``, in ``unit``.

    ``unit`` (``"Absorbance"``, ``"Reflectance"`` or ``"DN"``) defaults to the
    unit of the ROIs' reference corrections. Every ROI is checked: one that
    cannot give ``unit`` (:func:`signal_unit_problem`) or needs a different
    domain (file format, reference correction mode, wavelengths, binning) is
    refused with its name, since one model has one input contract. The rule
    of :meth:`Project.fit` and of the viewer's fit. No spectra are read.
    """
    domain, problem = _training_domain(calibration_set, rois, datasets, reference_corrections, unit)
    if domain is None:
        log_and_raise("{}", problem)
    return domain


def training_input_contract_problem(
    calibration_set: CalibrationSet,
    rois: Mapping[str, TrainingROI],
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    unit: str | None = None,
) -> str | None:
    """Why :func:`training_input_contract` would refuse, or ``None``; nothing is logged
    (the viewer asks it for its readiness line)."""
    return _training_domain(calibration_set, rois, datasets, reference_corrections, unit)[1]


def _training_domain(calibration_set, rois, datasets, reference_corrections, unit
                     ) -> tuple[InputContract | None, str | None]:
    if unit is not None and unit not in SIGNAL_UNITS:
        return None, f"unit must be one of {', '.join(SIGNAL_UNITS)}, got {unit!r}"
    first: tuple[TrainingROI, InputContract] | None = None
    checked: set[tuple[str, str]] = set()  # a domain depends on these two and the unit only
    for roi_id in calibration_set.roi_ids:
        roi = rois.get(roi_id)
        if roi is None:
            return None, f"ROI '{roi_id}' of the calibration set is not in the project"
        context = (roi.dataset_id, roi.reference_correction_id)
        if context in checked:
            continue
        checked.add(context)
        reference_correction = reference_corrections.get(roi.reference_correction_id)
        dataset = datasets.get(roi.dataset_id)
        if reference_correction is None or dataset is None:
            return None, (f"ROI '{roi.name}' has no dataset or reference correction in the "
                          "project")
        wanted = unit or reference_correction.output_signal_unit
        problem = signal_unit_problem(reference_correction, wanted)
        if problem is not None:
            return None, f"{problem} (ROI '{roi.name}')"
        domain = InputContract.for_training_data(
            dataset=dataset, reference_correction=reference_correction,
            required_signal_unit=wanted)
        if first is None:
            first = (roi, domain)
        elif not _same_signal(first[1], domain):
            return None, (f"ROI '{roi.name}' was recorded with a different signal (format, "
                          f"unit, reference correction or wavelengths) than ROI "
                          f"'{first[0].name}'; one model needs one input contract")
    if first is None:
        return None, f"The calibration set '{calibration_set.calibration_set_id}' has no ROI"
    return first[1], None


def calibration_file_unit(
    model_record: ModelRecord,
    calibration_sets: Mapping[str, CalibrationSet],
    rois: Mapping[str, TrainingROI],
    reference_corrections: Mapping[str, ReferenceCorrection],
) -> str | None:
    """What the already corrected calibration files of ``model_record`` held, when they agree.

    ``"Reflectance"`` or ``"Absorbance"``, from the reference corrections of the
    model's calibration ROIs (no array is read); ``None`` when the model was
    calibrated on raw counts, its files held different units, or none of its
    ROIs is left. The default unit of an already corrected file predicted with
    the model (dataset-reference-correction contract §2).
    """
    calibration_set = calibration_sets.get(model_record.calibration_set_id)
    if calibration_set is None:
        return None
    units = {reference_corrections[roi.reference_correction_id].output_signal_unit
             for roi_id in calibration_set.roi_ids
             if (roi := rois.get(roi_id)) is not None
             and roi.reference_correction_id in reference_corrections
             and reference_corrections[roi.reference_correction_id].mode == "already_corrected"}
    return units.pop() if len(units) == 1 else None


def calibration_orientation(
    model_record: ModelRecord,
    calibration_sets: Mapping[str, CalibrationSet],
    datasets: Mapping[str, DatasetRecord],
) -> tuple[bool, bool] | None:
    """How the calibration datasets of ``model_record`` are shown, when they all agree.

    ``(flip_frames, flip_rows)`` of the datasets of the model's calibration set
    (:meth:`Dataset.set_orientation`); ``None`` when they are shown differently or
    none of them is left in the project. Read from the calibration set's datasets,
    not its ROIs, so a model copied without ROIs (``Project.copy_model(rois=False)``)
    keeps it. No array is read. The orientation a scan to predict with the model
    starts in (project-dataset-attachment contract, display orientation).
    """
    calibration_set = calibration_sets.get(model_record.calibration_set_id)
    if calibration_set is None:
        return None
    flips = {(dataset.flip_frames, dataset.flip_rows)
             for dataset_id in calibration_set.dataset_ids
             if (dataset := datasets.get(dataset_id)) is not None}
    return flips.pop() if len(flips) == 1 else None


def _corrected_unit(unit: str) -> str:
    """``unit`` of an already corrected file, ``"Reflectance"`` or ``"Absorbance"``."""
    if unit not in ("Reflectance", "Absorbance"):
        log_and_raise("unit must be 'Reflectance' or 'Absorbance' (what an already corrected "
                      "file holds), got {!r}", unit, depth=2)
    return unit


def resolve_prediction_reference_correction(
    dataset: DatasetRecord,
    reference_corrections: Mapping[str, ReferenceCorrection],
    active_reference_correction_ids: Mapping[str, str],
    reference_correction: ReferenceCorrection | None,
) -> tuple[ReferenceCorrection, bool]:
    """The reference correction to predict ``dataset`` with, and whether it is new.

    An explicit ``reference_correction`` is resolved like :func:`resolve_reference_correction`;
    otherwise the dataset's active reference correction is used.
    """
    if reference_correction is not None:
        return resolve_reference_correction(dataset, reference_corrections, reference_correction)
    active_id = active_reference_correction_ids.get(dataset.dataset_id)
    if active_id and active_id in reference_corrections:
        return reference_corrections[active_id], False
    log_and_raise("Prediction dataset '{}' has no reference correction yet; explicit reference correction required",
                  dataset.dataset_id)


def _roi_references(reference_correction: ReferenceCorrection, bounds: tuple[int, int, int, int]
                    ) -> tuple[np.ndarray, np.ndarray] | None:
    """The dark and white spectra of each sensor row of an ROI (rows ``r0..r1``),
    ``(rows, n_bands)``, or ``None`` for a correction without reference spectra."""
    dark, white = reference_correction.dark_ref_data, reference_correction.white_ref_data
    if dark is None or white is None:
        return None
    _f0, _f1, r0, r1 = bounds

    def rows_of(reference: np.ndarray) -> np.ndarray:
        reference = np.asarray(reference, dtype=np.float32)
        if reference.ndim == 1:  # one spectrum for every row
            return np.broadcast_to(reference, (r1 - r0 + 1, reference.size))
        return reference[r0:r1 + 1]

    return rows_of(dark), rows_of(white)


def make_roi(
    dataset: DatasetRecord,
    reference_correction: ReferenceCorrection,
    *,
    name: str,
    frames: tuple[int, int],
    rows: tuple[int, int],
    pixels: np.ndarray,
    preview_recipe: PreprocessingRecipe | None = None,
    created_at: str | None = None,
    grid_cell: GridCell | None = None,
    role: str = "calibration",
) -> tuple[TrainingROI, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    """Build an ROI of ``dataset`` from its frames ``pixels`` ``(frames, height, n_bands)``.

    ``frames`` and ``rows`` are inclusive ``(first, last)`` ranges; ``pixels``
    holds exactly the frames ``frames``. Returns the ROI, its spectra
    ``(n_pixels, n_bands)`` in the file's dtype and, for reference corrections with
    reference spectra, the dark and white spectra of its sensor rows ``(rows, n_bands)``.
    ``preview_recipe`` records the preprocessing shown while the ROI was
    drawn; ``grid_cell`` records the grid position and layout of an ROI made
    by :func:`roi_grid`.
    """
    n_frames, height, n_bands = dataset.cube_shape
    f0, f1 = _index_range(frames, n_frames, "frames")
    r0, r1 = _index_range(rows, height, "rows")
    if np.shape(pixels)[0] != f1 - f0 + 1:
        log_and_raise("pixels hold {} frames, but frames {}..{} are {}", np.shape(pixels)[0],
                      f0, f1, f1 - f0 + 1)
    spectra = np.asarray(pixels)[:, r0:r1 + 1].reshape(-1, n_bands)
    refs = _roi_references(reference_correction, (f0, f1, r0, r1))
    created_at = created_at or now_iso()
    recipe = preview_recipe or PreprocessingRecipe()
    roi = TrainingROI(
        roi_id=new_id(), role=check_roi_role(role), dataset_id=dataset.dataset_id,
        reference_correction_id=reference_correction.reference_correction_id, name=name,
        wavelengths=dataset.wavelengths, wavelength_unit=dataset.wavelength_unit,
        n_pixels=int(spectra.shape[0]),
        spatial_bounds=(f0, f1, r0, r1), source_file=dataset.source_path, created_at=created_at,
        provenance={"dataset_id": dataset.dataset_id,
                    "reference_correction_id": reference_correction.reference_correction_id,
                    "signal_unit": reference_correction.output_signal_unit,
                    "preview_recipe_summary": _recipe_label(recipe) if preview_recipe else "none",
                    "created_at": created_at, **(recipe.to_dict() if preview_recipe else {}),
                    **({"grid_position": grid_cell.position, "grid": grid_cell.grid}
                       if grid_cell is not None else {})},
    )
    return roi, spectra, refs


def _native_path(path: str | os.PathLike[str]) -> str:
    """Absolute path with this system's separators (projects move between systems)."""
    native = os.fspath(path).replace("\\", os.sep).replace("/", os.sep)
    return os.path.abspath(os.path.normpath(native))


def _same_path(left: str, right: str) -> bool:
    return os.path.normcase(_native_path(left)) == os.path.normcase(_native_path(right))


def is_data_file_of(project_path: str | os.PathLike[str] | None, dataset: DatasetRecord,
                    path: str | os.PathLike[str]) -> bool:
    """Whether ``path`` names the data file of ``dataset`` at any of its candidate paths.

    A file opened at ``Z:\\…`` is the dataset registered at ``/mnt/z/…`` (and the
    other way round), and a path next to the project is its ``relative_path``.
    Compares paths only; no file is opened. Without ``project_path`` only the
    stored path is compared.
    """
    abs_path = _native_path(path)
    if _same_path(dataset.source_path, abs_path):
        return True
    if project_path is None:
        return False
    return any(_same_path(candidate.path, abs_path) for candidate in data_file_candidates(
        project_path, dataset.source_path, dataset.relative_path))


def _source(reference) -> FileLink | None:
    return None if reference is None or isinstance(reference, np.ndarray) \
        else _file_link(os.path.abspath(os.fspath(reference)))


def _file_link(path: str, first_frame: int | None = None,
               last_frame: int | None = None) -> FileLink:
    """The link to a file read just now, with its size and time."""
    size, modified_at = file_stamp(path)
    return FileLink(path, first_frame=first_frame, last_frame=last_frame, size_bytes=size,
                    modified_at=modified_at)


def roi_mean_spectrum(project: Project, roi: TrainingROI, unit: str,
                      axis: SpectralAxis) -> np.ndarray:
    """The mean spectrum of an ROI in ``unit``, corrected with its own references, to be
    compared with spectra on ``axis``; refused when it cannot give them."""
    if not roi.axis.same_as(axis):
        log_and_raise("ROI '{}' has other wavelengths than the image", roi.name)
    ws = project.workspace
    summaries, skipped = roi_spectrum_summaries(
        project.path, [roi], datasets=ws.datasets,
        reference_corrections=ws.reference_corrections, signal_unit=unit)
    if roi.roi_id not in summaries:
        log_and_raise("ROI '{}' cannot be compared: {}", roi.name, skipped[roi.roi_id])
    return summaries[roi.roi_id].mean


def own_reference_frames(reference_correction: ReferenceCorrection | None,
                         path: str | os.PathLike[str] | None) -> tuple[tuple[int, int], ...]:
    """The frames of the data file ``path`` its dark and white references were taken from.

    ``(first, last)`` per reference, both included; empty when the references come
    from other files or there are none. These frames show the references
    themselves, not the sample (e.g. not counted as above white).
    """
    if reference_correction is None or path is None:
        return ()
    own = os.path.normcase(os.path.abspath(os.fspath(path)))
    frames = []
    for source in (reference_correction.dark_ref_source, reference_correction.white_ref_source):
        if source is not None and source.frames is not None \
                and os.path.normcase(os.path.abspath(source.path)) == own:
            frames.append(source.frames)
    return tuple(frames)


def _frame_range(frames: tuple[int, int], n_frames: int, label: str) -> tuple[int, int]:
    first, last = (int(frames[0]), int(frames[1]))
    if not 0 <= first <= last < n_frames:
        log_and_raise("The {} reference frames {}..{} are outside the file's {} frames", label,
                      first, last, n_frames, depth=3)
    return first, last


#: Share of the counts between dark and white by which a row may change over a reference's frames.
UNEVEN_FRAME_SHARE = 0.05
#: Frames over which such a change is smoothed first: a dust speck or scratch on the standard
#: darkens a row for a few frames, which the average levels out.
UNEVEN_FRAME_WINDOW = 25


class _ReadReference(NamedTuple):
    """A dark or white reference as read: its spectra, its source, and the
    :func:`row_means` of the averaged frames with the number of the first one."""

    data: np.ndarray | None = None
    source: FileLink | None = None
    rows: tuple[np.ndarray, int] | None = None


def row_means(raw: np.ndarray) -> np.ndarray:
    """The mean counts of a reference per frame and camera row, ``(frames, rows)``."""
    raw = np.asarray(raw)
    return (raw if raw.ndim == 3 else raw[np.newaxis]).mean(axis=2)


def reference_frame_warnings(dark: tuple[np.ndarray, int] | None,
                             white: tuple[np.ndarray, int] | None) -> list[str]:
    """What to check when the averaged frames of a reference do not show it in every row.

    ``dark`` and ``white`` are the :func:`row_means` of the two references, each with
    the number of its first frame. Every camera row is compared with itself, since rows
    respond differently to light: a white frame is uneven when a row is darker than its
    typical white, the median of its bright frames, by more than
    :data:`UNEVEN_FRAME_SHARE` of the counts between dark and white (a dark frame: brighter
    than its typical dark). The brightest frame would not do: a used standard varies by
    several percent from scratches and dust, and what lasts only a few frames
    (:data:`UNEVEN_FRAME_WINDOW`) does not count. At the edges of a round white standard only the
    middle rows are white. The longest run of even frames is named.
    """
    if dark is None or white is None:
        return []
    from scipy.ndimage import median_filter

    low, high = float(np.min(dark[0])), float(np.max(white[0]))
    limit = UNEVEN_FRAME_SHARE * abs(high - low)

    def typical(means: np.ndarray, bright: bool) -> np.ndarray:
        """Per row the median of its frames on the bright (dark) side of its own middle."""
        middle = (low + means.max(axis=0)) / 2 if bright else (means.min(axis=0) + high) / 2
        with np.errstate(invalid="ignore"):
            return np.nanmedian(np.where(means >= middle if bright else means <= middle, means,
                                         np.nan), axis=0)

    warnings = []
    for label, change, (means, first), off in (
            ("Dark", "brighter", dark, dark[0] - typical(dark[0], bright=False)),
            ("White", "darker", white, typical(white[0], bright=True) - white[0])):
        lasting = median_filter(off, size=(UNEVEN_FRAME_WINDOW, 1), mode="nearest")
        uneven = (lasting > limit).any(axis=1)
        if not uneven.any():
            continue
        edges = np.flatnonzero(np.diff(np.concatenate(([True], uneven, [True])).astype(int)))
        runs = edges.reshape(-1, 2)  # start and end of each run of even frames
        advice = "no frame is even in every row"
        if len(runs):
            start, end = runs[np.argmax(runs[:, 1] - runs[:, 0])]
            advice = f"frames {first + start} to {first + end - 1} are even in every row"
        warnings.append(f"{label} reference: in {int(uneven.sum())} of {len(means)} frames some "
                        f"rows are {change} than in the others; {advice}")
    return warnings


def _reference(source, sensor_shape: tuple[int, ...], label: str,
               binning: int = 1) -> np.ndarray:
    """A dark or white reference ``(rows, bands)`` for a sensor of ``sensor_shape``.

    A cube is averaged over its frames. With ``binning`` the reference is read
    per detector row and its rows are averaged like a binned dataset's
    (:func:`enginir.io.bin_rows`).
    """
    ref = np.asarray(source)
    if ref.ndim == 3:
        ref = ref.mean(axis=0)
    if binning > 1 and ref.ndim == 2:
        ref = bin_rows(ref, binning)
    if ref.shape != tuple(sensor_shape):
        log_and_raise("The {} reference has shape {}, the sensor {}", label, ref.shape,
                      tuple(sensor_shape), depth=3)
    return ref.astype(np.float32)


def _index_range(value: tuple[int, int], size: int, name: str) -> tuple[int, int]:
    first, last = (int(v) for v in value)
    if not 0 <= first <= last < size:
        log_and_raise("{} must be an inclusive range (first, last) within 0..{}, got {}", name,
                      size - 1, value, depth=2)
    return first, last


def _as_recipe(recipe: PreprocessingRecipe | Mapping[str, Any] | None) -> PreprocessingRecipe:
    if recipe is None:
        return PreprocessingRecipe()
    if isinstance(recipe, PreprocessingRecipe):
        return recipe
    return PreprocessingRecipe.from_dict(dict(recipe))


def _recipe_id(recipe: PreprocessingRecipe) -> str:
    """An id derived from the recipe's content, so identical recipes are stored once."""
    content = {key: value for key, value in recipe.to_dict().items()
               if key != "bands_unit" or value}  # without ranges the ids of engiNIR 1.x
    text = json.dumps(content, sort_keys=True)
    return "recipe_" + hashlib.sha256(text.encode()).hexdigest()[:12]


def _model_size_label(model_type: str, n_components: object) -> str:
    """``"PLS 7 LV"``, ``"O-PLS 1 + 6 LV"``, ``"PCR 5 PC"`` (terminology contract, LV, PC); the
    type alone without a size."""
    name = MODEL_TYPE_NAMES.get(model_type, model_type)
    if not isinstance(n_components, (int, np.integer)):
        return name
    if model_type == "OPLS":
        return f"{name} 1 + {int(n_components) - 1} LV"
    return f"{name} {n_components} {'PC' if model_type in ('PCR', 'PCA') else 'LV'}"


def _recipe_label(recipe: PreprocessingRecipe) -> str:
    steps = ["AsLS"] if recipe.asls else []
    if recipe.filter != "none":
        sg = {"sg_smooth": "SG", "sg_d1": "SG 1st der.", "sg_d2": "SG 2nd der."}[recipe.filter]
        steps.append(sg if recipe.sg_edges == "drop" else f"{sg} (edges kept)")
    steps += [label for label, on in (("SNV", recipe.snv), ("MSC", recipe.msc),
                                      ("EMSC", recipe.emsc), ("detrend", recipe.detrend),
                                      ("bands", recipe.has_band_selection)) if on]
    return " + ".join(steps) or "raw"


def _same_calibration_set(a: CalibrationSet, b: CalibrationSet) -> bool:
    return (set(a.roi_ids) == set(b.roi_ids) and a.target_id == b.target_id
            and a.preprocessing_recipe_id == b.preprocessing_recipe_id)


def _same_input_contract(a: InputContract, b: InputContract) -> bool:
    """The same requirements, the axis in the same unit."""
    return a.wavelength_unit == b.wavelength_unit and _same_signal(a, b)


def _same_signal(a: InputContract, b: InputContract) -> bool:
    """The same requirements; the same bands may be given in nm by one, in cm⁻¹ by the other."""
    def content(domain: InputContract) -> dict[str, Any]:
        return {k: v for k, v in domain.to_dict().items() if k not in (
            "input_contract_id", "created_at", "wavelengths", "wavelength_unit")}

    return content(a) == content(b) and a.axis.same_as(b.axis)


#: What :attr:`Model.target` gives for a PCA.
_NO_TARGET = TargetDefinition(target_id="none", name="Scores", unit="", value_type="float",
                              missing_value_policy="allowed",
                              created_at="2026-01-01T00:00:00+00:00")


def _existing(objects, candidate, same):
    """Return the stored object with the content of ``candidate``, or ``candidate``."""
    return next((obj for obj in objects if same(obj, candidate)), candidate)


def _by_id_or_name(name: object, object_id: str | None, kind: str) -> bool:
    """Whether a lookup is by id; exactly one of name and id must be given."""
    if (name is None) == (object_id is None):
        log_and_raise("Give the {}'s name or its id, not both or neither", kind,
                      error=TypeError, depth=3)
    return object_id is not None


def _stored_value(target: TargetDefinition, value: float | str) -> float:
    """A value as it is stored: a class by its name becomes its position."""
    if target.is_class:
        return float(target.class_position(value) if isinstance(value, str) else value)
    if isinstance(value, str):
        log_and_raise("The values of target '{}' are numbers, got {!r}", target.name, value,
                      depth=2)
    return float(value)


def _edits(count: int, what: str) -> str:
    """``"A target value"`` or ``"3 target values"``: a queued edit's name in a message."""
    return f"A {what}" if count == 1 else f"{count} {what}s"


def _with_id(objects: Mapping[str, Any], object_id: str | None, kind: str):
    if object_id not in objects:
        log_and_raise("No {} with id '{}'", kind, object_id, error=NotFoundError, depth=3)
    return objects[str(object_id)]


def _by_name(objects, kind: str, id_field: str, key=lambda obj: obj.name) -> dict[str, Any]:
    """Objects by name; refuses repeated names instead of silently keeping one of them."""
    named: dict[str, Any] = {}
    repeated: dict[str, list[str]] = {}
    for obj in objects:
        name = key(obj)
        if name in named:
            repeated.setdefault(name, [getattr(named[name], id_field)]).append(
                getattr(obj, id_field))
        named[name] = obj
    if repeated:
        log_and_raise("{} names repeat ({}); use the objects by id instead (project.workspace)",
                      kind, "; ".join(f"'{name}': {ids}" for name, ids in repeated.items()),
                      error=NotFoundError, depth=3)
    return named


def _one_named(objects, name: str, kind: str):
    id_field = {"ROI": "roi_id", "target": "target_id"}[kind]
    return _only([obj for obj in objects if obj.name == name], name, kind, id_field=id_field)


def _only(matches: list, name: str, kind: str, *, id_field: str):
    if not matches:
        log_and_raise("No {} called '{}'", kind, name, error=NotFoundError, depth=3)
    if len(matches) > 1:
        log_and_raise("{} {}s share the name '{}' (ids {}); address them by id", len(matches),
                      kind, name, [getattr(obj, id_field) for obj in matches], error=NotFoundError,
                      depth=3)
    return matches[0]


def _metric_differences(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Numeric metrics that differ between two models: ``{name: (before, after)}``."""
    differences: dict[str, Any] = {}
    for key, value in before.items():
        other = after.get(key)
        if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
            if not isinstance(other, (int, float, np.number)) or not np.isclose(
                    float(value), float(other), rtol=1e-6, atol=1e-12, equal_nan=True):
                differences[key] = (value, other)
    return differences


def _summary(metrics: Mapping[str, Any]) -> str:
    return ", ".join(f"{key}={metrics[key]:.3g}" for key in ("rmsecv", "r2", "bias",
                                                             "balanced_accuracy", "r2x")
                     if isinstance(metrics.get(key), (int, float)))
