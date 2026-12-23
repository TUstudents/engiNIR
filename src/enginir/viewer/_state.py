"""ViewerState — central data hub for the HSI viewer.

All panels read from and write to this object exclusively.  No maths lives
in the panels; all derived data is computed here.
"""

from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from .._workflow import (
    ComputedFit,
    DEFAULT_BLACK_LEVEL,
    DEFAULT_WHITE_LEVEL,
    Dataset,
    Project,
    data_file_labels,
    is_data_file_of,
)
from ..project import (
    ReferenceCorrection,
    DatasetRecord,
    ModelRecord,
    CalibrationSet,
    InputContract,
    TargetAssignment,
    TargetDefinition,
    TrainingROI,
)
from ..preprocessing import PreprocessingRecipe
from ..preprocessing.recipe import SG_FILTERS
from .._axis import SpectralAxis, project_axis
from ..prediction import PredictionResult, RoiPredictionSummary
from .._checks import log_and_raise
from ..errors import NotFoundError
from .._logging import get_logger
from .._tables import ValueImport
from .._write_queue import WriteQueue, write_queue
from ..io._backups import back_up_before_write, keep_backups, needs_backup
from ..io._no_data import ignore_value, ignored_pixels
from ..io.project_store import as_roi_storage_array
from ..project._data_paths import DataFileCandidate, moved_path
from ..project._ids import now_iso

logger = get_logger(__name__)


__all__ = [
    "look_up_data_files",
    "DEFAULT_BLACK_LEVEL",
    "DEFAULT_SOURCE_MODALITY",
    "DEFAULT_WHITE_LEVEL",
    "PredictionJobContext",
    "ProjectState",
    "ViewerState",
    "signal_label",
]

# Default acquisition modality for viewer-imported datasets when the loader
# does not populate ``meta["source_modality"]``. The library is NIR-focused;
# DatasetRecord requires a non-empty modality string.
DEFAULT_SOURCE_MODALITY: str = "NIR"
_EPS = 1e-10
_WORKING_DTYPE = np.float32
#: Predictions kept in memory in one viewer session (newest last); older ones are dropped.
SESSION_PREDICTIONS = 3


def signal_label(unit: str) -> str:
    """The shown name of a signal unit: ``"DN"`` is "Raw counts (DN)" (terminology contract)."""
    return "Raw counts (DN)" if unit == "DN" else unit


@dataclass(slots=True)
class PredictionJobContext:
    """Snapshot of the project state needed to compute one prediction run."""

    project_path: str
    model_record: ModelRecord
    input_contract: InputContract
    preprocessing_recipe_id: str
    recipe: PreprocessingRecipe
    datasets: dict[str, DatasetRecord]
    reference_corrections: dict[str, ReferenceCorrection]
    active_reference_correction_ids: dict[str, str]
    model_registry: dict[str, Any]


#: Every live project mirror of this process, to refresh windows on the same project.
_OPEN_STATES: weakref.WeakSet[ProjectState] = weakref.WeakSet()


#: The mark of a deferred :meth:`ProjectState._written` (not a signal).
_MIRRORED = object()


class ProjectState(QObject):
    """Qt adapter of :class:`enginir.Project` for the viewer.

    Every write goes through the :class:`~enginir.Project` of the open file,
    which holds all workflow rules; this class mirrors its collections (keyed
    by id) for the widgets, keeps fitted predictors in memory and emits a
    signal for every change.
    """

    project_loaded = pyqtSignal()
    datasets_changed = pyqtSignal()
    reference_corrections_changed = pyqtSignal()
    rois_changed = pyqtSignal()
    targets_changed = pyqtSignal()
    target_assignments_changed = pyqtSignal()
    recipes_changed = pyqtSignal()
    input_contracts_changed = pyqtSignal()
    calibration_sets_changed = pyqtSignal()
    models_changed = pyqtSignal()
    predictions_changed = pyqtSignal()
    model_fitted = pyqtSignal(str)
    active_model_changed = pyqtSignal(str)
    prediction_completed = pyqtSignal(str)
    #: The per-ROI prediction results of this session changed (:attr:`roi_results`).
    roi_results_changed = pyqtSignal()
    #: A short message after a user-visible write, e.g. "ROI 'A01' saved to project".
    saved = pyqtSignal(str)
    #: The background lookup of data files has answered for more datasets
    #: (:meth:`data_file_known`).
    data_files_checked = pyqtSignal()
    #: A large write (:meth:`write_in_background`) has ended; the mirror and the change
    #: signals of the write came just before. Readers held back while :attr:`writing`
    #: run now.
    write_finished = pyqtSignal()
    #: A small edit written behind (:meth:`set_roi_values` and the like) was not stored:
    #: the message names it and the edits dropped after it. The project was read again
    #: just before, so the window shows what the file holds (viewer-workspace-ui
    #: contract, Writes).
    write_failed = pyqtSignal(str)
    #: From the write queue's thread to the UI thread.
    _queue_failed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.project: Project | None = None
        #: Asks the user why a change is made (its words in, the reason or ``None`` for
        #: canceled out); set by the window.
        self.ask_reason: Callable[[str], str | None] | None = None
        #: The process's write queue of the open project file (shared by its windows).
        self._queue: WriteQueue | None = None
        self._queue_failed.connect(self._on_queued_write_failed)
        #: Datasets whose data file was looked up this session (found or not).
        self._looked_up: set[str] = set()
        self.project_path: str | None = None
        self.project_meta: dict[str, Any] = {}
        self.datasets: dict[str, DatasetRecord] = {}
        self.active_reference_correction_ids: dict[str, str] = {}
        self.reference_corrections: dict[str, ReferenceCorrection] = {}
        self.rois: dict[str, TrainingROI] = {}
        self.targets: dict[str, TargetDefinition] = {}
        self.target_assignments: dict[tuple[str, str], TargetAssignment] = {}
        self.recipes: dict[str, dict[str, Any]] = {}
        self.input_contracts: dict[str, InputContract] = {}
        self.calibration_sets: dict[str, CalibrationSet] = {}
        self.models: dict[str, ModelRecord] = {}
        #: Predictions of this session, newest last (never stored in the project).
        self.predictions: dict[str, PredictionResult] = {}
        #: Per-ROI prediction statistics of this session, one summary per model (never
        #: stored); the ROI table shows them. Set by the Predict workspace.
        self.roi_results: list[RoiPredictionSummary] = []
        #: What the Spatial Image shows and, per ROI of its dataset, the values there.
        self.image_values: tuple[str, dict[str, dict[str, float]]] = ("", {})
        #: Display label per dataset id: the file name, with its folder when names repeat.
        self.data_file_labels: dict[str, str] = {}
        #: :attr:`data_file_labels` with the folders in full (asked per table cell).
        self.data_file_full_labels: dict[str, str] = {}
        self.model_registry: dict[str, Any] = {}
        self.active_model_name: str | None = None
        # Another window's write to the same project: its objects are taken at once and the
        # views refreshed on the next event loop pass.
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh_after_other_write)
        self._reread_needed = False
        #: A large write runs in a background job: the window reads nothing from the project
        #: until :attr:`write_finished` (viewer-workspace-ui contract, Large writes).
        self.writing = False
        #: While a large write runs, its thread's mirror updates and signals wait here.
        self._deferred: list[tuple[Any, tuple[Any, ...]]] = []
        self._deferring_thread: int | None = None
        self._closed = False
        _OPEN_STATES.add(self)

    def close(self) -> None:
        """Leave the windows that refresh each other; the window of this mirror closed.

        A closed window is no longer reloaded after a write in another window on
        the same project (viewer-workspace-ui contract, Window lifetime).
        Idempotent.
        """
        _OPEN_STATES.discard(self)
        self._refresh_timer.stop()
        self._closed = True
        self.wait_for_writes()
        if self._queue is not None:
            self._queue.unlisten(self)

    # -- small edits written behind ----------------------------------------------------

    @property
    def pending_writes(self) -> int:
        """Small edits of this project not written to the file yet (by any window)."""
        return 0 if self._queue is None else self._queue.pending

    def wait_for_writes(self, window: Any = None) -> None:
        """Wait until the small edits of this project are written.

        With ``window``, the window keeps painting and takes no input, and after a
        moment a progress window says that the last edits are written (closing a
        window on a slow drive); without, the calling thread just waits.
        """
        if self._queue is None or not self._queue.pending:
            return
        if window is None:
            self._queue.wait()
            return
        from PyQt6.QtWidgets import QApplication

        from ._write_progress import WriteProgress

        progress = WriteProgress(window, "Writing the last edits to the project…")
        try:
            while not self._queue.wait(0.02):
                QApplication.processEvents()
        finally:
            progress.close()

    def _behind(self, project: Project) -> Any:
        """Write the small edits of the block behind."""
        if self._queue is None:
            log_and_raise("No write queue for {}", project.path, error=RuntimeError, depth=2)
        return project._writing_behind(self._queue)

    def _on_queued_write_failed(self, message: str) -> None:
        if self.project is None or self._closed:
            return
        logger.error("{}; reading the project again", message)
        self.reload()
        self.write_failed.emit(message)

    # -- stale calibration sets ---------------------------------------------------------

    def missing_roi_ids_for_calibration_set(self, calibration_set_id: str) -> list[str]:
        """Return deleted/missing ROI ids still referenced by a calibration set."""
        return [] if self.project is None else self.project.missing_rois(calibration_set_id)

    def calibration_sets_referencing_roi(self, roi_id: str) -> list[str]:
        """Return sample-set ids that still reference the given ROI id."""
        return [calibration_set_id for calibration_set_id, calibration_set in self.calibration_sets.items()
                if roi_id in calibration_set.roi_ids]

    def newest_model_id(self) -> str | None:
        """The model fitted last that is not retired, or ``None``.

        By the time of the fit: a reopened project lists its models by id.
        """
        runs = [run for run in self.models.values() if not run.retired_at]
        if not runs:
            return None
        return max(reversed(runs), key=lambda run: datetime.fromisoformat(run.created_at)
                   ).model_id

    def models_for_calibration_sets(self, calibration_set_ids: list[str]) -> list[str]:
        """Return model-run ids bound to any of the given sample-set ids."""
        wanted = set(calibration_set_ids)
        return [model_id for model_id, model_record in self.models.items()
                if model_record.calibration_set_id in wanted]

    def stale_calibration_set_message(self, calibration_set_id: str) -> str | None:
        """Return user-facing stale-reference details for a calibration set if needed."""
        missing_roi_ids = self.missing_roi_ids_for_calibration_set(calibration_set_id)
        if not missing_roi_ids:
            return None
        return (
            f"The calibration set uses {len(missing_roi_ids)} deleted ROI(s). "
            "Existing saved models remain usable "
            "for prediction, but affected calibration sets and models cannot be altered "
            "or refit until recreated."
        )

    # -- opening -------------------------------------------------------------------

    def new_project(self, path: str) -> None:
        """Create a new empty project file and set it as active."""
        self.wait_for_writes()
        write_queue(path).wait()  # the file is replaced
        self._set_project(Project.create(path, overwrite=True))  # the save dialog asked
        logger.info("New project: {}", path)

    def open_project(self, path: str, *, store: dict[str, Any] | None = None) -> None:
        """Open a project file; ``store`` is its already read contents, if any."""
        self.wait_for_writes()
        write_queue(path).wait()  # edits of another window on it reach the file first
        self._set_project(Project(path, store_contents=store))
        logger.info("Opened project: {} ({} ROIs)", path, len(self.rois))

    def _set_project(self, project: Project) -> None:
        if self.project_path is not None and self.project_path != project.path:
            self._reset_session_model_state()
        if self._queue is not None:
            self._queue.unlisten(self)
        self.project = project
        self.project_path = project.path
        self._queue = write_queue(project.path)
        if keep_backups(project.path):  # a network project: backed up before the first write
            logger.info("Project {} is on a network drive: it is backed up before this "
                        "session's first write", project.path)
        self._queue.listen(self, lambda message, dropped: self._queue_failed.emit(
            message + (f". Not written either: {'; '.join(dropped)}" if dropped else "")))
        self._looked_up = set()
        self._sync()
        self.project_loaded.emit()
        self._emit_workspace_signals()

    def _reset_session_model_state(self) -> None:
        """Drop fitted predictors and the active model when the project changes."""
        if self.model_registry or self.active_model_name is not None:
            logger.info(
                "Clearing {} in-memory predictor(s) and active model '{}' for project switch",
                len(self.model_registry),
                self.active_model_name,
            )
        self.model_registry.clear()
        self.active_model_name = None
        self.predictions.clear()
        self.set_roi_results([])

    # -- writing -------------------------------------------------------------------

    def register_dataset(self, dataset: DatasetRecord) -> None:
        """Persist a dataset reference."""
        self._require_project("register_dataset").save_dataset(dataset)
        self._written()
        self.datasets_changed.emit()

    def add_data_file(self, path: str, **reference_correction: Any) -> str:
        """Register a data file with its reference correction, or change the reference correction of a registered one.

        ``reference_correction`` are the reference keywords of
        :meth:`enginir.Project.add_dataset`. Returns the dataset id.
        """
        project = self._require_project("add_data_file")
        known = set(self.datasets)
        dataset_id = project.add_dataset(path, **reference_correction).record.dataset_id
        self._written()
        self.datasets_changed.emit()
        self.reference_corrections_changed.emit()
        name = os.path.basename(str(path))
        self.saved.emit(f"Dataset '{name}' added to project" if dataset_id not in known
                        else f"Reference correction of '{name}' saved to project")
        return dataset_id

    def replace_reference_correction(self, dataset_id: str, **reference_correction: Any) -> None:
        """Correct a dataset and all its ROIs with other references or levels.

        See :meth:`enginir.Dataset.replace_reference_correction`.
        """
        project = self._require_project("replace_reference_correction")
        Dataset(project, project.workspace.datasets[dataset_id]).replace_reference_correction(
            **reference_correction)
        self._written()
        for signal in (self.reference_corrections_changed, self.rois_changed,
                       self.target_assignments_changed):
            self._emit(signal)
        self._emit(self.saved, "Reference correction of "
                               f"{self.data_file_label(dataset_id)} saved to project")

    def locate_data_file(self, dataset_id: str, path: str) -> None:
        """Record the new location of a moved data file after checking its pixels.

        See :meth:`enginir.Dataset.locate`; nothing is written if the file at
        ``path`` is not this data file.
        """
        project = self._require_project("locate_data_file")
        ref = self.datasets.get(dataset_id)
        if ref is None:
            log_and_raise("Unknown dataset '{}'", dataset_id, error=NotFoundError)
        Dataset(project, ref).locate(path)
        self._written()
        self.datasets_changed.emit()
        self.saved.emit(f"Dataset file '{os.path.basename(path)}' located")

    def set_dataset_label(self, dataset_id: str, label: str) -> None:
        """Give a dataset a short display name (``""``: its file name)."""
        project = self._require_project("set_dataset_label", behind=True)
        ref = self.datasets.get(dataset_id)
        if ref is None:
            log_and_raise("Unknown dataset '{}'", dataset_id, error=NotFoundError)
        with self._behind(project):
            Dataset(project, ref).set_label(label)
        self._written()
        self.datasets_changed.emit()
        self.saved.emit(f"Dataset named '{label}'" if label else "Dataset name removed")

    def set_dataset_orientation(self, dataset_id: str, *, flip_frames: bool,
                                flip_rows: bool) -> None:
        """Set how a dataset is shown (display only; written behind like a name)."""
        project = self._require_project("set_dataset_orientation", behind=True)
        ref = self.datasets.get(dataset_id)
        if ref is None:
            log_and_raise("Unknown dataset '{}'", dataset_id, error=NotFoundError)
        with self._behind(project):
            Dataset(project, ref).set_orientation(flip_frames=flip_frames, flip_rows=flip_rows)
        self._written()
        self.datasets_changed.emit()
        self.saved.emit(f"Orientation of {self.data_file_label(dataset_id)} saved")

    def set_dataset_pixel_size(self, dataset_id: str, frame_mm: float, row_mm: float) -> None:
        """Store the size of a dataset's pixels (display only; written behind like a name)."""
        project = self._require_project("set_dataset_pixel_size", behind=True)
        with self._behind(project):
            Dataset(project, project.workspace.datasets[dataset_id]).set_pixel_size(
                frame_mm=frame_mm, row_mm=row_mm)
        self._written()
        self.datasets_changed.emit()
        self.saved.emit(f"Pixel size of {self.data_file_label(dataset_id)} saved")

    def set_dataset_wavelengths(self, dataset_ids: tuple[str, ...] | list[str],
                                table: str) -> None:
        """Give datasets with band numbers, and their ROIs, the wavelengths of a table.

        See :meth:`enginir.Dataset.set_wavelengths`; each dataset is checked first
        and written on its own.
        """
        project = self._require_project("set_dataset_wavelengths")
        for dataset_id in dataset_ids:
            ref = self.datasets.get(dataset_id)
            if ref is None:
                log_and_raise("Unknown dataset '{}'", dataset_id, error=NotFoundError)
            Dataset(project, ref).set_wavelengths(table)
        self._written()
        self.datasets_changed.emit()
        self.rois_changed.emit()
        self.saved.emit(f"Wavelengths of '{table}' set for {len(dataset_ids)} dataset(s)")

    def moved_data_files(self, old_path: str, new_path: str) -> dict[str, str]:
        """Data files not found this session that exist where ``old_path`` → ``new_path`` puts them.

        For the batch offer after one Locate (attachment contract, Missing and
        moved files); the files are not checked here, :meth:`locate_data_file` does.
        """
        moved: dict[str, str] = {}
        for dataset_id, ref in self.datasets.items():
            if self.find_data_file(dataset_id) is not None:
                continue
            candidate = moved_path(old_path, new_path, ref.source_path)
            if candidate is not None and os.path.isfile(candidate):
                moved[dataset_id] = candidate
        return moved

    def find_data_file(self, dataset_id: str) -> DataFileCandidate | None:
        """Where a dataset's data file is this session (:meth:`enginir.Project.find_data_file`).

        The project keeps the answer for the session. The first lookup touches the
        file system (perhaps a slow network drive): the window asks
        :meth:`data_file_known` first and leaves unknown files to the background
        lookup (:func:`look_up_data_files`), except where the user asked for that file.
        """
        if self.project is None:
            return None
        found = self.project.find_data_file(dataset_id)
        self._looked_up.add(dataset_id)
        return found

    def data_file_known(self, dataset_id: str) -> bool:
        """Whether the data file of ``dataset_id`` was looked up this session."""
        return dataset_id in self._looked_up

    def data_files_unknown(self) -> list[str]:
        """The datasets whose data file was not looked up yet this session."""
        return [dataset_id for dataset_id in self.datasets if dataset_id not in self._looked_up]

    def data_files_looked_up(self, project: Project, dataset_ids: list[str]) -> None:
        """Note what :func:`look_up_data_files` answered (on the UI thread)."""
        if project is not self.project:
            return  # another project was opened meanwhile
        self._looked_up.update(dataset_ids)
        self.data_files_checked.emit()

    def data_file(self, dataset_id: str) -> str | None:
        """The path of a dataset's data file this session, or ``None`` if it is not found."""
        found = self.find_data_file(dataset_id)
        return None if found is None else found.path

    def dataset_id_of(self, path: str | None) -> str | None:
        """The dataset whose data file ``path`` is (at any of its candidate paths), or ``None``."""
        if not path:
            return None
        return next((dataset_id for dataset_id, ref in self.datasets.items()
                     if is_data_file_of(self.project_path, ref, path)), None)

    def data_file_label(self, dataset_id: str) -> str:
        """How a data file is shown: its file name, with the folder when file names repeat."""
        return self.data_file_labels.get(dataset_id, dataset_id)

    def data_file_full_label(self, dataset_id: str) -> str:
        """:meth:`data_file_label` with the folder in full, for lists with room."""
        return self.data_file_full_labels.get(dataset_id, dataset_id)

    def active_reference_correction(self, dataset_id: str) -> ReferenceCorrection | None:
        """The active reference correction of a registered dataset, if any."""
        return self.reference_corrections.get(self.active_reference_correction_ids.get(dataset_id, ""))

    def set_active_reference_correction(self, reference_correction: ReferenceCorrection) -> None:
        """Persist a reference correction and make it its dataset's active one."""
        self._require_project("set_active_reference_correction").save_reference_correction(reference_correction)
        self._written()
        self.reference_corrections_changed.emit()

    def define_target(self, target: TargetDefinition) -> None:
        """Persist a target definition."""
        self._require_project("define_target").save_target(target)
        self._written()
        self.targets_changed.emit()
        self.saved.emit(f"Target '{target.name}' saved to project")

    def assign_target_to_roi(self, assignment: TargetAssignment) -> None:
        """Persist one ROI/target assignment."""
        project = self._require_project("assign_target_to_roi", behind=True)
        with self._behind(project):
            project.save_assignments([assignment])
        self._written()
        self.target_assignments_changed.emit()
        target = self.targets.get(assignment.target_id)
        roi = self.rois.get(assignment.roi_id)
        unit = f" {target.unit}" if target is not None and target.unit else ""
        self.saved.emit(
            f"{target.name if target is not None else assignment.target_id} = "
            f"{target.value_text(assignment.value) if target is not None else assignment.value}{unit} saved for ROI "
            f"'{roi.name if roi is not None else assignment.roi_id}'")

    def _reason(self, change: str | None) -> tuple[bool, str | None]:
        """Whether to go on with a change, and its reason: ``change`` in words is asked for one
        (:attr:`ask_reason`), ``None`` needs none."""
        if change is None:
            return True, None
        reason = None if self.ask_reason is None else self.ask_reason(change)
        if reason is None:
            logger.info("Not changed, no reason was given: {}", change)
        return reason is not None, reason

    def set_roi_values(self, changes: list[tuple[str, str, float | None]]) -> None:
        """Set or remove target values: ``(roi_id, target_id, value)``, ``None`` removes.

        Every value is checked before any is written, so an invalid one leaves
        the project unchanged. A value a model was fitted with changes only with a reason.
        """
        project = self._require_project("set_roi_values", behind=True)
        go_on, reason = self._reason(project.value_change_needing_reason(changes))
        if not go_on:
            return
        now = now_iso()
        assignments = [TargetAssignment(roi_id=roi_id, target_id=target_id, value=value,
                                        assigned_at=now)
                       for roi_id, target_id, value in changes if value is not None]
        with self._behind(project):
            project.save_assignments(assignments, reason=reason,
                                     remove=[(roi_id, target_id) for roi_id, target_id, value
                                             in changes if value is None])
        self._written()
        self.target_assignments_changed.emit()
        if len(changes) == 1:
            roi_id, target_id, value = changes[0]
            target, roi = self.targets.get(target_id), self.rois.get(roi_id)
            target_name = target.name if target is not None else target_id
            roi_name = roi.name if roi is not None else roi_id
            unit = f" {target.unit}" if target is not None and target.unit else ""
            self.saved.emit(f"{target_name} value removed for ROI '{roi_name}'" if value is None
                            else f"{target_name} = "
                            f"{value if target is None else target.value_text(value)}{unit} "
                            f"saved for ROI '{roi_name}'")
        elif changes:
            self.saved.emit(f"{len(changes)} target values saved to project")

    def set_roi_samples(self, changes: list[tuple[str, str | None]]) -> None:
        """Set or remove sample labels: ``(roi_id, label)``; ``None`` or blank text removes.

        Labels only change which ROIs are one physical sample (fold groups);
        the ROIs themselves are not changed.
        """
        project = self._require_project("set_roi_samples", behind=True)
        with self._behind(project):
            project.save_roi_samples(changes)
        self._written()
        self.rois_changed.emit()
        if len(changes) == 1:
            roi_id, _label = changes[0]
            roi = self.rois.get(roi_id)
            name = roi.name if roi is not None else roi_id
            label = roi.sample if roi is not None else None
            self.saved.emit(f"Sample label removed for ROI '{name}'" if label is None
                            else f"Sample '{label}' saved for ROI '{name}'")
        elif changes:
            self.saved.emit(f"{len(changes)} sample labels saved to project")

    def set_roi_roles(self, changes: list[tuple[str, str]]) -> None:
        """Put ROIs into a set: ``"calibration"``, ``"prediction"`` or, with a reason,
        ``"excluded"`` (``role``, roi-target contract)."""
        project = self._require_project("set_roi_roles", behind=True)
        names = [self.rois[roi_id].name for roi_id, role in changes
                 if role == "excluded" and roi_id in self.rois]
        go_on, reason = self._reason(None if not names else f"Excluding ROI '{names[0]}'"
                                     + (f" and {len(names) - 1} more" if len(names) > 1 else ""))
        if not go_on:
            return
        with self._behind(project):
            project.save_roi_roles(changes, reason=reason)
        self._written()
        self.rois_changed.emit()
        if len(changes) == 1:
            roi_id, role = changes[0]
            roi = self.rois.get(roi_id)
            name = roi.name if roi is not None else roi_id
            self.saved.emit(f"ROI '{name}' is excluded" if role == "excluded" else
                            f"ROI '{name}' is now a {role} ROI")
        elif changes:
            self.saved.emit(f"{len(changes)} ROI sets saved to project")

    def add_roi(
        self,
        roi: TrainingROI,
        spectra: np.ndarray,
        *,
        dark_ref_spectra: np.ndarray | None = None,
        white_ref_spectra: np.ndarray | None = None,
    ) -> None:
        """Persist an ROI with its spectra."""
        self._require_project("add_roi").save_roi(roi, spectra, dark_ref_spectra=dark_ref_spectra,
                                                   white_ref_spectra=white_ref_spectra)
        self._written()
        logger.info("Added ROI '{}' ({} pixels)", roi.name, roi.n_pixels)
        self._emit(self.rois_changed)
        self._emit(self.saved, f"ROI '{roi.name}' saved to project ({roi.n_pixels} pixels)")

    def add_rois(self, rois: list[Any]) -> None:
        """Persist several ROIs (``(roi, spectra, refs)``) completely or not at all."""
        self._require_project("add_rois").save_rois(rois)
        self._written()
        logger.info("Added {} ROIs", len(rois))
        self._emit(self.rois_changed)
        self._emit(self.saved, f"{len(rois)} ROIs saved to project")

    def add_rois_from_rows(self, dataset_id: str, rows: Mapping[str, Any]) -> int:
        """Make the rows of a table ROIs (:meth:`enginir.Dataset.add_rois_from_rows`)."""
        project = self._require_project("add_rois_from_rows")
        rois = Dataset(project, project.workspace.datasets[dataset_id]).add_rois_from_rows(**rows)
        self._written()
        for signal in (self.targets_changed, self.rois_changed, self.target_assignments_changed):
            self._emit(signal)
        self._emit(self.saved, f"{len(rois)} ROIs saved to project")
        return len(rois)

    def reason_for_import(self, found: ValueImport, several: Sequence[str]
                          ) -> tuple[bool, str | None]:
        """Whether to go on with a value import, and the reason it needs (asked for first:
        the import itself runs in a job)."""
        changes = [*found.changes, *(c for name in several for c in found.several[name])]
        return self._reason(self._require_project("reason_for_import").value_change_needing_reason(
            [(change.roi_id, target, float(change.new)) for change in changes
             if change.header is not None
             and isinstance(target := found.targets[change.header], str)]))

    def apply_values(self, found: ValueImport, several: Sequence[str],
                     reason: str | None = None) -> int:
        """Write the matches of a table of values (:meth:`enginir.Project.import_values`)."""
        self._require_project("apply_values")
        count = found.apply(several=several, reason=reason)
        self._written()
        for signal in (self.targets_changed, self.rois_changed, self.target_assignments_changed):
            self._emit(signal)
        self._emit(self.saved, f"{count} values saved to project")
        return count

    def register_recipe(self, recipe_id: str, recipe_dict: dict[str, Any]) -> None:
        """Persist a preprocessing recipe."""
        recipe_id = str(recipe_id).strip()
        if not recipe_id:
            log_and_raise("recipe_id must be a non-empty string")
        self._require_project("register_recipe").save_recipe(recipe_id, recipe_dict)
        self._written()
        self._emit(self.recipes_changed)

    def register_input_contract(self, input_contract: InputContract) -> None:
        """Persist an input contract."""
        self._require_project("register_input_contract").save_input_contract(input_contract)
        self._written()
        self._emit(self.input_contracts_changed)

    def create_calibration_set(self, calibration_set: CalibrationSet) -> None:
        """Persist a calibration set."""
        self._require_project("create_calibration_set").save_calibration_set(calibration_set)
        self._written()
        self._emit(self.calibration_sets_changed)

    def remove_dataset(self, dataset_id: str) -> None:
        """Remove a dataset nothing refers to (see :meth:`enginir.Project.remove_dataset`)."""
        from .._workflow import Dataset

        project = self._require_project("remove_dataset")
        dataset = Dataset(project, project.workspace.datasets[dataset_id])
        project.remove_dataset(dataset)
        self._written()
        self.datasets_changed.emit()
        self.reference_corrections_changed.emit()
        self.saved.emit(f"Dataset removed: {os.path.basename(dataset.record.source_path)} (the file is unchanged)")

    def retire_model(self, model_id: str, reason: str = "") -> None:
        """Retire a model (see :meth:`enginir.Model.retire`)."""
        from .._workflow import Model

        project = self._require_project("retire_model")
        model = Model(project, project.workspace.models[model_id]).retire(reason)
        self.model_registry.pop(model_id, None)
        if self.active_model_name == model_id:
            self.active_model_name = None
        self._written()
        self.models_changed.emit()
        self.saved.emit(f"Model '{model.name}' retired")

    def compact_project(self) -> tuple[int, int]:
        """Rewrite the project file without its free space (:meth:`enginir.Project.compact`)."""
        sizes = self._require_project("compact_project").compact()
        self._emit(self.saved, f"Project compacted to {sizes[1] / 1e6:.1f} MB")
        return sizes

    def rename_model(self, model_id: str, name: str) -> None:
        """Give a model another name (see :meth:`enginir.Model.rename`)."""
        from .._workflow import Model

        project = self._require_project("rename_model", behind=True)
        with self._behind(project):
            Model(project, project.workspace.models[model_id]).rename(name)
        self._written()
        self.models_changed.emit()
        self.saved.emit(f"Model renamed to '{name.strip()}'")

    def register_model(self, model_record: ModelRecord) -> None:
        """Persist a model."""
        self._require_project("register_model").save_model(model_record)
        self._written()
        self._emit(self.models_changed)

    def save_fit(self, fitted: ComputedFit) -> None:
        """Store a computed model with what it needs, and make it the active one."""
        model = self._require_project("save_fit").save_fit(fitted)
        self._written()
        self.active_model_name = model.id
        for signal in (self.recipes_changed, self.input_contracts_changed,
                       self.calibration_sets_changed, self.models_changed):
            self._emit(signal)
        self._emit(self.model_fitted, model.id)
        self._emit(self.active_model_changed, model.id)

    def finalize_model_result(
        self,
        *,
        model_result: Any,
        input_contract: InputContract | None = None,
    ) -> None:
        """Persist one already-computed model and make it the active model."""
        if input_contract is not None and input_contract.input_contract_id not in self.input_contracts:
            self.register_input_contract(input_contract)
        model_record = model_result.model_record
        if model_record.name is None:
            model_record = replace(model_record, name=self._require_project(
                "finalize_model_result").default_model_name(model_record))
        self.register_model(model_record)
        self.model_registry[model_record.model_id] = model_result.predictor
        self.active_model_name = model_record.model_id
        self._emit(self.model_fitted, model_record.model_id)
        self._emit(self.active_model_changed, model_record.model_id)

    def build_prediction_job_context(self, *, model_id: str) -> PredictionJobContext:
        """Return a snapshot of everything a background prediction needs."""
        project_path = self._require_project_path("build_prediction_job_context")
        if model_id not in self.models:
            log_and_raise("Unknown model_id '{}'", model_id)
        model_record = self.models[model_id]
        if model_record.calibration_set_id not in self.calibration_sets:
            log_and_raise("Model '{}' references missing calibration_set_id '{}'",
                          model_id, model_record.calibration_set_id)
        if model_record.input_contract_id not in self.input_contracts:
            log_and_raise("Model '{}' references missing input_contract_id '{}'",
                          model_id, model_record.input_contract_id)
        calibration_set = self.calibration_sets[model_record.calibration_set_id]
        stale_message = self.stale_calibration_set_message(calibration_set.calibration_set_id)
        if stale_message is not None:
            logger.warning("{} Prediction with saved model '{}' is still allowed.",
                           stale_message, model_id)
        recipe_id = calibration_set.preprocessing_recipe_id
        if recipe_id not in self.recipes:
            log_and_raise("Model '{}' references missing preprocessing_recipe_id '{}'",
                          model_id, recipe_id)
        return PredictionJobContext(
            project_path=project_path,
            model_record=model_record,
            input_contract=self.input_contracts[model_record.input_contract_id],
            preprocessing_recipe_id=recipe_id,
            recipe=PreprocessingRecipe.from_dict(self.recipes[recipe_id]),
            datasets=dict(self.datasets),
            reference_corrections=dict(self.reference_corrections),
            active_reference_correction_ids=dict(self.active_reference_correction_ids),
            model_registry=dict(self.model_registry),
        )

    def set_roi_results(self, summaries: list[RoiPredictionSummary]) -> None:
        """Show per-ROI prediction statistics of this session (nothing is written)."""
        if not summaries and not self.roi_results:
            return
        self.roi_results = list(summaries)
        self.roi_results_changed.emit()

    def set_image_values(self, label: str, values: dict[str, dict[str, float]]) -> None:
        """Show each ROI's values in the Spatial Image (``label``; nothing is written)."""
        if values or self.image_values[1]:
            self.image_values = (label, values)
            self.roi_results_changed.emit()

    def add_prediction(self, result: PredictionResult) -> None:
        """Keep a computed prediction for this session and show it (nothing is written)."""
        run_id = result.prediction_run.prediction_run_id
        self.predictions[run_id] = result
        while len(self.predictions) > SESSION_PREDICTIONS:
            dropped = next(iter(self.predictions))
            del self.predictions[dropped]
            logger.info("Dropped session prediction '{}' (at most {} are kept)", dropped,
                        SESSION_PREDICTIONS)
        self.predictions_changed.emit()
        self.prediction_completed.emit(run_id)

    def remove_roi(self, roi_id: str) -> None:
        """Delete an ROI and its assignments."""
        removed = self.rois.get(roi_id)
        project = self._require_project("remove_roi")
        go_on, reason = self._reason(project.removal_needing_reason(roi_id))
        if not go_on:
            return
        affected_calibration_set_ids = project.remove_roi(self.rois[roi_id], reason=reason)
        self._written()
        logger.info("Removed ROI '{}'", roi_id)
        self.rois_changed.emit()
        self.saved.emit(f"ROI '{removed.name if removed is not None else roi_id}' "
                        "removed from project")
        self.target_assignments_changed.emit()
        if affected_calibration_set_ids:
            self.calibration_sets_changed.emit()
            if self.models_for_calibration_sets(affected_calibration_set_ids):
                self.models_changed.emit()

    def _require_project(self, action: str, *, behind: bool = False) -> Project:
        """The project, for a write (``action``); a due backup is made first.

        ``behind``: the write goes to the write queue, whose thread makes the backup.
        """
        if self.project is None:
            log_and_raise("{} called with no active project", action, error=RuntimeError, depth=2)
        if not behind:
            self._back_up_first(self.project.path)
        return self.project

    def _back_up_first(self, path: str) -> None:
        """Make a due backup on a helper thread, behind a progress window.

        Only on the UI thread: a write in a job's or the write queue's thread makes the
        backup itself (``project_store``), and the window keeps painting meanwhile.
        """
        if not needs_backup(path) or threading.current_thread() is not threading.main_thread():
            return
        from PyQt6.QtWidgets import QApplication

        from ._write_progress import WriteProgress

        thread = threading.Thread(target=back_up_before_write, args=(path,), daemon=True,
                                  name="enginir-backup")
        thread.start()
        progress = WriteProgress(QApplication.activeWindow(),
                                 "Backing up the project before the first change…")
        try:
            while thread.is_alive():
                QApplication.processEvents()
                thread.join(0.02)
        finally:
            progress.close()

    def _require_project_path(self, action: str) -> str:
        return self._require_project(action).path

    # -- mirroring -------------------------------------------------------------------

    def reload(self) -> None:
        """Read the project file again (after its small edits are written) and refresh every view."""
        if self.project is None:
            return
        self.wait_for_writes()
        self.project.reload()
        self._sync()
        logger.info("Reloaded project {}", self.project_path)
        self._emit_workspace_signals()

    def _emit(self, signal: Any, *args: Any) -> None:
        """Emit ``signal``, or, in the thread of a large write, keep it for the write's end."""
        if self._deferring_thread == threading.get_ident():
            self._deferred.append((signal, args))
        else:
            signal.emit(*args)

    def write_in_background(self, *, window: Any, text: str, write: Callable[[], Any],
                            on_done: Callable[[Any], None] | None = None,
                            on_error: Callable[[str], None] | None = None) -> None:
        """Run a large write (``write`` calls this object's writers) in a background job.

        For writes that take seconds on a network drive: storing ROIs, saving a
        fitted model, compacting the project. While it runs, :attr:`writing` is
        set, ``window`` takes no input and, after a moment, shows ``text`` in a
        progress window; the writers' mirror updates and change signals wait and
        run once on the UI thread when it ends, also after a failure, so the
        window shows what was stored. Then :attr:`write_finished`, then
        ``on_done(result)`` or ``on_error(message)`` (viewer-workspace-ui
        contract, Large writes).
        """
        from ._jobs import start_background_job
        from ._write_progress import WriteProgress

        if self.writing:
            log_and_raise("A project write is running; {} has to wait", text, error=RuntimeError)
        self.writing = True
        progress = WriteProgress(window, text)
        outcome: dict[str, Any] = {}

        def run() -> Any:
            self.wait_for_writes()  # the small edits before it reach the file first
            self._deferring_thread = threading.get_ident()
            try:
                return write()
            finally:
                self._deferring_thread = None

        def finished() -> None:
            deferred, self._deferred = self._deferred, []
            self.writing = False
            progress.close()
            if self.project is not None:
                reread = True
                if self._reread_needed:
                    # Another window wrote meanwhile: this project lacks its edits, so read
                    # the file before this window's copy is mirrored and given to the others.
                    self._reread_needed = False
                    try:
                        self.project.reload()
                    except Exception as exc:  # noqa: BLE001 - reported below, never lost in Qt
                        reread = False
                        logger.error("Could not read project {} again after {}: {}",
                                     self.project_path, text, exc)
                        outcome.setdefault("error", f"{text} ended, but the project could not "
                                                    f"be read again: {exc}")
                if reread:
                    self._written()
                # Else this window's copy lacks another window's edits: it is not handed on,
                # and the error below says so; the signals and callbacks still run.
            for signal, args in deferred:
                if signal is not _MIRRORED:
                    signal.emit(*args)
            self.write_finished.emit()
            if self._closed:  # the window went while the job wrote: nothing of it to update
                if "error" in outcome:
                    logger.error("{} failed after its window closed: {}", text, outcome["error"])
                return
            if "error" in outcome:
                if on_error is not None:
                    on_error(outcome["error"])
            elif on_done is not None:
                on_done(outcome.get("result"))

        start_background_job(owner=self, fn=run,
                             on_success=lambda result: outcome.update(result=result),
                             on_error=lambda message: outcome.update(error=message),
                             on_finished=finished)

    def _written(self) -> None:
        """Mirror this project after a write and have other windows on it re-read it.

        In the thread of a large write the mirror waits for the write's end (the UI
        thread reads it meanwhile).
        """
        if self._deferring_thread == threading.get_ident():
            self._deferred.append((_MIRRORED, ()))
            return
        self._sync()
        path = self.project_path
        if path is None:
            return
        for other in list(_OPEN_STATES):
            if other is not self and other.project_path is not None \
                    and os.path.normcase(os.path.abspath(other.project_path)) \
                    == os.path.normcase(os.path.abspath(path)):
                other._take_objects_of(self)

    def _take_objects_of(self, writer: ProjectState) -> None:
        """Another window of this process wrote to this project: take its objects, no read.

        A window in its own large write takes nothing meanwhile (its thread uses its
        project) and reads the file again afterwards.
        """
        if self.project is None or writer.project is None:
            return
        if self.writing:
            self._reread_needed = True
        else:
            self.project.update_from(writer.project)
            self._sync()
        self._refresh_timer.start()

    def _refresh_after_other_write(self) -> None:
        if self.project is None:
            return
        if self.writing:
            self._refresh_timer.start(100)  # after this window's own write
            return
        if self._reread_needed:
            self._reread_needed = False
            self.reload()
            return
        logger.info("Took the objects of project {} from another window's write",
                    self.project_path)
        self._emit_workspace_signals()

    def _sync(self) -> None:
        """Mirror the collections of the open project."""
        if self.project is None:
            return
        ws = self.project.workspace
        self.project_meta = ws.project_meta
        self.datasets = dict(ws.datasets)
        self.active_reference_correction_ids = dict(ws.active_reference_correction_ids)
        self.reference_corrections = dict(ws.reference_corrections)
        self.rois = dict(ws.rois)
        self.targets = dict(ws.targets)
        self.target_assignments = dict(ws.target_assignments)
        self.recipes = dict(ws.recipes)
        self.input_contracts = dict(ws.input_contracts)
        self.calibration_sets = dict(ws.calibration_sets)
        self.models = dict(ws.models)
        self.data_file_labels = data_file_labels(self.datasets)
        self.data_file_full_labels = data_file_labels(self.datasets, shorten=False)

    def _emit_workspace_signals(self) -> None:
        self.datasets_changed.emit()
        self.reference_corrections_changed.emit()
        self.rois_changed.emit()
        self.targets_changed.emit()
        self.target_assignments_changed.emit()
        self.recipes_changed.emit()
        self.input_contracts_changed.emit()
        self.calibration_sets_changed.emit()
        self.models_changed.emit()
        self.predictions_changed.emit()


@dataclass(frozen=True)
class ShownSignal:
    """The shown cube with what converts it to the chosen signal.

    A snapshot without Qt: a background job goes on with it while the user changes the
    settings. The conversion matches
    :func:`enginir.project.transform_spectra_to_input_contract` for the reference
    correction the viewer stores with an ROI; reflectance is clipped to ``[1e-6, 1]``.
    """

    cube: np.ndarray
    unit: str
    corrected_unit: str
    dark: np.ndarray | None
    white: np.ndarray | None
    black_level: float
    white_level: float
    ignore: float | None = None

    def read(self, first: int, stop: int, bands: np.ndarray | None) -> np.ndarray:
        """Frames ``first`` to ``stop - 1`` as an image reads them
        (:data:`enginir._image_maps.SignalReader`)."""
        raw = self.cube[first:stop]
        signal = self.convert(raw if bands is None else raw[..., bands], bands)
        empty = ignored_pixels(raw, self.ignore)
        if empty is not None:
            signal = np.where(empty[..., np.newaxis], np.float32(np.nan), signal)
        return signal

    def convert(self, raw: np.ndarray, bands: np.ndarray | None = None) -> np.ndarray:
        """``(..., rows, bands)`` as stored in the chosen signal, float32; ``bands`` says
        which bands ``raw`` holds (``None``: all)."""
        raw = raw.astype(_WORKING_DTYPE, copy=False)
        if self.unit == "DN":
            return raw
        if self.cube.dtype.kind == "f":  # already corrected
            if self.corrected_unit == "Absorbance":
                # As a fit converts it, not as if the file held reflectance.
                return raw if self.unit == "Absorbance" else np.power(
                    _WORKING_DTYPE(10.0), -raw).astype(_WORKING_DTYPE, copy=False)
            reflectance = raw
        else:
            reflectance = self._reflectance(raw, bands)
        if self.unit == "Reflectance":
            return reflectance
        return -np.log10(np.clip(reflectance, 1e-6, None), dtype=_WORKING_DTYPE)

    def _reflectance(self, raw: np.ndarray, bands: np.ndarray | None) -> np.ndarray:
        if self.dark is not None and self.white is not None:
            dark, white = self.dark, self.white
            if bands is not None:
                dark, white = dark[:, bands], white[:, bands]
        else:
            dark = np.asarray(self.black_level, dtype=_WORKING_DTYPE)
            white = np.asarray(self.white_level, dtype=_WORKING_DTYPE)
        span = white - dark
        small = np.abs(span) < _EPS
        if small.any():
            logger.warning("Reflectance: white and dark differ by less than {} in {} value(s); "
                           "clamping", _EPS, int(small.sum()))
            span = np.where(small, np.where(span >= 0.0, _EPS, -_EPS), span)
        return np.clip((raw - dark) / span, 1e-6, 1.0).astype(_WORKING_DTYPE, copy=False)


class ViewerState(QObject):
    """Central state hub for the HSI viewer.

    Parameters
    ----------
    cube:
        Hyperspectral image cube, shape ``(n_frames, height, n_bands)``:
        integer raw counts (kept as uint16) or a floating already corrected
        signal (kept as float32, see :attr:`calibrated`).
    wavelengths:
        Spectral axis in the unit ``meta["x_units"]`` (nm without it), shape ``(n_bands,)``.
    meta:
        Loader metadata dictionary (optional).
    black_level:
        Default dark level used when no dark reference is loaded.
    white_level:
        Default white level used when no white reference is loaded.
    """

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------
    frame_changed = pyqtSignal(int)
    row_changed = pyqtSignal(int)
    band_changed = pyqtSignal(int)
    units_changed = pyqtSignal()

    def __init__(
        self,
        cube: np.ndarray,
        wavelengths: np.ndarray,
        meta: dict | None = None,
        *,
        black_level: float = DEFAULT_BLACK_LEVEL,
        white_level: float = DEFAULT_WHITE_LEVEL,
    ) -> None:
        super().__init__()
        #: Why the frame is shown without the preprocessing recipe ("" when it is not).
        self.recipe_problem = ""
        # How the user looks at the data. The controls show these values, so they stay when
        # another dataset is shown; _reset_dataset_state sets only what belongs to the file.
        self.x_spatial_unit = "pixel"
        #: Size of a pixel in mm: from frame to frame, and from row to row.
        self.pixel_size_mm = (1.0, 1.0)
        self.x_spectral_unit = "wavelength"
        self.preprocess_filter = "none"
        self.sg_window = 11
        self.sg_polyorder = 2
        self.preprocess_snv = False
        self.preprocess_msc = False
        self.preprocess_emsc = False
        self.preprocess_detrend = False
        self.detrend_order = 1
        #: Band selection of the preview (the last fit's ranges in this project).
        self.bands_keep: tuple[tuple[float, float], ...] = ()
        self.bands_exclude: tuple[tuple[float, float], ...] = ()
        self._reset_dataset_state(
            cube,
            wavelengths,
            meta,
            black_level=black_level,
            white_level=white_level,
        )

    def release_data(self) -> None:
        """Drop the cube, the references and the caches; the window was deleted.

        The Python object may outlive the window (a reference somewhere); it then
        holds no data. Idempotent.
        """
        self.cube = np.zeros((0, 0, 0), dtype=self.cube.dtype)
        self.dark_ref = None
        self.white_ref = None
        self._image_cache = None
        self._clip_share_cache = None

    def load_dataset(
        self,
        cube: np.ndarray,
        wavelengths: np.ndarray,
        meta: dict | None = None,
        *,
        black_level: float = DEFAULT_BLACK_LEVEL,
        white_level: float = DEFAULT_WHITE_LEVEL,
        dark_ref: np.ndarray | None = None,
        white_ref: np.ndarray | None = None,
    ) -> None:
        """Replace the current dataset payload in-place and notify all panels.

        The preprocessing, the axis units and the pixel size stay as chosen.
        """
        self._reset_dataset_state(
            cube,
            wavelengths,
            meta,
            black_level=black_level,
            white_level=white_level,
        )

        if dark_ref is not None:
            self.dark_ref = self._prepare_ref(dark_ref, "dark_ref")
        if white_ref is not None:
            self.white_ref = self._prepare_ref(white_ref, "white_ref")

        self.frame_changed.emit(self._frame)
        self.row_changed.emit(self._row)
        self.band_changed.emit(self._band)
        self.units_changed.emit()

    def _reset_dataset_state(
        self,
        cube: np.ndarray,
        wavelengths: np.ndarray,
        meta: dict | None,
        *,
        black_level: float,
        white_level: float,
    ) -> None:
        cube_arr = np.asarray(cube)
        if cube_arr.ndim != 3:
            log_and_raise("cube must be 3-D, got shape {}", cube_arr.shape)
        wavelengths_arr = np.asarray(wavelengths)
        if wavelengths_arr.ndim != 1:
            log_and_raise("wavelengths must be 1-D, got shape {}", wavelengths_arr.shape)
        if wavelengths_arr.shape[0] != cube_arr.shape[2]:
            log_and_raise(
                "wavelengths length {} does not match cube band count {}",
                wavelengths_arr.shape[0], cube_arr.shape[2],
            )
        # The axis as a project stores it, so plots, ROIs and the attachment check agree.
        axis = project_axis(wavelengths_arr, meta)
        wavelengths_arr = axis.values.astype(_WORKING_DTYPE)
        if not np.all(np.isfinite(wavelengths_arr)):
            log_and_raise("wavelengths must contain only finite values")

        black_level = float(black_level)
        white_level = float(white_level)
        if not np.isfinite(black_level) or not np.isfinite(white_level):
            log_and_raise("black_level and white_level must be finite")

        # The dtype decides how the values are interpreted, as for stored ROI spectra:
        # floating cubes hold an already corrected signal (float32), integer cubes raw counts
        # (uint16). Floats are never truncated to integers.
        self.cube = as_roi_storage_array(cube_arr)
        self.wavelengths = wavelengths_arr
        #: The unit of ``wavelengths`` (:data:`enginir.io.AXIS_UNITS`).
        self.wavelength_unit = axis.unit
        self.meta = meta or {}

        _, height, n_bands = self.cube.shape
        self._frame = 0
        self._row = height // 2
        self._band = n_bands // 2

        self.black_level = black_level
        self.white_level = white_level
        self.y_unit = "DN"
        self.dark_ref = None
        self.white_ref = None
        #: Frames of this file that show the references, ``(first, last)`` included.
        self.reference_frames: tuple[tuple[int, int], ...] = ()
        #: The signal an already corrected (floating-point) file holds.
        self.corrected_unit = "Reflectance"
        self._image_cache = None

    @property
    def axis(self) -> SpectralAxis:
        """The spectral axis of the shown file with its unit."""
        return SpectralAxis(self.wavelengths, self.wavelength_unit)

    def use_axis(self, axis: SpectralAxis, meta: dict | None = None) -> None:
        """Show the loaded cube with another axis of the same band count, e.g. the
        wavelengths a wavelength table gave a registered file without wavelengths.

        The preview's band ranges are dropped (they were in the old axis's units).
        """
        values = np.asarray(axis.values, dtype=_WORKING_DTYPE).reshape(-1)
        if self.cube is None or values.shape[0] != self.cube.shape[2] \
                or not np.all(np.isfinite(values)):
            log_and_raise("A new axis needs {} finite values, got shape {}",
                          None if self.cube is None else self.cube.shape[2], values.shape)
        self.wavelengths, self.wavelength_unit = values, axis.unit
        if meta is not None:
            self.meta = dict(meta)
        self.bands_keep = ()
        self.bands_exclude = ()
        self._image_cache = None
        self.units_changed.emit()

    # ------------------------------------------------------------------
    # Shape helpers
    # ------------------------------------------------------------------

    @property
    def n_frames(self) -> int:
        """Number of frames of the dataset (0 without one)."""
        return int(self.cube.shape[0])

    @property
    def height(self) -> int:
        """Number of rows (pixels across the scan line)."""
        return int(self.cube.shape[1])

    @property
    def n_bands(self) -> int:
        """Number of bands."""
        return int(self.cube.shape[2])

    @property
    def has_dataset(self) -> bool:
        """Whether a dataset is shown."""
        return self.n_frames > 0 and self.height > 0 and self.n_bands > 0

    # ------------------------------------------------------------------
    # Setters — validate, invalidate cache, emit
    # ------------------------------------------------------------------

    @property
    def frame(self) -> int:
        """The frame of the crosshair."""
        return self._frame

    @property
    def row(self) -> int:
        """The row of the crosshair."""
        return self._row

    @property
    def band(self) -> int:
        """The band shown in the spatial image."""
        return self._band

    def set_frame(self, f: int) -> None:
        """Move the crosshair to frame ``f`` (clipped to the scan)."""
        if not self.has_dataset:
            return
        f = int(np.clip(f, 0, self.n_frames - 1))
        if f != self._frame:
            self._frame = f
            self._image_cache = None
            logger.debug("frame -> {} (cache invalidated)", f)
            self.frame_changed.emit(f)

    def set_row(self, r: int) -> None:
        """Move the crosshair to row ``r`` (clipped to the scan)."""
        if not self.has_dataset:
            return
        r = int(np.clip(r, 0, self.height - 1))
        if r != self._row:
            self._row = r
            self.row_changed.emit(r)

    def set_band(self, b: int) -> None:
        """Show band ``b`` (clipped to the bands)."""
        if not self.has_dataset:
            return
        b = int(np.clip(b, 0, self.n_bands - 1))
        if b != self._band:
            self._band = b
            self.band_changed.emit(b)

    def set_y_unit(self, unit: str) -> None:
        """Choose the signal unit: ``"DN"``, ``"Reflectance"`` or ``"Absorbance"``."""
        if unit != self.y_unit:
            self.y_unit = unit
            self._image_cache = None
            logger.debug("y_unit -> {} (cache invalidated)", unit)
            self.units_changed.emit()

    def set_x_spatial_unit(self, unit: str) -> None:
        """Choose the unit of the spatial axis: ``"pixel"`` or ``"mm"``."""
        if unit != self.x_spatial_unit:
            self.x_spatial_unit = unit
            self.units_changed.emit()

    def set_x_spectral_unit(self, unit: str) -> None:
        """Choose the spectral axis: ``"wavelength"`` (the file's axis, in its unit) or
        ``"band"``."""
        if unit != self.x_spectral_unit:
            self.x_spectral_unit = unit
            self.units_changed.emit()

    def set_pixel_size_mm(self, frame_mm: float, row_mm: float) -> None:
        """Set the size of a pixel along the scan (frame to frame) and across it (row to row)."""
        self.pixel_size_mm = (float(frame_mm), float(row_mm))
        if self.x_spatial_unit == "mm":
            self.units_changed.emit()

    def set_reference_correction(self, *, black_level: float, white_level: float,
                        dark_ref: np.ndarray | None = None,
                        white_ref: np.ndarray | None = None,
                        reference_frames: tuple[tuple[int, int], ...] = (),
                        corrected_unit: str = "Reflectance") -> None:
        """Convert with these detector levels and references (one units_changed signal).

        ``reference_frames`` are the frames of this file the references were taken
        from; they are not counted as sample values above white. ``corrected_unit``
        is the signal an already corrected (floating-point) file holds, as its
        ``already_corrected`` reference correction states it.
        """
        if corrected_unit not in ("Reflectance", "Absorbance"):
            log_and_raise("An already corrected file holds Reflectance or Absorbance, not {!r}",
                          corrected_unit)
        self.corrected_unit = corrected_unit
        if not np.isfinite(float(black_level)) or not np.isfinite(float(white_level)):
            log_and_raise("black_level and white_level must be finite")
        self.black_level = float(black_level)
        self.white_level = float(white_level)
        self.dark_ref = None if dark_ref is None else self._prepare_ref(dark_ref, "dark_ref")
        self.white_ref = None if white_ref is None else self._prepare_ref(white_ref, "white_ref")
        self.reference_frames = tuple(reference_frames)
        self._image_cache = None
        self.units_changed.emit()

    def set_dark_ref(self, ref: np.ndarray | None) -> None:
        """Set or remove the dark reference (``(height, n_bands)``; other heights are resampled)."""
        if ref is not None:
            ref = self._prepare_ref(ref, "dark_ref")
        self.dark_ref = ref
        self._image_cache = None
        self.units_changed.emit()

    def set_white_ref(self, ref: np.ndarray | None) -> None:
        """Set or remove the white reference; same forms as :meth:`set_dark_ref`."""
        if ref is not None:
            ref = self._prepare_ref(ref, "white_ref")
        self.white_ref = ref
        self._image_cache = None
        self.units_changed.emit()

    def _validate_ref_shape(self, ref: np.ndarray, name: str) -> None:
        """Check that a (height, n_bands) reference matches the cube."""
        if ref.ndim != 2:
            log_and_raise("{} must be 2-D (height, n_bands), got shape {}", name, ref.shape)
        if ref.shape[1] != self.n_bands:
            log_and_raise("{} has {} bands but cube has {}", name, ref.shape[1], self.n_bands)
        if ref.shape[0] != self.height:
            logger.warning(
                "{} has {} rows but cube has {}; resampling reference to dataset height",
                name,
                ref.shape[0],
                self.height,
            )

    def _prepare_ref(self, ref: np.ndarray, name: str) -> np.ndarray:
        ref = np.asarray(ref, dtype=_WORKING_DTYPE)
        self._validate_ref_shape(ref, name)
        if ref.shape[0] == self.height:
            return ref
        if ref.shape[0] == 1:
            return np.repeat(ref, self.height, axis=0)
        sample_rows = np.linspace(0, ref.shape[0] - 1, num=self.height)
        row_indices = np.rint(sample_rows).astype(int)
        return ref[row_indices]

    # Preprocessing setters -----------------------------------------------

    def set_preprocess_filter(self, mode: str) -> None:
        """Choose the filter: ``"none"``, ``"sg_smooth"``, ``"sg_d1"`` or ``"sg_d2"``."""
        if mode != self.preprocess_filter:
            self.preprocess_filter = mode
            self._image_cache = None
            logger.debug("preprocess_filter -> {} (cache invalidated)", mode)
            self.units_changed.emit()

    def set_sg_window(self, w: int) -> None:
        """Set the Savitzky-Golay window (made odd, at least 3)."""
        w = max(3, int(w) | 1)  # enforce odd, minimum 3
        if w != self.sg_window:
            self.sg_window = w
            if self.preprocess_filter != "none":
                self._image_cache = None
                self.units_changed.emit()

    def set_sg_polyorder(self, p: int) -> None:
        """Set the Savitzky-Golay polynomial order (at least 1)."""
        p = max(1, int(p))
        if p != self.sg_polyorder:
            self.sg_polyorder = p
            if self.preprocess_filter != "none":
                self._image_cache = None
                self.units_changed.emit()

    def set_preprocess_snv(self, enabled: bool) -> None:
        """Switch SNV on or off."""
        if enabled != self.preprocess_snv:
            self.preprocess_snv = enabled
            self._image_cache = None
            self.units_changed.emit()

    def set_preprocess_msc(self, enabled: bool) -> None:
        """Switch MSC on or off."""
        if enabled != self.preprocess_msc:
            self.preprocess_msc = enabled
            self._image_cache = None
            self.units_changed.emit()

    def set_preprocess_emsc(self, enabled: bool) -> None:
        """Switch EMSC on or off."""
        if enabled != self.preprocess_emsc:
            self.preprocess_emsc = enabled
            self._image_cache = None
            self.units_changed.emit()

    def set_preprocess_detrend(self, enabled: bool) -> None:
        """Switch detrending on or off."""
        if enabled != self.preprocess_detrend:
            self.preprocess_detrend = enabled
            self._image_cache = None
            self.units_changed.emit()

    def set_detrend_order(self, order: int) -> None:
        """Set the polynomial order of detrending (at least 1)."""
        order = max(1, int(order))
        if order != self.detrend_order:
            self.detrend_order = order
            if self.preprocess_detrend:
                self._image_cache = None
                self.units_changed.emit()

    # ------------------------------------------------------------------
    # Recipe — read/write preprocessing configuration as a value object
    # ------------------------------------------------------------------

    @property
    def recipe(self) -> PreprocessingRecipe:
        """Current preprocessing configuration as a serializable recipe.

        The polynomial order is clamped into the range the selected filter
        accepts (derivative order up to ``sg_window - 1``).
        """
        deriv = SG_FILTERS.get(self.preprocess_filter, 0)
        return PreprocessingRecipe(
            filter=self.preprocess_filter,
            sg_window=self.sg_window,
            sg_polyorder=min(max(self.sg_polyorder, deriv), self.sg_window - 1),
            snv=self.preprocess_snv,
            msc=self.preprocess_msc,
            emsc=self.preprocess_emsc,
            detrend=self.preprocess_detrend,
            detrend_order=self.detrend_order,
            bands_keep=self.bands_keep,
            bands_exclude=self.bands_exclude,
            bands_unit=self.wavelength_unit,
        )

    def show_bands_of(self, recipe: PreprocessingRecipe) -> None:
        """Take the band ranges of ``recipe`` in the unit of the shown file; none when they
        are in a unit that does not convert."""
        try:
            recipe = recipe.in_unit(self.wavelength_unit)
        except ValueError:
            recipe = PreprocessingRecipe()
        self.bands_keep, self.bands_exclude = recipe.bands_keep, recipe.bands_exclude

    def apply_recipe(self, recipe: PreprocessingRecipe) -> None:
        """Apply all settings from *recipe* atomically.

        Sets every preprocessing field from the recipe, then invalidates the
        image cache and emits ``units_changed`` once.  Prefer this over calling
        individual setters when loading a saved recipe or copying state.
        """
        self.preprocess_filter = recipe.filter
        self.sg_window = recipe.sg_window
        self.sg_polyorder = recipe.sg_polyorder
        self.preprocess_snv = recipe.snv
        self.preprocess_msc = recipe.msc
        self.preprocess_emsc = recipe.emsc
        self.preprocess_detrend = recipe.detrend
        self.detrend_order = recipe.detrend_order
        self.show_bands_of(recipe)
        self._image_cache = None
        self.units_changed.emit()

    # ------------------------------------------------------------------
    # Computed — no maths in the panels
    # ------------------------------------------------------------------

    @property
    def calibrated(self) -> bool:
        """Whether the cube holds an already corrected signal (a floating-point cube).

        Already corrected cubes are persisted with ``already_corrected``
        reference corrections; integer cubes are raw detector counts.
        """
        return self.cube.dtype.kind == "f"

    @property
    def y_unit_effective(self) -> str:
        """Actual unit in use.

        Always returns the requested unit — conversion is always possible
        because the default black/white levels (128 / 3100) are used when
        no explicit reference files are loaded.  DN is only returned when
        explicitly requested.
        """
        return self.y_unit

    def sample_frames(self) -> np.ndarray:
        """Which frames show the scan itself, not the dark or white reference in it."""
        sample = np.ones(self.n_frames, dtype=bool)
        for first, last in self.reference_frames:
            sample[max(first, 0):last + 1] = False
        return sample

    def reflectance_clip_share(self) -> float | None:
        """The share of the shown file's values above white, clipped to reflectance 1.

        ``None`` for corrected files. Counted once per file and references, in
        chunks of frames (the clipping was only in the log). The frames
        the references were taken from are left out: half of a white reference's
        own values lie above its mean.
        """
        if self.calibrated or not self.has_dataset:
            return None
        white = self.white_ref if (self.dark_ref is not None and self.white_ref is not None) \
            else None
        key = (id(self.cube), None if white is None else id(white), self.white_level,
               self.reference_frames)
        cached = getattr(self, "_clip_share_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        limit = np.asarray(white if white is not None else self.white_level)
        sample = self.sample_frames()
        above = counted = 0
        for start in range(0, self.n_frames, 64):
            chunk = self.cube[start:start + 64][sample[start:start + 64]]
            above += int(np.count_nonzero(chunk > limit))
            counted += chunk.size
        share = above / float(counted) if counted else 0.0
        self._clip_share_cache = (key, share)
        return share

    def _apply_preprocessing(self, img: np.ndarray) -> np.ndarray:
        """Apply the current recipe to one frame, fitting MSC/EMSC on that frame.

        Bands a Savitzky-Golay filter drops (``sg_edges="drop"``) and bands a
        band selection leaves out are returned as NaN (missing), so band
        indices stay those of the data file.
        """
        n_bands = img.shape[1]
        for _, transformer in self.recipe.build_steps(self.wavelengths,
                                                      signal_unit=self.y_unit):
            img = np.asarray(transformer.fit_transform(img), dtype=_WORKING_DTYPE)
        if img.shape[1] != n_bands:
            padded = np.full((img.shape[0], n_bands), np.nan, dtype=_WORKING_DTYPE)
            padded[:, self.recipe.output_band_indices(self.wavelengths)] = img
            img = padded
        return img

    def shown_signal(self) -> ShownSignal:
        """The conversion of the shown file to the chosen signal, as it is now."""
        return ShownSignal(cube=self.cube, unit=self.y_unit, corrected_unit=self.corrected_unit,
                           dark=self.dark_ref, white=self.white_ref,
                           black_level=self.black_level, white_level=self.white_level,
                           ignore=ignore_value(self.meta))

    def current_frame_image(self) -> np.ndarray:
        """Return (height, n_bands) float32 for the current frame, fully processed."""
        if not self.has_dataset:
            return np.zeros((0, 0), dtype=_WORKING_DTYPE)
        if self._image_cache is not None:
            return self._image_cache

        img = self.shown_signal().convert(self.cube[self._frame])

        # Preprocessing recipe (SG filter, scatter correction, detrend). A recipe that
        # does not fit this dataset (a window longer than its bands, a band selection
        # outside its axis) leaves the frame without it and says why.
        try:
            img = self._apply_preprocessing(img)
            self.recipe_problem = ""
        except ValueError as exc:
            self.recipe_problem = str(exc)

        self._image_cache = np.asarray(img, dtype=_WORKING_DTYPE, copy=False)
        return self._image_cache

    def raw_false_colour_rgb(
        self,
        *,
        red_nm: float = 1650.0,
        green_nm: float = 1300.0,
        blue_nm: float = 1050.0,
    ) -> np.ndarray:
        """Return a raw false-colour preview image as float RGB."""
        if not self.has_dataset:
            return np.zeros((0, 0, 3), dtype=np.float32)

        from .._false_color import stretch_rgb

        band_indices = [
            self.axis.nearest(nm) for nm in (red_nm, green_nm, blue_nm)
        ]
        return stretch_rgb(np.take(self.cube, band_indices, axis=2).transpose(1, 0, 2),
                           ignore_value(self.meta))

    def _normalized_roi_bounds(
        self,
        f0: int,
        f1: int,
        r0: int,
        r1: int,
    ) -> tuple[int, int, int, int]:
        f0 = int(np.clip(f0, 0, self.n_frames - 1))
        f1 = int(np.clip(f1, 0, self.n_frames - 1))
        r0 = int(np.clip(r0, 0, self.height - 1))
        r1 = int(np.clip(r1, 0, self.height - 1))
        left, right = sorted((f0, f1))
        top, bottom = sorted((r0, r1))
        return left, right, top, bottom

    def get_spectrum(self, row: int) -> np.ndarray:
        """Return (n_bands,) spectrum at *row* in the current frame."""
        if not self.has_dataset:
            return np.zeros((0,), dtype=_WORKING_DTYPE)
        r = int(np.clip(row, 0, self.height - 1))
        return self.current_frame_image()[r]

    def get_spatial_profile(self, band: int) -> np.ndarray:
        """Return (height,) spatial profile at *band* in the current frame."""
        if not self.has_dataset:
            return np.zeros((0,), dtype=_WORKING_DTYPE)
        b = int(np.clip(band, 0, self.n_bands - 1))
        return self.current_frame_image()[:, b]

    def spatial_x_axis(self) -> np.ndarray:
        """The spatial axis in the chosen unit, one value per row."""
        if not self.has_dataset:
            return np.zeros((0,), dtype=_WORKING_DTYPE)
        rows = np.arange(self.height, dtype=_WORKING_DTYPE)
        if self.x_spatial_unit == "mm":
            return rows * _WORKING_DTYPE(self.pixel_size_mm[1])
        return rows

    @property
    def has_wavelengths(self) -> bool:
        """Whether the shown file has a wavelength axis (not band indices 0 … n − 1)."""
        return self.wavelength_unit != "band_index"

    @property
    def draws_wavelengths(self) -> bool:
        """Whether spectra are drawn on the file's axis, not on band numbers."""
        return self.x_spectral_unit != "band" and self.has_wavelengths

    def spectral_axis_label(self) -> str:
        """``Wavelength (nm)``, ``Wavenumber (cm⁻¹)``, ... or ``Band``."""
        return self.axis.label if self.draws_wavelengths else "Band"

    def spectral_x_axis(self) -> np.ndarray:
        """The spectral axis in the chosen unit, one value per band."""
        if not self.has_dataset:
            return np.zeros((0,), dtype=_WORKING_DTYPE)
        if self.draws_wavelengths:
            return self.wavelengths.copy()
        return np.arange(self.n_bands, dtype=_WORKING_DTYPE)


def look_up_data_files(project: Project, dataset_ids: list[str]) -> list[str]:
    """Look up the data files of ``dataset_ids`` (in a background job; file access).

    The answers stay in ``project`` for the session; the caller then passes the ids to
    :meth:`ProjectState.data_files_looked_up` on the UI thread.
    """
    for dataset_id in dataset_ids:
        if dataset_id in project.workspace.datasets:
            project.find_data_file(dataset_id)
    return dataset_ids
