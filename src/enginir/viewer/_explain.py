"""Explaining ROIs and map pixels, and comparing models, in background jobs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PyQt6.QtCore import QObject

from .._contributions import Explanation
from .._logging import get_logger
from .._workflow import Model, Prediction, Project
from ..prediction import PredictionResult
from ._contribution_plots import AVERAGE, ContributionView
from ._evidence_plots import Evidence
from ._jobs import start_background_job
from ._state import ProjectState

logger = get_logger(__name__)


class Explanations(QObject):
    """Runs the project's readers for the Contributions and Compare pages and "Why?".

    Each kind keeps only its newest request: an answer that comes after another ROI, model
    or project was chosen is dropped.
    """

    def __init__(self, state: ProjectState, parent: QObject) -> None:
        super().__init__(parent)
        self._state = state
        self._newest: dict[str, object] = {}

    def forget(self, kind: str) -> None:
        """Drop the running request of ``kind`` ("roi", "pixel" or "compare")."""
        self._newest.pop(kind, None)

    def _run(self, kind: str, fn: Callable[[], Any], on_done: Callable[[Any], None],
             on_error: Callable[[str], None]) -> None:
        token, project = object(), self._state.project
        self._newest[kind] = token

        def current() -> bool:
            return self._newest.get(kind) is token and self._state.project is project

        start_background_job(
            owner=self, fn=fn,
            on_success=lambda result: on_done(result) if current() else None,
            on_error=lambda message: on_error(message) if current() else None,
            on_finished=lambda: None)

    def _model(self, project: Project, model_run_id: str) -> Model:
        return Model(project, project.workspace.model_runs[model_run_id])

    def explain_roi(self, model_run_id: str, roi_id: str, compared_id: str,
                    names: tuple[str, str], on_done: Callable[[ContributionView], None],
                    on_error: Callable[[str], None]) -> None:
        """The contributions of an ROI, compared with another one or (``""``) the average."""
        project = self._state.project
        if project is None:
            return
        model, rois = self._model(project, model_run_id), project.workspace.rois
        roi, compared = rois[roi_id], rois[compared_id] if compared_id else None
        self._run("roi", lambda: model.explain_rois(roi, compared),
                  lambda found: on_done(self._view(model, found, names)), on_error)

    def explain_pixel(self, result: PredictionResult, frame: int, row: int,
                      on_done: Callable[[ContributionView, str], None],
                      on_error: Callable[[str], None]) -> None:
        """The contributions of a pixel of a prediction map, compared with the average."""
        project = self._state.project
        if project is None:
            return
        model = self._model(project, result.prediction_run.model_run_id)
        prediction = Prediction(model, result)
        names = (f"the pixel at frame {frame}, row {row}", AVERAGE)
        self._run("pixel", lambda: prediction.explain_pixel(frame, row),
                  lambda found: on_done(self._view(model, found, names), model.target.name),
                  on_error)

    def compare(self, model_run_ids: Sequence[str], on_done: Callable[[Any], None],
                on_error: Callable[[str], None]) -> None:
        """The comparison of several models."""
        project = self._state.project
        if project is None:
            return
        models = [self._model(project, run_id) for run_id in model_run_ids]
        self._run("compare", lambda: project.compare_models(models), on_done, on_error)

    def test(self, model_run_id: str, n_permutations: int, on_done: Callable[[Evidence], None],
             on_error: Callable[[str], None]) -> None:
        """The tests of the Evidence page."""
        project = self._state.project
        if project is None:
            return
        model = self._model(project, model_run_id)
        numbers = model.record.model_type != "PLS-DA"

        def run() -> Evidence:
            return Evidence(model.permutation_test(n_permutations),
                            model.cv_anova() if numbers else None,
                            model.jack_knife() if numbers else None)

        self._run("evidence", run, on_done, on_error)

    @staticmethod
    def _view(model: Model, found: Explanation, names: tuple[str, str]) -> ContributionView:
        return ContributionView(found, 1, *names,
                                prefix="PC" if model.record.model_type in ("PCR", "PCA")
                                else "LV",
                                unit=model.target.unit)


__all__ = ["Explanations"]
