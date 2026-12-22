"""Viewer windows are deleted when they close (viewer-workspace-ui contract, Window lifetime).

A closed window is deleted by Qt at a safe point of the event loop, keeps no
data, receives no project refresh, and nothing calls it afterwards.
"""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from enginir import Project
from enginir.io import save_hdf5


def _deleted_later(qapp) -> None:
    """Run Qt's pending deletions and Python's collector, as after an event-loop turn."""
    from PyQt6.QtCore import QEvent
    from PyQt6.QtWidgets import QApplication

    qapp.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    gc.collect()


def _scan(path, value=1500) -> str:
    rng = np.random.default_rng(value)
    save_hdf5(str(path), rng.integers(value, value + 500, (8, 4, 6)).astype(np.uint16),
              np.linspace(1000.0, 1600.0, 6))
    return str(path)


@pytest.fixture()
def project_path(tmp_path):
    """A project with one dataset and one ROI with a value."""
    project = Project.create(tmp_path / "project.h5")
    project.add_target("API", unit="%")
    project.add_dataset(_scan(tmp_path / "scan.h5")).add_roi(
        "A1", frames=(0, 2), rows=(0, 1), values={"API": 2.0})
    return project.path


def test_a_closed_window_is_deleted(qapp, project_path):
    from PyQt6 import sip

    from enginir.viewer import open_project

    window = open_project(project_path)
    window.close()
    _deleted_later(qapp)
    assert sip.isdeleted(window)


def test_a_closed_window_releases_its_data_while_its_opener_stays_open(qapp, tmp_path):
    """A data file opened from Open Recent in a window without a project opens a second
    window; closing it frees the cube."""
    from PyQt6 import sip
    from PyQt6.QtWidgets import QApplication

    from enginir.viewer import open_viewer
    from enginir.viewer._viewer import HSIViewer

    opener = open_viewer(_scan(tmp_path / "first.h5"))
    before = [w for w in QApplication.topLevelWidgets() if isinstance(w, HSIViewer)]
    opener._open_data_path(_scan(tmp_path / "second.h5", 2500))
    (opened,) = [w for w in QApplication.topLevelWidgets()
                 if isinstance(w, HSIViewer) and not any(w is b for b in before)]
    cube = weakref.ref(opened.state.cube)
    opened.close()
    _deleted_later(qapp)
    assert cube() is None, "the closed window still holds its cube"
    assert not sip.isdeleted(opener) and opener.state.cube.shape == (8, 4, 6)
    opener.close()


def test_a_closed_window_is_not_refreshed_by_writes_in_another(qapp, project_path, monkeypatch):
    from enginir.viewer import _state, open_project

    reloads: list[object] = []
    original = _state.ProjectState.reload

    def counted(self, *args, **kwargs):
        reloads.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(_state.ProjectState, "reload", counted)
    writer, closed = open_project(project_path), open_project(project_path)
    closed_state = closed.project_state
    closed.close()
    _deleted_later(qapp)
    assert closed_state not in _state._OPEN_STATES
    api = next(iter(writer.project_state.targets))
    roi = next(iter(writer.project_state.rois))
    writer.project_state.set_roi_values([(roi, api, 3.0)])
    _deleted_later(qapp)
    assert closed_state not in reloads
    writer.close()


def test_the_welcome_window_is_deleted_when_it_closes(qapp):
    from PyQt6 import sip

    from enginir.viewer._welcome import WelcomeWindow

    welcome = WelcomeWindow()
    welcome.show()
    welcome.close()
    _deleted_later(qapp)
    assert sip.isdeleted(welcome)


def test_a_job_that_ends_after_its_window_closed_calls_nothing(qapp, project_path):
    """The job's thread finishes; none of its callbacks reaches the deleted window."""
    import threading

    from PyQt6 import sip

    from enginir.viewer import open_project
    from enginir.viewer._jobs import start_background_job, wait_for_running_jobs

    window = open_project(project_path)
    release = threading.Event()
    called: list[str] = []
    start_background_job(
        owner=window, fn=lambda: release.wait(5) and "done",
        on_success=lambda result: called.append(f"success {window.windowTitle()}"),
        on_error=lambda message: called.append(f"error {window.windowTitle()}"),
        on_finished=lambda: called.append(f"finished {window.windowTitle()}"))
    window.close()
    _deleted_later(qapp)
    assert sip.isdeleted(window)
    release.set()
    assert wait_for_running_jobs(stall=5.0)
    _deleted_later(qapp)
    assert called == []


@pytest.mark.parametrize("job", ["fit", "prediction"])
def test_closing_a_window_while_its_job_runs_asks_and_stops_it(qapp, example, boxes,
                                                                monkeypatch, job):
    """A fit or a prediction used to run on after its window closed (its result lost, the
    exit waiting for it). Now closing asks; No keeps the window, Yes stops the job."""
    import threading
    import time

    from PyQt6.QtWidgets import QMessageBox

    from enginir.modeling import FitCancelledError
    from enginir.prediction import PredictionCancelledError
    from enginir.viewer import open_project
    from enginir.viewer._jobs import wait_for_running_jobs

    started = threading.Event()

    def runs_until_cancelled(*_args, cancel=None, cancelled=None, **_kwargs):
        started.set()
        stop, deadline = cancel or cancelled, time.monotonic() + 10
        while not stop():
            if time.monotonic() > deadline:
                return []  # never cancelled: ends late, so the exit check below fails
            time.sleep(0.01)
        raise (FitCancelledError if job == "fit" else PredictionCancelledError)("stopped")

    window = open_project(example)
    if job == "fit":
        monkeypatch.setattr("enginir.modeling.fit_model_run", runs_until_cancelled)
        window.show_step("model")
        window._modeling_view._btn_fit_model.click()
        question = "A model is being fitted. Stop it and close the window?"
    else:
        monkeypatch.setattr("enginir.viewer._prediction.predict_rois", runs_until_cancelled)
        view, state = window._prediction_view, window.project_state
        view._start_roi_job([next(iter(state.model_runs))], list(state.rois.values()),
                            scope="all datasets")
        question = "A prediction is running. Stop it and close the window?"
    assert started.wait(10)
    boxes.answer = QMessageBox.StandardButton.No
    window.close()
    assert window.isVisible(), "No keeps the window open"
    assert not wait_for_running_jobs(stall=0.2), "and the job running"
    boxes.answer = QMessageBox.StandardButton.Yes
    window.close()
    _deleted_later(qapp)
    assert wait_for_running_jobs(stall=5.0), "Yes stops the job"
    assert boxes.question == [question, question]


def _fit_until_cancelled(monkeypatch, started):
    """Patch the fit with one that runs until it is cancelled (10 s at most)."""
    import time

    from enginir.modeling import FitCancelledError

    def runs(*_args, cancel=None, **_kwargs):
        started.set()
        deadline = time.monotonic() + 10
        while not cancel():
            if time.monotonic() > deadline:
                return None  # never cancelled: ends late, so the exit check fails
            time.sleep(0.01)
        raise FitCancelledError("stopped")

    monkeypatch.setattr("enginir.modeling.fit_model_run", runs)


def test_opening_another_project_while_a_fit_runs_asks_and_stops_it(qapp, example, boxes,
                                                                     monkeypatch, tmp_path):
    """Review of 1.9.1: opening another project left the fit running, its result dropped
    later. Now it asks as closing does; No keeps the project and the fit."""
    import threading
    from pathlib import Path

    from PyQt6.QtWidgets import QMessageBox

    from enginir.viewer import open_project
    from enginir.viewer._jobs import wait_for_running_jobs

    other = Project.create(tmp_path / "other.h5").path
    started = threading.Event()
    _fit_until_cancelled(monkeypatch, started)
    window = open_project(example)
    window.show_step("model")
    window._modeling_view._btn_fit_model.click()
    assert started.wait(10)
    boxes.answer = QMessageBox.StandardButton.No
    window._open_project_btn_clicked_with_path(str(other))
    assert Path(window.project_state.project_path) == Path(example), "No keeps the project"
    assert not wait_for_running_jobs(stall=0.2), "and the fit running"
    boxes.answer = QMessageBox.StandardButton.Yes
    window._open_project_btn_clicked_with_path(str(other))
    assert wait_for_running_jobs(stall=5.0), "Yes stops the fit"
    assert Path(window.project_state.project_path) == Path(other)
    question = "A model is being fitted. Stop it and open another project?"
    assert boxes.question.count(question) == 2
    window.close()
    _deleted_later(qapp)


def test_a_result_of_a_project_replaced_at_its_path_is_not_taken(qapp, tmp_path, boxes):
    """Review of 1.9.1: job results were matched to the project by its path, so a fit of a
    project replaced by New Project at the same path was stored in the new one."""
    from enginir.viewer import open_project

    path = Project.create(tmp_path / "project.h5").path
    window = open_project(path)
    started_in = window.project_state.project
    window.project_state.new_project(str(path))
    current = window.project_state.project
    assert window._modeling_view._job_result_is_stale(str(path), what="model",
                                                      job_project=started_in)
    assert window._prediction_view._result_of_another_project(str(path), "Prediction",
                                                              job_project=started_in)
    assert not window._modeling_view._job_result_is_stale(str(path), what="model",
                                                          job_project=current)
    assert not window._prediction_view._result_of_another_project(
        str(path), "Prediction", job_project=current)
    assert len(boxes.information) == 2
    window.close()
    _deleted_later(qapp)


def test_cancel_stops_a_map_prediction_in_its_roi_phase(qapp, example, boxes, monkeypatch):
    """Review of 1.9.1: after its map the prediction of the data file's ROIs ignored Cancel."""
    import threading
    import time

    from enginir.viewer import open_project
    from enginir.viewer._jobs import wait_for_running_jobs

    started = threading.Event()

    def rois_until_cancelled(*_args, cancelled=None, **_kwargs):
        started.set()
        deadline = time.monotonic() + 10
        while not (cancelled is not None and cancelled()):
            if time.monotonic() > deadline:
                return None  # never cancelled
            time.sleep(0.01)
        return None  # stops between ROIs and returns what it has

    monkeypatch.setattr("enginir.viewer._prediction.predict_with_model_run", lambda **_k: None)
    monkeypatch.setattr("enginir.viewer._prediction.predict_rois", rois_until_cancelled)
    window = open_project(example)
    view, state = window._prediction_view, window.project_state
    dataset_id = next(roi.dataset_id for roi in state.rois.values() if roi.job == "prediction")
    view._start_map_job(next(iter(state.model_runs)), dataset_id)
    assert started.wait(10)
    view.cancel_running_job()
    assert wait_for_running_jobs(stall=5.0), "the ROI phase stops"
    qapp.processEvents()
    assert boxes.warning == [] and boxes.critical == []
    window.close()
    _deleted_later(qapp)


def test_the_predict_dialog_checks_its_choices_without_reading_a_model(qapp, example,
                                                                        monkeypatch):
    """Review of 1.9.1: the Predict dialog's check loaded the model's stored artifact on
    every change, on the UI thread (seconds on a network drive)."""
    from enginir.viewer import open_project

    def no_read(*_args, **_kwargs):
        raise AssertionError("the model was read")

    window = open_project(example)
    monkeypatch.setattr("enginir.prediction._service.load_model_run_prediction_artifact",
                        no_read)
    view, state = window._prediction_view, window.project_state
    reasons = [view._map_check(model_run_id, dataset_id)
               for model_run_id in state.model_runs for dataset_id in state.datasets]
    assert reasons and not any("the model was read" in (reason or "") for reason in reasons)
    window.close()
    _deleted_later(qapp)


def test_at_exit_jobs_ending_one_after_another_are_waited_for_and_a_stalled_one_given_up(
        qapp):
    """Review of 1.9.1: the exit waited 10 s for all jobs together, e.g. a canceled
    prediction inside a slow read; now it gives up only when no job ends for ``stall``."""
    import threading
    import time

    from PyQt6.QtWidgets import QWidget

    from enginir.viewer._jobs import start_background_job, wait_for_running_jobs

    assert wait_for_running_jobs(stall=30.0), "jobs of earlier tests end first"
    owner = QWidget()
    for delay in (0.3, 0.6, 0.9):  # each within 0.5 s of the one before, 0.9 s in all
        start_background_job(owner=owner, fn=lambda d=delay: time.sleep(d),
                             on_success=lambda _r: None, on_error=lambda _m: None,
                             on_finished=lambda: None)
    assert wait_for_running_jobs(stall=0.5)
    release = threading.Event()
    for _ in range(2):
        start_background_job(owner=owner, fn=lambda: release.wait(10),
                             on_success=lambda _r: None, on_error=lambda _m: None,
                             on_finished=lambda: None)
    began = time.monotonic()
    assert not wait_for_running_jobs(stall=0.3)
    assert time.monotonic() - began < 0.6, "the second stalled job is not waited for again"
    release.set()
    assert wait_for_running_jobs(stall=5.0)
    owner.deleteLater()
    _deleted_later(qapp)


def test_asking_about_running_jobs_builds_no_page(qapp, example):
    """Closing a window asked the Predict page whether it ran a job, and so built it, a
    whole page, inside closeEvent; on macOS that hung (CI of 1.9.3)."""
    from enginir.viewer import open_project

    window = open_project(example)
    assert window._prediction_page is None, "built on first use"
    assert window._stop_running_jobs()
    assert window._prediction_page is None
    window.close()
    _deleted_later(qapp)


# Buttons and menus made while the threads of many short jobs end.
_JOBS_AND_WIDGETS = """
import os, time
from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QMenu, QPushButton, QWidget
from enginir.viewer import _jobs

app = QApplication([])
owner, ended = QWidget(), []
until = time.monotonic() + 20
while len(ended) < 1500 and time.monotonic() < until:
    if len(_jobs._RUNNING_JOBS) < 6:
        _jobs.start_background_job(owner=owner, fn=lambda: time.sleep(0.001),
                                   on_success=lambda _r: None, on_error=print,
                                   on_finished=lambda: ended.append(1))
    for _ in range(6):
        holder = QWidget()
        QHBoxLayout(holder).addWidget(QPushButton("Show"))
        QMenu(holder).addAction("x")
        holder.deleteLater()
    app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
print("not hung")
import sys; sys.stdout.flush()
os._exit(0)
"""


@pytest.mark.timeout(90)
def test_a_job_that_ends_while_a_widget_is_made_does_not_hang_the_window():
    """1.10: the job's worker was deleted on its own thread, under a lock of Qt and waiting
    for the GIL; the main thread, inside QPushButton() with the GIL, waited for that lock."""
    import subprocess
    import sys

    try:
        run = subprocess.run([sys.executable, "-c", _JOBS_AND_WIDGETS], capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("the main thread hung while jobs ended")
    assert "not hung" in run.stdout, run.stdout + run.stderr
