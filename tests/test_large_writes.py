"""Large project writes run in a background job behind a progress window (plan
network-speed, P4; viewer-workspace-ui contract, Large writes).

Storing ROIs, saving a fitted model and compacting take seconds to minutes on a slow
network drive; on the UI thread they froze the window, and Windows offers to close a
window that has not answered for 5 s.
"""

from __future__ import annotations

import threading

import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication, QDialog

from enginir import Project

from ._qt import wait_for_writes, wait_until
from ._scans import framed_scan


@pytest.fixture()
def held_write(qapp, tmp_path, monkeypatch):
    """A window on a one-scan project whose next stored ROI waits for ``release``."""
    import enginir.viewer._eda as eda
    from enginir import _workflow
    from enginir.viewer import open_project

    project = Project.create(tmp_path / "p.h5")
    scan = project.add_dataset(framed_scan(tmp_path / "s.h5"))
    scan.add_roi("first", frames=(3, 4), rows=(0, 5))
    events = {"writing": threading.Event(), "release": threading.Event(), "thread": None}
    real_save = _workflow.Project.save_roi

    def held_save(self, roi, spectra, **kwargs):
        events["thread"] = threading.current_thread()
        events["writing"].set()
        assert events["release"].wait(10), "the test did not release the write"
        if events.get("fail"):
            raise OSError("the network drive went away")
        return real_save(self, roi, spectra, **kwargs)

    monkeypatch.setattr(_workflow.Project, "save_roi", held_save)
    monkeypatch.setattr(eda.NewROIDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(eda.NewROIDialog, "roi_name", property(lambda self: "drawn"))
    monkeypatch.setattr(eda.NewROIDialog, "target_value", property(lambda self: None))
    window = open_project(project.path)
    window.resize(1200, 800)
    window.show()
    window.show_dataset(scan.record.dataset_id)
    window.wait_for_data_file()
    yield window, events
    events["release"].set()
    wait_for_writes(qapp, window.project_state)
    window.close()


def _progress_shown() -> bool:
    """Whether a progress window of a project write is on screen."""
    from PyQt6.QtWidgets import QProgressDialog

    return any(isinstance(w, QProgressDialog) and w.isVisible()
               and w.windowTitle() == "Writing the project" for w in QApplication.topLevelWidgets())


def _click(widget) -> bool:
    """Send a mouse press to ``widget``; whether it was delivered (not swallowed)."""
    seen: list[QEvent.Type] = []
    original = widget.mousePressEvent
    widget.mousePressEvent = lambda event: seen.append(event.type()) or original(event)
    try:
        point = QPointF(5, 5)
        QApplication.sendEvent(widget, QMouseEvent(
            QEvent.Type.MouseButtonPress, point, widget.mapToGlobal(point),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier))
    finally:
        widget.mousePressEvent = original
    return bool(seen)


def test_a_drawn_roi_is_stored_in_a_job_while_the_window_waits_and_reads_nothing(
        qapp, held_write, monkeypatch):
    window, events = held_write
    state = window.project_state
    refreshes: list[int] = []
    real_checks = type(state.project).checks
    monkeypatch.setattr(type(state.project), "checks",
                        lambda self, **kw: refreshes.append(1) or real_checks(self, **kw))
    rois_signals: list[bool] = []  # whether the write was still running when it came
    state.rois_changed.connect(lambda: rois_signals.append(state.writing))
    mirrored_in: list[threading.Thread] = []
    real_sync = type(state)._sync
    monkeypatch.setattr(type(state), "_sync",
                        lambda self: mirrored_in.append(threading.current_thread()) or real_sync(self))

    window._eda_view.on_training_roi_selected(8, 10, 1, 3)
    assert events["writing"].wait(5)
    assert events["thread"] is not threading.main_thread(), "the write runs in a job"
    assert state.writing
    button = window._eda_view._btn_roi_grid
    assert not _click(button), "the window takes no input while the project is written"
    window.refresh_checks()  # a timer that fires meanwhile: the checks wait
    window._project_rois.rebuild()
    wait_until(qapp, lambda: _progress_shown(), timeout=5)
    assert refreshes == [] and rois_signals == [], "nothing reads or reacts during the write"
    with pytest.raises(RuntimeError, match="write is running"):
        state.write_in_background(window=window, text="another", write=lambda: None)
    window.close()
    assert window.isVisible(), "the window stays until the write has ended"

    events["release"].set()
    wait_for_writes(qapp, state)
    wait_until(qapp, lambda: refreshes)  # the waiting checks run once afterwards
    assert any(roi.name == "drawn" for roi in state.rois.values())
    assert rois_signals == [False], "the write's signals arrive once, after it"
    assert mirrored_in and set(mirrored_in) == {threading.main_thread()}, \
        "the window's mirror is updated on the UI thread"
    assert not _progress_shown() and _click(button), "input again"


def test_a_failed_write_says_why_and_leaves_the_window_usable(qapp, held_write, monkeypatch):
    from enginir.viewer import _eda

    window, events = held_write
    shown: list[str] = []
    monkeypatch.setattr(_eda.QMessageBox, "warning",
                        lambda parent, title, text: shown.append(f"{title}: {text}"))
    events["fail"] = True
    window._eda_view.on_training_roi_selected(8, 10, 1, 3)
    assert events["writing"].wait(5)
    events["release"].set()
    wait_for_writes(qapp, window.project_state)
    assert shown == ["ROI not stored: the network drive went away"]
    assert {roi.name for roi in window.project_state.rois.values()} == {"first"}
    assert not window.project_state.writing and _click(window._eda_view._btn_roi_grid)


def test_an_edit_in_another_window_during_a_large_write_stays_in_both(qapp, held_write):
    """Window B's sample label, written while window A stores an ROI, is not overwritten
    in B by A's older copy when A's write ends; both windows show both changes."""
    from enginir.viewer import open_project

    window, events = held_write
    state = window.project_state
    other = open_project(state.project_path)
    try:
        roi_id = next(r.roi_id for r in state.rois.values() if r.name == "first")
        window._eda_view.on_training_roi_selected(8, 10, 1, 3)
        assert events["writing"].wait(5)
        other.project_state.set_roi_samples([(roi_id, "tray B")])
        other.project_state.wait_for_writes()
        events["release"].set()
        wait_for_writes(qapp, state)
        for shown in (other.project_state, state):
            wait_until(qapp, lambda s=shown: s.rois[roi_id].sample == "tray B"
                       and any(r.name == "drawn" for r in s.rois.values()), timeout=5)
        assert Project.open(state.project_path).workspace.rois[roi_id].sample == "tray B"
    finally:
        other.close()


def test_another_window_takes_input_while_one_window_writes(qapp, held_write):
    """The progress window blocks the writing window only, not every window."""
    from enginir.viewer import open_project

    window, events = held_write
    other = open_project(Project.create(window.project_state.project_path + ".other.h5").path)
    try:
        window._eda_view.on_training_roi_selected(8, 10, 1, 3)
        assert events["writing"].wait(5)
        wait_until(qapp, _progress_shown, timeout=5)
        assert not _click(window._eda_view._btn_roi_grid), "the writing window takes no input"
        assert _click(other._eda_view._btn_roi_grid), "another window takes input"
    finally:
        events["release"].set()
        wait_for_writes(qapp, window.project_state)
        other.close()


def test_a_failed_reread_after_a_large_write_is_reported_and_the_window_stays_usable(
        qapp, held_write, monkeypatch):
    """The reread that follows another window's edit can fail (the drive went away): the
    write's end still runs, the error is shown, and the stale copy is not handed on."""
    from enginir.viewer import _eda, open_project

    window, events = held_write
    state = window.project_state
    shown: list[str] = []
    monkeypatch.setattr(_eda.QMessageBox, "warning",
                        lambda parent, title, text: shown.append(f"{title}: {text}"))
    finished: list[bool] = []
    state.write_finished.connect(lambda: finished.append(True))
    other = open_project(state.project_path)
    try:
        roi_id = next(r.roi_id for r in state.rois.values() if r.name == "first")
        window._eda_view.on_training_roi_selected(8, 10, 1, 3)
        assert events["writing"].wait(5)
        other.project_state.set_roi_samples([(roi_id, "tray B")])
        other.project_state.wait_for_writes()

        def gone() -> None:
            raise OSError("the network drive went away")

        monkeypatch.setattr(state.project, "reload", gone)
        events["release"].set()
        wait_for_writes(qapp, state)
        wait_until(qapp, lambda: bool(shown), timeout=5)
        assert finished == [True] and not state.writing
        assert "could not be read again: the network drive went away" in shown[0]
        assert other.project_state.rois[roi_id].sample == "tray B", "the stale copy is not given"
        assert _click(window._eda_view._btn_roi_grid), "input again"
    finally:
        other.close()


def test_a_drawn_roi_without_data_in_a_pixel_says_so(qapp, tmp_path, monkeypatch, boxes):
    """It was stored, and the fit failed later without naming it. As a prediction ROI it is
    stored, and its spectra are those of its other pixels."""
    import numpy as np

    import enginir.viewer._eda as eda
    from enginir.io import save_hdf5
    from enginir.modeling import roi_spectrum_summaries
    from enginir.viewer import open_project

    cube = np.random.default_rng(0).uniform(0.2, 0.8, (12, 6, 10)).astype(np.float32)
    cube[9, 2, 4] = np.nan
    save_hdf5(str(tmp_path / "s.h5"), cube, np.linspace(1000, 1600, 10))
    project = Project.create(tmp_path / "p.h5")
    scan = project.add_dataset(tmp_path / "s.h5", unit="Reflectance")
    role = ["calibration"]
    monkeypatch.setattr(eda.NewROIDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(eda.NewROIDialog, "roi_name", property(lambda self: "edge"))
    monkeypatch.setattr(eda.NewROIDialog, "role", property(lambda self: role[0]))
    window = open_project(project.path)
    window.show_dataset(scan.record.dataset_id)
    window.wait_for_data_file()
    state = window.project_state
    window._eda_view.on_training_roi_selected(8, 10, 1, 3)
    wait_until(qapp, lambda: boxes.warning)
    assert "ROI 'edge' has 1 of 9 pixels without data" in str(boxes.warning[0])
    assert state.rois == {}

    role[0] = "prediction"
    window._eda_view.on_training_roi_selected(8, 10, 1, 3)
    wait_for_writes(qapp, state)
    (roi,) = state.rois.values()
    ws = state.project.workspace
    summaries, skipped = roi_spectrum_summaries(
        project.path, [roi], datasets=ws.datasets, reference_corrections=ws.reference_corrections,
        signal_unit="Reflectance")
    pixels = cube[8:11, 1:4].reshape(-1, 10)
    np.testing.assert_allclose(summaries[roi.roi_id].mean, np.nanmean(
        pixels[np.isfinite(pixels).all(axis=1)], axis=0), rtol=1e-5)
    assert skipped == {}
    window.close()
