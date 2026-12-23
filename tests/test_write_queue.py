"""Small edits are shown at once and written behind, in order (plan project-io, I5;
viewer-workspace-ui contract, Writes).

On a network drive each small edit (a value, a sample label, an ROI role, a name) opened,
wrote and closed the project on the UI thread: the window froze about 0.8 s per edit.
"""

from __future__ import annotations

import threading
import time

import h5py
import pytest

from enginir import Project
from enginir.io import project_store
from enginir.viewer._state import ProjectState

from ._qt import wait_until
from ._scans import labelled_project


@pytest.fixture()
def held(tmp_path, qapp, monkeypatch):
    """A ProjectState on a labelled project whose next sample-label write (``holds`` of them)
    waits for ``release``; ``fail`` makes a held write fail instead."""
    project, _dataset = labelled_project(tmp_path)
    state = ProjectState()
    state.open_project(project.path)
    events = {"writing": threading.Event(), "release": threading.Event(), "fail": False,
              "threads": [], "holds": 1}
    real = project_store.save_roi_samples

    def held_samples(path, changes):
        events["threads"].append(threading.current_thread())
        if events["holds"] > 0:
            events["holds"] -= 1
            events["writing"].set()
            assert events["release"].wait(10), "the test did not release the write"
            if events["fail"]:
                raise OSError("the network drive went away")
        return real(path, changes)

    monkeypatch.setattr(project_store, "save_roi_samples", held_samples)
    yield state, events
    events["release"].set()
    state.wait_for_writes()
    state.close()


def _stored_sample(path: str, roi_id: str) -> str:
    with h5py.File(path, "r") as f:
        return str(f["rois"][roi_id].attrs.get("sample", ""))


def test_an_edit_is_shown_at_once_and_written_behind(held):
    state, events = held
    roi_id = sorted(state.rois)[0]
    state.set_roi_samples([(roi_id, "S-1")])  # returns while the write waits
    assert state.rois[roi_id].sample == "S-1" and state.pending_writes == 1
    assert events["writing"].wait(10)
    assert events["threads"][0] is not threading.main_thread(), "written off the UI thread"
    assert _stored_sample(state.project_path, roi_id) == ""
    events["release"].set()
    state.wait_for_writes()
    assert _stored_sample(state.project_path, roi_id) == "S-1"


def test_edits_of_two_windows_reach_the_file_in_order(held):
    """One queue per file in the process: a later edit in another window is written after."""
    state, events = held
    other = ProjectState()
    other.open_project(state.project_path)
    roi_id = sorted(state.rois)[0]
    try:
        state.set_roi_samples([(roi_id, "first")])
        assert events["writing"].wait(10)
        other.set_roi_samples([(roi_id, "second")])
        time.sleep(0.3)  # time enough for a separate queue to write "second" first
        events["release"].set()
        other.wait_for_writes()
        state.wait_for_writes()
        assert _stored_sample(state.project_path, roi_id) == "second"
        assert state.rois[roi_id].sample == "second"
    finally:
        other.close()


def test_a_read_or_a_direct_write_waits_for_the_queued_edits(held, qapp):
    """Nothing in the process reads the project's objects without a queued edit, or overtakes
    it with a write (a removal before a queued label of the same ROI)."""
    state, events = held
    failures: list[str] = []
    state.write_failed.connect(failures.append)
    roi_id = sorted(state.rois)[0]
    state.set_roi_samples([(roi_id, "S-2")])
    assert events["writing"].wait(10)
    threading.Timer(0.3, events["release"].set).start()
    assert Project.open(state.project_path).workspace.rois[roi_id].sample == "S-2"
    events["release"].clear()
    events["holds"] = 1
    state.set_roi_samples([(roi_id, "S-3")])
    threading.Timer(0.3, events["release"].set).start()
    state.remove_roi(roi_id)  # written at once, after the queued label
    assert roi_id not in Project.open(state.project_path).workspace.rois
    state.wait_for_writes()
    qapp.processEvents()
    assert failures == [], "the queued label was written before the removal"


def test_a_failed_write_is_shown_and_the_project_read_again(held, qapp):
    state, events = held
    roi_ids = sorted(state.rois)
    target_id = next(iter(state.targets))
    before = state.target_assignments[(roi_ids[1], target_id)].value
    failures: list[str] = []
    state.write_failed.connect(failures.append)
    events["fail"] = True
    state.set_roi_samples([(roi_ids[0], "lost")])
    assert events["writing"].wait(10)
    state.set_roi_values([(roi_ids[1], target_id, before + 1.0)])  # queued behind it
    assert state.rois[roi_ids[0]].sample == "lost"
    events["release"].set()
    wait_until(qapp, lambda: failures)
    assert "A sample label was not written" in failures[0]
    assert "Not written either: A target value" in failures[0]
    assert state.rois[roi_ids[0]].sample is None, "the window shows what the file holds"
    assert state.target_assignments[(roi_ids[1], target_id)].value == pytest.approx(before)
    events["fail"] = False
    state.set_roi_samples([(roi_ids[0], "kept")])  # the queue writes again
    state.wait_for_writes()
    assert _stored_sample(state.project_path, roi_ids[0]) == "kept"


def test_closing_waits_for_the_last_edits(held):
    state, events = held
    roi_id = sorted(state.rois)[0]
    state.set_roi_samples([(roi_id, "S-4")])
    assert events["writing"].wait(10)
    threading.Timer(0.3, events["release"].set).start()
    state.close()
    assert _stored_sample(state.project_path, roi_id) == "S-4"


def test_a_window_closes_after_its_last_edits_are_written(qapp, tmp_path, monkeypatch):
    from enginir.viewer import open_project

    project, _dataset = labelled_project(tmp_path)
    release = threading.Event()
    real = project_store.save_roi_samples

    def held_samples(path, changes):
        assert release.wait(10)
        return real(path, changes)

    monkeypatch.setattr(project_store, "save_roi_samples", held_samples)
    window = open_project(project.path)
    roi_id = sorted(window.project_state.rois)[0]
    window.project_state.set_roi_samples([(roi_id, "S-5")])
    threading.Timer(0.6, release.set).start()
    window.close()
    assert _stored_sample(str(project.path), roi_id) == "S-5"


def test_a_large_write_starts_after_the_queued_edits(held, qapp):
    state, events = held
    roi_id = sorted(state.rois)[0]
    order: list[str] = []
    state.set_roi_samples([(roi_id, "S-6")])
    assert events["writing"].wait(10)
    done: list[object] = []

    from PyQt6.QtWidgets import QWidget

    window = QWidget()
    state.write_in_background(window=window, text="Saving",
                              write=lambda: order.append(_stored_sample(state.project_path,
                                                                        roi_id)),
                              on_done=done.append)
    threading.Timer(0.3, events["release"].set).start()
    wait_until(qapp, lambda: done)
    assert order == ["S-6"], "the large write saw the queued label already written"
    window.close()


def test_at_exit_a_long_queue_is_written_and_only_a_stalled_one_is_given_up(tmp_path):
    """Up to 1.9.1 the exit waited 60 s in all, and a longer queue (about 75 edits on the
    user's share) lost the rest; now a queue is given up only when no edit ends."""
    from enginir import _write_queue
    from tests._scans import warnings_during

    queue = _write_queue.write_queue(tmp_path / "slow.h5")
    written: list[int] = []
    for i in range(8):  # 0.4 s in all, 0.05 s each
        queue.submit(f"edit {i}", lambda i=i: (time.sleep(0.05), written.append(i)))
    assert _write_queue.wait_for_all_queued_writes(stall=0.2)
    assert written == list(range(8))

    release = threading.Event()
    queue.submit("a value of s0", lambda: release.wait(10))  # a drive that hangs
    queue.submit("the label of s1", lambda: None)
    try:
        done, messages = warnings_during(
            lambda: _write_queue.wait_for_all_queued_writes(stall=0.2))
    finally:
        release.set()
    assert not done
    assert any("not written: the label of s1" in message for message in messages), messages


def test_at_exit_an_edit_whose_work_goes_on_is_not_given_up(tmp_path):
    """A session's first write to a network project copies the project first (a backup); a
    copy longer than the stall must not be taken for a stalled drive (review of 1.9.1)."""
    from enginir import _write_queue

    queue = _write_queue.write_queue(tmp_path / "backed up.h5")
    written: list[str] = []

    def backup_then_edit():
        for _block in range(12):  # 0.6 s of copying, a block every 0.05 s
            time.sleep(0.05)
            _write_queue.note_progress()
        written.append("edit")

    queue.submit("the first edit", backup_then_edit)
    assert _write_queue.wait_for_all_queued_writes(stall=0.3)
    assert written == ["edit"]
