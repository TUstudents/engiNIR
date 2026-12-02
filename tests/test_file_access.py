"""Reads and writes of one project file from several threads (plan network-speed, P7).

HDF5 refuses to open a file for writing while the same process reads it; the viewer
reads in background jobs while the window writes edits, and an edit made during a
read was lost ("file is already open for read-only").
"""

from __future__ import annotations

import threading
import time

import pytest

from enginir import Project
from enginir.io import project_store as store

from ._scans import framed_scan


def _project(tmp_path):
    project = Project.create(tmp_path / "p.h5")
    project.add_target("API", unit="%")
    scan = project.add_dataset(framed_scan(tmp_path / "s.h5"))
    roi = scan.add_roi("r", frames=(3, 5), rows=(0, 5))
    return project, roi


def _hold(open_file, path, events: dict[str, threading.Event]) -> threading.Thread:
    """A thread that keeps ``open_file(path)`` open until ``events['release']`` is set."""
    def run():
        with open_file(path):
            events["holding"].set()
            events["release"].wait(10)

    thread = threading.Thread(target=run)
    thread.start()
    assert events["holding"].wait(10)
    return thread


def _events() -> dict[str, threading.Event]:
    return {"holding": threading.Event(), "release": threading.Event()}


def _in_thread(fn) -> tuple[threading.Thread, dict]:
    outcome: dict = {}

    def run():
        try:
            outcome["result"] = fn()
        except BaseException as exc:  # reported to the test
            outcome["error"] = exc
        outcome["at"] = time.perf_counter()

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


def test_an_edit_during_a_read_of_another_thread_is_stored_after_it(tmp_path):
    project, roi = _project(tmp_path)
    events = _events()
    reader = _hold(store._read_file, project.path, events)
    writer, outcome = _in_thread(lambda: project.set_value(roi, "API", 7.5))
    writer.join(0.3)
    assert writer.is_alive() and not outcome, "the edit waits for the read"
    events["release"].set()
    reader.join(10)
    writer.join(10)
    assert "error" not in outcome, outcome.get("error")
    stored = Project.open(project.path).workspace.target_assignments
    assert [a.value for a in stored.values() if a.roi_id == roi.roi_id] == [7.5]


def test_a_read_waits_for_a_write_and_new_reads_wait_behind_a_waiting_write(tmp_path):
    project, roi = _project(tmp_path)
    write_events = _events()
    writer = _hold(lambda path: store._open_project(path, writable=True), project.path,
                   write_events)
    reader, read = _in_thread(lambda: store.load_project_store(project.path))
    reader.join(0.3)
    assert reader.is_alive(), "a read waits for the write"
    write_events["release"].set()
    writer.join(10)
    reader.join(10)
    assert "error" not in read and "rois" in read["result"]

    read_events = _events()
    first_reader = _hold(store._read_file, project.path, read_events)
    edit, edited = _in_thread(lambda: project.set_value(roi, "API", 3.0))
    time.sleep(0.2)  # the edit now waits for the first read
    late_reader, late = _in_thread(lambda: store.load_project_store(project.path))
    late_reader.join(0.3)
    assert late_reader.is_alive(), "a new read waits behind the waiting edit"
    read_events["release"].set()
    for thread in (first_reader, edit, late_reader):
        thread.join(10)
    assert "error" not in edited and "error" not in late
    # The late read sees the edit: it waited behind it (timestamps taken after the calls
    # return can come in either order under load).
    values = [assignment["value"]
              for assignments in late["result"]["target_assignments"].values()
              for roi_id, assignment in assignments.items() if roi_id == roi.roi_id]
    assert values == [3.0], "the edit is not starved by later reads"


def test_a_thread_that_reads_cannot_write_and_says_so(tmp_path):
    project, roi = _project(tmp_path)
    with store._read_file(project.path), pytest.raises(RuntimeError, match="open for reading"):
        project.set_value(roi, "API", 1.0)
    with store._open_project(project.path, writable=True):  # its own write: reads nest
        assert "rois" in store.load_project_store(project.path)


def test_a_read_inside_the_threads_own_write_uses_hdf5s_open_file(tmp_path, monkeypatch):
    """On Windows a second handle may not read a file HDF5 holds open for writing
    (PermissionError in CI): inside its own write a thread reads the project's objects
    through HDF5's open file, not the block cache's own handle (plan project-io, I2)."""
    from enginir.io import _block_cache

    project, _roi = _project(tmp_path)
    opened: list[str] = []
    real = _block_cache.BlockCacheFile

    class Recorded(real):
        def __init__(self, path):
            opened.append(str(path))
            super().__init__(path)

    monkeypatch.setattr(_block_cache, "BlockCacheFile", Recorded)
    with store._open_project(project.path, writable=True):
        assert "rois" in store.load_project_store(project.path)
    assert opened == []
    store.load_project_store(project.path)
    assert opened == [project.path], "outside a write: the block cache"


def test_a_write_is_not_held_up_by_a_suspended_reference_iterator(tmp_path):
    """Between the items of ``iter_roi_reference_spectra`` the file is closed: an edit
    of another thread goes ahead, and a read of the loop's own thread cannot deadlock
    with it."""
    from ._scans import every_stored_object_project

    path = every_stored_object_project(tmp_path)
    project = Project.open(path)
    roi_ids = [roi.roi_id for roi in project.workspace.rois.values()]
    dataset_id = next(iter(project.workspace.datasets))
    references = store.iter_roi_reference_spectra(path, roi_ids)
    next(references)
    edit, outcome = _in_thread(lambda: store.save_dataset_label(path, dataset_id, "edited"))
    edit.join(5)
    assert not edit.is_alive() and "error" not in outcome, "the edit waited for the loop"
    assert len(list(references)) == len(roi_ids) - 1
    assert store.load_project_store(path)["datasets"][dataset_id]["label"] == "edited"
