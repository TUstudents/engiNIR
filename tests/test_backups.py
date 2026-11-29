"""A project on a network drive is backed up before a session's first write (plan
project-io, I8).

HDF5 has no journal: a write cut off by a lost connection can damage the whole file.
"""

from __future__ import annotations

import os
import threading

import pytest

from enginir import Project
from enginir.io import _backups, _drives
from enginir.io import project_store
from enginir.viewer._state import ProjectState

from ._scans import labelled_project


@pytest.fixture()
def network(tmp_path, monkeypatch):
    """Every path counts as on a network drive; backups go to ``tmp_path / "backups"``,
    and this process has made none yet. Records the thread of each copy."""
    monkeypatch.setattr(_drives, "is_network_path", lambda path: True)
    monkeypatch.setenv(_backups.BACKUP_ENV, str(tmp_path / "backups"))
    monkeypatch.setattr(_backups, "_WANTED", set())
    monkeypatch.setattr(_backups, "_DONE", set())
    copies: list[threading.Thread] = []
    real = _backups.shutil.copyfile

    def copy(source, target):
        copies.append(threading.current_thread())
        return real(source, target)

    monkeypatch.setattr(_backups.shutil, "copyfile", copy)
    (tmp_path / "share").mkdir()
    project, _dataset = labelled_project(tmp_path / "share")
    return project, copies


def _backups_of(project) -> list:
    return sorted(_backups.backup_root().rglob("*.h5"))


def test_the_first_write_of_a_session_backs_up_the_project_as_it_was(network, qapp):
    project, copies = network
    state = ProjectState()
    state.open_project(project.path)
    try:
        roi_ids = sorted(state.rois)
        state.define_target(project.target("API"))  # unchanged target: a write all the same
        state.set_roi_samples([(roi_ids[0], "S-1")])
        state.set_roi_samples([(roi_ids[1], "S-2")])
        state.wait_for_writes()
        backups = _backups_of(project)
        assert len(backups) == 1 and len(copies) == 1, "one backup per session"
        assert copies[0] is not threading.main_thread(), "the window keeps painting"
        before = Project.open(backups[0]).workspace.rois
        assert before[roi_ids[0]].sample is None, "the backup holds the project before the write"
    finally:
        state.close()


def test_a_queued_edit_is_backed_up_by_the_write_queue(network, qapp):
    project, copies = network
    state = ProjectState()
    state.open_project(project.path)
    try:
        roi_id = sorted(state.rois)[0]
        state.set_roi_samples([(roi_id, "S-1")])
        assert state.rois[roi_id].sample == "S-1"
        state.wait_for_writes()
        assert len(copies) == 1 and copies[0].name.startswith("enginir-writes")
        assert Project.open(_backups_of(project)[0]).workspace.rois[roi_id].sample is None
    finally:
        state.close()


def test_the_last_three_backups_of_a_project_are_kept(network, qapp):
    project, _copies = network
    _backups.keep_backups(project.path)
    made = []
    for session in range(5):
        _backups._DONE.clear()  # a new session
        made.append(_backups.back_up_before_write(project.path))
        os.utime(made[-1], (1_000_000 + session, 1_000_000 + session))
    assert _backups_of(project) == sorted(made[2:])


def test_a_project_on_a_local_disk_is_not_backed_up(network, qapp, monkeypatch):
    project, copies = network
    monkeypatch.setattr(_drives, "is_network_path", lambda path: False)
    state = ProjectState()
    state.open_project(project.path)
    try:
        state.set_roi_samples([(sorted(state.rois)[0], "S-1")])
        state.wait_for_writes()
        assert copies == [] and _backups_of(project) == []
    finally:
        state.close()


def test_a_failed_backup_is_logged_and_the_write_goes_on(network, qapp, monkeypatch):
    project, _copies = network
    monkeypatch.setattr(_backups.shutil, "copyfile",
                        lambda source, target: (_ for _ in ()).throw(OSError("disk full")))
    _backups.keep_backups(project.path)
    roi_id = sorted(project.workspace.rois)[0]
    project_store.save_roi_sample(project.path, roi_id, "S-1")
    assert Project.open(project.path).workspace.rois[roi_id].sample == "S-1"
    assert not _backups.needs_backup(project.path), "not tried again at every write"
