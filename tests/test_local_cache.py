"""A network project's ROI pixels are kept on this computer (plan project-io, I7).

On a network drive every session read every ROI's pixels again: 65 s for the Project ROIs
tab of a 15-ROI project, about 50 s per fit. Stored pixels never change, so a local copy
stays valid; at most 400 MB, only for projects on a network drive.
"""

from __future__ import annotations

import os

import h5py
import numpy as np
import pytest

from enginir import _local_cache
from enginir.io import _drives, _roi_cache
from enginir.io.project_store import (load_roi_band_images, load_roi_spectra_batch,
                                      load_roi_spectra_matrix)

from ._scans import labelled_project


@pytest.fixture()
def network_project(tmp_path, monkeypatch):
    """A labelled project taken for one on a network drive; reads of ROI pixels counted."""
    (tmp_path / "share").mkdir()
    project, _dataset = labelled_project(tmp_path / "share")
    monkeypatch.setattr(_drives, "is_network_path", lambda path: True)
    monkeypatch.setenv(_local_cache.CACHE_ENV, str(tmp_path / "cache"))
    reads: list[str] = []
    real = h5py.Dataset.__getitem__

    def counting(self, selection, *args, **kwargs):
        if (self.name or "").startswith("/rois/") and self.name.endswith("/spectra"):
            reads.append(self.name)
        return real(self, selection, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", counting)
    return project, reads


def _keys(project) -> list[str]:
    return [f"/rois/{roi_id}/spectra" for roi_id in sorted(project.workspace.rois)]


def test_a_second_read_of_a_network_projects_pixels_comes_from_the_local_disk(
        network_project):
    project, reads = network_project
    keys = _keys(project)
    first = load_roi_spectra_batch(project.path, keys)
    assert reads, "the first read comes from the project"
    assert _local_cache.cache_size() > 0
    reads.clear()
    again = load_roi_spectra_batch(project.path, keys)
    matrix, rows = load_roi_spectra_matrix(project.path, keys, n_bands=first[keys[0]].shape[1])
    rois = dict(project.workspace.rois)
    images = load_roi_band_images(project.path, rois, [3, 1])
    assert reads == [], "no pixels read from the project"
    for key in keys:
        np.testing.assert_array_equal(again[key], first[key])
        assert again[key].dtype == np.uint16
        np.testing.assert_array_equal(matrix[rows[key]], first[key])
    for roi_id, roi in rois.items():
        f0, f1, r0, r1 = roi.spatial_bounds
        expected = first[f"/rois/{roi_id}/spectra"][:, [3, 1]].reshape(f1 - f0 + 1,
                                                                        r1 - r0 + 1, 2)
        np.testing.assert_array_equal(images[roi_id], expected)


def test_a_copy_that_does_not_fit_the_stored_roi_is_read_again_and_replaced(network_project):
    project, reads = network_project
    key = _keys(project)[0]
    stored = load_roi_spectra_batch(project.path, [key])[key]
    copy = next(_local_cache.cache_root().rglob("*.npy"))
    np.save(copy, stored[:-1])  # a different shape
    reads.clear()
    np.testing.assert_array_equal(load_roi_spectra_batch(project.path, [key])[key], stored)
    assert reads, "read from the project again"
    assert np.load(copy).shape == stored.shape, "and the copy replaced"
    copy.write_bytes(b"not an array")
    np.testing.assert_array_equal(load_roi_spectra_batch(project.path, [key])[key], stored)
    for damaged in (b"", copy.read_bytes()[:20]):  # empty, or cut off in its header
        copy.write_bytes(damaged)
        np.testing.assert_array_equal(load_roi_spectra_batch(project.path, [key])[key], stored)


def test_the_cache_keeps_at_most_its_limit_the_oldest_copies_going_first(network_project,
                                                                          monkeypatch):
    project, _reads = network_project
    first, second = _keys(project)[:2]
    load_roi_spectra_batch(project.path, [first])
    size = _local_cache.cache_size()
    old_copy = next(_local_cache.cache_root().rglob("*.npy"))
    os.utime(old_copy, (1_000_000, 1_000_000))  # used long ago
    monkeypatch.setattr(_roi_cache, "LIMIT_BYTES", int(size * 1.5))
    load_roi_spectra_batch(project.path, [second])
    remaining = list(_local_cache.cache_root().rglob("*.npy"))
    assert len(remaining) == 1 and remaining[0] != old_copy
    assert _local_cache.cache_size() <= size * 1.5


def test_a_project_on_a_local_disk_keeps_no_copy(network_project, monkeypatch):
    project, reads = network_project
    monkeypatch.setattr(_drives, "is_network_path", lambda path: False)
    load_roi_spectra_batch(project.path, _keys(project))
    assert _local_cache.cache_size() == 0 and not _local_cache.cache_root().exists()


def test_network_drives_are_told_by_their_file_system():
    mounts = _drives._parse_proc_mounts(
        "/dev/sda1 / ext4 rw 0 0\n"
        "//server/share /mnt/lab\\040data cifs rw 0 0\n"
        "C:\\134 /mnt/c 9p rw 0 0\n"
        "server:/export /home/u/nfs nfs4 rw 0 0\n"
        "//server/gr /mnt/Gr\u00f6\u00dfe cifs rw 0 0\n"
        "//server/x /mnt/back\\134slash cifs rw 0 0\n")
    assert ("/mnt/lab data", "cifs") in mounts
    assert ("/mnt/Gr\u00f6\u00dfe", "cifs") in mounts, "a non-ASCII mount point as it is"
    assert ("/mnt/back\\slash", "cifs") in mounts
    assert _drives._mount_is_network("/mnt/Gr\u00f6\u00dfe/p.h5", tuple(mounts))
    assert _drives._mount_is_network("/mnt/lab data/project.h5", tuple(mounts))
    assert _drives._mount_is_network("/home/u/nfs/p.h5", tuple(mounts))
    assert not _drives._mount_is_network("/home/u/p.h5", tuple(mounts))
    assert not _drives._mount_is_network("/mnt/c/p.h5", tuple(mounts)), "WSL drvfs: local"
    assert not _drives._mount_is_network("/mnt/labdata/p.h5", tuple(mounts))
    mac = _drives._parse_macos_mounts(
        "/dev/disk3s1 on / (apfs, local, journaled)\n"
        "//u@server/share on /Volumes/share (smbfs, nodev, nosuid, mounted by u)\n")
    assert _drives._mount_is_network("/Volumes/share/p.h5", tuple(mac))
    assert not _drives._mount_is_network("/Users/u/p.h5", tuple(mac))
    types = {"Z:\\": 4, "C:\\": 3}
    assert _drives._windows_network("Z:\\data\\p.h5", types.__getitem__)
    assert not _drives._windows_network("C:\\data\\p.h5", types.__getitem__)
    assert _drives._windows_network("\\\\server\\share\\p.h5", types.__getitem__)


def test_preferences_show_the_cache_and_clear_it(qapp, tmp_path, monkeypatch):
    from enginir.viewer._preferences import Preferences, PreferencesDialog

    monkeypatch.setenv(_local_cache.CACHE_ENV, str(tmp_path / "cache"))
    folder = _local_cache.cache_root() / "rois" / "p"
    folder.mkdir(parents=True)
    np.save(folder / "rois_r_spectra.npy", np.zeros((1000, 1000), np.uint16))
    dialog = PreferencesDialog(Preferences())
    try:
        assert dialog.cache_size.text() == "2 MB" and dialog.clear_cache.isEnabled()
        dialog.clear_cache.click()
        assert dialog.cache_size.text() == "empty" and not dialog.clear_cache.isEnabled()
        assert _local_cache.cache_size() == 0
    finally:
        dialog.deleteLater()
