"""Local copies of a network project's ROI pixels (plan project-io, I7).

``load_roi_spectra_batch``, ``load_roi_spectra_matrix`` and
``load_roi_band_images`` read a ROI's stored pixels from here when the project
is on a network drive and a copy exists, and keep a copy after reading them from
the project. A copy is ``<cache>/<project id>/<ROI dataset>.npy``
(:func:`enginir._local_cache.cache_root`); it is used only if its shape and dtype
are those of the stored dataset, so a damaged or foreign file is read again
from the project and replaced. Every cache failure is logged and the read goes
to the project: the cache never stops a read.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .._local_cache import LIMIT_BYTES, cache_root, evict
from .._logging import get_logger
from . import _drives

logger = get_logger(__name__)


def _storage_dtype(dataset: h5py.Dataset) -> np.dtype:
    """The dtype ROI pixels are read in: float32 if floating, else uint16."""
    return np.dtype(np.float32) if dataset.dtype.kind == "f" else np.dtype(np.uint16)


class RoiCache:
    """The cached ROI pixels of one project."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def _file(self, key: str) -> Path:
        return self.folder / (key.strip("/").replace("/", "_") + ".npy")

    def get(self, key: str, dataset: h5py.Dataset) -> np.ndarray | None:
        """The copy of ``key`` if it fits ``dataset`` (shape, dtype), else ``None``."""
        path = self._file(key)
        if not path.is_file():
            return None
        try:
            array = np.load(path, allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:  # EOFError: an empty or cut-off file
            logger.warning("Local copy {} is unreadable ({}); reading the project", path, exc)
            path.unlink(missing_ok=True)
            return None
        if array.shape != tuple(dataset.shape) or array.dtype != _storage_dtype(dataset):
            logger.warning("Local copy {} is {} {}, the project's ROI {} {}; reading the project",
                           path, array.shape, array.dtype, tuple(dataset.shape),
                           _storage_dtype(dataset))
            path.unlink(missing_ok=True)
            return None
        try:
            os.utime(path)  # recently used: evicted last
        except OSError:
            pass
        return array

    def put(self, key: str, array: np.ndarray) -> None:
        """Keep a copy of ``array`` (written to a temporary file, then renamed)."""
        path = self._file(key)
        temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with open(temporary, "wb") as handle:
                np.save(handle, np.ascontiguousarray(array), allow_pickle=False)
            os.replace(temporary, path)
            evict(LIMIT_BYTES)
        except OSError as exc:
            logger.warning("Could not keep a local copy of {}: {}", key, exc)
            temporary.unlink(missing_ok=True)


def for_project(path: Any, f: h5py.File) -> RoiCache | None:
    """The cache of the open project ``f`` at ``path``, or ``None`` (not on a network drive)."""
    if not _drives.is_network_path(path):
        return None
    project_id = f["project_meta"].attrs.get("project_id")
    if isinstance(project_id, bytes):
        project_id = project_id.decode("utf-8")
    if not isinstance(project_id, str) or not project_id or os.sep in project_id \
            or "/" in project_id:
        return None
    return RoiCache(cache_root() / "rois" / project_id)
