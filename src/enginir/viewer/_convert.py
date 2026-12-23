"""Opening a project of an earlier engiNIR: it is converted into a new file first."""

from __future__ import annotations

import os

import h5py
from PyQt6.QtWidgets import QMessageBox, QWidget

from .._logging import get_logger
from ..io import _file_access, migrate_project
from ..io._hdf5_groups import decode
from ..io.project_store import EARLIER_FILE_SCHEMA_VERSIONS, migrated_name
from ._loading import ViewerBusyContext

logger = get_logger(__name__)


def is_earlier_project(path: str) -> bool:
    """Whether ``path`` is a project in a format engiNIR can convert."""
    try:
        with _file_access.reading(path), h5py.File(path, "r") as f:
            meta = f.get("project_meta")
            return isinstance(meta, h5py.Group) \
                and decode(meta.attrs.get("FileSchemaVersion", "")) in EARLIER_FILE_SCHEMA_VERSIONS
    except OSError:
        return False  # the reader says why


def current_project(parent: QWidget | None, path: str) -> str | None:
    """``path``, or for a project of an earlier format the converted copy the user agreed to.

    A copy made before is opened again. ``None`` when the user did not agree or the
    conversion failed; the earlier file is never changed.
    """
    if not is_earlier_project(path):
        return path
    target = migrated_name(path)
    if os.path.exists(target):
        if QMessageBox.question(
                parent, "Project of an earlier version",
                f"{os.path.basename(path)} was converted before. Open the converted project "
                f"{os.path.basename(target)}?") == QMessageBox.StandardButton.Yes:
            return target
        return None
    if QMessageBox.question(
            parent, "Project of an earlier version",
            f"{os.path.basename(path)} was made with engiNIR 1. engiNIR 2 works with a converted "
            f"copy, {os.path.basename(target)}, in the same folder. The models predict as before, "
            "and the project gets an audit trail. The original file is not changed; changes made "
            "to it later do not reach the copy.\n\nConvert and open the copy?"
    ) != QMessageBox.StandardButton.Yes:
        return None
    busy = ViewerBusyContext(f"Converting project: {path}")
    busy.begin()
    try:
        return str(migrate_project(path, target))
    except (OSError, ValueError) as exc:
        busy.end()
        logger.error("Cannot convert {}: {}", path, exc)
        QMessageBox.critical(parent, "Cannot convert the project", str(exc))
        return None
    finally:
        busy.end()


__all__ = ["current_project", "is_earlier_project"]
