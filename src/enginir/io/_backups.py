"""A backup of a network project before a session's first write (plan project-io, I8).

HDF5 has no journal: a write cut off by a lost network connection can damage
the whole project file, not one object. Before a viewer session writes to a
project on a network drive the first time, the file is copied to
``~/.enginir/backups/<project id>/<name> <path digest>/<name> <date and time>.h5``
(or ``$ENGINIR_BACKUP_DIR``); the last :data:`KEEP` backups of each project
file are kept (copies of a project share its id, engiNIR 1.9.3).
Decided by the user 2026-11-29: only for projects on a network drive (about
35 s for 70 MB on the user's share, once per session), at the first write;
headless ``Project`` makes none unless asked (:func:`keep_backups`).

The copy is taken while no thread of the process writes the file (it holds the
file's read access), so it is a consistent project. A failed backup is logged
and the write goes on.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import threading
import time
from pathlib import Path

import h5py

from .._logging import get_logger
from .._write_queue import note_progress
from . import _drives, _file_access

logger = get_logger(__name__)

#: Backups kept per project, the newest.
KEEP = 3
#: Overrides the backup folder.
BACKUP_ENV = "ENGINIR_BACKUP_DIR"
#: Bytes copied between two progress notes (:func:`enginir._write_queue.note_progress`).
_BLOCK = 16 * 1024 * 1024

_LOCK = threading.Lock()
_WANTED: set[str] = set()
_DONE: set[str] = set()
_KEY_LOCKS: dict[str, threading.Lock] = {}


def backup_root() -> Path:
    """The backup folder: ``$ENGINIR_BACKUP_DIR``, or ``~/.enginir/backups``."""
    folder = os.environ.get(BACKUP_ENV)
    return Path(folder) if folder else Path.home() / ".enginir" / "backups"


def _key(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def keep_backups(path: str | os.PathLike[str]) -> bool:
    """Back the project at ``path`` up before this process first writes to it, if it is on
    a network drive; return whether it will."""
    if not _drives.is_network_path(path):
        return False
    with _LOCK:
        _WANTED.add(_key(path))
    return True


def needs_backup(path: str | os.PathLike[str]) -> bool:
    """Whether the next write to ``path`` makes a backup first."""
    key = _key(path)
    with _LOCK:
        return key in _WANTED and key not in _DONE


def back_up_before_write(path: str | os.PathLike[str]) -> Path | None:
    """Make this session's backup of ``path`` if it is due; return it (``None``: none made).

    Called before every write to a project file; other threads that write meanwhile
    wait for the one backup.
    """
    if not needs_backup(path):
        return None
    key = _key(path)
    with _LOCK:
        key_lock = _KEY_LOCKS.setdefault(key, threading.Lock())
    with key_lock:
        if not needs_backup(path):
            return None
        try:
            backup = _back_up(Path(path))
        except (OSError, ValueError) as exc:
            logger.error("Could not back up {} before writing to it: {}", path, exc)
            backup = None
        with _LOCK:
            _DONE.add(key)
        return backup


def _file_folder(path: Path) -> str:
    """The backup folder of one project file: its name and a digest of its full path."""
    digest = hashlib.sha256(_key(path).encode("utf-8")).hexdigest()[:8]
    return f"{path.stem} {digest}"


def _back_up(path: Path) -> Path:
    started = time.monotonic()
    with _file_access.reading(path):  # no write of this process meanwhile
        with h5py.File(path, "r") as f:
            project_id = f["project_meta"].attrs.get("project_id", "")
        if isinstance(project_id, bytes):
            project_id = project_id.decode("utf-8")
        # One folder per project file: copies of a project share its id, and one file's
        # sessions must not prune the other's backups (engiNIR 1.9.3).
        folder = (backup_root() / (str(project_id).replace("/", "_") or "unknown")
                  / _file_folder(path))
        folder.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H-%M-%S UTC")
        target = folder / f"{path.stem} {stamp}.h5"
        count = 2
        while target.exists():
            target = folder / f"{path.stem} {stamp} ({count}).h5"
            count += 1
        partial = target.with_name(target.name + ".part")
        try:
            # In blocks, each counted as progress: the exit wait for queued edits must not
            # take a long copy (a large project on a slow share) for a stalled drive.
            buffer = bytearray(_BLOCK)  # one buffer for every block
            view = memoryview(buffer)
            with open(path, "rb") as source, open(partial, "wb") as copy:
                while size := source.readinto(buffer):
                    copy.write(view[:size])
                    note_progress()
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
    backups = sorted(folder.glob("*.h5"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in backups[KEEP:]:
        try:
            old.unlink()
        except OSError as exc:
            logger.warning("Could not remove the old backup {}: {}", old, exc)
    logger.info("Backed up {} to {} ({:.0f} MB, {:.1f} s)", path, target,
                target.stat().st_size / 1e6, time.monotonic() - started)
    return target
