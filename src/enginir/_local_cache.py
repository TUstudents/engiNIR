"""The local cache: copies of a project's ROI pixels on this computer (plan project-io, I7).

On a network drive a session read every ROI's pixels again (65 s for the
Project ROIs tab of a 15-ROI project at 2 MB/s, about 50 s per fit). Stored ROI
pixels never change (a stored object is never overwritten, ids are UUIDs), so a
copy kept here stays valid; later sessions read it from the local disk. Only for
projects on a network drive, and at most :data:`LIMIT_BYTES` in all, the least
recently used copies removed first. Not part of the project format: deleting the
folder loses nothing.

A light module (no NumPy): the Preferences dialog shows the size and clears it.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ._logging import get_logger

logger = get_logger(__name__)

#: The cache's size limit (decided by the user, 2026-11-29): about three projects of 15
#: ROIs of 7 MB.
LIMIT_BYTES = 400 * 1000 * 1000
#: Overrides the cache folder (tests, or a larger local disk).
CACHE_ENV = "ENGINIR_CACHE_DIR"


def cache_root() -> Path:
    """The cache folder: ``$ENGINIR_CACHE_DIR``, or ``~/.enginir/cache``."""
    folder = os.environ.get(CACHE_ENV)
    return Path(folder) if folder else Path.home() / ".enginir" / "cache"


def _entries(root: Path) -> list[tuple[float, int, Path]]:
    """``(last use, size, path)`` of every cached file."""
    entries = []
    if not root.is_dir():
        return entries
    for path in root.rglob("*.npy"):
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((stat.st_mtime, stat.st_size, path))
    return entries


def cache_size() -> int:
    """Bytes the cache holds."""
    return sum(size for _used, size, _path in _entries(cache_root()))


def clear_cache() -> int:
    """Delete the cache; return the bytes it held."""
    root = cache_root()
    size = cache_size()
    if root.is_dir():
        shutil.rmtree(root, ignore_errors=True)
    logger.info("Cleared the local cache {} ({:.0f} MB)", root, size / 1e6)
    return size


def evict(limit: int = LIMIT_BYTES) -> None:
    """Remove the least recently used copies until the cache holds at most ``limit`` bytes."""
    entries = sorted(_entries(cache_root()))
    total = sum(size for _used, size, _path in entries)
    for _used, size, path in entries:
        if total <= limit:
            break
        try:
            path.unlink()
            total -= size
        except OSError as exc:  # in use by another process: the next eviction tries again
            logger.warning("Could not remove {} from the local cache: {}", path, exc)
