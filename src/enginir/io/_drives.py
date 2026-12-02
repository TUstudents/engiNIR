"""Whether a file is on a network drive (plan project-io, I7 and I8).

The local cache and the backups are only for projects on a network drive: on
a local disk they would copy local data. Decided by the file system:

- Windows: a UNC path (``\\\\server\\share``) or a drive of type ``DRIVE_REMOTE``
  (``GetDriveTypeW``), as a mapped ``Z:`` is;
- Linux and macOS: the mount holding the file is an SMB, NFS, AFP, WebDAV or
  SSH file system (``/proc/mounts``, or ``mount`` on macOS).

WSL's ``/mnt/*`` (drvfs) cannot tell a share from the local disk and counts as
local.
"""

from __future__ import annotations

import ntpath
import os
import re
import subprocess
import sys
from collections.abc import Callable
from functools import lru_cache

from .._logging import get_logger

logger = get_logger(__name__)

#: File system types of network mounts (Linux ``/proc/mounts``, macOS ``mount``).
NETWORK_FILE_SYSTEMS = frozenset({
    "cifs", "smb3", "smbfs", "nfs", "nfs4", "afpfs", "webdav", "davfs", "fuse.davfs2",
    "sshfs", "fuse.sshfs", "afs", "ncpfs",
})
_DRIVE_REMOTE = 4  # GetDriveTypeW


def is_network_path(path: str | os.PathLike[str]) -> bool:
    """Whether ``path`` is on a network drive (``False`` when it cannot be told)."""
    full = os.path.abspath(os.fspath(path))
    try:
        if os.name == "nt":
            return _windows_network(full, _drive_type)
        return _mount_is_network(os.path.realpath(full), _mounts())
    except Exception as exc:  # a detection failure must not stop a read or a write
        logger.warning("Could not tell whether {} is on a network drive: {}", full, exc)
        return False


def _windows_network(path: str, drive_type: Callable[[str], int]) -> bool:
    if path.startswith(("\\\\", "//")):
        return True  # UNC
    drive, _rest = ntpath.splitdrive(path)
    return bool(drive) and drive_type(drive + "\\") == _DRIVE_REMOTE


@lru_cache(maxsize=64)
def _drive_type(root: str) -> int:
    import ctypes

    return int(ctypes.windll.kernel32.GetDriveTypeW(root))  # type: ignore[attr-defined]


def _mount_is_network(path: str, mounts: tuple[tuple[str, str], ...]) -> bool:
    """Whether the longest mount point containing ``path`` has a network file system."""
    best, best_type = "", ""
    for point, fs_type in mounts:
        prefix = point.rstrip("/") + "/"
        if (path == point or path.startswith(prefix) or point == "/") and len(point) > len(best):
            best, best_type = point, fs_type
    return best_type in NETWORK_FILE_SYSTEMS


@lru_cache(maxsize=1)
def _mounts() -> tuple[tuple[str, str], ...]:
    """``(mount point, file system type)`` of every mount, read once per process."""
    if sys.platform == "darwin":
        output = subprocess.run(["/sbin/mount"], capture_output=True, text=True,
                                timeout=5).stdout
        return tuple(_parse_macos_mounts(output))
    with open("/proc/mounts", encoding="utf-8", errors="surrogateescape") as handle:
        return tuple(_parse_proc_mounts(handle.read()))


def _parse_proc_mounts(text: str) -> list[tuple[str, str]]:
    mounts = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 3:
            mounts.append((_unescape_mount_point(fields[1]), fields[2]))
    return mounts


def _unescape_mount_point(field: str) -> str:
    """The kernel writes a space, tab, newline and backslash as octal escapes (``\\040``);
    every other character, ``ß`` among them, is the path's UTF-8 as it is."""
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), field)


def _parse_macos_mounts(text: str) -> list[tuple[str, str]]:
    mounts = []
    for line in text.splitlines():  # //user@server/share on /Volumes/share (smbfs, nodev, ...)
        head, _sep, options = line.rpartition(" (")
        _device, on, point = head.partition(" on ")
        if on and options:
            mounts.append((point, options.split(",")[0].strip(" )")))
    return mounts
