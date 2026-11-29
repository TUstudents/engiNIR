"""One readers-writer lock per project file in this process.

HDF5 refuses to open a file for writing while the same process has it open
for reading: ``OSError: Unable to synchronously open file (file is already
open for read-only)``. The viewer reads a project in background jobs (tiles,
spectra summaries, checks) while the window writes an edit, so without
coordination an edit made during a read was lost (plan network-speed, P7).

Every open of a project file goes through :func:`reading` or :func:`writing`:

- reads share the lock;
- a write waits until the reads open now have closed; meanwhile new reads of
  other threads wait behind it, so a stream of reads cannot starve it;
- the writing thread may read and write again inside its write (nested);
- a thread that holds a read and asks to write gets an error at once (it
  would wait for itself; HDF5 refuses that open too).

Paths are compared after :func:`os.path.abspath` and
:func:`os.path.normcase` only: resolving links would cost network round
trips on a share.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from .._checks import log_and_raise
from .._logging import get_logger

logger = get_logger(__name__)

#: A wait longer than this is logged (an edit that waited for a read, or the reverse).
_LOGGED_WAIT_S = 0.5


class _FileLock:
    """The readers-writer lock of one file."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._readers: dict[int, int] = {}  # thread id -> number of reads it has open
        self._writer: int | None = None
        self._write_depth = 0
        self._waiting_writers = 0

    def _may_read(self, me: int) -> bool:
        if self._writer is not None:
            return self._writer == me
        # Behind a waiting writer, unless this thread already reads (it would wait for
        # itself: the writer waits for its open read).
        return not self._waiting_writers or me in self._readers

    @contextmanager
    def reading(self, path: str) -> Iterator[None]:
        me = threading.get_ident()
        started = time.perf_counter()
        with self._changed:
            while not self._may_read(me):
                self._changed.wait()
            self._readers[me] = self._readers.get(me, 0) + 1
        _log_wait("read", path, started)
        try:
            yield
        finally:
            with self._changed:
                self._readers[me] -= 1
                if not self._readers[me]:
                    del self._readers[me]
                self._changed.notify_all()

    @contextmanager
    def writing(self, path: str) -> Iterator[None]:
        me = threading.get_ident()
        started = time.perf_counter()
        with self._changed:
            if self._writer != me:
                if me in self._readers:
                    log_and_raise("{} is open for reading in this thread; it cannot be written "
                                  "until that read has ended", path, error=RuntimeError)
                self._waiting_writers += 1
                try:
                    while self._writer is not None or self._readers:
                        self._changed.wait()
                finally:
                    self._waiting_writers -= 1
                self._writer = me
            self._write_depth += 1
        _log_wait("write", path, started)
        try:
            yield
        finally:
            with self._changed:
                self._write_depth -= 1
                if not self._write_depth:
                    self._writer = None
                self._changed.notify_all()


def _log_wait(what: str, path: str, started: float) -> None:
    waited = time.perf_counter() - started
    if waited > _LOGGED_WAIT_S:
        logger.info("A {} of {} waited {:.1f}s for another thread's access to end", what, path,
                    waited)


_LOCKS: dict[str, _FileLock] = {}
_REGISTRY = threading.Lock()


def _lock(path: str | os.PathLike[str]) -> tuple[_FileLock, str]:
    key = os.path.normcase(os.path.abspath(os.fspath(path)))
    with _REGISTRY:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _LOCKS[key] = _FileLock()
    return lock, key


@contextmanager
def reading(path: str | os.PathLike[str]) -> Iterator[None]:
    """Hold a shared read of ``path`` (see the module docstring)."""
    lock, key = _lock(path)
    with lock.reading(key):
        yield


@contextmanager
def writing(path: str | os.PathLike[str]) -> Iterator[None]:
    """Hold the write of ``path``: no other thread reads or writes it meanwhile."""
    lock, key = _lock(path)
    with lock.writing(key):
        yield


def writing_here(path: str | os.PathLike[str]) -> bool:
    """Whether the calling thread holds the write of ``path`` (it is inside its own write)."""
    lock, _key = _lock(path)
    with lock._changed:
        return lock._writer == threading.get_ident()


__all__ = ["reading", "writing", "writing_here"]
