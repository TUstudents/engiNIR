"""Small project edits written in order on one background thread (plan project-io, I5).

On a network drive every write of a small edit (a target value, a sample label,
an ROI job, a name) opens, writes and closes the project file: about 0.8 s on
the user's share, during which a window that wrote it on its own thread froze.
:class:`Project` validates the edit and updates its objects at once and hands
the file write to a :class:`WriteQueue`, which writes the edits in order.

There is one queue per project file in the process, shared by every
:class:`Project` that writes behind on it, so edits of two windows reach the
file in the order they were made. A failed write stops the queue: the edits
behind it are dropped (named in the log and to the listeners), and the
listeners re-read the project, so the objects in memory never hold an edit the
file does not.
"""

from __future__ import annotations

import atexit
import os
import threading
import weakref
from collections import deque
from collections.abc import Callable
from typing import Any

from ._logging import get_logger

logger = get_logger(__name__)

#: ``listener(message, dropped)``: a write failed with ``message``; ``dropped`` names the
#: queued edits that were not written. Called on the queue's thread.
FailureListener = Callable[[str, list[str]], None]


class WriteQueue:
    """Writes submitted edits one after the other on a daemon thread."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._items: deque[tuple[str, Callable[[], Any]]] = deque()
        self._busy = False
        self._finished = 0  # edits written or failed: progress, for waiting at exit
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._listeners: weakref.WeakKeyDictionary[Any, FailureListener] = \
            weakref.WeakKeyDictionary()

    def listen(self, owner: Any, listener: FailureListener) -> None:
        """Call ``listener`` after a failed write, as long as ``owner`` lives (or :meth:`unlisten`)."""
        with self._condition:
            self._listeners[owner] = listener

    def unlisten(self, owner: Any) -> None:
        with self._condition:
            self._listeners.pop(owner, None)

    @property
    def pending(self) -> int:
        """Edits submitted and not written yet (the one being written included)."""
        with self._condition:
            return len(self._items) + int(self._busy)

    def submit(self, description: str, write: Callable[[], Any]) -> None:
        """Write ``write()`` after every edit submitted before; ``description`` names it."""
        with self._condition:
            self._items.append((description, write))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True,
                                                name=f"enginir-writes {os.path.basename(self.path)}")
                self._thread.start()
            self._condition.notify_all()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until every submitted edit is written (or dropped); ``False`` on timeout."""
        with self._condition:
            return self._condition.wait_for(lambda: not self._items and not self._busy,
                                            timeout=timeout)

    def wait_while_writing(self, stall: float) -> bool:
        """Block until every submitted edit is written, as long as one ends, or the work of
        one goes on (:func:`note_progress`, e.g. a backup copy), every ``stall`` seconds;
        ``False`` when the queue stalled (e.g. a network drive that hangs)."""
        with self._condition:
            while self._items or self._busy:
                finished, steps = self._finished, _PROGRESS[0]
                if not self._condition.wait_for(
                        lambda: self._finished != finished
                        or not (self._items or self._busy), timeout=stall) \
                        and _PROGRESS[0] == steps:
                    return False
            return True

    def _run(self) -> None:
        while True:
            with self._condition:
                if not self._condition.wait_for(lambda: bool(self._items), timeout=30.0):
                    self._thread = None  # idle: the next submit starts a new thread
                    return
                description, write = self._items.popleft()
                self._busy = True
            try:
                write()
            except Exception as exc:  # reported to the listeners, which re-read the project
                with self._condition:
                    dropped = [name for name, _write in self._items]
                    self._items.clear()
                    listeners = list(self._listeners.values())
                logger.error("{} was not written to {}: {}{}", description, self.path, exc,
                             f"; not written either: {', '.join(dropped)}" if dropped else "")
                message = f"{description} was not written to the project: {exc}"
                for listener in listeners:
                    try:
                        listener(message, dropped)
                    except Exception as listener_error:  # one listener must not stop the queue
                        logger.error("A write-failure listener failed: {}", listener_error)
            finally:
                with self._condition:
                    self._busy = False
                    self._finished += 1
                    self._condition.notify_all()


_QUEUES: dict[str, WriteQueue] = {}
_QUEUES_LOCK = threading.Lock()


def write_queue(path: str | os.PathLike[str]) -> WriteQueue:
    """The process's write queue of the project file at ``path``."""
    key = os.path.normcase(os.path.abspath(os.fspath(path)))
    with _QUEUES_LOCK:
        queue = _QUEUES.get(key)
        if queue is None:
            queue = _QUEUES[key] = WriteQueue(os.fspath(path))
        return queue


def wait_for_queued_writes(path: str | os.PathLike[str]) -> None:
    """Block until the queued edits of ``path`` are written, unless called on the queue's thread.

    Every write to a project file and every read of its objects calls it first, so
    nothing in the process overtakes a queued edit or reads the file without it.
    """
    key = os.path.normcase(os.path.abspath(os.fspath(path)))
    with _QUEUES_LOCK:
        queue = _QUEUES.get(key)
    if queue is not None and threading.current_thread() is not queue._thread:
        queue.wait()


#: Steps of work done for edits that are not edits themselves (blocks of a backup copy):
#: the exit wait counts them as progress, so a long copy is not taken for a stalled drive.
_PROGRESS = [0]


def note_progress() -> None:
    """Count a step of work done for a queued edit, e.g. a block of a backup copy (the
    first write of a session to a network project, engiNIR 1.9.3)."""
    _PROGRESS[0] += 1


def wait_for_all_queued_writes(stall: float = 60.0) -> bool:
    """Let every queue write its edits; ``True`` if all were written.

    Registered with :mod:`atexit`: the queues' threads are daemons, and an edit
    still queued when Python exits would be lost. There is no limit in all (a
    long queue on a slow drive is written to its end, about 0.8 s per edit on
    the user's share); a queue is given up only when no edit of it ended, and no
    work for one went on (a backup copy), for ``stall`` seconds, and its edits
    not written are named in the log (before 1.9.2: 60 s in all).
    """
    with _QUEUES_LOCK:
        queues = list(_QUEUES.values())
    done = True
    for queue in queues:
        if not queue.wait_while_writing(stall):
            with queue._condition:
                left = [name for name, _write in queue._items]
            logger.error("Edits of {} were not written when engiNIR exited: none ended for {} s"
                         "{}", queue.path, stall, f"; not written: {', '.join(left)}"
                         if left else "")
            done = False
    return done


atexit.register(wait_for_all_queued_writes)
