"""Reusable background-job helpers for responsive viewer service actions."""

from __future__ import annotations

import atexit
import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget

from .._logging import get_logger
from ._theme import secondary_text_style

if TYPE_CHECKING:
    from ._loading import LoadingProgressEvent

logger = get_logger(__name__)


#: The library's cancellation errors, by the module that defines them: reported to the
#: caller and logged as info, not as a failure.
_CANCELLATIONS = (("enginir.modeling._bands", "BandProposalCancelledError"),
                  ("enginir.modeling._service", "FitCancelledError"),
                  ("enginir.prediction._service", "PredictionCancelledError"))


def _is_cancellation(exc: BaseException) -> bool:
    """Whether ``exc`` is a cancellation, without importing anything.

    A module that is not loaded cannot have raised its error, so the classes are
    looked up in ``sys.modules`` (an import here could run during shutdown).
    """
    for module_name, class_name in _CANCELLATIONS:
        cls = getattr(sys.modules.get(module_name), class_name, None)
        if isinstance(cls, type) and isinstance(exc, cls):
            return True
    return False


class BackgroundWorker(QObject):
    """Execute one callable in a worker thread and surface success/error.

    The object stays on the thread that made it; only :meth:`run` is called on
    the job's thread, and its signals reach their receivers' thread queued.
    """

    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self._fn = fn
        #: Set when ``fn`` has returned or raised (read without Qt, e.g. at exit).
        self.done = threading.Event()

    @pyqtSlot()
    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:
            if _is_cancellation(exc):
                logger.info("Background viewer job canceled: {}", exc)
            else:
                logger.exception("Background viewer job failed: {}", exc)
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(result)
        finally:
            self.done.set()
            self.finished.emit()


class BusyStatusWidget(QWidget):
    """Compact status label plus indeterminate progress bar.

    The widget also emits ``status_changed(text, busy)`` so shell-level summary
    pages can mirror the same busy state without polling the owning workflow
    view.
    """

    #: Emitted on every status change. Args: (text, busy)
    status_changed = pyqtSignal(str, bool)

    def __init__(self, *, idle_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._idle_text = idle_text

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.label = QLabel(idle_text)
        self.label.setStyleSheet(secondary_text_style())
        layout.addWidget(self.label)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(6)
        self.progress.hide()
        layout.addWidget(self.progress)

    def set_idle(self, text: str | None = None) -> None:
        """Show one idle/status message and hide the progress bar."""
        resolved_text = self._idle_text if text is None else text
        self.label.setText(resolved_text)
        self.progress.hide()
        self.status_changed.emit(resolved_text, False)

    def set_busy(self, text: str) -> None:
        """Show one busy message and an indeterminate progress bar."""
        self.label.setText(text)
        self.progress.setRange(0, 0)  # Qt's own busy animation
        self.progress.show()
        self.status_changed.emit(text, True)

    def set_progress(self, event: LoadingProgressEvent) -> None:
        """Show a progress message; the bar is determinate when the event has a total."""
        self.label.setText(event.message)
        if event.total > 0 and not event.indeterminate:
            self.progress.setRange(0, event.total)
            self.progress.setValue(max(0, min(event.completed, event.total)))
        else:
            self.progress.setRange(0, 0)
        self.progress.show()
        self.status_changed.emit(event.message, True)

    def snapshot(self) -> tuple[str, bool]:
        """Return the shown message and whether the busy indicator is visible."""
        return self.label.text(), not self.progress.isHidden()


class _CallbackRelay(QObject):
    """Ensure background job callbacks run on the owner's thread."""

    def __init__(
        self,
        *,
        on_success: Callable[[Any], None],
        on_error: Callable[[str], None],
        on_finished: Callable[[], None],
        parent: QObject,
    ) -> None:
        super().__init__(parent)
        self._on_success = on_success
        self._on_error = on_error
        self._on_finished = on_finished

    @pyqtSlot(object)
    def handle_success(self, result: Any) -> None:
        self._on_success(result)

    @pyqtSlot(str)
    def handle_error(self, message: str) -> None:
        self._on_error(message)

    @pyqtSlot()
    def handle_finished(self) -> None:
        self._on_finished()


class _JobThread(QThread):
    """Runs a worker, without an event loop and without owning any Qt object.

    A worker moved to the thread was deleted on it. Qt deletes an object while it holds
    a lock of the objects connected to it and calls their ``disconnectNotify``, for which
    PyQt takes the GIL; the main thread, holding the GIL, waits for the same lock when it
    connects a signal, e.g. inside ``QPushButton()`` or ``QMenu()``: both hung for good
    (until 1.9.8). So no Qt object may be deleted on this thread.
    """

    def __init__(self, worker: BackgroundWorker) -> None:
        super().__init__()
        self._worker = worker

    def run(self) -> None:
        self._worker.run()


# Jobs whose thread is still running. Holding them here guarantees that a
# QThread is never garbage-collected while it runs, which would make Qt abort
# the process (for example when the view that started the job is closed).
_RUNNING_JOBS: set[tuple[QThread, BackgroundWorker, QObject]] = set()


def start_background_job(
    *,
    owner: QObject,
    fn: Callable[[], Any],
    on_success: Callable[[Any], None],
    on_error: Callable[[str], None],
    on_finished: Callable[[], None],
) -> tuple[QThread, BackgroundWorker, QObject]:
    """Run ``fn`` in a new QThread and call the callbacks on ``owner``'s thread.

    ``on_success(result)`` or ``on_error(message)`` is called, then
    ``on_finished()``. The job is kept alive until its thread has finished,
    even if the caller drops the returned references.

    Returns
    -------
    tuple
        ``(thread, worker, relay)``.
    """
    relay = _CallbackRelay(
        on_success=on_success,
        on_error=on_error,
        on_finished=on_finished,
        parent=owner,
    )
    worker = BackgroundWorker(fn)
    thread = _JobThread(worker)
    worker.succeeded.connect(relay.handle_success)
    worker.failed.connect(relay.handle_error)
    job = (thread, worker, relay)
    _RUNNING_JOBS.add(job)
    thread.finished.connect(relay.handle_finished)
    thread.finished.connect(lambda: _RUNNING_JOBS.discard(job))
    thread.finished.connect(worker.deleteLater)  # both on the thread that started the job
    thread.finished.connect(thread.deleteLater)
    thread.start()
    return job


def start_background_job_soon(
    *,
    owner: QObject,
    fn: Callable[[], Any],
    on_success: Callable[[Any], None],
    on_error: Callable[[str], None],
    on_finished: Callable[[], None],
) -> None:
    """:func:`start_background_job`, once control is back in the event loop.

    For jobs started while a window is built or about to be shown: the thread
    then never starts during ``show()`` (on macOS a project window hung there
    while a job thread started, 2026-11-19). Nothing starts if ``owner`` is
    deleted before.
    """
    from PyQt6 import sip
    from PyQt6.QtCore import QTimer

    def start() -> None:
        if not sip.isdeleted(owner):
            start_background_job(owner=owner, fn=fn, on_success=on_success,
                                 on_error=on_error, on_finished=on_finished)

    QTimer.singleShot(0, start)


def wait_for_running_jobs(stall: float = 60.0) -> bool:
    """Let running jobs finish; ``True`` if none is left.

    Called before the interpreter exits: a job thread that still reads a project
    file while Python shuts down crashes or hangs the process (h5py, Qt). Waits
    for each job's function to return, then for its thread to end with the thread-safe
    ``wait``; no Qt events are processed, so windows half torn down at
    exit are not touched. Results are delivered if the event loop runs again.

    Gives up only when no job ends for ``stall`` seconds (a read that hangs on a
    network drive): a canceled job ends at its next poll, a chunk or a fold
    later, which on a slow share can take longer than any fixed total
    (engiNIR 1.9.3; before, 10 s in all).
    """
    # The jobs stay in _RUNNING_JOBS: their threads' queued ``finished`` handlers remove
    # them when the event loop runs; dropping the last reference here would delete a
    # QThread under those handlers.
    jobs = list(_RUNNING_JOBS)
    running = [worker for _thread, worker, _relay in jobs]
    last_end = time.monotonic()
    while running:
        still = [worker for worker in running if not worker.done.is_set()]
        if len(still) < len(running):
            last_end = time.monotonic()  # a job ended: the clock starts again
        running = still
        if running and time.monotonic() - last_end > stall:
            break
        if running:
            running[0].done.wait(0.05)
    left = len(running)
    for thread, worker, _relay in jobs:
        if not worker.done.is_set():
            continue
        try:
            if not thread.wait(int(stall * 1000)):
                left += 1
        except RuntimeError:  # the C++ thread object is gone already
            pass
    if left:
        logger.warning("{} background job(s) still running at exit: none ended for {} s",
                       left, stall)
    return not left


atexit.register(wait_for_running_jobs)


__all__ = ["BackgroundWorker", "BusyStatusWidget", "start_background_job",
           "start_background_job_soon",
           "wait_for_running_jobs"]
