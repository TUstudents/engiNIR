"""The progress window of a large project write (plan network-speed, P4).

Storing a grid of ROIs, saving a fitted model or compacting a project takes
seconds to minutes on a slow network drive. The write runs in a background
job (:meth:`ProjectState.write_in_background`); meanwhile the window keeps
painting but takes no input, and after a short delay a progress window says
what is written. Input is blocked from the start, so nothing can be edited
while the project is written; the window cannot be closed either (a job
writing a project must not lose its window).
"""

from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QProgressDialog, QWidget

#: A write that ends sooner shows no progress window (a local write is quick).
_SHOW_AFTER_MS = 400

#: User input that is swallowed while a write runs.
_INPUT_EVENTS = frozenset({
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
    QEvent.Type.MouseButtonDblClick, QEvent.Type.KeyPress, QEvent.Type.KeyRelease,
    QEvent.Type.Wheel, QEvent.Type.Shortcut, QEvent.Type.ShortcutOverride,
    QEvent.Type.ContextMenu, QEvent.Type.Drop,
})


class WriteProgress(QObject):
    """Block input to ``window`` (only) and, after a moment, show ``text`` until :meth:`close`."""

    def __init__(self, window: QWidget | None, text: str) -> None:
        super().__init__()  # no parent: the write's job holds it, even if the window goes
        self._window = window
        self._dialog: QProgressDialog | None = None
        self._text = text
        self._open = True
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        QTimer.singleShot(_SHOW_AFTER_MS, self._show)

    def _show(self) -> None:
        if not self._open or (self._window is not None and sip.isdeleted(self._window)):
            return
        dialog = QProgressDialog(self._text, "", 0, 0, self._window)
        dialog.setWindowTitle("Writing the project")
        dialog.setCancelButton(None)  # a single ROI or model write cannot stop half way
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.show()
        self._dialog = dialog

    def shown(self) -> bool:
        """Whether the progress window is on screen."""
        return self._dialog is not None and not sip.isdeleted(self._dialog) \
            and self._dialog.isVisible()

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:  # noqa: N802 (Qt API)
        if not self._open or a1 is None:
            return False
        if a1.type() == QEvent.Type.Close and a0 is self._window:
            a1.ignore()  # the window stays until the write has ended
            return True
        if a1.type() in _INPUT_EVENTS and self._blocks(a0):
            return True
        return False

    def _blocks(self, obj: QObject | None) -> bool:
        """Whether input to ``obj`` is swallowed: it belongs to the writing window (a widget,
        a dialog or menu of it, an action of it), not to the progress window. Other windows
        take input as usual (a window without a write is not stopped by another's)."""
        owner: QObject | None = obj
        while owner is not None:
            if owner is self._dialog:
                return False
            if owner is self._window:
                return True
            owner = owner.parent()
        return self._window is None  # a write without a window blocks all input

    def close(self) -> None:
        """The write has ended: input again, no progress window."""
        self._open = False
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        if self._dialog is not None and not sip.isdeleted(self._dialog):
            self._dialog.close()
            self._dialog.deleteLater()
        self._dialog = None
        self.deleteLater()


__all__ = ["WriteProgress"]
