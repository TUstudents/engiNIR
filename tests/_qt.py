"""Qt helpers shared by the viewer tests."""

from __future__ import annotations

import time
from collections.abc import Callable


def wait_until(qapp, predicate: Callable[[], object], timeout: float = 20.0) -> None:
    """Process events until ``predicate()`` is true; fail after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached")


def wait_for_jobs(qapp, timeout: float = 60.0) -> None:
    """Wait until every background job has ended, its thread and callbacks included."""
    from enginir.viewer._jobs import _RUNNING_JOBS

    wait_until(qapp, lambda: not _RUNNING_JOBS, timeout)
    qapp.processEvents()


def wait_for_writes(qapp, project_state, timeout: float = 20.0) -> None:
    """Wait until a large write of ``project_state`` (storing ROIs, saving a model,
    compacting) has ended; its callbacks have run then (plan network-speed, P4)."""
    wait_until(qapp, lambda: not project_state.writing, timeout)
