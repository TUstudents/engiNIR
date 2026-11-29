"""End a test run that hangs while the main thread holds the GIL.

pytest-timeout's thread method runs on a Python thread: when the main thread
is stuck inside a Qt call that keeps the GIL, the timer never runs and the run
hangs until CI cancels it (Windows, 2026-11-23: ``dialog.close()`` blocked,
pytest-timeout silent at 60 s, faulthandler printed the stacks at 90 s, the job
waited for its 30-minute limit; locally a full run hung 24 minutes). Here
faulthandler's own timer, a C thread that needs no GIL, ends the process:
:data:`GRACE` seconds after the test's timeout it prints every thread's stack
and exits with status 1. The same timer, armed at interpreter exit, covers a
hang there (atexit waits, Qt teardown).

Loaded by ``tests/conftest.py``; replaces pytest's ``faulthandler_timeout``,
which only prints (both would share faulthandler's single timer).
"""

from __future__ import annotations

import atexit
import faulthandler
import os

import pytest

#: Seconds after the test's timeout before the process is ended; pytest-timeout,
#: which fails only the test, goes first when it can.
GRACE = 30.0
#: Seconds the interpreter's exit (atexit waits, Qt teardown) may take.
AT_EXIT = 120.0

_stderr: list[int] = []


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini("hang_grace", f"seconds after a test's timeout before a hung run is ended "
                                f"(default {GRACE:.0f})", default=str(GRACE))
    parser.addini("hang_at_exit", f"seconds the interpreter's exit may take before the run is "
                                  f"ended (default {AT_EXIT:.0f})", default=str(AT_EXIT))


def pytest_configure(config: pytest.Config) -> None:
    # The real stderr, not the capture file of the test that hangs: the process ends
    # with os._exit, and a captured stack would be lost with it.
    _stderr.append(os.dup(2))


def _timeout(item: pytest.Item) -> float:
    """The test's pytest-timeout value: its ``timeout`` mark, ``--timeout`` or the ini."""
    marker = item.get_closest_marker("timeout")
    if marker is not None:
        value = marker.args[0] if marker.args else marker.kwargs.get("timeout")
        if value is not None:
            return float(value)
    option = item.config.getoption("timeout", None)
    if option is not None:
        return float(option)
    return float(item.config.getini("timeout") or 0)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    timeout = _timeout(item)
    if timeout > 0 and _stderr:
        grace = float(item.config.getini("hang_grace"))
        faulthandler.dump_traceback_later(timeout + grace, exit=True, file=_stderr[0])
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def _arm_for_exit(seconds: float) -> None:
    faulthandler.dump_traceback_later(seconds, exit=True, file=_stderr[0])


def pytest_unconfigure(config: pytest.Config) -> None:
    # An atexit hook registered now runs before engiNIR's own (last in, first out),
    # so their waits for writes and jobs run under the timer; a process that goes on
    # after pytest.main() is not ended.
    if _stderr:
        atexit.register(_arm_for_exit, float(config.getini("hang_at_exit")))
