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

On Windows that exit can hang too: ``ExitProcess`` runs the DLLs' cleanup, which waits
for the lock the main thread hangs on (2026-12-22: the stacks were printed, the job ran on
for 17 minutes). So a small helper process, told of every timer, kills the run
:data:`KILL_AFTER` seconds later if it is still there.

Loaded by ``tests/conftest.py``; replaces pytest's ``faulthandler_timeout``,
which only prints (both would share faulthandler's single timer).
"""

from __future__ import annotations

import atexit
import faulthandler
import os
import subprocess
import sys

import pytest

#: Seconds after the test's timeout before the process is ended; pytest-timeout,
#: which fails only the test, goes first when it can.
GRACE = 30.0
#: Seconds the interpreter's exit (atexit waits, Qt teardown) may take.
AT_EXIT = 120.0
#: Seconds after faulthandler's exit before the helper process kills a run that is still there.
KILL_AFTER = 10.0

_stderr: list[int] = []

# Reads one number per line: kill the process ``argv[1]`` after that many seconds unless
# another line comes first; 0 is no limit. Ends when the run ends (end of input).
_HELPER = '''
import os, queue, signal, sys, threading
lines = queue.Queue()
def read():
    for line in sys.stdin:
        lines.put(float(line))
    lines.put(None)
threading.Thread(target=read, daemon=True).start()
limit = 0.0
while limit is not None:
    try:
        limit = lines.get(timeout=limit or None)
    except queue.Empty:
        print("The run did not end by itself; killed by tests/_watchdog.py", file=sys.stderr,
              flush=True)
        os.kill(int(sys.argv[1]), getattr(signal, "SIGKILL", signal.SIGTERM))
        break
os._exit(0)
'''
_helper: list[subprocess.Popen[str]] = []


def _tell_helper(seconds: float) -> None:
    for helper in _helper:
        try:
            assert helper.stdin is not None
            helper.stdin.write(f"{seconds}\n")
            helper.stdin.flush()
        except (OSError, ValueError):  # the helper is gone: faulthandler still guards the run
            _helper.clear()
            return


def _arm(seconds: float) -> None:
    faulthandler.dump_traceback_later(seconds, exit=True, file=_stderr[0])
    _tell_helper(seconds + KILL_AFTER)


def _disarm() -> None:
    faulthandler.cancel_dump_traceback_later()
    _tell_helper(0)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini("hang_grace", f"seconds after a test's timeout before a hung run is ended "
                                f"(default {GRACE:.0f})", default=str(GRACE))
    parser.addini("hang_at_exit", f"seconds the interpreter's exit may take before the run is "
                                  f"ended (default {AT_EXIT:.0f})", default=str(AT_EXIT))


def pytest_configure(config: pytest.Config) -> None:
    # The real stderr, not the capture file of the test that hangs: the process ends
    # with os._exit, and a captured stack would be lost with it.
    _stderr.append(os.dup(2))
    _helper.append(subprocess.Popen([sys.executable, "-c", _HELPER, str(os.getpid())],
                                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=_stderr[0], text=True))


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
        _arm(timeout + grace)
    try:
        yield
    finally:
        _disarm()


def pytest_unconfigure(config: pytest.Config) -> None:
    # An atexit hook registered now runs before engiNIR's own (last in, first out),
    # so their waits for writes and jobs run under the timer; a process that goes on
    # after pytest.main() is not ended.
    if _stderr:
        atexit.register(_arm, float(config.getini("hang_at_exit")))
