"""A test run that hangs with the GIL held ends with every thread's stack (tests/_watchdog.py)."""

import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# The main thread keeps the GIL for hours, as in a Qt call that blocks while holding
# it: pytest-timeout's Python timer thread never gets to run.
HOLDS_THE_GIL = '''
import re


def test_holds_the_gil():
    re.match(r"(a+)+$", "a" * 40 + "b")
'''

# As on Windows, where the exit after the stacks can hang: here faulthandler prints them
# and does not end the process, so only the helper process can.
EXIT_HANGS_TOO = '''
import faulthandler

_print_later = faulthandler.dump_traceback_later
faulthandler.dump_traceback_later = lambda seconds, exit, file: _print_later(seconds, file=file)
''' + HOLDS_THE_GIL


# The tests pass; the interpreter's exit then keeps the GIL (an atexit hook registered
# before the watchdog's, so it runs after it, like engiNIR's waits for writes and jobs).
STUCK_AT_EXIT = '''
import atexit
import re


def _stuck():
    re.match(r"(a+)+$", "a" * 40 + "b")


atexit.register(_stuck)


def test_passes():
    pass
'''


def _run_stuck(tmp_path, test: str) -> tuple[str, float]:
    """Run ``test`` in its own pytest with 1 s limits; its output and how long it took."""
    (tmp_path / "test_stuck.py").write_text(test, encoding="utf-8")
    ini = tmp_path / "pytest.ini"
    ini.write_text("[pytest]\ntimeout = 1\ntimeout_method = thread\nhang_grace = 1\n"
                   "hang_at_exit = 1\n", encoding="utf-8")
    started = time.monotonic()
    try:
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             "--disable-plugin-autoload", "-p", "timeout", "-p", "tests._watchdog",
             "-c", str(ini), "--rootdir", str(tmp_path), str(tmp_path / "test_stuck.py")],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=45)
    except subprocess.TimeoutExpired:
        pytest.fail("the stuck run was not ended")
    output = run.stdout + run.stderr
    assert run.returncode != 0, output
    return output, time.monotonic() - started


@pytest.mark.timeout(90)
def test_a_test_stuck_while_holding_the_gil_ends_the_run_with_the_stacks(tmp_path):
    output, seconds = _run_stuck(tmp_path, HOLDS_THE_GIL)
    assert seconds < 40
    assert "Timeout (0:00:02)!" in output, output
    assert "test_holds_the_gil" in output, output


@pytest.mark.timeout(90)
def test_a_stuck_run_whose_exit_hangs_too_is_killed_from_outside(tmp_path):
    output, seconds = _run_stuck(tmp_path, EXIT_HANGS_TOO)
    assert seconds < 40
    assert "test_holds_the_gil" in output, output
    assert "killed by tests/_watchdog.py" in output, output


@pytest.mark.timeout(90)
def test_an_exit_stuck_while_holding_the_gil_ends_with_the_stacks(tmp_path):
    output, seconds = _run_stuck(tmp_path, STUCK_AT_EXIT)
    assert seconds < 40
    assert "1 passed" in output, output
    assert "Timeout (0:00:01)!" in output, output
    assert "_stuck" in output, output
