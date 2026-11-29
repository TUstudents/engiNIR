"""A fast start: what the launcher loads before the welcome window."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap

import pytest

#: Not loaded before the welcome window is shown: the scientific stack and the parts of
#: engiNIR that need it. Each would cost seconds on a cold Windows start.
HEAVY = ("numpy", "sklearn", "scipy", "pandas", "h5py", "matplotlib", "pyqtgraph",
         "enginir._workflow", "enginir.io", "enginir.project", "enginir.models",
         "enginir.modeling", "enginir.prediction", "enginir.validation", "enginir.viewer._viewer")

_LAUNCHER = textwrap.dedent("""
    import json, sys
    import enginir.viewer.__main__
    from enginir.viewer._app import enable_viewer_logging, ensure_app
    enable_viewer_logging()
    ensure_app()
    from enginir.viewer._welcome import WelcomeWindow
    from PyQt6.QtWidgets import QApplication
    window = WelcomeWindow()
    window.show()
    QApplication.processEvents()
    print(json.dumps(sorted(sys.modules)))
""")


def _run(args: list[str], *, timeout: float, env: dict[str, str] | None = None):
    """Run a Python subprocess; on failure, the assertion shows its stderr (CI logs)."""
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, f"exit {result.returncode}:\n{result.stderr[-4000:]}"
    return result


def _modules_at_welcome(tmp_path) -> set[str]:
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "HOME": str(home),
           "USERPROFILE": str(home), "XDG_CONFIG_HOME": str(home / ".config"),
           "APPDATA": str(home / "AppData"), "ENGINIR_LOG_FILE": str(tmp_path / "viewer.log")}
    result = _run([sys.executable, "-c", _LAUNCHER], env=env, timeout=60)
    return set(json.loads(result.stdout.strip().splitlines()[-1]))


def test_the_welcome_window_shows_without_the_scientific_stack(tmp_path):
    modules = _modules_at_welcome(tmp_path)
    assert "PyQt6.QtWidgets" in modules, "the launcher did reach the welcome window"
    loaded = [name for name in HEAVY if name in modules]
    assert loaded == [], f"loaded before the welcome window: {loaded}"


@pytest.mark.parametrize("package", ["enginir", "enginir.preprocessing", "enginir.viewer"])
def test_every_public_name_still_resolves(package):
    """The names load on first use; each one in __all__ still exists."""
    import importlib

    module = importlib.import_module(package)
    for name in module.__all__:
        assert getattr(module, name) is not None, name
    with pytest.raises(AttributeError):
        module.__getattr__("no_such_name")


_WITHOUT_PANDAS = textwrap.dedent("""
    import sys
    class NoPandas:  # as if pandas were not installed
        def find_spec(self, name, path=None, target=None):
            if name == "pandas" or name.startswith("pandas."):
                raise ModuleNotFoundError(f"No module named {name!r}")
    sys.meta_path.insert(0, NoPandas())
    import numpy as np
    from enginir.viewer._warmup import BACKGROUND_STEPS, _import_all
    _import_all(BACKGROUND_STEPS)
    from enginir.io import load_csv, save_csv
    from enginir.validation import metrics_report
    save_csv(sys.argv[1], np.array([[1.5, 2.0]]), np.array([1000.0, 1001.0]), ["a"])
    assert load_csv(sys.argv[1]).X.tolist() == [[1.5, 2.0]]
    try:
        metrics_report(np.array([1.0, 2.0, 3.0]), np.array([1.1, 2.0, 2.9]), as_dataframe=True)
    except ImportError as exc:
        print(exc)
""")


def test_enginir_works_without_pandas(tmp_path):
    """pandas is optional (plan cold-start, phase 1): scikit-learn imports it whenever it is
    installed, so a start without it opens fewer files. The warm-up, CSV files and metrics
    work without it; only a metrics DataFrame needs it, and says how to get it."""
    result = _run([sys.executable, "-c", _WITHOUT_PANDAS, str(tmp_path / "s.csv")], timeout=60)
    assert "enginir[pandas]" in result.stdout, result.stderr[-3000:]


_PROJECT_FILE_WORK = textwrap.dedent("""
    import json, sys, uuid
    from enginir.io import project_store as store
    from enginir.project import hydrate_project_store
    path = sys.argv[1]
    contents = store.load_project_store(path)
    hydrate_project_store(contents)  # every object checked, the model run's fit spec too
    roi_id = sorted(contents["rois"])[0]
    key = f"/rois/{roi_id}/spectra"
    spectra = store.load_roi_spectra_batch(path, [key])[key]
    roi = {k: v for k, v in contents["rois"][roi_id].items()
           if k not in ("spectra", "reference_spectra")}
    new_id = str(uuid.uuid4())
    roi.update(roi_id=new_id, name="copy")
    store.save_training_roi(path, new_id, roi, spectra)
    store.save_roi_sample(path, new_id, "S")
    recipe_id, recipe = next(iter(contents["recipes"].items()))
    store.save_preprocessing_recipe(path, recipe_id, recipe)
    print(json.dumps(sorted(sys.modules)))
""")


def test_reading_and_writing_a_project_file_loads_no_scientific_stack(tmp_path):
    """Checking a stored object imported enginir.validation (for one constant) and every
    preprocessing transformer, so the first write of a session loaded scikit-learn, SciPy
    and pandas: about 8 s of a 10 s ROI store on a Windows laptop (benchmarks/io_check.py).
    A tool that only reads or writes project files needs none of them."""
    from tests._scans import labelled_project

    project, _ = labelled_project(tmp_path)
    project.fit("API", n_components=2)
    result = _run([sys.executable, "-c", _PROJECT_FILE_WORK, str(project.path)], timeout=60)
    modules = set(json.loads(result.stdout.strip().splitlines()[-1]))
    assert "enginir.project._fit_spec" in modules and "enginir.preprocessing.recipe" in modules
    loaded = [name for name in ("sklearn", "scipy", "pandas", "matplotlib", "enginir.validation",
                                "enginir.models", "enginir.modeling") if name in modules]
    assert loaded == [], f"loaded to read and write a project file: {loaded}"


_WARM_THEN_OPEN = textwrap.dedent("""
    import json, sys, time
    import enginir.viewer.__main__
    from enginir.viewer._app import enable_viewer_logging, ensure_app
    enable_viewer_logging()
    ensure_app()
    from enginir.viewer._welcome import WelcomeWindow
    from enginir.viewer._warmup import start_warmup
    from PyQt6.QtWidgets import QApplication
    window = WelcomeWindow()
    window.show()
    QApplication.processEvents()
    done = []
    start_warmup(window, on_done=lambda: done.append(True))
    wait = sys.argv[2] == "wait"
    while wait and not done:
        QApplication.processEvents()
        time.sleep(0.005)
    before = set(sys.modules)
    launcher = enginir.viewer.__main__  # the launcher's own entry points
    viewer = launcher._open_loaded_project_viewer(launcher._load_project_startup(sys.argv[1]))
    QApplication.processEvents()
    print(json.dumps({"new": sorted(set(sys.modules) - before),
                      "opened": type(viewer).__name__, "done": bool(done)}))
    # Exit as the launcher does (run()): a warm-up import still running when Python
    # shuts down fails ("can't register atexit after shutdown").
    from enginir.viewer._jobs import wait_for_running_jobs
    wait_for_running_jobs(60)
""")


def _open_after_warmup(tmp_path, mode):
    from enginir.io.project_store import create_project

    path = tmp_path / "empty.h5"
    create_project(path)
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "HOME": str(home),
           "USERPROFILE": str(home), "XDG_CONFIG_HOME": str(home / ".config"),
           "APPDATA": str(home / "AppData"), "ENGINIR_LOG_FILE": str(tmp_path / "viewer.log")}
    result = _run([sys.executable, "-c", _WARM_THEN_OPEN, str(path), mode], env=env, timeout=90)
    assert "Traceback" not in result.stderr, result.stderr[-4000:]  # e.g. an import at exit
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_after_the_warmup_opening_a_project_imports_nothing_heavy(tmp_path):
    """The warm-up has loaded the library and the main window before the first pick."""
    outcome = _open_after_warmup(tmp_path, "wait")
    assert outcome["done"] and outcome["opened"] == "HSIViewer"
    heavy = [name for name in outcome["new"] if name.split(".")[0] in
             ("sklearn", "scipy", "pandas", "h5py", "matplotlib", "pyqtgraph")
             or name in HEAVY]
    assert heavy == [], f"imported only when the project opened: {heavy}"


def test_a_pick_before_the_warmup_ends_opens_the_project(tmp_path):
    outcome = _open_after_warmup(tmp_path, "now")
    assert outcome["opened"] == "HSIViewer"


_QUIT_DURING_WARMUP = textwrap.dedent("""
    import enginir.viewer.__main__
    from enginir.viewer._app import enable_viewer_logging, ensure_app, run
    enable_viewer_logging()
    ensure_app()
    from enginir.viewer._welcome import WelcomeWindow
    from enginir.viewer._warmup import start_warmup
    from PyQt6.QtCore import QTimer
    window = WelcomeWindow()
    window.show()
    start_warmup(window)
    QTimer.singleShot(50, window.close)  # the user closes the launcher at once
    run()
""")


def test_closing_during_the_warmup_exits_cleanly(tmp_path):
    """The warm-up's import job ends before the interpreter does (no crash, no hang)."""
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "HOME": str(home),
           "USERPROFILE": str(home), "XDG_CONFIG_HOME": str(home / ".config"),
           "APPDATA": str(home / "AppData"), "ENGINIR_LOG_FILE": str(tmp_path / "viewer.log")}
    result = subprocess.run([sys.executable, "-c", _QUIT_DURING_WARMUP], env=env,
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Traceback" not in result.stderr, result.stderr[-3000:]


def test_the_process_age_counts_from_the_process_start(tmp_path):
    """The age comes from the operating system, so it includes the time before Python
    reached engiNIR (here a sleep before the import)."""
    script = ("import time; time.sleep(2.2)\n"
              "import enginir; enginir.enable_logging('WARNING')\n"
              "from enginir.viewer._startup_clock import process_age; print(process_age())")
    result = _run([sys.executable, "-c", script], timeout=60)
    said = result.stdout.strip().splitlines()[-1]
    assert said != "None", result.stderr[-2000:]  # the reason is logged as a warning
    age = float(said)
    assert 2.0 <= age < 30.0, age  # macOS reads it from ps, to the second


_LAUNCH_UNTIL_WARM = textwrap.dedent("""
    import os, sys
    from enginir.viewer._app import ensure_app
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication
    app = ensure_app()
    log = os.environ["ENGINIR_LOG_FILE"]

    def close_when_warm():
        text = open(log, encoding="utf-8").read() if os.path.exists(log) else ""
        if "warm-up done" in text or "warm-up stopped" in text:
            QApplication.closeAllWindows()

    timer = QTimer()
    timer.timeout.connect(close_when_warm)
    timer.start(100)
    QTimer.singleShot(80_000, QApplication.closeAllWindows)
    import enginir.viewer.__main__ as launcher
    sys.exit(launcher._main([]))
""")


@pytest.mark.timeout(120)
def test_the_log_shows_the_start_from_the_process_start(tmp_path):
    """The log states when the launcher ran, the welcome window was shown and the
    warm-up ended, each counted from the process start."""
    home = tmp_path / "home"
    home.mkdir()
    log = tmp_path / "viewer.log"
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "HOME": str(home),
           "USERPROFILE": str(home), "XDG_CONFIG_HOME": str(home / ".config"),
           "APPDATA": str(home / "AppData"), "ENGINIR_LOG_FILE": str(log)}
    result = subprocess.run([sys.executable, "-c", _LAUNCH_UNTIL_WARM], env=env,
                            capture_output=True, text=True, timeout=110)
    assert result.returncode == 0, result.stderr[-2000:]
    text = log.read_text(encoding="utf-8")
    for line in ("the launcher ran", "welcome window shown", "warm-up done"):
        found = [entry for entry in text.splitlines() if line in entry]
        assert found and "after the process started" in found[0], (line, text[-3000:])
    # Where a cold start's time goes: one line per warm-up step, with what it loaded.
    from enginir.viewer._warmup import BACKGROUND_STEPS, UI_MODULES

    imported = re.findall(r"warm-up imported (\S+) in [\d.]+s \((\d+) modules, (\d+) native",
                          text)
    assert [step for step, _, _ in imported] == [step for step, _ in BACKGROUND_STEPS] + list(
        UI_MODULES), text[-3000:]
    assert dict((step, int(n)) for step, n, _ in imported)["scipy"] > 100



def _record_job_starts(monkeypatch):
    """Record each job start in the viewer: (owner, a window was being shown, its window
    was visible). The job starter is wrapped in every viewer module, ``show`` in the
    window classes."""
    import enginir.viewer._jobs as jobs
    from enginir.viewer._viewer import HSIViewer
    from enginir.viewer._welcome import WelcomeWindow

    started: list[tuple[str, bool, bool]] = []
    showing: list[bool] = []
    real = jobs.start_background_job

    def recording(**kwargs):
        owner = kwargs["owner"]
        started.append((type(owner).__name__, bool(showing), owner.window().isVisible()))
        return real(**kwargs)

    for name, module in list(sys.modules.items()):
        if (name == "enginir.viewer" or name.startswith("enginir.viewer.")) \
                and getattr(module, "start_background_job", None) is real:
            monkeypatch.setattr(module, "start_background_job", recording)
    for cls in (HSIViewer, WelcomeWindow):
        real_show = cls.show

        def show(self, _real=real_show):
            showing.append(True)
            try:
                _real(self)
            finally:
                showing.pop()

        monkeypatch.setattr(cls, "show", show)
    return started


def test_no_job_thread_starts_while_a_window_is_built_or_shown(qapp, tmp_path, monkeypatch):
    """A job thread that started during show() hung a project window on macOS
    (2026-11-19): the jobs of opening a project, of the welcome window and of the
    Open Recent menu start from the event loop, once their window is shown."""
    from enginir._example import create_example_project
    from enginir.viewer import _recent, open_project
    from enginir.viewer._welcome import WelcomeWindow
    from tests._qt import wait_until

    path = create_example_project(tmp_path)
    monkeypatch.setattr(_recent, "config_dir", lambda: tmp_path / "config")
    _recent.add(str(path), "project")
    started = _record_job_starts(monkeypatch)

    def early() -> list[tuple[str, bool, bool]]:
        return [job for job in started if job[1] or not job[2]]

    window = open_project(str(path))
    try:
        wait_until(qapp, lambda: not window.project_state.data_files_unknown())
        assert any(owner == "HSIViewer" for owner, _, _ in started), "the lookup ran"
        assert early() == [], f"started before or while the window was shown: {early()}"
        started.clear()
        window._menu_open_recent.aboutToShow.emit()
        assert started == [], "the Open Recent check started while the menu popped up"
        wait_until(qapp, lambda: started)
    finally:
        window.close()

    started.clear()
    welcome = WelcomeWindow()
    assert started == [], f"started while the welcome window was built: {started}"
    welcome.show()
    try:
        wait_until(qapp, lambda: welcome._recent_checked)
        assert started and early() == [], started
    finally:
        welcome.close()


@pytest.mark.parametrize("loader", ["_load_dataset_startup", "_load_project_startup",
                                    "create_project", "_load_example_startup"])
def test_a_welcome_pick_waits_for_the_warmup_before_loading(loader, monkeypatch, tmp_path):
    """Two threads importing the library at once can deadlock (2026-11-19): a pick on the
    welcome window loads nothing until the warm-up's imports have ended. The example
    project did not wait (found on Windows, 2026-11-22)."""
    import threading

    import enginir._example
    import enginir.io.project_store
    import enginir.viewer._open
    from enginir.viewer import __main__ as launcher
    from enginir.viewer import _recent, _warmup

    called: list[str] = []
    for module, name in ((enginir.viewer._open, "_load_dataset_startup"),
                         (enginir.viewer._open, "_load_project_startup"),
                         (enginir.io.project_store, "create_project"),
                         (enginir._example, "create_example_project")):
        monkeypatch.setattr(module, name, lambda *args, _name=name, **kwargs: called.append(_name))
    monkeypatch.setattr(_recent, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(_warmup, "_LIBRARY_IMPORTED", threading.Event())  # a warm-up runs
    args = () if loader == "_load_example_startup" else (str(tmp_path / "x.h5"),)
    thread = threading.Thread(target=getattr(launcher, loader), args=args, daemon=True)
    thread.start()
    thread.join(0.3)
    assert called == [], f"{loader} loaded during the warm-up: {called}"
    _warmup._LIBRARY_IMPORTED.set()
    thread.join(5)
    assert called, f"{loader} did not load after the warm-up"
