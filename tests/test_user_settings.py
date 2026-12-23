"""Per-user settings: Tools > Preferences and recent files, never stored in a project."""

from __future__ import annotations

from importlib import reload
import json
from dataclasses import replace
import os
from pathlib import Path
import sys
import pytest
from enginir.viewer import _preferences as prefs


# -- Tools > Preferences: stored per user, never in a project ----


def test_preferences_round_trip_and_tolerate_a_damaged_file():
    assert prefs.load() == prefs.Preferences()
    changed = prefs.Preferences(theme="light", n_components=3, hold_out="sample",
                                export_dpi=150, blas_threads=2)
    prefs.save(changed)
    assert prefs.load() == changed
    path = prefs._path()
    data = json.loads(path.read_text(encoding="utf-8"))
    data["n_components"] = "many"   # unreadable value: its default, the rest kept
    data["unknown"] = 1
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = prefs.load()
    assert loaded.n_components == prefs.Preferences().n_components and loaded.theme == "light"
    path.write_text("{not json", encoding="utf-8")
    assert prefs.load() == prefs.Preferences()


def test_the_dialog_shows_and_returns_every_preference(qapp):
    values = prefs.Preferences(theme="system", interface_scale=0.9,
                               raise_checks=False, plot_help=False, project_folder="/p",
                               dataset_folder="/d", model_type="PCR", n_components=4,
                               auto_components=True, hold_out="target", x_scaling="uv",
                               y_scaling="pareto", exclude_dmodx=True, dmodx_level=0.95,
                               export_dpi=600, blas_threads=3, log_level="DEBUG")
    dialog = prefs.PreferencesDialog(values, shortcuts=[("Fit Model", "F5")])
    assert dialog.values() == values
    dialog.set_values(prefs.Preferences())
    assert dialog.values() == prefs.Preferences()


def test_a_value_the_dialog_does_not_offer_is_kept(qapp):
    """Set by hand in the file; the dialog showed the first entry and stored it on OK."""
    values = prefs.Preferences(interface_scale=1.6, log_level="ERROR")
    dialog = prefs.PreferencesDialog(values)
    assert dialog.scale.currentText() == "160 %" and dialog.log_level.currentText() == "ERROR"
    assert dialog.values() == values


def test_view_theme_and_preferences_agree(qapp, window, monkeypatch):
    """OK in Preferences switched back a theme chosen in the View menu."""
    from enginir.viewer import _theme

    before = _theme.is_dark()
    monkeypatch.setattr(prefs.PreferencesDialog, "exec", lambda self: 1)  # OK, no change
    try:
        for action, dark in ((window._theme_light_action, False),
                             (window._theme_dark_action, True)):
            action.trigger()
            assert _theme.is_dark() is dark
            assert window.edit_preferences()
            assert _theme.is_dark() is dark and _theme.preferred_dark() is dark
        # Up to 1.9.7 View > Theme did not tell Preferences: the theme on screen counts.
        window._preferences = replace(window._preferences, theme="light")
        assert _theme.is_dark() and window.edit_preferences() and _theme.is_dark()
        # Follow the system: at the start too, not only on OK.
        for dark in (False, True):
            monkeypatch.setattr(_theme, "system_is_dark", lambda dark=dark: dark)
            prefs.save(prefs.Preferences(theme="system"))
            assert _theme.preferred_dark() is dark
    finally:
        window._set_theme_mode(before)


def test_a_damaged_part_of_the_project_settings_counts_as_empty():
    from enginir.viewer import _project_settings as settings
    from enginir.viewer._recent import config_dir

    config_dir().mkdir(parents=True, exist_ok=True)
    path = config_dir() / "project_ui.json"
    path.write_text(json.dumps({"prediction_rois": 3, "last_data_file": {"p": "d"}}),
                    encoding="utf-8")
    assert settings.load_prediction_default("tray") is False
    assert settings.load_last_data_file("p") == "d", "the other part is kept"
    settings.save_prediction_default("tray", True)
    assert settings.load_prediction_default("tray") is True
    assert settings.load_last_data_file("p") == "d"
    path.write_text("[1]", encoding="utf-8")
    settings.save_last_data_file("p", "e")
    assert settings.load_last_data_file("p") == "e"


def test_threads_and_scale_act_through_the_environment(monkeypatch):
    from enginir.models._gram import BLAS_THREADS_ENV, blas_thread_count

    monkeypatch.delenv(BLAS_THREADS_ENV, raising=False)
    monkeypatch.delenv("_ENGINIR_BLAS_FROM_PREFERENCES", raising=False)
    prefs.apply_environment(prefs.Preferences(blas_threads=3))
    assert blas_thread_count() == 3
    prefs.apply_environment(prefs.Preferences(blas_threads=0))
    assert BLAS_THREADS_ENV not in os.environ, "automatic again"

    monkeypatch.delenv("QT_SCALE_FACTOR", raising=False)
    prefs.save(prefs.Preferences(interface_scale=0.9))
    prefs.startup_scale()
    assert os.environ["QT_SCALE_FACTOR"] == "0.9"
    monkeypatch.setenv("QT_SCALE_FACTOR", "2")
    prefs.startup_scale()
    assert os.environ["QT_SCALE_FACTOR"] == "2", "the user's own setting wins"


def test_the_window_applies_preferences(qapp, tmp_path, monkeypatch):
    import numpy as np

    from enginir import Project
    from enginir.io import save_hdf5
    from enginir.viewer import open_project

    prefs.save(prefs.Preferences(n_components=3, hold_out="sample", exclude_dmodx=True,
                                 dmodx_level=0.95, plot_help=False))
    cube = np.full((6, 4, 8), 2000, dtype=np.uint16)
    save_hdf5(str(tmp_path / "scan.h5"), cube, np.linspace(1000, 1600, 8))
    project = Project.create(tmp_path / "p.h5")
    project.add_dataset(tmp_path / "scan.h5")
    window = open_project(project.path)
    try:
        # The Fit settings and the Predict page get the defaults when first shown.
        window.show_step("model")
        form = window._modeling_view.fit_form
        assert form is not None and form._components_spin.value() == 3
        assert form._group_by_combo.currentData() == "sample"
        assert window._prediction_view._exclusion_check.isChecked()
        assert window._prediction_view._exclusion_level.value() == pytest.approx(0.95)
        helps = [frame._help_button for frame in window.findChildren(type(window._canvas_frame))
                 if getattr(frame, "_help_button", None) is not None]
        assert all(button.isHidden() for button in helps)

        accepted = prefs.Preferences(plot_help=True)
        monkeypatch.setattr(prefs.PreferencesDialog, "exec", lambda self: 1)
        monkeypatch.setattr(prefs.PreferencesDialog, "values", lambda self: accepted)
        assert window.edit_preferences()
        assert prefs.load() == accepted
        assert not any(button.isHidden() for button in helps)
    finally:
        window.close()


def test_file_dialogs_open_in_the_preferred_folders(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog

    from enginir.viewer._data_files import _ReferenceSource
    from enginir.viewer._welcome import WelcomeWindow

    projects, datasets = tmp_path / "projects", tmp_path / "datasets"
    projects.mkdir()
    datasets.mkdir()
    opened: list[tuple[str, str]] = []

    def record(_parent, title, directory="", _filter=""):
        opened.append((title, directory))
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(record))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(record))

    def ask_all() -> dict[str, str]:
        opened.clear()
        welcome = WelcomeWindow()
        try:
            welcome._on_open_project_clicked()
            welcome._on_new_project_clicked()
            welcome._on_open_clicked()
            welcome._on_browse_dark()
        finally:
            welcome.close()
        _ReferenceSource("White", 10, (0, 1), lambda *_: None)._browse()
        return dict(opened)

    prefs.save(prefs.Preferences(project_folder=str(projects), dataset_folder=str(datasets)))
    assert ask_all() == {"Open project": str(projects), "Create Project": str(projects),
                         "Open dataset": str(datasets), "Dark reference": str(datasets),
                         "White reference": str(datasets)}
    prefs.save(prefs.Preferences(project_folder=str(tmp_path / "gone"),
                                 dataset_folder=str(datasets)))
    assert ask_all()["Open project"] == "", "a folder that is not there: Qt's default"


def test_the_drive_mapping_shown_is_the_one_applied(qapp, monkeypatch):
    from pathlib import PureWindowsPath

    from enginir.project._data_paths import drive_mapped

    monkeypatch.setattr("enginir.project._data_paths.wsl_mount_root", lambda: "/wsl/")
    dialog = prefs.PreferencesDialog(prefs.Preferences())
    assert dialog.drive_mapping.text() == prefs.drive_mapping_text(), "this platform's rule"
    shown = prefs.drive_mapping_text(windows=False)
    applied = drive_mapped(PureWindowsPath("Z:\\"), windows=False, wsl_root="/wsl/")
    assert applied is not None and f"→  {applied}" in shown, (shown, applied)
    assert "Z:\\" in prefs.drive_mapping_text(windows=True), "Windows maps to the drive"


# -- Focused tests for recent-file persistence -----------------------------------------


@pytest.fixture()
def _no_xdg_config_home(monkeypatch, tmp_path):
    """HOME in ``tmp_path`` and no XDG_CONFIG_HOME, for the recent-files tests.

    The tests redirect HOME; an XDG_CONFIG_HOME set by the environment (as on
    CI runners) would take precedence and point at the real config directory.
    HOME is redirected here too, so nothing reaches the real one.
    """
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.mark.usefixtures("_no_xdg_config_home")
@pytest.mark.parametrize(
    ("platform_name", "env_name", "env_value", "expected"),
    [
        ("linux", "HOME", "home", Path("home/.config/enginir")),
        ("win32", "APPDATA", "appdata", Path("appdata/enginir")),
        ("darwin", "HOME", "home", Path("home/Library/Application Support/enginir")),
    ],
)
def test_config_dir_uses_platform_specific_location(
    monkeypatch,
    tmp_path,
    platform_name,
    env_name,
    env_value,
    expected,
):
    monkeypatch.setattr(sys, "platform", platform_name)
    monkeypatch.setenv(env_name, str(tmp_path / env_value))
    import enginir.viewer._recent as recent

    reload(recent)

    assert recent.config_dir() == tmp_path / expected


@pytest.mark.usefixtures("_no_xdg_config_home")
def test_load_returns_empty_list_for_malformed_json(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("HOME", str(tmp_path))
    import enginir.viewer._recent as recent

    reload(recent)
    cfg = recent.config_dir()
    cfg.mkdir(parents=True)
    (cfg / "recent.json").write_text("not json{{", encoding="utf-8")

    assert recent.load() == []


def test_add_dataset_starts_from_the_preferences_levels(qapp, tmp_path):
    """3100 by default (the Helios white balance; 3500 before 1.7.3), changed in Tools >
    Preferences; a file that states its levels keeps them; nonsense falls back."""
    import json

    import numpy as np

    from enginir._workflow import read_header
    from enginir.io import save_hdf5
    from enginir.viewer import _preferences as prefs
    from enginir.viewer._data_files import AddDataFileDialog

    path = str(tmp_path / "scan.h5")
    save_hdf5(path, np.full((4, 3, 5), 2000, np.uint16), np.linspace(1000, 1100, 5))

    def levels(header_meta=None):
        header = read_header(path)
        if header_meta:
            header = header._replace(meta={**header.meta, **header_meta})
        dialog = AddDataFileDialog(path, header, {}, {})
        return dialog._black.value(), dialog._white_level.value()

    assert levels() == (128.0, 3100.0)
    prefs.save(prefs.Preferences(black_level=100.0, white_level=3000.0))
    assert levels() == (100.0, 3000.0)
    assert levels({"black_level": 64, "white_level": 4000}) == (64.0, 4000.0), "the file's own"
    (prefs.config_dir() / "preferences.json").write_text(
        json.dumps({"black_level": 3000.0, "white_level": 100.0}), encoding="utf-8")
    assert (prefs.load().black_level, prefs.load().white_level) == (128.0, 3100.0)


def test_a_theme_change_meets_no_window_waiting_for_the_garbage_collector(qapp):
    """Qt crashed when the collector deleted a closed window while the theme was applied."""
    import gc
    import weakref

    from PyQt6.QtWidgets import QWidget

    from enginir.viewer import _theme

    closed = QWidget()
    closed.itself = closed  # a cycle, as every window with its signals has
    gone = weakref.ref(closed)
    seen = []

    class Watcher(QWidget):
        def changeEvent(self, a0):  # noqa: N802 (Qt API)
            seen.append((gone() is None, gc.isenabled()))
            super().changeEvent(a0)

    watcher = Watcher()
    watcher.show()
    dark = _theme.is_dark()
    del closed
    seen.clear()
    try:
        _theme.apply_qt_theme(qapp, dark=not dark, remember=False)
        assert seen and set(seen) == {(True, False)}
        assert gc.isenabled()
    finally:
        _theme.apply_qt_theme(qapp, dark=dark, remember=False)
        watcher.close()
