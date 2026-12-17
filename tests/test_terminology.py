"""The words of the viewer, the glossary, the stored names and the public API follow the terminology contract."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path
import re

from tests._scans import every_stored_object_project


# -- The viewer speaks the terminology contract (``contracts/terminology_v3.md``, Enforcement) ----


VIEWER = Path(__file__).resolve().parents[1] / "src" / "enginir" / "viewer"


#: Word not used -> what to use (terminology contract, Words not used in user-visible text).
BANNED: dict[str, str] = {
    r"\bdata ?files?\b": "Dataset (the object) or file (on disk)",
    r"\bdata sets?\b": "Dataset",
    r"\btrain(?:s|ed|ing)?\b": "calibration, Calibration set; fit (the verb)",
    r"\boutlying\b": "above DCrit, above T²Crit, outside the model",
    r"^(?:Filter|Normalization|Norm):$": "Smoothing and derivatives:, Scatter correction:",
    r"\bsample sets?\b": "Calibration set",
    r"\bmodel runs?\b": "Model",
    r"\bsignal domains?\b": "Input contract",
    r"\bfiltering\b": "Smoothing and derivatives",
    r"\buncertainty\b": "Prediction interval",
    r"\braw dn\b": "Raw counts (DN)",
    r"(?<!\()\bdn\b(?!\))": "Raw counts (DN)",
    r"\bobservations?\b": "pixel, spectrum, 'Fitted on: ...'",
    r"(?<!latent )\bvariables?\b": "Band",
    r"\breference values?\b": "Target value",
    r"\boutliers?\b": "above DCrit, above T²Crit, outside the model",
    r"\bpixel samples?\b": "pixel subsample",
    r"%\s*removed|\bremove(?:d)?\s+(?:the\s+)?pixels|\bpixels?\b[^.;]{0,40}\bremoved\b":
        "excluded, exclude (pixels)",
    r"\brmse(?:cv|e|p)\b(?! \(per (?:roi|pixel)\))": "RMSECV (per ROI), RMSECV (per pixel)",
}


#: British spelling -> US spelling (terminology contract, General rules 1).
BRITISH: dict[str, str] = {
    r"\bcolou?rs?\b(?<!colors)(?<!color)": "color",
    r"\bgreys?\b|\bgreyed\b": "gray",
    r"\bnormalis": "normaliz",
    r"\banalys(?:e|ed|es|ing)\b": "analyze",
    r"\bcentres?\b|\bcentred\b": "center, centered",
    r"\bbehaviours?\b": "behavior",
    r"\bmodelling\b": "modeling",
    r"\blabelled\b|\blabelling\b": "labeled, labeling",
    r"\bcancelled\b|\bcancelling\b": "canceled, canceling",
    r"\boptimis(?:e|ed|es|ing|ation)\b": "optimiz",
    r"\bvisualis(?:e|ed|es|ing|ation)\b": "visualiz",
    r"\binitialis(?:e|ed|es|ing|ation)\b": "initializ",
    r"\bfavour": "favor",
    r"\bneighbour": "neighbor",
}


#: Calls whose text is a button or menu item (title case) or a title (sentence case).
TITLE_CASE_CALLS = {"QPushButton", "QToolButton", "QAction", "addAction", "addMenu", "addButton",
                    "add_menu_action"}


SENTENCE_CASE_CALLS = {"set_title", "setWindowTitle", "setTitle", "QGroupBox", "suptitle"}


#: Plot-spec builders and the position of their title argument.
TITLE_ARGUMENT = {"PlotSpec": 1, "_spectral_spec": 2, "_distance_spec": 3, "PlotFrame": 1,
                  "QDockWidget": 0, "_plot_dock": 0, "getOpenFileName": 1,
                  "getSaveFileName": 1, "getExistingDirectory": 1,
                  "_build_deferred_workspace_page": 0}


_SMALL = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "per", "vs", "for", "with",
          "at", "by", "from", "as", "into", "off"}


#: Capitalized words allowed inside a sentence-case title (names and fixed terms).
PROPER = {"ROI", "ROIs", "Savitzky-Golay", "Hotelling's", "SIMCA", "DModX", "DModXPS", "DCrit", "PLS",
          "PCR", "LV", "PC", "SNV", "MSC", "EMSC", "VIP", "T²", "T²PS", "Q²", "R²", "R²X", "R²Y",
          "RMSEE", "RMSECV", "RMSEP", "RPD", "RPIQ", "CSV", "PNG", "SVG", "NIR", "HSI", "ENVI",
          "EIFF", "HDF5", "CV", "AsLS", "SG", "engiNIR", "I", "X", "Y", "Q", "T²Crit", "LV1",
          "LV2", "PC1", "PC2", "WSLg", "Wayland", "Explore", "Model", "Predict", "nm", "Q²ₐ",
          "ΔR²X"}


#: (file name, exact string) -> reason, for strings the scan cannot judge.
ALLOWED: dict[tuple[str, str], str] = {
    ("_browser.py", "DN"): "signal-unit key (SIGNAL_UNITS), not shown",
    ("_predict_dialogs.py", "rmsep {}"): "CSV metadata key (machine-readable, kept)",
    ("_predict_dialogs.py", "rmsep "): "CSV metadata key (machine-readable, kept)",
    ("_welcome.py", "engiNIR — HSI Viewer"): "the product name",
    ("_layout_settings.py", "Could not remove plot layout settings {}: {}"): "a file, not pixels",
    ("_viewer.py", "DN"): "signal-unit key (SIGNAL_UNITS), not shown",
    ("_modeling.py", "DN"): "signal-unit key (SIGNAL_UNITS), not shown",
    ("_eda.py", "DN"): "signal-unit key (SIGNAL_UNITS), not shown",
    ("_state.py", "DN"): "signal-unit key (SIGNAL_UNITS), not shown",
    ("_data_files.py", "DN"): "signal-unit key (SIGNAL_UNITS), not shown",
    ("_viewer.py", "engiNIR - HSI Viewer"): "the product name",
    ("_project_rois.py", "colour"): "CSV metadata key (machine-readable, kept until 2.0)",
}


_IDENTIFIER = re.compile(r"^[a-z0-9_.:\-/]*$")


def _strings(tree: ast.AST) -> Iterator[tuple[int, str, str | None]]:
    """(line, text, enclosing call name) for every string literal outside docstrings."""
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    call_of: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name == "setText" and isinstance(func, ast.Attribute) and "btn" in ast.unparse(
                    func.value).lower():
                name = "QPushButton"  # self._btn_fit.setText("Fit Model"): a button
            # A plot's title is an argument of PlotSpec or of a spec helper.
            position = TITLE_ARGUMENT.get(name or "")
            shown = node.args[position:position + 1] if position is not None else node.args[:1]
            for arg in shown:
                for inner in ast.walk(arg):
                    call_of.setdefault(id(inner), "set_title" if position is not None
                                       else name or "")
        elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "plot_title"
                for target in node.targets):
            call_of.setdefault(id(node.value), "set_title")
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = "".join(part.value if isinstance(part, ast.Constant) else "{}"
                           for part in node.values)
            yield node.lineno, text, call_of.get(id(node))
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
              and id(node) not in docstrings):
            parent_joined = False
            yield node.lineno, node.value, call_of.get(id(node)) if not parent_joined else None


def _case_problem(text: str, call: str | None) -> str | None:
    words = [w for w in re.split(r"[\s/]+", text.replace("...", "").replace("…", "")) if w]
    if not words or call is None or "{}" in text or len(words) > 8:
        return None
    if call in TITLE_CASE_CALLS:
        for i, word in enumerate(words):
            core = word.strip("()[],:;.!?'\"")
            if not core or not core[0].isalpha() or core in PROPER:
                continue
            if core[0].islower() and (i == 0 or core.lower() not in _SMALL):
                return f"title case for buttons and menu items: {word!r}"
    if call in SENTENCE_CASE_CALLS:
        for word in words[1:]:
            core = word.strip("()[],:;.!?'\"")
            if (core and core[0].isupper() and core not in PROPER and core[1:].islower()):
                return f"sentence case for titles: {word!r}"
    return None


def violations() -> list[str]:
    """Every banned word, British spelling or capitalization problem, as report lines."""
    found: list[str] = []
    seen: set[tuple[str, int, str]] = set()
    for path in sorted(VIEWER.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for line, text, call in _strings(tree):
            if not text.strip() or (path.name, text) in ALLOWED:
                continue
            # A one-word string may be a key or a label ("centre" shown in the
            # Inspector): it is checked for spelling only.
            identifier = bool(_IDENTIFIER.match(text))
            problems = [f"{m.group(0)!r} -> {use}"
                        for table in ((BRITISH,) if identifier else (BANNED, BRITISH))
                        for pattern, use in table.items()
                        for m in [re.search(pattern, text, re.IGNORECASE)] if m]
            case = None if identifier else _case_problem(text, call)
            if case:
                problems.append(case)
            for problem in problems:
                key = (path.name, line, problem)
                if key not in seen:
                    seen.add(key)
                    found.append(f"{path.name}:{line}: {problem}   in {text[:70]!r}")
    return found


def library_violations() -> list[str]:
    """Banned words and British spellings in library messages (outside the viewer).

    Messages are the first argument of ``log_and_raise``, the ``logger`` calls
    and ``raise ...Error(...)``; text in backticks names identifiers and is exempt
    (terminology contract, Enforcement).
    """
    found: list[str] = []
    root = VIEWER.parent
    for path in sorted(root.rglob("*.py")):
        if VIEWER in path.parents:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if not (name in {"log_and_raise", "warning", "error", "info", "debug", "critical",
                             "exception"} or (isinstance(func, ast.Name)
                                              and name.endswith("Error"))):
                continue
            arg = node.args[0]
            parts = ([arg.value] if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                     else [v.value for v in arg.values if isinstance(v, ast.Constant)]
                     if isinstance(arg, ast.JoinedStr) else [])
            text = re.sub(r"`[^`]*`", "", "".join(str(part) for part in parts))
            for table in (BANNED, BRITISH):
                for pattern, use in table.items():
                    match = re.search(pattern, text, re.IGNORECASE)
                    if match:
                        found.append(f"{path.relative_to(root)}:{node.lineno}: "
                                     f"{match.group(0)!r} -> {use}   in {text[:70]!r}")
    return found


def test_library_messages_use_the_terms_of_the_contract():
    found = library_violations()
    assert not found, (f"{len(found)} wording problems in library messages "
                       "(contracts/terminology_v3.md):\n" + "\n".join(found))


def test_the_viewer_uses_the_terms_of_the_contract():
    found = violations()
    assert not found, (f"{len(found)} wording problems (contracts/terminology_v3.md):\n"
                       + "\n".join(found))


if __name__ == "__main__":
    for item in violations():
        print(item)


# -- The glossary covers every term of the terminology contract (terminology contract, Enforcement) ----


ROOT = Path(__file__).resolve().parents[1]


def contract_terms() -> set[str]:
    """The bold term names of the contract's Terms section."""
    text = (ROOT / "contracts" / "terminology_v3.md").read_text(encoding="utf-8")
    section = text[text.index("## Terms"):text.index("## Internal names")]
    return {match.lower() for line in section.splitlines() if not line.startswith(":")
            for match in re.findall(r"\*\*([^*]+)\*\*", line)}


def glossary_terms() -> set[str]:
    """The terms of the ``.. glossary::`` blocks (lines indented by three spaces)."""
    text = (ROOT / "docs" / "glossary.rst").read_text(encoding="utf-8")
    return {line.strip().lower() for line in text.splitlines()
            if line.startswith("   ") and not line.startswith("    ") and line.strip()}


def test_the_glossary_has_an_entry_for_every_term_of_the_contract():
    missing = contract_terms() - glossary_terms()
    assert not missing, f"terms of contracts/terminology_v3.md without a glossary entry: {missing}"


# -- Stored and public names: "calibration" means model calibration only (G36) --------------

#: Public names (or name.parameter) that contain "calibrat" in the model-calibration sense.
MODEL_CALIBRATION_NAMES = {
    "enginir.validation.hotelling_t2(calibration_scores)":
        "the scores of the calibration samples, against which new scores are judged",
    "enginir.Model.calibration_range":
        "the range of the reference values the model was calibrated (fitted) on",
    "enginir.calibration_file_unit":
        "the unit the files of a model's calibration (training) ROIs held",
    "enginir.calibration_orientation":
        "how the datasets of a model's calibration set are shown",
    "enginir.Model.calibration_orientation":
        "how the datasets of the model's calibration set are shown",
}
#: Stored values that contain "calibrat": the ROI set (roi-target contract, `job`).
MODEL_CALIBRATION_VALUES = {"job": {"calibration"}}

_PUBLIC_MODULES = ("enginir", "enginir.io", "enginir.project", "enginir.prediction",
                   "enginir.modeling", "enginir.validation", "enginir.preprocessing",
                   "enginir.models", "enginir.visualization", "enginir._workflow")


def stored_calibration_names(path) -> list[str]:
    """Group, dataset and attribute names, and attribute values, that say "calibrat"."""
    import h5py

    found: list[str] = []
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if "calibrat" in name.rsplit("/", 1)[-1].lower():
                found.append(name)
            for key, value in obj.attrs.items():
                text = value.decode() if isinstance(value, bytes) else str(value)
                if "calibrat" in key.lower():
                    found.append(f"{name}@{key}")
                elif ("calibrat" in text.lower() and not re.search(r"[/\\]", text)  # not paths
                      and text not in MODEL_CALIBRATION_VALUES.get(key, ())):
                    found.append(f"{name}@{key} = {text}")
        f.visititems(visit)
    return found


def public_calibration_names() -> set[str]:
    """Public names, attributes and parameters of the library that say "calibrat"."""
    import importlib
    import inspect

    def parameters(obj) -> list[str]:
        try:
            return list(inspect.signature(obj).parameters)
        except (TypeError, ValueError):
            return []

    found: set[str] = set()
    for module_name in _PUBLIC_MODULES:
        module = importlib.import_module(module_name)
        for name in getattr(module, "__all__", []):
            obj = getattr(module, name)
            members = [(name, obj)]
            if inspect.isclass(obj):
                members += [(f"{name}.{attribute}", getattr(obj, attribute))
                            for attribute in dir(obj) if not attribute.startswith("_")]
            for label, member in members:
                if "calibrat" in label.lower():
                    found.add(f"{module_name}.{label}")
                found.update(f"{module_name}.{label}({parameter})" for parameter in parameters(member)
                             if "calibrat" in parameter.lower())
    return {name.replace("enginir._workflow.", "enginir.") for name in found}


def test_no_stored_name_says_calibration_for_the_reference_correction(tmp_path):
    """Format enginir-1.7: a freshly written project names the reference correction so."""
    path = every_stored_object_project(tmp_path)
    assert stored_calibration_names(path) == []


def test_an_old_stored_name_is_found(tmp_path):
    """Fault injection: the check above sees an old name in groups, attributes and values."""
    import h5py

    path = every_stored_object_project(tmp_path)
    with h5py.File(path, "r+") as f:
        roi = next(iter(f["rois"].values()))
        roi.attrs["calibration_id"] = "x"
        roi.create_group("calibration_refs")
        next(iter(f["signal_domains"].values())).attrs["required_correction_mode"] = "precalibrated_import"
    found = stored_calibration_names(path)
    assert len(found) == 3, found


def test_no_public_name_says_calibration_for_the_reference_correction():
    """Every public name with "calibrat" means model calibration, with a reason."""
    assert public_calibration_names() == set(MODEL_CALIBRATION_NAMES)


def test_the_record_names_have_no_alias(tmp_path):
    """1.7.3: DatasetRef became DatasetRecord and .ref became .record (user: no alias)."""
    import enginir.project as project_types
    from enginir import Project
    from enginir._example import create_example_project

    assert not hasattr(project_types, "DatasetRef") and hasattr(project_types, "DatasetRecord")
    project = Project.open(create_example_project(tmp_path))
    for obj in (next(iter(project.datasets.values())), next(iter(project.models.values()))):
        assert hasattr(obj, "record") and not hasattr(obj, "ref"), type(obj).__name__
