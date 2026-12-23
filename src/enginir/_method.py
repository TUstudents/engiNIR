"""A method: one fixed model with everything a routine measurement needs (method contract).

A method file (TOML) names a stored model by its id, the accepted cameras, the reference
correction, the ROI grid and the limits. :meth:`Method.validate` tests the model on
independent samples, :meth:`Method.run` predicts a scan and writes a result file. Nothing is
fitted; another model is another version of the method.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ._checks import log_and_raise
from .errors import ExistingFileError
from ._grid import GridCell, roi_grid
from ._logging import get_logger
from ._report import ReportPage, add_model, correction_text, with_unit
from ._workflow import Model, Project, make_roi, read_frames
from .io import project_store as store
from .prediction import PredictionResult, RoiStatistics
from .project import PredictionRun
from .project._ids import new_id, now_iso

logger = get_logger(__name__)

STATES = ("draft", "validated", "retired")
#: Every table and key a method file can have; anything else is refused by its name.
_KEYS: dict[str, dict[str, tuple[type, ...]]] = {
    "method": {"name": (str,), "version": (str,), "state": (str,), "description": (str,)},
    "model": {"project": (str,), "id": (str,)},
    "scan": {"cameras": (list,), "unit": (str,), "wavelength_table": (str,)},
    "reference_correction": {
        "dark": (str,), "white": (str,), "dark_frames": (list,), "white_frames": (list,),
        "black_level": (int, float), "white_level": (int, float)},
    "roi_grid": {"rows": (int,), "columns": (int,), "size": (list,), "origin": (list,),
                 "spacing": (list,), "empty": (list,), "names": (str,)},
    "limits.validation": {"rmsep": (int, float), "bias": (int, float),
                          "balanced_accuracy": (int, float), "samples": (int,)},
    "limits.run": {"outside_pixels": (int, float), "outside_rois": (int,),
                   "saturated_pixels": (int, float), "clipped_values": (int, float),
                   "white_change": (int, float)},
}
_REQUIRED = {"method": ("name", "version", "state"), "model": ("project", "id")}
MET, NOT_MET, NOT_SET = "limits met", "limits not met", "no limits set"


@dataclass(frozen=True)
class LimitCheck:
    """One figure against its limit. ``met`` is ``None`` when no limit is set or the figure
    cannot be told; ``note`` then says why."""

    name: str
    value: float | None
    limit: float | None
    unit: str
    met: bool | None
    note: str = ""


@dataclass(frozen=True)
class Validation:
    """The outcome of :meth:`Method.validate`."""

    status: str
    checks: tuple[LimitCheck, ...]
    rois: tuple[RoiStatistics, ...]
    #: Names of prediction ROIs left out: their sample is in the calibration too.
    not_independent: tuple[str, ...]
    n_samples: int


@dataclass(frozen=True)
class RunResult:
    """The outcome of :meth:`Method.run`; everything is also in the result file ``path``."""

    path: str
    status: str
    checks: tuple[LimitCheck, ...]
    rois: tuple[RoiStatistics, ...]
    roi_names: tuple[str, ...]


def _status(checks: Sequence[LimitCheck]) -> str:
    judged = [check.met for check in checks if check.limit is not None]
    if not judged:
        return NOT_SET
    return MET if all(met is True for met in judged) else NOT_MET


class Method:
    """A method read from its file.

    Examples
    --------
    >>> method = Method.load("api-in-tablets.toml")                          # doctest: +SKIP
    >>> method.validate().status
    >>> method.run("batch 17.eiff").rois
    """

    def __init__(self, content: Mapping[str, Any], path: str | os.PathLike[str], text: str = ""
                 ) -> None:
        self.path = os.path.abspath(os.fspath(path))
        self.content = _checked(content, self.path)
        #: The file as it was read; a result keeps a copy of it.
        self.text = text or json.dumps(content)
        self._model: Model | None = None

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Method:
        """Read and check a method file; the project and the model are opened when needed."""
        raw = Path(path).read_bytes()
        try:
            text = raw.decode("utf-8-sig")
            content = tomllib.loads(text)
        except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            log_and_raise("{} is not a method file: {}", path, exc, cause=exc)
        return cls(content, path, text)

    @property
    def title(self) -> str:
        """Name and version."""
        method = self.content["method"]
        return f"{method['name']}, version {method['version']}"

    @property
    def state(self) -> str:
        """``draft``, ``validated`` or ``retired``, as the file says; engiNIR does not
        protect it."""
        return self.content["method"]["state"]

    @property
    def sha256(self) -> str:
        """The hash of the file, which a result records."""
        return hashlib.sha256(self.text.encode()).hexdigest()

    @property
    def model(self) -> Model:
        """The fixed model, from its project next to the method file."""
        if self._model is None:
            section = self.content["model"]
            project = Project.open(self._beside(section["project"]))
            run = project.workspace.models.get(section["id"])
            if run is None:
                log_and_raise("{} has no model with id '{}', which method '{}' names",
                              project.path, section["id"], self.title)
            self._model = Model(project, run)
            self._model._require_active("run a method")
        return self._model

    def _beside(self, path: str) -> str:
        """A path of the method file; a relative one starts at the file's folder."""
        native = path.replace("\\", os.sep).replace("/", os.sep)
        return os.path.normpath(os.path.join(os.path.dirname(self.path), native))

    # -- validation -------------------------------------------------------------------

    def validate(self) -> Validation:
        """Predict the project's prediction ROIs that have a target value and compare the errors
        with ``[limits.validation]``.

        Independent samples only: an ROI whose sample label a calibration ROI has too is
        left out and named. Nothing is written.
        """
        model, limits = self.model, self.content["limits"]["validation"]
        ws = model.project.workspace
        target = ws.calibration_sets[model.record.calibration_set_id].target_id
        calibration = {ws.rois[r].sample for r in ws.calibration_sets[
            model.record.calibration_set_id].roi_ids if r in ws.rois and ws.rois[r].sample}
        candidates = [roi for roi in ws.rois.values() if roi.role == "prediction"
                      and (roi.roi_id, target) in ws.target_assignments]
        shared = [roi for roi in candidates if roi.sample in calibration]
        tested = [roi for roi in candidates if roi not in shared]
        summary = model.predict_rois(tested) if tested else None
        rows = () if summary is None else summary.rois
        refused = len(tested) - len(rows)
        samples = len({ws.rois[row.roi_id].sample or row.roi_id for row in rows})
        unit, checks = model.target.unit, []
        if model.record.model_type == "PLS-DA":
            accuracy = _balanced_accuracy(rows)
            checks.append(_at_least("Balanced accuracy", accuracy, limits.get(
                "balanced_accuracy"), "%"))
        else:
            checks.append(_at_most("RMSEP (per ROI)", None if summary is None else summary.rmsep,
                                   limits.get("rmsep"), unit))
            checks.append(_at_most("Bias", None if summary is None or summary.bias is None
                                   else abs(summary.bias), limits.get("bias"), unit))
        checks.append(_at_least("Independent samples", float(samples), limits.get("samples"), ""))
        if refused:
            checks.append(LimitCheck("ROIs the model refuses", float(refused), 0.0, "", False))
        result = Validation(_status(checks), tuple(checks), tuple(rows),
                            tuple(roi.name for roi in shared), samples)
        logger.info("Method '{}' validated on {} sample(s): {}", self.title, samples,
                    result.status)
        return result

    # -- routine ----------------------------------------------------------------------

    def cells(self, n_frames: int, height: int, file: str = "") -> list[GridCell]:
        """The ROIs of a scan: the method's grid, or without one a single ROI, the whole scan.

        Parameters
        ----------
        n_frames, height:
            Size of the scan in pixels (binned pixels for a binned model).
        file:
            Name of the scan, for grid names with ``{file}``.
        """
        grid = self.content["roi_grid"]
        if not grid:
            return [GridCell(0, 0, (0, n_frames - 1), (0, height - 1), "scan")]
        pattern = grid.get("names", "{row}{column:02d}")
        cells = roi_grid(
            n_rows=grid["rows"], n_columns=grid["columns"], size=tuple(grid["size"]),
            origin=tuple(grid.get("origin", (0, 0))), spacing=tuple(grid.get("spacing", (0, 0))),
            skip=[_position(text) for text in grid.get("empty", ())], name_pattern=pattern,
            file=file, name=file, image_size=(n_frames, height))
        return cells

    def run(self, scan: str | os.PathLike[str], output: str | os.PathLike[str] | None = None, *,
            camera: str | None = None) -> RunResult:
        """Predict a scan and write the result file.

        Parameters
        ----------
        scan:
            The data file.
        output:
            The result file, a new one; by default ``<scan>.result.h5`` beside the scan. It is
            a project with a copy of the model, the scan's map and ROIs, and the group
            ``result``: the method as it was used, the limits and the table per ROI.
        camera:
            The camera the scan was made with, when the file does not say; it must be one of
            the method's ``cameras``.

        Returns
        -------
        RunResult
            With ``status``: a limit that is not met never hides the values.
        """
        if self.state == "retired":
            log_and_raise("Method '{}' is retired; it runs no more", self.title)
        scan = os.path.abspath(os.fspath(scan))
        target = Path(output) if output is not None else Path(scan + ".result.h5")
        if target.exists():
            log_and_raise("{} exists; a result is never replaced. Give another output name",
                          target, error=ExistingFileError)
        model, section = self.model, self.content["reference_correction"]
        references: dict[str, Any] = {key: tuple(value) if isinstance(value, list) else value
                                      for key, value in section.items()}
        for key in ("dark", "white"):
            if key in references:
                references[key] = self._beside(references[key])
        prediction = model.predict(scan, checksum=True, unit=self.content["scan"].get("unit"),
                                   wavelength_table=self.content["scan"].get("wavelength_table"),
                                   **references)
        result = prediction.result
        cells = self.cells(*result.dataset.cube_shape[:2], file=Path(scan).stem)
        checks = [self._camera_check(result, camera)]
        partial = target.with_name(target.name + ".partial")
        partial.unlink(missing_ok=True)
        try:
            rows, names, more = self._write(partial, scan, prediction, cells, checks)
            os.replace(partial, target)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        checks += more
        status = _status(checks)
        logger.info("Method '{}' ran on {}: {}; result in {}", self.title, scan, status, target)
        return RunResult(str(target), status, tuple(checks), tuple(rows), names)

    def _write(self, path: Path, scan: str, prediction: Any, cells: list[GridCell],
               checks: list[LimitCheck]) -> tuple[list[RoiStatistics], tuple[str, ...],
                                                  list[LimitCheck]]:
        """The result file: a project with the model, the scan, its ROIs and prediction."""
        model, result = self.model, prediction.result
        copied = model.project.copy_model(model, path, rois=False)
        project = copied.project
        dataset, correction = result.dataset, result.reference_correction
        if dataset.dataset_id not in project.workspace.datasets:
            project.save_dataset(replace(dataset, relative_path=""))
        project.save_reference_correction(correction)
        built = []
        saturated: list[float] = []
        for cell in cells:
            pixels = read_frames(scan, *cell.frames, dataset.binning)
            level = _saturation(dataset.loader_metadata, pixels.dtype)
            roi = make_roi(dataset, correction, name=cell.name, frames=cell.frames,
                           rows=cell.rows, pixels=pixels, grid_cell=cell, role="prediction")
            built.append(roi)
            if level is not None:
                saturated.append(float(np.mean((np.asarray(roi[1]) >= level).any(axis=1))))
        project.save_rois(built)
        outputs = {"y_pred": np.asarray(result.y_pred), **(
            {} if result.spatial_map is None else {"spatial_map_shape": result.spatial_map.shape})}
        run = PredictionRun(prediction_run_id=new_id(), dataset_id=dataset.dataset_id,
                            reference_correction_id=correction.reference_correction_id,
                            model_id=model.id, input_contract_id=model.record.input_contract_id,
                            preprocessing_recipe_id=result.prediction_run.preprocessing_recipe_id,
                            artifact_refs=outputs, created_at=now_iso())
        project.save_prediction_run(run)
        rois = [roi for roi, _spectra, _refs in built]
        rows = list(copied.predict_rois(rois).rois)
        more = self._run_checks(result, rows, len(cells), saturated)
        names = {roi.roi_id: roi.name for roi in rois}
        everything = [*checks, *more]
        store.save_result(project.path, {
            "status": _status(everything), "method_name": self.content["method"]["name"],
            "method_version": self.content["method"]["version"], "method_state": self.state,
            "method": self.text, "method_sha256": self.sha256, "created_at": now_iso(),
            "limits": json.dumps([asdict(check) for check in everything], ensure_ascii=False),
            "files": json.dumps(result.provenance.get("files", [])),
            "rois": _columns(rows, names)})
        return rows, tuple(names[row.roi_id] for row in rows), more

    def _camera_check(self, result: PredictionResult, camera: str | None) -> LimitCheck:
        """Whether the scan is from an accepted camera; refused when it is not."""
        accepted = [str(name) for name in self.content["scan"].get("cameras", ())]
        found = camera or result.dataset.sensor_name or camera_of(result.dataset.loader_metadata)
        if not accepted:
            return LimitCheck("Camera", None, None, "", None, found or "not stated")
        if found and found.casefold() not in {name.casefold() for name in accepted}:
            log_and_raise("The scan is from camera '{}'; method '{}' accepts {}", found,
                          self.title, ", ".join(accepted))
        return LimitCheck("Camera", None, None, "", None if not found else True,
                          found or f"the file does not say; accepted: {', '.join(accepted)}")

    def _run_checks(self, result: PredictionResult, rows: Sequence[RoiStatistics], n_cells: int,
                    saturated: Sequence[float]) -> list[LimitCheck]:
        limits = self.content["limits"]["run"]
        n_pixels = sum(row.n_pixels for row in rows)
        outside = 100 * sum(row.share_outside * row.n_pixels for row in rows
                            if np.isfinite(row.share_outside)) / n_pixels if n_pixels else None
        clipped = result.provenance["clip_low_count"] + result.provenance["clip_high_count"]
        values = int(np.prod(result.dataset.cube_shape, dtype=np.int64))
        white, note = self._white_change(result)
        return [
            _at_most("Pixels outside the model", outside, limits.get("outside_pixels"), "%"),
            _at_most("ROIs mostly outside the model",
                     float(sum(row.share_outside > 0.5 for row in rows)),
                     limits.get("outside_rois"), ""),
            _at_most("Saturated pixels", 100 * float(np.mean(saturated)) if saturated else None,
                     limits.get("saturated_pixels"), "%",
                     "" if saturated else "the file holds no raw counts"),
            _at_most("Values clipped by the reference correction", 100 * clipped / values,
                     limits.get("clipped_values"), "%"),
            _at_most("Change of the white reference", white, limits.get("white_change"), "%", note),
            *([LimitCheck("ROIs without a prediction", float(n_cells - len(rows)), 0.0, "",
                          False)] if len(rows) < n_cells else [])]

    def _white_change(self, result: PredictionResult) -> tuple[float | None, str]:
        """How far the white reference is from those of the calibration, in percent."""
        ws = self.model.project.workspace
        used = {ws.rois[r].reference_correction_id for r in ws.calibration_sets[
            self.model.record.calibration_set_id].roi_ids if r in ws.rois}
        whites = [float(np.mean(np.asarray(c.white_ref_data) - np.asarray(c.dark_ref_data)))
                  for c in (ws.reference_corrections[i] for i in used)
                  if c.white_ref_data is not None and c.dark_ref_data is not None]
        own = result.reference_correction
        if not whites or own.white_ref_data is None or own.dark_ref_data is None:
            return None, "needs dark and white references, here and in the calibration"
        now = float(np.mean(np.asarray(own.white_ref_data) - np.asarray(own.dark_ref_data)))
        return 100 * abs(now / float(np.mean(whites)) - 1), ""

    # -- reports ----------------------------------------------------------------------

    def _head(self, page: ReportPage, status: str, checks: Sequence[LimitCheck]) -> None:
        method = self.content["method"]
        page.text(status[:1].upper() + status[1:],
                  "state " + {MET: "good", NOT_MET: "bad"}.get(status, "care"))
        page.facts([("Method", method["name"]), ("Version", method["version"]),
                    ("State", self.state), ("Description", method.get("description")),
                    ("Method file", os.path.basename(self.path)), ("SHA-256", self.sha256),
                    ("Model", f"{self.model.name} ({self.model.id})"), ("Made", now_iso())])
        page.section("Limits")
        page.table(["", "Found", "Limit", "Unit", ""], [
            (check.name, check.value, check.limit if check.limit is not None else "not set",
             check.unit, check.note or {True: "met", False: "NOT MET", None: "not checked"}[
                 check.met]) for check in checks])

    def validation_report(self, validation: Validation, path: str | os.PathLike[str], *,
                          permutations: int = 0) -> Path:
        """A report of a validation with that of the model: one HTML file.

        Parameters
        ----------
        validation:
            What :meth:`validate` returned.
        path:
            The HTML file to write.
        permutations:
            Number of models of a permutation test to add; 0 leaves it out.
        """
        model = self.model
        page = ReportPage(f"Validation of {self.title}")
        self._head(page, validation.status, validation.checks)
        ws, target = model.project.workspace, model.target
        if validation.not_independent:
            page.text("Left out, because their sample is in the calibration: "
                      + ", ".join(validation.not_independent), "care")
        page.heading(f"{len(validation.rois)} ROIs of {validation.n_samples} samples")
        classes = model.record.model_type == "PLS-DA"
        page.table(
            ["ROI", "Sample", *(["True class", "Given class"] if classes else
                                [with_unit(target.name, target.unit), "Predicted", "± (95 %)",
                                 "Error"]), "Pixels outside the model (%)"],
            [(ws.rois[row.roi_id].name, ws.rois[row.roi_id].sample or "",
              *((row.reference_class, row.assigned_class or "none") if classes else
                (row.reference, row.mean, row.interval, row.residual)), 100 * row.share_outside)
             for row in validation.rois])
        page.section(f"Model {model.name}")
        add_model(page, model, permutations=permutations)
        return page.write(path)

    def run_report(self, result: RunResult, path: str | os.PathLike[str]) -> Path:
        """A report of one run: one HTML file.

        Parameters
        ----------
        result:
            What :meth:`run` returned.
        path:
            The HTML file to write.
        """
        page = ReportPage(f"Result of {self.title}")
        self._head(page, result.status, result.checks)
        project = Project.open(result.path)
        dataset = list(project.workspace.predictions.values())[-1]
        record = project.workspace.datasets[dataset.dataset_id]
        correction = project.workspace.reference_corrections[dataset.reference_correction_id]
        stored = store.load_result(result.path) or {}
        page.section("Scan")
        page.facts([("File", record.source_path),
                    ("Frames × rows × bands", " × ".join(map(str, record.cube_shape))),
                    ("Reference correction", correction_text(correction)),
                    *((f"SHA-256 of {os.path.basename(file['path'])}", file.get("sha256"))
                      for file in json.loads(stored.get("files", "[]"))),
                    ("Result file", os.path.basename(result.path))])
        page.section("Results")
        target, classes = self.model.target, self.model.record.model_type == "PLS-DA"
        page.table(["ROI", *(["Class"] if classes else
                             [with_unit(target.name, target.unit), "± (95 %)", "SD of pixels"]),
                    "Pixels", "Outside the model (%)"], [
            (name, *((row.assigned_class or "none",) if classes else
                     (row.mean, row.interval, row.sd)), row.n_pixels, 100 * row.share_outside)
            for name, row in zip(result.roi_names, result.rois, strict=True)])
        return page.write(path)


def camera_of(metadata: Mapping[str, Any]) -> str:
    """The camera a data file names, ``""`` when it does not."""
    for key in ("sensor_name", "sensor type", "sensor_type", "camera", "camera_name"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip() and value.strip().lower() != "unknown":
            return value.strip()
    return ""


def _saturation(metadata: Mapping[str, Any], dtype: np.dtype) -> float | None:
    """The largest count of the detector: from its bit depth, else of the integer type;
    ``None`` for values that are no counts."""
    if dtype.kind == "f":
        return None
    bits = metadata.get("bits_per_value")
    if isinstance(bits, (int, np.integer)) and 0 < int(bits) < 32:
        return float(2 ** int(bits) - 1)
    return float(np.iinfo(dtype).max)


def _columns(rows: Sequence[RoiStatistics], names: Mapping[str, str]) -> dict[str, Any]:
    """The table per ROI as named columns of the result file."""
    text = {"name": [names[row.roi_id] for row in rows], "roi_id": [row.roi_id for row in rows],
            "assigned_class": [row.assigned_class or "" for row in rows]}
    numbers = {name: np.array([float(getattr(row, name)) for row in rows], dtype=np.float64)
               for name in ("mean", "interval", "sd", "median", "p05", "p95", "n_pixels",
                            "n_removed", "mean_dmodx", "mean_t2", "share_outside")}
    return {**{key: np.array(value, dtype=object) for key, value in text.items()}, **numbers}


def _at_most(name: str, value: float | None, limit: float | None, unit: str, note: str = ""
             ) -> LimitCheck:
    if limit is not None and value is None:
        return LimitCheck(name, None, float(limit), unit, False, note or "cannot be told")
    return LimitCheck(name, value, None if limit is None else float(limit), unit,
                      None if limit is None or value is None else value <= limit, note)


def _at_least(name: str, value: float | None, limit: float | None, unit: str) -> LimitCheck:
    if limit is not None and value is None:
        return LimitCheck(name, None, float(limit), unit, False, "cannot be told")
    return LimitCheck(name, value, None if limit is None else float(limit), unit,
                      None if limit is None or value is None else value >= limit)


def _balanced_accuracy(rows: Sequence[RoiStatistics]) -> float | None:
    """In percent; an ROI without a class counts as wrong."""
    shares = []
    for name in {row.reference_class for row in rows if row.reference_class}:
        of_class = [row for row in rows if row.reference_class == name]
        shares.append(sum(row.assigned_class == name for row in of_class) / len(of_class))
    return 100 * float(np.mean(shares)) if shares else None


def _position(text: Any) -> tuple[int, int]:
    """``"B4"`` as (row, column), from 0."""
    found = re.fullmatch(r"([A-Za-z]+)0*([1-9]\d*)", str(text).strip())
    if found is None:
        log_and_raise("An empty position is written like B4, got {!r}", text)
    row = 0
    for letter in found[1].upper():
        row = 26 * row + ord(letter) - 64
    return row - 1, int(found[2]) - 1


def _checked(content: Mapping[str, Any], path: str) -> dict[str, Any]:
    """The method's tables, every key known and of the right type."""
    limits = content.get("limits", {})
    if not isinstance(limits, Mapping):
        log_and_raise("{}: [limits] must be a table", path)
    sections = {key: value for key, value in content.items() if key != "limits"}
    sections |= {f"limits.{key}": value for key, value in limits.items()}
    unknown = sorted(set(sections) - set(_KEYS))
    if unknown:
        log_and_raise("{}: unknown table(s) {}; a method has {}", path, unknown, list(_KEYS))
    result: dict[str, Any] = {name: dict(sections.get(name, {})) for name in _KEYS}
    for name, section in result.items():
        for key, value in section.items():
            allowed = _KEYS[name].get(key)
            if allowed is None:
                log_and_raise("{}: unknown entry '{}' in [{}]; it can have {}", path, key, name,
                              list(_KEYS[name]))
            if not isinstance(value, allowed) or isinstance(value, bool):
                log_and_raise("{}: '{}' in [{}] must be {}, got {!r}", path, key, name,
                              " or ".join(kind.__name__ for kind in allowed), value)
        for key in _REQUIRED.get(name, ()):
            if not section.get(key):
                log_and_raise("{}: [{}] needs '{}'", path, name, key)
    if result["method"]["state"] not in STATES:
        log_and_raise("{}: the state must be one of {}, got {!r}", path, list(STATES),
                      result["method"]["state"])
    grid = result["roi_grid"]
    if grid and not {"rows", "columns", "size"} <= set(grid):
        log_and_raise("{}: [roi_grid] needs rows, columns and size", path)
    for name, key in (("roi_grid", "size"), ("roi_grid", "origin"), ("roi_grid", "spacing"),
                      ("reference_correction", "dark_frames"),
                      ("reference_correction", "white_frames")):
        value = result[name].get(key)
        if value is not None and not (len(value) == 2 and all(type(v) is int for v in value)):
            log_and_raise("{}: '{}' in [{}] must be two whole numbers, got {!r}", path, key, name,
                          value)
    result["limits"] = {"validation": result.pop("limits.validation"),
                        "run": result.pop("limits.run")}
    return result


__all__ = ["LimitCheck", "Method", "RunResult", "Validation", "camera_of"]
