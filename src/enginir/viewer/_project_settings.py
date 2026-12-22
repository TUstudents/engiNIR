"""Per-project UI state kept in the user settings, never in the project file.

Stores the last shown data file of each project by ``project_id``
(``project-dataset-attachment-contract_v3.md``, Reopening a project) in
``project_ui.json`` next to the recent-files list.
"""

from __future__ import annotations

import json
from typing import Any

from .._logging import get_logger
from ._recent import config_dir

logger = get_logger(__name__)

_FILE = "project_ui.json"


def load_last_data_file(project_id: str) -> str | None:
    """The dataset id last shown for the project ``project_id``, if any."""
    value = _part("last_data_file").get(project_id)
    return value if isinstance(value, str) else None


def save_last_data_file(project_id: str, dataset_id: str) -> None:
    """Remember ``dataset_id`` as the last shown data file of ``project_id``."""
    if load_last_data_file(project_id) != dataset_id:
        _save("last_data_file", project_id, dataset_id)


def load_prediction_default(dataset_key: str) -> bool:
    """Whether new ROIs of a data file start as prediction ROIs (the last choice there)."""
    return _part("prediction_rois").get(dataset_key) is True


def save_prediction_default(dataset_key: str, prediction: bool) -> None:
    """Remember the Prediction only choice for new ROIs of a data file (user settings)."""
    if load_prediction_default(dataset_key) != prediction:
        _save("prediction_rois", dataset_key, prediction)


def _save(part: str, key: str, value: Any) -> None:
    data = _read()
    data[part] = {**_part(part), key: value}
    path = config_dir() / _FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not save project settings {}: {}", path, exc)


def _part(name: str) -> dict[str, Any]:
    """One table of the file; empty when it is missing or no table (a damaged file)."""
    part = _read().get(name, {})
    if not isinstance(part, dict):
        logger.warning("Ignoring '{}' in {}: not a table", name, config_dir() / _FILE)
        return {}
    return part


def _read() -> dict[str, Any]:
    path = config_dir() / _FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable project settings {}: {}", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


__all__ = ["load_last_data_file", "load_prediction_default", "save_last_data_file",
           "save_prediction_default"]
