"""Write a project object by object and read it back, for tools with their own bookkeeping."""

import numpy as np

from enginir.io.project_store import (
    create_project,
    save_dataset_record,
    save_reference_correction,
    save_training_roi,
    save_target_definition,
    save_target_assignment,
    load_project_store,
)
from enginir.project import hydrate_project_store

wavelengths = np.linspace(900.0, 1700.0, 50, dtype=np.float32)
spectra = np.zeros((12, 50), dtype=np.uint16)

create_project("project.h5")   # refused if the file exists; see overwrite=

save_dataset_record(
    "project.h5",
    "dataset_1",
    {
        "source_path": "/data/train_a.eiff",
        "source_format": "eiff",
        "source_modality": "evk_raw",
        "cube_shape": (20, 15, 50),
        "n_bands": 50,
        "wavelengths": wavelengths,
        "wavelength_unit": "nm",
        "import_timestamp": "2026-04-02T10:00:00+00:00",
        "loader_metadata": {"instrument": "EVK AlphaVision"},
    },
)
save_reference_correction(
    "project.h5",
    "dataset_1",
    "cal_1",
    {
        "mode": "dark_white_reference",
        "output_signal_unit": "Absorbance",
        "black_level": 128.0,
        "white_level": 3500.0,
        "created_at": "2026-04-02T10:01:00+00:00",
    },
)
save_training_roi(
    "project.h5",
    "roi_1",
    {
        "dataset_id": "dataset_1",
        "reference_correction_id": "cal_1",
        "name": "ROI 1",
        "source_file": "/data/train_a.eiff",
        "n_pixels": 12,
        "created_at": "2026-04-02T10:02:00+00:00",
        "spatial_bounds": (0, 2, 0, 3),
        "wavelengths": wavelengths,
        "wavelength_unit": "nm",
        "role": "calibration",
        "provenance": {
            "dataset_id": "dataset_1",
            "reference_correction_id": "cal_1",
            "signal_unit": "Absorbance",
            "preview_recipe_summary": "SNV preview only",
            "created_at": "2026-04-02T10:02:00+00:00",
        },
    },
    spectra,
)
save_target_definition(
    "project.h5",
    "target_moisture",
    {
        "name": "moisture",
        "unit": "% w/w",
        "value_type": "float",
        "missing_value_policy": "allowed",
        "created_at": "2026-04-02T10:03:00+00:00",
    },
)
save_target_assignment(
    "project.h5",
    "target_moisture",
    "roi_1",
    {"value": 12.3, "assigned_at": "2026-04-02T10:04:00+00:00"},
)

# Loading reads metadata only; the ROI's spectra stay on disk until asked for.
store = load_project_store("project.h5")
workspace = hydrate_project_store(store)  # typed objects, every reference checked
roi = workspace.rois["roi_1"]
print(roi.name, roi.load_spectra("project.h5").shape)
