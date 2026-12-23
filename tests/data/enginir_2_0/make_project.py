"""Make the enginir-2.0 test project, which every engiNIR 2.x must read directly.

    uv run python -m tests.data.enginir_2_0.make_project

It is the example project with smaller tablets (a PCA, a PLS-DA, an O-PLS and a PLS, a
class target, an excluded ROI, references from frames), and besides a dataset in cm⁻¹ with an
MSC model on selected bands, a retired model, a changed value with its reason, a stored
prediction, and a dataset's camera, pixel size and orientation. ``expected.npz`` holds what
each model predicts.

Until 2.0.0 is released it is made again when the format changes. Then it stays as it
is: it stands for the projects users have.
"""

import shutil
from pathlib import Path

import numpy as np

from enginir import PreprocessingRecipe, Project, _example
from enginir.io import _audit, save_hdf5
from enginir.project import PredictionRun
from enginir.project._ids import now_iso

#: The stored absolute paths, account and computer name no one's machine.
FOLDER = Path("/tmp/enginir-2.0")
HERE = Path(__file__).parent


def add_wavenumbers(project: Project) -> None:
    """A dataset in cm⁻¹ and an MSC model of eight powders without a band region."""
    rng = np.random.default_rng(20)
    numbers = np.linspace(9000.0, 5000.0, 41)
    content = np.linspace(1.0, 8.0, 8)
    peak = np.exp(-((numbers - 6900.0) / 300.0) ** 2)
    absorbance = (0.3 + 0.03 * np.repeat(content, 3)[:, None, None] * peak
                  + rng.normal(0, 1e-3, (24, 2, 41))) * rng.uniform(0.9, 1.1, (24, 1, 1))
    save_hdf5(FOLDER / "powders.h5", (128 + 2972 * 10 ** -absorbance).round().astype(np.uint16),
              numbers, meta={"x_units": "cm-1"})
    powders = project.add_dataset(FOLDER / "powders.h5", name="Powders")
    project.add_target("Moisture", unit="% w/w")
    for index, value in enumerate(content):
        powders.add_roi(f"powder {index + 1}", frames=(3 * index, 3 * index + 2), rows=(0, 1),
                        values={"Moisture": float(value)})
    project.fit("Moisture", n_components=2, name="Moisture, cm-1",
                recipe=PreprocessingRecipe(msc=True, bands_exclude=[(5000.0, 5400.0)]))


def store_prediction(project: Project) -> None:
    model = project.model("PLS 2 LV")
    prediction = model.predict(FOLDER / "tablets_to_predict.h5")
    result = prediction.result
    project.save_prediction_run(PredictionRun(
        prediction_run_id="stored-prediction", dataset_id=result.dataset.dataset_id,
        reference_correction_id=result.reference_correction.reference_correction_id,
        model_id=model.id, input_contract_id=model.record.input_contract_id,
        preprocessing_recipe_id=result.prediction_run.preprocessing_recipe_id,
        artifact_refs={"y_pred": result.y_pred, "spatial_map_shape": prediction.map.shape},
        created_at=now_iso()))


def main() -> None:
    shutil.rmtree(FOLDER, ignore_errors=True)
    _audit.account_name = lambda: "analyst"
    _audit.platform.node = lambda: "laboratory"
    _example._HEIGHT = 22  # tablets of 6 rows instead of 20
    project = Project.open(_example.create_example_project(FOLDER))
    old = project.fit("Layers", n_components=1, name="PLS 1 LV",
                      fit_spec={"pixels": {"per_roi": 10, "seed": 3}})
    old.retire("replaced by two components")
    project.set_value("S1_T3", "Layers", 7.1, reason="counted again")
    dataset = project.dataset(FOLDER / "tablets_1.h5")
    dataset.set_camera("Example camera").set_pixel_size(frame_mm=0.2, row_mm=0.25)
    dataset.set_orientation(flip_frames=True, flip_rows=False)
    add_wavenumbers(project)
    store_prediction(project)
    assert project.verify_audit_trail() == ""
    expected = {}
    for name, model in project.models.items():
        rois = [roi for roi in project.rois.values() if (roi.name.startswith("powder"))
                == (name == "Moisture, cm-1")]
        for row in model.predict_rois(rois).rois:
            expected[f"{name}|{project.workspace.rois[row.roi_id].name}"] = np.array(
                [row.mean, row.mean_dmodx, row.mean_t2, row.share_outside])
    np.savez_compressed(HERE / "expected.npz", **expected)
    project.compact()
    shutil.copy(project.path, HERE / "project.h5")
    shutil.copy(FOLDER / "tablets_to_predict.h5", HERE)


if __name__ == "__main__":
    main()
