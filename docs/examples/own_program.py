"""A small program that watches a line: it gets scans in memory and judges each tablet."""

import json

import numpy as np

from enginir import EnginirError, Model, PreprocessingRecipe, Project, roi_grid
from enginir.io import save_hdf5
from enginir.prediction import ModelLimits, RoiPrediction

# A synthetic tray of 12 tablets, 5 frames each, whose absorption at band 15 grows with the
# API content, and a model of it, handed over as one small file.
rng = np.random.default_rng(0)
peak, filler = (np.exp(-((np.arange(50) - center) / 6) ** 2) for center in (15, 35))


def tray(content):
    absorbance = 0.3 + 0.4 * filler + 0.02 * np.repeat(content, 5)[:, None, None] * peak
    counts = 128 + 2972 * 10 ** -(absorbance + rng.normal(0, 0.002, (60, 10, 50)))
    return counts.round().astype(np.uint16)


content = np.linspace(1, 9, 12)
save_hdf5("calibration.h5", tray(content), np.linspace(1000, 1700, 50))
laboratory = Project.create("laboratory.h5")
laboratory.add_target("API content", unit="% w/w")
calibration = laboratory.add_dataset("calibration.h5")
for i, value in enumerate(content):
    calibration.add_roi(f"T{i + 1}", frames=(5 * i, 5 * i + 4), rows=(0, 9),
                        values={"API content": value})
laboratory.fit("API content", recipe=PreprocessingRecipe(snv=True), n_components=2)
laboratory.copy_model(laboratory.model(), "model.h5", rois=False)


# --- the program ---
def start(path: str) -> Model:
    """The model of the line; the text of an error says what to do."""
    try:
        model = Project.open(path).model()  # the only model of the file
    except EnginirError as error:
        raise SystemExit(f"Cannot start: {error}")
    if model.type not in ("PLS", "PCR", "OPLS"):
        raise SystemExit(f"{model.name} predicts no number")
    return model


model = start("model.h5")
layout = roi_grid(n_rows=1, n_columns=12, size=(5, 10), name_pattern="T{column}")
with open("limits.json", "w", encoding="utf-8") as file:
    json.dump(model.limits.to_dict(), file)

scan = tray(np.full(12, 5.0))  # from the camera: raw counts (frames, rows, bands)
refusal = model.check_input(scan)
if refusal:
    raise SystemExit(refusal)
prediction = model.predict(scan)
result = prediction.roi_statistics(layout)
for tablet in result.rois[:3]:
    print(f"{tablet.name}: {tablet.mean:.1f} {result.unit}, outside the model: "
          f"{tablet.outside_model}")
result.save_csv("scan 1.csv")
np.savez("scan 1.npz", map=prediction.map, dmodx=prediction.dmodx_map, t2=prediction.t2_map)

# --- later, without the model ---
with open("limits.json", encoding="utf-8") as file:
    limits = ModelLimits.from_dict(json.load(file))
kept = np.load("scan 1.npz")
again = RoiPrediction.from_maps(limits, layout, kept["map"], dmodx=kept["dmodx"], t2=kept["t2"])
stricter = again.statistics(exclude_dmodx=0.9)
print(f"At 0.90, {sum(tablet.n_removed for tablet in stricter.rois)} pixels are left out")
