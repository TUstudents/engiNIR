import numpy as np

from enginir import Method, PreprocessingRecipe, Project
from enginir.io import save_hdf5

# Synthetic trays of 12 tablets, 5 frames each, whose absorption at band 15 grows with the
# API content: one to calibrate, one to test the model, one from routine production.
rng = np.random.default_rng(0)
wavelengths = np.linspace(1000, 1700, 50)
peak, filler = (np.exp(-((np.arange(50) - center) / 6) ** 2) for center in (15, 35))


def tray(path, content):
    absorbance = 0.3 + 0.4 * filler + 0.02 * np.repeat(content, 5)[:, None, None] * peak
    counts = 128 + 2972 * 10 ** -(absorbance + rng.normal(0, 0.002, (60, 10, 50)))
    save_hdf5(path, counts.round().astype(np.uint16), wavelengths)


calibration, test = np.linspace(1, 9, 12), np.linspace(1.5, 8.5, 12)
tray("calibration.h5", calibration)
tray("test.h5", test)
tray("batch 17.h5", np.full(12, 5.0))

project = Project.create("tablets.h5")
project.add_target("API content", unit="% w/w")
for path, content, role in (("calibration.h5", calibration, "calibration"),
                           ("test.h5", test, "prediction")):
    scan = project.add_dataset(path)
    for i, value in enumerate(content):
        scan.add_roi(f"{role} {i + 1}", frames=(5 * i, 5 * i + 4), rows=(0, 9), role=role,
                     values={"API content": value})
model = project.fit("API content", recipe=PreprocessingRecipe(snv=True), n_components=2)

with open("api.toml", "w", encoding="utf-8") as file:
    file.write(f"""
[method]
name = "API content in tablets"
version = "1"
state = "draft"

[model]
project = "tablets.h5"
id = "{model.id}"

[reference_correction]
black_level = 128
white_level = 3100

[roi_grid]
rows = 1
columns = 12
size = [5, 10]

[limits.validation]
rmsep = 0.3
samples = 10

[limits.run]
outside_rois = 0
""")

method = Method.load("api.toml")
validation = method.validate()
print(validation.status)

result = method.run("batch 17.h5")
print(result.status, [round(row.mean, 1) for row in result.rois])
