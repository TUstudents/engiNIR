"""Make the enginir-1.7 test project (run once, with engiNIR 1.10, before format 2.0).

    uv run python make_project.py FOLDER

Six ROIs with values and sample labels, a prediction ROI, and three models: kernel PLS, PLS by
NIPALS and PCR by the full SVD, the two algorithms engiNIR 2.0 no longer has. ``expected.npz``
holds what each model predicts for the scan. The migration tests convert this project; do not
make it again, it is what engiNIR 1.10 wrote.
"""

import sys
from pathlib import Path

import numpy as np

from enginir import PreprocessingRecipe, Project
from enginir.io import save_hdf5

folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(17)
content = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 3.5])
peak = np.exp(-((np.arange(20) - 9) / 3) ** 2)
absorbance = 0.4 + 0.04 * np.repeat(content, 3)[:, None, None] * peak \
    + 0.02 * rng.normal(size=(21, 1, 1)) + rng.normal(0, 1e-3, (21, 4, 20))
save_hdf5(str(folder / "scan.h5"), (128 + 2972 * 10 ** -absorbance).round().astype(np.uint16),
          np.linspace(1000, 1570, 20))
project = Project.create(folder / "project.h5")
project.add_target("API", unit="% w/w")
scan = project.add_dataset(folder / "scan.h5")
for index, value in enumerate(content):
    roi = scan.add_roi(f"T{index}", frames=(3 * index, 3 * index + 2), rows=(0, 3),
                       values={"API": float(value)},
                       job="prediction" if index == 6 else "calibration")
    project.set_sample(roi, f"sample {index // 2}")
recipe = PreprocessingRecipe(snv=True)
models = {"kernel": project.fit("API", recipe=recipe, n_components=2, name="kernel"),
          "nipals": project.fit("API", recipe=recipe, n_components=2, algorithm="nipals",
                                name="nipals"),
          "svd": project.fit("API", recipe=recipe, model="PCR", n_components=2, algorithm="svd",
                             name="svd")}
np.savez(folder / "expected.npz", **{name: model.predict(folder / "scan.h5").map
                                     for name, model in models.items()})
