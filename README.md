<p align="center">
  <img src="https://raw.githubusercontent.com/TUstudents/engiNIR/main/docs/_static/enginir_icon.png" alt="engiNIR" width="96">
</p>

# engiNIR

[![CI](https://github.com/TUstudents/engiNIR/actions/workflows/ci.yml/badge.svg)](https://github.com/TUstudents/engiNIR/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23235907.svg)](https://doi.org/10.5281/zenodo.23235907)
[![Documentation](https://app.readthedocs.org/projects/enginir/badge/?version=stable)](https://enginir.readthedocs.io/en/stable/)
[![PyPI](https://img.shields.io/pypi/v/enginir)](https://pypi.org/project/enginir/)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FTUstudents%2FengiNIR%2Fmain%2Fpyproject.toml)](https://pypi.org/project/enginir/)

engiNIR turns near-infrared spectra and hyperspectral images into validated
calibration models and property predictions, with every step recorded. It is
built for pharmaceutical process analytics: tablets on a tray, scanned by a
push-broom camera, measured against target values. It comes as a desktop
viewer that guides you through the whole workflow, and as a Python library
for scripts and other programs.

<p align="center">
  <img src="https://raw.githubusercontent.com/TUstudents/engiNIR/main/docs/_static/screens/readme_model.png" alt="The engiNIR viewer on the Model step: predicted against target values, residuals, scores, the fit summary with its verdict, and the Fit settings">
</p>

## Try it

Install the viewer (see [Installation](#installation)), start it and choose
**Open Example Project**. The example is a synthetic tablet study: four
calibration scans, one scan to predict, and fitted PLS, O-PLS, PLS-DA and PCA
models, so every step of the workflow has something to show.

## Workflow

The viewer's workflow strip, **Data → ROIs → Values → Model → Predict**,
follows the steps of a calibration. A tick marks a finished step, and the
**Checks** tab says what a step still needs, with a button that fixes it.

1. **Data.** Import EVK EIFF, ENVI, HDF5, CSV/Excel, SPC, SPA and JCAMP-DX
   data. Several scans form one project. Raw counts are corrected to
   reflectance or absorbance with dark and white references (from separate
   files, frames of the same scan or another scan) or detector levels.
2. **ROIs.** Draw regions of interest on the samples, one by one or as a grid
   over a tray.
3. **Values.** Define targets with units and enter the target value of each ROI.
4. **Model.** Preprocess with Savitzky-Golay smoothing and derivatives, SNV,
   MSC, EMSC, detrending, AsLS baseline correction and band selection. Fit PLS,
   PCR or O-PLS for numbers, PLS-DA for classes, or a PCA without target values.
   Cross-validation holds out whole ROIs, so no ROI's pixels are split across
   folds, and the number of components can be chosen by a rule. Review the
   figures of merit, scores, loadings, VIP, Hotelling's T² and the distance to
   the model (DModX). Contribution plots show which bands make a sample
   different, a permutation test whether the model is more than chance, and a
   verdict whether it is fit for use.
5. **Predict.** Apply the model to new scans: a prediction map with the
   distance to the model and a 95 % prediction interval per pixel, and
   per-tablet results for marked prediction ROIs; for classes, a class map.

Once a model is finished, a method file fixes it together with the references,
the ROI grid and the limits, and `enginir run method.toml scan.eiff` treats every
new scan in the same way.

| Data | Model: spectral diagnostics | Predict |
|:---:|:---:|:---:|
| <img src="https://raw.githubusercontent.com/TUstudents/engiNIR/main/docs/_static/screens/readme_data.png" alt="The Data step: the spatial image of a scan with its ROIs, the sensor frame, the spatial and spectral profiles" width="300"> | <img src="https://raw.githubusercontent.com/TUstudents/engiNIR/main/docs/_static/screens/readme_spectral.png" alt="The Spectral page of the Model step: regression coefficients, loadings, VIP and selectivity ratio" width="300"> | <img src="https://raw.githubusercontent.com/TUstudents/engiNIR/main/docs/_static/screens/readme_predict.png" alt="The Predict step: a prediction map with pixels outside the model grayed out, the per-ROI predictions and their distribution" width="300"> |
| A scan with its ROIs, sensor frame and profiles | Coefficients, loadings, VIP, selectivity ratio | Prediction map, per-tablet results |

Every plot exports PNG, SVG, CSV and Excel.

## Guiding principles

**Sound by construction.** Calibration and prediction run through one
pipeline. Models are validated by sample, not by pixel: ROIs are the unit of
cross-validation and of every reported metric. A scan that cannot give the
model's signal is refused, a different wavelength axis is reported, and every
predicted pixel states whether it lies inside the model and how precise it is.

**Traceable for regulated work.** One project file links data, references,
ROIs, recipes and models by stable ids; stored objects are never overwritten,
a refit is a new model, and an audit trail records every change with its
reason. engiNIR supplies the evidence that ICH Q2(R2),
Q12 and Q14, USP <1039> and <1119> and the FDA PAT guidance ask for; see the
[regulatory context](https://enginir.readthedocs.io/en/stable/user_guide/regulatory.html)
for what it covers and what it does not.

## Installation

engiNIR runs on Windows, macOS and Linux with Python 3.12, 3.13 or 3.14.
(Python 3.15 has to wait for h5py, which has no package for it yet.)

**The viewer on Windows, without Python knowledge:** paste this line into
PowerShell, then start *engiNIR Viewer* from the Start menu (details in the
[installation guide](https://enginir.readthedocs.io/en/stable/user_guide/installation.html)):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/TUstudents/engiNIR/releases/latest/download/install-enginir-for-windows.ps1 | iex"
```

**The viewer on macOS and Linux:** install [uv](https://docs.astral.sh/uv/),
then the viewer as a tool, and start it from a terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install --python 3.13 enginir
enginir-viewer
```

**In a Python project**, with [uv](https://docs.astral.sh/uv/) or pip:

```bash
uv add enginir
pip install enginir
```

Then start the viewer:

```bash
uv run enginir-viewer                                  # welcome screen
uv run enginir-viewer project.h5                       # open a project
uv run enginir-viewer scan.eiff --dark dark.eiff --white white.eiff
```

`enginir-viewer-console` is the same viewer with a console window, for
messages and `--help`.

**Coming from engiNIR 1:** engiNIR 2 converts a project into a copy when you open
it in the viewer, or with `enginir-migrate OLD NEW`. The original stays as it is,
and the models predict as before. Scripts need some new names; the
[changelog](CHANGELOG.md) lists them.

## Library

**Project mode** records every step in a project file, so each result is
reproducible and traceable to its data, and the file opens in the viewer.
Recommended for all work with images and calibrations:

```python
from enginir import PreprocessingRecipe, Project

project = Project.create("tablets.h5")   # an existing file is refused, not replaced
scan = project.add_dataset("scan.eiff", dark="dark.eiff", white="white.eiff")
project.add_target("API content", unit="% w/w")
scan.add_roi("tablet 1", frames=(0, 4), rows=(0, 9), values={"API content": 1.0})
# ... more ROIs, and ROIs marked role="prediction" for the tablets to predict
model = project.fit("API content", recipe=PreprocessingRecipe(snv=True),
                    n_components="auto")
model.metrics["rmsecv"]
model.verdict()                 # is the model fit for use, and why

prediction = model.predict("new_scan.eiff")
prediction.map                  # one value per pixel
prediction.dmodx_map            # distance to the model
prediction.interval_map()       # ± half-width of the 95 % prediction interval

result = model.predict_rois()   # per tablet: mean, SD, interval, RMSEP
result.save_csv("tablets.csv")
```

**In your own program**, for example on a production line, a finished model takes
scans from files or straight from memory:

```python
from enginir import EnginirError, Project

try:
    model = Project.open("model.h5").model()     # the only model of the file
    prediction = model.predict(cube)             # a NumPy array (frames, rows, bands)
except EnginirError as error:
    print(error)                                 # says what is wrong and what to do
```

[engiNIR in your own program](https://enginir.readthedocs.io/en/stable/user_guide/own_program.html)
has a complete example and says what stays the same through 2.x.

**Function mode** uses the readers, preprocessing steps, models and
validation functions directly on arrays, as scikit-learn estimators:

```python
from sklearn.pipeline import make_pipeline
from enginir.io import load_spectra
from enginir.models import PLSRegression
from enginir.preprocessing import SNV
from enginir.validation import cross_validate

X = load_spectra("spectra.csv").X          # (n_samples, n_bands)
# y: target values, samples: one label per spectrum
model = make_pipeline(SNV(), PLSRegression(n_components=4))
cv = cross_validate(model, X, y, cv="logo", groups=samples)   # cv["rmsecv"], cv["y_pred"]
```

## Documentation

The documentation is at <https://enginir.readthedocs.io>. Good places to start:

- [Workflows](https://enginir.readthedocs.io/en/stable/user_guide/workflows.html):
  from a raw scan to a model and a prediction map, in Python
- [Viewer](https://enginir.readthedocs.io/en/stable/user_guide/viewer.html): the same
  in the desktop viewer, with a walkthrough
- [Coming from SIMCA](https://enginir.readthedocs.io/en/stable/user_guide/coming_from_simca.html):
  what has another name, and what is computed differently
- [Project file format](https://enginir.readthedocs.io/en/stable/hdf5_format.html)

Changes are listed in the [changelog](CHANGELOG.md) and the
[releases](https://github.com/TUstudents/engiNIR/releases).

## Development

Clone the repository, then:

```bash
uv sync --all-extras
uv run pytest
uv run ruff check src/enginir tests benchmarks docs/examples
uv run pyright src/enginir
uv run python -m sphinx -W -E -b html docs docs/_build/html
```

Questions and bug reports go to the
[issue tracker](https://github.com/TUstudents/engiNIR/issues).

## Citation

If you use engiNIR in your work, please cite:

> Johannes Poms. (2026). TUstudents/engiNIR: A universal engineering tool for
> near-infrared spectra and hyperspectral imaging. Zenodo.
> https://doi.org/10.5281/zenodo.23235907

## License

engiNIR © 2026 Johannes Poms and contributors, licensed under
[CC BY 4.0](LICENSE).
