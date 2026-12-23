<p align="center">
  <img src="https://raw.githubusercontent.com/TUstudents/engiNIR/main/docs/_static/enginir_icon.png" alt="engiNIR" width="96">
</p>

# engiNIR

[![CI](https://github.com/TUstudents/engiNIR/actions/workflows/ci.yml/badge.svg)](https://github.com/TUstudents/engiNIR/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23235907.svg)](https://doi.org/10.5281/zenodo.23235907)
[![Documentation](https://app.readthedocs.org/projects/enginir/badge/?version=stable)](https://enginir.readthedocs.io/en/stable/)
[![PyPI](https://img.shields.io/pypi/v/enginir)](https://pypi.org/project/enginir/)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FTUstudents%2FengiNIR%2Fmain%2Fpyproject.toml)](https://pypi.org/project/enginir/)

engiNIR turns near-infrared spectra and hyperspectral images into calibration
models, and shows what they predict for every pixel and every sample.
It is made for pharmaceutical process analytics, for example the drug content of
tablets on a tray. Use it as a desktop program or as a Python library.

<p align="center">
  <img src="https://raw.githubusercontent.com/TUstudents/engiNIR/main/docs/_static/screens/readme_model.png" alt="The engiNIR viewer on the Model step: predicted against target values, residuals, scores, the fit summary with its verdict, and the Fit settings">
</p>

## Install

**Windows:** paste this line into PowerShell, then start *engiNIR Viewer* from the
Start menu.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/TUstudents/engiNIR/releases/latest/download/install-enginir-for-windows.ps1 | iex"
```

**macOS and Linux:** with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install --python 3.13 enginir
enginir-viewer
```

**As a Python library:** `pip install enginir`, with Python 3.12 to 3.14.

New here? Choose **Open Example Project** on the welcome screen: a small tablet study
with finished models to explore.

## How it works

1. **Data:** open your scans and correct them with dark and white references.
2. **ROIs:** mark the samples on the image.
3. **Values:** enter what the laboratory measured.
4. **Model:** fit a model. engiNIR tests it on ROIs held out of the fit and tells you
   whether it is fit for use.
5. **Predict:** apply it to new scans, as a map and per sample.

At every step engiNIR says what is still missing. It reads EVK EIFF, ENVI, HDF5,
CSV/Excel, SPC, SPA and JCAMP-DX files, and fits PLS, PCR, O-PLS, PLS-DA and PCA models.

## What you can rely on

- **Honest validation.** Models are tested on whole ROIs, never on pixels next to ones
  they already know.
- **Clear limits.** Every predicted pixel says whether the model knows such spectra, and
  how precise the value is.
- **Traceable work.** One project file holds the ROIs with their spectra, the models and an
  audit trail of the changes.

engiNIR supports work under ICH, USP and FDA guidelines; it does not make a method
compliant by itself.
[What it covers and what it does not](https://enginir.readthedocs.io/en/stable/user_guide/regulatory.html).

## Use it as a Python library

```python
from enginir import PreprocessingRecipe, Project

project = Project.create("tablets.h5")
scan = project.add_dataset("scan.eiff", dark="dark.eiff", white="white.eiff")
project.add_target("API content", unit="% w/w")
scan.add_roi("tablet 1", frames=(0, 4), rows=(0, 9), values={"API content": 1.0})
# ... more tablets

model = project.fit("API content", recipe=PreprocessingRecipe(snv=True), n_components="auto")
prediction = model.predict("new_scan.eiff")
prediction.map          # one value per pixel
```

The project opens in the viewer, too.

## Read more

- [Viewer guide](https://enginir.readthedocs.io/en/stable/user_guide/viewer.html), with a
  walkthrough
- [Python guide](https://enginir.readthedocs.io/en/stable/user_guide/workflows.html), and
  [engiNIR in your own program](https://enginir.readthedocs.io/en/stable/user_guide/own_program.html)
- [Coming from SIMCA](https://enginir.readthedocs.io/en/stable/user_guide/coming_from_simca.html)
- [All documentation](https://enginir.readthedocs.io) and the [changelog](https://github.com/TUstudents/engiNIR/blob/main/CHANGELOG.md),
  also for the step from engiNIR 1 to 2

Questions and problems: [issue tracker](https://github.com/TUstudents/engiNIR/issues).
To work on engiNIR itself, see
[Install from source](https://enginir.readthedocs.io/en/stable/user_guide/installation.html#install-from-source).

## Citation

> Johannes Poms. (2026). TUstudents/engiNIR: A universal engineering tool for
> near-infrared spectra and hyperspectral imaging. Zenodo.
> https://doi.org/10.5281/zenodo.23235907

## License

engiNIR © 2026 Johannes Poms and contributors, licensed under
[CC BY 4.0](https://github.com/TUstudents/engiNIR/blob/main/LICENSE).
