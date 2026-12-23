engiNIR
=======

engiNIR turns near-infrared spectra and hyperspectral images into validated
calibration models and property predictions, with every step recorded. It is
built for pharmaceutical process analytics. This is the documentation of
engiNIR |release|.

- **Data:** EVK EIFF, ENVI, HDF5, CSV/Excel, SPC, SPA and JCAMP-DX. Raw counts are corrected
  with dark and white references or detector levels.
- **Models:** PLS, PCR and O-PLS for numbers, PLS-DA for classes, and PCA, with
  Savitzky-Golay, SNV, MSC, EMSC, detrending, AsLS baseline correction and band
  selection. They are cross-validated by region of interest (ROI), and a rule can choose
  the number of components.
- **Predictions** of spectra and whole images, with the distance to the model and a
  prediction interval for every pixel, and results per tablet.
- **Records:** one project file with an audit trail, reports, and method files for routine
  work.

The desktop viewer ``enginir-viewer`` runs the whole workflow interactively
(:doc:`user_guide/viewer`).

Where to start
--------------

.. list-table::
   :widths: 45 55

   * - I want to install the viewer
     - :doc:`user_guide/installation`
   * - I want to work in the viewer
     - :doc:`user_guide/viewer`, with a walkthrough
   * - I want to write scripts
     - :doc:`user_guide/workflows`: from a raw scan to a prediction map
   * - I want to use a model inside another program
     - :doc:`user_guide/own_program`
   * - I want to run the same measurement every day
     - :doc:`user_guide/method`
   * - I know SIMCA
     - :doc:`user_guide/coming_from_simca`
   * - I want to understand my model
     - :doc:`user_guide/model_plots`, :doc:`user_guide/fit_specification`,
       :doc:`user_guide/band_selection`
   * - I work under ICH, USP or FDA guidelines
     - :doc:`user_guide/regulatory`
   * - I read project files with another program
     - :doc:`hdf5_format`

Two ways to use the library
---------------------------

**Project mode** records every step in a project file, so each result can be
reproduced and traced to its data (:doc:`user_guide/workflows`):

.. code-block:: python

   from enginir import PreprocessingRecipe, Project

   project = Project.create("tablets.h5")   # an existing file is refused, not replaced
   scan = project.add_dataset("scan.eiff", dark="dark.eiff", white="white.eiff")
   project.add_target("API content", unit="% w/w")
   scan.add_roi("tablet 1", frames=(0, 4), rows=(0, 9), values={"API content": 1.0})
   # ... more ROIs with values
   model = project.fit("API content", recipe=PreprocessingRecipe(snv=True),
                       n_components="auto")
   prediction = model.predict("new_scan.eiff")
   prediction.map, prediction.interval_map()   # values and 95 % intervals per pixel

**Function mode** uses the building blocks directly on arrays, as
scikit-learn estimators:

.. code-block:: python

   from sklearn.pipeline import make_pipeline

   from enginir.io import load_spectra
   from enginir.models import PLSRegression
   from enginir.preprocessing import SNV, SavitzkyGolay
   from enginir.validation import cross_validate, metrics_report

   X, wavelengths, meta = load_spectra("spectra.csv")
   y = ...  # measured target values, one per spectrum

   model = make_pipeline(SavitzkyGolay(window_length=11, polyorder=2, deriv=1),
                         SNV(), PLSRegression(n_components=6))
   cv = cross_validate(model, X, y)
   model.fit(X, y)
   print(metrics_report(y, model.predict(X), y_pred_cv=cv["y_pred"]))

.. toctree::
   :maxdepth: 1
   :caption: Start Here

   user_guide/installation
   user_guide/workflows
   user_guide/coming_from_simca
   user_guide/regulatory
   glossary

.. toctree::
   :maxdepth: 1
   :caption: User Guide

   user_guide/io
   user_guide/preprocessing
   user_guide/models
   user_guide/validation
   user_guide/fit_specification
   user_guide/band_selection
   user_guide/model_plots
   user_guide/visualization
   user_guide/viewer
   user_guide/method
   user_guide/own_program
   user_guide/logging

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   api/workflow
   api/errors
   api/method
   api/io
   api/preprocessing
   api/models
   api/modeling
   api/prediction
   api/project
   api/validation
   api/visualization
   api/viewer
   api/logging
   api/utils

.. toctree::
   :maxdepth: 1
   :caption: Format References

   eiff_format
   spc_format
   hdf5_format

.. toctree::
   :maxdepth: 1
   :caption: Architecture

   viewer_architecture
   workspace_domain_model

Citation
--------

If you use engiNIR in your work, please cite:

   Johannes Poms. (2026). TUstudents/engiNIR: A universal engineering tool for
   near-infrared spectra and hyperspectral imaging. Zenodo.
   https://doi.org/10.5281/zenodo.23235907
