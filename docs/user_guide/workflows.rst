Workflows
=========

engiNIR can be used in two ways. Both use the same readers, preprocessing,
models and validation code; they differ in who keeps track of the analysis.

**Project mode** (:class:`enginir.Project`) records every step in a project
file: datasets with their reference corrections, ROIs with target values, the
preprocessing recipe, the calibration set and the model; predictions of new scans
are returned in memory and logged, not stored. Results are reproducible and
traceable without any bookkeeping code. It is the right choice for images and
calibrations, and it is what the viewer uses.

**Function mode** uses the building blocks directly on arrays, as
scikit-learn estimators, for your own analysis. You decide every step and are
responsible for keeping the analysis reproducible.

Project mode
------------

One call per step:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Step
     - Call
   * - Create or open a project
     - ``Project.create(path)``, ``Project.open(path)``. An existing file is not
       replaced unless you pass ``overwrite=True``
   * - Register a scan with its reference correction
     - ``project.add_dataset(path, dark=..., white=..., unit="Absorbance")``
   * - Define the property to model
     - ``project.add_target("API content", unit="% w/w")``, or with classes
       ``project.add_target("Supplier", classes=["A", "B"])``
   * - Record ROIs with target values
     - ``dataset.add_roi(name, frames=(first, last), rows=(first, last), values={...})``
   * - Make the rows of a table ROIs
     - ``project.add_dataset("tablets.xlsx").add_rois_from_rows(name="Tablet",
       values={"API content": "Assay"})``
   * - Read target values from a table
     - ``found = project.import_values("lab.xlsx")``, look at ``found.changes``,
       ``found.several`` and ``found.unmatched``, then ``found.apply()``
   * - Fit and cross-validate
     - ``project.fit(target, recipe=PreprocessingRecipe(...), model="PLS", n_components=...)``;
       without a target it fits a PCA, for classes a PLS-DA (:doc:`models`)
   * - Review the model
     - ``model.metrics``, ``model.diagnostics``,
       ``model.contributions("tablet 7", of="dmodx")`` (which bands make it
       different), ``project.compare_models(["first", "second"])``,
       ``model.permutation_test()`` (:doc:`validation`), ``model.report("model.html")``
   * - Predict a new scan
     - ``prediction = model.predict(path)``, or an array instead of a path
       (:doc:`own_program`); then ``prediction.map``, ``prediction.dmodx_map``,
       ``prediction.t2_map``, ``prediction.interval_map()`` or
       ``prediction.diagnostics``
   * - Predict tablets (prediction ROIs)
     - ``dataset.add_roi(name, ..., role="prediction")``, then
       ``model.predict_rois()``: per-ROI statistics with the mean's prediction
       interval, RMSEP (per ROI) over ROIs with a value; ``save_csv(path)``
   * - Do the same with every new scan
     - ``enginir run method.toml scan.eiff`` (:doc:`method`)

References need not be separate files. ``dark_frames=(first, last)`` and
``white_frames=(first, last)`` average frames of the same file (a white tile
or shutter-closed frames scanned in the tray). Together with ``dark=`` or
``white=`` they choose frames of that reference file, e.g.
``white="teflon.eiff", white_frames=(1200, 1700)``; a warning
names the frames to use when some do not show the reference in every camera row,
as at the edges of a round standard. ``references_from=path``
reuses the references of another registered scan, so one session needs one
reference set:

.. code-block:: python

   tray1 = project.add_dataset("tray1.eiff", dark_frames=(0, 9), white_frames=(990, 999),
                               name="Tray 1")   # the dataset's name; optional
   tray2 = project.add_dataset("tray2.eiff", references_from="tray1.eiff")

A script can add the same file again: without references or levels the dataset keeps
the ones it has. Other references or levels apply to ROIs drawn afterwards.
``dataset.replace_reference_correction(white="teflon.eiff", white_frames=(1200, 1700),
dark="dark.eiff")`` corrects the dataset together with all its ROIs, as long as no model
uses them.

``project.set_value(roi, target, value)`` sets or replaces a target value;
``value=None`` removes it. The project's audit trail records the old and the new value, and the
reason you give:

.. code-block:: python

   project.set_value("tablet 7", "API content", 4.9, reason="assay repeated")
   with project.because("sheet of 3 March was wrong"):      # one reason for several changes
       project.set_value("tablet 8", "API content", 5.2)
       project.set_role("tablet 9", "excluded")              # kept, but used for nothing
   for entry in project.audit_trail()[-3:]:
       print(entry.at, entry.user, entry.name, entry.field, entry.old, entry.new, entry.reason)

Give a reason when you change a value that a model was fitted with, exclude an ROI, remove one that
a model used, or retire a model. The viewer insists on it; a script gets a warning in the log.

ROIs marked ``role="prediction"`` (or ``project.set_role(roi, "prediction")``)
are samples to predict: they never enter a fit, even with a value. A model
predicts them from the project file alone, each ROI with its own reference correction:

.. code-block:: python

   tray = project.add_dataset("production_tray.eiff", black_level=128, white_level=3500)
   for i, (first, last) in enumerate([(170, 349), (564, 743), (958, 1137)]):
       tray.add_roi(f"tablet{i + 1}", frames=(first, last), rows=(70, 179), role="prediction")
   result = model.predict_rois(exclude_dmodx=0.99)   # leave glare and substrate out
   for row in result.rois:
       print(row.name, row.mean, row.interval, row.n_removed)
   result.rmsep, result.bias, result.n_reference      # over ROIs with a value

``exclude_dmodx`` defaults to the model's own fit specification;
``model.roi_prediction()`` returns the pixel predictions, whose
:meth:`~enginir.prediction.RoiPrediction.statistics` give the
results for another exclusion without predicting again. ``result.save_csv(path)`` writes the
table, ``result.rows()`` gives it to pandas. ``model.predict(path)``
of a registered dataset uses the file's own reference correction. An already
corrected (floating-point) file that is not registered is taken to hold what
the model's calibration files held; ``model.predict(path, unit="Reflectance")``
says it, and a model of files in different units asks for it. A model works in
the unit of its data unless ``project.fit(..., unit="Absorbance")`` (or
``"Reflectance"``) chooses another, as the viewer's Fit settings do.

A tray of samples becomes one ROI per cell with :func:`~enginir.roi_grid`
and ``dataset.add_rois``, all stored or none:

.. code-block:: python

   from enginir import roi_grid

   # 4 x 8 wells: ROIs of 40 x 36 pixels, 10 pixels apart, the first at frame 15, row 20
   cells = roi_grid(n_rows=4, n_columns=8, size=(40, 36), origin=(15, 20),
                    spacing=(10, 10), skip=[(3, 7)],
                    name_pattern="{file}-{row}{column:02d}", file="tray1")
   tray1.add_rois(cells)

**Scans that are never registered**, e.g. one layer of a print job on a
production line, are predicted per tablet with a layout: the same cells,
applied to the scan's prediction. The statistics are those of
``model.predict_rois``, computed by the same function:

.. code-block:: python

   from enginir import roi_grid

   layout = roi_grid(n_rows=4, n_columns=8, size=(40, 36), origin=(15, 20),
                     spacing=(10, 10))
   prediction = model.predict("layer_017/stream_hsi.h5", black_level=128, white_level=3100)
   for row in prediction.roi_statistics(layout).rois:   # one row per cell, by name
       print(row.name, row.mean, row.sd, row.outside_model, row.n_removed)

``model.predict`` takes the reference choices of ``project.add_dataset``:
``dark``/``white`` files, ``dark_frames``/``white_frames`` of the scan, or
``black_level``/``white_level`` (levels exclude references). A new scan that
stores band numbers only is given the model's wavelength axis when the band
counts match. ``prediction.roi_prediction(layout)`` returns the pixel
predictions. ``prediction.excluded_pixels()`` is the image of the pixels the
statistics leave out (the same argument as ``exclude_dmodx``), for showing
or recording what a cell's value is made of.

A setup is checked before the scans arrive: ``model.check_input(path, ...)``
takes the parameters of ``model.predict`` and returns why the file would be
refused, or ``None``, reading the file's header but not its pixels. The
layout is drawn on the scan read with the model's binning, so its cells are
the prediction map's pixels:

.. code-block:: python

   from enginir import read_frames, read_header

   problem = model.check_input("layer_001/stream_hsi.h5", black_level=128, white_level=3100)
   k = model.input_contract.binning        # band count, axis, unit, binning of the model
   header = read_header("layer_001/stream_hsi.h5", binning=k)
   image = read_frames("layer_001/stream_hsi.h5", 0, header.cube_shape[0] - 1, binning=k)

``model.id`` is the model's stable id; its name is a label that can change.

To hand one model to a line without the whole project,
:meth:`~enginir.Project.copy_model` copies it with what it was made from into
another project file, keeping its id:

.. code-block:: python

   line_model = project.copy_model("PLS 3 LV, SNV", "line/model.h5", rois=False)

``rois=False`` leaves out the calibration ROIs and their pixels: the copy
predicts exactly as the original, but cannot be refitted there. With the ROIs
(the default) it keeps its whole provenance.

``model.calibration_orientation`` tells how the model's calibration datasets
are shown, ``(flip_frames, flip_rows)``, when they all agree (``None`` when they
differ), also in a copy without ROIs: the orientation in which a new scan to
predict with the model starts, as the viewer's Predict starts one.

To check a layout by eye, :func:`~enginir.false_color_image` gives the
viewer's false-color image of a scan (three raw bands, read in blocks of
frames; for a file without wavelengths its axis, ``wavelengths=``, e.g. a
wavelength table, or the three ``bands=``), on which the viewer's
canvas draws the cells (:doc:`viewer`, From Python).

A file that stores no wavelengths, only band numbers (a Kestreleye
``stream_hsi.h5``), gets them from a wavelength table:

.. code-block:: python

   from enginir.io import wavelength_tables
   print([table.name for table in wavelength_tables(176)])   # ['Kestreleye 176 bands']
   scan = project.add_dataset("stream_hsi.h5", wavelength_table="Kestreleye 176 bands")

The table's values are copied into the project. A dataset added with band
numbers gets them later, together with its ROIs, with
``dataset.set_wavelengths("Kestreleye 176 bands")``; models fitted before keep
their band numbers and predict as before. Your own tables are CSV files
(``band,wavelength_nm`` with a ``# name: ...`` line) in
``~/.enginir/wavelength_tables/``.

A scan can be **binned**: ``binning=2`` (3 or 4) averages 2 × 2 blocks of
frames and rows on every read, before the reference correction; ROIs,
references and models then use the binned pixels, and counts stay counts.

.. code-block:: python

   scan = project.add_dataset("tray.h5", binning=2, dark_frames=(0, 1),
                              white_frames=(78, 79))   # frames of the file as stored

A file has one binning in a project. A model fitted on binned data bins a new
scan the same way when it predicts it (``model.predict(path)``); a scan
registered with another binning is refused.

How a scan is **shown** is a separate, display-only setting: ``flip_frames``
runs its frames right to left, ``flip_rows`` its rows bottom to top, so the
viewer's image looks as the tray does to the operator. Every array, ROI bound
and CSV stays in recorded order. An ROI grid can name its cells the same way,
so ``A01`` is the top-left sample as shown:

.. code-block:: python

   scan = project.add_dataset("tray.h5", flip_frames=True)     # or later:
   scan.set_orientation(flip_frames=True, flip_rows=False)
   scan.set_pixel_size(frame_mm=0.055, row_mm=0.2)   # images in mm and true proportions
   cells = roi_grid(n_rows=4, n_columns=5, size=(60, 40), origin=(20, 10),
                    flip_frames=scan.flip_frames, flip_rows=scan.flip_rows)

A map drawn with :func:`~enginir.visualization.plot_image_map` takes the same
flags (with the map as ``(rows, frames)``, e.g. ``prediction.map.T``).

A scan that was moved or renamed is pointed at its new place with
``dataset.locate(new_path)``. The file is accepted only if it is the same
scan (format, shape, wavelengths, and the stored pixels of every ROI);
otherwise nothing changes:

.. code-block:: python

   project.dataset("tray1.eiff").locate("archive/2026-11/tray1.eiff")

A project also moves between computers and platforms without ``locate``.
The data file of a dataset is looked for, in this order, next to the
project (its path relative to the project file, stored with the dataset),
at its stored path, and through the drive mapping between Windows and WSL
(``Z:\data\x.h5`` is ``/mnt/z/data/x.h5`` and the other way round; the WSL
mount root is read from ``/etc/wsl.conf``). A file found anywhere but at its
stored path must be the same scan (format, shape, wavelengths and the pixels
of the smallest ROI). Finding a file never changes the project:

.. code-block:: python

   project = Project.open("Z:/projects/demo.h5")   # written on Linux under /mnt/z
   found = project.find_data_file(dataset_id)   # e.g. "via drive Z:" or "next to the project"
   print(found.path, found.how)

Reference corrections, calibration sets, input contracts and provenance are created for you,
reused when identical, and validated before anything is written. Cross-
validation keeps the pixels of one ROI together; metrics are per ROI.
Prediction is refused before it starts when a scan cannot produce the model's
signal (instrument format, number of bands, reference correction, signal unit).

The script below runs the whole workflow on a synthetic scan of eight
tablets:

.. literalinclude:: ../examples/project_workflow.py
   :language: python

It prints the cross-validated model and the mean prediction of each tablet,
which follows the true contents 1 to 9::

   Model('PLS 2 LV, SNV', rmsecv=0.612, r2=0.945, bias=0.0838)
   [1.7 2.7 3.7 4.4 5.4 6.3 7.4 8.4]

``project.fit`` validates with 7 round-robin folds over the ROIs (``cv=5``
for five, ``cv="logo"`` to leave one ROI out), centers the spectra and
scales the target values to unit variance. ``fit_spec`` controls the
rest, and is stored with the model so that ``model.refit()`` repeats it:
holding out the ROIs of one sample together, drawing the same number of
pixels from every ROI, and leaving out outlying pixels by DModX. See
:doc:`fit_specification`, which also compares the numbers with SIMCA 18:

.. code-block:: python

   model = project.fit("API content", recipe=PreprocessingRecipe(snv=True),
                       n_components=2, fit_spec={"pixels": {"per_roi": 40, "seed": 1}})
   model.record.fit_specification      # FitSpec(fold_rule='round_robin', ...)

Reopen the project later with ``Project.open("tablets.h5")``; datasets are
available by path and ROIs, targets and models by name, e.g.
``project.model("PLS 2 LV, SNV").diagnostics``. A project with one model needs no name:
``project.model()``.

The layers below :class:`~enginir.Project` (:mod:`enginir.project`,
:mod:`enginir.modeling`, :mod:`enginir.prediction`, :mod:`enginir.io.project_store`) remain
available for advanced use. How to use engiNIR inside another program, and what stays the same
through 2.x, is in :doc:`own_program`. The project file layout is in :doc:`/hdf5_format`, the objects
and their rules in :doc:`/workspace_domain_model`.

.. _prediction-intervals:

Prediction intervals
--------------------

A prediction ŷ comes with an interval ŷ ± q · s · √(1 + h) that says how
precise it is: the leverage formula of ASTM E1655 and ISO 12099, for PLS, PCR and
O-PLS models. *s* is the model's fit error (RMSEE (per ROI)), *q* the
Student t quantile with R − A − 1 degrees of freedom (R calibration ROIs, A
components) and *h* the leverage, which grows with the distance of the
spectrum from the center of the calibration data. Nothing is stored; the
interval is computed on demand.

- **Pixels** (``prediction.interval_map(level)``): s is the RMSEE (per pixel)
  and h = 1/R + T²PS / (R − 1). The leverage counts the ROIs, not the
  pixels, as the samples: the target values, and with them what the model
  has learnt, come from the R ROIs. Counting the pixels would make the
  leverage vanish (with 400 000 pixels every pixel gets the same interval).
  This departs from the letter of the standards, which assume independent
  samples.
- **ROI means** (``model.predict_rois()``, ``row.interval``): s is the
  RMSEE (per ROI) and the leverage compares the ROI's mean scores with the
  calibration ROIs' (``roi_scores``). It follows the pixel exclusion, like the
  mean.
- **Outside the model there is no interval** (NaN): a pixel above DCrit or
  T²Crit (0.95), or an ROI mean beyond the ROI-level T² limit. The formula
  assumes the spectrum resembles the calibration spectra; beyond the limits a
  number would mislead.

RMSEE (per ROI) is a fit error, so the fit checks the interval on its own
cross-validation: ``model.metrics["interval_coverage_roi"]`` and
``["interval_coverage_pixel"]`` are the shares of held-out predictions that
fall inside their 0.95 intervals. Well below 0.95 means the interval is too
narrow for new data. SIMCA's prediction intervals (YPredPS confidence
intervals) are computed by jack-knifing and are a different number.

Names and ids
-------------

Names are labels: they can change, and a project made in the viewer may
repeat them (ROIs from scans that share a file name). Addressing by name is a
convenience; a name that several objects share is an error listing their ids,
never a guess. Every object has a stable id, and scripts that must give the
same result later use the objects or their ids:

.. code-block:: python

   roi = project.roi(roi_id="6f2c…")              # or project.roi("tray03-B04")
   api = project.target(target_id="91ab…")
   project.set_value(roi, api, 4.2)               # objects instead of names
   model = project.fit(api, n_components=3)
   same = project.model(model_id=model.id)

A stored model can be fitted again on exactly its own data: ``model.refit()``
uses its calibration set (the ROI ids), preprocessing, signal, model settings and
validation, not the ROIs that have values today, and stores the result as a
new model. Unchanged data give the same metrics; changed target values and
differing metrics are reported in the log:

.. code-block:: python

   again = project.model(model_id=model.id).refit()
   again.metrics["rmsecv"] == model.metrics["rmsecv"]   # True for unchanged data

A model is renamed with ``model.rename("Tablets v2")`` and retired with
``model.retire("superseded by v3")``: a retired model stays in the project as
a record (``project.retired_models``), with its metrics and predictive core,
but predicts nothing and loses its per-pixel diagnostics; ``refit()`` gives it
again as a new model. ``project.remove_dataset(path)`` removes a dataset
that no ROI, calibration set or stored prediction refers to (the data file is
not touched), and ``project.compact()`` rewrites the project file without the
space such deletions leave (HDF5 never shrinks a file by itself):

.. code-block:: python

   old = project.models["PLS 2 LV, SNV"]
   old.retire("superseded by the 3-LV model")
   before, after = project.compact()   # file sizes in bytes

``project.rois``, ``project.targets`` and ``project.models`` (active models) are keyed by
name and refuse repeated names; ``project.workspace`` holds every collection
keyed by id. Functions that create objects by name (``add_roi``,
``add_rois``, ``add_target``, ``fit(name=...)``) refuse a name that exists, so
a script finds what it made.

Function mode
-------------

The readers in :mod:`enginir.io` return arrays; the transformers in
:mod:`enginir.preprocessing` and the models in :mod:`enginir.models` follow
the scikit-learn API; :mod:`enginir.validation` has cross-validation, figures
of merit and distance statistics, and :mod:`enginir.visualization` the plots.

.. code-block:: python

   import numpy as np
   from sklearn.pipeline import make_pipeline

   from enginir.io import load_eiff
   from enginir.models import PLSRegression
   from enginir.preprocessing import EMSC, SNV
   from enginir.validation import cross_validate, metrics_report
   from enginir.visualization import plot_prediction

   cube = load_eiff("scan.eiff").X                       # (frames, height, bands), raw counts
   absorbance = -np.log10(np.clip((cube - 128.0) / (3500.0 - 128.0), 1e-6, 1.0))
   X = absorbance[:40].reshape(-1, cube.shape[-1])       # the pixels of 8 samples, 5 frames each
   y = np.repeat(reference_values, 5 * cube.shape[1])   # one lab value per sample
   samples = np.repeat(np.arange(8), 5 * cube.shape[1])

   model = make_pipeline(EMSC(order=0), SNV(), PLSRegression(n_components=4))
   cv = cross_validate(model, X, y, cv="logo", groups=samples)   # leave one sample out
   model.fit(X, y)
   print(metrics_report(y, model.predict(X), y_pred_cv=cv["y_pred"]))
   plot_prediction(y, cv["y_pred"], units="% w/w")

Fitted steps such as MSC and EMSC belong inside the pipeline, so that
cross-validation fits them on the calibration folds only. Group the
cross-validation by sample, as above: pixels of one sample are not
independent, and splitting them across folds overstates the model.
