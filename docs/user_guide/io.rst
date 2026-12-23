Loading and saving spectra
==========================

The :mod:`enginir.io` module provides readers and writers for common NIR
spectral data formats.  The high-level entry point is :func:`~enginir.io.load_spectra`,
which auto-detects the format from the file extension.

Return type
-----------

All loaders return a :class:`~enginir.io.SpectralData` named tuple::

   X, wavelengths, meta = load_spectra("data.csv")   # tuple unpacking
   data = load_spectra("data.csv")
   data.X            # spectral matrix
   data.wavelengths  # spectral axis, in the unit meta["x_units"]
   data.meta         # format-specific metadata dict

For point spectra ``X`` has shape ``(n_samples, n_wavelengths)``.
For image formats ``X`` has shape ``(lines, samples, n_wavelengths)`` (ENVI) or
``(n_frames, height, n_wavelengths)`` (EIFF, HDF5): see :ref:`image-cubes`.

``load_spectra`` returns the axis in the file's unit: nm for the imaging
formats, often wavenumbers (``meta["x_units"] == "cm-1"``) for JCAMP-DX, SPA
and SPC files. A project keeps the axis as the file gives it, with its unit
(:class:`enginir.io.SpectralAxis`): a file in cm⁻¹ is stored, plotted and exported in
cm⁻¹, and the band ranges of its models are in cm⁻¹. Only micrometers become nm. A scan
in nm fits a model in cm⁻¹ when both have the same bands, and the other way round.
Projects converted from engiNIR 1 keep the nm that engiNIR 1 stored; to work in cm⁻¹,
add the files to a new project.

The writers keep the unit. ``save_hdf5`` and ``save_envi`` take it from the
``meta["x_units"]`` you pass (nm without it), ``save_csv`` from ``x_units=``. An
axis you converted yourself needs its new unit there::

   save_hdf5("copy.h5", data.X, data.wavelengths, data.meta)
   save_csv("copy.csv", data.X, data.wavelengths, x_units=data.meta["x_units"])

A CSV file names a unit other than nm in a text column ``x_units`` before the
spectra; ENVI has no name for some units (a Raman shift) and says ``Unknown``.
HDF5 files saved before engiNIR 1.9.7 do not say their unit and are read as nm,
with a warning when their metadata name another one.

Auto-detection
--------------

.. code-block:: python

   from enginir.io import load_spectra

   X, wl, meta = load_spectra("sample.csv")     # CSV / Excel
   X, wl, meta = load_spectra("sample.spc")     # Galactic SPC
   X, wl, meta = load_spectra("sample.eiff")    # EVK EIFF hyperspectral
   X, wl, meta = load_spectra("sample.hdr")     # ENVI image cube

Supported extensions:

=============================  =========================
Extension                      Format
=============================  =========================
``.csv``                       CSV (wavelengths as column headers)
``.xlsx``                      Excel
``.spc``                       Galactic / Thermo SPC
``.spa``                       Thermo SPA
``.dx``, ``.jdx``              JCAMP-DX
``.hdr``, ``.img``, ``.dat``,  ENVI image cube
``.raw``, ``.bil``, ``.bsq``,
``.bip``
``.h5``, ``.hdf5``             HDF5
``.eiff``                      EVK HELIOS hyperspectral
=============================  =========================

CSV / Excel
-----------

The expected layout has wavelength values as column headers::

   sample_id | 1000.0 | 1002.0 | ... | 2500.0
   sample_1  |  0.42  |  0.41  | ... |  0.38

Text columns between ``sample_id`` and the spectra (e.g. ``roi_name`` and
``data_file`` in the viewer's ROI export) are read into
``meta["sample_columns"]``; ``save_csv(..., columns={...})`` writes them.

.. code-block:: python

   from enginir.io import load_csv, save_csv

   X, wl, meta = load_csv("spectra.csv")
   print(meta["sample_names"])   # list of row identifiers

   # round-trip
   save_csv("out.csv", X, wl, sample_names=meta["sample_names"])

A CSV file may separate its cells with commas, semicolons or tabs and write
decimals with a point or a comma, as Excel does in many countries: the reading
that gives the most spectral columns is taken and kept in ``meta["delimiter"]``
and ``meta["decimal"]``. ``delimiter=`` and ``decimal=`` name another one.
Columns that are not spectra belong before the first wavelength. Thousands
separators are not read::

   X, wl, meta = load_csv("export.csv", delimiter=";", decimal=",")

For Excel, pass ``sheet_name`` to select the worksheet::

   X, wl, meta = load_csv("spectra.xlsx", sheet_name="Cal set")

.. _image-cubes:

Hyperspectral image cubes
-------------------------

Image loaders (ENVI, EIFF, HDF5) return a 3-D array with the spectral axis
last: ``(n_frames, height, n_bands)`` for the push-broom formats and
``(lines, samples, bands)`` for ENVI. Use :func:`~enginir.utils.flatten_cube` to
get one spectrum per pixel for preprocessing and models, and
:func:`~enginir.utils.unflatten_cube` to restore the spatial layout:

.. code-block:: python

   from enginir.io import load_spectra
   from enginir.preprocessing import SNV
   from enginir.utils import flatten_cube, unflatten_cube

   cube, wl, meta = load_spectra("scan.eiff")    # (n_frames, height, n_bands), uint16
   X_2d, spatial_shape = flatten_cube(cube)      # (n_frames * height, n_bands), a view
   X_snv = SNV().fit_transform(X_2d)             # float32 working copy
   cube_snv = unflatten_cube(X_snv, spatial_shape)

Imaging readers keep the stored dtype (EIFF gives raw ``uint16`` counts) and
read big-endian ENVI files into native byte order; ENVI cubes are read with a
single copy of the data. :func:`~enginir.io.save_envi` writes
band-interleaved-by-pixel (BIP) files, which matches the in-memory layout and
needs no copy. Point-spectrum readers (CSV, SPC, SPA, JCAMP-DX) return
``float64``.

The pixels of an ENVI file are never rescaled. For an integer file with a
``reflectance scale factor`` in its header, a project uses the detector levels
0 and that factor, which give the reflectance; other levels can be given. A
floating-point file with such a factor is refused by a project: divide its
values first. Pixels whose every band holds the header's ``data ignore value``
have no data: they get no prediction, as NaN pixels, and a calibration ROI
cannot contain them. ``data gain values``, ``data offset values`` and ``bbl`` are
kept in ``meta`` but not applied.

An ENVI header's ``wavelength units`` in nanometers, micrometers, millimeters,
centimeters, meters or angstroms is converted to nm; ``Index`` gives band
numbers (``meta["x_units"] == "band_index"``), as a file without wavelengths;
``Wavenumber`` keeps its values as ``"cm-1"``; any other unit (``GHz``,
``Unknown``) keeps them with a warning (``"unknown"``). An EIFF header counts its frames in 16 bits: a scan of
more than 65 535 frames is refused when it is read to its end, rather than
read short.

Raw HDF5 spectral cubes
-----------------------

``load_spectra()`` opens ``.h5`` / ``.hdf5`` files as raw spectral data unless
the file is an engiNIR project. The default raw reader accepts either a
root ``/spectra`` dataset or the KESTRELEYE raw-HDF5 profile with a root
``/data`` dataset. KESTRELEYE files record
``hdf5_schema="kestreleye_raw_hdf5"`` and support Blosc-compressed datasets via
the ``hdf5plugin`` dependency. If no ``/wavelengths`` dataset exists, band
indices are used as wavelengths and ``meta["x_units"]`` is ``"band_index"``. KESTRELEYE cube shape is interpreted as
``(track, cross_track, bands)``. The track length varies by acquisition, and
cross-track pixels or band count may vary with camera setup; enginir reads
those dimensions from the file. Other vendor HDF5 schemas are not covered by
this profile and should be added explicitly when needed.

HDF5 project files
------------------

A project file (HDF5, format ``enginir-2.0``) records a whole analysis:

- project metadata and schema version
- dataset references
- dataset-owned reference correction records
- calibration ROIs
- target definitions and assignments
- preprocessing recipes
- input contracts
- calibration sets
- models
- prediction runs
- the audit trail

See :doc:`/hdf5_format` for the schema overview and object layout.

Writing the objects one by one
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`enginir.Project` is the normal way to write a project (:doc:`workflows`). The
writers below it take plain dicts, for tools that keep their own bookkeeping:

.. code-block:: python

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
           "created_at": "2026-04-02T10:00:00+00:00",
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

Loading everything back:

.. code-block:: python

   from enginir.io import load_project_store, load_prediction_run_artifact_refs

   store = load_project_store("project.h5")

   # Prediction-run outputs stay disk-backed until explicitly requested.
   pred_refs = load_prediction_run_artifact_refs("project.h5", "prediction_run_1")

``load_project_store()`` reads metadata only by default: ROI spectra and
model or prediction arrays stay on disk unless you pass
``include_roi_spectra=True`` or ``include_artifact_arrays=True``.

``load_project_store()`` is the raw reader: it checks the file structure and
decodes values. To work with a project, open it with :class:`enginir.Project`,
which validates every object and every reference and gives you datasets,
ROIs, targets, models and predictions by name or by id (see
:doc:`workflows`, Names and ids):

.. code-block:: python

   from enginir import Project

   project = Project.open("project.h5")
   model = project.model("PLS 2 LV, SNV")
   model.metrics["rmsecv"]

   prediction = model.predict("prediction_scan.eiff",
                              dark="dark.eiff", white="white.eiff")
   prediction.map            # (frames, height), in memory
   prediction.dmodx_map      # distance to the model per pixel (DModXPS)
   prediction.diagnostics    # 0.95 limits and the share of pixels above them
   prediction.interval_map(0.95)   # ± half-width of each pixel's prediction interval

``predict`` resolves the scan's reference correction in the model's signal unit (a
registered scan reuses its stored one) and checks that the scan can produce
what the model was trained on (instrument format, number of bands,
reference correction and signal unit) before the data are read. Wavelength values
never block a prediction, but when the scan and the model both have a real
wavelength axis and they differ (beyond the input contract's
``wavelength_tolerance_nm``, by default any difference), the prediction logs
a warning with the largest difference and records it in
``prediction.provenance["wavelength_warning"]``. A prediction is an application of the model,
not part of the reference correction: nothing is written to the project. Its
provenance (model, dataset with size and modification time, reference correction,
time, the summary) is on ``prediction.provenance`` and in the log;
``checksum=True`` adds the SHA-256 of the dataset. Models with ``MSC``
or ``EMSC`` store their fitted preprocessing state; prediction restores it
without fitting on the new data.

When using the low-level prediction functions, pass the recipe and recipe
id of the saved model's calibration set. A different recipe, or a reference
correction belonging to another dataset, raises ``ValueError`` before the
scan's pixels are predicted.

Storing a prediction in the project is a low-level operation for scripts
(``enginir.prediction.predict_with_model(..., persist_artifacts=True)``
after writing the scan's dataset and reference correction); such runs are listed in
``project.predictions``.

See :doc:`workflows` for the complete workflow from a raw scan to a
prediction map.

The typed project-domain objects live in :mod:`enginir.project`. Hydration
turns the raw store into validated objects and checks all references between
them:

.. code-block:: python

   from enginir.io import load_project_store
   from enginir.project import hydrate_project_store

   workspace = hydrate_project_store(load_project_store("project.h5"))
   roi = workspace.rois["roi_1"]
   reference_correction = workspace.reference_corrections[roi.reference_correction_id]
   spectra = roi.load_spectra("project.h5")   # (n_pixels, n_bands), read on demand

Invalid stored values raise a :class:`ValueError` that names the object's
location in the file (for example ``/rois/roi_1``).

The services below :class:`~enginir.Project` live in :mod:`enginir.modeling`
and :mod:`enginir.prediction`; see :doc:`/api/modeling` and
:doc:`/api/prediction`.

Projects from engiNIR 1
~~~~~~~~~~~~~~~~~~~~~~~

engiNIR 2 reads only its own format, ``enginir-2.0``. The viewer offers to convert a project of
engiNIR 1 when you open it. In a script such a project is refused, and the message names the
command that converts it into a new file:

.. code-block:: bash

   enginir-migrate "tablets.h5" "tablets (enginir-2.0).h5"

or, from Python, :func:`enginir.io.migrate_project`. This works for projects of engiNIR 1.5.1 to
1.10. The conversion writes the project in the new layout (:doc:`/hdf5_format` lists what is
stored differently) and begins the audit trail with an entry that says so. The file is usually
smaller afterwards. Every dataset, ROI, value,
model and id is kept, and the converted model predicts exactly as before.
engiNIR 1 cannot open the new file. The original file is never changed. Keep the new file in the same folder,
so that its data files are found next to it.

Projects written before engiNIR 1.5 cannot be converted; create them again.
