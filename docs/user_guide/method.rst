Methods for routine work
========================

A finished model is only part of a routine measurement. The result also depends on the
reference correction, on where the samples lie and on what counts as acceptable. A **method**
writes all of this down in one text file. engiNIR tests it on independent samples, and then runs
it on every new scan in the same way, from a script or the command line. In daily work with the
viewer you do not need one.

The method file
---------------

A method file is a TOML file, which any text editor opens:

.. code-block:: toml

   [method]
   name = "API content in tablets"
   version = "3"
   state = "validated"              # draft, validated or retired
   description = "Trays of 32 tablets, reflectance"

   [model]
   project = "tablets.h5"           # from the folder of this file
   id = "0d6f7a…"                   # model.id in Python, Properties in the viewer

   [scan]
   cameras = ["Kestreleye 1"]       # other cameras are refused

   [reference_correction]
   dark = "references/dark.h5"
   white = "references/white.h5"
   white_frames = [1200, 1700]      # where the white standard lies

   [roi_grid]                       # leave out for one ROI over the whole scan
   rows = 4
   columns = 8
   size = [40, 36]                  # frames, rows
   origin = [15, 20]
   spacing = [10, 10]
   empty = ["D8"]

   [limits.validation]
   rmsep = 0.25                     # in the unit of the target
   bias = 0.10
   samples = 20

   [limits.run]
   outside_pixels = 10              # percent
   outside_rois = 0
   saturated_pixels = 0.1           # percent
   clipped_values = 1               # percent
   white_change = 5                 # percent

Only ``[method]`` and ``[model]`` are required. The model is named by its id, because names can
change and ids do not. An entry that engiNIR does not know is refused, so a misspelled limit
cannot go unnoticed. The state is what you write: engiNIR runs no retired method, but it does not
protect the file. That is the task of your document system.

Test the method
---------------

.. code-block:: bash

   enginir validate api.toml --report validation.html

This predicts the prediction ROIs of the project that have a target value, and compares the
errors with ``[limits.validation]``. ROIs of a sample that is also in the calibration do not count;
they are named. ``--permutations 100`` adds a permutation test to the report.

For classes, set ``balanced_accuracy`` (percent) instead of ``rmsep`` and ``bias``.

Run it
------

.. code-block:: bash

   enginir run api.toml "batch 17.h5" --report "batch 17.html"

The command prints every figure with its limit and writes ``batch 17.h5.result.h5``:

- **Pixels** and **ROIs outside the model**: above the DModX or T² limit;
- **Saturated pixels**: at the largest count of the detector in at least one band;
- **Values clipped by the reference correction**: brighter than white or darker than dark;
- **Change of the white reference**: against the references of the calibration, which shows a
  dirty standard or an aging lamp. It needs dark and white references in both.

A limit that is not met does not hide the values: the result has them all and is marked "limits
not met". A limit that cannot be checked counts as not met, with the reason. The exit code tells
a calling program the outcome: 0 when every limit is met (or none is set), 2 when one is not, 1
for an error.

The result file is a project of its own: the model, the scan's ROIs with their pixels, the map,
and the method as it was used. Open it in the viewer like any project; the Checks tab shows its
status. An existing result is never replaced.

From Python
-----------

.. literalinclude:: ../examples/method_workflow.py
   :language: python

It prints ``limits met`` for the test, then the status and the content of each tablet::

   limits met
   limits met [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]

``validation.checks`` and ``result.checks`` hold the figures and limits, and
``Project.open(result.path).result`` what the result file stores. See :doc:`/api/method`.

Reports
-------

A report is one HTML file with its pictures inside. It opens in a browser, which prints it to
PDF. **Model > Model Report...** in the viewer, or ``model.report("model.html")``, writes that
of a model: verdict and checks, data and references, settings, validation, evidence, plots,
versions, ids and the changes with a reason. The reports of ``validate`` and ``run`` add their
figures and limits.
