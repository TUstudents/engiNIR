engiNIR in your own program
===========================

A program that predicts on a production line, a status window or a service needs little of
engiNIR: a model, a scan and the results. This page shows that part, and what you can rely on.

.. code-block:: bash

   pip install "enginir>=2.0,<3"     # Python 3.12, 3.13 or 3.14

Predicting needs no window system: ``import enginir`` never loads Qt.

A complete example
------------------

The model comes from the laboratory as one small file, made with
:meth:`~enginir.Project.copy_model`. The program opens it, checks that a scan fits, predicts it
and judges every tablet. It keeps the maps and the model's limits, so the results can be computed
again later at another exclusion:

.. literalinclude:: ../examples/own_program.py
   :language: python
   :start-after: # --- the program ---

It prints::

   T1: 5.0 % w/w, outside the model: False
   T2: 5.0 % w/w, outside the model: False
   T3: 5.0 % w/w, outside the model: False
   At 0.90, 57 pixels are left out

Files and data in memory
------------------------

:meth:`Model.predict <enginir.Model.predict>` and :meth:`Model.check_input
<enginir.Model.check_input>` take a file path, a NumPy array or :class:`~enginir.io.SpectralData`,
and give the same numbers for the same data:

.. code-block:: python

   model.predict("layer_017/stream_hsi.h5", black_level=128, white_level=3100)
   model.predict(cube, dark=dark_frames, white=white_frames)   # (frames, rows, bands), counts
   model.predict(spectra)                                      # (n, bands)
   model.predict(spectrum)                                     # one spectrum, (bands,)

- Integers are raw counts; floating-point values are already corrected.
- An array must have the model's bands in the model's order. Only you can know that: an array
  carries no wavelengths. ``SpectralData(X, wavelengths, {"x_units": "nm"})`` does, and a
  difference from the model is then a warning.
- Give the reference correction as for a file. References stored in the project belong to its
  files and are not looked up for data in memory.

The first prediction of a session takes longer, as Python loads the scientific packages. Keep the
``Project`` and the ``Model`` open between scans. A long prediction reports with
``progress(frames_done, frames)`` and stops when ``cancel()`` returns ``True``.

Results
-------

:meth:`Prediction.roi_statistics <enginir.Prediction.roi_statistics>` and
:meth:`Model.predict_rois <enginir.Model.predict_rois>` return the same kind of result, a
:class:`~enginir.prediction.RoiPredictionSummary` with one
:class:`~enginir.prediction.RoiStatistics` per tablet: its name, the mean, how many pixels were
left out and whether it lies outside the model. ``result.save_csv(path)`` writes the table and
``pandas.DataFrame(result.rows())`` takes it.

:attr:`Model.limits <enginir.Model.limits>` is everything else the statistics need, as data. Keep
``limits.to_dict()`` with your maps: later you need neither the project nor the model.

Errors
------

.. code-block:: python

   from enginir import EnginirError

   try:
       prediction = model.predict(path)
   except EnginirError as error:
       show(str(error))          # says what is wrong and what to do

One ``except`` catches all errors of engiNIR (:mod:`enginir.errors` has the kinds, e.g. a missing
file or a scan that does not fit the model). Errors of the operating system, such as a file that
another program locks, stay :class:`OSError`.

engiNIR writes nothing to your console or log. :func:`enginir.enable_logging` turns its log on,
e.g. into a file of its own (:doc:`logging`).

Types
-----

engiNIR is typed (``py.typed``). What its methods return can be imported for annotations, most of
it from ``enginir``: ``Project``, ``Dataset``, ``Model``, ``Prediction``, ``Check``, ``Verdict``.

.. _stability:

What stays the same through 2.x
-------------------------------

Your program may rely on these until engiNIR 3:

- every name that ``enginir``, ``enginir.errors``, ``enginir.io``, ``enginir.preprocessing``,
  ``enginir.models``, ``enginir.validation`` and ``enginir.visualization`` export
- the public members of ``Project``, ``Method`` and what they return, with
  ``enginir.prediction.ModelLimits`` and ``RoiPrediction``
- the widgets in :doc:`/api/viewer`, *Widgets for other applications*
- the project file: every engiNIR 2 opens the projects of every earlier engiNIR 2

A minor release may add names, parameters and result fields, and new types of model, so test
``model.type`` for the types you know.

For tools that write project objects themselves there are also :mod:`enginir.io.project_store`,
:mod:`enginir.modeling`, the functions of :mod:`enginir.prediction` and ``Project.save_*``. A minor
release may change these; the changelog says so. Names that start with ``_`` are internal.
