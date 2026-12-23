enginir.io
==========

.. automodule:: enginir.io
   :no-members:

Core API
--------

load_spectra
~~~~~~~~~~~~

.. autofunction:: enginir.io.load_spectra

SpectralData
~~~~~~~~~~~~

.. autoclass:: enginir.io.SpectralData
   :no-members:

file_format
~~~~~~~~~~~

.. autofunction:: enginir.io.file_format

Every reader raises the errors of :mod:`enginir.errors`.

CSV / Excel
-----------

load_csv
~~~~~~~~

.. autofunction:: enginir.io.load_csv

save_csv
~~~~~~~~

.. autofunction:: enginir.io.save_csv

save_xlsx
~~~~~~~~~

.. autofunction:: enginir.io.save_xlsx

Galactic SPC
------------

load_spc
~~~~~~~~

.. autofunction:: enginir.io.load_spc

Thermo SPA
----------

load_spa
~~~~~~~~

.. autofunction:: enginir.io.load_spa

JCAMP-DX
--------

load_jcamp
~~~~~~~~~~

.. autofunction:: enginir.io.load_jcamp

ENVI
----

load_envi
~~~~~~~~~

.. autofunction:: enginir.io.load_envi

iter_envi_frame_chunks
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.iter_envi_frame_chunks

save_envi
~~~~~~~~~

.. autofunction:: enginir.io.save_envi

Simple HDF5
-----------

load_hdf5
~~~~~~~~~

.. autofunction:: enginir.io.load_hdf5

iter_hdf5_frame_chunks
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.iter_hdf5_frame_chunks

save_hdf5
~~~~~~~~~

.. autofunction:: enginir.io.save_hdf5

Pixel binning
-------------

.. automodule:: enginir.io._binning
   :no-members:

bin_blocks
~~~~~~~~~~

.. autofunction:: enginir.io.bin_blocks

bin_frame_chunks
~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.bin_frame_chunks

bin_rows
~~~~~~~~

.. autofunction:: enginir.io.bin_rows

BINNING_FACTORS
~~~~~~~~~~~~~~~

.. autodata:: enginir.io.BINNING_FACTORS
   :no-value:

Wavelength tables
-----------------

.. automodule:: enginir.io.wavelength_tables
   :no-members:

wavelength_tables
~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.wavelength_tables.wavelength_tables

wavelength_table
~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.wavelength_table

load_wavelength_table
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.load_wavelength_table

user_table_folder
~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.user_table_folder

WavelengthTable
~~~~~~~~~~~~~~~

.. autoclass:: enginir.io.WavelengthTable
   :members:

Tables of reference values
--------------------------

.. autofunction:: enginir.io.read_value_table

.. autoclass:: enginir.io.ValueTable
   :members: text, numbers

Spectral axes
-------------

.. automodule:: enginir._axis
   :no-members:

.. autoclass:: enginir.io.SpectralAxis
   :members: name, symbol, label, table_unit, in_nm, nearest, same_as, mismatch

.. autodata:: enginir.io.AXIS_UNITS
   :no-value:

project_axis
~~~~~~~~~~~~

.. autofunction:: enginir.io.project_axis

is_band_numbers
~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.is_band_numbers

Project files
-------------

For tools that keep their own bookkeeping; :class:`enginir.Project` is the normal way to work
with a project. A minor release may change these functions (:ref:`stability`).

.. automodule:: enginir.io.project_store
   :no-members:

Creating and loading
~~~~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.project_store.create_project

.. autofunction:: enginir.io.project_store.load_project_store

.. autofunction:: enginir.io.project_store.is_project_file

.. autofunction:: enginir.io.project_store.has_project_meta

.. autofunction:: enginir.io.project_store.format_refusal

.. autofunction:: enginir.io.project_store.compact_project

.. autofunction:: enginir.io.project_store.copy_project_objects

.. autofunction:: enginir.io.project_store.file_writer_label

FILE_SCHEMA_VERSION
~~~~~~~~~~~~~~~~~~~

.. autodata:: enginir.io.project_store.FILE_SCHEMA_VERSION

Converting projects of engiNIR 1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.migrate_project

.. autofunction:: enginir.io.project_store.migrated_name

Saving objects
~~~~~~~~~~~~~~

.. autofunction:: enginir.io.project_store.save_dataset_record

.. autofunction:: enginir.io.project_store.save_dataset_sensor

.. autofunction:: enginir.io.project_store.save_target_classes

.. autofunction:: enginir.io.project_store.save_result

.. autofunction:: enginir.io.project_store.load_result

.. autofunction:: enginir.io.project_store.load_audit_trail

.. autofunction:: enginir.io.project_store.save_reference_correction

.. autofunction:: enginir.io.project_store.save_target_definition

.. autofunction:: enginir.io.project_store.save_target_assignment

.. autofunction:: enginir.io.project_store.save_target_assignments

.. autofunction:: enginir.io.project_store.save_preprocessing_recipe

.. autofunction:: enginir.io.project_store.save_input_contract

.. autofunction:: enginir.io.project_store.save_training_roi

.. autofunction:: enginir.io.project_store.save_roi_samples

.. autofunction:: enginir.io.project_store.save_roi_roles

.. autofunction:: enginir.io.project_store.save_calibration_set

.. autofunction:: enginir.io.project_store.save_model

.. autofunction:: enginir.io.project_store.save_prediction_run

.. autofunction:: enginir.io.project_store.remove_roi_from_project

.. autofunction:: enginir.io.project_store.remove_target_assignment

.. autofunction:: enginir.io.project_store.load_roi_band_images

.. autofunction:: enginir.io.project_store.as_roi_storage_array

.. autofunction:: enginir.io.project_store.save_batch

.. autofunction:: enginir.io.project_store.save_dataset_label

.. autofunction:: enginir.io.project_store.save_dataset_orientation

.. autofunction:: enginir.io.project_store.save_model_name

.. autofunction:: enginir.io.project_store.retire_model

.. autofunction:: enginir.io.project_store.remove_dataset

.. autofunction:: enginir.io.project_store.relocate_dataset

.. autofunction:: enginir.io.project_store.set_dataset_wavelengths

.. autofunction:: enginir.io.project_store.replace_dataset_reference_correction

.. autofunction:: enginir.io.project_store.save_dataset_pixel_size

Writing large predictions incrementally
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.project_store.initialize_prediction_run_artifacts

.. autofunction:: enginir.io.project_store.open_prediction_run_artifact_writer

.. autoclass:: enginir.io.project_store.PredictionArtifactWriter
   :members: write_chunk

.. autofunction:: enginir.io.project_store.finalize_prediction_run_artifacts

.. autofunction:: enginir.io.project_store.discard_prediction_run_artifacts

.. autofunction:: enginir.io.project_store.discard_staged_predictions

.. autofunction:: enginir.io.project_store.has_prediction_run

Loading arrays on demand
~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.project_store.load_roi_spectra

.. autofunction:: enginir.io.project_store.load_roi_spectra_batch

.. autofunction:: enginir.io.project_store.load_roi_spectra_dtypes

.. autofunction:: enginir.io.project_store.load_roi_spectra_matrix

.. autofunction:: enginir.io.project_store.iter_roi_reference_spectra

.. autofunction:: enginir.io.project_store.load_model_artifact_refs

.. autofunction:: enginir.io.project_store.load_model_prediction_artifact

.. autofunction:: enginir.io.project_store.load_model_diagnostics

.. autofunction:: enginir.io.project_store.load_prediction_run_artifact_refs

.. autofunction:: enginir.io.project_store.load_prediction_spatial_map_preview

EVK EIFF
--------

load_eiff
~~~~~~~~~

.. autofunction:: enginir.io.load_eiff

iter_eiff_frame_chunks
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: enginir.io.iter_eiff_frame_chunks

Exceptions
----------

EIFFError
~~~~~~~~~

.. autoexception:: enginir.io.EIFFError

EIFFTruncatedError
~~~~~~~~~~~~~~~~~~

.. autoexception:: enginir.io.EIFFTruncatedError

EIFFMemoryError
~~~~~~~~~~~~~~~

.. autoexception:: enginir.io.EIFFMemoryError

SPAError
~~~~~~~~

.. autoexception:: enginir.io.SPAError

SPCError
~~~~~~~~

.. autoexception:: enginir.io.SPCError

JCAMPError
~~~~~~~~~~

.. autoexception:: enginir.io.JCAMPError

ENVIError
~~~~~~~~~

.. autoexception:: enginir.io.ENVIError
