enginir._logging
================

engiNIR is silent when imported. Applications opt in with
:func:`enginir.enable_logging`; the viewer does so at startup. See
:doc:`../user_guide/logging`.

.. automodule:: enginir._logging
   :no-members:

enable_logging
--------------

.. autofunction:: enginir.enable_logging

disable_logging
---------------

.. autofunction:: enginir.disable_logging

The other functions of the module
---------------------------------

.. autofunction:: enginir._logging.logging_enabled

.. autofunction:: enginir._logging.log_file_path

.. autofunction:: enginir._logging.default_log_files

.. autofunction:: enginir._logging.get_logger

.. autofunction:: enginir._logging.add_log_sink

.. autofunction:: enginir._logging.remove_log_sink

``get_logger(__name__)`` is the standard module-level entry point for engiNIR
modules and extensions.
