Logging
=======

engiNIR logs through `loguru <https://github.com/Delgan/loguru>`_. As a
library it is **silent by default**: importing ``enginir`` adds no log sinks,
creates no files and installs no exception hooks, so it never changes the
logging of the script, notebook or application that uses it. Errors still
reach you as ordinary Python exceptions.

Logging is switched on explicitly with :func:`enginir.enable_logging`. The HSI
viewer does this automatically when it starts.

Log levels
----------

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Level
     - What is logged
   * - **ERROR**
     - Unrecoverable failures: file not found, corrupt data that halts loading
   * - **WARNING**
     - Recoverable fallbacks: skipped corrupt chunk, missing metadata, fallback reference correction
   * - **INFO**
     - High-level operations: file loaded (format, shape, path), model fitted, project saved
   * - **DEBUG**
     - Internals: preprocessing steps applied, cache invalidation, signal emission, ROI appended

What an error leaves in the log
-------------------------------

engiNIR logs every error before it raises it, and every fallback it takes, with the file, ids,
shapes and values concerned. The log file is therefore a complete report of what went wrong:
attach it when you `report a problem <https://github.com/TUstudents/engiNIR/issues>`_.

Enabling log output
-------------------

.. code-block:: python

   import enginir

   enginir.enable_logging()                  # WARNING and above to stderr
   enginir.enable_logging("DEBUG")           # everything to stderr
   enginir.enable_logging("INFO", file="analysis.log")   # plus a log file
   enginir.enable_logging(file=True)         # log file at the default location
   enginir.disable_logging()                 # back to silent

``enable_logging`` arguments:

``level``
    Minimum level printed to stderr (default ``"WARNING"``). Without a
    console (the viewer started from a Windows shortcut) nothing is printed;
    use the log file.
``file``
    ``False`` (default), ``True`` for the default log file, or a path. The
    default log file is the first writable of ``$ENGINIR_LOG_FILE`` (if that
    environment variable is set), ``~/.enginir/enginir.log`` and
    ``enginir/enginir.log`` in the system temporary folder (``/tmp`` on
    Linux and macOS, ``%TEMP%`` on Windows). Files rotate at 10 MB; three old
    files are kept. Times are UTC (``2026-12-22 14:05:07.123Z``).
``file_level``
    Minimum level written to the file (default ``"INFO"``).
``catch_uncaught``
    Also log uncaught exceptions of the whole process at CRITICAL level
    (default ``False``). The previous exception hooks still run, so tracebacks
    are printed as usual. :func:`enginir.disable_logging` restores the
    previous hooks.

Calling ``enable_logging`` again replaces the previous configuration. If
Loguru's default stderr handler is still installed, it is replaced by an
identical handler that skips engiNIR records, so engiNIR messages are not
printed twice and other Loguru messages are unaffected.

Logging in your own program
---------------------------

engiNIR's messages never mix with yours. While its log is off, nothing appears in your log or on
your console; what goes wrong reaches you as an :class:`~enginir.EnginirError`. While it is on,
only engiNIR's own messages go to its log file.

Log your own messages as you like. With Loguru, which engiNIR brings along, add a sink of your
own:

.. code-block:: python

   from loguru import logger

   logger.add("line.log", filter="my_program")   # your messages only
   logger.info("Layer {} predicted", 17)

Viewer logging
--------------

``enginir-viewer``, :func:`enginir.viewer.open_viewer` and
:func:`enginir.viewer.open_project` call ``enable_logging("WARNING", file=True,
catch_uncaught=True)`` unless logging was already enabled. Uncaught exceptions,
including exceptions raised inside Qt event handlers and background jobs, are
therefore written to the log file with their traceback. The exception hook also
prevents PyQt from aborting the process when an exception escapes a Qt slot.
The viewer therefore logs to ``~/.enginir/enginir.log`` (or the file named by
``ENGINIR_LOG_FILE``). **Help > Log File...** shows the path of the active log
file, copies it to the clipboard (**Copy Path**) and opens its folder in the
file manager (**Open Location**; under WSL in Windows Explorer, with the file
selected).

A **Log** dock widget at the bottom of the viewer window shows all ``enginir``
messages at the level chosen in **Edit > Preferences** (INFO by default) and
above in real time (read-only, 1000-line ring buffer). It can be hidden via the **View** menu.

What gets logged where
----------------------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Module
     - Level
     - Examples
   * - ``enginir.io.*``
     - INFO
     - ``Loaded HDF5: shape (100, 256) from data.h5``
   * - ``enginir.io.eiff_io``
     - WARNING
     - ``Skipping corrupt EIFF PROP chunk: ...``
   * - ``enginir.io.eiff_io``
     - DEBUG
     - ``EIFF timestamp parse failed``
   * - ``enginir.preprocessing.*``
     - WARNING
     - ``SNV: 1 spectrum(a) are (near-)constant with std < 1e-10; dividing by 1e-10 instead``
   * - ``enginir.models.*``
     - INFO
     - ``PLSRegression fitted: n_components=6, X=(100, 256), y=(100,)``
   * - ``enginir.viewer._state``
     - DEBUG
     - ``frame -> 42 (cache invalidated)``
