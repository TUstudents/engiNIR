"""The errors engiNIR raises.

Every error that engiNIR raises about its input, a file or a project is an
:class:`EnginirError`, so a program needs one ``except`` for all of them::

    from enginir import EnginirError, Project

    try:
        model = Project.open("model.h5").model("PLS 3 LV, SNV")
    except EnginirError as error:
        print(f"Cannot start: {error}")

Each class is also the Python error of its kind (:class:`ValueError`,
:class:`KeyError`, :class:`FileNotFoundError` ...), so general code that expects
those works too. The text of an error says what is wrong and what to do about
it, and is meant to be shown. A call with impossible arguments, e.g. a name and
an id at once, is a :class:`TypeError`, as in Python: a mistake in the program,
not in its input. Errors of the operating system and of HDF5 (no permission, a
file another program locks) keep their own class, :class:`OSError`.
"""

from __future__ import annotations

__all__ = [
    "CancelledError",
    "DamagedFileError",
    "DataFileError",
    "EnginirError",
    "ExistingFileError",
    "IncompatibleInputError",
    "InvalidInputError",
    "MissingFileError",
    "NotFoundError",
    "ProjectFormatError",
    "ProjectRelationshipError",
]


class EnginirError(Exception):
    """Base class of the errors engiNIR raises."""


class InvalidInputError(EnginirError, ValueError):
    """A value, an array or a file that cannot be used as asked."""


class IncompatibleInputError(InvalidInputError):
    """A scan or its reference correction cannot give the spectra a model was fitted on."""


class DataFileError(InvalidInputError):
    """A data file that is invalid, damaged or of a kind engiNIR does not read. The readers
    raise a subclass per format, e.g. :class:`enginir.io.ENVIError`."""


class ProjectFormatError(InvalidInputError):
    """A file that is no engiNIR project, or one of a format this version does not open; for an
    earlier format the text gives the command that converts it."""


class ProjectRelationshipError(InvalidInputError):
    """A project object refers to one that is missing or belongs to another dataset."""


class NotFoundError(EnginirError, KeyError):
    """No object of this name or id in the project."""

    __str__ = Exception.__str__  # KeyError would put the text in quotes


class MissingFileError(EnginirError, FileNotFoundError):
    """A file that does not exist."""


class ExistingFileError(EnginirError, FileExistsError):
    """A file that exists already and is not replaced."""


class DamagedFileError(EnginirError, OSError):
    """A part of a project file that cannot be read: open a backup or another copy."""


class CancelledError(EnginirError, RuntimeError):
    """The work was stopped by its ``cancel`` callable."""
