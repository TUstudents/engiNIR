"""Conversion between nested Python mappings and HDF5 groups.

Project objects are stored as one HDF5 group each: scalars and the vectors of fixed
length (:data:`FIXED_VECTORS`) as attributes, every other array and string list as a
dataset, nested mappings as subgroups. How a field is stored never depends on its
length. Numeric datasets carry a Fletcher-32 checksum: HDF5 refuses to read a damaged
one. ``None`` values of mapping keys are omitted; ``None`` inside a list
of strings is written as :data:`NONE_SENTINEL`. Lists that mix numbers with
``None`` are rejected. Empty lists are read back as empty arrays.
"""
# pyright: reportIndexIssue=false, reportAttributeAccessIssue=false
# h5py's stubs do not describe Group/Dataset item access.

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import h5py
import numpy as np

from enginir._checks import log_and_raise
from enginir.errors import DamagedFileError, NotFoundError

NONE_SENTINEL = "__enginir_none__"
#: The numeric vectors stored as attributes: their length is given by what they are.
FIXED_VECTORS = frozenset({"cube_shape", "source_shape", "spatial_bounds", "spatial_shape",
                           "spatial_map_shape"})


def decode(value: Any) -> Any:
    """Convert values read from HDF5 to plain Python values.

    Byte strings become ``str``, string arrays become (nested) lists of
    ``str``, NumPy scalars become Python scalars and :data:`NONE_SENTINEL`
    becomes ``None``. Numeric arrays are returned unchanged.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "SO":
            return np.vectorize(_decode_text, otypes=[object])(value).tolist()
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return None if isinstance(value, str) and value == NONE_SENTINEL else value


def _decode_text(item: Any) -> Any:
    text = item.decode("utf-8") if isinstance(item, bytes) else item
    return None if text == NONE_SENTINEL else text


def is_scalar_like(value: Any) -> bool:
    """Whether ``value`` is a plain scalar (string, bytes, bool or number)."""
    return isinstance(value, (str, bytes, bool, int, float, np.generic))


#: Compression of the arrays a project file stores: Blosc with Zstandard, level 5, byte
#: shuffle. Arrays written before keep theirs (gzip); a
#: reader decodes both. Not part of the format.
PROJECT_COMPRESSION = "blosc"


def register_hdf5_filters() -> None:
    """Register Blosc and the other filters of ``hdf5plugin`` in this process (once).

    Every reader of a project file goes through this module, which calls it on
    import: a project's arrays decode wherever engiNIR runs, in any thread.
    """
    import hdf5plugin  # noqa: F401  (a dependency; importing registers the filters)


register_hdf5_filters()


def array_options(compression: str | None) -> dict[str, Any]:
    """Keyword arguments of ``create_dataset`` for an array of a project: ``compression``
    (:func:`compression_options`) and a Fletcher-32 checksum per chunk."""
    return {**compression_options(compression), "fletcher32": True}


def compression_options(compression: str | None) -> dict[str, Any]:
    """Keyword arguments of ``create_dataset`` for ``compression``.

    ``"blosc"`` (Blosc-Zstandard 5 with shuffle), ``"gzip"``, ``"lzf"``, or
    ``None``/``"none"`` for no compression.
    """
    if compression in (None, "", "none"):
        return {}
    if compression == "blosc":
        import hdf5plugin

        return dict(hdf5plugin.Blosc(cname="zstd", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
    return {"compression": compression}


#: The HDF5 file layout of a project. Objects are written in the layout of HDF5 1.10: their
#: headers have checksums, so damage to an attribute (a target value, a name) is noticed too,
#: and a small array needs no index. The file itself is created with the header of HDF5 1.8:
#: that of 1.10 marks a file as open for writing, and a program that dies in a write would
#: leave a project no one can open (measured 2026-12-23).
_FILE_LAYOUT, _OBJECT_LAYOUT = ("v108", "v110"), ("v110", "v110")


def create_file(path: str | os.PathLike[str], *, overwrite: bool = False) -> h5py.File:
    """A new, empty file for a project, open for writing; an existing one is refused unless
    ``overwrite``."""
    h5py.File(path, "w" if overwrite else "x", libver=_FILE_LAYOUT).close()
    return open_for_writing(path)


def open_for_writing(path: str | os.PathLike[str]) -> h5py.File:
    """An existing project file, open for writing."""
    return h5py.File(path, "r+", libver=_OBJECT_LAYOUT)


def write_mapping(group: h5py.Group, payload: dict[str, Any], compression: str) -> None:
    """Write ``payload`` into ``group`` (see the module docstring for the layout)."""
    for key, value in payload.items():
        if value is None:
            continue
        if isinstance(value, dict):
            write_mapping(group.create_group(key), value, compression)
        elif is_scalar_like(value):
            group.attrs[key] = value
        else:
            array = np.asarray(value)
            if array.ndim == 0:
                item = array.item()
                group.attrs[key] = NONE_SENTINEL if item is None else item
            elif array.dtype.kind in "UO":
                write_strings(group, key, _string_items(array, key))
            elif key in FIXED_VECTORS:
                group.attrs[key] = array
            else:
                group.create_dataset(key, data=array, **array_options(compression))


def _string_items(array: np.ndarray, key: str) -> list[str]:
    items = array.ravel().tolist()
    if not all(item is None or isinstance(item, str) for item in items):
        log_and_raise("Field '{}' mixes strings or None with other values; store numbers as a "
                      "numeric array", key, error=TypeError, depth=3)
    return [NONE_SENTINEL if item is None else item for item in items]


def write_strings(group: h5py.Group, name: str, values: list[str]) -> None:
    """Write ``values`` as a variable-length UTF-8 string dataset."""
    group.create_dataset(name, data=np.array(values, dtype=h5py.string_dtype()))


def read_mapping(
    group: h5py.Group,
    *,
    keys: set[str] | None = None,
    skip_datasets: tuple[str, ...] = (),
    metadata_only_groups: tuple[str, ...] = (),
    metadata_only: bool = False,
) -> dict[str, Any]:
    """Read a group written by :func:`write_mapping` back into a dict.

    Parameters
    ----------
    group:
        Group to read.
    keys:
        If given, read only these top-level attributes, datasets and subgroups.
    skip_datasets:
        Dataset names not to read, at any depth.
    metadata_only_groups:
        Subgroups (by name, at any depth) of which only scalar attributes are
        read, so that large arrays stay on disk.
    metadata_only:
        Read only scalar attributes of ``group`` itself.
    """
    result: dict[str, Any] = {}
    for key, value in group.attrs.items():
        if keys is not None and key not in keys:
            continue
        decoded = decode(value)
        if metadata_only and isinstance(decoded, (np.ndarray, list)):
            continue
        result[key] = decoded
    for key, item in stored_members(group):
        if (keys is not None and key not in keys) or key in skip_datasets:
            continue
        if isinstance(item, h5py.Group):
            result[key] = read_mapping(
                item,
                skip_datasets=skip_datasets,
                metadata_only_groups=metadata_only_groups,
                metadata_only=metadata_only or key in metadata_only_groups,
            )
        elif not metadata_only:
            with readable(item):
                result[key] = decode(item[()])
    return result


@contextmanager
def readable(item: h5py.Group | h5py.Dataset, name: str = "") -> Iterator[None]:
    """Say what is damaged when HDF5 cannot read ``item`` (or its member ``name``): its error
    names a filter or an address, not the object or what to do."""
    try:
        yield
    except (KeyError, OSError, RuntimeError) as exc:
        log_and_raise("{} cannot be read from {} ({}). If the file is within reach, it is damaged "
                      "there: open a backup or another copy of the project",
                      f"{item.name}/{name}".replace("//", "/") if name else item.name,
                      item.file.filename, exc, error=DamagedFileError, cause=exc, depth=3)


def stored_members(group: h5py.Group) -> Iterator[tuple[str, Any]]:
    """Names and members of a stored group. (``group.items()`` gives ``None`` for a damaged
    one.)"""
    for name in map(str, group):
        with readable(group, name):
            item = group[name]
        yield name, item


def values_equal(existing: Any, incoming: Any) -> bool:
    """Compare a stored payload with an incoming one by value (arrays, strings, nesting)."""
    if isinstance(existing, dict) or isinstance(incoming, dict):
        return (
            isinstance(existing, dict)
            and isinstance(incoming, dict)
            and existing.keys() == incoming.keys()
            and all(values_equal(existing[key], incoming[key]) for key in existing)
        )
    if existing is None or incoming is None:
        return existing is None and incoming is None
    existing_array, incoming_array = np.asarray(existing), np.asarray(incoming)
    if existing_array.shape != incoming_array.shape:
        return False
    if existing_array.dtype.kind in "USO" or incoming_array.dtype.kind in "USO":
        return bool(np.array_equal(existing_array.astype(str), incoming_array.astype(str)))
    # NaN is a stored value like any other: re-saving it unchanged is not a change.
    floating = existing_array.dtype.kind in "fc" and incoming_array.dtype.kind in "fc"
    return bool(np.array_equal(existing_array, incoming_array, equal_nan=floating))


@contextmanager
def replacement_group(parent: h5py.Group, name: str) -> Iterator[h5py.Group]:
    """Yield a temporary group that replaces ``parent[name]`` only if the block succeeds.

    A failed write therefore never leaves a half-written object behind.
    """
    file = parent.file
    temporary_name = f"__enginir_write_{uuid.uuid4().hex}"
    temporary = file.create_group(temporary_name)
    try:
        yield temporary
    except BaseException:
        del file[temporary_name]
        raise
    if name in parent:
        del parent[name]
    file.move(f"/{temporary_name}", f"{(parent.name or '').rstrip('/')}/{name}")


def child_group(parent: h5py.Group, name: str, *, create: bool = False) -> h5py.Group:
    """Return ``parent[name]`` as a group, creating it if ``create`` is set."""
    item = parent.get(name)
    if item is None and create:
        return parent.create_group(name)
    if not isinstance(item, h5py.Group):
        log_and_raise("Expected HDF5 group '{}' under {}", name, parent.name, error=NotFoundError,
                      depth=2)
    return item


__all__ = [
    "FIXED_VECTORS",
    "NONE_SENTINEL",
    "array_options",
    "child_group",
    "create_file",
    "decode",
    "is_scalar_like",
    "stored_members",
    "open_for_writing",
    "read_mapping",
    "readable",
    "replacement_group",
    "values_equal",
    "write_mapping",
    "write_strings",
]
