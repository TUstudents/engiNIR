"""Read large HDF5 datasets in blocks of rows.

h5py runs every call under one process-wide lock: while one call reads, every
other h5py call of the process waits, whatever file it reads. On a slow
network drive (1-2 MB/s) a scan or a ROI's pixels read in one call kept the
window's other reads and saves waiting for the whole read (6 s for a 7 MB ROI,
a minute for a scan). Read in blocks of about :data:`BLOCK_BYTES`, a wait is
about one block (plan network-speed, P1 for scans and P8 for ROIs).
"""
# pyright: reportIndexIssue=false
# h5py's stubs do not describe Dataset item access.

from __future__ import annotations

from collections.abc import Callable, Sequence

import h5py
import numpy as np

from enginir._checks import log_and_raise
from enginir._logging import get_logger

logger = get_logger(__name__)

#: Bytes (uncompressed) read per h5py call.
BLOCK_BYTES = 2 << 20


def block_rows(dataset: h5py.Dataset) -> int:
    """Rows (frames) per read: about :data:`BLOCK_BYTES`, in whole chunks along axis 0."""
    row_bytes = max(1, int(np.prod(dataset.shape[1:], dtype=np.int64)) * dataset.dtype.itemsize)
    rows = max(1, BLOCK_BYTES // row_bytes)
    chunk = dataset.chunks[0] if dataset.chunks else 1
    return max(chunk, rows // chunk * chunk)


def read_rows(dataset: h5py.Dataset, rows: slice | None = None,
              progress: Callable[[int, int], None] | None = None, *,
              columns: Sequence[int] | None = None, out: np.ndarray | None = None) -> np.ndarray:
    """Read ``dataset[rows]`` (or ``dataset[rows, columns]``) in blocks of :func:`block_rows`.

    Parameters
    ----------
    dataset:
        A dataset of at least one dimension.
    rows:
        Rows of axis 0; all by default. h5py only slices with positive steps, so
        a negative step reads the rows forwards and stores them reversed.
    progress:
        ``progress(rows_read, total)``, called after each block.
    columns:
        Increasing indices of axis 1 to read instead of all of them.
    out:
        Array to fill instead of a new one, of the shape read (the dtype is
        converted on assignment). Memory is one copy of the result either way.
    """
    indices = range(dataset.shape[0])[rows if rows is not None else slice(None)]
    tail = tuple(dataset.shape[1:]) if columns is None else (len(columns), *dataset.shape[2:])
    shape = (len(indices), *tail)
    if out is None:
        out = np.empty(shape, dtype=dataset.dtype)
    elif out.shape != shape:
        log_and_raise("Cannot read rows of shape {} into an array of shape {}", shape, out.shape)
    picked = None if columns is None else [int(c) for c in columns]
    step = block_rows(dataset)
    for start in range(0, len(indices), step):
        block = indices[start:start + step]
        if block.step > 0:
            selection, backwards = slice(block.start, block[-1] + 1, block.step), False
        else:
            selection, backwards = slice(block[-1], block[0] + 1, -block.step), True
        data = dataset[selection] if picked is None else dataset[selection, picked]
        out[start:start + len(block)] = data[::-1] if backwards else data
        if progress is not None:
            progress(start + len(block), len(indices))
    return out
