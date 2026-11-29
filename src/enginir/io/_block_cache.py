"""Read a project's metadata through a cache of 64 KB blocks (plan project-io, I2).

HDF5 reads a project's objects in about a thousand small reads on some two
hundred 4 KB pages spread over the file (object headers between the ROI
pixels). On a network drive each new page costs a round trip (about 45 ms
measured on the user's share): 9-12 s to open a 70 MB project. Read through
:class:`BlockCacheFile`, the same reads become about 50 reads of aligned 64 KB
blocks: 5 s on the same share.

Only for metadata (``load_project_store``): ROI pixels and scans keep HDF5's
own driver, read in 2 MB blocks (:mod:`enginir.io._blocks`); caching them would
keep up to the whole file in memory.
"""

from __future__ import annotations

import io
import os
from collections import OrderedDict
from typing import Any

#: Bytes per cached block: the best of 4 KB to 1 MB for a 70 MB project at 45 ms per round
#: trip and 2 MB/s (54 reads instead of 996; 64 KB costs 3.5 MB of reads instead of 0.6 MB).
BLOCK_BYTES = 64 << 10
#: Blocks kept at most (16 MB); the least recently used go first.
MAX_BLOCKS = 256


class BlockCacheFile(io.RawIOBase):
    """A read-only file for ``h5py.File(fileobj)`` that reads and keeps aligned blocks.

    Adjacent missing blocks are read in one read. ``reads`` counts the reads of
    the file. Close it after the ``h5py.File`` (h5py does not).
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        super().__init__()
        self._file = io.FileIO(os.fspath(path), "rb")
        self._size = os.fstat(self._file.fileno()).st_size
        self._blocks: OrderedDict[int, bytes] = OrderedDict()
        self._pos = 0
        self.reads = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = base + offset
        return self._pos

    def _fetch(self, first: int, last: int) -> None:
        """Read the blocks ``first..last`` not cached yet, each run of them in one read."""
        index = first
        while index <= last:
            if index in self._blocks:
                self._blocks.move_to_end(index)
                index += 1
                continue
            stop = index
            while stop < last and stop + 1 not in self._blocks:
                stop += 1
            self._file.seek(index * BLOCK_BYTES)
            data = self._file.read((stop - index + 1) * BLOCK_BYTES) or b""
            self.reads += 1
            for i in range(index, stop + 1):
                start = (i - index) * BLOCK_BYTES
                self._blocks[i] = data[start:start + BLOCK_BYTES]
            index = stop + 1
        while len(self._blocks) > max(MAX_BLOCKS, last - first + 1):
            self._blocks.popitem(last=False)

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        end = min(self._pos + len(view), self._size)
        if end <= self._pos:
            return 0
        first, last = self._pos // BLOCK_BYTES, (end - 1) // BLOCK_BYTES
        self._fetch(first, last)
        done = 0
        for i in range(first, last + 1):
            offset = i * BLOCK_BYTES
            piece = self._blocks[i][max(self._pos, offset) - offset:min(end, offset + BLOCK_BYTES)
                                    - offset]
            view[done:done + len(piece)] = piece
            done += len(piece)
        self._pos += done
        return done

    def close(self) -> None:
        if not self.closed:
            super().close()
            self._file.close()
            self._blocks.clear()
