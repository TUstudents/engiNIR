"""How fast this computer reads and writes engiNIR files on a drive (plan network-speed and the project I/O review).

No viewer and no Qt: it times what the viewer does with a scan and a project,
so two computers, or a share and a local disk, can be compared. Run it with
the Python of the installed viewer (Windows)::

    uv run --python 3.13 --with enginir python io_check.py <scan.h5> <project.h5> \
        --other-scan <another scan.h5> --other-project <another project.h5>

or from a checkout: ``uv run python benchmarks/io_check.py ...``. A scan, a
project or both may be given (told apart by their content).

The operating system caches what was read, so a method timed right after
another on the same data reads from memory. Each comparison therefore reads
different data with each method, both cold: the two scans (pass two not opened
for a while), the two projects' objects (the first through HDF5's own driver as
in 1.8.2, the second through a 64 KB block cache as in 1.8.3), the two halves
of the project's ROIs, and a model's CV outputs before its whole diagnostics.
The warm runs come after. After each read of a project's objects the script
counts, warm, how many reads HDF5 made and on how many 4 KB pages.

engiNIR 1.8.3 keeps local copies of a network project's ROI pixels. The script
gives it an empty temporary cache: the ROI reads go to the drive, the read
after them shows the cache, and the user's own cache is neither used nor
filled.

The project is not changed: it is only read, then copied next to itself
(same drive) for the writes (sample-label edits, ROIs); the copy is deleted
at the end.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import statistics
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin
import numpy as np

import enginir
from enginir.io import project_store as store

BLOCK_FRAMES = 256
CHUNK_BYTES = 1 << 20  # P4: chunks of whole spectra, about 1 MB


def _row(label: str, seconds: float, extra: str = "") -> None:
    print(f"  {label:<66} {seconds:7.2f} s  {extra}", flush=True)


def _timed(fn: Callable[[], Any]) -> tuple[float, Any]:
    started = time.perf_counter()
    result = fn()
    return time.perf_counter() - started, result


def _spectra(f: h5py.File) -> h5py.Dataset:
    for name in ("spectra", "data"):
        if isinstance(f.get(name), h5py.Dataset):
            return f[name]
    raise SystemExit(f"{f.filename}: no 'spectra' or 'data' dataset")


def _read_whole(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return np.asarray(_spectra(f)[()])


def _read_blocks(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        dataset = _spectra(f)
        out = np.empty(dataset.shape, dtype=dataset.dtype)
        for start in range(0, dataset.shape[0], BLOCK_FRAMES):
            out[start:start + BLOCK_FRAMES] = dataset[start:start + BLOCK_FRAMES]
        return out


def _longest_wait_meanwhile(read: Callable[[], Any], probe_file: str) -> tuple[float, float]:
    """Run ``read`` in a thread; meanwhile read a tiny local file: (read time, longest wait).

    The longest wait is how long a save of the viewer's window would wait
    for h5py's lock while the scan is read.
    """
    elapsed: list[float] = []
    thread = threading.Thread(target=lambda: elapsed.append(_timed(read)[0]))
    thread.start()
    waits = [0.0]
    while thread.is_alive():
        started = time.perf_counter()
        with h5py.File(probe_file, "r") as f:
            f["x"][()]
        waits.append(time.perf_counter() - started)
        time.sleep(0.01)
    thread.join()
    return elapsed[0], max(waits)


def _describe(scan: str) -> float:
    with h5py.File(scan, "r") as f:
        dataset = _spectra(f)
        stored = dataset.id.get_storage_size() / 1e6
        print(f"Scan {scan}\n  {dataset.shape} {dataset.dtype}, chunks {dataset.chunks}, "
              f"{stored:.0f} MB stored", flush=True)
    return stored


def check_scans(scan: str, other: str | None, probe_file: str) -> None:
    one_call = ("in one call (1.8.1)", _read_whole)
    blocks = (f"in blocks of {BLOCK_FRAMES} frames (P1)", _read_blocks)
    sizes = {scan: _describe(scan)}
    if other:
        sizes[other] = _describe(other)
    cold = [(one_call, scan), (blocks, other)] if other else [(one_call, scan)]
    warm = [(one_call, scan), (blocks, scan)]
    for state, runs in (("cold", cold), ("warm", warm)):
        for (label, read), path in runs:
            seconds, wait = _longest_wait_meanwhile(lambda r=read, p=path: r(p), probe_file)
            name = "scan" if path == scan else "other scan"
            _row(f"read {name} {label}, {state}", seconds,
                 f"{sizes[path] / max(seconds, 1e-9):.1f} MB/s stored; another h5py call "
                 f"waited up to {wait:.2f} s")


def _chunked(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    rows = max(1, min(shape[0], CHUNK_BYTES // max(1, itemsize * int(np.prod(shape[1:])))))
    return (rows, *shape[1:])


# -- File objects for HDF5: counting reads, and a block cache (as engiNIR 1.8.3 reads a project) --

#: Bytes per block of the block cache: the best of 4 KB-1 MB for a 70 MB project at 44 ms per
#: round trip and 2 MB/s (54 reads of 64 KB instead of 996 small ones).
CACHE_BLOCK = 64 << 10
PAGE = 4096


class _Counting(io.FileIO):
    """A file that counts HDF5's reads and writes, and the 4 KB pages it reads."""

    def __init__(self, path: str, mode: str) -> None:
        super().__init__(path, mode)
        self.reads = self.writes = self.bytes_read = 0
        self.pages: set[int] = set()

    def readinto(self, buffer: Any) -> int | None:
        start = self.tell()
        n = super().readinto(buffer) or 0
        self.reads += 1
        self.bytes_read += n
        self.pages.update(range(start // PAGE, (start + max(n, 1) - 1) // PAGE + 1))
        return n

    def write(self, data: Any) -> int | None:
        self.writes += 1
        return super().write(data)

    def summary(self) -> str:
        return (f"{self.reads} reads on {len(self.pages)} different 4 KB pages, "
                f"{self.writes} writes")


class _BlockCache(io.RawIOBase):
    """A file read in aligned blocks of :data:`CACHE_BLOCK` bytes, kept while it is open.

    HDF5's many small reads of one block become one read of the file; adjacent
    missing blocks are read together. Writes go to the file at once and drop the
    blocks they touch.
    """

    def __init__(self, path: str, mode: str) -> None:
        super().__init__()
        self._file = io.FileIO(path, mode)
        self._writable = "+" in mode
        self._size = os.fstat(self._file.fileno()).st_size
        self._blocks: dict[int, bytes] = {}
        self._pos = 0
        self.reads = self.writes = self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return self._writable

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = base + offset
        return self._pos

    def _fetch(self, first: int, last: int) -> None:
        index = first
        while index <= last:
            if index in self._blocks:
                index += 1
                continue
            stop = index
            while stop + 1 <= last and stop + 1 not in self._blocks:
                stop += 1
            self._file.seek(index * CACHE_BLOCK)
            data = self._file.read((stop - index + 1) * CACHE_BLOCK) or b""
            self.reads += 1
            self.bytes_read += len(data)
            for i in range(index, stop + 1):
                offset = (i - index) * CACHE_BLOCK
                self._blocks[i] = data[offset:offset + CACHE_BLOCK]
            index = stop + 1

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        end = min(self._pos + len(view), self._size)
        if end <= self._pos:
            return 0
        first, last = self._pos // CACHE_BLOCK, (end - 1) // CACHE_BLOCK
        self._fetch(first, last)
        done = 0
        for i in range(first, last + 1):
            block = self._blocks[i]
            lo = max(self._pos, i * CACHE_BLOCK) - i * CACHE_BLOCK
            hi = min(end, (i + 1) * CACHE_BLOCK) - i * CACHE_BLOCK
            piece = block[lo:hi]
            view[done:done + len(piece)] = piece
            done += len(piece)
        self._pos += done
        return done

    def write(self, data: Any) -> int:
        self._file.seek(self._pos)
        n = self._file.write(data) or 0
        self.writes += 1
        if n:
            for i in range(self._pos // CACHE_BLOCK, (self._pos + n - 1) // CACHE_BLOCK + 1):
                self._blocks.pop(i, None)
        self._pos += n
        self._size = max(self._size, self._pos)
        return n

    def truncate(self, size: int | None = None) -> int:
        size = self._pos if size is None else size
        self._file.truncate(size)
        self._size = size
        for i in [i for i in self._blocks if i * CACHE_BLOCK >= size or (i + 1) * CACHE_BLOCK > size]:
            del self._blocks[i]
        return size

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        if not self.closed:
            super().close()  # flushes first
            self._file.close()

    def summary(self) -> str:
        return f"{self.reads} reads ({self.bytes_read / 1e6:.2f} MB), {self.writes} writes"


class _ByName:
    """Stands in for engiNIR's own block cache (1.8.3 and newer) while a measurement chooses
    how HDF5 reads the file: opens nothing, gives its path to ``h5py.File``."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = os.fspath(path)

    def close(self) -> None:
        pass


@contextmanager
def _files_opened_as(factory: Callable[[str, str], Any] | None) -> Iterator[list[Any]]:
    """Every ``h5py.File(path, "r" | "r+")`` meanwhile opens ``factory(path, mode)`` instead.

    ``factory=None`` is HDF5's own driver (as in 1.8.2). engiNIR 1.8.3 opens a
    project's objects through its own block cache, a file object: that is
    replaced too, so each version is measured the same way. Yields the file
    objects opened, closed at the end.
    """
    real = h5py.File
    opened: list[Any] = []
    try:
        from enginir.io import _block_cache  # 1.8.3 and newer
    except ImportError:
        _block_cache = None
    library_cache = getattr(_block_cache, "BlockCacheFile", None)

    def opener(name: Any, mode: str = "r", *args: Any, **kwargs: Any) -> h5py.File:
        if isinstance(name, _ByName):
            name = name.path
        if factory is not None and isinstance(name, (str, os.PathLike)) and mode in ("r", "r+"):
            handle = factory(os.fspath(name), "rb" if mode == "r" else "r+b")
            opened.append(handle)
            return real(handle, mode, *args, **kwargs)
        return real(name, mode, *args, **kwargs)

    h5py.File = opener  # type: ignore[misc]
    if library_cache is not None:
        _block_cache.BlockCacheFile = _ByName  # type: ignore[union-attr]
    try:
        yield opened
    finally:
        h5py.File = real  # type: ignore[misc]
        if library_cache is not None:
            _block_cache.BlockCacheFile = library_cache  # type: ignore[union-attr]
        for handle in opened:
            handle.close()


def _project_objects(path: str, label: str, *, cached: bool) -> dict[str, Any]:
    """Time reading a project's objects (cold), the 1.8.2 way or through the block cache."""
    with _files_opened_as(_BlockCache if cached else None) as opened:
        seconds, contents = _timed(lambda: store.load_project_store(path))
    reads = f"; {opened[-1].summary()}" if opened else ""
    _row(f"{label}, cold", seconds,
         f"{len(contents['rois'])} ROIs, {len(contents['model_runs'])} models{reads}")
    with _files_opened_as(_Counting) as counted:  # warm: counting only
        store.load_project_store(path)
    print(f"  {'':<66}            HDF5 makes {counted[-1].summary()}", flush=True)
    return contents


def _rois_cached(path: str) -> bool:
    """Whether engiNIR keeps local copies of this project's ROI pixels (1.8.3, network drives)."""
    try:
        from enginir.io import _drives
    except ImportError:
        return False
    return _drives.is_network_path(path)


def _edit_labels(path: str, roi_id: str, label: str, factory: Callable[[str, str], Any] | None
                 ) -> tuple[float, str]:
    """Median time of five sample-label edits of one ROI, and what HDF5 did in the last one."""
    times = []
    summary = ""
    for i in range(5):
        with _files_opened_as(factory) as opened:
            seconds, _ = _timed(lambda i=i: store.save_roi_sample(path, roi_id,
                                                                  f"io-check {label} {i}"))
        times.append(seconds)
        if opened:
            summary = opened[-1].summary()
    return statistics.median(times), summary


def check_project(project: str, other: str | None) -> None:
    source = Path(project)
    copy = source.with_name(f"{source.stem}.io_check_{uuid.uuid4().hex[:6]}.h5")
    scratch = source.with_name(f"{source.stem}.io_check_{uuid.uuid4().hex[:6]}_chunks.h5")
    print(f"Project {project} ({source.stat().st_size / 1e6:.0f} MB)", flush=True)
    if other:
        print(f"Other project {other} ({Path(other).stat().st_size / 1e6:.0f} MB)", flush=True)
    path = str(source)  # reads: the project itself, read-only, before anything caches it
    try:
        opens = []
        for _ in range(20):
            opens.append(_timed(lambda: h5py.File(path, "r").close())[0])
        _row("open and close the file (median of 20)", statistics.median(opens))
        contents = _project_objects(path, "read the project's objects (HDF5's driver, 1.8.2)",
                                    cached=False)
        if other:
            _project_objects(other, "read the other project's objects (block cache, 1.8.3)",
                             cached=True)

        roi_ids = sorted(contents["rois"])
        keys = [f"/rois/{roi_id}/spectra" for roi_id in roi_ids]
        if len(keys) >= 2:  # each method on its own half of the ROIs, both cold
            half = len(keys) // 2
            seconds, read = _timed(lambda: [store.load_roi_spectra_batch(path, [key])
                                            for key in keys[:half]])
            mb = sum(a.nbytes for batch in read for a in batch.values()) / 1e6
            _row(f"read {half} ROIs' spectra, one open per ROI (1.8.1), cold", seconds,
                 f"{mb:.0f} MB")
            seconds, batch = _timed(lambda: store.load_roi_spectra_batch(path, keys[half:]))
            mb = sum(a.nbytes for a in batch.values()) / 1e6
            _row(f"read {len(keys) - half} ROIs' spectra, one open (P3), cold", seconds,
                 f"{mb:.0f} MB")
            again = "from the local cache (1.8.3)" if _rois_cached(path) else "warm"
            seconds, _ = _timed(lambda: store.load_roi_spectra_batch(path, keys))
            _row(f"read all {len(keys)} ROIs' spectra again, {again}", seconds)

        for model_id in sorted(contents["model_runs"])[:3]:  # the small read first: cold
            seconds, _ = _timed(lambda m=model_id: store.load_model_run_artifact_refs(
                path, m, keys=("cv_outputs",)))
            _row(f"model {model_id[:8]}: CV outputs only (P2), cold", seconds)
            seconds, _ = _timed(lambda m=model_id: store.load_model_run_artifact_refs(
                path, m, keys=("cv_outputs", "diagnostics")))
            _row(f"model {model_id[:8]}: CV outputs and diagnostics (1.8.1)", seconds)

        seconds, _ = _timed(lambda: shutil.copyfile(source, copy))
        _row("copy the project next to itself (for the writes)", seconds,
             f"{source.stat().st_size / 1e6 / max(seconds, 1e-9):.1f} MB/s")

        def flush() -> None:
            with open(copy, "r+b") as handle:
                os.fsync(handle.fileno())

        seconds, _ = _timed(flush)
        _row("wait until the copy is on the server (fsync)", seconds,
             "the copy's data still in this computer's write cache")
        if roi_ids:
            roi_id = roi_ids[0]
            path = str(copy)
            for label, factory in (("HDF5's driver", None), ("64 KB block cache", _BlockCache)):
                seconds, summary = _edit_labels(path, roi_id, label, factory)
                _row(f"edit a ROI's sample label ({label}), median of 5", seconds, summary)
            _, summary = _edit_labels(path, roi_id, "counted", _Counting)
            print(f"  {'':<66}            HDF5 makes {summary} per edit", flush=True)

            spectra = store.load_roi_spectra_batch(path, [keys[0]])[keys[0]]
            roi = {k: v for k, v in contents["rois"][roi_id].items()
                   if k not in ("spectra", "reference_spectra")}
            for attempt in ("first, with its imports", "second"):
                new_id = str(uuid.uuid4())
                roi.update(roi_id=new_id, name=f"io-check {new_id[:6]}")
                seconds, _ = _timed(lambda i=new_id: store.save_training_roi(path, i, dict(roi),
                                                                            spectra))
                _row(f"store one ROI with the library (1.8.1), {attempt}", seconds,
                     f"{spectra.shape} {spectra.dtype}, {spectra.nbytes / 1e6:.1f} MB")

            options = dict(hdf5plugin.Blosc(cname="zstd", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
            for label, chunks in (("h5py's own chunks (1.8.1)", True),
                                  ("1 MB chunks of whole spectra (P4)",
                                   _chunked(spectra.shape, spectra.dtype.itemsize))):
                def write(chunks=chunks):
                    with h5py.File(scratch, "w") as f:
                        f.create_dataset("spectra", data=spectra, chunks=chunks, **options)
                        return f["spectra"].chunks
                seconds, used = _timed(write)
                _row(f"write one ROI, {label}", seconds, f"chunks {used}")
    finally:
        for leftover in (copy, scratch):
            if leftover.exists():
                leftover.unlink()


def _is_project(path: str) -> bool:
    with h5py.File(path, "r") as f:
        return store.has_project_meta(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", help="a scan file (.h5, e.g. a stream_hsi.h5 on the "
                                                 "share), a project file (.h5), or both; the "
                                                 "project is not changed")
    parser.add_argument("--other-scan", help="a second scan, read cold in blocks against the "
                                             "first read cold in one call")
    parser.add_argument("--other-project", help="a second project, its objects read cold through "
                                                "the block cache (1.8.3) against the first's read "
                                                "cold through HDF5's driver (1.8.2)")
    args = parser.parse_args()
    scans = [path for path in args.files if not _is_project(path)]
    projects = [path for path in args.files if _is_project(path)]
    if len(scans) > 1 or len(projects) > 1:
        parser.error("give at most one scan and one project (the second with --other-...)")
    print(f"engiNIR {enginir.__version__}, h5py {h5py.__version__}, "
          f"HDF5 {h5py.version.hdf5_version}, {os.name}", flush=True)
    if scans:
        with tempfile.TemporaryDirectory() as folder:
            probe = os.path.join(folder, "probe.h5")
            with h5py.File(probe, "w") as f:
                f["x"] = np.arange(10)
            check_scans(scans[0], args.other_scan, probe)
    if projects:
        # engiNIR 1.8.3 caches a network project's ROI pixels: an empty cache of the run's own
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as cache:
            os.environ["ENGINIR_CACHE_DIR"] = cache
            check_project(projects[0], args.other_project)


if __name__ == "__main__":
    main()
