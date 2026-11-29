"""How fast this computer reads and writes engiNIR files on a drive (plan network-speed, P0).

No viewer and no Qt: it times what the viewer does with a scan and a project,
so two computers, or a share and a local disk, can be compared. Run it with
the Python of the installed viewer (Windows)::

    uv run --python 3.13 --with enginir python io_check.py <scan.h5> <project.h5> \
        --other-scan <another scan.h5>

or from a checkout: ``uv run python benchmarks/io_check.py ...``.

The operating system caches what was read, so a method timed right after
another on the same data reads from memory. Each comparison therefore reads
different data with each method, both cold: the two scans (pass two not opened
for a while), the two halves of the project's ROIs, and a model's CV outputs
before its whole diagnostics. The warm runs come after.

The project is not changed: it is only read, then copied next to itself
(same drive) for the writes; the copy is deleted at the end.
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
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
    print(f"  {label:<58} {seconds:7.2f} s  {extra}", flush=True)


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


def check_project(project: str) -> None:
    source = Path(project)
    copy = source.with_name(f"{source.stem}.io_check_{uuid.uuid4().hex[:6]}.h5")
    scratch = source.with_name(f"{source.stem}.io_check_{uuid.uuid4().hex[:6]}_chunks.h5")
    print(f"Project {project} ({source.stat().st_size / 1e6:.0f} MB)", flush=True)
    path = str(source)  # reads: the project itself, read-only, before anything caches it
    try:
        opens = []
        for _ in range(20):
            opens.append(_timed(lambda: h5py.File(path, "r").close())[0])
        _row("open and close the file (median of 20)", statistics.median(opens))
        seconds, contents = _timed(lambda: store.load_project_store(path))
        _row("read the project's objects (no spectra)", seconds,
             f"{len(contents['rois'])} ROIs, {len(contents['model_runs'])} models")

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
            seconds, _ = _timed(lambda: store.load_roi_spectra_batch(path, keys))
            _row(f"read all {len(keys)} ROIs' spectra again, warm", seconds)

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
        if roi_ids:
            roi_id = roi_ids[0]
            spectra = store.load_roi_spectra_batch(path, [keys[0]])[keys[0]]
            path = str(copy)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scan", help="a scan file (.h5), e.g. a stream_hsi.h5 on the share")
    parser.add_argument("project", nargs="?", help="a project file (.h5); it is not changed")
    parser.add_argument("--other-scan", help="a second scan, read cold in blocks against the "
                                             "first read cold in one call")
    args = parser.parse_args()
    print(f"engiNIR {enginir.__version__}, h5py {h5py.__version__}, "
          f"HDF5 {h5py.version.hdf5_version}, {os.name}", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        probe = os.path.join(folder, "probe.h5")
        with h5py.File(probe, "w") as f:
            f["x"] = np.arange(10)
        check_scans(args.scan, args.other_scan, probe)
    if args.project:
        check_project(args.project)


if __name__ == "__main__":
    main()
