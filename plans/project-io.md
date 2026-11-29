# Reading and saving the project on a slow drive (1.8.3 and 1.9)

Status: planned 2026-11-29 from the review of reading and saving project data
and the user's io_check runs on `Z:` (Windows laptop, 2026-11-29). I1-I5, I7, I8
done 2026-11-29 (branch `roi-block-reads`), released in 1.8.3; I6 dropped; I9
dropped after the paged copy's cold run (no gain over I2); I10 not planned. Follows
`plans/network-speed.md` (1.8.2: P1-P7, and P8 of I1).

## Architecture today

```text
viewer widgets
   |  signals
ProjectState (viewer/_state.py)   mirror of the Project for the widgets; large writes in a job (P4)
   |  Project.save_* only
Project (_workflow.py)            validates against the whole graph, writes, updates its workspace
   |  plain dicts
project/_hydration.py             dicts -> typed objects, relationships validated
io/project_store.py               one function per object; one h5py.File open per call
io/_hdf5_groups.py                dict <-> HDF5 group (scalars as attributes, arrays as datasets)
io/_file_access.py                one readers-writer lock per file, per process (P7)
io/_blocks.py                     large arrays in 2 MB blocks (P1, P8)
   |
one HDF5 file: /datasets /rois /targets /target_assignments ... /model_runs, a group per object
```

- **Open:** `load_project_store` reads every object's metadata in one open
  (ROI pixels and model arrays stay on disk), `hydrate_project_store`
  validates it.
- **Save:** every `Project.save_*` validates, opens the file `r+`, checks the
  format, writes one object (new objects through a temporary group renamed
  at the end), sets `updated_at`, closes, and updates the in-memory workspace;
  the file is not read again. Other windows of the process on the same file
  read it again (`ProjectState._written` -> `reload`).
- **Large data:** ROI pixels on request in blocks; CV outputs once per model
  (P2); ROI summaries kept for the session (P3).

Strengths to keep: the layering (the viewer writes only through `Project`),
validation before every write, immutable stable objects, metadata-first
loading, no half-written object after a failed write, Compact Project.

## What was measured

The user's connection: about 2 MB/s and about 45 ms per round trip
(`benchmarks/io_check.py` on `Z:`, two 70 MB projects of 15 ROIs and 4 models;
the counts from a 68 MB project built like them, `/tmp`).

| Action on `Z:` | Measured | Cost is |
|---|---|---|
| Read the project's objects (open, and every reload) | 9.2-12.1 s | round trips: 922-996 small reads on 217-237 pages of 4 KB |
| The same through a 64 KB block cache | 5.2 s | 44-54 reads, 2.9-3.5 MB |
| A sample label or value edit, on the UI thread | 0.81-0.83 s each | the open and 7 writes; the 24 reads hit 10 pages (cached) |
| The same through the block cache | 0.89-0.92 s | no gain |
| A paste of N values, labels or jobs | about N x 0.8 s (estimate) | one open per item (`set_roi_values`, `set_roi_samples`, `set_roi_jobs`) |
| The Project ROIs tab's first pass (15 ROIs, 105 MB) | 65 s per session, background | bytes |
| A fit reading all ROI pixels | about 50 s (estimate, 0.3 s/MB) | bytes |
| Show a scan (115 MB) | 57 s | bytes |
| Store one 7 MB ROI | 2.6-3.8 s, behind the progress window | bytes |
| First store of a session, headless | 10.2-10.6 s | imports (I1) |

## Weaknesses

1. **Scattered metadata:** HDF5 keeps each object's attributes in small
   object headers spread over the file between the ROI pixels; reading them
   costs one round trip per page.
2. **Small writes on the UI thread:** each edit opens, checks, writes and
   closes the file (about 30 round trips); a batch opens once per item.
3. **Immutable data read again every session:** ROI pixels and summaries,
   model arrays.
4. **Several windows of one process** re-read the whole file after each
   write of another window (about 10 s each on `Z:`).
5. **No coordination between processes:** `_file_access` locks threads of one
   process; two viewers (or two computers) writing one file on a share are not
   stopped by engiNIR. Whether HDF5's own file locking works on a Windows share
   is not checked. Accepted (I6 dropped): one viewer at a time per project.
6. **No protection against a dropped connection:** HDF5 has no journal; a
   write cut off can damage the whole file, not one object, and there is no
   backup.

## Phases

Each phase ends with the four gates; a phase that should make something
faster on `Z:` gets an io_check row and a run on the laptop. Tests count
reads, opens and writes, not times (stable on every CI platform), and each
is checked by injecting the fault it guards.

### I1. ROI pixels in blocks; project files without the scientific stack - done 2026-11-29

Commit `883ac04` on branch `roi-block-reads`, unreleased (CHANGELOG "Unreleased").

- P8 (`plans/network-speed.md`): `load_roi_spectra_batch`,
  `load_roi_spectra_matrix` and `load_roi_band_images` read through
  `io/_blocks.read_rows`; Add Dataset no longer waits about 6 s per small
  read behind the Project ROIs tab.
- The first write of a session loaded scikit-learn, SciPy and pandas (1,242
  modules, about 8 s on the laptop): `_fit_spec` took `LIMIT_LEVEL` from
  `enginir.validation`, hydration imported every preprocessing transformer.
  Now `LIMIT_LEVEL` is in `enginir._levels`, the recipe imports the
  transformers in `build_steps`, `enginir.preprocessing` loads names on first
  use. `import enginir.project` with the store: 0.97 s -> 0.16 s locally.
  `test_startup.py::test_reading_and_writing_a_project_file_loads_no_scientific_stack`.
  `from enginir import Project` still loads them (`_workflow` imports modeling
  and prediction); the viewer's warm-up loads them anyway.
- `benchmarks/io_check.py`: block cache, read counts, label edits, the
  copy flushed before the writes, `--make-paged`.

### I2. Read the project's objects through a block cache (weakness 1) - done 2026-11-29

- `io/_block_cache.py`: a read-only file object for h5py (`h5py.File(fileobj)`)
  that reads aligned 64 KB blocks and keeps them while the file is open
  (adjacent missing blocks in one read; a bound of about 16 MB). The best
  size for the user's connection (4 KB-1 MB tried: 64 KB, about 4 s modelled,
  5.2 s measured).
- Used for metadata only: `load_project_store` (open and reload) and the
  metadata readers (`load_model_run_artifact_refs`, prediction refs). ROI
  pixels and scans keep HDF5's own driver (`_read_file`): already in 2 MB
  blocks, and caching them would hold up to the whole project in memory.
- Checks: the same contents as without the cache; Unicode and UNC paths on
  Windows (Python opens the file, not HDF5); closed with the `h5py.File`.
- Expected on `Z:`: open 9-12 s -> about 5 s; the same for every reload.
- Tests: `load_project_store` of the example project makes at most about 25
  file reads through the cache (a counting file object; about 1,000 without);
  the contents equal a read without it. Faults: the cache off; pixels read
  through it.

### I3. A batch of small edits in one open (weakness 2) - done 2026-11-29

- `project_store`: `save_target_assignments(path, items)`,
  `remove_target_assignments`, `save_roi_samples(path, changes)`,
  `save_roi_jobs(path, changes)`: one `_open_project(writable=True)` for the
  batch, each object written as today (validated first, a temporary group per
  new object).
- `Project.save_assignments`, a new `Project.save_roi_samples` and
  `Project.save_roi_jobs`; `ProjectState.set_roi_values`, `set_roi_samples`,
  `set_roi_jobs` use them (one call, one `_written`, as today).
- Expected on `Z:`: 15 pasted values about 12 s -> about 1 s. A single edit
  stays about 0.8 s (I5).
- Tests: one open per batch (count `h5py.File` opens with a path); a batch
  with an invalid item writes nothing. Faults: one open per item; a partial
  batch stored.

### I4. Windows of one process take a write from memory (weakness 4) - done 2026-11-29

- After a write, the other `ProjectState`s on the same file copy the writer's
  workspace (new dicts of the same objects; objects are replaced, not
  changed, by every save) and keep their caches (CV outputs, summaries),
  instead of `reload()`. `reload()` stays for "Reload project" and for files
  changed by another process.
- Expected: about 10 s less per write when two windows are open on `Z:`.
- Tests: a write in window A shows in window B with no project read (count
  `load_project_store` calls); B's later write goes into the same file.
  Fault: B re-reads.

### I5. Small edits written in a background queue (weakness 2) - done 2026-11-29

- A single writer thread per project in the process takes every write in
  order, small and large (P4's job becomes one kind of queue item). A small
  edit validates and updates the workspace and the mirror at once on the UI
  thread; its file write follows in the queue. Large writes keep their
  progress window.
- `Project` gains a write-behind mode (the store call handed to the queue
  after validation), so the viewer still writes only through `Project.save_*`.
- A failed write: the error is shown, the project is read again (the memory
  never holds what the file does not), later queued edits of the same objects
  are dropped and named. Closing the window waits for the queue (progress
  window after 0.4 s).
- Background readers (checks, summaries) read only immutable data from the
  file (ROI pixels, model arrays) or the workspace, so a file that lags the
  memory by a few edits is safe; to be checked reader by reader.
- Contract change: viewer-workspace-ui "Large writes" (small edits stay on
  the UI thread) becomes "Writes" (all writes in order in the background;
  what is shown, a failure, closing); `contracts/coverage.md` row.
- Expected: no freeze per edit, whatever the drive.
- Tests: an edit returns before its write (a store call blocked in the test);
  edits written in order; a failed write shows the error and re-reads; close
  waits for the queue. Faults: writes on the UI thread; out of order; a failure
  leaving the memory changed; close not waiting.

### I6. A lock file against a second writer (weakness 5) - dropped 2026-11-29

Decided by the user: no lock file; one viewer at a time on a project stays the
user's rule. Kept as the design if two writers ever damage a project:


- `<project>.h5.lock` next to the project (JSON: user, computer, process id,
  since), written when a viewer opens a project and removed when it closes
  it. A viewer finding another computer's or a running process's lock says
  who has the project open and offers Cancel or Open anyway; a lock of this
  computer whose process is gone is replaced silently.
- engiNIR cannot rely on HDF5's own file locking: it may not work on the share
  (unchecked), and tools turn it off (engiNIR-PRINT sets
  `HDF5_USE_FILE_LOCKING=FALSE`, backlog 15).

### I7. A local cache of ROI pixels (weakness 3) - done 2026-11-29

- `~/.enginir/cache` (or `$ENGINIR_CACHE_DIR`), not part of the format:
  - ROI pixels and reference snapshots as `.npy` under the project id and ROI
    id, written while they are read the first time;
  - ROI summaries under P3's key (ROI id, signal unit, recipe, reference
    correction id, wavelength axis);
  - not scans (decided: ROI data only; a scan's 57 s on `Z:` stays).
- Valid by the contract: a stored object is never overwritten with
  different content and ids are UUIDs, so an entry never goes stale; Compact
  keeps the content. Each read checks shape and dtype against the file's
  metadata (already read at open). Removed ROIs leave entries that the size
  limit evicts.
- A size limit (least recently used first) and "Clear cache" in Tools >
  Preferences.
- Expected on `Z:`: from the second session on, the Project ROIs tab about
  65 s -> about 1 s and a fit's pixel read about 50 s -> about 1 s; the first
  session unchanged.
- Only for projects on a network drive (as I8; on a local disk the cache
  would copy local data). Limit 400 MB (decided by the user; about 3 projects
  like the user's, 105 MB of ROI pixels each).
- Tests: a second session reads no ROI pixels from the project file; a
  mismatching entry is ignored and replaced; the limit evicts the oldest.
  Faults: a stale entry used; the limit ignored.

### I8. A backup before a session's first write (weakness 6) - done 2026-11-29

- Decided: only for projects on a network drive, at the first write.
- Before the first write of a viewer session, the project is copied to
  `~/.enginir/backups/<name> <date>.h5` (the last 3 per project kept), in the
  background; the write waits for the copy (a copy taken during a write is
  not a consistent file).
- Cost on `Z:`: about 35 s of reading 70 MB per session, at the first write;
  none on a local disk.
- A network drive, shared with I7 (`io/_drives.is_network_path`): on Windows a
  UNC path or a drive of type `DRIVE_REMOTE` (`GetDriveTypeW`); on macOS a
  `smbfs`, `nfs`, `afpfs` or `webdav` file system; on Linux a `cifs`, `smb3`,
  `nfs`/`nfs4` or `fuse.sshfs` mount. WSL's `/mnt/*` (drvfs) cannot tell a
  share from the local disk and counts as local.
- Left for the implementation: headless `Project` keeps no backups (the
  viewer's rule); 3 kept per project.
- Tests: the first write makes one backup and later writes none; the backup
  opens as the project before the write; old backups beyond 3 are removed.

### I9. HDF5's paged layout for new projects and on Compact - after measurement

- `h5py.File(..., fs_strategy="page", fs_page_size=65536, fs_persist=True)`
  when a project is created and in `compact_project`; opened with a 4 MB
  `page_buf_size`. Metadata and small data are kept in their own 64 KB pages,
  so an open reads few pages (48 reads instead of 996 on the 68 MB project)
  and a save writes whole pages. Not a format change (`enginir-1.7`); every
  engiNIR version reads it (h5py >= 3.12.1 bundles HDF5 >= 1.14). File size:
  +3 % (user's project), +11 % (sample).
- Waits for the cold run of `Teflon_demo_v1.paged.h5`. If it opens well below
  the block cache's 5 s, use both (the cache for files in the old layout);
  otherwise drop this phase.
- **Dropped 2026-11-29.** The cold run on `Z:` (engiNIR 1.8.3): 8.57 s for the
  paged copy's objects. io_check 1.8.2 did not see 1.8.3's block cache (a file
  object, not a path), so that run read the paged file through the library's
  64 KB block cache without the page buffer, then stopped at its counts
  (fixed in `io_check.py`: it now replaces the library's cache too, gives
  1.8.3 an empty ROI cache of its own, and no longer has `--make-paged`). The reads,
  counted on the 68 MB sample and its paged copy:

  | Read of the objects | Reads | MB | Model at 45 ms, 2 MB/s |
  |---|---|---|---|
  | Old layout, block cache (1.8.3) | 54 | 3.48 | 4.2 s (5.2 s measured) |
  | Paged, block cache | 59 | 3.87 | 4.6 s (8.57 s measured) |
  | Paged, block cache and page buffer | 45 | 2.95 | 3.5 s |
  | Paged, HDF5's driver and page buffer | 48 | 2.95 | 3.6 s |

  Both ways already come down to about 50 round trips; the paged layout saves
  at most 10-15 % more (about 0.7 s), against a layout change of new and
  compacted files and +3 % file size. Not "well below 5 s": dropped. What is
  left of an open is the round trips; only fewer objects or one record of all
  metadata (I10) would cut them.

### I10. All metadata in one read - only if I2 and I7 are not enough

A catalog dataset (all object metadata as one record, rewritten by each save)
would make an open one read. A format change (`enginir-1.8`), a second copy
of every object that must agree with the groups, and more bytes per save on
the share: not planned.

## Order and release

- **1.8.3** (decided by the user 2026-11-29: all phases): I1 (done), I2, I3, I4,
  I5 (with its contract change), I7, I8. Released 2026-11-29. I9 dropped after
  the release (no gain).
- Viewer docs where behavior shows: the queue and a failed write (I5), the
  cache and its Preferences entry (I7), the backups (I8); the "Projects on a network drive" note in the user guide gains the
  cache and the backups. `docs/viewer_architecture.md` and `docs/api/viewer.rst`
  for I4 and I5.

## Guard tests

A counting file object (as in `io_check.py`) in a shared test helper
(`tests/_hdf5_counts.py`): file reads of an open (I2), `h5py.File` opens per
batch (I3), project reads per write in a second window (I4), project pixel
reads in a second session (I7). Bounds, not times.

## Decisions

Taken by the user 2026-11-29:

1. I5: small edits in a background queue, in 1.8.3 (contract change).
2. I6: no lock file.
3. I7: a local cache of ROI data only (pixels, reference snapshots,
   summaries), not scans.
4. I8: backups only for projects on a network drive, at the first write.

5. All phases in 1.8.3; the cache limit is 400 MB; the cache, like the
   backups, only for projects on a network drive.

I9 dropped by the rule set for it (no open well below the block cache's 5 s).

## Open

- The paged copy `Teflon_demo_v1.paged.h5` (72 MB) on `Z:` is measured and can
  be deleted.
- Whether HDF5's file locking works on the Windows share (two processes
  opening one project for writing).
- A real-viewer run on `Z:` with I1: Add Dataset while the Project ROIs tab
  reads (the log's waits should be under 1 s).

## Results

Measured locally (the network numbers are the expected ones from the
measurements above, to be checked on `Z:` with 1.8.3).

- **I2** (`6ef7c79`): `io/_block_cache.BlockCacheFile` for `load_project_store`
  only (`project_store._read_metadata`); the example project's objects: 0 < reads
  <= 40 with at least 10 HDF5 reads per file read, the same contents as without
  it, ROI pixels never through it
  (`test_project_file.py::test_the_projects_objects_are_read_in_few_blocks_and_its_pixels_without_them`;
  faults: no cache (caught after the test also required reads through it), blocks
  not kept, pixels through it).
- **I3** (`45becb8`): `save_target_assignments` (with `removed`),
  `save_roi_samples`, `save_roi_jobs`; the singles call them; `Project` and
  `ProjectState` use the batches; one `r+` open per batch, a batch with a
  missing ROI writes nothing (`test_project_state.py::test_a_pasted_column_of_values_labels_or_jobs_is_one_write`;
  faults: one write per label in the viewer, one open per label in the store,
  written before every ROI is checked, removals dropped). Shared helper
  `tests/_hdf5_counts.py`.
- **I4** (`b9c3a45`): `Project.update_from`; `ProjectState._take_objects_of`
  (mirror at once, signals on the next event-loop pass; a window in its own large
  write reads the file afterwards) (`test_project_state.py::test_a_second_window_takes_a_write_from_memory_without_reading_the_project`;
  faults: re-read as before, mirror not synced, taken during its own write).
- **I5** (`a437c02`): `enginir/_write_queue.py` (one queue per file, a daemon
  thread, idle after 30 s; `wait_for_queued_writes` in `_open_project` for writes
  and `_read_metadata`, also `create_project` and `compact_project`; waited for at
  exit); `Project.writing_behind`/`_write`; `ProjectState._behind`,
  `wait_for_writes(window)`, `write_failed`; the window waits at close and shows a
  failure. Every other writer stays synchronous (removals, retiring, targets,
  datasets). `test_write_queue.py`, 7 tests; faults (each caught): written on the
  UI thread, a queue per window (needed a pause before the release to fail every
  time), no re-read after a failure, close not waiting, a large write not
  waiting, a direct write overtaking, a read without the queued edits. The test
  suite waits for the queues after each test (`conftest.py`).
- **I7** (`4984923`): `enginir/_local_cache.py` (light: root, size, clear,
  evict), `io/_drives.py`, `io/_roi_cache.py`; the three pixel readers; Preferences
  > Performance. Pixels only: the summaries of 15 ROIs from local pixels take
  1.9 s, so they are not stored. `test_local_cache.py`, 6 tests; faults: a copy
  used unchecked, no limit, cached on a local disk, the matrix not from the cache.
- **I8** (`5ccc688`): `io/_backups.py`; `back_up_before_write` in
  `_open_project` (writes) and `compact_project`; the viewer's writers make a due
  backup on a helper thread behind a progress window, small edits in the queue.
  `test_backups.py`, 5 tests; faults: a backup per write, local projects backed
  up, every backup kept, backed up after the write, copied on the UI thread.
