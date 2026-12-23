# AGENTS.md

Instructions for AI coding agents working in this repository. Follow them as
written; where a rule has a reason, the reason decides edge cases.

## Commands

Always run Python through `uv run` (never bare `python`, `python3` or
`pytest`), so the project environment is used.

```bash
uv sync --all-extras                                   # install everything
uv run pytest                                          # full suite (60 s per-test timeout)
uv run pytest tests/test_workflow.py -q                # one file
uv run ruff check src/enginir tests benchmarks docs/examples   # lint
uv run pyright src/enginir                             # type check
uv run python -m sphinx -W -E -b html docs /tmp/docs   # docs; warnings are errors
```

Viewer tests need `QT_QPA_PLATFORM=offscreen` on machines without a display.
A test stuck in a Qt call that keeps the GIL escapes pytest-timeout; then
`tests/_watchdog.py` ends the whole run 30 s later and prints every thread's
stack: read that stack, it shows where the hang is.

A change is done only when all four gates are clean: pytest, ruff, pyright
and Sphinx. Build Sphinx with `-E` into a fresh directory; a cached build can
hide warnings.

## Sources of truth

- `contracts/*_v3.md` freeze persistence, runtime and workflow behavior. When
  code, docs or this file disagree with a contract, the contract wins; change
  a contract only deliberately and in the same change as the code.
- `contracts/coverage.md` maps every contract rule to its implementation
  and tests, with the gap register (`G01`–`G45`). Update it when you close or
  open a gap.
- `docs/hdf5_format.md` documents the project file layout.

## Architecture

engiNIR is a chemometrics library for NIR spectra and hyperspectral images
with a desktop viewer. Spectra are `(n_samples, n_bands)`, image cubes
`(n_frames, height, n_bands)` (push-broom; ENVI cubes are `(lines, samples,
bands)`).

| Package | Contents |
|---|---|
| `enginir.Project` (`_workflow.py`) | the workflow facade: datasets, targets, ROIs, `fit`, `predict`, addressed by name; plus the shared rules `resolve_dataset`, `make_reference_correction`, `resolve_reference_correction`, `resolve_prediction_reference_correction`, `reference_levels_warning`, `make_roi`, `resolve_calibration_set`, `preview_calibration_set`, `resolve_input_contract`, `recipe_for_fit`, `recipe_id_for` |
| `io/` | file readers (`load_spectra` dispatches by extension; every loader returns `SpectralData`), project store (`project_store.py`, groups in `_hdf5_groups.py`) |
| `project/` | typed project objects, hydration, relationship validation, signal conversion |
| `preprocessing/` | SNV, MSC, EMSC, Savitzky-Golay, Detrend, Smoother; `PreprocessingRecipe` |
| `models/` | PLS, PCR, SIMCA, LDA, SVR, random forest, MLP (scikit-learn API) |
| `validation/` | cross-validation, Kennard-Stone, figures of merit, outliers |
| `modeling/`, `prediction/` | calibration sets and model fitting; chunked prediction |
| `visualization/` | matplotlib plots |
| `viewer/` | PyQt6 + pyqtgraph viewer; see `docs/viewer_architecture.md` |
| `_guidance.py` | `Project.checks()`, `Model.checks()`, `Model.verdict()`: what a project needs next, as data (checks with fixes, verdict levels); the viewer shows them and judges nothing itself |
| `_axis.py` | `SpectralAxis`: the values of a spectral axis with their unit (nm, cm⁻¹, Raman shift, band numbers), its label and the only comparison of two axes |
| `errors.py` | every error engiNIR raises about an input, a file or a project, under `EnginirError` |
| `_checks.py`, `_logging.py`, `_lazy.py` | validators with `log_and_raise`; Loguru setup; package names that load on first use |
| `_write_queue.py`, `_local_cache.py` | small edits written behind, one queue per project file (writes and object reads wait for it); the local cache of network projects' ROI pixels (with `io/_roi_cache.py`, `io/_drives.py`, `io/_backups.py`) |

Boundaries:

- Qt is imported only in `viewer/`. Everything else, including
  `import enginir`, stays Qt-free (`tests/test_headless_api.py`).
- The viewer holds no workflow rule. `ProjectState` mirrors `Project` for the
  widgets and writes only through `Project.save_*`; Explore and Predict use
  the shared rules above. The viewer has no direct writer call (checked by
  `test_viewer_writes_projects_only_through_project`).
- Services take plain callables for progress and cancellation (`progress`, `cancel`); the viewer
  adapts them to Qt signals in `viewer/_jobs.py`.
- What other programs may rely on through 2.x is stated in the headless-workflow contract
  (Public surface and stability): do not remove or rename a stable name in 2.x, and export every
  type a public member of the facade takes or returns (`tests/test_public_api.py`).

## Frozen scientific semantics

These are contract decisions; do not change them without a contract change.

- Pixels are the data points of the fit; targets, grouping, cross-validation and reported
  metrics are per ROI (ROI mean). Never split one ROI's pixels across folds.
- Stateful preprocessing (MSC, EMSC) is fitted inside every cross-validation
  fold.
- Calibration and prediction convert spectra with the same function
  (`transform_spectra_to_input_contract`).
- Reference corrections belong to their dataset; stable ids, not names, define
  identity; stored objects are never overwritten with different content
  (names are mutable labels).
- Raw ROI spectra are stored as recorded (uint16 counts, or float32 for
  already corrected data); working arrays are float32. Do not upcast to float64
  or add copies without a measured reason.
- Wavelength values are metadata, not a prediction gate; a differing axis only
  warns (G18, decided 2026-11-08).

## Code conventions

- Log before raising: use `log_and_raise(...)` from `enginir._checks`, or
  `logger.error(...)` immediately before `raise`. Saved logs are the error
  report users send.
- Raise the classes of `enginir.errors` (`log_and_raise` defaults to `InvalidInputError`), never a
  bare `ValueError` or `KeyError`; a call no input can make right is a `TypeError`.
- Loguru calls use `{}` placeholders, never f-strings or `%s`.
- Every module that does work has `logger = get_logger(__name__)` from
  `enginir._logging`. The library is muted until `enable_logging()`; the
  viewer logs to `~/.enginir/enginir.log` (or `$ENGINIR_LOG_FILE`).
- No `assert` in production code (removed by `python -O`).
- Division guards use `_EPS = 1e-10` with a `logger.warning`.
- Compare spectral axes with `SpectralAxis.same_as` (`record.axis`), never by their
  numbers: one may be in nm, the other in cm⁻¹.
- Do not cast classification labels to float; detect classifiers with
  `is_classifier`.
- PLS `coef_` is `(n_bands,)` or `(n_bands, n_targets)` (transposed from
  scikit-learn). `metrics_report` takes calibration and test vectors
  separately.
- Narrow optional Qt/HDF5 values at boundaries instead of suppressing pyright.
- Python 3.12 and newer, src layout (`src/enginir/`); ruff target `py312`
  and pyright `pythonVersion = "3.12"` (so APIs newer than 3.12 are
  reported). CI runs the gates on 3.12, 3.13 and 3.14; add each new
  Python release to the matrix. Further CI jobs run the tests on Windows
  (Python 3.13, the installer's Python) and on macOS (`macos`, Apple
  Silicon, Python 3.13), and `windows-install` runs
  `scripts/install-enginir-for-windows.ps1` on a clean machine against the
  branch's wheel and checks PATH, launchers, shortcuts, a start and the
  uninstall; all must pass too, since a release needs the whole CI run
  green. Tests must not assume POSIX paths, Linux fonts or the
  platform's default text encoding (read and write text as UTF-8).

## Tests

- Test behavior that matters, not bookkeeping: no tests that only restate an
  implementation or check trivial attributes.
- When a test is meant to catch a fault, check that it fails when the fault
  is injected.
- Documented examples in `docs/examples/` run as tests
  (`tests/test_docs_examples.py`).
- One file per topic. Shared builders live in `tests/_project_payloads.py`
  (project objects and writer payloads), `tests/_scans.py` (synthetic scans
  and small projects), `tests/_eiff.py` and `tests/_qt.py`; shared fixtures
  (`qapp`, `tray`, the example `window`) in `tests/conftest.py`. A test
  module never imports from another test module.
- Timing benchmarks live in `benchmarks/` and run only with `ENGINIR_PERF=1`.

## Docs

- User docs: `docs/user_guide/`; API reference: `docs/api/` (every exported
  function has its own section; use `automodule` with `:no-members:` when
  functions are listed separately).
- Keep `docs/api/viewer.rst`, `docs/user_guide/viewer.rst` and
  `docs/viewer_architecture.md` in sync when the viewer changes.
- Public docs contain no notebooks, internal URLs or local paths.

## Repository and release

- The repository is https://github.com/TUstudents/engiNIR (Zenodo concept
  DOI 10.5281/zenodo.23235907); use plain `git` against `origin`.
- Commit, tag or push only when asked.
- The version lives only in `pyproject.toml`; `enginir.__version__` and the
  docs read it from the package metadata.
- Release `X.Y.Z`: set the version in `pyproject.toml`, add the
  `CHANGELOG.md` entry, run all four gates, commit, tag `vX.Y.Z`, push the
  tag, wait for CI on the tag, and publish a GitHub release from it with
  `scripts/install-enginir-for-windows.ps1` attached as an asset (the
  Windows install command downloads it from the latest release; Zenodo
  archives it and mints the version DOI; `.github/workflows/publish.yml`
  uploads it to PyPI with Trusted Publishing, after checking that the tag
  matches the version, the pre-release flag matches the version and CI
  passed for the commit). Release candidates are `X.Y.ZrcN`, tagged
  `vX.Y.ZrcN` and published as GitHub pre-releases. A PyPI version can be
  uploaded only once, even after deletion. Check with `git rev-list -n 1 vX.Y.Z` and
  `git ls-remote --tags origin vX.Y.Z`.
