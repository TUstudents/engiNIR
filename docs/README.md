# engiNIR documentation

This directory contains the publishable documentation for the engiNIR release.
The release version is read from the project metadata in `pyproject.toml`.

Human-facing product name: `engiNIR`

Technical identifiers that stay unchanged:

- Python package: `enginir`
- CLI: `enginir-viewer`, `enginir`, `enginir-migrate`
- source tree: `src/enginir/`

## What is where

- `index.rst`: the start page, with the ways into the documentation
- `user_guide/`: installation, workflows, the viewer, models, validation, methods, file formats
  to read, and engiNIR in other programs
- `api/`: the API reference; every exported function has its own entry
- `glossary.rst`: the terms, as fixed by `contracts/terminology_v3.md`
- `hdf5_format.md`, `eiff_format.md`, `spc_format.md`: file formats
- `workspace_domain_model.md`, `viewer_architecture.md`: for developers
- `examples/`: scripts that the guides show. `tests/test_docs_examples.py` runs them and checks
  that every import in the documentation exists.

## Build

```bash
uv sync --extra docs
uv run python -m sphinx -W -E -b html docs docs/_build/html
```

Warnings are errors, also a reference to an engiNIR name that is not documented.

## Writing

- Say what the reader can do and what comes out, then how it works.
- Use the terms of the glossary.
- Describe the current version; what changed belongs in `CHANGELOG.md`.
- No notebooks, internal addresses or local paths.
