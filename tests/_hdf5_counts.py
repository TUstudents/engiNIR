"""Counting what touches a project file: ``h5py.File`` opens by path (plan project-io).

Tests bound counts, not times, so they hold on every CI platform.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import h5py


@dataclass
class Opens:
    """``h5py.File`` opens of one file by its path, by mode (``"r"``, ``"r+"``, ...)."""

    path: str
    modes: list[str] = field(default_factory=list)

    @property
    def writes(self) -> int:
        return sum(mode != "r" for mode in self.modes)

    @property
    def reads(self) -> int:
        return sum(mode == "r" for mode in self.modes)


@contextmanager
def counting_opens(monkeypatch, path: str | os.PathLike[str]) -> Iterator[Opens]:
    """Count the opens of ``path`` by name while the block runs (file objects not counted)."""
    target = os.path.normcase(os.path.abspath(os.fspath(path)))
    opens = Opens(target)
    real = h5py.File

    def counted(name, mode="r", *args, **kwargs):
        if isinstance(name, (str, os.PathLike)) and \
                os.path.normcase(os.path.abspath(os.fspath(name))) == target:
            opens.modes.append(mode)
        return real(name, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(h5py, "File", counted)
        yield opens
