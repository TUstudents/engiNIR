"""The audit trail of a project: who changed what, when and why (project-schema contract §8).

Writers call :func:`note` for every change; the outermost write of the project file appends
the notes as entries when it succeeded, so an entry and its change are stored together or
not at all. An entry is one line of JSON; beside it stands the hash of the line and of the
hash before it, so changing or deleting an entry breaks the chain. The hash is taken from
the line as stored: a later engiNIR can add fields that this one does not know. Whoever
can write the file can also write a new chain; protecting the file is the storage's job.
"""
# pyright: reportIndexIssue=false, reportAttributeAccessIssue=false, reportArgumentType=false
# h5py's stubs do not describe Group/Dataset item access.

from __future__ import annotations

import contextvars
import getpass
import hashlib
import json
import platform
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from itertools import zip_longest
from typing import Any

import h5py
import numpy as np

from .._checks import log_and_raise
from .._logging import get_logger

logger = get_logger(__name__)

GROUP = "audit_trail"
_ENTRIES, _HASHES, _LAST_HASH = "entries", "hashes", "last_hash"
_FIRST = "0" * 64
_HASH_TYPE = np.dtype("S64")

_reason: contextvars.ContextVar[str] = contextvars.ContextVar("enginir_audit_reason", default="")
_pending = threading.local()


@dataclass(frozen=True)
class AuditEntry:
    """One change of a project.

    Attributes
    ----------
    number:
        Position in the trail, from 1.
    at, user, computer, enginir:
        When (UTC, ISO 8601), the account name, the computer's name and the engiNIR version.
    action:
        ``"added"``, ``"changed"``, ``"removed"``, ``"retired"``, ``"created"`` or
        ``"converted"``.
    kind, object_id, name:
        What was changed: ``"target value"``, ``"ROI"``, ``"model"``, ...; its id, and its name then.
    field, old, new:
        The field that changed, with its old and new value.
    reason:
        Why, where one was asked for or given.
    hash:
        SHA-256 of the hash before and this entry's line as stored.
    """

    number: int
    at: str
    user: str
    computer: str
    enginir: str
    action: str
    kind: str
    object_id: str
    name: str
    field: str
    old: Any
    new: Any
    reason: str
    hash: str


def current_reason() -> str:
    """The reason of the running change, ``""`` without one."""
    return _reason.get()


@contextmanager
def because(reason: str | None) -> Iterator[None]:
    """Within the block, changes are recorded with ``reason``; ``None`` or ``""`` keeps the
    reason of an outer block."""
    text = " ".join(str(reason or "").split())
    if not text:
        yield
        return
    token = _reason.set(text)
    try:
        yield
    finally:
        _reason.reset(token)


@contextmanager
def journal() -> Iterator[list[dict[str, Any]]]:
    """Collect the notes of one write; within another one its notes join the outer list."""
    outer = getattr(_pending, "notes", None)
    if outer is not None:
        yield []
        return
    notes: list[dict[str, Any]] = []
    _pending.notes = notes
    try:
        yield notes
    finally:
        _pending.notes = None


def note(action: str, kind: str, object_id: str, *, name: Any = "", field: str = "",
         old: Any = None, new: Any = None) -> None:
    """Note a change of the running write; a change to the same value is none."""
    notes = getattr(_pending, "notes", None)
    if notes is None:
        log_and_raise("An audit note outside of a project write: {} {} '{}'", action, kind,
                      object_id, error=RuntimeError)
    old, new = _plain(old), _plain(new)
    if action == "changed" and old == new:
        return
    notes.append({"action": action, "kind": kind, "object_id": str(object_id),
                  "name": str(_plain(name) or ""), "field": field, "old": old, "new": new,
                  "reason": current_reason()})


def _plain(value: Any) -> Any:
    """A value as JSON holds it."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        return value.item()
    return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)


def account_name() -> str:
    """The account name of the computer, ``"unknown"`` when it cannot be told."""
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):  # no login name, e.g. in a container
        logger.warning("The account name cannot be found; the audit trail says 'unknown'")
        return "unknown"


def _hash(line: str, previous: str) -> str:
    return hashlib.sha256((previous + line).encode()).hexdigest()


def append(f: h5py.File, notes: list[dict[str, Any]], *, at: str, enginir: str) -> None:
    """Append the notes of a write that succeeded, before the file is closed."""
    if not notes:
        return
    group = f.require_group(GROUP)
    if _ENTRIES not in group:
        for name, dtype in ((_ENTRIES, h5py.string_dtype()), (_HASHES, _HASH_TYPE)):
            group.create_dataset(name, shape=(0,), maxshape=(None,), chunks=(256,), dtype=dtype,
                                 fletcher32=name == _HASHES)
    first, previous = int(group[_ENTRIES].shape[0]), str(group.attrs.get(_LAST_HASH, _FIRST))
    user, computer = account_name(), platform.node() or "unknown"
    lines, hashes = [], []
    for number, content in enumerate(notes, first + 1):
        lines.append(json.dumps({"number": number, "at": at, "user": user, "computer": computer,
                                 "enginir": enginir, **content}, ensure_ascii=False))
        previous = _hash(lines[-1], previous)
        hashes.append(previous)
    for name, values, dtype in ((_ENTRIES, lines, h5py.string_dtype()),
                                (_HASHES, hashes, _HASH_TYPE)):
        group[name].resize((first + len(values),))
        group[name][first:] = np.array(values, dtype=dtype)
    group.attrs[_LAST_HASH] = previous


def read(f: h5py.File) -> tuple[list[AuditEntry], str]:
    """All entries, and why the trail does not hold together (``""`` when it does)."""
    group = f.get(GROUP)
    if not isinstance(group, h5py.Group) or _ENTRIES not in group:
        return [], ""
    lines = [str(line) for line in getattr(group[_ENTRIES], "asstr")()[()]]
    hashes = [value.decode() for value in np.asarray(group[_HASHES])] if _HASHES in group else []
    names = [field.name for field in fields(AuditEntry) if field.name != "hash"]
    found = []
    for line, stored in zip_longest(lines, hashes[:len(lines)], fillvalue=""):
        try:
            content = json.loads(line)
            values = {name: content.get(name) for name in names}
        except (ValueError, AttributeError):  # its hash does not fit
            values = {**dict.fromkeys(names, ""), "number": 0, "action": "unreadable"}
        found.append(AuditEntry(**values, hash=stored))
    return found, _problem(lines, hashes, found, str(group.attrs.get(_LAST_HASH, _FIRST)))


def _problem(lines: list[str], hashes: list[str], entries: list[AuditEntry],
             last_hash: str) -> str:
    previous = _FIRST
    for position, (line, entry) in enumerate(zip(lines, entries), 1):
        if entry.number not in (0, position):
            return f"Entry {position} has the number {entry.number}: entries were removed or moved"
        if _hash(line, previous) != entry.hash:
            return f"Entry {position} was changed after it was written"
        previous = entry.hash
    if previous != last_hash or len(hashes) != len(lines):
        return f"Entries after number {len(lines)} were removed"
    return ""


__all__ = ["GROUP", "AuditEntry", "account_name", "append", "because", "current_reason",
           "journal", "note", "read"]
