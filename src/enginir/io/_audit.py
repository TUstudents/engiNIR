"""The audit trail of a project: who changed what, when and why (project-schema contract §8).

Writers call :func:`note` for every change; the outermost write of the project file appends
the notes as entries when it succeeded, so an entry and its change are stored together or
not at all. An entry is one line of JSON that ends with the hash of the entry and its
predecessor: changing or deleting an entry breaks the chain (:func:`verify`). Whoever can
write the file can also write a new chain; protecting the file is the storage's job.
"""
# pyright: reportIndexIssue=false, reportAttributeAccessIssue=false, reportArgumentType=false
# h5py's stubs do not describe Group/Dataset item access.

from __future__ import annotations

import contextvars
import getpass
import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from typing import Any

import h5py
import numpy as np

from .._checks import log_and_raise
from .._logging import get_logger

logger = get_logger(__name__)

GROUP = "audit_trail"
_ENTRIES, _LAST_HASH = "entries", "last_hash"
_FIRST = "0" * 64

_reason: contextvars.ContextVar[str] = contextvars.ContextVar("enginir_audit_reason", default="")
_pending = threading.local()


@dataclass(frozen=True)
class AuditEntry:
    """One change of a project.

    Attributes
    ----------
    number:
        Position in the trail, from 1.
    at, user, enginir:
        When (UTC, ISO 8601), the account name of the computer, and the engiNIR version.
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
        SHA-256 of this entry and the hash of the one before.
    """

    number: int
    at: str
    user: str
    enginir: str
    action: str
    kind: str
    object_id: str
    name: str
    field: str
    old: Any
    new: Any
    reason: str
    hash: str = ""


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


class ReasonRequiredError(ValueError):
    """A change that needs a reason was asked for without one; nothing was written."""


def _hash(entry: dict[str, Any], previous: str) -> str:
    content = {key: value for key, value in entry.items() if key != "hash"}
    text = json.dumps(content, sort_keys=True, ensure_ascii=False, allow_nan=True)
    return hashlib.sha256((previous + text).encode()).hexdigest()


def append(f: h5py.File, notes: list[dict[str, Any]], *, at: str, enginir: str) -> None:
    """Append the notes of a write that succeeded, before the file is closed."""
    if not notes:
        return
    group = f.require_group(GROUP)
    entries = group.get(_ENTRIES)
    if entries is None:
        entries = group.create_dataset(_ENTRIES, shape=(0,), maxshape=(None,), chunks=(256,),
                                       dtype=h5py.string_dtype())
    first, previous = int(entries.shape[0]), str(group.attrs.get(_LAST_HASH, _FIRST))
    user, lines = account_name(), []
    for number, content in enumerate(notes, first + 1):
        entry = {"number": number, "at": at, "user": user, "enginir": enginir, **content}
        entry["hash"] = previous = _hash(entry, previous)
        lines.append(json.dumps(entry, ensure_ascii=False))
    entries.resize((first + len(lines),))
    getattr(entries, "__setitem__")(slice(first, None),
                                    np.array(lines, dtype=h5py.string_dtype()))
    group.attrs[_LAST_HASH] = previous


def read(f: h5py.File) -> tuple[list[AuditEntry], str]:
    """All entries and the stored hash of the last one."""
    group = f.get(GROUP)
    if not isinstance(group, h5py.Group) or _ENTRIES not in group:
        return [], _FIRST
    names = {field.name for field in fields(AuditEntry)}
    found = []
    for line in getattr(group[_ENTRIES], "asstr")()[()]:
        try:
            content = json.loads(line)
            found.append(AuditEntry(**{key: content.get(key) for key in names}))
        except (ValueError, TypeError, AttributeError):  # reported by verify
            found.append(AuditEntry(0, "", "", "", "unreadable", "", "", "", "", None, None, ""))
    return found, str(group.attrs.get(_LAST_HASH, _FIRST))


def verify(entries: list[AuditEntry], last_hash: str) -> str:
    """Why the trail does not hold together, ``""`` when it does."""
    previous = _FIRST
    for position, entry in enumerate(entries, 1):
        if entry.number != position:
            return f"Entry {position} has the number {entry.number}: entries were removed or moved"
        if _hash(asdict(entry), previous) != entry.hash:
            return f"Entry {position} was changed after it was written"
        previous = entry.hash
    if previous != last_hash:
        return f"Entries after number {len(entries)} were removed"
    return ""


__all__ = ["GROUP", "AuditEntry", "ReasonRequiredError", "account_name", "append", "because", "current_reason",
           "journal", "note", "read", "verify"]
