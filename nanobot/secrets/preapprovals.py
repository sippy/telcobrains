"""Persistent CLI pre-approvals for secret leases.

A pre-approval is a grant created from the terminal (``nanobot secret approve
<name> --session <key>``) that the running gateway service honors without an
interactive ``/secret approve`` round-trip. Pre-approvals are scoped exactly
like in-memory grants — (secret name, session key, scope) — and are persisted
encrypted at rest under the same master key as the secret store (AES-GCM with
a fixed associated-data label, mode 0600, in the instance ``secrets/`` dir
outside the workspace and sandbox binds).

The service checks the file directly on every lease request, so the persisted
file is the authority: a pre-approval made from the CLI is visible to an
already-running service, and an ``unapprove`` (or a lapsed TTL) stops
authorizing before the next issue, without any in-memory cache. Revocation
(``/secret revoke`` or ``nanobot secret unapprove``) removes the persisted
pre-approval. Writers (CLI processes and the gateway) serialize their
read-modify-write sections on a dedicated OS file lease (the repo's
``file_access`` contract: never replaced or deleted), so a concurrent
mutation cannot be silently lost.

Fail closed: a file with the wrong mode/owner, an unreadable key or a blob
that does not authenticate under the expected label is refused (no partial
load), and the caller decides how to report the failure.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, cast

from nanobot.installation_lock import file_access
from nanobot.secrets import crypto
from nanobot.secrets.errors import ApprovalError, IntegrityError, MasterKeyError, PreapprovalBusyError

_LABEL = "secret-preapprovals"
_VERSION = 1
_FILE_MODE = 0o600
# Bounded wait for the cross-process writer lease: holders only keep it for a
# small read/encrypt/write, so a short retry is enough; otherwise fail loudly.
_BUSY_TIMEOUT_S = 2.0
_BUSY_RETRY_SLEEP_S = 0.1
_T = TypeVar("_T")


@dataclass(frozen=True)
class Preapproval:
    """One persisted pre-approval grant (CLI-created, service-visible)."""

    name: str
    session_key: str
    scope: str  # "session" | "ttl" (once is not pre-approvable: it is one use)
    created_at: float
    expires_at: float | None = None  # set for the "ttl" scope

    def is_live(self, now: float) -> bool:
        if self.scope == "ttl" and self.expires_at is not None and self.expires_at <= now:
            return False
        return True


def _check_file(path: Path, stat: os.stat_result) -> None:
    mode = stat.st_mode & 0o7777
    if mode != _FILE_MODE:
        raise MasterKeyError(
            f"pre-approval file has mode {oct(mode)}; expected 0600: {path}"
        )
    uid = crypto.current_uid()
    if uid is not None and stat.st_uid != uid:
        raise MasterKeyError(
            f"pre-approval file is owned by uid {stat.st_uid}, not the current user: {path}"
        )


class PreapprovalStore:
    """File-backed encrypted store of CLI pre-approvals."""

    def __init__(
        self,
        path: Path,
        *,
        key: bytes | None = None,
        key_path: Path | None = None,
    ) -> None:
        if key is None and key_path is None:
            raise MasterKeyError("PreapprovalStore requires a master key or key path")
        self._path = path
        self._key = key
        self._key_path = key_path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _master_key(self) -> bytes:
        if self._key is not None:
            return self._key
        assert self._key_path is not None
        return crypto.load_master_key(self._key_path)

    def _with_file_lease(self, mutate: Callable[[], _T]) -> _T:
        """Serialize a read-modify-write section across processes.

        The lease is the repo's file-lock contract: an exclusive OS lock on a
        dedicated lock file that is never replaced or unlinked, so every
        process locks the same inode. A writer that cannot acquire it within
        the bounded wait fails with :class:`PreapprovalBusyError` instead of
        racing a stale base file (which could silently lose another
        process's remove). Plain reads need no lease: the writer's
        tmp-file-plus-rename makes the on-disk blob atomic.
        """
        lease_path = self._path.with_name(self._path.name + ".lock")
        deadline = time.monotonic() + _BUSY_TIMEOUT_S
        while True:
            try:
                with file_access(lease_path, exclusive=True):
                    return mutate()
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise PreapprovalBusyError(
                        f"pre-approval file {self._path} is being updated by another process; retry"
                    )
                time.sleep(_BUSY_RETRY_SLEEP_S)

    def _read(self) -> list[Preapproval]:
        path = self._path
        try:
            stat = path.stat()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise MasterKeyError(f"cannot stat pre-approval file {path}: {exc}") from exc
        _check_file(path, stat)
        try:
            data = json.loads(crypto.decrypt_value(
                self._master_key(), _LABEL, path.read_bytes()))
        except FileNotFoundError:
            return []
        except IntegrityError as exc:
            raise IntegrityError(
                f"pre-approval file failed to authenticate: {path}"
            ) from exc
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            raise IntegrityError(
                f"pre-approval file is unreadable or malformed: {path}"
            ) from exc
        if not isinstance(data, dict) or data.get("version") != _VERSION:
            raise IntegrityError(f"pre-approval file has unsupported version: {path}")
        raw = data.get("preapprovals")
        if not isinstance(raw, list):
            raise IntegrityError(f"pre-approval file is malformed: {path}")
        items: list[Preapproval] = []
        for entry in raw:
            if not isinstance(entry, dict):
                raise IntegrityError(f"pre-approval file is malformed: {path}")
            items.append(_from_dict(cast(dict[str, Any], entry)))
        return items

    def _write(self, items: list[Preapproval]) -> None:
        path = self._path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "version": _VERSION,
                "preapprovals": [_to_dict(item) for item in items],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        blob = crypto.encrypt_value(self._master_key(), _LABEL, payload)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, _FILE_MODE)
            tmp.replace(path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def load(self) -> list[Preapproval]:
        """Return every live pre-approval (expired entries dropped)."""
        with self._lock:
            items = self._read()
        now = time.time()
        return [item for item in items if item.is_live(now)]

    def add(self, name: str, session_key: str, scope: str = "session", ttl: int | None = None) -> Preapproval:
        """Persist one pre-approval, replacing any existing one for (name, session)."""
        from nanobot.secrets.store import validate_name

        validate_name(name)
        if scope not in ("session", "ttl"):
            raise ApprovalError(f"invalid pre-approval scope {scope!r}; use 'session' or 'ttl'")
        expires_at = None
        if scope == "ttl":
            if ttl is None or ttl <= 0:
                raise ApprovalError("scope 'ttl' requires a positive duration in seconds")
            expires_at = time.time() + float(ttl)
        item = Preapproval(
            name=name,
            session_key=session_key,
            scope=scope,
            created_at=time.time(),
            expires_at=expires_at,
        )

        def replace() -> None:
            items = [
                existing for existing in self._read()
                if not (existing.name == name and existing.session_key == session_key)
            ]
            items.append(item)
            self._write(items)

        with self._lock:
            self._with_file_lease(replace)
        return item

    def remove(self, name: str, session_key: str | None = None) -> int:
        """Remove pre-approvals for *name* (and *session_key* when given)."""
        from nanobot.secrets.store import validate_name

        validate_name(name)

        def do_remove() -> int:
            items = self._read()
            remaining = [
                item for item in items
                if not (item.name == name and (session_key is None or item.session_key == session_key))
            ]
            removed = len(items) - len(remaining)
            if removed:
                self._write(remaining)
            return removed

        with self._lock:
            return self._with_file_lease(do_remove)

    def list(self) -> list[Preapproval]:
        """Return every stored pre-approval (including expired ones)."""
        with self._lock:
            return sorted(self._read(), key=lambda item: (item.name, item.session_key))


def _to_dict(item: Preapproval) -> dict[str, Any]:
    return {
        "name": item.name,
        "session_key": item.session_key,
        "scope": item.scope,
        "created_at": item.created_at,
        "expires_at": item.expires_at,
    }


def _from_dict(entry: dict[str, Any]) -> Preapproval:
    name = entry.get("name")
    session_key = entry.get("session_key")
    scope = entry.get("scope")
    if not isinstance(name, str) or not isinstance(session_key, str) or scope not in ("session", "ttl"):
        raise IntegrityError("pre-approval entry is malformed")
    created_at = entry.get("created_at")
    expires_at = entry.get("expires_at")
    if not isinstance(created_at, (int, float)) or isinstance(created_at, bool):
        raise IntegrityError("pre-approval entry is malformed")
    if expires_at is not None and (not isinstance(expires_at, (int, float)) or isinstance(expires_at, bool)):
        raise IntegrityError("pre-approval entry is malformed")
    return Preapproval(
        name=name,
        session_key=session_key,
        scope=scope,
        created_at=float(created_at),
        expires_at=float(expires_at) if expires_at is not None else None,
    )
