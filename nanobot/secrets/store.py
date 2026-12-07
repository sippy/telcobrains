"""Gateway-owned, encrypted-at-rest secret store.

Values are never stored in plaintext: each is an AES-GCM blob bound to its
name (see :mod:`nanobot.secrets.crypto`). ``list`` and the CLI never expose
values, only names and policy. The plaintext is only ever decrypted inside the
gateway process to hand to a live lease.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from loguru import logger

from nanobot.secrets import crypto
from nanobot.secrets.errors import MasterKeyError, UnknownSecretError
from nanobot.utils.helpers import _write_text_atomic  # pyright: ignore[reportPrivateUsage]

_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_STORE_VERSION = 1
_DEFAULT_MAX_TTL_S = 300


def validate_name(name: str) -> str:
    """Return *name* if it is a safe secret identifier, else raise ValueError."""
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(
            "secret name must match [A-Za-z0-9._-]{1,128} and contain no path separators"
        )
    return name


@dataclass(frozen=True)
class SecretPolicy:
    """Per-secret policy. v1 exposes session allowlist, max TTL and approval."""

    max_ttl: int = _DEFAULT_MAX_TTL_S
    approval_required: bool = False
    # ``None`` means any session; otherwise the literal set of session keys.
    allowed_sessions: tuple[str, ...] | None = None

    def allows_session(self, session_key: str | None) -> bool:
        if self.allowed_sessions is None:
            return True
        return session_key is not None and session_key in self.allowed_sessions

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_ttl": self.max_ttl,
            "approval_required": self.approval_required,
            "allowed_sessions": list(self.allowed_sessions) if self.allowed_sessions else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SecretPolicy":
        raw_sessions = data.get("allowed_sessions")
        sessions = (
            tuple(str(s) for s in raw_sessions)
            if isinstance(raw_sessions, list)
            else None
        )
        max_ttl = data.get("max_ttl", _DEFAULT_MAX_TTL_S)
        if isinstance(max_ttl, bool) or not isinstance(max_ttl, int) or max_ttl <= 0:
            max_ttl = _DEFAULT_MAX_TTL_S
        return cls(
            max_ttl=max_ttl,
            approval_required=bool(data.get("approval_required", False)),
            allowed_sessions=sessions,
        )


@dataclass(frozen=True)
class SecretEntry:
    """A store entry without its value: just the name and policy."""

    name: str
    policy: SecretPolicy
    created_at: float | None = None


class SecretStore:
    """Thread-safe, file-backed encrypted secret store."""

    def __init__(
        self,
        path: Path,
        *,
        key: bytes | None = None,
        key_path: Path | None = None,
    ) -> None:
        if key is None and key_path is None:
            raise MasterKeyError("SecretStore requires a master key or key path")
        self._path = path
        self._key = key
        self._key_path = key_path
        self._lock = threading.Lock()

    def _master_key(self) -> bytes:
        if self._key is not None:
            return self._key
        assert self._key_path is not None
        return crypto.load_master_key(self._key_path)

    def _load(self) -> dict[str, Any]:
        path = self._path
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return {"version": _STORE_VERSION, "secrets": {}}
        except json.JSONDecodeError:
            logger.warning("Corrupted secret store, refusing to load: {}", path)
            raise
        except OSError:
            logger.warning("Secret store temporarily unreadable: {}", path)
            raise
        if not isinstance(data, dict):
            raise MasterKeyError("secret store is not a JSON object")
        raw = data.get("secrets")
        data["secrets"] = cast(dict[str, Any], raw) if isinstance(raw, dict) else {}
        return data

    def _save(self, data: dict[str, Any]) -> None:
        path = self._path
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False))

    def add(self, name: str, value: bytes, policy: SecretPolicy) -> SecretEntry:
        """Encrypt and store *value* under *name* (overwriting any existing entry)."""
        validate_name(name)
        if not value:
            raise ValueError("secret value must be non-empty")
        key = self._master_key()
        blob = crypto.encrypt_value(key, name, value)
        with self._lock:
            data = self._load()
            data["secrets"][name] = {
                "blob": base64.b64encode(blob).decode("ascii"),
                "policy": policy.to_dict(),
                "created_at": time.time(),
            }
            self._save(data)
        return SecretEntry(name=name, policy=policy, created_at=data["secrets"][name]["created_at"])

    def remove(self, name: str) -> bool:
        validate_name(name)
        with self._lock:
            data = self._load()
            if name not in data["secrets"]:
                return False
            del data["secrets"][name]
            self._save(data)
            return True

    def has(self, name: str) -> bool:
        validate_name(name)
        with self._lock:
            return name in self._load()["secrets"]

    def get_policy(self, name: str) -> SecretPolicy:
        with self._lock:
            data = self._load()
        entry = data["secrets"].get(name)
        if entry is None:
            raise UnknownSecretError(f"no such secret: {name}")
        return SecretPolicy.from_dict(cast(dict[str, Any], entry.get("policy") or {}))

    def list(self) -> list[SecretEntry]:
        """Return entries (name + policy) for every secret. Never returns values."""
        with self._lock:
            data = self._load()
        entries: list[SecretEntry] = []
        for name, entry in data["secrets"].items():
            entry = cast(dict[str, Any], entry)
            entries.append(
                SecretEntry(
                    name=name,
                    policy=SecretPolicy.from_dict(cast(dict[str, Any], entry.get("policy") or {})),
                    created_at=entry.get("created_at"),
                )
            )
        entries.sort(key=lambda e: e.name)
        return entries

    def decrypt(self, name: str) -> bytes:
        """Decrypt the value for *name*. Gateway-internal only."""
        with self._lock:
            data = self._load()
        entry = data["secrets"].get(name)
        if entry is None:
            raise UnknownSecretError(f"no such secret: {name}")
        entry = cast(dict[str, Any], entry)
        blob = base64.b64decode(entry["blob"])
        return crypto.decrypt_value(self._master_key(), name, blob)
