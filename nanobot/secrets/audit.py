"""Audit log for secret leases.

Each entry records the *metadata* of a lease request and its outcome: name,
purpose, requester, outcome. It never contains a secret value or a lease key.
Entries are appended to a JSONL file under the secret-leases root.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from loguru import logger


class AuditLogger:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self,
        *,
        lease_id: str,
        name: str,
        purpose: str,
        requester: str,
        outcome: str,
        detail: str = "",
    ) -> None:
        entry: dict[str, Any] = {
            "ts": time.time(),
            "lease_id": lease_id,
            "name": name,
            "purpose": purpose,
            "requester": requester,
            "outcome": outcome,
        }
        if detail:
            entry["detail"] = detail
        self._write(entry)

    def _write(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False, default=str)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                try:
                    f.flush()
                    os.fsync(f.fileno())
                except OSError as exc:
                    # The line is already written to the file; only the
                    # durability barrier failed. Report it, do not pretend it
                    # never happened.
                    logger.warning("audit log fsync failed: {}: {}", self._path, exc)
