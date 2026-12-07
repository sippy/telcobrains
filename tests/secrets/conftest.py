from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from nanobot.secrets import crypto
from nanobot.secrets.service import SecretService
from nanobot.secrets.store import SecretPolicy, SecretStore


@pytest.fixture
def master_key() -> bytes:
    return crypto.generate_master_key()


@pytest.fixture
def secret_store(tmp_path: Path, master_key: bytes) -> SecretStore:
    return SecretStore(tmp_path / "store.json", key=master_key)


@pytest.fixture
def secret_service(tmp_path: Path, master_key: bytes) -> SecretService:
    store = SecretStore(tmp_path / "store.json", key=master_key)
    service = SecretService(
        store=store,
        lease_dir=tmp_path / "leases",
        audit_path=tmp_path / "audit.jsonl",
    )
    yield service
    service.stop()


@pytest.fixture
def add_secret(secret_store: SecretStore):
    """Add a synthetic secret and return its name. No real credentials."""
    def _add(name: str, value: str, **policy_kwargs) -> str:
        policy = SecretPolicy(**policy_kwargs)
        secret_store.add(name, value.encode("utf-8"), policy)
        return name

    return _add


@pytest.fixture
def audit_text(secret_service: SecretService) -> Iterator[callable]:
    """Return a callable that reads the audit log as text."""
    def _read() -> str:
        path = secret_service.audit.path
        return path.read_text() if path.exists() else ""

    yield _read
