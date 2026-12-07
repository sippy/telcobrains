"""Tests for the encrypted secret store (add/list/remove/decrypt)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nanobot.secrets import crypto
from nanobot.secrets.errors import UnknownSecretError
from nanobot.secrets.store import SecretPolicy, SecretStore, validate_name


def _store(tmp_path: Path) -> SecretStore:
    path = tmp_path / "secrets.json"
    return SecretStore(path, key=crypto.generate_master_key())


def test_add_list_remove(tmp_path):
    store = _store(tmp_path)
    store.add("api_key", b"value-1", SecretPolicy(approval_required=True))
    entries = store.list()
    assert [e.name for e in entries] == ["api_key"]
    assert entries[0].policy.approval_required is True
    # list never returns a value
    assert not any("value" in repr(e) for e in entries)
    assert store.remove("api_key") is True
    assert store.list() == []
    assert store.remove("api_key") is False


def test_value_is_not_plaintext_on_disk(tmp_path):
    store = _store(tmp_path)
    store.add("db_pass", b"super-secret-password", SecretPolicy())
    raw = store._path.read_text(encoding="utf-8")
    assert "super-secret-password" not in raw
    data = json.loads(raw)
    assert data["secrets"]["db_pass"]["blob"] != "super-secret-password"


def test_round_trip_decrypt(tmp_path):
    store = _store(tmp_path)
    store.add("tok", b"abc123", SecretPolicy())
    assert store.decrypt("tok") == b"abc123"
    with pytest.raises(UnknownSecretError):
        store.decrypt("missing")
    with pytest.raises(UnknownSecretError):
        store.get_policy("missing")


def test_overwrite_changes_value(tmp_path):
    store = _store(tmp_path)
    store.add("k", b"old", SecretPolicy())
    store.add("k", b"new", SecretPolicy())
    assert store.decrypt("k") == b"new"
    assert [e.name for e in store.list()] == ["k"]


def test_empty_value_rejected(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.add("k", b"", SecretPolicy())


@pytest.mark.parametrize(
    "bad_name",
    ["", "has/slash", "has space", "a" * 129, "café", "a*b", "tab\there"],
)
def test_invalid_name_rejected(tmp_path, bad_name):
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.add(bad_name, b"v", SecretPolicy())


def test_name_validation_accepts_safe(tmp_path):
    assert validate_name("A.b-c_9") == "A.b-c_9"


def test_policy_round_trip_and_defaults(tmp_path):
    store = _store(tmp_path)
    store.add("s", b"v", SecretPolicy(max_ttl=60, allowed_sessions=("sess",)))
    policy = store.get_policy("s")
    assert policy.max_ttl == 60
    assert policy.allowed_sessions == ("sess",)
    assert policy.allows_session("sess") is True
    assert policy.allows_session("other") is False
    assert policy.allows_session(None) is False


def test_policy_defaults_when_absent(tmp_path):
    store = _store(tmp_path)
    store.add("s", b"v", SecretPolicy())
    policy = store.get_policy("s")
    assert policy.allows_session("anything") is True
    assert policy.approval_required is False
