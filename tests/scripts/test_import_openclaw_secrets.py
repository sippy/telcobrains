import sqlite3
from contextlib import closing

import pytest

from nanobot.secrets.store import SecretPolicy, SecretStore
from scripts.import_openclaw_secrets import import_secrets, read_secrets


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "openclaw.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE secret_store_entries(scope_kind, scope_id, name, value, kind, deleted_at_ms)"
        )
        db.executemany(
            "INSERT INTO secret_store_entries VALUES ('team', '', ?, ?, ?, ?)",
            [
                ("API_TOKEN", "tok-1", "secret", None),
                ("OLD_TOKEN", "tok-old", "secret", 1),
                ("AWS_KEY", "aws-1", "env", None),
                ("bad name", "x", "secret", None),
            ],
        )
    return path


@pytest.fixture
def store(tmp_path):
    return SecretStore(tmp_path / "secrets.json", key=b"k" * 32)


def test_reads_only_active_entries(source):
    assert set(read_secrets(source)) == {"API_TOKEN", "AWS_KEY", "bad name"}


def test_unknown_name_is_an_error(source):
    with pytest.raises(ValueError, match="OLD_TOKEN"):
        read_secrets(source, ["OLD_TOKEN"])


def test_import_applies_policy_and_skips_invalid_and_existing(source, store):
    policy = SecretPolicy(max_ttl=60, approval_required=True)
    store.add("AWS_KEY", b"keep", SecretPolicy())
    result = import_secrets(source, store, policy)
    assert result == {
        "added": ["API_TOKEN"], "replaced": [],
        "skipped_existing": ["AWS_KEY"], "skipped_invalid": ["bad name"],
    }
    assert store.decrypt("API_TOKEN") == b"tok-1"
    assert store.get_policy("API_TOKEN") == policy
    assert store.decrypt("AWS_KEY") == b"keep"

    result = import_secrets(source, store, policy, overwrite=True)
    assert result["replaced"] == ["API_TOKEN", "AWS_KEY"]
    assert store.decrypt("AWS_KEY") == b"aws-1"


def test_dry_run_writes_nothing(source, store):
    result = import_secrets(source, store, SecretPolicy(), dry_run=True)
    assert result["added"] == ["API_TOKEN", "AWS_KEY"]
    assert not store.has("API_TOKEN")
