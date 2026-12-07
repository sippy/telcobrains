"""Tests for the ``nanobot secret`` CLI (add/list/remove/key and the
pre-approval commands approve/unapprove/approvals).

Values are supplied via stdin only; the CLI never reads them from argv.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from nanobot.secrets import paths as secret_paths

runner = CliRunner()


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch):
    """Point every secret-leases artefact at a fresh temp data dir."""
    data_dir = tmp_path / "nanobot-data"
    monkeypatch.setattr(secret_paths, "get_data_dir", lambda: data_dir)
    # make sure no externally-managed key path is in play
    monkeypatch.delenv("NANOBOT_SECRET_MASTER_KEY", raising=False)
    return data_dir


def test_add_then_list(isolated_home):
    result = runner.invoke(secret_app(), ["add", "api_key", "--max-ttl", "60"], input="s3cr3t-value\n")
    assert result.exit_code == 0, result.output
    assert "Added secret" in result.output
    assert "s3cr3t-value" not in result.output

    listing = runner.invoke(secret_app(), ["list"])
    assert listing.exit_code == 0
    assert "api_key" in listing.output
    # list must never show the value
    assert "s3cr3t-value" not in listing.output
    assert "60" in listing.output


def test_list_empty(isolated_home):
    result = runner.invoke(secret_app(), ["list"])
    assert result.exit_code == 0
    assert "No secrets" in result.output


def test_add_rejects_existing_without_overwrite(isolated_home):
    runner.invoke(secret_app(), ["add", "k"], input="v1\n")
    result = runner.invoke(secret_app(), ["add", "k"], input="v2\n")
    assert result.exit_code != 0
    assert "already exists" in result.output
    # overwrite works
    ok = runner.invoke(secret_app(), ["add", "k", "--overwrite"], input="v2\n")
    assert ok.exit_code == 0


def test_add_rejects_invalid_name(isolated_home):
    result = runner.invoke(secret_app(), ["add", "has/slash"], input="v\n")
    assert result.exit_code != 0
    assert "Invalid name" in result.output


def test_add_requires_value(isolated_home):
    result = runner.invoke(secret_app(), ["add", "k"], input="\n")
    assert result.exit_code != 0
    assert "No value" in result.output


def test_remove(isolated_home):
    runner.invoke(secret_app(), ["add", "k"], input="v\n")
    result = runner.invoke(secret_app(), ["remove", "k", "--yes"])
    assert result.exit_code == 0
    assert "Removed secret" in result.output
    listing = runner.invoke(secret_app(), ["list"])
    assert "k" not in listing.output


def test_remove_missing(isolated_home):
    result = runner.invoke(secret_app(), ["remove", "ghost", "--yes"])
    assert result.exit_code != 0
    assert "No such secret" in result.output


def test_key_shows_path_not_content(isolated_home):
    runner.invoke(secret_app(), ["add", "k"], input="v\n")
    result = runner.invoke(secret_app(), ["key"])
    assert result.exit_code == 0
    # the path is shown, marked as existing
    assert "exists" in result.output
    # the raw key bytes must never be printed
    key_path = isolated_home / "secrets" / "master.key"
    assert key_path.exists()
    assert key_path.read_bytes() not in result.output.encode("latin-1", "ignore")
    assert key_path.read_text(errors="ignore").strip() not in result.output


def test_preapproval_lifecycle(isolated_home):
    """approve -> approvals -> unapprove, with policy checks and no value
    or key material in the output."""
    runner.invoke(secret_app(), ["add", "api_key", "--approval", "--max-ttl", "60"], input="s3cr3t-value\n")

    result = runner.invoke(
        secret_app(), ["approve", "api_key", "--session", "websocket:cA1"],
    )
    assert result.exit_code == 0, result.output
    assert "Pre-approved" in result.output
    assert "s3cr3t-value" not in result.output

    listing = runner.invoke(secret_app(), ["approvals"])
    assert listing.exit_code == 0, listing.output
    assert "api_key" in listing.output
    assert "websocket:cA1" in listing.output
    assert "s3cr3t-value" not in listing.output

    removed = runner.invoke(
        secret_app(), ["unapprove", "api_key", "--session", "websocket:cA1", "--yes"],
    )
    assert removed.exit_code == 0, removed.output
    assert "Removed 1 pre-approval" in removed.output
    listing = runner.invoke(secret_app(), ["approvals"])
    assert "No pre-approvals." in listing.output


def test_preapproval_rejects_unknown_secret(isolated_home):
    result = runner.invoke(secret_app(), ["approve", "ghost", "--session", "s:1"])
    assert result.exit_code != 0
    assert "No such secret" in result.output


def test_preapproval_rejects_session_not_allowed_by_policy(isolated_home):
    runner.invoke(
        secret_app(), ["add", "scoped", "--sessions", "websocket:cA1"], input="v\n",
    )
    result = runner.invoke(secret_app(), ["approve", "scoped", "--session", "websocket:cB2"])
    assert result.exit_code != 0
    assert "not allowed for session" in result.output


def test_preapproval_rejects_ttl_over_max_ttl(isolated_home):
    runner.invoke(secret_app(), ["add", "api_key", "--max-ttl", "60"], input="v\n")
    result = runner.invoke(
        secret_app(), ["approve", "api_key", "--session", "s:1", "--ttl", "3600"],
    )
    assert result.exit_code != 0
    assert "exceeds the secret's max TTL" in result.output


def test_preapproval_ttl_grant_persists(isolated_home):
    runner.invoke(secret_app(), ["add", "api_key"], input="v\n")
    result = runner.invoke(
        secret_app(), ["approve", "api_key", "--session", "s:1", "--ttl", "120"],
    )
    assert result.exit_code == 0, result.output
    listing = runner.invoke(secret_app(), ["approvals"])
    assert "ttl" in listing.output


def test_preapproval_unapprove_missing(isolated_home):
    runner.invoke(secret_app(), ["add", "api_key"], input="v\n")
    result = runner.invoke(
        secret_app(), ["unapprove", "api_key", "--session", "s:1", "--yes"],
    )
    assert result.exit_code != 0
    assert "No pre-approval found" in result.output


def secret_app():
    from nanobot.cli.secret import secret_app as _app

    return _app
