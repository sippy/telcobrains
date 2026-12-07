"""Tests for the nbsecret client (fetch + CLI) against a live lease."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from nanobot.secrets import client
from nanobot.secrets.client import fetch
from nanobot.secrets.errors import ClientError
from nanobot.secrets.store import SecretPolicy


@pytest.fixture
def leased_value(secret_service):
    """A single-use lease for a synthetic value; returns (sock, key, value)."""
    secret_service.store.add("cli_secret", b"cli-value-123", SecretPolicy())
    outcome = secret_service.request_or_lease(
        "cli_secret", "test", 30, session_key="s"
    )
    assert outcome.outcome == "granted"
    return outcome.socket, outcome.key, b"cli-value-123"


def test_fetch_returns_value(leased_value):
    sock, key, value = leased_value
    assert fetch(sock, key) == value


def test_fetch_rejects_closed_lease(leased_value):
    sock, key, _ = leased_value
    assert fetch(sock, key) is not None  # consume it
    with pytest.raises(ClientError):
        fetch(sock, key)  # socket is gone after single use


def test_fetch_rejects_bad_key(secret_service):
    secret_service.store.add("k", b"v", SecretPolicy())
    outcome = secret_service.request_or_lease("k", "t", 30, session_key="s")
    # wrong key: the server closes with no data -> ClientError, lease still live
    with pytest.raises(ClientError):
        fetch(outcome.socket, "definitely-wrong")


def test_fetch_empty_key_rejected(secret_service):
    with pytest.raises(ClientError):
        fetch("/nonexistent/sock", "")


def test_main_reads_key_from_stdin(leased_value, capsys, monkeypatch):
    sock, key, value = leased_value
    monkeypatch.setattr("sys.stdin", _FakeStdin(key))
    rc = client.main(["get", str(sock)])
    out = capsys.readouterr().out
    assert rc == 0
    assert value.decode() in out


def test_main_never_takes_key_in_argv(leased_value, capsys, monkeypatch):
    # The key is NOT an argv option: passing only the socket errors cleanly.
    sock, _key, _value = leased_value
    monkeypatch.setattr("sys.stdin", _FakeStdin(""))
    rc = client.main(["get", str(sock)])
    assert rc == 2
    assert "no key" in capsys.readouterr().err


def test_main_from_env(leased_value, capsys, monkeypatch):
    sock, key, value = leased_value
    monkeypatch.setenv("NBSECRET_KEY", key)
    rc = client.main(["get", str(sock), "--from-env"])
    assert rc == 0
    assert value.decode() in capsys.readouterr().out


def test_cli_subprocess_roundtrip(leased_value, tmp_path):
    """Run nbsecret as a real subprocess to prove the key travels via stdin only."""
    sock, key, value = leased_value
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-m", "nanobot.secrets.client", "get", str(sock)],
        input=(key + "\n").encode("ascii"),
        capture_output=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    assert proc.returncode == 0, proc.stderr.decode()
    assert value.decode() in proc.stdout.decode("utf-8", "replace")


class _FakeStdin:
    def __init__(self, text: str):
        self._text = text
        self.isatty = lambda: False

    def read(self) -> str:
        return self._text

def test_fetch_returns_exact_bytes_including_non_utf8(secret_service):
    """Byte contract: the client returns the raw value bytes verbatim
    (arbitrary bytes, not just text)."""
    value = bytes(range(256))  # includes NUL and non-UTF-8 bytes
    secret_service.store.add("raw", value, SecretPolicy())
    outcome = secret_service.request_or_lease("raw", "t", 30, session_key="s")
    assert fetch(outcome.socket, outcome.key) == value
