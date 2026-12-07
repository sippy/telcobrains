"""Tests for the AEAD crypto layer and master-key handling."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from nanobot.secrets import crypto
from nanobot.secrets.errors import IntegrityError, MasterKeyError


def test_round_trip():
    key = crypto.generate_master_key()
    blob = crypto.encrypt_value(key, "alpha", b"some-value")
    assert crypto.decrypt_value(key, "alpha", blob) == b"some-value"


def test_fresh_nonce_same_value_differs():
    key = crypto.generate_master_key()
    a = crypto.encrypt_value(key, "alpha", b"same")
    b = crypto.encrypt_value(key, "alpha", b"same")
    assert a != b


def test_name_bound_as_aad():
    key = crypto.generate_master_key()
    blob = crypto.encrypt_value(key, "alpha", b"v")
    with pytest.raises(IntegrityError):
        crypto.decrypt_value(key, "beta", blob)


def test_tampered_ciphertext_fails():
    key = crypto.generate_master_key()
    blob = bytearray(crypto.encrypt_value(key, "alpha", b"v"))
    blob[-1] ^= 0xFF
    with pytest.raises(IntegrityError):
        crypto.decrypt_value(key, "alpha", bytes(blob))


def test_wrong_key_fails():
    blob = crypto.encrypt_value(crypto.generate_master_key(), "alpha", b"v")
    with pytest.raises(IntegrityError):
        crypto.decrypt_value(crypto.generate_master_key(), "alpha", blob)


def test_key_length_enforced():
    with pytest.raises(MasterKeyError):
        crypto.encrypt_value(b"short", "alpha", b"v")


def _write_key(path: Path, mode: int) -> None:
    path.write_bytes(os.urandom(32))
    path.chmod(mode)


def test_master_key_mode_checked(tmp_path):
    good = tmp_path / "good.key"
    _write_key(good, 0o600)
    assert len(crypto.load_master_key(good)) == 32

    for bad_mode in (0o644, 0o640, 0o755, 0o604):
        bad = tmp_path / f"bad{bad_mode}.key"
        _write_key(bad, bad_mode)
        with pytest.raises(MasterKeyError):
            crypto.load_master_key(bad)


def test_master_key_owner_checked(tmp_path, monkeypatch):
    path = tmp_path / "owner.key"
    _write_key(path, 0o600)
    real_uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real_uid + 1)
    with pytest.raises(MasterKeyError):
        crypto.load_master_key(path)


def test_master_key_missing_and_short(tmp_path):
    with pytest.raises(MasterKeyError):
        crypto.load_master_key(tmp_path / "nope.key")
    short = tmp_path / "short.key"
    _write_key(short, 0o600)
    short.write_bytes(b"only-eight-bytes"[:8])
    with pytest.raises(MasterKeyError):
        crypto.load_master_key(short)


def test_create_master_key_file_mode_and_no_overwrite(tmp_path):
    path = tmp_path / "new.key"
    crypto.create_master_key_file(path)
    assert (path.stat().st_mode & 0o777) == 0o600
    assert len(path.read_bytes()) == 32
    with pytest.raises(MasterKeyError):
        crypto.create_master_key_file(path)
