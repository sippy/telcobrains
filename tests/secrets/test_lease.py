"""Tests for the per-lease unix-socket unlock server.

These exercise the real socket protocol end to end (connect, send key, read
value) using synthetic values only.
"""

from __future__ import annotations

import os
import socket
import sys
import time
from pathlib import Path

import pytest

from nanobot.secrets.audit import AuditLogger
from nanobot.secrets.errors import LeaseError
from nanobot.secrets.leases import LeaseManager


def test_non_linux_platform_rejected(tmp_path: Path, monkeypatch):
    """The lease service enforces a clear platform boundary at construction:
    on any non-Linux platform it fails closed with no per-call capability
    fallback (AF_UNIX + SO_PEERCRED are guaranteed on Linux)."""
    for platform in ("darwin", "win32"):
        monkeypatch.setattr(sys, "platform", platform)
        with pytest.raises(LeaseError, match="Linux-only"):
            LeaseManager(tmp_path / "leases", AuditLogger(tmp_path / "audit.jsonl"))


@pytest.fixture
def mgr(tmp_path: Path) -> LeaseManager:
    return LeaseManager(tmp_path / "leases", AuditLogger(tmp_path / "audit.jsonl"))


def _read_lease(socket_path: Path, key: str, timeout: float = 3.0) -> bytes | None:
    """Emulate the nbsecret client: connect, send key, read the value."""
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(timeout)
    try:
        conn.connect(str(socket_path))
        conn.sendall((key + "\n").encode("ascii"))
        chunks = bytearray()
        while True:
            data = conn.recv(65536)
            if not data:
                break
            chunks += data
        return bytes(chunks)
    finally:
        conn.close()


def test_single_use_unlock(mgr):
    sock, key = mgr.create_lease("api", "test", 30, value=b"the-value", session_key="s")
    assert _read_lease(sock, key) == b"the-value"
    # lease consumed: the socket is unlinked and value dropped
    assert not sock.exists()
    assert mgr.active() == []


def test_wrong_key_burns_after_limit(tmp_path: Path):
    mgr = LeaseManager(tmp_path / "leases", AuditLogger(tmp_path / "audit.jsonl"), max_failures=3)
    sock, key = mgr.create_lease("api", "test", 30, value=b"v")
    for _ in range(3):
        assert _read_lease(sock, "wrong-key") in (None, b"")
    # after the failure limit the lease is burned and unlinked
    assert not sock.exists()
    assert mgr.active() == []


def test_correct_key_after_failures_still_works(mgr):
    # default max_failures is 3, so a single failure leaves the lease live
    sock, key = mgr.create_lease("api", "test", 30, value=b"v")
    assert _read_lease(sock, "nope") in (None, b"")
    # lease still live; the real key still unlocks it
    assert _read_lease(sock, key) == b"v"
    assert not sock.exists()


def test_uid_mismatch_rejected(mgr, monkeypatch):
    # A client whose peer uid differs from the gateway uid must be denied and
    # never get the value (simulated at the peer-cred layer: construction with
    # a foreign expected_uid is itself rejected -- see below).
    other_uid = os.getuid() + 1 if os.getuid() > 0 else os.getuid() - 1
    monkeypatch.setattr(type(mgr), "_peer_uid", lambda self, conn: other_uid)
    sock, key = mgr.create_lease("api", "test", 30, value=b"secret-v")
    result = _read_lease(sock, key)
    assert result in (None, b"")  # value must never be handed out
    assert mgr.active() != []  # not burned by a single mismatch
    audit = (mgr.lease_dir.parent / "audit.jsonl").read_text()
    assert "peer-uid-mismatch" in audit
    mgr.stop()


def test_expected_uid_owner_check_fails_closed(tmp_path: Path):
    # Fail closed: a manager whose expected uid does not own the lease dir
    # cannot be constructed at all (no silent fallback to a weaker check).
    other_uid = os.getuid() + 1 if os.getuid() > 0 else os.getuid() - 1
    with pytest.raises(LeaseError, match="owned by uid"):
        LeaseManager(
            tmp_path / "leases", AuditLogger(tmp_path / "audit.jsonl"),
            expected_uid=other_uid,
        )


def test_ttl_expiry_unlinks_and_drops(mgr):
    sock, key = mgr.create_lease("api", "test", 0.15, value=b"v")
    time.sleep(0.4)
    assert not sock.exists()
    assert mgr.active() == []


def test_stop_revokes(mgr):
    sock, _key = mgr.create_lease("api", "test", 30, value=b"v")
    assert mgr.active()
    assert mgr.stop("api") == 1
    assert not sock.exists()
    assert mgr.active() == []


def test_create_lease_validation(mgr):
    with pytest.raises(LeaseError):
        mgr.create_lease("api", "t", 30, value=b"")
    with pytest.raises(LeaseError):
        mgr.create_lease("api", "t", 0, value=b"v")
    with pytest.raises(LeaseError):
        mgr.create_lease("api", "t", -5, value=b"v")


def test_dir_and_socket_modes(mgr):
    assert (mgr.lease_dir.stat().st_mode & 0o777) == 0o700
    sock, _ = mgr.create_lease("api", "t", 30, value=b"v")
    assert (sock.stat().st_mode & 0o777) == 0o600
    mgr.stop()


def test_stale_cleanup(tmp_path: Path):
    mgr = LeaseManager(tmp_path / "leases", AuditLogger(tmp_path / "audit.jsonl"))
    stale = mgr.lease_dir / "lease-deadbeef.sock"
    stale.touch()
    assert mgr.cleanup_stale() == 1
    assert not stale.exists()
    # live sockets are preserved
    live, _ = mgr.create_lease("api", "t", 30, value=b"v")
    assert mgr.cleanup_stale() == 0
    assert live.exists()
    mgr.stop()


def test_unique_socket_names(mgr):
    a, _ = mgr.create_lease("api", "t", 30, value=b"a")
    b, _ = mgr.create_lease("api", "t", 30, value=b"b")
    assert a != b
    mgr.stop()


class _FakeConn:
    """Just enough of a client socket to drive LeaseManager._handle_connection."""

    def __init__(self, key: str, *, sendall_error: bool = False) -> None:
        self._key = key.encode("ascii") + b"\n"
        self._sendall_error = sendall_error
        self.sent = b""
        self.closed = False
        self.timeout: float | None = None

    def settimeout(self, t: float | None) -> None:
        self.timeout = t

    def recv(self, n: int) -> bytes:
        data, self._key = self._key[:n], self._key[n:]
        return data

    def sendall(self, data: bytes) -> None:
        if self._sendall_error:
            raise OSError(32, "Broken pipe")
        self.sent = data

    def close(self) -> None:
        self.closed = True


def test_send_failure_audited_delivery_failed_without_unburn(
    mgr, monkeypatch, tmp_path: Path,
):
    # If the client disconnects mid-delivery, the lease stays consumed (single
    # use is spent, socket unlinked, value dropped) and is NOT unburned or
    # re-offered; the audit records delivery-failed, not success.
    sock, key = mgr.create_lease("api", "test", 30, value=b"v", session_key="s")
    lease = mgr.active()[0]
    monkeypatch.setattr(type(mgr), "_peer_uid", lambda self, conn: os.getuid())
    conn = _FakeConn(key, sendall_error=True)
    mgr._handle_connection(lease, conn)

    assert conn.sent == b"" and conn.closed
    assert lease.used and lease.value == b""
    assert not sock.exists()
    assert mgr.active() == []
    audit = (tmp_path / "audit.jsonl").read_text()
    assert "delivery-failed" in audit
    assert '"outcome": "success"' not in audit


def test_successful_delivery_still_audited_success(mgr, monkeypatch):
    sock, key = mgr.create_lease("api", "test", 30, value=b"v", session_key="s")
    lease = mgr.active()[0]
    monkeypatch.setattr(type(mgr), "_peer_uid", lambda self, conn: os.getuid())
    conn = _FakeConn(key)
    mgr._handle_connection(lease, conn)
    assert conn.sent == b"v"
    audit = (mgr.lease_dir.parent / "audit.jsonl").read_text()
    assert '"outcome": "success"' in audit
    assert "delivery-failed" not in audit


def test_cancelled_lease_not_delivered_even_with_correct_key(mgr, monkeypatch):
    # Locked cancellation: a lease burned (stop/revoked) before the handshake
    # commits must never hand out the value, even to a client with the key.
    sock, key = mgr.create_lease("api", "test", 30, value=b"v", session_key="s")
    lease = mgr.active()[0]
    monkeypatch.setattr(type(mgr), "_peer_uid", lambda self, conn: os.getuid())
    with lease._state_lock:
        lease.burned = True  # simulate stop() racing the unlock
    conn = _FakeConn(key)
    mgr._handle_connection(lease, conn)
    # No delivery and no partial consume: the handler must not mark the lease
    # used, so the value is intact until cancellation tears it down.
    assert conn.sent == b"" and conn.closed
    assert not lease.used and lease.value == b"v"
    # Cancellation (stop) tears the burned lease down: unlinked, value dropped.
    assert mgr.stop("api") == 1
    assert not sock.exists()
    assert lease.value == b""
    assert mgr.active() == []


def test_peer_cred_lookup_error_is_explicit_and_not_a_mismatch(
    mgr, monkeypatch, tmp_path: Path,
):
    # A failed SO_PEERCRED lookup is its own failure class and audit reason,
    # never a fallback to "unavailable" or a uid mismatch.
    from nanobot.secrets.errors import PeerCredError

    sock, key = mgr.create_lease("api", "test", 30, value=b"v")
    lease = mgr.active()[0]

    def boom(self, conn):
        raise PeerCredError("SO_PEERCRED lookup failed: simulated")

    monkeypatch.setattr(type(mgr), "_peer_uid", boom)
    conn = _FakeConn(key)
    mgr._handle_connection(lease, conn)
    assert conn.sent == b"" and conn.closed
    assert lease.value == b"v" and mgr.active() != []  # not consumed, not burned
    audit = (tmp_path / "audit.jsonl").read_text()
    assert "peer-cred-error" in audit
    assert "peer-uid-mismatch" not in audit
    mgr.stop()


def test_dir_mode_fail_closed(tmp_path: Path, monkeypatch):
    # If the lease dir cannot be made 0700, the manager refuses to start
    # rather than serving leases from a directory with unknown permissions.
    def boom(self, mode):
        raise PermissionError(13, "operation not permitted")

    monkeypatch.setattr(Path, "chmod", boom)
    with pytest.raises(LeaseError, match="0700"):
        LeaseManager(tmp_path / "leases", AuditLogger(tmp_path / "audit.jsonl"))
