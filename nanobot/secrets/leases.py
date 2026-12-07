"""Lease server: private unix sockets that hand out a secret exactly once.

``secret_lease`` returns a ``{socket, key}`` pair. ``socket`` is a per-lease
AF_UNIX socket in a nanobot-owned directory (mode 0700, socket mode 0600,
random name). ``key`` is 256 random bits; nanobot keeps only its SHA-256.

The unlock protocol (one private connection per attempt):

1. The client connects and sends ``key + "\\n"``.
2. The server checks ``SO_PEERCRED`` (peer uid must equal the gateway uid) and
   the key (constant-time hash comparison).
3. On success it writes the secret once, then unlinks the socket and drops the
   lease (the value is removed from memory). On mismatch it closes the
   connection and counts a failure; after a bounded number of failures the
   lease is burned.
4. TTL expiry unlinks the socket and drops the lease.

Concurrent readers are bounded by a semaphore and each read is size-bounded, so
a probing client cannot pin the server or consume the legitimate reply.

Hardened contract:

- The service boundary is Linux: the manager is only constructed when
  ``sys.platform`` is ``"linux"`` (AF_UNIX + ``SO_PEERCRED`` are guaranteed
  there); any other platform fails closed with no per-call capability or
  shape fallback.
- The lease directory must be mode 0700 and owned by the gateway uid; if that
  cannot be guaranteed, the manager refuses to start (fail closed) and the
  service reports itself unavailable.
- Every unlock connection's peer uid is checked with ``SO_PEERCRED`` (peer uid
  must equal the gateway uid, taken directly from ``os.getuid()`` at
  construction). A failed peer-credential *lookup* is an explicit
  ``PeerCredError``, counted and audited under its own reason (``peer-cred-error``)
  rather than being silently treated as a uid mismatch.
- Cancellation (``stop``) and the success handshake compete atomically on the
  lease state lock: a burned/revoked lease is never delivered, even with a
  correct key.
- A delivery failure after the unlock is audited as ``delivery-failed``; the
  lease stays consumed (single use is spent, socket unlinked) and is never
  re-offered ("unburned").
- Benign cleanup treats only ``FileNotFoundError`` as harmless; other
  ``OSError`` cases are raised or logged, never silently dropped.

Byte contract: the server sends the raw value bytes exactly once, with no
framing (``sendall(value)``); the client (``nbsecret`` / ``fetch``) returns
them verbatim -- arbitrary bytes, not just text -- or raises ``ClientError``.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from nanobot.secrets.audit import AuditLogger
from nanobot.secrets.errors import LeaseError, PeerCredError

_CRED_SIZE = 12
_MAX_VALUE_BYTES = 1 << 20
_MAX_KEY_BYTES = 512
_MAX_TOKEN_LEN = 128
_READ_TIMEOUT_S = 5.0
_ACCEPT_TIMEOUT_S = 0.1
_DIR_MODE = 0o700
_SOCKET_MODE = 0o600


@dataclass
class Lease:
    id: str
    name: str
    purpose: str
    session_key: str | None
    requester: str
    socket_path: Path
    key_hash: bytes
    value: bytes
    created_at: float
    expires_at: float
    max_failures: int
    used: bool = False
    burned: bool = False
    failures: int = 0
    _server_socket: socket.socket | None = field(default=None, repr=False, compare=False)
    _reader_sem: threading.BoundedSemaphore | None = field(default=None, repr=False, compare=False)
    _state_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


class LeaseManager:
    """Owns the per-lease sockets and their unlock servers (in-process)."""

    def __init__(
        self,
        lease_dir: Path,
        audit: AuditLogger,
        *,
        max_failures: int = 3,
        max_readers: int = 2,
        expected_uid: int | None = None,
    ) -> None:
        self._lease_dir = lease_dir
        self._audit = audit
        self._max_failures = max(1, max_failures)
        self._max_readers = max(1, max_readers)
        if sys.platform != "linux":
            raise LeaseError(
                "secret leases are Linux-only (AF_UNIX + SO_PEERCRED); "
                f"this platform ({sys.platform}) is not supported and no fallback is allowed"
            )
        self._expected_uid = expected_uid if expected_uid is not None else os.getuid()
        self._leases: dict[str, Lease] = {}
        self._lock = threading.Lock()
        self._lease_dir.mkdir(parents=True, exist_ok=True)
        self._apply_dir_mode()
        self.cleanup_stale()

    @property
    def lease_dir(self) -> Path:
        return self._lease_dir

    @property
    def expected_uid(self) -> int | None:
        return self._expected_uid

    def _apply_dir_mode(self) -> None:
        """Enforce mode 0700 and gateway ownership of the lease dir (fail closed)."""
        try:
            self._lease_dir.chmod(_DIR_MODE)
        except OSError as exc:
            raise LeaseError(
                f"cannot set lease dir {self._lease_dir} to mode 0700: {exc}"
            ) from exc
        info = self._lease_dir.stat()
        if info.st_uid != self._expected_uid:
            raise LeaseError(
                f"lease dir {self._lease_dir} is owned by uid {info.st_uid}, "
                f"not the gateway uid {self._expected_uid}"
            )

    # -- creation ---------------------------------------------------------
    def create_lease(
        self,
        name: str,
        purpose: str,
        ttl: int | float,
        *,
        value: bytes,
        session_key: str | None = None,
        requester: str = "",
    ) -> tuple[Path, str]:
        """Create a single-use lease and start its unlock server.

        Returns ``(socket_path, key_token)``. The value is held in memory only
        until the lease is consumed, expires, or is revoked.
        """
        value = value if isinstance(value, bytes) else bytes(value)
        if not value:
            raise LeaseError("cannot lease an empty secret value")
        if len(value) > _MAX_VALUE_BYTES:
            raise LeaseError("secret value too large for a lease")
        if ttl is None or ttl <= 0:
            raise LeaseError("ttl must be a positive number of seconds")

        key_token = secrets.token_hex(32)
        key_hash = hashlib.sha256(key_token.encode("ascii")).digest()
        lease_id = secrets.token_hex(8)
        socket_path = self._lease_dir / f"lease-{lease_id}.sock"
        server = self._make_server_socket(socket_path)
        now = time.time()
        lease = Lease(
            id=lease_id,
            name=name,
            purpose=purpose,
            session_key=session_key,
            requester=requester,
            socket_path=socket_path,
            key_hash=key_hash,
            value=value,
            created_at=now,
            expires_at=now + float(ttl),
            max_failures=self._max_failures,
            _server_socket=server,
            _reader_sem=threading.BoundedSemaphore(self._max_readers),
        )
        with self._lock:
            self._leases[lease_id] = lease
        thread = threading.Thread(
            target=self._run_server, args=(lease,), name=f"secret-lease-{lease_id}", daemon=True
        )
        thread.start()
        self._audit.record(
            lease_id=lease_id, name=name, purpose=purpose,
            requester=requester, outcome="issued",
        )
        return socket_path, key_token

    def _make_server_socket(self, socket_path: Path) -> socket.socket:
        self._apply_dir_mode()
        self._unlink(socket_path)  # clear any stale file at this random name
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(socket_path))
            server.listen(4)
            os.chmod(socket_path, _SOCKET_MODE)
        except BaseException as exc:
            server.close()
            try:
                self._unlink(socket_path)
            except OSError as cleanup_exc:
                # A non-benign cleanup failure must not mask the original error.
                raise LeaseError(
                    f"lease socket setup failed and cleanup also failed: {cleanup_exc}"
                ) from exc
            raise
        return server

    # -- server loop ------------------------------------------------------
    def _run_server(self, lease: Lease) -> None:
        server = lease._server_socket
        if server is None:
            return
        try:
            while not (lease.used or lease.burned):
                if time.time() >= lease.expires_at:
                    self._finish(lease, outcome="expired", reason="ttl elapsed")
                    break
                server.settimeout(_ACCEPT_TIMEOUT_S)
                try:
                    conn, _addr = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                self._accept_connection(lease, conn)
        finally:
            try:
                server.close()
            except OSError:
                pass

    def _accept_connection(self, lease: Lease, conn: socket.socket) -> None:
        sem = lease._reader_sem
        if sem is None or not sem.acquire(timeout=0):
            # Bounded readers: drop the excess connection rather than queueing.
            self._close_quietly(conn)
            return

        def work() -> None:
            try:
                self._handle_connection(lease, conn)
            finally:
                sem.release()

        threading.Thread(target=work, daemon=True).start()

    def _handle_connection(self, lease: Lease, conn: socket.socket) -> None:
        conn.settimeout(_READ_TIMEOUT_S)
        token = self._read_key_line(conn)
        if token is None:
            self._count_failure(lease, "read-timeout-or-malformed")
            self._close_quietly(conn)
            return

        try:
            peer_uid = self._peer_uid(conn)
        except PeerCredError as exc:
            # Explicit, distinct from a uid mismatch: no fallback identity.
            self._count_failure(lease, f"peer-cred-error: {exc}")
            self._close_quietly(conn)
            return
        if peer_uid != self._expected_uid:
            self._count_failure(lease, f"peer-uid-mismatch({peer_uid})")
            self._close_quietly(conn)
            return

        digest = hashlib.sha256(token.encode("ascii")).digest()
        if not hmac.compare_digest(digest, lease.key_hash):
            self._count_failure(lease, "key-mismatch")
            self._close_quietly(conn)
            return

        # Cancellation (stop/revocation) and the success handshake compete
        # atomically on the state lock: a burned lease is never delivered,
        # even with a correct key.
        with lease._state_lock:
            if lease.used or lease.burned:
                self._close_quietly(conn)
                return
            lease.used = True
        # Consume the lease before client-visible delivery: unlink the socket and
        # drop it from the active set so it cannot be opened again. The plaintext
        # is retained just long enough to deliver it, then dropped. Ordering the
        # unlink ahead of the close means the client can never observe "value
        # received but socket still present".
        self._consume(lease)
        delivered = self._send_value(lease, conn)
        self._close_quietly(conn)
        lease.value = b""  # drop the plaintext from memory
        if delivered:
            self._audit.record(
                lease_id=lease.id, name=lease.name, purpose=lease.purpose,
                requester=lease.requester, outcome="success", detail="unlocked",
            )
        else:
            # The socket is already consumed (single use is spent, the socket is
            # unlinked): the lease is NOT unburned or re-offered; the failed
            # delivery is audited under its own outcome.
            self._audit.record(
                lease_id=lease.id, name=lease.name, purpose=lease.purpose,
                requester=lease.requester, outcome="delivery-failed",
                detail="client socket error after consume",
            )

    def _read_key_line(self, conn: socket.socket) -> str | None:
        buf = bytearray()
        try:
            while not buf.endswith(b"\n") and len(buf) < _MAX_KEY_BYTES:
                chunk = conn.recv(1)
                if not chunk:
                    break
                buf += chunk
        except (socket.timeout, OSError):
            return None
        if not buf or not buf.endswith(b"\n") or len(buf) > _MAX_KEY_BYTES:
            return None
        token = buf[:-1].decode("ascii", "ignore").strip()
        if not token or len(token) > _MAX_TOKEN_LEN:
            return None
        return token

    def _peer_uid(self, conn: socket.socket) -> int:
        """Return the peer uid via SO_PEERCRED, or raise PeerCredError.

        The credential struct on Linux is exactly 12 bytes: three little-endian
        ints (pid, uid, gid). A lookup failure or a malformed reply raises
        ``PeerCredError``; the caller counts and audits it -- there is no
        fallback identity.
        """
        try:
            raw = bytes(conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _CRED_SIZE))
        except OSError as exc:
            raise PeerCredError(f"SO_PEERCRED lookup failed: {exc}") from exc
        if len(raw) != _CRED_SIZE:
            raise PeerCredError(
                f"SO_PEERCRED returned {len(raw)} bytes, expected exactly {_CRED_SIZE}"
            )
        _pid, uid, _gid = struct.unpack("iii", raw)
        return uid

    def _send_value(self, lease: Lease, conn: socket.socket) -> bool:
        """Deliver the raw value bytes once; return True on full delivery."""
        try:
            conn.settimeout(None)
            conn.sendall(lease.value)
        except OSError as exc:
            logger.warning("lease {} value delivery failed: {}", lease.id, exc)
            return False
        return True

    def _count_failure(self, lease: Lease, reason: str) -> None:
        burned = False
        with lease._state_lock:
            lease.failures += 1
            if lease.failures >= lease.max_failures:
                lease.burned = True
                burned = True
        self._audit.record(
            lease_id=lease.id, name=lease.name, purpose=lease.purpose,
            requester=lease.requester, outcome="failure", detail=reason,
        )
        if burned:
            self._finish(lease, outcome="burned", reason=f"{reason} (failure limit)")

    def _consume(self, lease: Lease) -> None:
        """Remove a consumed lease from the active set and unlink its socket.

        Called before the value is handed to the client so the socket cannot be
        re-opened after the unlock is visible. The plaintext is left in place so
        the caller can still deliver it, then drops it afterwards.
        """
        with self._lock:
            if self._leases.get(lease.id) is lease:
                del self._leases[lease.id]
        self._unlink(lease.socket_path)

    def _finish(self, lease: Lease, outcome: str, reason: str) -> None:
        self._consume(lease)
        lease.value = b""  # drop the plaintext from memory
        self._audit.record(
            lease_id=lease.id, name=lease.name, purpose=lease.purpose,
            requester=lease.requester, outcome=outcome, detail=reason,
        )

    # -- lifecycle --------------------------------------------------------
    def stop(self, name: str | None = None, session_key: str | None = None) -> int:
        """Revoke (and unlink) leases.

        All of them when no filter is given; otherwise those matching *name*
        and/or *session_key* (so a session-scoped revoke never burns another
        session's live leases).
        """
        with self._lock:
            targets = [
                lease for lease in self._leases.values()
                if (name is None or lease.name == name)
                and (session_key is None or lease.session_key == session_key)
            ]
        for lease in targets:
            with lease._state_lock:
                lease.burned = True
            self._finish(lease, outcome="revoked", reason="stopped")
        return len(targets)

    def active(self) -> list[Lease]:
        with self._lock:
            return list(self._leases.values())

    def active_names(self) -> list[str]:
        return sorted({lease.name for lease in self.active()})

    def cleanup_stale(self) -> int:
        """Remove socket files in the lease dir not owned by a live lease."""
        with self._lock:
            live = {lease.socket_path for lease in self._leases.values()}
        try:
            entries = list(self._lease_dir.iterdir())
        except OSError as exc:
            raise LeaseError(f"cannot list lease dir {self._lease_dir}: {exc}") from exc
        removed = 0
        for path in entries:
            if not (path.name.startswith("lease-") and path.name.endswith(".sock")
                    and path not in live):
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                continue  # benign: already gone
            except OSError as exc:
                # Not benign: a stale socket we cannot remove is reported, not dropped.
                logger.warning("stale lease socket {} not removed: {}", path, exc)
                continue
            removed += 1
        return removed

    @staticmethod
    def _unlink(path: Path) -> None:
        """Unlink *path*; only ``FileNotFoundError`` is benign. Other OSErrors
        (e.g. permission problems) propagate to the caller."""
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    @staticmethod
    def _close_quietly(conn: socket.socket) -> None:
        try:
            conn.close()
        except OSError:
            pass
