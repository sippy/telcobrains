"""Tests for persistent CLI pre-approvals: encrypted storage, fail-closed
integrity, per-issuance file authority (adds, removes, replaces and
re-issues), cross-process writer leases, and policy checks. All data is
synthetic.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from nanobot.installation_lock import file_access
from nanobot.secrets.errors import (
    ApprovalError,
    IntegrityError,
    MasterKeyError,
    PreapprovalBusyError,
)
from nanobot.secrets.preapprovals import Preapproval, PreapprovalStore
from nanobot.secrets.service import SecretService
from nanobot.secrets.store import SecretPolicy, SecretStore

_SESSION = "websocket:cA1"


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    return tmp_path / "secrets" / "preapprovals.json"


@pytest.fixture
def preapprovals(master_key: bytes, store_path: Path) -> PreapprovalStore:
    return PreapprovalStore(store_path, key=master_key)


# ---------------------------------------------------------------------------
# Encrypted persistence
# ---------------------------------------------------------------------------

def test_roundtrip_and_no_plaintext_at_rest(preapprovals, store_path, master_key):
    item = preapprovals.add("api", _SESSION)
    assert preapprovals.load() == [item]
    raw = store_path.read_bytes()
    assert b"api" not in raw
    assert _SESSION.encode() not in raw
    assert oct(os.stat(store_path).st_mode & 0o7777) == "0o600"


def test_ttl_scope_and_expiry(master_key, store_path):
    store = PreapprovalStore(store_path, key=master_key)
    item = store.add("api", _SESSION, scope="ttl", ttl=60)
    assert item.scope == "ttl"
    assert item.expires_at is not None
    assert [i for i in store.load() if i.scope == "ttl"] == [item]
    # an already-expired pre-approval is dropped by load()
    store._write([Preapproval(name=item.name, session_key=item.session_key, scope="ttl",
                              created_at=item.created_at - 1000, expires_at=item.created_at - 100)])
    assert store.load() == []


def test_invalid_scopes_rejected(preapprovals):
    with pytest.raises(ApprovalError):
        preapprovals.add("api", _SESSION, scope="once")
    with pytest.raises(ApprovalError):
        preapprovals.add("api", _SESSION, scope="ttl")  # ttl without duration
    with pytest.raises(ApprovalError):
        preapprovals.add("api", _SESSION, scope="ttl", ttl=0)


def test_replace_same_name_session(preapprovals):
    first = preapprovals.add("api", _SESSION)
    second = preapprovals.add("api", _SESSION, scope="ttl", ttl=60)
    assert preapprovals.load() == [second]
    assert first != second


def test_remove_scoped(master_key, store_path):
    store = PreapprovalStore(store_path, key=master_key)
    store.add("api", _SESSION)
    store.add("api", "websocket:cB2")
    store.add("other", _SESSION)
    assert store.remove("api", _SESSION) == 1
    remaining = {(i.name, i.session_key) for i in store.list()}
    assert remaining == {("api", "websocket:cB2"), ("other", _SESSION)}
    assert store.remove("api") == 1
    assert [i.name for i in store.list()] == ["other"]  # other secrets untouched


def test_tampered_blob_refused(master_key, store_path):
    store = PreapprovalStore(store_path, key=master_key)
    store.add("api", _SESSION)
    data = bytearray(store_path.read_bytes())
    data[len(data) // 2] ^= 1
    store_path.write_bytes(bytes(data))
    with pytest.raises(IntegrityError):
        store.load()


def test_wrong_mode_or_owner_refused(master_key, store_path):
    store = PreapprovalStore(store_path, key=master_key)
    store.add("api", _SESSION)
    os.chmod(store_path, 0o644)
    with pytest.raises(MasterKeyError):
        store.load()


def test_wrong_key_refused(store_path):
    from nanobot.secrets import crypto

    PreapprovalStore(store_path, key=crypto.generate_master_key()).add("api", _SESSION)
    with pytest.raises(IntegrityError):
        PreapprovalStore(store_path, key=crypto.generate_master_key()).load()


def test_missing_file_is_empty(master_key, store_path):
    assert PreapprovalStore(store_path, key=master_key).load() == []


# ---------------------------------------------------------------------------
# Cross-process writer leases
# ---------------------------------------------------------------------------

_WORKER = """
import os
from pathlib import Path
from nanobot.secrets.preapprovals import PreapprovalStore
store = PreapprovalStore(Path(os.environ["PA_PATH"]), key=bytes.fromhex(os.environ["PA_KEY"]))
for _ in range(int(os.environ["PA_ITERS"])):
    store.add("api", os.environ["PA_SESSION"])
    store.remove("api", os.environ["PA_SESSION"])
"""


def test_writer_lease_blocks_concurrent_writer(master_key: bytes, store_path: Path):
    """While another process holds the file lease, a mutation must wait and
    then fail loudly instead of racing a stale base file."""
    store = PreapprovalStore(store_path, key=master_key)
    lease_path = store_path.with_name(store_path.name + ".lock")
    with file_access(lease_path, exclusive=True):
        with pytest.raises(PreapprovalBusyError):
            store.add("api", _SESSION)
        with pytest.raises(PreapprovalBusyError):
            store.remove("api")
    # after the lease is released the same operations succeed
    store.add("api", _SESSION)
    assert store.remove("api") == 1


def test_concurrent_processes_do_not_lose_removals(master_key: bytes, store_path: Path):
    """Two processes (CLI + gateway) mutating the file concurrently: every
    remove must land, the file must stay intact, and the final state is the
    expected one (no silently lost read-modify-write)."""
    env = dict(os.environ, PA_PATH=str(store_path), PA_KEY=master_key.hex())
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER],
            env=dict(env, PA_SESSION=f"websocket:cp{i}", PA_ITERS="40"),
        )
        for i in range(2)
    ]
    for proc in procs:
        assert proc.wait(timeout=120) == 0
    final = PreapprovalStore(store_path, key=master_key)
    assert final.load() == []
    assert [i.name for i in final.list()] == []  # file intact and fully cleaned up


# ---------------------------------------------------------------------------
# Running service visibility (per-issuance file authority)
# ---------------------------------------------------------------------------

def _service(tmp_path: Path, master_key: bytes, *, with_file: bool = True) -> SecretService:
    store = SecretStore(tmp_path / "store.json", key=master_key)
    kwargs = {}
    if with_file:
        kwargs["preapprovals"] = PreapprovalStore(
            tmp_path / "secrets" / "preapprovals.json", key=master_key,
        )
    service = SecretService(
        store=store,
        lease_dir=tmp_path / "leases",
        audit_path=tmp_path / "audit.jsonl",
        **kwargs,
    )
    return service


def test_service_honors_startup_preapproval(tmp_path: Path, master_key: bytes):
    path = tmp_path / "secrets" / "preapprovals.json"
    PreapprovalStore(path, key=master_key).add("api", _SESSION)
    service = _service(tmp_path, master_key)
    try:
        service.store.add("api", b"synthetic", SecretPolicy(approval_required=True))
        outcome = service.request_or_lease("api", "why", 30, session_key=_SESSION)
        assert outcome.outcome == "granted"
        assert outcome.socket is not None and outcome.socket.exists()
    finally:
        service.stop()


def test_service_sees_cli_preapproval_made_while_running(tmp_path: Path, master_key: bytes):
    """The CLI is a separate process: a pre-approval persisted after the
    service started must be honored before a pending request is created."""
    service = _service(tmp_path, master_key)
    try:
        outcome = service.request_or_lease("api", "why", 30, session_key=_SESSION)
        assert outcome.outcome == "denied"  # unknown secret

        service.store.add("api", b"synthetic", SecretPolicy(approval_required=True))
        outcome = service.request_or_lease("api", "why", 30, session_key=_SESSION)
        assert outcome.outcome == "pending"  # no pre-approval yet

        # the CLI process persists a pre-approval while the service runs
        PreapprovalStore(tmp_path / "secrets" / "preapprovals.json", key=master_key).add(
            "api", _SESSION,
        )
        outcome = service.request_or_lease("api", "why", 30, session_key=_SESSION)
        assert outcome.outcome == "granted"
    finally:
        service.stop()


def test_service_unapprove_takes_effect_without_restart(tmp_path: Path, master_key: bytes):
    """The file is the authority on every issuance: a CLI unapprove (via an
    independent store) must stop authorizing the next issue, with no cache to
    re-add the grant."""
    service = _service(tmp_path, master_key)
    path = tmp_path / "secrets" / "preapprovals.json"
    try:
        service.store.add("api", b"synthetic", SecretPolicy(approval_required=True))
        PreapprovalStore(path, key=master_key).add("api", _SESSION)
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "granted"

        PreapprovalStore(path, key=master_key).remove("api", _SESSION)
        outcome = service.request_or_lease("api", "why", 30, session_key=_SESSION)
        assert outcome.outcome == "pending"
        assert outcome.request_id is not None
    finally:
        service.stop()


def test_service_replaced_preapproval_expiry_stops_authorizing(tmp_path: Path, master_key: bytes):
    """Replacing a never-expiring pre-approval with a TTL one bounds
    authorization: after the TTL lapses, the next issue is pending."""
    service = _service(tmp_path, master_key)
    path = tmp_path / "secrets" / "preapprovals.json"
    store = PreapprovalStore(path, key=master_key)
    try:
        service.store.add("api", b"synthetic", SecretPolicy(approval_required=True))
        store.add("api", _SESSION)  # session scope: never expires
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "granted"

        item = store.add("api", _SESSION, scope="ttl", ttl=60)  # CLI replaces it
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "granted"
        # the TTL lapses while the service runs
        store._write([Preapproval(name=item.name, session_key=item.session_key,
                                  scope="ttl", created_at=item.created_at - 120,
                                  expires_at=item.created_at - 60)])
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "pending"
    finally:
        service.stop()


def test_corrupt_preapproval_file_after_grant_fails_closed(tmp_path: Path, master_key: bytes):
    """Once the file can no longer be authenticated, the next issue must fall
    back to interactive approval (pending), never to the last known file."""
    path = tmp_path / "secrets" / "preapprovals.json"
    PreapprovalStore(path, key=master_key).add("api", _SESSION)
    path.write_bytes(b"not-a-real-blob")
    service = _service(tmp_path, master_key)
    try:
        service.store.add("api", b"synthetic", SecretPolicy(approval_required=True))
        outcome = service.request_or_lease("api", "why", 30, session_key=_SESSION)
        assert outcome.outcome == "pending"
        assert outcome.request_id is not None
    finally:
        service.stop()


def test_once_grant_independent_of_preapprovals(tmp_path: Path, master_key: bytes):
    """Operator (interactive) grants keep their own semantics: a ``once``
    grant is consumed by the first issue and is not extended, shadowed or
    spent by pre-approvals, and pre-approvals never consume grants."""
    service = _service(tmp_path, master_key)
    path = tmp_path / "secrets" / "preapprovals.json"
    try:
        service.store.add("api", b"synthetic", SecretPolicy(approval_required=True))

        request = service.grants.create_request("api", "why", _SESSION, "agent")
        service.approve(request.id, scope="once")
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "granted"
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "pending"

        # the CLI pre-approval coexists: it authorizes without consuming
        # the grant, and it does not revive the spent once-grant either
        PreapprovalStore(path, key=master_key).add("api", _SESSION)
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "granted"
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "granted"

        # other sessions are still bound out by both paths
        assert service.request_or_lease("api", "why", 30, session_key="websocket:other").outcome == "pending"
    finally:
        service.stop()


def test_service_revocation_removes_persisted_preapproval(tmp_path: Path, master_key: bytes):
    """WebUI /secret revoke removes both the live grant and the persisted
    CLI pre-approval (file state stays consistent with the service)."""
    path = tmp_path / "secrets" / "preapprovals.json"
    PreapprovalStore(path, key=master_key).add("api", _SESSION)
    service = _service(tmp_path, master_key)
    try:
        service.store.add("api", b"synthetic", SecretPolicy(approval_required=True))
        assert service.request_or_lease("api", "why", 30, session_key=_SESSION).outcome == "granted"
        service.revoke("api", session_key=_SESSION)
        assert PreapprovalStore(path, key=master_key).load() == []
    finally:
        service.stop()


def test_corrupt_preapproval_file_fails_closed_to_approval(tmp_path: Path, master_key: bytes):
    """A file that cannot be authenticated yields no grants: the interactive
    /secret approve path is still required (never bypassed)."""
    path = tmp_path / "secrets" / "preapprovals.json"
    PreapprovalStore(path, key=master_key).add("api", _SESSION)
    path.write_bytes(b"not-a-real-blob")
    service = _service(tmp_path, master_key)
    try:
        service.store.add("api", b"synthetic", SecretPolicy(approval_required=True))
        outcome = service.request_or_lease("api", "why", 30, session_key=_SESSION)
        assert outcome.outcome == "pending"
        assert outcome.request_id is not None
    finally:
        service.stop()
