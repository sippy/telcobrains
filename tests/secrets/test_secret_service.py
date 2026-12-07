"""Tests for the SecretService flow: approve, deny, revoke, scoping, audit."""

from __future__ import annotations

import pytest

from nanobot.secrets.errors import ApprovalError
from nanobot.secrets.store import SecretPolicy


def test_auto_secret_issues_leases_immediately(secret_service):
    secret_service.store.add("auto", b"val", SecretPolicy())
    outcome = secret_service.request_or_lease("auto", "need it", 30, session_key="s")
    assert outcome.outcome == "granted"
    assert outcome.socket is not None
    assert outcome.key is not None
    assert outcome.ttl == 30


def test_unknown_secret_denied(secret_service):
    outcome = secret_service.request_or_lease("nope", "t", 30, session_key="s")
    assert outcome.outcome == "denied"


def test_session_scoping_denies_out_of_scope(secret_service):
    secret_service.store.add(
        "scoped", b"v", SecretPolicy(allowed_sessions=("allowed",))
    )
    ok = secret_service.request_or_lease("scoped", "t", 30, session_key="allowed")
    bad = secret_service.request_or_lease("scoped", "t", 30, session_key="other")
    assert ok.outcome == "granted"
    assert bad.outcome == "denied"


def test_ttl_clamped_to_max(secret_service):
    secret_service.store.add("capped", b"v", SecretPolicy(max_ttl=60))
    outcome = secret_service.request_or_lease("capped", "t", 5000, session_key="s")
    assert outcome.outcome == "granted"
    assert outcome.ttl == 60
    # ttl=None uses the max
    outcome2 = secret_service.request_or_lease("capped", "t", None, session_key="s")
    assert outcome2.ttl == 60


def test_approval_required_creates_pending_request(secret_service):
    secret_service.store.add("guarded", b"v", SecretPolicy(approval_required=True))
    outcome = secret_service.request_or_lease("guarded", "why", 30, session_key="s")
    assert outcome.outcome == "pending"
    assert outcome.request_id is not None
    # no lease issued yet
    assert outcome.socket is None and outcome.key is None
    pending = secret_service.pending_requests()
    assert [r.name for r in pending] == ["guarded"]


def test_approve_then_lease_grants_once(secret_service):
    secret_service.store.add("guarded", b"v", SecretPolicy(approval_required=True))
    outcome = secret_service.request_or_lease("guarded", "why", 30, session_key="s")
    grant = secret_service.approve(outcome.request_id, "once")
    assert grant.scope == "once"
    # now a lease can be issued from the same session
    second = secret_service.request_or_lease("guarded", "why", 30, session_key="s")
    assert second.outcome == "granted"
    # once grant consumed
    third = secret_service.request_or_lease("guarded", "why", 30, session_key="s")
    assert third.outcome == "pending"


def test_deny_blocks_lease(secret_service):
    secret_service.store.add("guarded", b"v", SecretPolicy(approval_required=True))
    outcome = secret_service.request_or_lease("guarded", "why", 30, session_key="s")
    assert secret_service.deny(outcome.request_id) is True
    # denied -> next request is pending again, no grant
    again = secret_service.request_or_lease("guarded", "why", 30, session_key="s")
    assert again.outcome == "pending"


def test_approve_unknown_request_raises(secret_service):
    with pytest.raises(ApprovalError):
        secret_service.approve("missing", "session")


def test_revoke_drops_grants_and_burns_leases(secret_service):
    secret_service.store.add("guarded", b"v", SecretPolicy(approval_required=True))
    outcome = secret_service.request_or_lease("guarded", "why", 30, session_key="s")
    secret_service.approve(outcome.request_id, "session")
    lease = secret_service.request_or_lease("guarded", "why", 30, session_key="s")
    assert lease.outcome == "granted"
    assert secret_service.leases.active()
    count = secret_service.revoke("guarded")
    assert count >= 1
    assert secret_service.leases.active() == []
    assert lease.socket is None or not lease.socket.exists()


def test_revoke_scoped_to_session(secret_service):
    """A session-scoped revoke never touches the other session's grant or
    its live lease."""
    secret_service.store.add("guarded", b"v", SecretPolicy(approval_required=True))
    req_a = secret_service.request_or_lease("guarded", "why", 30, session_key="sA")
    req_b = secret_service.request_or_lease("guarded", "why", 30, session_key="sB")
    secret_service.approve(req_a.request_id, "session")
    secret_service.approve(req_b.request_id, "session")
    lease_b = secret_service.request_or_lease("guarded", "why", 30, session_key="sB")
    assert lease_b.outcome == "granted"

    assert secret_service.revoke("guarded", session_key="sA") == 1
    assert secret_service.grants.has_grant("guarded", "sA") is False
    assert secret_service.grants.has_grant("guarded", "sB") is True
    # sB's live lease survives a session-scoped revoke of another session
    assert lease_b.socket.exists()
    assert [lease.name for lease in secret_service.leases.active()] == ["guarded"]
    # sA needs a fresh approval; sB can keep leasing
    assert secret_service.request_or_lease("guarded", "why", 30, session_key="sA").outcome == "pending"
    assert secret_service.request_or_lease("guarded", "why", 30, session_key="sB").outcome == "granted"


def test_value_and_key_registered_in_scrubber(secret_service):
    secret_service.store.add("auto", b"my-secret-value", SecretPolicy())
    outcome = secret_service.request_or_lease("auto", "why", 30, session_key="s")
    assert outcome.key is not None
    assert "my-secret-value" in secret_service.scrubber.values
    assert outcome.key in secret_service.scrubber.values


def test_audit_has_no_value_or_key(secret_service, audit_text):
    secret_service.store.add("guarded", b"topsecret-value", SecretPolicy(approval_required=True))
    outcome = secret_service.request_or_lease("guarded", "because", 30, session_key="s")
    secret_service.approve(outcome.request_id, "once")
    issued = secret_service.request_or_lease("guarded", "because", 30, session_key="s")
    text = audit_text()
    assert "topsecret-value" not in text
    assert "because" in text  # purpose is metadata, allowed
    assert "guarded" in text
    # the freshly issued lease key must not appear in the audit
    assert issued.key is not None
    assert issued.key not in text


def test_list_secrets_never_returns_values(secret_service):
    secret_service.store.add("a", b"visible-plaintext", SecretPolicy())
    entries = secret_service.list_secrets()
    assert [e.name for e in entries] == ["a"]
    for entry in entries:
        assert "visible-plaintext" not in repr(entry)
