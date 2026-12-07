"""Tests for approval grants: scopes, consumption, session binding, revocation."""

from __future__ import annotations

import time

import pytest

from nanobot.secrets.errors import ApprovalError
from nanobot.secrets.grants import GrantManager


def _request(mgr: GrantManager, name="api_key", session="sessA"):
    return mgr.create_request(name, "purpose", session, requester="agent")


def test_once_grant_consumed_after_first_lease():
    mgr = GrantManager()
    req = _request(mgr)
    mgr.approve_request(req.id, "once")
    assert mgr.authorize_issue("api_key", "sessA") is True
    assert mgr.authorize_issue("api_key", "sessA") is False


def test_session_grant_reusable_same_session_only():
    mgr = GrantManager()
    req = _request(mgr)
    mgr.approve_request(req.id, "session")
    assert mgr.authorize_issue("api_key", "sessA") is True
    assert mgr.authorize_issue("api_key", "sessA") is True  # reusable
    # bound to the approving session; another session cannot spend it
    assert mgr.authorize_issue("api_key", "sessB") is False


def test_ttl_grant_expires():
    mgr = GrantManager()
    req = _request(mgr)
    mgr.approve_request(req.id, "ttl", ttl=0.01)
    assert mgr.authorize_issue("api_key", "sessA") is True
    time.sleep(0.02)
    assert mgr.authorize_issue("api_key", "sessA") is False


def test_ttl_grant_requires_positive_ttl():
    mgr = GrantManager()
    req = _request(mgr)
    with pytest.raises(ApprovalError):
        mgr.approve_request(req.id, "ttl", ttl=None)


def test_invalid_scope_rejected():
    mgr = GrantManager()
    req = _request(mgr)
    with pytest.raises(ApprovalError):
        mgr.approve_request(req.id, "forever")  # type: ignore[arg-type]


def test_approve_unknown_or_resolved():
    mgr = GrantManager()
    with pytest.raises(ApprovalError):
        mgr.approve_request("nope", "session")
    req = _request(mgr)
    mgr.approve_request(req.id, "once")
    with pytest.raises(ApprovalError):
        mgr.approve_request(req.id, "once")


def test_deny_resolves_request():
    mgr = GrantManager()
    req = _request(mgr)
    assert mgr.deny_request(req.id) is True
    assert mgr.deny_request(req.id) is False
    # denied request cannot later be approved
    with pytest.raises(ApprovalError):
        mgr.approve_request(req.id, "session")
    assert not mgr.has_grant("api_key", "sessA")


def test_revoke_removes_grants():
    mgr = GrantManager()
    req = _request(mgr)
    mgr.approve_request(req.id, "session")
    mgr.approve_request(_request(mgr).id, "once")
    assert mgr.active_grants("api_key")
    assert mgr.revoke("api_key") == 2
    assert mgr.active_grants("api_key") == []
    assert mgr.authorize_issue("api_key", "sessA") is False
    # revoking an unknown name is a no-op
    assert mgr.revoke("api_key") == 0


def test_revoke_session_scoped():
    mgr = GrantManager()
    req_a = _request(mgr, name="api_key", session="sessA")
    req_b = _request(mgr, name="api_key", session="sessB")
    mgr.approve_request(req_a.id, "session")
    mgr.approve_request(req_b.id, "session")
    # a session-scoped revoke drops only that session's grant
    assert mgr.revoke("api_key", session_key="sessA") == 1
    assert mgr.has_grant("api_key", "sessA") is False
    assert mgr.has_grant("api_key", "sessB") is True
    # revoking a name with no grants in the session is a no-op
    assert mgr.revoke("api_key", session_key="sessC") == 0
    assert mgr.has_grant("api_key", "sessB") is True
    # the global form still removes everything
    assert mgr.revoke("api_key") == 1
    assert mgr.active_grants("api_key") == []


def test_request_expires_and_cannot_be_approved():
    mgr = GrantManager()
    req = mgr.create_request("api_key", "p", "sessA", "agent", ttl=0.01)
    time.sleep(0.02)
    # once expired, the request can no longer be approved
    with pytest.raises(ApprovalError):
        mgr.approve_request(req.id, "session")
    # and it grants nothing
    assert not mgr.has_grant("api_key", "sessA")


def test_purpose_and_requester_recorded():
    mgr = GrantManager()
    req = _request(mgr, name="db", session="s1")
    assert req.name == "db"
    assert req.purpose == "purpose"
    assert req.session_key == "s1"
    assert req.requester == "agent"
    listed = mgr.list_requests()
    assert [r.name for r in listed] == ["db"]
