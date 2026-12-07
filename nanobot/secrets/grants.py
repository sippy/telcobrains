"""In-memory approval grants and pending approval requests.

Grants live in gateway memory only: they drop on restart and are never written
to disk (so a restart is always a safe revocation). A grant is a *grant*, not a
lease: it lets later ``secret_lease`` calls for a secret issue without a prompt
within its scope, but every lease is still single-use with its own socket, key
and TTL.

Scopes (chosen by the user at approval time; the agent cannot widen them):

- ``once``    -- consumed by the first lease issued.
- ``session`` -- (default) leases may issue for the approving session.
- ``ttl``     -- leases may issue for the approving session until *ttl* seconds
  have elapsed since approval.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Literal

from nanobot.secrets.continuation import ApprovalResumeTarget
from nanobot.secrets.errors import ApprovalError

Scope = Literal["once", "session", "ttl"]
SCOPES: tuple[str, ...] = ("once", "session", "ttl")

_REQUEST_TTL_S = 300
_GRANT_TTL_MAX_S = 86400


@dataclass
class ApprovalRequest:
    id: str
    name: str
    purpose: str
    session_key: str | None
    requester: str
    created_at: float
    expires_at: float
    status: Literal["pending", "approved", "denied", "expired"] = "pending"
    resume_target: ApprovalResumeTarget | None = field(default=None, repr=False)


@dataclass
class Grant:
    name: str
    scope: Scope
    session_key: str | None
    expires_at: float | None = None
    consumed: bool = field(default=False)

    def is_live(self, now: float) -> bool:
        if self.scope == "once" and self.consumed:
            return False
        if self.scope == "ttl" and self.expires_at is not None and self.expires_at <= now:
            return False
        return True


class GrantManager:
    """Thread-safe in-memory owner of pending requests and approval grants."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[str, ApprovalRequest] = {}
        self._grants: list[Grant] = []

    # -- pending requests -------------------------------------------------
    def create_request(
        self,
        name: str,
        purpose: str,
        session_key: str | None,
        requester: str,
        ttl: int = _REQUEST_TTL_S,
        *,
        resume_target: ApprovalResumeTarget | None = None,
    ) -> ApprovalRequest:
        request = ApprovalRequest(
            id=secrets.token_hex(6),
            name=name,
            purpose=purpose,
            session_key=session_key,
            requester=requester,
            created_at=time.time(),
            expires_at=time.time() + ttl,
            resume_target=resume_target,
        )
        with self._lock:
            self._gc()
            self._requests[request.id] = request
        return request

    def get_request(self, request_id: str) -> ApprovalRequest:
        with self._lock:
            self._gc()
            request = self._requests.get(request_id)
            if request is None:
                raise ApprovalError(f"unknown or expired approval request: {request_id}")
            return request

    def list_requests(self) -> list[ApprovalRequest]:
        with self._lock:
            self._gc()
            return sorted(self._requests.values(), key=lambda r: r.created_at)

    def list_pending_requests(self) -> list[ApprovalRequest]:
        """Snapshot unresolved requests without changing requests or grants."""
        with self._lock:
            now = time.time()
            return sorted(
                (replace(request) for request in self._requests.values()
                 if request.status == "pending" and request.expires_at > now),
                key=lambda request: request.created_at,
            )

    def approve_request(
        self, request_id: str, scope: Scope, ttl: int | None = None
    ) -> Grant:
        if scope not in SCOPES:
            raise ApprovalError(f"invalid scope {scope!r}; expected one of {SCOPES}")
        with self._lock:
            self._gc()
            request = self._requests.get(request_id)
            if request is None or request.status != "pending":
                raise ApprovalError(f"unknown or already-resolved request: {request_id}")
            if scope == "ttl":
                if ttl is None or ttl <= 0:
                    raise ApprovalError("scope 'ttl' requires a positive duration in seconds")
                ttl = min(ttl, _GRANT_TTL_MAX_S)
                expires_at = time.time() + ttl
            else:
                expires_at = None
            grant = Grant(
                name=request.name,
                scope=scope,
                session_key=request.session_key,
                expires_at=expires_at,
            )
            self._grants.append(grant)
            request.status = "approved"
        return grant

    def deny_request(self, request_id: str) -> bool:
        with self._lock:
            self._gc()
            request = self._requests.get(request_id)
            if request is None or request.status != "pending":
                return False
            request.status = "denied"
            return True

    # -- grants -----------------------------------------------------------
    def authorize_issue(self, name: str, session_key: str | None) -> bool:
        """Return whether a lease may issue for *name*/*session*, consuming a
        ``once`` grant when that is the only valid grant.

        Every grant is bound to the session that triggered its approval, so a
        grant issued in one session cannot be spent from another.
        """
        now = time.time()
        with self._lock:
            self._gc()
            matching = [
                g for g in self._grants
                if g.name == name and g.session_key == session_key and g.is_live(now)
            ]
            if not matching:
                return False
            persistent = [g for g in matching if g.scope != "once"]
            if persistent:
                return True
            # Only ``once`` grants remain; consume the first.
            matching[0].consumed = True
            return True

    def has_grant(self, name: str, session_key: str | None) -> bool:
        now = time.time()
        with self._lock:
            self._gc()
            return any(
                g.name == name and g.session_key == session_key and g.is_live(now)
                for g in self._grants
            )

    def revoke(self, name: str, session_key: str | None = None) -> int:
        """Revoke grants for *name*; returns the number removed.

        When *session_key* is given, only grants bound to that session are
        removed: a session-scoped revoke never touches other sessions' grants
        (or grants without a session binding). ``session_key=None`` revokes
        every grant for the name (internal/global use).
        """
        with self._lock:
            before = len(self._grants)
            if session_key is None:
                self._grants = [g for g in self._grants if g.name != name]
            else:
                self._grants = [
                    g for g in self._grants
                    if g.name != name or g.session_key != session_key
                ]
            return before - len(self._grants)

    def active_grants(self, name: str) -> list[Grant]:
        now = time.time()
        with self._lock:
            self._gc()
            return [g for g in self._grants if g.name == name and g.is_live(now)]

    def session_grants(self, session_key: str, *, now: float) -> list[Grant]:
        """Snapshot live approvals without spending or pruning grants."""
        with self._lock:
            return [
                replace(grant) for grant in self._grants
                if grant.session_key == session_key and grant.is_live(now)
            ]

    def _gc(self) -> None:
        now = time.time()
        for rid, request in list(self._requests.items()):
            if request.status == "pending" and request.expires_at <= now:
                request.status = "expired"
        self._grants = [g for g in self._grants if g.is_live(now)]
