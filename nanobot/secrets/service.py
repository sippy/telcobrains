"""Gateway-owned composition of the secret-leases pieces.

A single :class:`SecretService` owns the encrypted store, the in-memory grant
manager, the lease manager (and its sockets), the audit logger, and the session
scrubber. The gateway process keeps exactly one, so the CLI, the ``/secret``
command, and the ``secret_lease`` tool all agree on the same state.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from loguru import logger

from nanobot.secrets.audit import AuditLogger
from nanobot.secrets.continuation import ApprovalResumeTarget
from nanobot.secrets.errors import (
    ApprovalError,
    IntegrityError,
    MasterKeyError,
    SecretError,
    UnknownSecretError,
)
from nanobot.secrets.grants import ApprovalRequest, Grant, GrantManager, Scope
from nanobot.secrets.leases import LeaseManager
from nanobot.secrets.preapprovals import Preapproval, PreapprovalStore
from nanobot.secrets.scrub import Scrubber
from nanobot.secrets.store import SecretEntry, SecretPolicy, SecretStore


@dataclass(frozen=True)
class LeaseOutcome:
    """The result of asking the service for a lease.

    ``outcome`` is one of:
      - ``granted``: a lease was issued (``socket``/``key``/``ttl`` set).
      - ``pending``: approval is required (``request_id`` set).
      - ``denied``: the secret is not available for this session/policy.
    """

    outcome: Literal["granted", "pending", "denied"]
    name: str
    socket: Path | None = None
    key: str | None = None
    ttl: float | None = None
    request_id: str | None = None
    purpose: str = ""
    reason: str = ""
    request_expires_at: float | None = None


class SecretService:
    def __init__(
        self,
        *,
        store: SecretStore,
        lease_dir: Path,
        audit_path: Path,
        max_failures: int = 3,
        max_readers: int = 2,
        expected_uid: int | None = None,
        preapprovals: PreapprovalStore | None = None,
    ) -> None:
        self.store = store
        self.grants = GrantManager()
        self.audit = AuditLogger(audit_path)
        self.leases = LeaseManager(
            lease_dir, self.audit,
            max_failures=max_failures, max_readers=max_readers, expected_uid=expected_uid,
        )
        self.scrubber = Scrubber()
        # CLI pre-approvals: the encrypted file is the authority and is
        # checked directly on every lease request (never imported into the
        # interactive grant cache).
        self.preapprovals = preapprovals

    def _preapproval_allows(self, name: str, session_key: str | None) -> bool:
        """Direct check of the *current* pre-approval file for one issuance.

        Reading the file on every request (no cache) means a CLI
        ``unapprove`` or a lapsed/reduced TTL stops authorizing before the
        next lease. Fail closed toward approval: a file that cannot be read
        or authenticated simply yields no pre-approval (the interactive
        ``/secret approve`` path still works) and is reported, never bypassed.
        """
        return any(
            item.name == name and item.session_key == session_key
            for item in self._load_preapprovals()
        )

    def _load_preapprovals(self) -> list[Preapproval]:
        if self.preapprovals is None:
            return []
        try:
            return self.preapprovals.load()
        except (MasterKeyError, IntegrityError, OSError) as exc:
            logger.warning("secret pre-approvals unavailable: {}", exc)
            return []

    def active_approvals(self, session_key: str, *, now: float) -> list[Grant | Preapproval]:
        """Return approvals usable by this session without changing their state."""
        applicable = {
            entry.name for entry in self.store.list()
            if entry.policy.approval_required and entry.policy.allows_session(session_key)
        }
        approvals: list[Grant | Preapproval] = self.grants.session_grants(session_key, now=now)
        approvals.extend(
            item for item in self._load_preapprovals() if item.session_key == session_key
        )
        return sorted(
            (approval for approval in approvals if approval.name in applicable),
            key=lambda approval: (approval.name, approval.scope, approval.expires_at or 0),
        )

    @property
    def lease_dir(self) -> Path:
        return self.leases.lease_dir

    def list_secrets(self) -> list[SecretEntry]:
        return self.store.list()

    def secret_policy(self, name: str) -> SecretPolicy:
        return self.store.get_policy(name)

    def request_or_lease(
        self,
        name: str,
        purpose: str,
        ttl: int | float | None,
        *,
        session_key: str | None = None,
        requester: str = "",
        resume_target: ApprovalResumeTarget | None = None,
    ) -> LeaseOutcome:
        """Resolve a lease request: deny, request approval, or issue a lease."""
        try:
            policy = self.store.get_policy(name)
        except UnknownSecretError as exc:
            return LeaseOutcome(outcome="denied", name=name, reason=str(exc))

        if not policy.allows_session(session_key):
            return LeaseOutcome(
                outcome="denied", name=name, purpose=purpose,
                reason="this secret is not available for the current session",
            )

        effective_ttl = policy.max_ttl if ttl is None or ttl <= 0 else min(ttl, policy.max_ttl)

        if policy.approval_required:
            # A live interactive grant or a pre-approval in the current file
            # authorizes the issue. The file is re-read on every request
            # (authorize_issue only consumes ``once`` grants, which are never
            # pre-approvals, so the two checks are independent).
            if (
                not self.grants.authorize_issue(name, session_key)
                and not self._preapproval_allows(name, session_key)
            ):
                request = self.grants.create_request(
                    name, purpose, session_key, requester,
                    resume_target=resume_target,
                )
                self.audit.record(
                    lease_id=request.id, name=name, purpose=purpose,
                    requester=requester, outcome="approval-requested",
                )
                return LeaseOutcome(
                    outcome="pending", name=name, request_id=request.id,
                    purpose=purpose, request_expires_at=request.expires_at,
                )

        value = self.store.decrypt(name)
        socket_path, key = self.leases.create_lease(
            name, purpose, effective_ttl, value=value,
            session_key=session_key, requester=requester,
        )
        # The value and the freshly issued key are now sensitive in this session:
        # register them so durable history/logs are scrubbed. The key is still
        # delivered once to the model (the transient lease result); only the
        # durable copies are redacted.
        self.scrubber.add(key)
        self.scrubber.add(value.decode("utf-8", "replace"))
        return LeaseOutcome(
            outcome="granted", name=name, socket=socket_path, key=key,
            ttl=effective_ttl, purpose=purpose,
        )

    def approve(self, request_id: str, scope: Scope, ttl: int | None = None) -> Grant:
        request = self.grants.get_request(request_id)
        grant = self.grants.approve_request(request_id, scope, ttl)
        self.audit.record(
            lease_id=request.id, name=request.name, purpose=request.purpose,
            requester=request.requester, outcome="approved", detail=f"scope={scope}",
        )
        return grant

    def deny(self, request_id: str) -> bool:
        try:
            request = self.grants.get_request(request_id)
        except ApprovalError:
            return False
        ok = self.grants.deny_request(request_id)
        if ok:
            self.audit.record(
                lease_id=request.id, name=request.name, purpose=request.purpose,
                requester=request.requester, outcome="denied",
            )
        return ok

    def revoke(self, name: str, session_key: str | None = None) -> int:
        """Revoke grants for *name*, scoped to *session_key* when given.

        A session-scoped revoke removes only that session's grants and burns
        only that session's own live leases for the secret; it never touches
        other sessions' grants or leases. A global revoke (``session_key=None``)
        removes every grant and burns all live leases for the secret.

        Persisted CLI pre-approvals are removed first: a failure to update the
        file propagates (the in-memory state is left untouched) so a revoked
        pre-approval is never silently re-added by the next refresh.
        """
        if self.preapprovals is not None:
            self.preapprovals.remove(name, session_key)
        revoked = self.grants.revoke(name, session_key)
        self.audit.record(
            lease_id="", name=name, purpose="", requester="",
            outcome="revoked",
            detail=f"grants={revoked}, session={session_key if session_key is not None else 'all'}",
        )
        # Burn live leases for this secret: all of them on a global revoke,
        # only the caller's own session's leases on a session-scoped one.
        self.leases.stop(name, session_key)
        return revoked

    def pending_requests(self) -> list[ApprovalRequest]:
        return self.grants.list_pending_requests()

    def stop(self) -> None:
        self.leases.stop()
        self.scrubber.clear()


_SERVICE: SecretService | None = None
_SERVICE_LOCK = threading.Lock()


def get_secret_service() -> SecretService:
    """Return the process-wide :class:`SecretService`, building it on first use."""
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            from nanobot.secrets import paths

            _SERVICE = SecretService(
                store=SecretStore(paths.get_secrets_store_path(), key_path=paths.get_master_key_path()),
                lease_dir=paths.get_lease_dir(),
                audit_path=paths.get_audit_path(),
                preapprovals=PreapprovalStore(
                    paths.get_preapprovals_path(), key_path=paths.get_master_key_path(),
                ),
            )
        return _SERVICE


def reset_secret_service() -> None:
    """Tear down the process-wide service (tests, gateway shutdown)."""
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is not None:
            _SERVICE.stop()
        _SERVICE = None


def resolve_secret_service() -> "SecretService | None":
    """Best-effort accessor for runtime wiring.

    Returns the process service, or ``None`` when secret leases cannot be used
    (unsupported platform, missing/unreadable key file, unwritable dirs). The
    agent runs fine without secret leases; the tool is simply disabled.
    """
    from loguru import logger

    try:
        return get_secret_service()
    except SecretError as exc:
        logger.warning("secret-leases unavailable: {}", exc)
        return None
    except OSError as exc:
        logger.warning("secret-leases unavailable: {}", exc)
        return None
