"""The user-only ``/secret`` approval command (v1, WebUI only).

Authorization runs before any metadata is read and before any request or
grant is mutated; every failure is fail-closed.

1. **User turn only** (agent-origin rejection, preserved): an agent-,
   system-, subagent- or automation-originated message is refused before
   anything else.
2. **Authenticated WebUI ingress only** (see
   :mod:`nanobot.secrets.authorization`): the message must arrive on an
   authenticated WebUI connection through the WebUI message route (gateway
   minted ``INBOUND_META_WEBUI_TRUSTED`` provenance), bound to the sender's
   own WebUI chat and running in exactly that chat's session
   (``websocket:<chat_id>``). Other channels, raw or programmatic bus events,
   unauthenticated connections and session-key diversions are all refused
   with a WebUI-only/CLI refusal. If no secure binding exists the command
   reports itself unavailable; it never degrades to a weaker check.
3. **Session scope**: every action is bound to the caller's current session
   (the WebUI chat's session; the same session key the ``secret_lease`` tool
   uses).
   ``list`` shows only that session's pending requests, ``secrets`` only the
   secrets the policy allows for that session, ``approve``/``deny`` only that
   session's own requests, and ``revoke`` only that session's grants (plus
   that session's own live leases). Unknown request ids are
   indistinguishable from cross-session ones, so a caller cannot probe or
   act on another user's or session's state.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from math import ceil
from typing import TYPE_CHECKING

from nanobot.bus.outbound_events import SecretApprovalEntry
from nanobot.secrets.authorization import IngressDecision, authorize_secret_command
from nanobot.secrets.continuation import ApprovedSecretContinuation
from nanobot.secrets.errors import ApprovalError, MasterKeyError, SecretError
from nanobot.secrets.service import get_secret_service

if TYPE_CHECKING:
    from nanobot.command.router import CommandContext
    from nanobot.secrets.grants import ApprovalRequest, Scope
    from nanobot.secrets.service import SecretService

_USAGE = (
    "Usage:\n"
    "  /secret approve <request_id> [once|session|<ttl>]  (default: session)\n"
    "  /secret deny <request_id>\n"
    "  /secret revoke <secret_name>\n"
    "  /secret list [--json]    # this session's requests and active approvals\n"
    "  /secret requests         # pending requests only\n"
    "  /secret secrets [--json] # secrets available to this session"
)

_JSON_FLAG = "--json"

# The subcommands that accept the machine-readable output flag; every other
# argument to them is rejected, so the flag is the only extra argument.
_JSON_SUBCOMMANDS = {"list", "secrets"}

_SUBCOMMANDS = {
    "approve": (1, 2, "approve <request_id> [once|session|<ttl>]"),
    "deny": (1, 1, "deny <request_id>"),
    "revoke": (1, 1, "revoke <secret_name>"),
    "list": (0, 1, "list [--json]"),
    "requests": (0, 0, "requests"),
    "secrets": (0, 1, "secrets [--json]"),
    "list-secrets": (0, 0, "list-secrets"),
}

_NOT_A_USER_TURN = "Secret approvals can only be made by a user `/secret` command."

_CLI_HINT = (
    "Secret approvals are WebUI-only: send `/secret ...` from an authenticated "
    "WebUI conversation. In a terminal, use `nanobot secret` for secret "
    "administration (store, pre-approvals)."
)

_INGRESS_REPLIES: dict[str, str] = {
    "unsupported-channel": _CLI_HINT,
    "not-admitted": (
        "Secret approvals are WebUI-only: this message did not arrive through "
        "an authenticated WebUI conversation, so it cannot grant, deny or "
        "revoke secret access. In a terminal, use `nanobot secret` for secret "
        "administration."
    ),
    "session-not-bound": (
        "Secret approvals must run in the WebUI chat that sent them; this "
        "session is not bound to the caller's WebUI chat."
    ),
}


def _parse_scope(arg: str | None) -> tuple[Scope, int | None]:
    if arg is None:
        return "session", None
    if arg == "once" or arg == "session":
        return arg, None
    try:
        ttl = int(arg)
    except ValueError:
        raise ApprovalError(f"invalid scope {arg!r}; use once, session, or a duration in seconds")
    if ttl <= 0:
        raise ApprovalError("ttl scope requires a positive number of seconds")
    return "ttl", ttl


def _session_request(
    service: SecretService, request_id: str, session_key: str,
) -> ApprovalRequest | None:
    """Return the request only when it belongs to *session_key*.

    Unknown, expired and cross-session requests are indistinguishable, so the
    caller learns nothing about other sessions' state.
    """
    try:
        request = service.grants.get_request(request_id)
    except ApprovalError:
        return None
    return request if request.session_key == session_key else None


def _remaining(deadline: float, now: float) -> str:
    minutes, seconds = divmod(ceil(deadline - now), 60)
    return f"{minutes}m {seconds}s" if minutes else f"{seconds}s"


def _expires_in_s(deadline: float | None, now: float) -> int | None:
    if deadline is None:
        return None
    return max(0, ceil(deadline - now))


def handle_secret_command(
    ctx: "CommandContext",
    *,
    on_approved: Callable[[ApprovedSecretContinuation], None] | None = None,
    on_listed: Callable[[tuple[SecretApprovalEntry, ...]], None] | None = None,
) -> str:
    """Return the reply text for a ``/secret ...`` command.

    Contract: *ctx* is the dispatcher's ``CommandContext`` — ``msg`` the real
    inbound message (transport-set identity fields and gateway-minted
    metadata), ``key`` the session key the command runs in. Authorization
    (user turn, authenticated WebUI ingress) is checked before any metadata
    read or mutation; each action is then bound to the caller's session. The
    dispatcher receives a continuation only after the grant manager commits
    the first successful approval of an eligible request, and *on_listed*
    receives the caller's active approvals (possibly an empty tuple, the
    authoritative signal that none are left) for an authorized WebUI
    ``list`` that does not request ``--json``.
    """
    if not ctx.is_user_turn:
        return _NOT_A_USER_TURN
    decision: IngressDecision = authorize_secret_command(ctx.msg, ctx.key)
    if decision.reason != "ok":
        return _INGRESS_REPLIES[decision.reason]

    sub, *args = ctx.args.split() or ["list"]
    syntax = _SUBCOMMANDS.get(sub)
    if syntax is None:
        return _USAGE
    minimum, maximum, usage = syntax
    if not minimum <= len(args) <= maximum:
        return f"Usage: `/secret {usage}`"
    if sub in _JSON_SUBCOMMANDS and args and args[0] != _JSON_FLAG:
        return f"Usage: `/secret {usage}`"
    as_json = sub in _JSON_SUBCOMMANDS and bool(args)

    try:
        service = get_secret_service()
    except (MasterKeyError, ApprovalError) as exc:
        return f"Secret store is unavailable: {exc}"

    session_key = decision.session_key or ctx.key

    if sub in ("list", "requests"):
        now = time.time()
        requests = [
            req for req in service.pending_requests()
            if req.session_key == session_key
        ]
        approvals = []
        if sub == "list":
            approvals = service.active_approvals(session_key, now=now)
            # The WebUI notice is for the human reader of the plain reply;
            # --json is consumed machine-read and must stay a pure payload.
            # An empty listing is still sent: it authoritatively clears a
            # stale notice in the WebUI.
            if on_listed is not None and not as_json:
                on_listed(tuple(
                    SecretApprovalEntry(
                        name=approval.name, scope=approval.scope,
                        expires_at=approval.expires_at,
                    )
                    for approval in approvals
                ))
        if as_json:
            return json.dumps({
                "pending": [
                    {"id": req.id, "name": req.name, "purpose": req.purpose,
                     "requester": req.requester,
                     "expires_in_s": _expires_in_s(req.expires_at, now)}
                    for req in requests
                ],
                "approvals": [
                    {"name": approval.name, "scope": approval.scope,
                     "expires_in_s": _expires_in_s(approval.expires_at, now)}
                    for approval in approvals
                ],
            }, ensure_ascii=False)
        lines = [
            "Pending secret approval requests:" if requests
            else "No pending secret approval requests in this session."
        ]
        for req in requests:
            scope_hint = f"`/secret approve {req.id} [once|session|<ttl>]`"
            lines.append(
                f"- `{req.id}` | {req.name} | {req.purpose} | from {req.requester} "
                f"| expires in {_remaining(req.expires_at, now)} -> {scope_hint}"
            )
        if sub == "list" and approvals:
            lines.extend(("", "Active secret approvals:"))
            for approval in approvals:
                scope = approval.scope
                if scope == "once":
                    scope = "once (one issuance left)"
                elif approval.expires_at is not None:
                    scope = f"timed (expires in {_remaining(approval.expires_at, now)})"
                lines.append(f"- {approval.name} | {scope}")
        return "\n".join(lines)

    if sub in ("secrets", "list-secrets"):
        entries = [
            entry for entry in service.list_secrets()
            if entry.policy.allows_session(session_key)
        ]
        if as_json:
            return json.dumps({
                "secrets": [
                    {"name": entry.name, "max_ttl": entry.policy.max_ttl,
                     "approval_required": entry.policy.approval_required}
                    for entry in entries
                ],
            }, ensure_ascii=False)
        if not entries:
            return "No secrets are available for this session."
        lines = ["Configured secrets:"]
        for entry in entries:
            flag = "approval-required" if entry.policy.approval_required else "auto"
            lines.append(
                f"- {entry.name} | max_ttl {entry.policy.max_ttl}s | {flag}"
            )
        return "\n".join(lines)

    if sub == "approve":
        request_id = args[0]
        request = _session_request(service, request_id, session_key)
        if request is None:
            return f"Request `{request_id}` not found or already resolved."
        try:
            scope, ttl = _parse_scope(args[1] if len(args) == 2 else None)
            service.approve(request_id, scope, ttl)
        except ApprovalError as exc:
            return f"Approval failed: {exc}"
        target = request.resume_target
        if on_approved is not None and target is not None and target.session_key == session_key:
            on_approved(ApprovedSecretContinuation(request_id, target))
        scope_text = f"{scope} ({ttl}s)" if ttl is not None else scope
        return f"Approved. Secret access granted for scope: {scope_text}."

    if sub == "deny":
        request_id = args[0]
        if not _session_request(service, request_id, session_key):
            return f"Request `{request_id}` not found or already resolved."
        if service.deny(request_id):
            return f"Denied request `{request_id}`."
        return f"Request `{request_id}` not found or already resolved."

    if sub == "revoke":
        name = args[0]
        try:
            count = service.revoke(name, session_key=session_key)
        except (SecretError, OSError) as exc:
            return f"Revoke failed: {exc}"
        return (
            f"Revoked {count} grant(s) for `{name}` in this session and burned its live leases."
            if count
            else f"No active grants to revoke for `{name}` in this session."
        )

    return _USAGE
