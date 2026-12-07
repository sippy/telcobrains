"""Tests for the user-only /secret approval command and its v1 WebUI-only
ingress authorization.

Allowed cases use a real ``CommandContext`` (the same shape the command
router dispatches) with the gateway-minted WebUI trusted-ingress provenance
(the real authenticated-websocket end-to-end path is covered by
``test_webui_ingress.py``). Denied cases cover: other channels (Telegram,
system/agent), raw or programmatic bus events, a provenance marker that does
not bind the message's chat, unauthenticated WebUI connections (no marker),
session-key overrides, non-user turns (agent, automation, and the agent's
session-message tool with ``input_role="user"``), and cross-session
metadata/mutation. Denied cases assert the grant/request state is untouched
and replies carry no other user's or session's metadata. All data is
synthetic.
"""

from __future__ import annotations

import json
import time

import pytest

from nanobot.agent.loop import command_is_user_turn
from nanobot.bus.events import INBOUND_META_WEBUI_TRUSTED, InboundMessage, WebUITrusted
from nanobot.bus.outbound_events import SecretApprovalEntry, SecretApprovalsListedEvent
from nanobot.command.builtin import cmd_secret
from nanobot.command.router import CommandContext
from nanobot.secrets import command as secret_command
from nanobot.secrets.preapprovals import PreapprovalStore
from nanobot.secrets.store import SecretPolicy

_CHAT_A = "cA1"
_CHAT_B = "cB2"
_SESSION_A = f"websocket:{_CHAT_A}"
_SESSION_B = f"websocket:{_CHAT_B}"


@pytest.fixture
def svc(secret_service, monkeypatch):
    """Point the command at the isolated service fixture."""
    monkeypatch.setattr(secret_command, "get_secret_service", lambda: secret_service)
    return secret_service


class _StubLoop:
    """Records the bus events and continuations the dispatcher would queue."""

    def __init__(self) -> None:
        self.published: list[tuple[str, str, object]] = []
        self.continuations: list[tuple[str, object]] = []
        self.bus = self  # the dispatcher publishes on the loop's message bus

    async def publish_event(self, event, *, channel, chat_id, metadata=None):
        self.published.append((channel, chat_id, event))

    async def enqueue_secret_continuation(self, chat_id, continuation):
        self.continuations.append((chat_id, continuation))


def _ctx(
    args: str,
    *,
    chat_id: str = _CHAT_A,
    channel: str = "websocket",
    sender_id: str = "webui-client",
    is_user_turn: bool = True,
    trusted: bool = True,
    trusted_chat: str | None = None,
    session_key_override: str | None = None,
) -> CommandContext:
    """Build the dispatcher's CommandContext for an inbound /secret message.

    ``trusted=True`` mirrors a message admitted by the WebUI message route on
    an authenticated WebUI connection: it carries the gateway-minted
    ``INBOUND_META_WEBUI_TRUSTED`` provenance bound to the admitted chat.
    ``trusted_chat`` lets a test forge a marker that binds a *different* chat
    than the message carries (a cross-chat replay).
    """
    text = f"/secret {args}" if args else "/secret"
    metadata: dict = {}
    if trusted:
        metadata[INBOUND_META_WEBUI_TRUSTED] = WebUITrusted(
            chat_id=trusted_chat if trusted_chat is not None else chat_id
        )
    msg = InboundMessage(
        channel=channel,
        sender_id=sender_id,
        chat_id=chat_id,
        content=text,
        metadata=metadata,
        session_key_override=session_key_override,
    )
    return CommandContext(
        msg=msg,
        session=None,
        key=msg.session_key,
        raw=text,
        args=args,
        loop=_StubLoop(),
        is_user_turn=is_user_turn,
    )


def _pending(svc, name="guarded", session=_SESSION_A, purpose="because the job needs it"):
    svc.store.add(name, b"synthetic-value", SecretPolicy(approval_required=True))
    outcome = svc.request_or_lease(name, purpose, 30, session_key=session, requester=f"agent:{session}")
    assert outcome.outcome == "pending"
    return outcome.request_id


async def _run(ctx) -> str:
    reply = await cmd_secret(ctx)
    return reply.content


# ---------------------------------------------------------------------------
# Allowed path (real WebUI provenance, real dispatcher context)
# ---------------------------------------------------------------------------

async def test_allowed_path_with_webui_provenance(svc):
    """A /secret command from an authenticated WebUI conversation is
    authorized end to end."""
    rid = _pending(svc)
    out = await _run(_ctx(f"approve {rid}"))
    assert "Approved" in out
    assert svc.grants.has_grant("guarded", _SESSION_A) is True


def test_provenance_marker_is_the_binding_gate(svc):
    """The provenance check is the binding gate: a marker that binds the
    message's chat authorizes, the identical message without it refuses."""
    allowed = secret_command.handle_secret_command(_ctx("list"))
    assert allowed == "No pending secret approval requests in this session."
    denied = secret_command.handle_secret_command(_ctx("list", trusted=False))
    assert "WebUI-only" in denied


# ---------------------------------------------------------------------------
# Denied: other channels (WebUI-only refusal with CLI pointer)
# ---------------------------------------------------------------------------

def test_telegram_channel_refused(svc):
    """No chat channel may approve secrets in v1: even a perfectly
    well-formed private Telegram message is refused."""
    rid = _pending(svc)
    out = secret_command.handle_secret_command(
        _ctx(f"approve {rid}", channel="telegram", sender_id="111", chat_id="111", trusted=False)
    )
    assert "WebUI-only" in out
    assert "nanobot secret" in out
    assert svc.grants.get_request(rid).status == "pending"
    assert svc.grants.has_grant("guarded", "telegram:111") is False


def test_system_channel_refused_even_on_user_turn(svc):
    """The system channel (agent session-message tool, subagent
    announcements) never carries a trusted human principal, even when the
    message technically parses as a user turn."""
    rid = _pending(svc)
    out = secret_command.handle_secret_command(
        _ctx(f"approve {rid}", channel="system", sender_id="session", chat_id="t:t",
             trusted=False, session_key_override="t:t")
    )
    assert "WebUI-only" in out
    assert svc.grants.get_request(rid).status == "pending"


def test_unknown_channel_refused(svc):
    out = secret_command.handle_secret_command(
        _ctx("list", channel="discord", sender_id="u", chat_id="c", trusted=False)
    )
    assert "WebUI-only" in out


# ---------------------------------------------------------------------------
# Denied: raw / programmatic events, forged or mismatched provenance
# ---------------------------------------------------------------------------

def test_raw_programmatic_event_denied(svc):
    """A raw bus publish (websocket channel, valid chat, but no
    gateway-minted provenance) is refused."""
    rid = _pending(svc)
    out = secret_command.handle_secret_command(_ctx(f"approve {rid}", trusted=False))
    assert "WebUI-only" in out
    assert svc.grants.get_request(rid).status == "pending"
    assert svc.grants.has_grant("guarded", _SESSION_A) is False


def test_raw_event_cannot_list_metadata(svc):
    rid_a = _pending(svc, session=_SESSION_A)
    rid_b = _pending(svc, name="other", session=_SESSION_B, purpose="another need")
    out = secret_command.handle_secret_command(_ctx("list", trusted=False))
    assert "WebUI-only" in out
    for needle in (rid_a, rid_b, "guarded", "other", "another need"):
        assert needle not in out


def test_foreign_chat_provenance_denied(svc):
    """A provenance marker that binds another chat cannot be used for this
    message (cross-chat replay)."""
    rid = _pending(svc)
    out = secret_command.handle_secret_command(
        _ctx(f"approve {rid}", trusted_chat=_CHAT_B)
    )
    assert "WebUI-only" in out
    assert svc.grants.get_request(rid).status == "pending"


def test_malformed_provenance_denied(svc):
    """Only the typed gateway capability authorizes: any ordinary value under
    the key is refused — including a marker-shaped dict that is exactly right
    for this chat (a raw/programmatic event's forged provenance)."""
    rid = _pending(svc)
    for bad in (
        True, "cA1",
        {"chat_id": None}, {"other": _CHAT_A},
        # The critical regression: a JSON-shaped dict binding the message's own
        # chat is still denied — provenance is the WebUITrusted type, not a dict.
        {"chat_id": _CHAT_A},
    ):
        msg = InboundMessage(
            channel="websocket", sender_id="webui-client", chat_id=_CHAT_A,
            content=f"/secret approve {rid}",
            metadata={INBOUND_META_WEBUI_TRUSTED: bad},
        )
        ctx = CommandContext(
            msg=msg, session=None, key=msg.session_key, raw=msg.content,
            args=f"approve {rid}", loop=_StubLoop(), is_user_turn=True,
        )
        assert "WebUI-only" in secret_command.handle_secret_command(ctx)
    assert svc.grants.get_request(rid).status == "pending"


def test_invalid_chat_id_denied(svc):
    """Provenance bound to a chat id that is not a valid WebUI chat id is
    refused (the marker and the message would not match any real chat)."""
    out = secret_command.handle_secret_command(
        _ctx("list", chat_id="bad chat id!", trusted=True)
    )
    assert "WebUI-only" in out


# ---------------------------------------------------------------------------
# Denied: session not exactly bound to websocket:<chat_id>
# ---------------------------------------------------------------------------

def test_session_key_override_refused(svc):
    """A message diverted to an override session is not bound to the
    caller's WebUI chat: refused."""
    rid = _pending(svc, session="websocket:cA1:topic:7")
    out = secret_command.handle_secret_command(
        _ctx(f"approve {rid}", session_key_override="websocket:cA1:topic:7")
    )
    assert "not bound" in out
    assert svc.grants.get_request(rid).status == "pending"


def test_dispatcher_key_mismatch_refused(svc):
    """The authorization binds the *dispatcher* session key: a dispatcher
    running the command in a different key than the message's chat refuses
    even with valid provenance."""
    rid = _pending(svc)
    msg = InboundMessage(
        channel="websocket", sender_id="webui-client", chat_id=_CHAT_A,
        content=f"/secret approve {rid}",
        metadata={INBOUND_META_WEBUI_TRUSTED: WebUITrusted(chat_id=_CHAT_A)},
    )
    ctx = CommandContext(
        msg=msg, session=None, key="websocket:other", raw=msg.content,
        args=f"approve {rid}", loop=_StubLoop(), is_user_turn=True,
    )
    assert "not bound" in secret_command.handle_secret_command(ctx)
    assert svc.grants.get_request(rid).status == "pending"


# ---------------------------------------------------------------------------
# Denied: not a user turn (agent, automation, session-message tool)
# ---------------------------------------------------------------------------

async def test_agent_originated_cannot_approve(svc):
    """v1 invariant: only a user turn may grant secret access. An
    agent-originated message (is_user_turn false) is refused before any
    ingress check, even with valid WebUI provenance and a pending id in its
    own session."""
    rid = _pending(svc)
    out = await _run(_ctx(f"approve {rid}", is_user_turn=False))
    assert "user" in out.lower()
    assert svc.grants.has_grant("guarded", _SESSION_A) is False


async def test_automation_cannot_approve(svc):
    """Automation traffic is not a user turn even on a real WebUI chat:
    refused twice over."""
    rid = _pending(svc)
    msg = InboundMessage(
        channel="websocket", sender_id="webui-client", chat_id=_CHAT_A,
        content=f"/secret approve {rid}",
        metadata={INBOUND_META_WEBUI_TRUSTED: WebUITrusted(chat_id=_CHAT_A)},
    )
    is_user_turn = command_is_user_turn(msg, msg.content, automation_metadata=True)
    assert is_user_turn is False
    ctx = CommandContext(
        msg=msg, session=None, key=msg.session_key, raw=msg.content,
        args=f"approve {rid}", loop=_StubLoop(), is_user_turn=is_user_turn,
    )
    assert "user" in (await _run(ctx)).lower()
    assert svc.grants.has_grant("guarded", _SESSION_A) is False


async def test_session_message_ingress_cannot_approve(svc):
    """The agent's session-message tool publishes ``input_role="user"`` on the
    system channel. That is *user input* (so the turn has original user text)
    but it must not count as a user turn, and it carries no WebUI provenance:
    doubly refused."""
    from nanobot.session.session_messages import SESSION_MESSAGE_METADATA_KEY

    rid = _pending(svc)
    msg = InboundMessage(
        channel="system",
        sender_id="session",
        chat_id="t:t",
        content=f"/secret approve {rid}",
        metadata={
            SESSION_MESSAGE_METADATA_KEY: {
                "message_id": "m1",
                "created_at_ms": 0,
                "expect_reply": False,
                "source_handle": "s",
                "source_session_key": "s:s",
                "target_session_key": "t:t",
            }
        },
        session_key_override="t:t",
        input_role="user",
    )
    assert msg.is_user_input is True
    is_user_turn = command_is_user_turn(msg, msg.content, automation_metadata=False)
    assert is_user_turn is False

    ctx = CommandContext(
        msg=msg, session=None, key=msg.session_key, raw=msg.content,
        args=f"approve {rid}",
        loop=_StubLoop(),
        is_user_turn=is_user_turn,
    )
    reply = await cmd_secret(ctx)
    assert "user" in reply.content.lower()
    assert svc.grants.has_grant("guarded", _SESSION_A) is False


def test_real_webui_user_turn_is_a_user_turn():
    """Positive control: a message from a real WebUI chat (not system, not a
    subagent, not automation) is a user turn."""
    msg = InboundMessage(
        channel="websocket",
        sender_id="webui-client",
        chat_id=_CHAT_A,
        content="/secret approve req_1",
    )
    assert command_is_user_turn(msg, msg.content, automation_metadata=False) is True


# ---------------------------------------------------------------------------
# Cross-session: no metadata leak, no mutation
# ---------------------------------------------------------------------------

async def test_cross_session_cannot_approve(svc):
    """User B in their own WebUI chat cannot approve user A's request by id,
    and the reply must not leak A's metadata."""
    rid = _pending(svc, session=_SESSION_A)
    out = await _run(_ctx(f"approve {rid}", chat_id=_CHAT_B))
    assert out == f"Request `{rid}` not found or already resolved."
    assert svc.grants.get_request(rid).status == "pending"
    assert svc.grants.has_grant("guarded", _SESSION_A) is False
    for needle in ("guarded", "because the job needs it", f"agent:{_SESSION_A}"):
        assert needle not in out


async def test_cross_session_deny_has_no_effect(svc):
    rid = _pending(svc, session=_SESSION_A)
    out = await _run(_ctx(f"deny {rid}", chat_id=_CHAT_B))
    assert out == f"Request `{rid}` not found or already resolved."
    assert svc.grants.get_request(rid).status == "pending"
    # the originator can still approve in their own chat
    out2 = await _run(_ctx(f"approve {rid}"))
    assert "Approved" in out2
    assert svc.grants.has_grant("guarded", _SESSION_A) is True


async def test_unknown_and_cross_session_request_ids_indistinguishable(svc):
    rid = _pending(svc, session=_SESSION_A)
    own = await _run(_ctx("deny deadbeefdead", chat_id=_CHAT_B))
    foreign = await _run(_ctx(f"deny {rid}", chat_id=_CHAT_B))
    # Same generic shape; the only difference is the id the caller typed.
    assert own == "Request `deadbeefdead` not found or already resolved."
    assert foreign == f"Request `{rid}` not found or already resolved."
    assert own.replace("deadbeefdead", "<id>") == foreign.replace(rid, "<id>")
    assert svc.grants.get_request(rid).status == "pending"


async def test_cross_session_revoke_has_no_effect(svc):
    rid_a = _pending(svc, session=_SESSION_A)
    svc.approve(rid_a, "session")  # grant exists only in user A's session
    out = await _run(_ctx("revoke guarded", chat_id=_CHAT_B))
    assert "No active grants" in out
    assert svc.grants.has_grant("guarded", _SESSION_A) is True
    out2 = await _run(_ctx("revoke guarded"))
    assert "Revoked 1 grant(s)" in out2
    assert svc.grants.has_grant("guarded", _SESSION_A) is False


# ---------------------------------------------------------------------------
# Reads: scoped to the caller's session (no cross-session metadata)
# ---------------------------------------------------------------------------

def test_list_scoped_to_caller_session(svc):
    rid_a = _pending(svc, session=_SESSION_A, purpose="need A")
    rid_b = _pending(svc, name="other", session=_SESSION_B, purpose="need B")

    out_a = secret_command.handle_secret_command(_ctx("list"))
    assert rid_a in out_a
    assert rid_b not in out_a
    assert "other" not in out_a
    assert "need B" not in out_a

    out_b = secret_command.handle_secret_command(_ctx("list", chat_id=_CHAT_B))
    assert rid_b in out_b
    assert rid_a not in out_b
    assert "need A" not in out_b


async def test_list_hides_resolved_requests(svc):
    approved_id = _pending(svc, name="to-approve")
    denied_id = _pending(svc, name="to-deny")
    pending_id = _pending(svc, name="still-pending")
    foreign_id = _pending(svc, name="foreign", session=_SESSION_B)

    assert "Approved" in await _run(_ctx(f"approve {approved_id}"))
    after_approve = await _run(_ctx("list"))
    assert approved_id not in after_approve
    assert denied_id in after_approve
    assert pending_id in after_approve
    assert foreign_id not in after_approve

    assert "Denied" in await _run(_ctx(f"deny {denied_id}"))
    after_deny = await _run(_ctx("list"))
    assert approved_id not in after_deny
    assert denied_id not in after_deny
    assert pending_id in after_deny
    assert foreign_id not in after_deny

    assert "Denied" in await _run(_ctx(f"deny {pending_id}"))
    assert await _run(_ctx("list")) == (
        "No pending secret approval requests in this session.\n\n"
        "Active secret approvals:\n- to-approve | session"
    )
    assert foreign_id in await _run(_ctx("list", chat_id=_CHAT_B))


async def test_list_shows_request_countdown_without_extending_deadline(svc, monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    rid = _pending(svc)  # Requests a 30-second lease, not a 30-second approval window.

    assert "expires in 5m 0s" in await _run(_ctx("list"))
    now += 166
    assert "expires in 2m 14s" in await _run(_ctx("list"))
    now += 133.5
    assert "expires in 1s" in await _run(_ctx("list"))

    now += 0.5  # Exactly 300 seconds after request creation.
    assert await _run(_ctx("list")) == "No pending secret approval requests in this session."
    assert "Approval failed" in await _run(_ctx(f"approve {rid}"))
    assert not svc.grants.has_grant("guarded", _SESSION_A)


async def test_list_shows_pending_and_active_approvals_read_only(svc, tmp_path, master_key, monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    svc.preapprovals = PreapprovalStore(tmp_path / "preapprovals.json", key=master_key)
    pending_id = _pending(svc, name="waiting")
    svc.approve(_pending(svc, name="single-use"), "once")
    svc.approve(_pending(svc, name="standing"), "session")
    svc.approve(_pending(svc, name="temporary"), "ttl", 134)
    svc.approve(_pending(svc, name="foreign", session=_SESSION_B), "session")
    svc.approve(_pending(svc, name="removed"), "session")
    svc.store.remove("removed")

    policy = SecretPolicy(approval_required=True)
    for name in ("operator-session", "operator-timed", "operator-foreign"):
        svc.store.add(name, b"synthetic-value", policy)
    svc.store.add("operator-disallowed", b"synthetic-value", SecretPolicy(
        approval_required=True, allowed_sessions=(_SESSION_B,),
    ))
    svc.preapprovals.add("operator-session", _SESSION_A)
    svc.preapprovals.add("operator-timed", _SESSION_A, "ttl", 60)
    svc.preapprovals.add("operator-foreign", _SESSION_B)
    svc.preapprovals.add("operator-disallowed", _SESSION_A)
    svc.preapprovals.add("operator-missing", _SESSION_A)
    audit_before = svc.audit.path.read_bytes()

    first = await _run(_ctx("list"))
    assert first == await _run(_ctx("list")) == await _run(_ctx(""))
    pending, active = first.split("\n\nActive secret approvals:\n")
    assert pending_id in pending
    assert pending == await _run(_ctx("requests"))
    assert active.splitlines() == [
        "- operator-session | session",
        "- operator-timed | timed (expires in 1m 0s)",
        "- single-use | once (one issuance left)",
        "- standing | session",
        "- temporary | timed (expires in 2m 14s)",
    ]
    assert "synthetic-value" not in first
    assert not list(svc.lease_dir.iterdir())
    assert svc.audit.path.read_bytes() == audit_before
    other = await _run(_ctx("list", chat_id=_CHAT_B))
    assert other.split("\n\nActive secret approvals:\n")[1].splitlines() == [
        "- foreign | session", "- operator-foreign | session",
    ]

    lease = svc.request_or_lease("single-use", "synthetic", 30, session_key=_SESSION_A)
    assert lease.outcome == "granted"
    after_use = await _run(_ctx("list"))
    assert "single-use" not in after_use
    assert lease.key not in after_use
    assert str(lease.socket) not in after_use
    assert "Revoked" in await _run(_ctx("revoke standing"))
    svc.preapprovals.remove("operator-session", _SESSION_A)
    now += 60
    after_revoke = await _run(_ctx("list"))
    assert "standing |" not in after_revoke
    assert "operator-session" not in after_revoke
    assert "operator-timed" not in after_revoke
    assert "temporary | timed (expires in 1m 14s)" in after_revoke
    now += 74
    assert await _run(_ctx("list")) == await _run(_ctx("requests"))
    assert "Active secret approvals:" not in await _run(_ctx("list"))


def test_list_empty_for_session(svc):
    _pending(svc, session=_SESSION_B)
    out = secret_command.handle_secret_command(_ctx("list"))
    assert "No pending secret approval requests in this session." in out


def test_list_empty(svc):
    out = secret_command.handle_secret_command(_ctx("list"))
    assert "No pending secret approval requests in this session." in out


def test_secrets_scoped_to_caller_session(svc):
    svc.store.add("open", b"v1", SecretPolicy())  # any session
    svc.store.add("internal", b"v2", SecretPolicy(allowed_sessions=(_SESSION_B,)))

    out_a = secret_command.handle_secret_command(_ctx("secrets"))
    assert "open" in out_a
    assert "internal" not in out_a
    assert "v1" not in out_a and "v2" not in out_a

    out_b = secret_command.handle_secret_command(_ctx("secrets", chat_id=_CHAT_B))
    assert "open" in out_b and "internal" in out_b


def test_secrets_lists_names_only(svc):
    svc.store.add("a", b"pln", SecretPolicy(max_ttl=60, approval_required=True))
    out = secret_command.handle_secret_command(_ctx("secrets"))
    assert "a" in out
    assert "pln" not in out
    assert "approval-required" in out


def test_list_shows_pending_requests(svc):
    rid = _pending(svc)
    out = secret_command.handle_secret_command(_ctx("list"))
    assert rid in out
    assert "guarded" in out


# ---------------------------------------------------------------------------
# --json: machine-readable output, values never included
# ---------------------------------------------------------------------------

async def test_list_json_shape_and_session_scope(svc, monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    rid_a = _pending(svc, name="guarded", session=_SESSION_A)
    _pending(svc, name="other", session=_SESSION_B, purpose="need B")
    svc.approve(_pending(svc, name="standing"), "session")
    svc.approve(_pending(svc, name="temporary"), "ttl", 134)
    svc.approve(_pending(svc, name="foreign", session=_SESSION_B), "session")

    ctx = _ctx("list --json")
    payload = json.loads(await _run(ctx))
    assert payload == {
        "pending": [{
            "id": rid_a, "name": "guarded", "purpose": "because the job needs it",
            "requester": f"agent:{_SESSION_A}", "expires_in_s": 300,
        }],
        "approvals": [
            {"name": "standing", "scope": "session", "expires_in_s": None},
            {"name": "temporary", "scope": "ttl", "expires_in_s": 134},
        ],
    }
    assert "synthetic-value" not in json.dumps(payload)

    # The other session sees only its own entries.
    out_b = json.loads(await _run(_ctx("list --json", chat_id=_CHAT_B)))
    assert out_b["pending"][0]["name"] == "other"
    assert out_b["approvals"] == [{"name": "foreign", "scope": "session", "expires_in_s": None}]
    assert rid_a not in json.dumps(out_b)


async def test_secrets_json_shape_lists_names_and_policy_only(svc):
    svc.store.add("open", b"v1", SecretPolicy())
    svc.store.add("guarded", b"v2", SecretPolicy(max_ttl=60, approval_required=True))
    svc.store.add("internal", b"v3", SecretPolicy(allowed_sessions=(_SESSION_B,)))

    payload = json.loads(await _run(_ctx("secrets --json")))
    assert payload == {
        "secrets": [
            {"name": "guarded", "max_ttl": 60, "approval_required": True},
            {"name": "open", "max_ttl": 300, "approval_required": False},
        ],
    }
    out_b = json.loads(await _run(_ctx("secrets --json", chat_id=_CHAT_B)))
    assert [entry["name"] for entry in out_b["secrets"]] == ["guarded", "internal", "open"]


async def test_json_flag_rejects_any_other_extra_arg(svc):
    for args, usage in [
        ("list --json extra", "list [--json]"),
        ("list --JSON", "list [--json]"),
        ("list json", "list [--json]"),
        ("secrets --json extra", "secrets [--json]"),
        ("requests --json", "requests"),
    ]:
        assert await _run(_ctx(args)) == f"Usage: `/secret {usage}`"


# ---------------------------------------------------------------------------
# WebUI structured notice: /secret list emits the caller's active approvals
# ---------------------------------------------------------------------------

async def test_list_emits_approvals_notice_for_webui_user(svc, monkeypatch):
    """A /secret list from an authenticated WebUI user turn publishes a
    SecretApprovalsListedEvent carrying only that session's active approvals,
    with no secret values anywhere."""
    now = 1_800_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    svc.approve(_pending(svc, name="standing"), "session")
    svc.approve(_pending(svc, name="temporary"), "ttl", 134)
    svc.approve(_pending(svc, name="foreign", session=_SESSION_B), "session")

    ctx = _ctx("list")
    assert "Active secret approvals:" in (await _run(ctx))
    (channel, chat_id, event), = ctx.loop.published
    assert (channel, chat_id) == ("websocket", _CHAT_A)
    assert isinstance(event, SecretApprovalsListedEvent)
    assert event.approvals == (
        SecretApprovalEntry("standing", "session", None),
        SecretApprovalEntry("temporary", "ttl", now + 134),
    )
    assert "synthetic-value" not in repr(event)


async def test_list_emits_empty_notice_without_approvals(svc):
    """An authorized WebUI list with no active approvals still emits the
    listing: the empty frame is the authoritative signal that clears a
    stale notice in the WebUI."""
    _pending(svc)
    ctx = _ctx("list")
    assert "Active secret approvals:" not in await _run(ctx)
    (channel, chat_id, event), = ctx.loop.published
    assert (channel, chat_id) == ("websocket", _CHAT_A)
    assert isinstance(event, SecretApprovalsListedEvent)
    assert event.approvals == ()


async def test_list_json_does_not_emit_notice(svc):
    """--json is machine-read: the reply is pure JSON and no WebUI notice is
    emitted for the same run."""
    svc.approve(_pending(svc, name="standing"), "session")
    ctx = _ctx("list --json")
    reply = await _run(ctx)
    assert json.loads(reply)["approvals"] == [
        {"name": "standing", "scope": "session", "expires_in_s": None}
    ]
    assert ctx.loop.published == []


async def test_requests_does_not_emit_notice(svc):
    svc.approve(_pending(svc, name="standing"), "session")
    ctx = _ctx("requests")
    await _run(ctx)
    assert ctx.loop.published == []


async def test_agent_originated_list_cannot_emit_notice(svc):
    """An agent/tool-originated turn is refused before any listing, so it
    can never produce the approvals notice."""
    svc.approve(_pending(svc, name="standing"), "session")
    ctx = _ctx("list", is_user_turn=False)
    assert "user" in (await _run(ctx)).lower()
    assert ctx.loop.published == []


async def test_unauthenticated_ingress_cannot_emit_notice(svc):
    svc.approve(_pending(svc, name="standing"), "session")
    ctx = _ctx("list", trusted=False)
    assert "WebUI-only" in await _run(ctx)
    assert ctx.loop.published == []


async def test_notice_is_session_scoped(svc):
    svc.approve(_pending(svc, name="standing"), "session")
    svc.approve(_pending(svc, name="foreign", session=_SESSION_B), "session")

    ctx_b = _ctx("list", chat_id=_CHAT_B)
    await _run(ctx_b)
    (_, _, event_b), = ctx_b.loop.published
    assert [entry.name for entry in event_b.approvals] == ["foreign"]


# ---------------------------------------------------------------------------
# Revoke: scoped to the caller's session and that session's own leases
# ---------------------------------------------------------------------------

def test_revoke_scoped_to_caller_session(svc):
    """A session-scoped revoke drops only the caller's grants and burns only
    the caller's own live leases; the other session's grant and live lease
    survive."""
    rid_a = _pending(svc, session=_SESSION_A)
    rid_b = _pending(svc, session=_SESSION_B)
    svc.approve(rid_a, "session")
    svc.approve(rid_b, "session")
    lease_b = svc.request_or_lease("guarded", "why", 30, session_key=_SESSION_B)
    assert lease_b.outcome == "granted"
    assert lease_b.socket is not None and lease_b.socket.exists()

    out = secret_command.handle_secret_command(_ctx("revoke guarded"))
    assert "Revoked 1 grant(s)" in out

    assert svc.grants.has_grant("guarded", _SESSION_A) is False
    # user B's session is untouched: grant still live and lease not burned
    assert svc.grants.has_grant("guarded", _SESSION_B) is True
    assert lease_b.socket.exists()
    assert [lease.name for lease in svc.leases.active()] == ["guarded"]
    # A needs a fresh approval; B can keep leasing
    assert svc.request_or_lease("guarded", "why", 30, session_key=_SESSION_A).outcome == "pending"
    assert svc.request_or_lease("guarded", "why", 30, session_key=_SESSION_B).outcome == "granted"


def test_revoke_no_grants_in_session(svc):
    out = secret_command.handle_secret_command(_ctx("revoke nothing"))
    assert "No active grants" in out


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------

def test_usage_when_unrecognized(svc):
    out = secret_command.handle_secret_command(_ctx("frobnicate"))
    assert "Usage:" in out


def test_approve_missing_id(svc):
    out = secret_command.handle_secret_command(_ctx("approve"))
    assert "Usage" in out


async def test_approve_once_scope(svc):
    rid = _pending(svc)
    out = await _run(_ctx(f"approve {rid} once"))
    assert "once" in out


async def test_approve_ttl_scope(svc):
    rid = _pending(svc)
    out = await _run(_ctx(f"approve {rid} 120"))
    assert "120" in out


async def test_approve_bad_scope(svc):
    rid = _pending(svc)
    out = await _run(_ctx(f"approve {rid} forever"))
    assert "Approval failed" in out


@pytest.mark.parametrize(("args", "usage"), [
    ("list should also display standing approvals", "list [--json]"),
    ("list --json extra", "list [--json]"),
    ("list --JSON", "list [--json]"),
    ("requests extra", "requests"),
    ("requests --json", "requests"),
    ("secrets extra", "secrets [--json]"),
    ("secrets --json extra", "secrets [--json]"),
    ("list-secrets extra", "list-secrets"),
    ("approve", "approve <request_id> [once|session|<ttl>]"),
    ("deny", "deny <request_id>"),
    ("revoke", "revoke <secret_name>"),
])
async def test_subcommand_arity_rejected_before_store_access(args, usage, monkeypatch):
    def unexpected_store_access():
        pytest.fail("invalid /secret syntax accessed the secret store")

    monkeypatch.setattr(secret_command, "get_secret_service", unexpected_store_access)
    assert await _run(_ctx(args)) == f"Usage: `/secret {usage}`"


async def test_trailing_arguments_do_not_mutate_approval_state(svc):
    pending_id = _pending(svc)
    svc.approve(_pending(svc, name="standing"), "session")
    assert await _run(_ctx(f"approve {pending_id} once extra")) == (
        "Usage: `/secret approve <request_id> [once|session|<ttl>]`"
    )
    assert await _run(_ctx(f"deny {pending_id} extra")) == "Usage: `/secret deny <request_id>`"
    assert await _run(_ctx("revoke standing extra")) == "Usage: `/secret revoke <secret_name>`"
    assert svc.grants.get_request(pending_id).status == "pending"
    assert not svc.grants.has_grant("guarded", _SESSION_A)
    assert svc.grants.has_grant("standing", _SESSION_A)
    assert "Approved" in await _run(_ctx(f"approve {pending_id} once"))


async def test_deny_own_session(svc):
    rid = _pending(svc)
    out = await _run(_ctx(f"deny {rid}"))
    assert "Denied" in out
    assert svc.request_or_lease("guarded", "why", 30, session_key=_SESSION_A).outcome == "pending"
