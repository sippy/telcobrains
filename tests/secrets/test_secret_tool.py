"""Tests for the secret_lease tool (the intended transient result to the model)."""

from __future__ import annotations

import json

import pytest

from nanobot.agent.tools.context import RequestContext, request_context
from nanobot.agent.tools.secret_lease import SecretLeaseTool
from nanobot.bus.outbound_events import SecretApprovalRequestedEvent
from nanobot.bus.queue import MessageBus
from nanobot.secrets.scrub import REDACTED
from nanobot.secrets.store import SecretPolicy


def _ctx(session_key="s"):
    return RequestContext(channel="test", chat_id="c1", session_key=session_key)


def _make_tool(secret_service) -> SecretLeaseTool:
    return SecretLeaseTool(secret_service)


def _payload(result) -> dict:
    # The tool returns the JSON payload followed by usage prose.
    return json.loads(result.split("\n", 1)[0])


async def test_tool_returns_socket_and_key(secret_service):
    secret_service.store.add("api", b"the-value", SecretPolicy())
    tool = _make_tool(secret_service)
    with request_context(_ctx()):
        result = await tool.execute(name="api", purpose="need it", ttl=30)
    assert not result.is_error
    payload = _payload(result)
    assert payload["name"] == "api"
    assert payload["socket"]
    assert payload["key"]
    assert payload["expires_in"] == 30


async def test_tool_requires_name_and_purpose(secret_service):
    tool = _make_tool(secret_service)
    with request_context(_ctx()):
        assert (await tool.execute(name="", purpose="x")).is_error
        assert (await tool.execute(name="api", purpose="")).is_error


async def test_tool_unknown_secret_denied(secret_service):
    tool = _make_tool(secret_service)
    with request_context(_ctx()):
        result = await tool.execute(name="nope", purpose="x")
    assert result.is_error
    assert "not available" in str(result)


async def test_tool_session_scoping(secret_service):
    secret_service.store.add("scoped", b"v", SecretPolicy(allowed_sessions=("yes",)))
    tool = _make_tool(secret_service)
    with request_context(_ctx("yes")):
        assert not (await tool.execute(name="scoped", purpose="x")).is_error
    with request_context(_ctx("no")):
        assert (await tool.execute(name="scoped", purpose="x")).is_error


async def test_tool_approval_pending(secret_service):
    secret_service.store.add("guarded", b"v", SecretPolicy(approval_required=True))
    tool = _make_tool(secret_service)
    with request_context(_ctx()):
        result = await tool.execute(name="guarded", purpose="x")
    assert not result.is_error
    assert "approval is required" in str(result)
    # request id is surfaced so the user can approve it
    rid = secret_service.pending_requests()[0].id
    assert rid in str(result)


async def test_tool_value_never_returned(secret_service):
    # The plaintext value must not appear in the tool result; only socket/key.
    secret_service.store.add("api", b"top-secret-plaintext", SecretPolicy())
    tool = _make_tool(secret_service)
    with request_context(_ctx()):
        result = await tool.execute(name="api", purpose="x")
    assert "top-secret-plaintext" not in str(result)
    payload = _payload(result)
    assert "value" not in payload


async def test_tool_enabled_flag(secret_service):
    from types import SimpleNamespace

    assert SecretLeaseTool.enabled(SimpleNamespace(secret_service=secret_service)) is True
    assert SecretLeaseTool.enabled(SimpleNamespace(secret_service=None)) is False


async def test_new_pending_request_queues_webui_event_but_lease_does_not(secret_service):
    bus = MessageBus()
    tool = SecretLeaseTool(secret_service, bus)
    secret_service.store.add("api", b"private value", SecretPolicy(approval_required=True))
    with request_context(RequestContext(channel="websocket", chat_id="one", session_key="websocket:one")):
        secret_service.scrubber.add("previous-lease-key")
        pending = await tool.execute(name="api", purpose="sync previous-lease-key")
        request, = secret_service.pending_requests()
        assert f"/secret approve {request.id}" in pending
        msg = bus.outbound.get_nowait()
        assert (msg.channel, msg.chat_id, msg.content) == ("websocket", "one", "")
        assert msg.event == SecretApprovalRequestedEvent(
            request.id, "api", f"sync {REDACTED}", request.expires_at,
        )
        secret_service.grants.approve_request(request.id, "once")
        assert _payload(await tool.execute(name="api", purpose="sync"))["key"]
        assert (await tool.execute(name="missing", purpose="sync")).is_error
        assert bus.outbound.empty()


@pytest.mark.parametrize("channel,session_key", [("test", "websocket:one"), ("websocket", "websocket:other")])
async def test_unbound_request_keeps_only_text_fallback(secret_service, channel, session_key):
    bus = MessageBus()
    tool = SecretLeaseTool(secret_service, bus)
    secret_service.store.add("api", b"private value", SecretPolicy(approval_required=True))
    with request_context(RequestContext(channel=channel, chat_id="one", session_key=session_key)):
        result = await tool.execute(name="api", purpose="sync")
    assert "/secret approve" in result
    assert bus.outbound.empty()


async def test_secret_request_does_not_target_inherited_webui_chat(secret_service):
    bus = MessageBus()
    tool = SecretLeaseTool(secret_service, bus)
    secret_service.store.add("guarded", b"synthetic-value", SecretPolicy(approval_required=True))
    with request_context(RequestContext(
        channel="websocket", chat_id="parent",
        session_key="subagent:child", session_generation="child-generation",
        turn_id="child-turn", can_resume_secret_approval=True,
    )):
        pending = await tool.execute(name="guarded", purpose="child task")
    request, = secret_service.pending_requests()
    assert request.id in pending
    assert request.session_key == "subagent:child"
    assert request.resume_target is None
    assert bus.outbound_size == 0
