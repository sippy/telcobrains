"""Integration: the /secret command through a real authenticated WebUI
websocket.

Spins up the real websocket channel and WebUI gateway endpoint on an
ephemeral localhost port, authenticates a real websocket client through the
real ``/webui/bootstrap`` token route (a WebUI-audience bootstrap token), and
drives ``/secret`` through the real command dispatcher on the message the
gateway actually published. Regressions: an unauthenticated connection, the
legacy (non-envelope) frame route, and raw or cross-chat forged bus events
are all refused with the WebUI-only/CLI refusal and never mutate grant
state. All data is synthetic.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import websockets
from websockets.exceptions import InvalidStatus

from nanobot.agent.loop import AgentLoop, command_is_user_turn
from nanobot.agent.tools.context import current_request_context
from nanobot.bus.events import INBOUND_META_WEBUI_TRUSTED, InboundMessage, WebUITrusted
from nanobot.bus.outbound_events import SecretApprovalRequestedEvent
from nanobot.bus.queue import MessageBus
from nanobot.bus.runtime_events import UserInputAccepted
from nanobot.channels.websocket.runtime import WebSocketChannel, WebSocketConfig
from nanobot.command.builtin import register_core_commands
from nanobot.command.router import CommandContext, CommandRouter, command_text
from nanobot.providers.base import LLMResponse, ToolCallRequest
from nanobot.runtime_context import public_history_message
from nanobot.secrets import command as secret_command
from nanobot.secrets.store import SecretPolicy
from nanobot.session.automation_turns import automation_history_overrides
from nanobot.session.webui_turns import WebuiTurnRoutePolicy
from nanobot.webui.gateway_services import build_gateway_services

_ISSUE_SECRET = "synthetic-issue-secret"


def _make_channel(bus: MessageBus, port: int, workspace: Path, **extra: Any) -> WebSocketChannel:
    cfg: dict[str, Any] = {
        "enabled": True,
        "allowFrom": ["*"],
        "host": "127.0.0.1",
        "port": port,
        "path": "/ws",
        "websocketRequiresToken": False,
        "tokenIssueSecret": _ISSUE_SECRET,
    }
    cfg.update(extra)
    parsed = WebSocketConfig.model_validate(cfg)
    gateway = build_gateway_services(
        config=parsed,
        bus=bus,
        session_manager=None,
        static_dist_path=None,
        workspace_path=workspace,
        default_restrict_to_workspace=False,
        runtime_model_name=None,
        runtime_surface="browser",
        runtime_capabilities_overrides=None,
    )
    return WebSocketChannel(cfg, bus, gateway=gateway)


@asynccontextmanager
async def _listener(channel: WebSocketChannel) -> AsyncIterator[int]:
    """Run a real ephemeral listener; yield its port and always tear down."""
    task = asyncio.create_task(channel.start())
    try:
        async with asyncio.timeout(5):
            while True:
                if task.done():
                    await task
                    raise AssertionError("listener stopped before becoming ready")
                server = channel._server
                if server is not None and server.sockets and server.is_serving():
                    yield server.sockets[0].getsockname()[1]
                    return
                await asyncio.sleep(0.01)
    finally:
        for job in (channel.stop(), asyncio.shield(task)):
            await asyncio.wait_for(job, timeout=5)


@pytest.fixture
async def listener(tmp_path: Path) -> AsyncIterator[tuple[int, WebSocketChannel]]:
    """Real ephemeral websocket listener for the WebUI channel."""
    bus = MessageBus()
    channel = _make_channel(bus, 0, tmp_path / "workspace")
    async with _listener(channel) as port:
        yield port, channel


async def _bootstrap_token(port: int, secret: str = _ISSUE_SECRET) -> str:
    """Fetch a real WebUI-audience bootstrap token through the gateway HTTP
    route (the same route the browser WebUI uses)."""
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"http://127.0.0.1:{port}/webui/bootstrap",
            headers={"Authorization": f"Bearer {secret}"},
        )
        assert response.status_code == 200, response.text
        return response.json()["token"]


def _dispatch(msg: InboundMessage) -> CommandContext:
    """Build the dispatcher's CommandContext exactly as the agent loop does
    for an inbound command message."""
    raw = command_text(msg)
    _, automation_metadata = automation_history_overrides(msg.metadata)
    return CommandContext(
        msg=msg,
        session=None,
        key=msg.session_key,
        raw=raw,
        loop=SimpleNamespace(),
        is_user_turn=command_is_user_turn(msg, msg.content, automation_metadata),
    )


async def _send_message(
    client: Any, chat_id: str, content: str, *, webui: bool = True, popup: bool = False,
) -> None:
    # Unique turn_id per message: the gateway treats a repeated
    # (chat_id, turn_id) as a retry and ACKs it without publishing to the
    # bus, so deriving the id from the content prefix would swallow
    # successive commands (e.g. /secret list then /secret approve ...).
    await client.send(json.dumps({
        "type": "message",
        "chat_id": chat_id,
        "turn_id": f"{'webui-system:' if popup else f't-{chat_id}-'}{uuid.uuid4().hex}",
        "content": content,
        "webui": webui,
    }))


@pytest.fixture
def svc(secret_service, monkeypatch):
    monkeypatch.setattr(secret_command, "get_secret_service", lambda: secret_service)
    return secret_service


async def _run_secret(msg: InboundMessage) -> str:
    """Dispatch the message's own command text through the real router (the
    dispatcher derives ``ctx.args`` from the message content, exactly like
    the agent loop)."""
    router = CommandRouter()
    register_core_commands(router)
    ctx = _dispatch(msg)
    result = await router.dispatch(ctx)
    assert result is not None
    return result.content


async def test_authenticated_bootstrap_client_approves_end_to_end(listener, svc):
    """Full path: real bootstrap token -> real websocket handshake -> real
    WebUI message route -> gateway-minted provenance -> real dispatcher ->
    approved grant bound to the sender's websocket:<chat_id> session."""
    port, channel = listener
    token = await _bootstrap_token(port)

    async with websockets.connect(f"ws://127.0.0.1:{port}/ws?client_id=it&token={token}") as client:
        ready = json.loads(await client.recv())
        assert ready["event"] == "ready"
        chat_id = "cA1"
        await _send_message(client, chat_id, "/secret list")
        msg = await channel.bus.consume_inbound()

        # The gateway minted the provenance on the authenticated connection
        # and bound it to the admitted chat — as the typed capability, not a
        # JSON-shaped dict.
        assert msg.metadata[INBOUND_META_WEBUI_TRUSTED] == WebUITrusted(chat_id=chat_id)
        assert msg.channel == "websocket"
        assert msg.session_key == f"websocket:{chat_id}"

        svc.store.add("guarded", b"synthetic-value", SecretPolicy(approval_required=True))
        outcome = svc.request_or_lease(
            "guarded", "because the job needs it", 30,
            session_key=f"websocket:{chat_id}", requester=f"agent:websocket:{chat_id}",
        )
        assert outcome.outcome == "pending"

        # The real approve command, sent over the same authenticated
        # connection, is what authorizes and grants the lease.
        await _send_message(client, chat_id, f"/secret approve {outcome.request_id}")
        approve_msg = await channel.bus.consume_inbound()
        assert approve_msg.metadata[INBOUND_META_WEBUI_TRUSTED] == WebUITrusted(chat_id=chat_id)
        out = await _run_secret(approve_msg)
    assert "Approved" in out
    assert svc.grants.has_grant("guarded", f"websocket:{chat_id}") is True


async def test_unauthenticated_connection_has_no_provenance(listener, svc):
    """A connection that skipped the WebUI handshake (no token) is admitted
    to the channel (allowFrom *) but its messages carry no provenance:
    /secret refuses with the WebUI-only/CLI refusal and mutates nothing."""
    port, channel = listener

    async with websockets.connect(f"ws://127.0.0.1:{port}/ws?client_id=anon") as client:
        ready = json.loads(await client.recv())
        assert ready["event"] == "ready"
        await _send_message(client, "cA1", "/secret list")
        msg = await channel.bus.consume_inbound()

    assert INBOUND_META_WEBUI_TRUSTED not in msg.metadata
    svc.store.add("guarded", b"synthetic-value", SecretPolicy(approval_required=True))
    outcome = svc.request_or_lease(
        "guarded", "why", 30, session_key="websocket:cA1", requester="agent",
    )
    out = await _run_secret(msg)
    assert "WebUI-only" in out
    assert "nanobot secret" in out
    assert svc.grants.get_request(outcome.request_id).status == "pending"
    assert svc.grants.has_grant("guarded", "websocket:cA1") is False


async def test_static_token_connection_is_not_webui_authenticated(tmp_path: Path, svc):
    """A connection authenticated with the static channel token (not a
    WebUI-audience bootstrap token, not a trusted proxy) is outside
    ``endpoint.webui_connections``: its messages carry no provenance."""
    bus = MessageBus()
    channel = _make_channel(bus, 0, tmp_path / "workspace", token="static-token")
    async with _listener(channel) as port:
        async with websockets.connect(
            f"ws://127.0.0.1:{port}/ws?client_id=it&token=static-token"
        ) as client:
            ready = json.loads(await client.recv())
            assert ready["event"] == "ready"
            await _send_message(client, "cA1", "/secret list")
            msg = await channel.bus.consume_inbound()

    assert INBOUND_META_WEBUI_TRUSTED not in msg.metadata
    out = await _run_secret(msg)
    assert "WebUI-only" in out


async def test_token_required_handshake_rejects_anonymous(tmp_path: Path):
    """With websocketRequiresToken, an anonymous upgrade is refused at the
    handshake (401) — no connection, no message."""
    bus = MessageBus()
    channel = _make_channel(bus, 0, tmp_path / "ws", websocketRequiresToken=True)
    async with _listener(channel) as port:
        with pytest.raises(InvalidStatus) as excinfo:
            await websockets.connect(f"ws://127.0.0.1:{port}/ws?client_id=anon")
        assert excinfo.value.response.status_code == 401


async def test_bootstrap_rejects_wrong_secret(listener):
    port, _channel = listener
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"http://127.0.0.1:{port}/webui/bootstrap",
            headers={"Authorization": "Bearer wrong-secret"},
        )
        assert response.status_code == 401


async def test_legacy_frame_route_carries_no_provenance(listener, svc):
    """The legacy (non-envelope) text frame route is not the authenticated
    WebUI message route: its messages carry no provenance and /secret
    refuses them."""
    port, channel = listener
    token = await _bootstrap_token(port)

    async with websockets.connect(f"ws://127.0.0.1:{port}/ws?client_id=it&token={token}") as client:
        ready = json.loads(await client.recv())
        assert ready["event"] == "ready"
        await client.send("/secret list")  # plain text frame, legacy route
        msg = await channel.bus.consume_inbound()

    assert INBOUND_META_WEBUI_TRUSTED not in msg.metadata
    out = await _run_secret(msg)
    assert "WebUI-only" in out


async def test_raw_forged_bus_event_refused(svc):
    """A raw bus publish that forges the provenance marker for a *different*
    chat (cross-chat replay) is refused."""
    msg = InboundMessage(
        channel="websocket",
        sender_id="webui-client",
        chat_id="cA1",
        content="/secret approve forged",
        metadata={INBOUND_META_WEBUI_TRUSTED: {"chat_id": "cB2"}},
    )
    out = await _run_secret(msg)
    assert "WebUI-only" in out


async def test_raw_same_chat_dict_marker_refused(svc):
    """The critical regression: a raw bus publish that forges a marker-shaped
    *dict* binding the message's *own* chat is refused. Only the live
    gateway-minted ``WebUITrusted`` capability authorizes; a JSON-shaped dict
    (which is all a raw/programmatic event can carry) never does, even when
    the chat id matches exactly."""
    svc.store.add("guarded", b"synthetic-value", SecretPolicy(approval_required=True))
    outcome = svc.request_or_lease(
        "guarded", "why", 30,
        session_key="websocket:cA1", requester="agent:websocket:cA1",
    )
    assert outcome.outcome == "pending"
    msg = InboundMessage(
        channel="websocket",
        sender_id="webui-client",
        chat_id="cA1",
        content=f"/secret approve {outcome.request_id}",
        # Same chat, correct shape — but a plain dict, not the capability.
        metadata={INBOUND_META_WEBUI_TRUSTED: {"chat_id": "cA1"}},
    )
    out = await _run_secret(msg)
    assert "WebUI-only" in out
    # The forged dict must not have granted anything.
    assert svc.grants.get_request(outcome.request_id).status == "pending"
    assert svc.grants.has_grant("guarded", "websocket:cA1") is False


@pytest.mark.parametrize("decision", ["approve", "approve_idle", "deny", "programmatic", "expired", "superseded"])
async def test_secret_decision_continuation(listener, svc, tmp_path, monkeypatch, decision):
    """Only the approving WebUI command may resume its original task, once and in order."""
    port, channel = listener
    bus = channel.bus
    monkeypatch.setattr("nanobot.secrets.service.resolve_secret_service", lambda: svc)
    svc.store.add("guarded", b"synthetic-value", SecretPolicy(approval_required=True))
    provider = MagicMock(aclose=AsyncMock())
    provider.get_default_model.return_value = "test-model"
    original_waiting = asyncio.Event()
    release_original = asyncio.Event()
    prompts = []
    request_origins = []
    accepted_inputs: list[UserInputAccepted] = []
    bus.subscribe(accepted_inputs.append, UserInputAccepted)
    task_text = "Check the synthetic endpoint for this task."

    async def chat(*, messages, **kwargs):
        prompts.append(json.dumps(messages, default=str))
        request_origins.append(current_request_context())
        if len(prompts) == 1:
            return LLMResponse(content=None, tool_calls=[ToolCallRequest(
                id="lease-call", name="secret_lease", arguments={"name": "guarded", "purpose": "check"},
            )])
        if len(prompts) == 2:
            original_waiting.set()
            await release_original.wait()
            return LLMResponse(content="Waiting for approval.")
        if "was approved. Continue the requesting task" in prompts[-1]:
            return LLMResponse(content="Resumed the original task.")
        return LLMResponse(content="Handled the new task.")

    provider.chat_stream_with_retry = chat
    agent = AgentLoop(bus=bus, provider=provider, workspace=tmp_path / "agent", model="test-model")
    agent.turn_delivery_factory.route_policy = WebuiTurnRoutePolicy(agent.sessions)
    task = asyncio.create_task(agent.run())

    async def outbound_matching(predicate):
        async with asyncio.timeout(5):
            while True:
                out = await bus.consume_outbound()
                if predicate(out):
                    return out

    async def wait_for_idle():
        async with asyncio.timeout(5):
            while agent._has_pending_work():
                await asyncio.sleep(0.01)

    try:
        token = await _bootstrap_token(port)
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws?client_id=resume&token={token}") as client:
            assert json.loads(await client.recv())["event"] == "ready"
            await _send_message(client, "origin", task_text)
            pending = await outbound_matching(lambda out: isinstance(out.event, SecretApprovalRequestedEvent))
            assert pending.chat_id == "origin"
            rid = pending.event.request_id
            await asyncio.wait_for(original_waiting.wait(), timeout=5)

            # Neither a bad scope nor an authenticated decision in another chat may grant access.
            await _send_message(client, "origin", f"/secret approve {rid} bogus")
            await outbound_matching(lambda out: out.chat_id == "origin" and "invalid scope" in out.content)
            await _send_message(client, "foreign", f"/secret approve {rid}")
            await outbound_matching(lambda out: out.chat_id == "foreign" and "not found" in out.content)
            assert svc.grants.get_request(rid).status == "pending"

            idle_origin = decision in {"approve_idle", "superseded"}
            if idle_origin:
                release_original.set()
                await outbound_matching(lambda out: out.content == "Waiting for approval.")
                await wait_for_idle()
            if decision == "superseded":
                await _send_message(client, "origin", "Do a different task now.")
                await outbound_matching(lambda out: out.content == "Handled the new task.")
                await wait_for_idle()

            if decision in {"approve", "approve_idle", "superseded"}:
                await _send_message(client, "origin", f"/secret approve {rid} once", popup=not idle_origin)
                reply = await outbound_matching(lambda out: out.content.startswith("Approved."))
                assert reply.metadata["webui_turn_id"].startswith("webui-system:") == (not idle_origin)
            elif decision == "deny":
                await _send_message(client, "origin", f"/secret deny {rid}")
                await outbound_matching(lambda out: out.content.startswith("Denied request"))
            elif decision == "programmatic":
                svc.approve(rid, "once")
            else:
                svc.grants.get_request(rid).expires_at = 0

            await _send_message(client, "origin", f"/secret approve {rid}")
            await outbound_matching(lambda out: out.chat_id == "origin" and "Approval failed" in out.content)
            if not idle_origin:
                assert len(prompts) == 2  # approval did not reenter the still-running provider
                release_original.set()
                await outbound_matching(lambda out: out.content == "Waiting for approval.")
            resumes = decision in {"approve", "approve_idle"}
            if resumes:
                await outbound_matching(lambda out: out.content == "Resumed the original task.")
            await wait_for_idle()

        assert len(prompts) == 2 + int(resumes or decision == "superseded")
        assert not list(svc.lease_dir.glob("*.sock"))
        if resumes:
            assert not any("was approved" in event.content for event in accepted_inputs)
            assert svc.grants.has_grant("guarded", "websocket:origin")
            assert request_origins[-1].session_key == "websocket:origin"
            assert request_origins[-1].turn_id == request_origins[0].turn_id
            assert request_origins[-1].original_user_text is None
            assert f"Secret approval request {rid} was approved" in prompts[-1]
            assert prompts[-1].count(task_text) == 1
            assert "Waiting for approval." in prompts[-1]
            assert "synthetic-value" not in prompts[-1]
            session = await agent.sessions.state.read("websocket:origin")
            assert [
                public_history_message(row)["content"]
                for row in session.messages if row["role"] == "user" and not row.get("_command")
            ] == [task_text]
    finally:
        release_original.set()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
