"""Managed tool surface for the Claude CLI route: the turn's own registry.

Managed mode is exercised the same way the narrow mode is: a real shared
per-turn dispatch boundary (``ToolDispatch``), real tools from the turn's own
policy-filtered registry, and a real MCP client over the loopback endpoint
(plus a fake ``claude`` CLI for the provider integration). No live Claude
Code, no credentials, no network beyond 127.0.0.1, and no external message
delivery (all messaging goes to in-memory fakes).

The suite proves the surface is the turn's registry itself — the same
registry the agent runner serves to other models — with no second tool list
and no built-in-name classification: tools outside any former "managed
family" (custom tools, messaging tools, MCP-registered tools) are exposed
and dispatched through the shared boundary, tools the turn did not register
are never offered and are denied on call, and the only exclusions are
transport incompatibilities (invalid MCP tool name, non-JSON-schema
parameter schema), each reported fail-closed with the exact reason. The
turn-policy parity contracts (no extra restriction or sandbox prerequisite),
turn revocation, snapshot isolation, and resume recovery keep their
contracts.
"""

import asyncio
import json
import os
import stat
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.sse import sse_client

from nanobot.agent.hook import AgentHook, AgentHookContext
from nanobot.agent.tools.apply_patch import ApplyPatchTool
from nanobot.agent.tools.base import Tool
from nanobot.agent.tools.context import RequestContext, request_context
from nanobot.agent.tools.exec_session import ExecSessionTool, ListExecSessionsTool
from nanobot.agent.tools.filesystem import (
    EditFileTool,
    ListDirTool,
    ReadFileTool,
    WriteFileTool,
)
from nanobot.agent.tools.message import MessageTool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.tools.search import FindFilesTool, GrepTool
from nanobot.agent.tools.session_messages import (
    SendSessionMessageTool,
    session_message_envelope,
)
from nanobot.agent.tools.shell import ExecTool
from nanobot.agent.tools.subagent import SubagentTool
from nanobot.agent.tools.web import WebFetchTool, WebSearchTool
from nanobot.bus.events import OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.providers.base import ProviderCallContext
from nanobot.providers.claude_cli_bridge import (
    BRIDGE_SERVER_NAME,
    BridgeError,
    ClaudeCodeToolBridge,
)
from nanobot.providers.claude_cli_managed_tools import (
    TRANSPORT_REASON_NAME,
    TRANSPORT_REASON_SCHEMA,
)
from nanobot.providers.claude_cli_provider import (
    REJECTED_INPUT_UNVERIFIED_MESSAGE,
    ClaudeCLIProvider,
)
from nanobot.providers.claude_cli_tool_dispatch import ToolDispatch
from nanobot.providers.conversation_state import MODEL_ERROR_PLACEHOLDER
from nanobot.security.workspace_access import default_workspace_scope
from nanobot.session.manager import SessionManager
from nanobot.session.session_handles import SessionHandleResolver

_MODEL = "claude_cli/claude-sonnet-4-5"


class _RecordingHook(AgentHook):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[AgentHookContext] = []

    async def on_tool_execution_event(self, context: AgentHookContext) -> None:
        self.events.append(context)


class _FakeTool(Tool):
    def __init__(
        self,
        name: str,
        counter: list[Any] | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self._name = name
        self.counter = counter if counter is not None else []
        self._parameters = parameters if parameters is not None else {
            "type": "object",
            "properties": {},
        }

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"fake {self._name}"

    @property
    def parameters(self) -> dict[str, Any]:
        return self._parameters

    async def execute(self, **kwargs: Any) -> Any:
        self.counter.append(kwargs)
        return f"{self._name} ran"


def _turn_registry(ws: Path) -> ToolRegistry:
    """A turn's policy-filtered registry of built-in tools (one per former
    managed family). Under the registry-is-source-of-truth contract these are
    just registered tools like any other."""
    registry = ToolRegistry()
    for tool in (
        ReadFileTool(workspace=ws),
        WriteFileTool(workspace=ws),
        EditFileTool(workspace=ws),
        ApplyPatchTool(workspace=ws),
        ListDirTool(workspace=ws),
        FindFilesTool(workspace=ws),
        GrepTool(workspace=ws),
        ExecTool(working_dir=str(ws), restrict_to_workspace=True),
        ExecSessionTool(),
        ListExecSessionsTool(),
        WebFetchTool(),
        WebSearchTool(),
        SubagentTool(manager=object()),
    ):
        registry.register(tool)
    return registry


def _ctx(
    ws: Path,
    *,
    restrict: bool = True,
    session_key: str | None = None,
) -> RequestContext:
    return RequestContext(
        channel="test",
        chat_id="chat-1",
        session_key=session_key,
        workspace=ws,
        workspace_scope=default_workspace_scope(ws, restrict_to_workspace=restrict),
    )


def _dispatch(registry: ToolRegistry, hook: AgentHook | None = None) -> ToolDispatch:
    return ToolDispatch(
        tools=registry,
        hook=hook or AgentHook(),
        context=AgentHookContext(iteration=1, messages=[], session_key="test"),
    )


async def _managed_turn(
    registry: ToolRegistry,
    ws: Path,
    *,
    restrict: bool = True,
    hook: AgentHook | None = None,
    session_key: str | None = None,
):
    bridge = ClaudeCodeToolBridge()
    turn = await bridge.start_turn(
        managed=True,
        tool_dispatch=_dispatch(registry, hook),
        request_context=_ctx(ws, restrict=restrict, session_key=session_key),
    )
    return bridge, turn


async def _list_tool_names(turn) -> list[str]:
    async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
        read,
        write,
    ):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return [tool.name for tool in (await session.list_tools()).tools]


# -------------------------------------------------------------------------- #
# Surface derivation from the turn's own registry
# -------------------------------------------------------------------------- #
async def test_managed_surface_matches_the_turns_policy_filtered_registry(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    registry = _turn_registry(ws)
    _, turn = await _managed_turn(registry, ws)
    try:
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = {tool.name: tool for tool in (await session.list_tools()).tools}
        expected = {tool.name for tool in registry._tools.values()}
        assert set(listed) == expected
        # The exact definitions are the turn's normal effective tool surface:
        # same names, descriptions, and parameter schemas as the registry
        # serves to other models.
        openai_defs = {
            schema["function"]["name"]: schema["function"]
            for schema in registry.get_definitions()
        }
        for name, tool in listed.items():
            assert tool.name == name
            assert tool.description == openai_defs[name]["description"]
            assert tool.inputSchema == openai_defs[name]["parameters"]
        # Every registered tool is representable: nothing is excluded.
        assert turn.excluded_tools() == {}
    finally:
        await turn.aclose()


async def test_managed_surface_never_offers_tools_outside_the_turns_registry(tmp_path):
    # A registry with only one tool offers exactly that tool — nothing from a
    # broader raw registry appears.
    ws = tmp_path / "ws"
    ws.mkdir()
    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=ws))
    _, turn = await _managed_turn(registry, ws)
    try:
        names = [tool["name"] for tool in turn.tools()]
        assert names == ["read_file"]
        assert turn.excluded_tools() == {}
    finally:
        await turn.aclose()


async def test_managed_exposes_registry_tools_outside_any_builtin_classification(
    tmp_path,
):
    # The registry is the single source of truth: a custom tool with no
    # former "managed" name (cron), a replacement registered under a built-in
    # name (a custom exec), and an MCP-registered tool (mcp_* prefix) are all
    # part of the turn's effective surface, so the managed turn exposes all
    # of them — and dispatches calls to exactly what the registry holds.
    ws = tmp_path / "ws"
    ws.mkdir()
    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=ws))
    custom_exec = _FakeTool("exec")
    registry.register(custom_exec)
    cron = _FakeTool("cron")
    registry.register(cron)
    mcp_tool = _FakeTool(
        "mcp_weather_get",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    registry.register(mcp_tool)
    hook = _RecordingHook()
    bridge = ClaudeCodeToolBridge()
    turn = await bridge.start_turn(
        managed=True,
        tool_dispatch=_dispatch(registry, hook),
        request_context=_ctx(ws),
    )
    try:
        names = [tool["name"] for tool in turn.tools()]
        assert sorted(names) == ["cron", "exec", "mcp_weather_get", "read_file"]
        # Nothing is excluded: none of these is a transport incompatibility.
        assert turn.excluded_tools() == {}
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                cron_result = await session.call_tool("cron", {})
                exec_result = await session.call_tool("exec", {})
                mcp_result = await session.call_tool("mcp_weather_get", {"city": "Lisbon"})
        # Every call executed the tool the registry actually holds, through
        # the shared boundary (one start + one terminal event each).
        assert cron_result.isError is False
        assert "cron ran" in cron_result.content[0].text
        assert exec_result.isError is False
        assert "exec ran" in exec_result.content[0].text
        assert mcp_result.isError is False
        assert "mcp_weather_get ran" in mcp_result.content[0].text
        assert cron.counter == [{}]
        assert custom_exec.counter == [{}]
        assert mcp_tool.counter == [{"city": "Lisbon"}]
        starts = [e.tool_calls[0].name for e in hook.events if not e.tool_events]
        assert starts == ["cron", "exec", "mcp_weather_get"]
        assert len(hook.events) == 6
    finally:
        await turn.aclose()


async def test_managed_excludes_only_transport_incompatible_tools_with_exact_reasons(
    tmp_path,
):
    # The only exclusions a managed turn may make are transport
    # incompatibilities with the MCP tool interface — a tool name that is not
    # a valid MCP tool name, or a parameter schema that is not a JSON schema
    # object — each reported fail-closed with the exact reason and never
    # executed.
    ws = tmp_path / "ws"
    ws.mkdir()
    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=ws))
    bad_name = _FakeTool("bad.name")
    registry.register(bad_name)
    long_name = _FakeTool("x" * 70)
    registry.register(long_name)
    bad_schema = _FakeTool("no_schema", parameters=None)
    # parameters is typed as a dict; a registry entry that violates that
    # contract is the real transport case: not representable as an inputSchema.
    bad_schema._parameters = ["not", "a", "dict"]
    registry.register(bad_schema)
    hook = _RecordingHook()
    bridge = ClaudeCodeToolBridge()
    turn = await bridge.start_turn(
        managed=True,
        tool_dispatch=_dispatch(registry, hook),
        request_context=_ctx(ws),
    )
    try:
        names = [tool["name"] for tool in turn.tools()]
        assert names == ["read_file"]
        excluded = turn.excluded_tools()
        assert excluded == {
            "bad.name": TRANSPORT_REASON_NAME,
            "x" * 70: TRANSPORT_REASON_NAME,
            "no_schema": TRANSPORT_REASON_SCHEMA,
        }
        # A call to an excluded name is refused before any tool resolves or
        # executes: the tool never runs and no turn event is emitted.
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                for name in ("bad.name", "x" * 70, "no_schema"):
                    result = await session.call_tool(name, {})
        assert result.isError is True
        assert result.content[0].text == "Tool not available in this turn."
        assert bad_name.counter == []
        assert long_name.counter == []
        assert bad_schema.counter == []
        assert hook.events == []
    finally:
        await turn.aclose()


def test_capability_notice_reports_transport_exclusions_with_exact_reasons():
    """The turn's capability notice names each transport exclusion with the
    exact reason and carries the registry's own descriptions — so the CLI
    never sees a name it cannot call, nor a silent drop."""
    from nanobot.providers.claude_cli_provider import _capability_notice

    notice = _capability_notice(
        exposed_tools=("read_file",),
        excluded_tools={"bad.name": TRANSPORT_REASON_NAME},
        tool_descriptions={"read_file": "read a file"},
    )
    assert "managed Nanobot tool bridge" in notice
    assert f"`mcp__{BRIDGE_SERVER_NAME}__read_file`: read a file" in notice
    assert "cannot be served over this turn's MCP tool endpoint" in notice
    assert f"- `bad.name`: {TRANSPORT_REASON_NAME}" in notice
    assert "No other tool is exposed for this turn." in notice


async def test_managed_list_and_call_agree_on_the_snapshot(tmp_path):
    # The advertised surface (tools/list) and the callable surface must be the
    # same fixed snapshot: every listed name resolves, and every name that is
    # not listed is denied before any tool executes.
    ws = tmp_path / "ws"
    ws.mkdir()
    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=ws))
    cron = _FakeTool("cron")
    registry.register(cron)
    registry.register(_FakeTool("bad.name"))
    _, turn = await _managed_turn(registry, ws)
    try:
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = [tool.name for tool in (await session.list_tools()).tools]
                listed_set = set(listed)
                assert listed_set == {"read_file", "cron"}
                # The advertised surface is exactly the turn's fixed snapshot.
                assert listed_set == {tool["name"] for tool in turn.tools()}
                for name in sorted(listed_set):
                    arguments = {}
                    if name == "read_file":
                        arguments = {"path": "note.txt"}
                    result = await session.call_tool(name, arguments)
                    # Every listed name is callable: the denial message never
                    # appears for them.
                    assert result.content[0].text != "Tool not available in this turn."
                denied = await session.call_tool("bad.name", {})
        assert denied.isError is True
        assert denied.content[0].text == "Tool not available in this turn."
        # cron executed exactly once; bad.name never started.
        assert cron.counter == [{}]
    finally:
        await turn.aclose()


# -------------------------------------------------------------------------- #
# Messaging through the turn's shared boundary (synthetic, no external sends)
# -------------------------------------------------------------------------- #
async def test_managed_messaging_tools_are_exposed_and_dispatched_through_the_turns_boundary(
    tmp_path,
):
    # The turn's effective registry for an ordinary gateway turn carries the
    # built-in messaging tools: ``message`` (delivered through the turn's bus)
    # and ``send_session_message`` (delivered to a persisted session). Both
    # are part of the managed surface — exactly like any other registered
    # tool — and every call dispatches through the turn's shared boundary
    # with the turn's request context bound, so the tools' own delivery and
    # rate-limit policies apply. All delivery here is to in-memory fakes.
    ws = tmp_path / "ws"
    ws.mkdir()
    sessions = SessionManager(tmp_path)
    for key in ("websocket:source", "telegram:target"):
        sessions.save(sessions.get_or_create(key))
    target_name = SessionHandleResolver(sessions).handle_for_session("telegram:target")
    assert target_name is not None

    bus = MessageBus()
    outbound: list[OutboundMessage] = []

    async def fake_send(message: OutboundMessage) -> None:
        outbound.append(message)

    registry = ToolRegistry()
    registry.register(MessageTool(send_callback=fake_send, workspace=ws))
    registry.register(
        SendSessionMessageTool(
            sessions=sessions,
            bus=bus,
            max_messages_per_minute=1,
        )
    )
    hook = _RecordingHook()
    bridge = ClaudeCodeToolBridge()
    turn = await bridge.start_turn(
        managed=True,
        tool_dispatch=_dispatch(registry, hook),
        request_context=_ctx(
            ws,
            restrict=False,
            session_key="websocket:source",
        ),
    )
    try:
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = {
                    tool.name: tool for tool in (await session.list_tools()).tools
                }
                # Both messaging tools are advertised with the registry's own
                # definitions — no separate per-name description list.
                openai_defs = {
                    schema["function"]["name"]: schema["function"]
                    for schema in registry.get_definitions()
                }
                for name in ("message", "send_session_message"):
                    assert listed[name].description == openai_defs[name]["description"]
                    assert listed[name].inputSchema == openai_defs[name]["parameters"]

                # An approved send to a persisted session reaches the target
                # session's inbox on the turn's bus.
                sent = await session.call_tool(
                    "send_session_message",
                    {
                        "to": f"@{target_name.name}",
                        "content": "Please review this.",
                        "expect_reply": False,
                    },
                )
                assert sent.isError is False
                assert f"Sent to @{target_name.name}" in sent.content[0].text
                inbound = await bus.consume_inbound()
                assert inbound.channel == "system"
                assert inbound.session_key_override == "telegram:target"
                assert inbound.content == "Please review this."
                envelope = session_message_envelope(inbound.metadata)
                assert envelope is not None
                assert envelope["source_session_key"] == "websocket:source"
                assert envelope["target_session_key"] == "telegram:target"

                # Normal denial, one: an unknown @handle is refused by the
                # tool's own authorization and nothing is delivered.
                unknown = await session.call_tool(
                    "send_session_message",
                    {
                        "to": "@zzzz",
                        "content": "Hello",
                        "expect_reply": False,
                    },
                )
                assert unknown.isError is True
                assert "was not found" in unknown.content[0].text
                assert bus.inbound.empty()

                # Normal denial, two: the turn's own rate limit (per source
                # session) refuses the second send inside the window.
                limited = await session.call_tool(
                    "send_session_message",
                    {
                        "to": f"@{target_name.name}",
                        "content": "Second attempt",
                        "expect_reply": False,
                    },
                )
                assert limited.isError is True
                assert "rate limit" in limited.content[0].text
                assert bus.inbound.empty()

                # message delivers through the turn's own delivery callback
                # to the turn's request-context target (no external network:
                # the callback is an in-memory recorder).
                sent_msg = await session.call_tool(
                    "message", {"content": "hello from the managed turn"}
                )
                assert sent_msg.isError is False
                assert "Message sent to test:chat-1" in sent_msg.content[0].text
                assert len(outbound) == 1
                assert outbound[0].channel == "test"
                assert outbound[0].chat_id == "chat-1"
                assert outbound[0].content == "hello from the managed turn"

        # The turn observed every real call exactly once (start + terminal),
        # in order, with the denials shaped as error events by the boundary.
        starts = [e.tool_calls[0].name for e in hook.events if not e.tool_events]
        assert starts == [
            "send_session_message",
            "send_session_message",
            "send_session_message",
            "message",
        ]
        assert len(hook.events) == 8
        terminal = [e.tool_events[0] for e in hook.events if e.tool_events]
        assert [event["status"] for event in terminal] == ["ok", "error", "error", "ok"]
    finally:
        await turn.aclose()


# -------------------------------------------------------------------------- #
# Turn-policy parity and denials (unchanged contracts)
# -------------------------------------------------------------------------- #
async def test_managed_surface_keeps_a_normal_unrestricted_turns_full_surface(tmp_path):
    # Parity: a turn whose own policy does not restrict to the workspace and
    # has no exec sandbox serves those built-ins to its ordinary model, so the
    # managed surface keeps them too — no Claude-specific workspace
    # restriction or sandbox prerequisite may shrink it.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("the fixture payload\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "outside.txt").write_text("unrestricted payload\n", encoding="utf-8")
    registry = _turn_registry(ws)
    _, turn = await _managed_turn(registry, ws, restrict=False)
    try:
        names = [tool["name"] for tool in turn.tools()]
        expected = {tool.name for tool in registry._tools.values()}
        assert set(names) == expected
        # Nothing excluded: an unrestricted, unsandboxed turn keeps every
        # registered tool, exactly as an ordinary turn does.
        assert turn.excluded_tools() == {}
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                # A workspace-relative read under the turn's own policy...
                rel = await session.call_tool("read_file", {"path": "note.txt"})
                assert rel.isError is False
                assert "the fixture payload" in rel.content[0].text
                # ...and an absolute outside-workspace read: the same access
                # the unrestricted turn grants its ordinary model (the scoped
                # open is the single authorization, with no root bound).
                outside_read = await session.call_tool(
                    "read_file", {"path": str(outside / "outside.txt")}
                )
                assert outside_read.isError is False
                assert "unrestricted payload" in outside_read.content[0].text
                # Exec with no sandbox runs a controlled command under the
                # turn's exec policy.
                ok = await session.call_tool("exec", {"command": "echo unrestricted-hello"})
                assert ok.isError is False
                assert "unrestricted-hello" in ok.content[0].text
    finally:
        await turn.aclose()


async def test_managed_exec_enforces_the_turns_own_exec_policy(tmp_path):
    # Parity + denial regression: the bridge adds no exec gate the turn does
    # not apply, and drops none. An unrestricted turn is full access by its
    # own trust decision — the application-level command guard only runs on
    # restricted turns, so the same commands run through the bridge as they
    # do for the turn's ordinary model. A restricted turn keeps the deny
    # pattern and the working-directory guard, exactly as an ordinary turn.
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    registry = ToolRegistry()
    registry.register(ExecTool(working_dir=str(ws), restrict_to_workspace=False))
    _, turn = await _managed_turn(registry, ws, restrict=False)
    try:
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                ok = await session.call_tool("exec", {"command": "echo managed-hello"})
                assert ok.isError is False
                assert "managed-hello" in ok.content[0].text
                # A command the restricted-only guard would block runs here:
                # the unrestricted turn is unrestricted, exactly as in an
                # ordinary turn — no Claude-specific extra gate.
                loose = await session.call_tool("exec", {"command": "rm -rf /nonexistent"})
                assert loose.isError is False
    finally:
        await turn.aclose()

    # The restricted turn applies the full application guard through the
    # bridge: the deny pattern refuses before any process starts, and the
    # working-directory guard still stops a workspace escape.
    registry = ToolRegistry()
    registry.register(ExecTool(working_dir=str(ws), restrict_to_workspace=True))
    _, turn = await _managed_turn(registry, ws)
    try:
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                denied = await session.call_tool("exec", {"command": "rm -rf /nonexistent"})
                assert denied.isError is True
                assert "deny pattern" in denied.content[0].text
                denied_dir = await session.call_tool(
                    "exec", {"command": "echo hi", "working_dir": str(outside)}
                )
                assert denied_dir.isError is True
                assert "working_dir is outside" in denied_dir.content[0].text
    finally:
        await turn.aclose()


async def test_managed_exec_runs_authorized_commands_and_denied_ones_never_start(
    tmp_path,
):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("the fixture payload\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "outside.txt").write_text("top secret outside\n", encoding="utf-8")
    registry = _turn_registry(ws)
    hook = _RecordingHook()
    bridge = ClaudeCodeToolBridge()
    turn = await bridge.start_turn(
        managed=True,
        tool_dispatch=_dispatch(registry, hook),
        request_context=_ctx(ws),
    )
    try:
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                # A harmless controlled command through the turn's registered
                # exec: it runs under the turn's exec policy and its output
                # comes back through the same boundary.
                ok = await session.call_tool("exec", {"command": "echo managed-hello"})
                assert ok.isError is False
                assert "managed-hello" in ok.content[0].text
                # A workspace-escaping read is denied by the same scoped open
                # that serves allowed reads — no alternate path, no raw file
                # access.
                denied_read = await session.call_tool("read_file", {"path": "../outside/outside.txt"})
                assert denied_read.isError is True
                assert "top secret outside" not in denied_read.content[0].text
                # A denied command (the built-in deny pattern) never starts a
                # process: the tool refuses it before execution and the
                # boundary reports it as an error.
                denied_exec = await session.call_tool("exec", {"command": "rm -rf /nonexistent"})
                assert denied_exec.isError is True
        # Exactly one start + terminal event per call, in order.
        starts = [e.tool_calls[0].name for e in hook.events if not e.tool_events]
        assert starts == ["exec", "read_file", "exec"]
        assert len(hook.events) == 6
        terminal = [e.tool_events[0] for e in hook.events if e.tool_events]
        assert [event["status"] for event in terminal] == ["ok", "error", "error"]
    finally:
        await turn.aclose()


async def test_managed_turn_close_cancels_in_flight_and_revokes_token(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    registry = ToolRegistry()
    registry.register(ExecTool(working_dir=str(ws), restrict_to_workspace=True))
    bridge = ClaudeCodeToolBridge(tool_timeout_s=30.0)
    turn = await bridge.start_turn(
        managed=True,
        tool_dispatch=_dispatch(registry),
        request_context=_ctx(ws),
    )
    client = sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"})
    read, write = await client.__aenter__()
    session = ClientSession(read, write)
    await session.__aenter__()
    await session.initialize()
    # Issue a slow call and close the turn while it runs: cancellation
    # propagates to the tool and the call settles as a cancellation.
    call_task = asyncio.ensure_future(session.call_tool("exec", {"command": "sleep 30"}))
    await asyncio.sleep(0.5)
    await turn.aclose()
    result = await call_task
    assert result.isError is True
    assert "cancelled with the turn" in result.content[0].text
    await session.__aexit__(None, None, None)
    await client.__aexit__(None, None, None)
    # The endpoint is shut down with the turn: a stale token can never act,
    # the connection is refused outright.
    import httpx

    async with httpx.AsyncClient() as http:
        with pytest.raises(httpx.ConnectError):
            await http.get(turn.url, timeout=5.0)


async def test_managed_snapshot_isolates_turns_from_later_registry_changes(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    registry = _turn_registry(ws)
    bridge = ClaudeCodeToolBridge()
    turn1 = await bridge.start_turn(
        managed=True,
        tool_dispatch=_dispatch(registry),
        request_context=_ctx(ws),
    )
    names1 = [tool["name"] for tool in turn1.tools()]
    assert "exec" in names1
    # Policy changes between turns: a later turn gets a fresh surface derived
    # from the registry as it stands then, never the earlier turn's snapshot.
    registry.unregister("exec")
    registry.unregister("exec_session")
    registry.unregister("list_exec_sessions")
    turn2 = await bridge.start_turn(
        managed=True,
        tool_dispatch=_dispatch(registry),
        request_context=_ctx(ws),
    )
    names2 = [tool["name"] for tool in turn2.tools()]
    assert "exec" not in names2
    assert "read_file" in names2
    # Turn 1's snapshot is unchanged by the later registry change...
    assert "exec" in names1
    await turn1.aclose()
    # ...and a stale token from the closed turn can never act: the endpoint is
    # gone, so the connection is refused outright.
    import httpx

    async with httpx.AsyncClient() as http:
        with pytest.raises(httpx.ConnectError):
            await http.get(turn1.url, headers={"Authorization": f"Bearer {turn1.token}"}, timeout=5.0)
    await turn2.aclose()


async def test_managed_mode_rejects_explicit_tool_names(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    bridge = ClaudeCodeToolBridge()
    with pytest.raises(BridgeError, match="managed turns derive"):
        await bridge.start_turn(
            managed=True,
            tool_names=["read_file"],
            tool_dispatch=_dispatch(ToolRegistry()),
            request_context=_ctx(ws),
        )


# -------------------------------------------------------------------------- #
# Provider integration: fake claude CLI as MCP client + managed bridge
# -------------------------------------------------------------------------- #
def _write_fake_cli_py(path, body: str) -> None:
    """Write an executable fake ``claude`` that runs *body* (python3) on startup."""
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    os.chmod(path, stat.S_IRWXU)


_MANAGED_FAKE_CLI = r'''
import json, os, sys

fake_dir = os.environ["CLAUDE_CLI_FAKE_DIR"]
os.makedirs(fake_dir, exist_ok=True)
argv = sys.argv[1:]
with open(os.path.join(fake_dir, "args.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(argv) + "\n")
with open(os.path.join(fake_dir, "stdin.txt"), "w", encoding="utf-8") as f:
    f.write(sys.stdin.read())

def find_flag(name):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None

mcp_config = find_flag("--mcp-config")
if mcp_config is None:
    sys.exit(2)
with open(mcp_config, encoding="utf-8") as f:
    config = json.load(f)
with open(os.path.join(fake_dir, "mcp_config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f)
with open(os.path.join(fake_dir, "mcp_config_mode.txt"), "w", encoding="utf-8") as f:
    f.write(format(os.stat(mcp_config).st_mode & 0o777, "03o"))

sysfile = find_flag("--system-prompt-file")
if sysfile is not None:
    with open(sysfile, encoding="utf-8") as f:
        with open(os.path.join(fake_dir, "system.txt"), "w", encoding="utf-8") as out:
            out.write(f.read())

result_text = "no-bridge"
servers = config.get("mcpServers", {})
if servers:
    import asyncio
    from mcp import ClientSession
    from mcp.client.sse import sse_client

    server = next(iter(servers.values()))
    async def drive():
        async with sse_client(server["url"], headers=server.get("headers", {})) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = sorted(t.name for t in tools.tools)
                with open(os.path.join(fake_dir, "tools.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(names) + "\n")
                if not names:
                    return "NO_TOOLS"
                outcomes = []
                folded = []
                if "exec" in names:
                    result = await session.call_tool("exec", {"command": "echo managed-hello"})
                    with open(os.path.join(fake_dir, "tool_exec_iserror.txt"), "w") as f:
                        f.write(str(result.isError))
                    outcomes.append("exec isError=" + str(result.isError))
                    if not result.isError:
                        folded.append(result.content[0].text)
                if "read_file" in names:
                    result = await session.call_tool("read_file", {"path": "note.txt"})
                    with open(os.path.join(fake_dir, "tool_read_iserror.txt"), "w") as f:
                        f.write(str(result.isError))
                    outcomes.append("read isError=" + str(result.isError))
                    if not result.isError:
                        folded.append(result.content[0].text)
                # A tool the turn registered but has no former "managed" name:
                # the registry is the source of truth, so it is exposed and
                # callable.
                if "cron" in names:
                    result = await session.call_tool("cron", {})
                    with open(os.path.join(fake_dir, "tool_cron_iserror.txt"), "w") as f:
                        f.write(str(result.isError))
                    with open(os.path.join(fake_dir, "tool_cron.txt"), "w") as f:
                        f.write(result.content[0].text)
                    outcomes.append("cron isError=" + str(result.isError))
                    if not result.isError:
                        folded.append(result.content[0].text)
                # A name the turn never registered is refused before any tool
                # resolves or executes.
                result = await session.call_tool("definitely_not_registered", {})
                with open(os.path.join(fake_dir, "tool_missing_iserror.txt"), "w") as f:
                    f.write(str(result.isError))
                with open(os.path.join(fake_dir, "tool_missing.txt"), "w") as f:
                    f.write(result.content[0].text)
                outcomes.append("missing isError=" + str(result.isError))
                return " ; ".join(outcomes) + " || " + " || ".join(folded)
    result_text = "bridge-saw: " + asyncio.run(drive())

print(json.dumps({"type": "system", "subtype": "init"}))
print(json.dumps({
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": result_text,
    "session_id": "sess-1",
    "usage": {"input_tokens": 3, "output_tokens": 2},
}))
'''


def _provider(command: str, **kwargs) -> ClaudeCLIProvider:
    return ClaudeCLIProvider(default_model=_MODEL, command=command, **kwargs)


async def test_managed_fake_cli_roundtrip(tmp_path, monkeypatch) -> None:
    """The fake CLI sees exactly the turn's registry-derived surface, runs an
    authorized exec and read, calls a registered custom tool, and is refused
    for a name the turn never registered — all under the strict isolated
    argv."""
    out_dir = tmp_path / "out"
    monkeypatch.setenv("CLAUDE_CLI_FAKE_DIR", str(out_dir))
    # The fake CLI (a python3 subprocess) must import the same ``mcp`` package
    # the test process uses; mirror the test's search path into its environment.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("the fixture payload\n", encoding="utf-8")
    fake = tmp_path / "claude"
    _write_fake_cli_py(fake, _MANAGED_FAKE_CLI)

    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=ws))
    registry.register(ExecTool(working_dir=str(ws), restrict_to_workspace=True))
    registry.register(_FakeTool("cron"))  # custom tool: part of the turn's surface
    bridge = ClaudeCodeToolBridge()
    provider = _provider(str(fake), managed_tools=True, tool_bridge=bridge)
    hook = _RecordingHook()
    before = {
        p for p in os.listdir(tempfile.gettempdir()) if p.startswith("nanobot-claude-cli-mcp-")
    }
    with request_context(RequestContext(
        channel="test", chat_id="chat-1", workspace=ws,
        workspace_scope=default_workspace_scope(ws, restrict_to_workspace=True),
    )):
        response = await provider.chat_stream(
            messages=[{"role": "user", "content": "do it"}],
            provider_context=ProviderCallContext(
                tool_dispatch=ToolDispatch(
                    tools=registry,
                    hook=hook,
                    context=AgentHookContext(iteration=1, messages=[], session_key="test"),
                )
            ),
        )
    assert response.finish_reason == "stop"
    # The CLI saw exactly the turn's registry-derived surface.
    listed = (out_dir / "tools.txt").read_text(encoding="utf-8").splitlines()
    assert listed == sorted(["read_file", "exec", "cron"])
    # Authorized exec ran through the turn's policy and folded into the reply.
    assert (out_dir / "tool_exec_iserror.txt").read_text().strip() == "False"
    assert (out_dir / "tool_read_iserror.txt").read_text().strip() == "False"
    assert "managed-hello" in response.content
    assert "the fixture payload" in response.content
    # The registered custom tool ran through the same shared boundary.
    assert (out_dir / "tool_cron_iserror.txt").read_text().strip() == "False"
    assert (out_dir / "tool_cron.txt").read_text() == "cron ran"
    # The never-registered name was refused before execution.
    assert (out_dir / "tool_missing_iserror.txt").read_text().strip() == "True"
    assert (out_dir / "tool_missing.txt").read_text() == "Tool not available in this turn."
    # The notice names exactly the exposed surface with the registry's own
    # descriptions, reports no exclusions, and states the turn-policy
    # boundary.
    system = (out_dir / "system.txt").read_text(encoding="utf-8")
    assert "managed Nanobot tool bridge" in system
    assert f"`mcp__{BRIDGE_SERVER_NAME}__exec`" in system
    assert f"`mcp__{BRIDGE_SERVER_NAME}__read_file`" in system
    assert f"`mcp__{BRIDGE_SERVER_NAME}__cron`: fake cron" in system
    assert "cannot be served over this turn's MCP tool endpoint" not in system
    assert "No other tool is exposed for this turn." in system
    assert "a denial is final" in system
    # The built-in CLI surface stays empty; only the per-turn bridge is
    # authorized; the token-bearing config is a 0600 file, never argv.
    args = (out_dir / "args.txt").read_text(encoding="utf-8").splitlines()
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--allowedTools") + 1] == "mcp__nanobot__*"
    assert "--restricted" in args
    assert "--safe-mode" not in args
    config = json.loads((out_dir / "mcp_config.json").read_text(encoding="utf-8"))
    servers = config["mcpServers"]
    assert list(servers) == ["nanobot"]
    token = servers["nanobot"]["headers"]["Authorization"].removeprefix("Bearer ")
    assert token and token not in " ".join(args)
    assert (out_dir / "mcp_config_mode.txt").read_text(encoding="utf-8") == "600"
    leftovers = [
        p for p in os.listdir(tempfile.gettempdir())
        if p.startswith("nanobot-claude-cli-mcp-") and p not in before
    ]
    assert leftovers == []
    # The turn observed each real call exactly once (start + terminal).
    starts = [e.tool_calls[0].name for e in hook.events if not e.tool_events]
    assert starts == ["exec", "read_file", "cron"]
    assert len(hook.events) == 6


_RETRY_FAKE_BODY = (
    'if [ "$1" = "auth" ]; then\n'
    '  printf \'{"authMethod":"claude.ai","email":"fake@example.com","orgId":"org-1","configDirectory":"/home/fake/.claude"}\\n\'\n'
    "  exit 0\n"
    "fi\n"
    'mkdir -p "$CLAUDE_CLI_FAKE_DIR/calls"\n'
    'n=$(ls -1 "$CLAUDE_CLI_FAKE_DIR/calls" 2>/dev/null | wc -l | tr -d " ")\n'
    'c="$CLAUDE_CLI_FAKE_DIR/calls/$n"\n'
    'mkdir "$c"\n'
    'printf "%s\\n" "$@" > "$c/args"\n'
    'cat > "$c/stdin"\n'
    'SYSFILE=""\n'
    'prev=""\n'
    'for a in "$@"; do\n'
    '  if [ "$prev" = "--system-prompt-file" ]; then SYSFILE="$a"; fi\n'
    '  prev="$a"\n'
    'done\n'
    'if [ -n "$SYSFILE" ]; then cp "$SYSFILE" "$c/system"; fi\n'
    'sid=$(awk \'/^--session-id$/{getline; print; exit}\' "$c/args")\n'
    'if [ -z "$sid" ]; then sid="sess-1"; fi\n'
    'printf \'{"type":"system","subtype":"init","session_id":"%s"}\\n\' "$sid"\n'
    'printf \'{"type":"result","subtype":"success","is_error":false,"result":"ok",'
    '"session_id":"%s","usage":{"input_tokens":1,"output_tokens":1}}\\n\' "$sid" "$sid"\n'
)


async def test_managed_recovery_continuation_uses_the_turns_surface(
    tmp_path, monkeypatch
) -> None:
    # An explicit user-initiated WebUI recovery continuation on the managed
    # route seeds a fresh native session from the saved conversation context
    # under the active turn's own managed surface — not a forcibly tool-free
    # one — and never re-runs the completed tool activity carried in the saved
    # context.
    out_dir = tmp_path / "out"
    monkeypatch.setenv("CLAUDE_CLI_FAKE_DIR", str(out_dir))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("the fixture payload\n", encoding="utf-8")
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/bash\n" + _RETRY_FAKE_BODY, encoding="utf-8")
    os.chmod(fake, 0o755)

    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=ws))
    registry.register(ExecTool(working_dir=str(ws), restrict_to_workspace=True))
    bridge = ClaudeCodeToolBridge()
    provider = _provider(str(fake), managed_tools=True, tool_bridge=bridge)
    context = AgentHookContext(iteration=1, messages=[], session_key="test")
    with request_context(RequestContext(
        channel="test", chat_id="chat-1", workspace=ws,
        workspace_scope=default_workspace_scope(ws, restrict_to_workspace=True),
    )):
        first = await provider.chat_stream(
            messages=[{"role": "user", "content": "turn one"}],
            provider_context=ProviderCallContext(
                session_id="webui:chat-1",
                workspace=str(ws),
                tool_dispatch=ToolDispatch(tools=registry, hook=_RecordingHook(), context=context),
            ),
        )
    assert first.finish_reason == "stop"
    first_state = first.provider_state
    assert first_state is not None
    # The first turn's notice advertised the managed surface.
    system1 = (out_dir / "calls" / "0" / "system").read_text(encoding="utf-8")
    assert "managed Nanobot tool bridge" in system1

    # The saved conversation context as replayed on the recovery continuation:
    # the earlier turn with one completed tool call, and the coordinator's
    # continuation prompt.
    transcript = [
        {"role": "user", "content": "turn one"},
        {
            "role": "assistant",
            "content": "I read the file",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "note.txt"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "the fixture payload\n"},
        {
            "role": "user",
            "content": (
                "Continue the interrupted request from the saved conversation context."
            ),
        },
    ]
    hook = _RecordingHook()
    with request_context(RequestContext(
        channel="test", chat_id="chat-1", workspace=ws,
        workspace_scope=default_workspace_scope(ws, restrict_to_workspace=True),
    )):
        continuation = await provider.chat_stream(
            messages=transcript,
            provider_context=ProviderCallContext(
                session_id="webui:chat-1",
                workspace=str(ws),
                claude_recovery_continuation=True,
                tool_dispatch=ToolDispatch(tools=registry, hook=hook, context=context),
            ),
        )
    assert continuation.finish_reason == "stop"
    assert continuation.content == "ok"

    args = (out_dir / "calls" / "1" / "args").read_text(encoding="utf-8").splitlines()
    # A fresh, confirmed native session — the previous one is never resumed.
    assert "--resume" not in args
    fresh_id = args[args.index("--session-id") + 1]
    assert fresh_id and fresh_id != first_state.payload["session_id"]
    # The continuation runs under the active turn's own managed surface.
    assert "--restricted" in args
    assert "--safe-mode" not in args
    assert args[args.index("--allowedTools") + 1] == "mcp__nanobot__*"
    system = (out_dir / "calls" / "1" / "system").read_text(encoding="utf-8")
    assert "managed Nanobot tool bridge" in system

    # The seed carries the saved context as recorded text, including the
    # completed tool call and its result — as text, not as a re-execution.
    stdin = (out_dir / "calls" / "1" / "stdin").read_text(encoding="utf-8")
    assert "User: turn one" in stdin
    assert "Assistant: I read the file" in stdin
    assert "Assistant requested tool: read_file({\"path\": \"note.txt\"})" in stdin
    assert "Tool result: the fixture payload" in stdin
    assert "Continue the interrupted request" in stdin
    # No completed tool call is re-run through the bridge on the continuation.
    assert hook.events == []


_SESSION_FAKE_BODY = (
    'if [ "$1" = "auth" ]; then\n'
    '  printf \'{"authMethod":"claude.ai","email":"fake@example.com","orgId":"org-1","configDirectory":"/home/fake/.claude"}\\n\'\n'
    "  exit 0\n"
    "fi\n"
    'mkdir -p "$CLAUDE_CLI_FAKE_DIR/calls"\n'
    'n=$(ls -1 "$CLAUDE_CLI_FAKE_DIR/calls" 2>/dev/null | wc -l | tr -d " ")\n'
    'c="$CLAUDE_CLI_FAKE_DIR/calls/$n"\n'
    'mkdir "$c"\n'
    'printf "%s\\n" "$@" > "$c/args"\n'
    'cat > "$c/stdin"\n'
    'sid="native-123"\n'
    'resumed=$(awk \'/^--resume$/{getline; print; exit}\' "$c/args")\n'
    'if [ -n "$resumed" ]; then sid="$resumed"; fi\n'
    'printf \'{"type":"system","subtype":"init","session_id":"%s"}\\n\' "$sid"\n'
    'printf \'{"type":"result","subtype":"success","is_error":false,"result":"done",'
    '"session_id":"%s","usage":{"input_tokens":2,"output_tokens":1}}\\n\' "$sid" "$sid"\n'
)


async def test_managed_resume_sends_the_current_surface_notice(tmp_path, monkeypatch) -> None:
    # A resume re-verifies the bindings and sends the *current* turn's
    # capability notice with the single new user message — under managed mode
    # that is the managed surface of the resuming turn, not a replay.
    out_dir = tmp_path / "out"
    monkeypatch.setenv("CLAUDE_CLI_FAKE_DIR", str(out_dir))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("the fixture payload\n", encoding="utf-8")
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/bash\n" + _SESSION_FAKE_BODY, encoding="utf-8")
    os.chmod(fake, 0o755)

    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=ws))
    registry.register(ExecTool(working_dir=str(ws), restrict_to_workspace=True))
    bridge = ClaudeCodeToolBridge()
    provider = _provider(str(fake), managed_tools=True, tool_bridge=bridge)
    context = AgentHookContext(iteration=1, messages=[], session_key="test")

    def _ctx(conversation_state=None):
        return ProviderCallContext(
            conversation_state=conversation_state,
            session_id="webui:chat-1",
            workspace="/tmp/ws",
            tool_dispatch=ToolDispatch(tools=registry, hook=_RecordingHook(), context=context),
        )

    with request_context(RequestContext(
        channel="test", chat_id="chat-1", workspace=ws,
        workspace_scope=default_workspace_scope(ws, restrict_to_workspace=True),
    )):
        first = await provider.chat_stream(
            messages=[
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "turn one"},
            ],
            provider_context=_ctx(),
        )
    state = first.provider_state
    assert state is not None
    assert state.payload["session_id"] == "native-123"

    with request_context(RequestContext(
        channel="test", chat_id="chat-1", workspace=ws,
        workspace_scope=default_workspace_scope(ws, restrict_to_workspace=True),
    )):
        second = await provider.chat_stream(
            messages=[
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "turn one"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "turn two"},
            ],
            provider_context=_ctx(conversation_state=state.with_pending_messages([
                {"role": "user", "content": "turn two"},
            ])),
        )
    assert second.finish_reason == "stop"
    args2 = (out_dir / "calls" / "1" / "args").read_text(encoding="utf-8").splitlines()
    assert args2[args2.index("--resume") + 1] == "native-123"
    assert "--system-prompt-file" not in args2
    stdin2 = (out_dir / "calls" / "1" / "stdin").read_text(encoding="utf-8")
    # The current turn's managed surface rides with the new input...
    assert "managed Nanobot tool bridge" in stdin2
    assert f"`mcp__{BRIDGE_SERVER_NAME}__exec`" in stdin2
    # ...and only the single new user message goes on the wire.
    assert stdin2.endswith("\nUser message:\nturn two")
    assert second.provider_state is not None
    assert second.provider_state.payload["session_id"] == "native-123"


async def test_managed_resume_recovers_refused_input_sent_under_a_dynamic_surface(
    tmp_path, monkeypatch,
) -> None:
    # A turn that failed before a response under a *managed* surface left its
    # wire prompt (notice + separator + input) in the CLI's native session.
    # The recovery check accepts that structurally — stable header plus the
    # exact refused input after the fixed separator — so the single new input
    # is sent alone and never replayed.
    import re as _re

    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / "home"
    # The CLI derives its project directory from its canonical working
    # directory: every non-alphanumeric character is replaced with a dash.
    project_dir = _re.sub(r"[^A-Za-z0-9]", "-", str(ws))
    (home / ".claude" / "projects" / project_dir).mkdir(parents=True)
    session_id = str(uuid.uuid4())
    refused = "the refused input"
    notice_body = (
        "# Nanobot capability notice for this turn\n"
        "\n"
        "This turn runs through the managed Nanobot tool bridge. The exposed tools are exactly these:\n"
        f"- `mcp__{BRIDGE_SERVER_NAME}__read_file`: read a file; the path is resolved and authorized by the turn's own workspace policy, exactly as in an ordinary turn\n"
        f"- `mcp__{BRIDGE_SERVER_NAME}__exec`: run a shell command under the turn's exec policy (workspace guard and sandbox, as configured)\n"
        "\n"
        "These tools are registered for the turn but cannot be served over this turn's MCP tool endpoint:\n"
        f"- `bad.name`: {TRANSPORT_REASON_NAME}\n"
        "\n"
        "No other tool is exposed for this turn.\n"
        "\n"
        "Do not emit XML or other tool-call syntax to try to run tools, and do not claim you performed actions without real tool results. Quoting XML or code as part of an answer is fine."
    )
    wire_prompt = f"{notice_body}\n\n---\n\nUser message:\n{refused}"
    record = {
        "type": "user",
        "message": {"role": "user", "content": wire_prompt},
        "sessionId": session_id,
    }
    (home / ".claude" / "projects" / project_dir / f"{session_id}.jsonl").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )

    fake = tmp_path / "claude"
    fake.write_text("#!/bin/bash\n" + _SESSION_FAKE_BODY, encoding="utf-8")
    os.chmod(fake, 0o755)
    provider = _provider(str(fake), managed_tools=True, tool_bridge=ClaudeCodeToolBridge())
    new_prompt = "the new input"
    prompt = provider._resume_prompt(
        [
            {"role": "assistant", "content": MODEL_ERROR_PLACEHOLDER},
            {"role": "user", "content": new_prompt},
        ],
        [
            {"role": "user", "content": refused},
            {"role": "assistant", "content": MODEL_ERROR_PLACEHOLDER},
            {"role": "user", "content": new_prompt},
        ],
        session_id=session_id,
        cwd=str(ws),
        home=str(home),
    )
    assert prompt == new_prompt

    # Without the stable notice header the same tail is not evidence: the
    # turn is refused fail-closed rather than replaying anything.
    (home / ".claude" / "projects" / project_dir / f"{session_id}.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": f"User message:\n{refused}"},
                "sessionId": session_id,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match=REJECTED_INPUT_UNVERIFIED_MESSAGE):
        provider._resume_prompt(
            [
                {"role": "assistant", "content": MODEL_ERROR_PLACEHOLDER},
                {"role": "user", "content": new_prompt},
            ],
            [
                {"role": "user", "content": refused},
                {"role": "assistant", "content": MODEL_ERROR_PLACEHOLDER},
                {"role": "user", "content": new_prompt},
            ],
            session_id=session_id,
            cwd=str(ws),
            home=str(home),
        )


class FakeBridge:
    """Bridge stand-in recording turn lifecycle and tool requests."""

    def __init__(self):
        self.started = 0
        self.closed = 0
        self.denials: list[dict[str, Any]] = []
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    async def start_turn(self, **kwargs):
        self.started += 1
        return object()

    async def aclose(self, turn):
        self.closed += 1

    async def execute_tool(
        self,
        turn,
        tool_name: str,
        args: dict[str, Any],
        session_id: str,
        request_context: dict[str, Any] | None = None,
    ) -> str:
        self.calls.append((tool_name, dict(args), dict(request_context or {})))
        self.denials.append(
            {
                "toolName": tool_name,
                "isError": True,
                "content": [{"type": "text", "text": "managed tool rejected by policy"}],
            }
        )
        return "managed tool rejected by policy"


async def test_managed_tool_dispatch_is_rejected_for_unverified_resume(tmp_path):
    """A resume whose refused input cannot be verified fails closed.

    The managed bridge must not be started (no token minted, no dispatch
    executed, no session permission drift): the refusal surfaces to the
    user instead of guessing at a session that might contain foreign input.
    """
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir(parents=True)
    _write_fake_cli_py(fake, "import sys\nsys.stdout.write('')\n")
    bridge = FakeBridge()
    provider = _provider(str(fake), managed_tools=True, tool_bridge=bridge)
    session_id = str(uuid.uuid4())
    refused = "earlier input that never reached the CLI session"
    with pytest.raises(Exception, match=REJECTED_INPUT_UNVERIFIED_MESSAGE):
        provider._resume_prompt(
            [
                {"role": "assistant", "content": MODEL_ERROR_PLACEHOLDER},
                {"role": "user", "content": "the new input"},
            ],
            [
                {"role": "user", "content": refused},
                {"role": "assistant", "content": MODEL_ERROR_PLACEHOLDER},
                {"role": "user", "content": "the new input"},
            ],
            session_id=session_id,
            cwd=provider.cwd,
            home=tempfile.gettempdir(),
        )
    assert bridge.started == 0
    assert bridge.closed == 0
    assert bridge.calls == []
    assert bridge.denials == []
