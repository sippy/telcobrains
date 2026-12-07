"""The bridge's tool dispatch runs on the active turn's own event loop.

In production the per-turn bridge endpoint is started by a provider that runs
on the agent (gateway) loop — the same loop that owns the turn's session
state (``SessionState`` binds the loop it is first used on, and refuses
operations from any other loop) and the loop on which the agent runner's own
model-initiated dispatch executes. When the bridge scheduled tool dispatch on
its own private loop, any tool that touches that loop-bound process state —
the real, session-state-backed subagent: ``SubagentTool`` ->
``SubagentManager`` -> ``SessionState.create_child`` — hit the session-state
loop guard (``RuntimeError: session state belongs to a different event
loop``) and the call returned as a shaped tool error without starting any
task.

These tests pin the loop-affinity contract with the real bridge MCP transport
(loopback SSE + JSON-RPC) and a real session-state-backed subagent manager,
where the state-owning loop is a different loop from the one driving the MCP
client — the same topology as a real CLI process talking to a live gateway.
No live Claude Code, no credentials, no network beyond 127.0.0.1.
"""

import asyncio
import re
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from mcp import ClientSession
from mcp.client.sse import sse_client

from nanobot.agent.hook import AgentHook, AgentHookContext
from nanobot.agent.memory import Consolidator
from nanobot.agent.subagent import SubagentManager
from nanobot.agent.tools.base import Tool
from nanobot.agent.tools.context import RequestContext
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.tools.subagent import SubagentTool
from nanobot.bus.queue import MessageBus
from nanobot.providers.base import GenerationSettings, LLMProvider, LLMResponse
from nanobot.providers.claude_cli_bridge import ClaudeCodeToolBridge
from nanobot.providers.claude_cli_tool_dispatch import ToolDispatch
from nanobot.security.workspace_access import default_workspace_scope
from nanobot.session.manager import SessionManager
from nanobot.utils.llm_runtime import LLMRuntime

_TASK = "summarize the fixture"
_START_MARKER = re.compile(r"started \(id: ([0-9a-f-]+)\)")


class _StateOwningLoop:
    """A real event loop on a real thread: the gateway/agent loop in production."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    async def run(self, coro):
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, self.loop))

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5.0)
        self.loop.close()


def _runtime(provider: LLMProvider) -> LLMRuntime:
    provider.generation = GenerationSettings()
    return LLMRuntime.capture(provider, "test", context_window_tokens=128_000)


async def _start_managed_turn(
    sessions: SessionManager,
    ws: Path,
    session_key: str,
) -> tuple[Any, SubagentManager, LLMProvider]:
    """Build and start the production shape *on the state-owning loop*: a real
    subagent manager over the turn's session store, a managed bridge turn for
    a registry holding the real subagent tool, and the turn's own request
    context (session identity, runtime, workspace scope) bound for every call.
    """
    provider = MagicMock(spec=LLMProvider)
    provider.get_default_model.return_value = "test"
    provider.chat_stream_with_retry = AsyncMock(return_value=LLMResponse(content="done"))
    manager = SubagentManager(
        workspace=ws,
        bus=MessageBus(),
        max_tool_result_chars=16_000,
        consolidator=MagicMock(spec=Consolidator),
        session_manager=sessions,
    )
    registry = ToolRegistry()
    registry.register(SubagentTool(manager=manager))
    dispatch = ToolDispatch(
        tools=registry,
        hook=AgentHook(),
        context=AgentHookContext(iteration=1, messages=[], session_key=session_key),
    )
    ctx = RequestContext(
        channel="test",
        chat_id="chat-1",
        session_key=session_key,
        runtime=_runtime(provider),
        workspace=ws,
        workspace_scope=default_workspace_scope(ws, restrict_to_workspace=True),
    )
    bridge = ClaudeCodeToolBridge()
    turn = await bridge.start_turn(
        managed=True,
        tool_dispatch=dispatch,
        request_context=ctx,
    )
    return turn, manager, provider


async def _call_subagent_create(turn: Any) -> Any:
    """One real MCP tools/call over the loopback endpoint, from this loop —
    the MCP client's loop, independent of the state-owning loop, as a real
    CLI process would be."""
    async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
        read,
        write,
    ):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await session.call_tool(
                "subagent",
                {"action": "create", "task": _TASK, "wait": False},
            )


async def _wait_for_terminal(manager: SubagentManager, task_id: str, session_key: str):
    deadline = time.monotonic() + 15.0
    status = None
    while time.monotonic() < deadline:
        status = manager.check(task_id, session_key)
        if status.state not in {"queued", "running", "stopping"}:
            return status
        await asyncio.sleep(0.05)
    raise AssertionError(f"subagent task did not settle: {status}")


async def test_bridge_subagent_create_reaches_the_state_owning_loop(tmp_path):
    """Regression for the reported failure: a session-state-backed subagent
    create through the bridge MCP transport must start the task instead of
    failing on the session-state loop guard."""
    ws = tmp_path / "ws"
    ws.mkdir()
    session_key = "test:chat-1"
    agent = _StateOwningLoop()
    sessions = SessionManager(ws, sessions_root=tmp_path / "sessions")
    turn = None
    manager = None
    try:
        # The parent chat session's state is first used on the agent loop,
        # exactly as the turn's own session load/append does before the
        # provider turn begins: the state is bound to that loop.
        await agent.run(sessions.state.get(session_key))
        assert sessions.state.bound_loop is agent.loop
        # The MCP client runs on its own loop, a different one from the
        # state-owning loop — the live CLI/gateway topology.
        assert asyncio.get_running_loop() is not agent.loop
        turn, manager, _ = await agent.run(_start_managed_turn(sessions, ws, session_key))

        result = await _call_subagent_create(turn)
        text = result.content[0].text
        assert result.isError is False, text
        match = _START_MARKER.search(text)
        assert match is not None, text
        task_id = match.group(1)

        # A task was actually launched: the background run executes on the
        # state-owning loop, settles, and persists its child transcript.
        status = await _wait_for_terminal(manager, task_id, session_key)
        assert status.state == "done"
        assert status.result == "done"
        child = await agent.run(sessions.state.read(f"subagent:{task_id}"))
        assert child is not None
        assert _TASK in [message["content"] for message in child.messages]
    finally:
        if turn is not None:
            await agent.run(turn.aclose())
        if manager is not None:
            await agent.run(manager.close())
        await agent.run(sessions.state.aclose())
        agent.stop()


async def test_background_subagent_outlives_the_bridge_turn(tmp_path):
    """The delegated background task belongs to the turn's agent loop, not to
    the bridge turn: ending the provider turn (revoking the endpoint and
    cancelling in-flight bridge calls) does not stop work that was already
    delegated, and it settles and persists on the owning loop."""
    ws = tmp_path / "ws"
    ws.mkdir()
    session_key = "test:chat-2"
    agent = _StateOwningLoop()
    sessions = SessionManager(ws, sessions_root=tmp_path / "sessions")
    turn = None
    manager = None
    try:
        await agent.run(sessions.state.get(session_key))
        assert sessions.state.bound_loop is agent.loop
        turn, manager, _ = await agent.run(_start_managed_turn(sessions, ws, session_key))

        result = await _call_subagent_create(turn)
        text = result.content[0].text
        assert result.isError is False, text
        task_id = _START_MARKER.search(text).group(1)
        # The parent turn ends while the delegated work is still running.
        await agent.run(turn.aclose())
        assert turn.closed
        status = await _wait_for_terminal(manager, task_id, session_key)
        assert status.state == "done"
        assert status.result == "done"
    finally:
        if turn is not None:
            await agent.run(turn.aclose())
        if manager is not None:
            await agent.run(manager.close())
        await agent.run(sessions.state.aclose())
        agent.stop()


class _SlowTool(Tool):
    def __init__(self, name: str, delay: float) -> None:
        self._name = name
        self._delay = delay

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"slow {self._name}"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> Any:
        await asyncio.sleep(self._delay)
        return f"{self._name} done"


async def test_in_flight_calls_do_not_block_the_turns_loop(tmp_path):
    """Scheduling calls onto the turn's own loop keeps that loop responsive:
    concurrent bridge calls overlap, and other work on the loop (what the
    gateway would be doing) keeps running while a call is in flight. A
    blocking or serializing dispatch would stall both."""
    ws = tmp_path / "ws"
    ws.mkdir()
    agent = _StateOwningLoop()
    registry = ToolRegistry()
    registry.register(_SlowTool("a", 1.0))
    registry.register(_SlowTool("b", 1.0))
    dispatch = ToolDispatch(
        tools=registry,
        hook=AgentHook(),
        context=AgentHookContext(iteration=1, messages=[], session_key="test:chat-3"),
    )
    ctx = RequestContext(
        channel="test",
        chat_id="chat-3",
        session_key="test:chat-3",
        workspace=ws,
        workspace_scope=default_workspace_scope(ws, restrict_to_workspace=True),
    )
    bridge = ClaudeCodeToolBridge(allowed_tool_names=frozenset({"a", "b"}))
    turn = await agent.run(bridge.start_turn(
        tool_names=["a", "b"],
        tool_dispatch=dispatch,
        request_context=ctx,
    ))
    ticks = 0

    async def _beacon() -> None:
        nonlocal ticks
        # Work the gateway would be doing on this loop while calls run.
        while not turn.closed:
            ticks += 1
            await asyncio.sleep(0.1)

    beacon = asyncio.run_coroutine_threadsafe(_beacon(), agent.loop)
    try:
        async with sse_client(turn.url, headers={"Authorization": f"Bearer {turn.token}"}) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                started = time.monotonic()
                results = await asyncio.wait_for(
                    asyncio.gather(
                        session.call_tool("a", {}),
                        session.call_tool("b", {}),
                    ),
                    timeout=10.0,
                )
                elapsed = time.monotonic() - started
        assert all(result.isError is False for result in results)
        # Two 1.0s calls overlapped: a serializing dispatch would take ~2.0s.
        assert elapsed < 1.6
        # The turn's loop kept running other work while the calls were in
        # flight (a blocked loop would tick at most once before stalling).
        assert ticks >= 3
    finally:
        beacon.cancel()
        await agent.run(turn.aclose())
        agent.stop()
