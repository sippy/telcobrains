"""Regression: subagent follow_up renders the saved summary in the system prefix.

2026-01 SGLang incident shape: a subagent task ran for over an hour and
compacted mid-turn under context pressure. Its warm requests carried the saved
summary inside the system prompt
(``base + "\\n\\n---\\n\\n[Archived Context Summary]..."``) and a
``[system + summary + tail]`` provider prompt-cache prefix of ~161k tokens.
The follow_up child instead replayed the summary as a synthetic user message
(``Previous task context (saved summary):``) after a plain system prompt, so
the child's first request diverged from the warm prefix at message 2 and only
~2.7% of the cached prefix (system + tools) was reused.

Fix under test (deterministic, offline provider capture, no live model
traffic):

- The child inherits the source's saved summary as a typed checkpoint
  (``_last_summary`` session metadata), not a synthetic user message.
- The subagent runner renders that summary into the system prompt with the
  same shared checkpoint renderer the in-turn compaction transcript uses, at
  the same system-block position, so the child's first request is
  byte-identical to the source's warm request through the system block and
  the verbatim tail.
- The compaction transcript builder captures the base prefix without the
  inherited block, so a child that compacts in-turn replaces the inherited
  summary instead of stacking a second archived block behind it; the latest
  summary owns the context, and a follow-up on the child inherits the child's
  summary (reachable repeat case).
- The in-turn continuation marker (``Continue the active task from the
  working-memory checkpoint above.``) is projected into the follow-up's
  provider-facing prefix at the typed checkpoint's anchor position (after the
  protected tail, before the pending delta), so the child's first request
  matches the source's warm request through that pending tool result instead
  of diverging at the marker. The anchor is the typed checkpoint metadata
  (``continuation_boundary``) persisted atomically with the owning summary
  checkpoint — never inferred from summary text or a marker-shaped user
  message, and absent for fresh-user-delta and legacy/unmarked checkpoints.

  The runner's save semantics persist the projected marker as a hidden
  tombstone (the transcript is saved verbatim and there is no request-only
  injection channel for an in-history position). The tombstone replays
  verbatim in the model-facing history — it is part of the source's warm
  provider prefix — but stays out of the public (user-visible) view and is
  never a normal user ingress. A later projection at the same anchor is a
  typed presence check at the exact anchor offset: the tombstone is replayed
  instead of a second marker being inserted, and the anchor is translated
  through the replay-start and skip rules, so the marker lands at the warm
  position even under repeated compaction. The only residual divergence is
  the follow-up's own user turn, after the shared warm prefix.

Pinned:

1. Incident shape (six file tool rounds, the pending delta ending in a large
   file result): compacted source -> follow_up: the child's first request
   system block is byte-identical to the source's post-compaction warm
   request; no synthetic summary user message; the tail replays exactly
   once; the continuation marker sits exactly once at the warm position —
   immediately before the large pending tool result, after a non-trivial
   protected tail; the provider-ready (wire-key) prefix matches the warm
   request through the large result, byte-for-byte, so the first divergence
   is the follow-up's own user turn; the inherited typed checkpoint (text,
   ``last_active`` stamp, and ``continuation_boundary``) is persisted on the
   child session.
2. Tombstone + deduplication: an uncompacted follow-up child persists exactly
   one tombstone at the anchor, replays it in the model-facing history, keeps
   it out of the public history; a second follow-up on that child matches the
   child's warm prefix and does not insert a second marker (the tombstone is
   replayed; the typed presence check at the anchor deduplicates).
3. Repeat case: the child compacts in-turn; its post-compaction system carries
   exactly one archived block (its own summary, the inherited one replaced,
   never stacked); the child's compactor input contained the inherited
   summary exactly once; a follow-up on the child inherits the child's
   summary and its provider-ready prefix matches the child's warm request
   through the pending tool result, with exactly the warm request's marker
   count (a surviving tombstone is replayed, the new in-turn marker is the
   only insertion).
4. Legacy: a source checkpoint without a ``continuation_boundary`` key
   (pre-fix session) projects no marker — no inference from marker-shaped
   content — and the child's inherited checkpoint records the missing anchor
   as ``None``.
5. Fresh-user delta: an in-turn compaction whose unsent delta contains a
   fresh user input projects no marker and records
   ``continuation_boundary = None`` (the user input defines the next task;
   only ongoing work without new user input needs the resume instruction).
6. Control: an uncompacted source yields a plain child (no archived block,
   no synthetic message, no ``_last_summary``, no projected marker) with the
   full history replayed once.
"""

from functools import partial
from unittest.mock import AsyncMock, MagicMock

import pytest

from nanobot.agent.context_governance import (
    ContextCompactionState,
    ContextGovernanceConfig,
    ContextGovernor,
    ModelRequestState,
)
from nanobot.agent.loop import AgentLoop
from nanobot.agent.memory import Consolidator, MemoryStore
from nanobot.agent.tools.context import RequestContext, request_context
from nanobot.bus.queue import MessageBus
from nanobot.config.schema import ModelPresetConfig
from nanobot.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    ProviderConversationState,
    ToolCallRequest,
)
from nanobot.providers.conversation_state import ProviderConversationStateController
from nanobot.providers.factory import ProviderSnapshot
from nanobot.session.manager import Session
from nanobot.session.summary import (
    ARCHIVED_CONTEXT_HEADING,
    SUMMARY_CONTINUATION_TEXT,
    CompactorInputBudget,
    append_archived_context_to_system,
    is_continuation_marker,
)
from nanobot.utils.llm_runtime import LLMRuntime

SRC_SUMMARY = "Source checkpoint: inspected the deployment; launch code is violet."
CHILD_SUMMARY = "Child checkpoint: finished the follow-up inspection; no files changed."

# input_budget = context_window_tokens - max_tokens - CONTEXT_SAFETY_BUFFER
# = 2224 - 200 - 1024 = 1000, so a request costs < 1000 stays warm and
# >= 1000 compacts under the synthetic cost model below.
_PRESET = ModelPresetConfig(model="local-model", max_tokens=200, context_window_tokens=2224)
_BUDGET = CompactorInputBudget(input_budget=1000, fixed_overhead_tokens=100, max_summary_tokens=200)


def _tool_response(call_id: str) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id=call_id, name="list_dir", arguments={"path": "."})],
        finish_reason="tool_calls",
    )


def _install_cost_model(monkeypatch) -> None:
    """Deterministic token costs: every tool result is 300, everything else 10."""
    def message_cost(message):
        return 300 if message.get("role") == "tool" else 10

    def chain(_provider, _model, messages, _tools):
        return sum(message_cost(message) for message in messages), "test-counter"

    monkeypatch.setattr("nanobot.agent.context_governance.estimate_message_tokens", message_cost)
    monkeypatch.setattr("nanobot.agent.context_governance.estimate_prompt_tokens_chain", chain)


def _loop_with_preset(tmp_path, child_provider):
    parent = MagicMock(spec=LLMProvider, provider_name="parent")
    parent.get_default_model.return_value = "parent-model"
    parent.generation = GenerationSettings()
    return AgentLoop(
        MessageBus(), parent, tmp_path, model_presets={"local": _PRESET},
        preset_snapshot_loader=lambda name: ProviderSnapshot(
            provider=child_provider, model=_PRESET.model,
            context_window_tokens=_PRESET.context_window_tokens,
            signature=(name,), generation=_PRESET.to_generation_settings(), model_preset=name,
        ),
    )


def _deterministic_consolidator(summaries: list[str]) -> Consolidator:
    consolidator = MagicMock(spec=Consolidator)
    consolidator.compactor_input_budget.return_value = _BUDGET
    consolidator.summarize_selected_prefix = AsyncMock(side_effect=list(summaries))
    consolidator.summarize_provider_compaction = AsyncMock(return_value=None)
    return consolidator


def _owner_ctx(loop) -> RequestContext:
    return RequestContext(
        "websocket", "topic", session_key="websocket:topic", runtime=loop.llm_runtime(),
    )


def _first_divergence(a: list[dict], b: list[dict]) -> int | None:
    """Index of the first (role, content) mismatch, or None when identical."""
    limit = min(len(a), len(b))
    for index in range(limit):
        if (a[index].get("role"), a[index].get("content")) != (
            b[index].get("role"), b[index].get("content"),
        ):
            return index
    return None if len(a) == len(b) else limit


def _tool_call_ids(messages: list[dict]) -> list[str]:
    return [m.get("tool_call_id") for m in messages if m.get("role") == "tool"]


def _continuation_index(messages: list[dict]) -> int:
    """Position of the in-turn continuation marker in a warm request."""
    for index, message in enumerate(messages):
        if message.get("content") == SUMMARY_CONTINUATION_TEXT:
            return index
    raise AssertionError("warm request carries no continuation marker")


def _marker_count(messages: list[dict]) -> int:
    return sum(1 for m in messages if m.get("content") == SUMMARY_CONTINUATION_TEXT)


# The provider-safe message keys (nanobot.providers.openai_compat_provider's
# _ALLOWED_MSG_KEYS): projecting captured requests onto these keys yields the
# exact wire payload shape — internal keys (_hidden_history, _meta, ...) are
# stripped, so equality here is the provider-ready prefix match.
_WIRE_KEYS = frozenset({
    "role", "content", "tool_calls", "tool_call_id", "name",
    "reasoning_content", "extra_content",
})


def _wire(message: dict) -> dict:
    return {key: value for key, value in message.items() if key in _WIRE_KEYS}


def _wire_divergence(a: list[dict], b: list[dict]) -> int | None:
    """First index where the provider-ready (wire) messages differ, or None."""
    limit = min(len(a), len(b))
    for index in range(limit):
        if _wire(a[index]) != _wire(b[index]):
            return index
    return None if len(a) == len(b) else limit


# The 2026-01 incident's pending delta ended in a large file result (the
# warm prefix was ~161k tokens); the marker must restore the prefix through
# that result, not merely across a short tail.
_LARGE_FILE_RESULT = "deployment-manifest:\n" + "x" * 4_000 + "\nlaunch code: violet"


def _install_incident_cost_model(monkeypatch) -> None:
    """Tool result = 170, everything else = 10, budget 1000: with six file
    rounds the 6th request (1100) is the first to exceed the budget, so the
    compaction's pending delta is the large 6th file result."""
    def message_cost(message):
        return 170 if message.get("role") == "tool" else 10

    def chain(_provider, _model, messages, _tools):
        return sum(message_cost(message) for message in messages), "test-counter"

    monkeypatch.setattr("nanobot.agent.context_governance.estimate_message_tokens", message_cost)
    monkeypatch.setattr("nanobot.agent.context_governance.estimate_prompt_tokens_chain", chain)


def _file_tool_response(call_id: str, name: str) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id=call_id, name=name, arguments={"path": f"{call_id}.txt"})],
        finish_reason="tool_calls",
    )


def _install_fake_subagent_tools(monkeypatch) -> None:
    """Control the subagent's tool results: five small ones, then the large
    file result (the incident's pending delta).

    ``ToolDispatch`` calls the resolved tool object's ``execute`` directly
    (bypassing ``ToolRegistry.execute``), so the instance method is wrapped.
    """
    from collections import deque

    from nanobot.agent.subagent import SubagentManager

    real_build = SubagentManager._build_tools

    def build(self, **kwargs):
        registry = real_build(self, **kwargs)
        queue = deque(["ok"] * 5 + [_LARGE_FILE_RESULT])

        for name in ("list_dir", "read_file"):
            tool = registry._tools.get(name)
            if tool is None:
                continue

            async def fake_execute(*args, **kw):
                return queue.popleft()

            tool.execute = fake_execute
        return registry

    monkeypatch.setattr(SubagentManager, "_build_tools", build)


@pytest.mark.asyncio
async def test_follow_up_renders_saved_summary_in_system_prefix(tmp_path, monkeypatch):
    """Incident shape: six file rounds, large pending result, follow_up.

    The marker must restore the provider-ready prefix through the large
    pending file result (byte-for-byte), after a non-trivial protected tail —
    not just across a short or empty tail.
    """
    _install_incident_cost_model(monkeypatch)
    _install_fake_subagent_tools(monkeypatch)
    child = MagicMock(spec=LLMProvider, provider_name="local")
    child.can_resume_conversation_state.return_value = False
    child.chat_stream_with_retry = AsyncMock(side_effect=[
        # Source: six file tool rounds; the 6th request compacts.
        _file_tool_response("call-f1", "list_dir"),
        _file_tool_response("call-f2", "read_file"),
        _file_tool_response("call-f3", "read_file"),
        _file_tool_response("call-f4", "read_file"),
        _file_tool_response("call-f5", "read_file"),
        _file_tool_response("call-f6", "read_file"),
        LLMResponse(content="Source done.", finish_reason="stop"),
        # Follow-up child: one warm request (the inherited tail plus the large
        # result already fit), then the final answer.
        LLMResponse(content="Child done.", finish_reason="stop"),
    ])
    loop = _loop_with_preset(tmp_path, child)
    loop.subagents.consolidator = _deterministic_consolidator([SRC_SUMMARY])
    # Keep consolidation on the task runtime (deterministic provider capture).
    loop.subagents._compaction_runtime_selector = None
    owner = "websocket:topic"
    base_prompt = loop.subagents._build_subagent_prompt()
    try:
        with request_context(_owner_ctx(loop)):
            started = await loop.tools.execute("subagent", {
                "action": "create", "model_preset": "local",
                "task": "Inspect the deployment", "wait": True,
            })
        assert started == "Source done."
        source_status, = loop.subagents.statuses_for_session(owner).values()
        source_task_id = source_status.task_id
        assert source_status.state == "done"

        requests = [call.kwargs["messages"] for call in child.chat_stream_with_retry.call_args_list]
        # Requests 0-5 grew warm (200, 380, 560, 740, 920, 1100 -> compacts);
        # request 6 is the post-compaction warm request the cache was built on.
        warm_source = requests[6]
        assert warm_source[0]["content"] == append_archived_context_to_system(base_prompt, SRC_SUMMARY)
        assert warm_source[0]["content"].count(ARCHIVED_CONTEXT_HEADING) == 1
        # The in-turn continuation marker anchors the resumed request: exactly
        # once, immediately before the large pending tool result (a6, r6),
        # after a non-trivial protected tail (not a short/empty tail).
        marker_index = _continuation_index(warm_source)
        assert warm_source[marker_index]["role"] == "user"
        assert marker_index >= 3, "the marker must sit after a non-trivial protected tail"
        assert warm_source[marker_index + 1].get("tool_calls", [{}])[0].get("id") == "call-f6"
        assert warm_source[marker_index + 2].get("tool_call_id") == "call-f6"
        assert warm_source[marker_index + 2]["content"] == _LARGE_FILE_RESULT

        _, source_session = loop.subagents.read_session(source_task_id, owner)
        assert source_session.metadata["_last_summary"]["text"] == SRC_SUMMARY
        assert source_session.metadata["_last_summary"]["continuation_boundary"] is not None

        with request_context(_owner_ctx(loop)):
            child_result = await loop.tools.execute("subagent", {
                "action": "follow_up", "task_id": source_task_id,
                "message": "What was the launch code?", "wait": True,
            })
        assert child_result == "Child done."

        child_request = child.chat_stream_with_retry.call_args_list[7].kwargs["messages"]
        # The legacy failure: a plain system prompt plus a synthetic
        # "Previous task context (saved summary):" user message diverged from
        # the warm prefix at message 2. Now the system block is byte-identical.
        assert child_request[0]["content"] == warm_source[0]["content"]
        assert not any(
            isinstance(m.get("content"), str)
            and "Previous task context (saved summary)" in m["content"]
            for m in child_request
        ), "the saved summary must not be replayed as a synthetic user message"
        # The continuation marker sits exactly once, at its original warm
        # position — immediately before the large pending tool result.
        assert _marker_count(child_request) == 1, "the continuation marker is projected exactly once"
        assert _continuation_index(child_request) == marker_index
        assert child_request[marker_index + 2]["content"] == _LARGE_FILE_RESULT
        # The source's protected tail plus delta replays exactly once.
        assert _tool_call_ids(child_request) == _tool_call_ids(warm_source)
        # Provider-ready prefix: the wire-key projection matches the warm
        # request through the large pending tool result, byte-for-byte; the
        # only residual divergence is the follow-up's own user turn.
        assert _wire_divergence(warm_source, child_request) == len(warm_source)
        # The follow-up's own message is the provider's real user turn.
        last = child_request[-1]
        assert last.get("role") == "user" and last.get("content") == "What was the launch code?"

        child_status = next(
            s for s in loop.subagents.statuses_for_session(owner).values()
            if s.continued_from_task_id == source_task_id
        )
        _, child_session = loop.subagents.read_session(child_status.task_id, owner)
        assert child_session.metadata["_last_summary"] == {
            "text": SRC_SUMMARY,
            "last_active": source_session.metadata["_last_summary"]["last_active"],
            "continuation_boundary": source_session.metadata["_last_summary"]["continuation_boundary"],
        }
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_follow_up_child_compacts_in_turn_and_repeat_follow_up_matches(
    tmp_path, monkeypatch,
):
    """Repeat case: the child compacts in-turn; a follow-up on the child matches.

    The repeat follow-up inherits the child's latest summary and its
    provider-ready prefix matches the child's warm request through the pending
    tool result. The marker count equals the warm request's count: if the
    child's compaction cut left the source's tombstone in the protected tail it
    is replayed verbatim (part of the warm prefix), and the child's own in-turn
    marker is the only new insertion — never a duplicated second copy.
    """
    _install_cost_model(monkeypatch)
    child = MagicMock(spec=LLMProvider, provider_name="local")
    child.can_resume_conversation_state.return_value = False
    child.chat_stream_with_retry = AsyncMock(side_effect=[
        # Source: four tool rounds; request 5 hits the budget and compacts.
        _tool_response("call-s1"), _tool_response("call-s2"),
        _tool_response("call-s3"), _tool_response("call-s4"),
        LLMResponse(content="Source done.", finish_reason="stop"),
        # Follow-up child: replays the warm tail, two rounds, then compacts.
        _tool_response("call-c1"), _tool_response("call-c2"),
        LLMResponse(content="Child done.", finish_reason="stop"),
        # Repeat follow-up on the child: one final round.
        LLMResponse(content="Grandchild done.", finish_reason="stop"),
    ])
    loop = _loop_with_preset(tmp_path, child)
    loop.subagents.consolidator = _deterministic_consolidator([SRC_SUMMARY, CHILD_SUMMARY])
    # Keep consolidation on the task runtime (deterministic provider capture).
    loop.subagents._compaction_runtime_selector = None
    owner = "websocket:topic"
    base_prompt = loop.subagents._build_subagent_prompt()
    try:
        with request_context(_owner_ctx(loop)):
            await loop.tools.execute("subagent", {
                "action": "create", "model_preset": "local",
                "task": "Inspect the deployment", "wait": True,
            })
        source_status, = loop.subagents.statuses_for_session(owner).values()
        source_task_id = source_status.task_id
        assert source_status.state == "done"

        with request_context(_owner_ctx(loop)):
            child_result = await loop.tools.execute("subagent", {
                "action": "follow_up", "task_id": source_task_id,
                "message": "What was the launch code?", "wait": True,
            })
        assert child_result == "Child done."

        child_status = next(
            s for s in loop.subagents.statuses_for_session(owner).values()
            if s.continued_from_task_id == source_task_id
        )

        # The child compacted in-turn. Its post-compaction system renders the
        # child's own summary — exactly one archived block; the inherited
        # summary was replaced, not stacked behind it.
        child_warm = child.chat_stream_with_retry.call_args_list[7].kwargs["messages"]
        assert child_warm[0]["content"] == append_archived_context_to_system(base_prompt, CHILD_SUMMARY)
        assert child_warm[0]["content"].count(ARCHIVED_CONTEXT_HEADING) == 1
        assert SRC_SUMMARY not in child_warm[0]["content"]
        # The child's compactor input carried the inherited context exactly once.
        (source_call, child_call) = (
            call.args[0] for call in loop.subagents.consolidator.summarize_selected_prefix.call_args_list
        )
        assert SRC_SUMMARY not in repr([m.get("content") for m in source_call])
        assert repr([m.get("content") for m in child_call]).count(SRC_SUMMARY) == 1

        # The latest summary owns the child's boundary at finalization: the
        # child's own checkpoint replaced the inherited one (a follow-up on
        # the child inherits the child's summary, not the source's).
        _, child_session_after = loop.subagents.read_session(child_status.task_id, owner)
        assert child_session_after.metadata["_last_summary"]["text"] == CHILD_SUMMARY

        with request_context(_owner_ctx(loop)):
            grandchild_result = await loop.tools.execute("subagent", {
                "action": "follow_up", "task_id": child_status.task_id,
                "message": "Confirm the launch code", "wait": True,
            })
        assert grandchild_result == "Grandchild done."

        grandchild_request = child.chat_stream_with_retry.call_args_list[8].kwargs["messages"]
        # The repeat follow-up inherits the child's latest summary; its
        # provider-ready prefix matches the child's warm request through the
        # pending tool result (system + tail + marker + delta, byte-for-byte).
        assert grandchild_request[0]["content"] == child_warm[0]["content"]
        assert _tool_call_ids(grandchild_request) == ["call-c1", "call-c2"]
        # Marker count equals the warm request's: a tombstone surviving the
        # child's cut is replayed (it is part of the warm prefix), and the
        # child's own in-turn marker is the only insertion — no duplication.
        assert _marker_count(grandchild_request) == _marker_count(child_warm)
        assert _marker_count(grandchild_request) >= 1
        assert _wire_divergence(child_warm, grandchild_request) == len(child_warm)
        # The only residual divergence is the grandchild's own user turn.
        last = grandchild_request[-1]
        assert last.get("role") == "user" and last.get("content") == "Confirm the launch code"
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_follow_up_child_without_compaction_preserves_the_inherited_checkpoint(
    tmp_path, monkeypatch,
):
    """A follow-up child that never compacts keeps the source's typed checkpoint."""
    _install_cost_model(monkeypatch)
    child = MagicMock(spec=LLMProvider, provider_name="local")
    child.can_resume_conversation_state.return_value = False
    child.chat_stream_with_retry = AsyncMock(side_effect=[
        _tool_response("call-s1"), _tool_response("call-s2"),
        _tool_response("call-s3"), _tool_response("call-s4"),
        LLMResponse(content="Source done.", finish_reason="stop"),
        LLMResponse(content="Violet.", finish_reason="stop"),
        # Second follow-up on the child (deduplication check).
        LLMResponse(content="Violet again.", finish_reason="stop"),
    ])
    loop = _loop_with_preset(tmp_path, child)
    loop.subagents.consolidator = _deterministic_consolidator([SRC_SUMMARY])
    loop.subagents._compaction_runtime_selector = None
    owner = "websocket:topic"
    base_prompt = loop.subagents._build_subagent_prompt()
    try:
        with request_context(_owner_ctx(loop)):
            await loop.tools.execute("subagent", {
                "action": "create", "model_preset": "local",
                "task": "Inspect the deployment", "wait": True,
            })
        source_status, = loop.subagents.statuses_for_session(owner).values()
        _, source_session = loop.subagents.read_session(source_status.task_id, owner)
        inherited = source_session.metadata["_last_summary"]
        assert inherited["text"] == SRC_SUMMARY

        with request_context(_owner_ctx(loop)):
            response = await loop.tools.execute("subagent", {
                "action": "follow_up", "task_id": source_status.task_id,
                "message": "What was the code?", "wait": True,
            })
        assert response == "Violet."

        warm_source = child.chat_stream_with_retry.call_args_list[4].kwargs["messages"]
        child_request = child.chat_stream_with_retry.call_args_list[5].kwargs["messages"]
        assert child_request[0]["content"] == warm_source[0]["content"]
        assert _tool_call_ids(child_request) == ["call-s3", "call-s4"]
        # The continuation marker is re-inserted once at the warm position, so
        # the shared prefix matches through the pending tool result and the only
        # divergence is the follow-up's own user turn.
        assert sum(
            1 for m in child_request if m.get("content") == SUMMARY_CONTINUATION_TEXT
        ) == 1
        assert _first_divergence(warm_source, child_request) == len(warm_source)

        child_status = next(
            s for s in loop.subagents.statuses_for_session(owner).values()
            if s.continued_from_task_id == source_status.task_id
        )
        _, child_session = loop.subagents.read_session(child_status.task_id, owner)
        # Uncompacted child: the inherited typed checkpoint (text, stamp, and
        # continuation anchor) is unchanged — it is what a later follow-up
        # inherits. The source's compacted request carried a marker, so the
        # anchor is a concrete replay position, not a guess.
        assert inherited["continuation_boundary"] == _continuation_index(warm_source) - 1
        assert child_session.metadata["_last_summary"] == {
            "text": inherited["text"],
            "last_active": inherited["last_active"],
            "continuation_boundary": inherited["continuation_boundary"],
        }
        # The projected marker persists as a hidden tombstone: exactly one, at
        # the typed anchor position in the child's raw transcript, user role.
        raw_marker_positions = [
            i for i, m in enumerate(child_session.messages) if is_continuation_marker(m)
        ]
        assert raw_marker_positions == [inherited["continuation_boundary"]]
        # ...replayed verbatim in the model-facing history (it is part of the
        # warm provider prefix), but hidden from the public (visible) history
        # and never a normal user ingress.
        model = child_session.get_history()
        assert [m.get("content") for m in model].index(SUMMARY_CONTINUATION_TEXT) == \
            inherited["continuation_boundary"]
        assert _marker_count(model) == 1
        public = child_session.get_history(include_runtime_context=False)
        assert not any(
            m.get("content") == SUMMARY_CONTINUATION_TEXT for m in public
        ), "the continuation marker must not appear in the visible history"

        # Deduplication: a second follow-up on the child must replay the
        # persisted tombstone (typed presence check at the anchor) instead of
        # inserting a second marker, so its provider-ready prefix still matches
        # the child's warm request exactly.
        child_warm = child.chat_stream_with_retry.call_args_list[5].kwargs["messages"]
        with request_context(_owner_ctx(loop)):
            grandchild_result = await loop.tools.execute("subagent", {
                "action": "follow_up", "task_id": child_status.task_id,
                "message": "Confirm the code", "wait": True,
            })
        assert grandchild_result == "Violet again."
        grandchild_request = child.chat_stream_with_retry.call_args_list[6].kwargs["messages"]
        assert _marker_count(grandchild_request) == _marker_count(child_warm) == 1, (
            "the persisted tombstone is replayed, never duplicated by a second insertion"
        )
        assert _wire_divergence(child_warm, grandchild_request) == len(child_warm)
        last = grandchild_request[-1]
        assert last.get("role") == "user" and last.get("content") == "Confirm the code"
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_follow_up_without_compaction_keeps_a_plain_system(tmp_path, monkeypatch):
    """Control: an uncompacted source yields a plain child with the full history."""
    _install_cost_model(monkeypatch)
    child = MagicMock(spec=LLMProvider, provider_name="local")
    child.can_resume_conversation_state.return_value = False
    child.chat_stream_with_retry = AsyncMock(side_effect=[
        _tool_response("call-s1"),
        LLMResponse(content="Source done.", finish_reason="stop"),
        LLMResponse(content="Control child done.", finish_reason="stop"),
    ])
    loop = _loop_with_preset(tmp_path, child)
    loop.subagents.consolidator = _deterministic_consolidator([])
    loop.subagents._compaction_runtime_selector = None
    owner = "websocket:topic"
    base_prompt = loop.subagents._build_subagent_prompt()
    try:
        with request_context(_owner_ctx(loop)):
            await loop.tools.execute("subagent", {
                "action": "create", "model_preset": "local",
                "task": "Inspect the deployment", "wait": True,
            })
        source_status, = loop.subagents.statuses_for_session(owner).values()
        _, source_session = loop.subagents.read_session(source_status.task_id, owner)
        assert "_last_summary" not in source_session.metadata

        with request_context(_owner_ctx(loop)):
            response = await loop.tools.execute("subagent", {
                "action": "follow_up", "task_id": source_status.task_id,
                "message": "What did you find?", "wait": True,
            })
        assert response == "Control child done."

        child_request = child.chat_stream_with_retry.call_args_list[2].kwargs["messages"]
        # No summary anywhere: the system prompt is the plain base prompt.
        assert child_request[0]["content"] == base_prompt
        assert ARCHIVED_CONTEXT_HEADING not in child_request[0]["content"]
        assert not any(
            isinstance(m.get("content"), str)
            and "Previous task context (saved summary)" in m["content"]
            for m in child_request
        )
        # The full history replays exactly once, then the real user turn.
        assert _tool_call_ids(child_request) == ["call-s1"]
        last = child_request[-1]
        assert last.get("role") == "user" and last.get("content") == "What did you find?"

        child_status = next(
            s for s in loop.subagents.statuses_for_session(owner).values()
            if s.continued_from_task_id == source_status.task_id
        )
        _, child_session = loop.subagents.read_session(child_status.task_id, owner)
        assert "_last_summary" not in child_session.metadata
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_native_compaction_raw_fallback_preserves_the_inherited_summary(tmp_path):
    """A follow-up child's inherited summary survives a raw-checkpoint fallback.

    The raw checkpoint is built from non-system messages, so the inherited
    summary — visible only in the instruction prefix — can survive a
    provider-native compaction only through the ``previous_summary`` carry.
    ``from_messages`` must therefore set it as ``active_summary`` (which the
    governor passes to the provider-compaction consolidator): when the
    archiver's LLM call fails and the raw fallback runs, the committed
    checkpoint keeps both the inherited context and the new raw evidence.
    """
    archiver_provider = MagicMock(aclose=AsyncMock())
    archiver_provider.can_resume_conversation_state.return_value = True
    # The archiver's LLM call produces nothing: the raw checkpoint fallback
    # runs instead of a summarized checkpoint.
    archiver_provider.chat_stream_with_retry = AsyncMock(
        return_value=LLMResponse(content=""),
    )
    archiver_provider.generation = GenerationSettings(max_tokens=1024)
    runtime = LLMRuntime.capture(archiver_provider, "test-model", context_window_tokens=4096)
    consolidator = Consolidator(
        store=MemoryStore(tmp_path),
        sessions=MagicMock(),
        build_messages=MagicMock(return_value=[]),
        get_tool_definitions=MagicMock(return_value=[]),
    )

    system = append_archived_context_to_system("subagent base prompt", SRC_SUMMARY)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "What was the launch code?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call-c1", "type": "function",
                "function": {"name": "exec", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call-c1", "name": "exec", "content": "NEW_EVIDENCE"},
    ]
    compaction = ContextCompactionState.from_messages(
        messages,
        MagicMock(),
        partial(
            consolidator.summarize_provider_compaction,
            runtime=runtime,
            session_key="subagent:child",
            tools=[],
            persist=False,
            allow_provider_state=True,
        ),
        inherited_summary=SRC_SUMMARY,
    )
    # The wiring: the inherited summary is the active carry for the
    # provider-compaction consolidation (previously None, so the raw
    # fallback dropped it).
    assert compaction.active_summary == SRC_SUMMARY

    provider = MagicMock(spec=LLMProvider)
    state = ModelRequestState(
        config=ContextGovernanceConfig(
            provider=provider,
            model="test-model",
            tools=MagicMock(get_definitions=MagicMock(return_value=[])),
            workspace=None,
            session_key="subagent:child",
            max_tool_result_chars=100_000,
            context_window_tokens=4096,
            max_tokens=1024,
        ),
        compaction=compaction,
        conversation=ProviderConversationStateController(
            provider=provider, model="test-model", messages=messages,
        ),
    )
    response = LLMResponse(content="ok")
    response.provider_compaction_applied = True
    response.provider_compaction_scope = "prior_context"
    response.provider_compaction_state = ProviderConversationState(
        kind="openai_responses", provider="openai:test", model="test-model",
        version=1, payload={"items": []},
    )

    await ContextGovernor().summarize_provider_compaction(
        state, response, current_request_boundary=None,
    )

    checkpoint = compaction.active_summary
    assert checkpoint is not None
    # The raw fallback kept the inherited summary through the previous_summary
    # carry — it never appeared in the non-system raw evidence.
    assert "[Previous archived context]" in checkpoint
    assert SRC_SUMMARY in checkpoint
    assert "[Newly archived raw context]" in checkpoint
    assert "NEW_EVIDENCE" in checkpoint
    # The system block was not replayed into the raw checkpoint: memory drops
    # system messages, the carry is the only preservation channel.
    assert ARCHIVED_CONTEXT_HEADING not in checkpoint


def test_inherited_tail_history_and_index_agree():
    """A follow-up child's assistant-leading tail: history and index mapping agree.

    The model-facing history anchors the inherited tail at its head (the
    summary carries the archived context), so the position-to-raw-index
    mapping — which session (manual/SDK) compaction uses to choose archive
    ends and checkpoint insertion points — must make the same replay-start
    decision. The anchoring is scoped to the actual follow-up child's full
    boundary: ordinary markerless sessions and mid-tail slices keep the
    legacy first-user alignment.
    """
    from datetime import datetime, timezone

    session = Session(key="subagent:child")
    session.messages = [
        {
            "role": "assistant",
            "content": "a3",
            "tool_calls": [{
                "id": "c3", "type": "function",
                "function": {"name": "exec", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "c3", "name": "exec", "content": "r3"},
        {"role": "assistant", "content": "a4"},
        {"role": "user", "content": "fu"},
    ]
    session.metadata["_last_summary"] = {
        "text": SRC_SUMMARY,
        "last_active": datetime(2026, 12, 3, 0, 0, 0, tzinfo=timezone.utc).isoformat(),
    }

    history = session.get_history(include_runtime_context=False)
    # The full assistant-leading tail replays verbatim from the head.
    assert [m.get("content") for m in history] == ["a3", "r3", "a4", "fu"]
    # History/index agreement: each model-facing position maps to the exact
    # raw message that produced it (a misaligned start would map position 0
    # to the user turn, and session compaction would archive the wrong range).
    for position, entry in enumerate(history):
        raw_index = session.message_index_at_history_position(position)
        assert raw_index is not None
        assert session.messages[raw_index].get("content") == entry.get("content")
    assert session.message_index_at_history_position(len(history)) is None

    # Scoping: a mid-tail slice (max_messages) keeps the legacy first-user
    # alignment — the inherited anchor only applies at the full boundary.
    assert [
        m.get("content")
        for m in session.get_history(max_messages=2, include_runtime_context=False)
    ] == ["fu"]

    # Scoping: an ordinary legacy markerless session (no inherited summary)
    # keeps the legacy alignment in both views.
    plain = Session(key="cli:plain")
    plain.messages = [
        {"role": "assistant", "content": "orphaned reply"},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
    ]
    assert [
        m.get("content") for m in plain.get_history(include_runtime_context=False)
    ] == ["first question", "first answer"]
    assert plain.message_index_at_history_position(0) == 1


@pytest.mark.asyncio
async def test_legacy_checkpoint_without_boundary_projects_no_marker(tmp_path, monkeypatch):
    """A pre-fix (legacy) checkpoint has no ``continuation_boundary`` key.

    The follow-up must project no marker — the anchor is typed metadata, never
    inferred from the marker-shaped user message the source's warm request
    carried — and the child's inherited checkpoint records the missing anchor
    as ``None``.
    """
    _install_cost_model(monkeypatch)
    real_commit = Session.commit_summary_checkpoint

    def legacy_commit(self, summary, **kwargs):
        real_commit(self, summary, **kwargs)
        self.metadata["_last_summary"].pop("continuation_boundary", None)

    monkeypatch.setattr(Session, "commit_summary_checkpoint", legacy_commit)
    child = MagicMock(spec=LLMProvider, provider_name="local")
    child.can_resume_conversation_state.return_value = False
    child.chat_stream_with_retry = AsyncMock(side_effect=[
        _tool_response("call-s1"), _tool_response("call-s2"),
        _tool_response("call-s3"), _tool_response("call-s4"),
        LLMResponse(content="Source done.", finish_reason="stop"),
        LLMResponse(content="Legacy child done.", finish_reason="stop"),
    ])
    loop = _loop_with_preset(tmp_path, child)
    loop.subagents.consolidator = _deterministic_consolidator([SRC_SUMMARY])
    loop.subagents._compaction_runtime_selector = None
    owner = "websocket:topic"
    try:
        with request_context(_owner_ctx(loop)):
            await loop.tools.execute("subagent", {
                "action": "create", "model_preset": "local",
                "task": "Inspect the deployment", "wait": True,
            })
        source_status, = loop.subagents.statuses_for_session(owner).values()
        _, source_session = loop.subagents.read_session(source_status.task_id, owner)
        # The legacy checkpoint: summary text and stamp, no typed anchor key.
        assert source_session.metadata["_last_summary"]["text"] == SRC_SUMMARY
        assert "continuation_boundary" not in source_session.metadata["_last_summary"]

        with request_context(_owner_ctx(loop)):
            await loop.tools.execute("subagent", {
                "action": "follow_up", "task_id": source_status.task_id,
                "message": "What was the code?", "wait": True,
            })

        warm_source = child.chat_stream_with_retry.call_args_list[4].kwargs["messages"]
        child_request = child.chat_stream_with_retry.call_args_list[5].kwargs["messages"]
        # The source's in-turn compaction carried the marker; the follow-up
        # projects none — never inferred from that marker-shaped user message.
        assert _marker_count(warm_source) == 1
        assert _marker_count(child_request) == 0
        # The provider-ready prefix diverges exactly at the marker's warm
        # position: the child has no marker there, the tail replays once.
        assert _tool_call_ids(child_request) == ["call-s3", "call-s4"]
        assert _first_divergence(warm_source, child_request) == _continuation_index(warm_source)
        last = child_request[-1]
        assert last.get("role") == "user" and last.get("content") == "What was the code?"

        child_status = next(
            s for s in loop.subagents.statuses_for_session(owner).values()
            if s.continued_from_task_id == source_status.task_id
        )
        _, child_session = loop.subagents.read_session(child_status.task_id, owner)
        # The inherited checkpoint records the missing anchor as None.
        assert child_session.metadata["_last_summary"] == {
            "text": SRC_SUMMARY,
            "last_active": source_session.metadata["_last_summary"]["last_active"],
            "continuation_boundary": None,
        }
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_in_turn_compaction_continuation_boundary_for_delta_shape(monkeypatch):
    """The in-turn continuation anchor is recorded only for ongoing work.

    A compacted request whose unsent delta contains a fresh user input
    projects no marker and records ``continuation_boundary = None`` (the user
    input defines the next task). A delta that is the ongoing tool exchange
    (no user input) anchors the marker after the protected tail and records
    the protected-tail length.
    """
    monkeypatch.setattr(
        "nanobot.agent.context_governance.estimate_prompt_tokens_chain",
        lambda *_args: (100, "test-counter"),
    )

    async def run_case(with_user_in_delta: bool):
        consolidate = AsyncMock(return_value="fresh checkpoint")
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "inspect the project"},
            {
                "role": "assistant", "content": None,
                "tool_calls": [{
                    "id": "call-1", "type": "function",
                    "function": {"name": "inspect", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call-1", "name": "inspect", "content": "r1"},
            # A blank assistant turn inside the accepted region: the protected
            # tail will contain it, so the anchor must be the replayed count
            # (2), not the raw tail length (3).
            {"role": "assistant", "content": "   "},
            # The ongoing tool exchange still in flight (the unsent delta).
            {
                "role": "assistant", "content": None,
                "tool_calls": [{
                    "id": "call-2", "type": "function",
                    "function": {"name": "inspect", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call-2", "name": "inspect", "content": "r2"},
        ]
        if with_user_in_delta:
            # A fresh user input arrives in the unsent delta (injected mid-turn).
            messages.append({"role": "user", "content": "new task direction"})
        compaction = ContextCompactionState.from_messages(
            messages, consolidate, None, compactor_input_budget=_BUDGET,
        )
        # The first turn plus the blank turn are accepted (as
        # ``accept_request`` would have set it); the rest is the unsent delta
        # of the request being compacted.
        from copy import deepcopy

        compaction.accepted_messages = deepcopy(messages[:5])
        compaction.raw_accepted_boundary = 5
        provider = MagicMock(spec=LLMProvider)
        provider.can_resume_conversation_state.return_value = False
        state = ModelRequestState(
            config=ContextGovernanceConfig(
                provider=provider,
                model="test-model",
                tools=MagicMock(get_definitions=MagicMock(return_value=[])),
                workspace=None,
                session_key="subagent:child",
                max_tool_result_chars=100_000,
                context_window_tokens=4096,
                max_tokens=1024,
            ),
            compaction=compaction,
            conversation=ProviderConversationStateController(
                provider=provider, model="test-model", messages=messages,
            ),
        )
        prepared = await ContextGovernor()._compact_request_history(
            state, compaction, messages, (1, "test"), tool_definitions=[],
        )
        return prepared, compaction

    # Fresh user input in the unsent delta: no marker, no anchor.
    prepared, compaction = await run_case(with_user_in_delta=True)
    assert compaction.summary_checkpoint is not None
    assert compaction.summary_checkpoint.continuation_boundary is None
    assert _marker_count(prepared) == 0
    assert prepared[-1]["content"] == "new task direction"

    # Ongoing work without new user input: exactly one marker, immediately
    # before the delta, and the checkpoint records the replayed-tail count
    # (the canonical anchor unit — the blank turn in the tail does not count).
    from nanobot.session.summary import is_empty_assistant_message, replayed_tail_length

    prepared, compaction = await run_case(with_user_in_delta=False)
    assert compaction.summary_checkpoint is not None
    boundary = compaction.summary_checkpoint.continuation_boundary
    assert isinstance(boundary, int) and not isinstance(boundary, bool)
    assert _marker_count(prepared) == 1
    marker_index = next(
        i for i, m in enumerate(prepared) if m.get("content") == SUMMARY_CONTINUATION_TEXT
    )
    # prepared = [summary system, *protected tail, marker, *delta]: the marker
    # sits immediately before the delta (the tool exchange) — never inside it —
    # even though the raw tail is longer than the anchor (the blank turn is
    # replayed in the warm request but not in the follow-up child's copy).
    assert prepared[marker_index + 1]["role"] == "assistant"
    assert prepared[marker_index + 1].get("tool_calls", [{}])[0].get("id") == "call-2"
    # The protected tail region (after the summary system, before the marker)
    # does contain the blank turn, and the anchor counts only its replayed
    # messages — the same skip rules the child's copy applies.
    tail_region = prepared[1:marker_index]
    assert any(is_empty_assistant_message(m) for m in tail_region)
    assert boundary == replayed_tail_length(tail_region)


def test_continuation_marker_insert_index():
    """The replay-unit anchor resolves through the replay rules; a tombstone
    occupying the slot is a valid replay (distinct from an invalid anchor).
    """
    from datetime import datetime, timezone

    from nanobot.session.history_visibility import HIDDEN_HISTORY_META
    from nanobot.session.manager import ContinuationMarkerProjection
    from nanobot.session.summary import continuation_marker_message

    def child_session(messages: list[dict]) -> Session:
        session = Session(key="subagent:child")
        session.messages = messages
        session.metadata["_last_summary"] = {
            "text": SRC_SUMMARY,
            "last_active": datetime(2026, 12, 3, tzinfo=timezone.utc).isoformat(),
        }
        return session

    tail_a = {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c3", "type": "function",
                        "function": {"name": "exec", "arguments": "{}"}}],
    }
    tail_r = {"role": "tool", "tool_call_id": "c3", "name": "exec", "content": "r3"}
    a4 = {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c4", "type": "function",
                        "function": {"name": "exec", "arguments": "{}"}}],
    }
    r4 = {"role": "tool", "tool_call_id": "c4", "name": "exec", "content": "r4"}
    fu = {"role": "user", "content": "fu"}
    tomb = continuation_marker_message()

    # Fresh follow-up child (no checkpoint entry): tail [a3, r3], anchor 2 —
    # the model-facing slot is the same index, before the delta's head.
    session = child_session([tail_a, tail_r, a4, r4, fu])
    assert session.continuation_marker_insert_index(2) == ContinuationMarkerProjection(insert_at=2)
    # A tombstone occupying the anchor slot is a valid replay: no insertion,
    # but reported as ``replayed`` — distinct from an invalid anchor.
    session = child_session([tail_a, tail_r, tomb, a4, r4, fu])
    assert session.continuation_marker_insert_index(2) == ContinuationMarkerProjection(
        insert_at=None, replayed=True,
    )
    # A tombstone earlier in the tail does not deduplicate: the slot after the
    # tail is free, so the marker is projected at the anchor position.
    session = child_session([tomb, tail_a, tail_r, a4, r4, fu])
    assert session.continuation_marker_insert_index(3) == ContinuationMarkerProjection(insert_at=3)
    # A compacted session keeps a leading checkpoint entry: the tail begins at
    # index 1, and the anchor still resolves to the same model-facing slot.
    checkpoint = {"role": "user", "content": SUMMARY_CONTINUATION_TEXT,
                  HIDDEN_HISTORY_META: True}
    session = child_session([checkpoint, tail_a, tail_r, a4, r4, fu])
    assert session.continuation_marker_insert_index(2) == ContinuationMarkerProjection(insert_at=2)
    # Malformed and out-of-range anchors are invalid (not replays): no marker
    # is projected at all.
    session = child_session([tail_a, tail_r, a4, r4, fu])
    assert session.continuation_marker_insert_index(99) == ContinuationMarkerProjection(insert_at=None)
    assert session.continuation_marker_insert_index(-1) == ContinuationMarkerProjection(insert_at=None)
    assert session.continuation_marker_insert_index("2") == ContinuationMarkerProjection(insert_at=None)


@pytest.mark.asyncio
async def test_create_child_with_filtered_empty_assistant_anchors_before_the_delta(tmp_path):
    """Real ``create_child`` with a protected tail that holds a filtered empty
    assistant turn.

    ``create_child`` copies the source's model-facing history (empty assistant
    turns and the checkpoint are dropped) while inheriting the anchor
    unchanged. The anchor is the canonical replay unit — the child's own raw
    tail length — so the marker lands before the first delta message (the
    tool call/result pair), never inside it. A chained ``create_child`` copy
    replays the persisted typed tombstone instead of inserting a second
    marker, and the anchor stays valid across the chain.
    """
    from datetime import datetime, timezone

    from nanobot.session.manager import SessionManager, SessionPolicy
    from nanobot.session.summary import (
        append_archived_context_to_system,
        continuation_marker_message,
        is_continuation_marker,
        is_empty_assistant_message,
    )
    from nanobot.session.types import PARENT_SESSION_KEY, SESSION_TYPE_KEY

    ts = datetime(2026, 12, 3, tzinfo=timezone.utc)
    system = append_archived_context_to_system("subagent base prompt", SRC_SUMMARY)
    a3 = {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c3", "type": "function",
                        "function": {"name": "exec", "arguments": "{}"}}],
    }
    r3 = {"role": "tool", "tool_call_id": "c3", "name": "exec", "content": "r3"}
    blank = {"role": "assistant", "content": "   "}
    a4 = {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c4", "type": "function",
                        "function": {"name": "exec", "arguments": "{}"}}],
    }
    r4 = {"role": "tool", "tool_call_id": "c4", "name": "exec", "content": "r4"}

    manager = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    source = manager.get_or_create("subagent:source")
    # A follow-up source is itself a child of the owner session.
    source.metadata[SESSION_TYPE_KEY] = "conversation"
    source.metadata[PARENT_SESSION_KEY] = "websocket:owner"
    # Archived region (replaced by the summary) + protected tail
    # [a3, r3, blank] (3 raw, 2 replayed) + unsent delta [a4, r4].
    source.messages = [
        {"role": "user", "content": "inspect the deployment"},
        {"role": "assistant", "content": "a1"},
        a3, r3, blank, a4, r4,
    ]
    source.commit_summary_checkpoint(
        SRC_SUMMARY, insert_at=2, last_active=ts, continuation_boundary=2,
    )
    manager.save(source)
    child_key = "subagent:child"
    child = await manager.state.create_child(
        "websocket:owner", child_key,
        metadata={SESSION_TYPE_KEY: "conversation"},
        content="What was the code?",
        policy=SessionPolicy(),
        source_key="subagent:source",
    )
    await manager.state.aclose()

    # The copy is the model-facing history: the blank turn and the checkpoint
    # are filtered (the tool-call assistants keep their None content), and the
    # anchor is inherited in its canonical replay unit (no coordinate rewrite
    # at copy time).
    assert [
        (m.get("role"), m.get("tool_call_id") or (m.get("tool_calls") or [{}])[0].get("id"))
        for m in child.messages
    ] == [
        ("assistant", "c3"), ("tool", "c3"), ("assistant", "c4"), ("tool", "c4"),
        ("user", None),
    ]
    assert child.metadata["_last_summary"]["continuation_boundary"] == 2

    projection = child.continuation_marker_insert_index(2)
    assert projection.insert_at == 2 and projection.replayed is False

    history = child.get_history()
    history.insert(projection.insert_at, continuation_marker_message())
    child_request = [{"role": "system", "content": system}, *history]

    # No broken adjacency: the marker sits before the delta's head, and the
    # tool call/result pair (c4) stays adjacent in the child's request.
    marker_index = _continuation_index(child_request)
    assert child_request[marker_index + 1].get("tool_calls", [{}])[0].get("id") == "c4"
    assert child_request[marker_index + 2].get("tool_call_id") == "c4"

    # Wire prefix: the source's warm request (the raw protected tail, blank
    # turn included) and the child's request agree on every message the child
    # replays — the marker sits at the same relative position (before a4)
    # in both.
    warm = [
        {"role": "system", "content": system}, a3, r3, blank,
        continuation_marker_message(), a4, r4,
    ]
    assert warm[_continuation_index(warm) + 1].get("tool_calls", [{}])[0].get("id") == "c4"
    warm_replayed = [m for m in warm if not is_empty_assistant_message(m)]
    assert _wire_divergence(warm_replayed, child_request) == len(warm_replayed)

    # Chained copy: the child's persisted run transcript (the projected marker
    # survives as a typed tombstone) is copied again by a second create_child —
    # the anchor stays valid in its own coordinates and the tombstone replays
    # instead of a second insertion.
    manager2 = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    child_live = manager2.get_or_create(child_key)
    child_live.messages = [
        a3, r3, continuation_marker_message(), a4, r4,
        {"role": "user", "content": "What was the code?"},
    ]
    manager2.save(child_live)
    try:
        grandchild = await manager2.state.create_child(
            "websocket:owner", "subagent:grandchild",
            metadata={SESSION_TYPE_KEY: "conversation"},
            content="Confirm?",
            policy=SessionPolicy(),
            source_key=child_key,
        )
    finally:
        await manager2.state.aclose()

    # The typed tombstone replays verbatim in the copy (meta preserved), and
    # the anchor is invariant across the chain.
    assert grandchild.messages[2].get("content") == SUMMARY_CONTINUATION_TEXT
    assert is_continuation_marker(grandchild.messages[2])
    assert grandchild.metadata["_last_summary"]["continuation_boundary"] == 2

    projection = grandchild.continuation_marker_insert_index(2)
    assert projection.insert_at is None and projection.replayed is True

    grandchild_request = [{"role": "system", "content": system}, *grandchild.get_history()]
    # One marker, at the same position; the provider-ready prefix matches the
    # child's warm request through its pending tool result.
    assert _marker_count(grandchild_request) == 1
    assert _continuation_index(grandchild_request) == 3
    assert _wire_divergence(child_request, grandchild_request) == len(child_request)
    # Public view: the tombstone is never a user-visible message.
    assert not any(
        is_continuation_marker(m) or m.get("content") == SUMMARY_CONTINUATION_TEXT
        for m in grandchild.get_history(include_runtime_context=False)
    )
