"""The shared successful-prefix compaction execution.

Idle/manual/session and context-pressure compaction run the same execution
abstraction when prefix selection succeeds:
``Consolidator.summarize_selected_prefix``. Both production routes bind that
method as the runner's ``consolidate_history`` (``AgentLoop`` and the
subagent), so a selected prefix is summarized through one path that applies
the shared compactor budget and staging rules: one compactor request when the
prepared prefix fits it, otherwise the same partitioning the session planner
uses, every stage under one shared staged timeout, and no raw-checkpoint
substitution anywhere in that path.

Checkpoint ownership stays distinct: the turn commits a turn-owned
``SessionSummaryCheckpoint`` only after the post-compaction request is built;
the session commits through the session store only after execution returns a
checkpoint. Only prefix-selection failure may run a different emergency
method: in-turn compaction summarizes the whole accepted history (through the
same strict execution); session compaction keeps the legacy full-range
archive (or skips, for a floor no-op). A provider, summary, or storage
failure after a viable cut is an explicit failure (turn:
``CompactionSummaryError``; session: no commit, ``failed`` lifecycle), never
an alternate summarization.
"""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.runner_helpers import make_run_spec
from nanobot.agent.context import TranscriptInput
from nanobot.agent.context_governance import (
    BACKFILL_CONTENT,
    CompactionSummaryError,
    ContextCompactionState,
    ContextGovernanceConfig,
    ContextGovernor,
    ContextWindowExceededError,
    ModelRequestState,
)
from nanobot.agent.memory import (
    CompactionPlan,
    Consolidator,
    MemoryArchiver,
)
from nanobot.agent.runner import AgentRunner
from nanobot.config.schema import AgentDefaults
from nanobot.events import CompactionLifecycle, EventSink
from nanobot.providers.base import GenerationSettings, LLMProvider, LLMResponse
from nanobot.providers.conversation_state import ProviderConversationStateController
from nanobot.session.manager import Session
from nanobot.session.summary import CompactorInputBudget, is_summary_checkpoint
from nanobot.utils.llm_runtime import LLMRuntime

_MAX_TOOL_RESULT_CHARS = AgentDefaults().max_tool_result_chars

_SESSION_MESSAGES = [
    {"role": "user", "content": "q1"},
    {"role": "assistant", "content": "a1 old work"},
    {"role": "user", "content": "q2"},
    {"role": "assistant", "content": "a2"},
]

_STAGED_SESSION_MESSAGES = [
    {"role": "user", "content": "q1"},
    {"role": "assistant", "content": "a1-old"},
    {"role": "user", "content": "q2"},
    {"role": "assistant", "content": "a2-old"},
    {"role": "user", "content": "q3"},
    {"role": "assistant", "content": "a3-old"},
    {"role": "user", "content": "q4"},
    {"role": "assistant", "content": "a4"},
]


def _build_session_messages(
    *,
    history,
    current_message,
    channel=None,
    workspace=None,
    session_summary=None,
) -> list[dict[str, Any]]:
    messages = [
        {
            "role": "system",
            "content": (
                session_summary["text"] if session_summary is not None else "system"
            ),
        },
        *history,
    ]
    if current_message is not None:
        messages.append({"role": "user", "content": current_message})
    return messages


def _cost_model(
    monkeypatch,
    heavy: str = "old",
    heavy_cost: int = 900,
    light_cost: int = 10,
) -> None:
    """Deterministic token costs: messages containing *heavy* vs everything else.

    Patches both the governor's and the consolidator's estimators so the
    shared planner, the shared execution's sizing, and the session's exact
    sizing see the same numbers.
    """

    def estimate(_provider, _model, messages, _tools):
        return (
            sum(
                heavy_cost if heavy in str(message.get("content") or "") else light_cost
                for message in messages
            ),
            "test-counter",
        )

    def estimate_message(message):
        return (
            heavy_cost if heavy in str(message.get("content") or "") else light_cost
        )

    for module in (
        "nanobot.agent.context_governance",
        "nanobot.agent.memory",
    ):
        monkeypatch.setattr(f"{module}.estimate_prompt_tokens_chain", estimate)
        monkeypatch.setattr(f"{module}.estimate_message_tokens", estimate_message)


def _replay_config(window: int = 2000, **kwargs) -> ContextGovernanceConfig:
    return ContextGovernanceConfig(
        provider=MagicMock(spec=LLMProvider),
        model="test-model",
        tools=MagicMock(get_definitions=MagicMock(return_value=[])),
        workspace=None,
        session_key="cut-test",
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        context_window_tokens=window,
        max_tokens=100,
        **kwargs,
    )


def _runtime(provider: LLMProvider | None = None) -> LLMRuntime:
    return LLMRuntime(
        provider=provider or MagicMock(spec=LLMProvider),
        model="test-model",
        generation=GenerationSettings(max_tokens=200),
        context_window_tokens=2000,
    )


def _consolidator() -> Consolidator:
    return Consolidator(
        MagicMock(),
        MagicMock(),
        _build_session_messages,
        lambda: [],
    )


def _real_consolidator(provider: LLMProvider) -> Consolidator:
    """A real Consolidator whose store records every persistence attempt."""
    store = MagicMock()
    store._normalize_history_entry.side_effect = lambda text: text
    store.append_history = MagicMock()
    store.raw_archive = MagicMock(return_value="RAW-DUMP")
    store._build_raw_checkpoint = MagicMock(return_value="RAW-DUMP")
    return Consolidator(
        store,
        MagicMock(),
        _build_session_messages,
        lambda: [],
    )


def _staged_provider(responses: list[str]):
    """A scripted provider: one response per summarizer request, in order."""
    provider = MagicMock(spec=LLMProvider)
    provider.can_resume_conversation_state.return_value = False
    requests: list[list[dict[str, Any]]] = []

    async def chat_stream_with_retry(*, messages, **_kwargs):
        requests.append(messages)
        return LLMResponse(content=responses.pop(0), tool_calls=[])

    provider.chat_stream_with_retry = chat_stream_with_retry
    return provider, requests


def _failing_provider(failure: str) -> tuple[LLMProvider, list[int]]:
    """A real archiver's actual failure modes, not an injected empty callback.

    Returns the provider and the list of summarizer requests it received.
    """
    provider = MagicMock(spec=LLMProvider)
    provider.can_resume_conversation_state.return_value = False
    calls: list[int] = []
    if failure == "raise":
        async def chat_stream_with_retry(*, messages, **_kwargs):
            calls.append(len(messages))
            raise RuntimeError("provider down")

        provider.chat_stream_with_retry = chat_stream_with_retry
    else:

        async def chat_stream_with_retry(*, messages, **_kwargs):
            calls.append(len(messages))
            if failure == "error_finish":
                return LLMResponse(
                    content="partial", tool_calls=[], finish_reason="error",
                )
            return LLMResponse(content="", tool_calls=[])

        provider.chat_stream_with_retry = chat_stream_with_retry
    return provider, calls


def _bind_executor(
    consolidator: Consolidator,
    *,
    runtime: LLMRuntime,
    session_key: str,
    persist: bool = False,
):
    """Bind the shared execution exactly the way AgentLoop/subagent do."""
    return partial(
        consolidator.summarize_selected_prefix,
        runtime=runtime,
        session_key=session_key,
        tools=[],
        no_tool_contract=True,
        persist=persist,
    )


def _governor_state(
    raw: list[dict],
    *,
    delta: list[dict],
    budget: CompactorInputBudget | None,
    consolidate,
    window: int = 2000,
    events: EventSink | None = None,
) -> tuple[ModelRequestState, ContextCompactionState]:
    provider = MagicMock(spec=LLMProvider)
    tools = MagicMock()
    tools.get_definitions.return_value = []
    config = ContextGovernanceConfig(
        provider=provider,
        model="test-model",
        tools=tools,
        workspace=None,
        session_key="cut-test",
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        context_window_tokens=window,
        max_tokens=100,
    )
    compaction = ContextCompactionState.from_messages(
        raw,
        consolidate,
        None,
        compactor_input_budget=budget,
    )
    state = ModelRequestState(
        config=config,
        compaction=compaction,
        conversation=ProviderConversationStateController(
            provider=provider,
            model="test-model",
            messages=list(raw),
        ),
    )
    if events is not None:
        state.events = events
    return state, compaction


def _collecting_sink() -> tuple[list[Any], EventSink]:
    events: list[Any] = []

    async def publish(event):
        events.append(event)

    return events, EventSink(publish=publish)


# ---------------------------------------------------------------------------
# Common successful path: both routes run one shared prefix execution
# ---------------------------------------------------------------------------


async def test_common_success_path_shares_selected_prefix_execution(monkeypatch):
    """Both routes summarize the identical prepared prefix through one method.

    The in-turn request binds ``Consolidator.summarize_selected_prefix``
    exactly as the production loop does; the session plan executes the same
    method. Both therefore reach the same ``MemoryArchiver.archive`` call
    with the same non-system source messages.
    """
    _cost_model(monkeypatch)
    runtime = _runtime()
    consolidator = _consolidator()
    provider, turn_requests = _staged_provider(["done"])

    archived_sources: list[list[dict[str, Any]]] = []

    async def archive(self, source_messages, **_kwargs):
        archived_sources.append(source_messages)
        return "shared checkpoint"

    monkeypatch.setattr(MemoryArchiver, "archive", archive)

    calls: list[tuple] = []
    original = Consolidator.summarize_selected_prefix

    async def spy(self, *args, **kwargs):
        calls.append(args)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(Consolidator, "summarize_selected_prefix", spy)

    # Session (idle/manual) route: shared planner + shared execution.
    session = Session(key="chan:shared", messages=[dict(m) for m in _SESSION_MESSAGES])
    plan = await consolidator.plan_idle_compaction(
        session, runtime=runtime, replay_config=_replay_config(),
    )
    assert plan is not None
    assert plan.skip_reason is None
    assert plan.prefix is not None
    assert plan.stages is None
    session_summary = await consolidator._execute_compaction(
        plan, runtime=runtime, session_key=session.key, persist=False,
    )
    assert session_summary == "shared checkpoint"

    # In-turn (context pressure) route: the production binding shape.
    history = [dict(m) for m in _SESSION_MESSAGES]

    def build_transcript(transcript: TranscriptInput) -> list[dict]:
        return _build_session_messages(
            history=transcript.history,
            current_message=transcript.current_message,
            session_summary=transcript.session_summary,
        )

    result = await AgentRunner().run(make_run_spec(
        provider,
        initial_messages=None,
        transcript_input=TranscriptInput(
            history=history,
            current_message="continue the current task",
        ),
        transcript_builder=build_transcript,
        # The production loop binds this exact method with these same
        # keyword arguments (nanobot/agent/loop.py, subagent.py).
        consolidate_history=_bind_executor(
            consolidator, runtime=runtime, session_key=session.key,
        ),
        tools=MagicMock(get_definitions=MagicMock(return_value=[])),
        model="test-model",
        context_window_tokens=2000,
        max_tokens=100,
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        compactor_input_budget=CompactorInputBudget(
            input_budget=1000,
            fixed_overhead_tokens=50,
            max_summary_tokens=200,
        ),
    ))
    assert result.final_content == "done"

    # One shared execution per route; identical prepared non-system prefix.
    assert len(calls) == 2
    assert archived_sources[0] == archived_sources[1] == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1 old work"},
    ]
    # The in-turn request kept the protected tail verbatim after the checkpoint.
    turn_request = turn_requests[0]
    assert [message.get("content") for message in turn_request] == [
        turn_request[0].get("content"),
        "q2",
        "a2",
        "continue the current task",
    ]
    assert "shared checkpoint" in turn_request[0].get("content")
    assert result.summary_checkpoint is not None
    assert result.summary_checkpoint.summary == "shared checkpoint"
    assert result.summary_checkpoint.transcript_boundary == 3


# ---------------------------------------------------------------------------
# Staged parity: both routes stage the same prefix into the same stages
# ---------------------------------------------------------------------------


async def test_staged_prefix_parity_between_routes(monkeypatch):
    """A viable cut whose prefix exceeds one compactor request is staged identically.

    The session planner pre-decides the stages; the in-turn route stages the
    same prepared prefix through the same execution with the same budget
    rules. Neither route may substitute a raw checkpoint.
    """
    _cost_model(monkeypatch)
    provider, compactor_requests = _staged_provider(["stage-1", "stage-2", "stage-3"])
    runtime = _runtime(provider)
    consolidator = _real_consolidator(provider)

    # Session route: the planner's pre-decided staging of the selected prefix.
    session = Session(
        key="chan:staged", messages=[dict(m) for m in _STAGED_SESSION_MESSAGES],
    )
    plan = await consolidator.plan_idle_compaction(
        session, runtime=runtime, replay_config=_replay_config(),
    )
    assert plan is not None
    assert plan.prefix is None
    assert plan.stages == [
        [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1-old"},
            {"role": "user", "content": "q2"},
        ],
        [
            {"role": "assistant", "content": "a2-old"},
            {"role": "user", "content": "q3"},
        ],
        [{"role": "assistant", "content": "a3-old"}],
    ]

    # In-turn route: the same prefix through the governor + production binding.
    raw = [
        {"role": "system", "content": "system"},
        *[dict(m) for m in _STAGED_SESSION_MESSAGES],
    ]
    delta = [{"role": "user", "content": "continue"}]
    governor = ContextGovernor()
    state, compaction = _governor_state(
        raw,
        delta=delta,
        budget=CompactorInputBudget(
            input_budget=1400, fixed_overhead_tokens=50, max_summary_tokens=200,
        ),
        consolidate=_bind_executor(
            consolidator, runtime=runtime, session_key=session.key,
        ),
    )
    prepared = await governor._compact_request_history(
        state, compaction, raw + delta, (999, "test"), tool_definitions=None,
    )

    # The turn staged exactly the session plan's stages (source view).
    assert len(compactor_requests) == 3
    stage_sources = [
        [dict(message) for message in request[:-1] if message.get("role") != "system"]
        for request in compactor_requests
    ]
    assert stage_sources == plan.stages
    # The final carry replaced the prefix; the protected tail and delta survived.
    assert compaction.summary_checkpoint is not None
    assert compaction.summary_checkpoint.summary == "stage-3"
    assert compaction.summary_checkpoint.transcript_boundary == 7
    contents = [message.get("content") for message in prepared]
    assert "stage-3" in contents[0]
    assert contents[1:] == ["q4", "a4", "continue"]
    # No alternate summarization: no raw checkpoint was produced.
    consolidator.store.raw_archive.assert_not_called()
    consolidator.store._build_raw_checkpoint.assert_not_called()


async def test_session_staged_plan_runs_through_shared_executor(monkeypatch):
    """The session's pre-decided stages run through the shared execution."""
    _cost_model(monkeypatch)
    provider, compactor_requests = _staged_provider(["stage-1", "stage-2", "stage-3"])
    runtime = _runtime(provider)
    consolidator = _real_consolidator(provider)
    session = Session(
        key="chan:staged-exec",
        messages=[dict(m) for m in _STAGED_SESSION_MESSAGES],
    )
    plan = await consolidator.plan_idle_compaction(
        session, runtime=runtime, replay_config=_replay_config(),
    )
    assert plan is not None
    assert plan.stages is not None
    assert len(plan.stages) == 3

    calls: list[tuple] = []
    original = Consolidator.summarize_selected_prefix

    async def spy(self, *args, **kwargs):
        calls.append(args)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(Consolidator, "summarize_selected_prefix", spy)

    summary = await consolidator._execute_compaction(
        plan, runtime=runtime, session_key=session.key, persist=False,
    )

    assert summary == "stage-3"
    # One shared execution call; one strict provider request per stage.
    assert len(calls) == 1
    assert len(compactor_requests) == len(plan.stages)
    # Carry-forward: later stages lead with the previous stage's summary.
    assert "stage-1" in str(compactor_requests[1][0].get("content"))
    assert "stage-2" in str(compactor_requests[2][0].get("content"))
    consolidator.store.raw_archive.assert_not_called()
    consolidator.store._build_raw_checkpoint.assert_not_called()


# ---------------------------------------------------------------------------
# No alternate summarization after a viable cut: real archiver failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure", ["raise", "error_finish", "empty_content"])
async def test_in_turn_archiver_failure_is_summary_error_without_raw_fallback(
    monkeypatch, failure,
):
    """Provider/summary trouble after a viable cut is an error, not a raw dump."""
    _cost_model(monkeypatch, heavy_cost=500)
    provider, _calls = _failing_provider(failure)
    consolidator = _real_consolidator(provider)
    raw = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1-old"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2-old"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3"},
    ]
    delta = [{"role": "user", "content": "continue"}]
    governor = ContextGovernor()
    state, compaction = _governor_state(
        raw,
        delta=delta,
        budget=CompactorInputBudget(
            input_budget=1000, fixed_overhead_tokens=100, max_summary_tokens=200,
        ),
        consolidate=_bind_executor(
            consolidator, runtime=_runtime(provider), session_key="cut-test",
        ),
    )

    with pytest.raises(CompactionSummaryError) as exc_info:
        await governor._compact_request_history(
            state, compaction, raw + delta, (999, "test"), tool_definitions=None,
        )

    # A viable cut existed: this is a summary failure, not a budget outcome.
    assert exc_info.value.planner_reason is None
    assert not isinstance(exc_info.value, ContextWindowExceededError)
    # No alternate summarization: no raw checkpoint, no published state.
    consolidator.store.raw_archive.assert_not_called()
    consolidator.store._build_raw_checkpoint.assert_not_called()
    consolidator.store.append_history.assert_not_called()
    assert compaction.active_summary is None
    assert compaction.summary_checkpoint is None


async def test_in_turn_unstageable_prefix_fails_instead_of_raw_dump(monkeypatch):
    """A prefix neither a single request nor staging can hold fails explicitly."""
    _cost_model(monkeypatch)
    provider, provider_calls = _failing_provider("error_finish")
    consolidator = _real_consolidator(provider)
    raw = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1-old"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2-old"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3"},
    ]
    delta = [{"role": "user", "content": "continue"}]
    governor = ContextGovernor()
    state, compaction = _governor_state(
        raw,
        delta=delta,
        # The most protective prefix needs 1850 tokens of a 900-token
        # single-request budget, and its 900-token message cannot fit any
        # staged request either (800 base minus 210 carry reserve).
        budget=CompactorInputBudget(
            input_budget=900, fixed_overhead_tokens=100, max_summary_tokens=200,
        ),
        consolidate=_bind_executor(
            consolidator, runtime=_runtime(provider), session_key="cut-test",
        ),
    )

    with pytest.raises(CompactionSummaryError) as exc_info:
        await governor._compact_request_history(
            state, compaction, raw + delta, (999, "test"), tool_definitions=None,
        )

    assert exc_info.value.planner_reason is None
    # No provider call at all: no single request, no staging, no raw dump.
    assert provider_calls == []
    consolidator.store.raw_archive.assert_not_called()
    consolidator.store._build_raw_checkpoint.assert_not_called()


async def test_session_archiver_failure_retains_history_without_raw_fallback(monkeypatch):
    """Session selected-prefix failure keeps the history; no raw checkpoint."""
    _cost_model(monkeypatch)
    provider, _calls = _failing_provider("error_finish")
    consolidator = _real_consolidator(provider)
    session = Session(key="chan:fail", messages=[dict(m) for m in _SESSION_MESSAGES])
    state = consolidator.sessions.state
    state.discard = AsyncMock()
    state.get = AsyncMock(return_value=session)
    state.commit_summary = AsyncMock()
    events, sink = _collecting_sink()

    result = await consolidator.compact_idle_session(
        "chan:fail",
        runtime=_runtime(provider),
        replay_config=_replay_config(),
        events=sink,
        reason="manual",
    )

    assert result is None
    state.commit_summary.assert_not_awaited()
    consolidator.store.raw_archive.assert_not_called()
    consolidator.store._build_raw_checkpoint.assert_not_called()
    consolidator.store.append_history.assert_not_called()
    assert [event.phase for event in events] == ["started", "failed"]
    assert len({event.compaction_id for event in events}) == 1


async def test_session_dry_run_failure_writes_nothing(monkeypatch):
    """A dry run that fails the summarizer reports an error and writes nothing."""
    _cost_model(monkeypatch)
    provider, _calls = _failing_provider("error_finish")
    consolidator = _real_consolidator(provider)
    session = Session(key="chan:dry", messages=[dict(m) for m in _SESSION_MESSAGES])
    state = consolidator.sessions.state
    state.get = AsyncMock(return_value=session)
    state.commit_summary = AsyncMock()
    state.update_metadata = AsyncMock()

    preview = await consolidator.compact_idle_session_dry_run(
        "chan:dry",
        runtime=_runtime(provider),
        replay_runtime=_runtime(),
        replay_config=_replay_config(),
    )

    assert preview.outcome == "error"
    assert preview.reason == "the compactor produced no checkpoint"
    state.commit_summary.assert_not_awaited()
    state.update_metadata.assert_not_awaited()
    consolidator.store.append_history.assert_not_called()
    consolidator.store.raw_archive.assert_not_called()
    consolidator.store._build_raw_checkpoint.assert_not_called()


# ---------------------------------------------------------------------------
# Fallback only when no viable cut: the emergency path is cut-less only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "raw"),
    [
        (
            "no_history",
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "q1"},
            ],
        ),
        (
            "no_capacity",
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1-old"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "a2-old"},
            ],
        ),
        (
            "no_legal_cut",
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "q1"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c1", "type": "function",
                        "function": {"name": "exec", "arguments": "{}"},
                    }],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "r1"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c2", "type": "function",
                        "function": {"name": "exec", "arguments": "{}"},
                    }],
                },
                {"role": "tool", "tool_call_id": "c2", "name": "exec", "content": "r2"},
                {"role": "user", "content": "q3"},
            ],
        ),
        (
            # A tool call with no result: the additive walk sizes the tail at
            # 20, but the projected replay request backfills the missing result
            # and needs 886 of an 876-token input budget, so the single in-turn
            # probe rejects the only cut.
            "replay_over_budget",
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "q1"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c1", "type": "function",
                        "function": {"name": "exec", "arguments": "{}"},
                    }],
                },
                {"role": "assistant", "content": "a2"},
            ],
        ),
    ],
    ids=["no_history", "no_capacity", "no_legal_cut", "replay_over_budget"],
)
async def test_in_turn_emergency_full_prefix_only_when_planner_rejects(
    monkeypatch, reason, raw,
):
    """Every typed planner rejection keeps the emergency whole-accepted-history path."""
    _cost_model(monkeypatch)
    raw = [dict(m) for m in raw]
    delta = [{"role": "user", "content": "continue"}]
    budget = {
        "no_history": CompactorInputBudget(1000, 100, 200),
        "no_capacity": None,
        # The tail headroom (876 - 10 wrapper - 10 delta - 851 reserved summary
        # output = 5) reaches no legal boundary.
        "no_legal_cut": CompactorInputBudget(1000, 100, 851),
        # The walk admits a 20-token tail, but the projected replay (with the
        # backfilled tool result) needs 50 + 836 = 886 > 876 tokens.
        "replay_over_budget": CompactorInputBudget(1000, 100, 836),
    }[reason]

    governor = ContextGovernor()
    consolidate = AsyncMock(return_value="fresh checkpoint")
    state, _ = _governor_state(raw, delta=delta, budget=budget, consolidate=consolidate)

    plan = governor._plan_prefix_cut(state, state.compaction, delta, None)
    assert plan.cut is None
    assert plan.reason == reason

    prepared = await governor._compact_request_history(
        state, state.compaction, raw + delta, (999, "test"), tool_definitions=None,
    )

    # The emergency method (whole accepted history) ran exactly once through
    # the shared strict execution with the request's compactor budget; no cut
    # was selected, so no protected tail was kept.
    expected_prefix = list(raw)
    if reason == "replay_over_budget":
        expected_prefix = [
            *raw[:3],
            {"role": "tool", "tool_call_id": "c1", "name": "exec",
             "content": BACKFILL_CONTENT},
            raw[3],
        ]
    consolidate.assert_awaited_once_with(expected_prefix, None, budget)
    assert [message.get("content") for message in prepared][-1] == "continue"


async def test_in_turn_viable_cut_never_uses_emergency_full_prefix(monkeypatch):
    """With a selected cut, only the prefix is summarized, not the whole history."""
    _cost_model(monkeypatch, heavy_cost=500, light_cost=10)
    governor = ContextGovernor()
    consolidate = AsyncMock(return_value="fresh checkpoint")
    raw = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1-old"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2-old"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3"},
    ]
    delta = [{"role": "user", "content": "continue"}]
    budget = CompactorInputBudget(
        input_budget=1000, fixed_overhead_tokens=100, max_summary_tokens=200,
    )
    state, _ = _governor_state(raw, delta=delta, budget=budget, consolidate=consolidate)

    plan = governor._plan_prefix_cut(state, state.compaction, delta, None)
    # The oldest cut whose projected replay fits: [q2, a2-old, q3, a3] retained.
    assert plan.cut == 3

    await governor._compact_request_history(
        state, state.compaction, raw + delta, (999, "test"), tool_definitions=None,
    )

    # Only the oldest prefix was summarized; the tail stayed verbatim.
    consolidate.assert_awaited_once_with(raw[:3], None, budget)


# ---------------------------------------------------------------------------
# Summary failures stay distinct from budget failures (governor contract)
# ---------------------------------------------------------------------------


async def test_in_turn_summary_failure_raises_summary_error(monkeypatch):
    """A viable cut plus an empty checkpoint is a summary failure, not a budget one."""
    _cost_model(monkeypatch, heavy_cost=500, light_cost=10)
    governor = ContextGovernor()
    consolidate = AsyncMock(return_value=None)
    raw = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1-old"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2-old"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3"},
    ]
    delta = [{"role": "user", "content": "continue"}]
    state, _ = _governor_state(
        raw,
        delta=delta,
        budget=CompactorInputBudget(
            input_budget=1000, fixed_overhead_tokens=100, max_summary_tokens=200,
        ),
        consolidate=consolidate,
    )

    with pytest.raises(CompactionSummaryError) as exc_info:
        await governor._compact_request_history(
            state, state.compaction, raw + delta, (999, "test"), tool_definitions=None,
        )

    # A viable cut existed: this is not a no-viable-prefix or budget outcome.
    assert exc_info.value.planner_reason is None
    assert not isinstance(exc_info.value, ContextWindowExceededError)
    # No silent emergency re-fallback: the consolidator ran exactly once.
    consolidate.assert_awaited_once()


async def test_in_turn_summary_failure_after_rejection_carries_planner_reason(monkeypatch):
    """Emergency attempt refused by the consolidator keeps the planner reason."""
    _cost_model(monkeypatch)
    governor = ContextGovernor()
    consolidate = AsyncMock(return_value=None)
    raw = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "q1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "exec", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "r1"},
        {"role": "user", "content": "q3"},
    ]
    delta = [{"role": "user", "content": "continue"}]
    state, _ = _governor_state(
        raw,
        delta=delta,
        # The tail headroom (876 - 10 wrapper - 10 delta - 851 reserved output
        # = 5) reaches no tool-pair-safe boundary.
        budget=CompactorInputBudget(
            input_budget=1000, fixed_overhead_tokens=100, max_summary_tokens=851,
        ),
        consolidate=consolidate,
    )

    with pytest.raises(CompactionSummaryError) as exc_info:
        await governor._compact_request_history(
            state, state.compaction, raw + delta, (999, "test"), tool_definitions=None,
        )

    assert exc_info.value.planner_reason == "no_legal_cut"
    # The emergency full-prefix attempt ran once and was refused as a summary failure.
    consolidate.assert_awaited_once_with(
        list(raw), None, state.compaction.compactor_input_budget,
    )


async def test_in_turn_nothing_to_summarize_stays_a_budget_error(monkeypatch):
    """No history to compact means the request is genuinely over budget."""
    _cost_model(monkeypatch)
    governor = ContextGovernor()
    consolidate = AsyncMock(return_value=None)
    raw = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "q1"},
    ]
    delta = [{"role": "user", "content": "continue"}]
    state, _ = _governor_state(
        raw,
        delta=delta,
        budget=CompactorInputBudget(
            input_budget=1000, fixed_overhead_tokens=100, max_summary_tokens=200,
        ),
        consolidate=consolidate,
    )

    with pytest.raises(ContextWindowExceededError):
        await governor._compact_request_history(
            state, state.compaction, raw + delta, (999, "test"), tool_definitions=None,
        )


# ---------------------------------------------------------------------------
# Session route: emergency archive only on planner rejection; skips never archive
# ---------------------------------------------------------------------------


async def test_session_planner_rejection_keeps_emergency_archive(monkeypatch):
    """No replayable history: the legacy full-range archive (not a prefix) runs."""
    _cost_model(monkeypatch)
    consolidator = _consolidator()
    session = Session(key="cli:empty", messages=[{"role": "user", "content": "q1"}])

    plan = await consolidator.plan_idle_compaction(
        session, runtime=_runtime(), replay_config=_replay_config(),
    )
    assert plan is not None
    assert plan.prefix is None
    assert plan.stages is None
    assert plan.skip_reason is None
    assert plan.archive_end == 1

    archive_session = AsyncMock(return_value="legacy checkpoint")
    monkeypatch.setattr(consolidator, "archive_session", archive_session)
    summarize = AsyncMock(return_value="prefix checkpoint")
    monkeypatch.setattr(consolidator, "summarize_selected_prefix", summarize)

    summary = await consolidator._execute_compaction(
        plan, runtime=_runtime(), session_key=session.key, persist=False,
    )

    assert summary == "legacy checkpoint"
    archive_session.assert_awaited_once()
    summarize.assert_not_awaited()


async def test_session_successful_cut_uses_prepared_prefix_not_legacy(monkeypatch):
    """A selected cut runs the prepared-prefix path, never the legacy archive."""
    _cost_model(monkeypatch)
    consolidator = _consolidator()
    session = Session(key="cli:prefix", messages=[dict(m) for m in _SESSION_MESSAGES])

    plan = await consolidator.plan_idle_compaction(
        session, runtime=_runtime(), replay_config=_replay_config(),
    )
    assert plan is not None
    assert plan.prefix is not None
    assert plan.stages is None

    archive_session = AsyncMock(return_value="legacy checkpoint")
    monkeypatch.setattr(consolidator, "archive_session", archive_session)
    summarize = AsyncMock(return_value="prefix checkpoint")
    monkeypatch.setattr(consolidator, "summarize_selected_prefix", summarize)

    summary = await consolidator._execute_compaction(
        plan, runtime=_runtime(), session_key=session.key, persist=False,
    )

    assert summary == "prefix checkpoint"
    summarize.assert_awaited_once()
    archive_session.assert_not_awaited()


async def test_session_floor_no_op_never_runs_the_emergency_archive(monkeypatch):
    """A floor no-op is a skip, not a silent full-range archive."""
    _cost_model(monkeypatch)
    consolidator = _consolidator()
    session = Session(key="cli:floor", messages=[dict(m) for m in _SESSION_MESSAGES])
    config = _replay_config(min_verbatim_tail_tokens=930)

    plan = await consolidator.plan_idle_compaction(
        session, runtime=_runtime(), replay_config=config,
    )
    assert plan is not None
    assert plan.skip_reason is not None
    assert "nothing to archive" in plan.skip_reason

    archive_session = AsyncMock()
    monkeypatch.setattr(consolidator, "archive_session", archive_session)
    summarize = AsyncMock()
    monkeypatch.setattr(consolidator, "summarize_selected_prefix", summarize)

    state = consolidator.sessions.state
    state.discard = AsyncMock()
    state.get = AsyncMock(return_value=session)
    state.update_metadata = AsyncMock()
    state.commit_summary = AsyncMock()
    result = await consolidator.compact_idle_session(
        "cli:floor",
        runtime=_runtime(),
        replay_config=config,
        reason="manual",
    )

    assert result == ""
    archive_session.assert_not_awaited()
    summarize.assert_not_awaited()
    state.commit_summary.assert_not_awaited()


# ---------------------------------------------------------------------------
# Shared replay projection: planner probes and the staged fit check agree
# ---------------------------------------------------------------------------


def test_staged_replay_fit_uses_the_shared_projection(monkeypatch):
    """The staged fit check sizes the replay through the planner's own projection."""
    _cost_model(monkeypatch)
    governor = ContextGovernor()
    consolidator = _consolidator()
    consolidator._context_governor = governor
    config = _replay_config()
    session = Session(key="cli:staged", messages=[dict(m) for m in _SESSION_MESSAGES])
    plan = CompactionPlan(
        session=session,
        previous_summary=None,
        archive_start=0,
        archive_end=2,
        prefix=[{"role": "user", "content": "q1"}],
        replay_config=config,
        stages=[[{"role": "user", "content": "q1"}]],
    )

    calls: list[tuple] = []
    original = governor.projected_replay_request

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(governor, "projected_replay_request", spy)

    config.next_turn_input_reserve_tokens = 100_000  # The staged replay still fits the hard budget.
    fits = consolidator._staged_replay_fits(plan, "staged summary")

    # The fit check went through the same shared projection the planner probes
    # use, and its decision matches the projection's own arithmetic.
    assert len(calls) == 1
    _cfg, _wrapper, tail, continuation, delta, tools = calls[0]
    assert _cfg is config
    _probe, estimated = original(config, _wrapper, tail, continuation, delta, tools)
    expected = estimated <= ContextGovernor.input_budget(config)
    assert fits is expected is True

    # A window the projected replay cannot fill rejects the staged checkpoint
    # through the same shared projection.
    tight = _replay_config(window=1160)
    plan_tight = CompactionPlan(
        session=session,
        previous_summary=None,
        archive_start=0,
        archive_end=2,
        prefix=[{"role": "user", "content": "q1"}],
        replay_config=tight,
        stages=[[{"role": "user", "content": "q1"}]],
    )
    calls.clear()
    assert consolidator._staged_replay_fits(plan_tight, "staged summary") is False
    assert len(calls) == 1


def test_planner_probes_and_staged_fit_share_one_projection(monkeypatch):
    """One projection method serves both the planning probes and the fit check."""
    _cost_model(monkeypatch)
    governor = ContextGovernor()
    consolidator = _consolidator()
    consolidator._context_governor = governor
    config = _replay_config()
    session = Session(key="cli:shared-projection", messages=[dict(m) for m in _SESSION_MESSAGES])

    calls: list[None] = []
    original = governor.projected_replay_request
    monkeypatch.setattr(
        governor,
        "projected_replay_request",
        lambda *args, **kwargs: (calls.append(None), original(*args, **kwargs))[1],
    )

    plan = consolidator._session_prefix_cut(
        session, config,
        consolidator.compactor_input_budget(_runtime(), None, 4),
        None, _runtime(), None,
    )
    assert plan.planner.cut is not None
    assert len(calls) >= 1  # The planning probe sized the replay.

    calls.clear()
    # The post-execution fit check sizes the identical projected replay.
    assert consolidator._staged_replay_fits(
        CompactionPlan(
            session=session,
            previous_summary=None,
            archive_start=0,
            archive_end=plan.archive_end,
            prefix=plan.prefix,
            replay_config=config,
            stages=plan.stages,
        ),
        "summary",
    ) is True
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Production wiring: the real loop binds the shared execution for turns
# ---------------------------------------------------------------------------


async def test_production_loop_binds_shared_prefix_execution(tmp_path, monkeypatch):
    """A real AgentLoop turn compacts through Consolidator.summarize_selected_prefix."""
    from agent.test_compactor_routing import _make_loop

    _cost_model(monkeypatch)
    foreground, loop = _make_loop(
        tmp_path, context_window_tokens=2000, fg_max_tokens=100,
    )
    foreground.can_resume_conversation_state.return_value = False
    foreground.chat_stream_with_retry = AsyncMock(
        return_value=LLMResponse(content="done", tool_calls=[]),
    )
    loop.schedule_background = lambda coro: coro.close()  # type: ignore[method-assign]

    compactor = loop.compactor_runtime().provider
    compactor_requests: list[list[dict[str, Any]]] = []
    stage_responses = ["stage-1", "stage-2", "stage-3"]

    async def compactor_chat(*, messages, **_kwargs):
        compactor_requests.append(messages)
        return LLMResponse(content=stage_responses.pop(0), tool_calls=[])

    compactor.chat_stream_with_retry = compactor_chat

    key = "cli:staged-wiring"
    session = loop.sessions.get_or_create(key)
    session.messages = [dict(m) for m in _STAGED_SESSION_MESSAGES]
    loop.sessions.save(session)

    try:
        # One compactor request per stage: shrink the compactor capacity so
        # the selected prefix must be staged, exactly as the governor's shared
        # execution decides.
        monkeypatch.setattr(
            Consolidator,
            "compactor_input_budget",
            lambda self, runtime, request_tools, archive_count: CompactorInputBudget(
                input_budget=1400, fixed_overhead_tokens=50, max_summary_tokens=200,
            ),
        )

        # The session planner's staging of the same prefix, for parity.
        comp_runtime, tools, _contract, replay_config = (
            await loop.compaction_runtime_for_session(session)
        )
        plan = await loop.consolidator.plan_idle_compaction(
            session, runtime=comp_runtime, tools=tools, replay_config=replay_config,
        )
        assert plan is not None
        assert plan.stages is not None
        assert len(plan.stages) == 3

        calls: list[tuple] = []
        original = Consolidator.summarize_selected_prefix

        async def spy(self, *args, **kwargs):
            calls.append(args)
            return await original(self, *args, **kwargs)

        monkeypatch.setattr(Consolidator, "summarize_selected_prefix", spy)

        await loop.process_direct("continue the task", session_key=key)

        # The turn's context-pressure compaction ran the shared execution once,
        # with the turn's own compactor budget.
        assert len(calls) == 1
        (turn_prefix, turn_prior, turn_budget) = calls[0]
        assert turn_prefix is not None
        assert turn_prior is None
        assert turn_budget == CompactorInputBudget(
            input_budget=1400, fixed_overhead_tokens=50, max_summary_tokens=200,
        )

        # It staged the prefix into the session planner's exact stages
        # (source view).
        assert len(compactor_requests) == 3
        stage_sources = [
            [dict(message) for message in request[:-1]
             if message.get("role") != "system"]
            for request in compactor_requests
        ]
        assert stage_sources == plan.stages

        # The turn committed its own checkpoint into the session history.
        reloaded = loop.sessions.get_or_create(key)
        assert any(
            is_summary_checkpoint(message) for message in reloaded.messages
        )
    finally:
        await loop.aclose()


# ---------------------------------------------------------------------------
# Lifecycle: shared correlation id, matched terminal, no partial state
# ---------------------------------------------------------------------------


async def test_in_turn_cancellation_emits_matched_lifecycle(monkeypatch):
    _cost_model(monkeypatch)
    governor = ContextGovernor()
    events, sink = _collecting_sink()
    started = asyncio.Event()

    async def suspend(prefix, prior, _budget):
        started.set()
        await asyncio.Event().wait()

    raw = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1 old work"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    delta = [{"role": "user", "content": "continue"}]
    state, compaction = _governor_state(
        raw,
        delta=delta,
        budget=CompactorInputBudget(
            input_budget=1000, fixed_overhead_tokens=50, max_summary_tokens=200,
        ),
        consolidate=suspend,
        events=sink,
    )
    task = asyncio.create_task(governor._compact_request_history(
        state, compaction, raw + delta, (999, "test"), tool_definitions=None,
    ))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    phases = [event.phase for event in events]
    assert phases == ["started", "cancelled"]
    assert len({event.compaction_id for event in events}) == 1
    # No partial checkpoint state was published.
    assert compaction.active_summary is None
    assert compaction.summary_checkpoint is None


async def test_idle_cancellation_emits_matched_lifecycle_without_commit(monkeypatch):
    _cost_model(monkeypatch)
    consolidator = _consolidator()
    session = Session(key="cli:cancel", messages=[dict(m) for m in _SESSION_MESSAGES])
    state = consolidator.sessions.state
    state.discard = AsyncMock()
    state.get = AsyncMock(return_value=session)
    state.commit_summary = AsyncMock()

    events, sink = _collecting_sink()
    started = asyncio.Event()

    async def publish(event):
        events.append(event)
        if event.phase == "started":
            started.set()

    async def suspend(*_args, **_kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(consolidator, "summarize_transcript", suspend)
    task = asyncio.create_task(consolidator.compact_idle_session(
        "cli:cancel",
        runtime=_runtime(),
        replay_config=_replay_config(),
        events=EventSink(publish=publish),
        reason="manual",
    ))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    phases = [event.phase for event in events]
    assert phases == ["started", "cancelled"]
    assert len({event.compaction_id for event in events}) == 1
    # Nothing was published: the session store is untouched.
    state.commit_summary.assert_not_awaited()
    assert "_last_summary" not in session.metadata


def test_lifecycle_owns_correlation_id_and_reason() -> None:
    lifecycle = CompactionLifecycle(
        EventSink(), reason="context_pressure", notify=True,
    )
    assert lifecycle.event("started").compaction_id == lifecycle.compaction_id
    assert lifecycle.event("started").reason == "context_pressure"
    assert lifecycle.event("started").notify is True
    other = CompactionLifecycle(EventSink())
    assert other.compaction_id != lifecycle.compaction_id
