"""Repeated in-turn prefix compaction keeps raw and model-facing bounds apart.

After the first context-pressure compaction, accepted history is the
model-facing request (summary wrapper, protected tail, continuation, delta),
so its length no longer indexes the raw transcript. Every later cut must plan
and summarize on explicit raw bounds: the raw end of accepted history and the
raw prefix already carried by the active summary. Otherwise a second cut
re-summarizes archived evidence and silently drops later accepted results.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest

from nanobot.agent.context import TranscriptInput
from nanobot.agent.context_governance import (
    ContextCompactionState,
    ContextGovernanceConfig,
    ContextGovernor,
    ModelRequestState,
)
from nanobot.providers.base import LLMProvider, LLMResponse
from nanobot.providers.conversation_state import ProviderConversationStateController
from nanobot.session.summary import CompactorInputBudget, SessionSummaryCheckpoint

_EVIDENCE = re.compile(r"EVID_\d+")
_BUDGET = CompactorInputBudget(input_budget=1000, fixed_overhead_tokens=100, max_summary_tokens=200)


def _cost_model(monkeypatch) -> None:
    """Evidence results cost 300 tokens, everything else 10 (input budget 876)."""

    def cost(message: dict[str, Any]) -> int:
        return 300 if _EVIDENCE.search(str(message.get("content") or "")) else 10

    def estimate(_provider, _model, messages, _tools):
        return sum(cost(message) for message in messages), "test-counter"

    monkeypatch.setattr("nanobot.agent.context_governance.estimate_prompt_tokens_chain", estimate)
    monkeypatch.setattr("nanobot.agent.context_governance.estimate_message_tokens", cost)


def _config(provider) -> ContextGovernanceConfig:
    return ContextGovernanceConfig(
        provider=provider,
        model="test-model",
        tools=MagicMock(get_definitions=MagicMock(return_value=[])),
        workspace=None,
        session_key="repeated-cuts",
        max_tool_result_chars=100_000,
        context_window_tokens=2000,
        max_tokens=100,
    )


def _build_transcript(transcript: TranscriptInput) -> list[dict[str, Any]]:
    summary = transcript.session_summary
    messages = [
        {"role": "system", "content": f"system\n\n{summary['text']}" if summary else "system"},
        *transcript.history,
    ]
    if transcript.current_message is not None:
        messages.append({"role": "user", "content": transcript.current_message})
    return messages


def _round(index: int) -> list[dict[str, Any]]:
    call_id = f"call-{index}"
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": "read_file", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": call_id, "name": "read_file", "content": f"EVID_{index}"},
    ]


def _evidence(messages: list[dict[str, Any]]) -> list[str]:
    """Evidence carried verbatim by non-instruction messages."""
    return [
        match
        for message in messages
        if message.get("role") not in {"system", "developer"}
        for match in _EVIDENCE.findall(str(message.get("content") or ""))
    ]


def _assert_tool_pairs_whole(request: list[dict[str, Any]]) -> None:
    declared: list[str] = []
    answered: list[str] = []
    for message in request:
        if message.get("role") == "assistant":
            declared.extend(call["id"] for call in message.get("tool_calls") or [])
        elif message.get("role") == "tool":
            # Every result follows its own call inside the same request.
            assert message["tool_call_id"] in declared, request
            answered.append(message["tool_call_id"])
    assert sorted(declared) == sorted(answered), request


@pytest.mark.parametrize("route", ["standalone", "resumed_transcript"])
async def test_repeated_in_turn_cuts_summarize_each_accepted_result_once(monkeypatch, route):
    _cost_model(monkeypatch)
    calls: list[tuple[list[dict[str, Any]], str | None]] = []

    async def consolidate(prefix, previous_summary, budget):
        assert budget is _BUDGET
        calls.append((prefix, previous_summary))
        return f"S{len(calls)}"

    if route == "standalone":
        # Subagent/SDK route: a plain transcript with instructions plus a task.
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "read every evidence file"},
        ]
        compaction = ContextCompactionState.from_messages(
            messages, consolidate, None, compactor_input_budget=_BUDGET,
        )
        initial_summary = None
    else:
        # Main loop route resuming a session that already carries a summary.
        initial_summary = "S0"
        messages, compaction = ContextCompactionState.from_transcript(
            TranscriptInput(
                history=[],
                current_message="read every evidence file",
                session_summary={
                    "text": initial_summary,
                    "last_active": datetime.now().astimezone().isoformat(),
                },
            ),
            _build_transcript,
            consolidate,
            None,
            compactor_input_budget=_BUDGET,
        )

    provider = MagicMock(spec=LLMProvider)
    state = ModelRequestState(
        config=_config(provider),
        compaction=compaction,
        conversation=ProviderConversationStateController(
            provider=provider, model="test-model", messages=messages,
        ),
    )
    governor = ContextGovernor()
    plans = []
    plan_cut = governor._plan_prefix_cut

    def record_plan(*args, **kwargs):
        plans.append(plan_cut(*args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(governor, "_plan_prefix_cut", record_plan)

    rounds = 6
    sent: list[list[dict[str, Any]]] = []
    for index in range(rounds + 1):
        # Exactly the runner's per-iteration H/delta protocol.
        boundary = len(messages)
        request = compaction.request_messages(messages)
        prepared, _context = await governor.prepare_request(state, request, tool_definitions=None)
        sent.append(prepared)
        await governor.accept_request(state, state.messages, raw_boundary=boundary)
        if index < rounds:
            messages.extend(_round(index))

    cuts = [plan.cut for plan in plans]
    assert len(cuts) >= 3, cuts
    assert all(cut is not None for cut in cuts), plans
    # Every later cut lies past the raw prefix the previous one summarized.
    assert cuts == sorted(set(cuts)), cuts

    # The in-turn prefix holds the previous checkpoint exactly once; it
    # must not also be given to the staged executor as a separate carry.
    expected_previous = [initial_summary, *(f"S{n}" for n in range(1, len(calls)))]
    for (prefix, previous), expected in zip(calls, expected_previous, strict=True):
        assert previous is None
        if expected is not None:
            assert sum(str(message.get("content", "")).count(expected) for message in prefix) == 1

    # Each accepted result is summarized once or kept verbatim in replay;
    # nothing is summarized twice and nothing is dropped.
    summarized = [item for prefix, _previous in calls for item in _evidence(prefix)]
    replayed = _evidence(sent[-1])
    assert len(summarized) == len(set(summarized)), summarized
    assert not set(summarized) & set(replayed), (summarized, replayed)
    assert sorted(summarized + replayed) == sorted(f"EVID_{n}" for n in range(rounds))
    # Each consolidation sees distinct, newer evidence than the one before.
    assert all(_evidence(prefix) for prefix, _previous in calls)

    # No request ever loses a pending tool pair, and every round's delta
    # (the newest call/result) reaches the model verbatim.
    for index, request in enumerate(sent):
        _assert_tool_pairs_whole(request)
        if index:
            assert request[-1] == _round(index - 1)[1]
            assert request[-2] == _round(index - 1)[0]

    # The turn-owned checkpoint names the last raw cut and its summary.
    checkpoint = compaction.summary_checkpoint
    assert checkpoint is not None
    assert checkpoint.summary == f"S{len(calls)}"
    assert checkpoint.transcript_boundary == cuts[-1]
    assert compaction.raw_summarized_boundary == cuts[-1]
    assert compaction.raw_accepted_boundary == len(messages)


async def test_emergency_after_cut_summarizes_only_unsummarized_raw(monkeypatch):
    """A planner rejection after a cut summarizes raw past the carried prefix once."""
    _cost_model(monkeypatch)
    calls: list[tuple[list[dict[str, Any]], str | None]] = []

    async def consolidate(prefix, previous_summary, budget):
        calls.append((prefix, previous_summary))
        return f"S{len(calls)}"

    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        *_round(0), *_round(1),
    ]
    compaction = ContextCompactionState.from_messages(
        messages, consolidate, None, compactor_input_budget=_BUDGET,
    )
    # A previous in-turn cut already summarized raw[:4] (call-0 and EVID_0).
    # An in-turn commit always stores the summary with its checkpoint stamp.
    compaction.active_summary = "S0"
    compaction.raw_summarized_boundary = 4
    compaction.summary_checkpoint = SessionSummaryCheckpoint(
        summary="S0",
        transcript_boundary=4,
        last_active=datetime(2026, 12, 3, 0, 0, 0, tzinfo=timezone.utc),
    )
    provider = MagicMock(spec=LLMProvider)
    state = ModelRequestState(
        config=_config(provider),
        compaction=compaction,
        conversation=ProviderConversationStateController(
            provider=provider, model="test-model", messages=messages,
        ),
    )
    governor = ContextGovernor()
    monkeypatch.setattr(
        governor, "_plan_prefix_cut",
        lambda *_args, **_kwargs: type("Plan", (), {"cut": None, "reason": "no_legal_cut"})(),
    )
    delta = _round(2)
    messages.extend(delta)
    request = compaction.request_messages(messages)

    prepared = await governor._compact_request_history(
        state, compaction, request, (999, "test"), tool_definitions=None,
    )

    [(prefix, previous)] = calls
    assert previous is None
    assert _evidence(prefix) == ["EVID_1"]
    assert any("S0" in str(message.get("content")) for message in prefix if message["role"] == "system")
    assert prepared[-2:] == delta
    assert compaction.raw_summarized_boundary == 6
    assert compaction.summary_checkpoint is not None
    assert compaction.summary_checkpoint.transcript_boundary == 6


async def test_provider_compaction_advances_summarized_raw_boundary(monkeypatch):
    """A provider-native checkpoint carries its raw prefix for later local cuts."""
    async def provider_summary(_state, _accepted, _previous):
        return "native"

    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}, *_round(0)]
    compaction = ContextCompactionState.from_messages(
        messages, MagicMock(), provider_summary, compactor_input_budget=_BUDGET,
    )
    provider = MagicMock(spec=LLMProvider)
    state = ModelRequestState(
        config=_config(provider),
        compaction=compaction,
        conversation=ProviderConversationStateController(
            provider=provider, model="test-model", messages=messages,
        ),
    )
    response = LLMResponse(content="ok")
    response.provider_compaction_applied = True
    response.provider_compaction_scope = "prior_context"
    response.provider_compaction_state = MagicMock()

    await ContextGovernor().summarize_provider_compaction(
        state, response, current_request_boundary=None,
    )

    assert compaction.active_summary == "native"
    assert compaction.raw_summarized_boundary == compaction.raw_accepted_boundary == len(messages)
