"""Regression: a carried summary prefix re-renders with its committed stamp.

2026-12 gateway incident shape (second/repeated pressure compaction): after
the first in-turn context-pressure compaction commits a summary with one
stable ``last_active`` stamp, a later pressure compaction in the same turn
must re-render that already-committed summary as the carried prefix. The
carried rendering had to reuse the committed checkpoint stamp: a fresh
``datetime.now()`` stamp would diverge from the rendering the checkpoint
persists for the next turn. Before the fix the carried branch called
``ContextGovernor._summary_transcript`` without any ``last_active`` argument
and raised ``TypeError`` on every repeated pressure compaction (subagent
runner and stamped session path alike).

Pinned here with a synthetic repeated pressure-compaction transcript, a
recording consolidator and a deterministic clock (no live model traffic):

- A stamped session route running two in-turn pressure compactions in one
  turn: the second compaction's carried prefix renders the first summary
  with exactly the first checkpoint's stamp, while the second commit renders
  (and persists) its own, later stamp.
- A provider-native compaction followed by a local pressure compaction in
  the same turn: the provider checkpoint is materialized with its own
  stable stamp, and the local compaction's carried prefix reuses that exact
  stamp instead of re-stamping the summary.
"""

import re
from datetime import datetime, timedelta, timezone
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
from nanobot.session.summary import CompactorInputBudget

_EVIDENCE = re.compile(r"EVID_\d+")
_STAMP = re.compile(r"last active ([^)]+)\)")
_BUDGET = CompactorInputBudget(input_budget=1000, fixed_overhead_tokens=100, max_summary_tokens=200)


class _FakeDatetime:
    """Deterministic clock: each ``now()`` advances one minute from a base."""

    def __init__(self) -> None:
        self.base = datetime(2026, 12, 3, 1, 2, 3, tzinfo=timezone.utc)
        self.calls = 0

    def now(self) -> datetime:
        self.calls += 1
        return self.base + timedelta(minutes=self.calls)


def _install_clock(monkeypatch, clock: _FakeDatetime) -> None:
    fake = type("FakeDatetime", (), {"now": staticmethod(clock.now)})
    monkeypatch.setattr("nanobot.agent.context_governance.datetime", fake)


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
        session_key="carried-stamp",
        max_tool_result_chars=100_000,
        context_window_tokens=2000,
        max_tokens=100,
    )


def _stamp_of(text: str) -> str | None:
    match = _STAMP.search(text)
    return match.group(1) if match else None


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _build_transcript(transcript: TranscriptInput) -> list[dict[str, Any]]:
    """Session-shaped builder: renders the summary section with its stamp."""
    summary = transcript.session_summary
    parts = ["base system"]
    if summary is not None:
        parts.append(
            "[Archived Context Summary]\n\n"
            f"Previous conversation summary (last active {summary['last_active']}):\n"
            f"{summary['text']}"
        )
    messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n---\n\n".join(parts)}]
    messages.extend(transcript.history)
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


def _make_state(
    provider,
    messages: list[dict[str, Any]],
    compaction: ContextCompactionState,
) -> ModelRequestState:
    return ModelRequestState(
        config=_config(provider),
        compaction=compaction,
        conversation=ProviderConversationStateController(
            provider=provider, model="test-model", messages=messages,
        ),
    )


async def test_repeated_pressure_compaction_carries_exact_committed_stamp(monkeypatch):
    """A second in-turn pressure compaction re-renders S1 with S1's own stamp."""
    _cost_model(monkeypatch)
    clock = _FakeDatetime()
    _install_clock(monkeypatch, clock)
    calls: list[list[dict[str, Any]]] = []

    async def consolidate(prefix, previous_summary, budget):
        assert budget is _BUDGET
        assert previous_summary is None
        calls.append(prefix)
        return f"CHECKPOINT-{len(calls)}"

    provider = MagicMock(spec=LLMProvider)
    messages, compaction = ContextCompactionState.from_transcript(
        TranscriptInput(
            history=[],
            current_message="read every evidence file",
            session_summary=None,
        ),
        _build_transcript,
        consolidate,
        None,
        compactor_input_budget=_BUDGET,
    )
    state = _make_state(provider, messages, compaction)
    governor = ContextGovernor()

    rounds = 6
    sent: list[list[dict[str, Any]]] = []
    for index in range(rounds + 1):
        boundary = len(messages)
        request = compaction.request_messages(messages)
        prepared, _context = await governor.prepare_request(state, request, tool_definitions=None)
        sent.append(prepared)
        await governor.accept_request(state, state.messages, raw_boundary=boundary)
        if index < rounds:
            messages.extend(_round(index))

    assert len(calls) >= 2, "expected at least two in-turn pressure compactions"

    def rendered_commit(checkpoint_text: str) -> tuple[str, str]:
        """(stamp, system prompt) of the first rendered request carrying a commit."""
        for request in sent:
            system = str(request[0].get("content"))
            if checkpoint_text in system:
                return _stamp_of(system) or "", system
        raise AssertionError(f"no rendered request carries {checkpoint_text!r}")

    first_stamp, first_system = rendered_commit("CHECKPOINT-1")
    assert first_stamp, f"first commit rendered without a stamp: {first_system[:120]!r}"

    # The second compaction's carried prefix renders the already-committed
    # first summary with exactly that checkpoint's stamp.
    carried = calls[1]
    carried_text = "\n".join(str(m.get("content")) for m in carried)
    assert carried_text.count("CHECKPOINT-1") == 1
    carried_system = next(
        str(m.get("content")) for m in carried if "CHECKPOINT-1" in str(m.get("content"))
    )
    assert _stamp_of(carried_system) == first_stamp, (
        "carried prefix re-stamped the committed summary: "
        f"carried={_stamp_of(carried_system)!r} committed={first_stamp!r}"
    )

    # The second commit renders its own, later stamp.
    second_stamp, second_system = rendered_commit("CHECKPOINT-2")
    assert second_stamp != first_stamp
    assert "CHECKPOINT-1" not in second_system

    # The final commit's rendered stamp is the one the checkpoint persists.
    last_stamp, _last_system = rendered_commit(f"CHECKPOINT-{len(calls)}")
    assert compaction.summary_checkpoint is not None
    assert compaction.summary_checkpoint.summary == f"CHECKPOINT-{len(calls)}"
    assert compaction.summary_checkpoint.last_active.isoformat() == last_stamp


async def test_provider_native_then_pressure_compaction_reuses_materialized_stamp(monkeypatch):
    """A provider-native checkpoint is stamped once; a later local cut reuses it."""
    _cost_model(monkeypatch)
    clock = _FakeDatetime()
    _install_clock(monkeypatch, clock)
    calls: list[list[dict[str, Any]]] = []

    async def consolidate(prefix, previous_summary, budget):
        calls.append(prefix)
        return "LOCAL-1"

    async def provider_summary(_state, _accepted, _previous):
        return "NATIVE-SUMMARY"

    provider = MagicMock(spec=LLMProvider)
    messages, compaction = ContextCompactionState.from_transcript(
        TranscriptInput(history=[], current_message="read the evidence"),
        _build_transcript,
        consolidate,
        provider_summary,
        compactor_input_budget=_BUDGET,
    )
    messages.extend(_round(0))
    state = _make_state(provider, messages, compaction)
    governor = ContextGovernor()
    monkeypatch.setattr(
        governor, "_plan_prefix_cut",
        lambda *_args, **_kwargs: type("Plan", (), {"cut": None, "reason": "no_legal_cut"})(),
    )

    # Accept the first request, then the provider replaces prior context.
    request = compaction.request_messages(messages)
    await governor.prepare_request(state, request, tool_definitions=None)
    await governor.accept_request(state, state.messages, raw_boundary=len(messages))

    response = LLMResponse(content="ok")
    response.provider_compaction_applied = True
    response.provider_compaction_scope = "prior_context"
    response.provider_compaction_state = MagicMock()
    await governor.summarize_provider_compaction(
        state, response, current_request_boundary=None,
    )
    assert compaction.active_summary == "NATIVE-SUMMARY"
    assert compaction.summary_checkpoint is not None
    native_stamp = compaction.summary_checkpoint.last_active
    assert native_stamp is not None, "provider-native commit must carry its stable stamp"

    # Accept one more request so unsummarized accepted history exists past
    # the provider-compacted boundary, then push the request over budget:
    # the repeated pressure compaction must carry the native summary forward.
    messages.extend(_round(1))
    request = compaction.request_messages(messages)
    await governor.prepare_request(state, request, tool_definitions=None)
    await governor.accept_request(state, state.messages, raw_boundary=len(messages))
    messages.extend(_round(2))
    request = compaction.request_messages(messages)
    prepared, _context = await governor.prepare_request(state, request, tool_definitions=None)

    [(prefix)] = calls
    prefix_text = "\n".join(str(m.get("content")) for m in prefix)
    assert prefix_text.count("NATIVE-SUMMARY") == 1
    carried_system = next(
        str(m.get("content")) for m in prefix if "NATIVE-SUMMARY" in str(m.get("content"))
    )
    assert _stamp_of(carried_system) == native_stamp.isoformat(), (
        "local compaction re-stamped the provider-native summary: "
        f"carried={_stamp_of(carried_system)!r} committed={native_stamp.isoformat()!r}"
    )
    # Only the unsummarized accepted round was summarized; the round carried
    # by the provider checkpoint is not re-summarized.
    prefix_evidence = [
        match
        for message in prefix
        if message.get("role") not in {"system", "developer"}
        for match in _EVIDENCE.findall(str(message.get("content") or ""))
    ]
    assert prefix_evidence == ["EVID_1"]
    # The local commit renders and persists its own, later stamp; the newest
    # delta round stays verbatim in the re-rendered request.
    assert compaction.summary_checkpoint.summary == "LOCAL-1"
    assert compaction.summary_checkpoint.last_active > native_stamp
    assert "LOCAL-1" in _message_text(prepared[0])
    assert prepared[-2:] == _round(2)
