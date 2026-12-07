"""Model-message governance and compaction for agent runner requests.

This module owns model-facing message shaping, request pressure, H/delta
compaction state, and tool-result content normalization. It may return copied
messages or persisted-result placeholders, but it must not mutate an existing
session history list in place.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from contextvars import copy_context
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast
from uuid import uuid4

from loguru import logger

from nanobot.context_sources import drain_system_sources
from nanobot.events import (
    NO_EVENTS,
    CompactionLifecycle,
    ContextCompactionEvent,
    EventSink,
)
from nanobot.providers.base import (
    CONTEXT_SAFETY_BUFFER,
    LLMResponse,
    LLMUsage,
    ProviderCallContext,
    ProviderConversationState,
)
from nanobot.providers.conversation_state import (
    ProviderConversationStateController,
    allows_conversation_message_merge,
)
from nanobot.runtime_context import (
    RUNTIME_CONTEXT_MESSAGE_META,
    detach_runtime_context,
    reattach_runtime_context,
)
from nanobot.session.history_visibility import is_hidden_history_message
from nanobot.session.summary import (
    SUMMARY_CONTINUATION_TEXT,
    CompactorInputBudget,
    SessionSummaryCheckpoint,
    append_archived_context_to_system,
    render_archived_context_block,
    replayed_tail_length,
)
from nanobot.utils.cancellation import shield_and_drain
from nanobot.utils.helpers import (
    estimate_message_tokens,
    estimate_prompt_tokens_chain,
    find_legal_message_start,
    maybe_persist_tool_result,
    truncate_text,
)
from nanobot.utils.runtime import ensure_nonempty_tool_result

if TYPE_CHECKING:
    from nanobot.agent.context import TranscriptInput
    from nanobot.agent.tools.registry import ToolRegistry
    from nanobot.providers.base import LLMProvider

TranscriptBuilder = Callable[["TranscriptInput"], list[dict[str, Any]]]
SummaryTranscriptBuilder = Callable[[str, datetime], list[dict[str, Any]]]
HistoryConsolidator = Callable[
    [list[dict[str, Any]], str | None, CompactorInputBudget | None],
    Awaitable[str | None],
]
ProviderCompactionConsolidator = Callable[
    [ProviderConversationState, list[dict[str, Any]], str | None],
    Awaitable[str | None],
]

# read_file has its own bound; exempt it to avoid persist->read->persist loops.
TOOL_RESULT_OFFLOAD_EXEMPT_TOOLS = frozenset({"read_file"})
BACKFILL_CONTENT = "[Tool result unavailable — call was interrupted or lost]"
PLACEHOLDER_TEXTS = frozenset({
    "[Previous assistant message omitted.]",
})
# Each projected replay estimate scans the retained tail. Keep the retry
# bound independent of transcript size so total sizing work stays linear.
_SESSION_REPLAY_PROBE_LIMIT = 3
# A positive next-turn reserve searches for its target with a logarithmic
# number of probes. This cap covers 4096 qualifying cuts exactly. Past that,
# the search keeps its newest validated boundary.
_RESERVE_SEARCH_PROBE_LIMIT = 12
_PreparationArgs = ParamSpec("_PreparationArgs")
_PreparationResult = TypeVar("_PreparationResult")


@dataclass(frozen=True)
class PrefixCutResult:
    """Outcome of :meth:`ContextGovernor.select_prefix_cut`.

    ``reason`` is a stable code explaining why no cut was selected; it is
    ``None`` when a cut was chosen:

    - ``no_history``: too little raw transcript before the unsent delta to
      summarize.
    - ``no_capacity``: the foreground or compactor budget cannot be derived
      or is non-positive, so no tail or prefix can fit.
    - ``below_floor``: the whole replayable history is at or below the
      configured session verbatim-tail floor; there is nothing to archive.
      ``history_tokens`` carries the additive estimate.
    - ``no_legal_cut``: no tool-pair-safe boundary satisfies the floor and
      tail headroom.
    - ``compactor_over_budget``: every qualifying cut would compact a prefix
      too large for the compactor's input budget.
    - ``replay_over_budget``: every probed projected replay request exceeds
      the foreground input budget. The probe counters below carry the
      estimate/budget diagnostics for the skip log.
    """

    cut: int | None
    reason: str | None = None
    history_tokens: int | None = None
    #: Set only for ``replay_over_budget``: how many projected requests were
    #: probed, and the last probe's requirement versus the input budget.
    rejected_probes: int | None = None
    last_required_tokens: int | None = None
    input_budget_tokens: int | None = None
    #: Set only when a positive next-turn reserve chose the cut: the
    #: requested and the probed free foreground input after replay.
    target_headroom_tokens: int | None = None
    achieved_headroom_tokens: int | None = None


class ContextWindowExceededError(RuntimeError):
    """Raised before a request that exceeds its local context budget."""

    def __init__(
        self,
        *,
        session_key: str | None,
        estimated_tokens: int,
        input_budget: int,
        source: str,
    ) -> None:
        self.session_key = session_key
        self.estimated_tokens = estimated_tokens
        self.input_budget = input_budget
        self.source = source
        super().__init__(
            "Model input exceeds the local context budget "
            f"for {session_key or 'default'}: {estimated_tokens}/{input_budget} via {source}"
        )


class CompactionSummaryError(RuntimeError):
    """The history consolidator produced no checkpoint.

    Raised by in-turn compaction when prefix selection found a viable cut (or
    the no-cut emergency attempt ran) but the consolidator returned nothing —
    a summary/store/provider failure. It is distinct from a genuine context
    budget failure (:class:`ContextWindowExceededError`) and from a planner
    rejection (no viable cut, which keeps the emergency full-prefix attempt);
    callers must not silently fall back to another compaction method on it.
    """

    def __init__(
        self,
        *,
        session_key: str | None,
        planner_reason: str | None,
    ) -> None:
        self.session_key = session_key
        self.planner_reason = planner_reason
        detail = f" (prefix selection: {planner_reason})" if planner_reason else ""
        super().__init__(
            f"History consolidation produced no checkpoint for {session_key or 'default'}{detail}"
        )


def _request_extends_measured(
    measured: list[dict[str, Any]],
    current: list[dict[str, Any]],
) -> bool:
    return len(current) >= len(measured) and all(
        current[index] == measured[index] for index in range(len(measured))
    )


def _tool_call_name_is_valid(tool_call: Any) -> bool:
    """Whether a persisted OpenAI-style tool_call carries a usable name.

    Mirrors ``ToolCallRequest.has_valid_name`` for the dict shape stored in
    message history: a degenerate call with ``name=None`` / ``""`` cannot be
    executed and is rejected by upstream APIs if replayed.
    """
    if not isinstance(tool_call, dict):
        return False
    tool_call_data = cast(dict[str, Any], tool_call)
    fn = tool_call_data.get("function")
    name = cast(dict[str, Any], fn).get("name") if isinstance(fn, dict) else tool_call_data.get("name")
    return isinstance(name, str) and bool(name)


@dataclass(slots=True)
class ContextGovernanceConfig:
    provider: LLMProvider
    model: str
    tools: ToolRegistry
    workspace: Path | None
    session_key: str | None
    max_tool_result_chars: int
    context_window_tokens: int | None = None
    max_tokens: int | None = None
    # Target free input tokens after compaction, beyond any pending input.
    # Charged against foreground replay headroom only; 0 disables the target.
    next_turn_input_reserve_tokens: int = 0
    # Minimum of recent verbatim history to keep after session compaction,
    # counting only the replayable raw tail (never the summary, prompt, or
    # fresh delta). Session compaction (idle/manual/SDK) skips rather than
    # shrink below it; in-turn context-pressure compaction ignores it so a
    # feasible turn is never blocked. 0 disables the floor.
    min_verbatim_tail_tokens: int = 0


@dataclass(slots=True)
class ContextCompactionState:
    """Track accepted provider input H separately from the unsent delta."""

    raw_messages: list[dict[str, Any]]
    accepted_messages: list[dict[str, Any]]
    raw_accepted_boundary: int
    active_summary: str | None
    summary_transcript_builder: SummaryTranscriptBuilder
    consolidate_history: HistoryConsolidator
    consolidate_provider_compaction: ProviderCompactionConsolidator | None
    summary_checkpoint: SessionSummaryCheckpoint | None = None
    compactor_input_budget: CompactorInputBudget | None = None
    #: Raw transcript index below which ``active_summary`` already carries the
    #: evidence. ``accepted_messages`` is the model-facing request (a summary
    #: wrapper, protected tail, continuation, ...) and is never a raw index;
    #: ``raw_accepted_boundary`` is the raw end of accepted history. In-turn
    #: compaction summarizes only ``raw[raw_summarized_boundary:cut]`` so each
    #: accepted message is summarized once or kept verbatim in replay.
    raw_summarized_boundary: int = 0

    @classmethod
    def from_transcript(
        cls,
        transcript_input: TranscriptInput,
        transcript_builder: TranscriptBuilder,
        consolidate_history: HistoryConsolidator,
        consolidate_provider_compaction: ProviderCompactionConsolidator | None,
        compactor_input_budget: CompactorInputBudget | None = None,
    ) -> tuple[list[dict[str, Any]], ContextCompactionState]:
        """Build the raw transcript and its initial H/delta boundary."""
        messages = list(transcript_builder(transcript_input))
        accepted_history_boundary = 1 + len(transcript_input.history)

        def build_summary_transcript(summary: str, last_active: datetime) -> list[dict[str, Any]]:
            # ``last_active`` is the single stable stamp shared by the in-turn
            # rendering and the persisted checkpoint, so the next turn's system
            # prompt (and its prompt-cache prefix) is byte-identical.
            return transcript_builder(
                replace(
                    transcript_input,
                    history=[],
                    current_message=None,
                    media=None,
                    session_summary={
                        "text": summary,
                        "last_active": last_active.astimezone().isoformat(),
                    },
                    runtime_context_blocks=None,
                )
            )

        return messages, cls(
            raw_messages=messages,
            accepted_messages=deepcopy(messages[:accepted_history_boundary]),
            raw_accepted_boundary=accepted_history_boundary,
            active_summary=(
                transcript_input.session_summary["text"]
                if transcript_input.session_summary is not None
                else None
            ),
            summary_transcript_builder=build_summary_transcript,
            consolidate_history=consolidate_history,
            consolidate_provider_compaction=consolidate_provider_compaction,
            compactor_input_budget=compactor_input_budget,
        )

    @classmethod
    def from_messages(
        cls,
        messages: list[dict[str, Any]],
        consolidate_history: HistoryConsolidator,
        consolidate_provider_compaction: ProviderCompactionConsolidator | None,
        compactor_input_budget: CompactorInputBudget | None = None,
        inherited_summary: str | None = None,
    ) -> ContextCompactionState:
        """Create compaction state for a standalone runner transcript.

        ``inherited_summary`` is the source task's saved summary the caller
        has already rendered into the instruction prefix with the shared
        checkpoint renderer (a follow-up child carries its source's summary
        checkpoint). The transcript builder keeps the base prefix without
        that block, so the first in-turn compaction replaces the inherited
        summary instead of stacking a second block behind it: the latest
        summary owns the whole context, exactly as in the source task's own
        in-turn rendering. It is also carried as ``active_summary``: the raw
        checkpoint fallback builds from non-system messages, so the inherited
        summary — visible only in the instruction prefix — survives a
        provider-native compaction only through the ``previous_summary``
        carry.
        """
        raw_messages = messages
        instruction_prefix: list[dict[str, Any]] = []
        for message in raw_messages:
            if message.get("role") not in {"system", "developer"}:
                break
            instruction_prefix.append(dict(message))

        base_prefix = deepcopy(instruction_prefix)
        if inherited_summary is not None:
            # Strip the exact block the shared renderer appended so the
            # base is what every later summary transcript renders onto.
            inherited_block = f"\n\n---\n\n{render_archived_context_block(inherited_summary)}"
            for index in range(len(base_prefix) - 1, -1, -1):
                content = base_prefix[index].get("content")
                if isinstance(content, str):
                    if content.endswith(inherited_block):
                        base_prefix[index]["content"] = content[: -len(inherited_block)]
                    break

        def build_summary_transcript(summary: str, _last_active: datetime) -> list[dict[str, Any]]:
            # The standalone runner has no stamped system prompt; the shared
            # stamp is accepted for a uniform builder signature and ignored.
            prefix = deepcopy(base_prefix)
            for index in range(len(prefix) - 1, -1, -1):
                content = prefix[index].get("content")
                if isinstance(content, str):
                    prefix[index]["content"] = append_archived_context_to_system(content, summary)
                    return prefix
            return [{"role": "system", "content": render_archived_context_block(summary)}, *prefix]

        return cls(
            raw_messages=raw_messages,
            accepted_messages=deepcopy(raw_messages),
            raw_accepted_boundary=len(raw_messages),
            # The inherited summary is the active carry: the raw checkpoint
            # fallback sees only non-system messages, so without this carry a
            # provider-native compaction would drop the inherited context that
            # lives only in the instruction prefix.
            active_summary=inherited_summary,
            summary_transcript_builder=build_summary_transcript,
            consolidate_history=consolidate_history,
            consolidate_provider_compaction=consolidate_provider_compaction,
            compactor_input_budget=compactor_input_budget,
        )

    def request_messages(
        self,
        raw_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return [
            *deepcopy(self.accepted_messages),
            *deepcopy(raw_messages[self.raw_accepted_boundary:]),
        ]

    def delta_after_accepted(
        self,
        request_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return deepcopy(request_messages[len(self.accepted_messages):])

@dataclass(slots=True)
class ModelRequestState:
    """Context state shared by every provider request in one runner turn."""

    config: ContextGovernanceConfig
    conversation: ProviderConversationStateController
    compaction: ContextCompactionState
    usage: LLMUsage | None = None
    messages: list[dict[str, Any]] | None = None
    tool_definitions: list[dict[str, Any]] | None = None
    provider_compaction_applied: bool = False
    compacted_tool_results: set[str] = field(default_factory=set)
    events: EventSink = NO_EVENTS
    request_run_id: str = field(default_factory=lambda: uuid4().hex)
    request_sequence: int = 0
    request_usage: LLMUsage | None = None
    # Current response targets, shared by requests that recover the same answer.
    response_input_ids: tuple[str, ...] = ()
    # Reported usage per runner round; recovery requests update the same slot.
    recent_round_usages: list[LLMUsage | None] = field(default_factory=list)


class ContextGovernor:
    """Own model-request context while preserving persisted history."""

    def __init__(self) -> None:
        self._preparation_slots = asyncio.Semaphore(1)
        self._preparation_jobs: set[Awaitable[object]] = set()

    async def prepare_in_background(
        self, operation: Callable[_PreparationArgs, _PreparationResult],
        *args: _PreparationArgs.args, **kwargs: _PreparationArgs.kwargs,
    ) -> _PreparationResult:
        """Run read-only prompt preparation with one physical job at a time."""
        await self._preparation_slots.acquire()
        context = copy_context()

        def prepare() -> _PreparationResult:
            return context.run(operation, *args, **kwargs)

        try:
            future = asyncio.get_running_loop().run_in_executor(None, prepare)
        except BaseException:
            self._preparation_slots.release()
            raise
        self._preparation_jobs.add(future)

        def finished(done: asyncio.Future[_PreparationResult]) -> None:
            self._preparation_jobs.discard(done)
            self._preparation_slots.release()
            if not done.cancelled():
                done.exception()

        future.add_done_callback(finished)
        # The caller can stop immediately; its worker holds the slot until it exits.
        return await asyncio.shield(future)

    async def accept_request(
        self, state: ModelRequestState, model_messages: list[dict[str, Any]],
        *, raw_boundary: int,
    ) -> None:
        """Advance accepted history on the loop after copying its payload."""
        accepted = await self.prepare_in_background(deepcopy, model_messages)
        state.compaction.accepted_messages = accepted
        state.compaction.raw_accepted_boundary = raw_boundary

    @staticmethod
    def _merge_message_content(left: Any, right: Any) -> str | list[dict[str, Any]]:
        if isinstance(left, str) and isinstance(right, str):
            return f"{left}\n\n{right}" if left else right

        def _to_blocks(value: Any) -> list[dict[str, Any]]:
            if isinstance(value, list):
                return [
                    cast(dict[str, Any], item)
                    if isinstance(item, dict)
                    else {"type": "text", "text": str(item)}
                    for item in cast(list[Any], value)
                ]
            if value is None:
                return []
            return [{"type": "text", "text": str(value)}]

        return _to_blocks(left) + _to_blocks(right)

    @classmethod
    def _merge_adjacent_user_messages_for_model(
        cls,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Merge adjacent visible user messages only in the model-facing copy."""
        prepared: list[dict[str, Any]] = []
        for source in messages:
            injection = deepcopy(source)
            if (
                prepared
                and injection.get("role") == "user"
                and prepared[-1].get("role") == "user"
                and injection.get("content") != SUMMARY_CONTINUATION_TEXT
                and prepared[-1].get("content") != SUMMARY_CONTINUATION_TEXT
                and not is_hidden_history_message(injection)
                and not is_hidden_history_message(prepared[-1])
                and allows_conversation_message_merge(injection)
                and allows_conversation_message_merge(prepared[-1])
            ):
                merged = dict(prepared[-1])
                left_meta = merged.get("_meta")
                right_meta = injection.get("_meta")
                left_meta_dict = (
                    cast(dict[str, Any], left_meta) if isinstance(left_meta, dict) else None
                )
                right_meta_dict = (
                    cast(dict[str, Any], right_meta) if isinstance(right_meta, dict) else None
                )
                left_marker = (
                    left_meta_dict.get(RUNTIME_CONTEXT_MESSAGE_META)
                    if left_meta_dict is not None
                    else None
                )
                right_marker = (
                    right_meta_dict.get(RUNTIME_CONTEXT_MESSAGE_META)
                    if right_meta_dict is not None
                    else None
                )
                left_marker_dict = (
                    cast(dict[str, Any], left_marker) if isinstance(left_marker, dict) else None
                )
                right_marker_dict = (
                    cast(dict[str, Any], right_marker) if isinstance(right_marker, dict) else None
                )
                empty_sources: list[str] = []
                empty_blocks: list[dict[str, Any]] = []
                detached_left = (
                    detach_runtime_context(merged.get("content"), left_marker_dict)
                    if left_marker_dict is not None
                    else (merged.get("content"), empty_sources, empty_blocks)
                )
                detached_right = (
                    detach_runtime_context(injection.get("content"), right_marker_dict)
                    if right_marker_dict is not None
                    else (injection.get("content"), empty_sources, empty_blocks)
                )
                if detached_left is not None and detached_right is not None:
                    left_content, left_sources, left_blocks = detached_left
                    right_content, right_sources, right_blocks = detached_right
                    merged_content = cls._merge_message_content(left_content, right_content)
                    context_blocks = [*left_blocks, *right_blocks]
                    if context_blocks:
                        merged_content, marker = reattach_runtime_context(
                            merged_content,
                            [*left_sources, *right_sources],
                            context_blocks,
                        )
                        internal_meta = (
                            dict(left_meta_dict) if left_meta_dict is not None else {}
                        )
                        if right_meta_dict is not None:
                            for key, value in right_meta_dict.items():
                                internal_meta.setdefault(key, value)
                        internal_meta[RUNTIME_CONTEXT_MESSAGE_META] = marker
                        merged["_meta"] = internal_meta
                    merged["content"] = merged_content
                else:
                    merged["content"] = cls._merge_message_content(
                        merged.get("content"),
                        injection.get("content"),
                    )
                prepared[-1] = merged
                continue
            prepared.append(injection)
        return prepared

    def prepare_messages_for_model(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build the normalized model-facing copy of a raw transcript."""
        governed = self.prepare_for_model(config, messages)
        return self._merge_adjacent_user_messages_for_model(governed)

    def prepare_for_model(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        updated = self.strip_placeholder_assistant_messages(messages)
        updated = self.strip_malformed_tool_calls(updated)
        updated = self.drop_orphan_tool_results(updated)
        updated = self.backfill_missing_tool_results(updated)
        return self.apply_tool_result_budget(config, updated)

    def ensure_request_fits(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Validate an exact model request without dropping any messages."""
        if not config.context_window_tokens:
            return messages
        budget = self.input_budget(config)
        estimated, source = estimate_prompt_tokens_chain(
            config.provider,
            config.model,
            messages,
            tool_definitions,
        )
        if budget > 0 and estimated <= budget:
            return messages
        raise ContextWindowExceededError(
            session_key=config.session_key,
            estimated_tokens=estimated,
            input_budget=budget,
            source=source,
        )

    def _fit_pending_file_reads(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        delta_messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        notice = (
            "Error: read_file result was not sent because the combined request exceeds "
            "the context budget. No file was modified by this recovery. Read one file at a time "
            "with a smaller offset/limit range; for large single-line JSON, use exec "
            "to select only the needed records or fields."
        )
        pending_ids = {
            message.get("tool_call_id") for message in delta_messages
            if message.get("role") == "tool" and message.get("name") == "read_file"
            and isinstance(message.get("tool_call_id"), str)
        }
        candidates = iter(sorted(
            (
                index for index, message in enumerate(messages)
                if message.get("role") == "tool"
                and message.get("tool_call_id") in pending_ids
                and isinstance(message.get("content"), str)
                and len(message["content"].encode("utf-8")) > len(notice)
            ),
            key=lambda index: len(messages[index]["content"].encode("utf-8")),
            reverse=True,
        ))
        prepared = list(messages)
        replacements: dict[str, str] = {}
        while True:
            try:
                fitted = self.ensure_request_fits(
                    config, prepared, tool_definitions=tool_definitions,
                )
                return fitted, replacements
            except ContextWindowExceededError:
                index = next(candidates, None)
                if index is None:
                    raise
                # Only unread results can change. Record the same text for replay,
                # so a later turn does not restore content the model never received.
                replacements[prepared[index]["tool_call_id"]] = notice
                prepared[index] = {**prepared[index], "content": notice}

    def request_pressure(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        usage: LLMUsage | None,
        *,
        usage_matches_messages: bool,
        usage_prefixes_messages: bool,
        tool_definitions: list[dict[str, Any]] | None,
        request_context_tokens: int | None = None,
    ) -> tuple[int, str] | None:
        """Return the authoritative measurement when a request is pressured."""
        if not config.context_window_tokens:
            return None
        budget = self.input_budget(config)
        if request_context_tokens is not None:
            measured = request_context_tokens
            source = "resumed provider state plus pending messages"
        elif (
            usage_matches_messages
            and usage is not None
            and usage.context_tokens is not None
        ):
            measured = usage.context_tokens
            source = "matching provider usage"
        else:
            measured, source = estimate_prompt_tokens_chain(
                config.provider,
                config.model,
                messages,
                tool_definitions,
            )
            if (
                usage_prefixes_messages
                and usage is not None
                and usage.reported_tokens > 0
                and usage.context_tokens is not None
                and usage.context_tokens > measured
            ):
                measured = usage.context_tokens
                source = "prior provider usage plus pending messages"
        if budget > 0 and measured < budget:
            return None
        return measured, source

    @staticmethod
    def _summary_transcript(
        compaction: ContextCompactionState,
        summary: str,
        last_active: datetime,
    ) -> list[dict[str, Any]]:
        """Rebuild only the stable system prefix around a replacement summary."""
        return compaction.summary_transcript_builder(summary, last_active)

    @staticmethod
    def _carried_summary_last_active(
        compaction: ContextCompactionState,
    ) -> datetime:
        """The stable stamp committed with the summary a carried prefix holds.

        Every in-turn summary commit (local pressure compaction and
        provider-native compaction) stores the summary together with its
        checkpoint stamp. A re-rendering of the already-committed summary must
        reuse that exact value: a fresh stamp would diverge from the rendering
        the checkpoint persists for the next turn.
        """
        checkpoint = compaction.summary_checkpoint
        if checkpoint is None or checkpoint.last_active is None:
            raise RuntimeError(
                "carried summary prefix requires a committed summary checkpoint "
                "with its stable last-active stamp"
            )
        return checkpoint.last_active

    async def summarize_provider_compaction(
        self,
        state: ModelRequestState,
        response: LLMResponse,
        *,
        current_request_boundary: int | None,
    ) -> None:
        """Materialize the exact input replaced by provider-native compaction."""
        compaction = state.compaction
        if response.provider_compaction_applied:
            # Native compaction can omit results while the local transcript keeps
            # their full text. They no longer prove what the model can read.
            replaced_messages = (
                compaction.accepted_messages
                if response.provider_compaction_scope == "prior_context"
                else state.messages or []
            )
            state.compacted_tool_results.update(
                message["tool_call_id"] for message in replaced_messages
                if message.get("role") == "tool"
                and isinstance(message.get("tool_call_id"), str)
            )
            if response.provider_compaction_event_id is None:
                response.provider_compaction_event_id = uuid4().hex
                await shield_and_drain(state.events.emit(ContextCompactionEvent(
                    response.provider_compaction_event_id, "succeeded", reason="provider_native",
                )))
        if (
            not response.provider_compaction_applied
            or response.provider_compaction_state is None
            or compaction.consolidate_provider_compaction is None
        ):
            return

        if response.provider_compaction_scope == "prior_context":
            accepted_messages = compaction.accepted_messages
            transcript_boundary = compaction.raw_accepted_boundary
        elif (
            response.provider_compaction_scope == "current_request"
            and state.messages is not None
            and current_request_boundary is not None
        ):
            accepted_messages = state.messages
            transcript_boundary = current_request_boundary
        else:
            logger.warning(
                "Ignoring provider compaction with missing request-boundary scope for {}",
                state.config.session_key or "default",
            )
            return

        summary = await compaction.consolidate_provider_compaction(
            response.provider_compaction_state,
            await self.prepare_in_background(deepcopy, accepted_messages),
            compaction.active_summary,
        )
        if not summary:
            return
        compaction.active_summary = summary
        compaction.raw_summarized_boundary = max(
            compaction.raw_summarized_boundary, transcript_boundary,
        )
        # One stable stamp, like the local in-turn commit: any later in-turn
        # re-rendering of this summary (a carried prefix of a pressure
        # compaction) and the persisted checkpoint share this value, so the
        # rendering the checkpoint persists is never re-stamped.
        compaction.summary_checkpoint = SessionSummaryCheckpoint(
            summary=summary,
            transcript_boundary=transcript_boundary,
            last_active=datetime.now().astimezone(),
        )

    @staticmethod
    def legal_cut_indices(raw: list[dict[str, Any]], boundary: int) -> list[bool]:
        """Mark raw indices where the tail starting there keeps every tool pair whole.

        A tail ``raw[i:boundary]`` is legal when each tool result it contains
        is owned by an assistant message inside the same tail; a result whose
        call sits before ``i`` (or has no call at all) would be split across
        the compaction boundary.
        """
        last_declared: dict[str, int] = {}
        owning_call: list[int | None] = [None] * boundary
        for index, message in enumerate(raw[:boundary]):
            role = message.get("role")
            if role == "assistant":
                for raw_call in cast(list[object], message.get("tool_calls") or []):
                    call = cast(dict[str, Any], raw_call) if isinstance(raw_call, dict) else None
                    if call is not None and call.get("id"):
                        last_declared[str(call["id"])] = index
            elif role == "tool":
                tool_call_id = message.get("tool_call_id")
                owning_call[index] = (
                    last_declared.get(str(tool_call_id)) if tool_call_id else None
                )
        legal = [True] * boundary
        suffix_min: int | None = None
        for index in range(boundary - 1, -1, -1):
            call = owning_call[index]
            if call is None and raw[index].get("role") == "tool":
                value: int | None = -1
            elif call is not None:
                value = call
            else:
                value = suffix_min
            if value is not None and (suffix_min is None or value < suffix_min):
                suffix_min = value
            legal[index] = suffix_min is None or suffix_min >= index
        return legal

    def _plan_prefix_cut(
        self,
        state: ModelRequestState,
        compaction: ContextCompactionState,
        delta_messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]] | None,
    ) -> PrefixCutResult:
        """Run the shared prefix-selection planner for one in-turn request.

        Like session planning, the planner does not gate the cut on
        single-request compactor capacity: the shared prefix execution
        (``Consolidator.summarize_selected_prefix``) sizes the exact prefix
        request and stages oversized prefixes under the same budget rules.
        """
        if compaction.compactor_input_budget is None:
            return PrefixCutResult(cut=None, reason="no_capacity")
        # ``accepted_messages`` is model-facing; after a compaction its length
        # no longer indexes the raw transcript. Plan on explicit raw bounds.
        return self.select_prefix_cut(
            state.config,
            compaction.raw_messages,
            compaction.raw_accepted_boundary,
            compaction.compactor_input_budget,
            # Capacity sizing only: the shared stamp's value does not change
            # the rendered prefix length, so any current timestamp suffices.
            compaction.summary_transcript_builder("", datetime.now().astimezone()),
            compaction.active_summary,
            delta_messages,
            tool_definitions,
            next_turn_input_reserve_tokens=state.config.next_turn_input_reserve_tokens,
            check_prefix_capacity=False,
            prefix_start=compaction.raw_summarized_boundary,
        )

    def _select_prefix_cut(
        self,
        state: ModelRequestState,
        compaction: ContextCompactionState,
        delta_messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]] | None,
    ) -> int | None:
        return self._plan_prefix_cut(
            state, compaction, delta_messages, tool_definitions,
        ).cut

    def select_prefix_cut(
        self,
        config: ContextGovernanceConfig,
        raw: list[dict[str, Any]],
        delta_start: int,
        budget: CompactorInputBudget | None,
        wrapper: list[dict[str, Any]],
        prior_summary: str | None,
        delta_messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]] | None,
        *,
        session_compaction: bool = False,
        next_turn_input_reserve_tokens: int = 0,
        check_prefix_capacity: bool = True,
        prefix_start: int = 0,
    ) -> PrefixCutResult:
        """Choose the oldest raw prefix to compact, protecting a verbatim tail.

        ``prefix_start`` is the raw index already carried by *prior_summary*;
        only ``raw[prefix_start:cut]`` is new prefix evidence, so a cut must
        lie strictly after it and only that range counts as prefix cost.

        Returns a :class:`PrefixCutResult` whose ``cut`` is the raw transcript
        index ``i`` where compaction stops: the
        prefix ``raw[:i]`` is summarized while the tail between ``i`` and the
        unsent delta is kept verbatim. Probe the oldest legal boundary satisfying
        the additive replay budget and any session floor using the projected
        request (summary transcript, protected tail, continuation, unsent delta,
        tools, and the summary's reserved output). On a projected replay budget
        mismatch, session compaction can try a bounded number of later qualifying
        boundaries. In-turn compaction makes only one probe. The compacted
        prefix must additionally fit the compactor's actual input budget
        (window minus reserved output, summarization prompt, and the prior
        summary). Any newer cut compacts a larger prefix, so when the most
        protective cut fails the compactor budget no useful cut exists. If
        either budget check fails, the caller chooses its usual fallback.
        Session callers may disable the additive prefix check and instead size
        the exact prefix request or partition it into separately sized stages.

        When no cut is selected, ``reason`` carries a stable code (see
        :class:`PrefixCutResult`) so session compaction can tell a history
        that is already at or below the configured verbatim-tail floor
        apart from a genuine no-legal-cut or budget rejection.

        ``raw`` is the transcript being compacted, supplied without the
        post-compaction replay wrapper. The *wrapper* is only the replay
        prefix the next request carries after compaction, so it is charged
        against the replay headroom (and the probe) but never against the
        compactor's prefix capacity, whose request is the prepared prefix
        plus the summarization prompt.

        A legal boundary does not split a tool call from its result. In-turn
        compaction may cut at any legal boundary. Session compaction cuts at
        user turns or, with a positive verbatim-tail floor, also at assistant
        messages (including mid-turn tool calls). The committed checkpoint
        preserves that assistant-leading tail on replay. With the floor
        disabled, session compaction keeps the legacy user-boundary sizing.

        ``next_turn_input_reserve_tokens`` targets that many free foreground
        input tokens after replay, including any unsent delta in the replay
        cost. If no legal cut meets the target, take the most headroom
        available without violating the hard replay budget or session tail
        floor. The reserve never reduces compactor capacity.

        A positive reserve uses a bounded number of projected replay probes.
        It probes the additive-estimate target, the shortest eligible tail when
        that target misses, and a capped binary search between them. The
        search assumes headroom grows as the tail gets shorter. The
        estimator need not be monotone, so this is approximate: it may keep
        a shorter tail than necessary or miss an unprobed cut that meets the
        target. Each chosen cut has passed its own projected replay probe.
        If no probed cut fits the hard budget, it also probes the same oldest
        cuts the zero-reserve policy would try.
        """
        if budget is None or not config.context_window_tokens:
            return PrefixCutResult(cut=None, reason="no_capacity")
        floor = config.min_verbatim_tail_tokens if session_compaction else 0
        if delta_start < (2 if session_compaction else 3):
            # A thin history can never be cut; when it already sits at or
            # below the session floor, the additive sizing alone says so.
            # Policy is unchanged: both outcomes leave the history intact.
            if session_compaction and floor > 0:
                total_cost = sum(estimate_message_tokens(message) for message in raw[:delta_start])
                if total_cost <= floor:
                    return PrefixCutResult(cut=None, reason="below_floor", history_tokens=total_cost)
            return PrefixCutResult(cut=None, reason="no_history")
        input_budget = self.input_budget(config)
        if input_budget <= 0:
            return PrefixCutResult(cut=None, reason="no_capacity")
        reserve = max(0, next_turn_input_reserve_tokens)

        # Foreground headroom for the protected tail: everything the
        # post-compaction request carries besides the tail itself.
        wrapper_cost, _ = estimate_prompt_tokens_chain(
            config.provider, config.model, wrapper, None,
        )
        delta_cost, _ = estimate_prompt_tokens_chain(
            config.provider, config.model, delta_messages, None,
        )
        tools_cost, _ = estimate_prompt_tokens_chain(
            config.provider, config.model, [], tool_definitions,
        )
        continuation: list[dict[str, Any]] = (
            []
            if any(message.get("role") == "user" for message in delta_messages)
            else [{"role": "user", "content": SUMMARY_CONTINUATION_TEXT}]
        )
        continuation_cost, _ = estimate_prompt_tokens_chain(
            config.provider, config.model, continuation, None,
        )
        tail_budget = (
            input_budget
            - wrapper_cost
            - delta_cost
            - tools_cost
            - continuation_cost
            - budget.max_summary_tokens
        )
        if tail_budget <= 0:
            return PrefixCutResult(cut=None, reason="no_capacity")

        prior_summary_cost = 0
        if prior_summary:
            prior_summary_cost, _ = estimate_prompt_tokens_chain(
                config.provider,
                config.model,
                [{"role": "user", "content": prior_summary}],
                None,
            )
        prefix_capacity = (
            budget.input_budget - budget.fixed_overhead_tokens - prior_summary_cost
        )
        if check_prefix_capacity and prefix_capacity <= 0:
            return PrefixCutResult(cut=None, reason="no_capacity")

        # A positive session floor counts only replayable history and must
        # still leave a nonempty history prefix to summarize.
        first_cut = max(1 if session_compaction else 2, prefix_start + 1)
        if first_cut >= delta_start:
            return PrefixCutResult(cut=None, reason="no_legal_cut")
        legal = self.legal_cut_indices(raw, delta_start)
        # Messages before prefix_start are already summarized: they are
        # neither new prefix nor replayed tail, so they cost nothing here.
        costs = [0] * prefix_start + [
            estimate_message_tokens(message) for message in raw[prefix_start:delta_start]
        ]
        total_cost = sum(costs)
        if floor > 0 and total_cost <= floor:
            # The per-message sizing already proved the whole replayable
            # history fits the floor; do not re-tokenize it. Report the no-op
            # even when the floor itself exceeds the tail headroom, because
            # the distinguishing fact is that there is nothing to archive.
            return PrefixCutResult(cut=None, reason="below_floor", history_tokens=total_cost)
        if floor > tail_budget:
            return PrefixCutResult(cut=None, reason="no_legal_cut")
        # Zero-reserve probes only the oldest qualifying cuts. A reserve may
        # need a later cut, so it collects all of them cheaply and probes a
        # bounded subset in _select_reserve_cut.
        probe_limit = _SESSION_REPLAY_PROBE_LIMIT if session_compaction else 1
        candidates: deque[tuple[int, int]] = deque(maxlen=None if reserve else probe_limit)
        tail_cost = 0
        for index in range(delta_start - 1, first_cut - 1, -1):
            tail_cost += costs[index]
            if tail_cost > tail_budget:
                break
            if tail_cost >= floor and legal[index] and (
                not session_compaction
                or raw[index].get("role") == "user"
                or (floor > 0 and raw[index].get("role") == "assistant")
            ):
                # Walking backward leaves the oldest qualifying cuts at the front.
                candidates.appendleft((index, tail_cost))
        if not candidates:
            return PrefixCutResult(cut=None, reason="no_legal_cut")
        if reserve:
            ordered = list(candidates)
            if check_prefix_capacity:
                # Newer cuts compact larger prefixes, so capacity keeps a
                # leading run of the oldest-first candidates.
                ordered = [
                    item for item in ordered if total_cost - item[1] <= prefix_capacity
                ]
                if not ordered:
                    return PrefixCutResult(cut=None, reason="compactor_over_budget")
            return self._select_reserve_cut(
                config, raw, delta_start, ordered, wrapper, continuation,
                delta_messages, tool_definitions, budget.max_summary_tokens,
                input_budget, reserve, tail_budget, probe_limit,
            )
        rejected_probes = 0
        last_required = 0
        for cut, cut_tail_cost in candidates:
            if check_prefix_capacity and total_cost - cut_tail_cost > prefix_capacity:
                # A later cut would compact an even larger prefix.
                return PrefixCutResult(cut=None, reason="compactor_over_budget")
            tail = raw[cut:delta_start]
            if find_legal_message_start(tail) != 0:
                return PrefixCutResult(cut=None, reason="no_legal_cut")
            _probe, probe_cost = self.projected_replay_request(
                config, wrapper, tail, continuation, delta_messages, tool_definitions,
            )
            replay_cost = probe_cost + budget.max_summary_tokens
            if replay_cost <= input_budget:
                return PrefixCutResult(cut=cut)
            last_required = replay_cost
            rejected_probes += 1
        if rejected_probes:
            # The caller renders the estimate/budget diagnostics; the planner
            # stays silent so a session skip is not logged twice.
            return PrefixCutResult(
                cut=None, reason="replay_over_budget",
                rejected_probes=rejected_probes,
                last_required_tokens=last_required,
                input_budget_tokens=input_budget,
            )
        return PrefixCutResult(cut=None, reason="no_legal_cut")

    def _select_reserve_cut(
        self,
        config: ContextGovernanceConfig,
        raw: list[dict[str, Any]],
        delta_start: int,
        candidates: list[tuple[int, int]],
        wrapper: list[dict[str, Any]],
        continuation: list[dict[str, Any]],
        delta_messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]] | None,
        max_summary_tokens: int,
        input_budget: int,
        reserve: int,
        tail_budget: int,
        fallback_probes: int,
    ) -> PrefixCutResult:
        """Choose a cut for a positive reserve with a bounded number of probes.

        ``candidates`` lists qualifying ``(cut, tail_cost)`` pairs from oldest
        to newest, so tails get shorter. See :meth:`select_prefix_cut`.
        """
        headrooms: dict[int, int | None] = {}
        last_required = 0

        def probe(position: int) -> int | None:
            nonlocal last_required
            if position not in headrooms:
                tail = raw[candidates[position][0]:delta_start]
                if find_legal_message_start(tail) != 0:
                    # Never accept a tail that would not replay as is.
                    headrooms[position] = None
                else:
                    _probe, probe_cost = self.projected_replay_request(
                        config, wrapper, tail, continuation, delta_messages, tool_definitions,
                    )
                    last_required = probe_cost + max_summary_tokens
                    headrooms[position] = input_budget - last_required
            return headrooms[position]

        def meets(position: int) -> bool:
            headroom = probe(position)
            return headroom is not None and headroom >= reserve

        last = len(candidates) - 1
        # Additive guess: the oldest cut whose tail leaves the target free.
        guess = next(
            (
                position for position, (_cut, tail_cost) in enumerate(candidates)
                if tail_budget - tail_cost >= reserve
            ),
            last,
        )
        if meets(guess):
            low, high = 0, guess
        elif guess < last and meets(last):
            low, high = guess + 1, last
        else:
            low = high = None
        if high is not None:
            # Find the oldest cut that meets the target if headroom is
            # monotone. ``high`` always stays a validated cut.
            searches = 0
            while low < high and searches < _RESERVE_SEARCH_PROBE_LIMIT:
                middle = (low + high) // 2
                searches += 1
                if meets(middle):
                    high = middle
                else:
                    low = middle + 1
            return PrefixCutResult(
                cut=candidates[high][0],
                target_headroom_tokens=reserve,
                achieved_headroom_tokens=headrooms[high],
            )

        def best_fit() -> int | None:
            fitting = [
                position for position, headroom in headrooms.items()
                if headroom is not None and headroom >= 0
            ]
            # Most headroom; on a tie keep the older cut and its longer tail.
            return max(fitting, key=lambda p: (headrooms[p], -p), default=None)

        chosen = best_fit()
        if chosen is None:
            # A nonmonotone estimate may still fit an older cut. Retry the
            # cuts the zero-reserve policy probes, so a reserve never loses a
            # cut that policy would accept.
            for position in range(min(fallback_probes, len(candidates))):
                headroom = probe(position)
                if headroom is not None and headroom >= 0:
                    break
            chosen = best_fit()
        if chosen is not None:
            return PrefixCutResult(
                cut=candidates[chosen][0],
                target_headroom_tokens=reserve,
                achieved_headroom_tokens=headrooms[chosen],
            )
        rejected = sum(headroom is not None for headroom in headrooms.values())
        if rejected:
            return PrefixCutResult(
                cut=None, reason="replay_over_budget",
                rejected_probes=rejected,
                last_required_tokens=last_required,
                input_budget_tokens=input_budget,
            )
        return PrefixCutResult(cut=None, reason="no_legal_cut")

    def projected_replay_request(
        self,
        config: ContextGovernanceConfig,
        wrapper: list[dict[str, Any]],
        tail: list[dict[str, Any]],
        continuation: list[dict[str, Any]],
        delta: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Prepare and estimate the post-compaction replay request.

        One shared projection of the retained replay: the post-compaction
        prefix (*wrapper*), the verbatim protected *tail*, the resumption
        *continuation*, and the unsent *delta*. The foreground/session
        planning probes and the session staged replay-fit check size the same
        request through this single method, so a cut admitted by the planner
        and the staged checkpoint check can never disagree on what the next
        replay carries.
        """
        prepared = self.prepare_messages_for_model(config, [
            *wrapper,
            *tail,
            *continuation,
            *delta,
        ])
        cost, _ = estimate_prompt_tokens_chain(
            config.provider, config.model, prepared, tool_definitions,
        )
        return prepared, cost

    async def _compact_request_history(
        self,
        state: ModelRequestState,
        compaction: ContextCompactionState,
        messages: list[dict[str, Any]],
        pressure: tuple[int, str],
        *,
        tool_definitions: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Compact under context pressure, sharing the session prefix path.

        A selected cut runs the same machinery session compaction uses: the
        shared planner, the same model-facing prefix preparation, and the
        same shared prefix execution the session path calls (in production
        both routes bind ``Consolidator.summarize_selected_prefix``),
        including its compactor budget and staging rules. Only when prefix
        selection fails may the emergency method differ: summarizing the
        whole accepted history instead of a selected prefix, still through
        the same strict execution, so in-turn compaction never substitutes
        a raw checkpoint. A summarizer that produces no checkpoint is a
        summary/store/provider failure, not a budget condition, and never
        falls back silently.
        """
        measured, _source = pressure
        lifecycle = CompactionLifecycle(state.events, reason="context_pressure")
        await lifecycle.started()
        try:
            delta_messages = await self.prepare_in_background(
                compaction.delta_after_accepted, messages,
            )
            plan = await self.prepare_in_background(
                self._plan_prefix_cut, state, compaction, delta_messages,
                tool_definitions,
            )
            raw = compaction.raw_messages
            # Raw bounds, never len(accepted_messages): accepted history is the
            # model-facing request and diverges from raw after a compaction.
            summarized_end = compaction.raw_summarized_boundary
            accepted_end = compaction.raw_accepted_boundary
            cut = plan.cut
            if cut is not None and not summarized_end < cut <= accepted_end:
                raise RuntimeError(
                    f"prefix cut {cut} outside unsummarized accepted history "
                    f"[{summarized_end}, {accepted_end}]"
                )
            # raw[:summarized_end] is carried only by the active summary. The
            # compactor reads that carry from the prefix's instruction
            # messages, so stand its model-facing replacement in front of the
            # new evidence, as accepted history did, instead of raw text.
            carried_prefix = (
                await self.prepare_in_background(
                    self._summary_transcript,
                    compaction,
                    compaction.active_summary,
                    # Re-render the already-committed summary with its own
                    # checkpoint stamp, never a fresh one, so the compactor's
                    # prefix matches the rendering the checkpoint persists.
                    self._carried_summary_last_active(compaction),
                )
                if summarized_end > 0 and compaction.active_summary
                else []
            )
            if cut is None:
                # Prefix selection failed: the only case where the emergency
                # full-history summarization runs. The planner's stable reason
                # says why no prefix was viable.
                prefix_source = [*carried_prefix, *raw[summarized_end:accepted_end]]
                protected_tail: list[dict[str, Any]] = []
                logger.info(
                    "Context-pressure compaction {}: no viable prefix cut ({}); "
                    "summarizing the full accepted history",
                    lifecycle.compaction_id, plan.reason,
                )
            else:
                # The prior summary already carries raw[:summarized_end].
                prefix_source = [*carried_prefix, *raw[summarized_end:cut]]
                protected_tail = raw[cut:accepted_end]
            consolidation_prefix = await self.prepare_in_background(
                self.prepare_messages_for_model, state.config,
                prefix_source,
            )
            if (
                cut is None
                and compaction.active_summary
                and summarized_end > 0
                and not any(
                    message.get("role") not in {"system", "developer"}
                    for message in consolidation_prefix
                )
            ):
                # Everything accepted is already carried by the checkpoint
                # (e.g. after provider-native compaction): replay it as is.
                summary: str | None = compaction.active_summary
            else:
                summary = await compaction.consolidate_history(
                    await self.prepare_in_background(deepcopy, consolidation_prefix),
                    # The in-turn prefix already contains the active summary
                    # in its instructions, including when resuming a session.
                    # A separate carry would duplicate it in the first stage.
                    None,
                    compaction.compactor_input_budget,
                )
            if not summary:
                if cut is None and plan.reason in {"no_history", "no_capacity", "below_floor"}:
                    # Nothing was compactable: the request is genuinely over
                    # its budget.
                    raise ContextWindowExceededError(
                        session_key=state.config.session_key,
                        estimated_tokens=measured,
                        input_budget=self.input_budget(state.config),
                        source=_source,
                    )
                # A viable cut (or the emergency attempt) produced no
                # checkpoint: a summary/store/provider failure, reported as
                # such — never as a budget failure or a silent re-fallback.
                raise CompactionSummaryError(
                    session_key=state.config.session_key,
                    planner_reason=plan.reason,
                )

            compaction.active_summary = summary
            # One stable "last active" stamp for the replacement summary, passed
            # to both the in-turn system-prefix rendering and the checkpoint so
            # the rendered prompt, the checkpoint and the persisted replay carry
            # one value and the next turn's system prompt (and its prompt-cache
            # prefix) is byte-identical at the turn boundary.
            summary_last_active = datetime.now().astimezone()
            # Fresh user input defines the next task. Only ongoing work without
            # new user input needs a temporary instruction to resume after H is replaced.
            continuation = (
                []
                if any(message.get("role") == "user" for message in delta_messages)
                else [{"role": "user", "content": SUMMARY_CONTINUATION_TEXT}]
            )
            summary_transcript = await self.prepare_in_background(
                self._summary_transcript, compaction, summary, summary_last_active,
            )
            prepared = await self.prepare_in_background(
                self.prepare_messages_for_model, state.config,
                [
                    *summary_transcript,
                    *protected_tail,
                    *continuation,
                    *delta_messages,
                ],
            )
            prepared, replacements = await self.prepare_in_background(
                self._fit_pending_file_reads, state.config,
                prepared,
                delta_messages,
                tool_definitions=tool_definitions,
            )
            # Commit only after the complete request fits, on the owning loop.
            # Source files remain available for a narrower read. Previously
            # accepted results and all tool call/result pairs remain unchanged.
            for message in compaction.raw_messages[compaction.raw_accepted_boundary:]:
                if message.get("role") == "tool" and message.get("tool_call_id") in replacements:
                    message["content"] = replacements[message["tool_call_id"]]
            # Responses-style state is append-only. Replacing H with a
            # checkpoint requires a fresh request; a successful response may
            # establish a new provider-owned state at the rewritten boundary.
            state.conversation.replace_transcript(compaction.raw_messages)
            state.usage = None
            summarized_through = cut if cut is not None else accepted_end
            compaction.raw_summarized_boundary = summarized_through
            compaction.summary_checkpoint = SessionSummaryCheckpoint(
                summary=summary,
                transcript_boundary=summarized_through,
                last_active=summary_last_active,
                # Where the request-only continuation marker sat in this
                # compacted request: after the protected tail, before the
                # unsent delta, in model-facing replay units (the number of
                # tail messages the follow-up child replays — filtered empty
                # assistant turns and ``_command`` turns do not count). That is
                # the child's own raw tail length (``create_child`` copies the
                # model-facing history), so the anchor needs no coordinate
                # translation at copy time and the marker always lands before
                # the first delta message, never inside a tool pair. ``None``
                # when no marker was inserted (fresh user delta).
                continuation_boundary=replayed_tail_length(protected_tail) if continuation else None,
            )
        except (Exception, asyncio.CancelledError) as exc:
            await lifecycle.finished(
                "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
            )
            raise
        async def publish_success() -> None:
            if (sources := drain_system_sources()) is not None:
                await state.events.emit(sources)
            await lifecycle.finished("succeeded")

        await shield_and_drain(publish_success())
        return prepared

    async def prepare_request(
        self,
        state: ModelRequestState,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        transcript: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], ProviderCallContext | None]:
        """Prepare or compact and record the exact provider payload."""
        prepared = await self.prepare_in_background(
            self.prepare_messages_for_model, state.config, messages,
        )
        model_messages: list[dict[str, Any]] | None = prepared
        supplemental_messages: list[dict[str, Any]] | None = None
        request_context_tokens = None
        if transcript is not None:
            if tool_definitions is None:
                model_messages = None
                supplemental_messages = [prepared[-1]]
            request_context_tokens = await self.prepare_in_background(
                state.conversation.estimate_request_context_tokens, transcript,
                model_messages=model_messages,
                supplemental_messages=supplemental_messages,
                tool_definitions=tool_definitions,
            )
        usage_matches_messages = (
            state.messages is not None
            and prepared == state.messages
            and tool_definitions == state.tool_definitions
        )
        usage_prefixes_messages = (
            state.messages is not None
            and tool_definitions == state.tool_definitions
            and _request_extends_measured(state.messages, prepared)
        )
        pressure = await self.prepare_in_background(
            self.request_pressure, state.config,
            prepared,
            state.usage,
            usage_matches_messages=usage_matches_messages,
            usage_prefixes_messages=usage_prefixes_messages,
            tool_definitions=tool_definitions,
            request_context_tokens=request_context_tokens,
        )
        provider_context = (
            state.conversation.prepare_request(
                transcript,
                context_window_tokens=state.config.context_window_tokens,
                model_messages=model_messages,
                supplemental_messages=supplemental_messages,
            )
            if transcript is not None
            else state.conversation.independent_request_context(
                context_window_tokens=state.config.context_window_tokens,
            )
        )
        if pressure is not None:
            input_budget = self.input_budget(state.config)
            if (
                input_budget > 0
                and provider_context is not None
                and provider_context.conversation_state is not None
                and state.config.provider.supports_pre_request_compaction(state.config.model) is True
            ):
                # Keep the resumable state until its owner has compacted it. Inline
                # server compaction alone cannot make an oversized request safe.
                provider_context = replace(provider_context, compaction_input_budget=input_budget)
                logger.info(
                    "Request requires provider pre-request compaction for {}: tokens={} budget={} via {}",
                    state.config.session_key or "default", pressure[0], input_budget, pressure[1],
                )
            else:
                prepared = await self._compact_request_history(
                    state,
                    state.compaction,
                    messages,
                    pressure,
                    tool_definitions=tool_definitions,
                )
                provider_context = state.conversation.independent_request_context(
                    context_window_tokens=state.config.context_window_tokens,
                )
        if state.events.publish is not None:
            provider_context = replace(
                provider_context or ProviderCallContext(), events=state.events,
            )
        state.messages, state.tool_definitions = await self.prepare_in_background(
            self._request_snapshot, prepared, tool_definitions,
        )
        return prepared, provider_context

    @staticmethod
    def _request_snapshot(
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        return deepcopy(messages), deepcopy(tool_definitions)

    @staticmethod
    def input_budget(config: ContextGovernanceConfig) -> int:
        if not config.context_window_tokens:
            return 0

        provider_max_tokens = getattr(
            getattr(config.provider, "generation", None),
            "max_tokens",
            4096,
        )
        max_output = config.max_tokens if isinstance(config.max_tokens, int) else (
            provider_max_tokens if isinstance(provider_max_tokens, int) else 4096
        )
        budget = config.context_window_tokens - max_output - CONTEXT_SAFETY_BUFFER
        return budget if budget > 0 else 0

    @staticmethod
    def normalize_tool_result(
        config: ContextGovernanceConfig,
        tool_call_id: str,
        tool_name: str,
        result: Any,
    ) -> Any:
        result = ensure_nonempty_tool_result(tool_name, result)
        if tool_name in TOOL_RESULT_OFFLOAD_EXEMPT_TOOLS:
            return result

        def persist_text(text: str, call_id: str) -> str:
            content = maybe_persist_tool_result(
                config.workspace,
                config.session_key,
                call_id,
                text,
                max_chars=config.max_tool_result_chars,
            )
            # Persisted references must retain their complete paths.
            return truncate_text(content, config.max_tool_result_chars) if config.workspace is None else content

        original_result: object = result
        try:
            if isinstance(result, str):
                return persist_text(result, tool_call_id)
            if isinstance(result, list):
                result = cast(list[object], result)
                blocks: list[dict[str, Any]] = []
                for raw_block in result:
                    if not isinstance(raw_block, dict):
                        return result
                    block = cast(dict[str, Any], raw_block)
                    if not isinstance(block.get("type"), str):
                        return result
                    if block["type"] == "text" and not isinstance(block.get("text"), str):
                        return result
                    blocks.append(block)
                # Image redaction must not change how neighboring text is normalized.
                return [
                    {**block, "text": persist_text(block["text"], f"{tool_call_id}_text_{index}")}
                    if block["type"] == "text" else block
                    for index, block in enumerate(blocks)
                ]
        except Exception:
            logger.exception(
                "Tool result persist failed for {} in {}; using raw result",
                tool_call_id,
                config.session_key or "default",
            )
            return truncate_text(result, config.max_tool_result_chars) if isinstance(result, str) else original_result
        return result

    @staticmethod
    def strip_placeholder_assistant_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Remove assistant messages that are compaction placeholders.

        Messages like ``[Previous assistant message omitted.]`` carry no useful
        context for the model and can cause it to repeatedly attempt tool calls
        that previously failed, producing malformed responses in a loop.
        Consecutive same-role messages that result from removal are handled
        downstream by the provider's merge-consecutive logic. Only the
        model-facing copy is repaired; the persisted transcript is untouched
        (a copy is returned, or the same list object when nothing changes).
        """
        updated: list[dict[str, Any]] | None = None
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                if updated is not None:
                    updated.append(msg)
                continue
            content = msg.get("content", "")
            text = content if isinstance(content, str) else ""
            is_placeholder = text.strip() in PLACEHOLDER_TEXTS
            has_tool_calls = bool(msg.get("tool_calls"))
            if is_placeholder and not has_tool_calls:
                if updated is None:
                    updated = list(messages[:idx])
                logger.debug(
                    "Stripping placeholder assistant message from history: {!r}",
                    text[:60],
                )
                continue
            if updated is not None:
                updated.append(msg)
        if updated is None:
            return messages
        return updated

    @staticmethod
    def strip_malformed_tool_calls(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Drop persisted assistant tool_calls whose name is missing/non-string.

        A degenerate tool call (``name=None`` or ``""``) that slipped into the
        saved history before this guard existed gets replayed on every turn and
        makes upstream APIs reject the whole request
        (``messages.content.N.tool_use.name: Input should be a valid string``),
        permanently wedging the session. Removing the bad call here lets the
        existing orphan-result cleanup drop its now-dangling tool result, so a
        polluted session self-heals on its next turn. The persisted transcript
        is left untouched; only the model-facing copy is repaired (a copy is
        returned, or the same list object when nothing changes).
        """
        updated: list[dict[str, Any]] | None = None
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                if updated is not None:
                    updated.append(msg)
                continue
            calls = msg.get("tool_calls")
            if not calls:
                if updated is not None:
                    updated.append(msg)
                continue
            kept = [tc for tc in cast(list[Any], calls) if _tool_call_name_is_valid(tc)]
            if len(kept) == len(calls):
                if updated is not None:
                    updated.append(msg)
                continue
            if updated is None:
                updated = [dict(m) for m in messages[:idx]]
            logger.warning(
                "Stripping {} malformed tool_call(s) with missing/non-string "
                "name from assistant history before request",
                len(calls) - len(kept),
            )
            repaired = dict(msg)
            if kept:
                repaired["tool_calls"] = kept
            else:
                repaired.pop("tool_calls", None)
            # An assistant turn with neither content nor any valid tool call is
            # itself invalid upstream; drop it entirely in that case.
            has_content = bool(repaired.get("content"))
            if not kept and not has_content:
                continue
            updated.append(repaired)

        if updated is None:
            return messages
        return updated

    @staticmethod
    def drop_orphan_tool_results(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Drop invalid tool results before history is sent back to providers."""
        declared: set[str] = set()
        fulfilled: set[str] = set()
        updated: list[dict[str, Any]] | None = None
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "assistant":
                for tc in cast(list[Any], msg.get("tool_calls") or []):
                    if isinstance(tc, dict):
                        tool_call = cast(dict[str, Any], tc)
                        if tool_call.get("id"):
                            declared.add(str(tool_call["id"]))
            if role == "tool":
                tid = msg.get("tool_call_id")
                tid_str = str(tid) if tid else ""
                if not tid_str or tid_str not in declared or tid_str in fulfilled:
                    if updated is None:
                        updated = [dict(m) for m in messages[:idx]]
                    continue
                fulfilled.add(tid_str)
            if updated is not None:
                updated.append(dict(msg))

        if updated is None:
            return messages
        return updated

    @staticmethod
    def backfill_missing_tool_results(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Insert synthetic error results for assistant tool_calls with missing tool outputs."""
        declared: list[tuple[int, str, str]] = []
        fulfilled: set[str] = set()
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "assistant":
                for tc in cast(list[Any], msg.get("tool_calls") or []):
                    if isinstance(tc, dict):
                        name = ""
                        tool_call = cast(dict[str, Any], tc)
                        if tool_call.get("id"):
                            func = tool_call.get("function")
                            if isinstance(func, dict):
                                func_data = cast(dict[str, Any], func)
                                raw_name = func_data.get("name", "")
                                name = raw_name if isinstance(raw_name, str) else str(raw_name)
                            declared.append((idx, str(tool_call["id"]), name))
            elif role == "tool":
                tid = msg.get("tool_call_id")
                if tid:
                    fulfilled.add(str(tid))

        missing = [(ai, cid, name) for ai, cid, name in declared if cid not in fulfilled]
        if not missing:
            return messages

        updated = list(messages)
        offset = 0
        for assistant_idx, call_id, name in missing:
            insert_at = assistant_idx + 1 + offset
            while insert_at < len(updated) and updated[insert_at].get("role") == "tool":
                insert_at += 1
            updated.insert(insert_at, {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": BACKFILL_CONTENT,
            })
            offset += 1
        return updated

    def apply_tool_result_budget(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        updated = messages
        for idx, message in enumerate(messages):
            if message.get("role") != "tool":
                continue
            normalized = self.normalize_tool_result(
                config,
                str(message.get("tool_call_id") or f"tool_{idx}"),
                str(message.get("name") or "tool"),
                message.get("content"),
            )
            if normalized != message.get("content"):
                if updated is messages:
                    updated = [dict(m) for m in messages]
                updated[idx]["content"] = normalized
        return updated
