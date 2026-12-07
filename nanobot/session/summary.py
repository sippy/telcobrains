from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypedDict, cast

from nanobot.session.history_visibility import HIDDEN_HISTORY_META

SUMMARY_CONTINUATION_TEXT = (
    "Continue the active task from the working-memory checkpoint above."
)

# Hidden-meta kind for the request-projected in-turn continuation marker that a
# managed follow-up re-inserts into its provider-facing prefix. It is kept
# distinct from the durable archive-boundary checkpoint (``HIDDEN_HISTORY_META
# is True``) so the two never conflate, and it never rides a normal user ingress.
CONTINUATION_MARKER_KIND = "summary_continuation_marker"

ARCHIVED_CONTEXT_HEADING = "[Archived Context Summary]"


def render_archived_context_block(summary: str) -> str:
    """The checkpoint block a saved summary renders into a system prompt.

    One shared rendering for every standalone-runner checkpoint, so the
    in-turn pressure-compaction transcript and a follow-up child's inherited
    summary produce byte-identical system blocks at the same prompt position
    (the provider's prompt-cache prefix).
    """
    return (
        f"{ARCHIVED_CONTEXT_HEADING}\n\n"
        f"Previous conversation summary:\n"
        f"{summary}"
    )


def append_archived_context_to_system(system_content: str, summary: str) -> str:
    """Render a saved summary at the system-block position (warm placement)."""
    return f"{system_content}\n\n---\n\n{render_archived_context_block(summary)}"

def is_summary_checkpoint(message: Mapping[str, Any]) -> bool:
    """Identify the durable boundary of a replacement summary.

    Only the archive-boundary checkpoint (``HIDDEN_HISTORY_META is True``)
    matches. The request-projected continuation marker carries a typed kind and
    is identified by :func:`is_continuation_marker` instead, so the two stay
    distinct even though both render :data:`SUMMARY_CONTINUATION_TEXT`.
    """
    marker: object = message.get(HIDDEN_HISTORY_META)
    return marker is True and message.get("content") == SUMMARY_CONTINUATION_TEXT


def is_continuation_marker(message: Mapping[str, Any]) -> bool:
    """Identify the request-projected in-turn continuation marker.

    A managed follow-up projects this marker into its provider-facing prefix
    at the typed checkpoint's anchor position. The runner's save semantics
    persist it as a hidden tombstone (the transcript is saved verbatim and
    offers no request-only injection channel for an in-history position). The
    tombstone replays verbatim in the model-facing history — it is part of
    the source's warm provider prefix — but is hidden from the public
    (user-visible) view, and it is never a normal user ingress.
    ``Session.continuation_marker_insert_index`` applies this predicate at the
    exact anchor offset so a later projection at the same anchor replays the
    tombstone instead of inserting a second marker.
    """
    meta: object = message.get(HIDDEN_HISTORY_META)
    if not isinstance(meta, Mapping):
        return False
    kind: object = cast(Mapping[str, object], meta).get("kind")
    return kind == CONTINUATION_MARKER_KIND and message.get("content") == SUMMARY_CONTINUATION_TEXT


def continuation_marker_message() -> dict[str, Any]:
    """Build the canonical request-projected continuation marker message."""
    return {
        "role": "user",
        "content": SUMMARY_CONTINUATION_TEXT,
        HIDDEN_HISTORY_META: {"kind": CONTINUATION_MARKER_KIND},
    }


def is_empty_assistant_message(message: Mapping[str, Any]) -> bool:
    """Identify a blank assistant turn with no tool activity.

    The same turn ``Session`` drops from the model-facing replay. Replay
    coordinates are counted with it absent, while the provider renders it as a
    stub on the wire — so an in-turn anchor expressed in replay units must not
    count it.
    """
    content = message.get("content", "")
    return (
        message.get("role") == "assistant"
        and isinstance(content, str)
        and not content.strip()
        and not any(key in message for key in ("tool_calls", "reasoning_content", "thinking_blocks"))
    )


def replayed_tail_length(protected_tail: Sequence[Mapping[str, Any]]) -> int:
    """The in-turn continuation anchor in model-facing replay units.

    The number of protected-tail messages that replay into the follow-up
    child's model-facing history — the same skip rules ``Session.get_history``
    applies to the copied tail (``_command`` turns, archive-boundary
    checkpoints, empty assistant turns; a persisted tombstone replays, so it
    counts). The follow-up child's raw transcript is exactly that replayed tail
    followed by the unsent delta (``create_child`` deepcopies the model-facing
    history), so this count is the child's own tail length: one canonical unit
    from checkpoint through chained copies, with no coordinate translation at
    copy time and the marker always landing before the first delta message.
    """
    return sum(
        1
        for message in protected_tail
        if not (
            message.get("_command")
            or is_summary_checkpoint(message)
            or is_empty_assistant_message(message)
        )
    )


class SessionSummary(TypedDict):
    text: str
    last_active: str
    # Number of protected-tail messages that replay into the follow-up child's
    # model-facing history (the canonical replay unit; see
    # :func:`replayed_tail_length`). It equals the child's raw tail length
    # because ``create_child`` copies the model-facing history verbatim — the
    # marker slot is the first message after it, never inside a tool pair.
    # ``None`` when the compacted request carried no marker (fresh user delta,
    # provider-native compaction, or legacy).
    continuation_boundary: int | None


@dataclass(frozen=True, slots=True)
class SessionSummaryCheckpoint:
    """A replacement summary and the raw transcript boundary it covers.

    ``last_active`` is the single stable stamp shared by the in-turn summary
    rendering and the persisted checkpoint, so the system prompt (and its
    prompt-cache prefix) is byte-identical across the turn boundary. ``None``
    lets the persisting route fall back to the session's updated time.
    """

    summary: str
    transcript_boundary: int
    last_active: datetime | None = None
    # In-turn continuation anchor in model-facing replay units (see
    # :func:`replayed_tail_length`): the number of protected-tail messages the
    # follow-up child replays before the unsent delta. Persisted atomically
    # with the owning checkpoint so a managed follow-up projects the marker at
    # the original position (``Session.continuation_marker_insert_index``)
    # unless a tombstone already occupies the slot. ``None`` when the request
    # carried no marker.
    continuation_boundary: int | None = None


@dataclass(frozen=True, slots=True)
class CompactorInputBudget:
    """The history consolidator's actual input capacity for a transcript prefix.

    ``input_budget`` is the compactor's context window minus its reserved
    output (mirroring ``Consolidator.summarize_transcript``). ``fixed_overhead_tokens``
    covers the summarization prompt and the tool definitions offered to the
    compactor. ``max_summary_tokens`` caps the summary the compactor can emit;
    the foreground reserves it when checking headroom for a retained tail.
    """

    input_budget: int
    fixed_overhead_tokens: int
    max_summary_tokens: int


def session_summary_from_metadata(
    metadata: Mapping[str, object] | None,
    *,
    fallback_last_active: datetime,
) -> SessionSummary | None:
    raw: object = metadata.get("_last_summary") if metadata is not None else None
    if not isinstance(raw, Mapping):
        return None
    summary_data = cast(Mapping[str, object], raw)
    text = summary_data.get("text")
    if not isinstance(text, str) or not text:
        return None
    raw_last_active = summary_data.get("last_active")
    if isinstance(raw_last_active, str):
        try:
            datetime.fromisoformat(raw_last_active)
            last_active = raw_last_active
        except ValueError:
            last_active = fallback_last_active.isoformat()
    else:
        last_active = fallback_last_active.isoformat()
    raw_boundary = summary_data.get("continuation_boundary")
    if isinstance(raw_boundary, bool) or not isinstance(raw_boundary, int) or raw_boundary < 0:
        continuation_boundary: int | None = None
    else:
        continuation_boundary = raw_boundary
    return {
        "text": text,
        "last_active": last_active,
        "continuation_boundary": continuation_boundary,
    }
