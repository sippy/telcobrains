from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, TypedDict, TypeVar, cast
from uuid import uuid4

from nanobot.providers.base import ProviderConversationState
from nanobot.runtime_context import (
    RUNTIME_CONTEXT_HISTORY_META,
    public_history_message,
)
from nanobot.session.display_history import HistoryFact, HistoryReader
from nanobot.session.history_visibility import HIDDEN_HISTORY_META, is_hidden_history_message
from nanobot.session.image_attachments import replay_user_image_blocks
from nanobot.session.location import SessionLocation
from nanobot.session.message_content import message_text, text_history_blocks
from nanobot.session.summary import (
    CONTINUATION_MARKER_KIND,
    SUMMARY_CONTINUATION_TEXT,
    is_continuation_marker,
    is_empty_assistant_message,
    is_summary_checkpoint,
    session_summary_from_metadata,
)
from nanobot.session.types import PARENT_SESSION_KEY, SESSION_TYPE_KEY, SessionTypes
from nanobot.utils.helpers import (
    estimate_message_tokens,
    find_legal_message_start,
    recent_message_start_index,
    strip_think,
)
from nanobot.utils.subagent_channel_display import scrub_subagent_announce_body

if TYPE_CHECKING:
    from nanobot.session.state import SessionState

_T = TypeVar("_T")
SESSION_CACHE_MAX_SIZE = 128
_SESSION_PREVIEW_MAX_CHARS = 120
_FORK_VOLATILE_METADATA_KEYS = {
    "_stopped_at_iteration_limit",
    PARENT_SESSION_KEY,
    SESSION_TYPE_KEY,
    "pending_user_turn",
    "pending_user_followups",
    "runtime_checkpoint",
    "session_handle",
    "webui_recovery",
    "title",
    "title_user_edited",
}


def _text_preview(content: object) -> str:
    text = re.sub(r"\s+", " ", message_text(content)).strip()
    if len(text) > _SESSION_PREVIEW_MAX_CHARS:
        text = text[: _SESSION_PREVIEW_MAX_CHARS - 1].rstrip() + "…"
    return text


def message_preview_text(message: dict[str, Any]) -> str:
    """Session list preview text; subagent inject blobs are shortened for display."""
    message = public_history_message(message)
    content = cast(object, message.get("content"))
    if message.get("injected_event") == "subagent_result" and isinstance(content, str):
        content = scrub_subagent_announce_body(content)
    return _text_preview(content)


def metadata_title(metadata: object) -> str:
    if not isinstance(metadata, dict):
        return ""
    metadata_data = cast(dict[object, object], metadata)
    title = metadata_data.get("title")
    if not isinstance(title, str):
        return ""
    if metadata_data.get("title_user_edited") is True:
        return title
    return strip_think(title)


@dataclass(frozen=True)
class SessionPolicy:
    """Runtime rules that do not belong in durable session data."""

    persist: bool = True
    log_content: bool = True
    disabled_tools: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SessionIdentity:
    """Cached generation and immutable runtime policy for one session."""

    generation: str
    policy: SessionPolicy


@dataclass(frozen=True, slots=True)
class ContinuationMarkerProjection:
    """Outcome of projecting the in-turn continuation marker at a typed anchor.

    ``insert_at`` is the model-facing ``get_history()`` position where the
    canonical marker should be inserted, or ``None`` when no insertion happens.
    ``replayed`` distinguishes the valid no-insertion outcome — a typed
    tombstone already occupies the anchor slot and replays verbatim as part of
    the warm provider prefix — from an invalid anchor (malformed, out of range,
    or dropped by the replay start), where no marker is projected at all.
    """

    insert_at: int | None
    replayed: bool = False


@dataclass
class Session:
    """Message history, runtime state, and metadata for one agent session."""

    key: str  # namespace:identity
    messages: list[dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Keep the legacy storage name while persisted sessions and SDK callers migrate.
    last_consolidated: int = 0
    provider_state: ProviderConversationState | None = field(default=None, repr=False)
    policy: SessionPolicy = field(default_factory=SessionPolicy, repr=False, compare=False)

    # Owner-private committed snapshot. Never mutate or expose its records as draft data.
    _baseline: Session | None = field(default=None, repr=False, compare=False)
    # Explicit draft command, committed with history against the latest owner journal.
    consumed_followup_ids: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)
    persisted: bool = field(default=False, repr=False, compare=False)
    revision: int = field(default=0, repr=False, compare=False)
    generation: str = field(default_factory=lambda: uuid4().hex, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.metadata), dict):
            self.metadata = {}
        if not isinstance(cast(object, self.provider_state), ProviderConversationState):
            self.provider_state = None
        # An out-of-range offset (corrupt metadata) would hide all history; reset it.
        last_consolidated = cast(object, self.last_consolidated)
        if (
            isinstance(last_consolidated, bool)
            or not isinstance(last_consolidated, int)
            or not 0 <= last_consolidated <= len(self.messages)
        ):
            self.last_consolidated = 0

    @property
    def last_archived(self) -> int:
        """End of the latest committed Memory checkpoint."""
        return self.last_consolidated

    @last_archived.setter
    def last_archived(self, value: int) -> None:
        self.last_consolidated = value

    def add_message(self, role: str, content: str | list[_T], **kwargs: Any) -> None:
        """Add a message to the session."""
        msg = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            **kwargs
        }
        self.messages.append(msg)
        self.updated_at = datetime.now()

    def commit_summary_checkpoint(
        self,
        summary: str,
        *,
        insert_at: int | None = None,
        last_active: datetime | None = None,
        continuation_boundary: int | None = None,
    ) -> None:
        """Replace replay before a hidden boundary while preserving the transcript.

        ``last_active`` is the durable stamp carried by the summary
        checkpoint (shared with the in-turn summary rendering); it falls back
        to the session's updated time. ``continuation_boundary`` is the
        in-turn continuation anchor in model-facing replay units (see
        ``replayed_tail_length``): the number of protected-tail messages the
        follow-up child replays before the unsent delta — the child's own raw
        tail length, so no coordinate translation happens at copy time.
        ``None`` when the request carried no marker. It is persisted atomically
        with the checkpoint so a managed follow-up can project the marker at
        the original boundary (``Session.continuation_marker_insert_index``),
        replaying a persisted tombstone instead of inserting a second one.
        """
        # The summary is LLM-generated from the turn context, which may include a
        # lease key: redact tracked values before it becomes durable.
        from nanobot.secrets.scrub import scrub_durable

        summary = scrub_durable(summary)
        boundary = len(self.messages) if insert_at is None else insert_at
        self.messages.insert(boundary, {
            "role": "user",
            "content": SUMMARY_CONTINUATION_TEXT,
            HIDDEN_HISTORY_META: True,
            "timestamp": datetime.now().isoformat(),
        })
        self.metadata["_last_summary"] = {
            "text": summary,
            "last_active": (last_active or self.updated_at).isoformat(),
            "continuation_boundary": continuation_boundary,
        }
        self.last_archived = boundary

    def get_history(
        self,
        max_messages: int = 0,
        *,
        max_tokens: int = 0,
        extend_to_user: bool = False,
        include_runtime_context: bool = True,
    ) -> list[dict[str, Any]]:
        """Return recent replayable messages for LLM input.

        A committed summary checkpoint replaces its old prefix with the stored
        summary and resumes replay after its hidden boundary marker. The marker
        is not a user request and must not resume an old task on the next turn.
        A positive ``max_messages`` applies an additional caller-owned count limit.
        """
        return self._history(
            max_messages, max_tokens=max_tokens, extend_to_user=extend_to_user,
            view="model" if include_runtime_context else "public",
        )

    def get_text_history(
        self, *, max_tokens: int = 0, include_runtime_context: bool = True,
    ) -> list[dict[str, Any]]:
        """Return the replayable context for archives and estimates without loading images."""
        return self._history(max_tokens=max_tokens, view="text" if include_runtime_context else "public")

    def message_index_at_history_position(self, position: int) -> int | None:
        """Raw index of the message at position *position* of ``get_history()``.

        The scan applies the same trims and skips as the model-facing history
        (the shared replay-start decision — first-user alignment, or the
        head anchor of an inherited summary boundary — plus legal tool-pair
        start, command and summary-checkpoint messages, empty assistant turns),
        so a position in the model-facing transcript maps to the exact
        persisted message that produced it. Valid for the default
        ``get_history()`` call (no ``max_messages`` / ``max_tokens`` trimming);
        returns None when the position falls outside the replayable tail.
        """
        if position < 0:
            return None
        replayable = self.messages[self.last_archived:]
        # Always the full replayable tail: the shared decision anchors an
        # inherited summary boundary at its head, matching get_history().
        start = self._replay_start(replayable, full_tail=True)
        seen = 0
        for offset, message in enumerate(replayable[start:], start=start):
            if (
                message.get("_command")
                or is_summary_checkpoint(message)
                or self._is_empty_assistant(message)
            ):
                continue
            if seen == position:
                return self.last_archived + offset
            seen += 1
        return None

    def continuation_marker_insert_index(
        self, continuation_boundary: int,
    ) -> "ContinuationMarkerProjection":
        """Project the in-turn continuation marker at the checkpoint's typed anchor.

        ``continuation_boundary`` is the canonical replay-unit anchor
        (``replayed_tail_length`` of the protected tail): the number of tail
        messages the follow-up child replays before the unsent delta. A follow-up
        child's raw transcript is exactly that replayed tail (``create_child``
        deepcopies the model-facing history) followed by the delta, so the anchor
        is the child's own tail length and the slot — the first message after it
        — is the delta's head, never a position inside a tool call/result pair.
        The anchor is invariant across chained copies (each copy is the same
        model view) and is recomputed in the same unit by any in-turn
        re-compaction, so no coordinate translation happens at copy time.

        A compacted session keeps a leading hidden checkpoint entry at index 0;
        the tail begins after it. The returned index is the model-facing
        ``get_history()`` position (shared replay-start and skip rules), so the
        marker lands exactly where the warm request carried it.
        """
        if (
            not isinstance(continuation_boundary, int)
            or isinstance(continuation_boundary, bool)
            or continuation_boundary < 0
        ):
            return ContinuationMarkerProjection(insert_at=None)
        replayable = self.messages[self.last_archived:]
        if not replayable:
            return ContinuationMarkerProjection(insert_at=None)
        # The protected tail begins after the leading hidden checkpoint entry
        # when the session was itself compacted; a fresh follow-up child has no
        # such entry and the tail starts at index 0.
        tail_start = 1 if is_summary_checkpoint(replayable[0]) else 0
        tail_end = tail_start + continuation_boundary
        if tail_end > len(replayable):
            return ContinuationMarkerProjection(insert_at=None)
        start = self._replay_start(replayable, full_tail=True)
        if start > tail_end:
            return ContinuationMarkerProjection(insert_at=None)
        # A tombstone replayed from an earlier follow-up already occupies the
        # anchor slot (the first message after the protected tail). That is a
        # valid no-insertion outcome — the persisted marker replays verbatim as
        # part of the warm provider prefix — and it is reported as ``replayed``
        # rather than conflated with an invalid anchor below.
        if tail_end < len(replayable) and is_continuation_marker(replayable[tail_end]):
            return ContinuationMarkerProjection(insert_at=None, replayed=True)
        # Model-facing position: replayed messages from the replay start through
        # the protected tail (the shared skip rules; the tombstone replays).
        seen = 0
        for offset in range(start, tail_end):
            message = replayable[offset]
            if (
                message.get("_command")
                or is_summary_checkpoint(message)
                or self._is_empty_assistant(message)
            ):
                continue
            seen += 1
        return ContinuationMarkerProjection(insert_at=seen)

    @staticmethod
    def _replay_start_index(messages: list[dict[str, Any]]) -> int:
        # Align before filtering the hidden checkpoint user marker: it anchors
        # an assistant-leading tail at the committed raw boundary. Preserve a
        # proactive delivery immediately before the first user turn as well.
        start = 0
        for i, message in enumerate(messages):
            if message.get("role") == "user":
                start = i - 1 if i > 0 and messages[i - 1].get("_channel_delivery") else i
                break
        return start + find_legal_message_start(messages[start:])

    def _inherited_replay_boundary(self) -> bool:
        """Whether the full replayable tail starts at an inherited summary boundary.

        A follow-up child inherits its source task's committed summary as
        typed metadata without the source's hidden checkpoint marker. Its full
        tail is anchored at the head exactly as the marker anchors the source
        session's tail: the inherited summary already carries the archived
        context, so the retained leading assistant turns replay verbatim.
        Ordinary sessions (no inherited summary) and slices that begin
        mid-tail keep the legacy first-user alignment.
        """
        replayable = self.messages[self.last_archived:]
        if not replayable or is_summary_checkpoint(replayable[0]):
            return False
        return session_summary_from_metadata(
            self.metadata, fallback_last_active=self.updated_at,
        ) is not None

    def _replay_start(self, sliced: list[dict[str, Any]], *, full_tail: bool) -> int:
        """Shared replay-start decision for history views and position mapping.

        An inherited summary boundary anchors the full tail at its head
        (verbatim replay); everything else — ordinary sessions, checkpointed
        tails, and mid-tail slices — aligns to the first user turn as before.
        """
        if full_tail and self._inherited_replay_boundary():
            return find_legal_message_start(sliced)
        return self._replay_start_index(sliced)

    @staticmethod
    def _is_empty_assistant(message: dict[str, Any]) -> bool:
        # One shared predicate with the replay-unit anchor (summary.py): the
        # same turn is dropped from replay in both places.
        return is_empty_assistant_message(message)

    def _history(
        self, max_messages: int = 0, *, max_tokens: int = 0, extend_to_user: bool = False,
        view: Literal["model", "text", "public"],
    ) -> list[dict[str, Any]]:
        include_runtime_context = view != "public"
        replayable = self.messages[self.last_archived:]
        if max_messages <= 0:
            start_idx = 0
        else:
            start_idx = recent_message_start_index(
                replayable,
                max_messages,
                extend_to_user=extend_to_user,
            )
        sliced = replayable[start_idx:]

        # Shared replay-start decision (also used by
        # message_index_at_history_position): a follow-up child inherits its
        # source's committed summary as typed metadata without the source's
        # hidden checkpoint marker, so its full tail is anchored at the head
        # exactly as the marker anchors it in the source session. Mid-tail
        # slices (max_messages) keep the legacy alignment.
        inherited_boundary = start_idx == 0 and self._inherited_replay_boundary()
        start = self._replay_start(sliced, full_tail=start_idx == 0)
        if start:
            sliced = sliced[start:]

        out: list[dict[str, Any]] = []
        for message in sliced:
            # The persisted continuation-marker tombstone replays verbatim in
            # the model- and text-facing views — it is part of the source's
            # warm provider prefix and must stay in the model-facing history so
            # chained follow-ups match byte-for-byte — but it is hidden from
            # the public (user-visible) view, where no hidden marker may show.
            if (
                message.get("_command")
                or is_summary_checkpoint(message)
                or (view == "public" and is_continuation_marker(message))
            ):
                continue
            has_persisted_runtime_context = isinstance(
                message.get(RUNTIME_CONTEXT_HISTORY_META),
                dict,
            )
            if not include_runtime_context:
                message = public_history_message(message)
            if self._is_empty_assistant(message):
                continue
            content = message.get("content", "")
            role = message.get("role")
            if role == "user" and view != "model" and isinstance(content, list):
                content = text_history_blocks(cast(list[object], content))
            cli_apps = cast(object, message.get("cli_apps"))
            if (
                include_runtime_context
                and not has_persisted_runtime_context
                and role == "user"
                and isinstance(cli_apps, list)
                and cli_apps
                and isinstance(content, str)
            ):
                cli_lines: list[str] = []
                for item in cast(list[object], cli_apps[:8]):
                    if not isinstance(item, dict):
                        continue
                    item_data = cast(dict[object, object], item)
                    name = str(item_data.get("name") or "").strip().lower()
                    if not name:
                        continue
                    entry_point = (
                        str(item_data.get("entry_point") or "unknown").strip() or "unknown"
                    )
                    cli_lines.append(
                        f"[CLI App Attachment: @{name}; tool=run_cli_app; entry_point={entry_point}; "
                        f"skill=skills/cli-app-{name}/SKILL.md]"
                    )
                if cli_lines:
                    breadcrumbs = "\n".join(cli_lines)
                    content = f"{content}\n{breadcrumbs}" if content else breadcrumbs
            entry: dict[str, Any] = {"role": message["role"], "content": content}
            if include_runtime_context and "input_id" in message and not is_hidden_history_message(message):
                entry["_meta"] = {"input_id": message["input_id"]}
            marker = message.get(HIDDEN_HISTORY_META)
            if include_runtime_context and isinstance(marker, dict) and cast(dict[str, Any], marker).get("kind") == "internal_continuation":
                # Attribution must distinguish persisted continuations from no-ID automation inputs.
                entry[HIDDEN_HISTORY_META] = {"kind": "internal_continuation"}
            elif include_runtime_context and is_continuation_marker(message):
                # Keep the typed identity of a persisted continuation-marker
                # tombstone across the model-facing view: follow-up children
                # copy it verbatim (create_child deepcopies get_history()), and
                # the typed presence check at the anchor slot deduplicates a
                # second insertion against it. The provider's request sanitizer
                # strips the internal key, so the wire payload is the bare
                # user message, byte-identical to the warm request's marker.
                entry[HIDDEN_HISTORY_META] = {"kind": CONTINUATION_MARKER_KIND}
            for key in ("tool_calls", "tool_call_id", "name", "reasoning_content", "thinking_blocks"):
                if key in message:
                    entry[key] = message[key]
            out.append(entry)

        if max_tokens > 0 and out:
            kept: list[dict[str, Any]] = []
            used = 0
            for message in reversed(out):
                tokens = estimate_message_tokens(message)
                if kept and used + tokens > max_tokens:
                    break
                kept.append(message)
                used += tokens
            kept.reverse()

            # Keep history aligned to the first visible user turn, except for a
            # deliberately assistant-leading verbatim tail: its checkpoint
            # marker (or inherited summary boundary) already carries the
            # archived context, so dropping the retained leading assistant
            # turns would lose replayed messages.
            assistant_tail = (
                is_summary_checkpoint(replayable[0]) or inherited_boundary
            ) and out[0]["role"] == "assistant"
            if not assistant_tail:
                first_user = next((i for i, m in enumerate(kept) if m.get("role") == "user"), None)
                if first_user is not None:
                    kept = kept[first_user:]
                else:
                    # Tight token budgets can otherwise leave assistant-only
                    # tails. If a user turn exists in the unsliced output,
                    # recover the nearest one even if it slightly exceeds the
                    # token budget.
                    recovered_user = next(
                        (i for i in range(len(out) - 1, -1, -1) if out[i].get("role") == "user"),
                        None,
                    )
                    if recovered_user is not None:
                        kept = out[recovered_user:]

            # And keep a legal tool-call boundary at the front.
            start = find_legal_message_start(kept)
            if start:
                kept = kept[start:]
            out = kept
        if view == "model":
            for entry in out:
                content = entry["content"]
                if entry["role"] == "user" and isinstance(content, list):
                    entry["content"] = replay_user_image_blocks(cast(list[object], content))
        return out

    def clear(self) -> None:
        """Clear all messages and reset session to initial state."""
        self.messages = []
        self.last_archived = 0
        self.provider_state = None
        self.updated_at = datetime.now()
        self.metadata.pop("_last_summary", None)
        self.metadata.pop("_stopped_at_iteration_limit", None)

class SessionPayload(TypedDict):
    key: str
    created_at: str | None
    updated_at: str | None
    metadata: dict[str, Any]
    messages: list[dict[str, Any]]


class SessionMetadataPayload(TypedDict):
    key: str
    created_at: str | None
    updated_at: str | None
    metadata: dict[str, Any]


class SessionHistoryPayload(SessionMetadataPayload):
    generation: str


class SessionInfo(TypedDict):
    key: str
    created_at: str
    updated_at: str
    title: str
    preview: str
    path: str


def fork_session(
    source: Session, target_key: str, before_user_index: int,
    *, exclude_metadata: frozenset[str] = frozenset(),
) -> Session | None:
    """Build a portable fork ending before the requested visible user message."""
    if before_user_index < 0:
        return None
    copied: list[dict[str, Any]] = []
    user_index = 0
    found_target = False
    for message in source.messages:
        if message.get("role") == "user" and not is_hidden_history_message(message):
            if user_index == before_user_index:
                found_target = True
                break
            user_index += 1
        copied.append(public_history_message(message))
    if user_index == before_user_index:
        found_target = True
    if not found_target:
        return None

    metadata = deepcopy(source.metadata)
    for key in _FORK_VOLATILE_METADATA_KEYS | exclude_metadata:
        metadata.pop(key, None)

    last_consolidated = min(source.last_archived, len(copied))
    if source.last_archived > len(copied):
        metadata.pop("_last_summary", None)
        last_consolidated = 0

    now = datetime.now()
    target = Session(
        key=target_key,
        messages=copied,
        created_at=now,
        updated_at=now,
        metadata=metadata,
        last_consolidated=last_consolidated,
    )
    return target


class SessionManager:
    """Locate session storage and expose synchronous administrative operations."""

    def __init__(
        self,
        workspace: Path,
        *,
        sessions_root: Path | None = None,
    ):
        from nanobot.session.sqlite_store import SqliteSessionStore

        self.workspace = workspace
        self.location = SessionLocation(workspace, sessions_root=sessions_root)
        self.sessions_dir = self.location.sessions_dir
        self._store = SqliteSessionStore(self.sessions_dir)
        self._store.initialize(workspace)
        self._delete_observer: Callable[[str], None] | None = None
        self.types = SessionTypes()
        self._generation_exclusions: set[str] = set()
        self._state: SessionState | None = None

    def exclude_generation_metadata(self, keys: frozenset[str]) -> None:
        """Register feature metadata that cannot cross a fork or reset."""
        self._generation_exclusions.update(keys)

    @property
    def state(self) -> SessionState:
        """The asynchronous owner of session state transitions."""
        if self._state is None:
            from nanobot.session.state import SessionState

            self._state = SessionState(
                self._store, on_delete=self._notify_delete, types=self.types,
                generation_exclusions=self._generation_exclusions,
            )
        return self._state

    def _notify_delete(self, key: str) -> None:
        if self._delete_observer is not None:
            self._delete_observer(key)

    def get_cached(self, key: str) -> Session | None:
        return self.state.peek(key)

    def get_cached_metadata(self, key: str) -> dict[str, Any] | None:
        """Return detached committed metadata without copying conversation history."""
        return self._state.peek_metadata(key) if self._state is not None else None

    def set_delete_observer(self, observer: Callable[[str], None]) -> None:
        """Observe explicit session deletion for process-local state cleanup."""
        self._delete_observer = observer

    @staticmethod
    def safe_key(key: str) -> str:
        """Public helper used by HTTP handlers to map an arbitrary key to a stable filename stem."""
        return SessionLocation.safe_key(key)

    @staticmethod
    def _decode_storage_key(stem: str) -> str | None:
        """Decode a base64url (no-padding) stem back to the original key."""
        return SessionLocation.decode_storage_key(stem)

    @staticmethod
    def decode_storage_key(stem: str) -> str | None:
        """Public decoder for components that inspect canonical session filenames."""
        return SessionManager._decode_storage_key(stem)

    def _require_offline_mutation(self) -> None:
        if self._state is not None and self._state.is_bound:
            raise RuntimeError(
                "synchronous session mutation is unavailable after the async owner starts"
            )

    def get_or_create(self, key: str) -> Session:
        """Load a detached snapshot for synchronous administrative callers."""
        return self._store.load(key) or Session(key=key)

    def get_existing(self, key: str) -> Session | None:
        """Read an existing session without recreating a deleted conversation."""
        return self.get_cached(key) or self._store.load(key)

    def child_session_keys(self, parent_key: str) -> list[str]:
        """Find persisted children through their declared parent."""
        return self._store.child_session_keys(parent_key)

    def list_child_session_metadata(self, parent_key: str) -> list[SessionMetadataPayload]:
        """Read persisted child headers without transcripts, checkpoints, or pending inputs."""
        return self._store.list_child_session_metadata(parent_key)

    def list_subagent_session_metadata(
        self, parent_key: str, *, turn_ids: Sequence[str],
    ) -> list[SessionMetadataPayload]:
        """Read persisted subagent headers attributed to the requested parent turns."""
        return self._store.list_subagent_session_metadata(parent_key, turn_ids=turn_ids)

    def read_child_session_metadata(
        self, parent_key: str, child_keys: Sequence[str],
    ) -> list[SessionMetadataPayload]:
        """Read named persisted child headers without transcripts or pending inputs."""
        return self._store.read_child_session_metadata(parent_key, child_keys)

    def save(self, session: Session) -> None:
        """Commit an offline administrative snapshot, rejecting obsolete history."""
        self._require_offline_mutation()
        if session.policy.persist:
            self._store.save(session)

    def rename_model_preset(self, old_name: str, new_name: str) -> int:
        """Rename references offline or bridge a settings worker to the async owner."""
        if self._state is not None and self._state.is_bound:
            loop = self._state.bound_loop
            assert loop is not None
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                raise RuntimeError(
                    "rename_model_preset must be awaited through SessionState on the owner loop"
                )
            future = asyncio.run_coroutine_threadsafe(
                self._state.rename_model_preset(old_name, new_name),
                loop,
            )
            return future.result(timeout=30)
        if old_name == new_name:
            return 0
        self._require_offline_mutation()

        return len(self._store.rename_model_preset(old_name, new_name))

    def invalidate(self, key: str) -> None:
        if self._state is not None:
            self._state.forget_transient(key)

    def delete_session(self, key: str) -> bool:
        """Delete a session and its persisted descendants in one transaction."""
        self._require_offline_mutation()
        def delete() -> bool:
            pending = [key]
            collected: set[str] = set()
            while pending:
                current = pending.pop()
                if current in collected:
                    continue
                collected.add(current)
                pending.extend(self.child_session_keys(current))
            deleted = False
            for current in collected:
                deleted = self._store.delete(current) or deleted
                self.invalidate(current)
                self._notify_delete(current)
            return deleted

        return self._store.run_write(delete)

    def fork_session_before_user_index(
        self, source_key: str, target_key: str, before_user_index: int,
    ) -> Session | None:
        self._require_offline_mutation()

        def fork() -> Session | None:
            source = self._store.load(source_key)
            if source is None:
                return None
            target = fork_session(
                source, target_key, before_user_index, exclude_metadata=frozenset(self._generation_exclusions),
            )
            if target is not None:
                self._store.save(target)
                self._store.copy_history_prefix(source_key, target, before_user_index)
            return target

        return self._store.run_write(fork)

    def project_history(self, key: str, project: Callable[[HistoryReader], _T]) -> _T:
        """Read an administrative display snapshot; runtime uses state.project_history."""
        return self._store.project_history(key, project)

    def append_history(self, key: str, facts: list[HistoryFact]) -> None:
        """Append offline fixture/import facts with the current admitted generation."""
        self._require_offline_mutation()

        def append() -> None:
            session = self._store.load(key, history=False)
            if session is None:
                session = self.get_or_create(key)
                self._store.save(session)
            self._store.append_history(key, facts, expected_generation=session.generation)
        self._store.run_write(append)

    def read_consistently(
        self, operation: Callable[[], _T], *, cancelled: threading.Event | None = None,
    ) -> _T:
        """Run nested repository reads against one committed snapshot."""
        return self._store.run_read(operation, cancelled=cancelled)

    def read_batch(self, operation: Callable[[], _T]) -> _T:
        """Reuse a connection without extending nested read snapshots."""
        return self._store.run_read_batch(operation)

    def read_history_header(self, key: str) -> SessionHistoryPayload | None:
        """Read the metadata and generation needed by persisted history tools."""
        return self._store.read_history_header(key)

    def project_session_messages(
        self,
        key: str,
        project: Callable[[SessionHistoryPayload, Iterator[tuple[int, dict[str, Any]]]], _T],
    ) -> _T | None:
        """Project a session header and reverse message stream within one snapshot.

        The stream is valid only during the callback.
        """
        return self._store.project_session_messages(key, project)

    def project_session_handle_names(
        self, project: Callable[[Iterator[tuple[str, object]]], _T],
    ) -> _T:
        """Project stored handle names within the caller's read snapshot."""
        return self._store.project_session_handle_names(project)

    def read_session_file(self, key: str) -> dict[str, Any] | None:
        """Read a session without populating the cache."""
        return cast(dict[str, Any] | None, self._store.read(key))

    def read_session_snapshot(self, key: str) -> Session | None:
        """Load a detached session snapshot without populating the runtime cache."""
        return self._store.load(key)

    def read_session_version(self, key: str) -> tuple[str, int] | None:
        """Return a cheap committed version, including delete/recreate identity."""
        return self._store.read_version(key)

    def read_session_metadata(self, key: str) -> dict[str, Any] | None:
        """Read session metadata without loading the transcript."""
        return cast(dict[str, Any] | None, self._store.read_metadata(key))

    def ensure_session_handles_offline(self) -> dict[str, str]:
        """Allocate missing handles during offline administration."""
        from nanobot.session.session_handles import (
            SESSION_HANDLE_METADATA_KEY,
            allocate_session_handles,
        )

        self._require_offline_mutation()

        def ensure() -> dict[str, str]:
            names, updates = allocate_session_handles(self._store.list_metadata(), self.types)
            for key, name in updates.items():
                self._store.update_metadata(key, {SESSION_HANDLE_METADATA_KEY: name})
            return names

        return self._store.run_write(ensure)

    def update_session_metadata(
        self,
        key: str,
        updates: dict[str, Any],
    ) -> bool:
        """Atomically update metadata while the async owner is not running."""
        self._require_offline_mutation()
        return self._store.update_metadata(key, updates)

    def list_session_metadata(self) -> list[dict[str, Any]]:
        return self._store.list_metadata()

    def list_sessions(self) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._store.list_sessions())
