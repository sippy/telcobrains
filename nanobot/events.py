from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4

from loguru import logger

from nanobot.llm_usage.types import LLMUsage


class AgentEvent:
    """A typed event; only explicitly projected events cross a client boundary."""


@dataclass(frozen=True)
class ModelRequestEvent(AgentEvent):
    """Bounded snapshot of logical calls (provider retries stay inside a call)."""

    request_id: str
    run_id: str
    sequence: int
    phase: Literal["started", "completed", "failed", "cancelled"]
    usage: LLMUsage | None = None
    round_usages: tuple[LLMUsage, ...] = ()
    context_window_tokens: int | None = None
    request_usage: LLMUsage | None = None
    # Only set on started: inputs this request is answering, not its full history.
    response_input_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResponseInputsEvent(AgentEvent):
    """Identify the inputs being answered by the next model request."""

    input_ids: tuple[str, ...]


@dataclass(frozen=True)
class ResponseSource:
    """Display-safe identity captured at the actual provider invocation."""

    provider: str
    model: str
    preset: str
    fallback: bool = False


@dataclass(frozen=True)
class ResponseSourceEvent(AgentEvent):
    """Set the source of subsequent answer text in this operation only."""

    source: ResponseSource | None
    # Completed provider text authorizes attribution of a non-streamed reply;
    # synthetic runner/command messages must not inherit the last model's name.
    content: str | None = None


CompactionReason = Literal[
    "idle", "context_pressure", "manual", "provider_native", "background",
]


@dataclass(frozen=True)
class ContextCompactionEvent(AgentEvent):
    compaction_id: str
    phase: Literal["started", "succeeded", "failed", "cancelled"]
    # Request a chat notice (e.g. /compact), not event delivery or persistence.
    # Interactive clients still consume every phase when this is false.
    notify: bool = False
    reason: CompactionReason | None = None


@dataclass(frozen=True)
class RetryWaitEvent(AgentEvent):
    content: str = ""


@dataclass(frozen=True)
class RetryStatusEvent(AgentEvent):
    """Sanitized retry lifecycle for one model request chain."""

    state: Literal["waiting", "recovered", "cleared", "exhausted"]
    attempt: int
    max_attempts: int | None
    error_kind: str
    next_retry_at: float | None = None


@dataclass(frozen=True)
class RecoveryStateEvent(AgentEvent):
    status: str
    recovery_id: str
    reason: str | None = None
    attempts: int = 0
    can_continue: bool | None = None
    failure_error_kind: str | None = None
    reply_preserved: bool | None = None
    # Clean, display-ready limit-reset details for a usage-limit failure. Set
    # only from validated values; raw provider text is never carried here.
    failure_reset_time: str | None = None
    failure_reset_timezone: str | None = None
    # Bounded, sanitized provider policy-rejection code and message. Set only
    # for the policy_rejection kind; raw provider text is never carried here.
    failure_code: str | None = None
    failure_detail: str | None = None


@dataclass(frozen=True)
class EventSink:
    """A thin send callback bound to one operation's MessageBus route.

    Operations use best-effort emit; execution hooks await publish directly so
    output failures retain their runner error semantics. Both propagate
    cancellation. This owns no queue or subscribers. accepts lets expensive
    producers skip work when the bound consumer cannot use their event type.
    """

    publish: Callable[[AgentEvent], Awaitable[None]] | None = None
    accepts_type: Callable[[type[AgentEvent]], bool] | None = None

    def accepts(self, event_type: type[AgentEvent]) -> bool:
        """Whether producing this event has a consumer in the bound scope."""
        return self.publish is not None and (
            self.accepts_type is None or self.accepts_type(event_type)
        )

    async def emit(self, event: AgentEvent) -> None:
        if self.publish is None:
            return
        try:
            await self.publish(event)
        except Exception:
            logger.exception("Failed to publish {}", type(event).__name__)


NO_EVENTS = EventSink()


@dataclass(slots=True)
class CompactionLifecycle:
    """Correlate one compaction's lifecycle events under a single id.

    Shared by the turn-owned context-pressure compaction and the session
    (idle/manual) compaction so both announce ``started`` and exactly one
    terminal phase for the same ``compaction_id``. Token diagnostics stay
    caller-owned: a turn reports request (measured) tokens against its input
    budget, a session reports estimated replay prompt tokens — never the same
    numbers in the same field.
    """

    events: EventSink
    compaction_id: str = field(default_factory=lambda: uuid4().hex)
    reason: CompactionReason | None = None
    notify: bool = False

    def event(
        self,
        phase: Literal["started", "succeeded", "failed", "cancelled"],
    ) -> ContextCompactionEvent:
        return ContextCompactionEvent(
            self.compaction_id, phase, notify=self.notify, reason=self.reason,
        )

    async def started(self) -> None:
        await self.events.emit(self.event("started"))

    async def finished(
        self,
        phase: Literal["succeeded", "failed", "cancelled"],
    ) -> None:
        await self.events.emit(self.event(phase))
