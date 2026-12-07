from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Collection
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import replace as dataclasses_replace
from datetime import datetime
from inspect import CORO_CLOSED, getcoroutinestate
from typing import TYPE_CHECKING, Any, Callable, Coroutine
from uuid import uuid4

from loguru import logger

from nanobot.agent.memory import min_tail_skip_marker
from nanobot.events import NO_EVENTS, ContextCompactionEvent, EventSink
from nanobot.providers.fallback_provider import FallbackProvider
from nanobot.session.keys import is_dream_session
from nanobot.session.manager import Session, SessionManager
from nanobot.session.state import StaleCompactionError
from nanobot.session.summary import (
    SessionSummary,
    session_summary_from_metadata,
)
from nanobot.utils.cancellation import shield_and_drain

if TYPE_CHECKING:
    from nanobot.agent.context_governance import ContextGovernanceConfig
    from nanobot.agent.memory import Consolidator
    from nanobot.utils.llm_runtime import LLMRuntime

SessionEventFactory = Callable[[str], EventSink]


@dataclass
class _BackgroundAdmission:
    """One reserved background-compaction slot for one session.

    Reserved by ``check_expired`` *before* the coroutine/task is created, so
    the global hard cap counts queued work as well as running work. A
    reservation is released when the job finishes (``finally``), when
    scheduling refuses it, or when it is reclaimed as stale (its coroutine
    was closed without ever running — the never-started case, including a
    task cancelled before its first step, which releases via ``finally``).
    """

    key: str
    coro: Coroutine[Any, Any, None] | None = None
    released: bool = False

    @property
    def closed(self) -> bool:
        return self.released or (
            self.coro is not None and getcoroutinestate(self.coro) == CORO_CLOSED
        )


class AutoCompact:
    def __init__(
        self,
        sessions: SessionManager,
        consolidator: Consolidator,
        session_ttl_minutes: int = 0,
        bind_events: SessionEventFactory | None = None,
        *,
        session_lock: Callable[[str], asyncio.Lock],
        background_enabled: bool = False,
        background_max_concurrency: int = 2,
        background_rpc_timeout_seconds: float = 600.0,
    ):
        self.sessions = sessions
        self.consolidator = consolidator
        self._ttl = session_ttl_minutes
        self._archiving: set[str] = set()
        self._summaries: dict[str, SessionSummary] = {}
        self._bind_events = bind_events
        self._session_lock = session_lock
        # Opt-in background compaction backend. One job per session (the
        # shared ``_archiving`` set) plus a global hard cap on admitted jobs
        # (running + queued), enforced before any coroutine/task is created.
        self._background_enabled = background_enabled
        self._background_max_admitted = max(1, background_max_concurrency)
        self._background_admissions: dict[str, _BackgroundAdmission] = {}
        self._background_unqualified: set[str] = set()
        # A background RPC must never hold shutdown open: the job is bounded
        # so the loop's background-task drain always makes progress.
        self._background_rpc_timeout_s = background_rpc_timeout_seconds

    @property
    def enabled(self) -> bool:
        return self._ttl > 0

    @property
    def background_enabled(self) -> bool:
        return self._background_enabled

    def _is_expired(self, ts: datetime | str | None,
                    now: datetime | None = None) -> bool:
        if not self.enabled or not ts:
            return False
        try:
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts)
            current = now or datetime.now()
            if getattr(ts, "tzinfo", None) is not None or current.tzinfo is not None:
                idle_seconds = current.timestamp() - ts.timestamp()
            else:
                idle_seconds = (current - ts).total_seconds()
        except (OSError, OverflowError, TypeError, ValueError):
            # list_sessions() forwards raw persisted metadata; an unusable value
            # must not escape the idle scan and stop the agent loop.
            return False
        return idle_seconds >= self._ttl * 60

    @staticmethod
    def _already_compacted(session: Session) -> bool:
        # A protected suffix is still unarchived, but it is not new activity.
        summary = session_summary_from_metadata(
            session.metadata, fallback_last_active=session.created_at,
        )
        return summary is not None and summary["last_active"] == session.updated_at.isoformat()

    @staticmethod
    def _floor_already_blocked(
        session: Session, runtime: LLMRuntime, replay: ContextGovernanceConfig | None,
    ) -> bool:
        marker = session.metadata.get("_min_tail_skip")
        return (
            isinstance(marker, list)
            and replay is not None
            and replay.min_verbatim_tail_tokens > 0
            and marker == min_tail_skip_marker(session, runtime, replay)
        )

    async def check_expired(
        self,
        schedule_background: Callable[[Coroutine[Any, Any, None]], None],
        resolve_runtime: Callable[
            [Session], Awaitable[tuple[LLMRuntime, list[dict[str, Any]], bool, ContextGovernanceConfig]]
        ],
        active_session_keys: Collection[str] = (),
    ) -> None:
        """Schedule idle archival without blocking the event loop."""
        if not self.enabled:
            return
        now = datetime.now()
        active_keys = set(active_session_keys)
        for info in await self.sessions.state.list_sessions():
            key = info.get("key", "")
            if (
                not key
                or is_dream_session(key)
                or key.startswith("subagent:")
                or key in self._archiving
            ):
                continue
            if key in active_keys or not self._is_expired(info.get("updated_at"), now):
                continue
            if not await self.sessions.state.has_unarchived_messages(key):
                continue
            session = await self.sessions.state.get_header(key)
            if self._already_compacted(session):
                continue
            try:
                runtime, tools, no_tool_contract, replay_config = await resolve_runtime(session)
            except KeyError:
                continue
            except ValueError:
                # The background resolver reports unauthorized routes (remote,
                # same-as-primary, unknown, fallback, malformed) as resolution
                # failures: fail closed, log once per session.
                if self._background_enabled and key not in self._background_unqualified:
                    logger.warning(
                        "Background compaction skipped for {}: the compactor "
                        "route is not one explicit separate local route",
                        key,
                    )
                    self._background_unqualified.add(key)
                continue
            if self._floor_already_blocked(session, runtime, replay_config):
                continue
            if self._background_enabled:
                if isinstance(runtime.provider, FallbackProvider):
                    # The background route must be one explicit, authorized
                    # compactor: never a chain that could fall back to the
                    # primary or another model.
                    if key not in self._background_unqualified:
                        logger.warning(
                            "Background compaction skipped for {}: the compactor "
                            "route carries a fallback chain",
                            key,
                        )
                        self._background_unqualified.add(key)
                    continue
                # Reclaim reservations whose jobs never started or have
                # already finished, then enforce the per-session reservation
                # and the global hard cap (running + queued) before any
                # coroutine/task is created.
                for stale_key in [
                    stale_key for stale_key, admission
                    in self._background_admissions.items() if admission.closed
                ]:
                    self._background_admissions.pop(stale_key, None)
                if key in self._background_admissions:
                    continue
                if len(self._background_admissions) >= self._background_max_admitted:
                    continue
                admission = _BackgroundAdmission(key)
                self._background_admissions[key] = admission

                def release_admission(
                    _admission: _BackgroundAdmission = admission,
                    _key: str = key,
                ) -> None:
                    # Explicit release on finish/cancellation/shutdown: the
                    # reservation leaves the live set the moment it is released
                    # (the set is the global cap's count), only if this
                    # reservation is still the live one for the key. A job
                    # closed before it ever runs (never-started) has no
                    # ``finally``: the stale reclamation above is its backstop.
                    if self._background_admissions.get(_key) is _admission:
                        _admission.released = True
                        self._background_admissions.pop(_key, None)

                coro = self._background_archive(
                    key,
                    runtime=runtime,
                    tools=tools,
                    no_tool_contract=no_tool_contract,
                    replay_config=replay_config,
                    on_release=release_admission,
                )
                admission.coro = coro
                try:
                    schedule_background(coro)
                except BaseException:
                    # Scheduling refused the job (e.g. bus admission is
                    # closed): release the reservation explicitly.
                    self._background_admissions.pop(key, None)
                    raise
            else:
                self._archiving.add(key)
                schedule_background(self._archive(
                    key,
                    runtime=runtime,
                    tools=tools,
                    no_tool_contract=no_tool_contract,
                    replay_config=replay_config,
                ))

    async def _archive(
        self,
        key: str,
        *,
        runtime: LLMRuntime,
        tools: list[dict[str, Any]] | None = None,
        no_tool_contract: bool = False,
        replay_config: ContextGovernanceConfig | None = None,
    ) -> None:
        if is_dream_session(key):
            self._archiving.discard(key)
            return
        try:
            async with self._session_lock(key):
                # A turn may have refreshed activity while this archive waited.
                session = await self.sessions.state.get_header(key)
                if (
                    not self._is_expired(session.updated_at)
                    or self._already_compacted(session)
                    or self._floor_already_blocked(session, runtime, replay_config)
                ):
                    return
                # Idle compaction and turns share one transcript boundary.
                summary = await self.consolidator.compact_idle_session(
                    key,
                    runtime=runtime,
                    tools=tools,
                    no_tool_contract=no_tool_contract,
                    replay_config=replay_config,
                    events=self._bind_events(key) if self._bind_events else NO_EVENTS,
                    reason="idle",
                )
                if summary:
                    session = await self.sessions.state.get(key)
                    stored = session_summary_from_metadata(
                        session.metadata,
                        fallback_last_active=session.updated_at,
                    )
                    if stored is not None:
                        self._summaries[key] = stored
        except Exception:
            logger.exception("Auto-compact: failed for {}", key)
        finally:
            self._archiving.discard(key)

    async def _background_archive(
        self,
        key: str,
        *,
        runtime: LLMRuntime,
        tools: list[dict[str, Any]] | None = None,
        no_tool_contract: bool = False,
        replay_config: ContextGovernanceConfig | None = None,
        on_release: Callable[[], None] | None = None,
    ) -> None:
        """Compact one idle session without holding the session lock during inference.

        The shared per-session turn lock is re-acquired **only for the
        guarded publication**: the snapshot is a read-only committed store
        read (no lock, no recreation, no policy/transient side effects),
        planning (including replay probes) and the compactor RPC each run
        lock-free under a bounded timeout so a same-session turn proceeds
        independently, and an ongoing turn defers publication until it
        finishes — the next turn then sees the durable checkpoint. The
        result is committed only at that publication boundary, where
        generation, archive identity, prefix and provider-state guards run
        atomically with the write; ordinary appends are preserved. A
        cancellation landing in the publication region reports the terminal
        event that matches the durable state: a write the store already
        committed is ``succeeded``; a write that was aborted (or never
        started, e.g. while waiting for the turn lock) is ``cancelled``.
        """
        events = self._bind_events(key) if self._bind_events else NO_EVENTS
        compaction_id = uuid4().hex
        announced = False
        terminated = False

        async def terminal(phase: str) -> None:
            # Truthful lifecycle: at most one terminal event, and it only
            # follows a started one.
            nonlocal announced, terminated
            if terminated or not announced:
                return
            terminated = True
            await shield_and_drain(events.emit(ContextCompactionEvent(
                compaction_id=compaction_id, phase=phase, reason="background",
            )))

        archived = False
        try:
            # One pending job per session: the mark is owned by the running
            # job, so a job that is cancelled or closed before it starts never
            # blocks the session's later scans.
            if key in self._archiving:
                return
            self._archiving.add(key)
            archived = True
            # Read-only committed snapshot: ``read`` never creates missing
            # state, never clears per-session policy or transients, and never
            # marks the session retired (unlike ``discard`` + ``get``); the
            # write-boundary guard below rejects the result if a turn mutated
            # the session while we inferred. Messages and metadata are
            # deep-copied (turns may mutate message dicts in place);
            # provider_state is kept by reference for the value guard at
            # publication.
            if is_dream_session(key):
                return
            session = await self.sessions.state.read(key)
            if (
                session is None
                or not self._is_expired(session.updated_at)
                or self._already_compacted(session)
                or self._floor_already_blocked(session, runtime, replay_config)
            ):
                return
            snapshot = dataclasses_replace(
                session,
                messages=deepcopy(session.messages),
                metadata=deepcopy(session.metadata),
            )

            # Planning (with its replay probes) runs lock-free and bounded:
            # a same-session turn never waits on background inference, and a
            # hung probe cannot hold the job (and shutdown drain) open.
            async with asyncio.timeout(self._background_rpc_timeout_s):
                plan = await self.consolidator.plan_idle_compaction(
                    snapshot, runtime=runtime, tools=tools, replay_config=replay_config,
                )
            if plan is None:
                return
            if plan.skip_reason:
                logger.info(
                    "Skipping background compaction for {}: {}", key, plan.skip_reason,
                )
                return

            # ``started`` is announced only once a real compaction will run.
            await events.emit(ContextCompactionEvent(
                compaction_id=compaction_id, phase="started", reason="background",
            ))
            announced = True
            # The compactor RPC: no session lock is held, the route is a
            # single explicit compactor with no fallback and no automatic
            # retry. The bound keeps shutdown drain progressable.
            async with asyncio.timeout(self._background_rpc_timeout_s):
                summary = await self.consolidator._execute_compaction(
                    plan, runtime=runtime, session_key=key, tools=tools,
                    no_tool_contract=no_tool_contract, persist=True,
                    # The background route's compactor is the sole source of
                    # a summary: an empty result fails the job instead of
                    # publishing a locally built raw checkpoint.
                    allow_raw_fallback=False,
                )
            if not summary:
                await terminal("failed")
                return

            # Truthful cancellation ordering: if the task is already being
            # cancelled, do not start the commit — otherwise the checkpoint
            # could become durable while the terminal event says cancelled.
            task = asyncio.current_task()
            if task is not None and task.cancelling() > 0:
                await terminal("cancelled")
                raise asyncio.CancelledError

            # Guarded publication: re-acquire the shared per-session turn lock
            # so an ongoing turn defers publication until it finishes and the
            # next turn sees the durable checkpoint. We OWN the publication:
            # once admitted (the lock is held) we shield-and-drain the exact
            # store operation, so a pending cancellation lets it settle and we
            # observe its REAL outcome (committed vs aborted) via ``committed``
            # — never inferring durability from a later summary read (an
            # identical stale summary would false-positive on cancellation, and
            # a competing update would false-negative). A cancellation while
            # still WAITING for the lock never starts the write, so it never
            # publishes.
            committed = False

            async def run_commit() -> None:
                nonlocal committed
                await self.sessions.state.commit_background_summary(
                    snapshot, summary, archive_end=plan.archive_end,
                    last_archived=snapshot.last_archived,
                    provider_state=snapshot.provider_state,
                )
                committed = True  # the store op returned => the write is durable

            try:
                async with self._session_lock(key):
                    # admitted: own the exact store operation.
                    await shield_and_drain(run_commit())
            except StaleCompactionError as exc:
                logger.info("Background compaction for {} rejected: {}", key, exc.reason)
                await terminal("failed")
                return
            except asyncio.CancelledError:
                # Cancellation in the publication region. ``committed`` reflects
                # the store operation's real outcome (set only when the write
                # returned durable); a cancellation at the lock wait leaves it
                # False, so it never publishes. Settle exactly one truthful
                # terminal from that outcome.
                if committed:
                    await terminal("succeeded")
                else:
                    await terminal("cancelled")
                raise
            # Reached only when the store op completed without cancellation.
            await terminal("succeeded")
            if committed:
                # Read-only post-commit read: never recreates or resets a
                # session a turn may have removed in the meantime, and a
                # removed session yields no summary to cache for a turn.
                session = await self.sessions.state.read(key)
                if session is not None:
                    stored = session_summary_from_metadata(
                        session.metadata, fallback_last_active=session.updated_at,
                    )
                    if stored is not None:
                        self._summaries[key] = stored
        except asyncio.CancelledError:
            # ``terminal`` is idempotent: if the publication region already
            # settled the truthful terminal (durable or not), only that one
            # is emitted.
            await terminal("cancelled")
            raise
        except TimeoutError:
            # A bounded phase (planning or the RPC) expired: truthful failure
            # when announced, nothing committed.
            logger.warning("Background compaction planning or RPC timed out for {}", key)
            await terminal("failed")
        except Exception:
            logger.exception("Background compaction: failed for {}", key)
            await terminal("failed")
        finally:
            if archived:
                self._archiving.discard(key)
            if on_release is not None:
                on_release()

    async def prepare_session(
        self,
        session: Session,
        key: str,
    ) -> tuple[Session, SessionSummary | None]:
        """Resolve a summary while preserving the turn's owner-issued draft."""
        if is_dream_session(key):
            self._archiving.discard(key)
            self._summaries.pop(key, None)
            return session, None
        entry = self._summaries.pop(key, None)
        if entry:
            return session, entry
        # Persisted metadata may outlive schema changes; a malformed summary must
        # not abort turn preparation.
        return session, session_summary_from_metadata(
            session.metadata,
            fallback_last_active=session.updated_at,
        )
