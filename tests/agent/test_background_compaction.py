"""Opt-in background (asynchronous) idle compaction backend.

Deterministic coverage of the ST2 contract:

- Off preserves the existing idle/manual/dry-run/hard semantics exactly.
- On uses the existing idle eligibility for admission and a background job
  that never holds the session/turn lock across the compactor RPC (proved
  with a blocked fake RPC: a same-session turn runs independently).
- The result is applied only at a short guarded between-turn boundary with
  atomic generation / archive-identity / prefix / provider-state validation;
  ordinary appends are preserved, and reset / replacement / competing
  compaction / provider-state results are rejected.
- One pending job per session, bounded global concurrency, no automatic
  provider retries, truthful started/succeeded/failed/cancelled events with
  ``succeeded`` only after durable publication.
- Only an explicit separate local compactor route is admitted; a fallback
  chain is never used.

All providers are fakes: no real model calls, no wall-clock waits (idle
expiry is driven by a patched clock, RPC ordering by asyncio.Event).
"""

import asyncio
from copy import deepcopy
from dataclasses import replace as dataclasses_replace
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from nanobot.agent.loop import AgentLoop
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.bus.queue import MessageBus
from nanobot.config.loader import load_config, save_config
from nanobot.config.schema import CompactorConfig, Config, ModelPresetConfig
from nanobot.events import ContextCompactionEvent, EventSink
from nanobot.nanobot import Nanobot
from nanobot.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderConversationState,
)
from nanobot.providers.factory import ProviderSnapshot
from nanobot.providers.fallback_provider import FallbackProvider
from nanobot.session.manager import SessionManager
from nanobot.session.state import StaleCompactionError
from nanobot.session.summary import (
    is_summary_checkpoint,
    session_summary_from_metadata,
)
from nanobot.utils.llm_runtime import LLMRuntime

COMPACTOR_PRESET = ModelPresetConfig(
    model="compactor-model",
    context_window_tokens=200_000,
    max_tokens=4_096,
)


class ForegroundProvider(LLMProvider):
    """Foreground turn provider answering immediately."""

    def __init__(self):
        super().__init__(provider_name="foreground")
        self.turns: list[list[dict]] = []

    def get_default_model(self):
        return "test-model"

    async def chat(self, messages, **kwargs):
        self.turns.append(list(messages))
        return LLMResponse(content=f"reply: {messages[-1]['content']}")


class BlockingForegroundProvider(LLMProvider):
    """Foreground provider whose first RPC blocks until released (Off path)."""

    def __init__(self):
        super().__init__(provider_name="foreground")
        self.calls = 0
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()

    def get_default_model(self):
        return "test-model"

    async def chat(self, messages, **kwargs):
        self.calls += 1
        self.blocked.set()
        await self.release.wait()
        return LLMResponse(content="Idle summary.")


class CompactorProvider(LLMProvider):
    """Explicit local compactor: no fallback chain, no automatic retries.

    Every call blocks on its own event until the test releases it, so RPC
    ordering and overlap are fully deterministic.
    """

    # Trusted local-route declaration (stand-in for a provider resolved from
    # a local deployment: vLLM/Ollama/sglang endpoint or config spec).
    is_local = True

    def __init__(self, *, fail: Exception | None = None, empty: bool = False):
        super().__init__(provider_name="compactor")
        self.fail = fail
        self.empty = empty
        self.calls = 0
        self.messages_by_call: list[list[dict]] = []
        self.inflight = 0
        self.max_inflight = 0
        self.blocked = asyncio.Event()
        self.call_events: list[asyncio.Event] = []

    def get_default_model(self):
        return "compactor-model"

    async def chat(self, messages, **kwargs):
        self.calls += 1
        self.messages_by_call.append(list(messages))
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            event = asyncio.Event()
            self.call_events.append(event)
            self.blocked.set()
            await event.wait()
        finally:
            self.inflight -= 1
        if self.fail is not None:
            raise self.fail
        if self.empty:
            return LLMResponse(content="")
        return LLMResponse(content="Background summary.")

    def release(self, index: int = -1):
        self.call_events[index].set()

    async def release_all(self):
        for event in list(self.call_events):
            event.set()
        await asyncio.sleep(0)


class LoopbackFakeProvider(LLMProvider):
    """A generic LLMProvider that exposes a loopback base via the same generic
    private attributes the old proof trusted. It is NOT the known OpenAI-
    compatible transport, so it must be rejected (positive locality must
    identify the known transport, not a generic ``api_base``)."""

    def __init__(self):
        super().__init__(api_base="http://localhost:11434/v1", provider_name="fake")

    def get_default_model(self):
        return "compactor-model"

    async def chat(self, messages, **kwargs):
        # Never reached: an unknown transport is rejected before any RPC.
        raise AssertionError("unknown transport must never be called")


async def _wait_for_calls(compactor: CompactorProvider, n: int, timeout: float = 5):
    async def wait():
        while compactor.calls < n:
            await asyncio.sleep(0)

    await asyncio.wait_for(wait(), timeout=timeout)


def _compactor_loader(provider: CompactorProvider):
    def load_preset(name: str) -> ProviderSnapshot:
        if name == "compactor":
            return ProviderSnapshot(
                provider=provider,
                model="compactor-model",
                context_window_tokens=200_000,
                signature=("model_preset", "compactor", "compactor-model"),
                model_preset="compactor",
            )
        raise KeyError(f"unknown preset {name!r}")

    return load_preset


# Sentinel: "compactor_preset not specified" (distinct from an explicit preset
# name or an explicit None).
_PRESET_UNSET = object()


def make_loop(
    tmp_path,
    *,
    foreground,
    compactor: CompactorProvider | None = None,
    background: bool = True,
    max_concurrency: int = 2,
    session_ttl_minutes: int = 15,
    context_window_tokens: int = 128_000,
    preset_loader=None,
    compactor_preset: str | None | object = _PRESET_UNSET,
) -> AgentLoop:
    kwargs = dict(
        bus=MessageBus(),
        provider=foreground,
        workspace=tmp_path,
        model="test-model",
        context_window_tokens=context_window_tokens,
        session_ttl_minutes=session_ttl_minutes,
    )
    if compactor_preset is _PRESET_UNSET:
        # Unspecified: a compactor route exists only when a compactor provider
        # or a real preset loader is supplied; otherwise the background
        # backend is Off and the legacy idle path runs on the primary runtime.
        compactor_preset = (
            "compactor" if (compactor is not None or preset_loader is not None) else None
        )
    if compactor_preset is not None:
        kwargs.update(
            model_presets={"compactor": COMPACTOR_PRESET},
            preset_snapshot_loader=preset_loader or _compactor_loader(compactor),
            compactor_model_preset=compactor_preset,
            compactor_background_enabled=background,
            compactor_background_max_concurrency=max_concurrency,
        )
    return AgentLoop(**kwargs)


class Recorder:
    """Records the lifecycle events one session sink would receive."""

    def __init__(self):
        self.events: list[ContextCompactionEvent] = []

    def bind(self, key: str) -> EventSink:
        async def publish(event):
            if isinstance(event, ContextCompactionEvent):
                self.events.append(event)

        return EventSink(publish=publish)

    def phases(self):
        return [(event.phase, event.reason) for event in self.events]


def make_bot(tmp_path, *, foreground, compactor=None, **loop_kwargs) -> tuple[Nanobot, Recorder]:
    loop = make_loop(tmp_path, foreground=foreground, compactor=compactor, **loop_kwargs)
    recorder = Recorder()
    loop.auto_compact._bind_events = recorder.bind
    return Nanobot(loop), recorder


async def seed(bot, key, turns=2):
    messages = [
        {"role": "user", "content": f"old question {i}"} for i in range(turns)
    ] + [
        {"role": "assistant", "content": f"old reply {i}"} for i in range(turns)
    ]
    await bot.sessions.ingest(key, messages)


def _patched_idle_clock():
    clock = patch("nanobot.agent.autocompact.datetime")
    mock = clock.start()
    mock.now.return_value = datetime.now() + timedelta(minutes=30)
    mock.fromisoformat.side_effect = datetime.fromisoformat
    return clock


async def start_background_job(bot, compactor):
    """Schedule one idle-eligible session and block its compactor RPC.

    The idle clock patch is held until the RPC is observably blocked so the
    job's snapshot revalidation sees the same expiry.
    """
    scheduled = []
    clock = _patched_idle_clock()
    try:
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled) == 1
        job = asyncio.create_task(scheduled[0])
        await asyncio.wait_for(compactor.blocked.wait(), timeout=5)
    finally:
        clock.stop()
    return job


async def close_bot(bot, compactor: CompactorProvider | None = None):
    if compactor is not None:
        await compactor.release_all()
    await bot.aclose()


async def _wait_until(cond, timeout: float = 5):
    """Await until ``cond()`` is true (polling on the event loop), bounded."""
    async def wait():
        while not cond():
            await asyncio.sleep(0)
    await asyncio.wait_for(wait(), timeout=timeout)


# ---------------------------------------------------------------- Off (old behavior)


async def test_off_idle_compaction_keeps_legacy_lock_holding_behavior(tmp_path):
    foreground = BlockingForegroundProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=None)
    key = "cli:off"
    await seed(bot, key)

    scheduled = []
    clock = _patched_idle_clock()
    try:
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled) == 1
        job = asyncio.create_task(scheduled[0])
        await asyncio.wait_for(foreground.blocked.wait(), timeout=5)
    finally:
        clock.stop()
    try:
        # The legacy path holds the session/turn lock across the RPC: a
        # same-session turn would wait for the idle compaction.
        assert bot._loop._get_session_lock(key).locked() is True
        assert recorder.phases()[-1] == ("started", "idle")
        foreground.release.set()
        await asyncio.wait_for(job, timeout=5)
        snapshot = await bot.sessions.export(key)
    finally:
        await close_bot(bot)

    assert snapshot is not None
    assert snapshot.metadata["_last_summary"]["text"] == "Idle summary."
    assert recorder.phases()[-1] == ("succeeded", "idle")


# ------------------------------------------------- On: turn independence (key proof)


async def test_same_session_turn_runs_while_background_rpc_is_blocked(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:bg"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    try:
        # The background job must not hold the session/turn lock across the RPC.
        assert bot._loop._get_session_lock(key).locked() is False
        assert recorder.phases()[-1] == ("started", "background")

        # A same-session turn runs to completion while the RPC is suspended.
        result = await asyncio.wait_for(bot.run("new question", session_key=key), timeout=5)
        assert result.content.startswith("reply: new question")
        assert len(compactor.call_events) == 1  # RPC still blocked

        compactor.release()
        await asyncio.wait_for(job, timeout=5)
        snapshot = await bot.sessions.export(key)
    finally:
        await close_bot(bot, compactor)

    # Applied after durable publication: truthful lifecycle, append preserved.
    assert recorder.phases() == [("started", "background"), ("succeeded", "background")]
    assert snapshot is not None
    assert snapshot.metadata["_last_summary"]["text"] == "Background summary."
    checkpoint_count = sum(
        1 for message in snapshot.messages if is_summary_checkpoint(message)
    )
    assert checkpoint_count == 1
    contents = [message["content"] for message in snapshot.messages]
    assert _has_reply(contents)  # ordinary append preserved after the boundary
    # The compactor saw only the pre-snapshot prefix, never the turn's input.
    assert "new question" not in str(compactor.messages_by_call[0])


def _has_reply(contents) -> bool:
    return any(
        isinstance(content, str) and content.startswith("reply: new question")
        for content in contents
    )


async def test_inference_and_probes_do_not_block_turn(tmp_path):
    """While the job is inside planning/probes/RPC (blocked on the compactor),
    the session's shared turn lock must be immediately acquirable: inference
    never blocks a same-session turn. Proven against the real production lock
    wiring — the exact ``_get_session_lock`` callable the loop hands to
    ``AutoCompact``."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:lockfree"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    try:
        # The job is blocked inside the compactor RPC (planning and probes
        # already ran). The production turn lock for this session is free:
        lock = bot._loop._get_session_lock(key)  # production wiring
        assert lock.locked() is False
        async with asyncio.timeout(2):
            async with lock:
                pass  # a turn can acquire the lock without waiting on the job
        assert compactor.inflight == 1  # the job is still inferring
    finally:
        compactor.release()
        await asyncio.wait_for(job, timeout=5)
        await close_bot(bot, compactor)


async def test_ongoing_turn_defers_publication_next_turn_sees_checkpoint(tmp_path):
    """An ongoing turn (holding the session's turn lock) defers the job's
    publication; when the turn finishes the checkpoint becomes durable and
    the next turn sees it. Proven against the real production lock wiring.
    """
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:defer"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    try:
        lock = bot._loop._get_session_lock(key)  # production wiring
        async with lock:  # simulate an ongoing turn holding the session
            compactor.release()  # the job finishes its RPC, wants to publish
            # Publication is deferred while the turn holds the lock: the job
            # cannot be done and nothing may be durable yet.
            for _ in range(100):
                if job.done():
                    break
                await asyncio.sleep(0.01)
            assert not job.done()
            snapshot = await bot.sessions.export(key)
            assert "_last_summary" not in snapshot.metadata
        # The turn finishes: publication proceeds and becomes durable.
        await asyncio.wait_for(job, timeout=5)
        session = await bot._loop.sessions.state.get(key)
    finally:
        await close_bot(bot, compactor)

    assert recorder.phases() == [("started", "background"), ("succeeded", "background")]
    stored = session_summary_from_metadata(
        session.metadata, fallback_last_active=session.updated_at,
    )
    # The next turn's context preparation sees the durable checkpoint.
    assert stored is not None
    assert stored["text"] == "Background summary."
    assert any(
        is_summary_checkpoint(message) for message in session.messages
    )


# ------------------------------------------------- On: stale-result guards at apply


async def test_stale_reset_rejected_and_new_generation_preserved(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:reset"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    try:
        # A reset starts a new generation while the RPC is suspended.
        await bot._loop.sessions.state.delete(key)
        await seed(bot, key)

        compactor.release()
        await asyncio.wait_for(job, timeout=5)
        snapshot = await bot.sessions.export(key)
    finally:
        await close_bot(bot, compactor)

    assert recorder.phases() == [("started", "background"), ("failed", "background")]
    assert snapshot is not None
    assert "_last_summary" not in snapshot.metadata
    assert not any(is_summary_checkpoint(m) for m in snapshot.messages)
    contents = [m["content"] for m in snapshot.messages]
    assert "old question 0" in contents and "old reply 1" in contents


async def test_competing_compaction_supersedes_pending_background_result(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:compete"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    try:
        # A synchronous compaction (manual / hard-pressure class) commits
        # first while the background RPC is suspended.
        competing = asyncio.create_task(bot.runtime.compact_session(key))
        await _wait_for_calls(compactor, 2)  # second call blocked
        compactor.release(1)
        await asyncio.wait_for(competing, timeout=5)

        compactor.release(0)
        await asyncio.wait_for(job, timeout=5)
        snapshot = await bot.sessions.export(key)
    finally:
        await close_bot(bot, compactor)

    # The pending background result is rejected; the committed one survives.
    assert recorder.phases() == [("started", "background"), ("failed", "background")]
    assert snapshot is not None
    checkpoints = [m for m in snapshot.messages if is_summary_checkpoint(m)]
    assert len(checkpoints) == 1
    assert snapshot.metadata["_last_summary"]["text"] == "Background summary."


async def test_provider_state_change_rejects_background_apply(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:pstate"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    try:
        # A turn establishes provider-owned conversation state after the
        # snapshot; the stale result must not clear it.
        state = ProviderConversationState(
            kind="responses", provider="foreground", model="test-model", version=1,
        )
        await bot._loop.sessions.state._execute(
            key,
            lambda: bot._loop.sessions.state._change(
                key, lambda session: setattr(session, "provider_state", state),
            ),
        )

        compactor.release()
        await asyncio.wait_for(job, timeout=5)
        session = await bot._loop.sessions.state.get(key)
    finally:
        await close_bot(bot, compactor)

    assert recorder.phases() == [("started", "background"), ("failed", "background")]
    # The turn's provider state must not have been cleared by the stale result.
    assert session.provider_state is not None
    assert session.provider_state.kind == "responses"
    assert not any(is_summary_checkpoint(m) for m in session.messages)


# ------------------------------------------------- On: failure / no retry


async def test_provider_failure_no_retry_and_reschedulable(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider(fail=RuntimeError("compactor down"))
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:fail"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    compactor.release()
    try:
        await asyncio.wait_for(job, timeout=5)
        snapshot = await bot.sessions.export(key)
        # Still eligible: a later scan schedules a fresh job.
        scheduled = []
        clock = _patched_idle_clock()
        try:
            await bot._loop.auto_compact.check_expired(
                scheduled.append, bot._loop.compaction_runtime_for_session,
            )
        finally:
            clock.stop()
        assert len(scheduled) == 1
        scheduled[0].close()
    finally:
        await close_bot(bot, compactor)

    assert recorder.phases() == [("started", "background"), ("failed", "background")]
    assert compactor.calls == 1  # no automatic retry
    assert snapshot is not None
    assert "_last_summary" not in snapshot.metadata
    assert key not in bot._loop.auto_compact._archiving


async def test_empty_summary_is_failed_not_published(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider(empty=True)
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:empty"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    compactor.release()
    try:
        await asyncio.wait_for(job, timeout=5)
        snapshot = await bot.sessions.export(key)
    finally:
        await close_bot(bot, compactor)

    assert recorder.phases() == [("started", "background"), ("failed", "background")]
    assert "_last_summary" not in snapshot.metadata


# ------------------------------------------------- On: cancellation / shutdown


async def test_job_cancellation_emits_cancelled_and_commits_nothing(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:cancel"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    snapshot = await bot.sessions.export(key)

    assert recorder.phases() == [("started", "background"), ("cancelled", "background")]
    assert "_last_summary" not in snapshot.metadata
    assert key not in bot._loop.auto_compact._archiving
    await close_bot(bot, compactor)


async def test_shutdown_drains_bounded_job_without_committing(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:shutdown"
    await seed(bot, key)

    bot._loop.auto_compact._background_rpc_timeout_s = 0.5
    job = await start_background_job(bot, compactor)
    # aclose drains the bounded background job (RPC timeout) without hanging.
    closer = asyncio.create_task(bot.aclose())
    try:
        await asyncio.wait_for(job, timeout=10)
    finally:
        await compactor.release_all()
        await asyncio.wait_for(closer, timeout=10)

    # Truthful terminal for the interrupted job; nothing was ever committed
    # (succeeded is only emitted after a durable publication).
    assert recorder.phases()[-1] in {("failed", "background"), ("cancelled", "background")}
    assert "succeeded" not in [phase for phase, _ in recorder.phases()]


# ------------------------------------ On: event ordering (planning/cancel/commit)


async def test_cancel_during_planning_emits_no_events(tmp_path):
    """Cancelling before the job announced ``started`` (during planning/probes
    or before its first step) emits no lifecycle events at all — a terminal
    event only follows a started one — and leaves nothing committed."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:cancelpre"
    await seed(bot, key)

    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled) == 1
        job = asyncio.create_task(scheduled[0])
        await asyncio.sleep(0)  # let the job begin (planning at the latest)
        job.cancel()
        try:
            await job
        except asyncio.CancelledError:
            pass
    finally:
        clock.stop()

    assert recorder.phases() == []  # no started, therefore no terminal event
    snapshot = await bot.sessions.export(key)
    assert "_last_summary" not in snapshot.metadata
    assert key not in bot._loop.auto_compact._archiving
    await close_bot(bot, compactor)


async def test_cancel_while_writer_in_flight_aborts_no_publication(tmp_path):
    """Cancelling while the store writer is in-flight and it ABORTS (a mid-write
    rollback) must report ``cancelled`` and publish nothing. The publication is
    owned by shielding/draining the exact store operation, so the job observes
    the operation's real outcome (aborted -> not committed) and settles exactly
    one truthful terminal rather than inferring durability from a later read."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:inflightabort"
    await seed(bot, key)

    write_started = asyncio.Event()

    async def in_flight_abort(*args, **kwargs):
        write_started.set()
        await asyncio.sleep(0.05)  # the real writer is in-flight (holding the lock)
        raise asyncio.CancelledError  # mid-write: the store transaction rolls back

    bot._loop.sessions.state.commit_background_summary = in_flight_abort
    job = await start_background_job(bot, compactor)
    try:
        compactor.release()
        await asyncio.wait_for(write_started.wait(), timeout=5)
        job.cancel()  # cancel while the writer is in-flight
        try:
            await job
        except asyncio.CancelledError:
            pass
        snapshot = await bot.sessions.export(key)
    finally:
        await close_bot(bot, compactor)

    assert recorder.phases() == [("started", "background"), ("cancelled", "background")]
    assert "_last_summary" not in snapshot.metadata  # nothing was published


async def test_cancel_while_writer_in_flight_commits_reports_succeeded(tmp_path):
    """Cancelling while the store writer is in-flight and it COMMITs (the
    transaction completes durably) must report ``succeeded`` — the checkpoint is
    durable. The shield/drain owns the exact store operation and observes its
    real outcome (committed) rather than inferring from a later summary read,
    so the cancellation cannot downgrade a durable write to ``cancelled``."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:inflightcommit"
    await seed(bot, key)

    write_started = asyncio.Event()
    original_commit = bot._loop.sessions.state.commit_background_summary

    async def in_flight_commit(*args, **kwargs):
        write_started.set()
        await asyncio.sleep(0.05)  # in-flight, then commit durably
        return await original_commit(*args, **kwargs)

    bot._loop.sessions.state.commit_background_summary = in_flight_commit
    job = await start_background_job(bot, compactor)
    try:
        compactor.release()
        await asyncio.wait_for(write_started.wait(), timeout=5)
        job.cancel()  # cancel while the writer is in-flight
        try:
            await job
        except asyncio.CancelledError:
            pass
        snapshot = await bot.sessions.export(key)
    finally:
        await close_bot(bot, compactor)

    assert recorder.phases() == [("started", "background"), ("succeeded", "background")]
    assert "_last_summary" in snapshot.metadata  # the durable checkpoint survives


async def test_cancel_while_waiting_for_lock_with_identical_summary(tmp_path):
    """Cancelling while the job is WAITING for the session lock (the store write
    never started) must report ``cancelled`` and never publish — even when the
    store ALREADY holds an identical summary. This is exactly the case the old
    'infer durability from a later summary read' approach got wrong: an identical
    stale summary false-positives to ``succeeded``. Owning the exact store
    operation makes the terminal depend on the real (absent) write, not the text.
    Deterministic by holding the session lock for the whole job."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:lockwait"
    await seed(bot, key)

    # Establish an IDENTICAL existing summary, then make the session eligible
    # again so a new job would compact it and produce the same summary text.
    snap = await bot._loop.sessions.state.read(key)
    await bot._loop.sessions.state.commit_background_summary(
        snap, "Background summary.",
        archive_end=len(snap.messages), last_archived=snap.last_archived,
        provider_state=snap.provider_state,
    )
    await bot.sessions.ingest(
        key,
        [{"role": "user", "content": "new question"},
         {"role": "assistant", "content": "new reply"}],
    )
    existing = await bot._loop.sessions.state.read(key)
    stored = session_summary_from_metadata(
        existing.metadata, fallback_last_active=existing.updated_at,
    )
    assert stored is not None and stored["text"] == "Background summary."  # the distractor

    lock = bot._loop._get_session_lock(key)
    await lock.acquire()  # hold the lock so the job's publication can only wait
    try:
        job = await start_background_job(bot, compactor)
        compactor.release()  # let the RPC finish; the job now blocks on the lock
        await _wait_until(lambda: compactor.inflight == 0)
        job.cancel()  # cancel while WAITING for the lock (the write never started)
        try:
            await job
        except asyncio.CancelledError:
            pass
    finally:
        lock.release()

    # The identical summary is present, yet the job must NOT report succeeded.
    assert recorder.phases() == [("started", "background"), ("cancelled", "background")]
    assert "succeeded" not in [phase for phase, _ in recorder.phases()]
    after = await bot._loop.sessions.state.read(key)
    stored_after = session_summary_from_metadata(
        after.metadata, fallback_last_active=after.updated_at,
    )
    assert stored_after is not None and stored_after["text"] == "Background summary."
    await close_bot(bot, None)


# ------------------------------------------------- On: bounds and dedup


async def test_one_pending_job_per_session(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:dedup"
    await seed(bot, key)

    job = await start_background_job(bot, compactor)
    try:
        # A second scan while the job is pending must not queue a second job.
        scheduled = []
        clock = _patched_idle_clock()
        try:
            await bot._loop.auto_compact.check_expired(
                scheduled.append, bot._loop.compaction_runtime_for_session,
            )
        finally:
            clock.stop()
        assert scheduled == []
        compactor.release()
        await asyncio.wait_for(job, timeout=5)
    finally:
        await close_bot(bot, compactor)


async def test_global_admission_cap_counts_queued_jobs(tmp_path):
    """The hard cap counts admitted jobs (running + queued), enforced before
    any coroutine/task is created; a refused session is admitted again after
    the first job finishes."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, _ = make_bot(
        tmp_path, foreground=foreground, compactor=compactor, max_concurrency=1,
    )
    await seed(bot, "cli:one")
    await seed(bot, "cli:two")

    # The idle clock stays patched for the whole test so every revalidation
    # sees the same expiry.
    clock = _patched_idle_clock()
    try:
        # Scan 1: two eligible sessions, cap 1 -> exactly one job admitted,
        # the second session refused *before* its coroutine is created.
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled) == 1
        job = asyncio.create_task(scheduled[0])
        await _wait_for_calls(compactor, 1)

        # While the admitted job runs, the cap still holds: a rescan admits
        # nothing (the other session is refused, not queued behind a slot).
        scheduled.clear()
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert scheduled == []

        compactor.release()
        await asyncio.wait_for(job, timeout=5)
        assert compactor.max_inflight == 1

        # The finished job released its admission: a rescan admits the
        # remaining eligible session.
        scheduled.clear()
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled) == 1
        job2 = asyncio.create_task(scheduled[0])
        await _wait_for_calls(compactor, 2)
        await compactor.release_all()
        await asyncio.wait_for(job2, timeout=5)
        # Cleanup: no reservation is left behind.
        assert bot._loop.auto_compact._background_admissions == {}
    finally:
        clock.stop()
        await close_bot(bot, compactor)


async def test_global_admission_cap_allows_overlap_within_cap(tmp_path):
    """Within the cap, eligible sessions are admitted in one scan and the
    admitted jobs run concurrently (overlap proven deterministically)."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, _ = make_bot(
        tmp_path, foreground=foreground, compactor=compactor, max_concurrency=2,
    )
    await seed(bot, "cli:a")
    await seed(bot, "cli:b")
    await seed(bot, "cli:c")

    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        # Cap 2 with three eligible sessions: exactly two admitted.
        assert len(scheduled) == 2
        # Both reservations (running + queued) count against the cap, so a
        # rescan admits nothing more.
        assert len(bot._loop.auto_compact._background_admissions) == 2
        scheduled2 = []
        await bot._loop.auto_compact.check_expired(
            scheduled2.append, bot._loop.compaction_runtime_for_session,
        )
        assert scheduled2 == []
        jobs = [asyncio.create_task(coro) for coro in scheduled]
        # Both admitted jobs are observably in-flight at once (overlap
        # proven), then everything is released so both finish.
        await _wait_for_calls(compactor, 2)
        await compactor.release_all()
        await asyncio.wait_for(asyncio.gather(*jobs), timeout=5)
        assert compactor.max_inflight == 2
        assert bot._loop.auto_compact._background_admissions == {}
    finally:
        clock.stop()
        await close_bot(bot, compactor)


async def test_never_started_admission_is_reclaimed(tmp_path):
    """A job that is closed before it ever runs (never-started) must not keep
    its reservation: the next scan re-admits the session."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:neverstarted"
    await seed(bot, key)

    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled) == 1
        scheduled[0].close()  # never started

        scheduled2 = []
        await bot._loop.auto_compact.check_expired(
            scheduled2.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled2) == 1  # reservation reclaimed, session re-admitted
        scheduled2[0].close()
        assert compactor.calls == 0
    finally:
        clock.stop()
        await close_bot(bot, compactor)


async def test_cancellation_releases_admission(tmp_path):
    """Cancelling an admitted (running) job releases its reservation, so a
    later scan can re-admit the session."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:cancelled"
    await seed(bot, key)

    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled) == 1
        job = asyncio.create_task(scheduled[0])
        await asyncio.wait_for(compactor.blocked.wait(), timeout=5)  # running
        job.cancel()
        try:
            await job
        except asyncio.CancelledError:
            pass

        scheduled2 = []
        await bot._loop.auto_compact.check_expired(
            scheduled2.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled2) == 1  # reservation released on cancellation
        scheduled2[0].close()
    finally:
        clock.stop()
        await close_bot(bot, compactor)


async def test_schedule_refusal_releases_reservation(tmp_path):
    """If the scheduler refuses the job (bus admission closed), the reservation
    is released explicitly and the session is admissible again."""
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:refused"
    await seed(bot, key)

    clock = _patched_idle_clock()
    try:
        def refusing_scheduler(coro):
            coro.close()
            raise RuntimeError("admission closed")

        with pytest.raises(RuntimeError, match="admission closed"):
            await bot._loop.auto_compact.check_expired(
                refusing_scheduler, bot._loop.compaction_runtime_for_session,
            )

        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.compaction_runtime_for_session,
        )
        assert len(scheduled) == 1  # explicit release on refusal
        scheduled[0].close()
    finally:
        clock.stop()
        await close_bot(bot, compactor)


# ------------------------------------------------- On: route authorization


async def test_fallback_chain_route_is_not_admitted(tmp_path):
    foreground = ForegroundProvider()
    inner = CompactorProvider()
    fallback = FallbackProvider(
        primary=inner,
        fallback_presets=[COMPACTOR_PRESET],
        provider_factory=lambda preset: inner,
    )
    bot, recorder = make_bot(
        tmp_path, foreground=foreground, compactor=inner, background=True,
    )
    key = "cli:fallback"
    await seed(bot, key)

    scheduled = []

    async def resolve_with_fallback(session):
        runtime = LLMRuntime(
            provider=fallback,
            model="compactor-model",
            generation=fallback.generation,
            context_window_tokens=200_000,
            model_preset="compactor",
        )
        return runtime, [], True, None

    clock = _patched_idle_clock()
    try:
        await bot._loop.auto_compact.check_expired(
            scheduled.append, resolve_with_fallback,
        )
    finally:
        clock.stop()
    assert scheduled == []  # never admitted
    assert inner.calls == 0  # no RPC on an unqualified route
    assert recorder.events == []
    await close_bot(bot, inner)


# --- On: positive local-route authorization (real route resolution, transport
# --- mocked): the background route is admitted only for one explicit, separate,
# --- local provider route resolved from the trusted configuration.


def _real_provider_loader(provider, model: str = "compactor-model"):
    """Real preset resolution: 'compactor' resolves to the given provider."""

    def load_preset(name: str) -> ProviderSnapshot:
        if name == "compactor":
            return ProviderSnapshot(
                provider=provider,
                model=model,
                context_window_tokens=200_000,
                signature=("model_preset", "compactor", model),
                model_preset="compactor",
            )
        raise KeyError(f"unknown preset {name!r}")

    return load_preset


async def test_background_route_admits_explicit_local_route(tmp_path):
    """One explicit separate local route (a real OpenAI-compatible provider
    resolved from a loopback endpoint) is admitted by the production background
    resolver. No RPC is performed (only the transport would be, and the job is
    closed before running)."""
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    foreground = ForegroundProvider()
    local_compactor = OpenAICompatProvider(api_base="http://localhost:11434/v1")
    assert local_compactor.is_local is True  # trusted resolved route declaration
    bot, _ = make_bot(
        tmp_path,
        foreground=foreground,
        compactor=None,
        preset_loader=_real_provider_loader(local_compactor),
    )
    key = "cli:localroute"
    await seed(bot, key)

    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.background_compaction_runtime_for_session,
        )
    finally:
        clock.stop()
    assert len(scheduled) == 1  # the production background resolver admits it
    assert len(bot._loop.auto_compact._background_admissions) == 1
    scheduled[0].close()
    assert local_compactor._client is None  # transport never touched
    await close_bot(bot, None)


async def test_background_route_rejects_remote_route(tmp_path):
    """A remote endpoint (no local declaration) fails closed: the session is
    skipped, no job is admitted, no RPC is attempted."""
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    foreground = ForegroundProvider()
    remote_compactor = OpenAICompatProvider(api_base="https://api.openai.com/v1")
    assert remote_compactor.is_local is False
    bot, _ = make_bot(
        tmp_path,
        foreground=foreground,
        compactor=None,
        preset_loader=_real_provider_loader(remote_compactor),
    )
    key = "cli:remoteroute"
    await seed(bot, key)

    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.background_compaction_runtime_for_session,
        )
    finally:
        clock.stop()
    assert scheduled == []  # fail closed on a remote route
    assert bot._loop.auto_compact._background_admissions == {}
    assert remote_compactor._client is None  # transport never touched
    await close_bot(bot, None)


async def test_background_route_rejects_same_as_primary(tmp_path):
    """A compactor route that is the session's own primary (same provider
    instance and model) is not a *separate* route: fail closed. Uses a real
    loopback provider so the same-as-primary check is actually reached (past
    the same-host endpoint proof)."""
    from nanobot.providers.base import GenerationSettings
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    foreground = ForegroundProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=None, background=False)
    primary_provider = OpenAICompatProvider(api_base="http://localhost:11434/v1")
    primary = LLMRuntime(
        provider=primary_provider, model="test-model",
        generation=GenerationSettings(), context_window_tokens=128_000,
    )
    same_as_primary = LLMRuntime(
        provider=primary_provider, model="test-model",
        generation=GenerationSettings(), context_window_tokens=128_000,
    )
    assert bot._loop.background_route_authorized(same_as_primary, primary=primary) is False
    await close_bot(bot, None)


async def test_background_route_predicate_fails_closed(tmp_path):
    """The authorization predicate proves one explicit separate same-host
    loopback route and fails closed for everything else: not an LLMProvider,
    a fallback chain, a route that cannot prove a same-host endpoint (no
    endpoint), a proxied loopback route, and same-as-primary (same instance,
    or the same effective endpoint+model across instances). The compactor
    providers are real OpenAI-compatible providers resolved from loopback
    endpoints; only the transport would ever be touched, so it is not (no RPC
    is issued)."""
    from nanobot.providers.base import GenerationSettings
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    def rt(provider, model):
        return LLMRuntime(
            provider=provider, model=model,
            generation=GenerationSettings(), context_window_tokens=200_000,
        )

    foreground = ForegroundProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=None, background=False)
    loop = bot._loop

    primary = OpenAICompatProvider(api_base="http://localhost:11434/v1")
    primary_rt = rt(primary, "test-model")

    # One explicit separate same-host route: a different loopback endpoint and
    # a different model.
    separate = OpenAICompatProvider(api_base="http://localhost:11435/v1")
    assert loop.background_route_authorized(rt(separate, "compactor-model"), primary=primary_rt) is True

    # Same provider instance + same model as the primary: not separate.
    assert loop.background_route_authorized(rt(primary, "test-model"), primary=primary_rt) is False

    # Same effective endpoint + same model across SEPARATE instances (alias).
    alias = OpenAICompatProvider(api_base="http://localhost:11434/v1")
    assert loop.background_route_authorized(rt(alias, "test-model"), primary=primary_rt) is False

    # Same effective endpoint, different model: a distinct route on the same
    # server is allowed.
    assert loop.background_route_authorized(rt(alias, "compactor-model"), primary=primary_rt) is True

    # A fallback chain can silently fail over to another route.
    fallback = rt(FallbackProvider(
        primary=separate, fallback_presets=[COMPACTOR_PRESET],
        provider_factory=lambda preset: separate,
    ), "compactor-model")
    assert loop.background_route_authorized(fallback, primary=primary_rt) is False

    # Not an LLMProvider.
    assert loop.background_route_authorized(rt(object(), "compactor-model"), primary=primary_rt) is False

    # An unknown transport: a generic LLMProvider is rejected even though it
    # exposes a loopback base via generic attributes (the old proof's input).
    # Positive locality must identify the known transport, not a generic base.
    fake = LoopbackFakeProvider()
    assert fake.api_base == "http://localhost:11434/v1"
    assert AgentLoop._strict_loopback_endpoint(fake.api_base) is True  # looks loopback
    assert loop.background_route_authorized(rt(fake, "compactor-model"), primary=primary_rt) is False
    # ...and a fake with no base at all is also an unknown transport.
    assert loop.background_route_authorized(rt(CompactorProvider(), "compactor-model"), primary=primary_rt) is False

    # Proxied loopback route: an explicit proxy is an escape.
    proxied = OpenAICompatProvider(
        api_base="http://localhost:11435/v1", proxy="http://proxy:8080",
    )
    assert loop.background_route_authorized(rt(proxied, "compactor-model"), primary=primary_rt) is False

    await close_bot(bot, None)


async def test_background_route_rejects_remote_endpoint_despite_local_spec(tmp_path):
    """The bypass the strict proof must close: a spec that claims ``is_local``
    while the resolved endpoint is remote. The foreground locality heuristic
    still classifies such a route as local (unchanged behavior), but the
    background route is rejected because the trusted resolved endpoint is not
    same-host loopback. Config-driven; only the transport would be touched, so
    it is not (the job is closed before running)."""
    from nanobot.providers.openai_compat_provider import (
        OpenAICompatProvider,
        _is_local_endpoint,
    )
    from nanobot.providers.registry import ProviderSpec

    foreground = ForegroundProvider()
    spec = ProviderSpec(
        name="local-claim", keywords=(), env_key="K", request_apis=(), is_local=True,
    )
    remote = OpenAICompatProvider(
        api_base="https://api.openai.com/v1", api_key="k", spec=spec,
    )
    # The foreground heuristic is UNCHANGED: it still trusts the spec flag and
    # classifies the route local...
    assert remote.is_local is True
    assert _is_local_endpoint(spec, remote.api_base) is True
    # ...so the old proof (is_local and a separate model) would have admitted
    # it. The strict proof must reject it: the resolved endpoint is remote.
    bot, _ = make_bot(
        tmp_path, foreground=foreground, compactor=None,
        preset_loader=_real_provider_loader(remote),
    )
    key = "cli:localbypass"
    await seed(bot, key)

    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.background_compaction_runtime_for_session,
        )
    finally:
        clock.stop()
    assert scheduled == []  # fail closed despite the is_local claim
    assert remote._client is None  # transport never touched
    await close_bot(bot, None)


async def test_background_route_rejects_unproven_endpoints(tmp_path):
    """The strict proof rejects private-LAN, Docker-bridge and malformed
    endpoints that the foreground heuristic would happily treat as local, and
    the foreground heuristic itself is left unchanged."""
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    # Private-LAN: the foreground heuristic says local, the background proof
    # does not (only loopback qualifies).
    assert OpenAICompatProvider(api_base="http://192.168.1.50/v1").is_local is True
    assert AgentLoop._strict_loopback_endpoint("http://192.168.1.50/v1") is False
    # Docker bridge host: the heuristic says local, the proof does not.
    assert OpenAICompatProvider(api_base="http://host.docker.internal:11434/v1").is_local is True
    assert AgentLoop._strict_loopback_endpoint("http://host.docker.internal:11434/v1") is False
    # Malformed endpoint: neither accepts it.
    assert AgentLoop._strict_loopback_endpoint("not a url") is False
    assert AgentLoop._strict_loopback_endpoint(None) is False
    # Loopback (the only admitted family): localhost and 127.0.0.0/8, ::1.
    assert AgentLoop._strict_loopback_endpoint("http://localhost:11434/v1") is True
    assert AgentLoop._strict_loopback_endpoint("http://127.0.0.1:11434/v1") is True
    assert AgentLoop._strict_loopback_endpoint("http://[::1]:11434/v1") is True
    assert AgentLoop._strict_loopback_endpoint("https://localhost:11434/v1") is True
    # The same effective endpoint+model helper detects aliases (same server).
    assert AgentLoop._same_effective_endpoint(
        "http://localhost:11434/v1", "http://localhost:11434/v2",
    ) is True
    assert AgentLoop._same_effective_endpoint(
        "http://localhost:11434/v1", "http://localhost:11435/v1",
    ) is False


async def test_background_route_rejects_malformed_and_credentialed_endpoints(tmp_path):
    """The strict proof rejects malformed ports and embedded credentials even on
    a loopback host: such URLs are not a trusted, well-formed same-host
    endpoint."""
    foreground = ForegroundProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=None, background=False)
    loop = bot._loop

    # Out-of-range and non-numeric ports are malformed.
    assert loop._strict_loopback_endpoint("http://localhost:99999/v1") is False
    assert loop._strict_loopback_endpoint("http://localhost:abc/v1") is False
    # Embedded credentials are not a trusted same-host endpoint.
    assert loop._strict_loopback_endpoint("http://user:pass@localhost/v1") is False
    # A non-http(s) scheme is not a loopback route.
    assert loop._strict_loopback_endpoint("ftp://localhost:11434/v1") is False

    # ...and the full predicate also rejects a known transport with such a URL.
    from nanobot.providers.base import GenerationSettings
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    def rt(provider, model):
        return LLMRuntime(
            provider=provider, model=model,
            generation=GenerationSettings(), context_window_tokens=200_000,
        )

    primary_rt = rt(OpenAICompatProvider(api_base="http://localhost:11434/v1"), "test-model")
    assert loop.background_route_authorized(
        rt(OpenAICompatProvider(api_base="http://localhost:99999/v1"), "compactor-model"),
        primary=primary_rt,
    ) is False
    assert loop.background_route_authorized(
        rt(OpenAICompatProvider(api_base="http://user:pass@localhost:11434/v1"), "compactor-model"),
        primary=primary_rt,
    ) is False
    await close_bot(bot, None)


async def test_background_route_rejects_localhost_loopback_alias(tmp_path):
    """``localhost`` and the loopback address are conservatively the same
    server, so a compactor on 127.0.0.1 sharing the primary's model+port is
    rejected as same-as-primary (an IPv4/IPv6/localhost alias), while a
    different port (or a different model) is a distinct route."""
    from nanobot.providers.base import GenerationSettings
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    foreground = ForegroundProvider()
    bot, _ = make_bot(tmp_path, foreground=foreground, compactor=None, background=False)
    loop = bot._loop

    def rt(provider, model):
        return LLMRuntime(
            provider=provider, model=model,
            generation=GenerationSettings(), context_window_tokens=200_000,
        )

    primary_rt = rt(OpenAICompatProvider(api_base="http://localhost:11434/v1"), "test-model")
    # Same server (localhost == 127.0.0.1), same model -> same-as-primary.
    assert loop.background_route_authorized(
        rt(OpenAICompatProvider(api_base="http://127.0.0.1:11434/v1"), "test-model"),
        primary=primary_rt,
    ) is False
    # Same server, different model -> a distinct route.
    assert loop.background_route_authorized(
        rt(OpenAICompatProvider(api_base="http://127.0.0.1:11434/v1"), "compactor-model"),
        primary=primary_rt,
    ) is True
    # Different port -> a different server/route.
    assert loop.background_route_authorized(
        rt(OpenAICompatProvider(api_base="http://127.0.0.1:11435/v1"), "test-model"),
        primary=primary_rt,
    ) is True
    await close_bot(bot, None)


async def test_background_route_client_is_direct_no_redirect_no_proxy(tmp_path):
    """The known transport's actual client for an admitted (loopback, no-proxy)
    route is direct, while a proxied route is not.

    Verified against the real client (no RPC is issued): a local/loopback
    endpoint builds a *plain* ``httpx.AsyncClient`` whose explicit transport is
    ``AsyncHTTPTransport(proxy=None)`` with ``follow_redirects=False``. That
    explicit ``proxy=None`` transport is what guarantees no proxy is used — it
    bypasses env-var proxy resolution even though ``trust_env`` stays at httpx's
    default ``True``. A proxied route instead builds a client with
    ``follow_redirects=True`` and ``trust_env=False``. The admitted route must
    be the direct one; the proxied route is a different (rejectable) path."""
    import httpx
    import nanobot.providers.openai_compat_provider as mod
    from openai import AsyncOpenAI
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    saved = mod.AsyncOpenAI
    direct = OpenAICompatProvider(api_base="http://localhost:11434/v1")
    proxied = OpenAICompatProvider(
        api_base="http://localhost:11434/v1", proxy="http://proxy:8080",
    )
    try:
        mod.AsyncOpenAI = AsyncOpenAI  # satisfy the lazy SDK import
        direct._build_client()
        proxied._build_client()

        hc = direct._client._client  # the underlying httpx client
        # The admitted (loopback, no-proxy) route is a plain httpx.AsyncClient
        # (not the SDK's proxy-aware DefaultAsyncHttpxClient wrapper).
        assert type(hc) is httpx.AsyncClient
        assert hc.follow_redirects is False  # no redirects
        # Explicit non-proxy transport: this is the real "no proxy" guarantee
        # (bypasses env proxies); trust_env stays httpx's default True.
        assert type(hc._transport) is httpx.AsyncHTTPTransport

        pc = proxied._client._client
        # The proxied route is observably different: it follows redirects and
        # sets trust_env=False (the proxy branch), which is exactly the escape
        # the admission proof must not admit.
        assert pc.follow_redirects is True
        assert pc.trust_env is False
    finally:
        mod.AsyncOpenAI = saved
        await direct._client.close()
        await proxied._client.close()


async def test_background_route_rejects_unknown_preset_via_resolver(tmp_path):
    """An unknown compactor preset (unresolvable route) fails closed through
    the production resolver: the session is skipped, no job is admitted."""
    foreground = ForegroundProvider()
    bot, _ = make_bot(
        tmp_path, foreground=foreground, compactor=None,
        compactor_preset="missing-preset",
    )
    key = "cli:unknownpreset"
    await seed(bot, key)

    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.background_compaction_runtime_for_session,
        )
    finally:
        clock.stop()
    assert scheduled == []  # unresolvable route: fail closed
    assert bot._loop.auto_compact._background_admissions == {}
    await close_bot(bot, None)


# ------------------------------------------------- On: manual path unchanged


async def test_manual_compaction_unchanged_when_background_enabled(tmp_path):
    foreground = ForegroundProvider()
    compactor = CompactorProvider()
    bot, recorder = make_bot(tmp_path, foreground=foreground, compactor=compactor)
    key = "cli:manual"
    await seed(bot, key)

    competing = asyncio.create_task(bot.runtime.compact_session(key))
    await asyncio.wait_for(compactor.blocked.wait(), timeout=5)  # same explicit route
    compactor.release()
    result = await asyncio.wait_for(competing, timeout=10)
    assert result.metadata["_last_summary"]["text"] == "Background summary."
    assert compactor.calls == 1
    # The manual path never announces background lifecycle events.
    assert recorder.events == []
    await close_bot(bot, compactor)


# ------------------------------------------------- On: config contract


def test_config_defaults_and_explicit_route_requirement():
    defaults = CompactorConfig()
    assert defaults.background_enabled is False
    assert defaults.background_max_concurrency == 2
    assert CompactorConfig.model_validate(
        {"backgroundEnabled": True, "modelOverride": "local"}
    ).background_enabled is True
    assert CompactorConfig.model_validate(
        {"background_enabled": True, "model_override": "local",
         "background_max_concurrency": 4},
    ).background_max_concurrency == 4
    with pytest.raises(ValueError, match="modelOverride"):
        CompactorConfig(background_enabled=True)
    with pytest.raises(ValueError):
        CompactorConfig(
            background_enabled=True, model_override="local",
            background_max_concurrency=0,
        )


def test_config_rejects_background_without_explicit_compactor_route():
    with pytest.raises(ValueError, match="backgroundEnabled requires"):
        Config.model_validate({
            "model_presets": {"local": {"model": "m", "provider": "openai"}},
            "agents": {"defaults": {"compactor": {"backgroundEnabled": True}}},
        })
    cfg = Config.model_validate({
        "model_presets": {"local": {"model": "m", "provider": "openai"}},
        "agents": {
            "defaults": {
                "compactor": {"backgroundEnabled": True, "modelOverride": "local"},
            },
        },
    })
    assert cfg.agents.defaults.compactor.background_enabled is True


def test_config_rejects_background_with_primary_default_route():
    """An *ineligible* compactor route is rejected at save time: the 'default'
    preset is the session's own primary model, so it is not a *separate* local
    route and cannot back background compaction. (The *missing-route* case is
    covered by test_config_rejects_background_without_explicit_compactor_route;
    the runtime-gate ineligibilities — remote / fallback / same-as-primary — are
    covered by the route-authorization tests.)"""
    with pytest.raises(ValueError, match="backgroundEnabled requires"):
        CompactorConfig(background_enabled=True, model_override="default")
    with pytest.raises(ValueError, match="backgroundEnabled requires"):
        Config.model_validate({
            "model_presets": {"local": {"model": "m", "provider": "openai"}},
            "agents": {
                "defaults": {
                    "compactor": {"backgroundEnabled": True, "modelOverride": "default"},
                },
            },
        })


async def test_save_gate_is_coarser_than_strict_runtime_gate(tmp_path):
    """The save-time gate is deliberately *coarser* than the strict runtime gate.
    A route that is a valid, non-primary preset *name* passes the save check, but
    if it resolves to a remote endpoint the strict runtime gate (``
    background_route_authorized``) fails closed and the session is left untouched.
    This is exactly the distinction that keeps an enabled toggle from being
    *misleading*: an ineligible route is never silently run — it is either
    rejected at save or refused (and not executed) at runtime."""
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    # Save-time (coarse): a non-default preset *name* is a named route -> passes.
    cfg = Config.model_validate({
        "model_presets": {"remote": {"model": "m", "provider": "openai"}},
        "agents": {
            "defaults": {
                "compactor": {"backgroundEnabled": True, "modelOverride": "remote"},
            },
        },
    })
    assert cfg.agents.defaults.compactor.background_enabled is True  # coarse gate passed

    # Runtime gate (strict): the same preset resolves to a REMOTE endpoint, so it
    # is rejected fail-closed and the session is never admitted.
    foreground = ForegroundProvider()
    remote = OpenAICompatProvider(api_base="https://api.openai.com/v1")
    assert remote.is_local is False
    bot, _ = make_bot(
        tmp_path,
        foreground=foreground,
        compactor=None,
        preset_loader=_real_provider_loader(remote),
        background=True,
    )
    key = "cli:savevsruntime"
    await seed(bot, key)
    clock = _patched_idle_clock()
    try:
        scheduled = []
        await bot._loop.auto_compact.check_expired(
            scheduled.append, bot._loop.background_compaction_runtime_for_session,
        )
    finally:
        clock.stop()
    assert scheduled == []  # strict runtime gate rejected the remote route
    assert bot._loop.auto_compact._background_admissions == {}
    await close_bot(bot, None)


@pytest.mark.asyncio
async def test_background_toggle_persisted_and_reloads_activation(tmp_path, monkeypatch):
    """The persisted config is the source of truth for the background loop: a
    reload (restart) reads ``compactor.background_enabled`` and activates or
    deactivates the loop accordingly, and Off preserves the legacy/manual idle
    path. Verified through the real config-file round-trip (save_config /
    load_config) and the real ``AgentLoop.from_config`` wiring, with the provider
    factory stubbed so no model is ever contacted."""
    monkeypatch.setattr(
        "nanobot.providers.factory.make_provider",
        lambda *_a, **_k: ForegroundProvider(),
    )

    def loop_from(background: bool) -> AgentLoop:
        cfg = Config.model_validate({
            "model_presets": {"compactor": {"model": "cmodel", "provider": "openai"}},
            "agents": {"defaults": {
                "session_ttl_minutes": 15,
                "compactor": {"backgroundEnabled": background, "modelOverride": "compactor"},
            }},
        })
        path = tmp_path / f"config-{int(background)}.json"
        save_config(cfg, path)          # persist (what the settings API writes)
        reloaded = load_config(path)    # reload (what a restart reads from disk)
        return AgentLoop.from_config(reloaded, tool_registry=ToolRegistry())

    # On: a reload from disk activates the background loop.
    loop_on = loop_from(True)
    try:
        assert loop_on.auto_compact.background_enabled is True
    finally:
        await loop_on.aclose()

    # Off: a reload deactivates it; the legacy/manual idle path is preserved
    # (``background_enabled`` is the exact gate the loop checks to pick the
    # foreground vs. background resolver, and no background admission exists).
    loop_off = loop_from(False)
    try:
        assert loop_off.auto_compact.background_enabled is False
        assert loop_off.auto_compact._background_admissions == {}
    finally:
        await loop_off.aclose()


# ------------------------------------------------- write-boundary guards (SessionState)


async def _seeded_state(tmp_path, key: str = "cli:guards") -> SessionManager:
    manager = SessionManager(tmp_path)
    await manager.state.import_messages(key, [
        {"role": "user", "content": "old question 0"},
        {"role": "assistant", "content": "old reply 0"},
        {"role": "user", "content": "old question 1"},
        {"role": "assistant", "content": "old reply 1"},
    ])
    return manager


def _snapshot(session) -> "object":
    return dataclasses_replace(
        session, messages=deepcopy(session.messages), metadata=deepcopy(session.metadata),
    )


async def test_write_boundary_rejects_prefix_replacement(tmp_path):
    manager = await _seeded_state(tmp_path)
    session = await manager.state.get("cli:guards")
    snapshot = _snapshot(session)

    await manager.state._execute(
        "cli:guards",
        lambda: manager.state._change(
            "cli:guards", lambda current: current.messages[0].__setitem__("content", "tampered"),
        ),
    )

    with pytest.raises(StaleCompactionError) as exc:
        await manager.state.commit_background_summary(
            snapshot, "Background summary.", archive_end=4,
            last_archived=snapshot.last_archived, provider_state=None,
        )
    assert exc.value.reason == "stale:replaced"
    await manager.state.aclose()


async def test_write_boundary_rejects_reset_generation(tmp_path):
    manager = await _seeded_state(tmp_path)
    session = await manager.state.get("cli:guards")
    snapshot = _snapshot(session)
    await manager.state.delete("cli:guards")
    await manager.state.get("cli:guards")  # fresh generation for the same key

    with pytest.raises(StaleCompactionError) as exc:
        await manager.state.commit_background_summary(
            snapshot, "Background summary.", archive_end=4,
            last_archived=0, provider_state=None,
        )
    assert exc.value.reason == "stale:reset"
    await manager.state.aclose()


async def test_write_boundary_rejects_competing_checkpoint(tmp_path):
    manager = await _seeded_state(tmp_path)
    session = await manager.state.get("cli:guards")
    snapshot = _snapshot(session)
    # A competing compaction commits the same boundary first.
    await manager.state.commit_summary(session, "Competing summary.", archive_end=4)

    with pytest.raises(StaleCompactionError) as exc:
        await manager.state.commit_background_summary(
            snapshot, "Background summary.", archive_end=4,
            last_archived=0, provider_state=None,
        )
    assert exc.value.reason == "stale:competed"
    await manager.state.aclose()


async def test_write_boundary_rejects_new_provider_state(tmp_path):
    manager = await _seeded_state(tmp_path)
    session = await manager.state.get("cli:guards")
    snapshot = _snapshot(session)

    state = ProviderConversationState(
        kind="responses", provider="foreground", model="test-model", version=1,
    )
    await manager.state._execute(
        "cli:guards",
        lambda: manager.state._change(
            "cli:guards", lambda current: setattr(current, "provider_state", state),
        ),
    )

    with pytest.raises(StaleCompactionError) as exc:
        await manager.state.commit_background_summary(
            snapshot, "Background summary.", archive_end=4,
            last_archived=0, provider_state=None,
        )
    assert exc.value.reason == "stale:provider_state"
    await manager.state.aclose()


async def test_write_boundary_preserves_append_suffix(tmp_path):
    manager = await _seeded_state(tmp_path)
    session = await manager.state.get("cli:guards")
    snapshot = _snapshot(session)
    # Ordinary appends after the archive boundary while the RPC runs.
    # A turn committing ordinary appends after the archive boundary while the
    # RPC runs: append-only growth of the transcript, archive pointer and
    # generation untouched (turn-equivalent write).
    await manager.state._execute(
        "cli:guards",
        lambda: manager.state._change(
            "cli:guards",
            lambda current: (
                current.add_message("user", "fresh question"),
                current.add_message("assistant", "fresh reply"),
            ),
        ),
    )

    await manager.state.commit_background_summary(
        snapshot, "Background summary.", archive_end=4,
        last_archived=snapshot.last_archived, provider_state=None,
    )

    session = await manager.state.get("cli:guards")
    contents = [m["content"] for m in session.messages]
    assert "fresh question" in contents and "fresh reply" in contents
    checkpoints = [m for m in session.messages if is_summary_checkpoint(m)]
    assert len(checkpoints) == 1
    assert session.messages.index(checkpoints[0]) == 4
    await manager.state.aclose()
