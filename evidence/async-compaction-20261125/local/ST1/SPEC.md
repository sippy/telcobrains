# ST1 — Async Compaction Contract & Implementation-Ready Spec

Worktree: `/home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST1`
Branch: `st/async-compaction-20261125/local/ST1` @ base `540fe997` (telcobrains)
Host: Super-SIP-Server | Scope: contract + test design only — **no feature code** in ST1.

Legend: **[V]** = verified current behavior (file:line in this checkout) · **[P]** = proposed design.

---

## 1. Triggers: soft vs hard

**Verified (current behavior):**
- **Soft trigger (idle TTL)**: `AutoCompact` [V `nanobot/agent/autocompact.py:27`] fires when a
  session is idle ≥ `session_ttl_minutes` (default 15, 0 = disabled [V `nanobot/config/schema.py:238`]),
  scanned every `idle_compact_check_interval_seconds` (default 60 [V schema.py:244]) by
  `_check_expired_sessions_if_due` [V `nanobot/agent/loop.py:1468`]. It is opportunistic:
  no token-pressure measurement; expired + unarchived + not active.
- **Hard trigger (context pressure)**: `_compact_request_history` [V `nanobot/agent/context_governance.py:929`]
  runs **synchronously inside the turn** when the projected request exceeds the input budget;
  on failure raises `ContextWindowExceededError` (turn fails).
- **Manual**: `/compact` and `/compact --dry-run` [V `nanobot/command/builtin.py:275`];
  SDK `compact_session` / `compact_idle_session` [V `nanobot/sdk/clients.py:149,166`].
- **Provider-native**: `ProviderCompactionEvents` [V `nanobot/providers/compaction.py:30`]
  settles provider-issued continuations across one retry chain; out of scope for this design
  except that a background job must never race a provider-native compaction of the same session.
- Compaction reasons are the closed set `idle | context_pressure | manual | provider_native`
  [V `nanobot/events.py:59`].

**Proposed:**
- **[P] Soft trigger gains a token-based arm**: schedule a background compaction when the
  estimated replay prompt tokens for a session cross a soft threshold
  (default: `max(80% of input budget, floor)`) measured via the existing
  `estimate_session_prompt_tokens` / `_session_prompt_probe` seam [V memory.py:1369,1789].
  The idle-TTL arm is retained unchanged as the second soft arm; either arm schedules the
  same job type.
- **[P] Hard trigger semantics unchanged**: context-pressure compaction stays inline and
  synchronous inside the turn; it is the *fallback* for any session the background pipeline
  has not finished (see §7).
- **[P] New trigger value** `"background"` added to the `CompactionReason` union; `"idle"`
  remains for the TTL arm. Wire/back-compat handled in §9.

## 2. Immutable committed snapshot & identity

**Verified:**
- Each session has a `generation` (changed on reset/import/new session) and a `revision`
  [V `nanobot/session/state.py:288,331,376`]. `SessionIdentity(session.generation, policy)`
  is exposed for admission.
- `SessionStateManager.commit_summary(source, summary, archive_end)` [V state.py:832] is
  the single summary-commit seam: it revalidates inside the session write transaction that
  `generation` is unchanged **and** `messages[:archive_end]` still equals the snapshot prefix
  taken at plan time; otherwise `SessionConflictError("summarized history was replaced")`.
  It also clears `provider_state` in the same change.

**Proposed (async compaction snapshot contract):**
- **[P] CompactionSnapshot** captured atomically at plan time (under the session lock):
  `(session_key, generation, revision, archive_start, archive_end, prefix_fingerprint,
  messages_count)` where `prefix_fingerprint` = (count, hash of role/tool_call_id/content
  digest of `messages[:archive_end]`) — the existing prefix equality check subsumes it;
  the fingerprint makes stale rejection observable in logs/status without deep equality cost.
- **[P] A snapshot is immutable**: the job may only commit against the exact
  `(generation, revision, prefix_fingerprint)` triple. Any mismatch → job result discarded
  (see §5); the snapshot is never mutated in place and never reused across generations.
- **[P] Identity on the wire**: lifecycle events carry `compaction_id` (existing,
  [V events.py:63]) plus the snapshot's `generation` so clients can correlate a result
  with the session generation that produced it.

## 3. One pending job per session; bounded global concurrency

**Verified:**
- Idle archival already dedups per session via `AutoCompact._archiving: set[str]`
  [V autocompact.py:40,106,122]; per-session serialization via
  `Consolidator.get_lock(session_key)` [V memory.py:1247], shared with turns.
- **No global bound**: `schedule_background` [V loop.py:1888] spawns unbounded
  `asyncio.create_task` per eligible session per scan.

**Proposed:**
- **[P] Pending-job registry** in `AutoCompact`: `dict[session_key -> BackgroundCompactionJob]`
  replacing the bare `_archiving` set. A job exists from scheduling to terminal event.
  Trigger while a job is pending/running for a key → **coalesce, never enqueue a second job**
  (same key, at most one job, one in-flight).
- **[P] Global concurrency bound**: `CompactorConfig.max_background_compactions`
  [P schema.py:102] (default 2, `ge=1`), enforced by a single `asyncio.Semaphore` owned by
  the agent loop. Eligible sessions beyond the bound stay *queued* (registry entry with
  `queued` status) and are admitted in FIFO order as slots free; queue is capped
  (default 8 per process) — overflow is a logged skip, not an unbounded backlog.
- **[P] Admission ordering**: a turn always wins the session lock (existing behavior —
  compaction waits on `get_lock`); queued jobs are revalidated (still expired/over-threshold,
  not already-compacted) on admission, mirroring the existing post-lock recheck
  [V autocompact.py:144-152].

## 4. Queue / publication ownership

**Verified:**
- `compact_idle_session` [V memory.py:1815] is the single owner of one compaction's
  lifecycle: it emits `started`, performs the work, emits exactly one terminal phase
  (`succeeded|failed|cancelled`), all under the session lock; the staged path runs all
  stages without publishing until the caller commits [V memory.py:1702].
- Event publication uses `shield_and_drain` so a successful commit is not lost to caller
  cancellation [V providers/compaction.py:55, context_governance.py:1035].

**Proposed:**
- **[P] Single-writer rule**: exactly one task — the job that holds the session lock — may
  emit any lifecycle event for a given `compaction_id`; the job that emits `started` owns the
  terminal event. Scheduler, queue, and status reader are read-only with respect to events.
- **[P] Commit ownership**: only that same job may call `commit_summary` for its snapshot.
  The commit happens *inside* the session-lock section, after the stale guard (§5) passes —
  same ordering as today's synchronous path [V memory.py:1904-1930].
- **[P] Publication is terminal-gated**: the summary is visible to turns (via
  `_last_summary` metadata + transcript checkpoint) only after the `succeeded` event is
  emitted; no partial/staged intermediate summaries are ever published (existing staged
  behavior [V memory.py:1702] is extended, not changed).
- **[P] Shutdown drain**: background jobs are tracked via `schedule_background` /
  `_background_tasks` [V loop.py:1888-1894] and drained on shutdown; a job cancelled by
  drain emits `cancelled` (existing pattern [V providers/compaction.py:82-83]) and must not
  commit.

## 5. Stale-result guards

**Verified (existing guard):**
- `commit_summary` rejects when `generation` changed or `messages[:archive_end]` was
  replaced [V state.py:832-843]. **Append after `archive_end` does not invalidate** the
  commit (prefix-only equality) — retained tail semantics.
- Idle path rechecks expiry / already-compacted / floor-blocked after acquiring the lock
  [V autocompact.py:144-152]; skip is recorded via `_min_tail_skip` marker with
  `expected_generation` CAS [V memory.py:1873-1880].

**Proposed (job-lifetime guards, all evaluated at commit time, under the lock):**
1. **Append preserved** — new messages after `archive_end`: **allowed**; commit proceeds;
   tail is retained in the projected replay (existing staged-replay check
   `_staged_replay_fits` [V memory.py:1765] is rerun on the *current* messages at commit).
2. **Reset / new generation** — `session.generation != snapshot.generation`: **rejected**,
   result discarded, terminal event `failed` with reason `stale:reset`.
3. **Prefix replacement** — fingerprint or prefix equality fails for `[0:archive_end]`:
   **rejected**, reason `stale:replaced`.
4. **Competing compaction** — another compaction (idle, manual, turn, or provider-native)
   already committed in between: prefix has changed (checkpoint inserted), so rule 3 fires;
   reason `stale:competed`. Job yields, no retry in the same generation.
5. **Provider-state conflict** — if a turn established new `provider_state` after the
   snapshot, commit's existing `provider_state = None` clear is gated: reject
   (`stale:provider_state`) rather than wiping a live provider conversation. **[P]**
   (new guard; today's commit clears unconditionally — flag as behavior change, see
   SUPERTURN.md unresolved items).
On any rejection: no commit, no journal append, no skip-marker write, `cancelled`/`failed`
event with the reason, job released, re-schedulable on a later scan if still eligible.

## 6. Cancellation, shutdown, fallback, failure

**Verified:**
- Cancellation inside `compact_idle_session` emits `cancelled` and propagates
  [V memory.py:1914-1923]; staged compaction is wrapped in `asyncio.timeout(_STAGED_MAX_SECONDS)`
  and retains history on timeout [V memory.py:1681-1688].
- Failure (empty summary) emits `failed`, returns `None`, retains history [V memory.py:1924-1930].
- Dry run never commits/emits but does real provider inference [V memory.py:1986-2072].

**Proposed:**
- **[P] Job cancellation** (user cancel, session delete/reset, or shutdown): cancel → drain
  → `cancelled` event; lock released; registry entry removed; no commit (guards make
  commit-after-cancel impossible even if a task races the drain).
- **[P] Shutdown**: stop() drains via existing `_background_tasks` [V loop.py:1895];
  in-flight jobs finish-or-cancel within a bounded grace (reuse `_STAGED_MAX_SECONDS`-class
  bound); queued jobs are dropped with `cancelled` (no work started).
- **[P] Failure/fallback**: provider error or empty summary → `failed` event, history
  untouched, **at most one retry** of the summarizer (config `background_retry`, default 1);
  after final failure the session is left for the next trigger arm (idle TTL re-scan, or the
  hard in-turn compaction as ultimate fallback). No retry storm, no per-attempt lifecycle
  pairs (one pair per job; retry is an internal provider call counted in telemetry).
- **[P] No partial publication** on any failure class; original history is always replayable.

## 7. Safe next-turn application

**Verified:**
- Turns and compaction share the per-session lock [V memory.py:1247; autocompact.py:144];
  `AutoCompact.prepare_session` [V autocompact.py:176] resolves the summary for a turn,
  preferring the owner-issued in-memory draft over persisted `_last_summary`
  [V session/summary.py:51].
- The context governor rebuilds the request from summary + retained tail + delta each turn
  [V context_governance.py:975-992].

**Proposed:**
- **[P] Turn starts while job pending**: turn acquires the lock first and proceeds with the
  *uncompacted* history (soft trigger is non-blocking by contract). The queued/pending job
  revalidates after the turn (see §3 admission recheck) — typical outcome: re-plans against
  the longer transcript or no-ops.
- **[P] Turn starts after success**: `prepare_session` picks up the committed summary via
  the existing `_last_summary` path — **no new mechanism**; the contract is that `succeeded`
  precedes any turn that may see the summary, which the single-writer rule (§4) guarantees
  because commit and event emission are ordered inside one lock section.
- **[P] Turn during job**: impossible while the job holds the lock; the turn waits (bounded
  by the job's own timeout), preserving the existing "idle compaction and turns share one
  transcript boundary" invariant [V autocompact.py:153].
- **[P] Provider-native compaction of the same session**: if the turn's provider path issues
  a native compaction, the background job's commit is rejected by guard §5.3/5.5 (checkpoint
  inserted / provider_state set) — no double-apply.

## 8. Unchanged: manual & dry-run

**Verified contract (must remain byte-for-byte behaviorally identical):**
- `/compact` [V builtin.py:275] runs synchronously in-turn with the shared compaction
  runtime (`compaction_runtime_for_session` [V loop.py:303]).
- `/compact --dry-run` runs a real compactor call with `persist=False` and no publication
  effects [V memory.py:1986-2072].
**[P] Invariants preserved**: manual/dry-run never create registry entries, never take the
global semaphore, and are not blocked by it. Manual compaction during a pending background
job simply serializes on the session lock (existing).

## 9. Separate authorized local compactor

**Verified:**
- `CompactorConfig.model_override` [V schema.py:102] selects a dedicated compactor preset
  (validated against `model_presets` [V schema.py:627-629]); `select_compaction_runtime`
  [V loop.py:284] resolves it and, when a dedicated compactor is configured, offers
  **no tools** (`no_tool_contract=True`, `tools=[]`) [V loop.py:1376-1382].
- Compactor input budget math: `compactor_input_budget` [V memory.py:1251].

**Proposed:**
- **[P] Background jobs use exactly this seam** — `compaction_runtime_for_session(session)` —
  so the local compactor (e.g., local-qwen-sglang preset) is the only model a background job
  may call; no fallback chain is offered to background compaction (hard-fail per §6).
- **[P] Authorization rule**: the compactor preset is compaction-scoped; it must not be
  reachable from turns, and background jobs must not use the foreground runtime when a
  compactor override is configured (enforced by the existing selector; add an acceptance
  test asserting the provider/model recorded in telemetry equals the compactor preset).

## 10. Latency / overlap pilot metrics

**Verified:** `CompactionCallTelemetry` [V memory.py] records per-stage `elapsed_s`,
`provider_calls`, `usage`; `CompactionPreview` [V memory.py:1182] for dry runs; replay
prompt before/after estimates logged post-success [V memory.py:1941-1970].

**Proposed (pilot fields, structured log + job status):**
- `queue_wait_s` (scheduled → admitted), `run_s` (admitted → terminal),
  `overlap_with_turn` (bool: turn held/waited on this session's lock during the job),
  `turn_latency_delta_ms` (next turn on this session vs. same-session baseline, best effort),
  `stale_rejections` count by reason, `provider_calls`/`usage` (existing).
- **[P] Pilot gate (advisory)**: background `run_s` p50 ≤ 2× dry-run median for the same
  history size; overlap-induced turn p95 regression < 250 ms; stale-rejection rate < 5% of
  jobs. These are pilot *observations*, not hard runtime limits.

## 11. WebUI: persistent Background-compaction toggle (default Off)

**Verified:**
- Persistent WebUI settings patch a bounded whitelist of config leaves via
  `RUNTIME_CONFIG_PATHS` [V `nanobot/webui/settings_runtime.py:27`]; existing compactor
  leaves: `agents.defaults.compactor.{model_override,next_turn_input_reserve_tokens,
  min_verbatim_tail_tokens}`.
- Compaction lifecycle reaches the WebUI as stable `context_compaction` wire events
  (summary-free) [V outbound_wire.py:249], projected in the transcript
  [V webui/transcript.py:1181] and **replayable on reconnect**
  [V webui/transcript_replay.py:297].
- No existing "background compaction" setting exists (the WebUI `background.py` module is
  the background *image*, unrelated [V webui/background.py:1]).

**Proposed:**
- **[P] New persistent leaf**: `CompactorConfig.background_enabled: bool = False`
  (alias `backgroundEnabled`) [P schema.py:102]; added to `RUNTIME_CONFIG_PATHS` as
  `agents.defaults.compactor.background_enabled` [P settings_runtime.py:29].
  Default Off; toggling is a config patch (existing persistence/reload machinery).
- **[P] Off behavior (default)**: no background jobs are scheduled (registry stays empty,
  semaphore never taken); idle-TTL background arm and token-soft arm are inert; **manual
  `/compact`, dry-run, and the hard in-turn trigger are unaffected** (they never consult the
  toggle). Off must be observable: status surface reports `background: "off"`.
- **[P] Lifecycle/status/reconnect trustworthiness** (for later implementation):
  - Lifecycle: existing `started/succeeded/failed/cancelled` event pairs, extended with
    `mode: "background" | "idle" | "manual" | "turn" | "provider_native"` in
    `encode_context_compaction` (back-compat: omitted when absent) [P outbound_wire.py:249].
  - Status: a read-only per-session status (registry state: queued/running/last terminal
    + reason + snapshot generation) exposed through the existing WebUI status surface;
    derived only from registry + last lifecycle event, never from provider state.
  - Reconnect: no special state to rehydrate — the transcript replay already includes
    `context_compaction` events [V transcript_replay.py:297], so a reconnecting client sees
    the same lifecycle pairs; the status endpoint supplies the *current* pending state.

## 12. Exact code seams (implementation targets)

| Seam | File:line (verified) | Change class |
|---|---|---|
| Job registry, arms, queue, admission | `nanobot/agent/autocompact.py:27` (`AutoCompact`), `check_expired:87`, `_archive:131`, `prepare_session:176` | extend |
| Global semaphore + scheduling | `nanobot/agent/loop.py:1888` (`schedule_background`), `1460` (`_idle_compact_check_due`), `1468` (scan), `521` (AutoCompact wiring) | extend |
| Plan/execute/commit pipeline | `nanobot/agent/memory.py:1555` (plan), `1667` (execute), `1702` (stages), `1815` (compact_idle_session), `1801/1913` (commit), `1986` (dry-run) | extend (new async job wrapper reusing these; no behavior change to sync path) |
| Snapshot identity & stale guards | `nanobot/session/state.py:832` (`commit_summary`), `376` (SessionIdentity), `614/648` (expected_generation CAS) | extend (fingerprint, guard reasons, provider_state guard) |
| Hard trigger (unchanged) | `nanobot/agent/context_governance.py:929` | none |
| Events contract | `nanobot/events.py:59` (reason union), `63` (ContextCompactionEvent) | extend (new reason `background`, optional `mode`/status fields) |
| Config | `nanobot/config/schema.py:102` (`CompactorConfig`), `238` (TTL) | extend (new leaves: `background_enabled`, `max_background_compactions`, `background_retry`) |
| WebUI settings | `nanobot/webui/settings_runtime.py:27` (RUNTIME_CONFIG_PATHS) | extend (whitelist entry) |
| WebUI wire/status | `nanobot/webui/outbound_wire.py:249`, `webui/transcript.py:1181`, `webui/transcript_replay.py:297` | extend (mode field; status read-only) |
| Manual / SDK (unchanged) | `nanobot/command/builtin.py:275`, `nanobot/sdk/clients.py:149,166` | none |
| Provider-native (unchanged) | `nanobot/providers/compaction.py:30` | none |

## 13. Explicit non-goals for ST1

No feature code, no config defaults changed in code, no live setting mutation, no pushes,
no jobs/descendants, no other hosts. All of the above is contract text for the ST2+
implementation. Acceptance tests are specified in `TEST-DESIGN.md` (also not executed here).
