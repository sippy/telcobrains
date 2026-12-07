# ST1 — Async Compaction: Acceptance Test Design

Companion to `SPEC.md`. All tests are **deterministic**: fake provider/runtime (no real
LLM calls), no wall-clock sleeps (monkeypatched clocks / `asyncio.Event` ordering), seeded
randomization only for fuzz-style interleavings. Baseline fixtures: existing suites
`tests/agent/test_autocompact_unit.py`, `tests/agent/test_auto_compact.py`,
`tests/agent/test_compaction_serialization.py`, `tests/command/test_compact_command.py`,
`tests/agent/test_consolidator.py` (all verified present in this worktree).

Convention: **[new]** = new test; **[keep]** = existing test must pass unmodified.

## A. Trigger & scheduling

- **[new] A1 token-soft arm schedules**: fake runtime with estimated prompt at 85% of
  budget → scan schedules one background job; at 70% → none. TTL arm unchanged.
- **[keep] A2** `test_default_ttl_disables_idle_compaction` etc. (autocompact_unit) —
  Off-toggle equivalence: with `background_enabled=False` (default), token-soft arm is inert
  even past threshold; registry empty; no semaphore acquisition (assert via instrumented
  fake semaphore).
- **[new] A3 toggle On**: patch via the `RUNTIME_CONFIG_PATHS` surface
  (`agents.defaults.compactor.background_enabled`) → arm active; toggle back Off → queued
  jobs dropped with `cancelled` terminal, no in-flight job started.

## B. One pending job per session; bounded global concurrency

- **[new] B1 coalescing**: N concurrent trigger calls for the same key (N=10,
  `asyncio.gather`) → exactly **one** registry entry / one `started` event / one terminal.
- **[new] B2 global bound**: 8 eligible sessions, `max_background_compactions=2` →
  at most 2 jobs in-flight at any instant (instrumented counter, sampled on every
  event); remaining 6 stay queued FIFO; as slots free, next in FIFO order is admitted
  (admission order asserted by `compaction_id` sequence).
- **[new] B3 queue cap**: `queue_capacity=8` overflow → 9th+ eligible sessions get a
  logged skip, no unbounded growth (registry size bounded).
- **[keep] B4** `test_session_already_in_archiving_skips` (autocompact_unit) — still holds
  with the registry replacing the set.
- **[new] B5 admission revalidation**: session refreshed (new message) while queued →
  admitted job revalidates and no-ops (already-compacted / no-longer-eligible path),
  never commits against the pre-queue snapshot.

## C. Stale-result guards (deterministic interleavings)

Harness: plan+snapshot under lock; interleave a session mutation; then attempt the commit.
Ordering via `asyncio.Event`, no sleeps.

- **[new] C1 append preserved**: after snapshot, append 5 messages after `archive_end`
  → commit **accepted**; projected replay = summary + retained tail + appended delta
  (assert transcript shape); `succeeded` emitted.
- **[new] C2 reset rejected**: `reset_session` (new generation) after snapshot → commit
  raises `SessionConflictError`, mapped to reason `stale:reset`; history of the new
  generation untouched; `failed` event with reason; registry cleared.
- **[new] C3 prefix replacement rejected**: mutate one message in `[0:archive_end]`
  (fingerprint mismatch) → `stale:replaced`; no commit.
- **[new] C4 competing compaction rejected**: a synchronous `compact_idle_session`
  commits first; background job's commit then fails (`stale:competed`); exactly one
  summary checkpoint exists in the transcript (assert count of
  `is_summary_checkpoint` messages == 1).
- **[new] C5 provider-state conflict**: turn sets new `provider_state` after snapshot →
  background commit rejected (`stale:provider_state`) and does **not** clear the live
  `provider_state`.
- **[keep] C6** existing `commit_summary` conflict behavior (state.py guards) — unchanged.

## D. Cancellation / shutdown / failure

- **[new] D1 mid-run cancel**: cancel the job while the fake summarizer is awaiting an
  event → drains, `cancelled` terminal, no commit, lock released (acquirable),
  registry entry removed; next scan may reschedule.
- **[new] D2 shutdown drain**: `stop()` with 1 in-flight + 3 queued → in-flight
  finish-or-cancel within grace; queued dropped with `cancelled`; all terminal events
  emitted; no commits after stop; process drains cleanly.
- **[new] D3 failure**: summarizer returns `None` → `failed`, history byte-identical
  (hash compare), one retry attempted (fake call count == 1 + `background_retry`),
  then job terminates; no second lifecycle pair for the retry.
- **[new] D4 provider exception** → same as D3; exception does not escape the job
  (registry still cleared — leak check).
- **[keep] D5** `test_compaction_waits_for_active_sdk_turn_and_preserves_reply` and
  `test_sdk_turn_waits_for_running_idle_archive_and_uses_its_summary`
  (test_compaction_serialization) — invariants carry over to background jobs.

## E. Safe next-turn application

- **[new] E1 turn during pending job**: turn acquires lock first (event-gated) and
  completes on uncompacted history; job revalidates after and either re-plans or no-ops;
  no double summary; reply preserved.
- **[new] E2 summary visible after success**: after `succeeded`, next turn's
  `prepare_session` returns the committed summary (existing `_last_summary` path);
  assert request input contains summary checkpoint, not the archived prefix.
- **[new] E3 ordering**: for every `compaction_id`, `started` < terminal in the event
  recorder, and `succeeded` strictly before any turn that observes the new summary
  (single-writer rule, §4 of SPEC).
- **[new] E4 provider-native race**: provider-issued native compaction during the job →
  background commit rejected (C4/C5 path); native continuation wins.

## F. Manual / dry-run unchanged

- **[keep] F1** all of `tests/command/test_compact_command.py` unmodified.
- **[keep] F2** dry-run behavior: `compact_idle_session_dry_run` discards result, no
  events, real call (existing dry-run tests).
- **[new] F3** manual `/compact` while a background job is pending → serializes on the
  session lock; exactly one checkpoint; background job then rejects as stale (C4).
- **[new] F4** manual/dry-run never touch the registry or the global semaphore
  (instrumented asserts stay at zero).

## G. Separate authorized local compactor

- **[new] G1** with `compactor.model_override` set to a local preset: background job's
  telemetry records provider/model == preset; `no_tool_contract=True`, `tools=[]`
  (assert via fake provider request capture).
- **[new] G2** background job must **not** fall back to the foreground runtime or a
  fallback chain: fake compactor preset failure → job fails (D3), no other model invoked.
- **[keep] G3** `tests/agent/test_compactor_routing.py`, `test_compactor_no_tools_wire.py`.
- **[new] G4** config validation: unknown compactor preset rejected at load
  (existing validator, schema.py:627) — keep test.

## H. Race / atomicity (deterministic fuzz)

- **[new] H1 interleaving invariant fuzz**: seed `random.Random(k)` for k in 1..20; each
  round, 20 randomly ordered operations from {append, reset, start-job, commit-job,
  turn, manual-compact} on one session → invariants after every round:
  (i) ≤ 1 live summary checkpoint per generation, (ii) transcript append-only within a
  generation, (iii) every `compaction_id` has exactly one terminal event, (iv) no
  `SessionConflictError` escapes to the event loop (all mapped to reasons), (v) lock never
  held across an await boundary outside a lock section (no deadlock: bounded timeouts).
- **[new] H2 commit atomicity race**: two concurrent `commit_summary` with the same
  `archive_end`, different summaries, same snapshot → exactly one succeeds (gather over
  50 iterations, seeded); loser gets `SessionConflictError`; transcript has exactly one
  checkpoint.
- **[new] H3 event-pair recorder**: all lifecycle assertions above run through one
  `RecordingEventSink` with a global ordering log; asserts: no orphan terminal, no
  duplicate terminal, `started` precedes terminal per id, terminal phase in the closed set.

## I. WebUI toggle / lifecycle / status / reconnect

- **[new] I1** default config → `background_enabled is False`; no whitelist mutation
  needed; toggle patch round-trips through `settings_runtime` (persist + reload).
- **[new] I2** wire: `encode_context_compaction` includes `mode` for background jobs;
  legacy events (no mode) still decode (back-compat fixture).
- **[new] I3** reconnect replay: transcript replay set already contains
  `context_compaction` (transcript_replay.py:297) — assert a background lifecycle pair
  survives `compact_legacy_records` / replay filtering unchanged.
- **[new] I4** status endpoint (contract test against the fake registry): returns
  queued/running/last-terminal + reason + snapshot generation per session; derived only
  from registry + last event (no provider state reads); Off → `background: "off"` and
  empty per-session state.

## J. Pilot metrics

- **[new] J1** telemetry capture: `queue_wait_s`, `run_s`, `overlap_with_turn`,
  `stale_rejections` present with correct values under the C/D/E harnesses (fake clock).
- **[new] J2** gate check is a pure function: given a metric batch, returns advisory
  pass/fail per SPEC §10 thresholds (deterministic table test).
- **[keep] J3** existing replay-metrics logging path (memory.py:1941) unchanged for
  synchronous compactions.

## K. Coverage map (SPEC section → tests)

| SPEC § | Tests |
|---|---|
| 1 triggers | A1–A3, B5 |
| 2 snapshot/identity | C1–C5, H1, H2 |
| 3 job/concurrency | B1–B5 |
| 4 ownership/publication | E3, H3, F3 |
| 5 stale guards | C1–C5 |
| 6 cancel/shutdown/failure | D1–D4 |
| 7 next-turn | E1–E4, D5 |
| 8 manual/dry-run | F1–F4 |
| 9 compactor | G1–G4 |
| 10 metrics | J1–J3 |
| 11 WebUI | I1–I4, A2, A3 |
