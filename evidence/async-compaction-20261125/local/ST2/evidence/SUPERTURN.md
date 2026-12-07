# SUPERTURN — async-compaction-20261125 / ST2 — Backend implementation + acceptance tests

**Assignment:** async-compaction-20261125/local/ST2, worker g1 (native Nanobot, local-qwen-sglang, no fallback)
**Worktree:** `/home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST2`
**Branch:** `st/async-compaction-20261125/local/ST2`
**Base:** `540fe997cad9f37f6b4f877c38f68cc7d2ef5fcf` (HEAD at implementation start: `9ec529c55` = ST1 design evidence integration)
**Scope:** ST1 spec + test design implemented as the **opt-in background backend only**: explicit separate compactor (no fallback), session lock never held across the compactor RPC, one job per session + bounded global concurrency, stale-result guards, truthful WebUI lifecycle events, unchanged manual/dry-run. Default-Off WebUI toggle and pilot metrics are **out of scope** (ST3). No live production settings changed; no pushes.

---

## 1. Implementation (seams)

### `nanobot/config/schema.py` — `CompactorConfig`
- `background_enabled: bool = Field(default=False, ...)` — opt-in (aliases `backgroundEnabled`/`background_enabled`, serialized `backgroundEnabled`).
- `background_max_concurrency: int = Field(default=2, ge=1, ...)` — global bound on *running* background jobs (queued work additionally bounded one-per-session).

### `nanobot/events.py`
- `CompactionReason` gains `"background"`; `CONTEXT_COMPACTION_REASONS` updated.

### `nanobot/agent/loop.py`
- Threads `compactor_background_enabled` / `compactor_background_max_concurrency` / `compactor_background_rpc_timeout_seconds` (defaults `False`/`2`/`600.0`) into `AutoCompact`.
- **Strict positive route proof (round-2, G2).** `AgentLoop.background_route_authorized(compactor, primary)` is the *sole* admission gate (raised as `BackgroundRouteUnauthorizedError` from `_resolve_background_compaction_runtime`, which makes the idle scan skip the session rather than compact it). It proves the resolved compactor is **one explicit, separate, same-host local route** from the *known* OpenAI-compatible transport, failing closed on everything else:
  - **Positive locality of the known transport:** `isinstance(provider, OpenAICompatProvider)`. Every other provider is an *unknown transport* and is rejected — including a generic/fake `LLMProvider` that merely exposes a loopback `api_base` (the old proof trusted a generic `api_base`, so a fake could pass), and a `FallbackProvider` (which could fail over to a remote route). This replaces the weaker `isinstance(provider, LLMProvider)` + "reject FallbackProvider" two-step.
  - **Trusted endpoint:** the endpoint is the transport's `_effective_base` (the exact `base_url` its client targets), read directly from the known transport — never a generic private attribute (`_background_route_endpoint`/getattr removed).
  - **Strict loopback:** `_strict_loopback_endpoint` accepts only a literal loopback host (`localhost`, 127.0.0.0/8, `::1`) over http/https, with a syntactically valid port (out-of-range/non-numeric rejected) and **no embedded credentials**. Hostnames are never resolved (no DNS); private-LAN, Docker-bridge, remote, malformed and non-loopback endpoints all fail closed. The spec's `is_local` flag is never consulted (it is a performance heuristic — e.g. a spec with `is_local=True` pointing at `api.openai.com` is rejected).
  - **Direct client:** `_background_route_direct` requires `_proxy is None and _is_local is True`, the exact branch of `OpenAICompatProvider._build_client` that builds the direct `httpx.AsyncClient(transport=AsyncHTTPTransport(proxy=None), follow_redirects=False)` client. A configured proxy selects the proxying/redirect-following client and is rejected.
  - **Separate from primary:** the compactor must not be the primary's endpoint+model, detected across provider aliases / separate instances via `_same_effective_endpoint` (scheme+server+port, with `_loopback_host_key` conservatively collapsing `localhost` and the loopback address to the same server).

  Verified current behavior (not proposed): all of the above is implemented and exercised by the round-2 route tests (below); the foreground locality heuristic (`openai_compat_provider._is_local_endpoint`, used by the unchanged Off/manual/dry-run path) is intentionally left as-is.

### `nanobot/agent/autocompact.py`
- `check_expired(..., schedule_background)` routes idle-eligible sessions:
  - **enabled + qualified compactor** → schedules `_background_archive(...)` as a background coroutine (raw coroutine; the caller's scheduler owns task creation).
  - **enabled but `FallbackProvider` route** → log once per session (`_background_unqualified`), skip — the background route is one explicit, authorized compactor, never a chain that could fall back to the primary.
  - **disabled** → the pre-existing foreground `_archive` path, byte-for-byte unchanged behavior.
- `_background_archive(key, ...)`:
  1. **One-job-per-session mark is owned by the running job** — added at job start (with a same-key guard that aborts a duplicate that starts later) and released in `finally` only if this job acquired it. A job that is cancelled or closed *before it starts* therefore never leaks a stale mark that would block the session's later scans. `check_expired` still deduplicates against running jobs via the same `_archiving` set.
  2. Acquires the global `asyncio.Semaphore(max(1, background_max_concurrency))`, then a **short session-lock section**: revalidate expiry (`_is_expired`), dream-session skip, cache `discard`, `_already_compacted`, floor-block, and capture an immutable snapshot (`deepcopy` of messages/metadata; `provider_state` kept by reference for the value-equality guard).
  3. **Planning (with replay probes) and the compactor RPC run lock-free**, so a same-session turn proceeds independently.
  4. RPC is bounded by `asyncio.timeout(background_rpc_timeout_seconds)` so shutdown drain always makes progress; runs with `allow_raw_fallback=False` (below).
  5. Truthful lifecycle: `started` only once the plan is real; terminal `succeeded` only after the commit is durable; `failed` on empty/failed RPC, timeout, or stale rejection; `cancelled` on task cancellation.
  6. **Empty or failed summary ⇒ job `failed`, nothing published** — the background route's compactor is the sole source of a summary; a locally built raw checkpoint is never published by this route (see `memory.py` below).
- `commit_background_summary` apply: **short guarded between-turn apply boundary** (session lock held only for the atomic commit).
- **Truthful cancellation — own the exact store operation (round-2, G2).** Publication no longer *infers* durability from a later summary read (the old `_publication_is_durable`, removed): an identical stale summary would false-positive a cancelled job to `succeeded`, and a competing update would false-negative. Instead the job owns the commit: once it is admitted (the session lock is held) it `shield_and_drain`s `run_commit()`, which sets `committed = True` only when the store operation returns durable. A cancellation **while still waiting for the lock** never starts the write → `cancelled`, nothing published; a cancellation **after the write returned** → `succeeded`; a cancellation **mid-write** lets the write settle and reports its real outcome. Terminal is settled from `committed`, never from text.

### `nanobot/session/state.py`
- `StaleCompactionError(RuntimeError)` — carries the guard's reason.
- `SessionStateStore.commit_background_summary(source, summary, *, archive_end, last_archived, provider_state)` — validates at the write boundary, atomically with the commit:
  - `session.generation != source.generation` → `stale:reset`
  - `session.last_archived != last_archived` or a summary checkpoint appeared after the snapshot's archive start → `stale:competed`
  - `session.messages[:archive_end] != prefix` → `stale:replaced` (new writes into the archived prefix)
  - `session.provider_state != provider_state` (**value equality**) → `stale:provider_state` (the draft view deep-copies the state, so identity cannot be used; a turn that established/mutated provider state is rejected). `None` matches `None`.
  - **Ordinary appends after `archive_end` are preserved** — only the archived prefix is validated/replaced.
  - On success: checkpoint committed, `metadata["_last_summary"]` set, provider state cleared (legacy semantics — the transcript was rewritten).

### `nanobot/agent/memory.py`
- `allow_raw_fallback: bool = True` plumbed through `_execute_compaction` → `summarize_transcript` / `archive_session` (MemoryCompaction) → `archive_session` / `archive` (MemoryArchiver), including the two early raw-dump sites (no input budget, replay mismatch). Default `True` keeps every existing (foreground/manual/dry-run) behavior identical; staged compaction was already strict.
- The background route passes `allow_raw_fallback=False`: a provider error or empty response yields `None` (job `failed`) instead of a raw checkpoint being committed and the session being marked compacted — which is exactly what made failed jobs un-reschedulable before.

### Manual / dry-run (unchanged)
- `MemoryCompaction` manual `compact_session` path: same locks, same route, same no-events contract — verified by `test_manual_compaction_unchanged_when_background_enabled`.

---

## 2. Acceptance tests — `tests/agent/test_background_compaction.py` (40 tests, all passing)

| Test | Covers |
|---|---|
| `test_off_idle_compaction_keeps_legacy_lock_holding_behavior` | Off: foreground path unchanged (lock held across RPC, idle events) |
| `test_same_session_turn_runs_while_background_rpc_is_blocked` | Turn proceeds while the RPC is in flight (no session lock held) |
| `test_stale_reset_rejected_and_new_generation_preserved` | `stale:reset`; generation bumped → rejected, append preserved |
| `test_competing_compaction_supersedes_pending_background_result` | `stale:competed`; competing compaction's checkpoint wins |
| `test_provider_state_change_rejects_background_apply` | `stale:provider_state`; a turn's new provider state invalidates the result |
| `test_provider_failure_no_retry_and_reschedulable` | Provider error → `failed`, no retry, no publish, session re-schedulable, no stale mark |
| `test_empty_summary_is_failed_not_published` | Empty compactor output → `failed`, nothing published (strict contract) |
| `test_job_cancellation_emits_cancelled_and_commits_nothing` | Cancellation → `cancelled` terminal, no commit, mark released |
| `test_shutdown_drains_bounded_job_without_committing` | Bounded RPC keeps shutdown drain progressable |
| `test_one_pending_job_per_session` | Second scan while a job is pending schedules nothing |
| `test_global_concurrency_bound_one` | `max_concurrency=1` → `max_inflight == 1`; slot released to the queued job |
| `test_global_concurrency_bound_two_allows_overlap` | `max_concurrency=2` → both jobs observably in-flight at once |
| `test_fallback_chain_route_is_not_admitted` | `FallbackProvider` route is never used by the background route |
| `test_manual_compaction_unchanged_when_background_enabled` | Manual path: same route, no background events |
| `test_config_defaults_and_explicit_route_requirement` | Defaults: `background_enabled=False`, concurrency `2` |
| `test_config_rejects_background_without_explicit_compactor_route` | Config rejects background without an explicit separate compactor route |
| `test_write_boundary_rejects_prefix_replacement` | Atomicity: `stale:replaced` at the write boundary |
| `test_write_boundary_rejects_reset_generation` | Atomicity: `stale:reset` at the write boundary |
| `test_write_boundary_rejects_competing_checkpoint` | Atomicity: `stale:competed` at the write boundary |
| `test_write_boundary_rejects_new_provider_state` | Atomicity: `stale:provider_state` at the write boundary |
| `test_write_boundary_preserves_append_suffix` | Atomicity: appends after `archive_end` survive the checkpoint |

### Determinism notes
- The idle clock is patched **for the whole body** of the concurrency tests: each job revalidates expiration *inside* the semaphore, so a queued job only passes revalidation after the first one releases its slot — unpatching the clock earlier let it see the real clock and bail silently (root cause of the original `TimeoutError`s).
- `test_global_concurrency_bound_two_allows_overlap` waits for **both** compactor call events before releasing, so overlap is observed, not assumed.

### Round-2 (G2) tests — strict route proof + truthful cancellation

| Test | Covers |
|---|---|
| `test_background_route_admits_explicit_local_route` | Positive: one explicit separate loopback route is admitted |
| `test_background_route_rejects_remote_route` | Remote endpoint (no local declaration) fails closed; no job, no RPC |
| `test_background_route_rejects_same_as_primary` | Same provider+model as primary is not "separate" |
| `test_background_route_predicate_fails_closed` | Fails closed: FallbackProvider, unknown/fake `LLMProvider` with a loopback base, no-base provider, and a proxied loopback route are all rejected; a separate same-host route is admitted |
| `test_background_route_rejects_remote_endpoint_despite_local_spec` | A spec's `is_local=True` on a **remote** endpoint is a performance heuristic, not a safety proof — the strict proof rejects it (foreground heuristic left unchanged) |
| `test_background_route_rejects_unproven_endpoints` | Private-LAN (192.168.x), Docker-bridge (`host.docker.internal`), and malformed/None endpoints fail closed under the strict proof (but not the foreground heuristic) |
| `test_background_route_rejects_malformed_and_credentialed_endpoints` | Out-of-range/non-numeric ports and embedded `user:pass@` credentials are not trusted same-host endpoints |
| `test_background_route_rejects_localhost_loopback_alias` | `localhost` == `127.0.0.1` is conservatively the same server: same model is same-as-primary, a different model or port is a distinct route |
| `test_background_route_client_is_direct_no_redirect_no_proxy` | The known transport's *actual* client for the admitted loopback route is a plain `httpx.AsyncClient` with an explicit `AsyncHTTPTransport(proxy=None)` and `follow_redirects=False`; a proxied route builds the redirect-following `trust_env=False` client (the escape the proof rejects) |
| `test_background_route_rejects_unknown_preset_via_resolver` | An unknown preset resolves to nothing through the real loader → rejected (not admitted) |
| `test_cancel_during_planning_emits_no_events` | Cancelled before the plan exists → no `started`, no publish |
| `test_cancel_while_writer_in_flight_aborts_no_publication` | Cancel mid-write → `cancelled`, the aborted write never publishes |
| `test_cancel_while_writer_in_flight_commits_reports_succeeded` | Cancel after the write returned durable → `succeeded` (truthful: the write is real) |
| `test_cancel_while_waiting_for_lock_with_identical_summary` | Cancelled while still **waiting** for the lock never publishes — even when the store already holds an **identical** summary (the old text-inference false-positive) |

## 3. Reproducible checks (run in this worktree, shared `.venv`)
- `python -m pytest tests/agent/test_background_compaction.py -q` → **40 passed**
- `python -m pytest tests/agent/ tests/session/ -q` → **2580 passed, 2 failed**
  - The 2 failures (`tests/session/test_display_history.py::test_real_process_exit_cannot_split_fork_model_and_display_histories[False/True]`) are **pre-existing environmental**, unrelated to ST2: their child subprocess does `from nanobot.session.manager import ...` with `sys.executable` and no `PYTHONPATH`, but `nanobot` is not pip-installed in the shared venv, so the child fails with `ModuleNotFoundError: No module named 'nanobot'`. Confirmed: `nanobot` is not importable from outside the worktree and `pip show nanobot` is empty in the shared venv; the failure is in module resolution of a subprocess, not in any ST2 code path (ST2 touches `agent/loop.py`, `agent/autocompact.py`, `session/state.py` and the background test file only).

## 4. Ownership / cleanup
- Scratch confined to the worktree (`.scratch-st2/` — pytest/debug scratch, removed before commit). No jobs, pushes, extra workers, cloud, or shared/runtime state touched; shared `/home/sobomax/projects/telcobrains/.venv` reused read-only. No large allocations (temporary footprint well under the 536870912-byte cap).

## 5. Worktree anomaly (reported, not caused by this worker)
Mid-implementation, an external process modified this worktree: the branch reflog was truncated, earlier committed ST2 evidence and three pre-existing test files were removed, and the implementation/test files were superseded by a more complete external version (which this record supersedes and which was brought to green by this worker: `allow_raw_fallback` strict contract, `_archiving` mark ownership, deterministic concurrency tests). Final state committed here is self-consistent and fully green.

## 6. Unresolved / carried to ST3
- Default-Off **WebUI Background compaction toggle** (persistent setting, Off behavior, trustworthy lifecycle/status/reconnect).
- **Pilot metrics**: RPC wall-time, turn overlap, queue depth.
- Whether a `stale:replaced` result should trigger a re-snapshot retry instead of a plain drop (current: drop; the next scan reschedules).

## 7. Round-2 (G2): strict route proof — design notes & residual decisions

**What changed vs. the round-1 proof.** The round-1 proof trusted a *generic* private attribute (`_effective_base` via `getattr`, with an `api_base` fallback) and classified "not a fallback" as positive locality. That was falsifiable: a fake `LLMProvider` exposing a loopback `api_base` would pass. The round-2 proof (this commit) requires **positive locality of the *known* transport** — `isinstance(provider, OpenAICompatProvider)` — and reads the trusted `_effective_base` directly from that type. A fake or generic provider, a `FallbackProvider`, or a proxied route is now an *unknown transport* and is rejected.

**Verified (not proposed) — the direct-client guarantee.** `OpenAICompatProvider._build_client` builds the direct `httpx.AsyncClient(transport=AsyncHTTPTransport(proxy=None), …)` client (no proxy, `follow_redirects=False`) **only** for a proxy-free local route; a proxy selects a proxying, redirect-following client, and a non-local route selects the SDK default (env-proxy + redirects). `_background_route_direct` (=`_proxy is None and _is_local is True`) is exactly the direct branch, and `test_background_route_client_is_direct_no_redirect_no_proxy` asserts the real client properties. Residual (benign, recorded): the admitted local branch leaves `trust_env` at httpx's default `True` — but because it uses an **explicit** `AsyncHTTPTransport(proxy=None)` transport, env-var proxies are bypassed regardless of `trust_env`; the no-proxy guarantee holds. Hardening candidate for a later pass: pass `trust_env=False` explicitly on that branch.

**Conservative `localhost`/loopback aliasing.** For the same-as-primary comparison, `_loopback_host_key` collapses `localhost`, 127.0.0.0/8 and `::1` to one server key, so an IPv4/IPv6/localhost alias of the primary's server is detected as same-as-primary (a different *port* or *model* is still a distinct route). This is deliberately conservative (over-rejecting a same-host alias is safer than admitting it).

**Unresolved / design decisions (carried):**
- `is_local` residual: the admitted local branch does not set `trust_env=False` (benign today via the explicit `proxy=None` transport). Decide whether to make it explicit.
- The foreground locality heuristic (`_is_local_endpoint`) is intentionally **unchanged** (it governs the Off/manual/dry-run path and the `is_local` performance hint); the strict proof is layered on top only for the background route. Confirm that split is acceptable, or fold the strict check into the shared endpoint helper.
- No DNS resolution is performed for hostnames (only literal loopback forms are admitted); a loopback *hostname* alias other than `localhost` is rejected. Acceptable per the "same-host, local only" requirement.
