# ST2 G3 — verification and correction record

Date: 2026-11-25 (19:17–19:45 MST), Super-SIP-Server, worktree
`/home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST2`,
branch `st/async-compaction-20261125/local/ST2`.

## Starting state (verified before editing)

- Host: `Super-SIP-Server`; HEAD = `e73e3f02366a1c1db5a9a955d392072a54854b61`
  ("Checkpoint ST2 backend correction candidate for verification", the
  controller's checkpoint of the 6-file patch + `inspect.getcoroutinestate`
  public API + lint fixes); status clean; no stashes.
- Reproduced the controller's report exactly:
  `tests/agent/test_background_compaction.py` → **5 failed / 28 passed**
  (test_off_idle_compaction_keeps_legacy_lock_holding_behavior,
  test_ongoing_turn_defers_publication_next_turn_sees_checkpoint,
  test_cancel_at_commit_is_truthful_no_partial_publication,
  test_global_admission_cap_counts_queued_jobs,
  test_global_admission_cap_allows_overlap_within_cap).

## Root causes and fixes (3 defects, 5 failures)

1. **Off path never exercised (failure: off-legacy test timeout).**
   Test harness: `make_loop` unconditionally wired the `"compactor"` preset —
   with `_compactor_loader(None)` (a loader resolving to `provider=None`) —
   so the Off test ran the *background* path against a `None` provider
   ("Memory archive provider call failed; aborting staged compaction")
   instead of the legacy lock-holding idle path.
   Fix (harness only): `compactor_preset` default is now a sentinel; the
   route is wired only when a compactor provider or a real preset loader is
   supplied (an explicit `compactor_preset=` argument, e.g.
   `"missing-preset"`, still configures the route so the fail-closed
   unknown-preset test keeps its meaning). Assertions untouched.

2. **Post-close store reads (failures: defer-publication, cancel-at-commit).**
   The two tests read `bot.sessions.state.*` — `bot.sessions` is the
   `SessionClient` SDK facade, which has no `state` attribute (and reads were
   placed after `close_bot` → "session state is closed"). Sibling tests use
   `bot._loop.sessions.state` (the same store object the implementation
   calls).
   Fix (tests only): 4 accessors changed to `bot._loop.sessions.state`; the
   two post-close reads moved inside the `try` (before `close_bot`), matching
   the file's existing convention. Assertions untouched.

3. **Released reservations not removed from the live set (failures: both
   global-cap tests).** Implementation: `release_admission` only flagged
   `released = True`; the entry stayed in `_background_admissions` until a
   *later* scan's stale reclamation (and only if some new eligible session
   reached the admission block — a compacted session that never becomes
   eligible again would never be reaped: a slow reservation leak that also
   over-counts the `len()`-based cap between scans).
   Fix (`nanobot/agent/autocompact.py`): on release, the reservation now
   leaves the live set immediately (identity-checked pop). Exact-once holds:
   `finally` runs once per job; cancellation and finish both route through
   it; never-started coroutines (no `finally`) are still reaped by the
   `getcoroutinestate == CORO_CLOSED` backstop; scheduling refusal already
   pops explicitly.

## Results (post-fix)

- Focused: `tests/agent/test_background_compaction.py` → **33/33 passed**.
- Regression: `tests/agent/ tests/session/ tests/providers/` →
  **4283 passed, 11 skipped, 2 failed** — both failures are
  `tests/session/test_display_history.py::test_real_process_exit_cannot_split_
  fork_model_and_display_histories[False|True]`, **environmental and
  pre-existing**: the test spawns a `subprocess` whose cwd is under /tmp and
  imports `nanobot`, but the shared venv has no (editable) install of
  `nanobot` (verified: `pip show nanobot` → not found; `import nanobot` from
  /tmp → ModuleNotFoundError; importable only from the repo root cwd).
  Unrelated to the changed files (session forking / display history).
- `tests/channels/test_channel_manager_compaction_notices.py` +
  `tests/channels/test_qq_compaction_notices.py` → **14 passed, 1 skipped**
  (events.py `background` reason extension is consumed cleanly).
- `ruff check` on the two changed files: clean. `ruff format --check` flags
  both files, but only on pre-existing checkpoint lines — the repo is not
  ruff-format clean (untouched files fail identically), so no reformatting
  was applied (would be out-of-scope churn).

## GO verification points

- Exact-once release incl. cancellation / never-started: covered by
  `test_cancellation_releases_admission`, `test_never_started_admission_is_
  reclaimed`, `test_schedule_refusal_releases_reservation`, and the
  `_background_admissions == {}` cleanup asserts in both cap tests — green.
- Truthful publication under the actual session lock: covered by
  `test_ongoing_turn_defers_publication_next_turn_sees_checkpoint` (real
  `_get_session_lock` wiring), `test_same_session_turn_runs_while_background_
  rpc_is_blocked`, `test_cancel_at_commit_is_truthful_no_partial_publication`
  (barrier on the real commit path) — green.
- No remote/primary/fallback route via real config route resolution:
  `test_background_route_admits_explicit_local_route` (real
  `OpenAICompatProvider` loopback endpoint through the production resolver
  `background_compaction_runtime_for_session`), `..._rejects_remote_route`,
  `..._rejects_same_as_primary`, `..._rejects_unknown_preset`,
  `..._predicate_fails_closed`, `test_fallback_chain_route_is_not_admitted` —
  green.
- Off / manual / dry-run unchanged: `test_off_idle_compaction_keeps_legacy_
  lock_holding_behavior` (legacy lock held across RPC, `("started","idle")`
  → `("succeeded","idle")`), `test_manual_compaction_unchanged_when_
  background_enabled`, plus the full existing agent/session/provider
  regression (dry-run included) — green.

## Limitations

- The two environmental `test_display_history` subprocess failures remain
  (pre-existing; fixing them would require installing `nanobot` into the
  shared venv — out of bounds: shared interpreter is read-only).
- WebUI TypeScript suites (`webui/src/tests/compaction-reasons.test.ts`,
  `webui/browser/compaction-reasons.spec.ts`) not run here (bun/browser
  tooling, outside the agent/session/provider regression scope of this GO);
  the new `"background"` reason in `CompactionReason` should be confirmed
  against those lists at review.
- No push, no deployment, no live config, no other workers; scratch confined
  to this worktree (pytest tmp dirs under /tmp only, ephemeral).
