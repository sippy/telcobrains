# ST2 G1 — implementation record and concurrent-session anomaly

Date: 2026-11-25 (18:02–19:16 MST), Super-SIP-Server, worktree
`/home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST2`,
branch `st/async-compaction-20261125/local/ST2`.

## What G1 implemented (before the anomaly)

A standalone ST2 backend in new file `nanobot/agent/compaction.py`
(`BackgroundCompaction` + `commit_background_summary`), plus loop.py wiring
(`admit_background_compaction` on idle checks, `reap_background_admissions` on
stop), `CompactorConfig.background_enabled` (default False) and
`background_max_concurrency` (default 2) in `nanobot/config/schema.py`,
`allow_raw_fallback` provider plumbing in `nanobot/providers/{base,
openai_compat_provider}.py`, and 44 deterministic acceptance tests in
`tests/agent/test_background_compaction.py`.

Verified green at ~18:58 MST:
- `tests/agent/test_background_compaction.py` — 44/44 passed (incl. 6
  admission/cancel edge tests that require the `cr_closed` fix).
- Regression: `tests/agent/test_idle_compaction.py test_context.py
  test_consolidation.py test_memory_consolidation.py test_memory.py
  tests/providers/...` — 524 passed, 0 failed.

The `cr_closed` fix (coroutines expose `cr_closed`, not `closed`) was needed
in `_BackgroundAdmission.closed` for the never-started-admission GC,
cancellation-at-commit, and global-cap tests.

## Concurrent-session anomaly (external to G1's session)

- 18:45:30 — commit `fd06617c7` "ST2: opt-in background compaction backend
  with acceptance tests" appeared on the branch (author identity identical to
  local config; a parallel ST2 worker session, "ST2 g2", was known from the
  workflow). It implements the same contract on the *existing*
  `nanobot/agent/autocompact.py` (`AutoCompact`) rather than a new module,
  with 21 acceptance tests and its own evidence dir
  (`evidence/.../ST2/evidence/SUPERTURN.md`).
- ~19:03–19:08 — the worktree was reorganized by that session: G1's
  `nanobot/agent/compaction.py` was removed; the test file became a merged
  33-test version (G1's test names absorbed); G1's provider-hook edits
  (base.py / openai_compat_provider.py, +6 each) remain as uncommitted
  modifications; G1's GC/retry-backoff/truthful-cancel code was copied into
  `autocompact.py`.
- ~19:06–19:12 — the merged tree (fixed `cr_closed`) passed 33/33.
- ~19:13–19:16 — the same file was rewritten again (mtimes and contents
  oscillated; G1 observed the buggy `coro.closed` version restored, then the
  fixed version, then the buggy version again). The parallel session is
  actively iterating in this worktree.

## State left behind (as of 19:16 MST)

- HEAD = `fd06617c7` (parallel session's ST2 commit).
- Uncommitted: 6 modified files (autocompact.py, loop.py, schema.py,
  base.py, openai_compat_provider.py, test_background_compaction.py).
- Latest verified runs of the merged 33-test file: 33/33 green at ~19:07;
  27/33 at ~19:15 (the 6 failures are the known one-line `cr_closed` bug at
  `nanobot/agent/autocompact.py:52`).
- G1 did NOT modify, commit, or commit-overwrite any of the parallel
  session's work after the anomaly; this record file is the only addition.
- Full-suite regression against a *stable* merged tree was not completed
  (tree contents oscillated under concurrent editing).

## Recommendations for the controller

1. Coordinate the two ST2 workers (g1/g2) — they are editing the same
   worktree; the g2 session appears to be driving the merged artifact.
2. Known fix if the merged tree is to be kept:
   `autocompact.py:52` — `self.coro.closed` → `self.coro.cr_closed`.
3. Re-run the full agent/provider regression once the tree is stable;
   the `background` value added to `CompactionReason` (events.py) should be
   checked against the WebUI reason lists
   (`webui/src/tests/compaction-reasons.test.ts`,
   `webui/browser/compaction-reasons.spec.ts`).
4. Decide which artifact is canonical (g1's 44-test standalone module — now
   removed from the tree — vs. the merged autocompact-based 33-test tree).
