# Topic Group mode — ST1 (durable membership, migration, capability-checked writes)

Run: `topic-groups-20261205` · Assignment: `local/ST1/g1`
Host: `Super-SIP-Server` · Worktree: `/home/sobomax/projects/nanobot-worktrees/topic-groups-local-ST1`
Branch: `st/topic-groups-20261205/local/ST1` · Base: `8281d7c6b`

## Scope (as directed by GO)

Implement durable ordered membership, version-1 compatibility and migration,
capability-checked writes, and the non-destructive rejection of a stale
full-workbench replacement plus preservation on unrelated preference updates;
coordinate the TypeScript state/model with the Python backend. UI interactions
(create/move/mode-switch/drag-drop) are intentionally deferred to ST2.

## What was implemented

### Python backend — `nanobot/webui/sidebar_state.py`
The authoritative durable-state owner.

- New workbench versions: `WORKBENCH_VERSION_LEGACY = 1`,
  `WORKBENCH_VERSION_CAPABLE = 2`, and a `mode` discriminator
  (`"side-by-side" | "folder"`).
- `_clean_workbench` is now version- and mode-aware. A **folder** group keeps its
  full ordered `paneKeys` membership (bounded only by the shared `_MAX_LIST_ITEMS`
  limit), while a **side-by-side** group stays capped at the four-pane product
  limit. Version-1 tabs (and unknown modes) read as side-by-side, preserving the
  legacy shape byte-for-byte (no `mode` key is emitted for v1).
- `workbench_has_capable_content(...)` reports when durable data a legacy v1
  client cannot represent exists (any folder group, or any group with >4 members).
- `incoming_workbench_is_capable(...)` treats only a version-2 payload as capable.
- `write_webui_sidebar_preferences` (the wire write path) now **rejects a stale
  full replacement**: when the durable store has folder membership and the
  incoming write is not capable (legacy v1, or an unrelated update carrying no
  workbench), the durable workbench is preserved and only the unrelated
  preferences are applied. A capable (v2) write is always trusted.

### TypeScript model — `webui/src/lib/types.ts`, `webui/src/components/workbench/workbench-model.ts`
Additive, non-destructive model changes; existing version-1 behavior is unchanged.

- `WorkbenchState.version: 1 | 2`; `WorkbenchTabState.mode?: WorkbenchTabMode`.
- `normalizeWorkbenchState` accepts v1 and v2, preserves the input version, and
  caps membership by mode (folder is uncapped, side-by-side is four).
- `reconcileWorkbench` is mode-aware so it never truncates folder membership to
  four, and it preserves the state version.
- New helpers: `isCapableWorkbench(state)` and `migrateWorkbenchState(state)`
  (idempotent v1→v2 upgrade that adds the mode without changing membership).

UI-interaction functions (`addWorkbenchPane`, `attachWorkbenchPane`,
`createWorkbenchTab`, etc.) are left as-is for ST2; they still emit v1 shapes,
which remain valid. Any client-side downgrade is neutralized by the backend
rejection above.

## Proofs (focused offline tests)

All four required contracts are proven by the new offline test file
`tests/utils/test_webui_topic_groups.py` (11 tests, all passing):

1. **>4 (20) membership** — `test_folder_membership_round_trips_over_four`
   (20-member folder round-trips in order, `mode: folder`);
   `test_side_by_side_group_still_capped_at_four` (side-by-side still capped at 4);
   `test_capable_client_can_update_folder_store` (folder grows to 21).
2. **Mixed mode** — `test_mixed_mode_preserves_folder_and_side_by_side`
   (folder + side-by-side in one workbench); `test_one_owner_per_topic_across_modes`
   (one owner per topic across modes).
3. **Legacy round-trip** — `test_v1_store_migrates_on_capable_write`
   (v1 store reads as side-by-side; a capable v2 save migrates the store to v2).
4. **Failed-write nonmutation** — `test_legacy_full_replacement_is_rejected_when_folder_exists`
   (a legacy v1 full replacement against a folder store leaves the durable file
   **byte-identical**); `test_failed_write_leaves_durable_state_unchanged`
   (a write that raises leaves durable bytes unchanged). Preservation on
   unrelated updates: `test_legacy_preference_update_preserves_folder_membership`,
   `test_unrelated_update_without_workbench_preserves_folder`. Legacy writes to a
   folder-less v1 store remain allowed: `test_legacy_write_is_allowed_when_no_folder_exists`.

Corresponding TypeScript model tests were added to
`webui/src/tests/workbench-model.test.ts` (7 new `topic groups (workbench v2)`
cases) covering the same normalize/reconcile/migration/capability behavior.

## Verification

Environment: Python 3.14 (reused the existing `telcobrains/.venv` interpreter with
`PYTHONPATH` pointed at this worktree — no new installs, no network).

- `pytest tests/utils/test_webui_topic_groups.py` → **11 passed**.
- `pytest tests/utils` → **429 passed, 5 skipped** (includes the updated
  `test_webui_sidebar_state.py`; the "unsupported version" case now targets
  version 3, and a new v2-acceptance case was added).
- `pytest nanobot/channels/websocket/tests` → **611 passed** (no regressions in the
  channel that owns the wire path).
- `ruff check` on the three touched Python files → **All checks passed**.

Disk budget (whole project, both run roots, `du -sc -B1`):

| Root | Bytes (round 2) |
| --- | --- |
| `/home/sobomax/projects/telcobrains` | included below |
| `/home/sobomax/projects/nanobot-worktrees` | included below |
| **Total** | **3,524,627,968** |
| Hard cap | 4,294,967,296 |

Headroom ≈ 770 MB. **No overrun.**

## Review corrections (round 2)

Addressed the silent data-loss paths and the false-success rejection reported in
review. All fixes are in the Python backend; the TypeScript model (unchanged this
round) is already covered by the 20 vitest model tests.

- **Actionable error type.** Added `SidebarStateError(ValueError)`. Because both
  WebUI handlers catch `ValueError`, a rejected/invalid write is now surfaced
  through the actual RPC as an error (HTTP 400 with a message on `sidebar.update`,
  an `invalid_sidebar_state` event on the legacy command path) instead of a false
  success.
- **Validate before lossy normalization.** New `_validate_incoming_workbench(...)`
  runs *before* normalization on the write path and rejects (raises, no write) an
  explicit workbench that cannot be stored intact: a version-2 workbench whose
  `tabs` is not an object, a non-object group, group count > `_MAX_MAP_ITEMS`, or
  folder membership > `_MAX_LIST_ITEMS`. This removes the silent slicing by the
  list/map caps.
- **Malformed v2 no longer "capable".** `incoming_workbench_is_capable` now
  requires `tabs` to be an object, so a malformed v2 (e.g. `tabs: [1, 2, 3]`) can
  no longer be treated as a trusted write that clears every group; it is rejected.
- **Unhashable `mode` guard.** `_clean_workbench` now checks `isinstance(mode, str)`
  before set membership, so an unhashable mode (e.g. a list) normalizes to
  side-by-side instead of raising.
- **Non-destructive rejection + preserved preference updates.** In
  `write_webui_sidebar_preferences`: when durable folders exist, an *explicit*
  non-capable (legacy v1) full replacement raises `SidebarStateError` (rejection
  through the RPC), while an *unrelated preference update carrying no workbench*
  preserves the durable groups and applies the change (2xx). Preserving the durable
  workbench on a no-workbench update now also applies before any folder exists, so
  a partial update never clears existing groups.

### New / updated tests
- `tests/utils/test_webui_topic_groups.py` — now 17 tests (was 11). Added:
  malformed-v2 rejected-not-cleared (folder store + empty store), oversize folder
  membership rejected, oversize group count rejected, unhashable-mode no-crash,
  stale-legacy rejection via a fresh read under the lock, and a racing
  folder-vs-stale-legacy write that always preserves the folder. The legacy
  full-replacement test now asserts the `SidebarStateError` rejection (nonmutation
  still verified byte-for-byte).
- `nanobot/channels/websocket/tests/test_websocket_http_routes.py` — added
  `test_sidebar_update_signals_stale_rejection_over_rpc`: a capable v2 folder
  write returns 200, a legacy v1 full replacement returns 400 (with the folder
  preserved on re-read), a malformed v2 returns 400, and an unrelated preference
  update (no workbench) returns 200 with the folder intact.

### Verification (round 2)
- `pytest tests/utils/test_webui_topic_groups.py` → **17 passed**.
- `pytest tests/utils` → **435 passed, 5 skipped**.
- `pytest nanobot/channels/websocket/tests` → **612 passed** (includes the new
  handler test; no regressions).
- `ruff check` on all four touched Python files → **All checks passed**.
- `vitest run src/tests/workbench-model.test.ts` → **20 passed** (run offline via the
  controller-supplied `webui/node_modules` symlink; no installs).

### Note on an unrelated pre-existing failure
- `webui/src/tests/settings-idle-compaction.test.tsx` fails (a missing
  "Compaction model" combobox). This round changed **no** `webui/src` files (diff is
  backend + backend/handler tests only), and the failure reproduces in isolation on
  a settings/compaction combobox unrelated to sidebar state. It is pre-existing in
  this worktree/environment and is out of scope for ST1.

## Review corrections (round 3)

Fixed a residual lossy-write case at the version-2 **write** boundary: a v2 group
sent as `mode='side-by-side'` (or with a missing/non-string mode such as `mode=[]`)
holding more than four members was not validated (the validator only inspected
folder groups), so `_clean_workbench` silently persisted only four.

- **`_validate_incoming_workbench` now validates every v2 group** (write boundary
  only; the permissive read normalization is unchanged, so legacy v1 read
  compatibility and the raw/repair write path are unaffected):
  - requires a known string `mode` (`side-by-side` or `folder`) -- a missing or
    non-string mode (e.g. `[]`) is rejected rather than silently read as
    side-by-side and truncated;
  - rejects a `side-by-side` group with more than four members (the four-pane
    product limit) with an actionable error instead of truncating;
  - rejects a member list with a non-string element (invalid element type);
  - rejects a topic claimed by more than one group (duplicate ownership), which the
    first-wins normalization would otherwise silently drop.
  - (folder-membership and group-count caps from round 2 are retained.)
- The checks mirror the normalization's effective membership (cleaned, deduped,
  and non-explicit-singleton groups excluded) so a write is rejected exactly when
  normalization would lose data, and only for version-2 writes.

### New / updated tests (round 3)
- From a **saved 20-member folder**, a v2 `side-by-side` 20-member write and a
  v2 `mode=[]` 20-member write are both rejected and the durable file is
  **byte-identical** (`test_v2_side_by_side_oversize_from_saved_folder_is_rejected`,
  `test_v2_bad_mode_from_saved_folder_is_rejected`). The same side-by-side-oversize
  case is also proven over the RPC (`test_sidebar_update_signals_stale_rejection_over_rpc`,
  now asserting 400 and the folder preserved on re-read).
- Non-string member and cross-group duplicate-ownership writes are rejected with
  unchanged bytes (`test_v2_non_string_member_is_rejected`,
  `test_v2_duplicate_ownership_is_rejected`).
- `test_unhashable_mode_is_rejected_on_write_not_crash` updated: a v2 write with a
  list mode is rejected at the write boundary, while the permissive read/normalize
  path still reads it as side-by-side without crashing.

### Verification (round 3)
- `pytest tests/utils/test_webui_topic_groups.py` -> **21 passed**.
- `pytest tests/utils` -> **439 passed, 5 skipped**.
- `pytest nanobot/channels/websocket/tests` -> **612 passed**.
- `ruff check` on the three touched Python files -> **All checks passed**.
- `vitest run src/tests/workbench-model.test.ts` -> **20 passed** (TS unchanged).
- Disk total **3,526,086,144 B** vs **4,294,967,296 B** cap -> **no overrun**.

## Blockers / notes

- **ST2 follow-up:** wire `migrateWorkbenchState` into the client when a folder is
  first introduced (the client will then emit v2 and trigger store migration), and
  make the UI-interaction model functions version/mode-aware. `docs/webui.md` and
  localized UI strings (SPEC gate 4) are deferred with the UI work.

No self-continuation performed. Awaiting manual review.
