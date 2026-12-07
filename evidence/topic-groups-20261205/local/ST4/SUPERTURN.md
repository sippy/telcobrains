# ST4 — Opus g1 REQUEST CHANGES: persistence/data-safety checkpoint (local-only)

Bounded offline checkpoint for the Opus REQUEST CHANGES on the Topic Group WebUI.
This iteration delivers the highest-impact **persistence / data-safety** fixes
(server + client) with full regression coverage and stops, per the "if too broad for
one iteration deliver a tested persistence checkpoint first, list all open items"
instruction: Findings #1 and #2 (server + client), the client half of Findings #1
and #3 (v1→v2 migration on first capable save; preference-only writes omit the
workbench so a stale client can no longer clobber a concurrent group change), the
**competing-folder** half of Finding #3 (an atomic workbench `revision`/precondition
on the RPC → **409** on a stale base, plus a bounded client refresh/rebase that
preserves pending edits), and Finding #4 (docs for upgrade/downgrade/backup and
old-client behavior).

Branch: `st/topic-groups-20261205/local/ST4`
Base: `42ab6a8ad` (ST3 g1 Sidebar-wrapper acceptance tests pass)
Scope: local-only, no descendants, no installs / live / push / deploy / production
changes. All checks are offline harness coverage (jsdom / pytest), not live.

## Completed in this checkpoint (tested)

### Finding #1 — old-client v1 empty-tabs erases v2 groups after the last folder
### is converted/dissolved  → FIXED (server) + regression

- **Defect:** the write guard in `nanobot/webui/sidebar_state.py`
  (`write_webui_sidebar_preferences`) rejected an explicit legacy (version-1)
  full-workbench write only while the durable state **contained folders**
  (`workbench_has_capable_content`). Once the last folder was converted to
  side-by-side or dissolved, the durable workbench was still version-2 but no
  longer "capable", so an old client's `version:1, tabs:{}` write silently
  downgraded/erased the v2 group schema.
- **Fix:** the guard now fires **once the durable workbench version is v2**
  (not only when folders exist). An explicit legacy full-workbench replacement
  (including one that also carries a raw legacy `archived_keys`) is rejected via
  the RPC; preference-only updates (no workbench) keep the durable v2 workbench
  and apply the change. `workbench_has_capable_content` (now unused) removed.
- **Note:** the client-side half ("real client migrates all v1 on first
  successful capable save") is **not** part of this checkpoint — see Open items.
  The server-side rejection is what prevents the data-loss; the client migration
  is what lets a capable client *write* the v2 schema.
- **Regressions** (`tests/utils/test_webui_sidebar_state.py`):
  - `test_legacy_v1_write_rejected_when_durable_is_v2_even_without_folders`
  - `test_preference_only_update_preserves_v2_workbench`
  - `test_legacy_v1_write_with_raw_archived_keys_rejected`
  - `test_capable_v2_write_accepted_after_durable_v2`

### Finding #2 — `flushCommits.finally` retries continuously on 5xx while open
### → FIXED (client) + regression

- **Defect:** in `webui/src/hooks/useSidebarState.ts`, a transient server error
  (5xx) on a verified commit left the operation queued and the unconditional
  `.finally` re-flush re-dispatched it immediately — an unbounded retry loop
  hammering the server while the connection stayed open.
- **Fix:** bounded retry with exponential backoff for 5xx-while-open
  (`MAX_COMMIT_RETRIES = 5`, base 500 ms, capped 8 s). No immediate re-dispatch;
  a backoff timer re-flushes. After the budget the head commit is **rejected
  (terminal failure)** and the remaining commits rebase onto the unchanged base.
  A transport/offline failure (connection closed) is a separate path that does
  **not** consume the 5xx budget — it retries only on the transport's next
  reconnect (transport reconnect preserved). A pending backoff timer is cleared
  on unmount.
- **Regressions** (`webui/src/tests/useSidebarState.test.tsx`):
  - `bounds a transient 5xx commit retry and reports a terminal failure`
  - `resumes a bounded 5xx retry once the transient error clears`

### Finding #1 (client half) + #3 (client half) — client migrates v1 on first
capable save; preference-only writes omit the workbench  → FIXED (client) + regression

- **Defect (Finding #3, "stale offline pin overwrites concurrent folder
  changes"):** a preference-only write (pin/archive/rename/view) sent the full
  workbench. A stale client (offline, or behind a concurrent group change)
  therefore clobbered the durable workbench with its stale copy on its next
  write.
- **Fix (client):** in `webui/src/hooks/useSidebarState.ts`:
  - A **preference-only** write (optimistic or confirmed) now omits the workbench
    from the sent payload (`withoutWorkbench`), so the server preserves the
    durable workbench and the write cannot clobber a group change made by another
    client. The local state keeps the workbench (only the wire payload drops it).
  - A **workbench** write (commit) carries the workbench, and on its first capable
    save the client migrates a legacy version-1 group to the capable version-2
    schema (`withCapableWorkbench` → `migrateWorkbenchState`), so it never sends
    the legacy full replacement the server rejects once the durable workbench is
    v2 (Finding #1, client half).
  - A verified commit that exhausts its bounded 5xx retries is reported as a
    **terminal failure** (`isTerminalSaveFailure`), which `App` surfaces.
- **Regressions** (`webui/src/tests/useSidebarState.test.tsx`,
  `webui/src/tests/app-layout.test.tsx`):
  - `a stale client's pin preserves the other client's folder change (two-client)`
    — two clients on a shared in-memory server: A changes a folder (a workbench
    commit carries the workbench, advancing the durable workbench); stale B
    reconnects and pins (a preference-only write omits it). Asserts B's
    **serialized** request has no `workbench` key and that on reload A's folder
    membership plus B's pin both survive.
  - Preference-write assertions (pin, title override, rename) now check the sent
    payload equals the local state **minus** the workbench; workbench-change tests
    exercise `commit` (carrying the migrated v2 workbench); the shared client mocks
    mirror server workbench preservation.

### Finding #3 (competing folders) — atomic workbench revision/precondition (409) +
### bounded client refresh/rebase  → FIXED (server + client) + regressions

- **Defect (the remaining Finding #3):** two *capable* clients both editing the
  same group had no write ordering — a client whose edit was based on an older
  base could silently overwrite the other client's membership change (last
  writer wins). The stale-*pin* half was fixed above, but competing *folder*
  edits were still unprotected.
- **Fix (server):** in `nanobot/webui/sidebar_state.py` the durable state carries
  a monotonic `workbench_revision` (starts at `0`). A workbench (version-bearing)
  write may send a `base_workbench_revision`; the write path is **atomic under
  the state write lock**: if the base is stale it raises `StaleWorkbenchError`
  (→ **HTTP 409** `stale_workbench_revision` via `ws_http.py` and
  `inbound_commands.py`), so the durable workbench is preserved. A workbench
  change advances the revision; a preference-only write (no workbench) keeps it.
  A write with no base (an old client) is not conflict-checked but still
  advances the revision, so a fresh client detects it went stale.
- **Fix (client):** in `webui/src/hooks/useSidebarState.ts` a workbench commit
  now sends `commitBaseRef.current.workbench_revision` as the precondition. On a
  **409** the hook does a **bounded refresh/rebase** (`MAX_REBASE_ATTEMPTS = 3`):
  it re-reads the durable base, sets the committed base to the fresh state, and
  re-applies the queued operations onto it (the pending edits are **preserved**
  across the refresh and any canonical response/push that re-syncs the base). If
  the budget is exhausted or the refresh fails, the head commit is rejected (the
  server was **not** overwritten) rather than looping. `SidebarStatePayload`
  carries the optional `workbench_revision`; `setSidebarState` accepts the base.
- **Regressions:**
  - `tests/utils/test_webui_sidebar_state.py`: `test_workbench_write_bumps_revision_only_on_change`,
    `test_stale_workbench_write_rejected_as_conflict`,
    `test_two_clients_compatible_edits_same_base_no_overwrite` (A's edit applied,
    B's stale edit rejected, durable reload preserves A, B rebases to add c),
    `test_workbench_write_without_base_revision_is_allowed`.
  - `webui/src/tests/useSidebarState.test.tsx`: `a stale workbench edit conflicts
    (409), refreshes, and rebases without overwrite (two-client)` — A adds a
    member (advances the revision); stale B adds another, gets a 409, refreshes,
    and rebases so both members survive on the durable reload (no overwrite).

### Finding #5 — mobile "New topic in group" + full side-by-side move/drop target  → FIXED (client) + regression

- **Mobile folder menu "New topic in group":** the group (folder) action menu
  (`ChatList.tsx` → `WorkbenchTabHeader`) now offers **New topic in group** on
  every viewport (including mobile), wired through `Sidebar` → `ChatList` → the
  group row to a new `onNewTopicInGroup(tabKey)` callback in `App`. It creates the
  topic once and attaches it to the named folder (anchor = the folder's first
  member; folders have no membership cap), then selects it. The mobile workbench
  stays single-pane (the menu persists the change without adding a rendered pane).
- **Full side-by-side move/drop target (icon + accessible explanation):** a
  side-by-side group at the four-pane cap is a rejected drop destination. It now
  shows a **lock "full" indicator** on its row (an accessible `role="img"` with the
  explanation) and the **Move to** submenu lists it as a **blocked (disabled)
  target** with the same explanation ("side-by-side groups hold at most 4 panes.
  Convert to a topic folder to add more.").
- **Regressions** (`webui/src/tests/app-layout.test.tsx`):
  - `creates a new topic from the mobile folder menu (New topic in group)`
  - `shows a full side-by-side target as blocked with an icon and explanation (Move to)`

### Finding #6 — enforce the >4 guard in the model + preserve folder layout/membership
### order through reload/conversion (no arbitrary four-item truncation)  → FIXED (server + client) + regression

- **Enforce the >4 guard in the model:** the workbench model already bounds a
  side-by-side group to `MAX_WORKBENCH_PANES` (4) in `normalizeTab`,
  `reconcileWorkbench`, and `attachWorkbenchPane` (a full side-by-side target
  rejects the attach). This checkpoint **verifies** the guard with focused
  regressions (a side-by-side group caps at 4 panes; a full target is a rejected
  drop destination) so the guard is covered, not just assumed.
- **Preserve folder layout/membership order (server + client):** a topic folder
  keeps its **full ordered membership** (no arbitrary four-item cap). Previously
  `layoutPaneKeys` was truncated to 4 for *every* tab (including folders) in the
  client model (`normalizeTab`, `reconcileWorkbench`) and the server
  (`_clean_workbench`), so a folder with >4 members lost its retained layout
  order through reload/conversion. Now `layoutPaneKeys` is bounded by
  `membershipCap(mode)` — the full membership for a folder, the four-pane visible
  limit for a side-by-side group — so retained layout/membership order is preserved
  through reload/conversion without truncation, while a side-by-side group is still
  capped at four.
- **Regressions:**
  - `webui/src/tests/workbench-model.test.ts`: `keeps a folder's full membership
    and layout order (no four-item truncation)` (normalization + reconcile both
    preserve the full folder membership and layout order; a side-by-side group is
    still capped at four).
  - `tests/utils/test_webui_sidebar_state.py`: `test_folder_keeps_full_membership
    and_layout_order` (the server preserves the full folder membership and layout
    order; a side-by-side group is still capped at four).

### Finding #6 (remaining conversion regressions) — keyboard / draft / running-turn /
### composer-routing through the folder → side-by-side conversion  → FIXED + regressions

- **Defect (the focus-steal on conversion):** converting a topic folder to
  side-by-side mounted the second pane's `ThreadComposer`, which auto-focused its
  textarea on mount. That focus grab re-activated the second pane through the
  workbench focus-capture, **re-routing the active topic** (e.g. from Topic 1 to
  the newly-mounted Topic 2) and orphaning the active topic's composer draft /
  running turn. The conversion surfaced the *new* pane instead of keeping the
  *active* one.
- **Fix (client):** `ThreadComposer` gained an `active` prop (default `true`); when
  `false` its on-mount auto-focus `useEffect` returns early, so non-active pane
  composers never steal focus on mount. `ThreadShell` passes `active={composerActive}`
  (already wired in `App` as `composerActive={context.active}`), so only the active
  pane's composer self-focuses. The active topic no longer re-routes on conversion.
- **Regressions:**
  - `webui/src/tests/chat-list-focus.test.tsx`: `converts a topic folder to
    side-by-side using only the keyboard (Group mode submenu)` — keyboard-only
    group/pane focus traversal drives the folder → side-by-side conversion (the
    keyboard conversion regression).
  - `webui/src/tests/app-layout.test.tsx`: `keeps a running turn on its topic when
    the parent folder converts to side-by-side` — a running turn stays on its topic
    (the running-turn conversion regression).
  - `webui/src/tests/app-layout.test.tsx`: `keeps a composer draft on its topic when
    the parent folder converts to side-by-side` — a composer draft survives the
    conversion under the active topic's session key, the active pane does **not**
    re-route, and **submitting the restored draft routes it to the active topic's
    session** (asserts the real outgoing `chatId` — `websocket:a` → `"a"` — against a
    fully-configured-model fixture, not a permissive mock) (the draft +
    composer-routing conversion regressions).
  - `webui/src/tests/app-layout.test.tsx`: `drops a standalone topic into a large
    (>4) topic folder and persists the added member`, `detaches a member out of a
    large (>4) topic folder via the Detach menu and keeps the remaining order`,
    `rejects a drop onto a full side-by-side group (no attach, no write)` — the >4
    folder attach/detach and full side-by-side drop guard at the UI level.

### Finding #4 — docs for upgrade/downgrade/backup + old-client behavior  → DONE

- **Deliverable:** `docs/guides/topic-groups-sidebar-state.md` (linked from
  `docs/guides/README.md`) documents the file location, the versioned workbench
  schema (v1 legacy / v2 capable) + `workbench_revision`, **upgrade** (reading old
  files is always safe; the client upgrades lazily on first capable save),
  **downgrade** (a v2 file cannot be losslessly downgraded — the server refuses a
  legacy full-replacement write and preserves the groups; a preference-only write
  still succeeds; manual conversion required to downgrade and keep groups), the
  409 concurrent-edit behavior, and **backup/restore** steps (the file is the only
  place groups live; back it up before any upgrade/downgrade; archives live in the
  session store).

## Verification (offline, prelinked deps, no installs)

- `pytest tests/utils/test_webui_sidebar_state.py` → **22 passed** (13 prior + 9 new:
  4 server v2-guard + 4 workbench-revision/precondition + 1 folder membership/layout-order).
- `vitest run src/tests/useSidebarState.test.tsx` → **27 passed** (23 prior + 4 new:
  two-client stale-pin, two-client 409/refresh-rebase, + 2 workbench-write).
- `vitest run src/tests/app-layout.test.tsx src/tests/workbench-model.test.ts
  src/tests/chat-list-focus.test.tsx` → **193 passed** (153 app-layout + 30 workbench-model + 10
  chat-list-focus), no regressions from the model/server/client change. (The 6 new
  conversion regressions — 1 keyboard + 5 app-layout: running-turn, draft/composer-routing,
  and 3 >4 folder drop/detach/full-drop — are included.)
- `tsc --noEmit` → **0 errors** (clean project-wide).

## Per-finding disposition (Opus g1)

| # | Finding | Disposition |
|---|---------|-------------|
| 1 | v1 empty-tabs erases v2 after last folder converted/dissolved | **FIXED (server guard: reject legacy writes once durable is v2; preference-only allowed) + client migrates all v1→v2 on first capable save (`withCapableWorkbench`) + 4 server / 1 client regressions.** |
| 2 | `flushCommits.finally` unbounded 5xx retry | **FIXED (bounded backoff + terminal failure + transport reconnect preserved) + 2 regressions.** |
| 3 | Stale offline pin overwrites concurrent folder changes | **FIXED** — (a) preference-only writes omit the workbench (a stale pin no longer clobbers a concurrent change); (b) atomic workbench `revision`/precondition on the RPC (**409** on stale base) protects *competing* folder replacements, and the client does a bounded **refresh/rebase** that preserves pending edits across canonical responses/push. Two two-client regressions (pin + 409/rebase) + 4 server regression. |
| 4 | Docs: upgrade/downgrade backups, old-client error + restore limits | **DONE** — `docs/guides/topic-groups-sidebar-state.md` covers the file, the versioned schema, upgrade/downgrade (incl. the no-lossless-downgrade guard + old-client error behavior), the 409 behavior, and backup/restore. |
| 5 | Mobile: New topic in group via folder menu; icon+accessible explanation on full Move-to/drop target | **FIXED (client)** — the group (folder) menu offers "New topic in group" on every viewport (incl. mobile, via a new `onNewTopicInGroup(tabKey)` callback); a full side-by-side group shows a lock "full" indicator and the Move-to submenu marks it a blocked target, both with an accessible explanation. 2 regressions. |
| 6 | Inspect conversion/model guard + stable retained layout order from membership (not recency); avoid arbitrary first-four for folders; add missing menu/drop/keyboard/draft-running-turn/composer-routing regressions; tidy misleading/unused labels | **DONE** — removed the now-unused `workbench_has_capable_content` (a tidy); the >4 model guard is now **verified** with focused regressions; folder layout/membership order is **preserved through reload/conversion without arbitrary four-item truncation** (server + client). The conversion regressions are now covered: **keyboard** (group/pane focus traversal drives the conversion), **draft** (a composer draft survives the conversion under the active topic's session key) + **composer-routing** (submitting the restored draft routes to the active topic's session, asserted against a configured-model fixture with the real outgoing `chatId`), **running-turn** (a running turn stays on its topic), and **>4 folder drop/detach / full side-by-side drop**. The focus-steal that re-routed the active topic on conversion is fixed (composer `active` prop). |

## Open items (not done in this checkpoint)

1. **Finding #6 (remaining regressions):** the conversion guard, the >4 model
   guard, the folder layout/membership-order preservation (no arbitrary
   four-item truncation), and the **keyboard** (group/pane focus traversal),
   **draft** (composer draft survives the conversion), **running-turn**, and
   **composer-routing** (submitting the restored draft routes to the active
   topic's session) conversion regressions are now in place and regression-covered.
   Still open: continuing to tidy misleading/unused labels.

Residual (Finding #3, noted for completeness): the client refresh/rebase is
best-effort — it re-applies queued operations onto the fresh base, which merges
compatible membership edits but is not a semantic three-way merge. Truly
conflicting *structural* edits to the same group (e.g. both clients deleting the
same group) are still resolved by the 409 (the stale side refreshes and re-applies
on top, the durable change is never silently overwritten); a full
three-way/conflict-UI is out of scope for this checkpoint.

No push / production merge / deploy / live changes performed. Awaiting the next
iteration for the remaining findings.
