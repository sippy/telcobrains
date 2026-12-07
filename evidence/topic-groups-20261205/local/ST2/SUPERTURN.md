# ST2 — Topic Group end-user UI

Local ST2 for the Topic Group WebUI feature. Builds on the ST1 workbench model
(durable membership, v1→v2 migration, capability-checked writes).

Branch: `st/topic-groups-20261205/local/ST2`
Base: `b4b6b4df8d845f101ba18155a1f5ee9054183fd6` (ST1 final)

## What was implemented

The end-user UI for the **Topic Group** (a named, collapsible sidebar folder with
no pane limit), layered on top of the existing side-by-side **Group**:

### Model (`webui/src/components/workbench/workbench-model.ts`)
- Version-preserving mutations: every group mutation now carries `state.version`
  instead of hard-coding `version: 1`, so introducing a folder does not downgrade
  a capable (v2) store to legacy.
- `createFolderGroup(state, paneKey)` — creates a topic folder with a topic as its
  first (and only) member, detaching it from any previous group (one owner per
  topic); the resulting state is version 2 with an explicit mode on every group.
- `setWorkbenchTabMode(state, tabKey, mode)` — converts a group between
  side-by-side and topic folder, preserving its id, name, member order, layout,
  and running topics; the result is capable (v2) with an explicit mode per group.
- `isFolderGroup(tab)`, `canConvertToSideBySide(tab)`,
  `sideBySideOverflowCount(tab)` — the four-pane guard and the actionable
  "move N out" reason for a folder with 5+ members.
- Folder-aware `attachWorkbenchPane`: a topic folder target has **no** membership
  cap; only a side-by-side target is limited to four panes (capacity checked
  before detaching from the source, so a move is a single atomic update).

### Routing / single mounted topic view (`webui/src/App.tsx`)
- A topic folder projects **only its selected member** into the ordinary
  full-width thread view (`workbenchPaneSessions` returns a single session for a
  folder); it never mounts the other members as panes (no hidden `PaneWorkbench`
  threads).
- Folder groups hide the layout picker and the add-pane control
  (`showLayoutControl` / `showAddPane`); the four-pane limit no longer applies to
  folders (`activePaneLimitReached`, `onAttachWorkbenchPane`).
- New callbacks wired into the sidebar: `onCreateFolderGroup`, `onSetTabMode`;
  the sidebar pane-group now carries the group `mode`.
- **New topic in group** (`onNewTopicInGroup`, `PaneWorkbench` "New topic in group"
  header action): creates one new topic, attaches it to the active folder, and
  selects it. Guarded to folders only, with no four-pane cap. Safe on
  cancellation/error: if `createChat` throws, no workbench update or navigation
  happens (the folder is left unchanged) and the creating flag is reset in a
  `finally`.

### Sidebar (`webui/src/components/ChatList.tsx`)
- Folder header shows a folder icon and a **plain member count** (no `n/4`).
- Group-header menu adds **Group mode → Side-by-side / Topic folder** with the
  current mode checked. Folder→side-by-side is visible but **disabled with the
  actionable reason** ("Move N topic(s) out to switch to side-by-side (maximum 4)")
  while a folder has 5+ members.
- **Create topic group** in a topic's menu (the selected topic becomes the first
  member).
- Drag-and-drop and the destination picker are folder-aware: folders accept any
  number of members (no `n/4` badge, never "full"); side-by-side destinations stay
  capped at four.
- `PaneWorkbench` gained a `showAddPane` prop so folders show no add-pane control.

### Labels + docs
- Localized `workbench.topicGroup.*` strings added to all 10 locales
  (en, es, fr, id, ja, ko, pt-BR, vi, zh-CN, zh-TW), keeping every locale aligned
  with the English resource shape (including folder collapse/expand, new-topic,
  and the "move N out" conversion reason).
- `docs/webui.md`: a "Topic groups" section (create, add/move, mode switch, and
  the no-truncation guarantee).

### Save path / v2 contract (verified this turn)
- `useSidebarState.update` normalizes every write through
  `normalizeWorkbenchState` → `normalizeTab`, which **sets a `mode` on every tab
  when the version is 2** (default `side-by-side`). So the client always sends a
  well-formed v2 contract to the backend—no modeless tab in a mixed
  (folder + side-by-side) state.
- **First-folder migration:** `createFolderGroup` and `setWorkbenchTabMode`
  declare a known mode on **every** existing tab (legacy groups become
  `side-by-side`), so introducing a folder upgrades the whole store to v2
  without leaving any tab modeless.

### Verified, serialized commit/rollback for workbench mutations (ST2 save-path correction)
- **Problem fixed (two parts):**
  1. The old optimistic path re-queued *any* failed write, so a **definitive
     server refusal (a 4xx)** to a move/conversion was shown as successful and
     resent on reconnect—violating the spec.
  2. A first `commit()` fix (identity updater against the live state) had a
     **queue-corruption** bug: with A in flight then B issued, A's success
     overwrote B, a refused A rolled back the *whole* snapshot (discarding an
     independent B), and a transport failure converted the commit into an
     unconfirmed snapshot (losing the rollback identity).
- **`useSidebarState` now keeps a serialized commit queue**
  (`pendingCommitsRef` over a confirmed `commitBaseRef`), composed one
  operation at a time:
  - **Confirming** advances the base to the server's canonical result and
    **rebases the remaining operations onto it** (a confirmed A never overwrites
    a later B).
  - A **definitive refusal** (a 4xx `WebUIMutationError`, via
    `isPermanentSaveRefusal`) **drops only the refused operation** and rebases
    the rest onto the unchanged base (previous owner/order/selection restored,
    independent later ops and unrelated edits survive), surfaces an **actionable
    error toast** (`workbench.topicGroup.changeFailed`), and is **never replayed**.
  - A **genuine transport/offline failure** (a 503 "connection not open / socket
    closed", or a non-HTTP error) **keeps the operation queued with its identity
    and rollback intact** and **resends it on reconnect**; the promise stays
    pending until the retried write settles.
  - The commit is applied **optimistically even while offline** (the confirmed
    write is deferred until the connection opens), so no regression to the
    add-pane flow.
- **All workbench mutations are commits** (single source of truth for the
  workbench, so the queue base always reflects them): `attach`/`detach`,
  `createFolderGroup`, `setWorkbenchTabMode`, `dissolveWorkbenchTab`,
  `createWorkbenchTab`, `addPane`, `newTopicInGroup`, **tab rename**, **layout /
  pane-order / split-ratio**, and the **session-reconcile** prune. **Exactly-once
  new topic:** `createChat` runs once before the attach commit; a refused attach
   leaves the created topic as a standalone (never duplicated or lost).

### Unified persistence queue + shared in-flight write exclusion (this turn)
- **Two persistence queues unified into one ordered queue.** The optimistic
  (unconfirmed) snapshot (`pendingPersistenceRef`) and the confirmed-save queue
  (`pendingSavesRef`) are now a single ordered queue (`queueRef`): a coalesced
  optimistic edit sits at the front and drains before any confirmed save/rename.
  `update`, `save`, and `rename` all push into it, preserving the "optimistic first,
  confirmed after" ordering in one queue instead of two. The separate serialized
  **commit** queue (`pendingCommitsRef` over `commitBaseRef`) is preserved and
  untouched — it is not merged into the persistence queue.
- **The optimistic edit is a delta, not a full snapshot.** It is stored as an
  updater — `inFlightDeltaRef` (the part already sent) and `pendingDeltaRef` (the
  part made since) — composed on top of the committed base (`composedCommitState`).
  Re-composing on top of whatever the base becomes means an independent edit (e.g. a
  pin made while a commit is in flight) **survives the commit confirming or being
  refused**, and a newer edit **coalesces into the same queue entry** instead of
  starting a second one — so a resend carries every queued edit, and a newer edit
  supersedes a failed in-flight one rather than double-sending it.
- **Shared in-flight write exclusion.** A single flag (`persistenceInFlightRef`) is
  shared by both the commit queue and the persistence queue: whichever starts a write
  sets it, and the other queue's flush returns early while it is set. This guarantees
  **exactly one write is in flight at a time across both queues**. The commit queue
  takes priority (flushed first on reconnect and after a commit settles), so an
  optimistic edit never goes out ahead of a commit it composes on top of. This is what
  prevents a stale-base write (the edit would otherwise be computed against a base
  that a still-pending commit is about to change) and the queue corruption seen in
  the earlier commit fix (A's success overwriting B, a refusal discarding an
  independent B, a transport failure losing the rollback identity).

## Verification (offline, prelinked deps, no installs)

- `tsc --noEmit` (webui) → **clean**.
- `vitest run src/tests/workbench-model.test.ts` → **29 passed** (9 folder
  operation tests: create, convert both ways, 5+ conversion block, folder
  exceeds four while side-by-side is capped, cross-mode move keeps one owner,
  ungroup, **first-folder migration gives every tab a known mode**).
- `vitest run src/tests/useSidebarState.test.tsx` → **22 passed** (the commit-queue
   cases — **A+B success without losing later ops**, **refused A keeps an
   independent B**, **unrelated queued edit survives a refusal**, **transport
   retry then 400 retains identity**, **400 rolls back + never replays**, **503
   retains + resends** — plus the v2-contract and rejected-save cases, and the
   new **unified-queue** cases: an **independent pin survives a commit
   confirming**, an **independent pin survives a commit refusal**, an
   **independent pin survives a transport retry of a pending commit**, a
   **coalesced optimistic edit never starts a second queue entry on resend**
   (a newer edit supersedes the in-flight one), and **an inbound subscription
   echo does not clobber a pending edit**).
- `vitest run src/tests/chat-list.test.tsx` → **45 passed** (folder member count
  + blocked conversion, side-by-side→folder conversion, create topic group).
- `vitest run src/tests/app-layout.test.tsx` → all pass (incl. **keeps panes and
  layout scoped to the current topic tab**, which exercises the commit queue
  across add-pane → rename → layout → remove, and the folder cases: a **>4
  folder renders only the selected member** as a single thread, **collapsing the
  active folder keeps the open thread**, **New topic in group creates/attaches/
  selects**, **a failed create leaves the folder unchanged**, **a refused attach
  creates exactly one topic, keeps it standalone, and surfaces the error**).
- `vitest run` (full webui) → **4065 passed, 1 skipped** (1 failed); the only
   failure is the **pre-existing** `settings-idle-compaction.test.tsx` ("Compaction
   model" combobox), which reproduces on the unmodified base (verified by stashing
   the ST2 changes and re-running it) and is unrelated to sidebar state or topic
   groups.
- `tsc -p tsconfig.json` (webui) → **clean** (no type errors).
- `ruff`/backend: **not touched** this turn (ST2 is UI-only); the ST1 backend
  (capability-checked writes, known-mode v2 validation) is unchanged and is the
  wire contract the client's save path targets.
- Disk total **3,515,994,624 B** vs **4,294,967,296 B** cap → **no overrun**.

## Gaps / follow-ups (not done in this turn)

- **Deep links / Back-Forward by topic id** into a folder member and the **mobile
  menu fallback** for the mode menu are not covered by a dedicated App test; the
  routing selects the member by active topic id (the folder-view test deep-links
  to a member), but a full Back/Forward and mobile-only path is not exercised.
- **Switching back to side-by-side layout restore** (retained pane order/split
  ratios and re-appending) is preserved in the model (layoutPaneKeys/splitRatios
  are kept) but the UI re-layout behavior is not explicitly tested.
- **Durable two-client reload** and the two-client round-trip from SPEC gate 1/4
  are covered at the model/backend level (ST1) and by the v2-contract save test,
  but not by a live two-client browser test (not feasible offline here).
 - **Full manual/browser verification** of ongoing background turns surviving a
   conversion was not performed offline.
 - **Two separate queues remain** for the workbench save path: the unified
   persistence queue (optimistic edit + confirmed saves) and the serialized commit
   queue. They are **serialized by the shared in-flight flag**, not merged into a
   single queue; the commit queue is deliberately kept distinct because it carries
   per-operation rollback identity and rebases a confirmed base, which the
   persistence queue does not.
 - **Confirmed-save + optimistic-edit interaction is verified only for independent
   fields** (a pin on `pinned_keys` alongside a rename on `title_overrides`). A
   save and an optimistic edit targeting the **same field** are not explicitly
   tested; the save's effect is folded into the optimistic delta, which is correct
   for independent fields but is not asserted for same-field overlap.
 - **Stale-base edge:** the shared in-flight exclusion prevents an optimistic edit
   going out ahead of a *pending* commit, but a commit whose server **canonical
   differs** from its optimistic snapshot is not explicitly tested (the mock
   round-trips the sent state), so re-composing the optimistic delta onto a
   changed canonical is not asserted.
 - The pre-existing `settings-idle-compaction.test.tsx` failure is out of scope.

No push / production merge / deploy performed. Awaiting review.
