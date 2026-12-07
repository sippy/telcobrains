# ST3 — Topic Group end-user UI: bounded final offline acceptance (g1)

Local ST3 acceptance for the Topic Group WebUI feature. Covers the outstanding
meaningful acceptance gaps left by ST2 (accepted on integration only) and corrects
the one concrete feature defect found while exercising them.

Branch: `st/topic-groups-20261205/local/ST3`
Base: `aa71f130342c9fea40aea82f07c833f048ab73df` (ST2 final)

Scope: bounded acceptance. No new design work, no unrelated refactors, no
production merge / push / deploy / live changes. Prelinked dependencies and
offline fixtures only; the tests below are harness (jsdom/happy-dom) coverage,
not live/browser verification.

## What was verified (the four acceptance gaps)

All four are covered by new harness tests in
`webui/src/tests/app-layout.test.tsx` and
`webui/src/tests/useSidebarState.test.tsx`:

### 1. Navigation to individual folder members, incl. Back/Forward
- Test: **"navigates between individual folder members with working Back/Forward."**
- Selecting a member from the sidebar routes to that member (`#/chat/<member>`),
  the folder projects only that member (one pane), and the browser **Back /
  Forward** (hash `pushState` + `popstate`) move between members, each rendering
  the correct member as the single thread. PASS.

### 2. Mobile / keyboard move-or-mode access
- **Concrete defect found & fixed (see below):** the `Sidebar` wrapper dropped
  `onSetTabMode` (and `onCreateFolderGroup`), so the folder **Group mode** control
  (and "Create topic group") **never rendered in the App** — even on desktop.
  ST2's chat-list tests passed only because they render `ChatList` directly with
  the handler; the App path (via `Sidebar`) never forwarded it.
- Test: **"offers the folder mode menu from the group actions and switches the
  mode."** Opens the group's action menu and asserts the **Group mode** submenu is
  offered with both **Side-by-side** and **Topic folder** radio options (the
  current mode checked). This directly regresses the fix. PASS.
- Test: **"switches a folder to side-by-side from the group menu via the Sidebar
  wrapper (desktop)."** Opens the group's action menu, opens the **Group mode**
  submenu, and **clicks the Side-by-side radio** (real interaction, connected
  mock), asserting the persisted snapshot rewrites `tab:folder` to
  `mode: "side-by-side"`. This exercises the full commit path
  (`onSetTabMode` → `commitWorkbenchState` → `setWorkbenchTabMode` →
  `setSidebarState`), not just the offered control. PASS.
- Test: **"creates a topic folder from the topic menu via the Sidebar wrapper
  (desktop)."** Opens a standalone topic's action menu and **clicks
  "Create topic group"** (real interaction, connected mock), asserting the persisted
  snapshot creates a folder tab holding the topic as its only member. PASS.
- Test: **"exposes folder organization from the mobile menu without enabling
  multi-pane rendering."** On a mobile viewport the folder **Group mode** menu is
  offered; switching the mode there **persists** the workbench change (connected
  mock → `setSidebarState`) while the thread **stays single-pane** (the mobile
  workbench never renders multi-pane, so the grid keeps exactly 1 pane). The menu
  is dismissed (Escape) before a member is tapped, and the member selection routes
  to the member while the pane count stays 1. PASS.
  - Note: on mobile the **structural group edits** (move / create-new-in-group) are
    still intentionally hidden (`mobileWorkbench ? undefined : …` in `App`); the
    **mode** control is now offered and functional on mobile without enabling
    multi-pane rendering.

### 3. Second client reopening a >4-member folder from persisted state
- Test: **"a second client reopens a >4-member topic folder from persisted state
  without downgrading it."** Asserts the persisted contract is a v2 **folder** with
  all five members, then simulates a **fresh client** (unmount → remount) loading
  the same persisted state and renders it as a folder (only the selected member
  mounts; a downgrade to a capped side-by-side would mount ≤4 panes and drop the
  fifth member). PASS.

### 4. A pending sidebar edit rebases when canonical differs from optimistic
- Test: **"rebases a pending edit onto a commit's canonical when it differs from
  the optimistic state."** A commit is in flight; an independent pin is made; the
  commit's **canonical** returns a field the optimistic snapshot never had (a title
  override). The pending pin's durable write carries **both** the pin and the
  canonical field — i.e. it was rebased onto the canonical, not the optimistic
  snapshot. PASS.

## Concrete defect fixed

`webui/src/components/Sidebar.tsx`: the `Sidebar` props type and its `ChatList`
render did not forward `onSetTabMode` or `onCreateFolderGroup`. The App passes both
in its sidebar props, but they were silently dropped at the `Sidebar` → `ChatList`
boundary, so:
- the folder **Group mode** submenu (side-by-side ⇄ topic folder, incl. the
  5+ member "move N out" conversion guard) never rendered in the App, and
- the per-topic **Create topic group** action never rendered in the App.

Fix: add both to `SidebarProps` and forward them to `<ChatList>` (2 props). This is
the only source change this turn; it is a minimal forwarding fix, not a refactor.

## Verification (offline, prelinked deps, no installs) — harness coverage

- `tsc -p tsconfig.json` (webui) → **clean**.
- `eslint` on `Sidebar.tsx`, `app-layout.test.tsx`, `useSidebarState.test.tsx` →
  **clean**.
- `vitest run src/tests/app-layout.test.tsx -t "folder"` → **11 passed** (the prior
  folder tests plus the new acceptance tests above, incl. the two end-to-end
  Sidebar-wrapper commit tests and the mobile single-pane mode-commit test).
- `vitest run src/tests/app-layout.test.tsx` → **146 passed** (full file).
- `vitest run src/tests/useSidebarState.test.tsx` → **23 passed** (22 prior + the
  rebase-on-canonical-differs test).
- `vitest run src/tests/workbench-model.test.ts` → **29 passed** (unchanged).
- `vitest run src/tests/chat-list.test.tsx` → **45 passed** (unchanged).
- `vitest run` (full webui) → the only failure is the **pre-existing**
  `settings-idle-compaction.test.tsx` ("Compaction model" combobox), which
  reproduces on the unmodified base and is unrelated to sidebar state or topic
  groups.

## Remaining limitations (not covered / not changed this turn)

- **Live/browser verification not performed.** Everything above is harness coverage
  (jsdom/happy-dom). A real browser Back/Forward, a real touch device, and a real
  two-client round-trip were not run (offline).
- **Mobile structural group edits (move / create-new-in-group) are disabled by
  design** in the existing `App` (`mobileWorkbench ? undefined : …`); the mobile
  **mode** control is now offered and its commit verified, but move / create-new-
  in-group remain desktop-only.
- **Pre-existing** `settings-idle-compaction.test.tsx` failure is out of scope.

No push / production merge / deploy / live changes performed. Awaiting review.
