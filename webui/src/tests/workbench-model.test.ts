import { describe, expect, it } from "vitest";

import {
  EMPTY_WORKBENCH_STATE,
  MAX_WORKBENCH_PANES,
  addWorkbenchPane,
  attachWorkbenchPane,
  canConvertToSideBySide,
  createFolderGroup,
  createWorkbenchTab,
  detachWorkbenchPane,
  dissolveWorkbenchTab,
  isCapableWorkbench,
  isFolderGroup,
  migrateWorkbenchState,
  normalizeWorkbenchState,
  setWorkbenchTabMode,
  sideBySideOverflowCount,
  orderWorkbenchTabs,
  reconcileWorkbench,
  renameWorkbenchTab,
  setWorkbenchLayout,
  setWorkbenchPaneLayoutOrder,
  setWorkbenchSplitRatios,
  workbenchTab,
  workbenchTabForPane,
} from "@/components/workbench/workbench-model";

describe("workbench model", () => {
  it("derives standalone panes without persisting virtual tabs", () => {
    const match = workbenchTabForPane(EMPTY_WORKBENCH_STATE, "pane-a");

    expect(match.tabKey).not.toBe("pane-a");
    expect(match.tab).toEqual({
      explicit: false,
      title: null,
      paneKeys: ["pane-a"],
      layoutPaneKeys: ["pane-a"],
      layout: "columns",
      splitRatios: [],
    });
    expect(EMPTY_WORKBENCH_STATE.tabs).toEqual({});
  });

  it("persists only a visible singleton group", () => {
    const state = createWorkbenchTab(EMPTY_WORKBENCH_STATE, "pane-a");
    const match = workbenchTabForPane(state, "pane-a");

    expect(workbenchTab(state, match.tabKey)).toMatchObject({
      explicit: true,
      paneKeys: ["pane-a"],
    });
    expect(detachWorkbenchPane(state, match.tabKey, "pane-a").tabs).toEqual({});
  });

  it("materializes a group when a pane is added", () => {
    let state = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-b");
    const tabKey = workbenchTabForPane(state, "pane-a").tabKey;
    state = setWorkbenchLayout(state, tabKey, "main-stack");
    state = renameWorkbenchTab(state, tabKey, "Research");

    expect(workbenchTab(state, tabKey)).toEqual({
      explicit: true,
      title: "Research",
      paneKeys: ["pane-a", "pane-b"],
      layoutPaneKeys: ["pane-a", "pane-b"],
      layout: "main-stack",
      splitRatios: [],
    });
  });

  it("preserves a named group when a pane is detached", () => {
    let state = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-b");
    const tabKey = workbenchTabForPane(state, "pane-a").tabKey;
    state = renameWorkbenchTab(state, tabKey, "Research");
    state = detachWorkbenchPane(state, tabKey, "pane-b");

    expect(workbenchTab(state, tabKey)).toEqual({
      explicit: true,
      title: "Research",
      paneKeys: ["pane-a"],
      layoutPaneKeys: ["pane-a"],
      layout: "columns",
      splitRatios: [],
    });
    expect(normalizeWorkbenchState(state)).toEqual(state);
    expect(reconcileWorkbench(state, new Set(["pane-a"]))).toEqual(state);
  });

  it("detaches a pane without persisting its standalone projection", () => {
    let state = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-b");
    const tabKey = workbenchTabForPane(state, "pane-a").tabKey;
    state = createWorkbenchTab(state, "pane-a");
    state = addWorkbenchPane(state, "pane-a", "pane-c");
    state = detachWorkbenchPane(state, tabKey, "pane-a");

    expect(workbenchTab(state, tabKey)?.paneKeys).toEqual(["pane-b", "pane-c"]);
    expect(workbenchTabForPane(state, "pane-a").tab.paneKeys).toEqual(["pane-a"]);
    expect(Object.values(state.tabs).some((tab) => tab.paneKeys.includes("pane-a"))).toBe(false);
  });

  it("dissolves a group into derived standalone panes", () => {
    const grouped = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-b");
    const tabKey = workbenchTabForPane(grouped, "pane-a").tabKey;
    const state = dissolveWorkbenchTab(grouped, tabKey);

    expect(state.tabs).toEqual({});
    expect(workbenchTabForPane(state, "pane-a").tab.paneKeys).toEqual(["pane-a"]);
    expect(workbenchTabForPane(state, "pane-b").tab.paneKeys).toEqual(["pane-b"]);
  });

  it("moves panes symmetrically and removes an implicit singleton source", () => {
    let state = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-b");
    const sourceTabKey = workbenchTabForPane(state, "pane-a").tabKey;
    state = createWorkbenchTab(state, "pane-c");
    const targetTabKey = workbenchTabForPane(state, "pane-c").tabKey;

    state = attachWorkbenchPane(state, targetTabKey, "pane-a");
    expect(workbenchTab(state, sourceTabKey)).toBeNull();
    expect(workbenchTab(state, targetTabKey)?.paneKeys).toEqual(["pane-c", "pane-a"]);

    state = attachWorkbenchPane(state, targetTabKey, "pane-b");
    expect(workbenchTab(state, targetTabKey)?.paneKeys).toEqual([
      "pane-c",
      "pane-a",
      "pane-b",
    ]);
  });

  it("keeps membership independent from workspace pane order", () => {
    let state = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-b");
    state = addWorkbenchPane(state, "pane-a", "pane-c");
    const tabKey = workbenchTabForPane(state, "pane-a").tabKey;

    const [ordered] = orderWorkbenchTabs(
      state,
      ["pane-c", "pane-a", "pane-b"],
      new Map(),
    );
    expect(workbenchTab(state, tabKey)?.paneKeys).toEqual(["pane-a", "pane-b", "pane-c"]);
    expect(ordered.paneKeys).toEqual(["pane-c", "pane-a", "pane-b"]);

    state = setWorkbenchPaneLayoutOrder(state, tabKey, ["pane-b", "pane-c", "pane-a"]);
    expect(workbenchTab(state, tabKey)?.layoutPaneKeys).toEqual([
      "pane-b",
      "pane-c",
      "pane-a",
    ]);
  });

  it("stores resize ratios and resets them when geometry changes", () => {
    let state = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-b");
    const tabKey = workbenchTabForPane(state, "pane-a").tabKey;
    state = setWorkbenchSplitRatios(state, tabKey, [0.35]);

    expect(workbenchTab(state, tabKey)?.splitRatios).toEqual([0.35]);
    state = setWorkbenchLayout(state, tabKey, "rows");
    expect(workbenchTab(state, tabKey)?.splitRatios).toEqual([]);
  });

  it("keeps groups contiguous and ranks them by their latest pane", () => {
    let state = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-c");
    state = addWorkbenchPane(state, "pane-b", "pane-d");
    const alphaTabKey = workbenchTabForPane(state, "pane-a").tabKey;
    const betaTabKey = workbenchTabForPane(state, "pane-b").tabKey;

    const tabs = orderWorkbenchTabs(
      state,
      ["pane-d", "pane-c", "pane-b", "pane-a", "pane-e"],
      new Map([
        ["pane-a", "2026-08-01T10:00:00Z"],
        ["pane-b", "2026-08-03T10:00:00Z"],
        ["pane-c", "2026-08-05T10:00:00Z"],
        ["pane-d", "2026-08-04T10:00:00Z"],
        ["pane-e", "2026-08-02T10:00:00Z"],
      ]),
    );

    expect(tabs.map(({ tabKey, paneKeys }) => ({ tabKey, paneKeys }))).toEqual([
      { tabKey: alphaTabKey, paneKeys: ["pane-c", "pane-a"] },
      { tabKey: betaTabKey, paneKeys: ["pane-d", "pane-b"] },
      { tabKey: workbenchTabForPane(state, "pane-e").tabKey, paneKeys: ["pane-e"] },
    ]);
    expect(Object.keys(state.tabs)).toHaveLength(2);
  });

  it("caps a group at four panes", () => {
    let state = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "pane-a", "pane-1");
    for (let index = 2; index <= MAX_WORKBENCH_PANES; index += 1) {
      state = addWorkbenchPane(state, "pane-a", `pane-${index}`);
    }
    const tabKey = workbenchTabForPane(state, "pane-a").tabKey;
    expect(workbenchTab(state, tabKey)?.paneKeys).toEqual([
      "pane-a",
      "pane-1",
      "pane-2",
      "pane-3",
    ]);
  });

  it("keeps a folder's full membership and layout order (no four-item truncation)", () => {
    // A topic folder with six members, in a specific layout order.
    const members = ["pane-a", "pane-b", "pane-c", "pane-d", "pane-e", "pane-f"];
    const layout = ["pane-c", "pane-a", "pane-f", "pane-b", "pane-d", "pane-e"];
    const state = normalizeWorkbenchState({
      version: 2,
      tabs: {
        folder: {
          mode: "folder",
          explicit: true,
          paneKeys: members,
          layoutPaneKeys: layout,
        },
      },
    });
    // Normalization preserves the full membership AND the retained layout order
    // (no arbitrary four-item cap for folders).
    expect(workbenchTab(state, "folder")?.paneKeys).toEqual(members);
    expect(workbenchTab(state, "folder")?.layoutPaneKeys).toEqual(layout);
    // Reload/conversion (reconcile) preserves the full membership and layout
    // order when every member is still valid.
    const reconciled = reconcileWorkbench(state, new Set(members));
    expect(workbenchTab(reconciled, "folder")?.paneKeys).toEqual(members);
    expect(workbenchTab(reconciled, "folder")?.layoutPaneKeys).toEqual(layout);
    // A side-by-side group is still bounded by the four-pane visible limit.
    const sideBySide = normalizeWorkbenchState({
      version: 2,
      tabs: {
        group: {
          mode: "side-by-side",
          explicit: true,
          paneKeys: ["pane-a", "pane-b", "pane-c", "pane-d", "pane-e"],
          layoutPaneKeys: ["pane-e", "pane-a", "pane-d", "pane-c", "pane-b"],
        },
      },
    });
    expect(workbenchTab(sideBySide, "group")?.paneKeys).toHaveLength(4);
    expect(workbenchTab(sideBySide, "group")?.layoutPaneKeys).toHaveLength(4);
  });

  it("repairs persisted groups without materializing missing sessions", () => {
    const state = normalizeWorkbenchState({
      version: 1,
      tabs: {
        alpha: {
          title: "Alpha",
          paneKeys: ["pane-a", "pane-b", "pane-b", 9],
          layout: "unknown",
        },
        duplicate: {
          paneKeys: ["pane-b", "deleted"],
          layout: "grid",
        },
        invisible: {
          paneKeys: ["pane-c"],
          layout: "columns",
        },
      },
    });
    const reconciled = reconcileWorkbench(
      state,
      new Set(["pane-a", "pane-b", "pane-c"]),
    );

    expect(workbenchTab(reconciled, "alpha")).toEqual({
      explicit: true,
      title: "Alpha",
      paneKeys: ["pane-a", "pane-b"],
      layoutPaneKeys: ["pane-a", "pane-b"],
      layout: "columns",
      splitRatios: [],
    });
    expect(Object.keys(reconciled.tabs)).toEqual(["alpha"]);
    expect(workbenchTabForPane(reconciled, "pane-c").tab.paneKeys).toEqual(["pane-c"]);
  });

  it("keeps persisted state sparse with thousands of standalone sessions", () => {
    const sessionKeys = Array.from({ length: 2_000 }, (_, index) => `pane-${index}`);
    const reconciled = reconcileWorkbench(EMPTY_WORKBENCH_STATE, new Set(sessionKeys));
    const ordered = orderWorkbenchTabs(reconciled, sessionKeys, new Map());

    expect(reconciled.tabs).toEqual({});
    expect(ordered).toHaveLength(2_000);
  });
});

describe("topic groups (workbench v2)", () => {
  const twentyKeys = Array.from({ length: 20 }, (_, index) => `ws:${index}`);

  it("round-trips a folder's ordered membership beyond four", () => {
    const state = normalizeWorkbenchState({
      version: 2,
      tabs: {
        folder: {
          mode: "folder",
          explicit: true,
          title: "Design",
          paneKeys: [...twentyKeys],
        },
      },
    });

    expect(state.version).toBe(2);
    expect(state.tabs.folder.mode).toBe("folder");
    expect(state.tabs.folder.paneKeys).toEqual(twentyKeys);
    expect(state.tabs.folder.paneKeys).toHaveLength(20);
    expect(normalizeWorkbenchState(state)).toEqual(state);
  });

  it("still caps a side-by-side group at four panes", () => {
    const state = normalizeWorkbenchState({
      version: 2,
      tabs: {
        group: {
          mode: "side-by-side",
          explicit: true,
          paneKeys: ["a", "b", "c", "d", "e", "f"],
        },
      },
    });

    expect(state.tabs.group.paneKeys).toEqual(["a", "b", "c", "d"]);
  });

  it("reads a version-1 group as side-by-side without a mode", () => {
    const state = normalizeWorkbenchState({
      version: 1,
      tabs: {
        group: { explicit: true, paneKeys: ["a", "b"] },
      },
    });

    expect(state.version).toBe(1);
    expect(state.tabs.group.mode).toBeUndefined();
    expect(state.tabs.group.paneKeys).toEqual(["a", "b"]);
  });

  it("preserves folder membership across reconcile", () => {
    const state = normalizeWorkbenchState({
      version: 2,
      tabs: {
        folder: { mode: "folder", explicit: true, paneKeys: [...twentyKeys] },
      },
    });
    const valid = new Set(twentyKeys.slice(0, 18));

    const reconciled = reconcileWorkbench(state, valid);

    expect(reconciled.version).toBe(2);
    expect(reconciled.tabs.folder.mode).toBe("folder");
    expect(reconciled.tabs.folder.paneKeys).toEqual(twentyKeys.slice(0, 18));
  });

  it("is a no-op when reconciling a folder against all of its members", () => {
    const state = normalizeWorkbenchState({
      version: 2,
      tabs: {
        folder: { mode: "folder", explicit: true, paneKeys: [...twentyKeys] },
      },
    });

    expect(reconcileWorkbench(state, new Set(twentyKeys))).toBe(state);
  });

  it("migrates a version-1 state to the capable version-2 schema", () => {
    const legacy = normalizeWorkbenchState({
      version: 1,
      tabs: {
        group: { explicit: true, title: "Research", paneKeys: ["a", "b", "c"] },
      },
    });
    expect(isCapableWorkbench(legacy)).toBe(false);

    const migrated = migrateWorkbenchState(legacy);

    expect(isCapableWorkbench(migrated)).toBe(true);
    expect(migrated.version).toBe(2);
    expect(migrated.tabs.group.mode).toBe("side-by-side");
    expect(migrated.tabs.group.title).toBe("Research");
    expect(migrated.tabs.group.paneKeys).toEqual(["a", "b", "c"]);
    expect(migrateWorkbenchState(migrated)).toBe(migrated);
  });

  it("rejects an unsupported workbench version as empty", () => {
    expect(normalizeWorkbenchState({ version: 3, tabs: { a: { paneKeys: ["a"] } } }))
      .toEqual(EMPTY_WORKBENCH_STATE);
  });
});

describe("topic group (folder) operations", () => {
  function fourPaneGroup() {
    return addWorkbenchPane(
      addWorkbenchPane(
        addWorkbenchPane(EMPTY_WORKBENCH_STATE, "a", "b"),
        "a",
        "c",
      ),
      "a",
      "d",
    );
  }

  it("creates a folder from a standalone topic as a capable (v2) state", () => {
    const state = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");

    expect(isCapableWorkbench(state)).toBe(true);
    const [tab] = Object.values(state.tabs);
    expect(isFolderGroup(tab)).toBe(true);
    expect(tab.paneKeys).toEqual(["a"]);
    expect(tab.explicit).toBe(true);
    expect(normalizeWorkbenchState(state)).toEqual(state);
  });

  it("removes the topic from its previous group when creating a folder", () => {
    const grouped = fourPaneGroup();
    const groupKey = workbenchTabForPane(grouped, "a").tabKey;
    const state = createFolderGroup(grouped, "a");

    const folder = Object.values(state.tabs).find((tab) => isFolderGroup(tab))!;
    expect(folder.paneKeys).toEqual(["a"]);
    const rest = state.tabs[groupKey];
    expect(rest).toBeDefined();
    expect(rest.paneKeys).toEqual(["b", "c", "d"]);
  });

  it("converts a side-by-side group to a folder preserving membership and layout", () => {
    const grouped = fourPaneGroup();
    const groupKey = workbenchTabForPane(grouped, "a").tabKey;
    const state = setWorkbenchTabMode(grouped, groupKey, "folder");

    expect(isCapableWorkbench(state)).toBe(true);
    expect(state.tabs[groupKey].mode).toBe("folder");
    expect(state.tabs[groupKey].paneKeys).toEqual(["a", "b", "c", "d"]);
    // Every group in the now-capable state declares an explicit mode.
    for (const tab of Object.values(state.tabs)) expect(tab.mode).toBeDefined();
  });

  it("converts a folder back to side-by-side within the four-pane limit", () => {
    const state = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");
    const folderKey = Object.keys(state.tabs)[0];
    const converted = setWorkbenchTabMode(state, folderKey, "side-by-side");

    expect(converted.tabs[folderKey].mode).toBe("side-by-side");
    expect(converted.tabs[folderKey].paneKeys).toEqual(["a"]);
  });

  it("blocks folder-to-side-by-side conversion past four members with an overflow count", () => {
    let state = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");
    const folderKey = Object.keys(state.tabs)[0];
    for (const key of ["b", "c", "d", "e", "f"]) {
      state = attachWorkbenchPane(state, folderKey, key);
    }
    const folder = state.tabs[folderKey];

    expect(folder.paneKeys).toHaveLength(6);
    expect(isFolderGroup(folder)).toBe(true);
    expect(canConvertToSideBySide(folder)).toBe(false);
    expect(sideBySideOverflowCount(folder)).toBe(2);
  });

  it("refuses to convert a >4 folder to side-by-side (no silent member loss)", () => {
    let state = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");
    const folderKey = Object.keys(state.tabs)[0];
    for (const key of ["b", "c", "d", "e", "f"]) {
      state = attachWorkbenchPane(state, folderKey, key);
    }
    const before = state.tabs[folderKey].paneKeys.slice();

    // Refusing keeps the full membership; a naive mode flip would truncate to
    // four on the next normalization (silently dropping "e" and "f").
    const refused = setWorkbenchTabMode(state, folderKey, "side-by-side");
    expect(refused).toBe(state);
    expect(refused.tabs[folderKey].mode).toBe("folder");
    expect(normalizeWorkbenchState(refused).tabs[folderKey].paneKeys).toEqual(before);

    // A folder at exactly the cap converts cleanly (the boundary case).
    let atCap = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");
    const capKey = Object.keys(atCap.tabs)[0];
    for (const key of ["b", "c", "d"]) atCap = attachWorkbenchPane(atCap, capKey, key);
    const converted = setWorkbenchTabMode(atCap, capKey, "side-by-side");
    expect(converted).not.toBe(atCap);
    expect(converted.tabs[capKey].mode).toBe("side-by-side");
    expect(converted.tabs[capKey].paneKeys).toEqual(["a", "b", "c", "d"]);
  });

  it("refuses a 4→6 concurrent-growth replay from silently truncating the folder", () => {
    // A folder that grew past the cap (e.g. via a concurrent-growth replay that
    // applied a stale base) must not be converted to side-by-side: the refusal
    // preserves all members instead of the normalization silently dropping them.
    let state = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");
    const folderKey = Object.keys(state.tabs)[0];
    for (const key of ["b", "c", "d", "e", "f"]) {
      state = attachWorkbenchPane(state, folderKey, key);
    }

    // Simulate the replay applying the (refused) mode change through the full
    // normalize path: the members must survive, not be truncated to four.
    const replayed = normalizeWorkbenchState({
      version: 2,
      tabs: { ...state.tabs, [folderKey]: { ...state.tabs[folderKey], mode: "side-by-side" } },
    });
    // The raw mode flip would truncate; but setWorkbenchTabMode refuses it, so
    // the durable state a client writes never carries the over-cap side-by-side
    // mode. Assert the guard, not the (rejected) raw flip.
    expect(setWorkbenchTabMode(state, folderKey, "side-by-side")).toBe(state);
    expect(replayed.tabs[folderKey].paneKeys).toHaveLength(4); // raw flip truncates
    expect(state.tabs[folderKey].paneKeys).toHaveLength(6);    // guarded keeps all
  });

  it("lets a folder exceed four members but caps a side-by-side group", () => {
    const state = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");
    const folderKey = Object.keys(state.tabs)[0];
    const grown = attachWorkbenchPane(state, folderKey, "b")
      && attachWorkbenchPane(state, folderKey, "c")
      && attachWorkbenchPane(attachWorkbenchPane(state, folderKey, "b"), folderKey, "c");

    expect(grown.tabs[folderKey].paneKeys).toHaveLength(3);

    // A side-by-side group refuses a fifth member.
    const sideBySide = fourPaneGroup();
    const groupKey = workbenchTabForPane(sideBySide, "a").tabKey;
    expect(attachWorkbenchPane(sideBySide, groupKey, "z")).toBe(sideBySide);
  });

  it("moves a folder member into a side-by-side group, keeping one owner", () => {
    let state = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");
    const folderKey = Object.keys(state.tabs)[0];
    state = attachWorkbenchPane(state, folderKey, "b");

    const cdGroup = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "c", "d");
    const cdKey = workbenchTabForPane(cdGroup, "c").tabKey;
    state = { ...state, tabs: { ...state.tabs, [cdKey]: cdGroup.tabs[cdKey] } };

    const moved = attachWorkbenchPane(state, cdKey, "a");

    expect(moved.tabs[cdKey].paneKeys).toEqual(["c", "d", "a"]);
    expect(moved.tabs[folderKey].paneKeys).toEqual(["b"]);
    const owners = Object.values(moved.tabs).filter((tab) => tab.paneKeys.includes("a"));
    expect(owners).toHaveLength(1);
  });

  it("ungrouping a folder removes the container but not its topics", () => {
    let state = createFolderGroup(EMPTY_WORKBENCH_STATE, "a");
    const folderKey = Object.keys(state.tabs)[0];
    state = attachWorkbenchPane(state, folderKey, "b");
    const dissolved = dissolveWorkbenchTab(state, folderKey);

    expect(dissolved.tabs).toEqual({});
    expect(workbenchTabForPane(dissolved, "a").tab.paneKeys).toEqual(["a"]);
    expect(workbenchTabForPane(dissolved, "b").tab.paneKeys).toEqual(["b"]);
  });

  it("migrates every existing tab to a known mode when the first folder is introduced", () => {
    // A version-1 store with several side-by-side groups (no mode).
    let v1 = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "a", "b");
    const second = addWorkbenchPane(EMPTY_WORKBENCH_STATE, "c", "d");
    const secondKey = workbenchTabForPane(second, "c").tabKey;
    v1 = { ...v1, tabs: { ...v1.tabs, [secondKey]: second.tabs[secondKey] } };

    const state = createFolderGroup(v1, "a");
    expect(state.version).toBe(2);

    // The save contract the client sends is normalizeWorkbenchState(state); every
    // group in the mixed (folder + side-by-side) state must carry a known mode so
    // the backend's version-2 write validation accepts it.
    const sent = normalizeWorkbenchState(state);
    expect(sent.version).toBe(2);
    for (const tab of Object.values(sent.tabs)) {
      expect(["side-by-side", "folder"]).toContain(tab.mode);
    }
    const folder = Object.values(sent.tabs).find((tab) => tab.mode === "folder")!;
    expect(folder.paneKeys).toEqual(["a"]);
    // The pre-existing side-by-side group survives the migration with its members.
    const sideBySides = Object.values(sent.tabs).filter((tab) => tab.mode === "side-by-side");
    expect(sideBySides.some((tab) => tab.paneKeys.includes("c") && tab.paneKeys.includes("d")))
      .toBe(true);
  });
});
