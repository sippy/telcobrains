import { act, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";

import { useSidebarState } from "@/hooks/useSidebarState";
import type { NanobotClient } from "@/lib/nanobot-client";
import type { ConnectionStatus, SidebarStatePayload, SidebarStateWrite, WorkbenchState } from "@/lib/types";
import { ClientProvider } from "@/providers/ClientProvider";

type SidebarWrite = {
  state: SidebarStateWrite;
  resolve: (saved?: SidebarStatePayload) => void;
  reject: (error: Error) => void;
};

// The wire form of a preference-only write: the local state minus the workbench
// (which the server preserves). Used to assert a sent payload precisely.
function withoutWorkbenchOf(state: SidebarStatePayload): SidebarStateWrite {
  const rest: SidebarStateWrite = { ...state };
  delete rest.workbench;
  return rest;
}

async function renderLoadedSidebarState() {
  const writes: SidebarWrite[] = [];
  let status: ConnectionStatus = "open";
  let onStatus: ((status: ConnectionStatus) => void) | undefined;
  let onState: ((state: SidebarStatePayload) => void) | undefined;
  // Mirror the server's workbench preservation: a write that carries a workbench
  // becomes the new durable workbench on confirmation; a write that omits it (a
  // preference-only write) keeps the current durable workbench, and the canonical
  // response always includes it. A rejected write never advances it.
  let durableWorkbench: WorkbenchState = { version: 1, tabs: {} };
  const setSidebarState = vi.fn((state: SidebarStateWrite) => new Promise<SidebarStatePayload>(
    (resolve, reject) => writes.push({
      state,
      resolve: (saved?: SidebarStatePayload) => {
        const canonical = saved ?? { ...state, workbench: state.workbench ?? durableWorkbench };
        if (canonical.workbench) durableWorkbench = canonical.workbench;
        resolve(canonical);
      },
      reject,
    }),
  ));
  const client = {
    get status() { return status; },
    onStatus: (handler: (status: ConnectionStatus) => void) => {
      onStatus = handler;
      handler(status);
      return () => { onStatus = undefined; };
    },
    onSidebarStateUpdate: (handler: (state: SidebarStatePayload) => void) => {
      onState = handler;
      return () => { onState = undefined; };
    },
    setSidebarState,
  } as unknown as NanobotClient;
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({
    title_overrides: { "websocket:a": "Saved title", "websocket:b": "Other title" },
  })));
  const wrapper = ({ children }: { children: ReactNode }) => (
    <ClientProvider client={client} token="token">{children}</ClientProvider>
  );
  const hook = renderHook(() => useSidebarState([], false), { wrapper });
  await waitFor(() => expect(hook.result.current.loading).toBe(false));
  return {
    ...hook,
    writes,
    setSidebarState,
    setStatus: (next: ConnectionStatus) => { status = next; onStatus?.(next); },
    receive: (state: SidebarStatePayload) => onState?.(state),
  };
}

// Deep clone via JSON (available in the jsdom test environment).
function cloneState<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

// A shared in-memory server mirroring the backend's workbench preservation AND
// the workbench revision/precondition: a workbench-carrying write that is based
// on a stale base revision is rejected with a 409 (StaleWorkbenchError); a
// write that carries a (matching) workbench replaces the durable workbench and
// bumps the revision; a preference-only write (omitting the workbench) keeps
// the durable workbench and revision. Reloading returns the durable state.
type ServerClient = "A" | "B";
type ServerWrite = { client: ServerClient; state: SidebarStateWrite; base?: number };
// Mirrors the client's WebUIMutationError(409) so the hook's conflict detection
// (name === "WebUIMutationError" && status === 409) fires on a stale base.
class StaleWorkbenchError extends Error {
  status = 409;
  constructor(message: string) {
    super(message);
    this.name = "WebUIMutationError";
  }
}
function makeServer(initial: SidebarStatePayload) {
  const server = cloneState({ ...initial, workbench_revision: initial.workbench_revision ?? 0 });
  const writes: ServerWrite[] = [];
  const setSidebarState = (client: ServerClient) => (
    s: SidebarStateWrite,
    base?: number,
  ): Promise<SidebarStatePayload> => new Promise((resolve, reject) => {
    writes.push({ client, state: s, base });
    const hasWorkbench = s.workbench !== undefined;
    // A workbench write based on a stale base is a 409 conflict (no overwrite).
    if (hasWorkbench && base !== undefined && base !== server.workbench_revision) {
      reject(new StaleWorkbenchError("stale workbench revision"));
      return;
    }
    if (hasWorkbench) {
      server.workbench = cloneState(s.workbench!);
      server.workbench_revision = (server.workbench_revision ?? 0) + 1;
    }
    // A preference-only write (no workbench) keeps the durable workbench and
    // revision and applies the preference fields.
    Object.assign(server, {
      pinned_keys: s.pinned_keys,
      archived_keys: s.archived_keys,
      session_order: s.session_order,
      title_overrides: s.title_overrides,
      project_name_overrides: s.project_name_overrides,
      tags_by_key: s.tags_by_key,
      collapsed_groups: s.collapsed_groups,
      view: s.view,
    });
    resolve(cloneState(server));
  });
  return {
    writes,
    setSidebarState,
    reload: () => cloneState(server),
  };
}

// A client bound to the shared server, exposing connection control for the test.
function makeClient(server: ReturnType<typeof makeServer>, clientId: ServerClient) {
  let status: ConnectionStatus = "open";
  let onStatus: ((s: ConnectionStatus) => void) | undefined;
  let onState: ((s: SidebarStatePayload) => void) | undefined;
  const client = {
    get status() { return status; },
    onStatus: (handler: (s: ConnectionStatus) => void) => {
      onStatus = handler;
      handler(status);
      return () => { onStatus = undefined; };
    },
    onSidebarStateUpdate: (handler: (s: SidebarStatePayload) => void) => {
      onState = handler;
      return () => { onState = undefined; };
    },
    setSidebarState: server.setSidebarState(clientId),
  } as unknown as NanobotClient;
  return {
    client,
    setStatus: (next: ConnectionStatus) => { status = next; onStatus?.(next); },
    receive: (state: SidebarStatePayload) => onState?.(state),
  };
}

describe("useSidebarState", () => {
  it("blocks writes after a failed read and retries before allowing edits", async () => {
    const setSidebarState = vi.fn(async (state: SidebarStatePayload) => state);
    const client = {
      status: "open",
      onStatus: () => () => {},
      onSidebarStateUpdate: () => () => {},
      setSidebarState,
    } as unknown as NanobotClient;
    const saved = {
      pinned_keys: ["websocket:old"],
      archived_keys: ["websocket:archived"],
      title_overrides: { "websocket:old": "Saved title" },
      tags_by_key: { "websocket:old": ["important"] },
      session_order: ["websocket:old", "websocket:archived"],
    };
    const fetch = vi.fn()
      .mockRejectedValueOnce(new Error("Gateway restarting"))
      .mockResolvedValue({ ok: true, json: async () => saved });
    vi.stubGlobal("fetch", fetch);
    const wrapper = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={client} token="token">{children}</ClientProvider>
    );
    const { result, unmount } = renderHook(() => useSidebarState([], false), { wrapper });
    await act(async () => {});
    expect(fetch).toHaveBeenCalled();
    await act(async () => {
      await expect(result.current.rename("websocket:old", "New title"))
        .rejects.toThrow("Sidebar state is not loaded");
      await result.current.update((current) => ({ ...current, pinned_keys: ["websocket:new"] }));
    });
    expect(setSidebarState).not.toHaveBeenCalled();
    expect(result.current.loading).toBe(true);
    await waitFor(() => expect(result.current.loading).toBe(false), { timeout: 5_000 });
    expect(result.current.state).toEqual(expect.objectContaining(saved));
    await act(async () => {
      await result.current.update((current) => ({
        ...current, pinned_keys: [...current.pinned_keys, "websocket:new"],
      }));
    });
    expect(setSidebarState).toHaveBeenCalledTimes(1);
    expect(setSidebarState).toHaveBeenCalledWith(expect.objectContaining({
      ...saved, pinned_keys: ["websocket:old", "websocket:new"],
    }));
    unmount();
  }, 10_000);

  it.each([
    { outcome: "fails", status: 503 },
    { outcome: "returns an older snapshot", status: 200 },
  ])("preserves pushed state when the initial fetch $outcome", async ({ status }) => {
    let resolveInitialFetch!: (response: Response) => void;
    const initialFetch = new Promise<Response>((resolve) => { resolveInitialFetch = resolve; });
    let receive: ((state: SidebarStatePayload) => void) | undefined;
    const setSidebarState = vi.fn(async (state: SidebarStatePayload) => state);
    const client = {
      status: "open",
      onStatus: () => () => {},
      onSidebarStateUpdate: (handler: (state: SidebarStatePayload) => void) => {
        receive = handler;
        return () => { receive = undefined; };
      },
      setSidebarState,
    } as unknown as NanobotClient;
    vi.stubGlobal("fetch", vi.fn().mockReturnValue(initialFetch));
    const wrapper = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={client} token="token">{children}</ClientProvider>
    );
    const { result } = renderHook(() => useSidebarState([], false), { wrapper });
    const pushed: SidebarStatePayload = {
      ...result.current.state,
      pinned_keys: ["websocket:saved"],
      archived_keys: ["websocket:archived"],
      session_order: ["websocket:saved", "websocket:archived"],
      title_overrides: { "websocket:saved": "Saved title" },
      tags_by_key: { "websocket:saved": ["saved-tag"] },
    };

    act(() => receive?.(pushed));
    expect(result.current.loading).toBe(false);
    await act(async () => { resolveInitialFetch(Response.json({}, { status })); });
    expect(result.current.state).toEqual(pushed);
    expect(setSidebarState).not.toHaveBeenCalled();

    await act(async () => {
      await result.current.update((current) => ({
        ...current, pinned_keys: [...current.pinned_keys, "websocket:new"],
      }));
    });
    // A preference-only write omits the workbench on the wire (the server
    // preserves the durable workbench), so the sent payload is the pushed state
    // minus the workbench, with the new pin.
    expect(setSidebarState).toHaveBeenCalledWith({
      ...withoutWorkbenchOf(pushed), pinned_keys: ["websocket:saved", "websocket:new"],
    });
  });

  it("stops a scheduled read retry once a server push supplies state", async () => {
    vi.useFakeTimers();
    let unmount: (() => void) | undefined;
    try {
      let receive: ((state: SidebarStatePayload) => void) | undefined;
      const client = {
        status: "open",
        onStatus: () => () => {},
        onSidebarStateUpdate: (handler: (state: SidebarStatePayload) => void) => {
          receive = handler;
          return () => { receive = undefined; };
        },
        setSidebarState: vi.fn(async (state: SidebarStatePayload) => state),
      } as unknown as NanobotClient;
      const fetch = vi.fn()
        .mockResolvedValueOnce(Response.json({}, { status: 503 }))
        .mockResolvedValue(Response.json({}));
      vi.stubGlobal("fetch", fetch);
      const wrapper = ({ children }: { children: ReactNode }) => (
        <ClientProvider client={client} token="token">{children}</ClientProvider>
      );
      const hook = renderHook(() => useSidebarState([], false), { wrapper });
      unmount = hook.unmount;
      await act(async () => {});
      expect(hook.result.current.loading).toBe(true);
      const pushed: SidebarStatePayload = {
        ...hook.result.current.state, pinned_keys: ["websocket:saved"],
      };
      act(() => receive?.(pushed));
      await act(async () => { await vi.advanceTimersByTimeAsync(3_000); });
      expect(hook.result.current.loading).toBe(false);
      expect(hook.result.current.state).toEqual(pushed);
      expect(fetch).toHaveBeenCalledTimes(1);
    } finally {
      unmount?.();
      vi.useRealTimers();
    }
  });

  it("keeps queued rename titles hidden until each acknowledgement", async () => {
    const { result, writes, setSidebarState, receive } = await renderLoadedSidebarState();
    let first!: Promise<void>;
    let second!: Promise<void>;
    const finished: string[] = [];
    act(() => {
      first = result.current.rename("websocket:a", "First requested").then(() => {
        finished.push("a");
      });
      second = result.current.rename("websocket:b", "Second requested").then(() => {
        finished.push("b");
      });
    });
    expect(setSidebarState).toHaveBeenCalledTimes(1);
    expect(writes[0].state.title_overrides["websocket:a"]).toBe("First requested");
    act(() => receive(writes[0].state as SidebarStatePayload));
    expect(result.current.state.title_overrides).toEqual({
      "websocket:a": "Saved title", "websocket:b": "Other title",
    });
    expect(finished).toEqual([]);

    await act(async () => {
      writes[0].resolve({
        ...writes[0].state,
        title_overrides: { "websocket:a": "First canonical", "websocket:b": "Other title" },
      } as SidebarStatePayload);
      await first;
    });
    expect(finished).toEqual(["a"]);
    expect(result.current.state.title_overrides).toEqual({
      "websocket:a": "First canonical", "websocket:b": "Other title",
    });
    expect(setSidebarState).toHaveBeenCalledTimes(2);
    expect(writes[1].state.title_overrides).toEqual({
      "websocket:a": "First canonical", "websocket:b": "Second requested",
    });
    await act(async () => { writes[1].resolve(); await second; });
    expect(finished).toEqual(["a", "b"]);
    expect(result.current.state.title_overrides).toEqual({
      "websocket:a": "First canonical", "websocket:b": "Second requested",
    });
  });

  it("rejects a failed rename without retrying it until the user asks again", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let rename!: Promise<void>;
    act(() => { rename = result.current.rename("websocket:a", "Requested title"); });
    const rejected = expect(rename).rejects.toThrow("Rename failed");
    act(() => {
      void result.current.update((current) => ({ ...current, pinned_keys: ["websocket:b"] }));
    });
    expect(setSidebarState).toHaveBeenCalledTimes(1);
    await act(async () => { writes[0].reject(new Error("Rename failed")); await rejected; });
    expect(result.current.state.title_overrides["websocket:a"]).toBe("Saved title");
    expect(result.current.state.pinned_keys).toEqual(["websocket:b"]);
    expect(setSidebarState).toHaveBeenCalledTimes(2);
    // A preference-only write omits the workbench on the wire; the durable
    // workbench is preserved in the confirmed base.
    expect(writes[1].state).toEqual(withoutWorkbenchOf(result.current.state));
    await act(async () => { writes[1].resolve(); });
    act(() => { setStatus("closed"); setStatus("open"); });
    expect(setSidebarState).toHaveBeenCalledTimes(2);

    act(() => { rename = result.current.rename("websocket:a", "Requested title"); });
    expect(setSidebarState).toHaveBeenCalledTimes(3);
    expect(result.current.state.title_overrides["websocket:a"]).toBe("Saved title");
    expect(writes[2].state.pinned_keys).toEqual(["websocket:b"]);
    await act(async () => { writes[2].resolve(); await rename; });
    expect(result.current.state.title_overrides["websocket:a"]).toBe("Requested title");
  });

  it("drains optimistic writes before renaming and preserves edits made during the rename", async () => {
    const { result, writes, setSidebarState } = await renderLoadedSidebarState();
    let rename!: Promise<void>;
    act(() => {
      void result.current.update((current) => ({ ...current, pinned_keys: ["websocket:a"] }));
      rename = result.current.rename("websocket:a", "Requested title");
      void result.current.update((current) => ({ ...current, archived_keys: ["websocket:b"] }));
      void result.current.update((current) => ({
        ...current, view: { ...current.view, density: "compact" },
      }));
    });
    expect(setSidebarState).toHaveBeenCalledTimes(1);
    await act(async () => { writes[0].resolve(); });
    expect(setSidebarState).toHaveBeenCalledTimes(2);
    expect(writes[1].state).toEqual(expect.objectContaining({
      pinned_keys: ["websocket:a"],
      archived_keys: ["websocket:b"],
      view: expect.objectContaining({ density: "compact" }),
    }));
    expect(writes[1].state.title_overrides["websocket:a"]).toBe("Saved title");
    await act(async () => { writes[1].resolve(); });
    expect(setSidebarState).toHaveBeenCalledTimes(3);
    expect(writes[2].state).toEqual({
      ...writes[1].state,
      title_overrides: { "websocket:a": "Requested title", "websocket:b": "Other title" },
    });
    expect(result.current.state.title_overrides["websocket:a"]).toBe("Saved title");

    act(() => {
      void result.current.update((current) => ({ ...current, pinned_keys: [] }));
      void result.current.update((current) => ({
        ...current, tags_by_key: { "websocket:b": ["important"] },
      }));
      void result.current.update((current) => ({
        ...current, view: { ...current.view, density: "comfortable" },
      }));
    });
    expect(setSidebarState).toHaveBeenCalledTimes(3);
    expect(result.current.state.title_overrides["websocket:a"]).toBe("Saved title");
    await act(async () => {
      writes[2].resolve({
        ...writes[2].state,
        title_overrides: { "websocket:a": "Canonical title", "websocket:b": "Other title" },
      } as SidebarStatePayload);
      await rename;
    });
    expect(result.current.state).toEqual(expect.objectContaining({
      pinned_keys: [],
      archived_keys: ["websocket:b"],
      tags_by_key: { "websocket:b": ["important"] },
      view: expect.objectContaining({ density: "comfortable" }),
      title_overrides: { "websocket:a": "Canonical title", "websocket:b": "Other title" },
    }));
    expect(setSidebarState).toHaveBeenCalledTimes(4);
    // A preference-only write omits the workbench on the wire; the durable
    // workbench is preserved in the confirmed base.
    expect(writes[3].state).toEqual(withoutWorkbenchOf(result.current.state));
    await act(async () => { writes[3].resolve(); });
    expect(result.current.state.title_overrides["websocket:a"]).toBe("Canonical title");
  });

  it("rejects waiting renames when an earlier optimistic write fails but retains its latest retry", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      void result.current.update((current) => ({ ...current, pinned_keys: ["websocket:a"] }));
      first = result.current.rename("websocket:a", "First requested");
      second = result.current.rename("websocket:b", "Second requested");
      void result.current.update((current) => ({
        ...current, tags_by_key: { "websocket:b": ["important"] },
      }));
    });
    const firstRejected = expect(first).rejects.toThrow("Save failed");
    const secondRejected = expect(second).rejects.toThrow("Save failed");
    await act(async () => {
      writes[0].reject(new Error("Save failed"));
      await Promise.all([firstRejected, secondRejected]);
    });
    expect(setSidebarState).toHaveBeenCalledTimes(1);
    expect(result.current.state.title_overrides).toEqual({
      "websocket:a": "Saved title", "websocket:b": "Other title",
    });
    expect(result.current.state.tags_by_key).toEqual({ "websocket:b": ["important"] });
    act(() => { setStatus("closed"); setStatus("open"); });
    expect(setSidebarState).toHaveBeenCalledTimes(2);
    expect(writes[1].state).toEqual(withoutWorkbenchOf(result.current.state));
    expect(writes[1].state.pinned_keys).toEqual(["websocket:a"]);
    await act(async () => { writes[1].resolve(); });
    expect(setSidebarState).toHaveBeenCalledTimes(2);
  });

  it("rejects new and waiting renames on disconnect without replaying them on reconnect", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let rename!: Promise<void>;
    act(() => {
      void result.current.update((current) => ({ ...current, pinned_keys: ["websocket:a"] }));
      rename = result.current.rename("websocket:a", "Requested title");
    });
    const rejected = expect(rename).rejects.toThrow("WebUI connection is not open");
    await act(async () => { setStatus("closed"); await rejected; });
    await act(async () => {
      await expect(result.current.rename("websocket:b", "Offline title"))
        .rejects.toThrow("WebUI connection is not open");
      await result.current.update((current) => ({ ...current, archived_keys: ["websocket:b"] }));
      writes[0].resolve();
    });
    expect(setSidebarState).toHaveBeenCalledTimes(1);
    expect(result.current.state.title_overrides).toEqual({
      "websocket:a": "Saved title", "websocket:b": "Other title",
    });
    expect(result.current.state.archived_keys).toEqual(["websocket:b"]);
    act(() => setStatus("open"));
    expect(setSidebarState).toHaveBeenCalledTimes(2);
    expect(writes[1].state).toEqual(withoutWorkbenchOf(result.current.state));
    await act(async () => { writes[1].resolve(); });
    expect(setSidebarState).toHaveBeenCalledTimes(2);
  });

  it("serializes full-state writes so an older request cannot overwrite a newer update", async () => {
    let resolveFirstWrite: (() => void) | null = null;
    let sidebarStateUpdateHandler: ((state: SidebarStatePayload) => void) | null = null;
    const setSidebarState = vi.fn()
      .mockImplementationOnce((state: SidebarStatePayload) => new Promise<SidebarStatePayload>(
        (resolve) => {
          resolveFirstWrite = () => resolve(state);
        },
      ))
      .mockImplementation(async (state: SidebarStatePayload) => state);
    const client = {
      status: "open" as const,
      onStatus: () => () => {},
      onSidebarStateUpdate: (handler: (state: SidebarStatePayload) => void) => {
        sidebarStateUpdateHandler = handler;
        return () => {
          sidebarStateUpdateHandler = null;
        };
      },
      setSidebarState,
    } as unknown as NanobotClient;
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({}),
    }));
    const wrapper = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={client} token="token">
        {children}
      </ClientProvider>
    );
    const { result } = renderHook(() => useSidebarState([], false), { wrapper });
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      void result.current.update((current) => ({
        ...current,
        title_overrides: { "websocket:a": "First" },
      }));
      void result.current.update((current) => ({
        ...current,
        title_overrides: { "websocket:a": "Second" },
      }));
    });

    expect(setSidebarState).toHaveBeenCalledTimes(1);
    act(() => {
      sidebarStateUpdateHandler?.(setSidebarState.mock.calls[0]?.[0]);
    });
    expect(result.current.state.title_overrides).toEqual({
      "websocket:a": "Second",
    });
    act(() => resolveFirstWrite?.());
    await waitFor(() => expect(setSidebarState).toHaveBeenCalledTimes(2));
    expect(setSidebarState.mock.calls[1]?.[0]).toEqual(expect.objectContaining({
      title_overrides: { "websocket:a": "Second" },
    }));
  });

  it("emits a well-formed v2 workbench contract (a mode on every tab) before saving", async () => {
    const { result, writes } = await renderLoadedSidebarState();
    let a!: Promise<void>;
    act(() => {
      a = result.current.commit((current) => ({
        ...current,
        workbench: {
          version: 2,
          tabs: {
            "tab:folder": {
              explicit: true, mode: "folder", title: null,
              paneKeys: ["websocket:a", "websocket:b"],
              layoutPaneKeys: ["websocket:a", "websocket:b"],
              layout: "columns", splitRatios: [],
            },
            // A legacy (modeless) tab coexisting with the folder.
            "tab:legacy": {
              explicit: true, title: null,
              paneKeys: ["websocket:c"], layoutPaneKeys: ["websocket:c"],
              layout: "columns", splitRatios: [],
            },
          },
        },
      }));
    });
    // A workbench commit carries the workbench (migrated to the capable v2
    // schema: a mode is assigned to every tab, including the legacy one).
    const sent = writes[0].state.workbench!;
    expect(sent.version).toBe(2);
    expect(sent.tabs["tab:folder"].mode).toBe("folder");
    expect(sent.tabs["tab:legacy"].mode).toBe("side-by-side");
    await act(async () => { writes[0].resolve(); await a; });
  });

  it("retains a folder's membership when its save is rejected (no optimistic loss)", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let a!: Promise<void>;
    act(() => {
      a = result.current.commit((current) => ({
        ...current,
        workbench: {
          version: 2,
          tabs: {
            "tab:folder": {
              explicit: true, mode: "folder", title: null,
              paneKeys: ["websocket:a", "websocket:b", "websocket:c"],
              layoutPaneKeys: ["websocket:a", "websocket:b", "websocket:c"],
              layout: "columns", splitRatios: [],
            },
          },
        },
      }));
    });
    // The server rejects the write (e.g., a malformed/oversize payload).
    await act(async () => { writes[0].reject(new Error("Save failed")); });
    // The optimistic folder membership is preserved in the state, not lost.
    expect(result.current.state.workbench.tabs["tab:folder"].mode).toBe("folder");
    expect(result.current.state.workbench.tabs["tab:folder"].paneKeys)
      .toEqual(["websocket:a", "websocket:b", "websocket:c"]);
    // Reconnecting re-sends the retained, well-formed snapshot.
    act(() => { setStatus("closed"); setStatus("open"); });
    expect(setSidebarState).toHaveBeenCalledTimes(2);
    expect(writes[1].state.workbench!.tabs["tab:folder"].paneKeys)
      .toEqual(["websocket:a", "websocket:b", "websocket:c"]);
    await act(async () => { writes[1].resolve(); await a; });
  });

  const folderWorkbench = (paneKeys: string[]) => ({
    version: 2 as const,
    tabs: {
      "tab:folder": {
        explicit: true, mode: "folder" as const, title: null,
        paneKeys, layoutPaneKeys: paneKeys,
        layout: "columns" as const, splitRatios: [] as number[],
      },
    },
  });

  it("rolls a committed change back on a definitive refusal and never replays it", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let commit!: Promise<void>;
    act(() => {
      commit = result.current.commit((current) => ({
        ...current, workbench: folderWorkbench(["websocket:a", "websocket:b"]),
      }));
    });
    // Applied optimistically.
    expect(result.current.state.workbench.tabs["tab:folder"].paneKeys)
      .toEqual(["websocket:a", "websocket:b"]);
    // A definitive server refusal (400) is permanent.
    const refusal = Object.assign(new Error("invalid mutation"), {
      name: "WebUIMutationError", status: 400,
    });
    await act(async () => {
      writes[0].reject(refusal);
      await expect(commit).rejects.toEqual(refusal);
    });
    // The optimistic change is rolled back to the previous (empty) workbench.
    expect(result.current.state.workbench.tabs).toEqual({});
    // It is not replayed on reconnect.
    act(() => { setStatus("closed"); setStatus("open"); });
    expect(setSidebarState).toHaveBeenCalledTimes(1);
  });

  it("retains a committed change on a transport failure and resends it on reconnect", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let commit!: Promise<void>;
    act(() => {
      commit = result.current.commit((current) => ({
        ...current, workbench: folderWorkbench(["websocket:a"]),
      }));
    });
    expect(result.current.state.workbench.tabs["tab:folder"]).toBeDefined();
    // A genuine transport/offline failure (503) is transient: the change is
    // retained, the commit stays queued with its identity, and the promise
    // stays pending until the retried write settles.
    const transport = Object.assign(new Error("offline"), {
      name: "WebUIMutationError", status: 503,
    });
    act(() => { setStatus("closed"); writes[0].reject(transport); });
    expect(result.current.state.workbench.tabs["tab:folder"]).toBeDefined();
    // Reconnecting resends the retained change.
    act(() => { setStatus("open"); });
    await waitFor(() => expect(setSidebarState).toHaveBeenCalledTimes(2));
    await act(async () => { writes[1].resolve(); await commit; });
    expect(result.current.state.workbench.tabs["tab:folder"]).toBeDefined();
  });

  it("bounds a transient 5xx commit retry and reports a terminal failure", async () => {
    const { result, writes, setSidebarState } = await renderLoadedSidebarState();
    vi.useFakeTimers();
    try {
      let commit!: Promise<void>;
      act(() => {
        commit = result.current.commit((current) => ({
          ...current, workbench: folderWorkbench(["websocket:a", "websocket:b"]),
        }));
      });
      expect(result.current.state.workbench.tabs["tab:folder"]).toBeDefined();
      // A transient server error (503) while the connection is open: bounded
      // retry with backoff, NOT an immediate re-dispatch (the old .finally looped
      // forever on a persistent 5xx).
      const serverError = Object.assign(new Error("server error"), {
        name: "WebUIMutationError", status: 503,
      });
      act(() => { writes[0].reject(serverError); });
      // No immediate re-dispatch: still only the first attempt has gone out.
      expect(setSidebarState).toHaveBeenCalledTimes(1);
      // Advance the backoff; each retry fails with the same 5xx until the
      // bounded budget (MAX_COMMIT_RETRIES) is exhausted.
      for (let attempt = 1; attempt < 5; attempt += 1) {
        await act(async () => { await vi.advanceTimersByTimeAsync(100_000); });
        act(() => { writes[attempt].reject(serverError); });
      }
      // After the bounded budget the commit is rejected (terminal failure) and
      // the optimistic change is rolled back; the server was not hammered
      // beyond the budget.
      await act(async () => { await expect(commit).rejects.toEqual(serverError); });
      expect(result.current.state.workbench.tabs).toEqual({});
      expect(setSidebarState).toHaveBeenCalledTimes(5);
    } finally {
      vi.useRealTimers();
    }
  });

  it("resumes a bounded 5xx retry once the transient error clears", async () => {
    const { result, writes } = await renderLoadedSidebarState();
    vi.useFakeTimers();
    try {
      let commit!: Promise<void>;
      act(() => {
        commit = result.current.commit((current) => ({
          ...current, workbench: folderWorkbench(["websocket:a", "websocket:b"]),
        }));
      });
      const serverError = Object.assign(new Error("server error"), {
        name: "WebUIMutationError", status: 503,
      });
      // Two transient failures, then the server recovers: the commit confirms
      // instead of reaching the terminal failure.
      act(() => { writes[0].reject(serverError); });
      await act(async () => { await vi.advanceTimersByTimeAsync(100_000); });
      act(() => { writes[1].reject(serverError); });
      await act(async () => { await vi.advanceTimersByTimeAsync(100_000); });
      await act(async () => { writes[2].resolve(); await commit; });
      expect(result.current.state.workbench.tabs["tab:folder"]).toBeDefined();
    } finally {
      vi.useRealTimers();
    }
  });

  const withTab = (key: string, pane: string) => (c: SidebarStatePayload) => ({
    ...c,
    workbench: {
      version: 2 as const,
      tabs: {
        ...c.workbench.tabs,
        [key]: {
          explicit: true, mode: "folder" as const, title: null,
          paneKeys: [pane], layoutPaneKeys: [pane],
          layout: "columns" as const, splitRatios: [] as number[],
        },
      },
    },
  });

  it("applies queued commits in order without losing later operations", async () => {
    const { result, writes } = await renderLoadedSidebarState();
    let a!: Promise<void>, b!: Promise<void>;
    act(() => {
      a = result.current.commit(withTab("tab:x", "websocket:a"));
      b = result.current.commit(withTab("tab:y", "websocket:b"));
    });
    // Both operations are visible optimistically (composed, not just the first).
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    expect(result.current.state.workbench.tabs["tab:y"]).toBeDefined();
    // Confirming A must not overwrite B.
    await act(async () => { writes[0].resolve(); await a; });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    expect(result.current.state.workbench.tabs["tab:y"]).toBeDefined();
    // B is then confirmed on top of A's confirmed base.
    await act(async () => { writes[1].resolve(); await b; });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    expect(result.current.state.workbench.tabs["tab:y"]).toBeDefined();
  });

  it("drops only a refused commit and keeps an independent later commit", async () => {
    const { result, writes } = await renderLoadedSidebarState();
    let a!: Promise<void>, b!: Promise<void>;
    act(() => {
      a = result.current.commit(withTab("tab:x", "websocket:a"));
      b = result.current.commit(withTab("tab:y", "websocket:b"));
    });
    const refusal = Object.assign(new Error("invalid"), { name: "WebUIMutationError", status: 400 });
    // A (head) is definitively refused; B (independent) is kept and confirmed.
    await act(async () => { writes[0].reject(refusal); await expect(a).rejects.toEqual(refusal); });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeUndefined();
    expect(result.current.state.workbench.tabs["tab:y"]).toBeDefined();
    await act(async () => { writes[1].resolve(); await b; });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeUndefined();
    expect(result.current.state.workbench.tabs["tab:y"]).toBeDefined();
  });

  it("keeps an unrelated queued edit when a commit is definitively refused", async () => {
    const { result, writes } = await renderLoadedSidebarState();
    let a!: Promise<void>, b!: Promise<void>;
    act(() => {
      a = result.current.commit(withTab("tab:x", "websocket:a"));
      b = result.current.commit((c) => ({ ...c, pinned_keys: ["websocket:p"] }));
    });
    const refusal = Object.assign(new Error("invalid"), { name: "WebUIMutationError", status: 400 });
    await act(async () => { writes[0].reject(refusal); await expect(a).rejects.toEqual(refusal); });
    // The unrelated pinned edit survives A's refusal; A is dropped.
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
    expect(result.current.state.workbench.tabs["tab:x"]).toBeUndefined();
    await act(async () => { writes[1].resolve(); await b; });
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
  });

  it("retains a commit's identity through a transport retry before a definitive refusal", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let a!: Promise<void>, b!: Promise<void>;
    act(() => {
      a = result.current.commit(withTab("tab:x", "websocket:a"));
      b = result.current.commit(withTab("tab:y", "websocket:b"));
    });
    // First attempt for A: a genuine transport failure (503) while offline.
    const transport = Object.assign(new Error("offline"), { name: "WebUIMutationError", status: 503 });
    act(() => { setStatus("closed"); writes[0].reject(transport); });
    // Reconnecting resends A (identity + rollback retained).
    act(() => { setStatus("open"); });
    await waitFor(() => expect(setSidebarState).toHaveBeenCalledTimes(2));
    // The retry is then definitively refused (400); B (independent) survives.
    const refusal = Object.assign(new Error("invalid"), { name: "WebUIMutationError", status: 400 });
    await act(async () => { writes[1].reject(refusal); await expect(a).rejects.toEqual(refusal); });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeUndefined();
    expect(result.current.state.workbench.tabs["tab:y"]).toBeDefined();
    await act(async () => { writes[2].resolve(); await b; });
    expect(result.current.state.workbench.tabs["tab:y"]).toBeDefined();
  });

  const pin = (c: SidebarStatePayload) => ({ ...c, pinned_keys: ["websocket:p"] });

  it("retains an independent pin update while a commit is pending, on success", async () => {
    const { result, writes } = await renderLoadedSidebarState();
    let a!: Promise<void>;
    act(() => { a = result.current.commit(withTab("tab:x", "websocket:a")); });
    // A is in flight; an independent pin update is made while A is pending.
    await act(async () => { await result.current.update(pin); });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
    // A (head) is confirmed; the pin (behind it) survives.
    await act(async () => { writes[0].resolve(); await a; });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
    // The pin is then confirmed; the durable snapshot (the sent state) keeps it.
    await act(async () => { writes[1].resolve(); });
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    expect(writes[1].state.pinned_keys).toEqual(["websocket:p"]);
    // The pin is a preference-only write: it omits the workbench on the wire (the
    // server preserves the durable workbench confirmed by the commit above).
    expect("workbench" in writes[1].state).toBe(false);
  });

  it("retains an independent pin update while a commit is pending, on refusal", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let a!: Promise<void>;
    act(() => { a = result.current.commit(withTab("tab:x", "websocket:a")); });
    await act(async () => { await result.current.update(pin); });
    // A (head) is definitively refused; the pin (behind it) survives.
    const refusal = Object.assign(new Error("invalid"), { name: "WebUIMutationError", status: 400 });
    await act(async () => { writes[0].reject(refusal); await expect(a).rejects.toEqual(refusal); });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeUndefined();
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
    // The pin is then confirmed; the durable snapshot keeps the pin, not refused A.
    await act(async () => { writes[1].resolve(); });
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
    expect(result.current.state.workbench.tabs["tab:x"]).toBeUndefined();
    expect(writes[1].state.pinned_keys).toEqual(["websocket:p"]);
    // The pin is a preference-only write: it omits the workbench on the wire.
    expect("workbench" in writes[1].state).toBe(false);
    // Refused A is not replayed on reconnect (only the pin was sent, once).
    act(() => { setStatus("closed"); setStatus("open"); });
    expect(setSidebarState).toHaveBeenCalledTimes(2);
  });

  it("retains an independent pin update through a transport retry of a pending commit", async () => {
    const { result, writes, setSidebarState, setStatus } = await renderLoadedSidebarState();
    let a!: Promise<void>;
    act(() => { a = result.current.commit(withTab("tab:x", "websocket:a")); });
    await act(async () => { await result.current.update(pin); });
    // A (head) fails on transport (503); the pin stays queued behind it.
    const transport = Object.assign(new Error("offline"), { name: "WebUIMutationError", status: 503 });
    act(() => { setStatus("closed"); writes[0].reject(transport); });
    // Reconnect resends A (the pin is still queued behind it).
    act(() => { setStatus("open"); });
    await waitFor(() => expect(setSidebarState).toHaveBeenCalledTimes(2));
    // A is then confirmed; the pin survives and is durable.
    await act(async () => { writes[1].resolve(); await a; });
    await act(async () => { writes[2].resolve(); });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
    expect(writes[2].state.pinned_keys).toEqual(["websocket:p"]);
    // The pin is a preference-only write: it omits the workbench on the wire.
    expect("workbench" in writes[2].state).toBe(false);
  });

  it("does not let an inbound subscription echo clobber a pending edit", async () => {
    const { result, writes, receive } = await renderLoadedSidebarState();
    let a!: Promise<void>;
    act(() => { a = result.current.commit(withTab("tab:x", "websocket:a")); });
    // An inbound echo (our own write echoed back, or a peer's stale state)
    // arrives while A is pending.
    receive({ ...result.current.state, workbench: { version: 1, tabs: {} } });
    // The pending edit (A) is not clobbered by the echo.
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    await act(async () => { writes[0].resolve(); await a; });
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
  });

  it("rebases a pending edit onto a commit's canonical when it differs from the optimistic state", async () => {
    const { result, writes } = await renderLoadedSidebarState();
    let a!: Promise<void>;
    act(() => { a = result.current.commit(withTab("tab:x", "websocket:a")); });
    // An independent pin is made while A is in flight.
    await act(async () => { await result.current.update(pin); });
    // The server's canonical for A differs from the optimistic snapshot: it also
    // sets a title override the client never sent.
    const optimistic = writes[0].state as SidebarStatePayload;
    const canonical = {
      ...optimistic,
      title_overrides: { ...optimistic.title_overrides, "websocket:b": "Canonical title" },
    };
    await act(async () => { writes[0].resolve(canonical); await a; });
    // The pin is confirmed on top of the canonical (rebased), not on the
    // optimistic snapshot: it carries both the pin and the canonical title.
    await act(async () => { writes[1].resolve(); });
    expect(result.current.state.pinned_keys).toEqual(["websocket:p"]);
    expect(result.current.state.title_overrides["websocket:b"]).toBe("Canonical title");
    expect(result.current.state.workbench.tabs["tab:x"]).toBeDefined();
    expect(writes[1].state.pinned_keys).toEqual(["websocket:p"]);
    expect(writes[1].state.title_overrides["websocket:b"]).toBe("Canonical title");
  });

  it("a stale client's pin preserves the other client's folder change (two-client)", async () => {
    const initial: SidebarStatePayload = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: [],
      session_order: ["websocket:a", "websocket:b"],
      title_overrides: {},
      project_name_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      view: { density: "comfortable", show_archived: false, sort: "updated_desc" },
      workbench: {
        version: 2,
        tabs: {
          "tab:folder": {
            explicit: true, mode: "folder", title: "Group",
            paneKeys: ["websocket:a", "websocket:b"],
            layoutPaneKeys: ["websocket:a", "websocket:b"],
            layout: "columns", splitRatios: [],
          },
        },
      },
    };
    const server = makeServer(initial);
    // Both clients load the durable server state on fetch (reloads see it too).
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => Response.json(server.reload())));

    const b = makeClient(server, "B");
    const a = makeClient(server, "A");
    const wrapperA = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={a.client} token="token">{children}</ClientProvider>
    );
    const wrapperB = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={b.client} token="token">{children}</ClientProvider>
    );

    // B loads first: a stale view of the folder (panes a, b).
    const bHook = renderHook(() => useSidebarState([], false), { wrapper: wrapperB });
    await waitFor(() => expect(bHook.result.current.loading).toBe(false));

    // A loads the same folder, then changes its membership (a workbench commit
    // carries the workbench, advancing the server's durable workbench).
    const aHook = renderHook(() => useSidebarState([], false), { wrapper: wrapperA });
    await waitFor(() => expect(aHook.result.current.loading).toBe(false));
    await act(async () => {
      await aHook.result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: {
            ...current.workbench.tabs,
            "tab:folder": {
              ...current.workbench.tabs["tab:folder"],
              paneKeys: ["websocket:a", "websocket:b", "websocket:c"],
              layoutPaneKeys: ["websocket:a", "websocket:b", "websocket:c"],
            },
          },
        },
      }));
    });
    // The server's durable workbench now holds A's folder membership.
    expect(server.reload().workbench.tabs["tab:folder"].paneKeys)
      .toEqual(["websocket:a", "websocket:b", "websocket:c"]);

    // B is still stale (its local workbench has panes a, b). It reconnects while
    // stale and pins a session — a preference-only write that must omit the
    // workbench so it cannot clobber A's folder change.
    act(() => { b.setStatus("closed"); b.setStatus("open"); });
    await act(async () => {
      await bHook.result.current.update((current) => ({
        ...current,
        pinned_keys: ["websocket:a"],
      }));
    });

    // B's serialized request carries no workbench (the server preserves the
    // durable one). A's folder membership survives on reload, alongside B's pin.
    const bWrite = server.writes.find((w) => w.client === "B");
    expect(bWrite).toBeDefined();
    expect(bWrite!.state).not.toHaveProperty("workbench");
    expect(JSON.stringify(bWrite!.state)).not.toContain('"workbench"');
    const reloaded = server.reload();
    expect(reloaded.workbench.tabs["tab:folder"].paneKeys)
      .toEqual(["websocket:a", "websocket:b", "websocket:c"]);
    expect(reloaded.pinned_keys).toEqual(["websocket:a"]);

    aHook.unmount();
    bHook.unmount();
  }, 10_000);

  it("a stale workbench edit conflicts (409), refreshes, and rebases without overwrite (two-client)", async () => {
    const folder = (paneKeys: string[]) => ({
      explicit: true, mode: "folder" as const, title: "Group",
      paneKeys, layoutPaneKeys: paneKeys,
      layout: "columns" as const, splitRatios: [] as number[],
    });
    const initial: SidebarStatePayload = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: [],
      session_order: ["websocket:a"],
      title_overrides: {},
      project_name_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      view: { density: "comfortable", show_archived: false, sort: "updated_desc" },
      workbench: { version: 2, tabs: { "tab:folder": folder(["websocket:a"]) } },
      workbench_revision: 0,
    };
    const server = makeServer(initial);
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => Response.json(server.reload())));

    const a = makeClient(server, "A");
    const b = makeClient(server, "B");
    const wrapperA = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={a.client} token="token">{children}</ClientProvider>
    );
    const wrapperB = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={b.client} token="token">{children}</ClientProvider>
    );

    const aHook = renderHook(() => useSidebarState([], false), { wrapper: wrapperA });
    const bHook = renderHook(() => useSidebarState([], false), { wrapper: wrapperB });
    await waitFor(() => expect(aHook.result.current.loading).toBe(false));
    await waitFor(() => expect(bHook.result.current.loading).toBe(false));
    // Client A adds member b (a workbench edit) — accepted, advances the revision.
    await act(async () => {
      await aHook.result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: { ...current.workbench.tabs, "tab:folder": folder([...current.workbench.tabs["tab:folder"].paneKeys, "websocket:b"]) },
        },
      }));
    });
    expect(server.reload().workbench.tabs["tab:folder"].paneKeys).toEqual(["websocket:a", "websocket:b"]);

    // Client B (stale, based on the old base) adds member c. Its edit is based on
    // the old base revision, so the server rejects it with a 409 (no overwrite).
    let bCommit!: Promise<void>;
    await act(async () => {
      bCommit = bHook.result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: { ...current.workbench.tabs, "tab:folder": folder([...current.workbench.tabs["tab:folder"].paneKeys, "websocket:c"]) },
        },
      }));
    });

    // The client refreshes and rebases: the durable state (with A's member b) is
    // re-read, and B's edit (add c) is re-applied on top — so both changes are
    // preserved (no overwrite).
    await waitFor(() => {
      expect(server.reload().workbench.tabs["tab:folder"].paneKeys)
        .toEqual(["websocket:a", "websocket:b", "websocket:c"]);
    }, { timeout: 5_000 });
    await bCommit;
    // The durable workbench advanced twice (A's edit, then B's rebased edit).
    expect(server.reload().workbench_revision).toBe(2);
    // B's first (stale) attempt was rejected as a conflict before the retry.
    const bWrites = server.writes.filter((w) => w.client === "B");
    expect(bWrites).toHaveLength(2);
    aHook.unmount();
    bHook.unmount();
  }, 10_000);

  it("preserves a second commit queued while a 409 refresh is pending (two-client)", async () => {
    const folder = (paneKeys: string[]) => ({
      explicit: true, mode: "folder" as const, title: "Group",
      paneKeys, layoutPaneKeys: paneKeys,
      layout: "columns" as const, splitRatios: [] as number[],
    });
    const initial: SidebarStatePayload = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: [],
      session_order: ["websocket:a"],
      title_overrides: {},
      project_name_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      view: { density: "comfortable", show_archived: false, sort: "updated_desc" },
      workbench: { version: 2, tabs: { "tab:folder": folder(["websocket:a"]) } },
      workbench_revision: 0,
    };
    const server = makeServer(initial);
    // The two initial loads (clients A and B) resolve immediately; the 409
    // refresh (the 3rd fetch) is gated on a manual signal so the test can queue a
    // second commit while the refresh is pending.
    let refreshResolve: (() => void) | undefined;
    let fetchCount = 0;
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => {
      fetchCount += 1;
      if (fetchCount > 2) {
        await new Promise<void>((resolve) => { refreshResolve = resolve; });
      }
      return Response.json(server.reload());
    }));

    const a = makeClient(server, "A");
    const b = makeClient(server, "B");
    const wrapperA = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={a.client} token="token">{children}</ClientProvider>
    );
    const wrapperB = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={b.client} token="token">{children}</ClientProvider>
    );

    const aHook = renderHook(() => useSidebarState([], false), { wrapper: wrapperA });
    const bHook = renderHook(() => useSidebarState([], false), { wrapper: wrapperB });
    await waitFor(() => expect(aHook.result.current.loading).toBe(false));
    await waitFor(() => expect(bHook.result.current.loading).toBe(false));

    // Client A adds member b — accepted, advances the revision to 1.
    await act(async () => {
      await aHook.result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: { ...current.workbench.tabs, "tab:folder": folder([...current.workbench.tabs["tab:folder"].paneKeys, "websocket:b"]) },
        },
      }));
    });
    expect(server.reload().workbench_revision).toBe(1);

    // Client B (stale) adds member c — the server rejects it with a 409. The
    // client starts a refresh (gated on the manual signal below).
    let bCommit1!: Promise<void>;
    await act(async () => {
      bCommit1 = bHook.result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: { ...current.workbench.tabs, "tab:folder": folder([...current.workbench.tabs["tab:folder"].paneKeys, "websocket:c"]) },
        },
      }));
    });

    // Wait for the 409 to trigger the (gated) refresh.
    await waitFor(() => expect(refreshResolve).toBeDefined(), { timeout: 5_000 });

    // While the refresh is pending, queue a second commit (client B adds member
    // d). It must be preserved (not lost) and rebased onto the fresh base.
    let bCommit2!: Promise<void>;
    await act(async () => {
      bCommit2 = bHook.result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: { ...current.workbench.tabs, "tab:folder": folder([...current.workbench.tabs["tab:folder"].paneKeys, "websocket:d"]) },
        },
      }));
    });

    // Release the refresh: the rebase re-applies both B edits (c and d) onto the
    // fresh base (with A's member b) — neither edit is lost, and the stale base
    // is never silently overwritten.
    await act(async () => { refreshResolve?.(); });

    await waitFor(() => {
      expect(server.reload().workbench.tabs["tab:folder"].paneKeys)
        .toEqual(["websocket:a", "websocket:b", "websocket:c", "websocket:d"]);
    }, { timeout: 5_000 });
    await bCommit1;
    await bCommit2;

    aHook.unmount();
    bHook.unmount();
  }, 15_000);

  it("never re-sends an acknowledged save when the response omits the revision (bounded, settles)", async () => {
    // A server that always returns a success response with NO workbench revision
    // (mirrors an older server that does not echo the revision). The hook must
    // treat the success as an acknowledgment (not re-send the operation) and
    // settle the commit. A commit built on base revision 3 must resolve with a
    // bounded call count — no infinite re-send loop.
    const initial: SidebarStatePayload = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: [],
      session_order: ["websocket:a"],
      title_overrides: {},
      project_name_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      view: { density: "comfortable", show_archived: false, sort: "updated_desc" },
      workbench: { version: 2, tabs: { "tab:x": { explicit: true, mode: "folder", title: "X", paneKeys: ["websocket:a"], layoutPaneKeys: ["websocket:a"], layout: "columns", splitRatios: [] } } },
      workbench_revision: 3,
    };
    const setSidebarState = vi.fn(async (state: SidebarStateWrite): Promise<SidebarStatePayload> => {
      // Drop the revision so the response looks like an older server's.
      const saved = { ...state } as SidebarStatePayload;
      delete saved.workbench_revision;
      return saved;
    });
    const status: ConnectionStatus = "open";
    const client = {
      get status() { return status; },
      onStatus: (handler: (s: ConnectionStatus) => void) => {
        handler(status);
        return () => {};
      },
      onSidebarStateUpdate: () => () => {},
      setSidebarState,
    } as unknown as NanobotClient;
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(initial)));
    const wrapper = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={client} token="token">{children}</ClientProvider>
    );
    const { result, unmount } = renderHook(() => useSidebarState([], false), { wrapper });
    await waitFor(() => expect(result.current.loading).toBe(false));

    // Build a commit on base revision 3.
    let commit!: Promise<void>;
    await act(async () => {
      commit = result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: { ...current.workbench.tabs, "tab:y": { explicit: true, mode: "folder", title: "Y", paneKeys: ["websocket:a"], layoutPaneKeys: ["websocket:a"], layout: "columns", splitRatios: [] } },
        },
      }));
    });

    // The commit must settle (not hang on an infinite re-send loop).
    await act(async () => {
      await Promise.race([
        commit,
        new Promise((_, reject) => setTimeout(() => reject(new Error("commit did not settle")), 2_000)),
      ]);
    });

    // The commit was sent exactly once (the success response is an
    // acknowledgment, not a trigger to re-send).
    expect(setSidebarState).toHaveBeenCalledTimes(1);

    unmount();
  }, 5_000);

  it("flushes a pending pin after a failed conflict refresh (no stranded write)", async () => {
    // A pin (preference-only write) made while a 409 refresh is pending must not
    // be stranded when the refresh fails: the rejected head is dropped from the
    // commit queue, so the .finally will not re-dispatch persistence — the
    // refresh-failure path must flush pending prefs explicitly.
    const folder = (paneKeys: string[]) => ({
      explicit: true, mode: "folder" as const, title: "Group",
      paneKeys, layoutPaneKeys: paneKeys,
      layout: "columns" as const, splitRatios: [] as number[],
    });
    const initial: SidebarStatePayload = {
      schema_version: 1,
      pinned_keys: [],
      archived_keys: [],
      session_order: ["websocket:a"],
      title_overrides: {},
      project_name_overrides: {},
      tags_by_key: {},
      collapsed_groups: {},
      view: { density: "comfortable", show_archived: false, sort: "updated_desc" },
      workbench: { version: 2, tabs: { "tab:folder": folder(["websocket:a"]) } },
      workbench_revision: 0,
    };
    const server = makeServer(initial);
    // The two initial loads (clients A and B) resolve; the 409 refresh (the 3rd
    // fetch) is GATED on a manual signal so the pin edit can be made while the
    // refresh is pending. After the signal the refresh fails, so the client
    // cannot rebase.
    let refreshRelease: (() => void) | undefined;
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => {
      // The first two fetches are the initial loads (A and B); the rest are
      // 409 refreshes. Gate the first refresh so the test can queue a pin while
      // it is pending, then fail it.
      if (server.writes.length >= 1) {
        await new Promise<void>((resolve) => { refreshRelease = resolve; });
        throw new Error("refresh failed");
      }
      return Response.json(server.reload());
    }));

    const a = makeClient(server, "A");
    const b = makeClient(server, "B");
    const wrapperA = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={a.client} token="token">{children}</ClientProvider>
    );
    const wrapperB = ({ children }: { children: ReactNode }) => (
      <ClientProvider client={b.client} token="token">{children}</ClientProvider>
    );

    const aHook = renderHook(() => useSidebarState([], false), { wrapper: wrapperA });
    const bHook = renderHook(() => useSidebarState([], false), { wrapper: wrapperB });
    await waitFor(() => expect(aHook.result.current.loading).toBe(false));
    await waitFor(() => expect(bHook.result.current.loading).toBe(false));

    // Client B advances the revision so Client A's workbench commit is stale.
    await act(async () => {
      await bHook.result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: { ...current.workbench.tabs, "tab:folder": folder([...current.workbench.tabs["tab:folder"].paneKeys, "websocket:b"]) },
        },
      }));
    });
    expect(server.reload().workbench_revision).toBe(1);

    // Client A (stale) makes a workbench commit — the server rejects it with a
    // 409, triggering a (gated) refresh. Attach a .catch immediately so the
    // rejection is never unhandled (the 409 lands before the assertion below).
    let aCommit!: Promise<void>;
    await act(async () => {
      aCommit = aHook.result.current.commit((current) => ({
        ...current,
        workbench: {
          ...current.workbench,
          tabs: { ...current.workbench.tabs, "tab:folder": folder([...current.workbench.tabs["tab:folder"].paneKeys, "websocket:c"]) },
        },
      }));
      void aCommit.catch(() => {});
    });

    // Wait for the 409 to trigger the (gated) refresh — the refresh is now
    // pending (awaiting the manual signal below).
    await waitFor(() => expect(refreshRelease).toBeDefined(), { timeout: 5_000 });

    // While the (failing) refresh is pending, Client A makes a pin. The pin is
    // queued (the in-flight guards are held across the refresh) and must be
    // flushed when the refresh fails.
    await act(async () => {
      aHook.result.current.update((current) => ({ ...current, pinned_keys: ["websocket:a"] }));
    });

    // Release the refresh: it fails, the head commit is rejected, and the pin
    // must be flushed (not stranded) by the refresh-failure path.
    await act(async () => { refreshRelease?.(); });

    // The commit is REJECTED (the refresh failed) — assert the rejection so the
    // test fails if the head is ever silently settled as a success.
    await expect(aCommit).rejects.toBeDefined();

    // The pin must be saved (not stranded) without another edit or reconnect.
    await waitFor(() => {
      expect(server.reload().pinned_keys).toContain("websocket:a");
    }, { timeout: 5_000 });

    aHook.unmount();
    bHook.unmount();
  }, 15_000);
});
