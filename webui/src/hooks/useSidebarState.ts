import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { useClient } from "@/providers/ClientProvider";
import {
  isCapableWorkbench,
  migrateWorkbenchState,
  normalizeWorkbenchState,
} from "@/components/workbench/workbench-model";
import { fetchSidebarState } from "@/lib/api";
import type { ChatSummary, SidebarStatePayload, SidebarStateWrite } from "@/lib/types";

const DEFAULT_SIDEBAR_STATE: SidebarStatePayload = {
  schema_version: 1,
  pinned_keys: [],
  archived_keys: [],
  session_order: [],
  title_overrides: {},
  project_name_overrides: {},
  tags_by_key: {},
  collapsed_groups: {},
  workbench: { version: 1, tabs: {} },
  workbench_revision: 0,
  view: {
    density: "comfortable",
    show_archived: false,
    sort: "updated_desc",
  },
  updated_at: null,
};

// Bounded retry budget for a transient server error (5xx) on a verified
// commit while the connection is open. Without a bound, the old .finally
// re-dispatch looped forever on a persistent 5xx. A transport/offline failure
// (connection closed) does not consume this budget: it retries only on the
// next reconnect, driven by the transport's own reconnect logic.
const MAX_COMMIT_RETRIES = 5;
const COMMIT_RETRY_BASE_DELAY_MS = 500;
const COMMIT_RETRY_MAX_DELAY_MS = 8_000;
// Bounded stale-base (409) refresh/rebase budget for a verified commit: on a
// conflict the client re-reads the durable base and re-applies the pending
// operations onto it. After this many attempts the head commit is rejected
// (the edits cannot be safely rebased) rather than looping.
const MAX_REBASE_ATTEMPTS = 3;

function uniqueStrings(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of value) {
    if (typeof item !== "string") continue;
    const cleaned = item.trim();
    if (!cleaned || seen.has(cleaned)) continue;
    seen.add(cleaned);
    out.push(cleaned);
  }
  return out;
}

function stringMap(value: unknown): Record<string, string> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, string> = {};
  for (const [key, raw] of Object.entries(value)) {
    if (typeof raw !== "string") continue;
    const cleanedKey = key.trim();
    const cleanedValue = raw.trim();
    if (!cleanedKey || !cleanedValue) continue;
    out[cleanedKey] = cleanedValue;
  }
  return out;
}

function tagsMap(value: unknown): Record<string, string[]> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, string[]> = {};
  for (const [key, raw] of Object.entries(value)) {
    const cleanedKey = key.trim();
    if (!cleanedKey) continue;
    const tags = uniqueStrings(raw).slice(0, 12);
    if (tags.length) out[cleanedKey] = tags;
  }
  return out;
}

function boolMap(value: unknown): Record<string, boolean> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, boolean> = {};
  for (const [key, raw] of Object.entries(value)) {
    const cleanedKey = key.trim();
    if (cleanedKey) out[cleanedKey] = Boolean(raw);
  }
  return out;
}

function normalizeSidebarState(raw: unknown): SidebarStatePayload {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { ...DEFAULT_SIDEBAR_STATE, view: { ...DEFAULT_SIDEBAR_STATE.view } };
  }
  const value = raw as Partial<SidebarStatePayload>;
  const view = value.view && typeof value.view === "object"
    ? value.view
    : DEFAULT_SIDEBAR_STATE.view;
  const density = view.density === "compact" ? "compact" : "comfortable";
  const sort = ["updated_desc", "created_desc", "title_asc", "manual"].includes(view.sort)
    ? view.sort
    : "updated_desc";
  return {
    schema_version: 1,
    pinned_keys: uniqueStrings(value.pinned_keys),
    archived_keys: uniqueStrings(value.archived_keys),
    session_order: uniqueStrings(value.session_order),
    title_overrides: stringMap(value.title_overrides),
    project_name_overrides: stringMap(value.project_name_overrides),
    tags_by_key: tagsMap(value.tags_by_key),
    collapsed_groups: boolMap(value.collapsed_groups),
    workbench: normalizeWorkbenchState(value.workbench),
    workbench_revision:
      typeof value.workbench_revision === "number" &&
      Number.isInteger(value.workbench_revision) &&
      value.workbench_revision >= 0
        ? value.workbench_revision
        : 0,
    view: {
      density,
      show_archived: Boolean(view.show_archived),
      sort,
    },
    updated_at: typeof value.updated_at === "string" ? value.updated_at : null,
  };
}

function pruneMissingSessions(
  state: SidebarStatePayload,
  sessions: ChatSummary[],
): SidebarStatePayload {
  const valid = new Set(sessions.map((session) => session.key));
  const filterKeys = (keys: string[]) => keys.filter((key) => valid.has(key));
  const filterMap = <T,>(map: Record<string, T>): Record<string, T> => {
    const out: Record<string, T> = {};
    for (const [key, value] of Object.entries(map)) {
      if (valid.has(key)) out[key] = value;
    }
    return out;
  };
  return {
    ...state,
    pinned_keys: filterKeys(state.pinned_keys),
    archived_keys: filterKeys(state.archived_keys),
    session_order: filterKeys(state.session_order),
    title_overrides: filterMap(state.title_overrides),
    tags_by_key: filterMap(state.tags_by_key),
  };
}

function sameState(a: SidebarStatePayload, b: SidebarStatePayload): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

// The client migrates a legacy version-1 workbench to the capable version-2
// schema on its first save that carries a workbench. Once it has done so it
// always sends version-2 workbenches, so it never sends a legacy full
// replacement that the server rejects once the durable workbench is v2. The
// migration is idempotent (a v2 state is unchanged), so applying it on every
// workbench save is safe.
function withCapableWorkbench(state: SidebarStatePayload): SidebarStatePayload {
  if (isCapableWorkbench(state.workbench)) return state;
  return { ...state, workbench: migrateWorkbenchState(state.workbench) };
}

// A preference-only write (pin, archive, rename, ...) omits the workbench so
// the server preserves the durable workbench and the write cannot clobber a
// group change made by another client. The workbench is dropped from the wire
// (serialized as absent), not sent as an empty or legacy replacement.
function withoutWorkbench(state: SidebarStatePayload): SidebarStateWrite {
  const rest: SidebarStateWrite = { ...state };
  delete rest.workbench;
  return rest;
}

// A definitive server refusal (a 4xx WebUI mutation error) is permanent: the
// server explicitly rejected the write, so resending it on reconnect is wrong.
// A 503 (connection not open / socket closed) or any non-HTTP error is a
// genuine transport/offline failure that should be retried on reconnect.
export function isPermanentSaveRefusal(error: unknown): boolean {
  if (!error || typeof error !== "object") return false;
  const { name, status } = error as { name?: unknown; status?: unknown };
  return name === "WebUIMutationError"
    && typeof status === "number"
    && status >= 400 && status < 500;
}

// A verified commit that exhausted its bounded transient (5xx) retry budget is
// a terminal failure: it is not a permanent (4xx) refusal, and it is not a
// transient error that will be retried. Callers surface it to the user (the
// change was not saved) rather than treating it as a retryable hiccup.
export function isTerminalSaveFailure(error: unknown): boolean {
  if (!error || typeof error !== "object") return false;
  const { terminal } = error as { terminal?: unknown };
  return terminal === true;
}

// A stale-base conflict (HTTP 409): another client advanced the durable
// workbench past the base this commit was built on. Unlike a 4xx refusal, the
// write is not permanently invalid — the client refreshes the base and rebases
// its pending operations.
export function isStaleWorkbenchConflict(error: unknown): boolean {
  if (!error || typeof error !== "object") return false;
  const { name, status } = error as { name?: unknown; status?: unknown };
  return name === "WebUIMutationError" && status === 409;
}

function withTitleOverride(
  state: SidebarStatePayload,
  key: string,
  title: string | undefined,
): SidebarStatePayload {
  const titles = { ...state.title_overrides };
  if (title === undefined) delete titles[key];
  else titles[key] = title;
  return { ...state, title_overrides: titles };
}

// Prepare once against the state being saved. Reconcile with any optimistic
// edits that arrived while this confirmed write was in flight.
type PrepareSidebarSave = (state: SidebarStatePayload) => (
  (state: SidebarStatePayload, saved?: SidebarStatePayload) => SidebarStatePayload
) | null;

// The unified persistence queue: a single ordered list of pending writes. A
// coalesced optimistic edit (kind: "optimistic") always sits at the front and
// drains before any confirmed edit (kind: "save"), preserving the original
// "optimistic first, confirmed after" ordering in one queue.
//
 // The coalesced optimistic edit is a delta (an updater), held in
 // `inFlightDeltaRef`/`pendingDeltaRef`, and marked in the queue by a
 // placeholder (kind: "optimistic"). Storing it as a delta (not a full
 // snapshot) lets it be re-composed on top of whatever the committed
 // (commit-derived) state becomes:
 // a pin made while a commit is pending survives the commit confirming or being
 // refused, because it is re-applied on top of the new base. The placeholder
 // stays in the queue while its write is in flight, so a newer optimistic edit
 // composes onto the same coalesced delta instead of starting a fresh one.
 type PendingQueueOp =
   | { kind: "optimistic" }
   | {
       kind: "save";
       prepare: PrepareSidebarSave;
       resolve: () => void;
       reject: (error: unknown) => void;
     };

// A verified, serialized commit. Each commit is an operation (updater) applied
// on top of the confirmed base; the queue composes them so a confirmed or
// refused commit neither overwrites nor discards the operations behind it.
type PendingCommit = {
  updater: (state: SidebarStatePayload) => SidebarStatePayload;
  resolve: () => void;
  reject: (error: unknown) => void;
};

export function useSidebarState(
  sessions: ChatSummary[],
  sessionsLoaded: boolean,
): {
  state: SidebarStatePayload;
  loading: boolean;
  update: (
    updater: (state: SidebarStatePayload) => SidebarStatePayload,
  ) => Promise<void>;
  save: (prepare: PrepareSidebarSave) => Promise<void>;
  commit: (
    updater: (state: SidebarStatePayload) => SidebarStatePayload,
  ) => Promise<void>;
  rename: (key: string, title: string) => Promise<void>;
} {
  const { client, token } = useClient();
  const tokenRef = useRef(token);
  const stateRef = useRef(DEFAULT_SIDEBAR_STATE);
  const loadedRef = useRef(false);
  const connectionOpenRef = useRef(client.status === "open");
  const queueRef = useRef<PendingQueueOp[]>([]);
  // The coalesced optimistic edit, split into the part already sent (in-flight)
  // and the part made since that write went out (pending). Keeping them apart
  // means a newer edit never starts a second queue entry and a resend carries
  // every queued edit; both re-compose on top of the committed base so an
  // independent edit survives a commit confirming or being refused.
  const inFlightDeltaRef = useRef<((base: SidebarStatePayload) => SidebarStatePayload) | null>(null);
  const pendingDeltaRef = useRef<((base: SidebarStatePayload) => SidebarStatePayload) | null>(null);
  const persistenceInFlightRef = useRef(false);
  const flushPersistenceRef = useRef<() => void>(() => {});
  const flushCommitsRef = useRef<() => void>(() => {});
  // Verified-commit queue: the confirmed base plus the pending operations
  // composed on top of it (serialized so later ops are never lost).
  const pendingCommitsRef = useRef<PendingCommit[]>([]);
  const commitBaseRef = useRef<SidebarStatePayload>(DEFAULT_SIDEBAR_STATE);
  const commitInFlightRef = useRef(false);
  // Bounded commit retry on transient server errors (5xx) while open.
  const commitRetryCountRef = useRef(0);
  const commitRetryTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  // Bounded stale-base (409) refresh/rebase budget: on a conflict the client
  // re-reads the durable base and re-applies the pending operations onto it.
  // After MAX_REBASE_ATTEMPTS the head commit is rejected (the edits cannot be
  // safely rebased) rather than looping.
  const rebaseCountRef = useRef(0);
  // While a 409 refresh is in flight the commit/persistence in-flight guards are
  // held (the async refresh outlives the request's .finally). This serializes the
  // refresh with any flush / transport reconnect / backoff re-dispatch so a
  // concurrent commit or reconnect cannot interleave with the rebase.
  const rebaseInFlightRef = useRef(false);
  const [state, setState] = useState<SidebarStatePayload>(DEFAULT_SIDEBAR_STATE);
  const [loading, setLoading] = useState(true);
  tokenRef.current = token;
  stateRef.current = state;

  useEffect(() => {
    let cancelled = false;
    let retryTimer: ReturnType<typeof setTimeout> | undefined;
    setLoading(true);
    const load = async () => {
      if (cancelled || loadedRef.current) return;
      try {
        const loaded = normalizeSidebarState(await fetchSidebarState(tokenRef.current));
        if (cancelled || loadedRef.current) return;
        stateRef.current = loaded;
        // The confirmed base starts as the loaded store, so the coalesced
        // optimistic edits compose on top of the real state (not the default).
        commitBaseRef.current = loaded;
        loadedRef.current = true;
        setState(loaded);
        setLoading(false);
      } catch {
        if (cancelled || loadedRef.current) return;
        // A failed read is not an empty store. Keep writes blocked until a
        // retry can load the saved state, including after gateway restarts.
        retryTimer = setTimeout(() => void load(), 3_000);
      }
    };
    void load();
    return () => {
      cancelled = true;
      clearTimeout(retryTimer);
    };
  }, []);

  // Clear any pending commit backoff retry on unmount so a scheduled retry
  // does not fire against a torn-down hook (and re-flush the queue).
  useEffect(() => () => {
    clearTimeout(commitRetryTimerRef.current);
  }, []);

  // The composed state of the pending commits: each operation is applied in
  // order on top of the confirmed base. This is the "committed" base that the
  // coalesced optimistic edits compose on top of.
  const composedCommitState = useCallback((): SidebarStatePayload => {
    return pendingCommitsRef.current.reduce(
      (state, commit) => normalizeSidebarState(commit.updater(state)),
      commitBaseRef.current,
    );
  }, []);

  // The state the UI should show: the coalesced optimistic edit composed on top
  // of the committed base (or just the committed base when no optimistic edit is
  // pending).
  const visibleState = useCallback((): SidebarStatePayload => {
    const base = composedCommitState();
    const inFlight = inFlightDeltaRef.current;
    const pending = pendingDeltaRef.current;
    if (pending) {
      return normalizeSidebarState(inFlight ? pending(inFlight(base)) : pending(base));
    }
    if (inFlight) return normalizeSidebarState(inFlight(base));
    return base;
  }, [composedCommitState]);

  const rejectPendingSaves = useCallback((error: unknown) => {
    for (const op of queueRef.current) {
      if (op.kind === "save") op.reject(error);
    }
    queueRef.current = queueRef.current.filter((op) => op.kind !== "save");
  }, []);

  const flushPersistence = useCallback(() => {
    if (
      !loadedRef.current
      || persistenceInFlightRef.current
      || !connectionOpenRef.current
    ) return;

    const head = queueRef.current[0];
    if (!head) return;

    // The coalesced optimistic edit drains before any confirmed edit takes its
    // own snapshot. The placeholder stays in the queue while its write is in
    // flight so a newer optimistic edit composes onto the same entry.
    if (head.kind === "optimistic") {
      // Fold any newer (pending) edit into the in-flight delta so the write
      // carries every queued optimistic edit, then send it.
      const pending = pendingDeltaRef.current;
      if (pending) {
        const inFlight = inFlightDeltaRef.current;
        inFlightDeltaRef.current = inFlight
          ? (base) => normalizeSidebarState(pending(inFlight(base)))
          : pending;
        pendingDeltaRef.current = null;
      }
      const next = visibleState();
      persistenceInFlightRef.current = true;
      // A preference-only (optimistic) write omits the workbench so it cannot
      // clobber a group change made by another client; the server preserves the
      // durable workbench.
      void client.setSidebarState(withoutWorkbench(next))
        .then((saved) => {
          // The optimistic edit is confirmed: clear the in-flight delta and
          // advance the confirmed base so future edits (and commits) compose on
          // top of it. Newer pending edits keep the placeholder; otherwise drop
          // it.
          const canonical = normalizeSidebarState(saved);
          inFlightDeltaRef.current = null;
          commitBaseRef.current = canonical;
          if (pendingDeltaRef.current) {
            stateRef.current = visibleState();
          } else {
            queueRef.current = queueRef.current.slice(1);
            stateRef.current = canonical;
          }
          setState(stateRef.current);
        })
        .catch((error: unknown) => {
          // A definitive refusal is permanent: drop the in-flight edit (not
          // replayed) and reject the confirmed edits behind it. Newer pending
          // edits (if any) supersede it and remain queued.
          if (isPermanentSaveRefusal(error)) {
            inFlightDeltaRef.current = null;
            if (!pendingDeltaRef.current) queueRef.current = queueRef.current.slice(1);
            rejectPendingSaves(error);
            return false;
          }
          // A transport/offline failure keeps the edit queued for reconnect;
          // the in-flight delta is retained and the placeholder is in the queue.
          rejectPendingSaves(error);
          return true;
        })
        .then((retryOnReconnect) => {
          persistenceInFlightRef.current = false;
          flushCommitsRef.current();
          if (!retryOnReconnect) flushPersistenceRef.current();
        });
      return;
    }

    // A confirmed edit (save/rename) takes its own snapshot.
    const request = head;
    queueRef.current = queueRef.current.slice(1);
    const apply = request.prepare(stateRef.current);
    const next = apply ? normalizeSidebarState(apply(stateRef.current)) : null;
    if (next === null) {
      request.resolve();
      queueMicrotask(() => flushPersistenceRef.current());
      return;
    }
    persistenceInFlightRef.current = true;
    // A confirmed preference edit (rename) omits the workbench for the same
    // reason as an optimistic edit: it must not clobber the durable workbench.
    void client.setSidebarState(withoutWorkbench(next))
      .then((saved) => {
        const canonical = normalizeSidebarState(saved);
        if (apply && (pendingDeltaRef.current || inFlightDeltaRef.current)) {
          // An optimistic edit is still pending: fold the confirmed edit into
          // the pending delta (so the next write carries both) and refresh the
          // view. The confirmed base advances when the optimistic edit drains.
          const pending = pendingDeltaRef.current;
          pendingDeltaRef.current = pending
            ? (base) => normalizeSidebarState(apply(pending(base), canonical))
            : (base) => normalizeSidebarState(apply(base, canonical));
          stateRef.current = visibleState();
          setState(stateRef.current);
        } else {
          // No optimistic edit pending (the next op, if any, is another
          // confirmed edit): the confirmed result is the new base.
          commitBaseRef.current = canonical;
          stateRef.current = canonical;
          setState(canonical);
        }
        request.resolve();
      })
      .catch((error: unknown) => {
        // A confirmed save (rename) is neither optimistic nor re-sent: reject
        // it on any failure so the caller can surface the error.
        request.reject(error);
        return false;
      })
       .then((retryOnReconnect) => {
         persistenceInFlightRef.current = false;
         flushCommitsRef.current();
         if (!retryOnReconnect) flushPersistenceRef.current();
       });
  }, [client, rejectPendingSaves, visibleState]);
  flushPersistenceRef.current = flushPersistence;

  // Coalesce an optimistic edit into the head delta (or queue a new one at the
  // front, ahead of any pending confirmed edits).
  const persist = useCallback((updater: (state: SidebarStatePayload) => SidebarStatePayload) => {
    const queue = queueRef.current;
    // Coalesce onto the pending (not-yet-sent) delta, whether or not an earlier
    // write is in flight, so newer edits never start a second queue entry.
    const previous = pendingDeltaRef.current;
    pendingDeltaRef.current = previous
      ? (base) => normalizeSidebarState(updater(previous(base)))
      : (base) => normalizeSidebarState(updater(base));
    if (!(queue.length > 0 && queue[0].kind === "optimistic")) {
      queueRef.current = [{ kind: "optimistic" }, ...queue];
    }
    const next = visibleState();
    if (sameState(next, stateRef.current)) return;
    stateRef.current = next;
    setState(next);
    flushPersistence();
  }, [visibleState, flushPersistence]);

  useEffect(() => client.onStatus((status) => {
    connectionOpenRef.current = status === "open";
    if (status === "open") {
      // Retry any commits retained through an offline period first: the
      // optimistic edit composes on top of the committed base, so it must not
      // go out ahead of a pending commit.
      flushCommitsRef.current();
      flushPersistence();
    } else {
      rejectPendingSaves(new Error("WebUI connection is not open"));
    }
  }), [client, flushPersistence, rejectPendingSaves]);

  useEffect(() => client.onSidebarStateUpdate((incoming) => {
    if (
      persistenceInFlightRef.current
      || queueRef.current[0]?.kind === "optimistic"
    ) return;
    const loaded = normalizeSidebarState(incoming);
    stateRef.current = loaded;
    // A pushed state is the new confirmed base for optimistic edits.
    commitBaseRef.current = loaded;
    loadedRef.current = true;
    setState(loaded);
    setLoading(false);
  }), [client]);

  const update = useCallback(
    async (updater: (current: SidebarStatePayload) => SidebarStatePayload) => {
      if (!loadedRef.current) return;
      persist(updater);
    },
    [persist],
  );

  const save = useCallback((prepare: PrepareSidebarSave): Promise<void> => {
    if (!loadedRef.current) return Promise.reject(new Error("Sidebar state is not loaded"));
    if (!connectionOpenRef.current) {
      return Promise.reject(new Error("WebUI connection is not open"));
    }
    return new Promise<void>((resolve, reject) => {
      queueRef.current.push({ kind: "save", prepare, resolve, reject });
      flushPersistence();
    });
  }, [flushPersistence]);

  // Serialize the commit queue one operation at a time against the confirmed
  // base. Confirming advances the base to the server's canonical result and
  // rebases the remaining operations onto it; a definitive refusal drops only
  // the refused operation and rebases the rest onto the unchanged base; a
  // transport/offline failure keeps the operation queued (identity retained)
  // and retries it on reconnect. The visible state always re-composes the
  // coalesced optimistic edit on top of the base, so an independent pin made
  // while a commit is pending survives the commit confirming or being refused.
  //
   // A transient server error (5xx) while the connection is open is bounded:
   // each retry backs off, and after MAX_COMMIT_RETRIES the head commit is
   // rejected (terminal failure) and the remaining commits rebase onto the
   // unchanged base, so the server is not hammered indefinitely. A transport/
   // offline failure defers to the transport's reconnect (no immediate re-flush).
   //
   // Known limitation (documented, not auto-fixed): a workbench (group) commit
   // sends the full state it was built on, including the pinned/archived prefs.
   // A concurrent *remote* pin does not advance workbench_revision, so the 409
   // precondition does not fire and the client's stale prefs are written over
   // the remote pin. This is intentional to preserve legitimate full-state
   // writes (the same payload shape carries both workbench and pref edits).
   // Preventing it would require a workbench-only write channel (omitting prefs)
   // or advancing workbench_revision on pref writes — both a protocol change.
  const flushCommits = useCallback(() => {
    if (
      commitInFlightRef.current
      || persistenceInFlightRef.current
      // A 409 refresh is in flight: hold the queue so a concurrent flush /
      // transport reconnect / backoff re-dispatch cannot interleave with the
      // rebase (the async refresh outlives the request's .finally).
      || rebaseInFlightRef.current
      || pendingCommitsRef.current.length === 0
      || !loadedRef.current
      || !connectionOpenRef.current
    ) return;
    commitInFlightRef.current = true;
    persistenceInFlightRef.current = true;
    const head = pendingCommitsRef.current[0];
    const headState = normalizeSidebarState(head.updater(commitBaseRef.current));
    // A workbench commit carries the workbench. Migrate a legacy version-1
    // workbench to the capable version-2 schema on this (first capable) save so
    // the client always sends v2 workbenches thereafter and never sends a legacy
    // full replacement the server rejects once the durable workbench is v2.
    const toSend = withCapableWorkbench(headState);
    const sentBaseRevision = commitBaseRef.current.workbench_revision ?? 0;
    // Guard the head identity on every settlement path: a response that lands
    // after the head has been superseded (dropped by a conflict / permanent
    // refusal, or a second commit took the queue slot) is stale and must not
    // settle or rebase the wrong commit.
    // Settle the head commit: guard its identity first (a response that lands
    // after the head has been superseded — a second commit took the queue slot —
    // is stale and must not settle the wrong commit), then remove it from the
    // queue, re-compose the visible state from the (possibly new) base, and
    // resolve/reject the caller's promise.
    const settleHead = (ok: boolean, error?: unknown) => {
      if (pendingCommitsRef.current[0] !== head) return;
      pendingCommitsRef.current = pendingCommitsRef.current.slice(1);
      stateRef.current = visibleState();
      setState(stateRef.current);
      if (ok) head.resolve();
      else head.reject(error);
    };
    // Whether the .finally should immediately re-flush (drain the rest) or
    // defer (a backoff timer or the next reconnect will re-flush).
    let reflushNow = true;
    void client.setSidebarState(toSend, sentBaseRevision)
      .then((saved) => {
        const canonical = normalizeSidebarState(saved);
        // A success response is an acknowledgment of the write: never re-send an
        // acknowledged operation (re-sending would double-apply or conflict). If
        // the server's revision is missing or regressed (a version mismatch or an
        // out-of-order write), keep the confirmed base at least as fresh as the
        // one this commit was built on (no silent regression), then settle the
        // head so the caller's promise resolves.
        commitRetryCountRef.current = 0;
        rebaseCountRef.current = 0;
        const nextRevision = Math.max(sentBaseRevision, canonical.workbench_revision ?? 0);
        commitBaseRef.current = { ...canonical, workbench_revision: nextRevision };
        settleHead(true);
      })
      .catch((error: unknown) => {
        if (isStaleWorkbenchConflict(error)) {
          // A stale-base conflict: another client advanced the durable workbench
          // past the base this commit was built on. Re-read the durable base,
          // rebase the pending operations onto it, and retry (bounded). The
          // edits are preserved across the refresh (they stay queued).
          rebaseCountRef.current += 1;
          if (rebaseCountRef.current >= MAX_REBASE_ATTEMPTS) {
            // The edits cannot be safely rebased: reject the head commit so the
            // caller can surface the conflict (the server was not overwritten).
            rebaseCountRef.current = 0;
            settleHead(false, error);
            reflushNow = true;
            return;
          }
          // Defer the re-flush to the refresh completion (the .finally runs
          // before the async refresh settles, so it must not re-flush yet). Hold
          // the in-flight guards across the refresh so nothing interleaves.
          reflushNow = false;
          rebaseInFlightRef.current = true;
          void fetchSidebarState(tokenRef.current)
            .then((fresh) => {
              const releaseGuards = () => {
                rebaseInFlightRef.current = false;
                commitInFlightRef.current = false;
                persistenceInFlightRef.current = false;
              };
              commitBaseRef.current = normalizeSidebarState(fresh);
              stateRef.current = visibleState();
              setState(stateRef.current);
              releaseGuards();
              // Rebase: the pending operations re-apply onto the fresh base.
              flushCommitsRef.current();
            })
            .catch(() => {
              const releaseGuards = () => {
                rebaseInFlightRef.current = false;
                commitInFlightRef.current = false;
                persistenceInFlightRef.current = false;
              };
              // A refresh failure: the client cannot rebase onto a base it
              // cannot read, so reject the head commit (no silent overwrite).
              // Re-flush both the remaining commits AND any pending preference
              // (pin) writes: the rejected head is dropped from the commit
              // queue, so the .finally will not re-dispatch persistence — a pin
              // made while the refresh was pending must not be stranded.
              rebaseCountRef.current = 0;
              releaseGuards();
              settleHead(false, error);
              flushCommitsRef.current();
              flushPersistenceRef.current();
            });
          return;
        }
        if (isPermanentSaveRefusal(error)) {
          // Permanent: drop only this operation and rebase the rest onto the
          // (unchanged) base, preserving independent later operations.
          commitRetryCountRef.current = 0;
          settleHead(false, error);
          reflushNow = true;
          return;
        }
        if (connectionOpenRef.current) {
          // A transient server error (5xx) while open: bounded retry with
          // backoff. Do NOT re-dispatch immediately (the old .finally did, which
          // looped forever on a persistent 5xx). After the budget is exhausted
          // this is a terminal failure: reject the head and rebase the rest.
          commitRetryCountRef.current += 1;
          if (commitRetryCountRef.current >= MAX_COMMIT_RETRIES) {
            commitRetryCountRef.current = 0;
            // Mark the error as a terminal failure so callers can surface it
            // (the bounded transient retries are exhausted; the change was not
            // saved and will not be retried).
            const terminal = Object.assign(
              error instanceof Error ? error : new Error(String(error ?? "save failed")),
              { terminal: true },
            );
            settleHead(false, terminal);
            reflushNow = true;
            return;
          }
          const backoff = Math.min(
            COMMIT_RETRY_BASE_DELAY_MS * 2 ** (commitRetryCountRef.current - 1),
            COMMIT_RETRY_MAX_DELAY_MS,
          );
          clearTimeout(commitRetryTimerRef.current);
          commitRetryTimerRef.current = setTimeout(() => {
            flushCommitsRef.current();
          }, backoff);
          reflushNow = false;
          return;
        }
        // Transport/offline: leave it queued with its identity and rollback
        // intact; the transport's reconnect re-flushes it. This does not
        // consume the 5xx retry budget.
        commitRetryCountRef.current = 0;
        reflushNow = false;
      })
      .finally(() => {
        // The async 409 refresh outlives this .finally; it releases the guards
        // itself on completion. Otherwise release them now.
        if (!rebaseInFlightRef.current) {
          persistenceInFlightRef.current = false;
          commitInFlightRef.current = false;
        }
        if (reflushNow) {
          // Drain the remaining commits before any queued optimistic edit, so
          // the edit never goes out ahead of a commit it composes on top of.
          flushCommitsRef.current();
          flushPersistenceRef.current();
        }
      });
  }, [client, visibleState]);
  flushCommitsRef.current = flushCommits;

  const commit = useCallback(
    (updater: (current: SidebarStatePayload) => SidebarStatePayload): Promise<void> => {
      if (!loadedRef.current) return Promise.reject(new Error("Sidebar state is not loaded"));
      // A no-op (e.g. an automatic reconcile that changed nothing) is not a
      // commit: resolve immediately without queueing.
      const candidate = normalizeSidebarState(updater(stateRef.current));
      if (sameState(candidate, stateRef.current)) return Promise.resolve();
      // Base the commit on the committed state (without the coalesced
      // optimistic edit), so the edit is not double-applied when it is
      // re-composed on top after the commit settles.
      if (pendingCommitsRef.current.length === 0) commitBaseRef.current = composedCommitState();
      return new Promise<void>((resolve, reject) => {
        pendingCommitsRef.current.push({ updater, resolve, reject });
        // Apply optimistically even while offline (the confirmed write is
        // deferred until the connection opens), composing onto whatever is
        // already queued.
        stateRef.current = visibleState();
        setState(stateRef.current);
        flushCommits();
      });
    },
    [composedCommitState, visibleState, flushCommits],
  );

  const rename = useCallback((rawKey: string, title: string) => {
    const key = rawKey.trim();
    return save(() => (current, saved) => withTitleOverride(current, key, saved ? saved.title_overrides[key] : title));
  }, [save]);

  const pruned = useMemo(() => {
    if (!sessionsLoaded || loading) return state;
    return pruneMissingSessions(state, sessions);
  }, [loading, sessions, sessionsLoaded, state]);

  useEffect(() => {
    if (!sessionsLoaded || loading || sameState(pruned, state)) return;
    void update(() => pruned);
  }, [loading, pruned, sessionsLoaded, state, update]);

  return { state, loading, update, save, commit, rename };
}
