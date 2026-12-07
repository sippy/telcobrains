# Topic Groups: sidebar-state.json, upgrade/downgrade, and backups

This guide documents the WebUI sidebar state file (`sidebar-state.json`) that
backs **Topic Groups** (grouped panes / topic folders), how it behaves across
nanobot upgrades and downgrades, how to back it up, and what an **older client**
does when it meets the new schema.

## Where it lives

The file is stored per config instance, under the WebUI data directory:

```
~/.nanobot/webui/sidebar-state.json
```

(For non-default config dirs, `<data_dir>/webui/sidebar-state.json`.) It is a
single JSON object, capped at 256 KiB. It holds layout and display
preferences, the pinned/archived/order metadata, and the **workbench** (the
grouped panes / topic folders). Archive flags themselves live in the session
database, not this file.

## The workbench schema (versioned)

The `workbench` object is versioned:

| version | meaning |
|---------|---------|
| `1` | **Legacy** (pre-Topic-Groups). Each group is a *side-by-side* pane group with at most four panes. |
| `2` | **Capable**. A group may be a `folder` holding an ordered membership that exceeds four panes, or a `side-by-side` group. |

A `workbench` tab (group) looks like:

```json
{
  "explicit": true,
  "mode": "folder",            // "folder" or "side-by-side" (v2 only)
  "title": "Research",
  "paneKeys": ["websocket:a", "websocket:b", "websocket:c"],
  "layoutPaneKeys": ["websocket:a", "websocket:b", "websocket:c"],
  "layout": "columns",
  "splitRatios": []
}
```

The top-level file also carries a monotonic **`workbench_revision`** (a
non-negative integer, starts at `0`). It is bumped once per durable workbench
change and is used by the client as a write precondition (see
[Concurrent edits](#concurrent-edits-and-409) below).

## Upgrade (older → newer)

- **Reading is always safe.** An older file (v1, or no `workbench_revision`)
  reads fine on a newer nanobot: v1 groups are read as side-by-side groups, and
  a missing `workbench_revision` is treated as `0`. No manual migration is
  required.
- **The client upgrades lazily.** The first time a newer client saves a
  workbench, it writes the capable (v2) schema, so the file becomes v2 from
  then on. The `workbench_revision` field is added on the first save.
- A v1 file is never silently downgraded once a v2 state has been saved (see
  [Downgrade](#downgrade-newer--older)).

## Downgrade (newer → older)

This is the case that can lose Topic Groups, so read it carefully.

- **A newer client that predates v2 cannot represent a v2 workbench.** If a v2
  file (a folder with more than four panes, or any group with a `mode`) is
  written back by such a client, the server **rejects the full-replacement
  workbench write** (HTTP 400) and preserves the saved state, rather than
  silently downgrading/erasing the groups. A preference-only write (pin,
  archive, rename — no workbench) still succeeds and keeps the durable
  workbench.
- **What an older client sees:**
  - It can still read the file and use it for pins/archives/view.
  - If it tries to save a group change, the server returns an error
    (`workbench write rejected: the saved sidebar uses the Topic Group
    workbench schema (version 2) that this client cannot represent; the
    previous sidebar state was preserved`). The older client's group change is
    **not applied**; the durable groups are preserved.
  - It cannot create or edit topic folders (it has no v2 concept).
- **To safely downgrade and keep your groups:** back up the file first (below),
  then either (a) stay on the newer client, or (b) manually edit
  `sidebar-state.json` to a v1 shape you understand (convert `folder` groups to
  `side-by-side`, drop any pane beyond the four-pane limit) before launching an
  older client. There is no automatic lossless downgrade, because a v2 folder
  has no v1 representation.

## Concurrent edits and 409

Two capable clients can both edit the same group. The `workbench_revision`
precondition prevents one from silently overwriting the other:

- A workbench write carries the `base_workbench_revision` it was built on.
- If another client advanced the durable workbench in the meantime, the server
  rejects the stale write with **HTTP 409** (`stale_workbench_revision`).
- The client **refreshes** the durable state, **rebases** its pending group
  edits onto the new base (bounded), and retries — so both clients' compatible
  changes are preserved rather than one clobbering the other. A preference-only
  write never carries a base and cannot clobber a group change.

- **Known limitation (concurrent pin overwrite):** a workbench (group) write
  carries the full state it was built on, including the pinned/archived
  preferences. A concurrent *remote* pin (a preference-only write) does not
  advance `workbench_revision`, so the 409 precondition does not fire, and the
  stale client's group write can overwrite the remote pin. This is intentional
  to preserve legitimate full-state writes (the same payload carries both group
  and preference edits). If you see a pin disappear right after a concurrent
  group change, re-pin it. A workbench-only write channel (omitting prefs) or
  advancing `workbench_revision` on pref writes would close this gap — both are
  protocol changes, not client fixes.

## Backups

Because `sidebar-state.json` is the only place your Topic Groups layout lives,
back it up before any upgrade, downgrade, or bulk reorganization.

```bash
# Copy the file (it is small, < 256 KiB).
cp ~/.nanobot/webui/sidebar-state.json ~/backups/sidebar-state-$(date +%F).json
```

- **Restore:** stop the gateway, replace `~/.nanobot/webui/sidebar-state.json`
  with the backup, and restart. The file is read/validated on load; a damaged
  or missing file falls back to defaults (your groups would be lost), so keep a
  known-good copy.
- The file is written atomically (temp file + `os.replace` + fsync), so a
  crash mid-write does not leave a truncated file. A genuinely corrupt file is
  ignored on read (defaults are used) and rewritten on the next save.
- Note: **archived topics** are in the session database, not this file, so a
  full backup of your groups also needs the session store if you want the
  archive state to travel with the layout.

## TL;DR

- Reading old files is always safe; the client upgrades to v2 on its first
  workbench save.
- A newer file with Topic Groups **cannot be losslessly downgraded** to an
  older client — the server refuses a legacy full-replacement write and keeps
  your groups; back up first and convert manually if you must downgrade.
- Two capable clients are protected from overwriting each other by the
  `workbench_revision` precondition (409 + refresh/rebase).
- Back up `~/.nanobot/webui/sidebar-state.json` before any upgrade/downgrade.
