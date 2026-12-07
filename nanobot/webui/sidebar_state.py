"""Compose sidebar preferences with session archive state.

Layout and display preferences stay in the config-scoped JSON file. Archive
flags live in the session database; the public sidebar payload combines both.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from nanobot.config.paths import get_webui_dir
from nanobot.utils.cancellation import shield_and_drain

if TYPE_CHECKING:
    from nanobot.session.state import SessionState

WEBUI_SIDEBAR_STATE_SCHEMA_VERSION = 1
_MAX_STATE_FILE_BYTES = 256 * 1024
_MAX_LIST_ITEMS = 2_000
_MAX_MAP_ITEMS = 2_000
_MAX_KEY_LEN = 512
_MAX_TITLE_LEN = 160
_MAX_TAG_LEN = 40
_MAX_WORKBENCH_PANES = 4
# Workbench versions. Version 1 predates Topic Groups and carries at most four
# panes per group; version 2 is the capability-checked schema in which a
# group may be a "folder" holding an ordered membership that exceeds four.
_WORKBENCH_VERSION_LEGACY = 1
_WORKBENCH_VERSION_CAPABLE = 2
_WORKBENCH_MODES = {"side-by-side", "folder"}
_WORKBENCH_MODE_SIDEBY = "side-by-side"
_ALLOWED_DENSITIES = {"comfortable", "compact"}
_ALLOWED_SORTS = {"updated_desc", "created_desc", "title_asc", "manual"}
_ALLOWED_WORKBENCH_LAYOUTS = {"columns", "rows", "grid", "bsp", "main-stack"}
_SIDEBAR_STATE_WRITE_LOCK = threading.Lock()


class SidebarStateError(ValueError):
    """Actionable validation or rejection failure for a sidebar state write.

    Subclasses ``ValueError`` so the existing WebUI handlers surface it as a
    client-visible error (HTTP 400 / ``invalid_sidebar_state``) rather than
    reporting a rejected write as a success.
    """


class StaleWorkbenchError(Exception):
    """A workbench write based on a stale workbench revision (HTTP 409).

    A capable (version-2) client sends the ``workbench_revision`` it based its
    edit on. If another client advanced the durable workbench in the meantime,
    the write is rejected with this error (a 409 conflict) rather than silently
    overwriting the other client's membership changes. The client refreshes and
    rebases its pending operations. This is a conflict, not a validation failure,
    so it is intentionally not a ``ValueError`` (which the handlers map to 400).
    """


def webui_sidebar_state_path() -> Path:
    return get_webui_dir() / "sidebar-state.json"


def default_webui_sidebar_state() -> dict[str, Any]:
    return {
        "schema_version": WEBUI_SIDEBAR_STATE_SCHEMA_VERSION,
        "pinned_keys": [],
        "session_order": [],
        "title_overrides": {},
        "project_name_overrides": {},
        "tags_by_key": {},
        "collapsed_groups": {},
        "workbench": {"version": 1, "tabs": {}},
        # Monotonic workbench revision: bumped once per durable workbench
        # (version-bearing) write, so a client can base a workbench edit on a
        # known revision and be rejected (409) if it went stale.
        "workbench_revision": 0,
        "view": {
            "density": "comfortable",
            "show_archived": False,
            "sort": "updated_desc",
        },
        "updated_at": None,
    }


def _clean_string(value: Any, *, max_len: int = _MAX_KEY_LEN) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return cleaned[:max_len]


def _clean_string_list(value: Any, *, max_len: int = _MAX_KEY_LEN) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in cast(list[Any], value)[:_MAX_LIST_ITEMS]:
        cleaned = _clean_string(item, max_len=max_len)
        if cleaned is None or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
    return out


def _clean_split_ratios(value: Any) -> list[float]:
    if not isinstance(value, list):
        return []
    ratios: list[float] = []
    for raw_ratio in cast(list[Any], value)[: _MAX_WORKBENCH_PANES - 1]:
        if isinstance(raw_ratio, bool) or not isinstance(raw_ratio, (int, float)):
            continue
        ratio = float(raw_ratio)
        if not math.isfinite(ratio):
            continue
        ratios.append(round(min(0.95, max(0.05, ratio)), 4))
    return ratios


def _clean_bool_map(value: Any) -> dict[str, bool]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, bool] = {}
    for key, raw in list(cast(dict[Any, Any], value).items())[:_MAX_MAP_ITEMS]:
        cleaned_key = _clean_string(key)
        if cleaned_key is None:
            continue
        out[cleaned_key] = bool(raw)
    return out


def _clean_title_overrides(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, str] = {}
    for key, raw_title in list(cast(dict[Any, Any], value).items())[:_MAX_MAP_ITEMS]:
        cleaned_key = _clean_string(key)
        cleaned_title = _clean_string(raw_title, max_len=_MAX_TITLE_LEN)
        if cleaned_key is None or cleaned_title is None:
            continue
        out[cleaned_key] = cleaned_title
    return out


def _clean_tags_by_key(value: Any) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, list[str]] = {}
    for key, raw_tags in list(cast(dict[Any, Any], value).items())[:_MAX_MAP_ITEMS]:
        cleaned_key = _clean_string(key)
        if cleaned_key is None:
            continue
        tags = _clean_string_list(raw_tags, max_len=_MAX_TAG_LEN)[:12]
        if tags:
            out[cleaned_key] = tags
    return out


def _clean_view(value: Any) -> dict[str, Any]:
    default: dict[str, Any] = default_webui_sidebar_state()["view"]
    if not isinstance(value, dict):
        return dict(default)
    view = cast(dict[str, Any], value)
    density = view.get("density")
    sort = view.get("sort")
    return {
        "density": density if density in _ALLOWED_DENSITIES else default["density"],
        "show_archived": bool(view.get("show_archived", default["show_archived"])),
        "sort": sort if sort in _ALLOWED_SORTS else default["sort"],
    }


def _empty_workbench() -> dict[str, Any]:
    return {"version": _WORKBENCH_VERSION_LEGACY, "tabs": {}}


def _clean_workbench(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return _empty_workbench()
    workbench = cast(dict[str, Any], value)
    version = workbench.get("version")
    if version not in (_WORKBENCH_VERSION_LEGACY, _WORKBENCH_VERSION_CAPABLE):
        return _empty_workbench()
    raw_tabs = workbench.get("tabs")
    if not isinstance(raw_tabs, dict):
        return _empty_workbench()

    tabs: dict[str, dict[str, Any]] = {}
    claimed_panes: set[str] = set()
    for raw_tab_key, raw_tab in list(cast(dict[Any, Any], raw_tabs).items())[:_MAX_MAP_ITEMS]:
        tab_key = _clean_string(raw_tab_key)
        if tab_key is None or not isinstance(raw_tab, dict):
            continue
        tab = cast(dict[str, Any], raw_tab)
        # Version 1 predates modes; any v1 tab (or an unknown/non-string mode)
        # reads as a side-by-side group, preserving the legacy four-pane
        # semantics. The isinstance guard keeps an unhashable mode (e.g. a list)
        # from raising during set membership.
        mode = tab.get("mode")
        if (
            version == _WORKBENCH_VERSION_LEGACY
            or not isinstance(mode, str)
            or mode not in _WORKBENCH_MODES
        ):
            mode = _WORKBENCH_MODE_SIDEBY
        # A pane group is limited to four panes; a topic-folder keeps its full
        # ordered membership, bounded only by the shared list limit.
        membership_cap = _MAX_WORKBENCH_PANES if mode == _WORKBENCH_MODE_SIDEBY else _MAX_LIST_ITEMS
        pane_keys = [
            key
            for key in _clean_string_list(tab.get("paneKeys"))
            if key not in claimed_panes
        ][:membership_cap]
        if not pane_keys:
            continue
        explicit = tab.get("explicit") is True
        if not explicit and len(pane_keys) == 1:
            continue
        requested_layout_pane_keys = [
            key for key in _clean_string_list(tab.get("layoutPaneKeys")) if key in pane_keys
        ]
        # A topic-folder keeps its full ordered membership (no arbitrary
        # four-item cap); a side-by-side group is bounded by the pane limit.
        layout_pane_keys = (requested_layout_pane_keys + [
            key for key in pane_keys if key not in requested_layout_pane_keys
        ])[:membership_cap]
        claimed_panes.update(pane_keys)
        raw_layout = tab.get("layout")
        layout = raw_layout if raw_layout in _ALLOWED_WORKBENCH_LAYOUTS else "columns"
        title = _clean_string(tab.get("title"), max_len=_MAX_TITLE_LEN)
        tab_state: dict[str, Any] = {
            "explicit": explicit,
            "title": title,
            "paneKeys": pane_keys,
            "layoutPaneKeys": layout_pane_keys,
            "layout": layout,
            "splitRatios": _clean_split_ratios(tab.get("splitRatios")),
        }
        if version == _WORKBENCH_VERSION_CAPABLE:
            tab_state["mode"] = mode
        tabs[tab_key] = tab_state
    return {"version": version, "tabs": tabs}


def incoming_workbench_is_capable(workbench: Any) -> bool:
    """A well-formed version-2 payload declares the folder capability.

    A version-2 payload whose ``tabs`` is not an object is malformed, not
    capable: treating it as capable would let it clear every group on write.
    """
    return (
        isinstance(workbench, dict)
        and workbench.get("version") == _WORKBENCH_VERSION_CAPABLE
        and isinstance(workbench.get("tabs"), dict)
    )


def _validate_incoming_workbench(workbench: Any) -> None:
    """Reject a lossy version-2 workbench before normalization at the write boundary.

    A version-2 payload declares the folder capability, so its group list is
    trusted only if it can be stored intact. Anything the lossy normalization
    below would silently change -- an unknown or missing mode, a member list that
    would be truncated (side-by-side beyond the four-pane limit, folder beyond
    the list limit), a non-string member, or a topic claimed by two groups -- is
    rejected up front so the previous state is preserved. An absent workbench (an
    unrelated preference update) and version-1 payloads are left to the permissive
    read normalization, which still treats legacy groups as side-by-side.
    """
    if workbench is None or not isinstance(workbench, dict):
        return
    if workbench.get("version") != _WORKBENCH_VERSION_CAPABLE:
        return
    raw_tabs = workbench.get("tabs")
    if not isinstance(raw_tabs, dict):
        raise SidebarStateError(
            "workbench write rejected: a version-2 workbench requires an object 'tabs' "
            "mapping; the previous sidebar state was preserved"
        )
    if len(raw_tabs) > _MAX_MAP_ITEMS:
        raise SidebarStateError(
            f"workbench write rejected: too many groups ({len(raw_tabs)}; "
            f"max {_MAX_MAP_ITEMS}); the previous sidebar state was preserved"
        )

    claimed: set[str] = set()
    for raw_tab in raw_tabs.values():
        if not isinstance(raw_tab, dict):
            raise SidebarStateError(
                "workbench write rejected: each group must be an object; "
                "the previous sidebar state was preserved"
            )
        mode = raw_tab.get("mode")
        # Version 2 requires an explicit, known mode: a missing or non-string
        # mode (e.g. []) would be silently read as side-by-side and truncated.
        if not isinstance(mode, str) or mode not in _WORKBENCH_MODES:
            raise SidebarStateError(
                "workbench write rejected: every version-2 group must declare a "
                "'side-by-side' or 'folder' mode; the previous sidebar state was "
                "preserved"
            )
        raw_pane_keys = raw_tab.get("paneKeys")
        if not isinstance(raw_pane_keys, list):
            raise SidebarStateError(
                "workbench write rejected: a group requires a list of 'paneKeys'; "
                "the previous sidebar state was preserved"
            )
        for key in raw_pane_keys:
            if not isinstance(key, str):
                raise SidebarStateError(
                    "workbench write rejected: group membership must be a list of "
                    "topic id strings; the previous sidebar state was preserved"
                )
        # Effective membership, mirroring the dedup/clean normalization, so the
        # checks below match what would actually be persisted.
        effective: list[str] = []
        seen: set[str] = set()
        for key in raw_pane_keys:
            cleaned = key.strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            effective.append(cleaned)
        # A non-explicit singleton is dropped by normalization and claims nothing,
        # so it is not a source of ownership conflicts.
        if not effective or (raw_tab.get("explicit") is not True and len(effective) == 1):
            continue
        if mode == _WORKBENCH_MODE_SIDEBY and len(effective) > _MAX_WORKBENCH_PANES:
            raise SidebarStateError(
                f"workbench write rejected: a side-by-side group is limited to "
                f"{_MAX_WORKBENCH_PANES} panes ({len(effective)} given); "
                "the previous sidebar state was preserved"
            )
        if mode == "folder" and len(effective) > _MAX_LIST_ITEMS:
            raise SidebarStateError(
                f"workbench write rejected: folder membership too large "
                f"({len(effective)}; max {_MAX_LIST_ITEMS}); "
                "the previous sidebar state was preserved"
            )
        for key in effective:
            if key in claimed:
                raise SidebarStateError(
                    "workbench write rejected: a topic belongs to exactly one group; "
                    f"'{key}' appears in more than one group; the previous sidebar "
                    "state was preserved"
                )
        claimed.update(effective)


def normalize_webui_sidebar_state(raw: Any) -> dict[str, Any]:
    """Return a validated canonical sidebar state."""
    if not isinstance(raw, dict):
        raw = {}
    raw = cast(dict[str, Any], raw)
    state = default_webui_sidebar_state()
    state["pinned_keys"] = _clean_string_list(raw.get("pinned_keys"))
    state["session_order"] = _clean_string_list(raw.get("session_order"))
    state["title_overrides"] = _clean_title_overrides(raw.get("title_overrides"))
    state["project_name_overrides"] = _clean_title_overrides(
        raw.get("project_name_overrides")
    )
    state["tags_by_key"] = _clean_tags_by_key(raw.get("tags_by_key"))
    state["collapsed_groups"] = _clean_bool_map(raw.get("collapsed_groups"))
    state["workbench"] = _clean_workbench(raw.get("workbench"))
    # Preserve the monotonic workbench revision from an existing state (a read);
    # a fresh write payload carries none and the write path sets it explicitly.
    raw_revision = raw.get("workbench_revision")
    if isinstance(raw_revision, int) and not isinstance(raw_revision, bool) and raw_revision >= 0:
        state["workbench_revision"] = raw_revision
    state["view"] = _clean_view(raw.get("view"))
    updated_at = raw.get("updated_at")
    state["updated_at"] = updated_at if isinstance(updated_at, str) else None
    return state


def read_webui_sidebar_state() -> dict[str, Any]:
    path = webui_sidebar_state_path()
    if not path.is_file():
        return default_webui_sidebar_state()
    try:
        if path.stat().st_size > _MAX_STATE_FILE_BYTES:
            logger.warning("webui sidebar state too large, ignoring: {}", path)
            return default_webui_sidebar_state()
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("read webui sidebar state failed {}: {}", path, e)
        return default_webui_sidebar_state()
    return normalize_webui_sidebar_state(raw)


def read_legacy_archived_keys() -> list[str]:
    """Do not mark the import complete when the source cannot be read."""
    path = webui_sidebar_state_path()
    try:
        with path.open(encoding="utf-8") as source:
            raw = json.load(source)
    except FileNotFoundError:
        return []
    if not isinstance(raw, dict):
        raise ValueError("sidebar state must be an object")
    return _clean_string_list(cast(dict[str, Any], raw).get("archived_keys"))


def remove_legacy_archived_keys() -> None:
    with _SIDEBAR_STATE_WRITE_LOCK:
        path = webui_sidebar_state_path()
        try:
            with path.open(encoding="utf-8") as source:
                raw = json.load(source)
        except FileNotFoundError:
            return
        if isinstance(raw, dict) and "archived_keys" in raw:
            _write_webui_sidebar_state(cast(dict[str, Any], raw))


def write_webui_sidebar_state(raw: dict[str, Any]) -> dict[str, Any]:
    with _SIDEBAR_STATE_WRITE_LOCK:
        return _write_webui_sidebar_state(raw)


def write_webui_sidebar_preferences(
    raw: dict[str, Any], base_workbench_revision: int | None = None
) -> dict[str, Any]:
    """Archive-only changes must not rewrite the unchanged preference file.

    A workbench (version-bearing) write may carry ``base_workbench_revision``:
    the revision the client based its edit on. If it is stale (another client
    advanced the durable workbench since), the write is rejected with a
    ``StaleWorkbenchError`` (409) rather than overwriting that client's change.
    """
    with _SIDEBAR_STATE_WRITE_LOCK:
        incoming_workbench = raw.get("workbench") if isinstance(raw, dict) else None
        # Validate the explicit workbench before the lossy normalization below so
        # an invalid or oversize full replacement is rejected (not silently
        # sliced), preserving the previous state.
        _validate_incoming_workbench(incoming_workbench)
        target = normalize_webui_sidebar_state(raw)
        current: object = None
        try:
            with webui_sidebar_state_path().open("rb") as source:
                encoded = source.read(_MAX_STATE_FILE_BYTES + 1)
            if len(encoded) <= _MAX_STATE_FILE_BYTES:
                current = json.loads(encoded)
        except (OSError, ValueError):
            # Comparison is optional; the normal write still validates and
            # reports errors, and can replace a missing or damaged file.
            pass
        current_state = cast(dict[str, Any], current) if isinstance(current, dict) else {}
        raw_revision = current_state.get("workbench_revision")
        current_revision = (
            raw_revision
            if isinstance(raw_revision, int)
            and not isinstance(raw_revision, bool)
            and raw_revision >= 0
            else 0
        )
        durable_workbench = _clean_workbench(current_state.get("workbench"))
        # A workbench write based on a stale revision is a conflict (409), not a
        # validation failure: the client refreshes and rebases its pending edits.
        if incoming_workbench is not None and base_workbench_revision is not None:
            if base_workbench_revision != current_revision:
                raise StaleWorkbenchError(
                    "workbench write rejected: stale workbench revision "
                    f"(base {base_workbench_revision} != current {current_revision}); "
                    "the durable workbench changed since this edit was based on it"
                )
        if isinstance(current, dict) and "archived_keys" not in current:
            current_state = cast(dict[str, Any], current)
            # Once the durable workbench is on the capable (version-2) schema, an
            # explicit legacy (version-1) full replacement -- including a raw legacy
            # archived_keys -- must be rejected, not just while folders exist. A
            # version-2 state with no folders is still a version-2 state: writing
            # it back as version-1 (or an empty v1 tabs map) would silently
            # downgrade and erase the group schema. Preference-only updates (no
            # workbench) keep the durable workbench and apply the change.
            durable_is_capable = (
                durable_workbench.get("version") == _WORKBENCH_VERSION_CAPABLE
            )
            if durable_is_capable and not incoming_workbench_is_capable(incoming_workbench):
                if incoming_workbench is not None:
                    # An explicit legacy (non-capable) full replacement cannot
                    # represent the saved version-2 workbench. Reject it through
                    # the RPC rather than clearing or downgrading the groups and
                    # reporting a false success.
                    raise SidebarStateError(
                        "workbench write rejected: the saved sidebar uses the Topic "
                        "Group workbench schema (version 2) that this client cannot "
                        "represent; the previous sidebar state was preserved"
                    )
                # An unrelated preference update that carries no workbench: keep
                # the durable workbench and apply the preference change.
                target["workbench"] = durable_workbench
            elif incoming_workbench is None:
                # Preserve existing groups on an unrelated preference update even
                # before any folder exists, so a partial update never clears them.
                target["workbench"] = durable_workbench
            # Bump the revision only when the durable workbench actually changes
            # (a real workbench edit); a preference-only update that carries the
            # unchanged workbench does not advance it.
            if target["workbench"] != durable_workbench:
                target["workbench_revision"] = current_revision + 1
            else:
                target["workbench_revision"] = current_revision
            previous_timestamp = current_state.get("updated_at")
            if previous_timestamp is None or isinstance(previous_timestamp, str):
                target["updated_at"] = previous_timestamp
                if target == current:
                    return target
        else:
            # No comparable current state (missing/damaged): the durable
            # workbench is the empty default, so a non-empty incoming workbench
            # advances the revision.
            target["workbench_revision"] = (
                current_revision + 1 if target["workbench"] != durable_workbench else current_revision
            )
        return _persist_webui_sidebar_state(target)


def _write_webui_sidebar_state(raw: dict[str, Any]) -> dict[str, Any]:
    return _persist_webui_sidebar_state(normalize_webui_sidebar_state(raw))


def _persist_webui_sidebar_state(state: dict[str, Any]) -> dict[str, Any]:
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    encoded = json.dumps(
        state,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    if len(encoded) > _MAX_STATE_FILE_BYTES:
        raise ValueError("sidebar state is too large")

    path = webui_sidebar_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "wb") as f:
        f.write(encoded)
        f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return state
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return state


async def ensure_webui_archives_imported(sessions: SessionState) -> None:
    if not await sessions.archives_imported():
        legacy = await asyncio.to_thread(read_legacy_archived_keys)
        await sessions.import_archives(legacy)
        await asyncio.to_thread(remove_legacy_archived_keys)


async def ensure_webui_session_archives(sessions: SessionState) -> list[str]:
    await ensure_webui_archives_imported(sessions)
    return await sessions.archived_keys()


class WebUISidebarState:
    def __init__(self, sessions: SessionState | None) -> None:
        self._sessions = sessions
        self._lock = asyncio.Lock()
        self._readers = 0
        self._readers_drained = asyncio.Event()
        self._readers_drained.set()

    @asynccontextmanager
    async def _read_snapshot(self) -> AsyncGenerator[None, None]:
        # The FIFO admission lock lets readers overlap without overtaking a writer.
        async with self._lock:
            self._readers += 1
            self._readers_drained.clear()
        try:
            yield
        finally:
            self._readers -= 1
            if not self._readers:
                self._readers_drained.set()

    async def read(self) -> dict[str, Any]:
        async with self._read_snapshot():
            if self._sessions is None:
                preferences = await asyncio.to_thread(read_webui_sidebar_state)
                return {**preferences, "archived_keys": []}
            await ensure_webui_archives_imported(self._sessions)
            preferences, archived = await asyncio.gather(
                asyncio.to_thread(read_webui_sidebar_state), self._sessions.archived_keys(),
            )
            return {**preferences, "archived_keys": archived}

    async def write(
        self, raw: dict[str, Any], base_workbench_revision: int | None = None
    ) -> dict[str, Any]:
        # Keep each successful wire snapshot ordered across the two stores.
        async with self._lock:
            await self._readers_drained.wait()
            return await shield_and_drain(
                self._write_snapshot(raw, base_workbench_revision)
            )

    async def _write_snapshot(
        self, raw: dict[str, Any], base_workbench_revision: int | None = None
    ) -> dict[str, Any]:
        if self._sessions is None:
            preferences = await asyncio.to_thread(
                write_webui_sidebar_preferences, raw, base_workbench_revision
            )
            return {**preferences, "archived_keys": []}
        await ensure_webui_archives_imported(self._sessions)
        preferences, archived = await asyncio.gather(
            asyncio.to_thread(
                write_webui_sidebar_preferences, raw, base_workbench_revision
            ),
            self._sessions.archived_keys(),
            return_exceptions=True,
        )
        # Settle both branches before releasing admission, including failed reads.
        if isinstance(preferences, BaseException):
            raise preferences
        if isinstance(archived, BaseException):
            raise archived
        if "archived_keys" in raw:
            target = _clean_string_list(raw["archived_keys"])
            # Unchanged flags complete at the committed read, without a writer.
            if set(target) != set(archived):
                archived = await self._sessions.set_archived_keys(target)
        return {**preferences, "archived_keys": archived}
