"""Durable Topic Group (workbench v2) contracts.

These focused, offline tests pin the state/migration/capability guarantees
for the Topic Group mode without touching any UI interaction: ordered
membership beyond four, mixed-mode groups, version-1 compatibility and
migration, capability-checked writes, and the non-destructive rejection of
stale full-workbench replacement.
"""

import asyncio
import json

import pytest

import nanobot.webui.sidebar_state as sidebar_state
from nanobot.session.manager import SessionManager
from nanobot.webui.sidebar_state import (
    _MAX_LIST_ITEMS,
    _MAX_MAP_ITEMS,
    SidebarStateError,
    WebUISidebarState,
    normalize_webui_sidebar_state,
    read_webui_sidebar_state,
    webui_sidebar_state_path,
    write_webui_sidebar_preferences,
    write_webui_sidebar_state,
)


def _folder_payload(keys):
    return {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:design": {
                    "mode": "folder",
                    "explicit": True,
                    "title": "Design",
                    "paneKeys": list(keys),
                },
            },
        }
    }


def _twenty():
    return [f"websocket:{i}" for i in range(20)]


def test_folder_membership_round_trips_over_four(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()

    write_webui_sidebar_state(_folder_payload(keys))
    state = read_webui_sidebar_state()

    assert state["workbench"]["version"] == 2
    tab = state["workbench"]["tabs"]["folder:design"]
    assert tab["mode"] == "folder"
    # The full ordered membership survives beyond the four-pane product limit.
    assert tab["paneKeys"] == keys
    assert len(tab["paneKeys"]) == 20


def test_side_by_side_group_still_capped_at_four(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    payload = {
        "workbench": {
            "version": 2,
            "tabs": {
                "group:wide": {
                    "mode": "side-by-side",
                    "explicit": True,
                    "paneKeys": ["websocket:a", "websocket:b", "websocket:c",
                                 "websocket:d", "websocket:e", "websocket:f"],
                },
            },
        }
    }

    state = write_webui_sidebar_state(payload)

    assert state["workbench"]["tabs"]["group:wide"]["paneKeys"] == [
        "websocket:a", "websocket:b", "websocket:c", "websocket:d",
    ]


def test_mixed_mode_preserves_folder_and_side_by_side(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    folder_keys = [f"ws:folder:{i}" for i in range(20)]
    side_keys = ["ws:a", "ws:b", "ws:c", "ws:d"]
    payload = {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:x": {"mode": "folder", "explicit": True, "paneKeys": folder_keys},
                "group:y": {"mode": "side-by-side", "explicit": True, "paneKeys": side_keys},
            },
        }
    }

    state = write_webui_sidebar_state(payload)

    tabs = state["workbench"]["tabs"]
    assert tabs["folder:x"]["mode"] == "folder"
    assert tabs["folder:x"]["paneKeys"] == folder_keys
    assert tabs["group:y"]["mode"] == "side-by-side"
    assert tabs["group:y"]["paneKeys"] == side_keys


def test_one_owner_per_topic_across_modes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    # "ws:shared" is claimed by the folder first; the side-by-side group must
    # not retain a second membership for the same topic.
    payload = {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:x": {"mode": "folder", "explicit": True,
                             "paneKeys": ["ws:shared", "ws:f1", "ws:f2"]},
                "group:y": {"mode": "side-by-side", "explicit": True,
                            "paneKeys": ["ws:shared", "ws:g1"]},
            },
        }
    }

    state = write_webui_sidebar_state(payload)

    tabs = state["workbench"]["tabs"]
    assert "ws:shared" in tabs["folder:x"]["paneKeys"]
    assert "ws:shared" not in tabs["group:y"]["paneKeys"]
    assert tabs["group:y"]["paneKeys"] == ["ws:g1"]


def test_v1_store_migrates_on_capable_write(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    # A legacy version-1 store reads as side-by-side, untouched.
    write_webui_sidebar_state({
        "workbench": {
            "version": 1,
            "tabs": {
                "group:a": {"explicit": True, "paneKeys": ["ws:a", "ws:b"]},
            },
        }
    })
    assert read_webui_sidebar_state()["workbench"]["version"] == 1

    # A capable client migrates the same group to version 2 on its save.
    migrated = {
        "workbench": {
            "version": 2,
            "tabs": {
                "group:a": {
                    "mode": "side-by-side",
                    "explicit": True,
                    "paneKeys": ["ws:a", "ws:b"],
                },
            },
        }
    }

    write_webui_sidebar_preferences(migrated)
    state = read_webui_sidebar_state()

    assert state["workbench"]["version"] == 2
    assert state["workbench"]["tabs"]["group:a"]["mode"] == "side-by-side"
    assert state["workbench"]["tabs"]["group:a"]["paneKeys"] == ["ws:a", "ws:b"]


def test_legacy_full_replacement_is_rejected_when_folder_exists(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))
    before = webui_sidebar_state_path().read_bytes()

    # A legacy version-1 client trims the folder to four and drops the mode.
    # The explicit stale replacement must be rejected (not silently discarded),
    # and the durable file must remain byte-identical.
    legacy = {
        "workbench": {
            "version": 1,
            "tabs": {
                "folder:design": {"explicit": True, "paneKeys": keys[:4]},
            },
        },
        "view": {"density": "comfortable", "show_archived": False, "sort": "updated_desc"},
    }

    with pytest.raises(SidebarStateError, match="Topic Group workbench schema"):
        write_webui_sidebar_preferences(legacy)
    assert webui_sidebar_state_path().read_bytes() == before


def test_malformed_v2_workbench_is_rejected_not_cleared(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))
    before = webui_sidebar_state_path().read_bytes()

    # A version-2 payload whose tabs is not an object is malformed, not capable:
    # it must be rejected, never normalized to an empty workbench that clears
    # every group.
    malformed = {"workbench": {"version": 2, "tabs": [1, 2, 3]}}

    with pytest.raises(SidebarStateError, match="requires an object"):
        write_webui_sidebar_preferences(malformed)
    assert webui_sidebar_state_path().read_bytes() == before

    # The same malformed payload is also rejected on an empty store (no file).
    (tmp_path / "webui" / "sidebar-state.json").unlink()
    with pytest.raises(SidebarStateError, match="requires an object"):
        write_webui_sidebar_preferences(malformed)
    assert not webui_sidebar_state_path().is_file()


def test_oversize_folder_membership_is_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))
    before = webui_sidebar_state_path().read_bytes()

    # Membership beyond the storage limit must be rejected, not silently sliced.
    too_many = _folder_payload([f"websocket:{i}" for i in range(_MAX_LIST_ITEMS + 1)])

    with pytest.raises(SidebarStateError, match="too large"):
        write_webui_sidebar_preferences(too_many)
    assert webui_sidebar_state_path().read_bytes() == before
    assert read_webui_sidebar_state()["workbench"]["tabs"]["folder:design"]["paneKeys"] == keys


def test_oversize_group_count_is_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))
    before = webui_sidebar_state_path().read_bytes()

    tabs = {
        f"group:{i}": {"mode": "side-by-side", "explicit": True, "paneKeys": [f"ws:{i}"]}
        for i in range(_MAX_MAP_ITEMS + 1)
    }
    with pytest.raises(SidebarStateError, match="too many groups"):
        write_webui_sidebar_preferences({"workbench": {"version": 2, "tabs": tabs}})
    assert webui_sidebar_state_path().read_bytes() == before


def test_unhashable_mode_is_rejected_on_write_not_crash(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    # A list (unhashable) mode is not a valid version-2 mode. On the write
    # boundary it is rejected (never silently truncated to a four-pane
    # side-by-side group); on the permissive read/normalize path it reads as
    # side-by-side without crashing.
    payload = {
        "workbench": {
            "version": 2,
            "tabs": {
                "group:x": {
                    "mode": ["folder"],
                    "explicit": True,
                    "paneKeys": ["a", "b", "c", "d", "e", "f"],
                },
            },
        }
    }

    with pytest.raises(SidebarStateError, match="must declare"):
        write_webui_sidebar_preferences(payload)
    # The read/normalize path is safe with an unhashable mode and reads as
    # side-by-side (four-pane cap).
    assert normalize_webui_sidebar_state(payload)["workbench"]["tabs"]["group:x"]["paneKeys"] == [
        "a", "b", "c", "d",
    ]


def test_v2_side_by_side_oversize_from_saved_folder_is_rejected(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))
    before = webui_sidebar_state_path().read_bytes()

    # A version-2 side-by-side group presenting 20 members would be silently
    # truncated to four by normalization; the write boundary must reject it and
    # leave the saved folder byte-identical.
    side_by_side_oversize = {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:design": {
                    "mode": "side-by-side",
                    "explicit": True,
                    "paneKeys": keys,
                },
            },
        },
    }
    with pytest.raises(SidebarStateError, match="side-by-side group is limited"):
        write_webui_sidebar_preferences(side_by_side_oversize)
    assert webui_sidebar_state_path().read_bytes() == before
    assert read_webui_sidebar_state()["workbench"]["tabs"]["folder:design"]["paneKeys"] == keys


def test_v2_bad_mode_from_saved_folder_is_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))
    before = webui_sidebar_state_path().read_bytes()

    # A non-string mode ([]) is not a valid version-2 mode and, left to
    # normalization, would be read as side-by-side and truncated. Reject it.
    bad_mode = {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:design": {"mode": [], "explicit": True, "paneKeys": keys},
            },
        }
    }
    with pytest.raises(SidebarStateError, match="must declare"):
        write_webui_sidebar_preferences(bad_mode)
    assert webui_sidebar_state_path().read_bytes() == before
    assert read_webui_sidebar_state()["workbench"]["tabs"]["folder:design"]["paneKeys"] == keys


def test_v2_non_string_member_is_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    write_webui_sidebar_state(_folder_payload(_twenty()))
    before = webui_sidebar_state_path().read_bytes()

    # A non-string member would be silently dropped by normalization; reject it.
    payload = {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:design": {
                    "mode": "folder",
                    "explicit": True,
                    "paneKeys": ["websocket:0", 1, "websocket:1"],
                },
            },
        }
    }
    with pytest.raises(SidebarStateError, match="topic id strings"):
        write_webui_sidebar_preferences(payload)
    assert webui_sidebar_state_path().read_bytes() == before


def test_v2_duplicate_ownership_is_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    write_webui_sidebar_state(_folder_payload(_twenty()))
    before = webui_sidebar_state_path().read_bytes()

    # The same topic in two groups would be silently dropped from one of them
    # by the first-wins normalization; reject it at the write boundary.
    payload = {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:x": {"mode": "folder", "explicit": True,
                             "paneKeys": ["ws:shared", "ws:a"]},
                "group:y": {"mode": "side-by-side", "explicit": True,
                            "paneKeys": ["ws:shared", "ws:b"]},
            },
        }
    }
    with pytest.raises(SidebarStateError, match="exactly one group"):
        write_webui_sidebar_preferences(payload)
    assert webui_sidebar_state_path().read_bytes() == before


def test_legacy_preference_update_preserves_folder_membership(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))

    # An unrelated preference change must not clobber the folder data.
    result = write_webui_sidebar_preferences({"view": {"density": "compact"}})

    assert result["view"]["density"] == "compact"
    assert result["workbench"]["tabs"]["folder:design"]["mode"] == "folder"
    assert result["workbench"]["tabs"]["folder:design"]["paneKeys"] == keys
    stored = json.loads(webui_sidebar_state_path().read_text(encoding="utf-8"))
    assert stored["workbench"]["tabs"]["folder:design"]["paneKeys"] == keys
    assert stored["workbench"]["tabs"]["folder:design"]["mode"] == "folder"


def test_unrelated_update_without_workbench_preserves_folder(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))

    # No workbench key at all: normalize would default it to an empty v1 group.
    result = write_webui_sidebar_preferences({"pinned_keys": ["ws:pinned"]})

    assert result["pinned_keys"] == ["ws:pinned"]
    assert result["workbench"]["tabs"]["folder:design"]["paneKeys"] == keys
    assert result["workbench"]["tabs"]["folder:design"]["mode"] == "folder"


def test_capable_client_can_update_folder_store(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))

    # A capable (version-2) client is trusted: it may grow the folder to 21.
    new_keys = keys + ["websocket:new"]
    capable = {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:design": {"mode": "folder", "explicit": True, "paneKeys": new_keys},
            },
        },
        "view": {"density": "comfortable", "show_archived": False, "sort": "updated_desc"},
    }

    result = write_webui_sidebar_preferences(capable)

    assert result["workbench"]["tabs"]["folder:design"]["paneKeys"] == new_keys
    assert len(result["workbench"]["tabs"]["folder:design"]["paneKeys"]) == 21


def test_legacy_write_is_allowed_when_no_folder_exists(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    # A pure version-1 store has no capable content, so a legacy client may
    # legitimately rewrite it (its data is representable).
    write_webui_sidebar_state({
        "workbench": {
            "version": 1,
            "tabs": {
                "group:a": {"explicit": True, "paneKeys": ["ws:a", "ws:b"]},
            },
        }
    })

    result = write_webui_sidebar_preferences({
        "workbench": {
            "version": 1,
            "tabs": {
                "group:a": {"explicit": True, "paneKeys": ["ws:b", "ws:a"]},
            },
        }
    })

    assert result["workbench"]["version"] == 1
    assert result["workbench"]["tabs"]["group:a"]["paneKeys"] == ["ws:b", "ws:a"]


def test_failed_write_leaves_durable_state_unchanged(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    keys = _twenty()
    write_webui_sidebar_state(_folder_payload(keys))
    before = webui_sidebar_state_path().read_bytes()

    def boom(state):
        raise ValueError("disk full")

    monkeypatch.setattr(sidebar_state, "_persist_webui_sidebar_state", boom)
    with pytest.raises(ValueError, match="disk full"):
        write_webui_sidebar_preferences({"view": {"density": "compact"}})

    assert webui_sidebar_state_path().read_bytes() == before


def _capable_folder_payload(keys):
    return {
        "workbench": {
            "version": 2,
            "tabs": {
                "folder:design": {"mode": "folder", "explicit": True, "paneKeys": list(keys)},
            },
        },
        "view": {"density": "comfortable", "show_archived": False, "sort": "updated_desc"},
    }


def _stale_legacy_payload():
    return {
        "workbench": {
            "version": 1,
            "tabs": {},
        },
        "view": {"density": "comfortable", "show_archived": False, "sort": "updated_desc"},
    }


async def test_stale_legacy_rejection_uses_fresh_read_under_lock(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    manager = SessionManager(tmp_path)
    sidebar = WebUISidebarState(manager.state)
    keys = _twenty()
    try:
        await sidebar.write(_capable_folder_payload(keys))

        # A client holding a snapshot from before the folder existed tries to
        # write that stale version-1 workbench. The handler must re-read the
        # current durable state (not the stale snapshot) under the write lock
        # and reject the replacement.
        with pytest.raises(SidebarStateError):
            await sidebar.write(_stale_legacy_payload())

        final = await sidebar.read()
        assert final["workbench"]["tabs"]["folder:design"]["paneKeys"] == keys
    finally:
        await manager.state.aclose()


async def test_racing_folder_and_stale_legacy_writes_preserve_folder(
    tmp_path, monkeypatch,
) -> None:
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path)
    manager = SessionManager(tmp_path)
    sidebar = WebUISidebarState(manager.state)
    keys = _twenty()
    try:
        # The folder write (capable) and the stale legacy write race. Whichever
        # order the lock admits them, the folder must survive: either the stale
        # write is rejected (folder already saved) or it is overwritten by the
        # subsequent folder write.
        folder_result, stale_result = await asyncio.gather(
            sidebar.write(_capable_folder_payload(keys)),
            sidebar.write(_stale_legacy_payload()),
            return_exceptions=True,
        )
        # The capable folder write always succeeds; the stale legacy write either
        # succeeds (if it won the race and was overwritten) or is rejected.
        assert isinstance(folder_result, dict)
        assert isinstance(stale_result, (dict, SidebarStateError))

        final = await sidebar.read()
        assert final["workbench"]["tabs"]["folder:design"]["paneKeys"] == keys
    finally:
        await manager.state.aclose()
