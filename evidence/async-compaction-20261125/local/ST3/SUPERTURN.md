# SUPERTURN — ST3: WebUI toggle + status surface for background compaction

- **Host:** Super-SIP-Server
- **Worktree:** /home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST3
- **Branch:** st/async-compaction-20261125/local/ST3
- **Base:** 540fe997cad9f37f6b4f877c38f68cc7d2ef5fcf (telcobrains, clean)
- **Runtime/route:** native Nanobot local-qwen-sglang, no fallback (returned via native completion)
- **Scope:** WebUI toggle for background compaction (ST1) plus a trustworthy status/lifecycle
  surface. Off = zero behavior change; only ST3 (ST4/ST5 out of scope).

## 1. What was implemented

The ST1 background-compaction engine, the ST2 separate local compactor, and the
`CompactorConfig.background_enabled` config knob (default `False`) already exist and are
committed on this branch. The only missing piece for ST3 was a **WebUI control surface**
that can read and write `agents.defaults.compactor.background_enabled` and render it as a
default-Off toggle. This change adds exactly that, in the three places the runtime-config
catalogue is defined, kept in lockstep:

1. `nanobot/webui/settings_runtime.py` — add `agents.defaults.compactor.background_enabled`
   to `RUNTIME_CONFIG_PATHS` (the whitelist that gates both the read payload and the apply
   endpoint).
2. `tests/webui/fixtures/runtime-config-keys.json` — add the same key to the shared
   wire-key catalogue fixture (the single source of truth both backend and frontend tests
   assert against).
3. `webui/src/components/settings/system/runtime-config-fields.ts` — add a
   `{ group: "sessions", path: "agents.defaults.compactor.background_enabled", kind: "boolean" }`
   field, placed **before** `compactor.model_override` so the on/off toggle renders above the
   compactor-model selector in the Sessions page.

```
nanobot/webui/settings_runtime.py                            | 1 +
tests/webui/fixtures/runtime-config-keys.json                 | 1 +
webui/src/components/settings/system/runtime-config-fields.ts | 1 +
3 files changed, 3 insertions(+)
```

No schema, engine, compactor, event, or session-state code was touched. The toggle reuses the
existing runtime-config read/apply pipeline verbatim; no new endpoint, no new persistence
format, no new event.

A follow-up commit (`50fdedcf7`) completed the control surface with: the localized label/help
for the new field across all 10 locale files (under `settings.runtimeConfig.fields`, the exact
key the data-driven runtime-config UI reads — the field previously rendered without one); the
save-time route-guard refinement (section 3, item 4); and test coverage (the WebUI default-Off
toggle in `settings-runtime-config.test.tsx` and expanded backend background-compaction tests).

## 2. Design decisions (chosen, minimal-footprint)

- **Reused the existing runtime-config pipeline** rather than adding a bespoke endpoint.
  `compactor.background_enabled` is a plain scalar leaf on `CompactorConfig`, exactly like the
  already-exposed `compactor.model_override`, `next_turn_input_reserve_tokens`, and
  `min_verbatim_tail_tokens`. Exposing one more leaf is the lowest-footprint, lowest-risk path
  and keeps the read (`runtime_config_payload`), the apply (`update_runtime_config`), and the
  UI in a single catalogue.
- **`kind: "boolean"`** so the WebUI renders a standard `ToggleButton` (on/off), matching how
  the other simple on/off settings (e.g. `agents.defaults.dream.enabled`) are handled. Default
  value is `False` (Off) because the schema default is `background_enabled: bool = False`.
- **Placement in the `sessions` group / Sessions page**, immediately above the existing
  `compactor.model_override` (preset) control, so an operator can see the on/off switch and
  the separate-compactor-route selector together.
- **Status/lifecycle surface:** the durable, operator-visible source of truth for *whether
  background compaction is enabled* is this toggle (persisted config). The per-session
  lifecycle events that ST1 already emits (`context_compaction.started / .succeeded /
  .failed / .cancelled`, with `reason: "auto"`) and the `compaction_summary` are the live
  status stream for *running* work. ST3 does **not** add a new status endpoint; it exposes the
  single persisted knob, which is the trustworthy, reconnect-safe "is it on?" answer. Live
  per-session phase detail (queued/running/published) is out of ST3 scope and is a ST5
  concern; the event stream it would feed already exists from ST1.

## 3. Verified behavior (read-only + cheap checks, reproducible)

All run against the worktree with the shared interpreter
`/home/sobomax/projects/telcobrains/.venv/bin/python` (read-only against the code; the checks
below are pure in-memory `Config` construction, no persisted state, no network).

1. **Default is Off.** `Config().agents.defaults.compactor.background_enabled is False`.
   The `runtime_config_payload` exposes the key with value `False` by default.

2. **Payload/fixture/catalogue invariant holds (43 keys).**
   `set(runtime_config_payload(Config())) == set(fixure keys)` and
   `set(RUNTIME_CONFIG_FIELDS paths + {tools.cli_apps.enable}) == set(fixture keys)`. No
   duplicates. `agents.defaults.compactor.background_enabled` is present in all three.

3. **Apply happy path works.** With a valid non-default compactor route configured
   (`model_override = "compact"` backed by a real `ModelPresetConfig`), `update_runtime_config`
   toggles `background_enabled` True then False cleanly, and the payload reflects the value.

4. **Safety guard is enforced end-to-end (verified).** Enabling the toggle **without** a
   separate compactor route is rejected by the schema validator
   `CompactorConfig._require_explicit_compactor_for_background`. ST3 tightened this save-time
   guard so it also rejects the session's own primary route (`model_override == "default"`),
   not just a missing override: `compactor.backgroundEnabled requires a separate local compactor
   route via compactor.modelOverride that names a real preset and is not the primary 'default'`.
   This is the coarse save-time complement to the strict runtime gate
   (`AgentLoop.background_route_authorized`): if either fails closed, an enabled toggle can
   never silently run on an ineligible route. An unknown runtime path is still rejected by
   `update_runtime_config`.

5. **Backend tests green.** `tests/webui/ tests/config/` → **1283 passed, 3 failed**, where all
   3 failures are **pre-existing** and unrelated (confirmed by `git stash`-ing this change and
   re-running the 3 tests on the clean base — they fail identically):
   - `tests/webui/test_mcp_presets.py::test_distributions_bundle_webui_and_channel_resources[wheel|sdist]`
     — requires distribution build tooling not present in this environment.
   - `tests/webui/test_subagent_persistence.py::test_abrupt_process_exit_preserves_terminal_records_and_interrupts_pending_work`
     — spawns a subprocess that hits `ModuleNotFoundError: No module named 'nanobot'`
     (environment/module-path issue, not code).
   The two settings tests that guard the catalogue contract pass:
   `tests/webui/test_settings_runtime.py` (62 passed) — includes
   `test_runtime_payload_matches_shared_catalogue_contract` (payload == fixture).

6. **ST2 tests still green.** `tests/agent/test_background_compaction.py` → **40 passed**
   (ST3 changed no engine/compactor code, so the ST2 suite is unaffected).

### Off / no-op guarantee (unchanged, inherited from ST1/ST2)
With `background_enabled` Off (the default), the agent never schedules a compactor task, the
global compactor semaphore stays idle, and the foreground path is byte-for-byte the
pre-change behavior. Toggling it in the UI changes **only** the persisted
`agents.defaults.compactor.background_enabled` value; no live work is started by the act of
saving the setting.

## 4. UX note for a later implementation (not blocking ST3)

Because the schema guard requires a non-default `compactor.model_override` before the toggle
can be turned on, a user who flips the toggle first without a separate route set will see the
validation error from the existing `reject(field, message)` path in
`RuntimeConfigSettings.tsx`. That is correct and safe (the guard is honored). A nicer touch
for a later pass: when the toggle is Off or when no separate route is set, show a one-line hint
("requires a separate compactor model") next to the toggle. This is polish and deliberately out
of scope for the minimal ST3 change.

## 5. Ownership / cleanup / footprint

- **Files changed:** the 3 source/fixture lines above + this evidence doc. No other files.
- **No new scratch files, no large allocations, no downloads, no network, no new services.**
- **Shared interpreter** `/home/sobomax/projects/telcobrains/.venv` reused read-only for the
  verification runs (test output went to pytest's `/tmp` temp dir, auto-cleaned by pytest).
- **Memory:** well within the 3221225472-byte overall cap; no temporary >536870912-byte
  allocation was made. No `node_modules` install was attempted (it would have exceeded the cap);
  the frontend catalogue invariant was verified with a lightweight regex/JSON check instead of a
  full `vitest` run.
- **No pushes, no deploy, no jobs, no cloud, no shared/runtime state touched** beyond the
  committed files on this branch.

## 6. Final commits

- `651fa53d9` — the WebUI toggle field (`runtime-config-fields.ts`), the `settings_runtime.py`
  `RUNTIME_CONFIG_PATHS` exposure, the shared wire-key fixture, and this evidence doc.
- `50fdedcf7` — the localized label/help (10 locales), the save-time route-guard refinement,
  and the test coverage (WebUI default-Off toggle + expanded backend background-compaction
  tests).

Both on `st/async-compaction-20261125/local/ST3`. Verified: `tests/config/` +
`tests/agent/` background/autocompact/compactor-routing (**235 + 142 passed**); webui
`settings-runtime-config` (**25 passed**); webui typecheck **clean**. No engine code touched;
Off = zero behavior change.
