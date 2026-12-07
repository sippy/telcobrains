# SUPERTURN — async-compaction-20261125 / local / ST1 / g1

## 1. Task binding

| Field | Value |
|---|---|
| Task | `async-compaction-20261125` |
| Workspace | `local` |
| Stage | `ST1` (contract + test design; no feature code) |
| Worker | subagent g1 (native Nanobot, local-qwen-sglang, no fallback — route observed via native completion channel; no fallback observed) |
| Controller | @royi |
| Reporting | native Nanobot completion (this return) |
| Worktree | `/home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST1` |
| Repo | `/home/sobomax/projects/telcobrains` |
| Base (verified) | `540fe997cad9f37f6b4f877c38f68cc7d2ef5fcf` |
| Branch (verified) | `st/async-compaction-20261125/local/ST1` |
| Host (verified) | `Super-SIP-Server` |

## 2. Reproducible read-only / cheap checks (all executed on Super-SIP-Server)

Commands (re-run anywhere on the worktree):

```bash
# 2.1 host / identity
hostname                                            # -> Super-SIP-Server
git -C /home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST1 rev-parse HEAD
                                                    # -> 540fe997cad9f37f6b4f877c38f68cc7d2ef5fcf
git -C /home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST1 branch --show-current
                                                    # -> st/async-compaction-20261125/local/ST1
git -C <worktree> status --short                   # clean at GO

# 2.2 compaction implementation seams (grep anchors used to verify SPEC.md [V] refs)
grep -n "class AutoCompact" nanobot/agent/autocompact.py            # 27
grep -n "class CompactorConfig" nanobot/config/schema.py            # 102
grep -n "session_ttl_minutes" nanobot/config/schema.py | head -1    # 238
grep -n "def commit_summary" nanobot/session/state.py               # 832
grep -n "def schedule_background" nanobot/agent/loop.py             # 1888
grep -n "def plan_idle_compaction" nanobot/agent/memory.py          # 1555
grep -n "def compact_idle_session" nanobot/agent/memory.py          # 1815
grep -n "def _compact_request_history" nanobot/agent/context_governance.py  # 929
grep -n "def encode_context_compaction" nanobot/webui/outbound_wire.py      # 249
grep -n "RUNTIME_CONFIG_PATHS" nanobot/webui/settings_runtime.py   # 19 (compactor leaves 27-29)
grep -n "CompactionReason" nanobot/events.py                       # 59
ls nanobot/webui/background.py                                     # background IMAGE module, unrelated

# 2.3 existing test baselines
ls tests/agent/test_autocompact_unit.py tests/agent/test_auto_compact.py \
   tests/agent/test_compaction_serialization.py tests/command/test_compact_command.py
```

Results at GO: all anchors matched as cited in `SPEC.md` (no line drift found in the
files inspected: autocompact.py, memory.py, loop.py, context_governance.py, state.py,
events.py, config/schema.py, settings_runtime.py, outbound_wire.py, transcript.py,
transcript_replay.py, builtin.py, sdk/clients.py, providers/compaction.py,
session/summary.py).

## 3. Deliverables (evidence only; no feature code)

- `SPEC.md` — implementation-ready async-compaction contract: soft vs hard triggers,
  immutable committed snapshot/identity, one pending job per session + bounded global
  concurrency, queue/publication ownership, stale-result guards (append preserved;
  reset/replacement/competing compaction rejected), cancellation/shutdown/fallback/
  failure, safe next-turn application, unchanged manual/dry-run, separate authorized
  local compactor, latency/overlap pilot metrics, WebUI Background-compaction toggle
  (default Off) with Off behavior and lifecycle/status/reconnect contract, exact code
  seams, verified-vs-proposed separation.
- `TEST-DESIGN.md` — deterministic acceptance test design (A–J suites, coverage map to
  SPEC sections; no real LLM, no wall-clock waits).
- `SUPERTURN.md` — this record.

## 4. Ownership, scratch & cleanup

- **Written**: only the 3 files under `evidence/async-compaction-20261125/local/ST1/`
  (≈45 KB total) and their git objects. No other files, configs, or runtime state touched.
- **Scratch**: none created beyond the evidence files (no tmp dirs, no caches).
- **Shared `.venv`** (`/home/sobomax/projects/telcobrains/.venv`): read-only reuse only;
  no installs, no package changes, no venv writes.
- **Memory budget**: overall cap 3221225472 B, temporary extra 536870912 B between
  cleanups — respected (all work was small-file reads/writes; no large allocations;
  peak well under budget). Base cap restored at cleanup.
- **Bounds honored**: no pushes, no deployment, no jobs/descendants spawned, no other
  hosts, no cloud, no scheduler, no live setting changes, no ST2 work started.

## 5. Unresolved design decisions (for controller/ST2)

1. **Soft-threshold definition** — token-ratio arm: default 80% of input budget vs.
   absolute tokens; whether the TTL arm should be disabled when the token arm is on.
2. **Concurrency defaults** — `max_background_compactions` default (proposed 2) and
   queue cap (proposed 8); per-session vs per-process semantics.
3. **Provider-state guard (§5.5)** — today's `commit_summary` clears `provider_state`
   unconditionally; the proposed reject-on-live-provider-state is a behavior change.
   Decision: reject vs. clear-and-continue, and whether Responses-API resumable state
   needs its own rule.
4. **Wire `mode` field** — name/enum (proposed `background|idle|manual|turn|
   provider_native`) and whether legacy clients require back-compat shims beyond
   "omit when absent".
5. **Status surface** — dedicated endpoint vs. extending an existing WebUI status
   route; whether queued jobs expose a cancel action in the UI (proposal: read-only).
6. **Retry policy** — default `background_retry=1`; whether retries are eligible for
   staged compaction timeouts at all.
7. **Pilot gate numbers** — SPEC §10 thresholds (2× dry-run median, 250 ms p95, 5%
   stale rate) are advisory placeholders; need data-driven calibration in ST2+.
8. **Config leaf naming** — `background_enabled` vs. `background` under
   `CompactorConfig`; alias conventions (`backgroundEnabled`) to confirm against the
   settings-contract lint.
9. **`"background"` reason value** — adding to the closed `CompactionReason` union
   requires client projection updates (transcript.py allow-list); confirm no third-party
   consumers rely on the closed set.
10. **Turn-wait bound** — whether a turn should wait on a pending background job
    indefinitely (current lock semantics) or have a bounded wait with fallback to
    uncompacted history.

## 6. Status

ST1 complete pending controller review. Final commit hash reported via native
Nanobot completion. No further action until GO.
