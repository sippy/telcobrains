# Claude Code CLI provider

The **Claude CLI** provider runs the locally installed `claude` CLI as a bounded subprocess
for text completions. It is an **explicit, opt-in route**: it is selected only when a preset
names `provider: "claude_cli"` (or a `claude_cli/<model>` model reference). It never replaces the
normal Anthropic HTTP route, and it never falls back to the Anthropic HTTP API.

The CLI owns its **existing local login** (keychain or `~/.claude`). nanobot never reads, copies,
stores, or forwards credentials for this route, and no API key is used or required.

## What it supports today

Each call performs one **fresh, tool-free text completion** or one **native session resume**:

- One plain-text user message, sent to the CLI over **stdin**. On a fresh run, a trusted capability notice goes in the system prompt alongside any supplied system message. The system prompt is supplied from a `0600` temp file via `--system-prompt-file`; the file is removed after the run and its contents never appear on the command line.
- The Claude CLI agent prompt keeps workspace guidance and inline memory but omits Nanobot's general tool contract and skill catalog. Workspace guidance can inform the answer but does not grant tools. XML or code in a reply stays text; the connector does not interpret it as a request to run tools.
- No built-in CLI tools, no inherited MCP servers, no images. The only tool surface
  is the explicit opt-in [tool bridge](#tools-opt-in), off by default, with two mutually
  exclusive opt-in modes: the narrow exact allowlist (zero tools, or the workspace-only
  `read_file`), or the managed mode, which derives the surface from the active turn's own
  policy-filtered tool registry.
- The CLI is launched with a strict, isolated surface so it cannot inherit or act on the host's
  workspace, settings, hooks, skills, CLAUDE.md files, or custom agents (see [Isolation](#isolation)).
- The reply and token usage are read from the CLI's structured `stream-json` output.

**Multi-turn chat resumes the CLI's own session.** When the turn belongs to a conversation
(the explicit preset is selected on a normal chat), the first completion opens a native CLI
session (the CLI is allowed to persist it) and nanobot records that exact session id bound to
the owning conversation, workspace, CLI executable, model, and a one-way fingerprint of the
CLI's verified login. Every later turn resumes that exact session with `--resume` and sends
the current capability notice and the single new user message over stdin — never a transcript replay. Before each run the
CLI's login is re-attested through its own `auth status` output; if the attestation is
unavailable, unparseable, names no user (an org id alone does not identify a user), or
identifies a different account **or** organization than the recorded ones, the turn is refused
fail-closed before any prompt is sent. The attestation is a bounded pre-submit probe: if it
only *times out* (the completion was never started, so nothing can be duplicated or replayed),
it is retried exactly once with a fresh bound, and only a second stall — or any real
verification failure — fails the turn, with a message pointing at `claude auth status`. A resume
must confirm the exact recorded session id in
its result; a forked or unconfirmed id is denied and never re-recorded. A recorded session can
never be resumed by another conversation, another workspace, a moved CLI, or a different login
(account or organization): any mismatch is denied with a fixed message instead of falling back.

On resume the notice is sent with the current input because [Claude Code can retain the original system prompt](https://code.claude.com/docs/en/agent-sdk/modifying-system-prompts#change-the-prompt-of-an-existing-session). Existing chats can continue with the current notice, but old system instructions and earlier replies are not removed from native history. Start a new chat to get the revised system prompt without that old context, especially if an existing chat keeps producing tool-call text.

**WebUI Continue after a failed Claude turn** is user-initiated (never an automatic retry or fallback) and stays in the same visible chat without another user bubble. When the recorded native session can be proven synchronized it resumes as usual; when it cannot (for example an interrupted turn that left staged input behind) or no safe binding exists, Continue opens a fresh native session seeded from a bounded rendering of the saved conversation context — user and assistant text, with completed tool activity carried as recorded text only. The previous native session is never resumed, read, or replayed, and no completed tool call is re-executed. The continuation runs under the active turn's own tool surface (off, narrow, or managed) instead of forcing tools off. The existing binding, when present, still has to pass the conversation, workspace, CLI, model, and live login checks before either path; any mismatch is refused fail-closed and nothing is seeded. Only a successful result that confirms the new session ID replaces that binding, and a failed continuation keeps the previous binding and re-offers the manual choice. Reloading or sending an ordinary message does not trigger this continuation.

**Switching an existing chat onto this route seeds its first turn.** When a conversation that already has history (for example one previously used with another model, or another Claude CLI model whose recorded session cannot be resumed by this one) sends its first ordinary message with this preset, the CLI cannot receive the transcript. Instead of refusing, that first turn opens a fresh native session seeded from the same bounded rendering of the saved conversation context a manual Continue uses — user and assistant text, with completed tool activity carried as recorded text only, newest context kept within the bound and earlier overflow marked as omitted. It runs under the active turn's own tool surface (off, narrow, or managed), requires the turn to be authorized to the same conversation and workspace, and re-attests the CLI login exactly like any turn on this route. Only a successful result that confirms the new session ID records the binding; every later turn resumes that session as usual. Stateless one-shots (no conversation context) and calls that cannot prove the conversation/workspace scope still refuse a prior conversation fail-closed.

A stateless one-shot transport is still available for calls with no conversation context
(auxiliary, context-free completions): those run with `--no-session-persistence`, never record
or resume a session, and never require a login attestation.

Requests outside those shapes are **refused** (fail closed) rather than silently dropped or
replayed: tools, a `tool_choice`, images, a prior conversation on a stateless or unscoped call,
or a resume carrying more or fewer than exactly one new user message. If you need any
of those, use a regular provider instead.

## Tools (opt-in)

Tools are **off by default**: the route is a strictly tool-free text completion surface unless
you explicitly opt in. There are two mutually exclusive opt-in modes; setting both is a
configuration error (rejected at load time, and the provider wiring refuses it before a
provider exists).

### Narrow mode: exact allowlist

The opt-in is an **exact production allowlist**: zero tools, or the
workspace-only `read_file`. Any other name is a configuration error
(`providers.claude_cli.tools` rejects it at load time, and the provider wiring
refuses it before a provider exists). Legacy configs that still list the
retired `current_time` are normalized at load time: the retired name is
dropped, nothing replaces it, and no permission is broadened. To give the CLI
workspace read access:

```json
{
  "providers": {
    "claude_cli": {
      "command": "claude",
      "tools": ["read_file"]
    }
  }
}
```

### Managed mode: the turn's own tool surface

`managedTools: true` derives the CLI's tool surface from the **active turn's own
policy-filtered tool registry** — the same registry the agent runner serves to other models —
and exposes it in full. The registry is the single source of truth: there is no second tool
list, no built-in-name allowlist, and no family classification. It is the turn's own policy, not a separate broader permission path —
no workspace-restriction or sandbox prerequisite is added beyond what the same turn grants
its ordinary tools:

- Every call dispatches through the turn's shared tool dispatch boundary with the turn's
  request context and workspace scope bound, so each tool's own workspace, exec, URL, and
  messaging policies apply exactly as in an ordinary Nanobot turn. A denial is final — it
  never authorizes an alternate path, and nothing is pre-authorized outside the turn.
- A registered tool is excluded only when it cannot be represented over the turn's MCP tool
  endpoint: a tool name that is not a valid MCP tool name (letters, digits, `-` or `_`, up to
  64 characters), or a parameter schema that is not a JSON schema object. These are transport
  incompatibilities, not policy decisions — no tool identity, family, or name prefix is
  treated specially. Each exclusion is reported fail-closed with the exact reason, and the
  turn's capability notice names every one.
- The surface is a **fixed snapshot** taken at turn start; policy changes between turns never
  affect an open turn, and a later turn derives its own fresh surface. When the turn ends
  (success, failure, or cancellation) the token is revoked, in-flight calls are cancelled, and
  the server is shut down, so a stale token can never act.

```json
{
  "providers": {
    "claude_cli": {
      "command": "claude",
      "managedTools": true
    }
  }
}
```

**WebUI control.** Settings → Models → Providers → Claude CLI shows the effective tool mode (off, narrow, or managed) and the managed opt-in as a toggle. Enabling it asks for confirmation first, explaining that managed turns use the active turn's own tool surface — where the existing Nanobot policy permits, that can include supported file writes and shell command execution — while native Claude Code tools stay disabled. Enabling atomically replaces `tools` with an empty list so the mutually exclusive fields stay consistent; disabling clears only `managedTools` and leaves `tools` untouched, so a WebUI save can never broaden the route's tool access. The narrow allowlist itself is config-file-managed: off keeps the route tool-free, and the WebUI offers no input for it. No key or base is ever shown or written for this route.

The `read_file` opt-in requires an effectively restricted workspace on the turn; a working directory alone is not a restriction. The connector does not enable workspace restriction for you. When an opted-in turn passes this check, it serves the CLI one loopback MCP endpoint
(`127.0.0.1`, ephemeral port) that is alive for exactly that turn:

- The tool surface is a **fixed snapshot** taken at turn start: a tool is exposed only when it
  is opted in by exact name **and** registered for the active turn. Unknown or non-allowed
  names are refused with a fixed message that names no available tool.
- `read_file` is exposed only when the turn's registered `read_file` is positively proven to
  carry the required scope: it must be the built-in, workspace-scoped read tool (the shared
  scoped-filesystem abstraction in `nanobot/execution/files.py`), and the turn's immutable
  request context must prove the turn's workspace. A same-named custom or replacement tool,
  a disabled tool, or a turn that cannot prove its workspace is refused fail-closed
  (`bridge_unavailable`) before any endpoint is opened.
- Every request to the endpoint must carry the turn's one-time bearer token (missing, wrong,
  or stale tokens get 401). When the turn ends — success, failure, or cancellation — the token
  is revoked, in-flight calls are cancelled, and the server is shut down.
- Every call dispatches through the turn's own tool registry (parameter validation, execution,
  shared error handling) with the turn's own request context and workspace scope, so the
  tool's own workspace policy applies exactly as in a normal turn: reads resolve against the
  turn's workspace from the trusted turn context (never from tool arguments), and absolute
  paths outside the workspace, relative traversal, and escaping symlinks are denied by the
  same scoped open that serves the read. No separate path pre-check, no raw registry calls,
  no separate shell, no permission bypass.
- Each call has a wall-clock bound (`toolTimeoutS`, default 60s) and a result-size bound
  (`maxToolResultBytes`, default 65536); the bridge never retries a call.
- While the bridge is handling a call (including several in flight concurrently), the
  turn's response-idle window is disarmed, and a fresh window starts when the last
  in-flight call returns: the CLI is blocked on nanobot's tool result, so that silence
  is not CLI idleness. A valid record that arrives while a call is still in flight does
  not restart the window — the settle of the last call does. The tool's own
  `toolTimeoutS` and the turn's tool budgets keep governing the call itself.
- Real tool activity is surfaced once per phase through the normal tool-event channel; nothing
  is synthesized or replayed.
- Tools are only authorized **inside an active Nanobot turn**: a stateless one-shot or
  auxiliary call carries no turn registry and is refused (`bridge_unavailable`) before any
  endpoint is opened.

The built-in CLI tool surface stays empty (`--tools ""`): the endpoint is the only tool source
the CLI can reach, and only `mcp__nanobot__*` is pre-authorized, so no foreign MCP tool or
built-in tool can be reached. The token-bearing endpoint config is written to a `0600` temp
file that the CLI receives as `--mcp-config <file>` (never on the command line) and is removed
after the turn.

## Setup

1. Install Claude Code and sign it in on this host. Verify it works on its own. Note that
   `--output-format stream-json` requires `--verbose`:

   ```bash
   claude auth status
   echo "hello" | claude -p --output-format stream-json --verbose --model claude-sonnet-4-5
   ```

2. Add the provider block and a preset. In **Settings → Models → New preset**, or in
   `config.json`:

   ```json
   {
     "providers": {
       "claude_cli": {
         "command": "claude",
         "timeoutS": 120,
         "maxOutputBytes": 8388608
       }
     },
     "modelPresets": {
       "claude-cli": {
         "model": "claude_cli/claude-sonnet-4-5-20250929",
         "provider": "claude_cli"
       }
     }
   }
   ```

3. Select that preset (pin `provider: "claude_cli"` explicitly).

### Configuration keys

| Key | Default | Meaning |
|---|---|---|
| `providers.claude_cli.command` | `"claude"` | The `claude` command, or a full path if the gateway's `PATH` does not include the install directory (for example `~/.local/bin`). |
| `providers.claude_cli.timeoutS` | `120` | Response-idle bound (seconds). While nanobot waits on the CLI — for the first response, for subsequent valid `stream-json` records, or for the process to exit after the stream closes — the CLI must produce valid protocol output within this window, and each valid record starts a fresh window. stderr and malformed noise on the stream never count. While nanobot itself is handling a bridged tool call the window is disarmed (the call is governed by `toolTimeoutS` and the tool's own budgets), and a fresh window starts when the last in-flight call returns. The process and its descendants are cleaned up when the bound is exceeded. |
| `providers.claude_cli.maxOutputBytes` | `8388608` | Bound on the CLI stream. Larger output stops the run and reports an `output_limit` error. |
| `providers.claude_cli.tools` | `[]` | Narrow-mode exact tool allowlist (see [Tools (opt-in)](#tools-opt-in)): empty keeps the route tool-free; the only allowed entry is `read_file` (workspace-only). Legacy configs that still list the retired `current_time` are normalized at load time (the name is dropped; nothing replaces it). Any other name is a configuration error. Mutually exclusive with `managedTools`. |
| `providers.claude_cli.managedTools` | `false` | Managed-mode opt-in (see [Managed mode](#managed-mode-the-turns-own-tool-surface)): the turn's own policy-filtered tool surface, exposed in full from the turn's registry; only tools that cannot be represented over the turn's MCP endpoint are excluded and reported. Mutually exclusive with `tools`. Toggleable in the WebUI; enabling it clears `tools`, and disabling it never re-adds narrow tools. |
| `providers.claude_cli.toolTimeoutS` | `60` | Wall-clock bound for one tool call through the bridge. |
| `providers.claude_cli.maxToolResultBytes` | `65536` | Bound on a single tool result forwarded to the CLI. |

`apiKey`/`apiBase` are accepted for schema compatibility but are ignored: this route uses no
HTTP credentials. There is deliberately no way to inject extra environment into the CLI
process — the environment scrub is authoritative, so a gateway credential can never be
forwarded to the CLI.

### Finding the CLI when the service PATH omits it

If the gateway service does not have `~/.local/bin` (or wherever `claude` is installed) on its
`PATH`, set `providers.claude_cli.command` to the **full path** of the executable, e.g.
`"command": "/home/you/.local/bin/claude"`. A bare `claude` is also searched in
`~/.local/bin` and `~/.claude/local/bin` before the ambient `PATH`.

## How it works

For each completion nanobot starts one `claude` process with print mode and a structured stream:

- The prompt is written to **stdin** (no prompt in the command line, so it never appears in
  process listings or shell history).
- The CLI streams `stream-json` records to **stdout**. The terminal `result` record is the single
  source of truth for the reply text and the turn's aggregate token usage (input/output/cache), so
  the reply is never duplicated. The context meter is sourced separately from the latest individual
  model call — the last `assistant` record's usage — because a multi-call turn's aggregate input
  sums every call's input and can exceed the context window; when the latest call carries no
  usable usage the turn publishes an unknown context instead of the misleading aggregate.
- **stderr** is captured only as bounded diagnostics for internal classification. It is never
  returned to the chat reply and no raw CLI output or error text is ever forwarded: on failure
  the caller receives only a fixed diagnostic message (see [Errors](#errors)).

The run is bounded by the **response-idle window** (`timeoutS`) and the output-size bound.
While nanobot waits on the CLI, the CLI must keep producing valid `stream-json` records: the
first response, every subsequent record, and the process exit after the stream closes are each
bounded by a fresh window of `timeoutS`. This is a response-idle bound, not an aggregate
turn deadline — a long turn stays alive as long as the CLI keeps producing valid output
within the window. Silence while nanobot itself is handling a bridged tool call is not CLI
idleness: the window is disarmed while at least one call is in flight (the call is governed by
`toolTimeoutS` and the tool's own budgets) and a fresh window starts when the last in-flight
call returns. The process tree (including any descendants) is cleaned up on every exit path,
including cancellation.

## Isolation

The subprocess is launched with a strict, isolated surface:

| Flag | Effect |
|---|---|
| `--tools ""` | Disable every built-in tool (strict empty tool surface). |
| `--disallowedTools "mcp__*"` | Deny any MCP tool by name as a second guard. |
| `--strict-mcp-config` + `--mcp-config '{"mcpServers":{}}'` | Only the (empty) supplied MCP config is honored; no inherited MCP servers. |
| `--safe-mode` | Disable CLAUDE.md, skills, plugins, hooks, custom commands/agents, and workflows. |
| `--setting-sources ""` | Load no user/project/local settings files. |
| `--permission-mode default` | Never bypass permission checks. |
| `--no-session-persistence` | Do not write a resumable session to disk. |

When tools are opted in, the strict empty MCP surface is replaced by the turn-local bridge
config: `--strict-mcp-config --mcp-config <0600 temp file>` (the file is the only form
accepted — it carries the turn's bearer token) plus `--allowedTools mcp__nanobot__*`, so the
per-turn loopback bridge is the only MCP server and only its tools are pre-authorized. Tool-enabled turns require Claude Code 2.1.248 or later and use `--restricted` instead of `--safe-mode`, which disables even explicitly configured MCP servers. Restricted mode ignores user/project/local settings; administrator-managed policy still applies. Nanobot also sets `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1` to suppress CLAUDE.md discovery.

When the request carries a trusted system message, `--system-prompt-file <tmpfile>` is
appended: the prompt text is written to a `0600` temp file (never to the command line) and
the file is removed after the run regardless of outcome.

The environment is also scrubbed: the gateway process's Anthropic provider-routing and credential
variables (`ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`, `CLAUDE_CODE_OAUTH_TOKEN`, and related) are
removed so they cannot steer the CLI toward a different provider, endpoint, or token source. The
CLI resolves its **own** local login.

## Errors

| `error_kind` | Meaning |
|---|---|
| `missing_cli` | The `claude` executable could not be found. Install Claude Code or set `command` to its full path. |
| `auth` | The CLI reported it is not authenticated. Sign in on the host with `claude auth login`. |
| `timeout` | The CLI produced no valid protocol output within `timeoutS` while nanobot was waiting on it (including before any first response, or before the process exited after the stream closed). The process and its descendants were cleaned up. |
| `output_limit` | The CLI output exceeded `maxOutputBytes`. |
| `bridge_unavailable` | Tools are opted in (narrow or managed) but cannot be authorized for this call: no bridge exists in this runtime, the active turn does not carry a tool registry, the opted-in tool is not registered for the turn (for example, the file tools are disabled), or the turn's `read_file` is not the built-in workspace-scoped read tool bound to the turn's workspace. The turn was not started. |
| `bad_request` | The request was refused: tools, `tool_choice`, images, a prior conversation on a stateless or unscoped call (a prior conversation on an authorized same-chat/workspace first turn is seeded instead), or a message shape other than one optional system message plus one user message. |

## Limitations (not yet supported)

The following are intentionally out of scope for this tranche and are **refused**, not silently
handled: external MCP servers of your own (only the turn-local opt-in bridge exists), images,
and warm process reuse. These are planned as follow-on work; until then this route is a text
completion surface with an optional, explicitly opted-in tool bridge.

## Troubleshooting

- **"Claude CLI executable not found"**: set `providers.claude_cli.command` to the full path of
  `claude` (run `which claude` in an interactive shell).
- **"Claude CLI is not authenticated"**: complete the local sign-in (`claude auth login`) and
  confirm `claude auth status` works; nanobot does not manage this login.
- **"Claude CLI login could not be verified: the status check timed out"**: `claude auth status`
  was too slow to answer on this host (a cold keychain or runtime start can stall it). nanobot
  already retried the probe once before reporting this; run `claude auth status` manually once
  and retry the turn.
- **No reply, empty result**: some prompts end the turn with no text. This is reported as a
  completed empty turn, not an error.
