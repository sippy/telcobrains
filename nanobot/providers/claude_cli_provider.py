"""Claude Code CLI backend.

Runs the locally installed ``claude`` CLI as a bounded, argv-only subprocess. The
CLI owns its existing local login; nanobot never reads, copies, stores, or forwards
credentials and never falls back to the Anthropic HTTP API for this route.

Two request shapes are supported. Built-in tools are always disabled (no
permission bypass); the only tool surface is, when explicitly opted in in the
provider configuration, a per-turn, localhost-authenticated MCP bridge that
serves a fixed snapshot of tools for the active Nanobot turn and dispatches
every call through the turn's own tool dispatch boundary. Two opt-in modes
exist, both refused for any other name and for a same-named custom tool that
is not the built-in implementation:

- **Narrow** (``tools``): an exact allowlist of zero tools, or the
  workspace-only ``read_file``.
- **Managed** (``managed_tools``): the turn's own policy-filtered tool
  surface — the same registry the agent runner serves to other models —
  exposed in full. The turn's registry is the single source of truth; only a
  registered tool that cannot be represented over the turn's MCP endpoint (an
  invalid MCP tool name, or a parameter schema that is not a JSON schema
  object) is excluded fail-closed and reported with the exact reason in the
  turn's capability notice.

- **Fresh completion** — one user prompt, optionally preceded by one trusted
  system prompt. With no provider context this is the stateless one-shot
  transport (no session is persisted or resumed). When the turn carries a
  conversation context, the fresh run opens a native CLI session and the
  returned response binds the recorded session state to the owning
  conversation, workspace, CLI, and a verified login identity.
- **Native session resume** — the exact recorded CLI session id is passed via
  ``--resume`` and the current capability notice accompanies the single new user
  message, never a transcript replay. The login's account *and* organization are re-verified and must match
  the recorded ones, and the run must confirm the exact recorded session id (a
  forked or unconfirmed id, a changed account or org, is refused fail-closed).
- **Recovery continuation** — an explicit user-initiated WebUI continuation of
  a failed turn, selected only when no safe native resume is available (no
  recorded binding, or the native session cannot be proven synchronized). A
  fresh native session is seeded with a bounded rendering of the saved
  conversation context; the previous native session is never resumed, read, or
  replayed, and completed tool activity is carried as recorded text only. The
  active turn's own tool surface (off, narrow, or managed) applies exactly as
  on any turn.
- **Seeded first turn** — the first turn on this route for a conversation that
  already has history (for example one switched in from another model, or from
  a different Claude CLI model whose recorded session cannot be resumed). The
  CLI can only receive a single prompt, so the turn opens a fresh native
  session seeded with the same bounded rendering of the saved conversation
  context a recovery continuation uses, and the confirmed session becomes the
  recorded binding. It is offered only to a turn authorized to the same
  conversation and workspace that already carries prior turns; stateless
  one-shots and any other refused shape stay refused fail-closed.

Any request outside those shapes is refused (fail closed). See
``docs/claude-cli.md`` for setup and capability limits.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from loguru import logger

from nanobot.agent.tools.context import current_request_context
from nanobot.execution.processes import ProcessTree, spawn_process_tree
from nanobot.llm_usage.types import LLMUsage
from nanobot.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderCallContext,
    ProviderConversationState,
    valid_reset_clock,
    valid_reset_timezone,
)
from nanobot.providers.claude_cli_bridge import (
    BRIDGE_SERVER_NAME,
    PRODUCTION_TOOL_ALLOWLIST,
    BridgeTurn,
    ToolBridge,
)
from nanobot.providers.claude_cli_tool_dispatch import ToolDispatch
from nanobot.providers.conversation_state import MODEL_ERROR_PLACEHOLDER
from nanobot.runtime_context import RUNTIME_CONTEXT_MESSAGE_META, detach_runtime_context
from nanobot.utils.cancellation import shield_and_drain
from nanobot.utils.prompt_templates import render_template

PROVIDER_NAME = "claude_cli"
MODEL_PREFIX = "claude_cli"

# Fail-closed refusals of the recorded state itself: the binding, login
# identity, or login verifiability no longer holds for this conversation, so
# the recorded state can never be resumed from it again and the session may
# drop it (an explicit recovery continuation keeps it to re-offer the manual
# choice).
_STATE_REFUSING_ERROR_KINDS = frozenset({
    "session_binding",
    "identity_changed",
    "identity_unverified",
})

SESSION_STATE_KIND = "claude_cli_session"
SESSION_STATE_VERSION = 1
_SESSION_STATE_KEYS = ("session_id", "nanobot_session", "workspace", "cli", "identity")

# User-identifying fields that ``claude auth status`` may report. A login is
# verified only when at least one of these carries a non-empty value that names a
# *user*: an auth method name, a config path, an opaque marker, an organization
# id, or an environment variable alone is not proof of which account owns the
# login. An org id in particular identifies the workspace, not the user.
_USER_IDENTITY_FIELDS = (
    "email",
    "accountId",
    "account_id",
    "userId",
    "user_id",
)

# Organization-identifying fields, bound separately from the user account so a
# same-user/different-org login (or a login that loses its org) is refused. An
# org id alone does not identify a user.
_ORG_IDENTITY_FIELDS = (
    "orgId",
    "organizationId",
    "organization_id",
    "orgUuid",
)

AUTH_MESSAGE = "Claude CLI is not authenticated on this host. Sign in with `claude auth login`."
IDENTITY_UNVERIFIED_MESSAGE = (
    "Claude CLI login could not be verified through the installed CLI; the completion was not started."
)
# The bounded status probe stalled on both attempts: the login is not known to
# be broken, only unverifiable while the CLI is slow to answer. Point at the
# concrete check the user can run, then offer the retry.
PREFLIGHT_TIMEOUT_MESSAGE = (
    "Claude CLI login could not be verified: the status check timed out before the "
    "completion could start. Run `claude auth status` in a terminal to check that it "
    "responds, then retry."
)
IDENTITY_CHANGED_MESSAGE = (
    "The Claude CLI login (account or organization) changed since this conversation started; "
    "the recorded session will not be resumed."
)
SESSION_INTERRUPTED_MESSAGE = (
    "The previous turn was interrupted, so this Claude CLI conversation can no longer be "
    "resumed. Start a new chat to continue."
)
# A newer input was sent on top of a pre-generation refusal's input, but the
# native session file cannot prove the refusal recorded that input: it cannot be
# dropped (the CLI may already hold it) or replayed (that would duplicate its
# native history), so the session cannot be resumed at all.
REJECTED_INPUT_UNVERIFIED_MESSAGE = (
    "The previous turn was refused before a response, and its input could not be verified "
    "against the Claude CLI session, so this conversation cannot be safely resumed. Start "
    "a new chat to continue."
)
USAGE_LIMIT_MESSAGE = (
    "Claude Code has reached the usage limit for your plan. Try again after the limit resets."
)
USAGE_LIMIT_RESET_MESSAGE = (
    "Claude Code has reached the usage limit for your plan. "
    "It resets at {reset_time} ({time_zone}). Try again after it resets."
)
RATE_LIMIT_MESSAGE = "Claude Code is temporarily rate-limiting requests. Try again in a few minutes."
# Stable structured code for the subscription/plan usage limit in the CLI's
# terminal result record (``api_error``).
_USAGE_LIMIT_API_ERROR = "usage_limit_reached"

# Provider error kinds that are provably refused *before* generation: the CLI's
# terminal result is an error, it carried no assistant output, and the known
# structured taxonomy names the upstream refusal. No tool work or partial answer
# can have happened for these, but the CLI may still have recorded the user
# input in its native session history.
_PRE_GENERATION_REJECTION_KINDS = frozenset({"usage_limit", "rate_limit"})

# The native session file layout the CLI is known to write: <home>/.claude/
# projects/<cwd with every non-alphanumeric replaced by "-">/<uuid>.jsonl, one
# JSON record per line.
_NATIVE_SESSION_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_MAX_TAIL_RECORDS = 16
_TAIL_SCAN_BYTES = 1 * 1024 * 1024
# The CLI reports the usage-limit reset as e.g. "resets 1pm (America/Vancouver)".
# Accept only that exact shape: a 12-hour clock (optional :mm) and an IANA zone
# name; both parts are validated before use.
_RESET_DETAILS_PATTERN = re.compile(
    r"resets (\d{1,2}(?::\d{2})?[ap]m) \(([A-Za-z_]+(?:/[A-Za-z_]+){0,2})\)"
)
SESSION_BINDING_MESSAGE = (
    "The recorded Claude CLI session does not match this conversation's scope; it will not be resumed."
)
SESSION_LOST_MESSAGE = (
    "The recorded Claude CLI session is no longer available; start a new conversation to continue."
)
SESSION_MISMATCH_MESSAGE = (
    "The CLI did not confirm the exact recorded session on resume; the result was not accepted."
)
BRIDGE_UNAVAILABLE_MESSAGE = (
    "Claude CLI tools are opted in, but no tool bridge is available in this runtime; "
    "the turn was not started. Tools on this route are disabled by default."
)
CONTINUATION_UNAVAILABLE_MESSAGE = (
    "The saved conversation context for this continuation was not available; the turn was not started."
)
# A recovery continuation that cannot resume the native session seeds a fresh
# session from a bounded rendering of the saved conversation context. The whole
# seed text and each saved tool result are bounded so the seed stays a prompt,
# not a transcript replay.
_SEED_MAX_BYTES = 48 * 1024
_SEED_TOOL_RESULT_MAX_BYTES = 8 * 1024
_SEED_TOOL_ARGS_MAX_BYTES = 256
_SEED_OMISSION_MARKER = "[Earlier conversation omitted for length]"
SEED_CONTEXT_HEADER = (
    "This is a fresh Claude Code session for a conversation whose previous native session "
    "cannot be resumed safely. The saved conversation context is rendered below; completed "
    "tool activity appears only as recorded text."
)
BRIDGE_TURN_UNAVAILABLE_MESSAGE = (
    "Claude CLI tools are opted in, but this call is not part of an active Nanobot turn, "
    "so no tools are authorized for it; the turn was not started. Tools on this route "
    "are only available inside agent turns and are disabled by default."
)

IDENTITY_TIMEOUT_S = 20.0
IDENTITY_MAX_BYTES = 64 * 1024

# Claude Code consults these environment variables before its local login state.
# Dropping them keeps a gateway process's Anthropic HTTP credentials and provider
# routing from steering the CLI toward a different provider, endpoint, or token
# source. The CLI's own local login (keychain / ``~/.claude``) is untouched.
CLAUDE_CREDENTIAL_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_API_KEY_OLD",
    "ANTHROPIC_API_TOKEN",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_OAUTH_TOKEN",
    "ANTHROPIC_UNIX_SOCKET",
    "CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR",
    "CLAUDE_CODE_OAUTH_REFRESH_TOKEN",
    "CLAUDE_CODE_OAUTH_SCOPES",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_VERTEX",
)

# Default response-idle bound (seconds): the CLI must produce valid protocol
# output within this window while nanobot waits on it.
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_LINE_BYTES = 1 * 1024 * 1024
MAX_STREAM_LINES = 10_000
DIAGNOSTIC_MAX_LINES = 200
# Chunk size for the re-evaluating stdout reads: while the response-idle window
# is disarmed for in-flight bridge tool calls the reads stay short (the call's
# own toolTimeoutS bounds the wait) instead of unbounded.
_READ_POLL_S = 5.0
# Fixed grace for the post-stream stderr drain at teardown: deliberately short
# and independent of the response-idle window, so a live-but-quiet CLI cannot
# hold any exit path (success, output limit, cancellation) open for up to
# timeoutS before the process tree is terminated. Buffered stderr is read
# immediately by the continuous drain, so the grace only covers a late flush
# before the kill.
_STDERR_DRAIN_GRACE_S = 2.0

_EMPTY_MCP_CONFIG = '{"mcpServers":{}}'
_DENY_MCP_TOOLS = "mcp__*"
# Standard system directories, used only as a PATH fallback when the gateway service
# environment provides no usable PATH at all.
_DEFAULT_CLI_PATH = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


class _StreamBoundError(Exception):
    """Raised when the CLI output exceeds a configured bound."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(kind)


# asyncio's StreamReader.readline() reports an over-limit line as a plain
# ValueError carrying one of these two exact messages (the reader compares the
# limit against the line without its trailing newline).
_READER_OVERRUN_MESSAGES = frozenset({
    "Separator is found, but chunk is longer than limit",
    "Separator is not found, and chunk exceed the limit",
})


def _is_reader_overrun(exc: BaseException) -> bool:
    """True when *exc* is the pipe reader's over-limit error for one line."""
    return isinstance(exc, ValueError) and str(exc) in _READER_OVERRUN_MESSAGES


class _DeadlineExceededError(Exception):
    """Raised when the completion exceeds its response-idle bound.

    The bound is not an aggregate wall-clock deadline for the whole turn: while
    nanobot waits on the CLI (for the first response, for subsequent valid
    protocol output, or for the process to exit after the stream closed), the
    CLI must produce valid protocol output within the window, and each valid
    record starts a fresh window. While nanobot itself is handling a bridged
    tool call the window is disarmed (the CLI is blocked on *our* result);
    the call is governed by the bridge's own ``toolTimeoutS`` and the tool's
    own budgets, and a fresh window starts when the last in-flight call
    settles.
    """


class _ResponseIdleWatchdog:
    """Turn-local response-idle bound for one CLI completion.

    ``arm()`` starts a fresh window of *timeout_s*; ``remaining()`` reports the
    time left on it, or ``inf`` while the window is disarmed. The window is
    disarmed while at least one bridged tool call is in flight (the CLI is
    legitimately blocked waiting for a tool result nanobot is handling, so its
    silence is not idle) and a fresh window starts when the last in-flight
    call settles. ``arm()`` is a no-op while any call is still in flight:
    valid output that arrives mid-call must not restart the window, and the
    settle of the last call is what (re)starts it.

    Thread-safe: the bridge reports tool-call activity from its dispatch
    threads, while the provider's event loop reads the window.
    """

    def __init__(self, timeout_s: float) -> None:
        self._timeout_s = max(1.0, float(timeout_s))
        self._lock = threading.Lock()
        self._active_tool_calls = 0
        self._deadline: float | None = None

    def arm(self) -> None:
        """Start a fresh response-idle window from now.

        A no-op while a bridged tool call is in flight: valid output that
        arrives (or is already buffered) while nanobot handles a call must not
        restart the window mid-call. The window is (re)started by
        ``tool_call_finished`` when the last in-flight call settles.
        """
        with self._lock:
            if self._active_tool_calls == 0:
                self._deadline = time.monotonic() + self._timeout_s

    def remaining(self) -> float:
        """Seconds left on the window; ``inf`` while disarmed."""
        with self._lock:
            if self._deadline is None:
                return math.inf
            return self._deadline - time.monotonic()

    def tool_call_started(self) -> None:
        """A bridged tool call started: disarm the window for the first one."""
        with self._lock:
            self._active_tool_calls += 1
            if self._active_tool_calls == 1:
                self._deadline = None

    def tool_call_finished(self) -> None:
        """A bridged tool call settled: a fresh window starts with the last one."""
        with self._lock:
            if self._active_tool_calls <= 0:
                return
            self._active_tool_calls -= 1
            if self._active_tool_calls == 0:
                self._deadline = time.monotonic() + self._timeout_s


def _wait_timeout(remaining: float) -> float | None:
    """Convert window time left into a ``wait_for`` timeout (None = unbounded)."""
    if remaining == math.inf:
        return None
    return max(0.0, remaining)


def _strip_model_prefix(model: str) -> str:
    """Return the model id the CLI accepts, dropping the provider prefix."""
    candidate = (model or "").strip()
    if not candidate:
        return ""
    if "/" in candidate:
        prefix, _, rest = candidate.partition("/")
        if prefix.lower() == MODEL_PREFIX:
            candidate = rest
    return candidate.strip()


def build_claude_cli_argv(
    command: str,
    model: str,
    system_prompt_file: str | None = None,
    *,
    persist_session: bool = False,
    resume_session_id: str | None = None,
    fresh_session_id: str | None = None,
    mcp_config_file: str | None = None,
) -> list[str]:
    """Build the strict, isolated, print-mode argv for one completion.

    The surface is intentionally empty and isolated:

    - ``--tools ""``        — disable every built-in tool (strict empty tool surface).
    - ``--disallowedTools mcp__*`` — deny any MCP tool by name as a second guard.
    - ``--strict-mcp-config`` + ``--mcp-config '{"mcpServers":{}}'`` — only the
      (empty) supplied MCP config is honored; no inherited MCP servers.
    - ``--safe-mode``       — disable inherited customizations and all MCP in tool-free mode.
    - ``--restricted``      — ignore user/project/local settings but allow the explicit
      MCP configuration in bridge mode; managed policy still applies.
    - ``--setting-sources ""`` — load no user/project/local settings files.
    - ``--permission-mode default`` — never bypass permission checks.
    - ``--no-session-persistence`` — do not write a resumable session to disk
      (stateless one-shot transport only; a session run must persist).

    If *system_prompt_file* is given, the trusted system prompt is supplied from
    that file via ``--system-prompt-file`` (the prompt text is never placed on the
    command line); the prompt itself is delivered separately over stdin. Never
    combined with a resume: a resumed session keeps its own system prompt.

    When *resume_session_id* is given the run resumes that exact native session
    and *persist_session* must also be set; a fresh session run sets only
    *persist_session* so the CLI records the session for later resume. A fresh
    run may also supply an explicit *fresh_session_id* to verify the new binding.

    When *mcp_config_file* is given (the opt-in tool bridge), the strict empty
    MCP surface is replaced by the turn-local bridge config read from that file:
    the only MCP server is the per-turn loopback bridge, and the built-in tool
    surface stays empty (``--tools ""``). The ``mcp__*`` deny guard is dropped for
    the bridge (it would block the bridge's own tools) and replaced by an
    explicit ``--allowedTools`` entry scoped to the bridge server, so no other
    tool — built-in or foreign MCP — can be pre-authorized. The file path is the
    only form accepted: the config carries the turn's bearer token and must not
    appear on the command line.
    """
    cli_model = _strip_model_prefix(model)
    if not cli_model:
        raise ValueError(f"Claude CLI model id must be non-empty (got {model!r})")
    if (resume_session_id is not None or fresh_session_id is not None) and not persist_session:
        raise ValueError("An explicit session id requires session persistence.")
    if resume_session_id is not None and fresh_session_id is not None:
        raise ValueError("A completion cannot both start and resume a session.")
    argv = [
        command,
        "-p",
        "--output-format",
        "stream-json",
        "--include-partial-messages",
        "--verbose",
        "--model",
        cli_model,
        "--tools",
        "",
    ]
    if mcp_config_file is None:
        argv += [
            "--disallowedTools",
            _DENY_MCP_TOOLS,
            "--strict-mcp-config",
            "--mcp-config",
            _EMPTY_MCP_CONFIG,
        ]
    else:
        # Only the turn-local bridge is the MCP server, and only its tools are
        # pre-authorized; every built-in tool remains disabled above.
        argv += [
            "--strict-mcp-config",
            "--mcp-config",
            mcp_config_file,
            "--allowedTools",
            f"mcp__{BRIDGE_SERVER_NAME}__*",
        ]
    argv += [
        "--safe-mode" if mcp_config_file is None else "--restricted",
        "--setting-sources",
        "",
        "--permission-mode",
        "default",
    ]
    if resume_session_id is not None:
        argv += ["--resume", resume_session_id]
    else:
        if fresh_session_id is not None:
            argv += ["--session-id", fresh_session_id]
        if system_prompt_file:
            argv += ["--system-prompt-file", system_prompt_file]
    if not persist_session:
        argv += ["--no-session-persistence"]
    return argv


def clean_claude_cli_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment for the CLI that preserves its local login.

    Provider-routing, credential, and telemetry overrides are removed so the CLI
    resolves its own existing local login. Disable CLAUDE.md discovery explicitly,
    including in bridge mode where safe mode cannot be used.
    """
    source = dict(base_env if base_env is not None else os.environ)
    for name in CLAUDE_CREDENTIAL_ENV_VARS:
        source.pop(name, None)
    source["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] = "1"
    return source


def resolve_claude_cli_command(command: str) -> str | None:
    """Resolve *command* to an absolute ``claude`` path, or None when not found.

    The gateway service PATH may omit the user's local install directory
    (e.g. ``~/.local/bin``), so a bare command is searched there too before
    falling back to the ambient PATH. A configured absolute path is used as-is.
    This only inspects the filesystem; it never spawns the CLI.
    """
    command = (command or "").strip()
    if not command:
        command = "claude"
    if os.path.isabs(command):
        if os.path.isfile(command) and os.access(command, os.X_OK):
            return command
        return None
    home = Path.home()
    user_local_dirs = (
        str(home / ".local" / "bin"),
        str(home / ".claude" / "local" / "bin"),
    )
    ambient_path = os.environ.get("PATH", "")
    candidates = list(user_local_dirs)
    if ambient_path:
        candidates.append(ambient_path)
    return shutil.which(command, path=os.pathsep.join(candidates))


def _build_cli_path(ambient: str | None, executable_dir: str) -> str:
    """Build a usable PATH for the CLI process.

    The gateway service environment may omit a PATH or the user's local install
    directory. The CLI (and its interpreter) still need a usable PATH, so the
    resolved executable's directory comes first, then the ambient PATH, and finally
    the standard system directories when nothing usable is set.
    """
    parts: list[str] = []
    if executable_dir:
        parts.append(executable_dir)
    if ambient:
        parts.append(ambient)
    if not ambient:
        parts.append(_DEFAULT_CLI_PATH)
    return os.pathsep.join(dict.fromkeys(parts))


class _ParsedStream:
    """Terminal state accumulated from a Claude Code stream-json run.

    The terminal ``result`` record is the single source of truth for the completion
    text; the assistant-message text is accumulated only as a fallback so the two
    are never concatenated (which would duplicate the reply). ``session_id``
    captures the native session id (init record first, terminal result as the
    authoritative confirmation). ``last_assistant_usage`` keeps the usage of the
    latest individual model call (each ``assistant`` record reports its own
    call), which — unlike the terminal result's aggregate of every internal
    call — is the turn's context measurement.
    """

    __slots__ = (
        "assistant_text",
        "result_record",
        "saw_result",
        "is_error",
        "result_text",
        "init_session_id",
        "result_session_id",
        "last_assistant_usage",
    )

    def __init__(self) -> None:
        self.assistant_text = ""
        self.result_record: dict[str, Any] | None = None
        self.saw_result = False
        self.is_error = False
        self.result_text: str | None = None
        self.init_session_id: str | None = None
        self.result_session_id: str | None = None
        # The usage of the latest assistant (individual model-call) record; it
        # is the turn's context measurement, unlike the terminal result's
        # aggregate of every internal call.
        self.last_assistant_usage: dict[str, Any] | None = None

    @property
    def session_id(self) -> str | None:
        return self.result_session_id or self.init_session_id

    def ingest(self, record: dict[str, Any]) -> None:
        record_type = record.get("type")
        if record_type == "assistant":
            message = record.get("message")
            if isinstance(message, dict):
                self._append_assistant_text(message.get("content"))
                # Only the latest assistant record reports the turn's current
                # context: a later record (a duplicate re-emission of the same
                # message, or a synthetic one) replaces the earlier
                # measurement, and an earlier call's count is stale after a
                # later call — the context can grow or shrink, e.g. after
                # compaction.
                self.last_assistant_usage = (
                    message["usage"] if isinstance(message.get("usage"), dict) else None
                )
        elif record_type == "result":
            self.saw_result = True
            self.result_record = record
            is_error = record.get("is_error")
            self.is_error = is_error if isinstance(is_error, bool) else False
            result = record.get("result")
            self.result_text = result if isinstance(result, str) else None
            if isinstance(record.get("session_id"), str) and record["session_id"]:
                self.result_session_id = record["session_id"]
        elif record_type == "system" and record.get("subtype") == "init":
            if isinstance(record.get("session_id"), str) and record["session_id"]:
                self.init_session_id = record["session_id"]

    def _append_assistant_text(self, content: Any) -> None:
        if not isinstance(content, list):
            return
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    self.assistant_text += text


def _usage_int(value: Any) -> int:
    """Return one raw usage count as a non-negative int, or 0 when unusable."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int) and value >= 0:
        return value
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return parsed if parsed >= 0 else 0


def _extract_usage(record: dict[str, Any]) -> LLMUsage | None:
    usage = record.get("usage")
    if not isinstance(usage, dict):
        return None

    input_tokens = _usage_int(usage.get("input_tokens"))
    output_tokens = _usage_int(usage.get("output_tokens"))
    cache_read = _usage_int(usage.get("cache_read_input_tokens"))
    cache_write = _usage_int(usage.get("cache_creation_input_tokens"))
    # The logical input total includes cache reads and writes.
    logical_input = input_tokens + cache_read + cache_write
    if logical_input == 0 and output_tokens == 0:
        return None
    return LLMUsage.reported(
        input_tokens=logical_input,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read or None,
        cache_write_tokens=cache_write or None,
    )


def _latest_call_context_tokens(usage: dict[str, Any] | None) -> int | None:
    """Return the logical input of the latest individual model call, or None.

    The terminal ``result`` record aggregates every internal model call of the
    turn, so its input total is not the size of the model's context: for a
    multi-call turn it sums each call's input and can exceed the context
    window, pegging the WebUI meter. Each ``assistant`` record instead reports
    its own call's usage, so the latest one's logical input — including cache
    reads and writes — is the turn's context. Only the *latest* assistant
    record is a reliable per-call measurement: an earlier call's count is not
    a measurement of the context after a later call (the context can grow or
    shrink, e.g. after compaction), and a missing or count-less usage (a
    record without usage, or a synthetic message) carries no measurement at
    all. In both cases None publishes an unknown context instead of a
    misleading sample.
    """
    if not isinstance(usage, dict):
        return None
    total = (
        _usage_int(usage.get("input_tokens"))
        + _usage_int(usage.get("cache_read_input_tokens"))
        + _usage_int(usage.get("cache_creation_input_tokens"))
    )
    return total if total > 0 else None


def _looks_like_session_loss(text: str) -> bool:
    """Detect the CLI reporting that a resumed session no longer exists."""
    blob = (text or "").lower()
    return (
        "no conversation found" in blob
        or "no session found" in blob
        or "conversation not found" in blob
        or "session not found" in blob
    )


def _parse_usage_limit_reset(text: str) -> tuple[str, str] | None:
    """Extract a clean ``(clock, IANA zone)`` pair from a usage-limit message.

    Only the bounded shape ``resets <12h clock> (<IANA zone>)`` is accepted and
    both parts are validated; anything else yields None so the caller falls
    back to the message without a time. The raw text is never returned.
    """
    match = _RESET_DETAILS_PATTERN.search(text or "")
    if match is None:
        return None
    clock, zone = match.group(1), match.group(2)
    if not valid_reset_clock(clock) or not valid_reset_timezone(zone):
        return None
    return clock, zone


def _classify_structured_api_error(
    record: dict[str, Any],
) -> tuple[str, str, dict[str, Any]] | None:
    """Map the CLI's structured result error fields to fixed public errors.

    Only known, stable values are interpreted: the subscription usage-limit
    code and a 429 status. Anything else returns None so the existing
    text-based classification applies. The extra fields carry clean display
    values only; no raw record values are forwarded.
    """
    api_error = record.get("api_error")
    if api_error == _USAGE_LIMIT_API_ERROR:
        details = _parse_usage_limit_reset(_result_status_text(record))
        if details is not None:
            message = USAGE_LIMIT_RESET_MESSAGE.format(reset_time=details[0], time_zone=details[1])
            return "usage_limit", message, {
                "reset_time": details[0],
                "reset_timezone": details[1],
            }
        return "usage_limit", USAGE_LIMIT_MESSAGE, {}
    status = record.get("api_error_status")
    if isinstance(status, int) and not isinstance(status, bool) and status == 429:
        return "rate_limit", RATE_LIMIT_MESSAGE, {"status_code": 429}
    return None


def _user_record_text(content: Any) -> str | None:
    """Return the text of a native-session user record, or None when its shape is unknown.

    Only the exact shapes the CLI is known to write are trusted: a plain
    string, or a content list of exactly one text block. Anything else (media,
    tool calls, unknown blocks) makes the record unverifiable.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if len(content) != 1 or not isinstance(content[0], dict):
            return None
        block = content[0]
        if block.get("type") != "text" or not isinstance(block.get("text"), str):
            return None
        return block["text"]
    return None


def _native_session_tail_records(
    session_id: str,
    expected_count: int,
    cwd: str,
    home: str,
) -> list[dict[str, Any]] | None:
    """Return the last *expected_count* records of a native session file, or None.

    Read-only evidence about the CLI's own history. Records are returned only
    when every tail line is a well-formed JSON object carrying a string record
    type; a missing or unreadable file, a truncated line, or any other shape
    yields None so the caller stays fail-closed.
    """
    if not _NATIVE_SESSION_UUID_RE.fullmatch(session_id or ""):
        return None
    if expected_count <= 0 or expected_count > _MAX_TAIL_RECORDS:
        return None
    if not cwd or not home:
        return None
    path = Path(home) / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", cwd) / f"{session_id}.jsonl"
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size == 0:
            return None
        with path.open("rb") as handle:
            if size <= _TAIL_SCAN_BYTES:
                data = handle.read()
            else:
                handle.seek(size - _TAIL_SCAN_BYTES)
                data = handle.read()
    except OSError:
        return None
    if len(data) == _TAIL_SCAN_BYTES and not data.startswith(b"{"):
        # The scan window starts mid-line; resync to the first complete line.
        newline = data.find(b"\n")
        if newline < 0:
            return None
        data = data[newline + 1 :]
    lines = [line for line in data.split(b"\n") if line.strip()]
    if len(lines) < expected_count:
        return None
    records: list[dict[str, Any]] = []
    for line in lines[-expected_count:]:
        if len(line) > MAX_LINE_BYTES:
            return None
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None
        if not isinstance(record, dict) or not isinstance(record.get("type"), str):
            return None
        records.append(record)
    return records


def _capability_notice(
    *,
    exposed_tools: tuple[str, ...] = (),
    excluded_tools: dict[str, str] | None = None,
    tool_descriptions: dict[str, str] | None = None,
) -> str:
    excluded = dict(excluded_tools or {})
    descriptions = dict(tool_descriptions or {})
    # The managed notice shape applies whenever the exposed surface is not one
    # of the narrow combinations (which the legacy branches describe exactly).
    managed = bool(excluded) or not set(exposed_tools) <= _NARROW_SURFACE_NAMES
    return render_template(
        "agent/claude_cli_capabilities.md",
        strip=True,
        managed=managed,
        managed_tools=[
            {
                "name": f"mcp__{BRIDGE_SERVER_NAME}__{name}",
                # The turn's registry is the source of truth for what each
                # exposed tool is: its own description, exactly as the runner
                # serves it to other models.
                "description": descriptions.get(name, "a Nanobot tool for this turn"),
            }
            for name in exposed_tools
        ],
        excluded_tools=[
            {"name": name, "reason": reason} for name, reason in sorted(excluded.items())
        ],
        read_file_tool=f"mcp__{BRIDGE_SERVER_NAME}__read_file" if "read_file" in exposed_tools else None,
    )


#: The surface names of the narrow mode: the legacy notice branches describe
#: exactly these combinations.
_NARROW_SURFACE_NAMES = frozenset({"read_file"})


def _resume_wire_prompt(
    prompt: str,
    *,
    exposed_tools: tuple[str, ...] = (),
    excluded_tools: dict[str, str] | None = None,
    tool_descriptions: dict[str, str] | None = None,
) -> str:
    # A native session can retain its initial system prompt. Send the current
    # capability notice with the new input, not as a replacement system flag.
    return (
        f"{_capability_notice(exposed_tools=exposed_tools, excluded_tools=excluded_tools, tool_descriptions=tool_descriptions)}"
        "\n\n---\n\nUser message:\n"
        f"{prompt}"
    )


#: The stable first line of the capability notice. The resume recovery check
#: uses it (plus the fixed user-message tail) to prove a native-session tail
#: is a notice-carrying wire prompt for any surface the route can present —
#: the narrow combinations exactly, and a managed surface, whose per-turn
#: tool set the current turn cannot predict.
_NOTICE_HEADER = "# Nanobot capability notice for this turn"


#: Every tool surface a supported Claude CLI turn can present in its wire
#: notice: the tool-free surface plus each non-empty combination of the
#: production allowlist. A recovery check must accept any of them, because the
#: current turn cannot know which surface a failed turn used.
BRIDGE_SURFACE_VARIANTS: tuple[tuple[str, ...], ...] = (
    (),
    ("read_file",),
)


def _resume_wire_variants(refused_input: str) -> list[str]:
    """The exact wire prompts for every legacy (narrow) surface combination."""
    return [
        _resume_wire_prompt(refused_input, exposed_tools=variant)
        for variant in BRIDGE_SURFACE_VARIANTS
    ]


def _is_notice_wire_prompt(text: str, refused_input: str) -> bool:
    """Whether *text* is a notice-carrying wire prompt whose input is exactly *refused_input*.

    The exact legacy variants are accepted by construction; anything else is
    accepted only when it starts with the stable notice header and ends with
    the fixed separator plus the exact refused input — so a turn that failed
    under a managed surface (dynamic per-turn tool set) can still be
    recovered, while no other user text is ever treated as one.
    """
    if any(text == expected for expected in _resume_wire_variants(refused_input)):
        return True
    return text.startswith(_NOTICE_HEADER) and text.endswith(
        f"\n\n---\n\nUser message:\n{refused_input}"
    )


def _native_tail_matches(
    records: list[dict[str, Any]],
    expected_texts: list[str],
    session_id: str,
) -> bool:
    """Whether the native tail is exactly *expected_texts*, as main-line user records."""
    for record, text in zip(records, expected_texts):
        if record.get("type") != "user":
            return False
        if record.get("isSidechain") is True or record.get("agentId") not in (None, ""):
            return False
        session_record_id = record.get("sessionId")
        if session_record_id is not None and session_record_id != session_id:
            return False
        message = record.get("message")
        if not isinstance(message, dict) or message.get("role") != "user":
            return False
        if _user_record_text(message.get("content")) != text:
            return False
    return True


def _classify_cli_failure(diagnostics: list[str], returncode: int | None) -> tuple[str, str]:
    """Map a failed CLI run to a useful, bounded status without private payloads."""
    blob = " ".join(diagnostics).lower()
    if _looks_like_session_loss(blob):
        return "session_lost", SESSION_LOST_MESSAGE
    if "not logged in" in blob or "no auth" in blob or "unauthenticated" in blob:
        return "auth", "Claude CLI is not authenticated on this host. Sign in with `claude auth login`."
    if (
        "invalid api key" in blob
        or "invalid x-api-key" in blob
        or "401" in blob
        or "403" in blob
        or "authentication" in blob
        or "credential" in blob
    ):
        return "auth", "Claude CLI reported an authentication failure; check the local login."
    if "overloaded" in blob or "529" in blob or "503" in blob or "rate limit" in blob:
        return "server_error", "Claude CLI reported a transient upstream failure."
    if returncode in (137, -9):
        return "cli_error", "Claude CLI process was terminated (out of memory or signal 9)."
    if returncode == 0:
        return "cli_error", "Claude CLI exited successfully but returned no completion."
    return "cli_error", f"Claude CLI exited with code {returncode}."


def _looks_like_auth_failure(text: str) -> bool:
    """Detect an authentication failure from a bounded CLI status message."""
    blob = (text or "").lower()
    return (
        "not logged in" in blob
        or "please run /login" in blob
        or "unauthenticated" in blob
        or "authentication" in blob
        or "no auth" in blob
        or "invalid api key" in blob
    )


class ClaudeCLIProvider(LLMProvider):
    """Provider that performs fresh text completions via the Claude Code CLI.

    Completions are built-in-tool-free by default. Two explicit opt-in modes
    authorize a per-turn loopback MCP endpoint, but only when the call
    belongs to an active Nanobot turn that supplies the shared tool dispatch
    boundary (the same execution/policy boundary every ordinary agent tool
    call runs through); every bridge call then dispatches through that
    boundary under the turn's real request context:

    - *tools* (narrow): an exact allowlist restricted to
      :data:`PRODUCTION_TOOL_ALLOWLIST` — zero tools or the workspace-only
      ``read_file``.
    - *managed_tools* (managed): the turn's own policy-filtered tool surface —
      the same registry the agent runner serves to other models, exposed in
      full; a registered tool that cannot be represented over the turn's MCP
      endpoint (invalid MCP tool name, or a non-JSON-schema parameter schema)
      is excluded fail-closed and reported with the exact reason.
    """

    supports_images = False

    def __init__(
        self,
        *,
        default_model: str,
        command: str = "claude",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        cwd: str | None = None,
        tools: Sequence[str] = (),
        managed_tools: bool = False,
        tool_bridge: ToolBridge | None = None,
        provider_name: str = PROVIDER_NAME,
    ) -> None:
        super().__init__(api_key=None, api_base=None, provider_name=provider_name)
        self.default_model = default_model
        self.supports_images = False
        self.supports_tools = False
        self.supports_tool_calls = False
        self.command = command or "claude"
        self.timeout_s = max(1.0, float(timeout_s))
        self.max_output_bytes = max(1024, int(max_output_bytes))
        self.cwd = cwd or os.getcwd()
        # Explicit opt-in: the default (empty) stays strictly tool-free. The
        # two modes are mutually exclusive so a configuration can never
        # combine a hand-picked narrow surface with the derived managed
        # surface; either one is a wiring error, refused fail-closed before a
        # provider exists.
        if managed_tools and tools:
            raise ValueError(
                "claude_cli: 'managed_tools' and 'tools' are mutually exclusive; "
                "pick one opt-in mode"
            )
        for name in tools:
            if name not in PRODUCTION_TOOL_ALLOWLIST:
                raise ValueError(
                    f"claude_cli tools: '{name}' is not allowed; the opt-in tool is "
                    "'read_file' (workspace-only)"
                )
        self.tools: tuple[str, ...] = tuple(tools)
        self.managed_tools = bool(managed_tools)
        self.tool_bridge = tool_bridge

    def get_default_model(self) -> str:
        return self.default_model

    # ------------------------------------------------------------------ #
    # Request validation (fail closed)
    # ------------------------------------------------------------------ #
    def _fresh_request(self, messages: list[dict[str, Any]]) -> tuple[str | None, str]:
        """Return ``(system_prompt, user_prompt)`` for a fresh completion, or refuse.

        A fresh tool-free completion is exactly one user message with plain text,
        optionally preceded by a single trusted system message (the shape the
        main agent turn sends when the explicit Claude CLI preset is selected).
        Anything else — prior turns without a resumable native session,
        assistant or tool roles, images, or structured content — is refused
        rather than silently dropped or replayed across the CLI's shared login.
        """
        if not isinstance(messages, list):
            raise _RequestRefusedError(
                "The Claude CLI route only performs fresh, single-prompt completions; "
                "requests carrying prior conversation are refused."
            )
        if len(messages) == 2:
            system_msg, user_msg = messages[0], messages[1]
        elif len(messages) == 1:
            system_msg, user_msg = None, messages[0]
        else:
            raise _RequestRefusedError(
                "The Claude CLI route only performs fresh, single-prompt completions; "
                "requests carrying prior conversation are refused."
            )
        if not isinstance(user_msg, dict) or user_msg.get("role") != "user":
            raise _RequestRefusedError(
                "The Claude CLI route expects exactly one user message; other roles are refused."
            )
        prompt = _prompt_text(user_msg)
        if prompt is None or not prompt.strip():
            raise _RequestRefusedError(
                "The Claude CLI route needs a non-empty text prompt; images and structured "
                "content are not supported."
            )
        if system_msg is None:
            return None, prompt
        if not isinstance(system_msg, dict) or system_msg.get("role") not in {"system", "developer"}:
            raise _RequestRefusedError(
                "The Claude CLI route accepts at most one trusted system message followed by "
                "one user message; other shapes are refused."
            )
        system_text = system_msg.get("content")
        if not isinstance(system_text, str) or not system_text.strip():
            raise _RequestRefusedError(
                "The Claude CLI route needs a non-empty plain-text system message; structured "
                "system content is not supported."
            )
        return system_text, prompt

    @staticmethod
    def _refuse_tools(tools: list[dict[str, Any]] | None, tool_choice: Any) -> None:
        if tools:
            raise _RequestRefusedError(
                "The Claude CLI route does not accept tools; the completion surface is "
                "strictly empty."
            )
        if tool_choice is not None:
            raise _RequestRefusedError(
                "The Claude CLI route does not accept a tool_choice; the completion surface "
                "is strictly empty."
            )

    # ------------------------------------------------------------------ #
    # Conversation-state resume (opt-in, fail closed)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _state_provider_name(cli: str) -> str:
        return f"claude_cli:{cli}"

    def can_resume_conversation_state(
        self,
        state: ProviderConversationState,
        model: str | None = None,
    ) -> bool:
        """Whether *state* is a Claude CLI session this exact provider/model can own.

        The runtime binding (resolved CLI executable) and model are checked here;
        the conversation, workspace, and login-identity bindings are re-verified
        against the live call context in :meth:`_run_turn`, and fail closed on any
        mismatch. A saved session therefore can never be resumed by another
        conversation, another workspace, a moved CLI, or a different login.
        """
        if state.kind != SESSION_STATE_KIND or state.version != SESSION_STATE_VERSION:
            return False
        try:
            cli = self._resolve_cli_executable()
        except _SpawnError:
            return False
        if state.provider != self._state_provider_name(cli):
            return False
        if _strip_model_prefix(state.model) != _strip_model_prefix(model or self.default_model):
            return False
        return all(
            isinstance(state.payload.get(key), str) and state.payload[key]
            for key in _SESSION_STATE_KEYS
        )

    def _seeded_continuation_request(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[str | None, str]:
        """Return ``(system_prompt, seeded_prompt)`` for a fresh-session continuation.

        Only an explicit user-initiated recovery continuation, or the first
        authorized same-conversation/same-workspace turn on this route for a
        conversation that already has history, may use this. It renders the
        caller's own saved transcript — user and assistant text, and completed
        tool activity as recorded results — into one bounded user prompt.
        Nothing is replayed from the previous native session, and no completed
        tool call is re-executed: its result is carried as text.
        """
        if not isinstance(messages, list) or not messages:
            raise _RequestRefusedError(CONTINUATION_UNAVAILABLE_MESSAGE)
        system_text: str | None = None
        lines: list[str] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role in {"system", "developer"}:
                content = message.get("content")
                if system_text is None and isinstance(content, str) and content.strip():
                    system_text = content
                continue
            if role == "user":
                text = _prompt_text(message)
                lines.append(
                    f"User: {text}" if text else "User: [message with unsupported content]"
                )
            elif role == "assistant":
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    lines.append(f"Assistant: {content}")
                for call in message.get("tool_calls") or []:
                    rendered = self._render_seed_tool_call(call)
                    if rendered is not None:
                        lines.append(rendered)
            elif role == "tool":
                content = message.get("content")
                text = content if isinstance(content, str) else ""
                if len(text) > _SEED_TOOL_RESULT_MAX_BYTES:
                    text = f"{text[:_SEED_TOOL_RESULT_MAX_BYTES]} [truncated]"
                lines.append(f"Tool result: {text}")
        if not lines:
            raise _RequestRefusedError(CONTINUATION_UNAVAILABLE_MESSAGE)
        # Keep the newest context: drop oldest lines until the seed fits.
        kept: list[str] = []
        total = 0
        for line in reversed(lines):
            if kept and total + len(line) + 1 > _SEED_MAX_BYTES:
                break
            kept.append(line)
            total += len(line) + 1
        if len(kept) < len(lines):
            kept = [_SEED_OMISSION_MARKER, *kept]
        return system_text, f"{SEED_CONTEXT_HEADER}\n\n" + "\n".join(kept)

    @staticmethod
    def _render_seed_tool_call(call: Any) -> str | None:
        """Render one completed tool call as recorded text, or None when unrecognizable."""
        if not isinstance(call, dict):
            return None
        name, arguments = call.get("name"), call.get("arguments")
        function = call.get("function")
        if name is None and isinstance(function, dict):
            name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not name:
            return None
        if isinstance(arguments, str) and arguments.strip():
            args_text = arguments
        else:
            args_text = json.dumps(arguments, ensure_ascii=False)
        if len(args_text) > _SEED_TOOL_ARGS_MAX_BYTES:
            args_text = f"{args_text[:_SEED_TOOL_ARGS_MAX_BYTES]} [truncated]"
        return f"Assistant requested tool: {name}({args_text})"

    def _build_session_state(
        self,
        *,
        cli: str,
        model: str,
        session_id: str,
        context: ProviderCallContext,
        identity: str,
    ) -> ProviderConversationState:
        """Record the verified bindings for one native session.

        Only a one-way identity fingerprint is stored — never the account
        identifier, any credential, or any CLI output.
        """
        return ProviderConversationState(
            kind=SESSION_STATE_KIND,
            provider=self._state_provider_name(cli),
            model=model,
            version=SESSION_STATE_VERSION,
            payload={
                "session_id": session_id,
                "nanobot_session": context.session_id or "",
                "workspace": context.workspace or "",
                "cli": cli,
                "identity": identity,
            },
        )

    def _resume_prompt(
        self,
        pending_messages: list[dict[str, Any]],
        transcript: list[dict[str, Any]],
        *,
        session_id: str,
        cwd: str,
        home: str,
    ) -> str:
        """Return the exact new user input for a resume, or refuse.

        A resume sends only the single new user message over stdin. The prior
        conversation lives in the CLI's own session; a transcript replay — or a
        merged/queued batch of messages — is refused rather than folded in.

        The one exception is a leftover of a turn that ended in a model error
        before any response: the preserved pending delta then carries only the
        runner's local error placeholder(s), and the refused input sits in the
        transcript right before them. The CLI may already have recorded that
        input in its native session history, so resending it would duplicate
        the CLI's own records. The new input is sent alone *only* when the
        native session file proves the last recorded record is exactly that
        input; without that proof the turn is refused fail-closed with
        actionable guidance, never replayed.
        """
        if not isinstance(pending_messages, list) or not pending_messages:
            raise _RequestRefusedError(
                "The Claude CLI resume route needs exactly one new user message; "
                "other shapes are refused."
            )
        if len(pending_messages) == 1:
            prompt = self._validated_prompt_text(pending_messages[0])
            if prompt is None:
                raise _RequestRefusedError(
                    "The Claude CLI resume route needs a non-empty text message; images and "
                    "structured content are not supported."
                )
            return prompt
        old, newest = pending_messages[:-1], pending_messages[-1]
        if not all(self._is_model_error_placeholder(message) for message in old):
            # Several pending messages can only come from a leftover of an
            # interrupted (e.g. cancelled) turn: the current message was staged
            # on top of the previous turn's. The native session can't be resumed
            # safely (that would replay or drop the leftover), so give the user an
            # actionable next step instead of a technical shape error.
            raise _RequestRefusedError(SESSION_INTERRUPTED_MESSAGE)
        prompt = self._validated_prompt_text(newest)
        if prompt is None:
            raise _RequestRefusedError(SESSION_INTERRUPTED_MESSAGE)
        # The refused input of the last failed turn is the user message that
        # the transcript places immediately before the placeholder run. Any
        # other transcript shape is a leftover we cannot reason about safely.
        refused_input = self._refused_input_before_placeholders(
            transcript, len(old), prompt
        )
        if refused_input is None:
            raise _RequestRefusedError(SESSION_INTERRUPTED_MESSAGE)
        records = _native_session_tail_records(session_id, 1, cwd, home)
        # Verify the complete wire text. A refused input could have been sent
        # fresh (or before the notice was added), or resumed under any
        # supported bridge surface, including a managed surface whose per-turn
        # tool set the current turn cannot predict. The current turn cannot
        # tell which mode the failed turn used, so the notice-carrying shape
        # is accepted structurally (stable header plus the exact refused input
        # after the fixed separator); nothing is ever replayed from it.
        tail_text = (
            _user_record_text((records[0].get("message") or {}).get("content"))
            if records is not None
            else None
        )
        if records is None or not (
            _native_tail_matches(records, [refused_input], session_id)
            # _is_notice_wire_prompt accepts the exact legacy (narrow)
            # variants and any managed-surface wire prompt whose tail is
            # exactly the refused input.
            or (tail_text is not None and _is_notice_wire_prompt(tail_text, refused_input))
        ):
            # No reliable evidence that the refused input is the native session's
            # tail: resending it could duplicate native history, and sending the
            # new input alone could drop it. Fail closed with actionable guidance.
            raise _RequestRefusedError(REJECTED_INPUT_UNVERIFIED_MESSAGE)
        return prompt

    @staticmethod
    def _validated_prompt_text(message: Any) -> str | None:
        """Return the user-visible prompt text of *message*, or None when unusable."""
        if not isinstance(message, dict) or message.get("role") != "user":
            return None
        prompt = _prompt_text(message)
        if prompt is None or not prompt.strip():
            return None
        return prompt

    @staticmethod
    def _is_model_error_placeholder(message: Any) -> bool:
        """Whether *message* is the runner's local projection of a failed turn.

        It is never provider output and is never part of the CLI's native
        session, so it can be skipped when verifying the native tail.
        """
        return (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and message.get("content") == MODEL_ERROR_PLACEHOLDER
            and not message.get("tool_calls")
        )

    @classmethod
    def _refused_input_before_placeholders(
        cls,
        transcript: Any,
        placeholder_count: int,
        new_prompt: str,
    ) -> str | None:
        """Return the refused input for a ``[input, placeholder..., new]`` transcript tail.

        Returns None for any shape that does not match exactly: the transcript
        must end with the new user message, preceded by exactly
        *placeholder_count* error placeholders, preceded by the single user
        message whose turn failed.
        """
        if not isinstance(transcript, list):
            return None
        if len(transcript) < placeholder_count + 2:
            return None
        refused, placeholders, new = (
            transcript[-(placeholder_count + 2)],
            transcript[-(placeholder_count + 1):-1],
            transcript[-1],
        )
        if not (
            all(cls._is_model_error_placeholder(message) for message in placeholders)
            and isinstance(new, dict)
            and new.get("role") == "user"
            and _prompt_text(new) == new_prompt
            and isinstance(refused, dict)
            and refused.get("role") == "user"
        ):
            return None
        return cls._validated_prompt_text(refused)

    async def _verify_identity(self, executable: str, env: dict[str, str]) -> str:
        """Verify the CLI's login via its own ``auth status`` attestation.

        Returns a one-way fingerprint of the account *and* organization identity.
        Fails closed: an unusable command, non-zero exit, unparseable output, or
        output naming no user (an org id alone does not identify a user) is
        treated as *unverified*, never as "some account". The raw attestation
        (and the identifier and org inside it) is never logged or stored.

        A single *stall* of the probe — its wall-clock bound elapsed while the
        CLI was still starting or answering — is retried exactly once with a
        fresh bound. The probe is the turn's only pre-submission subprocess:
        when it times out the completion was never started and no prompt or
        tool work could have happened, so the retry cannot duplicate or replay
        anything. A second stall, and every non-timeout outcome (a real auth
        failure, unparseable output, an identity that names no user), fails
        closed on the spot.
        """
        try:
            return await self._verify_identity_probe(executable, env)
        except _PreflightTimeout:
            logger.warning(
                "Claude CLI identity probe stalled before submission; retrying once"
            )
            try:
                return await self._verify_identity_probe(executable, env)
            except _PreflightTimeout as exc:
                # A second stall is not provably transient: fail closed with an
                # actionable refusal.
                raise _TurnError("identity_unverified", PREFLIGHT_TIMEOUT_MESSAGE) from exc

    async def _verify_identity_probe(self, executable: str, env: dict[str, str]) -> str:
        """Run one bounded ``auth status`` probe; ``_PreflightTimeout`` on stall."""
        deadline = time.monotonic() + min(self.timeout_s, IDENTITY_TIMEOUT_S)
        try:
            tree = await spawn_process_tree(
                [executable, "auth", "status"],
                cwd=self.cwd,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                capture_output=True,
            )
        except (OSError, _SpawnError):
            raise _TurnError("identity_unverified", IDENTITY_UNVERIFIED_MESSAGE)
        proc = tree.process
        output = b""
        returncode: int | None = None
        try:
            stdout = proc.stdout
            while True:
                if stdout is None:
                    raise _TurnError("identity_unverified", IDENTITY_UNVERIFIED_MESSAGE)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _PreflightTimeout()
                try:
                    chunk = await asyncio.wait_for(stdout.read(4096), timeout=remaining)
                except asyncio.TimeoutError as exc:
                    raise _PreflightTimeout() from exc
                if not chunk:
                    break
                output += chunk
                if len(output) > IDENTITY_MAX_BYTES:
                    raise _TurnError("identity_unverified", IDENTITY_UNVERIFIED_MESSAGE)
            # The identity attestation is its own bounded pre-turn probe with a
            # plain aggregate wall-clock bound (not the completion's
            # response-idle window).
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _PreflightTimeout()
            try:
                returncode = await asyncio.wait_for(proc.wait(), timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise _PreflightTimeout() from exc
        finally:
            await self._finish_tree(tree)
        if returncode != 0:
            raise _TurnError("auth", AUTH_MESSAGE)
        record = self._parse_identity_record(output.decode("utf-8", errors="replace"))
        if record is None:
            raise _TurnError("identity_unverified", IDENTITY_UNVERIFIED_MESSAGE)
        identifier = None
        for key in _USER_IDENTITY_FIELDS:
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                identifier = value.strip()
                break
        if identifier is None:
            # An org id (or an auth method, path, or opaque marker) alone does not
            # identify a user: fail closed.
            raise _TurnError("identity_unverified", IDENTITY_UNVERIFIED_MESSAGE)
        org_id = ""
        for key in _ORG_IDENTITY_FIELDS:
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                org_id = value.strip()
                break
        auth_method = record.get("authMethod")
        # The fingerprint binds the user account AND the organization. It is
        # versioned (v2): a recorded v1 fingerprint (account only) can never match,
        # so older, weaker state is refused fail-closed rather than downgraded.
        material = (
            "claude-cli-v2"
            f"|{auth_method if isinstance(auth_method, str) else ''}"
            f"|{identifier}"
            f"|{org_id}"
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @staticmethod
    def _parse_identity_record(text: str) -> dict[str, Any] | None:
        """Parse the ``auth status`` JSON object; None when unparseable."""
        stripped = text.strip()
        if not stripped:
            return None
        candidate = stripped
        for line in reversed(stripped.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                candidate = line
                break
        try:
            record = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            return None
        return record if isinstance(record, dict) else None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        provider_context: ProviderCallContext | None = None,
    ) -> LLMResponse:
        return await self._run_turn(
            messages=messages,
            tools=tools,
            model=model,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )

    async def chat_with_context(
        self,
        *,
        provider_context: ProviderCallContext,
        **kwargs: Any,
    ) -> LLMResponse:
        return await self.chat(provider_context=provider_context, **kwargs)

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_content_delta: Any = None,
        on_thinking_delta: Any = None,
        on_tool_call_delta: Any = None,
        provider_context: ProviderCallContext | None = None,
    ) -> LLMResponse:
        # No incremental native deltas are exposed in this tranche; the terminal
        # text is delivered once as a single delta, so it is never duplicated.
        # *on_tool_call_delta* is accepted for runner compatibility but
        # intentionally unused: tool calls the CLI makes through the bridge are
        # real activity of this turn's shared dispatch boundary and are
        # surfaced exactly once through the turn's hook chain — the same path
        # as ordinary model-initiated tool calls — so forwarding them here as
        # hosted provider events would surface them twice.
        response = await self._run_turn(
            messages=messages,
            tools=tools,
            model=model,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )
        if on_content_delta and response.content and response.finish_reason != "error":
            await on_content_delta(response.content)
        return response

    async def chat_stream_with_context(
        self,
        *,
        provider_context: ProviderCallContext,
        **kwargs: Any,
    ) -> LLMResponse:
        return await self.chat_stream(provider_context=provider_context, **kwargs)

    # ------------------------------------------------------------------ #
    # Turn execution
    # ------------------------------------------------------------------ #
    async def _run_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        tool_choice: str | dict[str, Any] | None,
        provider_context: ProviderCallContext | None,
    ) -> LLMResponse:
        try:
            self._refuse_tools(tools, tool_choice)
        except _RequestRefusedError as exc:
            return self._error("bad_request", str(exc))
        effective_model = model or self.default_model

        # One completion = one response-idle bound: while nanobot waits on the
        # CLI, the CLI must keep producing valid protocol output (see
        # _ResponseIdleWatchdog). Bridge tool calls are nanobot activity, not
        # CLI output: the turn's real tool-call lifecycle disarms the window
        # while a call is in flight and starts a fresh one when the last call
        # settles.
        watchdog: _ResponseIdleWatchdog = _ResponseIdleWatchdog(self.timeout_s)
        # Opt-in tool bridge: started only after every fail-closed validation
        # above has passed (a refused turn never opens the port) and always torn
        # down in the finally below — including on cancellation, which revokes
        # the turn token and shuts the server down.
        bridge_turn: BridgeTurn | None = None
        mcp_config_file: str | None = None
        exposed_tools: tuple[str, ...] = ()
        excluded_tools: dict[str, str] = {}
        tool_descriptions: dict[str, str] = {}
        if self.tools or self.managed_tools:
            if self.tool_bridge is None:
                return self._error("bridge_unavailable", BRIDGE_UNAVAILABLE_MESSAGE)
            # Tools are authorized by the active turn itself: its shared tool
            # dispatch boundary (supplied by the agent runner) is both the
            # source of the tool snapshot and the execution/policy boundary for
            # every call, and the turn's request context is bound for every
            # call. A call made outside an agent turn (stateless one-shot,
            # auxiliary call) carries no turn dispatch and is refused before
            # any endpoint is opened.
            turn_context = (
                provider_context if isinstance(provider_context, ProviderCallContext) else None
            )
            turn_dispatch = turn_context.tool_dispatch if turn_context is not None else None
            if not isinstance(turn_dispatch, ToolDispatch):
                return self._error("bridge_unavailable", BRIDGE_TURN_UNAVAILABLE_MESSAGE)

            try:
                if self.managed_tools:
                    # Managed mode: the surface is derived from the active
                    # turn's own policy-filtered registry; nothing is passed
                    # in by name and nothing outside that registry is offered.
                    bridge_turn = await self.tool_bridge.start_turn(
                        managed=True,
                        tool_dispatch=turn_dispatch,
                        request_context=current_request_context(),
                        model_messages=messages,
                        tool_activity=watchdog,
                    )
                else:
                    bridge_turn = await self.tool_bridge.start_turn(
                        tool_names=self.tools,
                        tool_dispatch=turn_dispatch,
                        request_context=current_request_context(),
                        model_messages=messages,
                        tool_activity=watchdog,
                    )
                # The turn's fixed snapshot is the authoritative surface for
                # this run: the notice describes exactly what the CLI can
                # actually call (and, in managed mode, exactly what the turn
                # registered but did not expose, with the reason).
                exposed_tools = tuple(tool["name"] for tool in bridge_turn.tools())
                excluded_tools = bridge_turn.excluded_tools()
                # The registry's own definitions describe the surface: the
                # notice carries the turn's own description for each exposed
                # tool, never a separate per-name list.
                tool_descriptions = {
                    tool["name"]: tool["description"] for tool in bridge_turn.tools()
                }
            except Exception as exc:
                logger.warning("Claude CLI bridge failed to start: {}", type(exc).__name__)
                return self._error("bridge_unavailable", BRIDGE_UNAVAILABLE_MESSAGE)
            # The config carries the turn's bearer token: it reaches the CLI only
            # through this 0600 file, never the command line.
            mcp_config_file = self._write_secret_file(
                "nanobot-claude-cli-mcp-", bridge_turn.mcp_config_json
            )
        try:
            return await self._run_turn_body(
                messages=messages,
                effective_model=effective_model,
                provider_context=provider_context,
                mcp_config_file=mcp_config_file,
                exposed_tools=exposed_tools,
                excluded_tools=excluded_tools,
                tool_descriptions=tool_descriptions,
                watchdog=watchdog,
            )
        finally:
            if mcp_config_file is not None:
                with suppress(OSError):
                    os.unlink(mcp_config_file)
            if bridge_turn is not None:
                # The turn may be cancelled while the bridge is being closed; the
                # endpoint must still be fully revoked and shut down before the
                # cancellation propagates.
                await shield_and_drain(bridge_turn.aclose())

    async def _run_turn_body(
        self,
        *,
        messages: list[dict[str, Any]],
        effective_model: str,
        provider_context: ProviderCallContext | None,
        mcp_config_file: str | None,
        exposed_tools: tuple[str, ...] = (),
        excluded_tools: dict[str, str] | None = None,
        tool_descriptions: dict[str, str] | None = None,
        watchdog: _ResponseIdleWatchdog,
    ) -> LLMResponse:
        excluded_tools = dict(excluded_tools or {})
        tool_descriptions = dict(tool_descriptions or {})
        context = provider_context if isinstance(provider_context, ProviderCallContext) else None
        # An explicit user-initiated WebUI recovery continuation: when no safe
        # native resume is available, a fresh session may be seeded from the
        # saved conversation context instead of refusing. Nothing else about
        # the route changes for it.
        recovery = context is not None and context.claude_recovery_continuation
        state = context.conversation_state if context else None
        resume_id: str | None = None
        system_prompt: str | None = None
        identity: str | None = None
        persist = context is not None

        # Validate the input shape before any subprocess is involved: a malformed
        # resume input is refused without touching the CLI at all.
        if state is not None:
            # Unsupported state shapes fail closed before any field access: a
            # foreign or malformed state is denied, never dereferenced.
            if (
                state.kind != SESSION_STATE_KIND
                or state.version != SESSION_STATE_VERSION
                or not all(
                    isinstance(state.payload.get(key), str) and state.payload[key]
                    for key in _SESSION_STATE_KEYS
                )
            ):
                return self._error(
                    "session_binding", SESSION_BINDING_MESSAGE, discard_state=True
                )
            # Fail-closed scope binding: the recorded native session belongs to
            # exactly one conversation and workspace. A context missing either
            # cannot prove ownership and is denied.
            if (
                context is None
                or not context.session_id
                or context.session_id != state.payload["nanobot_session"]
                or not context.workspace
                or context.workspace != state.payload["workspace"]
            ):
                return self._error(
                    "session_binding", SESSION_BINDING_MESSAGE, discard_state=True
                )
        # A fresh completion validates its message shape before any subprocess
        # is involved: prior turns, images, or structured content are refused
        # without touching the CLI at all, even when the CLI is missing.
        fresh_prompt: tuple[str | None, str] | None = None
        # The first turn on this route for a conversation that already carries
        # history (e.g. one switched in from another model): the CLI cannot
        # receive the transcript, so the turn opens a fresh native session
        # seeded from the saved bounded context — exactly the shape a manual
        # Continue uses. It is offered only to a turn authorized to the same
        # conversation and workspace, and only when the request actually
        # carries prior turns; a stateless one-shot (no context, or a context
        # without a conversation/workspace) and any other refused shape stay
        # refused fail-closed.
        first_entry_seed = False
        if state is None and not recovery:
            try:
                fresh_prompt = self._fresh_request(messages)
            except _RequestRefusedError as exc:
                first_entry_seed = (
                    context is not None
                    and context.session_id
                    and context.workspace
                    and isinstance(messages, list)
                    and len(messages) > 2
                )
                if not first_entry_seed:
                    return self._error("bad_request", str(exc))
        try:
            cli = self._resolve_cli_executable()
        except _SpawnError as exc:
            return self._error("missing_cli", exc.user_message)
        env = clean_claude_cli_env(os.environ)
        # Keep the resolved CLI (and any helpers it needs) findable even when the
        # gateway service PATH omits the user's local install directory.
        env["PATH"] = _build_cli_path(env.get("PATH"), os.path.dirname(cli))

        if state is not None:
            # The runtime (exact CLI executable + model) must also match, and the
            # login must be re-verified live and still be the recorded one.
            if not self.can_resume_conversation_state(state, effective_model):
                return self._error("session_binding", SESSION_BINDING_MESSAGE)
            try:
                identity = await self._verify_identity(cli, env)
            except _TurnError as exc:
                return self._error(
                    exc.kind,
                    exc.message,
                    discard_state=exc.kind in _STATE_REFUSING_ERROR_KINDS,
                )
            if identity != state.payload["identity"]:
                return self._error(
                    "identity_changed", IDENTITY_CHANGED_MESSAGE, discard_state=True
                )
            try:
                # The native-session evidence uses the exact coordinates of this
                # run: the cwd and HOME the CLI subprocess will see (the cleaned
                # environment never strips HOME, and the CLI derives its project
                # directory from its canonical working directory).
                prompt = self._resume_prompt(
                    state.pending_messages,
                    messages,
                    session_id=state.payload["session_id"],
                    cwd=os.path.realpath(self.cwd),
                    home=os.environ.get("HOME") or os.path.expanduser("~"),
                )
            except _RequestRefusedError as exc:
                if recovery:
                    # The recorded native session cannot be proven synchronized:
                    # the interrupted turn may have left unverified state behind.
                    # It is never resumed or replayed — a fresh, isolated session
                    # is seeded from the saved conversation context instead.
                    return await self._seeded_continuation(
                        messages=messages,
                        cli=cli,
                        env=env,
                        effective_model=effective_model,
                        identity=identity,
                        context=context,
                        mcp_config_file=mcp_config_file,
                        exposed_tools=exposed_tools,
                        excluded_tools=excluded_tools,
                        tool_descriptions=tool_descriptions,
                        watchdog=watchdog,
                    )
                return self._error("bad_request", str(exc))
            resume_id = state.payload["session_id"]
            persist = True
            prompt = _resume_wire_prompt(
                prompt,
                exposed_tools=exposed_tools,
                excluded_tools=excluded_tools,
                tool_descriptions=tool_descriptions,
            )
        elif recovery or first_entry_seed:
            # An explicit recovery continuation, or the first authorized turn
            # on this route for a conversation that already has history, with
            # no recorded (or not safely resumable) binding: seed a fresh
            # session from the saved context.
            if context is None or not context.session_id or not context.workspace:
                return self._error("session_binding", SESSION_BINDING_MESSAGE)
            try:
                identity = await self._verify_identity(cli, env)
            except _TurnError as exc:
                return self._error(exc.kind, exc.message)
            return await self._seeded_continuation(
                messages=messages,
                cli=cli,
                env=env,
                effective_model=effective_model,
                identity=identity,
                context=context,
                mcp_config_file=mcp_config_file,
                exposed_tools=exposed_tools,
                excluded_tools=excluded_tools,
                tool_descriptions=tool_descriptions,
                watchdog=watchdog,
            )
        else:
            # The shape was validated before the CLI was resolved; this is the
            # only branch that reaches here with a fresh (non-resume) request.
            system_prompt, prompt = cast("tuple[str | None, str]", fresh_prompt)
            notice = _capability_notice(
                exposed_tools=exposed_tools,
                excluded_tools=excluded_tools,
                tool_descriptions=tool_descriptions,
            )
            system_prompt = f"{notice}\n\n---\n\n{system_prompt}" if system_prompt else notice
            if context is not None and context.session_id and context.workspace:
                try:
                    identity = await self._verify_identity(cli, env)
                except _TurnError as exc:
                    return self._error(exc.kind, exc.message)
            else:
                # Stateless one-shot transport: no session is recorded, so no
                # login attestation is required and no state is ever returned.
                persist = False
                identity = None

        try:
            argv = build_claude_cli_argv(
                self.command,
                effective_model,
                persist_session=persist,
                resume_session_id=resume_id,
                mcp_config_file=mcp_config_file,
            )
        except ValueError as exc:
            return self._bad_request(str(exc))

        started = time.monotonic()
        try:
            parsed, returncode, diagnostics = await self._run_completion(
                argv, prompt, system_prompt, watchdog, executable=cli
            )
        except _DeadlineExceededError:
            logger.warning(
                "Claude CLI produced no valid protocol output within {}s while waiting; "
                "stopping the process for {}",
                self.timeout_s,
                self.command,
            )
            return self._error("timeout", "Claude CLI stopped responding before returning a result.")
        except _StreamBoundError as exc:
            logger.warning("Claude CLI output bound exceeded ({}); stopping the process", exc.kind)
            return self._error(
                "output_limit",
                "Claude CLI output exceeded the configured bound and the run was stopped.",
            )
        except _SpawnError as exc:
            return self._error("missing_cli", exc.user_message)
        except asyncio.CancelledError:
            raise

        response = self._build_response(parsed, returncode, diagnostics, started)
        if (
            response.finish_reason == "stop"
            and resume_id is not None
            and parsed.session_id != resume_id
        ):
            # A resume must confirm the exact recorded session. A forked id — or
            # no confirmation at all — is not this conversation's session, so an
            # unconfirmed resume is denied instead of being re-recorded.
            return self._error("session_mismatch", SESSION_MISMATCH_MESSAGE)
        if response.finish_reason == "stop" and persist and identity is not None and context is not None:
            native_id = parsed.session_id or resume_id
            if native_id:
                response.provider_state = self._build_session_state(
                    cli=cli,
                    model=effective_model,
                    session_id=native_id,
                    context=context,
                    identity=identity,
                )
            else:
                logger.warning("Claude CLI returned no session id for {}", self.command)
        elif (
            response.finish_reason == "error"
            and response.error_kind in _PRE_GENERATION_REJECTION_KINDS
            and resume_id is None
            and persist
            and identity is not None
            and context is not None
            and parsed.session_id
        ):
            # A fresh turn refused before generation: the CLI still created its
            # native session, confirmed the id, and may have recorded the input.
            # Record the binding (the response carries
            # preserve_provider_state_on_error) so the conversation can resume
            # from that session once the condition clears.
            response.provider_state = self._build_session_state(
                cli=cli,
                model=effective_model,
                session_id=parsed.session_id,
                context=context,
                identity=identity,
            )
        return response

    async def _seeded_continuation(
        self,
        *,
        messages: list[dict[str, Any]],
        cli: str,
        env: dict[str, str],
        effective_model: str,
        identity: str,
        context: ProviderCallContext,
        mcp_config_file: str | None,
        exposed_tools: tuple[str, ...],
        excluded_tools: dict[str, str],
        tool_descriptions: dict[str, str] | None = None,
        watchdog: _ResponseIdleWatchdog | None = None,
    ) -> LLMResponse:
        """Open a fresh native session seeded from the saved conversation context.

        Used for an explicit user-initiated recovery continuation, or the
        first authorized same-conversation/same-workspace turn on this route
        for a conversation that already has history, when no safe native
        resume is available. The previous native session is never touched. A
        one-time fresh session id is supplied and must be confirmed by the CLI
        (a forked or unconfirmed id is refused); only a successful, confirmed
        result records the new binding.
        """
        try:
            system_prompt, prompt = self._seeded_continuation_request(messages)
        except _RequestRefusedError as exc:
            return self._error("bad_request", str(exc))
        notice = _capability_notice(
            exposed_tools=exposed_tools,
            excluded_tools=excluded_tools,
            tool_descriptions=tool_descriptions,
        )
        system_prompt = f"{notice}\n\n---\n\n{system_prompt}" if system_prompt else notice
        fresh_id = str(uuid4())
        try:
            argv = build_claude_cli_argv(
                self.command,
                effective_model,
                persist_session=True,
                fresh_session_id=fresh_id,
                mcp_config_file=mcp_config_file,
            )
        except ValueError as exc:
            return self._bad_request(str(exc))

        if watchdog is None:
            watchdog = _ResponseIdleWatchdog(self.timeout_s)
        started = time.monotonic()
        try:
            parsed, returncode, diagnostics = await self._run_completion(
                argv, prompt, system_prompt, watchdog, executable=cli
            )
        except _DeadlineExceededError:
            logger.warning(
                "Claude CLI produced no valid protocol output within {}s while waiting; "
                "stopping the process for {}",
                self.timeout_s,
                self.command,
            )
            return self._error("timeout", "Claude CLI stopped responding before returning a result.")
        except _StreamBoundError as exc:
            logger.warning("Claude CLI output bound exceeded ({}); stopping the process", exc.kind)
            return self._error(
                "output_limit",
                "Claude CLI output exceeded the configured bound and the run was stopped.",
            )
        except _SpawnError as exc:
            return self._error("missing_cli", exc.user_message)
        except asyncio.CancelledError:
            raise

        response = self._build_response(parsed, returncode, diagnostics, started)
        if response.finish_reason == "stop" and (
            returncode != 0
            or parsed.result_session_id != fresh_id
            or (parsed.init_session_id is not None and parsed.init_session_id != fresh_id)
        ):
            return self._error("session_mismatch", SESSION_MISMATCH_MESSAGE)
        if response.finish_reason == "stop" and not (response.content or "").strip():
            return self._error("cli_error", "Claude CLI returned no answer to the continuation.")
        if response.finish_reason == "stop" and parsed.session_id:
            response.provider_state = self._build_session_state(
                cli=cli,
                model=effective_model,
                session_id=parsed.session_id,
                context=context,
                identity=identity,
            )
        elif (
            response.finish_reason == "error"
            and response.error_kind in _PRE_GENERATION_REJECTION_KINDS
            and parsed.session_id
        ):
            # The seed was refused before generation: the CLI still created its
            # native session, confirmed the id, and may have recorded the seed
            # input. Record the new binding so the conversation can resume from
            # that session once the condition clears.
            response.provider_state = self._build_session_state(
                cli=cli,
                model=effective_model,
                session_id=parsed.session_id,
                context=context,
                identity=identity,
            )
        return response

    # ------------------------------------------------------------------ #
    # Subprocess execution
    # ------------------------------------------------------------------ #
    def _resolve_cli_executable(self) -> str:
        """Resolve the CLI to an absolute path, searching user-local install dirs.

        The gateway service PATH may omit the user's local install directory
        (e.g. ``~/.local/bin``), so a bare ``claude`` is searched there too before
        falling back to the ambient PATH. A configured absolute path is used as-is.
        """
        resolved = resolve_claude_cli_command(self.command)
        if resolved is not None:
            return resolved
        command = self.command or "claude"
        if os.path.isabs(command):
            raise _SpawnError(
                f"Claude CLI executable not found at the configured path: {command}. "
                "Set providers.claude_cli.command to the installed `claude`."
            )
        raise _SpawnError(
            f"Claude CLI executable not found: {command}. Install Claude Code or set "
            "providers.claude_cli.command to its full path."
        )

    async def _run_completion(
        self,
        argv: list[str],
        prompt: str,
        system_prompt: str | None,
        watchdog: _ResponseIdleWatchdog,
        executable: str | None = None,
    ) -> tuple[_ParsedStream, int | None, list[str]]:
        executable = executable or self._resolve_cli_executable()
        env = clean_claude_cli_env(os.environ)
        # Ensure the resolved CLI (and any helpers it needs) stay findable even when the
        # gateway service PATH omits the user's local install directory.
        executable_dir = os.path.dirname(executable)
        env["PATH"] = _build_cli_path(env.get("PATH"), executable_dir)
        argv = [executable, *argv[1:]]
        # The trusted system prompt is passed via a 0600 temp file so its text never
        # appears on the command line; it is removed after the run regardless of outcome.
        system_file = self._write_system_prompt_file(system_prompt) if system_prompt is not None else None
        if system_file is not None:
            argv = [*argv, "--system-prompt-file", str(system_file)]
        try:
            tree = await spawn_process_tree(
                argv,
                cwd=self.cwd,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                capture_output=True,
                # asyncio pipe readers cap lines at 64 KiB by default, but the CLI's
                # single-line JSON stream legitimately exceeds that. The reader
                # compares its limit against the line without the trailing newline,
                # so MAX_LINE_BYTES still admits every line the explicit
                # MAX_LINE_BYTES check in _read_stream accepts (total bytes, newline
                # included); anything larger is rejected by that check.
                reader_limit=MAX_LINE_BYTES,
            )
            proc = tree.process
            diagnostics: list[str] = []
            try:
                # Waiting on the CLI now: arm the response-idle window for the
                # first response (the prompt handshake and every later read
                # move it).
                watchdog.arm()
                await self._write_prompt(proc, prompt, watchdog)
                parsed = await self._read_stream(proc, diagnostics, watchdog)
                returncode = await self._wait_for_exit(proc, watchdog)
                return parsed, returncode, diagnostics
            finally:
                await self._finish_tree(tree)
        finally:
            if system_file is not None:
                with suppress(OSError):
                    os.unlink(system_file)

    def _write_system_prompt_file(self, text: str) -> str:
        """Write the trusted system prompt to a 0600 temp file; return its path."""
        fd, path = tempfile.mkstemp(prefix="nanobot-claude-cli-sysprompt-", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(path, 0o600)
        return path

    @staticmethod
    def _write_secret_file(prefix: str, content: str) -> str:
        """Write turn-secret content (the bridge MCP config with its token) to a
        0600 temp file; return its path."""
        fd, path = tempfile.mkstemp(prefix=prefix, suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.chmod(path, 0o600)
        return path

    async def _write_prompt(self, proc: asyncio.subprocess.Process, prompt: str, watchdog: _ResponseIdleWatchdog) -> None:
        stdin = proc.stdin
        if stdin is None:
            raise _SpawnError("Claude CLI stdin was not available for prompt delivery.")
        remaining = watchdog.remaining()
        if remaining <= 0:
            raise _DeadlineExceededError()
        try:
            stdin.write(prompt.encode("utf-8"))
            await asyncio.wait_for(stdin.drain(), timeout=_wait_timeout(remaining))
            # ``close()`` is synchronous (returns None) in some asyncio versions and
            # returns a future in others; handle both so the CLI reliably sees EOF.
            close_result = stdin.close()
            if close_result is not None:
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(close_result, timeout=5.0)
        except asyncio.TimeoutError as exc:
            raise _DeadlineExceededError() from exc
        # The CLI consumed the prompt: the handshake is done, so a fresh window
        # now bounds the wait for its first response.
        watchdog.arm()

    async def _read_stream(
        self,
        proc: asyncio.subprocess.Process,
        diagnostics: list[str],
        watchdog: _ResponseIdleWatchdog,
    ) -> _ParsedStream:
        stdout = proc.stdout
        if stdout is None:
            raise _SpawnError("Claude CLI stdout was not available for result parsing.")
        stderr_task = asyncio.ensure_future(self._read_stderr(proc, diagnostics, watchdog))
        parsed = _ParsedStream()
        total_bytes = 0
        line_count = 0
        # The readline is a shielded task so the response-idle window can be
        # re-evaluated between waits: a fixed per-wait timeout captured while
        # armed would fire even after the window is disarmed for an in-flight
        # bridge tool call (or, conversely, an unbounded wait would miss a
        # re-armed window expiring mid-wait). Bounded re-evaluation polls:
        # while disarmed the waits stay short (the call's own toolTimeoutS
        # bounds it); while armed each chunk is capped at the time left on the
        # window, so an expired window is detected on the next chunk.
        line_task = asyncio.ensure_future(stdout.readline())
        try:
            while True:
                while not line_task.done():
                    remaining = watchdog.remaining()
                    if remaining <= 0:
                        raise _DeadlineExceededError()
                    wait_s = _wait_timeout(min(remaining, _READ_POLL_S))
                    try:
                        await asyncio.wait_for(asyncio.shield(line_task), timeout=wait_s)
                    except asyncio.TimeoutError:
                        # The chunk elapsed (or the window was disarmed for a
                        # bridge tool call): re-evaluate instead of failing
                        # outright.
                        continue
                    except ValueError:
                        # A reader error: break to the single consume point
                        # below, which maps overruns to the bounded-output
                        # error and re-raises anything else.
                        break
                # The line is in hand (or the reader failed): accept it even if
                # the window has since expired (the record was produced), and
                # start the next read before processing this one.
                try:
                    line_bytes = line_task.result()
                except ValueError as exc:
                    if not _is_reader_overrun(exc):
                        raise
                    # The reader's own line guard fired before the explicit
                    # MAX_LINE_BYTES check below could; report it through the
                    # same bounded-output error instead of a raw ValueError.
                    raise _StreamBoundError("line_size") from exc
                line_task = asyncio.ensure_future(stdout.readline())
                if not line_bytes:
                    # The CLI closed its output: terminal protocol output. A fresh
                    # window now bounds the process-exit wait.
                    watchdog.arm()
                    break
                line_count += 1
                if line_count > MAX_STREAM_LINES:
                    raise _StreamBoundError("line_count")
                total_bytes += len(line_bytes)
                if total_bytes > self.max_output_bytes:
                    raise _StreamBoundError("bytes")
                if len(line_bytes) > MAX_LINE_BYTES:
                    raise _StreamBoundError("line_size")
                line = line_bytes.decode("utf-8", errors="replace").rstrip("\n")
                record = _parse_record(line)
                if record is None:
                    # Non-JSON output on the result stream is diagnostics only, and
                    # never counts as response progress (it does not reset the
                    # response-idle window).
                    if len(diagnostics) < DIAGNOSTIC_MAX_LINES:
                        diagnostics.append(line)
                    continue
                # Valid protocol output: reset the response-idle window.
                watchdog.arm()
                parsed.ingest(record)
        finally:
            # Every exit path (break, bound/timeout error, cancellation) must
            # not leave a pending readline behind: cancel it and await the
            # cancellation so the reader is released before the tree is torn
            # down.
            if not line_task.done():
                line_task.cancel()
                with suppress(asyncio.CancelledError):
                    await line_task
            # Short fixed teardown grace, not the response-idle window: a
            # live-but-quiet CLI must not hold this exit open for up to
            # timeoutS before the process tree is terminated.
            await self._drain_stderr(stderr_task)
        return parsed

    async def _read_stderr(
        self,
        proc: asyncio.subprocess.Process,
        diagnostics: list[str],
        watchdog: _ResponseIdleWatchdog,
    ) -> None:
        stderr = proc.stderr
        if stderr is None:
            return
        # stderr is diagnostics only: it is read while the window allows it, but
        # it never counts as response progress and never resets the window.
        # Silence is not the end of stderr — keep draining while the process
        # is alive (and the window allows), so a later burst cannot fill the
        # pipe and block the CLI.
        while True:
            remaining = watchdog.remaining()
            if remaining <= 0:
                break
            try:
                line_bytes = await asyncio.wait_for(stderr.readline(), timeout=min(remaining, 5.0))
            except asyncio.TimeoutError:
                continue
            except ValueError as exc:
                if not _is_reader_overrun(exc):
                    raise
                # stderr is diagnostics only, and the reader already cleared the
                # over-limit line from the pipe buffer; note it and keep draining
                # so one long stderr line cannot wedge the stderr task and delay
                # the turn after stdout finishes.
                if len(diagnostics) < DIAGNOSTIC_MAX_LINES:
                    diagnostics.append("[stderr line exceeds the reader limit]")
                continue
            if not line_bytes:
                break
            if len(diagnostics) < DIAGNOSTIC_MAX_LINES:
                diagnostics.append(line_bytes.decode("utf-8", errors="replace").rstrip("\n"))

    async def _drain_stderr(self, stderr_task: asyncio.Task) -> None:
        """Finish the stderr diagnostics with a short fixed teardown grace.

        The process tree is torn down by ``_finish_tree`` right after this
        returns, so the drain is bounded by a short fixed grace independent
        of the response-idle window and ``timeoutS``: every exit path
        (success, output limit, cancellation) stays prompt even when the CLI
        is still alive but quiet. The continuous drain already read buffered
        stderr as it arrived, so only a brief late flush is captured here.
        """
        if stderr_task.done():
            return
        with suppress(asyncio.TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(stderr_task, timeout=_STDERR_DRAIN_GRACE_S)
        if not stderr_task.done():
            stderr_task.cancel()
            with suppress(asyncio.CancelledError):
                await stderr_task

    async def _wait_for_exit(self, proc: asyncio.subprocess.Process, watchdog: _ResponseIdleWatchdog) -> int | None:
        if proc.returncode is not None:
            return proc.returncode
        # A fresh window started when the stream closed. If a bridge tool call
        # is still settling, the window is disarmed for its duration: that
        # state is bounded by the bridge's own toolTimeoutS (the bridge
        # cancels the in-flight call after that bound), and when the last call
        # settles the watchdog starts a fresh window that then bounds the wait
        # normally. So a disarmed wait is simply re-evaluated in bounded
        # chunks — no arbitrary extra idle budget of its own.
        while True:
            remaining = watchdog.remaining()
            if remaining <= 0:
                raise _DeadlineExceededError()
            wait_s = _READ_POLL_S if remaining == math.inf else max(0.0, remaining)
            try:
                return await asyncio.wait_for(proc.wait(), timeout=wait_s)
            except asyncio.TimeoutError:
                continue

    async def _finish_tree(self, tree: ProcessTree) -> None:
        """Ensure the process and its descendants are cleaned up on every path."""
        proc = tree.process
        try:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
                await asyncio.wait_for(proc.wait(), timeout=5.0)
        except (asyncio.TimeoutError, ProcessLookupError):
            with suppress(Exception):
                await tree.terminate()
        finally:
            tree.finish()

    # ------------------------------------------------------------------ #
    # Response construction
    # ------------------------------------------------------------------ #
    def _build_response(
        self,
        parsed: _ParsedStream,
        returncode: int | None,
        diagnostics: list[str],
        started: float,
    ) -> LLMResponse:
        generation_ms = max(1, int((time.monotonic() - started) * 1000))
        if parsed.saw_result and not parsed.is_error:
            # Prefer the terminal result text; fall back to assistant text only when
            # the result carried none. Never concatenate both (that duplicates text).
            content = parsed.result_text
            if content is None or not content.strip():
                content = parsed.assistant_text.strip()
            usage = _extract_usage(parsed.result_record or {})
            if usage is not None:
                # The context meter is sized by the latest single model call,
                # not by the sum of the turn's internal calls; the terminal
                # aggregate stays the source of the input/output/cache
                # accounting. Without a reliable per-call count the context is
                # published as unknown (None): neither the aggregate nor an
                # earlier call's count is a measurement of this turn's context.
                usage = replace(usage, context_tokens=_latest_call_context_tokens(parsed.last_assistant_usage))
            if content.strip():
                return LLMResponse(
                    content=content,
                    finish_reason="stop",
                    usage=usage,
                    generation_ms=generation_ms,
                )
            # A reply-less successful result means the CLI ended the turn on purpose
            # with no text; report it as a completed empty turn rather than an error.
            return LLMResponse(
                content="",
                finish_reason="stop",
                usage=usage,
                generation_ms=generation_ms,
            )

        # Failure: classify internally and return fixed diagnostic text only. The CLI's
        # own error messages and stderr are never forwarded verbatim — they can carry
        # prompts, paths, or other private output — so only a bounded, fixed status is
        # surfaced to the caller.
        if parsed.saw_result and parsed.is_error and parsed.result_record is not None:
            status = _result_status_text(parsed.result_record)
            if _looks_like_auth_failure(status):
                return self._error(
                    "auth",
                    "Claude CLI is not authenticated on this host. Sign in with `claude auth login`.",
                )
            if _looks_like_session_loss(status):
                return self._error("session_lost", SESSION_LOST_MESSAGE)
            structured = _classify_structured_api_error(parsed.result_record)
            if structured is not None:
                kind, message, extra = structured
                response = self._error(
                    kind,
                    message,
                    error_status_code=extra.get("status_code"),
                    reset_time=extra.get("reset_time"),
                    reset_timezone=extra.get("reset_timezone"),
                )
                if kind in _PRE_GENERATION_REJECTION_KINDS:
                    # The upstream refused before generation: no tool ran and no
                    # partial answer was produced, so the recorded native session
                    # can still be resumed once the condition clears. The refused
                    # input is never blindly replayed on that resume: the runner
                    # keeps only its local error placeholder in the pending delta,
                    # and the CLI's own native session file must prove that input
                    # is already its tail before the new message is sent (see
                    # _resume_prompt). Without that proof the resume fails closed.
                    response.preserve_provider_state_on_error = True
                return response
            return self._error(
                "cli_error",
                "Claude CLI finished with an error before returning a completion.",
            )

        kind, message = _classify_cli_failure(diagnostics, returncode)
        return self._error(kind, message)

    def _error(
        self,
        kind: str,
        message: str,
        *,
        error_status_code: int | None = None,
        reset_time: str | None = None,
        reset_timezone: str | None = None,
        discard_state: bool = False,
    ) -> LLMResponse:
        return LLMResponse(
            content=message,
            finish_reason="error",
            error_kind=kind,
            error_status_code=error_status_code,
            error_should_retry=False,
            error_reset_time=reset_time,
            error_reset_timezone=reset_timezone,
            provider_state_discarded=discard_state,
        )

    def _bad_request(self, message: str) -> LLMResponse:
        return LLMResponse(
            content=message,
            finish_reason="error",
            error_kind="bad_request",
            error_should_retry=False,
        )


class _RequestRefusedError(Exception):
    """A request shape the route refuses to run (fail closed)."""


class _TurnError(Exception):
    """A refused turn with a fixed user-facing kind and message."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        self.message = message
        super().__init__(message)


class _PreflightTimeout(Exception):
    """The bounded identity probe stalled; the completion was never started."""


class _SpawnError(Exception):
    """The CLI could not be started."""

    def __init__(self, user_message: str) -> None:
        self.user_message = user_message
        super().__init__(user_message)


def _prompt_text(message: dict[str, Any]) -> str | None:
    """Return the user-visible text of a message.

    The gateway decorates the current user message with a runtime-context
    suffix (workspace paths, general agent tool policy). Detach that validated
    suffix before accepting the text: the CLI uses its own capability notice
    derived from the authorized tool surface, not from agent scaffolding.
    """
    content = message.get("content")
    meta = message.get("_meta")
    if isinstance(meta, dict):
        marker = meta.get(RUNTIME_CONTEXT_MESSAGE_META)
        if isinstance(marker, dict):
            detached = detach_runtime_context(content, marker)
            if detached is not None:
                content = detached[0]
    return _content_as_prompt(content)


def _content_as_prompt(content: Any) -> str | None:
    """Accept a plain string or a single text block; reject images/structured content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        blocks = [block for block in content if isinstance(block, dict)]
        if len(content) != 1 or len(blocks) != 1:
            return None
        block = blocks[0]
        if block.get("type") != "text" or not isinstance(block.get("text"), str):
            return None
        return block["text"]
    return None


def _parse_record(line: str) -> dict[str, Any] | None:
    """Parse one stream-json line; return ``None`` for non-JSON or non-object lines."""
    stripped = line.strip()
    if not stripped or not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        record = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _result_status_text(record: dict[str, Any]) -> str:
    """Return the CLI's error status text for internal classification only.

    This value is never returned to the caller; it is used solely to detect an
    authentication failure from the terminal result record.
    """
    for key in ("error", "message", "result"):
        value = record.get(key)
        if isinstance(value, str):
            return value
    subtype = record.get("subtype")
    return subtype if isinstance(subtype, str) else ""
