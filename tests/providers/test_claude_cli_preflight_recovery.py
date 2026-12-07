"""First-retry recovery for proven pre-submit failures on the Claude CLI route.

The Dec 6 21:23 incident (chat cb47669c): the user's first Retry click ran a
recovery continuation whose login preflight (``claude auth status``) stalled
past the 20s pre-submit bound, so the turn failed with ``identity_unverified``
before the CLI completion was ever started. The next attempt — with a
responsive preflight — succeeded in the same chat.

The probe is the turn's only pre-submission subprocess: when it times out,
nothing was submitted and no prompt or tool work could have happened, so one
bounded retry of the probe (with the full identity verification repeated) is
safe and cannot replay anything. Every non-timeout outcome — a real auth
failure, unparseable output, an identity that names no user — and a second
stall stay fail-closed on the spot.

No live Claude Code and no authenticated calls: a fake ``claude`` executable
whose ``auth status`` can be made to stall (a marker file stalls the next
probe once; FAKE_STALL_AUTH stalls every probe) records argv, stdin, and
probe counts, and confirms the exact session ids it is given.
"""

import os
import stat

import pytest

from nanobot.providers.base import ProviderCallContext
from nanobot.providers.claude_cli_provider import (
    PREFLIGHT_TIMEOUT_MESSAGE,
    SEED_CONTEXT_HEADER,
    ClaudeCLIProvider,
)
from nanobot.providers.conversation_state import MODEL_ERROR_PLACEHOLDER
from nanobot.utils.helpers import build_assistant_message

_MODEL = "claude_cli/claude-sonnet-4-5-20250929"

# The probe is patched to a 1.0s bound in every test; a stalled probe sleeps
# past it.
_STALL_SECONDS = "1.6"

_PREFLIGHT_FAKE_BODY = (
    'if [ "$1" = "auth" ]; then\n'
    '  mkdir -p "$CLAUDE_CLI_FAKE_DIR"\n'
    '  n=$(cat "$CLAUDE_CLI_FAKE_DIR/auth_count" 2>/dev/null || echo 0)\n'
    '  n=$((n + 1))\n'
    '  echo "$n" > "$CLAUDE_CLI_FAKE_DIR/auth_count"\n'
    '  if [ -n "${FAKE_AUTH_BROKEN:-}" ]; then\n'
    '    echo "not json at all"\n'
    '    exit 0\n'
    '  fi\n'
    '  if [ -n "${FAKE_STALL_AUTH:-}" ]; then\n'
    f'    sleep {_STALL_SECONDS}\n'
    "  fi\n"
    '  if [ -f "$CLAUDE_CLI_FAKE_DIR/stall_next" ]; then\n'
    '    rm -f "$CLAUDE_CLI_FAKE_DIR/stall_next"\n'
    f'    sleep {_STALL_SECONDS}\n'
    "  fi\n"
    '  printf \'{"authMethod":"claude.ai","email":"fake@example.com","orgId":"org-1","configDirectory":"/home/fake/.claude"}\\n\'\n'
    "  exit 0\n"
    "fi\n"
    'mkdir -p "$CLAUDE_CLI_FAKE_DIR/calls"\n'
    'n=$(ls -1 "$CLAUDE_CLI_FAKE_DIR/calls" 2>/dev/null | wc -l | tr -d " ")\n'
    'c="$CLAUDE_CLI_FAKE_DIR/calls/$n"\n'
    'mkdir "$c"\n'
    'printf "%s\\n" "$@" > "$c/args"\n'
    'cat > "$c/stdin"\n'
    'sid="sess-1"\n'
    'provided=$(awk \'/^--session-id$/{getline; print; exit}\' "$c/args")\n'
    'resumed=$(awk \'/^--resume$/{getline; print; exit}\' "$c/args")\n'
    'if [ -n "$resumed" ]; then\n'
    '  sid="$resumed"\n'
    'elif [ -n "$provided" ]; then\n'
    '  sid="$provided"\n'
    'fi\n'
    'printf \'{"type":"system","subtype":"init","session_id":"%s"}\\n\' "$sid"\n'
    'printf \'{"type":"result","subtype":"success","is_error":false,"result":"ok",'
    '"session_id":"%s","usage":{"input_tokens":1,"output_tokens":1}}\\n\' "$sid" "$sid"\n'
)


def _write_fake_cli(path, body: str) -> None:
    path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
    os.chmod(path, stat.S_IRWXU)


def _provider(command: str) -> ClaudeCLIProvider:
    return ClaudeCLIProvider(default_model=_MODEL, command=command)


def _ctx(
    conversation_state=None,
    *,
    recovery: bool = False,
) -> ProviderCallContext:
    return ProviderCallContext(
        conversation_state=conversation_state,
        session_id="webui:chat-1",
        workspace="/tmp/ws",
        claude_recovery_continuation=recovery,
    )


def _auth_probes(out_dir) -> int:
    count_file = out_dir / "auth_count"
    return int(count_file.read_text().strip()) if count_file.exists() else 0


def _completions(out_dir) -> int:
    calls = out_dir / "calls"
    return len(list(calls.iterdir())) if calls.is_dir() else 0


@pytest.fixture(autouse=True)
def _fast_preflight_bound(monkeypatch):
    import nanobot.providers.claude_cli_provider as module

    monkeypatch.setattr(module, "IDENTITY_TIMEOUT_S", 1.0)


async def _fresh_turn(provider, messages, ctx=None) -> None:
    return await provider.chat(
        messages=messages,
        provider_context=ctx if ctx is not None else _ctx(),
    )


# -------------------------------------------------------------------------- #
# First-retry recovery for a proven pre-submit failure
# -------------------------------------------------------------------------- #
async def test_transient_preflight_stall_recovers_with_exactly_one_completion(
    tmp_path, monkeypatch
) -> None:
    """A one-off probe stall must not fail the turn; dispatch is exact-once."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    fake = tmp_path / "claude"
    _write_fake_cli(fake, _PREFLIGHT_FAKE_BODY)
    monkeypatch.setenv("CLAUDE_CLI_FAKE_DIR", str(out_dir))
    (out_dir / "stall_next").write_text("")  # the first probe stalls once
    provider = _provider(str(fake))

    response = await _fresh_turn(
        provider,
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "turn one"},
        ],
    )
    assert response.finish_reason == "stop"
    assert response.content == "ok"
    # The stalled probe was retried once, then the turn proceeded.
    assert _auth_probes(out_dir) == 2
    # Exactly one completion: the prompt was submitted exactly once, never
    # replayed.
    assert _completions(out_dir) == 1
    stdin = (out_dir / "calls" / "0" / "stdin").read_text(encoding="utf-8")
    assert stdin.strip() == "turn one"
    # The recovered turn still records the verified session binding.
    assert response.provider_state is not None
    assert response.provider_state.payload["session_id"] == "sess-1"
    assert "fake@example.com" not in str(response.provider_state.payload["identity"])


async def test_sustained_preflight_stall_fails_closed_after_one_retry(
    tmp_path, monkeypatch
) -> None:
    """A stall that does not clear is ambiguous: one retry, then fail closed."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    fake = tmp_path / "claude"
    _write_fake_cli(fake, _PREFLIGHT_FAKE_BODY)
    monkeypatch.setenv("CLAUDE_CLI_FAKE_DIR", str(out_dir))
    monkeypatch.setenv("FAKE_STALL_AUTH", "1")  # every probe stalls
    provider = _provider(str(fake))

    response = await _fresh_turn(
        provider,
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "turn one"},
        ],
    )
    assert response.finish_reason == "error"
    assert response.error_kind == "identity_unverified"
    # Unresolved after the one retry: the refusal names the concrete check.
    assert response.content == PREFLIGHT_TIMEOUT_MESSAGE
    assert "claude auth status" in response.content
    assert _auth_probes(out_dir) == 2
    # Proven pre-submit: the completion was never started.
    assert _completions(out_dir) == 0
    assert response.provider_state is None


async def test_preflight_verification_failure_is_not_retried(
    tmp_path, monkeypatch
) -> None:
    """A real verification failure fails fast; only a stall earns one retry."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    fake = tmp_path / "claude"
    _write_fake_cli(fake, _PREFLIGHT_FAKE_BODY)
    monkeypatch.setenv("CLAUDE_CLI_FAKE_DIR", str(out_dir))
    monkeypatch.setenv("FAKE_AUTH_BROKEN", "1")  # unparseable attestation
    provider = _provider(str(fake))

    response = await _fresh_turn(
        provider,
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "turn one"},
        ],
    )
    assert response.finish_reason == "error"
    assert response.error_kind == "identity_unverified"
    # The identity check is not weakened or looped: one probe, no retry.
    assert _auth_probes(out_dir) == 1
    assert _completions(out_dir) == 0


# -------------------------------------------------------------------------- #
# Same-chat continuity
# -------------------------------------------------------------------------- #
async def test_resume_keeps_same_native_session_after_recovered_stall(
    tmp_path, monkeypatch
) -> None:
    """A recovered pre-submit stall must not fork or re-record the session."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    fake = tmp_path / "claude"
    _write_fake_cli(fake, _PREFLIGHT_FAKE_BODY)
    monkeypatch.setenv("CLAUDE_CLI_FAKE_DIR", str(out_dir))
    provider = _provider(str(fake))

    first = await _fresh_turn(
        provider,
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "turn one"},
        ],
    )
    assert first.finish_reason == "stop"
    state = first.provider_state
    assert state is not None
    assert state.payload["session_id"] == "sess-1"

    # The next turn's first probe stalls once and is recovered in-turn.
    (out_dir / "stall_next").write_text("")
    second = await provider.chat(
        messages=[
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "turn one"},
            build_assistant_message("ok"),
            {"role": "user", "content": "turn two"},
        ],
        provider_context=_ctx(state.with_pending_messages([
            {"role": "user", "content": "turn two"},
        ])),
    )
    assert second.finish_reason == "stop"
    # Same native session: the stall did not fork or re-record the binding.
    assert second.provider_state is not None
    assert second.provider_state.payload["session_id"] == "sess-1"
    args = (out_dir / "calls" / "1" / "args").read_text(encoding="utf-8").splitlines()
    assert args[args.index("--resume") + 1] == "sess-1"
    stdin = (out_dir / "calls" / "1" / "stdin").read_text(encoding="utf-8")
    # Only the new input was sent — the prior conversation lives in the CLI's
    # own session and nothing was replayed.
    assert stdin.rstrip().endswith("User message:\nturn two")
    # Turn one used one probe; turn two used the stalled probe plus its retry.
    assert _auth_probes(out_dir) == 3
    assert _completions(out_dir) == 2


async def test_same_chat_continues_after_sustained_preflight_failure(
    tmp_path, monkeypatch
) -> None:
    """After an unrecovered pre-submit failure the same chat can still continue.

    Models the incident: the first Retry click failed in the preflight; the
    recorded state is dropped for a failed ordinary turn, and the next explicit
    retry in the same chat opens a fresh, seeded native session instead of
    dead-ending the conversation.
    """
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    fake = tmp_path / "claude"
    _write_fake_cli(fake, _PREFLIGHT_FAKE_BODY)
    monkeypatch.setenv("CLAUDE_CLI_FAKE_DIR", str(out_dir))
    provider = _provider(str(fake))

    first = await _fresh_turn(
        provider,
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "turn one"},
        ],
    )
    assert first.finish_reason == "stop"
    state = first.provider_state
    assert state is not None

    # The retry's preflight does not clear: the turn fails before submission,
    # and the refusal of the recorded state itself marks it for the drop.
    monkeypatch.setenv("FAKE_STALL_AUTH", "1")
    rejected = await provider.chat(
        messages=[
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "turn one"},
            build_assistant_message("ok"),
            {"role": "user", "content": "turn two"},
        ],
        provider_context=_ctx(state.with_pending_messages([
            {"role": "user", "content": "turn two"},
        ])),
    )
    assert rejected.finish_reason == "error"
    assert rejected.error_kind == "identity_unverified"
    assert rejected.provider_state_discarded is True
    assert _completions(out_dir) == 1  # turn one only; nothing was submitted

    # The stall clears. The session dropped the recorded state after the
    # fail-closed refusal; the next explicit retry in the same chat seeds a
    # fresh session from the saved context (never a replay of the old one).
    monkeypatch.delenv("FAKE_STALL_AUTH")
    transcript = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "turn one"},
        build_assistant_message("ok"),
        {"role": "user", "content": "turn two"},
        build_assistant_message(MODEL_ERROR_PLACEHOLDER),
        {"role": "user", "content": "turn three"},
    ]
    third = await provider.chat(
        messages=transcript,
        provider_context=_ctx(None, recovery=True),
    )
    assert third.finish_reason == "stop"
    # A fresh native session, distinct from the abandoned one.
    assert third.provider_state is not None
    fresh_id = third.provider_state.payload["session_id"]
    assert fresh_id != "sess-1"
    args = (out_dir / "calls" / "1" / "args").read_text(encoding="utf-8").splitlines()
    assert args[args.index("--session-id") + 1] == fresh_id
    assert "--resume" not in args
    # The seed is the bounded rendering of the saved context — not a
    # transcript replay, and the failed input is never re-sent standalone.
    stdin = (out_dir / "calls" / "1" / "stdin").read_text(encoding="utf-8")
    assert stdin.startswith(f"{SEED_CONTEXT_HEADER}\n\nUser: turn three")
    assert "User: turn two" in stdin
    assert "Assistant: ok" in stdin
