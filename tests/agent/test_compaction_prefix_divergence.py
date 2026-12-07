"""Regression: post-compaction system prompt stays byte-identical at turn boundaries.

2026-12 WebUI incident shape: a session runs an in-turn context_pressure
compaction inside turn 1; the in-turn requests stay cache-warm, but the next
fresh user turn (same on-disk session) re-cached only the system prompt up to
the ``[Archived Context Summary]`` section.

Root cause: the in-turn post-compaction request rendered the replacement
summary into the system prompt stamped with the compaction moment
(``datetime.now().astimezone()``), while the persisted checkpoint carried
``last_active = session.updated_at``. Every later fresh turn rebuilds the
system prompt from the persisted ``_last_summary.last_active``, so the first
divergence between the in-turn request and the next turn's request was the
``last active <timestamp>`` line inside the summary section.

Fix under test: one stable ``last_active`` stamp is computed at commit time
and passed to both the in-turn summary rendering
(``ContextCompactionState``'s summary transcript builder) and the
``SessionSummaryCheckpoint`` that the loop persists, so the system prompt —
and therefore the provider prompt-cache prefix — is identical across the
turn boundary.

Pinned here with a synthetic transcript and a recording stub provider (no
live model traffic):

- The in-turn post-compaction system prompt is byte-identical to the next
  fresh turn's system prompt.
- The persisted ``_last_summary.last_active`` equals the stamp rendered in
  the in-turn prompt.
- The first message-level divergence between the in-turn and next-turn
  requests is measured with sanitized output (index + roles + short text
  prefixes only; transcripts are never printed) and lies strictly after the
  system message.
- Continuation semantics are unchanged: the mid-turn compaction (no fresh
  user input in the unsent delta) resumes with the continuation marker, and
  the next fresh turn does not carry it.
"""

import json
import re
from copy import deepcopy
from types import SimpleNamespace

from loguru import logger

from nanobot.nanobot import Nanobot
from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from nanobot.session.summary import SUMMARY_CONTINUATION_TEXT

SUMMARY_TEXT = "[permanent] Repro summary: gateway cache incident; exec status probe; no files changed."


class RecordingProvider(LLMProvider):
    """Deterministic stub: records sanitized requests, answers by request shape."""

    def __init__(self) -> None:
        super().__init__(provider_name="repro")
        self.requests: list[list[dict]] = []
        self.summary_calls = 0
        self.generation = SimpleNamespace(max_tokens=1000, temperature=0.1, reasoning_effort=None)

    def get_default_model(self) -> str:
        return "repro-model"

    def estimate_prompt_tokens(self, messages, tools, model):
        payload = json.dumps([messages, tools or []], ensure_ascii=False)
        return max(1, len(payload.encode("utf-8")) // 4), "bytes/4"

    @staticmethod
    def _text(message) -> str:
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                block.get("text", "") for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        return ""

    async def chat(self, messages, **kwargs) -> LLMResponse:
        self.requests.append(deepcopy(messages))
        if "Create a compact replacement checkpoint" in self._text(messages[-1]):
            self.summary_calls += 1
            return LLMResponse(content=SUMMARY_TEXT)
        # Two read_file rounds, then finish. Round 1's large assistant body
        # pressures the second request so compaction fires mid-turn.
        seen = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
        if "call-repro-r1" not in seen:
            return LLMResponse(
                content="R" * 9_000,
                tool_calls=[ToolCallRequest(
                    id="call-repro-r1", name="read_file",
                    arguments={"path": "notes2.md"},
                )],
                finish_reason="tool_calls",
            )
        if "call-repro-r2" not in seen:
            return LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(
                    id="call-repro-r2", name="read_file",
                    arguments={"path": "notes2.md"},
                )],
                finish_reason="tool_calls",
            )
        return LLMResponse(content="Repro answer.")


def _summary_section(system_prompt: str) -> str:
    marker = "[Archived Context Summary]"
    assert marker in system_prompt
    return system_prompt.split(marker, 1)[1].strip()


def _rendered_last_active(system_prompt: str) -> str:
    section = _summary_section(system_prompt)
    stamp = section.split("last active ", 1)[1].split(")", 1)[0].strip()
    assert stamp and re.search(r"([+-]\d{2}:\d{2}|Z)$", stamp), "expected a tz-aware stamp"
    return stamp


def _first_divergence(a: list[dict], b: list[dict]) -> int | None:
    """Index of the first (role, text) mismatch, or None when messages match."""
    limit = min(len(a), len(b))
    for index in range(limit):
        sa = (a[index].get("role"), RecordingProvider._text(a[index]))
        sb = (b[index].get("role"), RecordingProvider._text(b[index]))
        if sa != sb:
            return index
    return None if len(a) == len(b) else limit


def _divergence_digest(a: list[dict], b: list[dict], index: int) -> str:
    """Sanitized one-line description of a divergence (no full transcripts)."""
    def brief(messages: list[dict]) -> str:
        message = messages[index]
        text = RecordingProvider._text(message).replace("\n", " ")
        return f"{message.get('role')}:{text[:60]!r}"
    return f"index={index} in_turn={brief(a)} next_turn={brief(b)}"


async def test_in_turn_compaction_keeps_next_turn_system_prompt_identical(
    loop_factory, tmp_path,
):
    (tmp_path / "notes2.md").write_text("M" * 1_000, encoding="utf-8")
    provider = RecordingProvider()
    bot = Nanobot(
        loop_factory(
            provider=provider,
            context_window_tokens=16_000,
            session_ttl_minutes=0,
        )
    )
    key = "repro:compaction"
    try:
        history: list[dict] = []
        for i in range(40):
            pad = "x" * 250
            history.append({"role": "user", "content": f"question {i} {pad}"})
            history.append({"role": "assistant", "content": f"answer {i} {pad}"})
        await bot.sessions.ingest(key, history)

        await bot.run("Turn one: inspect the incident.", session_key=key)
        assert provider.summary_calls >= 1, "context_pressure compaction did not fire"

        turn1_requests = [
            r for r in provider.requests
            if "Create a compact replacement checkpoint" not in RecordingProvider._text(r[-1])
        ]
        assert len(turn1_requests) >= 3, "expected pre-compaction, post-compaction and warm requests"
        pre_compaction, post_compaction, in_turn_warm = turn1_requests[:3]
        # The in-turn requests share the rewritten prefix (cache-warm within the turn).
        assert in_turn_warm[:len(post_compaction)] == post_compaction

        in_turn_system = post_compaction[0]["content"]
        pre_system = pre_compaction[0]["content"]
        # The summary section is appended after the identical base system prompt.
        assert in_turn_system.startswith(pre_system)
        assert "[Archived Context Summary]" not in pre_system
        in_turn_last_active = _rendered_last_active(in_turn_system)
        assert SUMMARY_TEXT in _summary_section(in_turn_system)

        # Mid-turn compaction (no fresh user input in the unsent delta) resumes
        # with the continuation marker.
        assert any(
            m.get("content") == SUMMARY_CONTINUATION_TEXT for m in post_compaction
        )

        # The persisted checkpoint carries the very stamp rendered in-turn.
        snapshot = await bot.sessions.export(key)
        assert snapshot is not None
        persisted = snapshot.metadata["_last_summary"]
        assert persisted["text"] == SUMMARY_TEXT
        assert persisted["last_active"] == in_turn_last_active

        # Next fresh turn, same process, persisted session.
        provider.requests.clear()
        await bot.run("Turn two: what did we learn?", session_key=key)
        next_turn = provider.requests[0]
        next_system = next_turn[0]["content"]
        assert SUMMARY_TEXT in _summary_section(next_system)
        assert _rendered_last_active(next_system) == in_turn_last_active
        # The system prompt — the provider's prompt-cache prefix — is
        # byte-identical across the turn boundary.
        assert in_turn_system == next_system
        # Continuation semantics are unchanged: the next fresh turn does not
        # replay the in-turn resume instruction.
        assert not any(
            m.get("content") == SUMMARY_CONTINUATION_TEXT for m in next_turn
        )

        # Measure (with sanitized output only) where the in-turn and next-turn
        # requests diverge: never in the system prefix.
        divergence = _first_divergence(post_compaction, next_turn)
        assert divergence is not None and divergence > 0, (
            f"requests diverge in the cached prefix: {_divergence_digest(post_compaction, next_turn, divergence or 0)}"
        )
        logger.info(
            "post-compaction vs next-turn first divergence: {}",
            _divergence_digest(post_compaction, next_turn, divergence),
        )
    finally:
        await bot.aclose()
