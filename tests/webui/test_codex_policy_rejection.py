"""Codex safety-policy rejection: synthetic error metadata to the WebUI surface.

Drives only synthetic Codex error metadata (no live provider, no replay of a
rejected request):

1. the Codex parser maps a known policy code to the non-retryable public
   ``policy_rejection`` category with a sanitized provider detail,
2. the turn_end wire event reports "The provider declined this request." and
   carries the exact safe code plus the sanitized provider sentence,
3. the durable recovery state persists both values for the reconnect/reattach
   path, revalidates them at the wire boundary, and keeps the existing
   authorized same-provider manual Continue available,
4. nothing is retried or rerouted automatically, and no other failure kind
   gains the policy display facts.
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from nanobot.agent.turn_delivery import TurnDeliveryFactory
from nanobot.bus.events import InboundMessage
from nanobot.bus.outbound_events import RecoveryStateEvent, TurnEndEvent
from nanobot.bus.queue import MessageBus
from nanobot.providers.fallback_provider import FallbackProvider
from nanobot.providers.openai_codex_provider import (
    OpenAICodexProvider,
    _build_codex_http_error,
    _codex_error_response,
    _CodexHTTPError,
)
from nanobot.session.manager import Session, SessionManager
from nanobot.session.recovery import recovery_state_from_metadata
from nanobot.session.webui_turns import WebuiTurnCoordinator
from nanobot.webui.outbound_wire import encode_recovery_state, encode_turn_end
from nanobot.webui.recovery import RecoveryActionError, RecoveryCoordinator

_SESSION_KEY = "websocket:chat-policy"
_CHAT_ID = "chat-policy"
_POLICY_CODE = "cyber_policy"
_POLICY_MESSAGE = (
    "This request was declined because it was assessed to describe a cyberattack technique."
)


def _synthetic_policy_body(message: object = _POLICY_MESSAGE) -> str:
    return json.dumps({
        "error": {
            "type": "invalid_request",
            "code": _POLICY_CODE,
            "message": message,
            "param": None,
        }
    })


def _policy_http_error(message: object = _POLICY_MESSAGE) -> _CodexHTTPError:
    return _build_codex_http_error(400, httpx.Headers(), _synthetic_policy_body(message))


@pytest.mark.asyncio
async def test_codex_policy_rejection_reaches_turn_end_and_durable_reconnect() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        bus = MessageBus()
        sessions = SessionManager(Path(workspace))
        session = Session(key=_SESSION_KEY, updated_at=datetime.now())
        session.metadata["webui"] = True
        session.messages.append({"role": "user", "content": "synthetic input"})
        sessions.save(session)

        recovery = RecoveryCoordinator(sessions, bus)
        coordinator = WebuiTurnCoordinator(
            bus=bus,
            sessions=sessions,
            schedule_background=lambda coro: coro.close(),
            recovery=recovery,
        )
        with coordinator.connected():
            msg = InboundMessage(
                channel="websocket", sender_id="user", chat_id=_CHAT_ID,
                content="synthetic input",
                metadata={"webui": True, "webui_turn_id": "turn-policy"},
            )
            delivery = TurnDeliveryFactory(bus).create(msg, _SESSION_KEY)
            delivery.record_stop_reason(
                "error",
                failure_error_kind="policy_rejection",
                failure_code=_POLICY_CODE,
                failure_detail=_POLICY_MESSAGE,
            )
            await delivery.complete(None, publish_completion=True)

        outbounds = [bus.outbound.get_nowait() for _ in range(bus.outbound_size)]
        turn_end = next(out.event for out in outbounds if isinstance(out.event, TurnEndEvent))
        assert turn_end.outcome == "failed"
        assert turn_end.failure_kind == "model"
        assert turn_end.failure_error_kind == "policy_rejection"
        assert turn_end.failure_message == "The provider declined this request."
        assert turn_end.failure_code == _POLICY_CODE
        assert turn_end.failure_detail == _POLICY_MESSAGE

        # Live wire projection keeps the exact safe code and provider sentence.
        payload = encode_turn_end(_CHAT_ID, turn_end, {"webui_turn_id": "turn-policy"})
        assert payload["failure_error_kind"] == "policy_rejection"
        assert payload["failure_code"] == _POLICY_CODE
        assert payload["failure_detail"] == _POLICY_MESSAGE
        assert payload["failure_message"] == "The provider declined this request."

        # Durable recovery state is persisted and announced.
        recovery_event = next(
            out.event for out in outbounds if isinstance(out.event, RecoveryStateEvent)
        )
        assert recovery_event.status == "awaiting_user"
        assert recovery_event.reason == "model_request_failed"
        # Nothing is retried automatically, but an eligible manual Continue
        # (same provider/model, user-initiated) remains available.
        assert recovery_event.can_continue is not False
        assert recovery_event.failure_error_kind == "policy_rejection"
        assert recovery_event.failure_code == _POLICY_CODE
        assert recovery_event.failure_detail == _POLICY_MESSAGE

        # Reconnect/reattach: the session projection re-reads the persisted
        # state and the wire encodes the same safe values.
        stored = await sessions.state.get(_SESSION_KEY)
        state = recovery_state_from_metadata(stored.metadata)
        assert state is not None
        assert state["status"] == "awaiting_user"
        assert state.get("can_continue") is not False
        assert state["failure_code"] == _POLICY_CODE
        assert state["failure_detail"] == _POLICY_MESSAGE
        reattached = encode_recovery_state(
            _CHAT_ID,
            RecoveryStateEvent(
                status=state["status"],
                recovery_id=state["recovery_id"],
                reason=state["reason"],
                attempts=state["attempts"],
                can_continue=state.get("can_continue"),
                failure_error_kind=state.get("failure_error_kind"),
                failure_code=state.get("failure_code"),
                failure_detail=state.get("failure_detail"),
            ),
        )
        assert reattached["failure_code"] == _POLICY_CODE
        assert reattached["failure_detail"] == _POLICY_MESSAGE

        # An eligible manual continue is accepted and transitions to the
        # existing manual recovery path (same provider/model, user-initiated;
        # nothing is retried automatically).
        next_state = await recovery.handle_action(
            "continue",
            {"chat_id": _CHAT_ID, "recovery_id": state["recovery_id"]},
        )
        assert next_state["status"] == "resuming"
        assert next_state["reason"] == "user_confirmed"


@pytest.mark.asyncio
async def test_policy_detail_is_revalidated_at_the_recovery_boundary() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        sessions = SessionManager(Path(workspace))
        bus = MessageBus()
        coordinator = RecoveryCoordinator(sessions, bus)
        session = Session(key=_SESSION_KEY, updated_at=datetime.now())
        session.metadata["webui"] = True
        session.messages.append({"role": "user", "content": "synthetic input"})
        sessions.save(session)

        # A raw, un-sanitized provider body and an unsafe code token must be
        # dropped before persistence.
        raw_detail = "declined: api_key: sk-ProjAbc1234567890123456789 and \u0001control\u0002 chars"
        await coordinator.turn_completed(
            _SESSION_KEY,
            failure_kind="model",
            failure_error_kind="policy_rejection",
            failure_code="CYBER_POLICY\n",
            failure_detail=raw_detail,
        )
        stored = await sessions.state.get(_SESSION_KEY)
        state = recovery_state_from_metadata(stored.metadata)
        assert state is not None
        assert state["failure_error_kind"] == "policy_rejection"
        assert "failure_code" not in state
        assert "failure_detail" not in state

        # A sanitized value on a foreign kind must not be exposed either.
        await coordinator.turn_completed(
            _SESSION_KEY,
            failure_kind="model",
            failure_error_kind="connection",
            failure_code=_POLICY_CODE,
            failure_detail=_POLICY_MESSAGE,
        )
        stored = await sessions.state.get(_SESSION_KEY)
        state = recovery_state_from_metadata(stored.metadata)
        assert state["failure_error_kind"] == "connection"
        assert "failure_code" not in state
        assert "failure_detail" not in state


@pytest.mark.asyncio
async def test_ineligible_policy_recovery_cannot_execute_continue() -> None:
    """Without a resumable user turn the manual Continue stays blocked."""
    ineligible_key = "websocket:chat-policy-ineligible"
    with tempfile.TemporaryDirectory() as workspace:
        sessions = SessionManager(Path(workspace))
        bus = MessageBus()
        coordinator = RecoveryCoordinator(sessions, bus)
        session = Session(key=ineligible_key, updated_at=datetime.now())
        session.metadata["webui"] = True
        # No user message: the ordinary eligibility rule fails.
        sessions.save(session)

        await coordinator.turn_completed(
            ineligible_key,
            failure_kind="model",
            failure_error_kind="policy_rejection",
            failure_code=_POLICY_CODE,
            failure_detail=_POLICY_MESSAGE,
        )
        stored = await sessions.state.get(ineligible_key)
        state = recovery_state_from_metadata(stored.metadata)
        assert state is not None
        assert state["status"] == "awaiting_user"
        assert state["can_continue"] is False

        with pytest.raises(RecoveryActionError):
            await coordinator.handle_action(
                "continue",
                {"chat_id": "chat-policy-ineligible", "recovery_id": state["recovery_id"]},
            )


def test_turn_end_wire_scopes_policy_details_to_the_policy_kind() -> None:
    payload = encode_turn_end(
        _CHAT_ID,
        TurnEndEvent(
            outcome="failed",
            failure_kind="model",
            failure_error_kind="connection",
            failure_code=_POLICY_CODE,
            failure_detail=_POLICY_MESSAGE,
        ),
        {},
    )
    assert "failure_code" not in payload
    assert "failure_detail" not in payload


@pytest.mark.asyncio
async def test_synthetic_codex_rejection_is_neither_retried_nor_rerouted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider makes exactly one request and the fallback is never built."""
    requests: list[str] = []

    async def fake_request(url: str, headers: dict[str, str], body: dict[str, Any], **_kwargs: Any) -> Any:
        requests.append(url)
        raise _policy_http_error()

    monkeypatch.setattr("nanobot.providers.openai_codex_provider._request_codex", fake_request)
    provider = OpenAICodexProvider(default_model="gpt-5.6-sol")
    try:
        response = await provider.chat_stream_with_retry(
            [{"role": "user", "content": "synthetic input"}],
            model="gpt-5.6-sol",
            max_tokens=1024,
            retry_mode="standard",
        )
    finally:
        await provider.aclose()

    assert len(requests) == 1
    assert response.error_kind == "policy_rejection"
    assert response.error_should_retry is False
    assert response.error_detail == _POLICY_MESSAGE

    built: list[Any] = []

    def factory(preset: Any) -> Any:
        built.append(preset)
        raise AssertionError("fallback provider must never be built for a policy rejection")

    wrapper = FallbackProvider(
        primary=provider,
        fallback_presets=[type("Preset", (), {"model": "fallback/model"})()],
        provider_factory=factory,
    )
    wrapper_response = await wrapper.chat(
        messages=[{"role": "user", "content": "synthetic input"}],
        model="gpt-5.6-sol",
    )
    # The wrapper issued exactly one request itself (no retry) and never
    # built the fallback provider for the policy rejection.
    assert len(requests) == 2
    assert built == []
    assert wrapper_response.finish_reason == "error"
    assert wrapper_response.error_kind == "policy_rejection"
    assert wrapper_response.error_code == _POLICY_CODE
    assert wrapper_response.error_should_retry is False
    assert wrapper_response.error_detail == _POLICY_MESSAGE
