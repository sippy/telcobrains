# pyright: reportIncompatibleMethodOverride=false

"""The ``secret_lease`` tool: request a scoped, single-use credential lease.

The model names a secret and a purpose; on success it receives ``{socket, key}``
(the *intended transient result*). The plaintext value is never returned here --
it is delivered only over the private unix socket to the tool's child process.
"""

from __future__ import annotations

import json
from typing import Any

from nanobot.agent.tools.base import Tool, ToolResult, tool_parameters
from nanobot.agent.tools.context import current_request_context, current_request_session_key
from nanobot.agent.tools.schema import IntegerSchema, StringSchema, tool_parameters_schema
from nanobot.bus.outbound_events import SecretApprovalRequestedEvent
from nanobot.bus.queue import MessageBus
from nanobot.secrets.continuation import ApprovalResumeTarget
from nanobot.secrets.errors import SecretError
from nanobot.secrets.service import SecretService
from nanobot.webui.session_identity import is_valid_webui_chat_id, webui_session_key

_SECRET_LEASE_PARAMETERS = tool_parameters_schema(
    name=StringSchema("Name of the secret to lease (see /secret or the secret list)."),
    purpose=StringSchema("One short sentence on why this secret is needed now."),
    ttl=IntegerSchema(
        description="Requested lease TTL in seconds; clamped to the secret's maximum TTL.",
        minimum=1,
    ),
    required=["name", "purpose"],
    description=(
        "Request a short-lived, single-use lease for a named secret. On success it "
        "returns {socket, key, expires_in}; pass the key to nbsecret to retrieve the "
        "value for the command that needs it."
    ),
)


@tool_parameters(_SECRET_LEASE_PARAMETERS)
class SecretLeaseTool(Tool):
    """Grant the agent a scoped, single-use, time-limited secret lease."""

    _scopes = {"core"}

    def __init__(self, service: SecretService, bus: MessageBus | None = None) -> None:
        self._service = service
        self._bus = bus

    @classmethod
    def enabled(cls, ctx) -> bool:
        return ctx.secret_service is not None

    @classmethod
    def create(cls, ctx) -> Tool:
        return cls(ctx.secret_service, ctx.bus)

    @property
    def name(self) -> str:
        return "secret_lease"

    @property
    def description(self) -> str:
        return (
            "Request a short-lived, single-use lease for a named secret. Returns "
            "{socket, key, expires_in}; the value itself is retrieved with nbsecret "
            "and is never shown in chat, files or logs."
        )

    @property
    def read_only(self) -> bool:
        return False

    async def execute(
        self,
        name: str = "",
        purpose: str = "",
        ttl: int | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        if not name:
            return ToolResult.error("secret_lease: 'name' is required.")
        if not purpose:
            return ToolResult.error("secret_lease: 'purpose' is required.")

        request_context = current_request_context()
        requester = self._requester(request_context)
        session_key = current_request_session_key()
        resume_target = None
        if (
            request_context is not None and request_context.can_resume_secret_approval
            and request_context.channel == "websocket"
            and is_valid_webui_chat_id(request_context.chat_id)
            and session_key is not None and session_key == webui_session_key(request_context.chat_id)
            and request_context.session_generation and request_context.turn_id
        ):
            resume_target = ApprovalResumeTarget(
                session_key, request_context.session_generation,
                request_context.turn_id, request_context.message_id,
            )
        try:
            outcome = self._service.request_or_lease(
                name, purpose, ttl, session_key=session_key, requester=requester,
                resume_target=resume_target,
            )
        except SecretError as exc:  # missing master key, integrity, lease failure
            return ToolResult.error(f"secret_lease: {exc}", error_code="secret_lease_failed")

        if outcome.outcome == "pending":
            if (
                self._bus is not None and request_context is not None
                and request_context.channel == "websocket"
                and is_valid_webui_chat_id(request_context.chat_id)
                and session_key == webui_session_key(request_context.chat_id)
                and outcome.request_id is not None and outcome.request_expires_at is not None
            ):
                await self._bus.publish_event(
                    SecretApprovalRequestedEvent(
                        request_id=outcome.request_id, name=outcome.name,
                        purpose=self._service.scrubber.scrub(outcome.purpose),
                        expires_at=outcome.request_expires_at,
                    ),
                    channel="websocket", chat_id=request_context.chat_id,
                )
            return ToolResult(
                "Secret approval is required before a lease can be issued.\n"
                f"Request id: {outcome.request_id}\n"
                "The user must run `/secret approve "
                f"{outcome.request_id}` (or `/secret deny {outcome.request_id}`). "
                "Do not call secret_lease again until the user approves."
            )
        if outcome.outcome == "denied":
            return ToolResult.error(
                f"secret_lease: secret {name!r} is not available: {outcome.reason}",
                error_code="secret_lease_denied",
            )

        payload = {
            "name": outcome.name,
            "socket": str(outcome.socket),
            "key": outcome.key,
            "expires_in": outcome.ttl,
            "purpose": outcome.purpose,
        }
        usage = (
            "Use it with nbsecret (key via stdin, never argv), for example:\n"
            "  printf '%s\\n' \"$KEY\" | nbsecret get \"$SOCK\" > value\n"
            "The lease is single-use: one unlock consumes it."
        )
        return ToolResult(json.dumps(payload) + "\n\n" + usage)

    @staticmethod
    def _requester(request_context) -> str:
        if request_context is None:
            return ""
        parts = [request_context.channel or "", str(request_context.sender_id or "")]
        return ":".join(p for p in parts if p) or "agent"
