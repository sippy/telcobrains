"""WebUI-only ingress authorization for the ``/secret`` command (v1).

The command is a privilege surface (it grants credential access), so it
requires gateway-minted proof that the message arrived through the
authenticated WebUI message route, plus an exact session binding. Everything
fails closed; there is no fallback admission.

A message is authorized only when, in order:

1. **WebUI channel** — the channel is ``websocket`` (the WebUI channel). Every
   other channel (Telegram, system/agent, subagent, local CLI, unknown
   channels) is refused: secret approvals live in the WebUI, never in chat
   transports.
2. **Authenticated WebUI ingress provenance** — the message carries the
   ``INBOUND_META_WEBUI_TRUSTED`` capability (a ``WebUITrusted`` instance)
   minted by the gateway WebUI message route
   (``WebUICommandRouter._dispatch_message_once``) *after* the authenticated
   WebUI handshake: the sending connection is in ``endpoint.webui_connections``
   (WebUI-audience bootstrap token or trusted proxy) and the capability binds
   the exact admitted chat. The check is a typed ``isinstance`` — a raw or
   programmatic bus publish, the legacy frame route, automation traffic or any
   client-supplied metadata carries at most an ordinary JSON-shaped dict under
   this key, which is never accepted even when its chat id matches. A generic
   channel-admission marker, allowlist entry or raw envelope field alone is
   never accepted as provenance.
3. **Chat binding** — the marker binds the message to the chat the route
   admitted (``chat_id`` must match the inbound message and be a valid WebUI
   chat id), so the provenance cannot be carried across chats.
4. **Session binding** — the command must run in exactly that chat's WebUI
   session: the dispatcher session key must equal ``websocket:<chat_id>``.
   ``session_key_override`` diversions and foreign sessions are refused, so a
   request can only be resolved in the WebUI conversation that created it.

The user-turn gate (agent-, system-, automation- and subagent-origin
rejection) runs in the command handler before this authorization; together
they mean only a human typing into an authenticated WebUI conversation can
approve, deny or revoke secret access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from nanobot.bus.events import (
    INBOUND_META_WEBUI_TRUSTED,
    InboundMessage,
    WebUITrusted,
)
from nanobot.webui.session_identity import is_valid_webui_chat_id, webui_session_key

# The single supported transport: the WebUI (websocket) channel.
SECRET_COMMAND_CHANNEL = "websocket"

SecretIngressReason = Literal[
    "ok",
    "unsupported-channel",
    "not-admitted",
    "session-not-bound",
]


@dataclass(frozen=True)
class IngressDecision:
    """Authorization outcome for one ``/secret`` command message."""

    reason: SecretIngressReason
    # The bound WebUI session (``websocket:<chat_id>``) when reason is "ok".
    session_key: str | None = None


def authorize_secret_command(msg: InboundMessage, session_key: str) -> IngressDecision:
    """Fail-closed ingress authorization for a ``/secret`` command message.

    *session_key* is the session key the dispatcher actually runs the command
    in (the same session key the ``secret_lease`` tool uses).
    """
    if msg.channel != SECRET_COMMAND_CHANNEL:
        return IngressDecision(reason="unsupported-channel")

    provenance = msg.metadata.get(INBOUND_META_WEBUI_TRUSTED)
    # Only the live gateway-minted WebUITrusted capability authorizes. A raw or
    # programmatic event carries at most a JSON-shaped dict under this key (or a
    # marker that degraded to a dict across a JSON boundary); that is never a
    # WebUITrusted, so it is refused even when the chat id matches.
    if not isinstance(provenance, WebUITrusted) or provenance.chat_id != msg.chat_id:
        return IngressDecision(reason="not-admitted")
    if not is_valid_webui_chat_id(msg.chat_id):
        return IngressDecision(reason="not-admitted")

    bound_session = webui_session_key(msg.chat_id)
    if session_key != bound_session:
        return IngressDecision(reason="session-not-bound")
    return IngressDecision(reason="ok", session_key=bound_session)
