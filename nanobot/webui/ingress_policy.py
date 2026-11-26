"""Business limits for inbound WebUI messages and attachments.

The WebSocket channel owns its raw frame limit. This module owns semantic
limits inside a decoded WebUI message: message text is bounded by the
transport frame budget minus a reserve for the JSON envelope, so the
existing transport budget remains the limiting mechanism and a frame that
fits always has room for policy-valid content.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from nanobot.channels.websocket.attachment_policy import AttachmentIngressLimits

MessageRejection = Literal["text_too_large"]


@dataclass(frozen=True)
class WebUIIngressPolicy:
    """Limits applied after the channel has decoded the transport envelope."""

    # The channel's raw WebSocket frame budget (``maxMessageBytes``).
    max_frame_bytes: int
    attachments: AttachmentIngressLimits = field(default_factory=AttachmentIngressLimits)
    # Covers JSON keys, IDs, attachment names, MIME prefixes, mentions, and
    # other non-content fields when the browser estimates whether a frame fits.
    envelope_reserve_bytes: int = 64 * 1024

    @property
    def max_text_bytes(self) -> int:
        """Message text budget derived from the transport frame budget."""
        return max(0, self.max_frame_bytes - self.envelope_reserve_bytes)

    def validate_text(self, content: str) -> MessageRejection | None:
        if len(content.encode("utf-8")) > self.max_text_bytes:
            return "text_too_large"
        return None

    def bootstrap_limits(self) -> dict[str, object]:
        return {
            "transport": {
                "max_frame_bytes": self.max_frame_bytes,
                "envelope_reserve_bytes": self.envelope_reserve_bytes,
            },
            "message": {"max_text_bytes": self.max_text_bytes},
            "attachments": {
                "max_count": self.attachments.max_count,
                "max_file_bytes": self.attachments.max_file_bytes,
                "max_total_bytes": self.attachments.max_total_bytes,
            },
        }

    def minimum_frame_bytes(self) -> int:
        """Smallest frame budget that leaves room for one byte of text."""
        return self.envelope_reserve_bytes + 1
