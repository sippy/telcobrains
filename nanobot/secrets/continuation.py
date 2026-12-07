"""In-process routing identity for a tool request and its approved continuation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ApprovalResumeTarget:
    session_key: str
    session_generation: str
    turn_id: str
    message_id: str | None


@dataclass(frozen=True, slots=True)
class ApprovedSecretContinuation:
    """Minted by the authenticated command, never from an approval API call."""

    request_id: str
    target: ApprovalResumeTarget
