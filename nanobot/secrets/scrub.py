"""Redaction of secret values and lease keys.

``scrub`` removes a value and its standard encoded forms (literal, base64,
URL-encoded) from a string. It is applied to tool output, durable history and
log content so that a secret value or a freshly issued lease key never lands in
a durable artefact.

Limitations (reported, not silently assumed away):

- Only the literal, standard/URL-safe base64 and percent-encodings are covered.
  Arbitrary re-encodings (rot13, char-splitting, custom codecs) are not.
- Encoded forms of very short values (< 3 bytes) are skipped to avoid redacting
  unrelated text; the literal form is always scrubbed.
"""

from __future__ import annotations

import base64
import threading
import urllib.parse
from collections.abc import Iterable

REDACTED = "[REDACTED]"
_MIN_ENCODED_LEN = 3


def value_forms(value: str) -> list[str]:
    """Return the redactable forms of *value* (literal + standard encodings)."""
    if not value:
        return []
    raw = value.encode("utf-8")
    forms = [value]
    if len(value) >= _MIN_ENCODED_LEN:
        forms.append(base64.b64encode(raw).decode("ascii"))
        forms.append(base64.urlsafe_b64encode(raw).decode("ascii"))
        forms.append(urllib.parse.quote(raw, safe=""))
    return [f for f in forms if f]


def scrub(text: str, values: "Iterable[str]") -> str:
    """Remove every redactable form of each value in *values* from *text*."""
    if not text or not values:
        return text
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        for form in value_forms(value):
            if form not in seen:
                seen.add(form)
                ordered.append(form)
    ordered.sort(key=len, reverse=True)
    for form in ordered:
        if form in text:
            text = text.replace(form, REDACTED)
    return text


class Scrubber:
    """A small, thread-safe set of values to redact across a session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: set[str] = set()

    def add(self, value: str) -> None:
        if not value:
            return
        with self._lock:
            self._values.add(value)

    def remove(self, value: str) -> None:
        with self._lock:
            self._values.discard(value)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()

    @property
    def values(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._values)

    def scrub(self, text: str) -> str:
        return scrub(text, self.values)


def scrub_durable(text: str) -> str:
    """Redact tracked secret values/keys from a durable or log-bound string.

    Backed by the process-wide service scrubber. The service is resolved via
    :func:`nanobot.secrets.service.resolve_secret_service`, which returns an
    explicit ``None`` when secret leases are unavailable; in that case (and
    when no value/key is registered) *text* is returned unchanged. Any other
    fault is propagated to the caller rather than swallowed on a persistence
    path: a redaction failure must never be hidden by silently writing the
    original text. The lazy import avoids a circular dependency with
    :mod:`nanobot.secrets.service`.
    """
    if not text:
        return text
    from nanobot.secrets.service import resolve_secret_service

    service = resolve_secret_service()
    if service is None:
        return text
    if not service.scrubber.values:
        return text
    return scrub(text, service.scrubber.values)
