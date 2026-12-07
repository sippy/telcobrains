"""Tests for secret/key redaction across the literal and standard encodings."""

from __future__ import annotations

import base64
import urllib.parse

import pytest

from nanobot.secrets.scrub import REDACTED, Scrubber, scrub, scrub_durable, value_forms


def test_value_forms_cover_literal_and_encodings():
    value = "hunter2-password"
    forms = value_forms(value)
    assert value in forms
    assert base64.b64encode(value.encode()).decode() in forms
    assert base64.urlsafe_b64encode(value.encode()).decode() in forms
    assert urllib.parse.quote(value.encode(), safe="") in forms


def test_scrub_removes_literal_and_encodings():
    value = "s3cret-value"
    text = (
        f"literal {value} "
        f"b64 {base64.b64encode(value.encode()).decode()} "
        f"url {urllib.parse.quote(value.encode(), safe='')}"
    )
    out = scrub(text, [value])
    assert value not in out
    assert base64.b64encode(value.encode()).decode() not in out
    assert REDACTED in out


def test_scrub_short_value_only_literal():
    # Values < 3 bytes only scrub the literal, not their encodings.
    value = "ab"
    assert value_forms(value) == ["ab"]
    assert scrub("x ab y", [value]) == f"x {REDACTED} y"


def test_scrub_empty_and_noop():
    assert scrub("", ["x"]) == ""
    assert scrub("hello", []) == "hello"
    assert scrub("no secrets here", ["not-present"]) == "no secrets here"


def test_scrubber_accumulates_and_clears():
    s = Scrubber()
    s.add("alpha")
    s.add("beta")
    assert s.values == frozenset({"alpha", "beta"})
    out = s.scrub("alpha and beta")
    assert "alpha" not in out and "beta" not in out
    s.remove("alpha")
    assert "alpha" in s.scrub("alpha and beta")
    s.clear()
    assert s.scrub("alpha and beta") == "alpha and beta"


def test_scrub_durable_redacts_via_service(monkeypatch):
    """scrub_durable routes through the process service scrubber."""
    from types import SimpleNamespace

    import nanobot.secrets.service as service_module

    service = SimpleNamespace(scrubber=Scrubber())
    service.scrubber.add("durable-key")
    monkeypatch.setattr(service_module, "resolve_secret_service", lambda: service)
    out = scrub_durable("k=durable-key")
    assert "durable-key" not in out
    assert REDACTED in out


def test_scrub_durable_noop_when_service_none(monkeypatch):
    """An explicitly-None service (leases unavailable) is a no-op, not an error."""
    import nanobot.secrets.service as service_module

    monkeypatch.setattr(service_module, "resolve_secret_service", lambda: None)
    text = "no service registered"
    assert scrub_durable(text) is text


def test_scrub_durable_fault_propagates(monkeypatch):
    """A genuine fault on the persistence path propagates: scrub_durable must
    not swallow exceptions and silently return the un-redacted text."""
    import nanobot.secrets.service as service_module

    def boom():
        raise RuntimeError("simulated durable-scrub fault")

    monkeypatch.setattr(service_module, "resolve_secret_service", boom)
    with pytest.raises(RuntimeError, match="durable-scrub fault"):
        scrub_durable("whatever")
