"""Sanitization contract for provider policy-rejection detail text.

The detail channel is the only path where a provider's own rejection message
reaches a user. It must stay bounded plain text: no credentials, no unsafe
control characters, no unbounded growth, and idempotent at every boundary.
"""

from nanobot.providers.base import (
    is_safe_policy_code,
    sanitize_provider_error_detail,
)


def test_clean_provider_sentence_survives_verbatim() -> None:
    sentence = "The request was declined because it was assessed to describe a cyberattack technique."
    assert sanitize_provider_error_detail(sentence) == sentence


def test_non_string_and_blank_values_are_dropped() -> None:
    assert sanitize_provider_error_detail(None) is None
    assert sanitize_provider_error_detail(404) is None
    assert sanitize_provider_error_detail("   ") is None
    assert sanitize_provider_error_detail("") is None
    assert sanitize_provider_error_detail("\u0001\u0002") is None


def test_credentials_are_redacted_in_place() -> None:
    cleaned = sanitize_provider_error_detail(
        "Rejected. Authorization: Bearer sk-ProjAbc1234567890123456789 and "
        "api_key=sk-Abc123456789012345678901234567890123456 then "
        "password: hunter2 and jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0"
        ".dozjgNryP4J9jxmI1GuWVj9joy2LYZ0b6qXg8JvO3G0."
    )
    assert cleaned is not None
    for secret in (
        "sk-ProjAbc1234567890123456789",
        "sk-Abc123456789012345678901234567890123456",
        "hunter2",
        "eyJhbGciOiJIUzI1NiJ9",
    ):
        assert secret not in cleaned
    # The surrounding provider sentence keeps its words.
    assert "Rejected." in cleaned
    assert "then" in cleaned
    assert "jwt" in cleaned


def test_unsafe_control_and_format_characters_are_dropped() -> None:
    cleaned = sanitize_provider_error_detail(
        "decli\x01ned\u009b[31m by \x7f\u200e policy\u202a\nline\ttwo"
    )
    assert cleaned is not None
    assert "\x01" not in cleaned and "\u009b" not in cleaned and "\x7f" not in cleaned
    assert "\u200e" not in cleaned and "\u202a" not in cleaned
    assert "declined" in cleaned
    # Flattened to one bounded line.
    assert "\n" not in cleaned and "\t" not in cleaned
    assert "line two" in cleaned


def test_unicode_whitespace_is_normalized_without_replacing_words() -> None:
    cleaned = sanitize_provider_error_detail("word\u00a0word\u3000word")
    assert cleaned == "word word word"


def test_detail_is_bounded_and_idempotent() -> None:
    long_text = ("word " * 300).strip()
    cleaned = sanitize_provider_error_detail(long_text)
    assert cleaned is not None
    assert len(cleaned) <= 512
    assert cleaned.endswith("\u2026")
    assert sanitize_provider_error_detail(cleaned) == cleaned

    # No safe split point: still bounded and idempotent.
    one_token = "x" * 900
    cleaned_token = sanitize_provider_error_detail(one_token)
    assert cleaned_token is not None
    assert len(cleaned_token) <= 512
    assert sanitize_provider_error_detail(cleaned_token) == cleaned_token


def test_policy_code_validation_is_strict() -> None:
    assert is_safe_policy_code("cyber_policy") is True
    assert is_safe_policy_code("misalignment_policy_violation") is True
    for unsafe in ("", "CYBER_POLICY", "cyber_policy\n", "cyber_policy;", "a" * 65, None, 400):
        assert is_safe_policy_code(unsafe) is False
