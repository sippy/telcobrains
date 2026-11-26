from __future__ import annotations

from nanobot.webui.ingress_policy import WebUIIngressPolicy


def test_text_limit_derives_from_transport_budget() -> None:
    policy = WebUIIngressPolicy(max_frame_bytes=1_048_576)

    assert policy.max_text_bytes == 1_048_576 - 64 * 1024
    # Past the former fixed 64 KiB cap, still inside the frame budget.
    assert policy.validate_text("x" * (64 * 1024 + 1)) is None
    assert policy.validate_text("x" * policy.max_text_bytes) is None
    assert policy.validate_text("x" * (policy.max_text_bytes + 1)) == "text_too_large"


def test_text_limit_counts_utf8_bytes() -> None:
    policy = WebUIIngressPolicy(max_frame_bytes=1_048_576)

    # 3-byte code points: one fewer code point than the ASCII budget at parity.
    assert policy.validate_text("你" * (policy.max_text_bytes // 3)) is None
    assert policy.validate_text("你" * (policy.max_text_bytes // 3 + 1)) == "text_too_large"


def test_bootstrap_advertises_derived_budget() -> None:
    policy = WebUIIngressPolicy(max_frame_bytes=1_048_576)

    payload = policy.bootstrap_limits()

    assert payload["transport"] == {
        "max_frame_bytes": 1_048_576,
        "envelope_reserve_bytes": 65_536,
    }
    assert payload["message"] == {"max_text_bytes": 1_048_576 - 65_536}
    assert payload["attachments"] == {
        "max_count": 4,
        "max_file_bytes": 6_291_456,
        "max_total_bytes": 25_165_824,
    }


def test_minimum_frame_bytes_keeps_one_byte_of_text() -> None:
    policy = WebUIIngressPolicy(max_frame_bytes=64 * 1024)

    assert policy.minimum_frame_bytes() == 64 * 1024 + 1
    assert policy.max_text_bytes == 0
    assert policy.validate_text("x") == "text_too_large"
    assert WebUIIngressPolicy(max_frame_bytes=64 * 1024 + 1).max_text_bytes == 1
