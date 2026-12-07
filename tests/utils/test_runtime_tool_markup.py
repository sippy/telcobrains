from __future__ import annotations

from nanobot.utils.runtime import (
    BUDGET_EXHAUSTED_FINALIZATION_PROMPT,
    EMPTY_RESPONSE_RECOVERY_PROMPT,
    FINALIZATION_RETRY_PROMPT,
    build_finalization_retry_message,
    is_tool_call_markup_only,
)


def _block(name: str = "exec", parameter: str = "command", value: str = "ls -la") -> str:
    """One well-formed native tool-call block (tags built via unicode escapes
    so a literal block never enters this source file)."""
    open_tag = "\u003ctool_call\u003e"
    close_tag = "\u003c/tool_call\u003e"
    body = (
        "\u003cfunction={name}\u003e\n"
        "\u003cparameter={parameter}\u003e\n{value}\n"
        "\u003c/parameter\u003e\n\u003c/function\u003e\n"
    ).format(name=name, parameter=parameter, value=value)
    return open_tag + "\n" + body + close_tag


def test_recognizes_a_single_well_formed_block() -> None:
    assert is_tool_call_markup_only(_block()) is True


def test_recognizes_multiple_well_formed_blocks() -> None:
    combined = _block() + "\n" + _block("read_file", "path", "a.txt")
    assert is_tool_call_markup_only(combined) is True


def test_ignores_missing_and_blank_content() -> None:
    assert is_tool_call_markup_only(None) is False
    assert is_tool_call_markup_only("   \n") is False


def test_does_not_treat_prose_examples_or_code_samples_as_calls() -> None:
    assert is_tool_call_markup_only("Here is the example you asked for:\n" + _block()) is False
    assert is_tool_call_markup_only(_block() + "\nDone; replace the command as needed.") is False
    assert is_tool_call_markup_only("```\n" + _block() + "\n```") is False
    assert (
        is_tool_call_markup_only(
            "A tool-call block starts with a tool-call open tag and ends "
            "with its matching close tag, carrying function and parameter entries."
        )
        is False
    )


def test_rejects_malformed_blocks() -> None:
    open_tag = "\u003ctool_call\u003e"
    close_tag = "\u003c/tool_call\u003e"
    # Unclosed block.
    assert is_tool_call_markup_only(open_tag + "\n\u003cfunction=exec\u003e") is False
    # No function entry inside the block.
    assert is_tool_call_markup_only(open_tag + "\nno function entry\n" + close_tag) is False
    # Nested open tags are not a well-formed document.
    assert is_tool_call_markup_only(open_tag + open_tag + close_tag + close_tag) is False


def test_finalization_prompts_forbid_tools_and_require_honest_status() -> None:
    for prompt in (FINALIZATION_RETRY_PROMPT, BUDGET_EXHAUSTED_FINALIZATION_PROMPT):
        assert "Do not call or request tools" in prompt
        assert "tool-call markup" in prompt
        assert "Do not claim the task is complete" in prompt
        assert "what remains" in prompt
    assert build_finalization_retry_message() == {
        "role": "user",
        "content": FINALIZATION_RETRY_PROMPT,
    }
    # The one-shot recovery is the only finalization-adjacent prompt that
    # intentionally keeps the authorized tool set.
    assert "no visible answer" in EMPTY_RESPONSE_RECOVERY_PROMPT
    assert "do not repeat tool calls" in EMPTY_RESPONSE_RECOVERY_PROMPT
