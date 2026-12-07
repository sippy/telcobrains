"""Tests for durable-history redaction of tool results (loop._scrub_persisted_content).

The secret_lease tool hands the key to the model once (transient). The *persisted*
copy of that tool result must have the value/key redacted, while the in-memory
copy the model reads in the same turn is left intact.
"""

from __future__ import annotations

import nanobot.secrets.service as secrets_service_module
from nanobot.agent.loop import AgentLoop
from nanobot.secrets.scrub import Scrubber


def _loop_with_scrubber(scrubber: Scrubber) -> AgentLoop:
    # Build the loop without __init__ (we only exercise this pure method).
    loop = AgentLoop.__new__(AgentLoop)
    loop._secret_scrubber = scrubber
    return loop


def test_no_scrubber_is_noop():
    loop = _loop_with_scrubber(None)  # type: ignore[arg-type]
    text = "the key is 42"
    assert loop._scrub_persisted_content(text) is text


def test_empty_scrubber_is_noop():
    loop = _loop_with_scrubber(Scrubber())
    text = "the key is 42"
    assert loop._scrub_persisted_content(text) is text


def test_string_value_redacted_from_persisted_copy():
    scrubber = Scrubber()
    scrubber.add("leak-me")
    loop = _loop_with_scrubber(scrubber)
    # The in-memory copy is a separate object; scrubbing must not touch it.
    original = "value=leak-me"
    result = loop._scrub_persisted_content(original)
    assert result != original
    assert "leak-me" not in result
    # the original object is unchanged (strings are immutable, but assert intent)
    assert original == "value=leak-me"


def test_string_block_list_redacted_and_others_kept():
    scrubber = Scrubber()
    scrubber.add("topsecret")
    loop = _loop_with_scrubber(scrubber)
    content = [
        {"type": "text", "text": "key: topsecret"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    result = loop._scrub_persisted_content(content)
    assert isinstance(result, list)
    assert "topsecret" not in result[0]["text"]
    # non-text blocks are preserved verbatim
    assert result[1] == content[1]


def test_list_with_no_matches_returns_same_object():
    scrubber = Scrubber()
    scrubber.add("not-present")
    loop = _loop_with_scrubber(scrubber)
    content = [{"type": "text", "text": "hello"}, 5]
    assert loop._scrub_persisted_content(content) is content


def test_value_and_key_forms_redacted():
    # A registered value scrubs its literal + encoded forms in the durable copy.
    scrubber = Scrubber()
    value = "s3cr3t-value"
    scrubber.add(value)
    loop = _loop_with_scrubber(scrubber)
    text = f"raw {value} end"
    assert value not in loop._scrub_persisted_content(text)


def test_tool_call_arguments_redacted_without_touching_original():
    scrubber = Scrubber()
    scrubber.add("the-key-token")
    loop = _loop_with_scrubber(scrubber)
    original_args = '{"command": "printf %s the-key-token | nbsecret get S"}'
    entry = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "exec", "arguments": original_args}},
        ],
    }
    loop._scrub_persisted_tool_calls(entry)
    # The persisted copy is redacted...
    assert "the-key-token" not in entry["tool_calls"][0]["function"]["arguments"]
    # ...and the in-memory args the model saw are unchanged.
    assert "the-key-token" in original_args


def test_tool_call_no_match_leaves_entry_unchanged():
    scrubber = Scrubber()
    scrubber.add("zzz")
    loop = _loop_with_scrubber(scrubber)
    entry = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
        ],
    }
    original_list = entry["tool_calls"]
    loop._scrub_persisted_tool_calls(entry)
    assert entry["tool_calls"] is original_list  # no mutation when nothing matches


def test_no_scrubber_tool_calls_noop():
    loop = _loop_with_scrubber(None)  # type: ignore[arg-type]
    entry = {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "exec", "arguments": "{}"}}]}
    original_list = entry["tool_calls"]
    loop._scrub_persisted_tool_calls(entry)
    assert entry["tool_calls"] is original_list


def _track(monkeypatch, secret_service, value: str) -> None:
    """Register a value in the test service's scrubber and route scrub_durable to
    that service, so the durable-write paths under test actually redact it."""
    secret_service.scrubber.add(value)
    monkeypatch.setattr(
        secrets_service_module, "get_secret_service", lambda: secret_service,
    )


def test_offloaded_tool_result_is_scrubbed(tmp_path, monkeypatch, secret_service):
    """Oversized tool results are offloaded to a durable file (and an inline
    preview); a tracked value in them must be redacted from both."""
    from nanobot.utils.helpers import maybe_persist_tool_result

    _track(monkeypatch, secret_service, "offload-secret")
    content = "offload-secret " + "x" * 300  # longer than max_chars -> offloaded
    result = maybe_persist_tool_result(tmp_path, "s", "c1", content, max_chars=100)
    assert "offload-secret" not in result
    files = list(tmp_path.rglob("c1.txt"))
    assert files, "tool result should have been offloaded to a file"
    text = files[0].read_text()
    assert "offload-secret" not in text
    assert "[REDACTED]" in text


def test_tool_event_payloads_are_scrubbed(monkeypatch, secret_service):
    """Tool-start/finish progress events carry the tool arguments and result;
    both are logged/persisted, so a lease key in them must be redacted while the
    in-memory result the model reads stays intact."""
    from types import SimpleNamespace

    from nanobot.utils.progress_events import (
        build_tool_event_finish_payloads,
        build_tool_event_start_payload,
    )

    _track(monkeypatch, secret_service, "event-secret")
    tool_call = SimpleNamespace(
        id="c1", name="exec",
        arguments={"command": "printf '%s\\n' event-secret | nbsecret get S"},
    )
    start = build_tool_event_start_payload(tool_call)
    assert "event-secret" not in start["arguments"]["command"]
    assert "[REDACTED]" in start["arguments"]["command"]

    result = "value: event-secret"
    context = SimpleNamespace(
        tool_calls=[tool_call],
        tool_results=[result],
        tool_events=[{"status": "ok"}],
    )
    (finish,) = build_tool_event_finish_payloads(context)
    assert "event-secret" not in finish["result"]
    assert "[REDACTED]" in finish["result"]
    # the in-memory result the model saw is unchanged
    assert result == "value: event-secret"


def test_summary_checkpoint_scrubs_llm_summary(monkeypatch, secret_service):
    """A compaction summary is generated from the turn context, which may hold a
    lease key; it must be redacted before it is stored on the session."""
    from nanobot.session.manager import Session

    _track(monkeypatch, secret_service, "summary-secret")
    session = Session(key="s:k")
    session.messages = [{"role": "user", "content": "hi"}]
    session.commit_summary_checkpoint("the key was summary-secret here", insert_at=1)
    stored = session.metadata["_last_summary"]["text"]
    assert "summary-secret" not in stored
    assert "[REDACTED]" in stored


def test_tool_call_log_sink_scrubs_lease_key(monkeypatch, secret_service):
    """End-to-end canary for the *actual* log sink: the progress hook logs every
    tool call's arguments (the ``exec`` command inlines the key). A tracked key in
    those arguments must not reach the log sink, while the in-memory args the
    model saw stay intact."""
    import asyncio
    from types import SimpleNamespace

    import loguru

    from nanobot.agent.progress_hook import AgentProgressHook

    key = "log-sink-key-secret"
    _track(monkeypatch, secret_service, key)

    captured: list[str] = []
    sink_id = loguru.logger.add(
        lambda msg: captured.append(str(msg)), level="INFO", format="{message}",
    )
    try:
        hook = AgentProgressHook()  # log_content=True, no event publisher
        tool_call = SimpleNamespace(
            id="c1", name="exec",
            arguments={"command": f"printf '%s\\n' {key} | nbsecret get /s/sock"},
        )
        context = SimpleNamespace(tool_calls=[tool_call])
        asyncio.run(hook.before_execute_tools(context))
    finally:
        loguru.logger.remove(sink_id)

    log_text = "".join(captured)
    assert "Tool call: exec" in log_text
    assert key not in log_text
    assert "[REDACTED]" in log_text
    # the in-memory args the model saw are unchanged
    assert key in tool_call.arguments["command"]


def test_export_snapshot_scrubs_tool_result_and_args(monkeypatch, secret_service):
    """Export-boundary canary: the SDK ``export()`` returns a snapshot of the
    persisted session. The persist path scrubs tool results and tool-call
    arguments, so a lease key (in the secret_lease result and the exec command)
    and a value (in the exec result) must not appear in the exported snapshot,
    while the transient copies the model holds stay intact. MCP tool output is a
    tool result and is covered by this same boundary."""
    import json

    from nanobot.agent.loop import AgentLoop
    from nanobot.sdk.types import snapshot_from_session
    from nanobot.session.manager import Session

    key = "export-key-secret"
    value = "export-value-secret"
    _track(monkeypatch, secret_service, key)
    _track(monkeypatch, secret_service, value)
    loop = AgentLoop.__new__(AgentLoop)
    loop._secret_scrubber = secret_service.scrubber

    lease_result = json.dumps({"name": "guarded", "key": key, "socket": "/s/sock"})
    exec_command = f"printf '%s\\n' {key} | nbsecret get /s/sock"
    exec_result = f"got {value}"
    assistant_entry = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "exec",
                          "arguments": json.dumps({"command": exec_command})}},
        ],
    }
    lease_tool = {"role": "tool", "tool_call_id": "c0", "content": lease_result}
    exec_tool = {"role": "tool", "tool_call_id": "c1", "content": exec_result}

    # The persist path scrubs tool-result content and tool-call arguments.
    lease_tool["content"] = loop._scrub_persisted_content(lease_tool["content"])
    exec_tool["content"] = loop._scrub_persisted_content(exec_tool["content"])
    loop._scrub_persisted_tool_calls(assistant_entry)

    session = Session(key="s:k")
    session.messages = [
        {"role": "user", "content": "lease a secret"},
        assistant_entry,
        lease_tool,
        exec_tool,
    ]
    blob = json.dumps(snapshot_from_session(session, include_runtime_context=True).to_dict())
    assert key not in blob
    assert value not in blob
    # the transient copies the model saw are intact
    assert key in lease_result
    assert value in exec_result
