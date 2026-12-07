"""Schema tests for the explicit Claude Code CLI provider configuration."""

import pytest
from pydantic import ValidationError

from nanobot.config.schema import ClaudeCLIProviderConfig, ProvidersConfig


def test_claude_cli_config_defaults() -> None:
    config = ClaudeCLIProviderConfig()
    assert config.command == "claude"
    assert config.timeout_s == 120.0
    assert config.max_output_bytes == 8 * 1024 * 1024
    # Both tool opt-in modes stay off by default: the route is tool-free.
    assert config.tools == []
    assert config.managed_tools is False
    # No credential is read or stored: api_key is unused (None by default).
    assert config.api_key is None


def test_claude_cli_tool_opt_in_modes_are_mutually_exclusive() -> None:
    with pytest.raises(ValidationError, match="mutually exclusive"):
        ClaudeCLIProviderConfig(tools=["read_file"], managed_tools=True)
    # Each mode alone is valid; neither implies the other.
    assert ClaudeCLIProviderConfig(tools=["read_file"]).managed_tools is False
    assert ClaudeCLIProviderConfig(managed_tools=True).tools == []


def test_claude_cli_config_bounds_are_validated() -> None:
    with pytest.raises(ValueError):
        ClaudeCLIProviderConfig(timeout_s=0)
    with pytest.raises(ValueError):
        ClaudeCLIProviderConfig(max_output_bytes=10)
    assert ClaudeCLIProviderConfig(command="/opt/bin/claude", timeout_s=30.0, max_output_bytes=1024).command == "/opt/bin/claude"


def test_providers_config_exposes_claude_cli_route() -> None:
    providers = ProvidersConfig()
    assert isinstance(providers.claude_cli, ClaudeCLIProviderConfig)
    # The route is opt-in: a default config selects no claude_cli provider.
    assert providers.claude_cli.command == "claude"


def test_claude_cli_tools_allowlist_is_exact() -> None:
    from nanobot.config.claude_cli_tools import CLAUDE_CLI_TOOL_ALLOWLIST

    assert CLAUDE_CLI_TOOL_ALLOWLIST == frozenset({"read_file"})
    assert ClaudeCLIProviderConfig(tools=["read_file"]).tools == ["read_file"]
    with pytest.raises(ValidationError):
        ClaudeCLIProviderConfig(tools=["exec"])
    with pytest.raises(ValidationError):
        ClaudeCLIProviderConfig(tools=["read_file", "exec"])


def test_claude_cli_legacy_current_time_is_normalized_away_without_broadening() -> None:
    # A legacy config file may still list the retired bridge-owned clock.
    # Loading normalizes only that retired name away: it is dropped, nothing
    # replaces it, and no permission is broadened (no read_file and no
    # managed mode appear from it).
    assert ClaudeCLIProviderConfig(tools=["current_time"]).tools == []
    assert ClaudeCLIProviderConfig(tools=["current_time"]).managed_tools is False
    assert ClaudeCLIProviderConfig(tools=["read_file", "current_time"]).tools == ["read_file"]
    assert ClaudeCLIProviderConfig(
        tools=["current_time", "current_time"]
    ).tools == []
