"""The managed tool surface for the Claude CLI route: the turn's own registry.

Managed mode (``providers.claude_cli.managed_tools``) derives the tools a
Claude CLI turn may call from the *active turn's* policy-filtered tool
registry — the same registry the agent runner serves to other models — and
exposes every registered tool it can represent over the per-turn MCP
endpoint. The turn's registry is the single source of truth for the managed
surface: there is no second tool list, no built-in-name allowlist, no family
classification, and no per-name identity check. Nothing is substituted,
widened, or silently dropped.

Every call still executes through the turn's shared dispatch boundary with
the turn's request context and workspace scope bound, so each tool's own
workspace, exec, URL, and messaging policies apply exactly as in an ordinary
turn.

A registry entry is excluded only when it cannot be represented on the MCP
tool interface the CLI speaks — a tool name that is not a valid MCP tool
name, or a parameter schema that is not a JSON schema object. These are
transport incompatibilities, not policy decisions: the checks look only at
the wire format of the name and schema, never at the tool's identity,
family, or permissions, and no name or tool class is treated specially. Each
exclusion is reported fail-closed with an exact reason that the turn's
capability notice names.
"""

from __future__ import annotations

import re

from nanobot.agent.tools.base import Tool

#: The MCP tool-name format the bridge endpoint serves (MCP spec: letters,
#: digits, ``-`` and ``_``, 1 to 64 characters).
MCP_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

TRANSPORT_REASON_NAME = (
    "tool name is not a valid MCP tool name (letters, digits, '-' or '_', "
    "up to 64 characters); not exposed"
)

TRANSPORT_REASON_SCHEMA = (
    "tool parameter schema is not a JSON schema object; not exposed"
)


def managed_tool_transport_reason(tool: Tool) -> str | None:
    """The exact reason a registered tool cannot be served on the managed
    MCP surface, or None when it can.

    The check is transport compatibility only — the wire format of the tool's
    name and parameter schema — and grants, removes, or implies no
    permission: a tool it passes still executes through the turn's shared
    dispatch boundary under the turn's own policy, exactly as in an ordinary
    turn.
    """
    name = tool.name
    if not isinstance(name, str) or not MCP_TOOL_NAME_RE.match(name):
        return TRANSPORT_REASON_NAME
    if not isinstance(tool.parameters, dict):
        return TRANSPORT_REASON_SCHEMA
    return None
