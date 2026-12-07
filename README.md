<p align="center">
  <img src="images/telcobrains_icon.png" alt="TelcoBrains" width="140">
</p>

<h1 align="center">TelcoBrains</h1>

<p align="center"><b>AI agents that can run your telecom operations — without ever seeing your passwords.</b></p>

<p align="center">
  <a href="https://github.com/sippy/telcobrains/tree/production"><img alt="branch" src="https://img.shields.io/badge/branch-production-blue"></a>
  <a href="https://github.com/HKUDS/nanobot/releases/tag/v0.4.2"><img alt="base" src="https://img.shields.io/badge/based%20on-nanobot%20v0.4.2-green"></a>
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-lightgrey"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.11%2B-yellow">
</p>

TelcoBrains is a fork of [HKUDS/nanobot](https://github.com/HKUDS/nanobot) for teams building AI-assisted telecom operations. It keeps nanobot’s gateway, tools, sessions, and chat clients and adds what long, real-world operator work needs:

- 🔐 **Secrets stay secret.** Approve a tool for a short-lived credential lease; the key never enters the model prompt.
- 🧠 **Right model for each job.** Hand work to a child agent on a different model, then pick it back up from saved history.
- ♾️ **Conversations that don’t run out.** Smarter compaction keeps recent exchanges intact, even in marathon sessions.
- 🤖 **Claude Code, plugged in.** Use your existing Claude CLI login as a provider.
- 🚀 **Repeatable work.** Import OpenClaw chats and run structured, evidence-backed tasks with the SUPERTURN skill.

## Roadmap

| Target | Goal | Where things stand |
| --- | --- | --- |
| **v0.9 — secure multi-user operations** | Let multiple operators use one system in a telecom environment without gaining access to one another’s work or credentials. | Session-scoped approvals and short-lived secret leases are available. WebUI authentication is still a shared trust boundary, **not** per-user authorization or tenant isolation. Do not treat a shared gateway as an isolation boundary between mutually untrusted operators. |
| **v1.0 — real-time voice services** | Extend the operator system to handle live voice sessions. | A roadmap target, not a service delivered by this branch. Processing an audio attachment is not the same as handling a live call. |

## What differs from stock nanobot?

The baseline is [nanobot v0.4.2](https://github.com/HKUDS/nanobot/releases/tag/v0.4.2) (`0dc8679ed`), not upstream `main`. The right column describes the TelcoBrains `production` **source tree**, not what is installed on any particular gateway.

| Capability | Stock nanobot v0.4.2 | TelcoBrains additions |
| --- | --- | --- |
| Tool credentials | Provider and tool configuration; no gateway-owned, single-use secret lease. | [Encrypted credential store and secret leases](docs/secret-leases.md). Operators can approve or revoke access for a chat; tools redeem a short-lived lease without putting the credential in the model prompt. |
| Delegated work | Create, check, message, or cancel a subagent. | Choose a named model preset for a child. The owning conversation can [follow up from saved history](docs/concepts.md#subagents) without replaying old tool calls. |
| Long conversations | Automatic, idle, and manual context compaction. | [Dedicated compactor preset](docs/configuration.md#compactor), tool-safe history cuts, recent-history retention, `/compact --dry-run`, and opt-in background compaction. |
| Claude access | Anthropic API provider. | An opt-in [Claude Code CLI provider](docs/claude-cli.md) uses the CLI’s existing login and resumes its native session. Tools are off by default. |
| Following live output | Streaming conversation and subagent views. | Return to the latest message to follow new output; scroll away to read history. The subagent detail view also has a jump-to-latest control. |
| Migration and repeatable work | Existing session storage and workspace skill loader. | [OpenClaw importer](docs/cli-reference.md#import-an-openclaw-conversation) previews imports and skips duplicates. The optional [SUPERTURN skill](skills/telcobrains/superturn/SKILL.md) structures a task into checkpoints with evidence and review. |

## Try this fork

Use the TelcoBrains `production` checkout, not the upstream installer or the stock `nanobot-ai` package. The Python package and CLI retain their upstream names. For a local source install with Python 3.11 or newer:

```sh
git clone --branch production https://github.com/sippy/telcobrains.git
cd telcobrains
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
nanobot --help
```

The editable install does not build the browser assets. See the [WebUI source guide](webui/README.md) for frontend setup, [configuration](docs/configuration.md) for provider settings, and [TelcoBrains feature notes](TELCOBRAINS.md) for branch-specific behavior and limits.

## Upstream credit and license

TelcoBrains is based on **nanobot**, created by Xubin Ren and the [HKUDS/nanobot contributors](https://github.com/HKUDS/nanobot/graphs/contributors). The agent runtime, gateway, clients, and much of the documentation come from their work. TelcoBrains is a downstream project; its roadmap is not the nanobot roadmap. The upstream copyright notice and [MIT License](LICENSE) are retained. The [original v0.4.2 README](https://github.com/HKUDS/nanobot/blob/v0.4.2/README.md) documents the unmodified release.
