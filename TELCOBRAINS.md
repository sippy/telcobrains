# TelcoBrains feature notes

The TelcoBrains `production` branch is based on [HKUDS/nanobot v0.4.2](https://github.com/HKUDS/nanobot/releases/tag/v0.4.2). See the [README](README.md) for the feature comparison and roadmap. These notes describe source behavior, not a particular deployment.

## Native subagents can use a different model

The `subagent` tool accepts an optional `model_preset` on `create`; the child uses that preset while the parent keeps its selected model, and omitting it preserves inheritance. Unknown presets return the list of available presets; inline and background runs both honor the preset. See [Subagents](docs/concepts.md#subagents).

## Follow up on completed, cancelled, errored, or iteration-limited subagents

The `subagent` tool accepts `action: "follow_up"` with a completed, cancelled, errored, or iteration-limit-stopped task's `task_id` and a new `message`. It starts a new linked subtask that replays the saved history and tool results without rerunning old tool calls; each new run starts with a fresh full iteration budget counted from its own start, and it works after a restart while the history is saved. Interrupted tasks cannot be followed up; an errored task can only be followed up while its saved history is still available, and that history may be partial. Use `send` for queued or running tasks; wait for cancellation to finish before following up. Cancelled and errored tasks retain only saved history. The original named preset is reused unless overridden, and only the owning persistent conversation can follow up. Follow-up does not resume the old execution or restore a process or its in-memory state. See [Subagents](docs/concepts.md#subagents).

If an inline run in a persistent conversation hits the limit, its result includes the task ID to use for `follow_up`. If the original run has no saved model preset, pass `model_preset` explicitly.

## Import OpenClaw conversations

From the checkout, preview the import with `--dry-run`, then rerun without it to write the conversation. Refresh the WebUI and look for the topic marked **(OpenClaw)**. It copies visible text and timestamps, not attachments, tool activity, or runtime state; reruns skip duplicates. See [Import an OpenClaw conversation](docs/cli-reference.md#import-an-openclaw-conversation) for alternate source databases and destination workspaces.

## Consolidate with a dedicated compactor model

`agents.defaults.compactor.modelOverride` selects a dedicated model for context compaction (including subagent contexts), manual `/compact`, SDK session compaction, and idle archival. It changes summarization, not the model doing the task. Set it to a named `modelPresets` entry, with the endpoint configured on that preset's provider; the implicit `default` is rejected. The preset's `maxTokens` and `contextWindowTokens` bound the summarization call and cap the checkpoint. Current exception: `/new` background archival still uses the session model.

Foreground context-pressure compaction, idle archival, manual `/compact`, and SDK session compaction can summarize an older prefix and keep a recent tail verbatim. Idle, manual, and SDK compaction default to a 90,000-token recent-history floor (`minVerbatimTailTokens`); with a positive floor they skip when no legal cut passes both budgets. Setting the floor to `0` enables the legacy full-prefix fallback. Foreground pressure instead prioritizes fitting the current request. Idle archival does not compact the same retained tail repeatedly without new activity.

Session compaction can cut mid-turn without splitting tool calls from their results, summarize an oversized prefix in bounded stages, and probe up to three qualifying cuts if replay exceeds its budget. `/compact --dry-run` runs the same compaction without applying it; it can still call the model. See [Compactor](docs/configuration.md#compactor) and [Memory](docs/memory.md).

`modelOverride` is also settable from the WebUI under Settings → System → Sessions: a preset picker whose options are the named `modelPresets` entries; leaving it unset keeps the session model. Existing validation (unknown and implicit `default` presets rejected) and the no-tools compactor routing are unchanged.

`agents.defaults.compactor.nextTurnInputReserveTokens` (default `0`, also in WebUI Settings → System → Sessions) reserves that many foreground input tokens for the next turn's fresh input when idle, manual `/compact`, or SDK session compaction sizes the retained verbatim tail, including the projected post-compaction probe. It never reduces compactor capacity or applies to in-turn compaction, which already sizes against the real pending input. It is opt-in: a larger reserve can keep less recent history verbatim, subject to the floor and the skip behavior above.

Limitations: if the input does not fit the compactor's context window or the call fails, nanobot writes a raw (unsummarized) checkpoint instead, with no retry. If the compactor is a different provider than the session model, provider-native compaction summarizes the materialized transcript instead of resuming the foreign provider's private state. This is model routing and replay sizing only. See [Compactor](docs/configuration.md#compactor).

## SUPERTURN workspace skill

The portable [SUPERTURN skill](skills/telcobrains/superturn/SKILL.md) is adapted from the OpenClaw copy for bounded assignments with Git-backed evidence and controller review. Copy the entire `skills/telcobrains/superturn/` directory to `<workspace>/skills/superturn/` so nanobot discovers it alongside other workspace skills and can still resolve its references and template. The repository copy is not a built-in skill. Installing it does not start workers or create scheduled jobs.

## WebUI live-tail follow and branding

Returning explicitly to the latest message re-engages live follow during a turn; scrolling away still disengages it. The branch also ships TelcoBrains welcome marks and app icons, including a higher-contrast favicon.

## Claude Code CLI models

The opt-in [Claude Code CLI provider](docs/claude-cli.md) uses the host Claude Code login, not an API key or URL. It resumes native sessions bound to the account, organization, and workspace without replaying the transcript. Tools are off by default; operators can opt in to a narrow workspace-only `read_file` allowlist or to managed tools drawn from the active turn’s policy-filtered registry. The WebUI can show validated quota reset details. After a structured usage or rate-limit rejection, a new message can resume only when the native history proves the refused input was already recorded. Billing failures and the WebUI Retry button are not covered by that recovery guarantee.

## Gateway-owned secret leases

Operators manage tool credentials with `nanobot secret`; values are encrypted at rest and passed to tools through short-lived, single-use Unix socket leases. The agent requests a named credential with `secret_lease`, and a script redeems it with `nbsecret` using the lease key on stdin. Raw credentials stay out of prompts, command arguments, and the general shell environment. This limits accidental exposure; it does not protect against an agent authorized to redeem and disclose the credential.

Approval-required requests appear as a non-blocking notice above the composer in the authenticated WebUI chat. The user can approve one lease, approve for the session, approve for a limited time, or deny. A successful approval closes the notice and, if the requesting task is still identifiable and has not been replaced, queues it to resume after any active turn finishes, without a manual `continue`. The resumed agent still has to request a lease explicitly. Denial does not resume the task, and decision errors appear inline.

`/secret list` shows the current chat’s pending requests and active approvals, including countdowns where applicable. `/secret revoke <name>` revokes that chat’s approval and burns its outstanding leases. See [Secret leases](docs/secret-leases.md) for CLI pre-approvals, sandbox behavior, and the threat model.
