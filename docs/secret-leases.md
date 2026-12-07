# Secret leases (v1)

Secret leases let tools use operator-managed credentials without putting the value in a prompt, command line, or general-purpose environment. The gateway owns storage, authorization and delivery. This is not a substitute for provider configuration or a defense against a malicious agent.

## Store and grants

- The name-indexed store uses authenticated encryption with fresh nonces and binds each entry to its name. The gateway reads a 0600, owner-checked master key outside the workspace; neither the key file nor the store is mounted in the shell sandbox.
- Policy limits the allowed sessions and maximum lease TTL and may require approval. The agent asks with `secret_lease(name, purpose, ttl)`. The gateway denies the request, returns a pending request ID, or issues a lease.
- A grant permits the gateway to issue a lease, not to reuse one. A WebUI grant is in memory and scoped to one use, the session (default), or a duration. Every lease still has its own key and TTL.
- Operators can use `nanobot secret approve <name> --session <key> [--ttl N]` to pre-approve a session without the WebUI. The CLI checks policy and stores the scoped approval in an encrypted, owner-only file read by the gateway. The file contains grant metadata, not secret values.

## WebUI command authorization

`/secret list`, `approve`, `deny`, and `revoke` run only on user turns admitted by the authenticated WebUI websocket message route. The gateway creates a typed, in-process provenance object for the admitted chat after a WebUI bootstrap-token or trusted-proxy handshake. Generic channel admission, static-token or anonymous sockets, legacy websocket frames, raw events, and client-supplied metadata do not qualify. Agent session messages and automation cannot authorize approval. Other channels use the operator CLI instead.

The dispatcher key must match `websocket:<chat_id>` for the admitted chat. `/secret list` shows that session's pending requests and active approvals, including CLI pre-approvals; `/secret requests` shows only pending requests. Neither command spends approvals or issues leases. An unknown request ID and an ID from another chat get the same response. Revocation is also session-scoped and burns that session's live leases. This is not a per-user ACL layered over WebUI chat access: the gateway's WebUI authentication remains the trust boundary.

### Machine-readable output

`/secret list --json` replies with `{"pending": [{"id", "name", "purpose", "requester", "expires_in_s"}], "approvals": [{"name", "scope", "expires_in_s" | null}]}` (one entry per grant) and `/secret secrets --json` with `{"secrets": [{"name", "max_ttl", "approval_required"}]}`, both scoped to the caller's session. `expires_in_s` is the remaining seconds (null for non-timed approvals). The flag is the only extra argument accepted by these two subcommands. The JSON contains names, purposes, requester labels and durations, never secret values or lease keys. A `--json` run is pure: the reply text is only the JSON document and no WebUI approvals notice is emitted for it.

### Approval popups

A newly pending request sends a `secret_approval_requested` event to the eligible WebUI connection(s) for its chat. The non-blocking notice above the chat composer shows the secret name, purpose and approval deadline, not the secret value or a lease key. Only an explicit **Approve** or **Deny** action sends the corresponding `/secret` command. Dismissing the notice leaves the request pending. Successful decisions close it without a second confirmation; failures appear inline. If the popup is missed, `/secret requests` and the normal commands still work.

### Approval notices

A `/secret list` run by an authenticated WebUI user (without `--json`) also sends a live-only `secret_approvals_listed` control frame to that chat's eligible WebUI connection(s), listing the session's active approvals with scope and expiry deadline. The frame is emitted only for an authorized user-turn WebUI `list` (never by agent, tool or automation turns), is never persisted or replayed, and carries no secret values. Terminal and other channels keep the plain-text output only.

The WebUI notice groups duplicate grants for one secret into a single row showing all of their scopes; one **Revoke** button per secret sends the same session-scoped `/secret revoke <name>` command as typing it, and the gateway reply appears inline in the notice. A row disables itself only when the reply confirms the revocation (the exact `Revoked N grant(s) for …` reply) or reports that no grants for that name are left; empty, unrecognized and error replies are shown as-is and keep the row retryable, so the UI never implies success it did not confirm. Timed grants show a live countdown and drop out of the notice when they expire. The gateway sends the frame with an empty approvals list when a `list` finds none, and the WebUI clears any stale notice on that authoritative empty listing.

The first successful approval from the popup or `/secret approve` queues one continuation for the requesting agent in the same WebUI session. If the turn is still running, the continuation waits for it to finish. The gateway uses the existing conversation context without sending or saving another user message. It skips automatic continuation if the original task has been replaced or cannot be identified in that session. Denials, expired or repeated decisions, and operator pre-approvals do not resume an agent. Approval itself does not issue or redeem a lease: the agent must explicitly call `secret_lease` again if it still needs one.

## Unlock protocol

1. The Linux gateway creates a randomly named Unix socket (0600) under its own lease directory (0700). The value stays in gateway memory; the gateway retains only the hash of the random 256-bit lease key. The tool returns `{socket, key}` to the agent.
2. The client connects and sends the key followed by a newline. The gateway uses `SO_PEERCRED` to check the peer UID and a constant-time comparison to check the key. Incorrect attempts and peer-credential lookup failures are counted and audited; repeated failures burn the lease.
3. The first accepted unlock consumes the lease atomically against expiry and revocation. The gateway sends the original bytes without framing and closes the connection. An interrupted write is audited as `delivery-failed`; it does not restore the lease.
4. Consumption, expiry, revocation, and shutdown drop the value and unlink the socket. Startup cleans up stale sockets. Audit records describe the request and result without recording keys or values.

Use the Python `fetch` helper or `nbsecret get` with the key on stdin rather than in argv. Prefer passing the recovered credential to the tool through stdin or a dedicated file descriptor. If enabled, bubblewrap mounts only the lease directory read-only; an integration test proves that a sandboxed client can connect and recover the exact byte stream but cannot write to the directory. Without bubblewrap, filesystem permissions, the peer check, and the lease key still apply.

## Scrubbing coverage

The gateway tracks issued keys and decrypted values and scrubs recognized literal, base64, and URL-encoded text at persistence and logging boundaries. Coverage includes durable session history and tool-call arguments, tool-output spill files and previews, progress events, memory and compaction writes, and covered tool log sinks. Session export reads already-scrubbed state. A scrub fault is not treated as permission to write unscrubbed data.

MCP tool results use the shared tool-result scrub boundary, which is tested. **Live MCP transport is unverified.** The scrubber is not a data loss prevention system: arbitrary encodings, files written directly by tools, and external destinations are not covered.

## Threat model and deferred work

- Host users with a different UID are blocked by filesystem permissions and peer checks; another sandboxed command with no lease key cannot unlock the socket just by observing its path.
- A same-UID process with host access, root, or an agent holding the lease key is outside the boundary. A prompt-injected agent can unlock and disclose a credential. Scrubbing is targeted at accidental persistence, not deliberate exfiltration.
- Remote secret distribution, destination binding, and `secret_exec` (injecting a credential into a child without revealing a lease key to the agent) are deferred.
