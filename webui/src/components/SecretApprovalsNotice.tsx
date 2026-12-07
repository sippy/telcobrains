import { useEffect, useLayoutEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { NanobotClient, SecretApprovalsListed, SecretApprovalListing } from "@/lib/nanobot-client";
import { Button } from "@/components/ui/button";
import { ComposerNotice } from "@/components/thread/StreamErrorNotice";

type Scope = SecretApprovalListing["scope"];

function scopeKey(scope: Scope): "once" | "session" | "timed" {
  return scope === "once" ? "once" : scope === "ttl" ? "timed" : "session";
}

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * The gateway replies to `/secret revoke <name>` with exactly one of these
 * shapes; anything else (including an empty reply) must not imply success.
 */
function classifyRevokeReply(name: string, reply: string): "confirmed" | "stale" | "unconfirmed" {
  const escaped = escapeRegex(name);
  if (new RegExp(`^Revoked \\d+ grant\\(s\\) for \`${escaped}\` in this session and burned its live leases\\.$`).test(reply)) {
    return "confirmed";
  }
  if (new RegExp(`^No active grants to revoke for \`${escaped}\` in this session\\.$`).test(reply)) {
    return "stale";
  }
  return "unconfirmed";
}

type RevokeState =
  | { status: "busy" }
  | { status: "confirmed" | "stale" | "unconfirmed" | "error"; reply: string };

/**
 * Live-only notice for the chat's ``/secret list`` approvals. The newest
 * frame wins; an authoritative empty listing clears the notice. Duplicate
 * grants for one secret group into a single row with one **Revoke** button
 * (which sends the session-scoped ``/secret revoke <name>`` command). Only a
 * gateway reply confirming the revocation — or the grant no longer existing —
 * disables the row; empty, unrecognized and error replies stay retryable.
 * Timed grants show a live countdown and drop out when they expire.
 */
export function SecretApprovalsNotice({ client, chatId }: { client: NanobotClient; chatId: string }) {
  const { t } = useTranslation();
  const [listing, setListing] = useState<SecretApprovalsListed | null>(null);
  const [states, setStates] = useState<Record<string, RevokeState>>({});
  const [now, setNow] = useState(() => Date.now());

  useLayoutEffect(() => {
    const unsubscribe = client.onSecretApprovalsListed(frame => {
      if (frame.chat_id === chatId) {
        setListing(frame.approvals.length > 0 ? frame : null);
        setStates({});
        setNow(Date.now());
      }
    });
    const offStatus = client.onStatus(status => {
      if (status !== "open") setListing(null);
    });
    return () => { unsubscribe(); offStatus(); };
  }, [client, chatId]);

  useEffect(() => {
    if (!listing) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [listing]);

  if (!listing) return null;

  // Expired timed grants no longer exist: drop them from the notice.
  const live = listing.approvals.filter(entry => entry.expires_at === null || entry.expires_at * 1000 > now);
  if (live.length === 0) return null;

  const groups = new Map<string, SecretApprovalListing[]>();
  for (const entry of live) {
    const grants = groups.get(entry.name);
    if (grants) grants.push(entry);
    else groups.set(entry.name, [entry]);
  }

  function grantLabel(grant: SecretApprovalListing): string {
    const base = t(`secretApprovals.scope.${scopeKey(grant.scope)}`);
    if (grant.scope !== "ttl" || grant.expires_at === null) return base;
    const remaining = Math.max(0, Math.ceil((grant.expires_at * 1000 - now) / 1000));
    return `${base} · ${t("secretApprovals.expiresIn", { seconds: remaining })}`;
  }

  function revoke(name: string) {
    if (states[name]?.status === "busy") return;
    setStates(current => ({ ...current, [name]: { status: "busy" } }));
    void client.sendSecretRevoke(chatId, name).then(
      reply => setStates(current => ({
        ...current,
        [name]: { status: classifyRevokeReply(name, reply), reply },
      })),
      (error: unknown) => setStates(current => ({
        ...current,
        [name]: { status: "error", reply: error instanceof Error
          ? `${t("secretApprovals.failed")}\n${error.message}` : t("secretApprovals.failed") },
      })),
    );
  }

  return <ComposerNotice title={t("secretApprovals.title")} onDismiss={() => setListing(null)}>
    <ul className="max-h-48 overflow-auto">
      {[...groups.entries()].map(([name, grants]) => {
        const state = states[name];
        const locked = state?.status === "busy" || state?.status === "confirmed" || state?.status === "stale";
        return (
          <li key={name} className="flex items-center justify-between gap-2">
            <span className="min-w-0 break-words">
              <strong>{name}</strong>{" "}
              <span className="text-muted-foreground">{grants.map(grantLabel).join(" · ")}</span>
            </span>
            <Button variant="outline" size="sm" disabled={locked} onClick={() => revoke(name)}>
              {state?.status === "confirmed" ? t("secretApprovals.revoked") : t("secretApprovals.revoke")}
            </Button>
          </li>
        );
      })}
    </ul>
    {[...groups.entries()].map(([name]) => {
      const state = states[name];
      if (!state || state.status === "busy") return null;
      const text = state.status === "unconfirmed" && state.reply === ""
        ? t("secretApprovals.unconfirmed")
        : state.reply;
      return (
        <p key={name} className="max-h-24 overflow-auto whitespace-pre-wrap break-words">
          {name}: {text}
        </p>
      );
    })}
  </ComposerNotice>;
}
