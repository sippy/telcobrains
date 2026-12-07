import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { NanobotClient, SecretApprovalRequest } from "@/lib/nanobot-client";
import { Button } from "@/components/ui/button";
import { ComposerNotice } from "@/components/thread/StreamErrorNotice";

type Decision = Parameters<NanobotClient["sendSecretDecision"]>[1];

/** Mounted only for the visible active chat, keyed by chat ID. */
export function SecretApprovalPopup({ client, chatId }: { client: NanobotClient; chatId: string }) {
  const { t } = useTranslation();
  const [result, setResult] = useState<string | null>(null);
  const [waiting, setWaiting] = useState(false);
  const [queue, setQueue] = useState<SecretApprovalRequest[]>([]);
  useLayoutEffect(() => {
    const unsubscribe = client.onSecretApproval(request => {
      if (request.chat_id === chatId) setQueue(current => [...current, request]);
    });
    const offStatus = client.onStatus(status => {
      if (status !== "open") setQueue([]);
    });
    return () => { unsubscribe(); offStatus(); };
  }, [client, chatId]);

  const request = queue[0];
  useEffect(() => {
    if (!request) return;
    let timer: ReturnType<typeof setTimeout>;
    function expire() {
      const remaining = request.expires_at * 1000 - Date.now();
      if (remaining > 0) timer = setTimeout(expire, Math.min(remaining, 2 ** 31 - 1));
      else setQueue(current => current.filter(item => item.expires_at * 1000 > Date.now()));
    }
    expire();
    return () => clearTimeout(timer);
  }, [request]);

  if (result !== null) {
    return <ComposerNotice title={t("secretApproval.result")} onDismiss={() => setResult(null)} error>
      <p className="max-h-64 overflow-auto whitespace-pre-wrap break-words">{result}</p>
    </ComposerNotice>;
  }
  if (waiting || !request || request.chat_id !== chatId || request.expires_at * 1000 <= Date.now()) return null;
  return <DecisionNotice key={request.request_id} request={request}
    finish={decision => {
      setQueue(current => current.filter(item => item !== request));
      if (!decision || request.expires_at * 1000 <= Date.now()) return;
      setWaiting(true);
      void client.sendSecretDecision(request, decision).then(
        reply => {
          // Slash commands currently return text. Suppress only the exact success reply
          // for this decision; unknown replies must remain visible to the operator.
          const expected = decision === "deny" ? `Denied request \`${request.request_id}\`.`
            : `Approved. Secret access granted for scope: ${decision === "900" ? "ttl (900s)" : decision}.`;
          if (reply !== expected) setResult(reply || t("secretApproval.failed"));
        },
        (error: unknown) => setResult(error instanceof Error
          ? `${t("secretApproval.failed")}\n${error.message}` : t("secretApproval.failed")),
      ).finally(() => setWaiting(false));
    }} />;
}

function DecisionNotice({ request, finish }: {
  request: SecretApprovalRequest; finish: (decision?: Decision) => void;
}) {
  const { t, i18n } = useTranslation();
  const deadline = new Date(request.expires_at * 1000);
  const [scope, setScope] = useState<"once" | "session" | "900">("session");
  const consumed = useRef(false);
  function choose(decision?: Decision) {
    if (consumed.current) return;
    consumed.current = true;
    finish(decision);
  }
  return <ComposerNotice title={t("secretApproval.title")} onDismiss={() => choose()}>
      <p className="max-h-32 overflow-auto whitespace-pre-wrap break-words">
        <strong>{request.name}</strong>{"\n"}{request.purpose}
      </p>
      <p className="text-sm text-muted-foreground">{t("secretApproval.deadline")}{" "}
        <time dateTime={deadline.toISOString()}>{deadline.toLocaleString(i18n.language)}</time>
      </p>
      <label>{t("secretApproval.duration")}{" "}
        <select value={scope} onChange={e => {
          const value = e.target.value;
          if (value === "session" || value === "once" || value === "900") setScope(value);
        }}>
          <option value="once">{t("secretApproval.once")}</option>
          <option value="session">{t("secretApproval.session")}</option>
          <option value="900">{t("secretApproval.timed")}</option>
        </select>
      </label>
      <div className="flex justify-end gap-2">
        <Button variant="outline" onClick={() => choose("deny")}>{t("secretApproval.deny")}</Button>
        <Button onClick={() => choose(scope)}>{t("secretApproval.approve")}</Button>
      </div>
  </ComposerNotice>;
}
