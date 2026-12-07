import { AlertTriangle, X } from "lucide-react";
import type { ReactNode } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { resolveModelRequestFailureCopy } from "@/lib/model-request-failure";
import { cn } from "@/lib/utils";
import type { StreamError } from "@/lib/nanobot-client";

interface StreamErrorNoticeProps {
  error: StreamError;
  onDismiss: () => void;
  onOpenSettings?: () => void;
}

/**
 * Fallback banner for transport-level faults that cannot be attached to a
 * visible failed message. ``role="alert"`` + ``aria-live="assertive"``
 * ensures screen readers announce the failure.
 */
export function StreamErrorNotice({ error, onDismiss, onOpenSettings }: StreamErrorNoticeProps) {
  const { t } = useTranslation();
  const { title, body } = resolveCopy(error, t);

  return (
    <ComposerNotice title={title} onDismiss={onDismiss} error>
        <p className="mt-0.5 text-destructive">{body}</p>
        {error.kind === "model_request_failed" && onOpenSettings ? (
          <Button variant="link" size="sm" className="h-auto px-0 py-1" onClick={onOpenSettings}>
            {t("thread.composer.reauthSettings")}
          </Button>
        ) : null}
    </ComposerNotice>
  );
}

export function ComposerNotice({ title, children, onDismiss, error = false }: {
  title: string; children: ReactNode; onDismiss: () => void; error?: boolean;
}) {
  const { t } = useTranslation();
  return (
    <section
      role={error ? "alert" : "region"}
      aria-label={title}
      aria-live={error ? "assertive" : "polite"}
      className={cn(
        "thread-composer-notice mb-2 flex items-start gap-2 rounded-control border px-3 py-2 text-[12px] leading-5",
        "animate-in fade-in-0 slide-in-from-bottom-1",
        error ? "border-destructive/30 bg-destructive/10 text-destructive" : "border-border bg-background text-foreground",
      )}
    >
      {error && <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />}
      <div className="min-w-0 flex-1">
        <p className="font-medium">{title}</p>
        {children}
      </div>
      <Button
        variant="ghost"
        size="icon"
        onClick={onDismiss}
        aria-label={t("common.dismiss")}
        className={cn("h-6 w-6 shrink-0", error && "text-destructive hover:text-destructive")}
      >
        <X className="h-3.5 w-3.5" />
      </Button>
    </section>
  );
}

function resolveCopy(
  error: StreamError,
  t: TFunction,
): { title: string; body: string } {
  switch (error.kind) {
    case "message_too_big":
      return {
        title: t("errors.messageTooBig.title"),
        body: t("errors.messageTooBig.body"),
      };
    case "workspace_scope_rejected":
      return {
        title: t("errors.workspaceScopeRejected.title"),
        body: t("errors.workspaceScopeRejected.body"),
      };
    case "turn_rejected":
      return {
        title: t("errors.turnRejected.title"),
        body: t("errors.turnRejected.body"),
      };
    case "model_request_failed":
      return resolveModelRequestFailureCopy(error, t);
    default: {
      const _exhaustive: never = error;
      return { title: String(_exhaustive), body: "" };
    }
  }
}
