import { useMemo } from "react";
import { useTranslation } from "react-i18next";

import { SubagentThreadView } from "@/components/thread/SubagentThreadView";
import { ExecSessionCommandsContext } from "@/components/thread/activity/exec-session-context";
import { execSessionCommands } from "@/components/thread/activity/exec-session-model";
import { useSubagentThread } from "@/components/thread/useSubagentThread";
import type { SubagentTaskSnapshot } from "@/lib/types";

interface SubagentThreadProps {
  token: string;
  sessionKey: string;
  task: SubagentTaskSnapshot;
  historyEnabled: boolean;
  isStreaming: boolean;
}

export function SubagentThread({ token, sessionKey, task, historyEnabled, isStreaming }: SubagentThreadProps) {
  const { t } = useTranslation("common");
  const { messages, loading, error, activeTurnId, retry } = useSubagentThread({ token, sessionKey, task, historyEnabled });
  const commands = useMemo(() => execSessionCommands(messages), [messages]);
  const statusBanner = task.state === "interrupted" || task.error ? (
    <div className="space-y-2 px-5 pb-4 text-sm">
      {task.state === "interrupted" ? <p className="text-muted-foreground">{t("thread.subagents.interruptedHelp")}</p> : null}
      {task.error ? <p role="alert" className="whitespace-pre-wrap break-words text-destructive">{task.error}</p> : null}
    </div>
  ) : null;
  return <ExecSessionCommandsContext.Provider value={commands}>
    <SubagentThreadView messages={messages} loading={loading} error={error} isStreaming={isStreaming}
      activeTurnId={activeTurnId} runStartedAt={task.created_at} onRetry={retry} before={statusBanner} />
  </ExecSessionCommandsContext.Provider>;
}
