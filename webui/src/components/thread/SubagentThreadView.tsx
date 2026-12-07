import { ArrowDown } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";

import { ThreadHistoryStatus } from "@/components/thread/ThreadHistoryStatus";
import { ThreadMessages } from "@/components/thread/ThreadMessages";
import { ThreadCameraController } from "@/components/thread/thread-camera";
import { NEAR_BOTTOM_PX, ThreadMotionCoordinator } from "@/components/thread/thread-motion";
import { Button } from "@/components/ui/button";
import type { UIMessage } from "@/lib/types";

// Matches the shared viewport's external-composer inset: the sub-session panel
// has no composer dock, so the control sits at the same resting distance.
const SCROLL_BUTTON_BOTTOM_PX = 16;

interface SubagentThreadViewProps {
  messages: UIMessage[];
  loading: boolean;
  error: string | null;
  isStreaming: boolean;
  activeTurnId?: string | null;
  runStartedAt: number;
  onRetry: () => void;
  /** Optional content rendered at the top of the sub-session scroll region. */
  before?: ReactNode;
}

/**
 * Owns a sub-agent session's scroll region and its live-tail motion. It reuses
 * the shared {@link ThreadMotionCoordinator} and {@link ThreadCameraController}
 * so the panel follows the same scroll policy as the main thread while owning
 * exactly one scroller of its own; a new instance is mounted per sub-session
 * (and per open), so each sub-session's reading position stays isolated.
 */
export function SubagentThreadView({ messages, loading, error, isStreaming, activeTurnId, runStartedAt, onRetry, before }: SubagentThreadViewProps) {
  const { t } = useTranslation("common");
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const contentRef = useRef<HTMLDivElement | null>(null);
  const lastMessageRowRef = useRef<HTMLElement | null>(null);
  const openedRef = useRef(false);
  const [contentBelowViewport, setContentBelowViewport] = useState(false);
  const [navigatingToBottom, setNavigatingToBottom] = useState(false);
  const hasMessages = messages.length > 0;

  const refreshLastMessageRow = useCallback(() => {
    lastMessageRowRef.current = null;
    const rows = contentRef.current?.querySelectorAll<HTMLElement>(".thread-message-row");
    if (!rows) return;
    for (let index = rows.length - 1; index >= 0; index--) {
      if (rows[index].getBoundingClientRect().height > 0) {
        lastMessageRowRef.current = rows[index];
        break;
      }
    }
  }, []);

  const updateContentVisibility = useCallback(() => {
    const viewport = scrollRef.current;
    const lastRow = lastMessageRowRef.current;
    setContentBelowViewport(Boolean(
      viewport && lastRow
        && lastRow.getBoundingClientRect().bottom > viewport.getBoundingClientRect().bottom,
    ));
  }, []);

  const threadMotionRef = useRef<ThreadMotionCoordinator | null>(null);
  if (threadMotionRef.current === null) {
    const camera = new ThreadCameraController(() => scrollRef.current, {
      onSettled: () => threadMotionRef.current?.cameraSettled(),
    });
    threadMotionRef.current = new ThreadMotionCoordinator({
      camera,
      measure: () => {
        const el = scrollRef.current;
        if (!el) return null;
        const scrollHeight = el.scrollHeight;
        const clientHeight = el.clientHeight;
        return {
          scrollTop: el.scrollTop,
          scrollHeight,
          clientHeight,
          maxScrollTop: Math.max(0, scrollHeight - clientHeight),
          composerHeight: 0,
          promptTop: null,
        };
      },
      onLatestNavigationSettled: () => {
        setNavigatingToBottom(false);
        updateContentVisibility();
      },
      onGeometry: () => {
        updateContentVisibility();
      },
    });
  }

  // Position the reader at the live tail the first time this sub-session
  // renders, then follow its ongoing output. A switch or close remounts the
  // view, so this runs fresh for every sub-session.
  useLayoutEffect(() => {
    if (!hasMessages || openedRef.current) return;
    openedRef.current = true;
    threadMotionRef.current?.engageLiveFollow();
  }, [hasMessages]);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    const content = contentRef.current;
    if (!el) return;
    const reconcile = () => {
      refreshLastMessageRow();
      threadMotionRef.current?.reconcileObservedGeometry();
      updateContentVisibility();
    };
    reconcile();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(reconcile);
    observer?.observe(el);
    if (content) observer?.observe(content);
    window.addEventListener("resize", reconcile);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", reconcile);
    };
  }, [hasMessages, messages, refreshLastMessageRow, updateContentVisibility]);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const maxTop = () => Math.max(0, el.scrollHeight - el.clientHeight);
    const nearBottom = () => el.scrollHeight - el.scrollTop - el.clientHeight < NEAR_BOTTOM_PX;
    const stopNavigation = () => {
      if (threadMotionRef.current?.snapshot().mode !== "navigating-latest") setNavigatingToBottom(false);
    };
    const directionFromDelta = (deltaY: number): "backward" | "forward" | null =>
      deltaY < 0 ? "backward" : deltaY > 0 ? "forward" : null;
    const directionalInput = (direction: "backward" | "forward" | null) => {
      if (!direction) return;
      threadMotionRef.current?.handleUserScrollIntent(el.scrollTop < maxTop(), direction === "forward");
      stopNavigation();
      updateContentVisibility();
    };

    const handleScroll = () => {
      updateContentVisibility();
      threadMotionRef.current?.observeScroll(nearBottom());
      stopNavigation();
    };
    const handleWheel = (event: WheelEvent) => {
      if (event.defaultPrevented || event.ctrlKey || Math.abs(event.deltaY) <= Math.abs(event.deltaX)) return;
      directionalInput(directionFromDelta(event.deltaY));
    };
    const handlePointerDown = (event: PointerEvent) => {
      if (event.button === 0 && event.target === el) {
        threadMotionRef.current?.takeUserControl();
        stopNavigation();
        updateContentVisibility();
      }
    };
    const touch = { lastY: 0, active: false };
    const handleTouchStart = (event: TouchEvent) => {
      const point = event.touches[0];
      if (!point) return;
      touch.active = true;
      touch.lastY = point.clientY;
    };
    const handleTouchMove = (event: TouchEvent) => {
      const point = event.touches[0];
      if (!point || !touch.active) return;
      const delta = touch.lastY - point.clientY;
      touch.lastY = point.clientY;
      directionalInput(directionFromDelta(delta));
    };
    const handleTouchEnd = () => { touch.active = false; };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === "ArrowDown" || event.key === "PageDown" || event.key === "End") directionalInput("forward");
      else if (event.key === "ArrowUp" || event.key === "PageUp" || event.key === "Home") directionalInput("backward");
    };

    handleScroll();
    el.addEventListener("scroll", handleScroll, { passive: true });
    el.addEventListener("wheel", handleWheel, { passive: true });
    el.addEventListener("pointerdown", handlePointerDown);
    el.addEventListener("touchstart", handleTouchStart, { passive: true });
    el.addEventListener("touchmove", handleTouchMove, { passive: false });
    el.addEventListener("touchend", handleTouchEnd, { passive: true });
    el.addEventListener("touchcancel", handleTouchEnd, { passive: true });
    el.addEventListener("keydown", handleKeyDown);
    return () => {
      el.removeEventListener("scroll", handleScroll);
      el.removeEventListener("wheel", handleWheel);
      el.removeEventListener("pointerdown", handlePointerDown);
      el.removeEventListener("touchstart", handleTouchStart);
      el.removeEventListener("touchmove", handleTouchMove);
      el.removeEventListener("touchend", handleTouchEnd);
      el.removeEventListener("touchcancel", handleTouchEnd);
      el.removeEventListener("keydown", handleKeyDown);
    };
  }, [hasMessages, updateContentVisibility]);

  useEffect(() => () => {
    threadMotionRef.current?.dispose();
  }, []);

  const scrollToLatest = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const top = Math.max(0, el.scrollHeight - el.clientHeight);
    const result = threadMotionRef.current?.navigateLatestTo(top);
    setNavigatingToBottom(result === "started" || result === "retargeted");
  }, []);

  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <div
        ref={scrollRef}
        data-testid="subagent-thread-scroll"
        className="min-h-0 flex-1 overflow-y-auto overscroll-contain py-5"
      >
        {before}
        {loading || error ? <ThreadHistoryStatus className="relative" loading={loading} error={error} onRetry={onRetry} /> : null}
        <div ref={contentRef}>
          <ThreadMessages messages={messages} isStreaming={isStreaming} activeTurnId={activeTurnId} runStartedAt={runStartedAt} />
        </div>
      </div>
      {contentBelowViewport && !navigatingToBottom ? (
        <div
          className="absolute left-1/2 z-20 -translate-x-1/2"
          style={{ bottom: SCROLL_BUTTON_BOTTOM_PX }}
        >
          <Button
            type="button"
            variant="outline"
            size="icon"
            onClick={scrollToLatest}
            className="h-8 w-8 rounded-full bg-background/90 backdrop-blur animate-in fade-in-0 zoom-in-95"
            aria-label={t("thread.scrollToBottom")}
          >
            <ArrowDown className="h-4 w-4" aria-hidden />
          </Button>
        </div>
      ) : null}
    </div>
  );
}
