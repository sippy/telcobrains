import { createRef, type ReactNode } from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { SubagentThreadView } from "@/components/thread/SubagentThreadView";
import { ThreadMotionCoordinator } from "@/components/thread/thread-motion";
import type { UIMessage } from "@/lib/types";

function makeMessages(count: number): UIMessage[] {
  return Array.from({ length: count }, (_, index) => ({
    id: `sub-${index}`,
    role: "assistant" as const,
    content: `output ${index}`,
    createdAt: index,
  }));
}

interface ViewProps {
  messages: UIMessage[];
  isStreaming?: boolean;
  key?: string;
}

function viewElement({ messages, isStreaming = false, key }: ViewProps): ReactNode {
  return (
    <SubagentThreadView
      key={key}
      messages={messages}
      loading={false}
      error={null}
      isStreaming={isStreaming}
      activeTurnId={isStreaming ? "child-turn" : null}
      runStartedAt={1000}
      onRetry={() => {}}
    />
  );
}

function getScroller(container: HTMLElement): HTMLElement {
  const scroller = container.querySelector<HTMLElement>('[data-testid="subagent-thread-scroll"]');
  if (!scroller) throw new Error("subagent scrollport not found");
  return scroller;
}

function mockScrollGeometry(scroller: HTMLElement, height: number, viewport: number, top = 0) {
  Object.defineProperties(scroller, {
    scrollHeight: { configurable: true, value: height },
    clientHeight: { configurable: true, value: viewport },
    scrollTop: { configurable: true, writable: true, value: top },
  });
}

function mockMessageEnd(scroller: HTMLElement) {
  const rows = scroller.querySelectorAll<HTMLElement>(".thread-message-row");
  const row = rows[rows.length - 1];
  scroller.getBoundingClientRect = () => ({ bottom: scroller.clientHeight } as DOMRect);
  row.getBoundingClientRect = () => ({ height: 100, bottom: scroller.scrollHeight - scroller.scrollTop } as DOMRect);
  act(() => window.dispatchEvent(new Event("resize")));
}

function controlAnimationFrames() {
  let now = 0;
  let nextId = 1;
  const frames = new Map<number, FrameRequestCallback>();
  vi.spyOn(performance, "now").mockImplementation(() => now);
  vi.spyOn(window, "requestAnimationFrame").mockImplementation((callback) => {
    const id = nextId++;
    frames.set(id, callback);
    return id;
  });
  vi.spyOn(window, "cancelAnimationFrame").mockImplementation((id) => {
    frames.delete(id);
  });
  return {
    frame: (elapsedMs: number) => {
      now += elapsedMs;
      act(() => {
        for (const id of [...frames.keys()]) {
          const callback = frames.get(id);
          if (!callback) continue;
          frames.delete(id);
          callback(now);
        }
      });
    },
  };
}

function scroll(scroller: HTMLElement, top: number) {
  const delta = top - scroller.scrollTop;
  fireEvent.wheel(scroller, { deltaY: delta });
  scroller.scrollTop = top;
  fireEvent.scroll(scroller);
}

describe("SubagentThreadView live-tail scroll", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("opens a sub-session at the live tail and hides the jump control there", () => {
    const clock = controlAnimationFrames();
    const { container } = render(viewElement({ messages: makeMessages(6) }));
    const scroller = getScroller(container);
    mockScrollGeometry(scroller, 2_400, 600);
    mockMessageEnd(scroller);
    clock.frame(0);

    expect(scroller.scrollTop).toBe(1_800);
    expect(screen.queryByRole("button", { name: "Scroll to bottom" })).not.toBeInTheDocument();
  });

  it("shows the jump-to-latest control only while the reader is away from the live tail", () => {
    const clock = controlAnimationFrames();
    const { container } = render(viewElement({ messages: makeMessages(6) }));
    const scroller = getScroller(container);
    mockScrollGeometry(scroller, 2_400, 600);
    mockMessageEnd(scroller);
    clock.frame(0);

    scroll(scroller, 0);
    clock.frame(0);
    expect(scroller.scrollTop).toBe(0);
    expect(screen.getByRole("button", { name: "Scroll to bottom" })).toBeInTheDocument();

    scroll(scroller, 1_800);
    clock.frame(0);
    expect(scroller.scrollTop).toBe(1_800);
    expect(screen.queryByRole("button", { name: "Scroll to bottom" })).not.toBeInTheDocument();
  });

  it("jumps to the live tail through the shared scroll coordinator when the control is pressed", () => {
    const clock = controlAnimationFrames();
    const { container } = render(viewElement({ messages: makeMessages(6) }));
    const scroller = getScroller(container);
    mockScrollGeometry(scroller, 2_400, 600);
    mockMessageEnd(scroller);
    clock.frame(0);

    scroll(scroller, 400);
    clock.frame(0);
    const button = screen.getByRole("button", { name: "Scroll to bottom" });

    const navigate = vi.spyOn(ThreadMotionCoordinator.prototype, "navigateLatestTo").mockReturnValue("started");
    fireEvent.click(button);
    expect(navigate).toHaveBeenCalledWith(1_800);
  });

  it("keeps following the live tail through streamed output and resizes", () => {
    const clock = controlAnimationFrames();
    const { container, rerender } = render(viewElement({ messages: makeMessages(6) }));
    const scroller = getScroller(container);
    mockScrollGeometry(scroller, 2_400, 600);
    mockMessageEnd(scroller);
    clock.frame(0);
    expect(scroller.scrollTop).toBe(1_800);

    // Streamed output grows the transcript while the reader stays at the tail.
    mockScrollGeometry(scroller, 2_700, 600, scroller.scrollTop);
    rerender(viewElement({ messages: makeMessages(8) }));
    act(() => window.dispatchEvent(new Event("resize")));
    clock.frame(0);
    expect(scroller.scrollTop).toBe(2_100);

    // A later layout resize keeps the tail pinned.
    mockScrollGeometry(scroller, 3_100, 600, scroller.scrollTop);
    act(() => window.dispatchEvent(new Event("resize")));
    clock.frame(0);
    expect(scroller.scrollTop).toBe(2_500);
  });

  it("disengages follow when the reader scrolls up and preserves that reading position", () => {
    const clock = controlAnimationFrames();
    const { container, rerender } = render(viewElement({ messages: makeMessages(6) }));
    const scroller = getScroller(container);
    mockScrollGeometry(scroller, 2_400, 600);
    mockMessageEnd(scroller);
    clock.frame(0);
    expect(scroller.scrollTop).toBe(1_800);

    scroll(scroller, 500);
    clock.frame(0);
    expect(scroller.scrollTop).toBe(500);
    expect(screen.getByRole("button", { name: "Scroll to bottom" })).toBeInTheDocument();

    // New output must not drag the reader back to the tail.
    mockScrollGeometry(scroller, 2_900, 600, scroller.scrollTop);
    rerender(viewElement({ messages: makeMessages(8) }));
    act(() => window.dispatchEvent(new Event("resize")));
    clock.frame(0);
    expect(scroller.scrollTop).toBe(500);
  });

  it("re-engages output follow when the reader returns to the live tail by hand", () => {
    const clock = controlAnimationFrames();
    const { container } = render(viewElement({ messages: makeMessages(6) }));
    const scroller = getScroller(container);
    mockScrollGeometry(scroller, 2_400, 600);
    mockMessageEnd(scroller);
    clock.frame(0);

    scroll(scroller, 500);
    clock.frame(0);
    expect(screen.getByRole("button", { name: "Scroll to bottom" })).toBeInTheDocument();

    scroll(scroller, 1_800);
    clock.frame(0);
    expect(scroller.scrollTop).toBe(1_800);
    expect(screen.queryByRole("button", { name: "Scroll to bottom" })).not.toBeInTheDocument();

    // Follow continues after the hand return.
    mockScrollGeometry(scroller, 2_600, 600, scroller.scrollTop);
    act(() => window.dispatchEvent(new Event("resize")));
    clock.frame(0);
    expect(scroller.scrollTop).toBe(2_000);
  });

  it("isolates each sub-session's scroll state across switches and closes", () => {
    const dispose = vi.spyOn(ThreadMotionCoordinator.prototype, "dispose");
    const clock = controlAnimationFrames();
    const { container, rerender } = render(viewElement({ messages: makeMessages(4), key: "task-a" }));
    const scrollerA = getScroller(container);
    mockScrollGeometry(scrollerA, 2_000, 600);
    mockMessageEnd(scrollerA);
    clock.frame(0);

    // Reader A parks partway up their own transcript.
    scroll(scrollerA, 300);
    clock.frame(0);

    // Switching sub-sessions mounts a fresh reader at the new tail.
    rerender(viewElement({ messages: makeMessages(4), key: "task-b" }));
    const scrollerB = getScroller(container);
    expect(scrollerB).not.toBe(scrollerA);
    mockScrollGeometry(scrollerB, 2_600, 600);
    mockMessageEnd(scrollerB);
    clock.frame(0);
    expect(scrollerB.scrollTop).toBe(2_000);
    expect(screen.queryByRole("button", { name: "Scroll to bottom" })).not.toBeInTheDocument();

    // Closing a sub-session disposes its shared motion coordinator.
    dispose.mockClear();
    rerender(null);
    expect(dispose).toHaveBeenCalled();
  });

  it("keeps the sub-session scroll independent of a surrounding parent scroll region", () => {
    const clock = controlAnimationFrames();
    const parentRef = createRef<HTMLDivElement>();
    const parentScrolls = vi.fn();
    const { container } = render(
      <div ref={parentRef} className="overflow-y-auto" style={{ height: 400, width: 500 }}>
        <div style={{ height: 1_200 }}>
          {viewElement({ messages: makeMessages(6) })}
        </div>
      </div>,
    );
    const parent = parentRef.current!;
    const scroller = getScroller(container);
    Object.defineProperties(parent, {
      scrollHeight: { configurable: true, value: 1_200 },
      clientHeight: { configurable: true, value: 400 },
      scrollTop: { configurable: true, writable: true, value: 500 },
    });
    parent.addEventListener("scroll", parentScrolls);

    mockScrollGeometry(scroller, 2_400, 600);
    mockMessageEnd(scroller);
    clock.frame(0);
    expect(scroller.scrollTop).toBe(1_800);
    expect(parent.scrollTop).toBe(500);

    // Streaming the sub-session pins only its own scroller.
    mockScrollGeometry(scroller, 2_800, 600, scroller.scrollTop);
    act(() => window.dispatchEvent(new Event("resize")));
    clock.frame(0);
    expect(scroller.scrollTop).toBe(2_200);
    expect(parent.scrollTop).toBe(500);
    expect(parentScrolls).not.toHaveBeenCalled();

    // The parent scrolls independently without disturbing the sub-session.
    parent.scrollTop = 100;
    parent.dispatchEvent(new Event("scroll"));
    expect(parentScrolls).toHaveBeenCalledTimes(1);
    expect(scroller.scrollTop).toBe(2_200);
  });
});
