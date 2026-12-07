import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SecretApprovalPopup } from "@/components/SecretApprovalPopup";
import { createStreamClient } from "./stream-client";

afterEach(() => { cleanup(); vi.useRealTimers(); });

function setup() {
  const messages: { content: string; chat_id: string; webui: boolean; turn_id: string }[] = [];
  const { client, socket } = createStreamClient(raw => {
    const frame = JSON.parse(raw);
    if (frame.type === "message") messages.push(frame);
  });
  const popup = (id: string) => <SecretApprovalPopup key={id} client={client} chatId={id} />;
  const view = render(popup("A"));
  const emit = (frame: object) => act(() => socket.onmessage?.({ data: JSON.stringify(frame) } as MessageEvent));
  const request = { type: "secret_approval_requested", request_id: "req1", chat_id: "A",
    name: "<img src=x>", purpose: "<script>example</script>", expires_at: Date.now() / 1000 + 30 };
  return { emit, request, messages, socket, navigate: (id: string) => view.rerender(popup(id)) };
}

describe("secret approval control frames", () => {
  it.each([
    ["session", "Approve", "/secret approve req1 session"],
    ["once", "Approve", "/secret approve req1 once"],
    ["900", "Approve", "/secret approve req1 900"],
    ["session", "Deny", "/secret deny req1"],
  ])("sends the %s %s decision only on click", (scope, button, content) => {
    const { emit, request, messages } = setup();
    emit(request); emit(request);
    expect(screen.getByText(request.name)).toBeVisible();
    expect(screen.getByText(request.purpose)).toBeVisible();
    expect(screen.getByRole("region").querySelector("script,img")).toBeNull();
    const select = screen.getByRole("combobox");
    expect(select).toHaveValue("session");
    fireEvent.change(select, { target: { value: scope } });
    expect(messages).toEqual([]);
    fireEvent.click(screen.getByRole("button", { name: button }));
    emit(request);
    expect(screen.queryByRole("region")).toBeNull();
    expect(messages).toEqual([expect.objectContaining({ content, chat_id: "A", webui: true })]);
  });

  it.each([
    ["Approve", "Approved. Secret access granted for scope: session."],
    ["Deny", "Denied request `req1`."],
  ])("does not interrupt the user after successful %s", async (button, reply) => {
    const { emit, request, messages } = setup();
    emit(request);
    fireEvent.click(screen.getByRole("button", { name: button }));
    await act(async () => emit({ event: "message", chat_id: "A", turn_id: messages[0].turn_id, text: reply }));
    expect(screen.queryByRole("region")).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(messages).toHaveLength(1);
  });

  it("shows a stale gateway reply as plain text without opening a dialog", async () => {
    const { emit, request, messages } = setup();
    emit(request);
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    const turn = { chat_id: "A", turn_id: messages[0].turn_id };
    emit({ event: "message_accepted", ...turn });
    emit({ event: "turn_end", ...turn });
    emit({ event: "message", ...turn, chat_id: "B", text: "Wrong chat" });
    expect(screen.queryByRole("alert")).toBeNull();
    const reply = "Request `req1` not found or already resolved. <img src=x>";
    emit({ event: "message", ...turn, text: reply });
    const notice = await screen.findByRole("alert");
    expect(notice).toHaveTextContent(reply);
    expect(notice.querySelector("img")).toBeNull();
    expect(screen.queryByRole("dialog")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("includes the gateway rejection detail when the decision command fails", async () => {
    const { emit, request, messages } = setup();
    emit(request);
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    emit({ event: "error", chat_id: "A", turn_id: messages[0].turn_id,
      detail: "command_rejected", reason: "request expired" });
    expect(await screen.findByRole("alert")).toHaveTextContent(/command_rejected:request expired/);
  });

  it("does not show a late result in another chat", async () => {
    const { emit, request, messages, navigate } = setup();
    emit(request);
    fireEvent.click(screen.getByRole("button", { name: "Deny" }));
    navigate("B");
    await act(async () => emit({ event: "message", chat_id: "A", turn_id: messages[0].turn_id, text: "Denied" }));
    expect(screen.queryByRole("region")).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("drops other chats, assistant text, unsafe IDs and expired requests", () => {
    const { emit, request, messages, navigate } = setup();
    emit({ ...request, chat_id: "B" });
    emit({ event: "message", chat_id: "A", text: JSON.stringify(request) });
    emit({ ...request, request_id: "id session" });
    emit({ ...request, expires_at: Date.now() / 1000 });
    expect(screen.queryByRole("region")).toBeNull();
    emit(request);
    expect(screen.getByRole("region")).toBeVisible();
    navigate("B"); navigate("A"); emit(request);
    expect(screen.queryByRole("region")).toBeNull();
    expect(messages).toEqual([]);
  });

  it("dismisses without a command and expires the next queued request", () => {
    vi.useFakeTimers();
    const { emit, request, messages } = setup();
    emit(request); emit({ ...request, request_id: "req2", name: "Second secret" });
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));
    expect(screen.getByText("Second secret")).toBeVisible();
    act(() => vi.advanceTimersByTime(30_001));
    expect(screen.queryByRole("region")).toBeNull();
    expect(messages).toEqual([]);
  });

  it("checks the deadline at click time even if the browser delayed its timer", () => {
    vi.useFakeTimers();
    const { emit, request, messages } = setup();
    emit(request);
    expect(screen.getByRole("region").querySelector("time")).toHaveAttribute(
      "datetime", new Date(request.expires_at * 1000).toISOString(),
    );
    vi.setSystemTime(request.expires_at * 1000);
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(messages).toEqual([]);
  });

  it("does not queue a disconnected decision for the next chat connection", async () => {
    const { emit, request, messages, socket } = setup();
    emit(request);
    socket.readyState = 3;
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/could not confirm/i);
    socket.readyState = 1;
    act(() => socket.onopen?.());
    expect(messages).toEqual([]);
  });
});
