import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SecretApprovalsNotice } from "@/components/SecretApprovalsNotice";
import { createStreamClient } from "./stream-client";

afterEach(() => { cleanup(); vi.useRealTimers(); });

function setup() {
  const messages: { content: string; chat_id: string; webui: boolean; turn_id: string }[] = [];
  const { client, socket } = createStreamClient(raw => {
    const frame = JSON.parse(raw);
    if (frame.type === "message") messages.push(frame);
  });
  const notice = (id: string) => <SecretApprovalsNotice key={id} client={client} chatId={id} />;
  const view = render(notice("A"));
  const emit = (frame: object) => act(() => socket.onmessage?.({ data: JSON.stringify(frame) } as MessageEvent));
  const listing = {
    type: "secret_approvals_listed", chat_id: "A",
    approvals: [
      { name: "api_key", scope: "session", expires_at: null },
      { name: "api_key", scope: "ttl", expires_at: Date.now() / 1000 + 900 },
      { name: "db.pass", scope: "once", expires_at: null },
    ],
  };
  return {
    emit, listing, messages,
    navigate: (id: string) => view.rerender(notice(id)),
  };
}

describe("secret approvals list control frames", () => {
  it("groups duplicate grants by name and sends /secret revoke once per click", () => {
    const { emit, listing, messages } = setup();
    emit(listing);
    expect(screen.getByText("api_key")).toBeVisible();
    expect(screen.getByText("db.pass")).toBeVisible();
    // One Revoke button per secret name, not per grant.
    expect(screen.getAllByRole("button", { name: /revoke/i })).toHaveLength(2);
    expect(messages).toEqual([]);
    const revoke = screen.getAllByRole("button", { name: /revoke/i })[0];
    fireEvent.click(revoke);
    // A second click while the first is in flight must not send again.
    fireEvent.click(revoke);
    expect(messages).toEqual([expect.objectContaining({
      content: "/secret revoke api_key", chat_id: "A", webui: true,
    })]);
    expect(messages[0].turn_id.startsWith("webui-system:")).toBe(true);
  });

  it("disables the group only on a confirmed revocation reply", async () => {
    const { emit, listing, messages } = setup();
    emit(listing);
    fireEvent.click(screen.getAllByRole("button", { name: /revoke/i })[0]);
    await act(async () => emit({
      event: "message", chat_id: "A", turn_id: messages[0].turn_id,
      text: "Revoked 1 grant(s) for `api_key` in this session and burned its live leases.",
    }));
    const button = screen.getByRole("button", { name: /revoked/i });
    expect(button).toBeDisabled();
    expect(screen.getByText(/api_key: Revoked 1 grant/)).toBeVisible();
    expect(messages).toHaveLength(1);
  });

  it("disables the group on a no-active-grants reply without claiming success", async () => {
    const { emit, listing, messages } = setup();
    emit(listing);
    fireEvent.click(screen.getAllByRole("button", { name: /revoke/i })[0]);
    await act(async () => emit({
      event: "message", chat_id: "A", turn_id: messages[0].turn_id,
      text: "No active grants to revoke for `api_key` in this session.",
    }));
    expect(screen.getAllByRole("button", { name: /revoke/i })[0]).toBeDisabled();
    expect(screen.getByText(/api_key: No active grants to revoke/)).toBeVisible();
  });

  it("keeps the button retryable on unrecognized or empty replies", async () => {
    const { emit, listing, messages } = setup();
    emit(listing);
    fireEvent.click(screen.getAllByRole("button", { name: /revoke/i })[0]);
    await act(async () => emit({
      event: "message", chat_id: "A", turn_id: messages[0].turn_id,
      text: "Some unexpected gateway answer.",
    }));
    const button = screen.getAllByRole("button", { name: /revoke/i })[0];
    expect(button).toBeEnabled();
    expect(screen.getByText(/api_key: Some unexpected gateway answer/)).toBeVisible();

    // An empty reply implies nothing: the group stays retryable with a hint.
    fireEvent.click(button);
    await act(async () => emit({
      event: "message", chat_id: "A", turn_id: messages[1].turn_id, text: "",
    }));
    expect(screen.getAllByRole("button", { name: /revoke/i })[0]).toBeEnabled();
    expect(screen.getByText(/api_key:/)).toBeVisible();
    expect(messages).toHaveLength(2);
  });

  it("keeps the button retryable on command errors", async () => {
    const { emit, listing, messages } = setup();
    emit(listing);
    fireEvent.click(screen.getAllByRole("button", { name: /revoke/i })[0]);
    await act(async () => emit({
      event: "error", chat_id: "A", turn_id: messages[0].turn_id,
      detail: "command_rejected", reason: "request expired",
    }));
    expect(screen.getAllByRole("button", { name: /revoke/i })[0]).toBeEnabled();
    expect(screen.getByText(/command_rejected:request expired/)).toBeVisible();
  });

  it("counts down timed grants and removes them when they expire", () => {
    vi.useFakeTimers();
    const { emit, messages } = setup();
    const listing = {
      type: "secret_approvals_listed", chat_id: "A",
      approvals: [{ name: "timed_only", scope: "ttl", expires_at: Date.now() / 1000 + 30 }],
    };
    emit(listing);
    expect(screen.getByText(/expires in 30s/)).toBeVisible();
    act(() => { vi.advanceTimersByTime(15_000); });
    expect(screen.getByText(/expires in 15s/)).toBeVisible();
    act(() => { vi.advanceTimersByTime(16_000); });
    // The grant expired: the notice is gone and nothing was sent.
    expect(screen.queryByRole("region")).toBeNull();
    expect(messages).toEqual([]);
  });

  it("clears the notice on an authoritative empty listing", () => {
    const { emit, listing, messages } = setup();
    emit(listing);
    expect(screen.getByRole("region")).toBeVisible();
    emit({ type: "secret_approvals_listed", chat_id: "A", approvals: [] });
    expect(screen.queryByRole("region")).toBeNull();
    expect(messages).toEqual([]);
  });

  it("replaces the notice with the newest listing frame", () => {
    const { emit, listing, messages } = setup();
    emit(listing);
    emit({ ...listing, approvals: [{ name: "only_one", scope: "once", expires_at: null }] });
    expect(screen.queryByText("api_key")).toBeNull();
    expect(screen.getByText("only_one")).toBeVisible();
    expect(messages).toEqual([]);
  });

  it("drops other chats, unsafe names, unknown scopes and assistant text", () => {
    const { emit, listing, messages, navigate } = setup();
    emit({ ...listing, chat_id: "B" });
    expect(screen.queryByRole("region")).toBeNull();
    emit({ ...listing, approvals: [{ name: "bad name", scope: "session", expires_at: null }] });
    expect(screen.queryByRole("region")).toBeNull();
    emit({ ...listing, approvals: [{ name: "ok", scope: "forever", expires_at: null }] });
    expect(screen.queryByRole("region")).toBeNull();
    emit({ event: "message", chat_id: "A", text: JSON.stringify(listing) });
    expect(screen.queryByRole("region")).toBeNull();
    emit(listing);
    expect(screen.getByRole("region")).toBeVisible();
    navigate("B");
    expect(screen.queryByRole("region")).toBeNull();
    expect(messages).toEqual([]);
  });
});
