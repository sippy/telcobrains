import { expect, test, type WebSocketRoute } from "@playwright/test";
import type { Outbound } from "../src/lib/types";

test("secret approvals notice groups duplicates and revokes via the authenticated command path", async ({ page }) => {
  const chatId = "answer-order";
  await page.addInitScript(() => localStorage.setItem("nanobot.locale", "en"));
  await page.route("**/api/**", route => route.fulfill({ status: 404, json: {} }));
  await page.route("**/api/commands", route => route.fulfill({ json: { commands: [] } }));
  await page.route("**/api/sessions/*/webui-thread?*", route => route.fulfill({ json: {
    schemaVersion: 3, projection: "events", events: [], has_more: false, has_pending_tool_calls: false,
  } }));

  let attachedSocket: WebSocketRoute | undefined;
  const messages: Extract<Outbound, { type: "message" }>[] = [];
  await page.routeWebSocket("**/answer-order-socket", socket => socket.onMessage(raw => {
    const frame: Outbound = JSON.parse(String(raw));
    if (frame.type === "attach" && frame.chat_id === chatId) {
      socket.send(JSON.stringify({ event: "attached", chat_id: chatId }));
      attachedSocket = socket;
    } else if (frame.type === "message") {
      messages.push(frame);
    }
  }));
  await page.goto("/browser/fixture.html?case=answer-order&sendable=1");
  await expect.poll(() => Boolean(attachedSocket)).toBe(true);
  await expect(page.getByRole("status", { name: "Loading conversation…" })).toHaveCount(0);

  const emit = (frame: object) => attachedSocket!.send(JSON.stringify(frame));
  const listing = {
    type: "secret_approvals_listed", chat_id: chatId,
    approvals: [
      { name: "fixture_api_key", scope: "session", expires_at: null },
      { name: "fixture_api_key", scope: "ttl", expires_at: Date.now() / 1000 + 900 },
    ],
  };
  emit(listing);
  // Duplicate grants group into one row with a single Revoke button.
  await expect(page.getByText("fixture_api_key")).toBeVisible();
  await expect(page.getByRole("button", { name: /revoke/i })).toHaveCount(1);
  expect(messages).toEqual([]);
  const revoke = page.getByRole("button", { name: /revoke/i });
  await revoke.click();
  await expect.poll(() => messages).toEqual([expect.objectContaining({
    type: "message", chat_id: chatId, webui: true,
    content: "/secret revoke fixture_api_key",
  })]);

  // A confirmed revocation disables the row; an authoritative empty listing clears the notice.
  emit({
    event: "message", chat_id: chatId, turn_id: messages[0].turn_id,
    text: "Revoked 1 grant(s) for `fixture_api_key` in this session and burned its live leases.",
  });
  await expect(page.getByRole("button", { name: /revoked/i })).toBeDisabled();
  emit({ type: "secret_approvals_listed", chat_id: chatId, approvals: [] });
  await expect(page.getByText("fixture_api_key")).toHaveCount(0);
});
