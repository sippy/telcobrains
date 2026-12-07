import { expect, test, type WebSocketRoute } from "@playwright/test";
import type { Outbound } from "../src/lib/types";

test("secret approval is chat-scoped and requires an explicit WebUI user command", async ({ page }) => {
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

  const request = {
    type: "secret_approval_requested", chat_id: chatId, request_id: "abcdef123456",
    name: "fixture_api_key", purpose: "Read the fixture report", expires_at: Date.now() / 1000 + 300,
  };
  const emit = (frame: object) => attachedSocket!.send(JSON.stringify(frame));
  const approve = page.getByRole("button", { name: /approve/i });
  emit({ ...request, chat_id: "other-chat", request_id: "012345abcdef", name: "other_api_key" });
  // Wait for a subsequent frame to render before checking the absence of a popup.
  emit({ event: "message", chat_id: chatId, turn_id: "barrier", text: "Fixture socket ready" });
  await expect(page.getByText("Fixture socket ready", { exact: true })).toBeVisible();
  await expect(approve).toHaveCount(0);
  await expect(page.getByText("other_api_key")).toHaveCount(0);

  emit(request);
  await expect(page.getByText(request.name)).toBeVisible();
  await expect(page.getByText(request.purpose)).toBeVisible();
  await expect(approve).toBeVisible();
  expect(messages).toEqual([]);
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.getByRole("button", { name: "Rebuild subscription" }).click();
  await expect(approve).toBeVisible();
  expect(messages).toEqual([]);
  await approve.click();

  // Both the bare command and the explicit session argument grant session scope.
  await expect.poll(() => messages).toEqual([expect.objectContaining({
    type: "message", chat_id: chatId, webui: true,
    content: expect.stringMatching(new RegExp(`^/secret approve ${request.request_id}(?: session)?$`)),
  })]);

  const staleReply = "Request <b>abcdef123456</b> not found or already resolved.";
  emit({ event: "message", chat_id: chatId, turn_id: messages[0].turn_id, text: staleReply });
  const result = page.getByRole("alert", { name: "Secret request result" });
  await expect(result).toContainText(staleReply);
  await expect(result.locator("b")).toHaveCount(0);
});
