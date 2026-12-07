import { describe, expect, it } from "vitest";

import i18n from "@/i18n";
import { resolveModelRequestFailureCopy } from "@/lib/model-request-failure";

describe("model request failure copy", () => {
  it("maps every sanitized provider error category to a specific cause", () => {
    const titles = ["authentication", "billing", "connection", "timeout", "rate_limit", "usage_limit", "server", "unknown"].map(
      (errorKind) => resolveModelRequestFailureCopy({ errorKind }, i18n.t).title,
    );

    expect(titles).toEqual([
      "Model provider authorization failed",
      "Model provider quota is unavailable",
      "Model connection failed",
      "Model provider request timed out",
      "Model provider rate limit reached",
      "Model provider usage limit reached",
      "Model provider service error",
      "Model provider request failed",
    ]);
  });

  it("reports the usage-limit reset time and zone from clean fields only", () => {
    expect(resolveModelRequestFailureCopy(
      { errorKind: "usage_limit", resetTime: "1pm", resetTimezone: "America/Vancouver" },
      i18n.t,
    ).body).toBe(
      "The provider account has reached its subscription usage limit. It resets at 1pm (America/Vancouver). Try again after it resets.",
    );
  });

  it("falls back to the safe usage-limit copy when the reset details are absent", () => {
    expect(resolveModelRequestFailureCopy(
      { errorKind: "usage_limit" },
      i18n.t,
    ).body).toBe(
      "The provider account has reached its subscription usage limit. Check the account and try again after the limit resets.",
    );
  });

  it("reports the final attempt and a concrete recovery action", () => {
    expect(resolveModelRequestFailureCopy(
      { errorKind: "connection", attempts: 4 },
      i18n.t,
    ).body).toBe(
      "Stopped after 4 attempts. Try again later or choose another model.",
    );
  });

  it("provides billing recovery without claiming a retry occurred", () => {
    expect(resolveModelRequestFailureCopy(
      { errorKind: "billing" },
      i18n.t,
    ).body).toBe(
      "Add credit or check billing for the provider account, then try again.",
    );
  });

  it("does not claim retries stopped without an attempt count", () => {
    const body = resolveModelRequestFailureCopy({ errorKind: "unknown" }, i18n.t).body;

    expect(body).toBe(
      "Try again later or choose another model.",
    );
  });

  it("reports a policy rejection with the exact provider code and no retry advice", () => {
    const copy = resolveModelRequestFailureCopy(
      { errorKind: "policy_rejection", providerCode: "cyber_policy" },
      i18n.t,
    );

    expect(copy.title).toBe("The provider declined this request");
    expect(copy.body).toBe("Provider reason: cyber_policy.");
    expect(copy.body).not.toMatch(/try again|another model|retry/i);
  });

  it("includes the sanitized provider sentence for a policy rejection", () => {
    const body = resolveModelRequestFailureCopy(
      {
        errorKind: "policy_rejection",
        providerCode: "cyber_policy",
        providerDetail:
          "This request was declined because it was assessed to describe a cyberattack technique.",
      },
      i18n.t,
    ).body;

    expect(body).toBe(
      "Provider reason: cyber_policy. This request was declined because it was assessed to describe a cyberattack technique.",
    );
  });

  it("keeps safe policy copy when the code is absent and offers no retry or model change", () => {
    const body = resolveModelRequestFailureCopy({ errorKind: "policy_rejection" }, i18n.t).body;

    expect(body).toBe("The provider declined this request for a policy reason.");
    expect(body).not.toMatch(/try again|another model|retry/i);
  });
});
