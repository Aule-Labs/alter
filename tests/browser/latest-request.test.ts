import { describe, expect, it } from "vitest";
import { LatestRequestGuard } from "../../apps/web/src/lib/latest-request.js";

describe("LatestRequestGuard", () => {
  it("allows only the newest request to publish a result", () => {
    const guard = new LatestRequestGuard();
    const first = guard.begin();
    const second = guard.begin();

    expect(guard.isCurrent(first)).toBe(false);
    expect(guard.isCurrent(second)).toBe(true);
  });

  it("invalidates a pending request when its selected model is replaced", () => {
    const guard = new LatestRequestGuard();
    const pending = guard.begin();

    guard.invalidate();

    expect(guard.isCurrent(pending)).toBe(false);
  });
});
