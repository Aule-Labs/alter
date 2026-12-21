import { describe, expect, it, vi } from "vitest";
import { runFixtureIfAvailable } from "../../apps/web/src/lib/fixture-action.js";

describe("bundled fixture action", () => {
  it("checks the actual browser capability then runs with that verified response", async () => {
    const capabilities = { available: true, profileGpuBudgetBytes: 512 };
    const checkCapabilities = vi.fn(async () => capabilities);
    const runFixture = vi.fn(async () => undefined);

    await expect(runFixtureIfAvailable(checkCapabilities, runFixture)).resolves.toBe(true);

    expect(checkCapabilities).toHaveBeenCalledTimes(1);
    expect(runFixture).toHaveBeenCalledTimes(1);
    expect(runFixture).toHaveBeenCalledWith(capabilities);
  });

  it("does not run the fixture when WebGPU is unavailable", async () => {
    const checkCapabilities = vi.fn(async () => ({ available: false }));
    const runFixture = vi.fn(async () => undefined);

    await expect(runFixtureIfAvailable(checkCapabilities, runFixture)).resolves.toBe(false);

    expect(checkCapabilities).toHaveBeenCalledTimes(1);
    expect(runFixture).not.toHaveBeenCalled();
  });

  it("does not run the fixture when capability checking fails", async () => {
    const checkCapabilities = vi.fn(async () => null);
    const runFixture = vi.fn(async () => undefined);

    await expect(runFixtureIfAvailable(checkCapabilities, runFixture)).resolves.toBe(false);

    expect(checkCapabilities).toHaveBeenCalledTimes(1);
    expect(runFixture).not.toHaveBeenCalled();
  });
});
