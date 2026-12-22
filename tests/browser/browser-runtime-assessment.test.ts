import { describe, expect, it } from "vitest";
import { assessBrowserModel } from "../../apps/web/src/lib/browser-runtime-assessment.js";
import { describeWebGpuAdapter } from "../../packages/webgpu/src/device-probe.js";
import type { BrowserWorkerResponse } from "../../packages/webgpu/src/worker/protocol.js";

type RuntimeProfile = Extract<BrowserWorkerResponse, { type: "RUNTIME_PROFILE" }>;

function runtimeProfile(): RuntimeProfile {
  const probe = describeWebGpuAdapter({
    limits: {
      maxBufferSize: 16 * 1024 * 1024,
      maxStorageBufferBindingSize: 8 * 1024 * 1024,
      maxComputeWorkgroupStorageSize: 16 * 1024,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupsPerDimension: 65_535,
    },
    features: ["shader-f16"],
  }, 3);
  return {
    id: "profile",
    type: "RUNTIME_PROFILE",
    capabilities: {
      available: true,
      adapterLimits: { maxStorageBufferBindingSize: 8 * 1024 * 1024 },
      features: ["shader-f16"],
      profileGpuBudgetBytes: 512 * 1024 * 1024,
    },
    probe,
    benchmark: null,
    benchmarkReason: "not requested",
  };
}

describe("browser runtime assessment", () => {
  it("does not turn per-buffer limits or the old allocation guard into a total-memory verdict", () => {
    const verdict = assessBrowserModel(runtimeProfile(), 6 * 1024 * 1024, true);

    expect(verdict?.code).toBe("unknown_device");
    expect(verdict?.estimatedBytes).toBe(6 * 1024 * 1024);
    expect(verdict?.availableBytes).toBeNull();
    expect(verdict?.sources).toContain("unknown");
    expect(verdict?.reason).toContain("fit verdict");
  });

  it("reports metadata-only when the model has no browser execution adapter", () => {
    const verdict = assessBrowserModel(runtimeProfile(), 2 * 1024 * 1024, false);

    expect(verdict?.code).toBe("metadata_only");
    expect(verdict?.backend).toBeNull();
    expect(verdict?.reason).toContain("inspected");
  });

  it("keeps an incomplete Dense estimate unknown instead of presenting a zero-byte fit", () => {
    const verdict = assessBrowserModel(runtimeProfile(), null, true);

    expect(verdict?.code).toBe("unknown_device");
    expect(verdict?.estimatedBytes).toBeNull();
    expect(verdict?.availableBytes).toBeNull();
    expect(verdict?.reason).toContain("estimate is incomplete");
  });
});
