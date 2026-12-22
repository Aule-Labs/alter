import { describe, expect, it } from "vitest";
import { describeWebGpuAdapter, probeWebGpuDevice, WEBGPU_SPEC_DEFAULT_LIMITS, type WebGpuApiProbeLike } from "../../packages/webgpu/src/device-probe.js";

describe("browser WebGPU device probe", () => {
  it("keeps absent API data unknown and separates spec defaults from adapter limits", async () => {
    const report = await probeWebGpuDevice(undefined);

    expect(report.schemaVersion).toBe("1.0");
    expect(report.available).toMatchObject({ value: false, source: "reported" });
    expect(report.limits.maxBufferSize).toMatchObject({ value: null, source: "unknown" });
    expect(report.specDefaults.maxBufferSize).toEqual({ value: WEBGPU_SPEC_DEFAULT_LIMITS.maxBufferSize, source: "default" });
    expect(report.notes.join(" ")).toContain("do not reveal total free GPU memory");
  });

  it("reports adapter-provided limits, optional info, and shader-f16 separately", async () => {
    const gpu: WebGpuApiProbeLike = {
      async requestAdapter() {
        return {
          info: { vendor: "Example GPU", architecture: "test", device: "fixture", description: "Synthetic adapter for a unit test" },
          limits: { maxBufferSize: 512 * 1024 * 1024, maxStorageBufferBindingSize: 256 * 1024 * 1024 },
          features: new Set(["shader-f16"]),
        };
      },
    };

    const report = await probeWebGpuDevice(gpu);
    expect(report.available).toMatchObject({ value: true, source: "measured" });
    expect(report.adapterInfo.vendor).toEqual({ value: "Example GPU", source: "reported" });
    expect(report.limits.maxBufferSize).toEqual({ value: 512 * 1024 * 1024, source: "reported" });
    expect(report.limits.maxComputeWorkgroupStorageSize).toMatchObject({ value: null, source: "unknown" });
    expect(report.specDefaults.maxBufferSize).toEqual({ value: 256 * 1024 * 1024, source: "default" });
    expect(report.features.shaderF16).toEqual({ value: true, source: "reported" });
    expect(report.features.names.value).toEqual(["shader-f16"]);
  });

  it("describes an adapter already acquired by the worker", () => {
    const adapter = {
      limits: { maxBufferSize: 512 * 1024 * 1024 },
      features: new Set(["shader-f16"]),
    };
    const report = describeWebGpuAdapter(adapter, 12.5);

    expect(report.available.value).toBe(true);
    expect(report.limits.maxBufferSize.value).toBe(512 * 1024 * 1024);
    expect(report.features.shaderF16.value).toBe(true);
    expect(report.elapsedMs.value).toBe(12.5);
  });

  it("reports a null adapter as measured unavailable", async () => {
    const report = await probeWebGpuDevice({ async requestAdapter() { return null; } });
    expect(report.available.value).toBe(false);
    expect(report.available.source).toBe("measured");
  });

  it("returns unknown on an adapter probe timeout rather than inventing limits", async () => {
    const gpu: WebGpuApiProbeLike = { requestAdapter: () => new Promise(() => undefined) };
    const report = await probeWebGpuDevice(gpu, { timeoutMs: 1 });
    expect(report.available.value).toBe(false);
    expect(report.available.source).toBe("unknown");
    expect(report.available.detail).toContain("timed out");
    expect(report.limits.maxBufferSize.source).toBe("unknown");
  });
});
