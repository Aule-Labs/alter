import { describe, expect, it } from "vitest";
import { clearWebGpuBenchmarkCache, DEFAULT_WEBGPU_BENCHMARK_CONFIG, runWebGpuBenchmark, webGpuDeviceFingerprint, type WebGpuBenchmarkConfig } from "../../packages/webgpu/src/device-benchmark.js";
import { probeWebGpuDevice, type BrowserDeviceProbe } from "../../packages/webgpu/src/device-probe.js";
import type { GPUDeviceLike, GPUBufferLike } from "../../packages/webgpu/src/webgpu.js";

function makeProbe(): BrowserDeviceProbe {
  return {
    schemaVersion: "1.0",
    runtime: "browser-webgpu",
    available: { value: true, source: "measured" },
    adapterInfo: {
      vendor: { value: "test", source: "reported" },
      architecture: { value: null, source: "unknown" },
      device: { value: null, source: "unknown" },
      description: { value: null, source: "unknown" },
    },
    limits: {
      maxBufferSize: { value: 1024 * 1024, source: "reported" },
      maxStorageBufferBindingSize: { value: 1024 * 1024, source: "reported" },
      maxComputeWorkgroupsPerDimension: { value: 65_535, source: "reported" },
      maxComputeInvocationsPerWorkgroup: { value: 256, source: "reported" },
    },
    specDefaults: {},
    features: { names: { value: [], source: "reported" }, shaderF16: { value: false, source: "reported" } },
    elapsedMs: { value: 1, source: "measured" },
    notes: [],
  };
}

function mockDevice(options: { pendingReadback?: boolean } = {}) {
  const calls = { creates: 0, destroys: 0, submissions: 0, shaders: [] as string[] };
  const buffers: Array<{ bytes: ArrayBuffer; mapAsync: (mode: number) => Promise<void>; getMappedRange: () => ArrayBuffer; unmap: () => void; destroy: () => void }> = [];
  const device = {
    lost: new Promise<{ reason?: string; message?: string }>(() => undefined),
    limits: { maxBufferSize: 1024 * 1024, maxStorageBufferBindingSize: 1024 * 1024, maxComputeWorkgroupsPerDimension: 65_535 },
    createBuffer({ size }: { size: number }) {
      calls.creates += 1;
      const record = {
        bytes: new ArrayBuffer(size),
        mapAsync: () => options.pendingReadback ? new Promise<void>(() => undefined) : Promise.resolve(),
        getMappedRange: () => record.bytes,
        unmap() {},
        destroy() { calls.destroys += 1; },
      };
      buffers.push(record);
      return record;
    },
    createShaderModule({ code }: { code: string }) { calls.shaders.push(code); return code; },
    createComputePipeline() { return { getBindGroupLayout: () => ({}) }; },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      return {
        beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
        copyBufferToBuffer() {},
        finish() { return {}; },
      };
    },
    queue: {
      writeBuffer(buffer: typeof buffers[number], offset: number, data: ArrayBufferView) {
        new Uint8Array(buffer.bytes, offset, data.byteLength).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      },
      submit() { calls.submissions += 1; },
    },
    destroy() {},
  };
  return { device: device as unknown as GPUDeviceLike, calls, buffers };
}

const config: WebGpuBenchmarkConfig = { seed: 17, matmulSize: 8, sequenceLength: 8, warmupIterations: 0, timedIterations: 1, maxDurationMs: 500 };

describe("WebGPU fixed runtime benchmark", () => {
  it("keeps its default total deadline below two seconds", () => {
    expect(DEFAULT_WEBGPU_BENCHMARK_CONFIG.maxDurationMs).toBeLessThan(2_000);
    expect(DEFAULT_WEBGPU_BENCHMARK_CONFIG.sequenceLength).toBe(16);
  });

  it("runs matmul and tiny causal prefill workloads and reports measured rates", async () => {
    clearWebGpuBenchmarkCache();
    const mock = mockDevice();
    const result = await runWebGpuBenchmark(mock.device, makeProbe(), { config });

    expect(result.status).toBe("completed");
    expect(result.config).toEqual(config);
    expect(result.matmul.gflops.source).toBe("measured");
    expect(result.matmul.gflops.value).toBeGreaterThan(0);
    expect(result.forward.tokensPerSecond.source).toBe("measured");
    expect(result.forward.tokensPerSecond.value).toBeGreaterThan(0);
    expect(result.forward.tokens).toBe(config.sequenceLength * config.timedIterations);
    expect(result.forward.workload).toContain("tiny one-head causal reference-model prefill");
    expect(result.deviceFingerprint).toMatch(/^[a-f0-9]{16}$/);
    expect(mock.calls.submissions).toBe(2);
    expect(mock.calls.destroys).toBe(8);
    expect(mock.calls.shaders[0]).toContain("left_values[row * 8u + k]");
    expect(mock.calls.shaders[0]).toContain("right_values[k * 8u + column]");
    expect(mock.calls.shaders[1]).toContain("if (source <= position)");
    expect(mock.calls.shaders[1]).toContain("const SEQUENCE_LENGTH: u32 = 8u");
    expect(mock.calls.shaders[1]).toContain("tanh(0.79788456 * cubic)");
    expect(mock.calls.shaders[1]).toContain("logits[position * VOCAB_SIZE + vocab_id]");
  });

  it("caches by probe fields and clears the in-memory cache", async () => {
    clearWebGpuBenchmarkCache();
    const first = await runWebGpuBenchmark(mockDevice().device, makeProbe(), { config });
    const second = await runWebGpuBenchmark(mockDevice().device, makeProbe(), { config });
    expect(first.cached).toBe(false);
    expect(second.cached).toBe(true);
    expect(second.matmul.gflops.value).toBe(first.matmul.gflops.value);
    expect(second.forward.tokensPerSecond.value).toBe(first.forward.tokensPerSecond.value);
    clearWebGpuBenchmarkCache();
    const third = await runWebGpuBenchmark(mockDevice().device, makeProbe(), { config });
    expect(third.cached).toBe(false);
  });

  it("returns unknown instead of guessing when required limits are missing", async () => {
    const probe = makeProbe();
    delete probe.limits.maxStorageBufferBindingSize;
    const result = await runWebGpuBenchmark(mockDevice().device, probe, { config });
    expect(result.status).toBe("unavailable");
    expect(result.matmul.gflops.source).toBe("unknown");
    expect(result.forward.tokensPerSecond.source).toBe("unknown");
    expect(result.reason).toContain("limits are unknown");
  });

  it("rejects unsupported sequence lengths before allocating", async () => {
    const mock = mockDevice();
    const result = await runWebGpuBenchmark(mock.device, makeProbe(), { config: { ...config, sequenceLength: 65 } });
    expect(result.status).toBe("unavailable");
    expect(result.reason).toContain("Sequence length must be between 1 and 64");
    expect(mock.calls.creates).toBe(0);
  });

  it("stops waiting at the configured deadline and releases buffers", async () => {
    const mock = mockDevice({ pendingReadback: true });
    const result = await runWebGpuBenchmark(mock.device, makeProbe(), { config: { ...config, maxDurationMs: 10 } });
    expect(result.status).toBe("timed_out");
    expect(mock.calls.destroys).toBe(8);
    expect(result.matmul.gflops.source).toBe("unknown");
    expect(result.forward.tokensPerSecond.source).toBe("unknown");
  });

  it("uses only limits and features in the local cache fingerprint", async () => {
    const first = makeProbe();
    const second = makeProbe();
    second.adapterInfo.vendor.value = "different vendor label";
    expect(webGpuDeviceFingerprint(first)).toBe(webGpuDeviceFingerprint(second));

    const actualGpu = await probeWebGpuDevice({ async requestAdapter() { return null; } });
    expect(actualGpu.available.value).toBe(false);
  });
});
