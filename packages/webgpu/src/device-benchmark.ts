import type { GPUDeviceLike } from "./webgpu.js";
import type { BrowserDeviceProbe, ProbeValue } from "./device-probe.js";

export interface WebGpuBenchmarkConfig {
  seed: number;
  matrixDimension: number;
  warmupIterations: number;
  timedIterations: number;
  maxDurationMs: number;
}

export const DEFAULT_WEBGPU_BENCHMARK_CONFIG: Readonly<WebGpuBenchmarkConfig> = Object.freeze({
  seed: 17,
  matrixDimension: 64,
  warmupIterations: 1,
  timedIterations: 3,
  maxDurationMs: 1_800,
});

export interface WebGpuMatmulBenchmarkResult {
  schemaVersion: "1.0";
  status: "completed" | "timed_out" | "unavailable";
  backend: "webgpu";
  deviceFingerprint: string | null;
  matrixDimension: number;
  seed: number;
  warmupIterations: number;
  timedIterations: number;
  gflops: ProbeValue<number>;
  elapsedMs: ProbeValue<number>;
  cached: boolean;
  reason: string | null;
  notes: string[];
}

const CACHE = new Map<string, WebGpuMatmulBenchmarkResult>();
const STORAGE = 0x0080;
const COPY_SRC = 0x0004;
const COPY_DST = 0x0008;
const MAP_READ = 0x0001;

function measured(value: number): ProbeValue<number> {
  return { value, source: "measured" };
}

function unknown(detail: string): ProbeValue<number> {
  return { value: null, source: "unknown", detail };
}

function stableHash(text: string): string {
  let hash = 0xcbf29ce484222325n;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= BigInt(text.charCodeAt(index));
    hash = BigInt.asUintN(64, hash * 0x100000001b3n);
  }
  return hash.toString(16).padStart(16, "0");
}

/** A local session cache key based on adapter limits/features, not adapter names. */
export function webGpuDeviceFingerprint(probe: BrowserDeviceProbe): string {
  const limits = Object.entries(probe.limits)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([name, item]) => [name, item.value, item.source]);
  const features = probe.features.names.value;
  return stableHash(JSON.stringify({ schemaVersion: probe.schemaVersion, limits, features }));
}

export function clearWebGpuBenchmarkCache(): void {
  CACHE.clear();
}

function makeResult(
  status: WebGpuMatmulBenchmarkResult["status"],
  config: WebGpuBenchmarkConfig,
  elapsedMs: number,
  reason: string | null,
  fingerprint: string | null,
  gflops: number | null = null,
  cached = false,
): WebGpuMatmulBenchmarkResult {
  return {
    schemaVersion: "1.0",
    status,
    backend: "webgpu",
    deviceFingerprint: fingerprint,
    matrixDimension: config.matrixDimension,
    seed: config.seed,
    warmupIterations: config.warmupIterations,
    timedIterations: config.timedIterations,
    gflops: gflops === null ? unknown(reason ?? "The matmul did not complete.") : measured(gflops),
    elapsedMs: measured(elapsedMs),
    cached,
    reason,
    notes: ["This is measured throughput for a fixed matmul workload in this browser session.", "It is not a machine grade and does not predict tokens per second for a different model.", "The cache is in memory only and uses WebGPU adapter limits and features, not adapter identity."],
  };
}

function deterministicMatrix(dimension: number, initialSeed: number): Float32Array {
  let seed = initialSeed >>> 0;
  const output = new Float32Array(dimension * dimension);
  for (let index = 0; index < output.length; index += 1) {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    output[index] = ((seed >>> 0) / 0xffff_ffff) * 2 - 1;
  }
  return output;
}

function withDeadline<T>(promise: Promise<T>, deadline: number, now: () => number): Promise<T> {
  const remaining = deadline - now();
  if (remaining <= 0) return Promise.reject(new Error("Benchmark time budget exceeded."));
  return new Promise<T>((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error("Benchmark time budget exceeded.")), remaining);
    promise.then(
      (result) => { clearTimeout(timeout); resolve(result); },
      (error: unknown) => { clearTimeout(timeout); reject(error); },
    );
  });
}

function validConfig(config: WebGpuBenchmarkConfig): string | null {
  if (!Number.isSafeInteger(config.seed) || config.seed < 0) return "Benchmark seed must be a non-negative safe integer.";
  if (!Number.isSafeInteger(config.matrixDimension) || config.matrixDimension < 8 || config.matrixDimension > 256) return "Matrix dimension must be between 8 and 256.";
  if (!Number.isSafeInteger(config.warmupIterations) || config.warmupIterations < 0 || config.warmupIterations > 5) return "Warmup iterations must be between 0 and 5.";
  if (!Number.isSafeInteger(config.timedIterations) || config.timedIterations < 1 || config.timedIterations > 20) return "Timed iterations must be between 1 and 20.";
  if (!Number.isSafeInteger(config.maxDurationMs) || config.maxDurationMs < 1 || config.maxDurationMs > 10_000) return "Benchmark duration must be between 1 and 10,000 milliseconds.";
  return null;
}

/** Run a deterministic square matmul under the current WebGPU resource limits. */
export async function runWebGpuMatmulBenchmark(
  device: GPUDeviceLike,
  probe: BrowserDeviceProbe,
  options: { config?: WebGpuBenchmarkConfig; now?: () => number } = {},
): Promise<WebGpuMatmulBenchmarkResult> {
  const config = options.config ?? { ...DEFAULT_WEBGPU_BENCHMARK_CONFIG };
  const now = options.now ?? (() => performance.now());
  const started = now();
  const invalid = validConfig(config);
  const fingerprint = webGpuDeviceFingerprint(probe);
  if (invalid) return makeResult("unavailable", config, Math.max(0, now() - started), invalid, fingerprint);
  if (probe.available.value !== true) {
    return makeResult("unavailable", config, Math.max(0, now() - started), "WebGPU adapter availability was not reported.", fingerprint);
  }

  const elementCount = config.matrixDimension * config.matrixDimension;
  const matrixBytes = elementCount * Float32Array.BYTES_PER_ELEMENT;
  const reportedBufferLimit = probe.limits.maxBufferSize?.value;
  const reportedStorageLimit = probe.limits.maxStorageBufferBindingSize?.value;
  const workgroupLimit = probe.limits.maxComputeWorkgroupsPerDimension?.value;
  if (typeof reportedBufferLimit !== "number" || typeof reportedStorageLimit !== "number" || typeof workgroupLimit !== "number") {
    return makeResult("unavailable", config, Math.max(0, now() - started), "Required adapter buffer or workgroup limits are unknown.", fingerprint);
  }
  if (matrixBytes > Math.min(reportedBufferLimit, reportedStorageLimit)) {
    return makeResult("unavailable", config, Math.max(0, now() - started), "The fixed benchmark matrix exceeds a reported WebGPU buffer limit.", fingerprint);
  }
  if (Math.ceil(elementCount / 64) > workgroupLimit) {
    return makeResult("unavailable", config, Math.max(0, now() - started), "The fixed benchmark dispatch exceeds the reported workgroup limit.", fingerprint);
  }

  const cacheKey = `${fingerprint}:${JSON.stringify(config)}`;
  const cached = CACHE.get(cacheKey);
  if (cached) return { ...cached, cached: true };

  const deadline = started + config.maxDurationMs;
  const buffers: Array<ReturnType<GPUDeviceLike["createBuffer"]>> = [];
  try {
    const left = deterministicMatrix(config.matrixDimension, config.seed);
    const right = deterministicMatrix(config.matrixDimension, config.seed ^ 0x9e3779b9);
    const leftBuffer = device.createBuffer({ label: "Alter benchmark left matrix", size: matrixBytes, usage: STORAGE | COPY_DST });
    const rightBuffer = device.createBuffer({ label: "Alter benchmark right matrix", size: matrixBytes, usage: STORAGE | COPY_DST });
    const outputBuffer = device.createBuffer({ label: "Alter benchmark output matrix", size: matrixBytes, usage: STORAGE | COPY_SRC });
    const readBuffer = device.createBuffer({ label: "Alter benchmark readback", size: matrixBytes, usage: MAP_READ | COPY_DST });
    buffers.push(leftBuffer, rightBuffer, outputBuffer, readBuffer);
    device.queue.writeBuffer(leftBuffer, 0, left);
    device.queue.writeBuffer(rightBuffer, 0, right);
    const n = config.matrixDimension;
    const shader = device.createShaderModule({
      label: "Alter deterministic matmul benchmark",
      code: `
        @group(0) @binding(0) var<storage, read> left_values: array<f32>;
        @group(0) @binding(1) var<storage, read> right_values: array<f32>;
        @group(0) @binding(2) var<storage, read_write> output_values: array<f32>;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
          let index = id.x;
          if (index >= ${n * n}u) { return; }
          let row = index / ${n}u;
          let column = index % ${n}u;
          var sum = 0.0;
          for (var k = 0u; k < ${n}u; k = k + 1u) {
            sum = sum + left_values[row * ${n}u + k] * right_values[k * ${n}u + column];
          }
          output_values[row * ${n}u + column] = sum;
        }
      `,
    });
    const pipeline = device.createComputePipeline({ layout: "auto", compute: { module: shader, entryPoint: "main" } });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [leftBuffer, rightBuffer, outputBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const runOnce = async () => {
      if (now() >= deadline) throw new Error("Benchmark time budget exceeded.");
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil((n * n) / 64));
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readBuffer, 0, matrixBytes);
      device.queue.submit([encoder.finish()]);
      await withDeadline(readBuffer.mapAsync(1), deadline, now);
      try {
        readBuffer.getMappedRange();
      } finally {
        readBuffer.unmap();
      }
    };

    for (let index = 0; index < config.warmupIterations; index += 1) await runOnce();
    const measuredStarted = now();
    for (let index = 0; index < config.timedIterations; index += 1) await runOnce();
    const elapsedMs = now() - measuredStarted;
    if (elapsedMs <= 0 || now() > deadline) throw new Error("Benchmark time budget exceeded.");
    const operations = 2 * config.matrixDimension ** 3 * config.timedIterations;
    const result = makeResult("completed", config, elapsedMs, null, fingerprint, operations / (elapsedMs / 1000) / 1e9);
    CACHE.set(cacheKey, result);
    return result;
  } catch (error) {
    const detail = error instanceof Error ? error.message : "WebGPU benchmark failed.";
    const status = detail.includes("time budget") ? "timed_out" : "unavailable";
    return makeResult(status, config, Math.max(0, now() - started), detail, fingerprint);
  } finally {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* A lost adapter may already release the allocation. */ }
    }
  }
}

