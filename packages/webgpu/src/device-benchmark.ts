import type { GPUDeviceLike } from "./webgpu.js";
import type { BrowserDeviceProbe, ProbeValue } from "./device-probe.js";

export interface WebGpuBenchmarkConfig {
  seed: number;
  matmulSize: number;
  sequenceLength: number;
  warmupIterations: number;
  timedIterations: number;
  maxDurationMs: number;
}

export const DEFAULT_WEBGPU_BENCHMARK_CONFIG: Readonly<WebGpuBenchmarkConfig> = Object.freeze({
  seed: 17,
  matmulSize: 64,
  sequenceLength: 16,
  warmupIterations: 1,
  timedIterations: 3,
  maxDurationMs: 1_800,
});

export interface WebGpuBenchmarkResult {
  schemaVersion: "1.0";
  status: "completed" | "timed_out" | "unavailable";
  backend: "webgpu";
  deviceFingerprint: string | null;
  config: WebGpuBenchmarkConfig;
  matmul: {
    gflops: ProbeValue<number>;
    elapsedMs: ProbeValue<number>;
    iterations: number;
  };
  forward: {
    tokensPerSecond: ProbeValue<number>;
    elapsedMs: ProbeValue<number>;
    tokens: number;
    workload: string;
  };
  elapsedMs: ProbeValue<number>;
  cached: boolean;
  reason: string | null;
  notes: string[];
}

/** @deprecated Use WebGpuBenchmarkResult; this benchmark now measures both workloads. */
export type WebGpuMatmulBenchmarkResult = WebGpuBenchmarkResult;

const CACHE = new Map<string, WebGpuBenchmarkResult>();
const STORAGE = 0x0080;
const COPY_SRC = 0x0004;
const COPY_DST = 0x0008;
const MAP_READ = 0x0001;
const WORKGROUP_SIZE = 64;
const MODEL_VOCAB_SIZE = 64;
const MODEL_HIDDEN_SIZE = 32;
const MODEL_INTERMEDIATE_SIZE = 64;
const MODEL_SEQUENCE_LIMIT = 64;
const MODEL_WEIGHT_OFFSETS = Object.freeze({
  embedding: 0,
  query: MODEL_VOCAB_SIZE * MODEL_HIDDEN_SIZE,
  key: MODEL_VOCAB_SIZE * MODEL_HIDDEN_SIZE + MODEL_HIDDEN_SIZE * MODEL_HIDDEN_SIZE,
  value: MODEL_VOCAB_SIZE * MODEL_HIDDEN_SIZE + 2 * MODEL_HIDDEN_SIZE * MODEL_HIDDEN_SIZE,
  attentionOutput: MODEL_VOCAB_SIZE * MODEL_HIDDEN_SIZE + 3 * MODEL_HIDDEN_SIZE * MODEL_HIDDEN_SIZE,
  mlpUp: MODEL_VOCAB_SIZE * MODEL_HIDDEN_SIZE + 4 * MODEL_HIDDEN_SIZE * MODEL_HIDDEN_SIZE,
  mlpDown: MODEL_VOCAB_SIZE * MODEL_HIDDEN_SIZE + 4 * MODEL_HIDDEN_SIZE * MODEL_HIDDEN_SIZE + MODEL_INTERMEDIATE_SIZE * MODEL_HIDDEN_SIZE,
  lmHead: MODEL_VOCAB_SIZE * MODEL_HIDDEN_SIZE + 4 * MODEL_HIDDEN_SIZE * MODEL_HIDDEN_SIZE + MODEL_INTERMEDIATE_SIZE * MODEL_HIDDEN_SIZE + MODEL_HIDDEN_SIZE * MODEL_INTERMEDIATE_SIZE,
});
const MODEL_WEIGHT_COUNT = MODEL_WEIGHT_OFFSETS.lmHead + MODEL_VOCAB_SIZE * MODEL_HIDDEN_SIZE;
const MODEL_WEIGHT_BYTES = MODEL_WEIGHT_COUNT * Float32Array.BYTES_PER_ELEMENT;
const MODEL_WORKLOAD = "fixed-seed tiny one-head causal reference-model prefill";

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
  status: WebGpuBenchmarkResult["status"],
  config: WebGpuBenchmarkConfig,
  elapsedMs: number,
  reason: string | null,
  fingerprint: string | null,
  matmul: { gflops: number; elapsedMs: number } | null = null,
  forward: { tokensPerSecond: number; elapsedMs: number; tokens: number } | null = null,
  cached = false,
): WebGpuBenchmarkResult {
  return {
    schemaVersion: "1.0",
    status,
    backend: "webgpu",
    deviceFingerprint: fingerprint,
    config: { ...config },
    matmul: {
      gflops: matmul ? measured(matmul.gflops) : unknown(reason ?? "The matmul did not complete."),
      elapsedMs: matmul ? measured(matmul.elapsedMs) : unknown(reason ?? "The matmul did not complete."),
      iterations: matmul ? config.timedIterations : 0,
    },
    forward: {
      tokensPerSecond: forward ? measured(forward.tokensPerSecond) : unknown(reason ?? "The reference-model forward pass did not complete."),
      elapsedMs: forward ? measured(forward.elapsedMs) : unknown(reason ?? "The reference-model forward pass did not complete."),
      tokens: forward?.tokens ?? 0,
      workload: MODEL_WORKLOAD,
    },
    elapsedMs: measured(elapsedMs),
    cached,
    reason,
    notes: [
      "Rates describe the fixed matmul and tiny reference-model prefill workload in this browser session.",
      "Prefill tokens per second do not predict generation speed for a different model or tokenizer.",
      "This is not a machine grade or a cross-device ranking.",
      "The cache is in memory only and uses WebGPU adapter limits and features, not adapter identity.",
    ],
  };
}

function deterministicValues(count: number, initialSeed: number, scale = 1): Float32Array {
  let seed = initialSeed >>> 0 || 0x6d2b79f5;
  const output = new Float32Array(count);
  for (let index = 0; index < output.length; index += 1) {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    output[index] = (((seed >>> 0) / 0xffff_ffff) * 2 - 1) * scale;
  }
  return output;
}

function deterministicTokens(sequenceLength: number): Uint32Array {
  return Uint32Array.from({ length: sequenceLength }, (_, index) => index % MODEL_VOCAB_SIZE);
}

function createTinyModelShader(sequenceLength: number): string {
  const offsets = MODEL_WEIGHT_OFFSETS;
  return `
    @group(0) @binding(0) var<storage, read> token_ids: array<u32>;
    @group(0) @binding(1) var<storage, read> weights: array<f32>;
    @group(0) @binding(2) var<storage, read_write> logits: array<f32>;

    const SEQUENCE_LENGTH: u32 = ${sequenceLength}u;
    const VOCAB_SIZE: u32 = ${MODEL_VOCAB_SIZE}u;
    const HIDDEN_SIZE: u32 = ${MODEL_HIDDEN_SIZE}u;
    const INTERMEDIATE_SIZE: u32 = ${MODEL_INTERMEDIATE_SIZE}u;
    const EMBEDDING_OFFSET: u32 = ${offsets.embedding}u;
    const QUERY_OFFSET: u32 = ${offsets.query}u;
    const KEY_OFFSET: u32 = ${offsets.key}u;
    const VALUE_OFFSET: u32 = ${offsets.value}u;
    const ATTENTION_OUTPUT_OFFSET: u32 = ${offsets.attentionOutput}u;
    const MLP_UP_OFFSET: u32 = ${offsets.mlpUp}u;
    const MLP_DOWN_OFFSET: u32 = ${offsets.mlpDown}u;
    const LM_HEAD_OFFSET: u32 = ${offsets.lmHead}u;

    @compute @workgroup_size(${WORKGROUP_SIZE})
    fn main(@builtin(global_invocation_id) id: vec3<u32>) {
      let position = id.x;
      if (position >= SEQUENCE_LENGTH) { return; }

      let token = token_ids[position];
      var hidden: array<f32, 32>;
      var query: array<f32, 32>;
      for (var d = 0u; d < HIDDEN_SIZE; d = d + 1u) {
        hidden[d] = weights[EMBEDDING_OFFSET + token * HIDDEN_SIZE + d];
      }
      for (var d = 0u; d < HIDDEN_SIZE; d = d + 1u) {
        var query_sum = 0.0;
        for (var i = 0u; i < HIDDEN_SIZE; i = i + 1u) {
          query_sum = query_sum + hidden[i] * weights[QUERY_OFFSET + d * HIDDEN_SIZE + i];
        }
        query[d] = query_sum;
      }

      var context: array<f32, 32>;
      for (var d = 0u; d < HIDDEN_SIZE; d = d + 1u) { context[d] = 0.0; }
      var denominator = 0.0;
      for (var source = 0u; source < SEQUENCE_LENGTH; source = source + 1u) {
        if (source <= position) {
          let source_token = token_ids[source];
          var source_hidden: array<f32, 32>;
          var key: array<f32, 32>;
          var value: array<f32, 32>;
          for (var d = 0u; d < HIDDEN_SIZE; d = d + 1u) {
            source_hidden[d] = weights[EMBEDDING_OFFSET + source_token * HIDDEN_SIZE + d];
          }
          for (var out_dim = 0u; out_dim < HIDDEN_SIZE; out_dim = out_dim + 1u) {
            var key_sum = 0.0;
            var value_sum = 0.0;
            for (var in_dim = 0u; in_dim < HIDDEN_SIZE; in_dim = in_dim + 1u) {
              let activation = source_hidden[in_dim];
              key_sum = key_sum + activation * weights[KEY_OFFSET + out_dim * HIDDEN_SIZE + in_dim];
              value_sum = value_sum + activation * weights[VALUE_OFFSET + out_dim * HIDDEN_SIZE + in_dim];
            }
            key[out_dim] = key_sum;
            value[out_dim] = value_sum;
          }
          var score = 0.0;
          for (var d = 0u; d < HIDDEN_SIZE; d = d + 1u) { score = score + query[d] * key[d]; }
          let probability = exp(score * 0.176776695);
          denominator = denominator + probability;
          for (var d = 0u; d < HIDDEN_SIZE; d = d + 1u) {
            context[d] = context[d] + probability * value[d];
          }
        }
      }
      for (var d = 0u; d < HIDDEN_SIZE; d = d + 1u) { context[d] = context[d] / denominator; }

      var after_attention: array<f32, 32>;
      for (var out_dim = 0u; out_dim < HIDDEN_SIZE; out_dim = out_dim + 1u) {
        var projection = 0.0;
        for (var in_dim = 0u; in_dim < HIDDEN_SIZE; in_dim = in_dim + 1u) {
          projection = projection + context[in_dim] * weights[ATTENTION_OUTPUT_OFFSET + out_dim * HIDDEN_SIZE + in_dim];
        }
        after_attention[out_dim] = hidden[out_dim] + projection;
      }

      var intermediate: array<f32, 64>;
      for (var out_dim = 0u; out_dim < INTERMEDIATE_SIZE; out_dim = out_dim + 1u) {
        var activation = 0.0;
        for (var in_dim = 0u; in_dim < HIDDEN_SIZE; in_dim = in_dim + 1u) {
          activation = activation + after_attention[in_dim] * weights[MLP_UP_OFFSET + out_dim * HIDDEN_SIZE + in_dim];
        }
        let cubic = activation + 0.044715 * activation * activation * activation;
        intermediate[out_dim] = 0.5 * activation * (1.0 + tanh(0.79788456 * cubic));
      }

      var final_hidden: array<f32, 32>;
      for (var out_dim = 0u; out_dim < HIDDEN_SIZE; out_dim = out_dim + 1u) {
        var projection = 0.0;
        for (var in_dim = 0u; in_dim < INTERMEDIATE_SIZE; in_dim = in_dim + 1u) {
          projection = projection + intermediate[in_dim] * weights[MLP_DOWN_OFFSET + out_dim * INTERMEDIATE_SIZE + in_dim];
        }
        final_hidden[out_dim] = after_attention[out_dim] + projection;
      }

      for (var vocab_id = 0u; vocab_id < VOCAB_SIZE; vocab_id = vocab_id + 1u) {
        var logit = 0.0;
        for (var d = 0u; d < HIDDEN_SIZE; d = d + 1u) {
          logit = logit + final_hidden[d] * weights[LM_HEAD_OFFSET + vocab_id * HIDDEN_SIZE + d];
        }
        logits[position * VOCAB_SIZE + vocab_id] = logit;
      }
    }
  `;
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
  if (!Number.isSafeInteger(config.matmulSize) || config.matmulSize < 8 || config.matmulSize > 256) return "Matmul size must be between 8 and 256.";
  if (!Number.isSafeInteger(config.sequenceLength) || config.sequenceLength < 1 || config.sequenceLength > MODEL_SEQUENCE_LIMIT) return `Sequence length must be between 1 and ${MODEL_SEQUENCE_LIMIT}.`;
  if (!Number.isSafeInteger(config.warmupIterations) || config.warmupIterations < 0 || config.warmupIterations > 5) return "Warmup iterations must be between 0 and 5.";
  if (!Number.isSafeInteger(config.timedIterations) || config.timedIterations < 1 || config.timedIterations > 20) return "Timed iterations must be between 1 and 20.";
  if (!Number.isSafeInteger(config.maxDurationMs) || config.maxDurationMs < 1 || config.maxDurationMs > 10_000) return "Benchmark duration must be between 1 and 10,000 milliseconds.";
  return null;
}

/** Run fixed matmul and tiny-reference-model prefill workloads under a hard session deadline. */
export async function runWebGpuBenchmark(
  device: GPUDeviceLike,
  probe: BrowserDeviceProbe,
  options: { config?: WebGpuBenchmarkConfig; now?: () => number } = {},
): Promise<WebGpuBenchmarkResult> {
  const config = options.config ?? { ...DEFAULT_WEBGPU_BENCHMARK_CONFIG };
  const now = options.now ?? (() => performance.now());
  const started = now();
  const invalid = validConfig(config);
  const fingerprint = webGpuDeviceFingerprint(probe);
  if (invalid) return makeResult("unavailable", config, Math.max(0, now() - started), invalid, fingerprint);
  if (probe.available.value !== true) {
    return makeResult("unavailable", config, Math.max(0, now() - started), "WebGPU adapter availability was not reported.", fingerprint);
  }

  const elementCount = config.matmulSize * config.matmulSize;
  const matrixBytes = elementCount * Float32Array.BYTES_PER_ELEMENT;
  const tokenBytes = config.sequenceLength * Uint32Array.BYTES_PER_ELEMENT;
  const logitsBytes = config.sequenceLength * MODEL_VOCAB_SIZE * Float32Array.BYTES_PER_ELEMENT;
  const reportedBufferLimit = probe.limits.maxBufferSize?.value;
  const reportedStorageLimit = probe.limits.maxStorageBufferBindingSize?.value;
  const workgroupLimit = probe.limits.maxComputeWorkgroupsPerDimension?.value;
  const invocationLimit = probe.limits.maxComputeInvocationsPerWorkgroup?.value;
  if (typeof reportedBufferLimit !== "number" || typeof reportedStorageLimit !== "number" || typeof workgroupLimit !== "number" || typeof invocationLimit !== "number") {
    return makeResult("unavailable", config, Math.max(0, now() - started), "Required adapter buffer or workgroup limits are unknown.", fingerprint);
  }
  const largestStorageBuffer = Math.max(matrixBytes, MODEL_WEIGHT_BYTES, tokenBytes, logitsBytes);
  const largestBuffer = Math.max(matrixBytes, MODEL_WEIGHT_BYTES, tokenBytes, logitsBytes);
  if (largestBuffer > reportedBufferLimit || largestStorageBuffer > reportedStorageLimit) {
    return makeResult("unavailable", config, Math.max(0, now() - started), "A fixed benchmark buffer exceeds a reported WebGPU buffer limit.", fingerprint);
  }
  if (invocationLimit < WORKGROUP_SIZE) {
    return makeResult("unavailable", config, Math.max(0, now() - started), "The reported workgroup invocation limit is below the fixed shader size.", fingerprint);
  }
  if (Math.ceil(elementCount / WORKGROUP_SIZE) > workgroupLimit) {
    return makeResult("unavailable", config, Math.max(0, now() - started), "The fixed benchmark dispatch exceeds the reported workgroup limit.", fingerprint);
  }

  const cacheKey = `${fingerprint}:${JSON.stringify(config)}`;
  const cached = CACHE.get(cacheKey);
  if (cached) return { ...cached, cached: true };

  const deadline = started + config.maxDurationMs;
  const buffers: Array<ReturnType<GPUDeviceLike["createBuffer"]>> = [];
  let completedMatmul: { gflops: number; elapsedMs: number } | null = null;
  try {
    const left = deterministicValues(elementCount, config.seed);
    const right = deterministicValues(elementCount, config.seed ^ 0x9e3779b9);
    const modelWeights = deterministicValues(MODEL_WEIGHT_COUNT, config.seed ^ 0x85ebca6b, 0.08);
    const tokens = deterministicTokens(config.sequenceLength);
    const leftBuffer = device.createBuffer({ label: "Alter benchmark left matrix", size: matrixBytes, usage: STORAGE | COPY_DST });
    buffers.push(leftBuffer);
    const rightBuffer = device.createBuffer({ label: "Alter benchmark right matrix", size: matrixBytes, usage: STORAGE | COPY_DST });
    buffers.push(rightBuffer);
    const outputBuffer = device.createBuffer({ label: "Alter benchmark output matrix", size: matrixBytes, usage: STORAGE | COPY_SRC });
    buffers.push(outputBuffer);
    const readBuffer = device.createBuffer({ label: "Alter benchmark matmul readback", size: matrixBytes, usage: MAP_READ | COPY_DST });
    buffers.push(readBuffer);
    const tokenBuffer = device.createBuffer({ label: "Alter tiny reference tokens", size: tokenBytes, usage: STORAGE | COPY_DST });
    buffers.push(tokenBuffer);
    const weightBuffer = device.createBuffer({ label: "Alter tiny reference weights", size: MODEL_WEIGHT_BYTES, usage: STORAGE | COPY_DST });
    buffers.push(weightBuffer);
    const logitsBuffer = device.createBuffer({ label: "Alter tiny reference logits", size: logitsBytes, usage: STORAGE | COPY_SRC });
    buffers.push(logitsBuffer);
    const logitsReadBuffer = device.createBuffer({ label: "Alter tiny reference readback", size: logitsBytes, usage: MAP_READ | COPY_DST });
    buffers.push(logitsReadBuffer);
    device.queue.writeBuffer(leftBuffer, 0, left);
    device.queue.writeBuffer(rightBuffer, 0, right);
    device.queue.writeBuffer(tokenBuffer, 0, tokens);
    device.queue.writeBuffer(weightBuffer, 0, modelWeights);

    const n = config.matmulSize;
    const matmulShader = device.createShaderModule({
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
    const matmulPipeline = device.createComputePipeline({ layout: "auto", compute: { module: matmulShader, entryPoint: "main" } });
    const matmulBindGroup = device.createBindGroup({
      layout: matmulPipeline.getBindGroupLayout(0),
      entries: [leftBuffer, rightBuffer, outputBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const modelShader = device.createShaderModule({
      label: "Alter fixed-seed tiny causal reference model",
      code: createTinyModelShader(config.sequenceLength),
    });
    const modelPipeline = device.createComputePipeline({ layout: "auto", compute: { module: modelShader, entryPoint: "main" } });
    const modelBindGroup = device.createBindGroup({
      layout: modelPipeline.getBindGroupLayout(0),
      entries: [tokenBuffer, weightBuffer, logitsBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const dispatchAndReadback = async (
      pipeline: ReturnType<GPUDeviceLike["createComputePipeline"]>,
      bindGroup: ReturnType<GPUDeviceLike["createBindGroup"]>,
      workgroups: number,
      output: ReturnType<GPUDeviceLike["createBuffer"]>,
      readback: ReturnType<GPUDeviceLike["createBuffer"]>,
      bytes: number,
    ) => {
      if (now() >= deadline) throw new Error("Benchmark time budget exceeded.");
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(workgroups);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await withDeadline(readback.mapAsync(1), deadline, now);
      try {
        readback.getMappedRange();
      } finally {
        readback.unmap();
      }
    };

    const runMatmul = () => dispatchAndReadback(matmulPipeline, matmulBindGroup, Math.ceil(elementCount / WORKGROUP_SIZE), outputBuffer, readBuffer, matrixBytes);
    const runForward = () => dispatchAndReadback(modelPipeline, modelBindGroup, 1, logitsBuffer, logitsReadBuffer, logitsBytes);
    for (let index = 0; index < config.warmupIterations; index += 1) {
      await runMatmul();
      await runForward();
    }

    const matmulStarted = now();
    for (let index = 0; index < config.timedIterations; index += 1) await runMatmul();
    const matmulElapsed = now() - matmulStarted;
    if (matmulElapsed <= 0 || now() > deadline) throw new Error("Benchmark time budget exceeded.");
    const operations = 2 * config.matmulSize ** 3 * config.timedIterations;
    completedMatmul = { gflops: operations / (matmulElapsed / 1000) / 1e9, elapsedMs: matmulElapsed };

    const forwardStarted = now();
    for (let index = 0; index < config.timedIterations; index += 1) await runForward();
    const forwardElapsed = now() - forwardStarted;
    if (forwardElapsed <= 0 || now() > deadline) throw new Error("Benchmark time budget exceeded.");
    const forwardTokens = config.sequenceLength * config.timedIterations;
    const result = makeResult(
      "completed",
      config,
      now() - started,
      null,
      fingerprint,
      completedMatmul,
      { tokensPerSecond: forwardTokens / (forwardElapsed / 1000), elapsedMs: forwardElapsed, tokens: forwardTokens },
    );
    CACHE.set(cacheKey, result);
    return result;
  } catch (error) {
    const detail = error instanceof Error ? error.message : "WebGPU benchmark failed.";
    const status = detail.includes("time budget") ? "timed_out" : "unavailable";
    return makeResult(status, config, Math.max(0, now() - started), detail, fingerprint, completedMatmul);
  } finally {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* A lost adapter may already release the allocation. */ }
    }
  }
}

/** @deprecated Use runWebGpuBenchmark; both fixed workloads are now included. */
export const runWebGpuMatmulBenchmark = runWebGpuBenchmark;

