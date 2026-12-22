import { AlterBrowserError } from "./errors.js";
import { conservativeBrowserProfile, type BrowserResourceProfile } from "./resource.js";

const BUFFER_USAGE_STORAGE = 0x0080;
const BUFFER_USAGE_COPY_SRC = 0x0004;
const BUFFER_USAGE_COPY_DST = 0x0008;
const BUFFER_USAGE_MAP_READ = 0x0001;
const MAP_MODE_READ = 0x0001;
const STORAGE_BUFFER_USAGE = BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_DST | BUFFER_USAGE_COPY_SRC;

export interface GPUBufferLike {
  destroy(): void;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}

export interface GPUDeviceLike {
  readonly lost: Promise<{ reason?: string; message?: string }>;
  readonly limits: Record<string, number>;
  createBuffer(descriptor: { label?: string; size: number; usage: number }): GPUBufferLike;
  createShaderModule(descriptor: { label?: string; code: string }): unknown;
  createComputePipeline(descriptor: { layout: "auto"; compute: { module: unknown; entryPoint: string } }): { getBindGroupLayout(index: number): unknown };
  createBindGroup(descriptor: { layout: unknown; entries: Array<{ binding: number; resource: { buffer: GPUBufferLike } }> }): unknown;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(pipeline: unknown): void;
      setBindGroup(index: number, bindGroup: unknown): void;
      dispatchWorkgroups(x: number): void;
      end(): void;
    };
    copyBufferToBuffer(source: GPUBufferLike, sourceOffset: number, destination: GPUBufferLike, destinationOffset: number, size: number): void;
    finish(): unknown;
  };
  readonly queue: { writeBuffer(buffer: GPUBufferLike, bufferOffset: number, data: ArrayBufferView): void; submit(commands: unknown[]): void };
  destroy(): void;
}

export interface GPUAdapterLike {
  readonly features: Iterable<string>;
  readonly limits: Record<string, number>;
  requestDevice(): Promise<GPUDeviceLike>;
}

export interface GPUApiLike {
  requestAdapter(): Promise<GPUAdapterLike | null>;
}

export interface GpuCapabilities {
  available: true;
  adapterLimits: Record<string, number>;
  features: string[];
  profileGpuBudgetBytes: number;
}

export interface TrackedBuffer {
  readonly size: number;
  readonly label: string;
  readonly buffer: GPUBufferLike;
  destroy(): void;
}

export class GpuAllocationTracker {
  private allocations = new Set<TrackedBuffer>();
  private bytes = 0;

  constructor(private readonly device: GPUDeviceLike, readonly budgetBytes: number) {}

  get allocatedBytes(): number {
    return this.bytes;
  }

  get allocationCount(): number {
    return this.allocations.size;
  }

  allocate(size: number, label: string, estimatedTemporaryBytes = 0, usage = STORAGE_BUFFER_USAGE): TrackedBuffer {
    if (!Number.isSafeInteger(size) || size <= 0 || size % 4 !== 0 || !Number.isSafeInteger(estimatedTemporaryBytes) || estimatedTemporaryBytes < 0) {
      throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", `GPU allocation ${label} has an invalid size.`);
    }
    const maxBufferSize = this.device.limits.maxBufferSize ?? Number.MAX_SAFE_INTEGER;
    const maxStorageBinding = this.device.limits.maxStorageBufferBindingSize ?? maxBufferSize;
    if (size > maxBufferSize || ((usage & BUFFER_USAGE_STORAGE) !== 0 && size > maxStorageBinding)) {
      throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", `GPU allocation ${label} exceeds this adapter's per-buffer limit.`);
    }
    const projected = this.bytes + size + estimatedTemporaryBytes;
    if (!Number.isSafeInteger(projected) || projected > this.budgetBytes) {
      throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", `GPU allocation ${label} would exceed the configured ${(this.budgetBytes / 1024 / 1024).toFixed(0)} MiB budget.`);
    }
    const buffer = this.device.createBuffer({ label, size, usage });
    let destroyed = false;
    const tracked: TrackedBuffer = {
      size,
      label,
      buffer,
      destroy: () => {
        if (destroyed) return;
        destroyed = true;
        buffer.destroy();
        this.allocations.delete(tracked);
        this.bytes -= size;
      },
    };
    this.allocations.add(tracked);
    this.bytes += size;
    return tracked;
  }

  releaseAll(): void {
    for (const allocation of this.allocations) allocation.destroy();
  }
}

export interface DenseLayer {
  inputSize: number;
  outputSize: number;
  /** Row-major [outputSize, inputSize] weights. */
  weights: number[] | Float32Array;
  bias: number[] | Float32Array;
  activation?: "none" | "relu";
}

export interface DenseNetworkModel {
  schemaVersion: "1.0";
  modelId: string;
  displayName: string;
  architecture: "alter-dense-v1";
  layers: DenseLayer[];
}

export interface DenseMatrixTilingPlan {
  inputTileSize: number;
  outputTileSize: number;
  maxTileBytes: number;
  tileCount: number;
}

/** Plan row and column tiles that fit both the buffer and storage-binding limits. */
export function planDenseMatrixTiles(
  inputSize: number,
  outputSize: number,
  maxBufferSize: number,
  maxStorageBufferBindingSize: number,
  maxWorkgroupsPerDimension = 65_535,
): DenseMatrixTilingPlan {
  if (![inputSize, outputSize, maxBufferSize, maxStorageBufferBindingSize, maxWorkgroupsPerDimension].every(Number.isSafeInteger)
    || inputSize <= 0 || outputSize <= 0 || maxBufferSize < 4 || maxStorageBufferBindingSize < 4 || maxWorkgroupsPerDimension <= 0) {
    throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", "The adapter cannot fit a single f32 value in a storage buffer.");
  }
  const maxTileBytes = Math.floor(Math.min(maxBufferSize, maxStorageBufferBindingSize) / 4) * 4;
  const maxTileElements = maxTileBytes / 4;
  const inputTileSize = Math.min(inputSize, maxTileElements);
  const rowsByBuffer = Math.floor(maxTileElements / inputTileSize);
  const workgroupLimit = Math.min(Number.MAX_SAFE_INTEGER, maxWorkgroupsPerDimension * 64);
  const outputTileSize = Math.min(outputSize, rowsByBuffer, workgroupLimit);
  if (inputTileSize < 1 || outputTileSize < 1) {
    throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", "The adapter limits cannot fit a Dense matrix tile.");
  }
  return {
    inputTileSize,
    outputTileSize,
    maxTileBytes,
    tileCount: Math.ceil(inputSize / inputTileSize) * Math.ceil(outputSize / outputTileSize),
  };
}

export interface DenseIntervention {
  kind: "activation_scale";
  layer: number;
  scale: number;
}

export interface DenseExperimentResult {
  schemaVersion: "1.0";
  modelId: string;
  metric: "target_probability";
  targetIndex: number;
  baseline: { logits: number[]; targetProbability: number };
  modified: { logits: number[]; targetProbability: number };
  difference: number;
  intervention: DenseIntervention;
  elapsedMs: number;
  backend: "webgpu";
  warnings: string[];
  limitations: string[];
}

export interface WebGpuEngine {
  readonly capabilities: GpuCapabilities;
  readonly tracker: GpuAllocationTracker;
  runDenseExperiment(
    model: DenseNetworkModel,
    input: readonly number[],
    targetIndex: number,
    intervention: DenseIntervention,
    options?: { signal?: AbortSignal; onProgress?: (completedLayers: number, totalLayers: number, phase: string) => void },
  ): Promise<DenseExperimentResult>;
  dispose(): void;
}

function validateDenseModel(model: DenseNetworkModel, input: readonly number[], targetIndex: number, intervention: DenseIntervention): void {
  if (!model || model.schemaVersion !== "1.0" || model.architecture !== "alter-dense-v1" || typeof model.modelId !== "string" || !Array.isArray(model.layers) || model.layers.length === 0 || model.layers.length > 128) {
    throw new AlterBrowserError("MODEL_ARCHITECTURE_UNSUPPORTED", "This runner accepts version 1.0 Alter Dense models only.");
  }
  if (!Array.isArray(input) || input.length !== model.layers[0]?.inputSize || input.some((value) => !Number.isFinite(value))) {
    throw new AlterBrowserError("INVALID_REQUEST", "Input values must match the model input size and be finite.");
  }
  if (!Number.isSafeInteger(targetIndex) || targetIndex < 0 || targetIndex >= model.layers[model.layers.length - 1]!.outputSize) {
    throw new AlterBrowserError("INVALID_REQUEST", "Target index is outside the model output range.");
  }
  if (intervention.kind !== "activation_scale" || !Number.isSafeInteger(intervention.layer) || intervention.layer < 0 || intervention.layer >= model.layers.length - 1 || !Number.isFinite(intervention.scale) || Math.abs(intervention.scale) > 10) {
    throw new AlterBrowserError("OPERATION_UNSUPPORTED", "Activation scaling must target a hidden layer and use a scale from -10 to 10.");
  }
  let expectedInput = input.length;
  for (const [index, layer] of model.layers.entries()) {
    if (!Number.isSafeInteger(layer.inputSize) || !Number.isSafeInteger(layer.outputSize) || layer.inputSize <= 0 || layer.outputSize <= 0 || layer.inputSize !== expectedInput) {
      throw new AlterBrowserError("MODEL_INVALID", `Layer ${index} has incompatible dimensions.`);
    }
    const weightCount = layer.inputSize * layer.outputSize;
    if (!Number.isSafeInteger(weightCount) || weightCount > 16_000_000 || layer.weights.length !== weightCount || layer.bias.length !== layer.outputSize) {
      throw new AlterBrowserError("MODEL_INVALID", `Layer ${index} has invalid or excessive tensor lengths.`);
    }
    for (const value of layer.weights) if (!Number.isFinite(value)) throw new AlterBrowserError("MODEL_INVALID", `Layer ${index} contains non-finite parameters.`);
    for (const value of layer.bias) if (!Number.isFinite(value)) throw new AlterBrowserError("MODEL_INVALID", `Layer ${index} contains non-finite parameters.`);
    if (index < model.layers.length - 1 && layer.activation !== "relu" && layer.activation !== "none") {
      throw new AlterBrowserError("MODEL_INVALID", `Layer ${index} has an unsupported activation.`);
    }
    if (index === model.layers.length - 1 && layer.activation !== "none") {
      throw new AlterBrowserError("MODEL_INVALID", `Final layer ${index} must leave logits unactivated.`);
    }
    expectedInput = layer.outputSize;
  }
}

function softmaxProbability(logits: Float32Array, targetIndex: number): number {
  let max = Number.NEGATIVE_INFINITY;
  for (const logit of logits) max = Math.max(max, logit);
  let denominator = 0;
  for (const logit of logits) denominator += Math.exp(logit - max);
  return Math.exp(logits[targetIndex]! - max) / denominator;
}

function abortError(signal: AbortSignal): AlterBrowserError {
  if (signal.reason && typeof signal.reason === "object" && "name" in signal.reason && signal.reason.name === "TimeoutError") {
    return new AlterBrowserError("OPERATION_TIMEOUT", "Browser experiment exceeded the 120 second operation limit.");
  }
  return new AlterBrowserError("EXPERIMENT_CANCELLED", "Experiment cancelled. Submitted GPU commands may finish before buffers are released.");
}

function awaitWithSignal<T>(promise: Promise<T>, signal?: AbortSignal, onLateResolve?: (value: T) => void): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(abortError(signal));
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const cleanup = () => signal.removeEventListener("abort", onAbort);
    const onAbort = () => {
      settled = true;
      cleanup();
      reject(abortError(signal));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then((value) => {
      if (settled) {
        onLateResolve?.(value);
        return;
      }
      cleanup();
      resolve(value);
    }, (error: unknown) => {
      if (settled) return;
      cleanup();
      reject(error);
    });
  });
}

export async function createWebGpuEngine(
  gpu: GPUApiLike | null | undefined,
  profile: BrowserResourceProfile = conservativeBrowserProfile,
  signal?: AbortSignal,
): Promise<WebGpuEngine> {
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    throw new AlterBrowserError("WEBGPU_UNAVAILABLE", "WebGPU is unavailable in this browser. Use static model inspection or the native CLI.");
  }
  let adapter: GPUAdapterLike | null;
  try {
    adapter = await awaitWithSignal(gpu.requestAdapter(), signal);
  } catch (cause) {
    throw new AlterBrowserError("WEBGPU_UNAVAILABLE", "The browser could not initialize a WebGPU adapter.", { cause });
  }
  if (!adapter) throw new AlterBrowserError("WEBGPU_UNAVAILABLE", "No WebGPU adapter is available. Use static model inspection or the native CLI.");
  let device: GPUDeviceLike;
  try {
    // No optional limits or features are requested; each kernel uses baseline compute features.
    device = await awaitWithSignal(adapter.requestDevice(), signal, (lateDevice) => lateDevice.destroy());
  } catch (cause) {
    throw new AlterBrowserError("WEBGPU_UNAVAILABLE", "The browser could not create a WebGPU device.", { cause });
  }
  let deviceLostMessage: string | undefined;
  void device.lost.then((info) => {
    deviceLostMessage = info.message || info.reason || "WebGPU device was lost.";
  });
  const tracker = new GpuAllocationTracker(device, profile.maxGpuBytes);
  const capabilities: GpuCapabilities = {
    available: true,
    adapterLimits: { ...adapter.limits },
    features: [...adapter.features],
    profileGpuBudgetBytes: profile.maxGpuBytes,
  };

  const checkAvailable = (signal?: AbortSignal) => {
    if (signal?.aborted) throw abortError(signal);
    if (deviceLostMessage) throw new AlterBrowserError("GPU_DEVICE_LOST", `WebGPU device lost: ${deviceLostMessage}`);
  };
  let runningExperiment = false;

  const runLayer = async (input: Float32Array, layer: DenseLayer, activationScale: number, signal?: AbortSignal): Promise<Float32Array<ArrayBuffer>> => {
    checkAvailable(signal);
    const weightValues = layer.weights instanceof Float32Array ? layer.weights : Float32Array.from(layer.weights);
    const biasValues = layer.bias instanceof Float32Array ? layer.bias : Float32Array.from(layer.bias);
    for (const value of weightValues) if (!Number.isFinite(value)) throw new AlterBrowserError("MODEL_INVALID", "Model values exceed the WebGPU f32 range.");
    for (const value of biasValues) if (!Number.isFinite(value)) throw new AlterBrowserError("MODEL_INVALID", "Model values exceed the WebGPU f32 range.");
    const maxBufferSize = device.limits.maxBufferSize ?? Number.MAX_SAFE_INTEGER;
    const maxStorageBindingSize = device.limits.maxStorageBufferBindingSize ?? maxBufferSize;
    const maxWorkgroups = device.limits.maxComputeWorkgroupsPerDimension ?? 65_535;
    const plan = planDenseMatrixTiles(layer.inputSize, layer.outputSize, maxBufferSize, maxStorageBindingSize, maxWorkgroups);
    const output = new Float32Array(layer.outputSize);
    const zeroBias = new Float32Array(plan.outputTileSize);
    for (let rowStart = 0; rowStart < layer.outputSize; rowStart += plan.outputTileSize) {
      const rowCount = Math.min(plan.outputTileSize, layer.outputSize - rowStart);
      for (let columnStart = 0; columnStart < layer.inputSize; columnStart += plan.inputTileSize) {
        checkAvailable(signal);
        const columnCount = Math.min(plan.inputTileSize, layer.inputSize - columnStart);
        const tileWeights = new Float32Array(rowCount * columnCount);
        for (let row = 0; row < rowCount; row += 1) {
          const sourceStart = (rowStart + row) * layer.inputSize + columnStart;
          tileWeights.set(weightValues.subarray(sourceStart, sourceStart + columnCount), row * columnCount);
        }
        const inputTile = input.subarray(columnStart, columnStart + columnCount);
        const biasTile = columnStart === 0 ? biasValues.subarray(rowStart, rowStart + rowCount) : zeroBias.subarray(0, rowCount);
        const outputBytes = rowCount * 4;
        try {
          const inBuffer = tracker.allocate(inputTile.byteLength, "layer input tile");
          const weightsBuffer = tracker.allocate(tileWeights.byteLength, "layer weight tile");
          const biasBuffer = tracker.allocate(biasTile.byteLength, "layer bias tile");
          const outputBuffer = tracker.allocate(outputBytes, "layer output tile");
          const readBuffer = tracker.allocate(outputBytes, "layer readback tile", 0, BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST);
          device.queue.writeBuffer(inBuffer.buffer, 0, inputTile);
          device.queue.writeBuffer(weightsBuffer.buffer, 0, tileWeights);
          device.queue.writeBuffer(biasBuffer.buffer, 0, biasTile);
          const shader = device.createShaderModule({
            label: "alter dense forward tile",
            code: `
              @group(0) @binding(0) var<storage, read> input_values: array<f32>;
              @group(0) @binding(1) var<storage, read> weights: array<f32>;
              @group(0) @binding(2) var<storage, read> bias: array<f32>;
              @group(0) @binding(3) var<storage, read_write> output_values: array<f32>;
              @compute @workgroup_size(64)
              fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let row = id.x;
                if (row >= ${rowCount}u) { return; }
                var sum = bias[row];
                for (var column = 0u; column < ${columnCount}u; column = column + 1u) {
                  sum = sum + weights[row * ${columnCount}u + column] * input_values[column];
                }
                output_values[row] = sum;
              }
            `,
          });
          const pipeline = device.createComputePipeline({ layout: "auto", compute: { module: shader, entryPoint: "main" } });
          const bindGroup = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [inBuffer, weightsBuffer, biasBuffer, outputBuffer].map((item, binding) => ({ binding, resource: { buffer: item.buffer } })),
          });
          const encoder = device.createCommandEncoder();
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, bindGroup);
          pass.dispatchWorkgroups(Math.ceil(rowCount / 64));
          pass.end();
          encoder.copyBufferToBuffer(outputBuffer.buffer, 0, readBuffer.buffer, 0, outputBytes);
          device.queue.submit([encoder.finish()]);
          await awaitWithSignal(readBuffer.buffer.mapAsync(MAP_MODE_READ), signal);
          try {
            checkAvailable(signal);
            const partial = new Float32Array(readBuffer.buffer.getMappedRange().slice(0, outputBytes));
            for (let row = 0; row < rowCount; row += 1) {
              const index = rowStart + row;
              output[index] = Math.fround(output[index]! + partial[row]!);
            }
          } finally {
            readBuffer.buffer.unmap();
          }
        } finally {
          tracker.releaseAll();
        }
      }
    }
    for (let index = 0; index < output.length; index += 1) {
      const value = layer.activation === "relu" ? Math.max(output[index]!, 0) : output[index]!;
      output[index] = Math.fround(value * activationScale);
    }
    return output;
  };

  const forward = async (
    model: DenseNetworkModel,
    input: readonly number[],
    targetLayer: number | null,
    scale: number,
    options: { signal?: AbortSignal; onProgress?: (completedLayers: number, totalLayers: number, phase: string) => void },
  ): Promise<Float32Array> => {
    let activations = Float32Array.from(input);
    for (const value of activations) if (!Number.isFinite(value)) throw new AlterBrowserError("INVALID_REQUEST", "Input values exceed the WebGPU f32 range.");
    for (const [index, layer] of model.layers.entries()) {
      checkAvailable(options.signal);
      const layerScale = index === targetLayer ? scale : 1;
      activations = await runLayer(activations, layer, layerScale, options.signal);
      for (const value of activations) if (!Number.isFinite(value)) throw new AlterBrowserError("MODEL_INVALID", `Layer ${index} produced a non-finite result.`);
      options.onProgress?.(index + 1, model.layers.length, targetLayer === null ? "Baseline forward pass" : "Intervention forward pass");
    }
    return activations;
  };

  return {
    capabilities,
    tracker,
    async runDenseExperiment(model, input, targetIndex, intervention, options = {}) {
      validateDenseModel(model, input, targetIndex, intervention);
      if (runningExperiment) throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", "Only one browser experiment may run at a time.");
      if (model.layers.length * 2 > profile.maxForwardPasses) throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", "Experiment exceeds the configured forward-pass budget.");
      let parameterCount = 0;
      for (const layer of model.layers) {
        parameterCount += layer.weights.length + layer.bias.length;
        if (!Number.isSafeInteger(parameterCount) || parameterCount * 16 > profile.maxCpuBytes) throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", "Model weights exceed the configured browser CPU memory budget.");
      }
      runningExperiment = true;
      try {
        const started = performance.now();
        const baseline = await forward(model, input, null, 1, options);
        const modified = await forward(model, input, intervention.layer, intervention.scale, options);
        const baselineProbability = softmaxProbability(baseline, targetIndex);
        const modifiedProbability = softmaxProbability(modified, targetIndex);
        return {
          schemaVersion: "1.0",
          modelId: model.modelId,
          metric: "target_probability",
          targetIndex,
          baseline: { logits: [...baseline], targetProbability: baselineProbability },
          modified: { logits: [...modified], targetProbability: modifiedProbability },
          difference: modifiedProbability - baselineProbability,
          intervention,
          elapsedMs: performance.now() - started,
          backend: "webgpu",
          warnings: ["Resource accounting covers Alter-owned buffers only; browser and driver allocations are not fully observable."],
          limitations: ["Browser execution supports Alter Dense v1 graphs, including selected F32 Safetensors weights mapped by an explicit alter-dense-safetensors-v1 config. Other Safetensors architectures remain inspection-only."],
        };
      } finally {
        runningExperiment = false;
      }
    },
    dispose() {
      tracker.releaseAll();
      device.destroy();
    },
  };
}
