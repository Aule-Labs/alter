import { describe, expect, it, vi } from "vitest";
import { installBrowserAnalysisWorker, type AnalysisWorkerOptions } from "../../packages/webgpu/src/worker/analysis.worker.js";
import { validateBrowserWorkerRequest } from "../../packages/webgpu/src/worker/protocol.js";
import type { BrowserWorkerResponse } from "../../packages/webgpu/src/worker/protocol.js";
import type { DenseExperimentResult, DenseIntervention, DenseNetworkModel, GPUAdapterLike, WebGpuEngine } from "../../packages/webgpu/src/webgpu.js";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function createWorkerHarness(options: AnalysisWorkerOptions = {}) {
  const responses: BrowserWorkerResponse[] = [];
  const scope = {
    addEventListener() {},
    postMessage(response: BrowserWorkerResponse) { responses.push(response); },
  };
  const dispatch = installBrowserAnalysisWorker(scope, options);
  return { dispatch, responses };
}

function makeEngine(runDenseExperiment: WebGpuEngine["runDenseExperiment"], dispose = vi.fn()): WebGpuEngine {
  return {
    capabilities: { available: true, adapterLimits: {}, features: [], profileGpuBudgetBytes: 512 * 1024 * 1024 },
    tracker: {} as WebGpuEngine["tracker"],
    runDenseExperiment,
    dispose,
  };
}

function makeRunRequest(id: string, modelId: string) {
  return {
    id,
    type: "RUN_EXPERIMENT" as const,
    model: {
      schemaVersion: "1.0" as const,
      modelId,
      displayName: modelId,
      architecture: "alter-dense-v1" as const,
      layers: [],
    } as DenseNetworkModel,
    input: [0],
    targetIndex: 0,
    intervention: { kind: "activation_scale" as const, layer: 0, scale: 1 },
  };
}

function makeResult(modelId: string, intervention: DenseIntervention): DenseExperimentResult {
  return {
    schemaVersion: "1.0",
    modelId,
    metric: "target_probability",
    targetIndex: 0,
    baseline: { logits: [0], targetProbability: 1 },
    modified: { logits: [0], targetProbability: 1 },
    difference: 0,
    intervention,
    elapsedMs: 0,
    backend: "webgpu",
    warnings: [],
    limitations: [],
  };
}

function makeSafetensorsFile(): File {
  const header = new TextEncoder().encode(JSON.stringify({ weight: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }));
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength), true);
  return new File([prefix, header, new Float32Array([1])], "weights.safetensors");
}

class HeaderOnlyLargeBlob extends Blob {
  readonly name = "large-model.safetensors";
  private readonly prefixAndHeader: Uint8Array;
  readonly declaredSize: number;
  readonly headerEnd: number;
  readonly sliceRanges: Array<[number, number]> = [];
  payloadWasRead = false;

  constructor() {
    super([]);
    const targetSize = 3_000_000_100;
    let headerBytes = new Uint8Array();
    let dataBytes = 0;
    for (let attempt = 0; attempt < 10; attempt += 1) {
      dataBytes = Math.floor((targetSize - 8 - headerBytes.byteLength) / 4) * 4;
      const elementCount = dataBytes / 4;
      const nextHeader = new TextEncoder().encode(JSON.stringify({
        veryLargeWeight: { dtype: "F32", shape: [elementCount], data_offsets: [0, dataBytes] },
      }));
      if (nextHeader.byteLength === headerBytes.byteLength && headerBytes.byteLength > 0) {
        headerBytes = nextHeader;
        break;
      }
      headerBytes = nextHeader;
    }
    this.declaredSize = 8 + headerBytes.byteLength + dataBytes;
    const prefix = new Uint8Array(8);
    new DataView(prefix.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
    this.prefixAndHeader = new Uint8Array(prefix.byteLength + headerBytes.byteLength);
    this.prefixAndHeader.set(prefix);
    this.prefixAndHeader.set(headerBytes, prefix.byteLength);
    this.headerEnd = this.prefixAndHeader.byteLength;
  }

  override get size(): number { return this.declaredSize; }

  override slice(start = 0, end = this.size, contentType = ""): Blob {
    this.sliceRanges.push([start, end]);
    const left = Math.max(0, Math.min(start, this.prefixAndHeader.byteLength));
    const right = Math.max(left, Math.min(end, this.prefixAndHeader.byteLength));
    return new Blob([this.prefixAndHeader.slice(left, right)], { type: contentType });
  }

  override async arrayBuffer(): Promise<ArrayBuffer> {
    this.payloadWasRead = true;
    throw new Error("The large tensor payload must never be read for metadata-only inspection.");
  }
}

class DeferredBlob extends Blob {
  constructor(blob: Blob, private readonly gate: Promise<unknown>, private readonly onRead: () => void) {
    super([blob]);
  }

  override async arrayBuffer(): Promise<ArrayBuffer> {
    this.onRead();
    await this.gate;
    return super.arrayBuffer();
  }
}

function deferFileSlice(file: File, start: number, end: number, gate: Promise<unknown>, onRead: () => void): void {
  const originalSlice = file.slice.bind(file);
  Object.defineProperty(file, "slice", {
    configurable: true,
    value: (sliceStart?: number, sliceEnd?: number, contentType?: string): Blob => {
      const actualStart = sliceStart ?? 0;
      const actualEnd = sliceEnd ?? file.size;
      const slice = originalSlice(sliceStart, sliceEnd, contentType);
      return actualStart === start && actualEnd === end ? new DeferredBlob(slice, gate, onRead) : slice;
    },
  });
}

function makeDenseSafetensorsFiles(modelId: string): { weights: File; configurationFile: File } {
  const tensors = [
    ["w1", [2, 2]], ["b1", [2]], ["w2", [2, 2]], ["b2", [2]],
  ] as const;
  let offset = 0;
  const header: Record<string, { dtype: "F32"; shape: readonly number[]; data_offsets: [number, number] }> = {};
  for (const [name, shape] of tensors) {
    const byteLength = shape.reduce((product, dimension) => product * dimension, 4);
    header[name] = { dtype: "F32", shape, data_offsets: [offset, offset + byteLength] };
    offset += byteLength;
  }
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  const weights = new File([prefix, headerBytes, new Uint8Array(offset)], `${modelId}.safetensors`);
  const configurationFile = new File([JSON.stringify({
    model_type: "alter-dense-safetensors-v1",
    model_id: modelId,
    display_name: modelId,
    evaluation: { input: [1, 0], target_index: 0 },
    layers: [
      { input_size: 2, output_size: 2, weight: "w1", bias: "b1", activation: "relu" },
      { input_size: 2, output_size: 2, weight: "w2", bias: "b2", activation: "none" },
    ],
  })], "config.json");
  return { weights, configurationFile };
}

async function waitUntil(predicate: () => boolean): Promise<void> {
  for (let attempt = 0; attempt < 250; attempt += 1) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  throw new Error("Timed out waiting for worker state.");
}

describe("browser worker protocol validation", () => {
  it("requires request IDs and validates stats limits", () => {
    expect(validateBrowserWorkerRequest({ type: "GET_CAPABILITIES" })).toBe(false);
    expect(validateBrowserWorkerRequest({ id: "probe", type: "GET_RUNTIME_PROFILE" })).toBe(true);
    expect(validateBrowserWorkerRequest({ id: "model", type: "INSPECT_MODEL", files: [new Blob(["weights"])], configurationFile: new Blob(["{}"], { type: "application/json" }) })).toBe(true);
    expect(validateBrowserWorkerRequest({ id: "model-index", type: "INSPECT_MODEL", files: [new Blob(["weights"])], configurationFile: new Blob(["{}"]), indexFile: new Blob(["{}"] ) })).toBe(true);
    expect(validateBrowserWorkerRequest({ id: "index-without-config", type: "INSPECT_MODEL", files: [new Blob(["weights"])], indexFile: new Blob(["{}"] ) })).toBe(false);
    expect(validateBrowserWorkerRequest({ id: "legacy", type: "INSPECT_MODEL", files: [new Blob(["weights"])], configurationFile: new Blob(["{}"]), additionalFileBytes: 0 })).toBe(false);
    expect(validateBrowserWorkerRequest({ id: "a", type: "GET_TENSOR_STATS", tensorName: "weight", maxElements: 32_768 })).toBe(true);
    expect(validateBrowserWorkerRequest({ id: "b", type: "GET_TENSOR_STATS", tensorName: "weight", maxElements: 1_000_000 })).toBe(false);
    expect(validateBrowserWorkerRequest({ id: "opt", type: "RUN_DENSE_OPTIMIZATION", request: { schemaVersion: "1.0", optimizationId: "opt" } })).toBe(true);
    expect(validateBrowserWorkerRequest({ id: "opt-bad", type: "RUN_DENSE_OPTIMIZATION", request: null })).toBe(false);
  });

  it("returns source-tagged WebGPU limits and a clear benchmark failure when device creation is unavailable", async () => {
    const adapter = {
      limits: {
        maxBufferSize: 8_388_608,
        maxStorageBufferBindingSize: 4_194_304,
        maxComputeWorkgroupStorageSize: 16_384,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupsPerDimension: 65_535,
      },
      features: new Set(["shader-f16"]),
      requestDevice: async () => { throw new Error("synthetic device creation failure"); },
    } satisfies GPUAdapterLike;
    const { dispatch, responses } = createWorkerHarness({ gpuApi: () => ({ requestAdapter: async () => adapter }) });

    await dispatch({ id: "runtime-profile", type: "GET_RUNTIME_PROFILE" });

    const response = responses.find((item) => item.id === "runtime-profile" && item.type === "RUNTIME_PROFILE");
    expect(response).toMatchObject({
      type: "RUNTIME_PROFILE",
      capabilities: { available: true },
      probe: {
        available: { value: true, source: "measured" },
        limits: {
          maxStorageBufferBindingSize: { value: 4_194_304, source: "reported" },
        },
        specDefaults: {
          maxStorageBufferBindingSize: { value: 134_217_728, source: "default" },
        },
        features: { shaderF16: { value: true, source: "reported" } },
      },
      benchmark: null,
      benchmarkReason: "synthetic device creation failure",
    });
  });

  it("reports WebGPU unavailability without fabricating limits", async () => {
    const { dispatch, responses } = createWorkerHarness({ gpuApi: () => null });

    await dispatch({ id: "runtime-unavailable", type: "GET_RUNTIME_PROFILE" });

    const response = responses.find((item) => item.id === "runtime-unavailable" && item.type === "RUNTIME_PROFILE");
    expect(response).toMatchObject({
      capabilities: { available: false },
      probe: {
        available: { value: false, source: "reported" },
        limits: {
          maxBufferSize: { value: null, source: "unknown" },
          maxStorageBufferBindingSize: { value: null, source: "unknown" },
        },
      },
      benchmark: null,
    });
  });

  it("rejects malformed experiment inputs", () => {
    expect(validateBrowserWorkerRequest({ id: "run", type: "RUN_EXPERIMENT", model: {}, input: [1, Number.NaN], targetIndex: 0, intervention: {} })).toBe(false);
    expect(validateBrowserWorkerRequest({ id: "run", type: "RUN_EXPERIMENT", model: {}, input: [1, 2], targetIndex: 0, intervention: { kind: "activation_scale", layer: 0, scale: 1 } })).toBe(true);
    expect(validateBrowserWorkerRequest({ id: "local", type: "RUN_INSPECTED_DENSE_MODEL", intervention: { kind: "activation_scale", layer: 0, scale: 0.5 } })).toBe(true);
    expect(validateBrowserWorkerRequest({ id: "local", type: "RUN_INSPECTED_DENSE_MODEL", intervention: { kind: "activation_scale", layer: -1, scale: 0.5 } })).toBe(false);
  });

  it("passes the selected config Blob to inspection and accounts for its real size", async () => {
    const weights = makeSafetensorsFile();
    const configurationFile = new File(['{"model_type":"custom-dense"}'], "config.json");
    const { dispatch, responses } = createWorkerHarness();

    await dispatch({ id: "inspect", type: "INSPECT_MODEL", files: [weights], configurationFile });

    const response = responses.find((item) => item.id === "inspect" && item.type === "MODEL_LOADED");
    expect(response).toMatchObject({
      type: "MODEL_LOADED",
      manifest: { architecture: "custom-dense", totalFileBytes: weights.size + configurationFile.size },
      modelReport: { spec: { modelType: "custom-dense" }, tensorCount: 1 },
      memoryEstimate: { weights: { bytes: 4, confidence: "exact" }, totalBytes: null },
    });
  });

  it("returns a header-only metadata report above 3 GB and keeps that selection non-executable", async () => {
    const weights = new HeaderOnlyLargeBlob();
    const configurationFile = new File([JSON.stringify({
      model_type: "gpt2",
      n_layer: 2,
      n_head: 2,
      n_embd: 4,
      n_inner: 8,
      n_positions: 32,
      vocab_size: 10,
    })], "config.json");
    expect(weights.size).toBeGreaterThan(3_000_000_000);
    const { dispatch, responses } = createWorkerHarness();

    await dispatch({ id: "large-metadata", type: "INSPECT_MODEL", files: [weights], configurationFile });

    const response = responses.find((item) => item.id === "large-metadata" && item.type === "MODEL_METADATA_ONLY");
    expect(response).toMatchObject({
      type: "MODEL_METADATA_ONLY",
      modelReport: { spec: { modelType: "gpt2" }, parameterCount: expect.any(Number), tensorBytes: expect.any(Number) },
      reason: expect.stringContaining("Metadata-only inspection"),
    });
    expect(weights.payloadWasRead).toBe(false);
    expect(weights.sliceRanges.length).toBeGreaterThan(0);
    expect(weights.sliceRanges.every(([, end]) => end <= weights.headerEnd)).toBe(true);
    await dispatch({ id: "large-run", type: "RUN_INSPECTED_DENSE_MODEL", intervention: { kind: "activation_scale", layer: 0, scale: 1 } });
    expect(responses).toContainEqual(expect.objectContaining({ id: "large-run", type: "ERROR", code: "MODEL_ARCHITECTURE_UNSUPPORTED" }));
  });

  it("lets only the latest overlapping model inspection install a selection", async () => {
    const oldWeights = makeSafetensorsFile();
    const oldRead = deferred<void>();
    const releaseOldRead = deferred<void>();
    deferFileSlice(oldWeights, 0, 8, releaseOldRead.promise, () => oldRead.resolve());
    const { dispatch, responses } = createWorkerHarness();

    const oldInspection = dispatch({ id: "old-inspect", type: "INSPECT_MODEL", files: [oldWeights], displayName: "Older selection" });
    await oldRead.promise;
    await dispatch({ id: "new-inspect", type: "INSPECT_MODEL", files: [makeSafetensorsFile()], displayName: "Newer selection" });
    releaseOldRead.resolve();
    await oldInspection;

    expect(responses).toContainEqual({ id: "old-inspect", type: "CANCELLED" });
    expect(responses).toContainEqual(expect.objectContaining({ id: "new-inspect", type: "MODEL_LOADED", manifest: expect.objectContaining({ displayName: "Newer selection" }) }));
    expect(responses.filter((item) => item.type === "MODEL_LOADED")).toHaveLength(1);
  });

  it("suppresses an error from an inspection superseded while reading", async () => {
    const oldWeights = makeSafetensorsFile();
    const oldRead = deferred<void>();
    const failOldRead = deferred<void>();
    deferFileSlice(oldWeights, 0, 8, failOldRead.promise, () => oldRead.resolve());
    const { dispatch, responses } = createWorkerHarness();

    const oldInspection = dispatch({ id: "old-failing-inspect", type: "INSPECT_MODEL", files: [oldWeights] });
    await oldRead.promise;
    await dispatch({ id: "newer-inspect", type: "INSPECT_MODEL", files: [makeSafetensorsFile()] });
    failOldRead.reject(new Error("stale file read failure"));
    await oldInspection;

    expect(responses).toContainEqual({ id: "old-failing-inspect", type: "CANCELLED" });
    expect(responses.some((item) => item.id === "old-failing-inspect" && item.type === "ERROR")).toBe(false);
  });

  it("serializes distinct experiment IDs and reuses one engine", async () => {
    const firstRun = deferred<void>();
    const starts: string[] = [];
    let active = 0;
    let peakActive = 0;
    const engine = makeEngine(async (model, _input, _targetIndex, intervention) => {
      active += 1;
      peakActive = Math.max(peakActive, active);
      starts.push(model.modelId);
      try {
        if (model.modelId === "first") await firstRun.promise;
        return makeResult(model.modelId, intervention);
      } finally {
        active -= 1;
      }
    });
    const createEngine = vi.fn(async () => engine);
    const { dispatch, responses } = createWorkerHarness({ createEngine });

    const first = dispatch(makeRunRequest("run-1", "first"));
    await waitUntil(() => starts.length === 1);
    const second = dispatch(makeRunRequest("run-2", "second"));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(starts).toEqual(["first"]);

    firstRun.resolve();
    await Promise.all([first, second]);
    expect(starts).toEqual(["first", "second"]);
    expect(peakActive).toBe(1);
    expect(createEngine).toHaveBeenCalledOnce();
    expect(responses.filter((item) => item.type === "RESULT")).toHaveLength(2);
  });

  it("aborts a running experiment and disposes its engine on unload", async () => {
    const started = deferred<void>();
    const dispose = vi.fn();
    const engine = makeEngine((_model, _input, _targetIndex, _intervention, options) => new Promise((_resolve, reject) => {
      started.resolve();
      options?.signal?.addEventListener("abort", () => reject(options.signal?.reason), { once: true });
    }), dispose);
    const createEngine = vi.fn(async () => engine);
    const { dispatch, responses } = createWorkerHarness({ createEngine });

    const running = dispatch(makeRunRequest("running", "fixture"));
    await started.promise;
    const queued = dispatch(makeRunRequest("queued", "second"));
    await new Promise((resolve) => setTimeout(resolve, 0));
    await dispatch({ id: "unload", type: "UNLOAD_MODEL" });
    await Promise.all([running, queued]);

    expect(dispose).toHaveBeenCalledOnce();
    expect(responses).toContainEqual({ id: "unload", type: "DISPOSED" });
    expect(responses).toContainEqual({ id: "running", type: "CANCELLED" });
    expect(responses).toContainEqual({ id: "queued", type: "CANCELLED" });
    expect(responses.some((item) => item.id === "running" && item.type === "RESULT")).toBe(false);
  });

  it("does not execute a queued dense run after a newer model inspection starts", async () => {
    const oldModel = makeDenseSafetensorsFiles("old-dense-model");
    const newModel = makeDenseSafetensorsFiles("new-dense-model");
    const activeStarted = deferred<void>();
    const runDenseExperiment = vi.fn((model: DenseNetworkModel, _input: readonly number[], _targetIndex: number, intervention: DenseIntervention, options?: { signal?: AbortSignal }) => {
      if (model.modelId === "active-run") {
        activeStarted.resolve();
        return new Promise<DenseExperimentResult>((_resolve, reject) => {
          options?.signal?.addEventListener("abort", () => reject(options.signal?.reason), { once: true });
        });
      }
      return Promise.resolve(makeResult(model.modelId, intervention));
    });
    const { dispatch, responses } = createWorkerHarness({ createEngine: vi.fn(async () => makeEngine(runDenseExperiment)) });

    await dispatch({ id: "old-model", type: "INSPECT_MODEL", files: [oldModel.weights], configurationFile: oldModel.configurationFile });
    const active = dispatch(makeRunRequest("active-run", "active-run"));
    await activeStarted.promise;
    const queuedDenseRun = dispatch({ id: "queued-dense", type: "RUN_INSPECTED_DENSE_MODEL", intervention: { kind: "activation_scale", layer: 0, scale: 1 } });
    await dispatch({ id: "new-model", type: "INSPECT_MODEL", files: [newModel.weights], configurationFile: newModel.configurationFile });
    await Promise.all([active, queuedDenseRun]);

    expect(responses).toContainEqual({ id: "active-run", type: "CANCELLED" });
    expect(responses).toContainEqual({ id: "queued-dense", type: "CANCELLED" });
    expect(responses.some((item) => item.id === "queued-dense" && item.type === "RESULT")).toBe(false);
    expect(runDenseExperiment).toHaveBeenCalledOnce();
  });

  it("routes an optimization request through the selected uploaded Dense model and returns real worker result shape", async () => {
    const files = makeDenseSafetensorsFiles("uploaded-optimizer-model");
    const runDenseExperiment = vi.fn(async (model: DenseNetworkModel, _input: readonly number[], _targetIndex: number, intervention: DenseIntervention) => makeResult(model.modelId, intervention));
    const { dispatch, responses } = createWorkerHarness({ createEngine: vi.fn(async () => makeEngine(runDenseExperiment)) });
    await dispatch({ id: "opt-model", type: "INSPECT_MODEL", files: [files.weights], configurationFile: files.configurationFile });

    await dispatch({
      id: "dense-opt",
      type: "RUN_DENSE_OPTIMIZATION",
      request: {
        schemaVersion: "1.0",
        optimizationId: "dense-opt",
        objective: { metric: "target-probability", direction: "maximize", minimumHeldOutImprovement: 0.01, alpha: 0.05, bootstrapResamples: 128 },
        development: { datasetId: "fixture", revision: "1", split: "dev", examples: [{ input: [1, 0], targetIndex: 0 }] },
        heldOut: { datasetId: "fixture", revision: "1", split: "held-out", examples: [1, 2, 3, 4, 5].map((value) => ({ input: [0, value], targetIndex: 0 })) },
        heldOutRegressionSets: [{ name: "regression", datasetId: "fixture", revision: "1", split: "held-out-regression", maxWorsening: 0.05, examples: [{ input: [1, 1], targetIndex: 1 }] }],
      },
    });

    const response = responses.find((item) => item.id === "dense-opt" && item.type === "DENSE_OPTIMIZATION_RESULT");
    expect(response).toMatchObject({ type: "DENSE_OPTIMIZATION_RESULT", result: { modelId: "uploaded-optimizer-model", status: "no-candidate", checkpointMutation: { occurred: false, originalPreserved: true } } });
    expect(runDenseExperiment).toHaveBeenCalledTimes(2);
    expect(runDenseExperiment.mock.calls.map((call) => call[1])).toEqual([[1, 0], [1, 0]]);
  });

  it("suppresses tensor statistics that finish after model unload", async () => {
    const weights = makeSafetensorsFile();
    const headerBytes = new TextEncoder().encode(JSON.stringify({ weight: { dtype: "F32", shape: [1], data_offsets: [0, 4] } })).byteLength;
    const payloadStart = 8 + headerBytes;
    const payloadRead = deferred<void>();
    const releasePayload = deferred<void>();
    deferFileSlice(weights, payloadStart, payloadStart + 4, releasePayload.promise, () => payloadRead.resolve());
    const { dispatch, responses } = createWorkerHarness();

    await dispatch({ id: "inspect-stats", type: "INSPECT_MODEL", files: [weights] });
    const stats = dispatch({ id: "stats", type: "GET_TENSOR_STATS", tensorName: "weight" });
    await payloadRead.promise;
    await dispatch({ id: "unload-stats", type: "UNLOAD_MODEL" });
    releasePayload.resolve();
    await stats;

    expect(responses).toContainEqual({ id: "stats", type: "CANCELLED" });
    expect(responses.some((item) => item.id === "stats" && item.type === "TENSOR_STATS")).toBe(false);
  });

  it("suppresses tensor-statistics errors after model unload", async () => {
    const weights = makeSafetensorsFile();
    const headerBytes = new TextEncoder().encode(JSON.stringify({ weight: { dtype: "F32", shape: [1], data_offsets: [0, 4] } })).byteLength;
    const payloadStart = 8 + headerBytes;
    const payloadRead = deferred<void>();
    const failPayload = deferred<void>();
    deferFileSlice(weights, payloadStart, payloadStart + 4, failPayload.promise, () => payloadRead.resolve());
    const { dispatch, responses } = createWorkerHarness();

    await dispatch({ id: "inspect-stats-error", type: "INSPECT_MODEL", files: [weights] });
    const stats = dispatch({ id: "stats-error", type: "GET_TENSOR_STATS", tensorName: "weight" });
    await payloadRead.promise;
    await dispatch({ id: "unload-stats-error", type: "UNLOAD_MODEL" });
    failPayload.reject(new Error("stale tensor read failure"));
    await stats;

    expect(responses).toContainEqual({ id: "stats-error", type: "CANCELLED" });
    expect(responses.some((item) => item.id === "stats-error" && item.type === "ERROR")).toBe(false);
  });

  it("disposes a late engine initialization instead of running after unload", async () => {
    const initializationStarted = deferred<void>();
    const initialization = deferred<WebGpuEngine>();
    const dispose = vi.fn();
    const runDenseExperiment = vi.fn(async () => makeResult("fixture", { kind: "activation_scale", layer: 0, scale: 1 }));
    const engine = makeEngine(runDenseExperiment, dispose);
    const createEngine = vi.fn(() => {
      initializationStarted.resolve();
      return initialization.promise;
    });
    const { dispatch, responses } = createWorkerHarness({ createEngine });

    const running = dispatch(makeRunRequest("late", "fixture"));
    await initializationStarted.promise;
    await dispatch({ id: "unload", type: "UNLOAD_MODEL" });
    initialization.resolve(engine);
    await running;

    expect(dispose).toHaveBeenCalledOnce();
    expect(runDenseExperiment).not.toHaveBeenCalled();
    expect(responses).toContainEqual({ id: "late", type: "CANCELLED" });
    expect(responses.some((item) => item.id === "late" && item.type === "RESULT")).toBe(false);
  });
});
