import { AlterBrowserError } from "../errors.js";
import { inspectSafetensorsFiles, sampleTensorStatistics, type ParsedSafetensorsFile } from "../safetensors.js";
import { conservativeBrowserProfile, MAX_MODEL_BYTES } from "../resource.js";
import { estimateModelMemory, type MemoryEstimate, type ModelReport, type ModelTensorStorage } from "@alter/shared";
import { createWebGpuEngine, type GPUApiLike, type GPUAdapterLike, type GPUDeviceLike, type GpuCapabilities, type WebGpuEngine } from "../webgpu.js";
import { describeWebGpuAdapter, type BrowserDeviceProbe } from "../device-probe.js";
import { runWebGpuBenchmark, type WebGpuBenchmarkResult } from "../device-benchmark.js";
import { inspectModelMetadata } from "../metadata-reader.js";
import {
  describeDenseSafetensorsModel,
  DENSE_SAFETENSORS_MODEL_TYPE,
  loadDenseSafetensorsModel,
  type DenseSafetensorsFile,
  type DenseSafetensorsSelection,
} from "../dense-safetensors.js";
import { optimizeDenseSafetensorsModel } from "../dense-optimizer.js";
import { describeGpt2CpuModel, runGpt2CpuComparison, type Gpt2CpuSelection } from "../gpt2-cpu.js";
import { executeInspectedDenseModel } from "./dense-execution.js";
import { validateBrowserWorkerRequest, type BrowserWorkerRequest, type BrowserWorkerResponse } from "./protocol.js";
import { runBrowserConflictRadar, runBrowserWeightDiff } from "../weight-diff-browser.js";

function estimateReportMemory(report: ModelReport, tensors: ModelTensorStorage[]): { estimate: MemoryEstimate | null; warning?: string } {
  const contextLength = Math.min(report.spec.maxPositionEmbeddings ?? conservativeBrowserProfile.maxContextTokens, conservativeBrowserProfile.maxContextTokens);
  try {
    return { estimate: estimateModelMemory({ spec: report.spec, tensors, contextLength, batchSize: 1, overheadMultiplier: 1.2 }) };
  } catch (error) {
    return { estimate: null, warning: error instanceof Error ? `The memory estimate could not be calculated: ${error.message}` : "The memory estimate could not be calculated from this metadata." };
  }
}

function aggregateReportTensors(report: ModelReport): ModelTensorStorage[] {
  return Object.entries(report.bytesByDType).map(([dtype, byteLength], index) => ({
    name: `header-storage-${index}-${dtype}`,
    shape: [1],
    dtype,
    byteLength,
  }));
}

type WorkerScopeLike = {
  addEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
  postMessage(message: BrowserWorkerResponse): void;
};

function withTimeout<T>(promise: Promise<T>, timeoutMs: number, onLate?: (value: T) => void): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const timeout = setTimeout(() => {
      settled = true;
      reject(new Error(`WebGPU runtime operation exceeded its ${timeoutMs} ms limit.`));
    }, timeoutMs);
    promise.then((value) => {
      if (settled) {
        onLate?.(value);
        return;
      }
      settled = true;
      clearTimeout(timeout);
      resolve(value);
    }, (error: unknown) => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      reject(error);
    });
  });
}

export interface AnalysisWorkerOptions {
  gpuApi?: () => GPUApiLike | null;
  createEngine?: typeof createWebGpuEngine;
}

const workerGlobal = globalThis as unknown as WorkerScopeLike;

export function installBrowserAnalysisWorker(
  scope: WorkerScopeLike = workerGlobal,
  options: AnalysisWorkerOptions = {},
): (message: unknown) => Promise<void> {
  let engine: WebGpuEngine | undefined;
  let enginePromise: Promise<WebGpuEngine> | undefined;
  let inspectedFiles: Array<{ blob: Blob; parsed: ParsedSafetensorsFile }> = [];
  let denseSelection: DenseSafetensorsSelection | null = null;
  let denseExecutionReason = `Add a config.json with model_type "${DENSE_SAFETENSORS_MODEL_TYPE}" to enable supported local execution.`;
  let gpt2Selection: Gpt2CpuSelection | null = null;
  let gpt2ExecutionReason = "Select a GPT-2 model with config.json and tokenizer.json to enable bounded CPU execution.";
  let modelGeneration = 0;
  let experimentQueue = Promise.resolve();
  const activeExperiments = new Map<string, AbortController>();

  function send(response: BrowserWorkerResponse): void {
    scope.postMessage(response);
  }

  function getGpuApi(): GPUApiLike | null {
    if (options.gpuApi) return options.gpuApi();
    const navigatorWithGpu = (globalThis as typeof globalThis & { navigator?: { gpu?: GPUApiLike } }).navigator;
    return navigatorWithGpu?.gpu ?? null;
  }

  function waitForTurn(previous: Promise<void>, signal: AbortSignal): Promise<void> {
    if (signal.aborted) return Promise.reject(signal.reason ?? new DOMException("Experiment cancelled.", "AbortError"));
    return new Promise<void>((resolve, reject) => {
      const cleanup = () => signal.removeEventListener("abort", onAbort);
      const onAbort = () => {
        cleanup();
        reject(signal.reason ?? new DOMException("Experiment cancelled.", "AbortError"));
      };
      signal.addEventListener("abort", onAbort, { once: true });
      previous.then(() => {
        cleanup();
        resolve();
      }, (error: unknown) => {
        cleanup();
        reject(error);
      });
    });
  }

  async function serializeExperiment<T>(signal: AbortSignal, generation: number, operation: () => Promise<T>): Promise<T> {
    const previous = experimentQueue;
    let release!: () => void;
    const current = new Promise<void>((resolve) => { release = resolve; });
    experimentQueue = previous.then(() => current);
    try {
      await waitForTurn(previous, signal);
      if (signal.aborted || generation !== modelGeneration) throw signal.reason ?? new DOMException("Experiment invalidated.", "AbortError");
      return await operation();
    } finally {
      release();
    }
  }

  function getEngine(signal: AbortSignal, generation: number): Promise<WebGpuEngine> {
    if (signal.aborted) return Promise.reject(signal.reason ?? new DOMException("Experiment cancelled.", "AbortError"));
    if (engine) return Promise.resolve(engine);
    if (enginePromise) return enginePromise;

    const createEngine = options.createEngine ?? createWebGpuEngine;
    const initialization = createEngine(getGpuApi(), conservativeBrowserProfile, signal)
      .then((created) => {
        if (generation !== modelGeneration || signal.aborted) {
          created.dispose();
          throw signal.reason ?? new DOMException("Experiment invalidated.", "AbortError");
        }
        engine = created;
        return created;
      })
      .finally(() => {
        if (enginePromise === initialization) enginePromise = undefined;
      });
    enginePromise = initialization;
    return initialization;
  }

  function reportCancelled(id: string, signal: AbortSignal): void {
    const reason = signal.reason;
    if (reason && typeof reason === "object" && "name" in reason && reason.name === "TimeoutError") {
      send({ id, type: "ERROR", code: "OPERATION_TIMEOUT", message: `Browser experiment exceeded the ${conservativeBrowserProfile.maxOperationMs / 1000} second operation limit.` });
    } else {
      send({ id, type: "CANCELLED" });
    }
  }

  async function runExclusive(
    id: string,
    execute: (signal: AbortSignal, generation: number) => Promise<BrowserWorkerResponse>,
  ): Promise<void> {
    if (activeExperiments.has(id)) throw new AlterBrowserError("INVALID_REQUEST", "An experiment with this request ID is already running.");
    const controller = new AbortController();
    const generation = modelGeneration;
    activeExperiments.set(id, controller);
    const timeout = setTimeout(() => controller.abort(new DOMException("Browser experiment exceeded its operation limit.", "TimeoutError")), conservativeBrowserProfile.maxOperationMs);
    try {
      const response = await serializeExperiment(controller.signal, generation, () => execute(controller.signal, generation));
      if (controller.signal.aborted || generation !== modelGeneration) {
        reportCancelled(id, controller.signal);
        return;
      }
      send(response);
    } catch (error) {
      if (controller.signal.aborted || generation !== modelGeneration) {
        reportCancelled(id, controller.signal);
      } else {
        throw error;
      }
    } finally {
      clearTimeout(timeout);
      if (activeExperiments.get(id) === controller) activeExperiments.delete(id);
    }
  }

  function unloadModel(): void {
    modelGeneration += 1;
    for (const controller of activeExperiments.values()) controller.abort(new DOMException("Model unloaded.", "AbortError"));
    engine?.dispose();
    engine = undefined;
    enginePromise = undefined;
    inspectedFiles = [];
    denseSelection = null;
    denseExecutionReason = `Add a config.json with model_type "${DENSE_SAFETENSORS_MODEL_TYPE}" to enable supported local execution.`;
    gpt2Selection = null;
    gpt2ExecutionReason = "Select a GPT-2 model with config.json and tokenizer.json to enable bounded CPU execution.";
  }

  function beginModelInspection(): number {
    modelGeneration += 1;
    for (const controller of activeExperiments.values()) controller.abort(new DOMException("A new model selection superseded this experiment.", "AbortError"));
    inspectedFiles = [];
    denseSelection = null;
    denseExecutionReason = "The selected model is being inspected.";
    gpt2Selection = null;
    gpt2ExecutionReason = "The selected model is being inspected.";
    return modelGeneration;
  }

  async function handle(request: BrowserWorkerRequest): Promise<void> {
    try {
      switch (request.type) {
        case "GET_CAPABILITIES": {
          const gpu = getGpuApi();
          if (!gpu) {
            send({ id: request.id, type: "CAPABILITIES", capabilities: { available: false, reason: "WebGPU is unavailable. Use static model inspection or the native CLI." } });
            return;
          }
          const adapter = await gpu.requestAdapter();
          send(adapter
            ? { id: request.id, type: "CAPABILITIES", capabilities: { available: true, adapterLimits: { ...adapter.limits }, features: [...adapter.features], profileGpuBudgetBytes: conservativeBrowserProfile.maxGpuBytes } }
            : { id: request.id, type: "CAPABILITIES", capabilities: { available: false, reason: "No WebGPU adapter is available. Use static model inspection or the native CLI." } });
          return;
        }
        case "GET_RUNTIME_PROFILE": {
          const started = performance.now();
          const gpu = getGpuApi();
          let adapter: GPUAdapterLike | null = null;
          let adapterError: string | null = null;
          if (gpu) {
            try {
              adapter = await withTimeout(gpu.requestAdapter(), 1_000);
            } catch (error) {
              adapterError = error instanceof Error ? error.message : "The browser failed to query a WebGPU adapter.";
            }
          }
          const adapterProbe = describeWebGpuAdapter(adapter, Math.max(0, performance.now() - started));
          const probe: BrowserDeviceProbe = !gpu
            ? { ...adapterProbe, available: { value: false, source: "reported", detail: "navigator.gpu is unavailable in this browser context." } }
            : adapterError
              ? { ...adapterProbe, available: { value: null, source: "unknown", detail: adapterError } }
              : adapterProbe;
          let capabilities: GpuCapabilities | { available: false; reason: string };
          let benchmark: WebGpuBenchmarkResult | null = null;
          let benchmarkReason: string | undefined;
          if (!gpu) {
            capabilities = { available: false, reason: "WebGPU is unavailable. Use metadata inspection or the native runner." };
            benchmarkReason = "navigator.gpu is unavailable in this browser context.";
          } else if (!adapter) {
            const reason = adapterError ?? "No WebGPU adapter is available. Use metadata inspection or the native runner.";
            capabilities = { available: false, reason };
            benchmarkReason = reason;
          } else {
            capabilities = {
              available: true,
              adapterLimits: { ...adapter.limits },
              features: [...adapter.features],
              profileGpuBudgetBytes: conservativeBrowserProfile.maxGpuBytes,
            };
            let device: GPUDeviceLike | undefined;
            try {
              device = await withTimeout(adapter.requestDevice(), 500, (lateDevice) => lateDevice.destroy());
              benchmark = await runWebGpuBenchmark(device, probe);
              if (benchmark.status !== "completed") benchmarkReason = benchmark.reason ?? "The fixed WebGPU benchmark did not complete.";
            } catch (error) {
              benchmarkReason = error instanceof Error ? error.message : "WebGPU could not create a device for the fixed benchmark.";
            } finally {
              device?.destroy();
            }
          }
          send({
            id: request.id,
            type: "RUNTIME_PROFILE",
            capabilities,
            probe,
            benchmark,
            ...(benchmarkReason ? { benchmarkReason } : {}),
          });
          return;
        }
        case "INSPECT_MODEL": {
          const inspectionGeneration = beginModelInspection();
          const onlyWeights = request.files.filter((file) => !("name" in file) || String((file as File).name).toLowerCase().endsWith(".safetensors"));
          if (onlyWeights.length !== request.files.length) {
            throw new AlterBrowserError("MODEL_FORMAT_UNSUPPORTED", "Select Safetensors files only for model inspection; runtime configuration and tokenizer files are handled separately.");
          }
          let weightFileBytes = 0;
          for (const file of onlyWeights) {
            if (!Number.isSafeInteger(file.size) || file.size < 0 || weightFileBytes > Number.MAX_SAFE_INTEGER - file.size) {
              throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined Safetensors file size exceeds safe integer arithmetic.");
            }
            weightFileBytes += file.size;
          }
          const metadataFileBytes = (request.configurationFile?.size ?? 0) + (request.indexFile?.size ?? 0) + (request.tokenizerFile?.size ?? 0);
          if (!Number.isSafeInteger(metadataFileBytes) || metadataFileBytes < 0 || weightFileBytes > Number.MAX_SAFE_INTEGER - metadataFileBytes) {
            throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined selected file size exceeds safe integer arithmetic.");
          }
          const combinedFileBytes = weightFileBytes + metadataFileBytes;
          if (combinedFileBytes > MAX_MODEL_BYTES) {
            if (!request.configurationFile) {
              throw new AlterBrowserError("MODEL_TOO_LARGE", `Combined selected files exceed the ${MAX_MODEL_BYTES}-byte browser execution selection limit. Add the model's config.json to run bounded metadata-only inspection; tensor payloads are not loaded.`);
            }
            let modelReport: ModelReport;
            try {
              modelReport = await inspectModelMetadata(onlyWeights, {
                configurationFile: request.configurationFile,
                ...(request.indexFile ? { indexFile: request.indexFile } : {}),
              });
            } catch (error) {
              if (inspectionGeneration !== modelGeneration) {
                send({ id: request.id, type: "CANCELLED" });
                return;
              }
              throw error;
            }
            if (inspectionGeneration !== modelGeneration) {
              send({ id: request.id, type: "CANCELLED" });
              return;
            }
            const memory = estimateReportMemory(modelReport, aggregateReportTensors(modelReport));
            denseSelection = null;
            gpt2Selection = null;
            inspectedFiles = [];
            denseExecutionReason = `This selection exceeds the ${MAX_MODEL_BYTES}-byte browser execution limit. Metadata-only inspection read the config and Safetensors headers; payloads were not loaded.`;
            send({
              id: request.id,
              type: "MODEL_METADATA_ONLY",
              modelReport,
              memoryEstimate: memory.estimate,
              reason: denseExecutionReason,
              ...(memory.warning ? { memoryEstimateWarning: memory.warning } : {}),
            });
            return;
          }
          let result: Awaited<ReturnType<typeof inspectSafetensorsFiles>>;
          try {
            result = await inspectSafetensorsFiles(onlyWeights, {
            ...(request.displayName === undefined ? {} : { displayName: request.displayName }),
              ...(request.configurationFile ? { configurationFile: request.configurationFile } : {}),
            });
          } catch (error) {
            if (inspectionGeneration !== modelGeneration) {
              send({ id: request.id, type: "CANCELLED" });
              return;
            }
            throw error;
          }
          if (inspectionGeneration !== modelGeneration) {
            send({ id: request.id, type: "CANCELLED" });
            return;
          }
          let modelReport: ModelReport | undefined;
          let memoryEstimate: MemoryEstimate | null | undefined;
          let metadataWarning: string | undefined;
          if (request.configurationFile) {
            try {
              modelReport = await inspectModelMetadata(onlyWeights, {
                configurationFile: request.configurationFile,
                ...(request.indexFile ? { indexFile: request.indexFile } : {}),
              });
              const modelTensors = result.parsedFiles.flatMap((parsed) => parsed.tensors.map((tensor) => ({
                name: tensor.name,
                shape: [...tensor.shape],
                dtype: tensor.dtype,
                byteLength: tensor.byteLength,
              })));
              const memory = estimateReportMemory(modelReport, modelTensors);
              memoryEstimate = memory.estimate;
              metadataWarning = memory.warning;
            } catch (error) {
              metadataWarning = error instanceof Error ? `The metadata report is unavailable: ${error.message}` : "The metadata report is unavailable.";
            }
            if (inspectionGeneration !== modelGeneration) {
              send({ id: request.id, type: "CANCELLED" });
              return;
            }
          }
          inspectedFiles = onlyWeights.map((blob, index) => ({ blob, parsed: result.parsedFiles[index]! }));
          denseSelection = null;
          gpt2Selection = null;
          try {
            const denseFiles: DenseSafetensorsFile[] = inspectedFiles.map(({ blob, parsed }) => ({ blob, parsed }));
            denseSelection = describeDenseSafetensorsModel(denseFiles, result.configuration);
            const selection = denseSelection!;
            result.manifest.modelId = selection.configuration.model_id;
            result.manifest.displayName = selection.configuration.display_name;
            result.manifest.supportedOperations = ["model-inspection", "tensor-statistics", "dense-forward", "activation-scaling"];
            result.manifest.limitations = ["Execution supports only the explicitly configured F32 alter-dense-safetensors-v1 format. Other Safetensors architectures remain inspection-only."];
            denseExecutionReason = "";
          } catch (error) {
            denseExecutionReason = error instanceof Error ? error.message : "This Safetensors model is inspection-only in the browser.";
          }
          if (result.configuration?.model_type === "gpt2") {
            if (!request.tokenizerFile) {
              gpt2ExecutionReason = "Select this GPT-2 checkpoint together with its tokenizer.json to run the model on CPU.";
            } else {
              try {
                gpt2Selection = await describeGpt2CpuModel(
                  inspectedFiles.map(({ blob, parsed }) => ({ file: blob, parsed })),
                  result.configuration,
                  request.tokenizerFile,
                  (request.configurationFile?.size ?? 0) + (request.indexFile?.size ?? 0),
                  conservativeBrowserProfile,
                );
                gpt2ExecutionReason = "";
              } catch (error) {
                gpt2ExecutionReason = error instanceof Error ? error.message : "This GPT-2 checkpoint is inspection-only in the browser.";
              }
            }
          } else {
            gpt2ExecutionReason = "Browser CPU execution supports GPT-2 checkpoints only.";
          }
          send({
            id: request.id,
            type: "MODEL_LOADED",
            manifest: result.manifest,
            denseExecution: denseSelection
              ? { available: true, info: {
                modelId: denseSelection.configuration.model_id,
                displayName: denseSelection.configuration.display_name,
                architecture: DENSE_SAFETENSORS_MODEL_TYPE,
                layerCount: denseSelection.layerCount,
                inputSize: denseSelection.inputSize,
                outputSize: denseSelection.outputSize,
                targetIndex: denseSelection.targetIndex,
                weightBytes: denseSelection.weightBytes,
              } }
              : { available: false, reason: denseExecutionReason },
            gpt2Execution: gpt2Selection
              ? { available: true, info: {
                configuration: gpt2Selection.configuration,
                cpuMemoryBudgetBytes: conservativeBrowserProfile.maxCpuBytes,
                estimatedPeakBytes: gpt2Selection.estimatedPeakBytes,
                maximumPromptTokens: Math.min(conservativeBrowserProfile.maxContextTokens, gpt2Selection.configuration.contextLength),
                requiredWeightBytes: gpt2Selection.requiredWeightBytes,
                backend: "cpu-streamed-f32",
              } }
              : { available: false, reason: gpt2ExecutionReason },
            ...(modelReport ? { modelReport } : {}),
            ...(memoryEstimate !== undefined ? { memoryEstimate } : {}),
            ...(metadataWarning ? { metadataWarning } : {}),
          });
          return;
        }
        case "GET_TENSOR_STATS": {
          const statsGeneration = modelGeneration;
          const match = inspectedFiles.flatMap(({ blob, parsed }) => parsed.tensors.map((tensor) => ({ blob, tensor })))
            .find(({ tensor }) => tensor.name === request.tensorName);
          if (!match) throw new AlterBrowserError("INVALID_REQUEST", "Select a tensor from the currently inspected model.");
          let statistics: Awaited<ReturnType<typeof sampleTensorStatistics>>;
          try {
            statistics = await sampleTensorStatistics(match.blob, match.tensor, request.maxElements ?? 32_768);
          } catch (error) {
            if (statsGeneration !== modelGeneration) {
              send({ id: request.id, type: "CANCELLED" });
              return;
            }
            throw error;
          }
          if (statsGeneration !== modelGeneration) {
            send({ id: request.id, type: "CANCELLED" });
            return;
          }
          send({ id: request.id, type: "TENSOR_STATS", tensorName: request.tensorName, statistics });
          return;
        }
        case "RUN_EXPERIMENT": {
          await runExclusive(request.id, async (signal, generation) => {
            const currentEngine = await getEngine(signal, generation);
            const result = await currentEngine.runDenseExperiment(request.model, request.input, request.targetIndex, request.intervention, {
              signal,
              onProgress(completedLayers, totalLayers, phase) {
                send({ id: request.id, type: "PROGRESS", completedSteps: completedLayers, totalSteps: totalLayers, phase });
              },
            });
            return { id: request.id, type: "RESULT", result };
          });
          return;
        }
        case "RUN_INSPECTED_DENSE_MODEL": {
          if (!denseSelection || inspectedFiles.length === 0) {
            throw new AlterBrowserError("MODEL_ARCHITECTURE_UNSUPPORTED", denseExecutionReason || "Select a supported F32 Alter Dense Safetensors model before execution.");
          }
          const selection = denseSelection;
          const denseFiles: DenseSafetensorsFile[] = inspectedFiles.map(({ blob, parsed }) => ({ blob, parsed }));
          await runExclusive(request.id, async (signal, generation) => {
            const execution = await executeInspectedDenseModel(
              denseFiles,
              selection,
              () => getEngine(signal, generation),
              request.intervention,
              {
                signal,
                onProgress(completedSteps, totalSteps, phase) {
                  send({ id: request.id, type: "PROGRESS", completedSteps, totalSteps, phase });
                },
              },
            );
            return { id: request.id, type: "RESULT", ...execution };
          });
          return;
        }
        case "RUN_INSPECTED_GPT2_MODEL": {
          if (!gpt2Selection || inspectedFiles.length === 0) {
            throw new AlterBrowserError("MODEL_ARCHITECTURE_UNSUPPORTED", gpt2ExecutionReason || "Select a compatible GPT-2 checkpoint with config.json and tokenizer.json.");
          }
          const selection = gpt2Selection;
          await runExclusive(request.id, async (signal) => {
            const result = await runGpt2CpuComparison(selection, request.prompt, request.intervention, {
              signal,
              onProgress(completedSteps, totalSteps, phase) {
                send({ id: request.id, type: "PROGRESS", completedSteps, totalSteps, phase });
              },
            });
            return { id: request.id, type: "GPT2_COMPARISON_RESULT", result };
          });
          return;
        }
        case "RUN_DENSE_OPTIMIZATION": {
          if (!denseSelection || inspectedFiles.length === 0) {
            throw new AlterBrowserError("MODEL_ARCHITECTURE_UNSUPPORTED", denseExecutionReason || "Select a supported F32 Alter Dense Safetensors model before optimization.");
          }
          const selection = denseSelection;
          const denseFiles: DenseSafetensorsFile[] = inspectedFiles.map(({ blob, parsed }) => ({ blob, parsed }));
          await runExclusive(request.id, async (signal, generation) => {
            const loaded = await loadDenseSafetensorsModel(denseFiles, selection, signal, (completed, total) => {
              send({ id: request.id, type: "PROGRESS", completedSteps: completed, totalSteps: total, phase: "Loading the selected Dense v1 weights" });
            });
            const result = await optimizeDenseSafetensorsModel(loaded, request.request, await getEngine(signal, generation), {
              signal,
              onProgress(completedSteps, totalSteps, phase) {
                send({ id: request.id, type: "PROGRESS", completedSteps, totalSteps, phase });
              },
            });
            return { id: request.id, type: "DENSE_OPTIMIZATION_RESULT", result };
          });
          return;
        }
        case "RUN_WEIGHT_DIFF": {
          await runExclusive(request.id, async (signal) => {
            const report = await runBrowserWeightDiff(request.base, request.target, request.options, signal, (progress) => {
              send({ id: request.id, type: "PROGRESS", phase: progress.phase, completedSteps: progress.completedSteps, totalSteps: progress.totalSteps });
            });
            return { id: request.id, type: "WEIGHT_DIFF_REPORT", report };
          });
          return;
        }
        case "RUN_CONFLICT_RADAR": {
          await runExclusive(request.id, async (signal) => {
            const report = await runBrowserConflictRadar(request.base, request.modelA, request.modelB, request.options, signal, (progress) => {
              send({ id: request.id, type: "PROGRESS", phase: progress.phase, completedSteps: progress.completedSteps, totalSteps: progress.totalSteps });
            });
            return { id: request.id, type: "CONFLICT_RADAR_REPORT", report };
          });
          return;
        }
        case "CANCEL_EXPERIMENT": {
          const controller = activeExperiments.get(request.targetRequestId);
          if (!controller) {
            send({ id: request.id, type: "ERROR", code: "INVALID_REQUEST", message: "No running experiment matches this request ID." });
            return;
          }
          controller.abort();
          send({ id: request.id, type: "CANCELLED" });
          return;
        }
        case "UNLOAD_MODEL":
          unloadModel();
          send({ id: request.id, type: "DISPOSED" });
          return;
        case "DISPOSE":
          unloadModel();
          send({ id: request.id, type: "DISPOSED" });
          return;
      }
    } catch (error) {
      const code = error instanceof AlterBrowserError ? error.code : "INTERNAL_ERROR";
      send({ id: request.id, type: "ERROR", code, message: error instanceof Error ? error.message : "Browser engine operation failed." });
    }
  }

  const dispatch = async (message: unknown): Promise<void> => {
    if (!validateBrowserWorkerRequest(message)) {
      const id = message && typeof message === "object" && "id" in message && typeof message.id === "string" ? message.id : "invalid-request";
      send({ id, type: "ERROR", code: "INVALID_REQUEST", message: "Worker request failed message validation." });
      return;
    }
    await handle(message);
  };
  scope.addEventListener("message", (event) => { void dispatch(event.data); });

  send({ id: "worker:init", type: "READY" });
  return dispatch;
}

const possibleWorkerScope = globalThis as Partial<WorkerScopeLike>;
if (typeof possibleWorkerScope.addEventListener === "function" && typeof possibleWorkerScope.postMessage === "function") {
  installBrowserAnalysisWorker(possibleWorkerScope as WorkerScopeLike);
}
