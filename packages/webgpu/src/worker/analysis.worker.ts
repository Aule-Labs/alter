import { AlterBrowserError } from "../errors.js";
import { inspectSafetensorsFiles, sampleTensorStatistics, type ParsedSafetensorsFile } from "../safetensors.js";
import { conservativeBrowserProfile } from "../resource.js";
import { createWebGpuEngine, type GPUApiLike, type WebGpuEngine } from "../webgpu.js";
import {
  describeDenseSafetensorsModel,
  DENSE_SAFETENSORS_MODEL_TYPE,
  type DenseSafetensorsFile,
  type DenseSafetensorsSelection,
} from "../dense-safetensors.js";
import { executeInspectedDenseModel } from "./dense-execution.js";
import { validateBrowserWorkerRequest, type BrowserWorkerRequest, type BrowserWorkerResponse } from "./protocol.js";

type WorkerScopeLike = {
  addEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
  postMessage(message: BrowserWorkerResponse): void;
};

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
  }

  function beginModelInspection(): number {
    modelGeneration += 1;
    for (const controller of activeExperiments.values()) controller.abort(new DOMException("A new model selection superseded this experiment.", "AbortError"));
    inspectedFiles = [];
    denseSelection = null;
    denseExecutionReason = "The selected model is being inspected.";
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
        case "INSPECT_MODEL": {
          const inspectionGeneration = beginModelInspection();
          const onlyWeights = request.files.filter((file) => !("name" in file) || String((file as File).name).toLowerCase().endsWith(".safetensors"));
          if (onlyWeights.length !== request.files.length) {
            throw new AlterBrowserError("MODEL_FORMAT_UNSUPPORTED", "Select Safetensors files only for model inspection; runtime configuration and tokenizer files are handled separately.");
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
          inspectedFiles = onlyWeights.map((blob, index) => ({ blob, parsed: result.parsedFiles[index]! }));
          denseSelection = null;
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
