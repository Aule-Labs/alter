import type { DenseIntervention, DenseNetworkModel, DenseExperimentResult, GpuCapabilities } from "../webgpu.js";
import type { BrowserDeviceProbe } from "../device-probe.js";
import type { WebGpuBenchmarkResult } from "../device-benchmark.js";
import type { MemoryEstimate, ModelManifest, ModelReport } from "@alter/shared";
import type { TensorStatistics } from "../safetensors.js";
import type { DenseSafetensorsConfiguration } from "../dense-safetensors.js";
import type { BrowserCheckpointSelection, BrowserWeightAnalysisOptions } from "../weight-diff-browser.js";
import type { ConflictRadarReport, WeightDiffReport } from "@alter/shared";
import type { DenseOptimizationRequest, DenseOptimizationResult } from "../dense-optimizer.js";
import type { Gpt2CpuComparison, Gpt2CpuConfiguration } from "../gpt2-cpu.js";

export type { BrowserDeviceProbe, ProbeValue, ProbeValueSource } from "../device-probe.js";
export type { WebGpuBenchmarkConfig, WebGpuBenchmarkResult, WebGpuMatmulBenchmarkResult } from "../device-benchmark.js";
export type { MemoryEstimate, ModelReport } from "@alter/shared";

export interface DenseExecutionInfo {
  modelId: string;
  displayName: string;
  architecture: "alter-dense-safetensors-v1";
  layerCount: number;
  inputSize: number;
  outputSize: number;
  targetIndex: number;
  weightBytes: number;
}

export interface Gpt2CpuExecutionInfo {
  configuration: Gpt2CpuConfiguration;
  cpuMemoryBudgetBytes: number;
  estimatedPeakBytes: number;
  maximumPromptTokens: number;
  requiredWeightBytes: number;
  backend: "cpu-streamed-f32";
}

export interface ExperimentModelReference {
  modelId: string;
  displayName: string;
  architecture: string;
  input: number[];
  targetIndex: number;
  fixtureRevision?: "1.0";
  executionFingerprintSha256?: string;
  denseConfiguration?: DenseSafetensorsConfiguration;
}

export type BrowserWorkerRequest =
  | { id: string; type: "GET_CAPABILITIES" }
  | { id: string; type: "GET_RUNTIME_PROFILE" }
  | { id: string; type: "INSPECT_MODEL"; files: Blob[]; displayName?: string; configurationFile?: Blob; indexFile?: Blob; tokenizerFile?: Blob }
  | { id: string; type: "GET_TENSOR_STATS"; tensorName: string; maxElements?: number }
  | { id: string; type: "RUN_EXPERIMENT"; model: DenseNetworkModel; input: number[]; targetIndex: number; intervention: DenseIntervention }
  | { id: string; type: "RUN_INSPECTED_DENSE_MODEL"; intervention: DenseIntervention }
  | { id: string; type: "RUN_INSPECTED_GPT2_MODEL"; prompt: string; intervention: { layer: number; scale: number } }
  | { id: string; type: "RUN_DENSE_OPTIMIZATION"; request: DenseOptimizationRequest }
  | { id: string; type: "RUN_WEIGHT_DIFF"; base: BrowserCheckpointSelection; target: BrowserCheckpointSelection; options?: BrowserWeightAnalysisOptions }
  | { id: string; type: "RUN_CONFLICT_RADAR"; base: BrowserCheckpointSelection; modelA: BrowserCheckpointSelection; modelB: BrowserCheckpointSelection; options?: BrowserWeightAnalysisOptions }
  | { id: string; type: "CANCEL_EXPERIMENT"; targetRequestId: string }
  | { id: string; type: "UNLOAD_MODEL" }
  | { id: string; type: "DISPOSE" };

export type BrowserWorkerResponse =
  | { id: string; type: "READY" }
  | { id: string; type: "CAPABILITIES"; capabilities: GpuCapabilities | { available: false; reason: string } }
  | {
    id: string;
    type: "RUNTIME_PROFILE";
    capabilities: GpuCapabilities | { available: false; reason: string };
    probe: BrowserDeviceProbe;
    benchmark: WebGpuBenchmarkResult | null;
    benchmarkReason?: string;
  }
  | { id: string; type: "MODEL_LOADED"; manifest: ModelManifest; denseExecution: { available: true; info: DenseExecutionInfo } | { available: false; reason: string }; gpt2Execution: { available: true; info: Gpt2CpuExecutionInfo } | { available: false; reason: string }; modelReport?: ModelReport; memoryEstimate?: MemoryEstimate | null; metadataWarning?: string }
  | { id: string; type: "MODEL_METADATA_ONLY"; modelReport: ModelReport; memoryEstimate: MemoryEstimate | null; memoryEstimateWarning?: string; reason: string }
  | { id: string; type: "TENSOR_STATS"; tensorName: string; statistics: TensorStatistics }
  | { id: string; type: "PROGRESS"; completedSteps?: number; totalSteps?: number; phase: string }
  | { id: string; type: "RESULT"; result: DenseExperimentResult; model?: ExperimentModelReference }
  | { id: string; type: "DENSE_OPTIMIZATION_RESULT"; result: DenseOptimizationResult }
  | { id: string; type: "GPT2_COMPARISON_RESULT"; result: Gpt2CpuComparison }
  | { id: string; type: "WEIGHT_DIFF_REPORT"; report: WeightDiffReport }
  | { id: string; type: "CONFLICT_RADAR_REPORT"; report: ConflictRadarReport }
  | { id: string; type: "ERROR"; code: string; message: string }
  | { id: string; type: "CANCELLED" }
  | { id: string; type: "DISPOSED" };

export function validateBrowserWorkerRequest(value: unknown): value is BrowserWorkerRequest {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const request = value as Record<string, unknown>;
  if (typeof request.id !== "string" || request.id.length < 1 || request.id.length > 128) return false;
  switch (request.type) {
    case "GET_CAPABILITIES": case "GET_RUNTIME_PROFILE": case "UNLOAD_MODEL": case "DISPOSE": return true;
    case "CANCEL_EXPERIMENT": return typeof request.targetRequestId === "string" && request.targetRequestId.length > 0 && request.targetRequestId.length <= 128;
    case "INSPECT_MODEL": return Array.isArray(request.files) && request.files.length > 0 && request.files.every((file) => file instanceof Blob)
      && (request.displayName === undefined || typeof request.displayName === "string")
      && (request.configurationFile === undefined || request.configurationFile instanceof Blob)
      && (request.indexFile === undefined || request.indexFile instanceof Blob)
      && (request.tokenizerFile === undefined || request.tokenizerFile instanceof Blob)
      && (request.indexFile === undefined || request.configurationFile instanceof Blob)
      && !("additionalFileBytes" in request);
    case "GET_TENSOR_STATS": return typeof request.tensorName === "string" && request.tensorName.length > 0
      && (request.maxElements === undefined || (Number.isSafeInteger(request.maxElements) && Number(request.maxElements) > 0 && Number(request.maxElements) <= 32_768));
    case "RUN_EXPERIMENT":
      return Boolean(request.model && typeof request.model === "object")
        && Array.isArray(request.input) && request.input.every((entry) => typeof entry === "number" && Number.isFinite(entry))
        && Number.isSafeInteger(request.targetIndex)
        && validIntervention(request.intervention);
    case "RUN_INSPECTED_DENSE_MODEL": return validIntervention(request.intervention);
    case "RUN_INSPECTED_GPT2_MODEL": return typeof request.prompt === "string" && request.prompt.length <= 4_096
      && Boolean(request.intervention && typeof request.intervention === "object" && !Array.isArray(request.intervention)
        && Number.isSafeInteger((request.intervention as Record<string, unknown>).layer)
        && Number((request.intervention as Record<string, unknown>).layer) >= 0
        && typeof (request.intervention as Record<string, unknown>).scale === "number"
        && Number.isFinite((request.intervention as Record<string, unknown>).scale)
        && Number((request.intervention as Record<string, unknown>).scale) >= 0
        && Number((request.intervention as Record<string, unknown>).scale) <= 2);
    case "RUN_DENSE_OPTIMIZATION": return Boolean(request.request && typeof request.request === "object" && !Array.isArray(request.request)
      && (request.request as Record<string, unknown>).schemaVersion === "1.0"
      && typeof (request.request as Record<string, unknown>).optimizationId === "string");
    case "RUN_WEIGHT_DIFF": return validCheckpointSelection(request.base) && validCheckpointSelection(request.target) && validAnalysisOptions(request.options);
    case "RUN_CONFLICT_RADAR": return validCheckpointSelection(request.base) && validCheckpointSelection(request.modelA) && validCheckpointSelection(request.modelB) && validAnalysisOptions(request.options);
    default: return false;
  }
}

function validCheckpointSelection(value: unknown): value is BrowserCheckpointSelection {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const selection = value as Record<string, unknown>;
  const files = selection.files;
  return (files === undefined || (Array.isArray(files) && files.length > 0 && files.length <= 64 && files.every((file) => file instanceof Blob)))
    && (selection.configurationFile === undefined || selection.configurationFile instanceof Blob)
    && (selection.indexFile === undefined || selection.indexFile instanceof Blob)
    && (selection.url === undefined || (typeof selection.url === "string" && selection.url.length <= 2048))
    && (selection.configurationUrl === undefined || (typeof selection.configurationUrl === "string" && selection.configurationUrl.length <= 2048))
    && (selection.indexUrl === undefined || (typeof selection.indexUrl === "string" && selection.indexUrl.length <= 2048))
    && (selection.label === undefined || (typeof selection.label === "string" && selection.label.length <= 120))
    && ((Array.isArray(files) && files.length > 0) !== (typeof selection.url === "string" && selection.url.length > 0));
}

function validAnalysisOptions(value: unknown): value is BrowserWeightAnalysisOptions | undefined {
  if (value === undefined) return true;
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const options = value as Record<string, unknown>;
  return (options.layers === undefined || (Array.isArray(options.layers) && options.layers.length <= 128 && options.layers.every((layer) => Number.isSafeInteger(layer) && Number(layer) >= 0)))
    && (options.components === undefined || (Array.isArray(options.components) && options.components.length <= 13 && options.components.every((component) => typeof component === "string")))
    && (options.tensorPatterns === undefined || (Array.isArray(options.tensorPatterns) && options.tensorPatterns.length <= 50 && options.tensorPatterns.every((pattern) => typeof pattern === "string" && pattern.length <= 256)))
    && (options.includeHeads === undefined || typeof options.includeHeads === "boolean")
    && (options.noiseFloor === undefined || (typeof options.noiseFloor === "number" && Number.isFinite(options.noiseFloor) && options.noiseFloor > 0 && options.noiseFloor <= 1))
    && (options.maxRemoteBytes === undefined || (Number.isSafeInteger(options.maxRemoteBytes) && Number(options.maxRemoteBytes) > 0 && Number(options.maxRemoteBytes) <= 3_000_000_000));
}

function validIntervention(value: unknown): value is DenseIntervention {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const intervention = value as Record<string, unknown>;
  return intervention.kind === "activation_scale"
    && Number.isSafeInteger(intervention.layer)
    && Number(intervention.layer) >= 0
    && typeof intervention.scale === "number"
    && Number.isFinite(intervention.scale)
    && Math.abs(intervention.scale) <= 10;
}
