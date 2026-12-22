import type { DenseIntervention, DenseNetworkModel, DenseExperimentResult, GpuCapabilities } from "../webgpu.js";
import type { BrowserDeviceProbe } from "../device-probe.js";
import type { WebGpuBenchmarkResult } from "../device-benchmark.js";
import type { MemoryEstimate, ModelManifest, ModelReport } from "@alter/shared";
import type { TensorStatistics } from "../safetensors.js";
import type { DenseSafetensorsConfiguration } from "../dense-safetensors.js";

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
  | { id: string; type: "INSPECT_MODEL"; files: Blob[]; displayName?: string; configurationFile?: Blob; indexFile?: Blob }
  | { id: string; type: "GET_TENSOR_STATS"; tensorName: string; maxElements?: number }
  | { id: string; type: "RUN_EXPERIMENT"; model: DenseNetworkModel; input: number[]; targetIndex: number; intervention: DenseIntervention }
  | { id: string; type: "RUN_INSPECTED_DENSE_MODEL"; intervention: DenseIntervention }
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
  | { id: string; type: "MODEL_LOADED"; manifest: ModelManifest; denseExecution: { available: true; info: DenseExecutionInfo } | { available: false; reason: string }; modelReport?: ModelReport; memoryEstimate?: MemoryEstimate | null; metadataWarning?: string }
  | { id: string; type: "MODEL_METADATA_ONLY"; modelReport: ModelReport; memoryEstimate: MemoryEstimate | null; memoryEstimateWarning?: string; reason: string }
  | { id: string; type: "TENSOR_STATS"; tensorName: string; statistics: TensorStatistics }
  | { id: string; type: "PROGRESS"; completedSteps?: number; totalSteps?: number; phase: string }
  | { id: string; type: "RESULT"; result: DenseExperimentResult; model?: ExperimentModelReference }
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
    default: return false;
  }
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
