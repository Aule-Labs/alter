import { AlterBrowserError } from "./errors.js";
import { RUNTIME_LIMITS_V1 } from "@alter/shared";

export const MAX_MODEL_BYTES = 3_000_000_000;
export const MAX_CONFIG_JSON_BYTES = RUNTIME_LIMITS_V1.maxConfigJsonBytes;
export const MAX_SAFETENSORS_HEADER_BYTES = RUNTIME_LIMITS_V1.maxHeaderBytes;
export const MAX_COMBINED_SAFETENSORS_HEADER_BYTES = RUNTIME_LIMITS_V1.maxTotalHeaderBytes;
export const MAX_SAFETENSORS_SHARDS = 64;
export const MAX_SAFETENSORS_TENSORS = 100_000;
export const MAX_TENSOR_DIMENSION = 2_147_483_647;
export const CONSERVATIVE_GPU_BUDGET_BYTES = 512 * 1024 * 1024;

export interface BrowserResourceProfile {
  maxModelBytes: number;
  maxCpuBytes: number;
  maxGpuBytes: number;
  maxContextTokens: number;
  maxBatchSize: number;
  maxCandidateComponents: number;
  maxEvaluationExamples: number;
  maxOperationMs: number;
  maxForwardPasses: number;
  maxConcurrentExperiments: number;
}

export const conservativeBrowserProfile: Readonly<BrowserResourceProfile> = Object.freeze({
  maxModelBytes: MAX_MODEL_BYTES,
  maxCpuBytes: 1 * 1024 * 1024 * 1024,
  maxGpuBytes: CONSERVATIVE_GPU_BUDGET_BYTES,
  maxContextTokens: 128,
  maxBatchSize: 1,
  maxCandidateComponents: 8,
  maxEvaluationExamples: 8,
  maxOperationMs: RUNTIME_LIMITS_V1.maxOperationMs,
  maxForwardPasses: 16,
  maxConcurrentExperiments: 1,
});

export function checkedProduct(values: readonly number[], label: string): number {
  let result = 1n;
  if (values.length === 0) return 1;
  for (const value of values) {
    if (!Number.isSafeInteger(value) || value <= 0 || value > MAX_TENSOR_DIMENSION) {
      throw new AlterBrowserError("TENSOR_INVALID", `${label} has an invalid dimension.`);
    }
    result *= BigInt(value);
    if (result > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new AlterBrowserError("TENSOR_INVALID", `${label} exceeds safe tensor-size arithmetic.`);
    }
  }
  return Number(result);
}

export function checkedByteLength(elementCount: number, bytesPerElement: number, label: string): number {
  if (!Number.isSafeInteger(elementCount) || elementCount <= 0 || !Number.isSafeInteger(bytesPerElement) || bytesPerElement <= 0) {
    throw new AlterBrowserError("TENSOR_INVALID", `${label} has an invalid byte length.`);
  }
  const bytes = BigInt(elementCount) * BigInt(bytesPerElement);
  if (bytes > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new AlterBrowserError("TENSOR_INVALID", `${label} exceeds safe byte-length arithmetic.`);
  }
  return Number(bytes);
}

export interface MemoryEstimateInput {
  modelBytes: number;
  hiddenSize?: number;
  layerCount?: number;
  contextTokens?: number;
  batchSize?: number;
}

export interface BrowserMemoryEstimate {
  modelBytes: number;
  estimatedGpuBytes: number;
  budgetBytes: number;
  withinBudget: boolean;
  assumptions: string[];
}

export function estimateBrowserMemory(
  input: MemoryEstimateInput,
  profile: BrowserResourceProfile = conservativeBrowserProfile,
): BrowserMemoryEstimate {
  const { modelBytes, hiddenSize = 768, layerCount = 12, contextTokens = 128, batchSize = 1 } = input;
  if (!Number.isSafeInteger(modelBytes) || modelBytes < 0) {
    throw new AlterBrowserError("MODEL_INVALID", "The model size is invalid.");
  }
  const dimensions = [hiddenSize, layerCount, contextTokens, batchSize];
  if (dimensions.some((value) => !Number.isSafeInteger(value) || value <= 0)) {
    throw new AlterBrowserError("MODEL_INVALID", "The model configuration has invalid dimensions.");
  }

  // A conservative multiplier accounts for decoded weights, runtime copies, activations,
  // readback buffers, and opaque backend overhead. Browser APIs cannot report free VRAM.
  const weightsWithCopies = BigInt(modelBytes) * 2n;
  const hiddenElements = BigInt(hiddenSize) * BigInt(contextTokens) * BigInt(batchSize);
  const layerActivations = hiddenElements * BigInt(layerCount) * 4n * 4n;
  const attention = BigInt(contextTokens) * BigInt(contextTokens) * BigInt(layerCount) * BigInt(batchSize) * 4n * 2n;
  const overhead = BigInt(Math.max(64 * 1024 * 1024, Math.floor(modelBytes * 0.25)));
  const total = weightsWithCopies + layerActivations + attention + overhead;
  const estimatedGpuBytes = total > BigInt(Number.MAX_SAFE_INTEGER) ? Number.MAX_SAFE_INTEGER : Number(total);
  return {
    modelBytes,
    estimatedGpuBytes,
    budgetBytes: profile.maxGpuBytes,
    withinBudget: estimatedGpuBytes <= profile.maxGpuBytes,
    assumptions: [
      "Includes one decoded weight copy, activations, attention temporaries, readback, and conservative backend overhead.",
      "This is an estimate; browsers do not expose total free GPU memory or every runtime allocation.",
    ],
  };
}
