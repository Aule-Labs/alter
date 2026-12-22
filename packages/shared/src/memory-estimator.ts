import type { CanonicalHookName, HookRequest, MemoryEstimate, MemoryEstimateInput, MemoryTermEstimate, ModelTensorStorage } from "./model-spec.js";
import { MODEL_SPEC_SCHEMA_VERSION } from "./model-spec.js";

const DTYPE_BYTES: Readonly<Record<string, number>> = {
  BOOL: 1, U8: 1, I8: 1, U4: 0.5, I4: 0.5,
  F16: 2, BF16: 2, I16: 2, U16: 2,
  F32: 4, I32: 4, U32: 4,
  F64: 8, I64: 8, U64: 8,
};

function multiplySafe(values: readonly number[], label: string): number {
  let result = 1;
  for (const value of values) {
    if (!Number.isSafeInteger(value) || value < 0 || (value !== 0 && result > Number.MAX_SAFE_INTEGER / value)) {
      throw new RangeError(`${label} exceeds safe integer arithmetic.`);
    }
    result *= value;
  }
  return result;
}

function tensorBytes(tensor: ModelTensorStorage): { bytes: number | null; confidence: "exact" | "estimate" | "unknown" } {
  if (tensor.byteLength !== undefined) {
    if (!Number.isSafeInteger(tensor.byteLength) || tensor.byteLength < 0) throw new TypeError(`Tensor ${tensor.name} byteLength must be a non-negative safe integer.`);
    return { bytes: tensor.byteLength, confidence: "exact" };
  }
  const size = DTYPE_BYTES[tensor.dtype.toUpperCase()];
  if (size === undefined) return { bytes: null, confidence: "unknown" };
  return { bytes: Math.ceil(multiplySafe(tensor.shape, `Tensor ${tensor.name} shape`) * size), confidence: "exact" };
}

function checkTensor(tensor: ModelTensorStorage): void {
  if (!tensor.name || !tensor.dtype || !Array.isArray(tensor.shape)) throw new TypeError("Each model tensor needs a name, dtype, and shape.");
  if (tensor.shape.some((size) => !Number.isSafeInteger(size) || size <= 0)) throw new TypeError(`Tensor ${tensor.name} shape dimensions must be positive safe integers.`);
}

function checkRequest(contextLength: number, batchSize: number, overheadMultiplier: number): void {
  if (!Number.isSafeInteger(contextLength) || contextLength <= 0) throw new TypeError("contextLength must be a positive safe integer.");
  if (!Number.isSafeInteger(batchSize) || batchSize <= 0) throw new TypeError("batchSize must be a positive safe integer.");
  if (!Number.isFinite(overheadMultiplier) || overheadMultiplier < 1 || overheadMultiplier > 4) throw new TypeError("overheadMultiplier must be between 1 and 4.");
}

function addEstimate(current: number, next: number, label: string): number {
  if (!Number.isSafeInteger(next) || next < 0 || current > Number.MAX_SAFE_INTEGER - next) throw new RangeError(`${label} exceeds safe integer arithmetic.`);
  return current + next;
}

function confidenceOf(values: Array<"exact" | "estimate" | "unknown">): "exact" | "estimate" | "unknown" {
  if (values.includes("unknown")) return "unknown";
  return values.includes("estimate") ? "estimate" : "exact";
}

function estimateWeights(tensors: readonly ModelTensorStorage[]): MemoryTermEstimate {
  if (tensors.length === 0) return { bytes: null, confidence: "unknown", assumptions: ["No tensor descriptors were supplied."] };
  const names = new Map(tensors.map((tensor) => [tensor.name, tensor]));
  let bytes = 0;
  let confidence: Array<"exact" | "estimate" | "unknown"> = [];
  const assumptions: string[] = [];
  for (const tensor of tensors) {
    checkTensor(tensor);
    if (tensor.tiedTo) {
      const target = names.get(tensor.tiedTo);
      if (target && target.dtype === tensor.dtype && JSON.stringify(target.shape) === JSON.stringify(tensor.shape)) {
        continue;
      }
      assumptions.push(`Could not apply tied-weight alias for ${tensor.name}; counted it separately.`);
    }
    const estimate = tensorBytes(tensor);
    confidence.push(estimate.confidence);
    if (estimate.bytes === null) continue;
    bytes = addEstimate(bytes, estimate.bytes, "Weight storage estimate");
  }
  if (confidence.length === 0) confidence = ["unknown"];
  const resultConfidence = confidenceOf(confidence);
  return {
    bytes: resultConfidence === "unknown" ? null : bytes,
    confidence: resultConfidence,
    assumptions,
  };
}

function estimateKvCache(input: MemoryEstimateInput, batchSize: number): MemoryTermEstimate {
  const { numLayers, numKvHeads, headDim } = input.spec;
  const dtype = input.kvCacheDType ?? input.spec.tensorDTypes.kvCache ?? input.spec.tensorDTypes.default;
  if (!numLayers || !numKvHeads || !headDim || !dtype) {
    return { bytes: null, confidence: "unknown", assumptions: ["Layer count, KV head count, head dimension, or KV cache dtype is unknown."] };
  }
  const bytesPerValue = DTYPE_BYTES[dtype.toUpperCase()];
  if (bytesPerValue === undefined) return { bytes: null, confidence: "unknown", assumptions: [`KV cache dtype ${dtype} has no known storage width.`] };
  const bytes = multiplySafe([2, numLayers, numKvHeads, headDim, input.contextLength, batchSize], "KV cache element count") * bytesPerValue;
  if (!Number.isSafeInteger(bytes)) throw new RangeError("KV cache estimate exceeds safe integer arithmetic.");
  return { bytes, confidence: "estimate", assumptions: [`Uses ${numKvHeads} KV heads and ${dtype} KV values.`] };
}

function layerCountFor(hook: HookRequest, input: MemoryEstimateInput): number | null {
  if (hook.layerCount !== undefined) {
    if (!Number.isSafeInteger(hook.layerCount) || hook.layerCount <= 0) throw new TypeError(`Hook ${hook.name} layerCount must be a positive safe integer.`);
    return hook.layerCount;
  }
  return input.spec.numLayers;
}

function hookElementCount(name: CanonicalHookName, input: MemoryEstimateInput, batchSize: number): number | null {
  const { hiddenSize, numAttentionHeads, vocabSize } = input.spec;
  const seq = input.contextLength;
  switch (name) {
    case "embed":
    case "ln_final": return hiddenSize ? multiplySafe([batchSize, seq, hiddenSize], `Hook ${name}`) : null;
    case "logits": return hiddenSize && vocabSize ? multiplySafe([batchSize, seq, vocabSize], `Hook ${name}`) : null;
    case "attn_pattern": return numAttentionHeads ? multiplySafe([batchSize, numAttentionHeads, seq, seq], `Hook ${name}`) : null;
    default: return hiddenSize ? multiplySafe([batchSize, seq, hiddenSize], `Hook ${name}`) : null;
  }
}

function estimateHooks(input: MemoryEstimateInput, batchSize: number, activationDType: string): MemoryTermEstimate {
  const requests = input.hooks ?? [];
  if (requests.length === 0) return { bytes: 0, confidence: "exact", assumptions: ["No activation hooks requested."] };
  const bytesPerValue = DTYPE_BYTES[activationDType.toUpperCase()];
  if (bytesPerValue === undefined) return { bytes: null, confidence: "unknown", assumptions: [`Hook capture dtype ${activationDType} has unknown storage width.`] };
  let bytes = 0;
  const assumptions: string[] = [];
  const seen = new Set<string>();
  for (const request of requests) {
    const key = `${request.name}:${request.layerCount ?? "all"}`;
    if (seen.has(key)) continue;
    seen.add(key);
    let elements = hookElementCount(request.name, input, batchSize);
    if (elements === null) return { bytes: null, confidence: "unknown", assumptions: [`Dimensions required for hook ${request.name} are unknown.`] };
    const definition = input.spec.numLayers;
    const isLayerHook = !["embed", "ln_final", "logits"].includes(request.name);
    if (isLayerHook) {
      const layers = layerCountFor(request, input);
      if (!layers || (definition && layers > definition)) return { bytes: null, confidence: "unknown", assumptions: [`Layer count required for hook ${request.name} is unknown or invalid.`] };
      elements = multiplySafe([elements, layers], `Hook ${request.name} layer storage`);
    }
    bytes = addEstimate(bytes, Math.ceil(elements * bytesPerValue), "Hook storage estimate");
    assumptions.push(`${request.name} stores ${isLayerHook ? (request.layerCount ?? definition) : 1} capture${isLayerHook && (request.layerCount ?? definition) !== 1 ? "s" : ""} at ${activationDType}.`);
  }
  return { bytes, confidence: "estimate", assumptions };
}

export function estimateModelMemory(input: MemoryEstimateInput): MemoryEstimate {
  const batchSize = input.batchSize ?? 1;
  const overheadMultiplier = input.overheadMultiplier ?? 1.2;
  checkRequest(input.contextLength, batchSize, overheadMultiplier);
  input.tensors.forEach(checkTensor);
  const activationDType = input.activationDType ?? "F32";
  const elementBytes = DTYPE_BYTES[activationDType.toUpperCase()];
  let activations: MemoryTermEstimate;
  if (!input.spec.hiddenSize || !input.spec.intermediateSize || !input.spec.numAttentionHeads || elementBytes === undefined) {
    activations = { bytes: null, confidence: "unknown", assumptions: ["Hidden size, MLP size, attention heads, or activation dtype is unknown."] };
  } else {
    const seq = input.contextLength;
    const qkvAndResidualWidth = multiplySafe([5, input.spec.hiddenSize], "Activation hidden workspace");
    const tokenWidth = addEstimate(qkvAndResidualWidth, input.spec.intermediateSize, "Activation token workspace");
    const sequenceElements = multiplySafe([seq, tokenWidth], "Activation sequence workspace");
    const attentionElements = multiplySafe([input.spec.numAttentionHeads, seq, seq], "Activation attention workspace");
    const elements = multiplySafe([batchSize, addEstimate(sequenceElements, attentionElements, "Activation workspace")], "Activation batch workspace");
    const bytes = Math.ceil(elements * elementBytes);
    if (!Number.isSafeInteger(bytes)) throw new RangeError("Activation estimate exceeds safe integer arithmetic.");
    activations = { bytes, confidence: "estimate", assumptions: ["Estimates one layer's residual, Q/K/V, MLP intermediate, and dense attention-score workspace at the selected context; implementation-specific workspace may differ."] };
  }
  const weights = estimateWeights(input.tensors);
  const kvCache = estimateKvCache(input, batchSize);
  const hooks = estimateHooks(input, batchSize, activationDType);
  const baseTerms = { weights, kvCache, activations, hooks };
  const unknownBaseTerms = Object.values(baseTerms).filter((value) => value.bytes === null).length;
  let overhead: MemoryTermEstimate;
  if (unknownBaseTerms > 0) {
    overhead = { bytes: null, confidence: "unknown", assumptions: ["Overhead bytes are unknown until every base memory term is known."] };
  } else {
    const baseBytes = Object.values(baseTerms).reduce((total, value) => addEstimate(total, value.bytes!, "Base memory estimate"), 0);
    const rawOverhead = baseBytes * (overheadMultiplier - 1);
    if (!Number.isFinite(rawOverhead) || rawOverhead > Number.MAX_SAFE_INTEGER) throw new RangeError("Memory overhead estimate exceeds safe integer arithmetic.");
    overhead = { bytes: Math.ceil(rawOverhead), confidence: "estimate", assumptions: [`Adds ${Math.ceil(rawOverhead)} bytes using multiplier ${overheadMultiplier}.`] };
  }
  const terms = { ...baseTerms, overhead };
  const unknownTerms = Object.entries(terms).filter(([, value]) => value.bytes === null).map(([name]) => name);
  let totalBytes: number | null = null;
  if (unknownTerms.length === 0) {
    totalBytes = Object.values(terms).reduce((total, value) => addEstimate(total, value.bytes!, "Total memory estimate"), 0);
  }
  return {
    schemaVersion: MODEL_SPEC_SCHEMA_VERSION,
    ...terms,
    overheadMultiplier,
    totalBytes,
    assumptions: [`Overhead multiplier ${overheadMultiplier} is a heuristic, not a device guarantee.`, "Memory is estimated for the requested batch and context; allocator, runtime, and driver allocations can differ."],
    unknownTerms,
  };
}
