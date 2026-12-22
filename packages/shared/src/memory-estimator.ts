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
  if (typeof tensor.name !== "string" || tensor.name.length === 0 || typeof tensor.dtype !== "string" || tensor.dtype.length === 0 || !Array.isArray(tensor.shape)) {
    throw new TypeError("Each model tensor needs a name, dtype, and shape.");
  }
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

function confidenceOf(values: Array<"exact" | "estimate" | "unknown">, hasUnresolvedAssumption = false): "exact" | "estimate" | "unknown" {
  if (values.includes("unknown")) return "unknown";
  return values.includes("estimate") || hasUnresolvedAssumption ? "estimate" : "exact";
}

function validateAliasGraph(tensors: readonly ModelTensorStorage[], names: ReadonlyMap<string, ModelTensorStorage>): void {
  for (const tensor of tensors) {
    if (!Object.hasOwn(tensor, "tiedTo")) continue;
    const target = (tensor as { tiedTo?: unknown }).tiedTo;
    if (typeof target !== "string" || target.length === 0) throw new TypeError(`Tensor ${tensor.name} tiedTo must name a tensor.`);
    if (target === tensor.name) throw new TypeError(`Tensor ${tensor.name} cannot alias itself.`);
  }

  const state = new Map<string, "visiting" | "done">();
  for (const start of names.keys()) {
    let current: string | undefined = start;
    const path: string[] = [];
    while (current !== undefined) {
      const currentState = state.get(current);
      if (currentState === "visiting") throw new TypeError("Tied-weight alias graph contains a cycle.");
      if (currentState === "done") break;
      state.set(current, "visiting");
      path.push(current);
      const tensor = names.get(current);
      const target = tensor && Object.hasOwn(tensor, "tiedTo") ? (tensor as { tiedTo?: unknown }).tiedTo : undefined;
      current = typeof target === "string" && names.has(target) ? target : undefined;
    }
    for (const name of path) state.set(name, "done");
  }
}

function expectedTiedEmbeddingNames(spec: MemoryEstimateInput["spec"]): readonly [string, string] | null {
  if (spec.tiedEmbeddings !== true) return null;
  switch (spec.familyId) {
    case "gpt2": return ["transformer.wte.weight", "lm_head.weight"];
    case "gpt_neox":
    case "pythia": return ["gpt_neox.embed_in.weight", "embed_out.weight"];
    case "llama":
    case "mistral":
    case "qwen2": return ["model.embed_tokens.weight", "lm_head.weight"];
    default: return null;
  }
}

function aliasPathReaches(start: string, target: string, names: ReadonlyMap<string, ModelTensorStorage>): boolean {
  let current: string | undefined = start;
  while (current !== undefined && names.has(current)) {
    if (current === target) return true;
    const tensor = names.get(current);
    const next = tensor && Object.hasOwn(tensor, "tiedTo") ? (tensor as { tiedTo?: unknown }).tiedTo : undefined;
    current = typeof next === "string" && names.has(next) ? next : undefined;
  }
  return false;
}

function estimateWeights(tensors: readonly ModelTensorStorage[], spec: MemoryEstimateInput["spec"]): MemoryTermEstimate {
  const assumptions: string[] = [];
  if (tensors.length === 0) {
    if (spec.tiedEmbeddings === true) assumptions.push("The model declares tied embeddings, but named embedding and output tensors were unavailable; no alias bytes were subtracted.");
    return { bytes: null, confidence: "unknown", assumptions: ["No tensor descriptors were supplied.", ...assumptions] };
  }
  const names = new Map<string, ModelTensorStorage>();
  for (const tensor of tensors) {
    checkTensor(tensor);
    if (names.has(tensor.name)) throw new TypeError(`Tensor name ${tensor.name} must be unique for memory estimation.`);
    names.set(tensor.name, tensor);
  }
  validateAliasGraph(tensors, names);

  let bytes = 0;
  let confidence: Array<"exact" | "estimate" | "unknown"> = [];
  let inferredOutputName: string | null = null;
  const pair = expectedTiedEmbeddingNames(spec);
  if (pair) {
    const [inputName, outputName] = pair;
    const input = names.get(inputName);
    const output = names.get(outputName);
    const shapeAndDTypeMatch = input && output && input.dtype === output.dtype && JSON.stringify(input.shape) === JSON.stringify(output.shape);
    const outputAliasIsCompatible = output && (!Object.hasOwn(output, "tiedTo") || output.tiedTo === inputName);
    const inputAlreadyAliasesOutput = shapeAndDTypeMatch && aliasPathReaches(inputName, outputName, names);
    if (shapeAndDTypeMatch && outputAliasIsCompatible) {
      const outputExplicitlyAliasesInput = Object.hasOwn(output, "tiedTo") && output.tiedTo === inputName;
      if (!inputAlreadyAliasesOutput && !outputExplicitlyAliasesInput) {
        inferredOutputName = outputName;
        assumptions.push(`Weight bytes assume config tie_word_embeddings is honored as a parameter alias between ${inputName} and ${outputName}; metadata cannot verify resident parameter aliasing.`);
      }
    } else {
      assumptions.push(`The model declares tied embeddings, but ${inputName} and ${outputName} were not both present with matching shape and dtype; counted available tensor bytes separately.`);
    }
  } else if (spec.tiedEmbeddings === true) {
    assumptions.push(`The model declares tied embeddings, but no name pair is defined for family ${spec.familyId}; counted tensor bytes separately.`);
  }

  for (const tensor of tensors) {
    if (tensor.name === inferredOutputName) continue;
    if (Object.hasOwn(tensor, "tiedTo")) {
      const targetName = (tensor as { tiedTo?: unknown }).tiedTo;
      const target = typeof targetName === "string" ? names.get(targetName) : undefined;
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
  const resultConfidence = confidenceOf(confidence, assumptions.length > 0);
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
  const weights = estimateWeights(input.tensors, input.spec);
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
