export type RuntimeValueSource = "measured" | "reported" | "default" | "unknown";
export type RuntimeBackend = "webgpu" | "cpu" | "cuda" | "mps" | "mlx";

export interface RuntimeValue<T> {
  value: T | null;
  source: RuntimeValueSource;
  note?: string;
}

export interface RuntimeCandidate {
  backend: RuntimeBackend;
  available: RuntimeValue<boolean>;
  supportsModel: RuntimeValue<boolean>;
  usableMemoryBytes: RuntimeValue<number>;
  maxBufferBytes: RuntimeValue<number>;
  largestRequiredBufferBytes: number | null;
  supportsTiling: boolean;
}

export interface RuntimeDemand {
  fixedBytes: number;
  requestedContextTokens: number;
  kvBytesPerToken: number;
  /** Total memory at the requested context, including KV cache and overhead. */
  quantizedAlternatives?: Array<{ name: string; estimatedBytes: number }>;
}

export type RuntimeVerdictCode =
  | "runs_in_browser"
  | "needs_native"
  | "needs_smaller_context"
  | "needs_quantization"
  | "does_not_fit"
  | "unknown_device"
  | "metadata_only";

export interface RuntimeVerdict {
  code: RuntimeVerdictCode;
  backend: RuntimeBackend | null;
  estimatedBytes: number | null;
  availableBytes: number | null;
  maxContextTokens: number | null;
  suggestedQuantization: string | null;
  reason: string;
  sources: RuntimeValueSource[];
}

function finiteNonNegative(value: number | null): value is number {
  return value !== null && Number.isSafeInteger(value) && value >= 0;
}

function estimateAtContext(demand: RuntimeDemand, contextTokens: number): number {
  return demand.fixedBytes + demand.kvBytesPerToken * contextTokens;
}

function bufferFits(candidate: RuntimeCandidate): boolean {
  return candidate.supportsTiling || candidate.largestRequiredBufferBytes === null
    || (finiteNonNegative(candidate.maxBufferBytes.value) && candidate.largestRequiredBufferBytes <= candidate.maxBufferBytes.value);
}

function usableEstimate(demand: RuntimeDemand, contextTokens: number): number | null {
  const estimate = estimateAtContext(demand, contextTokens);
  return Number.isSafeInteger(estimate) && estimate >= 0 ? estimate : null;
}

function verdict(
  code: RuntimeVerdictCode,
  candidate: RuntimeCandidate | null,
  demand: RuntimeDemand,
  details: { estimatedBytes?: number | null; availableBytes?: number | null; maxContextTokens?: number | null; suggestedQuantization?: string | null; reason: string },
): RuntimeVerdict {
  return {
    code,
    backend: candidate?.backend ?? null,
    estimatedBytes: details.estimatedBytes ?? null,
    availableBytes: details.availableBytes ?? null,
    maxContextTokens: details.maxContextTokens ?? null,
    suggestedQuantization: details.suggestedQuantization ?? null,
    reason: details.reason,
    sources: candidate ? [candidate.available.source, candidate.supportsModel.source, candidate.usableMemoryBytes.source, candidate.maxBufferBytes.source] : ["unknown"],
  };
}

/**
 * Selects a runnable path only when both model support and the runtime budget are known.
 * `fixedBytes` includes weights, activations, requested hooks, and configured overhead;
 * KV cache is added per requested context token.
 */
export function decideRuntimeVerdict(demand: RuntimeDemand, candidates: readonly RuntimeCandidate[]): RuntimeVerdict {
  if (!finiteNonNegative(demand.fixedBytes) || !Number.isSafeInteger(demand.requestedContextTokens) || demand.requestedContextTokens < 1
    || !finiteNonNegative(demand.kvBytesPerToken)) {
    return verdict("unknown_device", null, demand, { reason: "The model memory estimate is incomplete or invalid." });
  }

  const browser = candidates.find((candidate) => candidate.backend === "webgpu");
  const ordered = [browser, ...candidates.filter((candidate) => candidate.backend !== "webgpu")]
    .filter((candidate): candidate is RuntimeCandidate => candidate !== undefined);
  const supported = ordered.filter((candidate) => candidate.available.value === true && candidate.supportsModel.value === true);
  const explicitlyUnsupported = ordered.length > 0 && ordered.every((candidate) => candidate.available.value === true && candidate.supportsModel.value === false);
  if (explicitlyUnsupported) {
    return verdict("metadata_only", null, demand, { reason: "The model can be inspected, but no available execution adapter supports its architecture." });
  }

  for (const candidate of supported) {
    const capacity = candidate.usableMemoryBytes.value;
    if (!finiteNonNegative(capacity)) continue;
    const required = usableEstimate(demand, demand.requestedContextTokens);
    if (required === null) return verdict("unknown_device", null, demand, { reason: "The estimated memory exceeds the range Alter can represent safely." });
    if (required <= capacity && bufferFits(candidate)) {
      return verdict(candidate.backend === "webgpu" ? "runs_in_browser" : "needs_native", candidate, demand, {
        estimatedBytes: required,
        availableBytes: capacity,
        reason: `${candidate.backend} is available, the model adapter is enabled, and the estimated ${required} bytes fit within the ${capacity}-byte usable budget (${candidate.usableMemoryBytes.source}).`,
      });
    }
  }

  for (const candidate of supported) {
    const capacity = candidate.usableMemoryBytes.value;
    if (!finiteNonNegative(capacity) || demand.kvBytesPerToken <= 0) continue;
    const fitsBuffers = bufferFits(candidate);
    const maxContext = Math.floor((capacity - demand.fixedBytes) / demand.kvBytesPerToken);
    if (fitsBuffers && maxContext >= 1 && maxContext < demand.requestedContextTokens) {
      const estimate = usableEstimate(demand, maxContext);
      if (estimate === null) continue;
      return verdict("needs_smaller_context", candidate, demand, {
        estimatedBytes: estimate,
        availableBytes: capacity,
        maxContextTokens: maxContext,
        reason: `The current estimate exceeds the ${capacity}-byte budget (${candidate.usableMemoryBytes.source}); the largest estimated context is ${maxContext} tokens.`,
      });
    }
  }

  for (const candidate of supported) {
    const capacity = candidate.usableMemoryBytes.value;
    if (!finiteNonNegative(capacity) || !bufferFits(candidate)) continue;
    const alternative = demand.quantizedAlternatives?.find((item) => finiteNonNegative(item.estimatedBytes) && item.estimatedBytes <= capacity);
    if (alternative) {
      return verdict("needs_quantization", candidate, demand, {
        estimatedBytes: alternative.estimatedBytes,
        availableBytes: capacity,
        suggestedQuantization: alternative.name,
        reason: `${alternative.name} is estimated to fit the ${capacity}-byte budget (${candidate.usableMemoryBytes.source}), but this result is a sizing suggestion and does not mean that quantized execution is implemented.`,
      });
    }
  }

  if (supported.some((candidate) => !finiteNonNegative(candidate.usableMemoryBytes.value)
    || (candidate.largestRequiredBufferBytes !== null && !candidate.supportsTiling && !finiteNonNegative(candidate.maxBufferBytes.value)))) {
    return verdict("unknown_device", null, demand, { estimatedBytes: estimateAtContext(demand, demand.requestedContextTokens), reason: "A required device-memory or buffer limit is unknown, so Alter cannot give a fit verdict." });
  }
  if (supported.length > 0) {
    const best = supported
      .filter((candidate) => finiteNonNegative(candidate.usableMemoryBytes.value))
      .sort((a, b) => (b.usableMemoryBytes.value ?? -1) - (a.usableMemoryBytes.value ?? -1))[0] ?? supported[0]!;
    const constraints = supported.map((candidate) => {
      const capacity = candidate.usableMemoryBytes.value;
      const required = usableEstimate(demand, demand.requestedContextTokens);
      const bufferLimit = candidate.maxBufferBytes.value;
      const bufferReason = !candidate.supportsTiling && candidate.largestRequiredBufferBytes !== null && finiteNonNegative(bufferLimit)
        && candidate.largestRequiredBufferBytes > bufferLimit
        ? `; largest buffer ${candidate.largestRequiredBufferBytes} exceeds per-buffer limit ${bufferLimit} (${candidate.maxBufferBytes.source})`
        : "";
      return `${candidate.backend}: ${required ?? "unknown"} estimated bytes vs ${capacity ?? "unknown"} budget bytes (${candidate.usableMemoryBytes.source})${bufferReason}`;
    }).join("; ");
    return verdict("does_not_fit", best, demand, {
      estimatedBytes: usableEstimate(demand, demand.requestedContextTokens),
      availableBytes: finiteNonNegative(best.usableMemoryBytes.value) ? best.usableMemoryBytes.value : null,
      reason: `The model does not fit the requested context on the supported backends: ${constraints}.`,
    });
  }

  return verdict("unknown_device", null, demand, { reason: "No available backend has a known capability and budget for this model." });
}
