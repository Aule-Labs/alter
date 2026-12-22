import limitsJson from "./runtime-limits.v1.json" with { type: "json" };

export interface RuntimeLimitsV1 {
  schemaVersion: "1.0";
  maxHeaderBytes: number;
  maxTotalHeaderBytes: number;
  maxConfigJsonBytes: number;
  maxRequestBytes: number;
  maxOperationMs: number;
  modelMetadata: {
    browser: { maxShards: number; maxTensors: number };
    native: { maxShards: number; maxTensors: number };
  };
}

const LIMITS = limitsJson as RuntimeLimitsV1;

if (LIMITS.schemaVersion !== "1.0"
  || Object.values(LIMITS).some((value) => typeof value === "number" && (!Number.isSafeInteger(value) || value <= 0))
  || LIMITS.maxTotalHeaderBytes < LIMITS.maxHeaderBytes
  || !isMetadataLimits(LIMITS.modelMetadata?.browser)
  || !isMetadataLimits(LIMITS.modelMetadata?.native)) {
  throw new TypeError("Shared runtime limits v1 are invalid.");
}

function isMetadataLimits(value: unknown): value is { maxShards: number; maxTensors: number } {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const candidate = value as Record<string, unknown>;
  return Object.keys(candidate).length === 2
    && Number.isSafeInteger(candidate.maxShards) && Number(candidate.maxShards) > 0
    && Number.isSafeInteger(candidate.maxTensors) && Number(candidate.maxTensors) > 0;
}

/** Versioned process, request, and backend-specific metadata bounds. */
export const RUNTIME_LIMITS_V1: Readonly<RuntimeLimitsV1> = Object.freeze({
  ...LIMITS,
  modelMetadata: Object.freeze({
    browser: Object.freeze({ ...LIMITS.modelMetadata.browser }),
    native: Object.freeze({ ...LIMITS.modelMetadata.native }),
  }),
});

export function loadRuntimeLimits(): RuntimeLimitsV1 {
  return {
    ...RUNTIME_LIMITS_V1,
    modelMetadata: {
      browser: { ...RUNTIME_LIMITS_V1.modelMetadata.browser },
      native: { ...RUNTIME_LIMITS_V1.modelMetadata.native },
    },
  };
}
