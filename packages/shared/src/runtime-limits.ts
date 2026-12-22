import limitsJson from "./runtime-limits.v1.json" with { type: "json" };

export interface RuntimeLimitsV1 {
  schemaVersion: "1.0";
  maxHeaderBytes: number;
  maxTotalHeaderBytes: number;
  maxConfigJsonBytes: number;
  maxRequestBytes: number;
  maxOperationMs: number;
}

const LIMITS = limitsJson as RuntimeLimitsV1;

if (LIMITS.schemaVersion !== "1.0"
  || Object.values(LIMITS).some((value) => typeof value === "number" && (!Number.isSafeInteger(value) || value <= 0))
  || LIMITS.maxTotalHeaderBytes < LIMITS.maxHeaderBytes) {
  throw new TypeError("Shared runtime limits v1 are invalid.");
}

/** Versioned process, request, and parsing bounds shared by browser/native adapters. */
export const RUNTIME_LIMITS_V1: Readonly<RuntimeLimitsV1> = Object.freeze({ ...LIMITS });

export function loadRuntimeLimits(): RuntimeLimitsV1 {
  return { ...RUNTIME_LIMITS_V1 };
}
