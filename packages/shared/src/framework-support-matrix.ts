import { ALTER_SCHEMA_VERSION, type FrameworkCapabilitySupport, type FrameworkSupportEntry, type FrameworkSupportMatrix, type FrameworkSupportResourceLimits } from "./types.js";
import type { ValidationIssue, ValidationResult } from "./validation.js";

export const FRAMEWORK_SUPPORT_MATRIX_SCHEMA_VERSION = ALTER_SCHEMA_VERSION;

const CAPABILITY_STATUSES = ["supported", "partial", "unsupported", "unverified"] as const;
const EVIDENCE_KINDS = ["automated-test", "manual-verification", "experiment", "build"] as const;
const EVIDENCE_OUTCOMES = ["passed", "failed", "not-run"] as const;
const RESOURCE_ENFORCEMENT = ["enforced", "estimated", "unknown"] as const;
const GPU_MEMORY_SCOPES = ["not-used", "application-accounted", "device-wide", "unknown"] as const;
const RESOURCE_KEYS = [
  "maxModelBytes", "maxCpuBytes", "maxGpuBytes", "maxContextTokens", "maxBatchSize", "maxCandidateComponents",
  "maxEvaluationExamples", "maxForwardPasses", "maxOperationMs", "maxConcurrentExperiments", "enforcement", "gpuMemoryScope",
] as const;
const TOKEN = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function sameJsonValue(left: unknown, right: unknown): boolean {
  if (left === right) return true;
  if (Array.isArray(left) || Array.isArray(right)) {
    return Array.isArray(left) && Array.isArray(right) && left.length === right.length && left.every((item, index) => sameJsonValue(item, right[index]));
  }
  if (isRecord(left) || isRecord(right)) {
    if (!isRecord(left) || !isRecord(right)) return false;
    const leftKeys = Object.keys(left).sort();
    const rightKeys = Object.keys(right).sort();
    return leftKeys.length === rightKeys.length && leftKeys.every((key, index) => key === rightKeys[index] && sameJsonValue(left[key], right[key]));
  }
  return false;
}

function add(errors: ValidationIssue[], path: string, message: string): void {
  errors.push({ path, message });
}

function propertiesAt(value: Record<string, unknown>, path: string, allowed: readonly string[], errors: ValidationIssue[]): void {
  const allowedSet = new Set(allowed);
  for (const key of Object.keys(value)) {
    if (!allowedSet.has(key)) add(errors, `${path}.${key}`, "is not an allowed property");
  }
}

function token(value: unknown, path: string, errors: ValidationIssue[], options: { nullable?: boolean; maxLength?: number } = {}): value is string | null {
  if (options.nullable && value === null) return true;
  if (typeof value !== "string" || value.length === 0 || value.length > (options.maxLength ?? 128) || !TOKEN.test(value)) {
    add(errors, path, "must be a path-free identifier using letters, digits, dots, underscores, or hyphens");
    return false;
  }
  return true;
}

function textArray(value: unknown, path: string, errors: ValidationIssue[]): value is string[] {
  if (!Array.isArray(value) || value.some((item) => typeof item !== "string" || item.trim() === "" || item.length > 2048)) {
    add(errors, path, "must be an array of non-empty strings no longer than 2048 characters");
    return false;
  }
  if (new Set(value).size !== value.length) add(errors, path, "must not contain duplicates");
  return true;
}

function validDateTime(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(Z|([+-])(\d{2}):(\d{2}))$/.exec(value);
  if (!match) return false;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4]);
  const minute = Number(match[5]);
  const second = Number(match[6]);
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if (year < 1 || month < 1 || month > 12 || day < 1 || day > days[month - 1] || hour > 23 || minute > 59 || second > 59) return false;
  if (match[8] !== "Z" && (Number(match[10]) > 23 || Number(match[11]) > 59)) return false;
  return Number.isFinite(Date.parse(value));
}

function validateEvidence(value: unknown, path: string, errors: ValidationIssue[]): value is FrameworkCapabilitySupport["evidence"][number] {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return false; }
  propertiesAt(value, path, ["kind", "referenceId", "outcome", "checkedAt"], errors);
  if (!EVIDENCE_KINDS.includes(value.kind as typeof EVIDENCE_KINDS[number])) add(errors, `${path}.kind`, `must be one of ${EVIDENCE_KINDS.join(", ")}`);
  token(value.referenceId, `${path}.referenceId`, errors, { maxLength: 128 });
  if (!EVIDENCE_OUTCOMES.includes(value.outcome as typeof EVIDENCE_OUTCOMES[number])) add(errors, `${path}.outcome`, `must be one of ${EVIDENCE_OUTCOMES.join(", ")}`);
  if (!validDateTime(value.checkedAt)) add(errors, `${path}.checkedAt`, "must be a valid ISO date-time with timezone");
  return true;
}

function validateCapability(value: unknown, path: string, errors: ValidationIssue[]): value is FrameworkCapabilitySupport {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return false; }
  propertiesAt(value, path, ["status", "evidence", "limitations"], errors);
  if (!CAPABILITY_STATUSES.includes(value.status as typeof CAPABILITY_STATUSES[number])) add(errors, `${path}.status`, `must be one of ${CAPABILITY_STATUSES.join(", ")}`);
  let passedEvidence = false;
  if (!Array.isArray(value.evidence) || value.evidence.length > 100) add(errors, `${path}.evidence`, "must be an array with at most 100 items");
  else {
    value.evidence.forEach((entry, index) => {
      validateEvidence(entry, `${path}.evidence[${index}]`, errors);
      if (isRecord(entry) && entry.outcome === "passed") passedEvidence = true;
    });
  }
  const validLimitations = textArray(value.limitations, `${path}.limitations`, errors);
  if ((value.status === "supported" || value.status === "partial") && !passedEvidence) {
    add(errors, `${path}.evidence`, `${value.status} status requires at least one passed evidence record`);
  }
  if (value.status === "partial" && validLimitations && Array.isArray(value.limitations) && value.limitations.length === 0) {
    add(errors, `${path}.limitations`, "partial status requires at least one limitation");
  }
  return true;
}

function validateResourceLimits(value: unknown, path: string, errors: ValidationIssue[]): value is FrameworkSupportResourceLimits {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return false; }
  propertiesAt(value, path, RESOURCE_KEYS, errors);
  const positiveKeys = ["maxModelBytes", "maxCpuBytes", "maxContextTokens", "maxBatchSize", "maxCandidateComponents", "maxEvaluationExamples", "maxForwardPasses", "maxOperationMs", "maxConcurrentExperiments"];
  for (const key of positiveKeys) {
    if (value[key] !== undefined && (!Number.isSafeInteger(value[key]) || Number(value[key]) < 1)) add(errors, `${path}.${key}`, "must be a positive safe integer when supplied");
  }
  if (value.maxGpuBytes !== undefined && (!Number.isSafeInteger(value.maxGpuBytes) || Number(value.maxGpuBytes) < 0)) add(errors, `${path}.maxGpuBytes`, "must be a non-negative safe integer when supplied");
  if (!RESOURCE_ENFORCEMENT.includes(value.enforcement as typeof RESOURCE_ENFORCEMENT[number])) add(errors, `${path}.enforcement`, `must be one of ${RESOURCE_ENFORCEMENT.join(", ")}`);
  if (!GPU_MEMORY_SCOPES.includes(value.gpuMemoryScope as typeof GPU_MEMORY_SCOPES[number])) add(errors, `${path}.gpuMemoryScope`, `must be one of ${GPU_MEMORY_SCOPES.join(", ")}`);
  if (value.gpuMemoryScope === "not-used" && typeof value.maxGpuBytes === "number" && value.maxGpuBytes > 0) {
    add(errors, `${path}.maxGpuBytes`, "must be zero or omitted when gpuMemoryScope is not-used");
  }
  return true;
}

function validateEntry(value: unknown, path: string, errors: ValidationIssue[]): value is FrameworkSupportEntry {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return false; }
  const keys = ["frameworkId", "frameworkVersion", "runtimeId", "runtimeVersion", "familyId", "architecture", "modelVersion", "checkpointFormat", "checkpointFormatVersion", "weightDTypes", "backend", "capabilities", "resourceLimits", "limitations"];
  propertiesAt(value, path, keys, errors);
  token(value.frameworkId, `${path}.frameworkId`, errors, { maxLength: 64 });
  token(value.frameworkVersion, `${path}.frameworkVersion`, errors, { maxLength: 64 });
  token(value.runtimeId, `${path}.runtimeId`, errors, { nullable: true, maxLength: 64 });
  token(value.runtimeVersion, `${path}.runtimeVersion`, errors, { nullable: true, maxLength: 64 });
  if ((value.runtimeId === null) !== (value.runtimeVersion === null)) add(errors, path, "runtimeId and runtimeVersion must both be null or both be provided");
  token(value.familyId, `${path}.familyId`, errors, { maxLength: 128 });
  token(value.architecture, `${path}.architecture`, errors, { nullable: true, maxLength: 128 });
  token(value.modelVersion, `${path}.modelVersion`, errors, { nullable: true, maxLength: 64 });
  token(value.checkpointFormat, `${path}.checkpointFormat`, errors, { maxLength: 64 });
  token(value.checkpointFormatVersion, `${path}.checkpointFormatVersion`, errors, { nullable: true, maxLength: 64 });
  if (!Array.isArray(value.weightDTypes) || value.weightDTypes.length === 0 || value.weightDTypes.length > 32) {
    add(errors, `${path}.weightDTypes`, "must contain between 1 and 32 dtype identifiers");
  } else {
    value.weightDTypes.forEach((dtype, index) => token(dtype, `${path}.weightDTypes[${index}]`, errors, { maxLength: 32 }));
    if (new Set(value.weightDTypes).size !== value.weightDTypes.length) add(errors, `${path}.weightDTypes`, "must not contain duplicates");
  }
  token(value.backend, `${path}.backend`, errors, { maxLength: 64 });
  if (!isRecord(value.capabilities) || Object.keys(value.capabilities).length === 0 || Object.keys(value.capabilities).length > 64) {
    add(errors, `${path}.capabilities`, "must contain between 1 and 64 capability records keyed by capability ID");
  } else {
    for (const [capabilityId, capability] of Object.entries(value.capabilities)) {
      token(capabilityId, `${path}.capabilities.${capabilityId}`, errors, { maxLength: 64 });
      validateCapability(capability, `${path}.capabilities.${capabilityId}`, errors);
    }
  }
  validateResourceLimits(value.resourceLimits, `${path}.resourceLimits`, errors);
  textArray(value.limitations, `${path}.limitations`, errors);
  return true;
}

/** Validate a path-free, versioned support matrix. It records capability evidence, not weights. */
export function validateFrameworkSupportMatrix(input: unknown): ValidationResult<FrameworkSupportMatrix> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  propertiesAt(input, "$", ["schemaVersion", "matrixId", "updatedAt", "entries"], errors);
  if (input.schemaVersion !== FRAMEWORK_SUPPORT_MATRIX_SCHEMA_VERSION) add(errors, "$.schemaVersion", `must equal ${FRAMEWORK_SUPPORT_MATRIX_SCHEMA_VERSION}`);
  token(input.matrixId, "$.matrixId", errors, { maxLength: 128 });
  if (!validDateTime(input.updatedAt)) add(errors, "$.updatedAt", "must be a valid ISO date-time with timezone");
  if (!Array.isArray(input.entries) || input.entries.length === 0 || input.entries.length > 1000) {
    add(errors, "$.entries", "must contain between 1 and 1000 entries");
  } else {
    const priorEntries: unknown[] = [];
    input.entries.forEach((entry, index) => {
      validateEntry(entry, `$.entries[${index}]`, errors);
      if (priorEntries.some((prior) => sameJsonValue(prior, entry))) add(errors, `$.entries[${index}]`, "duplicates an earlier entry");
      priorEntries.push(entry);
    });
  }
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as FrameworkSupportMatrix, errors };
}
