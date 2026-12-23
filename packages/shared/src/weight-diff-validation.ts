import type { ValidationIssue, ValidationResult } from "./validation.js";
import type {
  CanonicalWeightComponent,
  ConflictClassification,
  ConflictRadarMetrics,
  ConflictRadarComparisonStatus,
  ConflictRadarReport,
  ConflictRadarTensorReport,
  MissingWeightSource,
  WeightAnalysisSummary,
  WeightAnalysisWarning,
  WeightDiffComparisonStatus,
  WeightDiffMetrics,
  WeightDiffReport,
  WeightDiffTensorReport,
  WeightMergeAdvisory,
  WeightNoiseFloorPolicy,
  WeightReportSource,
} from "./weight-diff.js";

const COMPONENTS: readonly CanonicalWeightComponent[] = [
  "embed", "attn_q", "attn_k", "attn_v", "attn_o", "attn_qkv", "mlp_gate", "mlp_up", "mlp_down", "mlp", "norm", "lm_head", "other",
];
const DIFF_STATUSES: readonly WeightDiffComparisonStatus[] = ["matched", "vocabResized", "shapeMismatch", "missingInBase", "missingInTarget", "skippedNonFiniteValues", "skippedUnsupportedDtype"];
const RADAR_STATUSES: readonly ConflictRadarComparisonStatus[] = ["matched", "vocabResized", "shapeMismatch", "missingInBase", "missingInModelA", "missingInModelB", "missingInBothCandidates", "skippedNonFiniteValues", "skippedUnsupportedDtype"];
const RADAR_MISSING_SOURCES: readonly Exclude<MissingWeightSource, "target">[] = ["base", "modelA", "modelB"];
const CLASSIFICATIONS: readonly ConflictClassification[] = ["dormant", "single_sided", "aligned", "orthogonal", "mild_conflict", "high_conflict"];
const HEX_256 = /^[a-f0-9]{64}$/;

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function add(errors: ValidationIssue[], path: string, message: string): void {
  errors.push({ path, message });
}

function keys(value: Record<string, unknown>, path: string, errors: ValidationIssue[], allowed: readonly string[]): void {
  const set = new Set(allowed);
  for (const key of Object.keys(value)) if (!set.has(key)) add(errors, `${path}.${key}`, "is not an allowed property");
}

function string(value: unknown, path: string, errors: ValidationIssue[], min = 1, max = 4096): value is string {
  if (typeof value !== "string" || value.length < min || value.length > max) {
    add(errors, path, `must be a string with length ${min}..${max}`);
    return false;
  }
  return true;
}

function integer(value: unknown, path: string, errors: ValidationIssue[], min = 0, max = Number.MAX_SAFE_INTEGER): value is number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < min || value > max) {
    add(errors, path, `must be an integer in ${min}..${max}`);
    return false;
  }
  return true;
}

function finite(value: unknown, path: string, errors: ValidationIssue[], min = -Infinity, max = Infinity): value is number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < min || value > max) {
    add(errors, path, `must be a finite number in ${min}..${max}`);
    return false;
  }
  return true;
}

function enumValue<T extends string>(value: unknown, allowed: readonly T[], path: string, errors: ValidationIssue[]): value is T {
  if (typeof value !== "string" || !allowed.includes(value as T)) {
    add(errors, path, `must be one of ${allowed.join(", ")}`);
    return false;
  }
  return true;
}

function shape(value: unknown, path: string, errors: ValidationIssue[]): value is number[] {
  if (!Array.isArray(value) || value.length > 16) {
    add(errors, path, "must be an array with at most 16 dimensions");
    return false;
  }
  value.forEach((dimension, index) => integer(dimension, `${path}[${index}]`, errors));
  return true;
}

function validateSource(value: unknown, path: string, errors: ValidationIssue[]): value is WeightReportSource {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return false;
  }
  keys(value, path, errors, ["kind", "location", "configSha256", "headerSha256", "shardCount"]);
  enumValue(value.kind, ["local", "http"] as const, `${path}.kind`, errors);
  string(value.location, `${path}.location`, errors);
  if (value.kind === "http" && typeof value.location === "string") {
    try {
      const url = new URL(value.location);
      if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) add(errors, `${path}.location`, "HTTP source location must be an HTTP(S) URL without credentials, query, or fragment");
    } catch {
      add(errors, `${path}.location`, "HTTP source location must be an absolute HTTP(S) URL");
    }
  }
  if (value.configSha256 !== undefined && (typeof value.configSha256 !== "string" || !HEX_256.test(value.configSha256))) add(errors, `${path}.configSha256`, "must be a lowercase SHA-256 digest");
  if (!Array.isArray(value.headerSha256) || value.headerSha256.length < 1 || value.headerSha256.length > 128) {
    add(errors, `${path}.headerSha256`, "must contain between 1 and 128 header digests");
  } else value.headerSha256.forEach((digest, index) => {
    if (typeof digest !== "string" || !HEX_256.test(digest)) add(errors, `${path}.headerSha256[${index}]`, "must be a lowercase SHA-256 digest");
  });
  integer(value.shardCount, `${path}.shardCount`, errors, 1, 128);
  return true;
}

function validateNoise(value: unknown, path: string, errors: ValidationIssue[]): value is WeightNoiseFloorPolicy {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return false;
  }
  keys(value, path, errors, ["tau", "override", "selectionRule", "perDtypeDefaults", "description"]);
  finite(value.tau, `${path}.tau`, errors, 0);
  if (value.override !== undefined) finite(value.override, `${path}.override`, errors, 0);
  if (value.selectionRule !== "maxComparedDtypeDefault") add(errors, `${path}.selectionRule`, "must equal maxComparedDtypeDefault");
  if (!record(value.perDtypeDefaults) || Object.keys(value.perDtypeDefaults).length > 32) add(errors, `${path}.perDtypeDefaults`, "must be a record with at most 32 dtype defaults");
  else for (const [dtype, tau] of Object.entries(value.perDtypeDefaults)) {
    string(dtype, `${path}.perDtypeDefaults key`, errors, 1, 32);
    finite(tau, `${path}.perDtypeDefaults.${dtype}`, errors, 0);
  }
  if (record(value.perDtypeDefaults)) {
    for (const [dtype, expected] of [["F32", 1e-6], ["F16", 1e-3], ["BF16", 1e-2]] as const) {
      if (value.perDtypeDefaults[dtype] !== expected) add(errors, `${path}.perDtypeDefaults.${dtype}`, `must equal the documented ${expected} default`);
    }
    if (value.override === undefined && value.tau !== Math.max(...Object.values(value.perDtypeDefaults).filter((item): item is number => typeof item === "number" && Number.isFinite(item)))) add(errors, `${path}.tau`, "must equal the maximum dtype default when no override is supplied");
  }
  if (value.override !== undefined && typeof value.override === "number" && value.tau !== value.override) add(errors, `${path}.tau`, "must equal the explicit override when one is supplied");
  string(value.description, `${path}.description`, errors, 1, 2000);
  return true;
}

const LIMIT_FIELDS = ["bytesRead", "peakDecodedBytes", "selectedTensorCount", "maxHeaderBytes", "maxCombinedHeaderBytes", "maxTensorBytes", "maxRemoteBytes", "maxDecodedBytes", "maxShards", "maxTensors", "maxOperationMs", "maxHeadSlices"] as const;

function validateLimits(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return;
  }
  keys(value, path, errors, LIMIT_FIELDS);
  for (const field of LIMIT_FIELDS) {
    if (field === "maxShards") integer(value[field], `${path}.${field}`, errors, 1, 128);
    else if (field === "maxTensors") integer(value[field], `${path}.${field}`, errors, 1, 100000);
    else if (field === "maxOperationMs") integer(value[field], `${path}.${field}`, errors, 1);
    else if (field === "maxHeadSlices") integer(value[field], `${path}.${field}`, errors, 25000, 25000);
    else if (field === "selectedTensorCount") integer(value[field], `${path}.${field}`, errors, 0, 100000);
    else integer(value[field], `${path}.${field}`, errors);
  }
}

const SUMMARY_FIELDS = ["selectedTensorCount", "matchedTensorCount", "vocabResizedTensorCount", "shapeMismatchTensorCount", "missingInBaseCount", "missingInTargetCount", "missingInModelACount", "missingInModelBCount", "skippedNonFiniteValuesCount", "skippedUnsupportedDtypeCount", "matchedElementCount"] as const;

function validateSummary(value: unknown, path: string, errors: ValidationIssue[]): value is WeightAnalysisSummary {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return false;
  }
  keys(value, path, errors, SUMMARY_FIELDS);
  for (const field of SUMMARY_FIELDS) integer(value[field], `${path}.${field}`, errors, 0, field === "selectedTensorCount" ? 100000 : Number.MAX_SAFE_INTEGER);
  return true;
}

const DIFF_METRIC_FIELDS = ["baseL2", "targetL2", "deltaL2", "relativeL2Delta", "cosineSimilarity", "maxAbsDelta", "meanAbsDelta", "changedFraction"] as const;
const RADAR_METRIC_FIELDS = ["deltaAL2", "deltaBL2", "relativeDeltaA", "relativeDeltaB", "deltaCosineSimilarity", "signConflictRate", "activeOverlapFraction", "magnitudeRatio", "classification"] as const;

function validateDiffMetrics(value: unknown, path: string, errors: ValidationIssue[]): value is WeightDiffMetrics {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return false;
  }
  keys(value, path, errors, DIFF_METRIC_FIELDS);
  for (const field of DIFF_METRIC_FIELDS) {
    if (field === "cosineSimilarity") {
      if (value[field] !== null) finite(value[field], `${path}.${field}`, errors, -1.000001, 1.000001);
    }
    else if (field === "changedFraction") finite(value[field], `${path}.${field}`, errors, 0, 1);
    else finite(value[field], `${path}.${field}`, errors, 0);
  }
  return true;
}

function validateRadarMetrics(value: unknown, path: string, errors: ValidationIssue[]): value is ConflictRadarMetrics {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return false;
  }
  keys(value, path, errors, RADAR_METRIC_FIELDS);
  for (const field of RADAR_METRIC_FIELDS) {
    if (field === "deltaCosineSimilarity") {
      if (value[field] !== null) finite(value[field], `${path}.${field}`, errors, -1.000001, 1.000001);
    }
    else if (field === "signConflictRate") {
      if (value[field] !== null) finite(value[field], `${path}.${field}`, errors, 0, 1);
    }
    else if (field === "activeOverlapFraction") finite(value[field], `${path}.${field}`, errors, 0, 1);
    else if (field === "classification") enumValue(value[field], CLASSIFICATIONS, `${path}.${field}`, errors);
    else finite(value[field], `${path}.${field}`, errors, 0);
  }
  return true;
}

function validateTensorDiff(value: unknown, path: string, errors: ValidationIssue[]): value is WeightDiffTensorReport {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return false;
  }
  keys(value, path, errors, ["name", "status", "baseShape", "targetShape", "baseDtype", "targetDtype", "layerIndex", "component", "noiseFloorUsed", "addedRowsBase", "addedRowsTarget", "metrics"]);
  string(value.name, `${path}.name`, errors);
  const statusOk = enumValue(value.status, DIFF_STATUSES, `${path}.status`, errors);
  finite(value.noiseFloorUsed, `${path}.noiseFloorUsed`, errors, 0);
  if (value.baseShape !== undefined) shape(value.baseShape, `${path}.baseShape`, errors);
  if (value.targetShape !== undefined) shape(value.targetShape, `${path}.targetShape`, errors);
  for (const field of ["baseDtype", "targetDtype"] as const) if (value[field] !== undefined) string(value[field], `${path}.${field}`, errors, 1, 32);
  if (value.layerIndex !== undefined && value.layerIndex !== null) integer(value.layerIndex, `${path}.layerIndex`, errors);
  if (value.component !== undefined) enumValue(value.component, COMPONENTS, `${path}.component`, errors);
  for (const field of ["addedRowsBase", "addedRowsTarget"] as const) if (value[field] !== undefined) integer(value[field], `${path}.${field}`, errors);
  if (value.metrics !== undefined) validateDiffMetrics(value.metrics, `${path}.metrics`, errors);
  if (statusOk && value.status === "matched" && value.metrics === undefined) add(errors, `${path}.metrics`, "is required for matched tensors");
  if (statusOk && value.status === "vocabResized") {
    if (value.metrics === undefined) add(errors, `${path}.metrics`, "is required for resized tensors");
    if (value.addedRowsBase === undefined || value.addedRowsTarget === undefined) add(errors, path, "resized tensors require both added-row counts");
  }
  if (statusOk && !["matched", "vocabResized"].includes(String(value.status)) && value.metrics !== undefined) add(errors, `${path}.metrics`, "must be omitted when the tensor pair is incompatible or skipped");
  return true;
}

function validateTensorRadar(value: unknown, path: string, errors: ValidationIssue[]): value is ConflictRadarTensorReport {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return false;
  }
  keys(value, path, errors, ["name", "status", "missingSources", "baseShape", "modelAShape", "modelBShape", "baseDtype", "modelADtype", "modelBDtype", "layerIndex", "component", "noiseFloorUsed", "addedRowsBase", "addedRowsModelA", "addedRowsModelB", "metrics"]);
  string(value.name, `${path}.name`, errors);
  const statusOk = enumValue(value.status, RADAR_STATUSES, `${path}.status`, errors);
  if (!Array.isArray(value.missingSources) || value.missingSources.length > 3) add(errors, `${path}.missingSources`, "must be an array with at most three source names");
  else {
    const seen = new Set<string>();
    value.missingSources.forEach((source, index) => {
      enumValue(source, RADAR_MISSING_SOURCES, `${path}.missingSources[${index}]`, errors);
      if (typeof source === "string" && seen.has(source)) add(errors, `${path}.missingSources[${index}]`, "must be unique");
      if (typeof source === "string") seen.add(source);
    });
  }
  finite(value.noiseFloorUsed, `${path}.noiseFloorUsed`, errors, 0);
  for (const field of ["baseShape", "modelAShape", "modelBShape"] as const) if (value[field] !== undefined) shape(value[field], `${path}.${field}`, errors);
  for (const field of ["baseDtype", "modelADtype", "modelBDtype"] as const) if (value[field] !== undefined) string(value[field], `${path}.${field}`, errors, 1, 32);
  if (value.layerIndex !== undefined && value.layerIndex !== null) integer(value.layerIndex, `${path}.layerIndex`, errors);
  if (value.component !== undefined) enumValue(value.component, COMPONENTS, `${path}.component`, errors);
  for (const field of ["addedRowsBase", "addedRowsModelA", "addedRowsModelB"] as const) if (value[field] !== undefined) integer(value[field], `${path}.${field}`, errors);
  if (value.metrics !== undefined) validateRadarMetrics(value.metrics, `${path}.metrics`, errors);
  if (statusOk && ["matched", "vocabResized"].includes(String(value.status)) && value.metrics === undefined) add(errors, `${path}.metrics`, "is required for compatible tensors");
  if (statusOk && value.status === "vocabResized" && ["addedRowsBase", "addedRowsModelA", "addedRowsModelB"].some((field) => value[field] === undefined)) add(errors, path, "resized tensors require all three added-row counts");
  if (statusOk && !["matched", "vocabResized"].includes(String(value.status)) && value.metrics !== undefined) add(errors, `${path}.metrics`, "must be omitted when the tensor pair is incompatible or skipped");
  if (Array.isArray(value.missingSources) && statusOk) {
    const missing = new Set(value.missingSources.filter((source): source is string => typeof source === "string"));
    const status = value.status;
    const expected = missing.has("base") ? "missingInBase" : missing.has("modelA") && missing.has("modelB") ? "missingInBothCandidates" : missing.has("modelA") ? "missingInModelA" : missing.has("modelB") ? "missingInModelB" : undefined;
    const missingStatus = ["missingInBase", "missingInModelA", "missingInModelB", "missingInBothCandidates"].includes(String(status));
    if (expected !== undefined && status !== expected) add(errors, `${path}.status`, `must be ${expected} for missingSources`);
    if (expected === undefined && missingStatus) add(errors, `${path}.missingSources`, "must name at least one missing source for a missing-status tensor");
    if (expected !== undefined && !missingStatus) add(errors, `${path}.status`, `must use a missing-source status (${expected})`);
  }
  return true;
}

function validateWarnings(value: unknown, path: string, errors: ValidationIssue[]): value is WeightAnalysisWarning[] {
  if (!Array.isArray(value) || value.length > 100000) {
    add(errors, path, "must be an array with at most 100000 entries");
    return false;
  }
  value.forEach((warning, index) => {
    const at = `${path}[${index}]`;
    if (!record(warning)) {
      add(errors, at, "must be an object");
      return;
    }
    keys(warning, at, errors, ["code", "message", "tensorName", "source"]);
    string(warning.code, `${at}.code`, errors, 1, 128);
    string(warning.message, `${at}.message`, errors, 1, 2000);
    if (warning.tensorName !== undefined) string(warning.tensorName, `${at}.tensorName`, errors);
    if (warning.source !== undefined) string(warning.source, `${at}.source`, errors);
  });
  return true;
}

function validateMergeAdvisory(value: unknown, path: string, errors: ValidationIssue[]): value is WeightMergeAdvisory {
  if (!record(value)) {
    add(errors, path, "must be an object");
    return false;
  }
  keys(value, path, errors, ["basis", "summary", "recommendations"]);
  if (value.basis !== "weight-geometry-heuristic") add(errors, `${path}.basis`, "must be weight-geometry-heuristic");
  string(value.summary, `${path}.summary`, errors, 1, 4000);
  if (!Array.isArray(value.recommendations) || value.recommendations.length > 10000) add(errors, `${path}.recommendations`, "must be an array with at most 10000 entries");
  else value.recommendations.forEach((recommendation, index) => {
    const at = `${path}.recommendations[${index}]`;
    if (!record(recommendation)) {
      add(errors, at, "must be an object");
      return;
    }
    keys(recommendation, at, errors, ["kind", "layerIndex", "component", "tensorName", "explanation"]);
    enumValue(recommendation.kind, ["highConflictLayer", "magnitudeImbalance", "nearIdentical"] as const, `${at}.kind`, errors);
    if (recommendation.layerIndex !== undefined) integer(recommendation.layerIndex, `${at}.layerIndex`, errors);
    if (recommendation.component !== undefined) enumValue(recommendation.component, COMPONENTS, `${at}.component`, errors);
    if (recommendation.tensorName !== undefined) string(recommendation.tensorName, `${at}.tensorName`, errors);
    string(recommendation.explanation, `${at}.explanation`, errors, 1, 2000);
  });
  return true;
}

function validateBase(input: Record<string, unknown>, operation: string, sourceNames: readonly string[], errors: ValidationIssue[]): void {
  keys(input, "$", errors, ["schemaVersion", "operation", "createdUtc", "alterCommit", "sources", "noiseFloorPolicy", "limitsApplied", "summary", "layerRollups", "componentRollups", "headSlices", "tensors", "warnings", "mergeAdvisory"]);
  if (input.schemaVersion !== "1.0") add(errors, "$.schemaVersion", "must equal 1.0");
  if (input.operation !== operation) add(errors, "$.operation", `must equal ${operation}`);
  if (string(input.createdUtc, "$.createdUtc", errors, 20, 40)
    && (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?Z$/.test(input.createdUtc) || !Number.isFinite(Date.parse(input.createdUtc)))) add(errors, "$.createdUtc", "must be a UTC ISO date-time ending in Z");
  string(input.alterCommit, "$.alterCommit", errors, 1, 128);
  if (!record(input.sources)) add(errors, "$.sources", "must be an object");
  else {
    keys(input.sources, "$.sources", errors, sourceNames);
    for (const sourceName of sourceNames) validateSource(input.sources[sourceName], `$.sources.${sourceName}`, errors);
  }
  validateNoise(input.noiseFloorPolicy, "$.noiseFloorPolicy", errors);
  validateLimits(input.limitsApplied, "$.limitsApplied", errors);
  validateSummary(input.summary, "$.summary", errors);
  validateWarnings(input.warnings, "$.warnings", errors);
  validateMergeAdvisory(input.mergeAdvisory, "$.mergeAdvisory", errors);
}

function validateRollups(value: unknown, path: string, errors: ValidationIssue[], kind: "diff" | "radar", axis: "layer" | "component"): void {
  const max = axis === "component" ? 13 : 4096;
  if (!Array.isArray(value) || value.length > max) {
    add(errors, path, `must be an array with at most ${max} entries`);
    return;
  }
  value.forEach((rollup, index) => {
    const at = `${path}[${index}]`;
    if (!record(rollup)) {
      add(errors, at, "must be an object");
      return;
    }
    const allowed = axis === "layer" ? ["layerIndex", "tensorCount", "matchedElementCount", "metrics"] : ["layerIndex", "component", "tensorCount", "matchedElementCount", "metrics"];
    keys(rollup, at, errors, allowed);
    if (axis === "component" && rollup.layerIndex === null) {
      // Null denotes a global component with no defensible layer index.
    } else integer(rollup.layerIndex, `${at}.layerIndex`, errors);
    if (axis === "component") enumValue(rollup.component, COMPONENTS, `${at}.component`, errors);
    integer(rollup.tensorCount, `${at}.tensorCount`, errors);
    integer(rollup.matchedElementCount, `${at}.matchedElementCount`, errors);
    if (rollup.metrics !== undefined) {
      if (kind === "diff") validateDiffMetrics(rollup.metrics, `${at}.metrics`, errors);
      else validateRadarMetrics(rollup.metrics, `${at}.metrics`, errors);
    }
  });
}

function validateHeadSlices(value: unknown, path: string, errors: ValidationIssue[], kind: "diff" | "radar"): void {
  if (!Array.isArray(value) || value.length > 25000) {
    add(errors, path, "must be an array with at most 25000 entries");
    return;
  }
  value.forEach((slice, index) => {
    const at = `${path}[${index}]`;
    if (!record(slice)) {
      add(errors, at, "must be an object");
      return;
    }
    keys(slice, at, errors, ["layerIndex", "component", "headIndex", "tensorName", "metrics"]);
    integer(slice.layerIndex, `${at}.layerIndex`, errors);
    enumValue(slice.component, COMPONENTS, `${at}.component`, errors);
    integer(slice.headIndex, `${at}.headIndex`, errors);
    string(slice.tensorName, `${at}.tensorName`, errors);
    if (kind === "diff") validateDiffMetrics(slice.metrics, `${at}.metrics`, errors);
    else validateRadarMetrics(slice.metrics, `${at}.metrics`, errors);
  });
}

function validateReportSummaryConsistency(summaryValue: unknown, limitsValue: unknown, tensorsValue: unknown, errors: ValidationIssue[], kind: "diff" | "radar"): void {
  if (!record(summaryValue) || !record(limitsValue) || !Array.isArray(tensorsValue)) return;
  if (summaryValue.selectedTensorCount !== tensorsValue.length) add(errors, "$.summary.selectedTensorCount", "must equal tensors.length");
  if (limitsValue.selectedTensorCount !== summaryValue.selectedTensorCount) add(errors, "$.limitsApplied.selectedTensorCount", "must equal summary.selectedTensorCount");
  const counted = {
    matchedTensorCount: 0,
    vocabResizedTensorCount: 0,
    shapeMismatchTensorCount: 0,
    missingInBaseCount: 0,
    missingInTargetCount: 0,
    missingInModelACount: 0,
    missingInModelBCount: 0,
    skippedNonFiniteValuesCount: 0,
    skippedUnsupportedDtypeCount: 0,
  };
  for (const item of tensorsValue) {
    if (!record(item)) continue;
    const key = item.status === "matched" ? "matchedTensorCount" : item.status === "vocabResized" ? "vocabResizedTensorCount" : item.status === "shapeMismatch" ? "shapeMismatchTensorCount" : item.status === "missingInBase" && kind === "diff" ? "missingInBaseCount" : item.status === "missingInTarget" && kind === "diff" ? "missingInTargetCount" : item.status === "skippedNonFiniteValues" ? "skippedNonFiniteValuesCount" : item.status === "skippedUnsupportedDtype" ? "skippedUnsupportedDtypeCount" : undefined;
    if (key) counted[key] += 1;
    if (kind === "radar" && Array.isArray(item.missingSources)) {
      if (item.missingSources.includes("base")) counted.missingInBaseCount += 1;
      if (item.missingSources.includes("modelA")) counted.missingInModelACount += 1;
      if (item.missingSources.includes("modelB")) counted.missingInModelBCount += 1;
    }
  }
  if (kind === "diff") {
    counted.missingInModelACount = 0;
    counted.missingInModelBCount = 0;
  }
  for (const [key, actual] of Object.entries(counted)) if (summaryValue[key] !== actual) add(errors, `$.summary.${key}`, `must equal tensor status count (${actual})`);
}

function validateNoiseFloorConsistency(policyValue: unknown, tensorsValue: unknown, errors: ValidationIssue[]): void {
  if (!record(policyValue) || !Array.isArray(tensorsValue) || typeof policyValue.tau !== "number" || !Number.isFinite(policyValue.tau)) return;
  const override = typeof policyValue.override === "number" ? policyValue.override : undefined;
  const defaults = record(policyValue.perDtypeDefaults) ? policyValue.perDtypeDefaults : undefined;
  for (const [index, tensor] of tensorsValue.entries()) {
    if (!record(tensor) || typeof tensor.noiseFloorUsed !== "number" || !Number.isFinite(tensor.noiseFloorUsed)) continue;
    if (override !== undefined && tensor.noiseFloorUsed !== override) add(errors, `$.tensors[${index}].noiseFloorUsed`, "must equal noiseFloorPolicy.override when an override is supplied");
    else if (override === undefined && tensor.noiseFloorUsed > policyValue.tau) add(errors, `$.tensors[${index}].noiseFloorUsed`, "must not exceed the report-level maximum tau");
    if (record(tensor.metrics) && override === undefined && defaults) {
      const dtypeKeys = ["baseDtype", "targetDtype", "modelADtype", "modelBDtype"];
      const comparedFloors = dtypeKeys.flatMap((key) => {
        const dtype = tensor[key];
        const floor = typeof dtype === "string" ? defaults[dtype] : undefined;
        return typeof floor === "number" && Number.isFinite(floor) ? [floor] : [];
      });
      const expected = comparedFloors.length ? Math.max(...comparedFloors) : policyValue.tau;
      if (tensor.noiseFloorUsed !== expected) add(errors, `$.tensors[${index}].noiseFloorUsed`, "must equal the maximum default among compared source dtypes");
    }
  }
}

export function validateWeightDiffReport(input: unknown): ValidationResult<WeightDiffReport> {
  const errors: ValidationIssue[] = [];
  if (!record(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  validateBase(input, "weight-diff", ["base", "target"], errors);
  validateRollups(input.layerRollups, "$.layerRollups", errors, "diff", "layer");
  validateRollups(input.componentRollups, "$.componentRollups", errors, "diff", "component");
  if (input.headSlices !== undefined) validateHeadSlices(input.headSlices, "$.headSlices", errors, "diff");
  if (!Array.isArray(input.tensors) || input.tensors.length > 100000) add(errors, "$.tensors", "must be an array with at most 100000 entries");
  else input.tensors.forEach((tensor, index) => validateTensorDiff(tensor, `$.tensors[${index}]`, errors));
  validateReportSummaryConsistency(input.summary, input.limitsApplied, input.tensors, errors, "diff");
  validateNoiseFloorConsistency(input.noiseFloorPolicy, input.tensors, errors);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as WeightDiffReport, errors };
}

export function validateConflictRadarReport(input: unknown): ValidationResult<ConflictRadarReport> {
  const errors: ValidationIssue[] = [];
  if (!record(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  validateBase(input, "conflict-radar", ["base", "modelA", "modelB"], errors);
  validateRollups(input.layerRollups, "$.layerRollups", errors, "radar", "layer");
  validateRollups(input.componentRollups, "$.componentRollups", errors, "radar", "component");
  if (input.headSlices !== undefined) validateHeadSlices(input.headSlices, "$.headSlices", errors, "radar");
  if (!Array.isArray(input.tensors) || input.tensors.length > 100000) add(errors, "$.tensors", "must be an array with at most 100000 entries");
  else input.tensors.forEach((tensor, index) => validateTensorRadar(tensor, `$.tensors[${index}]`, errors));
  validateReportSummaryConsistency(input.summary, input.limitsApplied, input.tensors, errors, "radar");
  validateNoiseFloorConsistency(input.noiseFloorPolicy, input.tensors, errors);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as ConflictRadarReport, errors };
}
