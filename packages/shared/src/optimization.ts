import {
  ALTER_SCHEMA_VERSION,
  OPTIMIZATION_INTERVENTION_KINDS,
  type OptimizationMetric,
  type OptimizationDirection,
  type OptimizationRequest,
  type OptimizationResult,
  type OptimizationStatisticalSupport,
} from "./types.js";
import {
  validateEvaluationSpec,
  validateInterventionSpecs,
  validateResourceBudgetSpec,
  type ValidationIssue,
  type ValidationResult,
} from "./validation.js";

export const OPTIMIZATION_REQUEST_SCHEMA_VERSION = ALTER_SCHEMA_VERSION;
export const OPTIMIZATION_RESULT_SCHEMA_VERSION = ALTER_SCHEMA_VERSION;

const DIRECTIONS = ["maximize", "minimize"] as const;
const METRICS: readonly OptimizationMetric[] = ["target-token-probability", "logit-difference", "cross-entropy"];
const SUPPORT_STATUSES = ["supported", "not-supported", "unverified"] as const;
const MAX_RESAMPLES = 10_000;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function add(errors: ValidationIssue[], path: string, message: string): void {
  errors.push({ path, message });
}

function propertiesAt(value: Record<string, unknown>, path: string, allowed: readonly string[], errors: ValidationIssue[]): void {
  const set = new Set(allowed);
  for (const key of Object.keys(value)) if (!set.has(key)) add(errors, `${path}.${key}`, "is not an allowed property");
}

function nonEmptyString(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (typeof value !== "string" || value.trim().length === 0) add(errors, path, "must be a non-empty string");
}

function stringArray(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) add(errors, path, "must be an array of strings");
}

function finiteNumber(value: unknown, path: string, errors: ValidationIssue[], minimum?: number, exclusiveMinimum?: number, maximum?: number, exclusiveMaximum?: number): void {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    add(errors, path, "must be a finite number");
    return;
  }
  if (minimum !== undefined && value < minimum) add(errors, path, `must be >= ${minimum}`);
  if (exclusiveMinimum !== undefined && value <= exclusiveMinimum) add(errors, path, `must be > ${exclusiveMinimum}`);
  if (maximum !== undefined && value > maximum) add(errors, path, `must be <= ${maximum}`);
  if (exclusiveMaximum !== undefined && value >= exclusiveMaximum) add(errors, path, `must be < ${exclusiveMaximum}`);
}

function safeInteger(value: unknown, path: string, errors: ValidationIssue[], minimum = 0, maximum = Number.MAX_SAFE_INTEGER): void {
  if (!Number.isSafeInteger(value) || Number(value) < minimum || Number(value) > maximum) {
    add(errors, path, `must be a safe integer between ${minimum} and ${maximum}`);
  }
}

function appendNested(errors: ValidationIssue[], result: ValidationResult<unknown>, path: string): void {
  for (const issue of result.errors) errors.push({
    path: issue.path === "$" ? path : `${path}${issue.path.slice(1)}`,
    message: issue.message,
  });
}

function validateEvaluation(value: unknown, path: string, errors: ValidationIssue[]): void {
  appendNested(errors, validateEvaluationSpec(value), path);
}

function validateDatasetDescriptor(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["datasetId", "revision", "split", "source", "examplesSha256"], errors);
  const maxLengths: Record<string, number> = { datasetId: 128, revision: 128, split: 64, source: 512 };
  for (const [key, maxLength] of Object.entries(maxLengths)) {
    nonEmptyString(value[key], `${path}.${key}`, errors);
    if (typeof value[key] === "string" && Array.from(value[key] as string).length > maxLength) add(errors, `${path}.${key}`, `must not exceed ${maxLength} characters`);
  }
  if (typeof value.source === "string" && value.source !== "user-supplied") {
    try {
      const source = new URL(value.source);
      if ((source.protocol !== "http:" && source.protocol !== "https:") || source.hostname.length === 0 || /\s/.test(value.source) || encodeURI(value.source) !== value.source) {
        add(errors, `${path}.source`, "must equal user-supplied or be a valid HTTP(S) URL");
      }
      try { decodeURI(value.source); } catch { add(errors, `${path}.source`, "must equal user-supplied or be a valid HTTP(S) URL"); }
    } catch {
      add(errors, `${path}.source`, "must equal user-supplied or be a valid HTTP(S) URL");
    }
  }
  if (typeof value.examplesSha256 !== "string" || !/^[0-9a-f]{64}$/.test(value.examplesSha256)) {
    add(errors, `${path}.examplesSha256`, "must be a lowercase SHA-256 digest in hexadecimal");
  }
}

function validateEvaluationSet(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["evaluation", "dataset"], errors);
  validateEvaluation(value.evaluation, `${path}.evaluation`, errors);
  if (isRecord(value.evaluation) && !METRICS.includes(value.evaluation.metric as OptimizationMetric)) {
    add(errors, `${path}.evaluation.metric`, `must be one of ${METRICS.join(", ")}`);
  }
  validateDatasetDescriptor(value.dataset, `${path}.dataset`, errors);
}

function validateDirection(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!DIRECTIONS.includes(value as OptimizationDirection)) add(errors, path, `must be one of ${DIRECTIONS.join(", ")}`);
}

function validateRegressionSetSpec(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["name", "evaluation", "direction", "maxWorsening"], errors);
  nonEmptyString(value.name, `${path}.name`, errors);
  validateEvaluationSet(value.evaluation, `${path}.evaluation`, errors);
  validateDirection(value.direction, `${path}.direction`, errors);
  finiteNumber(value.maxWorsening, `${path}.maxWorsening`, errors, 0);
}

function validateRegressionSetSpecs(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value)) { add(errors, path, "must be an array"); return; }
  value.forEach((entry, index) => validateRegressionSetSpec(entry, `${path}[${index}]`, errors));
}

function validateSearchSpace(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["interventionKinds", "layers", "maxCandidates", "activationScales"], errors);
  if (!Array.isArray(value.interventionKinds) || value.interventionKinds.length === 0) add(errors, `${path}.interventionKinds`, "must contain at least one intervention kind");
  else {
    const kinds = new Set<string>();
    value.interventionKinds.forEach((kind, index) => {
      if (!OPTIMIZATION_INTERVENTION_KINDS.includes(kind as typeof OPTIMIZATION_INTERVENTION_KINDS[number])) add(errors, `${path}.interventionKinds[${index}]`, "is not a supported optimizer intervention kind");
      if (typeof kind === "string" && kinds.has(kind)) add(errors, `${path}.interventionKinds[${index}]`, "must be unique");
      if (typeof kind === "string") kinds.add(kind);
    });
  }
  if (value.layers !== undefined) {
    validateUniqueIntegers(value.layers, `${path}.layers`, errors, 0);
    if (Array.isArray(value.layers) && value.layers.length === 0) add(errors, `${path}.layers`, "must not be empty when supplied");
    if (Array.isArray(value.layers) && value.layers.length > 1024) add(errors, `${path}.layers`, "must contain at most 1024 layer indices");
  }
  safeInteger(value.maxCandidates, `${path}.maxCandidates`, errors, 1, 8);
  if (value.activationScales !== undefined) {
    if (!Array.isArray(value.activationScales)) add(errors, `${path}.activationScales`, "must be an array");
    else {
      if (value.activationScales.length === 0) add(errors, `${path}.activationScales`, "must not be empty");
      if (value.activationScales.length > 16) add(errors, `${path}.activationScales`, "must contain at most 16 scale values");
      value.activationScales.forEach((scale, index) => finiteNumber(scale, `${path}.activationScales[${index}]`, errors, -100, undefined, 100));
      if (new Set(value.activationScales).size !== value.activationScales.length) add(errors, `${path}.activationScales`, "must not contain duplicates");
    }
    if (Array.isArray(value.interventionKinds) && !value.interventionKinds.includes("activation-scaling")) add(errors, `${path}.activationScales`, "is only valid when activation-scaling is included");
  }
}

function validateUniqueIntegers(value: unknown, path: string, errors: ValidationIssue[], minimum: number): void {
  if (!Array.isArray(value)) { add(errors, path, "must be an array of safe integers"); return; }
  value.forEach((entry, index) => safeInteger(entry, `${path}[${index}]`, errors, minimum));
  if (new Set(value).size !== value.length) add(errors, path, "must not contain duplicates");
}

function validateRequestObjective(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["metric", "direction", "minimumHeldOutImprovement"], errors);
  if (!METRICS.includes(value.metric as OptimizationMetric)) add(errors, `${path}.metric`, `must be one of ${METRICS.join(", ")}`);
  validateDirection(value.direction, `${path}.direction`, errors);
  finiteNumber(value.minimumHeldOutImprovement, `${path}.minimumHeldOutImprovement`, errors, 0);
}

function validateStatisticalTest(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["alpha", "seed", "resamples"], errors);
  finiteNumber(value.alpha, `${path}.alpha`, errors, 0.0001, undefined, 0.05);
  safeInteger(value.seed, `${path}.seed`, errors, 0);
  safeInteger(value.resamples, `${path}.resamples`, errors, 128, MAX_RESAMPLES);
}

export function validateOptimizationRequest(input: unknown): ValidationResult<OptimizationRequest> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  propertiesAt(input, "$", ["schemaVersion", "optimizationId", "modelId", "objective", "development", "developmentRegressionSets", "heldOut", "heldOutRegressionSets", "searchSpace", "maxIterations", "statisticalTest", "resourceBudget"], errors);
  if (input.schemaVersion !== OPTIMIZATION_REQUEST_SCHEMA_VERSION) add(errors, "$.schemaVersion", `must equal ${OPTIMIZATION_REQUEST_SCHEMA_VERSION}`);
  nonEmptyString(input.optimizationId, "$.optimizationId", errors);
  nonEmptyString(input.modelId, "$.modelId", errors);
  validateRequestObjective(input.objective, "$.objective", errors);
  validateEvaluationSet(input.development, "$.development", errors);
  validateRegressionSetSpecs(input.developmentRegressionSets, "$.developmentRegressionSets", errors);
  validateEvaluationSet(input.heldOut, "$.heldOut", errors);
  validateRegressionSetSpecs(input.heldOutRegressionSets, "$.heldOutRegressionSets", errors);
  if (Array.isArray(input.heldOutRegressionSets) && input.heldOutRegressionSets.length === 0) add(errors, "$.heldOutRegressionSets", "must contain at least one independent held-out regression set");
  if (isRecord(input.objective) && isRecord(input.development) && isRecord(input.development.evaluation) && isRecord(input.heldOut) && isRecord(input.heldOut.evaluation)) {
    if (input.objective.metric !== input.development.evaluation.metric) add(errors, "$.development.evaluation.metric", "must match objective.metric");
    if (input.objective.metric !== input.heldOut.evaluation.metric) add(errors, "$.heldOut.evaluation.metric", "must match objective.metric");
  }
  validateSearchSpace(input.searchSpace, "$.searchSpace", errors);
  safeInteger(input.maxIterations, "$.maxIterations", errors, 1, 8);
  validateStatisticalTest(input.statisticalTest, "$.statisticalTest", errors);
  appendNested(errors, validateResourceBudgetSpec(input.resourceBudget), "$.resourceBudget");
  if (isRecord(input.resourceBudget) && input.resourceBudget.maxGpuBytes !== 0) add(errors, "$.resourceBudget.maxGpuBytes", "must equal zero for the CPU optimizer");
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as OptimizationRequest, errors };
}

function validateSummary(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["metric", "value", "exampleCount"], errors);
  if (!METRICS.includes(value.metric as OptimizationMetric)) add(errors, `${path}.metric`, "must be a supported optimization metric");
  finiteNumber(value.value, `${path}.value`, errors);
  safeInteger(value.exampleCount, `${path}.exampleCount`, errors, 1);
}

function validateDevelopment(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["baseline", "modified", "orientedImprovement", "exampleCount"], errors);
  validateSummary(value.baseline, `${path}.baseline`, errors);
  validateSummary(value.modified, `${path}.modified`, errors);
  finiteNumber(value.orientedImprovement, `${path}.orientedImprovement`, errors);
  safeInteger(value.exampleCount, `${path}.exampleCount`, errors, 1);
}

function validateRegressionCheck(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["name", "baseline", "modified", "orientedWorsening", "maxWorsening", "passed"], errors);
  nonEmptyString(value.name, `${path}.name`, errors);
  validateSummary(value.baseline, `${path}.baseline`, errors);
  validateSummary(value.modified, `${path}.modified`, errors);
  finiteNumber(value.orientedWorsening, `${path}.orientedWorsening`, errors);
  finiteNumber(value.maxWorsening, `${path}.maxWorsening`, errors, 0);
  if (typeof value.passed !== "boolean") add(errors, `${path}.passed`, "must be a boolean");
}

function validateRegressionChecks(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value)) { add(errors, path, "must be an array"); return; }
  value.forEach((entry, index) => validateRegressionCheck(entry, `${path}[${index}]`, errors));
}

function validateSingleIntervention(value: unknown, path: string, errors: ValidationIssue[]): void {
  validateOptimizationInterventions([value], path, errors);
}

function validateOptimizationInterventions(value: unknown, path: string, errors: ValidationIssue[]): void {
  appendNested(errors, validateInterventionSpecs(value), path);
  if (Array.isArray(value)) value.forEach((item, index) => {
    if (isRecord(item) && !OPTIMIZATION_INTERVENTION_KINDS.includes(item.kind as typeof OPTIMIZATION_INTERVENTION_KINDS[number])) {
      add(errors, `${path}[${index}].kind`, "is not generated by the optimizer");
    }
  });
}

function validateIteration(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["iteration", "candidateId", "candidate", "development", "developmentRegressionChecks", "decision", "rejectionReason", "selected"], errors);
  safeInteger(value.iteration, `${path}.iteration`, errors, 1);
  nonEmptyString(value.candidateId, `${path}.candidateId`, errors);
  validateSingleIntervention(value.candidate, `${path}.candidate`, errors);
  validateDevelopment(value.development, `${path}.development`, errors);
  validateRegressionChecks(value.developmentRegressionChecks, `${path}.developmentRegressionChecks`, errors);
  if (value.decision !== "accepted" && value.decision !== "rejected") add(errors, `${path}.decision`, "must be accepted or rejected");
  if (value.rejectionReason === null) {
    // A null rejection reason is explicit in the wire contract.
  } else if (!isRecord(value.rejectionReason)) add(errors, `${path}.rejectionReason`, "must be an object or null");
  else {
    propertiesAt(value.rejectionReason, `${path}.rejectionReason`, ["code", "message"], errors);
    nonEmptyString(value.rejectionReason.code, `${path}.rejectionReason.code`, errors);
    nonEmptyString(value.rejectionReason.message, `${path}.rejectionReason.message`, errors);
  }
  if (value.selected !== true) add(errors, `${path}.selected`, "must be true");
}

function validateIterations(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value)) { add(errors, path, "must be an array"); return; }
  value.forEach((entry, index) => validateIteration(entry, `${path}[${index}]`, errors));
}

function validateDevelopmentRanking(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["iteration", "candidateId", "candidate", "development", "developmentRegressionChecks", "rank", "selected", "decisionReasonCode"], errors);
  safeInteger(value.iteration, `${path}.iteration`, errors, 1);
  nonEmptyString(value.candidateId, `${path}.candidateId`, errors);
  validateSingleIntervention(value.candidate, `${path}.candidate`, errors);
  validateDevelopment(value.development, `${path}.development`, errors);
  validateRegressionChecks(value.developmentRegressionChecks, `${path}.developmentRegressionChecks`, errors);
  safeInteger(value.rank, `${path}.rank`, errors, 1);
  if (typeof value.selected !== "boolean") add(errors, `${path}.selected`, "must be a boolean");
  nonEmptyString(value.decisionReasonCode, `${path}.decisionReasonCode`, errors);
}

function validateDevelopmentRankings(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value)) { add(errors, path, "must be an array"); return; }
  value.forEach((entry, index) => validateDevelopmentRanking(entry, `${path}[${index}]`, errors));
}

function validateCandidateRejections(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value)) { add(errors, path, "must be an array"); return; }
  if (value.length > 64) add(errors, path, "must contain at most 64 entries");
  value.forEach((entry, index) => {
    const entryPath = `${path}[${index}]`;
    if (!isRecord(entry)) { add(errors, entryPath, "must be an object"); return; }
    propertiesAt(entry, entryPath, ["iteration", "candidateId", "candidate", "reason"], errors);
    safeInteger(entry.iteration, `${entryPath}.iteration`, errors, 1, 8);
    nonEmptyString(entry.candidateId, `${entryPath}.candidateId`, errors);
    validateSingleIntervention(entry.candidate, `${entryPath}.candidate`, errors);
    if (!isRecord(entry.reason)) { add(errors, `${entryPath}.reason`, "must be an object"); return; }
    propertiesAt(entry.reason, `${entryPath}.reason`, ["code", "message"], errors);
    if (entry.reason.code !== "INVALID_REQUEST" && entry.reason.code !== "INTERNAL_ERROR" && entry.reason.code !== "OPERATION_UNSUPPORTED") {
      add(errors, `${entryPath}.reason.code`, "must be a recoverable candidate error code");
    }
    nonEmptyString(entry.reason.message, `${entryPath}.reason.message`, errors);
    if (typeof entry.reason.message === "string" && entry.reason.message.length > 2048) add(errors, `${entryPath}.reason.message`, "must not exceed 2048 characters");
  });
}

function validateCheckpointContent(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["algorithm", "files", "sha256"], errors);
  if (value.algorithm !== "sha256") add(errors, `${path}.algorithm`, "must equal sha256");
  if (typeof value.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(value.sha256)) add(errors, `${path}.sha256`, "must be a lowercase SHA-256 digest in hexadecimal");
  if (!Array.isArray(value.files) || value.files.length < 1 || value.files.length > 64) {
    add(errors, `${path}.files`, "must contain between 1 and 64 checkpoint files");
    return;
  }
  const names = new Set<string>();
  value.files.forEach((entry, index) => {
    const entryPath = `${path}.files[${index}]`;
    if (!isRecord(entry)) { add(errors, entryPath, "must be an object"); return; }
    propertiesAt(entry, entryPath, ["file", "sizeBytes", "sha256"], errors);
    if (typeof entry.file !== "string" || !entry.file || entry.file.length > 1024 || entry.file.startsWith("/") || entry.file.includes("\\") || entry.file.split("/").some((part) => !part || part === "." || part === "..")) {
      add(errors, `${entryPath}.file`, "must be a normalized relative path");
    } else if (names.has(entry.file)) add(errors, `${entryPath}.file`, "must be unique within the checkpoint identity");
    else names.add(entry.file);
    safeInteger(entry.sizeBytes, `${entryPath}.sizeBytes`, errors, 0);
    if (typeof entry.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(entry.sha256)) add(errors, `${entryPath}.sha256`, "must be a lowercase SHA-256 digest in hexadecimal");
  });
}

function validateHeldOutStatistics(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["method", "alpha", "seed", "resamples", "sampleCount", "pValue", "oneSidedLowerConfidenceBound"], errors);
  nonEmptyString(value.method, `${path}.method`, errors);
  finiteNumber(value.alpha, `${path}.alpha`, errors, 0.0001, undefined, 0.05);
  safeInteger(value.seed, `${path}.seed`, errors, 0);
  safeInteger(value.resamples, `${path}.resamples`, errors, 128, MAX_RESAMPLES);
  safeInteger(value.sampleCount, `${path}.sampleCount`, errors, 1);
  if (value.pValue === null) {
    if (typeof value.sampleCount === "number" && value.sampleCount >= 2) add(errors, `${path}.pValue`, "must be numeric when sampleCount is at least 2");
  } else finiteNumber(value.pValue, `${path}.pValue`, errors, 0, undefined, 1);
  if (value.oneSidedLowerConfidenceBound === null) {
    if (typeof value.sampleCount === "number" && value.sampleCount >= 2) add(errors, `${path}.oneSidedLowerConfidenceBound`, "must be numeric when sampleCount is at least 2");
  } else finiteNumber(value.oneSidedLowerConfidenceBound, `${path}.oneSidedLowerConfidenceBound`, errors);
}

function validateHeldOut(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object or null"); return; }
  propertiesAt(value, path, ["baseline", "modified", "pairedImprovements", "orientedImprovement", "minimumHeldOutImprovement", "objectivePassed", "statistics"], errors);
  validateSummary(value.baseline, `${path}.baseline`, errors);
  validateSummary(value.modified, `${path}.modified`, errors);
  if (!Array.isArray(value.pairedImprovements)) add(errors, `${path}.pairedImprovements`, "must be an array of finite numeric deltas");
  else value.pairedImprovements.forEach((item, index) => finiteNumber(item, `${path}.pairedImprovements[${index}]`, errors));
  finiteNumber(value.orientedImprovement, `${path}.orientedImprovement`, errors);
  finiteNumber(value.minimumHeldOutImprovement, `${path}.minimumHeldOutImprovement`, errors, 0);
  if (typeof value.objectivePassed !== "boolean") add(errors, `${path}.objectivePassed`, "must be a boolean");
  validateHeldOutStatistics(value.statistics, `${path}.statistics`, errors);
}

function validateHeldOutRegressionSet(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["name", "baseline", "modified", "orientedWorsening", "maxWorsening", "passed"], errors);
  nonEmptyString(value.name, `${path}.name`, errors);
  validateSummary(value.baseline, `${path}.baseline`, errors);
  validateSummary(value.modified, `${path}.modified`, errors);
  finiteNumber(value.orientedWorsening, `${path}.orientedWorsening`, errors);
  finiteNumber(value.maxWorsening, `${path}.maxWorsening`, errors, 0);
  if (typeof value.passed !== "boolean") add(errors, `${path}.passed`, "must be a boolean");
}

function validateHeldOutRegressionSets(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value)) { add(errors, path, "must be an array"); return; }
  value.forEach((entry, index) => validateHeldOutRegressionSet(entry, `${path}[${index}]`, errors));
}

function validateStatisticalSupport(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["status", "method", "alpha", "seed", "resamples", "sampleCount", "pValue", "oneSidedLowerConfidenceBound", "assumptions"], errors);
  if (!SUPPORT_STATUSES.includes(value.status as OptimizationStatisticalSupport["status"])) add(errors, `${path}.status`, "must be supported, not-supported, or unverified");
  nonEmptyString(value.method, `${path}.method`, errors);
  finiteNumber(value.alpha, `${path}.alpha`, errors, 0.0001, undefined, 0.05);
  safeInteger(value.seed, `${path}.seed`, errors, 0);
  safeInteger(value.resamples, `${path}.resamples`, errors, 128, MAX_RESAMPLES);
  safeInteger(value.sampleCount, `${path}.sampleCount`, errors, 0);
  if (value.pValue === null) {
    if (value.status !== "unverified") add(errors, `${path}.pValue`, "must be numeric when statistical support is verified");
  } else finiteNumber(value.pValue, `${path}.pValue`, errors, 0, undefined, 1);
  if (value.oneSidedLowerConfidenceBound === null) {
    if (value.status !== "unverified") add(errors, `${path}.oneSidedLowerConfidenceBound`, "must be numeric when statistical support is verified");
  } else finiteNumber(value.oneSidedLowerConfidenceBound, `${path}.oneSidedLowerConfidenceBound`, errors);
  stringArray(value.assumptions, `${path}.assumptions`, errors);
}

function validateProvenanceSet(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["name", "dataset"], errors);
  nonEmptyString(value.name, `${path}.name`, errors);
  validateDatasetDescriptor(value.dataset, `${path}.dataset`, errors);
}

function validateProvenanceSets(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value)) { add(errors, path, "must be an array"); return; }
  value.forEach((entry, index) => validateProvenanceSet(entry, `${path}[${index}]`, errors));
}

function validateDatasetProvenance(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["development", "developmentRegressionSets", "heldOut", "heldOutRegressionSets"], errors);
  validateDatasetDescriptor(value.development, `${path}.development`, errors);
  validateProvenanceSets(value.developmentRegressionSets, `${path}.developmentRegressionSets`, errors);
  validateDatasetDescriptor(value.heldOut, `${path}.heldOut`, errors);
  validateProvenanceSets(value.heldOutRegressionSets, `${path}.heldOutRegressionSets`, errors);
}

function validateResultObjective(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, ["metric", "direction", "minimumHeldOutImprovement"], errors);
  if (!METRICS.includes(value.metric as OptimizationMetric)) add(errors, `${path}.metric`, "must be a supported optimization metric");
  validateDirection(value.direction, `${path}.direction`, errors);
  finiteNumber(value.minimumHeldOutImprovement, `${path}.minimumHeldOutImprovement`, errors, 0);
}

export function validateOptimizationResult(input: unknown): ValidationResult<OptimizationResult> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  propertiesAt(input, "$", ["schemaVersion", "operation", "optimizationId", "modelId", "sourceCheckpoint", "backend", "status", "objective", "iterations", "developmentRankings", "candidateRejections", "proposedInterventions", "acceptedInterventions", "datasetProvenance", "heldOut", "heldOutRegressionSets", "statisticalSupport", "checkpointMutation", "resourceUsage", "warnings", "limitations"], errors);
  if (input.schemaVersion !== OPTIMIZATION_RESULT_SCHEMA_VERSION) add(errors, "$.schemaVersion", `must equal ${OPTIMIZATION_RESULT_SCHEMA_VERSION}`);
  if (input.operation !== "autonomous-optimization") add(errors, "$.operation", "must equal autonomous-optimization");
  nonEmptyString(input.optimizationId, "$.optimizationId", errors);
  nonEmptyString(input.modelId, "$.modelId", errors);
  validateCheckpointContent(input.sourceCheckpoint, "$.sourceCheckpoint", errors);
  if (input.backend !== "pytorch-cpu") add(errors, "$.backend", "must equal pytorch-cpu");
  if (input.status !== "accepted" && input.status !== "rejected" && input.status !== "no-candidate") add(errors, "$.status", "must be accepted, rejected, or no-candidate");
  validateResultObjective(input.objective, "$.objective", errors);
  validateIterations(input.iterations, "$.iterations", errors);
  validateDevelopmentRankings(input.developmentRankings, "$.developmentRankings", errors);
  validateCandidateRejections(input.candidateRejections, "$.candidateRejections", errors);
  validateOptimizationInterventions(input.proposedInterventions, "$.proposedInterventions", errors);
  validateOptimizationInterventions(input.acceptedInterventions, "$.acceptedInterventions", errors);
  validateDatasetProvenance(input.datasetProvenance, "$.datasetProvenance", errors);
  if (input.heldOut === null) {
    if (input.status !== "no-candidate") add(errors, "$.heldOut", "may be null only when status is no-candidate");
  } else validateHeldOut(input.heldOut, "$.heldOut", errors);
  validateHeldOutRegressionSets(input.heldOutRegressionSets, "$.heldOutRegressionSets", errors);
  validateStatisticalSupport(input.statisticalSupport, "$.statisticalSupport", errors);
  if (!isRecord(input.checkpointMutation)) add(errors, "$.checkpointMutation", "must be an object");
  else {
    propertiesAt(input.checkpointMutation, "$.checkpointMutation", ["occurred", "originalPreserved", "artifactKind"], errors);
    if (input.checkpointMutation.occurred !== false) add(errors, "$.checkpointMutation.occurred", "must be false");
    if (input.checkpointMutation.originalPreserved !== true) add(errors, "$.checkpointMutation.originalPreserved", "must be true");
    if (input.checkpointMutation.artifactKind !== "runtime-intervention-config") add(errors, "$.checkpointMutation.artifactKind", "must be runtime-intervention-config");
  }
  if (!isRecord(input.resourceUsage)) add(errors, "$.resourceUsage", "must be an object");
  else {
    propertiesAt(input.resourceUsage, "$.resourceUsage", ["forwardPasses", "modelLoads", "elapsedMs"], errors);
    safeInteger(input.resourceUsage.forwardPasses, "$.resourceUsage.forwardPasses", errors, 0);
    safeInteger(input.resourceUsage.modelLoads, "$.resourceUsage.modelLoads", errors, 0);
    finiteNumber(input.resourceUsage.elapsedMs, "$.resourceUsage.elapsedMs", errors, 0);
  }
  stringArray(input.warnings, "$.warnings", errors);
  stringArray(input.limitations, "$.limitations", errors);
  if (input.status === "no-candidate") {
    if (input.heldOut !== null) add(errors, "$.heldOut", "must be null when no candidate was evaluated on held-out data");
    if (Array.isArray(input.heldOutRegressionSets) && input.heldOutRegressionSets.length > 0) add(errors, "$.heldOutRegressionSets", "must be empty when no candidate was evaluated on held-out data");
    if (isRecord(input.statisticalSupport) && input.statisticalSupport.status !== "unverified") add(errors, "$.statisticalSupport.status", "must be unverified when no candidate was evaluated on held-out data");
    if (isRecord(input.statisticalSupport) && input.statisticalSupport.pValue !== null) add(errors, "$.statisticalSupport.pValue", "must be null when no candidate was evaluated on held-out data");
    if (isRecord(input.statisticalSupport) && input.statisticalSupport.oneSidedLowerConfidenceBound !== null) add(errors, "$.statisticalSupport.oneSidedLowerConfidenceBound", "must be null when no candidate was evaluated on held-out data");
  } else if (input.status === "accepted" || input.status === "rejected") {
    if (input.heldOut === null) add(errors, "$.heldOut", "must contain held-out measurements after evaluating a candidate");
    if (Array.isArray(input.heldOutRegressionSets) && input.heldOutRegressionSets.length === 0) add(errors, "$.heldOutRegressionSets", "must contain at least one held-out regression set after evaluating a candidate");
  }
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as OptimizationResult, errors };
}
