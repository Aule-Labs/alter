import {
  ALTER_SCHEMA_VERSION,
  OPTIMIZATION_INTERVENTION_KINDS,
  type CheckpointExportRequestV1,
  type CheckpointExportResultV1,
  type CheckpointHistoryV1,
  type OptimizationDirection,
  type OptimizationMetric,
} from "./types.js";
import { validateInterventionSpecs, type ValidationIssue, type ValidationResult } from "./validation.js";

export const CHECKPOINT_HISTORY_SCHEMA_VERSION = ALTER_SCHEMA_VERSION;
export const CHECKPOINT_EXPORT_REQUEST_SCHEMA_VERSION = ALTER_SCHEMA_VERSION;
export const CHECKPOINT_EXPORT_RESULT_SCHEMA_VERSION = ALTER_SCHEMA_VERSION;

const METRICS: readonly OptimizationMetric[] = ["target-token-probability", "logit-difference", "cross-entropy"];
const DIRECTIONS: readonly OptimizationDirection[] = ["maximize", "minimize"];
const SHA256 = /^[0-9a-f]{64}$/;
const SAFE_BASENAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function add(errors: ValidationIssue[], path: string, message: string): void {
  errors.push({ path, message });
}

function allowedProperties(value: Record<string, unknown>, path: string, allowed: readonly string[], errors: ValidationIssue[]): void {
  const set = new Set(allowed);
  for (const key of Object.keys(value)) if (!set.has(key)) add(errors, `${path}.${key}`, "is not an allowed property");
}

function nonEmpty(value: unknown, path: string, errors: ValidationIssue[], maximum = 256): void {
  if (typeof value !== "string" || value.trim().length === 0) add(errors, path, "must be a non-empty string");
  else if (value.length > maximum) add(errors, path, `must not exceed ${maximum} characters`);
}

function sha256(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (typeof value !== "string" || !SHA256.test(value)) add(errors, path, "must be a lowercase SHA-256 digest in hexadecimal");
}

function finite(value: unknown, path: string, errors: ValidationIssue[], minimum?: number): void {
  if (typeof value !== "number" || !Number.isFinite(value)) add(errors, path, "must be a finite number");
  else if (minimum !== undefined && value < minimum) add(errors, path, `must be >= ${minimum}`);
}

function safeInteger(value: unknown, path: string, errors: ValidationIssue[], minimum = 0): void {
  if (!Number.isSafeInteger(value) || Number(value) < minimum) add(errors, path, `must be a safe integer >= ${minimum}`);
}

function validateCheckpointContent(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  allowedProperties(value, path, ["algorithm", "files", "sha256"], errors);
  if (value.algorithm !== "sha256") add(errors, `${path}.algorithm`, "must equal sha256");
  sha256(value.sha256, `${path}.sha256`, errors);
  if (!Array.isArray(value.files) || value.files.length < 1 || value.files.length > 64) {
    add(errors, `${path}.files`, "must contain between 1 and 64 checkpoint files");
    return;
  }
  const names = new Set<string>();
  value.files.forEach((file, index) => {
    const filePath = `${path}.files[${index}]`;
    if (!isRecord(file)) { add(errors, filePath, "must be an object"); return; }
    allowedProperties(file, filePath, ["file", "sizeBytes", "sha256"], errors);
    if (typeof file.file !== "string" || file.file.length === 0 || file.file.length > 1024 || file.file.startsWith("/") || file.file.includes("\\") || file.file.split("/").some((part) => part.length === 0 || part === "." || part === "..")) {
      add(errors, `${filePath}.file`, "must be a normalized relative path");
    } else if (names.has(file.file)) add(errors, `${filePath}.file`, "must be unique within the checkpoint identity");
    else names.add(file.file);
    safeInteger(file.sizeBytes, `${filePath}.sizeBytes`, errors);
    sha256(file.sha256, `${filePath}.sha256`, errors);
  });
}

function validateSummary(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  allowedProperties(value, path, ["metric", "value", "exampleCount"], errors);
  if (!METRICS.includes(value.metric as OptimizationMetric)) add(errors, `${path}.metric`, "must be a supported optimization metric");
  finite(value.value, `${path}.value`, errors);
  safeInteger(value.exampleCount, `${path}.exampleCount`, errors, 1);
}

function orientedImprovement(direction: OptimizationDirection, baseline: number, modified: number): number {
  return direction === "maximize" ? modified - baseline : baseline - modified;
}

function closeEnough(actual: number, expected: number): boolean {
  return Math.abs(actual - expected) <= 1e-10 * Math.max(1, Math.abs(actual), Math.abs(expected));
}

function validateObjective(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  allowedProperties(value, path, ["metric", "direction", "baseline", "modified", "orientedImprovement", "minimumImprovement", "passed"], errors);
  if (!METRICS.includes(value.metric as OptimizationMetric)) add(errors, `${path}.metric`, "must be a supported optimization metric");
  if (!DIRECTIONS.includes(value.direction as OptimizationDirection)) add(errors, `${path}.direction`, "must be maximize or minimize");
  validateSummary(value.baseline, `${path}.baseline`, errors);
  validateSummary(value.modified, `${path}.modified`, errors);
  finite(value.orientedImprovement, `${path}.orientedImprovement`, errors);
  finite(value.minimumImprovement, `${path}.minimumImprovement`, errors, 0);
  if (typeof value.passed !== "boolean") add(errors, `${path}.passed`, "must be a boolean");
  if (isRecord(value.baseline) && isRecord(value.modified) && DIRECTIONS.includes(value.direction as OptimizationDirection)) {
    if (value.baseline.metric !== value.metric || value.modified.metric !== value.metric) add(errors, path, "baseline and modified metrics must match metric");
    if (typeof value.baseline.value === "number" && Number.isFinite(value.baseline.value) && typeof value.modified.value === "number" && Number.isFinite(value.modified.value) && typeof value.orientedImprovement === "number" && Number.isFinite(value.orientedImprovement)) {
      const expected = orientedImprovement(value.direction as OptimizationDirection, value.baseline.value, value.modified.value);
      if (!closeEnough(value.orientedImprovement, expected)) add(errors, `${path}.orientedImprovement`, "must agree with the baseline, modified value, and direction");
      if (typeof value.minimumImprovement === "number" && typeof value.passed === "boolean" && value.passed !== (value.orientedImprovement >= value.minimumImprovement)) add(errors, `${path}.passed`, "must agree with the minimum improvement gate");
    }
  }
}

function validateRegression(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  allowedProperties(value, path, ["name", "metric", "direction", "baseline", "modified", "orientedWorsening", "maxWorsening", "passed"], errors);
  nonEmpty(value.name, `${path}.name`, errors, 128);
  if (!METRICS.includes(value.metric as OptimizationMetric)) add(errors, `${path}.metric`, "must be a supported optimization metric");
  if (!DIRECTIONS.includes(value.direction as OptimizationDirection)) add(errors, `${path}.direction`, "must be maximize or minimize");
  validateSummary(value.baseline, `${path}.baseline`, errors);
  validateSummary(value.modified, `${path}.modified`, errors);
  finite(value.orientedWorsening, `${path}.orientedWorsening`, errors);
  finite(value.maxWorsening, `${path}.maxWorsening`, errors, 0);
  if (typeof value.passed !== "boolean") add(errors, `${path}.passed`, "must be a boolean");
  if (isRecord(value.baseline) && isRecord(value.modified) && DIRECTIONS.includes(value.direction as OptimizationDirection)) {
    if (value.baseline.metric !== value.metric || value.modified.metric !== value.metric) add(errors, path, "baseline and modified metrics must match metric");
    if (typeof value.baseline.value === "number" && Number.isFinite(value.baseline.value) && typeof value.modified.value === "number" && Number.isFinite(value.modified.value) && typeof value.orientedWorsening === "number" && Number.isFinite(value.orientedWorsening)) {
      const expected = value.direction === "maximize" ? value.baseline.value - value.modified.value : value.modified.value - value.baseline.value;
      if (!closeEnough(value.orientedWorsening, expected)) add(errors, `${path}.orientedWorsening`, "must agree with the baseline, modified value, and direction");
      if (typeof value.maxWorsening === "number" && typeof value.passed === "boolean" && value.passed !== (value.orientedWorsening <= value.maxWorsening)) add(errors, `${path}.passed`, "must agree with the maximum worsening gate");
    }
  }
}

function validateModification(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  allowedProperties(value, path, ["modificationId", "sequence", "parentCheckpointSha256", "resultCheckpointSha256", "method", "evaluation", "decision", "reproducibility", "reversal"], errors);
  nonEmpty(value.modificationId, `${path}.modificationId`, errors, 256);
  safeInteger(value.sequence, `${path}.sequence`, errors, 1);
  sha256(value.parentCheckpointSha256, `${path}.parentCheckpointSha256`, errors);
  sha256(value.resultCheckpointSha256, `${path}.resultCheckpointSha256`, errors);

  if (!isRecord(value.method)) add(errors, `${path}.method`, "must be an object");
  else {
    allowedProperties(value.method, `${path}.method`, ["kind", "configuration"], errors);
    if (value.method.kind !== "gpt2-exact-weight-transform") add(errors, `${path}.method.kind`, "must equal gpt2-exact-weight-transform");
    const intervention = validateInterventionSpecs([value.method.configuration]);
    for (const issue of intervention.errors) {
      const rewrittenPath = issue.path.replace(/^\$\[0\]/, `${path}.method.configuration`).replace(/^\$/, `${path}.method.configuration`);
      add(errors, rewrittenPath, issue.message);
    }
    if (isRecord(value.method.configuration) && !OPTIMIZATION_INTERVENTION_KINDS.includes(value.method.configuration.kind as typeof OPTIMIZATION_INTERVENTION_KINDS[number])) {
      add(errors, `${path}.method.configuration.kind`, "must be an intervention generated by the optimizer");
    }
  }

  if (!isRecord(value.evaluation)) add(errors, `${path}.evaluation`, "must be an object");
  else {
    allowedProperties(value.evaluation, `${path}.evaluation`, ["scope", "objective", "regressionSets"], errors);
    if (value.evaluation.scope !== "development" && value.evaluation.scope !== "held-out") add(errors, `${path}.evaluation.scope`, "must be development or held-out");
    validateObjective(value.evaluation.objective, `${path}.evaluation.objective`, errors);
    if (!Array.isArray(value.evaluation.regressionSets)) add(errors, `${path}.evaluation.regressionSets`, "must be an array");
    else {
      const names = new Set<string>();
      value.evaluation.regressionSets.forEach((entry, index) => {
        validateRegression(entry, `${path}.evaluation.regressionSets[${index}]`, errors);
        if (isRecord(entry) && typeof entry.name === "string") {
          if (names.has(entry.name)) add(errors, `${path}.evaluation.regressionSets[${index}].name`, "must be unique");
          names.add(entry.name);
        }
      });
    }
  }

  if (!isRecord(value.decision)) add(errors, `${path}.decision`, "must be an object");
  else {
    allowedProperties(value.decision, `${path}.decision`, ["status", "reason"], errors);
    if (value.decision.status !== "accepted" && value.decision.status !== "rejected") add(errors, `${path}.decision.status`, "must be accepted or rejected");
    nonEmpty(value.decision.reason, `${path}.decision.reason`, errors, 2048);
  }

  if (!isRecord(value.reproducibility)) add(errors, `${path}.reproducibility`, "must be an object");
  else {
    allowedProperties(value.reproducibility, `${path}.reproducibility`, ["optimizationId", "requestSha256", "resultSha256"], errors);
    nonEmpty(value.reproducibility.optimizationId, `${path}.reproducibility.optimizationId`, errors);
    sha256(value.reproducibility.requestSha256, `${path}.reproducibility.requestSha256`, errors);
    sha256(value.reproducibility.resultSha256, `${path}.reproducibility.resultSha256`, errors);
  }

  if (!isRecord(value.reversal)) add(errors, `${path}.reversal`, "must be an object");
  else {
    allowedProperties(value.reversal, `${path}.reversal`, ["strategy", "sourceCheckpointSha256"], errors);
    if (value.reversal.strategy !== "replay-from-source") add(errors, `${path}.reversal.strategy`, "must equal replay-from-source");
    sha256(value.reversal.sourceCheckpointSha256, `${path}.reversal.sourceCheckpointSha256`, errors);
  }

  if (value.decision && isRecord(value.decision) && value.evaluation && isRecord(value.evaluation)) {
    const status = value.decision.status;
    if (status === "accepted") {
      if (value.evaluation.scope !== "held-out") add(errors, `${path}.evaluation.scope`, "accepted modifications must be validated on held-out data");
      if (isRecord(value.evaluation.objective) && value.evaluation.objective.passed !== true) add(errors, `${path}.evaluation.objective.passed`, "must be true for an accepted modification");
      if (Array.isArray(value.evaluation.regressionSets) && value.evaluation.regressionSets.some((entry) => isRecord(entry) && entry.passed !== true)) add(errors, `${path}.evaluation.regressionSets`, "all regression sets must pass for an accepted modification");
      if (typeof value.parentCheckpointSha256 === "string" && value.resultCheckpointSha256 === value.parentCheckpointSha256) add(errors, `${path}.resultCheckpointSha256`, "accepted modifications must advance the checkpoint fingerprint");
    } else if (status === "rejected" && value.resultCheckpointSha256 !== value.parentCheckpointSha256) {
      add(errors, `${path}.resultCheckpointSha256`, "rejected modifications must leave the checkpoint fingerprint unchanged");
    }
  }
}

export function validateCheckpointExportRequestV1(input: unknown): ValidationResult<CheckpointExportRequestV1> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  allowedProperties(input, "$", ["schemaVersion", "exportId", "modelId", "optimizationId", "expectedSourceCheckpointSha256", "destinationName"], errors);
  if (input.schemaVersion !== CHECKPOINT_EXPORT_REQUEST_SCHEMA_VERSION) add(errors, "$.schemaVersion", `must equal ${CHECKPOINT_EXPORT_REQUEST_SCHEMA_VERSION}`);
  nonEmpty(input.exportId, "$.exportId", errors);
  nonEmpty(input.modelId, "$.modelId", errors);
  nonEmpty(input.optimizationId, "$.optimizationId", errors);
  sha256(input.expectedSourceCheckpointSha256, "$.expectedSourceCheckpointSha256", errors);
  if (typeof input.destinationName !== "string" || !SAFE_BASENAME.test(input.destinationName) || input.destinationName === "." || input.destinationName === "..") {
    add(errors, "$.destinationName", "must be a safe basename using letters, digits, dot, underscore, or dash");
  }
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as CheckpointExportRequestV1, errors };
}

export function validateCheckpointHistoryV1(input: unknown): ValidationResult<CheckpointHistoryV1> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  allowedProperties(input, "$", ["schemaVersion", "historyId", "modelId", "sourceCheckpoint", "currentCheckpoint", "modifications"], errors);
  if (input.schemaVersion !== CHECKPOINT_HISTORY_SCHEMA_VERSION) add(errors, "$.schemaVersion", `must equal ${CHECKPOINT_HISTORY_SCHEMA_VERSION}`);
  nonEmpty(input.historyId, "$.historyId", errors);
  nonEmpty(input.modelId, "$.modelId", errors);
  validateCheckpointContent(input.sourceCheckpoint, "$.sourceCheckpoint", errors);
  validateCheckpointContent(input.currentCheckpoint, "$.currentCheckpoint", errors);
  if (!Array.isArray(input.modifications)) add(errors, "$.modifications", "must be an array");
  else {
    if (input.modifications.length > 1024) add(errors, "$.modifications", "must contain at most 1024 entries");
    let currentFingerprint = isRecord(input.sourceCheckpoint) && typeof input.sourceCheckpoint.sha256 === "string" ? input.sourceCheckpoint.sha256 : "";
    let lastSequence = 0;
    const modificationIds = new Set<string>();
    input.modifications.forEach((entry, index) => {
      const path = `$.modifications[${index}]`;
      validateModification(entry, path, errors);
      if (!isRecord(entry)) return;
      if (typeof entry.modificationId === "string") {
        if (modificationIds.has(entry.modificationId)) add(errors, `${path}.modificationId`, "must be unique within history");
        modificationIds.add(entry.modificationId);
      }
      if (typeof entry.sequence === "number" && Number.isSafeInteger(entry.sequence)) {
        if (entry.sequence <= lastSequence) add(errors, `${path}.sequence`, "must increase strictly");
        lastSequence = entry.sequence;
      }
      if (entry.parentCheckpointSha256 !== currentFingerprint) add(errors, `${path}.parentCheckpointSha256`, "must equal the current checkpoint fingerprint before this entry");
      if (entry.decision && isRecord(entry.decision) && entry.decision.status === "accepted" && typeof entry.resultCheckpointSha256 === "string") currentFingerprint = entry.resultCheckpointSha256;
      if (isRecord(entry.reversal) && isRecord(input.sourceCheckpoint) && entry.reversal.sourceCheckpointSha256 !== input.sourceCheckpoint.sha256) {
        add(errors, `${path}.reversal.sourceCheckpointSha256`, "must equal history.sourceCheckpoint.sha256");
      }
    });
    if (isRecord(input.currentCheckpoint) && input.currentCheckpoint.sha256 !== currentFingerprint) add(errors, "$.currentCheckpoint.sha256", "must equal the source fingerprint advanced by accepted modifications");
  }
  if (isRecord(input.sourceCheckpoint) && isRecord(input.currentCheckpoint) && input.sourceCheckpoint.algorithm !== "sha256") add(errors, "$.sourceCheckpoint.algorithm", "must equal sha256");
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as CheckpointHistoryV1, errors };
}

export function validateCheckpointExportResultV1(input: unknown): ValidationResult<CheckpointExportResultV1> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  allowedProperties(input, "$", ["schemaVersion", "exportId", "modelId", "optimizationId", "sourceCheckpointSha256", "outputCheckpoint", "executionVerified", "maxAbsLogitDifference", "absoluteTolerance", "history"], errors);
  if (input.schemaVersion !== CHECKPOINT_EXPORT_RESULT_SCHEMA_VERSION) add(errors, "$.schemaVersion", `must equal ${CHECKPOINT_EXPORT_RESULT_SCHEMA_VERSION}`);
  nonEmpty(input.exportId, "$.exportId", errors);
  nonEmpty(input.modelId, "$.modelId", errors);
  nonEmpty(input.optimizationId, "$.optimizationId", errors);
  sha256(input.sourceCheckpointSha256, "$.sourceCheckpointSha256", errors);
  validateCheckpointContent(input.outputCheckpoint, "$.outputCheckpoint", errors);
  if (input.executionVerified !== true) add(errors, "$.executionVerified", "must be true for a successful export result");
  finite(input.maxAbsLogitDifference, "$.maxAbsLogitDifference", errors, 0);
  finite(input.absoluteTolerance, "$.absoluteTolerance", errors, 0);
  const history = validateCheckpointHistoryV1(input.history);
  for (const issue of history.errors) add(errors, issue.path === "$" ? "$.history" : `$.history${issue.path.slice(1)}`, issue.message);
  if (isRecord(input.history)) {
    if (input.history.modelId !== input.modelId) add(errors, "$.history.modelId", "must match modelId");
    if (isRecord(input.history.sourceCheckpoint) && input.history.sourceCheckpoint.sha256 !== input.sourceCheckpointSha256) add(errors, "$.history.sourceCheckpoint.sha256", "must match sourceCheckpointSha256");
    if (isRecord(input.history.currentCheckpoint) && isRecord(input.outputCheckpoint) && input.history.currentCheckpoint.sha256 !== input.outputCheckpoint.sha256) add(errors, "$.outputCheckpoint.sha256", "must match history.currentCheckpoint.sha256");
    const modifications = Array.isArray(input.history.modifications) ? input.history.modifications : [];
    const acceptedModifications = modifications.filter((entry) => isRecord(entry) && isRecord(entry.decision) && entry.decision.status === "accepted");
    const lastAccepted = acceptedModifications.at(-1);
    if (!isRecord(lastAccepted) || !isRecord(lastAccepted.reproducibility) || lastAccepted.reproducibility.optimizationId !== input.optimizationId) {
      add(errors, "$.history.modifications", "must end with an accepted modification for optimizationId");
    } else if (isRecord(input.outputCheckpoint) && lastAccepted.resultCheckpointSha256 !== input.outputCheckpoint.sha256) {
      add(errors, "$.history.modifications", "latest accepted modification must match outputCheckpoint.sha256");
    }
  }
  if (typeof input.maxAbsLogitDifference === "number" && Number.isFinite(input.maxAbsLogitDifference) && typeof input.absoluteTolerance === "number" && Number.isFinite(input.absoluteTolerance) && input.maxAbsLogitDifference > input.absoluteTolerance) {
    add(errors, "$.maxAbsLogitDifference", "must not exceed absoluteTolerance");
  }
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as CheckpointExportResultV1, errors };
}

export function validateCheckpointHistory(input: unknown): ValidationResult<CheckpointHistoryV1> {
  return validateCheckpointHistoryV1(input);
}

export function validateCheckpointExportRequest(input: unknown): ValidationResult<CheckpointExportRequestV1> {
  return validateCheckpointExportRequestV1(input);
}

export function validateCheckpointExportResult(input: unknown): ValidationResult<CheckpointExportResultV1> {
  return validateCheckpointExportResultV1(input);
}
