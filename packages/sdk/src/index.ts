import {
  validateCheckpointExportRequestV1 as validateSharedCheckpointExportRequestV1,
  validateCheckpointExportResultV1 as validateSharedCheckpointExportResultV1,
  validateCheckpointHistoryV1 as validateSharedCheckpointHistoryV1,
  validateExperimentArtifact as validateSharedArtifact,
  validateFrameworkSupportMatrix as validateSharedSupportMatrix,
  validateOptimizationRequest as validateSharedOptimizationRequest,
  validateOptimizationResult as validateSharedOptimizationResult,
  type EngineError,
  type EngineErrorCode,
  type ExperimentArtifact,
  type ExperimentResult,
  type ExperimentSpec,
  type CheckpointExportRequestV1,
  type CheckpointExportResultV1,
  type CheckpointHistoryV1,
  type FrameworkSupportMatrix,
  type ModelManifest,
  type OptimizationRequest,
  type OptimizationResult,
  type ValidationIssue,
  type ValidationResult,
} from "@alter/shared";

export type {
  BackendCapabilities,
  CheckpointExportRequestV1,
  CheckpointExportResultV1,
  CheckpointHistoryV1,
  CheckpointHistoryObjectiveV1,
  CheckpointHistoryRegressionV1,
  CheckpointModificationRecordV1,
  EngineError,
  EngineErrorCode,
  EvaluationMetric,
  EvaluationSpec,
  ExperimentArtifact,
  ExperimentProgress,
  ExperimentResult,
  ExperimentSpec,
  FrameworkCapabilityId,
  FrameworkCapabilitySupport,
  FrameworkEvidenceKind,
  FrameworkEvidenceOutcome,
  FrameworkSupportEntry,
  FrameworkSupportMatrix,
  FrameworkSupportResourceLimits,
  FrameworkSupportStatus,
  FrameworkVerificationEvidence,
  GpuMemoryScope,
  InterventionKind,
  InterventionSpec,
  ModelManifest,
  OptimizationDatasetDescriptor,
  OptimizationDatasetProvenance,
  OptimizationDevelopmentEvaluation,
  OptimizationDevelopmentRanking,
  OptimizationDirection,
  OptimizationEvaluationSet,
  OptimizationEvaluationSpec,
  OptimizationEvaluationSummary,
  OptimizationHeldOutEvaluation,
  OptimizationHeldOutRegressionSet,
  OptimizationIteration,
  OptimizationInterventionKind,
  OptimizationInterventionSpec,
  OptimizationMetric,
  OptimizationRegressionCheck,
  OptimizationRegressionSetSpec,
  OptimizationRequest,
  OptimizationResult,
  OptimizationSearchSpace,
  OptimizationStatisticalSupport,
  ResourceBudget,
  ResourceLimitEnforcement,
  RemoteOperation,
  SessionDescriptor,
  TensorDescriptor,
} from "@alter/shared";

export { CHECKPOINT_EXPORT_REQUEST_SCHEMA_VERSION, CHECKPOINT_EXPORT_RESULT_SCHEMA_VERSION, CHECKPOINT_HISTORY_SCHEMA_VERSION, FRAMEWORK_CAPABILITY_IDS, FRAMEWORK_SUPPORT_MATRIX_SCHEMA_VERSION, INTERVENTION_KINDS, OPTIMIZATION_INTERVENTION_KINDS, OPTIMIZATION_REQUEST_SCHEMA_VERSION, OPTIMIZATION_RESULT_SCHEMA_VERSION } from "@alter/shared";

/** Minimal interface for a future client or local-engine adapter; this package does not implement transport. */
export interface AlterBackend {
  getCapabilities(): Promise<import("@alter/shared").BackendCapabilities>;
  inspect(model: ModelSource): Promise<ModelManifest>;
  runExperiment(experiment: ExperimentSpec): Promise<ExperimentResult>;
}

export type ModelSource =
  | { kind: "path"; path: string }
  | { kind: "bytes"; bytes: Uint8Array; fileName: string };

export interface ArtifactValidation {
  valid: boolean;
  errors: ValidationIssue[];
}

/** Validate an object using the same versioned rules as Alter's shared contract package. */
export function validateExperimentArtifact(input: unknown): ArtifactValidation {
  const result: ValidationResult<ExperimentArtifact> = validateSharedArtifact(input);
  return { valid: result.valid, errors: result.errors };
}

export interface FrameworkSupportMatrixValidation {
  valid: boolean;
  errors: ValidationIssue[];
}

/** Validate a path-free framework/model capability declaration with the shared rules. */
export function validateFrameworkSupportMatrix(input: unknown): FrameworkSupportMatrixValidation {
  const result: ValidationResult<FrameworkSupportMatrix> = validateSharedSupportMatrix(input);
  return { valid: result.valid, errors: result.errors };
}

export class FrameworkSupportMatrixValidationError extends Error {
  readonly issues: ValidationIssue[];

  constructor(issues: ValidationIssue[]) {
    super(`Invalid Alter framework support matrix: ${issues.map((issue) => `${issue.path} ${issue.message}`).join("; ")}`);
    this.name = "FrameworkSupportMatrixValidationError";
    this.issues = issues;
  }
}

function parseJsonWithoutDuplicateKeys(json: string): unknown {
  let offset = 0;
  const whitespace = () => { while (offset < json.length && /\s/.test(json[offset])) offset += 1; };
  const fail = (message: string): never => { throw new SyntaxError(`${message} at position ${offset}`); };
  const parseString = (): string => {
    if (json[offset] !== '"') return fail("Expected a JSON string");
    const start = offset;
    offset += 1;
    while (offset < json.length) {
      const character = json[offset];
      if (character === '"') {
        offset += 1;
        try {
          return JSON.parse(json.slice(start, offset)) as string;
        } catch {
          return fail("Invalid JSON string");
        }
      }
      if (character === "\\") {
        offset += 2;
        continue;
      }
      if (character.charCodeAt(0) < 0x20) return fail("Unescaped control character in JSON string");
      offset += 1;
    }
    return fail("Unterminated JSON string");
  };
  const parseValue = (path: string): void => {
    whitespace();
    const character = json[offset];
    if (character === "{") {
      parseObject(path);
      return;
    }
    if (character === "[") {
      parseArray(path);
      return;
    }
    if (character === '"') {
      parseString();
      return;
    }
    if (character === "t" && json.startsWith("true", offset)) { offset += 4; return; }
    if (character === "f" && json.startsWith("false", offset)) { offset += 5; return; }
    if (character === "n" && json.startsWith("null", offset)) { offset += 4; return; }
    const numberPattern = /-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/y;
    numberPattern.lastIndex = offset;
    const number = numberPattern.exec(json);
    if (number) {
      offset = numberPattern.lastIndex;
      return;
    }
    return fail(`Expected a JSON value at ${path}`);
  };
  const parseObject = (path: string): void => {
    offset += 1;
    whitespace();
    if (json[offset] === "}") { offset += 1; return; }
    const keys = new Set<string>();
    while (offset < json.length) {
      whitespace();
      const key = parseString();
      if (keys.has(key)) return fail(`Duplicate JSON property ${JSON.stringify(key)} at ${path}`);
      keys.add(key);
      whitespace();
      if (json[offset] !== ":") return fail("Expected ':' after JSON object key");
      offset += 1;
      parseValue(`${path}.${key}`);
      whitespace();
      if (json[offset] === "}") { offset += 1; return; }
      if (json[offset] !== ",") return fail("Expected ',' or '}' in JSON object");
      offset += 1;
    }
    return fail("Unterminated JSON object");
  };
  const parseArray = (path: string): void => {
    offset += 1;
    whitespace();
    if (json[offset] === "]") { offset += 1; return; }
    let index = 0;
    while (offset < json.length) {
      parseValue(`${path}[${index}]`);
      index += 1;
      whitespace();
      if (json[offset] === "]") { offset += 1; return; }
      if (json[offset] !== ",") return fail("Expected ',' or ']' in JSON array");
      offset += 1;
    }
    return fail("Unterminated JSON array");
  };

  parseValue("$");
  whitespace();
  if (offset !== json.length) return fail("Unexpected trailing content after JSON value");
  return JSON.parse(json) as unknown;
}

/** Parse JSON or validate an object, returning a typed matrix or a useful error. */
export function parseFrameworkSupportMatrix(input: string | unknown): FrameworkSupportMatrix {
  let value: unknown = input;
  if (typeof input === "string") {
    try {
      value = parseJsonWithoutDuplicateKeys(input);
    } catch (error) {
      const message = error instanceof Error ? error.message : "invalid JSON";
      throw new FrameworkSupportMatrixValidationError([{ path: "$", message: `is not valid JSON: ${message}` }]);
    }
  }
  const result = validateSharedSupportMatrix(value);
  if (!result.valid || !result.value) throw new FrameworkSupportMatrixValidationError(result.errors);
  return result.value;
}

export interface OptimizationRequestValidation {
  valid: boolean;
  errors: ValidationIssue[];
}

export function validateOptimizationRequest(input: unknown): OptimizationRequestValidation {
  const result: ValidationResult<OptimizationRequest> = validateSharedOptimizationRequest(input);
  return { valid: result.valid, errors: result.errors };
}

export class OptimizationRequestValidationError extends Error {
  readonly issues: ValidationIssue[];

  constructor(issues: ValidationIssue[]) {
    super(`Invalid Alter optimization request: ${issues.map((issue) => `${issue.path} ${issue.message}`).join("; ")}`);
    this.name = "OptimizationRequestValidationError";
    this.issues = issues;
  }
}

export function parseOptimizationRequest(input: string | unknown): OptimizationRequest {
  let value: unknown = input;
  if (typeof input === "string") {
    try {
      value = parseJsonWithoutDuplicateKeys(input);
    } catch (error) {
      const message = error instanceof Error ? error.message : "invalid JSON";
      throw new OptimizationRequestValidationError([{ path: "$", message: `is not valid JSON: ${message}` }]);
    }
  }
  const result = validateSharedOptimizationRequest(value);
  if (!result.valid || !result.value) throw new OptimizationRequestValidationError(result.errors);
  return result.value;
}

export interface OptimizationResultValidation {
  valid: boolean;
  errors: ValidationIssue[];
}

export function validateOptimizationResult(input: unknown): OptimizationResultValidation {
  const result: ValidationResult<OptimizationResult> = validateSharedOptimizationResult(input);
  return { valid: result.valid, errors: result.errors };
}

export class OptimizationResultValidationError extends Error {
  readonly issues: ValidationIssue[];

  constructor(issues: ValidationIssue[]) {
    super(`Invalid Alter optimization result: ${issues.map((issue) => `${issue.path} ${issue.message}`).join("; ")}`);
    this.name = "OptimizationResultValidationError";
    this.issues = issues;
  }
}

export function parseOptimizationResult(input: string | unknown): OptimizationResult {
  let value: unknown = input;
  if (typeof input === "string") {
    try {
      value = parseJsonWithoutDuplicateKeys(input);
    } catch (error) {
      const message = error instanceof Error ? error.message : "invalid JSON";
      throw new OptimizationResultValidationError([{ path: "$", message: `is not valid JSON: ${message}` }]);
    }
  }
  const result = validateSharedOptimizationResult(value);
  if (!result.valid || !result.value) throw new OptimizationResultValidationError(result.errors);
  return result.value;
}

export interface CheckpointExportRequestValidation {
  valid: boolean;
  errors: ValidationIssue[];
}

export function validateCheckpointExportRequest(input: unknown): CheckpointExportRequestValidation {
  const result: ValidationResult<CheckpointExportRequestV1> = validateSharedCheckpointExportRequestV1(input);
  return { valid: result.valid, errors: result.errors };
}

export class CheckpointExportRequestValidationError extends Error {
  readonly issues: ValidationIssue[];

  constructor(issues: ValidationIssue[]) {
    super(`Invalid Alter checkpoint export request: ${issues.map((issue) => `${issue.path} ${issue.message}`).join("; ")}`);
    this.name = "CheckpointExportRequestValidationError";
    this.issues = issues;
  }
}

export function parseCheckpointExportRequest(input: string | unknown): CheckpointExportRequestV1 {
  let value: unknown = input;
  if (typeof input === "string") {
    try {
      value = parseJsonWithoutDuplicateKeys(input);
    } catch (error) {
      const message = error instanceof Error ? error.message : "invalid JSON";
      throw new CheckpointExportRequestValidationError([{ path: "$", message: `is not valid JSON: ${message}` }]);
    }
  }
  const result = validateSharedCheckpointExportRequestV1(value);
  if (!result.valid || !result.value) throw new CheckpointExportRequestValidationError(result.errors);
  return result.value;
}

export interface CheckpointHistoryValidation {
  valid: boolean;
  errors: ValidationIssue[];
}

export function validateCheckpointHistory(input: unknown): CheckpointHistoryValidation {
  const result: ValidationResult<CheckpointHistoryV1> = validateSharedCheckpointHistoryV1(input);
  return { valid: result.valid, errors: result.errors };
}

export class CheckpointHistoryValidationError extends Error {
  readonly issues: ValidationIssue[];

  constructor(issues: ValidationIssue[]) {
    super(`Invalid Alter checkpoint history: ${issues.map((issue) => `${issue.path} ${issue.message}`).join("; ")}`);
    this.name = "CheckpointHistoryValidationError";
    this.issues = issues;
  }
}

export function parseCheckpointHistory(input: string | unknown): CheckpointHistoryV1 {
  let value: unknown = input;
  if (typeof input === "string") {
    try {
      value = parseJsonWithoutDuplicateKeys(input);
    } catch (error) {
      const message = error instanceof Error ? error.message : "invalid JSON";
      throw new CheckpointHistoryValidationError([{ path: "$", message: `is not valid JSON: ${message}` }]);
    }
  }
  const result = validateSharedCheckpointHistoryV1(value);
  if (!result.valid || !result.value) throw new CheckpointHistoryValidationError(result.errors);
  return result.value;
}

export interface CheckpointExportResultValidation {
  valid: boolean;
  errors: ValidationIssue[];
}

export function validateCheckpointExportResult(input: unknown): CheckpointExportResultValidation {
  const result: ValidationResult<CheckpointExportResultV1> = validateSharedCheckpointExportResultV1(input);
  return { valid: result.valid, errors: result.errors };
}

export class CheckpointExportResultValidationError extends Error {
  readonly issues: ValidationIssue[];

  constructor(issues: ValidationIssue[]) {
    super(`Invalid Alter checkpoint export result: ${issues.map((issue) => `${issue.path} ${issue.message}`).join("; ")}`);
    this.name = "CheckpointExportResultValidationError";
    this.issues = issues;
  }
}

export function parseCheckpointExportResult(input: string | unknown): CheckpointExportResultV1 {
  let value: unknown = input;
  if (typeof input === "string") {
    try {
      value = parseJsonWithoutDuplicateKeys(input);
    } catch (error) {
      const message = error instanceof Error ? error.message : "invalid JSON";
      throw new CheckpointExportResultValidationError([{ path: "$", message: `is not valid JSON: ${message}` }]);
    }
  }
  const result = validateSharedCheckpointExportResultV1(value);
  if (!result.valid || !result.value) throw new CheckpointExportResultValidationError(result.errors);
  return result.value;
}

export class ArtifactValidationError extends Error {
  readonly issues: ValidationIssue[];

  constructor(issues: ValidationIssue[]) {
    super(`Invalid Alter experiment artifact: ${issues.map((issue) => `${issue.path} ${issue.message}`).join("; ")}`);
    this.name = "ArtifactValidationError";
    this.issues = issues;
  }
}

/** Parse JSON or validate an already parsed value, returning a typed artifact or a useful error. */
export function parseExperimentArtifact(input: string | unknown): ExperimentArtifact {
  let value: unknown = input;
  if (typeof input === "string") {
    try {
      value = JSON.parse(input) as unknown;
    } catch (error) {
      const message = error instanceof Error ? error.message : "invalid JSON";
      throw new ArtifactValidationError([{ path: "$", message: `is not valid JSON: ${message}` }]);
    }
  }
  const result = validateSharedArtifact(value);
  if (!result.valid || !result.value) throw new ArtifactValidationError(result.errors);
  return result.value;
}

export const engineErrorCodes: readonly EngineErrorCode[] = [
  "MODEL_TOO_LARGE", "MODEL_FORMAT_UNSUPPORTED", "MODEL_ARCHITECTURE_UNSUPPORTED", "MODEL_INVALID",
  "TENSOR_INVALID", "BACKEND_UNAVAILABLE", "WEBGPU_UNAVAILABLE", "MEMORY_BUDGET_EXCEEDED",
  "GPU_DEVICE_LOST", "EXPERIMENT_TIMEOUT", "EXPERIMENT_CANCELLED", "OPERATION_UNSUPPORTED",
  "SESSION_NOT_CONNECTED", "SESSION_EXPIRED", "AUTHENTICATION_FAILED", "AUTHORIZATION_FAILED",
  "INVALID_REQUEST", "INTERNAL_ERROR",
];

/** Type helper for consumers who want to branch on a structured engine error. */
export function isEngineError(value: unknown): value is EngineError {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const error = value as Record<string, unknown>;
  return error.schemaVersion === "1.0" && typeof error.code === "string" && engineErrorCodes.includes(error.code as EngineErrorCode) && typeof error.message === "string" && typeof error.retryable === "boolean";
}
