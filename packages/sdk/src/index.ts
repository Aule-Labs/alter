import {
  validateExperimentArtifact as validateSharedArtifact,
  type EngineError,
  type EngineErrorCode,
  type ExperimentArtifact,
  type ExperimentResult,
  type ExperimentSpec,
  type ModelManifest,
  type ValidationIssue,
  type ValidationResult,
} from "@alter/shared";

export type {
  BackendCapabilities,
  EngineError,
  EngineErrorCode,
  ExperimentArtifact,
  ExperimentProgress,
  ExperimentResult,
  ExperimentSpec,
  ModelManifest,
  ResourceBudget,
  SessionDescriptor,
  TensorDescriptor,
} from "@alter/shared";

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
