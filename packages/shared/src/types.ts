/** The first stable, JSON-serializable Alter contract revision. */
export const ALTER_SCHEMA_VERSION = "1.0" as const;

export type SchemaVersion = typeof ALTER_SCHEMA_VERSION;

export type BackendId = "pytorch-cpu" | "webgpu" | (string & {});
export type TensorDType =
  | "F64"
  | "F32"
  | "F16"
  | "BF16"
  | "I64"
  | "I32"
  | "I16"
  | "I8"
  | "U64"
  | "U32"
  | "U16"
  | "U8"
  | "BOOL";

export interface TensorDescriptor {
  name: string;
  shape: number[];
  dtype: TensorDType;
  elementCount: number;
  byteLength: number;
  layer?: number;
  component?: string;
}

/** Architecture values are reported only when they are present in model metadata. */
export interface ArchitectureDetails {
  modelType?: string;
  layers?: number;
  attentionHeads?: number;
  hiddenSize?: number;
  mlpSize?: number;
  vocabularySize?: number;
  contextLength?: number;
}

export interface ModelManifest {
  schemaVersion: SchemaVersion;
  modelId: string;
  displayName: string;
  architecture: string;
  format: string;
  parameterCount: number;
  tensorCount: number;
  totalFileBytes: number;
  supportedOperations: string[];
  fingerprint?: string;
  tensors: TensorDescriptor[];
  limitations: string[];
  architectureDetails?: ArchitectureDetails;
  estimatedExecutionBytes?: number;
}

export interface ResourceBudget {
  maxModelBytes: number;
  maxCpuBytes: number;
  maxGpuBytes: number;
  maxContextTokens: number;
  maxBatchSize: number;
  maxCandidateComponents: number;
  maxEvaluationExamples: number;
  maxForwardPasses: number;
  maxOperationMs: number;
  maxConcurrentExperiments: number;
}

export type InterventionKind =
  | "mlp-channel-ablation"
  | "attention-head-ablation"
  | "layer-contribution-ablation"
  | "activation-scaling"
  | "weight-masking";

export interface InterventionSpec {
  kind: InterventionKind;
  layer?: number;
  component?: "attn" | "mlp" | string;
  head?: number;
  neuron?: number;
  tokenPositions?: number[];
  scale?: number;
  /** Exact model parameter/tensor name; used only by `weight-masking`. */
  tensorName?: string;
  /** Flat row-major weight index to replace temporarily; used only by `weight-masking`. */
  flatIndex?: number;
  /** Temporary replacement value for `weight-masking`; defaults to zero. */
  maskValue?: number;
}

export type EvaluationExample =
  | { inputText: string; targetTokenId: number; targetText?: never }
  | { inputText: string; targetText: string; targetTokenId?: never };

export type EvaluationMetric =
  | "target-token-probability"
  | "logit-difference"
  | "cross-entropy"
  | "perplexity";

export interface EvaluationSpec {
  examples: EvaluationExample[];
  metric: EvaluationMetric;
  /** The negative comparison token for `logit-difference`; exactly one of ID or text is required. */
  negativeTokenId?: number;
  negativeTokenText?: string;
  seed?: number;
}

export interface ExperimentSpec {
  schemaVersion: SchemaVersion;
  experimentId: string;
  modelId: string;
  backend: BackendId;
  evaluation: EvaluationSpec;
  interventions: InterventionSpec[];
  resourceBudget: ResourceBudget;
}

export type ExperimentStatus = "queued" | "running" | "completed" | "failed" | "cancelled" | "expired";

export interface ExperimentProgress {
  schemaVersion: SchemaVersion;
  experimentId: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  phase?: string;
  completedSteps?: number;
  totalSteps?: number;
  message?: string;
  updatedAt: string;
}

export interface ExamplePrediction {
  inputText: string;
  targetTokenId: number;
  targetTokenText?: string;
  probability: number;
  /** Logit assigned to targetTokenId, when retained by the backend. */
  targetLogit?: number;
  negativeTokenId?: number;
  negativeTokenText?: string;
  negativeLogit?: number;
  logitDifference?: number;
  crossEntropy?: number;
  topTokenId: number;
  topTokenText?: string;
}

export interface EvaluationMeasurement {
  metric: EvaluationMetric;
  value: number;
  examples: ExamplePrediction[];
}

export interface ActivationSummary {
  shape: number[];
  dtype: string;
  mean: number;
  std: number;
  min: number;
  max: number;
  l2Norm: number;
}

export interface CapturedActivation {
  layer: number;
  component: "attn" | "mlp";
  baseline: ActivationSummary[];
  modified: ActivationSummary[];
}

export type ActivationLocation = "resid_pre" | "resid_post" | "attn_out" | "mlp_out" | "mlp_intermediate";

export interface ActivationPatchSpec {
  layer: number;
  location: ActivationLocation;
  sourcePositions: number[];
  destinationPositions: number[];
}

export interface DatasetExperimentExample {
  id: string;
  baseline: number;
  modified: number;
  delta: number;
  executionTimeMs: number;
  metric: EvaluationMetric;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface DatasetExperimentFailure {
  id: string;
  code: string;
  message: string;
}

export interface DatasetExperimentAggregate {
  baselineMean: number | null;
  modifiedMean: number | null;
  deltaMean: number | null;
  baselineMedian: number | null;
  modifiedMedian: number | null;
  deltaMedian: number | null;
  deltaPopulationStdDev: number | null;
  meanAbsoluteDelta: number | null;
  bootstrap95Ci?: {
    samples: number;
    seed: number;
    lower: number;
    upper: number;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

/** Versioned summary emitted by `experiment dataset`; aggregates use completed examples only. */
export interface DatasetExperimentResult {
  schemaVersion: SchemaVersion;
  operation: "dataset-experiment";
  experimentId: string;
  status: "completed" | "partial" | "failed";
  modelId: string;
  metric: EvaluationMetric;
  intervention: Record<string, unknown>;
  exampleCount: number;
  completedCount: number;
  failedCount: number;
  examples: DatasetExperimentExample[];
  failedExamples: DatasetExperimentFailure[];
  aggregate: DatasetExperimentAggregate;
  warnings: string[];
  limitations: string[];
  elapsedMs: number;
}

/** Versioned result emitted by `experiment patch`; separate from v1 baseline/modified artifacts. */
export interface ActivationPatchResult {
  schemaVersion: SchemaVersion;
  operation: "activation-patching";
  experimentId: string;
  status: "completed";
  modelId: string;
  metric: EvaluationMetric;
  reference: ExamplePrediction;
  comparison: ExamplePrediction;
  patched: ExamplePrediction;
  patch: ActivationPatchSpec;
  metrics: Record<string, number>;
  warnings: string[];
  limitations: string[];
  elapsedMs: number;
}

export interface ExperimentResult {
  schemaVersion: SchemaVersion;
  experimentId: string;
  status: "completed" | "failed" | "cancelled";
  baseline: EvaluationMeasurement;
  modified: EvaluationMeasurement;
  metrics: Record<string, number>;
  evidence: string;
  warnings: string[];
  limitations: string[];
  elapsedMs: number;
  captures?: CapturedActivation[];
}

export interface ExperimentResourceUsage {
  elapsedMs: number;
  forwardPasses: number;
  peakCpuBytes?: number;
  peakGpuBytes?: number;
}

export interface ExperimentArtifact {
  schemaVersion: SchemaVersion;
  alterVersion: string;
  artifactId: string;
  createdAt: string;
  completedAt: string;
  model: {
    modelId: string;
    architecture: string;
    fingerprint?: string;
  };
  backend: BackendId;
  evaluation: EvaluationSpec;
  interventions: InterventionSpec[];
  resourceBudget: ResourceBudget;
  result: ExperimentResult;
  resourceUsage: ExperimentResourceUsage;
  warnings: string[];
  limitations: string[];
}

export interface BackendCapabilities {
  schemaVersion: SchemaVersion;
  backend: BackendId;
  displayName: string;
  available: boolean;
  modelFormats: string[];
  architectures: string[];
  operations: string[];
  interventionKinds: InterventionKind[];
  resourceLimits: ResourceBudget;
  limitations: string[];
}

/** A process-local engine session. Paths and credentials are intentionally excluded. */
export interface ModelSession {
  schemaVersion: SchemaVersion;
  sessionId: string;
  modelId: string;
  status: "ready" | "closed";
  createdAt: string;
  lastActiveAt: string;
}

export type EngineErrorCode =
  | "MODEL_TOO_LARGE"
  | "MODEL_FORMAT_UNSUPPORTED"
  | "MODEL_ARCHITECTURE_UNSUPPORTED"
  | "MODEL_INVALID"
  | "TENSOR_INVALID"
  | "BACKEND_UNAVAILABLE"
  | "WEBGPU_UNAVAILABLE"
  | "MEMORY_BUDGET_EXCEEDED"
  | "GPU_DEVICE_LOST"
  | "EXPERIMENT_TIMEOUT"
  | "EXPERIMENT_CANCELLED"
  | "OPERATION_UNSUPPORTED"
  | "SESSION_NOT_CONNECTED"
  | "SESSION_EXPIRED"
  | "AUTHENTICATION_FAILED"
  | "AUTHORIZATION_FAILED"
  | "INVALID_REQUEST"
  | "INTERNAL_ERROR";

export interface EngineError {
  schemaVersion: SchemaVersion;
  code: EngineErrorCode;
  message: string;
  retryable: boolean;
  details?: Record<string, string | number | boolean | null>;
}

export type RemoteOperation = "run_experiment" | "scan_components" | "get_tensor_stats";
export type RemoteJobStatus = "queued" | "running" | "completed" | "failed" | "cancelled" | "expired";

export interface RemoteJob {
  schemaVersion: SchemaVersion;
  jobId: string;
  sessionId: string;
  operation: RemoteOperation;
  status: RemoteJobStatus;
  createdAt: string;
  updatedAt: string;
  expiresAt: string;
  request: ExperimentSpec | ComponentScanRequest | TensorStatsRequest;
  progress?: ExperimentProgress;
  result?: ExperimentResult;
  error?: EngineError;
}

export interface ComponentScanRequest {
  modelId: string;
  evaluation: EvaluationSpec;
  candidates: InterventionSpec[];
  resourceBudget: ResourceBudget;
}

export interface TensorStatsRequest {
  modelId: string;
  tensorName: string;
  maxElements: number;
}

/** The remote service exposes opaque, expiring, scoped sessions; never serialize its token. */
export interface SessionDescriptor {
  schemaVersion: SchemaVersion;
  sessionId: string;
  createdAt: string;
  expiresAt: string;
  allowedOperations: RemoteOperation[];
  connectionMode: "polling";
}
