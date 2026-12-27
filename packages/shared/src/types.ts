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
  checkpointContent?: OptimizationCheckpointContent;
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

export const INTERVENTION_KINDS = [
  "mlp-channel-ablation",
  "attention-head-ablation",
  "layer-contribution-ablation",
  "activation-scaling",
  "weight-masking",
] as const;

export type InterventionKind = (typeof INTERVENTION_KINDS)[number];
export const OPTIMIZATION_INTERVENTION_KINDS = [
  "mlp-channel-ablation",
  "attention-head-ablation",
  "layer-contribution-ablation",
  "activation-scaling",
] as const;

export type OptimizationInterventionKind = (typeof OPTIMIZATION_INTERVENTION_KINDS)[number];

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

export type OptimizationInterventionSpec = Extract<InterventionSpec, { kind: OptimizationInterventionKind }>;

export type EvaluationExample =
  | { inputText: string; targetTokenId: number; targetText?: never }
  | { inputText: string; targetText: string; targetTokenId?: never };

export type EvaluationMetric =
  | "target-token-probability"
  | "logit-difference"
  | "cross-entropy"
  | "perplexity";

export type OptimizationMetric = Exclude<EvaluationMetric, "perplexity">;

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

export type OptimizationDirection = "maximize" | "minimize";

export interface OptimizationDatasetDescriptor {
  datasetId: string;
  revision: string;
  split: string;
  source: string;
  examplesSha256: string;
}

export type OptimizationEvaluationSpec = Omit<EvaluationSpec, "metric"> & { metric: OptimizationMetric };

export interface OptimizationEvaluationSet {
  evaluation: OptimizationEvaluationSpec;
  dataset: OptimizationDatasetDescriptor;
}

export interface OptimizationRegressionSetSpec {
  name: string;
  evaluation: OptimizationEvaluationSet;
  direction: OptimizationDirection;
  maxWorsening: number;
}

export interface OptimizationSearchSpace {
  interventionKinds: OptimizationInterventionKind[];
  layers?: number[];
  maxCandidates: number;
  activationScales?: number[];
}

/** Development and held-out data are separate inputs; model selection uses development only. */
export interface OptimizationRequest {
  schemaVersion: SchemaVersion;
  optimizationId: string;
  modelId: string;
  objective: {
    metric: OptimizationMetric;
    direction: OptimizationDirection;
    minimumHeldOutImprovement: number;
  };
  development: OptimizationEvaluationSet;
  developmentRegressionSets: OptimizationRegressionSetSpec[];
  heldOut: OptimizationEvaluationSet;
  heldOutRegressionSets: OptimizationRegressionSetSpec[];
  searchSpace: OptimizationSearchSpace;
  maxIterations: number;
  statisticalTest: {
    alpha: number;
    seed: number;
    resamples: number;
  };
  resourceBudget: ResourceBudget;
}

export interface OptimizationEvaluationSummary {
  metric: OptimizationMetric;
  value: number;
  exampleCount: number;
}

export interface OptimizationDevelopmentEvaluation {
  baseline: OptimizationEvaluationSummary;
  modified: OptimizationEvaluationSummary;
  orientedImprovement: number;
  exampleCount: number;
}

export interface OptimizationRegressionCheck {
  name: string;
  baseline: OptimizationEvaluationSummary;
  modified: OptimizationEvaluationSummary;
  orientedWorsening: number;
  maxWorsening: number;
  passed: boolean;
}

export interface OptimizationIteration {
  iteration: number;
  candidateId: string;
  candidate: OptimizationInterventionSpec;
  development: OptimizationDevelopmentEvaluation;
  developmentRegressionChecks: OptimizationRegressionCheck[];
  decision: "accepted" | "rejected";
  rejectionReason: { code: string; message: string } | null;
  selected: true;
}

export interface OptimizationDevelopmentRanking {
  iteration: number;
  candidateId: string;
  candidate: OptimizationInterventionSpec;
  development: OptimizationDevelopmentEvaluation;
  developmentRegressionChecks: OptimizationRegressionCheck[];
  rank: number;
  selected: boolean;
  decisionReasonCode: string;
}

export interface OptimizationCandidateRejection {
  iteration: number;
  candidateId: string;
  candidate: OptimizationInterventionSpec;
  reason: { code: "INTERNAL_ERROR" | "OPERATION_UNSUPPORTED"; message: string };
}

export interface OptimizationHeldOutEvaluation {
  baseline: OptimizationEvaluationSummary;
  modified: OptimizationEvaluationSummary;
  pairedImprovements: number[];
  orientedImprovement: number;
  minimumHeldOutImprovement: number;
  objectivePassed: boolean;
  statistics: {
    method: string;
    alpha: number;
    seed: number;
    resamples: number;
    sampleCount: number;
    pValue: number | null;
    oneSidedLowerConfidenceBound: number | null;
  };
}

export interface OptimizationHeldOutRegressionSet {
  name: string;
  baseline: OptimizationEvaluationSummary;
  modified: OptimizationEvaluationSummary;
  orientedWorsening: number;
  maxWorsening: number;
  passed: boolean;
}

export interface OptimizationDatasetProvenance {
  development: OptimizationDatasetDescriptor;
  developmentRegressionSets: Array<{ name: string; dataset: OptimizationDatasetDescriptor }>;
  heldOut: OptimizationDatasetDescriptor;
  heldOutRegressionSets: Array<{ name: string; dataset: OptimizationDatasetDescriptor }>;
}

export interface OptimizationStatisticalSupport {
  status: "supported" | "not-supported" | "unverified";
  method: string;
  alpha: number;
  seed: number;
  resamples: number;
  sampleCount: number;
  pValue: number | null;
  oneSidedLowerConfidenceBound: number | null;
  assumptions: string[];
}

export interface OptimizationCheckpointContent {
  algorithm: "sha256";
  files: Array<{ file: string; sizeBytes: number; sha256: string }>;
  sha256: string;
}

export interface OptimizationResult {
  schemaVersion: SchemaVersion;
  operation: "autonomous-optimization";
  optimizationId: string;
  modelId: string;
  sourceCheckpoint: OptimizationCheckpointContent;
  backend: "pytorch-cpu";
  status: "accepted" | "rejected" | "no-candidate";
  objective: {
    metric: OptimizationMetric;
    direction: OptimizationDirection;
    minimumHeldOutImprovement: number;
  };
  iterations: OptimizationIteration[];
  developmentRankings: OptimizationDevelopmentRanking[];
  candidateRejections: OptimizationCandidateRejection[];
  proposedInterventions: OptimizationInterventionSpec[];
  acceptedInterventions: OptimizationInterventionSpec[];
  datasetProvenance: OptimizationDatasetProvenance;
  heldOut: OptimizationHeldOutEvaluation | null;
  heldOutRegressionSets: OptimizationHeldOutRegressionSet[];
  statisticalSupport: OptimizationStatisticalSupport;
  checkpointMutation: {
    occurred: false;
    originalPreserved: true;
    artifactKind: "runtime-intervention-config";
  };
  resourceUsage: {
    forwardPasses: number;
    modelLoads: number;
    elapsedMs: number;
  };
  warnings: string[];
  limitations: string[];
}

/** A bounded native checkpoint export request. Only a basename crosses the public contract. */
export interface CheckpointExportRequestV1 {
  schemaVersion: SchemaVersion;
  exportId: string;
  modelId: string;
  optimizationId: string;
  expectedSourceCheckpointSha256: string;
  destinationName: string;
}

export interface CheckpointHistoryObjectiveV1 {
  metric: OptimizationMetric;
  direction: OptimizationDirection;
  baseline: OptimizationEvaluationSummary;
  modified: OptimizationEvaluationSummary;
  orientedImprovement: number;
  minimumImprovement: number;
  passed: boolean;
}

export interface CheckpointHistoryRegressionV1 {
  name: string;
  metric: OptimizationMetric;
  direction: OptimizationDirection;
  baseline: OptimizationEvaluationSummary;
  modified: OptimizationEvaluationSummary;
  orientedWorsening: number;
  maxWorsening: number;
  passed: boolean;
}

export interface CheckpointModificationRecordV1 {
  modificationId: string;
  sequence: number;
  parentCheckpointSha256: string;
  resultCheckpointSha256: string;
  method: {
    kind: "gpt2-exact-weight-transform";
    configuration: OptimizationInterventionSpec;
  };
  evaluation: {
    scope: "development" | "held-out";
    objective: CheckpointHistoryObjectiveV1;
    regressionSets: CheckpointHistoryRegressionV1[];
  };
  decision: {
    status: "accepted" | "rejected";
    reason: string;
  };
  reproducibility: {
    optimizationId: string;
    /** SHA-256 of the exact OptimizationRequest JSON input bytes. */
    requestSha256: string;
    /** SHA-256 of the exact OptimizationResult JSON input bytes. */
    resultSha256: string;
  };
  reversal: {
    strategy: "replay-from-source";
    sourceCheckpointSha256: string;
  };
}

export interface CheckpointHistoryV1 {
  schemaVersion: SchemaVersion;
  historyId: string;
  modelId: string;
  sourceCheckpoint: OptimizationCheckpointContent;
  currentCheckpoint: OptimizationCheckpointContent;
  modifications: CheckpointModificationRecordV1[];
}

/** Successful export receipt; failed or unverified exports do not use this shape. */
export interface CheckpointExportResultV1 {
  schemaVersion: SchemaVersion;
  exportId: string;
  modelId: string;
  optimizationId: string;
  sourceCheckpointSha256: string;
  outputCheckpoint: OptimizationCheckpointContent;
  executionVerified: true;
  maxAbsLogitDifference: number;
  absoluteTolerance: number;
  history: CheckpointHistoryV1;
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

/** Common framework/model capabilities used by FrameworkSupportMatrix entries. */
export const FRAMEWORK_CAPABILITY_IDS = [
  "checkpoint-import",
  "checkpoint-validation",
  "component-inspection",
  "baseline-evaluation",
  "weight-editing",
  "activation-steering",
  "pruning",
  "selective-finetuning",
  "quantization",
  "autonomous-optimization",
  "regression-evaluation",
  "comparison",
  "export",
  "restore",
  "browser-execution",
  "cli-execution",
  "mcp-execution",
  "sdk-access",
] as const;

/** Extensible so a matrix can record capabilities before the common list grows. */
export type FrameworkCapabilityId = (typeof FRAMEWORK_CAPABILITY_IDS)[number] | (string & {});
export type FrameworkSupportStatus = "supported" | "partial" | "unsupported" | "unverified";
export type FrameworkEvidenceKind = "automated-test" | "manual-verification" | "experiment" | "build";
export type FrameworkEvidenceOutcome = "passed" | "failed" | "not-run";
export type ResourceLimitEnforcement = "enforced" | "estimated" | "unknown";
export type GpuMemoryScope = "not-used" | "application-accounted" | "device-wide" | "unknown";

/** Evidence uses opaque, path-free IDs; it never contains checkpoints or weights. */
export interface FrameworkVerificationEvidence {
  kind: FrameworkEvidenceKind;
  referenceId: string;
  outcome: FrameworkEvidenceOutcome;
  checkedAt: string;
}

export interface FrameworkCapabilitySupport {
  status: FrameworkSupportStatus;
  evidence: FrameworkVerificationEvidence[];
  limitations: string[];
}

/** Resource values are omitted when unknown; GPU scope distinguishes app accounting from device-wide memory. */
export type FrameworkSupportResourceLimits = Partial<ResourceBudget> & {
  enforcement: ResourceLimitEnforcement;
  gpuMemoryScope: GpuMemoryScope;
};

/** One executable or inspection capability slice for a framework/model/backend combination. */
export interface FrameworkSupportEntry {
  frameworkId: string;
  frameworkVersion: string;
  runtimeId: string | null;
  runtimeVersion: string | null;
  familyId: string;
  architecture: string | null;
  modelVersion: string | null;
  checkpointFormat: string;
  checkpointFormatVersion: string | null;
  weightDTypes: string[];
  backend: BackendId;
  /** Capability IDs are object keys, so duplicates cannot appear in JSON. */
  capabilities: Partial<Record<FrameworkCapabilityId, FrameworkCapabilitySupport>>;
  resourceLimits: FrameworkSupportResourceLimits;
  limitations: string[];
}

/** Additive v1 contract for explicit support claims across frameworks and model families. */
export interface FrameworkSupportMatrix {
  schemaVersion: SchemaVersion;
  matrixId: string;
  updatedAt: string;
  entries: FrameworkSupportEntry[];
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

export type RemoteOperation = "run_experiment" | "scan_components" | "get_tensor_stats" | "optimize_model" | "export_checkpoint";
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
  request: ExperimentSpec | OptimizationRequest | CheckpointExportRequestV1 | ComponentScanRequest | TensorStatsRequest;
  progress?: ExperimentProgress;
  result?: ExperimentResult | OptimizationResult | CheckpointExportResultV1;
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
