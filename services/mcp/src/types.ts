import {
  RUNTIME_LIMITS_V1,
  type CheckpointExportRequestV1,
  type CheckpointExportResultV1,
  type EngineError,
  type EvaluationSpec,
  type ExperimentArtifact,
  type ExperimentResult,
  type ExperimentSpec,
  type ModelManifest,
  type OptimizationRequest,
  type OptimizationResult,
  type RemoteOperation,
  type ResourceBudget,
  type SessionDescriptor,
  type TensorDescriptor,
} from "@alter/shared";

export interface McpLimits {
  maxSessions: number;
  maxSessionsPerPrincipal: number;
  maxModelsPerSession: number;
  maxDraftsPerSession: number;
  maxPendingJobsPerSession: number;
  maxRunningJobsPerSession: number;
  maxRunningJobsTotal: number;
  maxJobsTotal: number;
  maxRequestBytes: number;
  maxResultBytes: number;
  sessionIdleMs: number;
  jobTtlMs: number;
  completedJobRetentionMs: number;
  maxModelBytes: number;
  resourceBudget: ResourceBudget;
}

export const DEFAULT_LIMITS: Readonly<McpLimits> = {
  maxSessions: 32,
  maxSessionsPerPrincipal: 8,
  maxModelsPerSession: 4,
  maxDraftsPerSession: 4,
  maxPendingJobsPerSession: 4,
  maxRunningJobsPerSession: 1,
  maxRunningJobsTotal: 4,
  maxJobsTotal: 128,
  maxRequestBytes: RUNTIME_LIMITS_V1.maxRequestBytes,
  maxResultBytes: 1024 * 1024,
  sessionIdleMs: 15 * 60 * 1000,
  jobTtlMs: 30 * 60 * 1000,
  completedJobRetentionMs: 60 * 60 * 1000,
  maxModelBytes: 10 * 1024 ** 3,
  resourceBudget: {
    maxModelBytes: 10 * 1024 ** 3,
    maxCpuBytes: 8 * 1024 ** 3,
    maxGpuBytes: 0,
    maxContextTokens: 1024,
    maxBatchSize: 1,
    maxCandidateComponents: 32,
    maxEvaluationExamples: 8,
    maxForwardPasses: 96,
    maxOperationMs: RUNTIME_LIMITS_V1.maxOperationMs,
    maxConcurrentExperiments: 1,
  },
};

export interface ApiKeyConfig {
  id: string;
  key: string;
}

export interface ModelRecord {
  manifest: ModelManifest;
  registeredAt: string;
  lastActiveAt: string;
}

export interface SessionSummary {
  session: SessionDescriptor;
  status: "connected" | "waiting";
  lastActiveAt: string;
  modelIds: string[];
  pendingJobs: number;
  runningJobs: number;
}

export interface ScanRequest {
  modelId: string;
  evaluation: EvaluationSpec;
  component: "mlp-channel" | "attention-head" | "layer-contribution";
  layer?: number;
  maxCandidates: number;
  resourceBudget: ResourceBudget;
}

export interface ScanCandidateResult {
  candidateId: string;
  intervention: Record<string, string | number | number[]>;
  baselineMetric: number;
  modifiedMetric: number;
  absoluteChange: number;
  relativeChange: number | null;
  numberOfExamples: number;
  executionTimeMs: number;
  metrics: Record<string, number>;
}

export interface ComponentScanResult {
  schemaVersion: "1.0";
  modelId: string;
  metric: string;
  status: "completed";
  baselineMetric: number;
  candidateCount: number;
  forwardPasses: number;
  rankedCandidates: ScanCandidateResult[];
  warnings: string[];
  limitations: string[];
  elapsedMs: number;
}

export type McpJobOutput =
  | { kind: "tensor-stats"; stats: TensorStatsResult }
  | { kind: "experiment"; result: ExperimentResult; artifact: ExperimentArtifact }
  | { kind: "component-scan"; result: ComponentScanResult }
  | { kind: "optimization"; result: OptimizationResult }
  | { kind: "checkpoint-export"; result: CheckpointExportResultV1 };

/** Private bridge-only transfer for checkpoint export. Never returned by MCP tools. */
export interface CheckpointExportBridgeContext {
  requestJson: string;
  resultJson: string;
  requestSha256: string;
  resultSha256: string;
}

export interface TensorStatsResult {
  tensor: string;
  dtype: string;
  shape: number[];
  elementCount: number;
  sampledElementCount: number;
  finiteElementCount: number;
  minimum: number | null;
  maximum: number | null;
  mean: number | null;
  variance: number | null;
  standardDeviation: number | null;
  l1Norm: number | null;
  l2Norm: number | null;
  maxAbsoluteValue: number | null;
  zeroCount: number;
  zeroFraction: number | null;
  nonFiniteCount: number;
  overflowedStatistics: string[];
  sampling: { method: string; seed: number; approximate: boolean; stride: number; offset: number };
}

export interface McpJob {
  schemaVersion: "1.0";
  jobId: string;
  experimentId: string;
  sessionId: string;
  operation: RemoteOperation;
  status: "queued" | "running" | "completed" | "failed" | "cancelled" | "expired";
  createdAt: string;
  updatedAt: string;
  expiresAt: string;
  request: ExperimentSpec | OptimizationRequest | CheckpointExportRequestV1 | ScanRequest | { modelId: string; tensorName: string; maxElements: number };
  checkpointExportContext?: CheckpointExportBridgeContext;
  cancelRequested: boolean;
  progress?: { completedSteps: number; totalSteps: number; phase?: string };
  output?: McpJobOutput;
  error?: EngineError;
}

export interface PublicJobStatus {
  experimentId: string;
  jobId: string;
  operation: RemoteOperation;
  status: McpJob["status"];
  createdAt: string;
  updatedAt: string;
  expiresAt: string;
  cancelRequested: boolean;
  progress?: McpJob["progress"];
  error?: EngineError;
}

export interface QueuedExperiment {
  experimentId: string;
  spec: ExperimentSpec;
}

export interface TensorPage {
  modelId: string;
  offset: number;
  limit: number;
  returned: number;
  total: number;
  tensors: TensorDescriptor[];
}

export function makePublicJobStatus(job: McpJob): PublicJobStatus {
  return {
    experimentId: job.experimentId,
    jobId: job.jobId,
    operation: job.operation,
    status: job.status,
    createdAt: job.createdAt,
    updatedAt: job.updatedAt,
    expiresAt: job.expiresAt,
    cancelRequested: job.cancelRequested,
    ...(job.progress ? { progress: job.progress } : {}),
    ...(job.error ? { error: job.error } : {}),
  };
}
