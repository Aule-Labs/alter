import {
  ALTER_SCHEMA_VERSION,
  type ExperimentArtifact,
  type ExperimentResult,
  type ExperimentSpec,
  type CheckpointExportRequestV1,
  type CheckpointExportResultV1,
  type ModelManifest,
  type OptimizationRequest,
  type OptimizationResult,
  type ResourceBudget,
} from "@alter/shared";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { z } from "zod";
import { AlterMcpError, AlterMcpService } from "./service.js";
import type { ComponentScanResult, McpJobOutput, PublicJobStatus, ScanRequest, SessionSummary, TensorStatsResult } from "./types.js";

const BudgetSchema = z.object({
  maxModelBytes: z.number().int().positive(),
  maxCpuBytes: z.number().int().positive(),
  maxGpuBytes: z.number().int().nonnegative(),
  maxContextTokens: z.number().int().positive(),
  maxBatchSize: z.number().int().positive(),
  maxCandidateComponents: z.number().int().positive(),
  maxEvaluationExamples: z.number().int().positive(),
  maxForwardPasses: z.number().int().positive(),
  maxOperationMs: z.number().int().positive(),
  maxConcurrentExperiments: z.number().int().positive(),
}).strict();

const EvaluationExampleSchema = z.union([
  z.object({ inputText: z.string().max(8_192), targetTokenId: z.number().int().nonnegative(), targetText: z.never().optional() }).strict(),
  z.object({ inputText: z.string().max(8_192), targetText: z.string().min(1).max(512), targetTokenId: z.never().optional() }).strict(),
]);

const EvaluationSchema = z.object({
  examples: z.array(EvaluationExampleSchema).min(1).max(8),
  metric: z.enum(["target-token-probability", "logit-difference", "cross-entropy", "perplexity"]),
  negativeTokenId: z.number().int().nonnegative().optional(),
  negativeTokenText: z.string().min(1).max(512).optional(),
  seed: z.number().int().nonnegative().optional(),
}).strict();
const OptimizationMetricSchema = z.enum(["target-token-probability", "logit-difference", "cross-entropy"]);
const OptimizationEvaluationSchema = EvaluationSchema.extend({
  examples: z.array(EvaluationExampleSchema).min(1).max(108),
  metric: OptimizationMetricSchema,
});
function isAllowedOptimizationDatasetSource(value: string): boolean {
  if (value === "user-supplied") return true;
  if (/\s/.test(value)) return false;
  try {
    const parsed = new URL(value);
    if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || !parsed.hostname || parsed.username || parsed.password || encodeURI(value) !== value) return false;
    try { decodeURI(value); } catch { return false; }
    return true;
  } catch {
    return false;
  }
}
const OptimizationDatasetSchema = z.object({
  datasetId: z.string().trim().min(1).max(128),
  revision: z.string().trim().min(1).max(128),
  split: z.string().trim().min(1).max(64),
  source: z.string().trim().min(1).max(512).refine(isAllowedOptimizationDatasetSource, "must be user-supplied or a stable HTTP(S) URI without embedded credentials"),
  examplesSha256: z.string().regex(/^[0-9a-f]{64}$/),
}).strict();
const OptimizationEvaluationSetSchema = z.object({
  evaluation: OptimizationEvaluationSchema,
  dataset: OptimizationDatasetSchema,
}).strict();
const OptimizationRegressionSetSchema = z.object({
  name: z.string().trim().min(1).max(96),
  evaluation: OptimizationEvaluationSetSchema,
  direction: z.enum(["maximize", "minimize"]),
  maxWorsening: z.number().finite().nonnegative(),
}).strict();
const OptimizationRequestInputSchema = z.object({
  sessionId: z.string().uuid(),
  modelId: z.string().min(1),
  objective: z.object({
    metric: OptimizationMetricSchema,
    direction: z.enum(["maximize", "minimize"]),
    minimumHeldOutImprovement: z.number().finite().nonnegative(),
  }).strict(),
  development: OptimizationEvaluationSetSchema,
  developmentRegressionSets: z.array(OptimizationRegressionSetSchema).max(32),
  heldOut: OptimizationEvaluationSetSchema,
  heldOutRegressionSets: z.array(OptimizationRegressionSetSchema).min(1).max(32),
  searchSpace: z.object({
    interventionKinds: z.array(z.enum(["mlp-channel-ablation", "attention-head-ablation", "layer-contribution-ablation", "activation-scaling"])).min(1).max(4),
    layers: z.array(z.number().int().nonnegative()).max(1024).optional(),
    maxCandidates: z.number().int().positive().max(8),
    activationScales: z.array(z.number().finite().min(-100).max(100)).min(1).max(16).optional(),
  }).strict(),
  maxIterations: z.number().int().positive().max(8),
  statisticalTest: z.object({
    alpha: z.number().finite().min(0.0001).max(0.05),
    seed: z.number().int().nonnegative(),
    resamples: z.number().int().min(128).max(10_000),
  }).strict(),
  resourceBudget: BudgetSchema,
}).strict();

const InterventionSchema = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("mlp-channel-ablation"), layer: z.number().int().nonnegative(), neuron: z.number().int().nonnegative(), tokenPositions: z.array(z.number().int().nonnegative()).optional() }).strict(),
  z.object({ kind: z.literal("attention-head-ablation"), layer: z.number().int().nonnegative(), head: z.number().int().nonnegative(), tokenPositions: z.array(z.number().int().nonnegative()).optional() }).strict(),
  z.object({ kind: z.literal("layer-contribution-ablation"), layer: z.number().int().nonnegative(), component: z.enum(["attn", "mlp"]), tokenPositions: z.array(z.number().int().nonnegative()).optional() }).strict(),
  z.object({ kind: z.literal("activation-scaling"), layer: z.number().int().nonnegative(), component: z.enum(["attn", "mlp"]), scale: z.number().finite().min(-100).max(100), tokenPositions: z.array(z.number().int().nonnegative()).optional() }).strict(),
  z.object({ kind: z.literal("weight-masking"), tensorName: z.string().min(1).max(512), flatIndex: z.number().int().nonnegative(), maskValue: z.number().finite().min(-100).max(100).optional() }).strict(),
]);

const TensorDescriptorSchema = z.object({
  name: z.string().min(1),
  shape: z.array(z.number().int().positive()),
  dtype: z.string().min(1),
  elementCount: z.number().int().nonnegative(),
  byteLength: z.number().int().nonnegative(),
  layer: z.number().int().nonnegative().optional(),
  component: z.string().optional(),
}).strict();

const OptimizationCheckpointContentSchema = z.object({
  algorithm: z.literal("sha256"),
  files: z.array(z.object({
    file: z.string().min(1).max(1024).refine((value) => !value.startsWith("/") && !value.includes("\\") && value.split("/").every((part) => part && part !== "." && part !== "..")),
    sizeBytes: z.number().int().nonnegative().safe(),
    sha256: z.string().regex(/^[0-9a-f]{64}$/),
  }).strict()).min(1).max(64),
  sha256: z.string().regex(/^[0-9a-f]{64}$/),
}).strict();

const ModelManifestSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION),
  modelId: z.string().min(1),
  displayName: z.string().min(1),
  architecture: z.string().min(1),
  format: z.string().min(1),
  parameterCount: z.number().int().nonnegative(),
  tensorCount: z.number().int().nonnegative(),
  totalFileBytes: z.number().int().positive(),
  supportedOperations: z.array(z.string()),
  fingerprint: z.string().optional(),
  checkpointContent: OptimizationCheckpointContentSchema.optional(),
  tensors: z.array(TensorDescriptorSchema),
  limitations: z.array(z.string()),
  architectureDetails: z.object({
    modelType: z.string().optional(),
    layers: z.number().int().positive().optional(),
    attentionHeads: z.number().int().positive().optional(),
    hiddenSize: z.number().int().positive().optional(),
    mlpSize: z.number().int().positive().optional(),
    vocabularySize: z.number().int().positive().optional(),
    contextLength: z.number().int().positive().optional(),
  }).strict().optional(),
  estimatedExecutionBytes: z.number().int().nonnegative().optional(),
}).strict();

const EngineErrorSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION),
  code: z.string().min(1),
  message: z.string().min(1),
  retryable: z.boolean(),
  details: z.record(z.string(), z.union([z.string(), z.number(), z.boolean(), z.null()])).optional(),
}).strict();

const SessionDescriptorSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION),
  sessionId: z.string().uuid(),
  createdAt: z.string().datetime(),
  expiresAt: z.string().datetime(),
  allowedOperations: z.array(z.enum(["run_experiment", "scan_components", "get_tensor_stats", "optimize_model", "export_checkpoint"])),
  connectionMode: z.literal("polling"),
}).strict();

const SessionSummarySchema = z.object({
  session: SessionDescriptorSchema,
  status: z.enum(["connected", "waiting"]),
  lastActiveAt: z.string().datetime(),
  modelIds: z.array(z.string()),
  pendingJobs: z.number().int().nonnegative(),
  runningJobs: z.number().int().nonnegative(),
}).strict();

const SessionPageSchema = z.object({ sessions: z.array(SessionSummarySchema) }).strict();

const TensorPageSchema = z.object({
  modelId: z.string(),
  offset: z.number().int().nonnegative(),
  limit: z.number().int().positive().max(200),
  returned: z.number().int().nonnegative(),
  total: z.number().int().nonnegative(),
  tensors: z.array(TensorDescriptorSchema),
}).strict();

const JobStatusSchema = z.object({
  experimentId: z.string().uuid(),
  jobId: z.string().uuid(),
  operation: z.enum(["run_experiment", "scan_components", "get_tensor_stats", "optimize_model", "export_checkpoint"]),
  status: z.enum(["queued", "running", "completed", "failed", "cancelled", "expired"]),
  createdAt: z.string().datetime(),
  updatedAt: z.string().datetime(),
  expiresAt: z.string().datetime(),
  cancelRequested: z.boolean(),
  progress: z.object({ completedSteps: z.number().int().nonnegative(), totalSteps: z.number().int().nonnegative(), phase: z.string().optional() }).strict().optional(),
  error: EngineErrorSchema.optional(),
}).strict();

const ExamplePredictionSchema = z.object({
  inputText: z.string(),
  targetTokenId: z.number().int().nonnegative(),
  targetTokenText: z.string().optional(),
  probability: z.number().finite().min(0).max(1),
  targetLogit: z.number().finite().optional(),
  negativeTokenId: z.number().int().nonnegative().optional(),
  negativeTokenText: z.string().optional(),
  negativeLogit: z.number().finite().optional(),
  logitDifference: z.number().finite().optional(),
  crossEntropy: z.number().finite().nonnegative().optional(),
  topTokenId: z.number().int().nonnegative(),
  topTokenText: z.string().optional(),
}).strict();

const MeasurementSchema = z.object({
  metric: z.enum(["target-token-probability", "logit-difference", "cross-entropy", "perplexity"]),
  value: z.number().finite(),
  examples: z.array(ExamplePredictionSchema).min(1),
}).strict();

const ExperimentResultSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION),
  experimentId: z.string().uuid(),
  status: z.enum(["completed", "failed", "cancelled"]),
  baseline: MeasurementSchema,
  modified: MeasurementSchema,
  metrics: z.record(z.string(), z.number().finite()),
  evidence: z.string(),
  warnings: z.array(z.string()),
  limitations: z.array(z.string()),
  elapsedMs: z.number().finite().nonnegative(),
  captures: z.array(z.object({
    layer: z.number().int().nonnegative(),
    component: z.enum(["attn", "mlp"]),
    baseline: z.array(z.object({ shape: z.array(z.number().int().positive()), dtype: z.string().min(1), mean: z.number().finite(), std: z.number().finite().nonnegative(), min: z.number().finite(), max: z.number().finite(), l2Norm: z.number().finite().nonnegative() }).strict()).min(1),
    modified: z.array(z.object({ shape: z.array(z.number().int().positive()), dtype: z.string().min(1), mean: z.number().finite(), std: z.number().finite().nonnegative(), min: z.number().finite(), max: z.number().finite(), l2Norm: z.number().finite().nonnegative() }).strict()).min(1),
  }).strict()).optional(),
}).strict();

const ExperimentArtifactSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION),
  alterVersion: z.string().min(1),
  artifactId: z.string().min(1),
  createdAt: z.string().datetime(),
  completedAt: z.string().datetime(),
  model: z.object({ modelId: z.string().min(1), architecture: z.string().min(1), fingerprint: z.string().optional() }).strict(),
  backend: z.string().min(1),
  evaluation: EvaluationSchema,
  interventions: z.array(InterventionSchema),
  resourceBudget: BudgetSchema,
  result: ExperimentResultSchema,
  resourceUsage: z.object({ elapsedMs: z.number().finite().nonnegative(), forwardPasses: z.number().int().nonnegative(), peakCpuBytes: z.number().int().nonnegative().optional(), peakGpuBytes: z.number().int().nonnegative().optional() }).strict(),
  warnings: z.array(z.string()),
  limitations: z.array(z.string()),
}).strict();

const TensorStatsSchema = z.object({
  tensor: z.string().min(1), dtype: z.string().min(1), shape: z.array(z.number().int().positive()),
  elementCount: z.number().int().positive(), sampledElementCount: z.number().int().nonnegative(), finiteElementCount: z.number().int().nonnegative(),
  minimum: z.number().finite().nullable(), maximum: z.number().finite().nullable(), mean: z.number().finite().nullable(), variance: z.number().finite().nonnegative().nullable(),
  standardDeviation: z.number().finite().nonnegative().nullable(), l1Norm: z.number().finite().nonnegative().nullable(), l2Norm: z.number().finite().nonnegative().nullable(),
  maxAbsoluteValue: z.number().finite().nonnegative().nullable(), zeroCount: z.number().int().nonnegative(), zeroFraction: z.number().finite().min(0).max(1).nullable(),
  nonFiniteCount: z.number().int().nonnegative(), overflowedStatistics: z.array(z.enum(["variance", "standardDeviation", "l1Norm", "l2Norm"])),
  sampling: z.object({ method: z.string().min(1), seed: z.number().int().nonnegative(), approximate: z.boolean(), stride: z.number().int().positive(), offset: z.number().int().nonnegative() }).strict(),
}).strict();

const ScanResultSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION), modelId: z.string().min(1), metric: z.string().min(1), status: z.literal("completed"),
  baselineMetric: z.number().finite(), candidateCount: z.number().int().nonnegative(), forwardPasses: z.number().int().nonnegative(),
  rankedCandidates: z.array(z.object({ candidateId: z.string().min(1), intervention: z.record(z.string(), z.union([z.string(), z.number(), z.array(z.number())])), baselineMetric: z.number().finite(), modifiedMetric: z.number().finite(), absoluteChange: z.number().finite(), relativeChange: z.number().finite().nullable(), numberOfExamples: z.number().int().positive(), executionTimeMs: z.number().finite().nonnegative(), metrics: z.record(z.string(), z.number().finite()) }).strict()),
  warnings: z.array(z.string()), limitations: z.array(z.string()), elapsedMs: z.number().finite().nonnegative(),
}).strict();

const OptimizationSummarySchema = z.object({ metric: OptimizationMetricSchema, value: z.number().finite(), exampleCount: z.number().int().positive() }).strict();
const OptimizationDevelopmentSchema = z.object({
  baseline: OptimizationSummarySchema,
  modified: OptimizationSummarySchema,
  orientedImprovement: z.number().finite(),
  exampleCount: z.number().int().positive(),
}).strict();
const OptimizationRegressionCheckSchema = z.object({
  name: z.string().min(1), baseline: OptimizationSummarySchema, modified: OptimizationSummarySchema,
  orientedWorsening: z.number().finite(), maxWorsening: z.number().finite().nonnegative(), passed: z.boolean(),
}).strict();
const OptimizationIterationSchema = z.object({
  iteration: z.number().int().positive(), candidateId: z.string().min(1), candidate: InterventionSchema,
  development: OptimizationDevelopmentSchema, developmentRegressionChecks: z.array(OptimizationRegressionCheckSchema),
  decision: z.enum(["accepted", "rejected"]),
  rejectionReason: z.object({ code: z.string().min(1), message: z.string().min(1) }).strict().nullable(),
  selected: z.literal(true),
}).strict();
const OptimizationDevelopmentRankingSchema = z.object({
  iteration: z.number().int().positive(), candidateId: z.string().min(1), candidate: InterventionSchema,
  development: OptimizationDevelopmentSchema, developmentRegressionChecks: z.array(OptimizationRegressionCheckSchema),
  rank: z.number().int().positive(), selected: z.boolean(), decisionReasonCode: z.string().min(1),
}).strict();
const OptimizationCandidateRejectionSchema = z.object({
  iteration: z.number().int().positive().max(8), candidateId: z.string().min(1), candidate: InterventionSchema,
  reason: z.object({ code: z.enum(["INVALID_REQUEST", "INTERNAL_ERROR", "OPERATION_UNSUPPORTED"]), message: z.string().min(1).max(2048) }).strict(),
}).strict();
const OptimizationHeldOutStatsSchema = z.object({
  method: z.string().min(1), alpha: z.number().finite().min(0.0001).max(0.05), seed: z.number().int().nonnegative(),
  resamples: z.number().int().positive(), sampleCount: z.number().int().nonnegative(), pValue: z.number().finite().min(0).max(1).nullable(),
  oneSidedLowerConfidenceBound: z.number().finite().nullable(),
}).strict().superRefine((value, context) => {
  if (value.sampleCount < 2 && (value.pValue !== null || value.oneSidedLowerConfidenceBound !== null)) {
    context.addIssue({ code: z.ZodIssueCode.custom, message: "must omit inferential values when fewer than two paired examples are available" });
  }
  if (value.sampleCount >= 2 && (value.pValue === null || value.oneSidedLowerConfidenceBound === null)) {
    context.addIssue({ code: z.ZodIssueCode.custom, message: "must include finite inferential values when at least two paired examples are available" });
  }
});
const OptimizationHeldOutSchema = z.object({
  baseline: OptimizationSummarySchema, modified: OptimizationSummarySchema, pairedImprovements: z.array(z.number().finite()),
  orientedImprovement: z.number().finite(), minimumHeldOutImprovement: z.number().finite().nonnegative(),
  objectivePassed: z.boolean(), statistics: OptimizationHeldOutStatsSchema,
}).strict();
const OptimizationHeldOutRegressionSchema = z.object({
  name: z.string().min(1), baseline: OptimizationSummarySchema, modified: OptimizationSummarySchema,
  orientedWorsening: z.number().finite(), maxWorsening: z.number().finite().nonnegative(), passed: z.boolean(),
}).strict();
const OptimizationStatisticalSupportSchema = z.object({
  status: z.enum(["supported", "not-supported", "unverified"]), method: z.string().min(1),
  alpha: z.number().finite().min(0.0001).max(0.05), seed: z.number().int().nonnegative(), resamples: z.number().int().positive(),
  sampleCount: z.number().int().nonnegative(), pValue: z.number().finite().min(0).max(1).nullable(),
  oneSidedLowerConfidenceBound: z.number().finite().nullable(), assumptions: z.array(z.string()),
}).strict().superRefine((value, context) => {
  if (value.sampleCount < 2 && (value.status !== "unverified" || value.pValue !== null || value.oneSidedLowerConfidenceBound !== null)) {
    context.addIssue({ code: z.ZodIssueCode.custom, message: "must be unverified with null inferential values when fewer than two paired examples are available" });
  }
  if (value.sampleCount >= 2 && (value.pValue === null || value.oneSidedLowerConfidenceBound === null)) {
    context.addIssue({ code: z.ZodIssueCode.custom, message: "must include finite inferential values when at least two paired examples are available" });
  }
});
const OptimizationProvenanceSetSchema = z.object({ name: z.string().min(1), dataset: OptimizationDatasetSchema }).strict();
const OptimizationDatasetProvenanceSchema = z.object({
  development: OptimizationDatasetSchema,
  developmentRegressionSets: z.array(OptimizationProvenanceSetSchema),
  heldOut: OptimizationDatasetSchema,
  heldOutRegressionSets: z.array(OptimizationProvenanceSetSchema),
}).strict();
const OptimizationResultSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION),
  operation: z.literal("autonomous-optimization"),
  optimizationId: z.string().min(1), modelId: z.string().min(1), sourceCheckpoint: OptimizationCheckpointContentSchema, backend: z.literal("pytorch-cpu"),
  status: z.enum(["accepted", "rejected", "no-candidate"]),
  objective: z.object({ metric: OptimizationMetricSchema, direction: z.enum(["maximize", "minimize"]), minimumHeldOutImprovement: z.number().finite().nonnegative() }).strict(),
  iterations: z.array(OptimizationIterationSchema), developmentRankings: z.array(OptimizationDevelopmentRankingSchema),
  candidateRejections: z.array(OptimizationCandidateRejectionSchema).max(64),
  proposedInterventions: z.array(InterventionSchema), acceptedInterventions: z.array(InterventionSchema),
  datasetProvenance: OptimizationDatasetProvenanceSchema,
  heldOut: OptimizationHeldOutSchema.nullable(),
  heldOutRegressionSets: z.array(OptimizationHeldOutRegressionSchema),
  statisticalSupport: OptimizationStatisticalSupportSchema,
  checkpointMutation: z.object({ occurred: z.literal(false), originalPreserved: z.literal(true), artifactKind: z.literal("runtime-intervention-config") }).strict(),
  resourceUsage: z.object({ forwardPasses: z.number().int().nonnegative(), modelLoads: z.number().int().nonnegative(), elapsedMs: z.number().finite().nonnegative() }).strict(),
  warnings: z.array(z.string()), limitations: z.array(z.string()),
}).strict().superRefine((value, context) => {
  if (value.status === "no-candidate" && (value.heldOut !== null || value.heldOutRegressionSets.length > 0)) {
    context.addIssue({ code: z.ZodIssueCode.custom, message: "a no-candidate result must not contain held-out measurements" });
  }
  if (value.status !== "no-candidate" && value.heldOutRegressionSets.length === 0) {
    context.addIssue({ code: z.ZodIssueCode.custom, message: "evaluated optimizer results require at least one held-out regression set" });
  }
});

const CheckpointHistoryObjectiveSchema = z.object({
  metric: OptimizationMetricSchema,
  direction: z.enum(["maximize", "minimize"]),
  baseline: OptimizationSummarySchema,
  modified: OptimizationSummarySchema,
  orientedImprovement: z.number().finite(),
  minimumImprovement: z.number().finite().nonnegative(),
  passed: z.boolean(),
}).strict();
const CheckpointHistoryRegressionSchema = z.object({
  name: z.string().min(1),
  metric: OptimizationMetricSchema,
  direction: z.enum(["maximize", "minimize"]),
  baseline: OptimizationSummarySchema,
  modified: OptimizationSummarySchema,
  orientedWorsening: z.number().finite(),
  maxWorsening: z.number().finite().nonnegative(),
  passed: z.boolean(),
}).strict();
const CheckpointModificationSchema = z.object({
  modificationId: z.string().min(1),
  sequence: z.number().int().positive(),
  parentCheckpointSha256: z.string().regex(/^[0-9a-f]{64}$/),
  resultCheckpointSha256: z.string().regex(/^[0-9a-f]{64}$/),
  method: z.object({ kind: z.literal("gpt2-exact-weight-transform"), configuration: InterventionSchema }).strict(),
  evaluation: z.object({
    scope: z.enum(["development", "held-out"]),
    objective: CheckpointHistoryObjectiveSchema,
    regressionSets: z.array(CheckpointHistoryRegressionSchema),
  }).strict(),
  decision: z.object({ status: z.enum(["accepted", "rejected"]), reason: z.string().min(1) }).strict(),
  reproducibility: z.object({ optimizationId: z.string().min(1), requestSha256: z.string().regex(/^[0-9a-f]{64}$/), resultSha256: z.string().regex(/^[0-9a-f]{64}$/) }).strict(),
  reversal: z.object({ strategy: z.literal("replay-from-source"), sourceCheckpointSha256: z.string().regex(/^[0-9a-f]{64}$/) }).strict(),
}).strict();
const CheckpointHistorySchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION),
  historyId: z.string().min(1),
  modelId: z.string().min(1),
  sourceCheckpoint: OptimizationCheckpointContentSchema,
  currentCheckpoint: OptimizationCheckpointContentSchema,
  modifications: z.array(CheckpointModificationSchema).max(1024),
}).strict();
const CheckpointExportResultSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION),
  exportId: z.string().min(1),
  modelId: z.string().min(1),
  optimizationId: z.string().min(1),
  sourceCheckpointSha256: z.string().regex(/^[0-9a-f]{64}$/),
  outputCheckpoint: OptimizationCheckpointContentSchema,
  executionVerified: z.literal(true),
  maxAbsLogitDifference: z.number().finite().nonnegative(),
  absoluteTolerance: z.number().finite().nonnegative(),
  history: CheckpointHistorySchema,
}).strict().superRefine((value, context) => {
  if (value.maxAbsLogitDifference > value.absoluteTolerance) context.addIssue({ code: z.ZodIssueCode.custom, message: "exported checkpoint logit difference exceeds the declared tolerance" });
  if (value.history.modelId !== value.modelId || value.history.sourceCheckpoint.sha256 !== value.sourceCheckpointSha256 || value.history.currentCheckpoint.sha256 !== value.outputCheckpoint.sha256) {
    context.addIssue({ code: z.ZodIssueCode.custom, message: "checkpoint history fingerprints must match the export receipt" });
  }
});
const CheckpointExportInputSchema = z.object({
  sessionId: z.string().uuid(),
  modelId: z.string().min(1),
  optimizationId: z.string().uuid(),
  expectedSourceCheckpointSha256: z.string().regex(/^[0-9a-f]{64}$/),
  destinationName: z.string().regex(/^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$/),
}).strict();

const BackendCapabilitiesSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION), backend: z.string().min(1), displayName: z.string().min(1), available: z.boolean(),
  modelFormats: z.array(z.string()), architectures: z.array(z.string()), operations: z.array(z.string()), interventionKinds: z.array(z.string()),
  resourceLimits: BudgetSchema, limitations: z.array(z.string()),
}).strict();

const OutputExperimentSchema = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("tensor-stats"), stats: TensorStatsSchema }).strict(),
  z.object({ kind: z.literal("experiment"), result: ExperimentResultSchema, artifact: ExperimentArtifactSchema }).strict(),
  z.object({ kind: z.literal("component-scan"), result: ScanResultSchema }).strict(),
  z.object({ kind: z.literal("optimization"), result: OptimizationResultSchema }).strict(),
  z.object({ kind: z.literal("checkpoint-export"), result: CheckpointExportResultSchema }).strict(),
]);

const SimpleStatusSchema = z.object({ status: z.string(), experimentId: z.string().uuid().optional(), jobId: z.string().uuid().optional(), modelId: z.string().optional(), expiresAt: z.string().datetime().optional() }).strict();

function toolSuccess<T extends object>(value: T): CallToolResult {
  return { content: [{ type: "text", text: JSON.stringify(value) }], structuredContent: value as Record<string, unknown> };
}

function toolFailure(error: unknown): CallToolResult {
  if (error instanceof AlterMcpError) {
    const payload = error.toEngineError();
    return { isError: true, content: [{ type: "text", text: JSON.stringify(payload) }] };
  }
  return { isError: true, content: [{ type: "text", text: JSON.stringify({ schemaVersion: ALTER_SCHEMA_VERSION, code: "INTERNAL_ERROR", message: "The request could not be completed.", retryable: true }) }] };
}

async function runTool<T extends object>(work: () => T | Promise<T>): Promise<CallToolResult> {
  try {
    return toolSuccess(await work());
  } catch (error) {
    return toolFailure(error);
  }
}

function sessionOutput(value: SessionSummary): SessionSummary {
  return value;
}

function statusOutput(value: PublicJobStatus): PublicJobStatus {
  return value;
}

export function createAlterMcpServer(service: AlterMcpService, principalId: string): McpServer {
  const server = new McpServer({ name: "alter", version: "0.1.0" }, { maxToolInputElements: 10_000 });

  server.registerTool("alter_get_capabilities", {
    title: "Get Alter capabilities",
    description: "Return the CPU engine operations and server resource limits available to this authenticated account. Capabilities reflect connected, explicitly registered local models.",
    inputSchema: z.object({}).strict(),
    outputSchema: z.object({ backends: z.array(BackendCapabilitiesSchema) }).strict(),
  }, async () => runTool(() => ({ backends: service.getCapabilities(principalId) })));

  server.registerTool("alter_list_sessions", {
    title: "List Alter sessions",
    description: "List active local engine bridge sessions owned by this authenticated account.",
    inputSchema: z.object({}).strict(),
    outputSchema: SessionPageSchema,
  }, async () => runTool(() => ({ sessions: service.listSessions(principalId) })));

  server.registerTool("alter_get_session", {
    title: "Get Alter session",
    description: "Get connection state and registered model identifiers for one of your bridge sessions.",
    inputSchema: z.object({ sessionId: z.string().uuid() }).strict(),
    outputSchema: z.object({ session: SessionSummarySchema }).strict(),
  }, async ({ sessionId }) => runTool(() => ({ session: sessionOutput(service.getSession(principalId, sessionId)) })));

  server.registerTool("alter_get_model_info", {
    title: "Get model information",
    description: "Return real metadata for a model explicitly registered by the local bridge. Model paths and weight values are not returned.",
    inputSchema: z.object({ sessionId: z.string().uuid(), modelId: z.string().min(1) }).strict(),
    outputSchema: z.object({ manifest: ModelManifestSchema }).strict(),
  }, async ({ sessionId, modelId }) => runTool(() => ({ manifest: service.getModelInfo(principalId, sessionId, modelId) })));

  server.registerTool("alter_list_tensors", {
    title: "List model tensors",
    description: "Return a bounded page of tensor names, shapes, dtypes, and byte lengths without returning weight values.",
    inputSchema: z.object({ sessionId: z.string().uuid(), modelId: z.string().min(1), offset: z.number().int().nonnegative().default(0), limit: z.number().int().positive().max(200).default(100) }).strict(),
    outputSchema: TensorPageSchema,
  }, async ({ sessionId, modelId, offset, limit }) => runTool(() => service.listTensors(principalId, sessionId, modelId, offset, limit)));

  server.registerTool("alter_get_tensor_stats", {
    title: "Get tensor statistics",
    description: "Queue a deterministic, bounded statistics calculation on the connected local engine. Poll the returned experimentId with alter_get_experiment_status and retrieve the actual result with alter_get_experiment_result.",
    inputSchema: z.object({ sessionId: z.string().uuid(), modelId: z.string().min(1), tensorName: z.string().min(1).max(512), maxElements: z.number().int().positive().max(1_000_000).default(100_000) }).strict(),
    outputSchema: JobStatusSchema,
  }, async ({ sessionId, modelId, tensorName, maxElements }) => runTool(() => statusOutput(service.queueTensorStats(principalId, sessionId, modelId, tensorName, maxElements))));

  server.registerTool("alter_create_experiment", {
    title: "Create an experiment",
    description: "Validate and store a bounded single-intervention experiment for a registered model. This does not run inference; call alter_run_experiment to queue it.",
    inputSchema: z.object({ sessionId: z.string().uuid(), modelId: z.string().min(1), backend: z.literal("pytorch-cpu"), evaluation: EvaluationSchema, intervention: InterventionSchema, resourceBudget: BudgetSchema }).strict(),
    outputSchema: SimpleStatusSchema,
  }, async ({ sessionId, modelId, backend, evaluation, intervention, resourceBudget }) => runTool(() => service.createExperiment(principalId, sessionId, { modelId, backend, evaluation, interventions: [intervention], resourceBudget } as Omit<ExperimentSpec, "schemaVersion" | "experimentId">)));

  server.registerTool("alter_run_experiment", {
    title: "Run an experiment",
    description: "Queue a previously validated experiment on the explicitly connected local CPU engine. The MCP request returns immediately with a job identifier.",
    inputSchema: z.object({ sessionId: z.string().uuid(), experimentId: z.string().uuid() }).strict(),
    outputSchema: JobStatusSchema,
  }, async ({ sessionId, experimentId }) => runTool(() => statusOutput(service.runExperiment(principalId, sessionId, experimentId))));

  server.registerTool("alter_scan_components", {
    title: "Scan model components",
    description: "Queue a bounded ablation-based importance scan for a GPT-2 compatible model. Results measure only the supplied examples and are not proof of general capability or circuit function.",
    inputSchema: z.object({ sessionId: z.string().uuid(), modelId: z.string().min(1), evaluation: EvaluationSchema, component: z.enum(["mlp-channel", "attention-head", "layer-contribution"]), layer: z.number().int().nonnegative().optional(), maxCandidates: z.number().int().positive().max(32).default(16), resourceBudget: BudgetSchema }).strict(),
    outputSchema: JobStatusSchema,
  }, async ({ sessionId, modelId, evaluation, component, layer, maxCandidates, resourceBudget }) => runTool(() => {
    const request: ScanRequest = { modelId, evaluation, component, maxCandidates, resourceBudget, ...(layer === undefined ? {} : { layer }) };
    return service.queueScan(principalId, sessionId, request);
  }));

  server.registerTool("alter_optimize_model", {
    title: "Optimize a model",
    description: "Queue the local CPU optimizer for a model that explicitly advertises autonomous-optimization. It searches only development data, then gates the proposed intervention stack once on independent held-out data and requested regression sets. The result is a runtime intervention configuration; checkpoint weights are preserved and are not exported by this operation.",
    inputSchema: OptimizationRequestInputSchema,
    outputSchema: JobStatusSchema,
  }, async ({ sessionId, modelId, ...request }) => runTool(() => statusOutput(service.queueOptimization(principalId, sessionId, {
    modelId,
    ...request,
  } as Omit<OptimizationRequest, "schemaVersion" | "optimizationId">))));

  server.registerTool("alter_export_optimized_checkpoint", {
    title: "Export an optimized checkpoint",
    description: "Export an accepted GPT-2 optimization through the connected local bridge. The bridge writes under its app-owned local export directory; this tool accepts only a safe destination basename and never accepts or returns a filesystem path. The result includes checkpoint hashes, reproducibility history, and an independent logit parity check.",
    inputSchema: CheckpointExportInputSchema,
    outputSchema: JobStatusSchema,
  }, async ({ sessionId, modelId, optimizationId, expectedSourceCheckpointSha256, destinationName }) => runTool(() => statusOutput(service.queueCheckpointExport(principalId, sessionId, {
    modelId,
    optimizationId,
    expectedSourceCheckpointSha256,
    destinationName,
  }))));

  server.registerTool("alter_get_experiment_status", {
    title: "Get experiment status",
    description: "Read the current queued, running, completed, failed, cancelled, or expired status and cancellation state for a job in your session.",
    inputSchema: z.object({ sessionId: z.string().uuid(), experimentId: z.string().uuid() }).strict(),
    outputSchema: JobStatusSchema,
  }, async ({ sessionId, experimentId }) => runTool(() => statusOutput(service.getExperimentStatus(principalId, sessionId, experimentId))));

  server.registerTool("alter_get_experiment_result", {
    title: "Get experiment result",
    description: "Return a validated engine result only after its job has completed. In-progress jobs have no fabricated result.",
    inputSchema: z.object({ sessionId: z.string().uuid(), experimentId: z.string().uuid() }).strict(),
    outputSchema: z.object({ experimentId: z.string().uuid(), output: OutputExperimentSchema }).strict(),
  }, async ({ sessionId, experimentId }) => runTool(() => service.getExperimentResult(principalId, sessionId, experimentId)));

  server.registerTool("alter_cancel_experiment", {
    title: "Cancel an experiment",
    description: "Cancel a queued job or request cancellation of a running local engine process. Completed jobs are left completed.",
    inputSchema: z.object({ sessionId: z.string().uuid(), experimentId: z.string().uuid() }).strict(),
    outputSchema: JobStatusSchema,
  }, async ({ sessionId, experimentId }) => runTool(() => statusOutput(service.cancelExperiment(principalId, sessionId, experimentId))));

  server.registerTool("alter_compare_experiments", {
    title: "Compare experiments",
    description: "Compare two completed experiment runs from the same session when their registered model identity, metric, and evaluation inputs match.",
    inputSchema: z.object({ sessionId: z.string().uuid(), firstExperimentId: z.string().uuid(), secondExperimentId: z.string().uuid() }).strict(),
    outputSchema: z.object({ modelId: z.string(), metric: z.string(), firstExperimentId: z.string().uuid(), secondExperimentId: z.string().uuid(), firstValue: z.number().finite(), secondValue: z.number().finite(), delta: z.number().finite() }).strict(),
  }, async ({ sessionId, firstExperimentId, secondExperimentId }) => runTool(() => service.compareExperiments(principalId, sessionId, firstExperimentId, secondExperimentId)));

  server.registerTool("alter_export_experiment", {
    title: "Export experiment artifact",
    description: "Return a bounded portable artifact for a completed experiment run. Raw model weights are never included.",
    inputSchema: z.object({ sessionId: z.string().uuid(), experimentId: z.string().uuid() }).strict(),
    outputSchema: z.object({ experimentId: z.string().uuid(), artifact: ExperimentArtifactSchema }).strict(),
  }, async ({ sessionId, experimentId }) => runTool(() => service.exportExperiment(principalId, sessionId, experimentId)));

  return server;
}

export type { CheckpointExportRequestV1, CheckpointExportResultV1, ComponentScanResult, ExperimentArtifact, ExperimentResult, ExperimentSpec, ModelManifest, OptimizationRequest, OptimizationResult, ResourceBudget, TensorStatsResult, McpJobOutput };
