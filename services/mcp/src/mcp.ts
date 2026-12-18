import {
  ALTER_SCHEMA_VERSION,
  type ExperimentArtifact,
  type ExperimentResult,
  type ExperimentSpec,
  type ModelManifest,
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
  allowedOperations: z.array(z.enum(["run_experiment", "scan_components", "get_tensor_stats"])),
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
  operation: z.enum(["run_experiment", "scan_components", "get_tensor_stats"]),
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

const BackendCapabilitiesSchema = z.object({
  schemaVersion: z.literal(ALTER_SCHEMA_VERSION), backend: z.string().min(1), displayName: z.string().min(1), available: z.boolean(),
  modelFormats: z.array(z.string()), architectures: z.array(z.string()), operations: z.array(z.string()), interventionKinds: z.array(z.string()),
  resourceLimits: BudgetSchema, limitations: z.array(z.string()),
}).strict();

const OutputExperimentSchema = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("tensor-stats"), stats: TensorStatsSchema }).strict(),
  z.object({ kind: z.literal("experiment"), result: ExperimentResultSchema, artifact: ExperimentArtifactSchema }).strict(),
  z.object({ kind: z.literal("component-scan"), result: ScanResultSchema }).strict(),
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

export type { ComponentScanResult, ExperimentArtifact, ExperimentResult, ExperimentSpec, ModelManifest, ResourceBudget, TensorStatsResult, McpJobOutput };
