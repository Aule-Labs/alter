import { createHash, randomUUID } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import {
  ALTER_SCHEMA_VERSION,
  isEngineErrorCode,
  validateCheckpointExportRequestV1,
  validateCheckpointExportResultV1,
  validateExperimentArtifact,
  validateExperimentResult,
  validateEvaluationSpec,
  validateModelManifest,
  validateExperimentSpec,
  validateOptimizationRequest,
  validateOptimizationResult,
  type EngineError,
  type CheckpointExportRequestV1,
  type ExperimentSpec,
  type OptimizationRequest,
  type BackendCapabilities,
  type ModelManifest,
  type RemoteOperation,
  type SessionDescriptor,
  type TensorDescriptor,
} from "@alter/shared";
import {
  ApiKeyAuthenticator,
  bridgeTokenMatches,
  createBridgeToken,
  digestBridgeToken,
} from "./auth.js";
import {
  DEFAULT_LIMITS,
  makePublicJobStatus,
  type ApiKeyConfig,
  type ComponentScanResult,
  type McpJob,
  type McpJobOutput,
  type McpLimits,
  type ModelRecord,
  type CheckpointExportBridgeContext,
  type PublicJobStatus,
  type ScanRequest,
  type SessionSummary,
  type TensorPage,
  type TensorStatsResult,
} from "./types.js";

export class AlterMcpError extends Error {
  readonly code: EngineError["code"];
  readonly statusCode: number;
  readonly retryable: boolean;
  readonly details?: EngineError["details"];

  constructor(
    code: EngineError["code"],
    message: string,
    statusCode = 400,
    retryable = false,
    details?: EngineError["details"],
  ) {
    super(message);
    this.name = "AlterMcpError";
    this.code = code;
    this.statusCode = statusCode;
    this.retryable = retryable;
    this.details = details;
  }

  toEngineError(): EngineError {
    return {
      schemaVersion: ALTER_SCHEMA_VERSION,
      code: this.code,
      message: this.message,
      retryable: this.retryable,
      ...(this.details ? { details: this.details } : {}),
    };
  }
}

interface ModelState extends ModelRecord {
  /** Native engine ID is private to the authenticated local bridge. */
  engineModelId: string;
}

interface ExperimentDraft {
  experimentId: string;
  spec: ExperimentSpec;
  createdAt: string;
  status: "created" | "queued";
  jobId?: string;
}

interface SessionState {
  sessionId: string;
  ownerId: string;
  bridgeTokenDigest: Buffer;
  createdAt: string;
  createdAtMs: number;
  lastActiveAtMs: number;
  models: Map<string, ModelState>;
  jobs: Map<string, McpJob>;
  experimentToJob: Map<string, string>;
  drafts: Map<string, ExperimentDraft>;
  closedAtMs?: number;
}

export interface CreateSessionResult {
  session: SessionDescriptor;
  bridgeToken: string;
  bridgeBasePath: string;
}

export interface AlterMcpServiceOptions {
  apiKeys: readonly ApiKeyConfig[];
  limits?: Partial<Omit<McpLimits, "resourceBudget">> & { resourceBudget?: Partial<McpLimits["resourceBudget"]> };
  now?: () => number;
}

const COMPONENT_TO_INTERVENTIONS: Record<ScanRequest["component"], string[]> = {
  "mlp-channel": ["mlp-channel-ablation"],
  "attention-head": ["attention-head-ablation"],
  "layer-contribution": ["layer-contribution-ablation"],
};

const BUDGET_KEYS = [
  "maxModelBytes", "maxCpuBytes", "maxGpuBytes", "maxContextTokens", "maxBatchSize",
  "maxCandidateComponents", "maxEvaluationExamples", "maxForwardPasses", "maxOperationMs",
  "maxConcurrentExperiments",
] as const satisfies readonly (keyof McpLimits["resourceBudget"])[];
const OPTIMIZER_MAX_CANDIDATES = 8;
const OPTIMIZER_MAX_ITERATIONS = 8;
const OPTIMIZER_MAX_RESAMPLES = 10_000;

function safeModelId(modelId: string): boolean {
  return /^mdl_[A-Za-z0-9_-]{16,64}$/.test(modelId);
}

function safeNativeModelId(value: string): boolean {
  if (!value || value.length > 193 || value.startsWith("/") || value.startsWith("\\") || value.startsWith("~") || /[\\\r\n\0]/.test(value) || /^[A-Za-z]:/.test(value)) return false;
  const parts = value.split("/");
  return parts.length <= 2 && parts.every((part) => part.length > 0 && part.length <= 96
    && /^[A-Za-z0-9._-]+$/.test(part)
    && !new Set([".", ".."]).has(part)
    && !part.startsWith(".") && !part.startsWith("-")
    && !part.endsWith(".") && !part.endsWith("-")
    && !part.includes("..") && !part.includes("--"));
}

function closeEnough(actual: number, expected: number): boolean {
  return Number.isFinite(actual) && Number.isFinite(expected)
    && Math.abs(actual - expected) <= Math.max(1e-8, 1e-6 * Math.max(Math.abs(actual), Math.abs(expected)));
}

function iso(ms: number): string {
  return new Date(ms).toISOString();
}

function inputError(message: string, details?: EngineError["details"]): AlterMcpError {
  return new AlterMcpError("INVALID_REQUEST", message, 400, false, details);
}

function notFound(): AlterMcpError {
  return new AlterMcpError("AUTHORIZATION_FAILED", "The requested session or experiment is not available to this account.", 404);
}

function safeJsonSize(value: unknown): number {
  return Buffer.byteLength(JSON.stringify(value), "utf8");
}

function sha256Text(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

function safeExportName(value: string): boolean {
  return /^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$/.test(value)
    && !value.endsWith(".")
    && !/^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?$/i.test(value);
}

function validateTensorStats(input: unknown): TensorStatsResult | undefined {
  if (!input || typeof input !== "object" || Array.isArray(input)) return undefined;
  const value = input as Record<string, unknown>;
  if (typeof value.tensor !== "string" || !value.tensor || typeof value.dtype !== "string" || !value.dtype) return undefined;
  if (!Array.isArray(value.shape) || value.shape.some((item) => !Number.isSafeInteger(item) || (item as number) <= 0)) return undefined;
  if (!Number.isSafeInteger(value.elementCount) || (value.elementCount as number) < 1) return undefined;
  if (!Number.isSafeInteger(value.sampledElementCount) || (value.sampledElementCount as number) < 0 || (value.sampledElementCount as number) > (value.elementCount as number)) return undefined;
  if (!Number.isSafeInteger(value.finiteElementCount) || (value.finiteElementCount as number) < 0 || (value.finiteElementCount as number) > (value.sampledElementCount as number)) return undefined;
  for (const key of ["minimum", "maximum", "mean", "variance", "standardDeviation", "l1Norm", "l2Norm", "maxAbsoluteValue", "zeroFraction"]) {
    if (value[key] !== null && (typeof value[key] !== "number" || !Number.isFinite(value[key]))) return undefined;
  }
  if (value.finiteElementCount === 0 && ["minimum", "maximum", "mean", "variance", "standardDeviation", "l1Norm", "l2Norm", "maxAbsoluteValue", "zeroFraction"].some((key) => value[key] !== null)) return undefined;
  if (typeof value.minimum === "number" && typeof value.maximum === "number" && value.minimum > value.maximum) return undefined;
  if (!Number.isSafeInteger(value.zeroCount) || (value.zeroCount as number) < 0 || !Number.isSafeInteger(value.nonFiniteCount) || (value.nonFiniteCount as number) < 0) return undefined;
  if ((value.zeroCount as number) > (value.finiteElementCount as number) || (value.finiteElementCount as number) + (value.nonFiniteCount as number) !== (value.sampledElementCount as number)) return undefined;
  if (!Array.isArray(value.overflowedStatistics) || value.overflowedStatistics.some((name) => !["variance", "standardDeviation", "l1Norm", "l2Norm"].includes(String(name)))) return undefined;
  if (!value.sampling || typeof value.sampling !== "object") return undefined;
  const sampling = value.sampling as Record<string, unknown>;
  if (typeof sampling.method !== "string" || !sampling.method || !Number.isSafeInteger(sampling.seed) || (sampling.seed as number) < 0 || typeof sampling.approximate !== "boolean" || !Number.isSafeInteger(sampling.stride) || (sampling.stride as number) < 1 || !Number.isSafeInteger(sampling.offset) || (sampling.offset as number) < 0 || (sampling.offset as number) >= (sampling.stride as number)) return undefined;
  return value as unknown as TensorStatsResult;
}

function validateScanResult(input: unknown): ComponentScanResult | undefined {
  if (!input || typeof input !== "object" || Array.isArray(input)) return undefined;
  const value = input as Record<string, unknown>;
  if (value.schemaVersion !== ALTER_SCHEMA_VERSION || typeof value.modelId !== "string" || !safeModelId(value.modelId)) return undefined;
  if (!new Set(["target-token-probability", "logit-difference", "cross-entropy", "perplexity"]).has(String(value.metric)) || value.status !== "completed") return undefined;
  if (typeof value.baselineMetric !== "number" || !Number.isFinite(value.baselineMetric)) return undefined;
  if (value.metric !== "logit-difference" && value.baselineMetric < 0) return undefined;
  if (typeof value.elapsedMs !== "number" || !Number.isFinite(value.elapsedMs) || value.elapsedMs < 0) return undefined;
  for (const key of ["candidateCount", "forwardPasses"]) {
    if (!Number.isSafeInteger(value[key]) || (value[key] as number) < 0) return undefined;
  }
  if (!Array.isArray(value.rankedCandidates) || !Array.isArray(value.warnings) || !Array.isArray(value.limitations)) return undefined;
  if (value.rankedCandidates.some((entry) => {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) return true;
    const candidate = entry as Record<string, unknown>;
    if (typeof candidate.candidateId !== "string" || !candidate.candidateId || !candidate.intervention || typeof candidate.intervention !== "object" || Array.isArray(candidate.intervention)) return true;
    for (const key of ["baselineMetric", "modifiedMetric"]) {
      if (typeof candidate[key] !== "number" || !Number.isFinite(candidate[key])) return true;
      if (value.metric !== "logit-difference" && (candidate[key] as number) < 0) return true;
    }
    if (typeof candidate.executionTimeMs !== "number" || !Number.isFinite(candidate.executionTimeMs) || candidate.executionTimeMs < 0) return true;
    if (typeof candidate.absoluteChange !== "number" || !Number.isFinite(candidate.absoluteChange)) return true;
    if (candidate.relativeChange !== null && (typeof candidate.relativeChange !== "number" || !Number.isFinite(candidate.relativeChange))) return true;
    if (!Number.isSafeInteger(candidate.numberOfExamples) || (candidate.numberOfExamples as number) < 1) return true;
    if (!candidate.metrics || typeof candidate.metrics !== "object" || Array.isArray(candidate.metrics) || Object.values(candidate.metrics as Record<string, unknown>).some((metric) => typeof metric !== "number" || !Number.isFinite(metric))) return true;
    return false;
  })) return undefined;
  if ([...value.warnings, ...value.limitations].some((entry) => typeof entry !== "string")) return undefined;
  return value as unknown as ComponentScanResult;
}

function validateJobOutput(operation: RemoteOperation, input: unknown): McpJobOutput | undefined {
  if (!input || typeof input !== "object" || Array.isArray(input)) return undefined;
  const value = input as Record<string, unknown>;
  if (operation === "get_tensor_stats") {
    const stats = validateTensorStats(value.stats);
    return stats ? { kind: "tensor-stats", stats } : undefined;
  }
  if (operation === "run_experiment") {
    const result = validateExperimentResult(value.result);
    const artifact = validateExperimentArtifact(value.artifact);
    if (!result.valid || !result.value || !artifact.valid || !artifact.value || result.value.status !== "completed" || artifact.value.result.experimentId !== result.value.experimentId) return undefined;
    return { kind: "experiment", result: result.value, artifact: artifact.value };
  }
  if (operation === "scan_components") {
    const result = validateScanResult(value.result);
    return result ? { kind: "component-scan", result } : undefined;
  }
  if (operation === "optimize_model") {
    if (value.kind !== "optimization") return undefined;
    const result = validateOptimizationResult(value.result);
    return result.valid && result.value ? { kind: "optimization", result: result.value } : undefined;
  }
  if (operation === "export_checkpoint") {
    if (value.kind !== "checkpoint-export") return undefined;
    const result = validateCheckpointExportResultV1(value.result);
    return result.valid && result.value ? { kind: "checkpoint-export", result: result.value } : undefined;
  }
  return undefined;
}

function experimentOutputMatchesRequest(
  experimentId: string,
  request: ExperimentSpec,
  output: Extract<McpJobOutput, { kind: "experiment" }>,
  manifest: ModelManifest | undefined,
): boolean {
  const { result, artifact } = output;
  if (
    !manifest
    || result.experimentId !== experimentId
    || artifact.artifactId !== `${experimentId}.alter`
    || artifact.result.experimentId !== experimentId
    || artifact.model.modelId !== request.modelId
    || artifact.model.architecture !== manifest.architecture
    || (manifest.fingerprint !== undefined && artifact.model.fingerprint !== manifest.fingerprint)
    || artifact.backend !== request.backend
    || !isDeepStrictEqual(artifact.evaluation, request.evaluation)
    || !isDeepStrictEqual(artifact.interventions, request.interventions)
    || !isDeepStrictEqual(artifact.result, result)
    || result.baseline.metric !== request.evaluation.metric
    || result.modified.metric !== request.evaluation.metric
    || artifact.resourceUsage.forwardPasses !== request.evaluation.examples.length * 2
  ) return false;

  const baselineExamples = result.baseline.examples;
  const modifiedExamples = result.modified.examples;
  if (baselineExamples.length !== request.evaluation.examples.length || modifiedExamples.length !== request.evaluation.examples.length) return false;
  for (let index = 0; index < request.evaluation.examples.length; index += 1) {
    const requested = request.evaluation.examples[index];
    const baseline = baselineExamples[index];
    const modified = modifiedExamples[index];
    if (
      baseline.inputText !== requested.inputText
      || modified.inputText !== requested.inputText
      || baseline.targetTokenId !== modified.targetTokenId
    ) return false;
    if ("targetTokenId" in requested && (baseline.targetTokenId !== requested.targetTokenId || modified.targetTokenId !== requested.targetTokenId)) return false;
    if (request.evaluation.metric === "logit-difference") {
      if (baseline.negativeTokenId === undefined || baseline.negativeTokenId !== modified.negativeTokenId || baseline.negativeTokenId === baseline.targetTokenId) return false;
      if (request.evaluation.negativeTokenId !== undefined && baseline.negativeTokenId !== request.evaluation.negativeTokenId) return false;
    }
  }
  return true;
}

function scanOutputMatchesRequest(request: ScanRequest, output: Extract<McpJobOutput, { kind: "component-scan" }>, manifest: ModelManifest | undefined): boolean {
  const result = output.result;
  const allowedInterventions = COMPONENT_TO_INTERVENTIONS[request.component];
  if (
    !manifest
    || manifest.modelId !== request.modelId
    || result.modelId !== request.modelId
    || result.metric !== request.evaluation.metric
    || (result.metric === "target-token-probability" && result.baselineMetric > 1)
    || result.candidateCount < 1
    || result.candidateCount > request.maxCandidates
    || result.candidateCount !== result.rankedCandidates.length
    || result.forwardPasses !== result.candidateCount * request.evaluation.examples.length * 2
  ) return false;
  const seenCandidateIds = new Set<string>();
  const allowedFieldsByKind: Record<string, readonly string[]> = {
    "mlp-channel-ablation": ["kind", "layer", "neuron"],
    "attention-head-ablation": ["kind", "layer", "head"],
    "layer-contribution-ablation": ["kind", "layer", "component"],
  };
  const requiredMetrics = ["baselineMean", "modifiedMean", "deltaMean", "meanAbsoluteDelta", "meanProbabilityDelta", "meanAbsoluteProbabilityDelta"];
  const details = manifest.architectureDetails;
  const layersWithTensors = new Set(manifest.tensors.flatMap((tensor) => tensor.layer === undefined ? [] : [tensor.layer]));
  return result.rankedCandidates.every((candidate) => {
    const intervention = candidate.intervention as Record<string, unknown>;
    const kind = String(intervention.kind);
    const allowedFields = allowedFieldsByKind[kind];
    const baseline = candidate.baselineMetric;
    const modified = candidate.modifiedMetric;
    const delta = modified - baseline;
    const relative = Math.abs(baseline) > 1e-12 ? delta / Math.abs(baseline) : null;
    const metrics = candidate.metrics as Record<string, number>;
    if (!allowedFields || Object.keys(intervention).some((key) => !allowedFields.includes(key))) return false;
    if (!Number.isSafeInteger(intervention.layer) || (intervention.layer as number) < 0) return false;
    const layer = intervention.layer as number;
    if ((details?.layers !== undefined && layer >= details.layers) || (layersWithTensors.size > 0 && !layersWithTensors.has(layer))) return false;
    if (request.component === "mlp-channel") {
      if (!Number.isSafeInteger(intervention.neuron) || (intervention.neuron as number) < 0) return false;
      const cFc = manifest.tensors.find((tensor) => tensor.layer === layer && tensor.component === "mlp" && tensor.name.endsWith(".mlp.c_fc.weight"));
      const width = details?.mlpSize ?? cFc?.shape.at(-1);
      if (width !== undefined && (intervention.neuron as number) >= width) return false;
    } else if (request.component === "attention-head") {
      if (!Number.isSafeInteger(intervention.head) || (intervention.head as number) < 0) return false;
      if (details?.attentionHeads !== undefined && (intervention.head as number) >= details.attentionHeads) return false;
    } else if (intervention.component !== "attn" && intervention.component !== "mlp") return false;
    const candidateIdFields = ["layer", "component", "head", "neuron"];
    const expectedCandidateId = [kind, ...candidateIdFields.filter((key) => Object.hasOwn(intervention, key)).map((key) => `${key}=${String(intervention[key])}`)].join("/");
    if (candidate.candidateId !== expectedCandidateId || seenCandidateIds.has(candidate.candidateId)) return false;
    seenCandidateIds.add(candidate.candidateId);
    if (requiredMetrics.some((key) => !Object.hasOwn(metrics, key))) return false;
    if (relative === null ? Object.hasOwn(metrics, "relativeChange") : !Object.hasOwn(metrics, "relativeChange")) return false;
    if (
      !allowedInterventions.includes(String(intervention.kind))
      || candidate.numberOfExamples !== request.evaluation.examples.length
      || (request.layer !== undefined && intervention.layer !== request.layer)
      || !Number.isFinite(delta)
      || (relative !== null && !Number.isFinite(relative))
      || !closeEnough(baseline, result.baselineMetric)
      || !closeEnough(candidate.absoluteChange, delta)
      || (relative === null ? candidate.relativeChange !== null : typeof candidate.relativeChange !== "number" || !closeEnough(candidate.relativeChange, relative))
      || (request.evaluation.metric === "target-token-probability" && (baseline > 1 || modified > 1))
    ) return false;
    const expectedMetrics: Record<string, number | undefined> = {
      baselineMean: baseline,
      modifiedMean: modified,
      deltaMean: delta,
      relativeChange: relative ?? undefined,
    };
    for (const [key, expected] of Object.entries(expectedMetrics)) {
      if (metrics[key] !== undefined) {
        if (expected === undefined || !closeEnough(metrics[key], expected)) return false;
      }
    }
    if (Math.abs(baseline) <= 1e-12 && Object.hasOwn(metrics, "relativeChange")) return false;
    if (metrics.meanAbsoluteDelta < 0 || metrics.meanAbsoluteDelta + Math.max(1e-8, 1e-6 * metrics.meanAbsoluteDelta) < Math.abs(delta)) return false;
    if (request.evaluation.metric === "target-token-probability" && (metrics.meanAbsoluteDelta > 1 || !closeEnough(metrics.meanAbsoluteDelta, metrics.meanAbsoluteProbabilityDelta))) return false;
    if (metrics.meanProbabilityDelta !== undefined && Math.abs(metrics.meanProbabilityDelta) > 1) return false;
    if (metrics.meanAbsoluteProbabilityDelta < 0 || metrics.meanAbsoluteProbabilityDelta > 1) return false;
    if (metrics.meanProbabilityDelta !== undefined && metrics.meanAbsoluteProbabilityDelta !== undefined
      && metrics.meanAbsoluteProbabilityDelta + 1e-8 < Math.abs(metrics.meanProbabilityDelta)) return false;
    if (request.evaluation.metric === "target-token-probability" && metrics.meanProbabilityDelta !== undefined
      && !closeEnough(metrics.meanProbabilityDelta, delta)) return false;
    return true;
  });
}

function optimizationOutputMatchesRequest(
  optimizationId: string,
  request: OptimizationRequest,
  output: Extract<McpJobOutput, { kind: "optimization" }>,
  manifest: ModelManifest | undefined,
): boolean {
  const { result } = output;
  const expectedProvenance = {
    development: request.development.dataset,
    developmentRegressionSets: request.developmentRegressionSets.map((set) => ({ name: set.name, dataset: set.evaluation.dataset })),
    heldOut: request.heldOut.dataset,
    heldOutRegressionSets: request.heldOutRegressionSets.map((set) => ({ name: set.name, dataset: set.evaluation.dataset })),
  };
  const evaluationSummaryMatches = (summary: { metric: string; exampleCount: number }, evaluation: OptimizationRequest["development"]["evaluation"]): boolean =>
    summary.metric === evaluation.metric && summary.exampleCount === evaluation.examples.length;
  const regressionChecksMatch = (
    checks: Array<{ name: string; maxWorsening: number; baseline: { metric: string; exampleCount: number }; modified: { metric: string; exampleCount: number } }>,
    requested: OptimizationRequest["developmentRegressionSets"],
  ): boolean => checks.length === requested.length && checks.every((check, index) => {
    const spec = requested[index];
    return check.name === spec.name
      && check.maxWorsening === spec.maxWorsening
      && evaluationSummaryMatches(check.baseline, spec.evaluation.evaluation)
      && evaluationSummaryMatches(check.modified, spec.evaluation.evaluation);
  });
  const developmentMatches = (
    development: { baseline: { metric: string; exampleCount: number }; modified: { metric: string; exampleCount: number } },
    regressionChecks: Parameters<typeof regressionChecksMatch>[0],
    evaluation: OptimizationRequest["development"],
    regressionSets: OptimizationRequest["developmentRegressionSets"],
  ): boolean => evaluationSummaryMatches(development.baseline, evaluation.evaluation)
    && evaluationSummaryMatches(development.modified, evaluation.evaluation)
    && regressionChecksMatch(regressionChecks, regressionSets);
  const heldOutRegressionsMatch = result.heldOutRegressionSets.length === request.heldOutRegressionSets.length
    && result.heldOutRegressionSets.every((check, index) => {
      const spec = request.heldOutRegressionSets[index];
      return check.name === spec.name
        && check.maxWorsening === spec.maxWorsening
        && evaluationSummaryMatches(check.baseline, spec.evaluation.evaluation)
        && evaluationSummaryMatches(check.modified, spec.evaluation.evaluation);
    });
  const maximumRankings = request.searchSpace.maxCandidates * request.maxIterations;
  if (
    !manifest
    || manifest.modelId !== request.modelId
    || result.optimizationId !== optimizationId
    || result.modelId !== request.modelId
    || result.backend !== "pytorch-cpu"
    || !manifest.checkpointContent
    || !isDeepStrictEqual(result.sourceCheckpoint, manifest.checkpointContent)
    || !isDeepStrictEqual(result.objective, request.objective)
    || !isDeepStrictEqual(result.datasetProvenance, expectedProvenance)
    || result.iterations.length > request.maxIterations
    || result.developmentRankings.length > maximumRankings
    || result.iterations.some((iteration) => iteration.iteration > request.maxIterations)
    || result.developmentRankings.some((ranking) => ranking.iteration > request.maxIterations)
    || result.proposedInterventions.length > request.maxIterations
    || result.acceptedInterventions.length > result.proposedInterventions.length
    || (result.status !== "no-candidate" && !heldOutRegressionsMatch)
    || result.resourceUsage.forwardPasses > request.resourceBudget.maxForwardPasses
    || result.resourceUsage.elapsedMs > request.resourceBudget.maxOperationMs
    || result.resourceUsage.modelLoads > request.searchSpace.maxCandidates * request.maxIterations + 1
  ) return false;

  const requestedKinds = new Set<string>(request.searchSpace.interventionKinds);
  const requestedLayers = request.searchSpace.layers === undefined ? undefined : new Set(request.searchSpace.layers);
  const candidateMatchesSearch = (candidate: { kind: string; layer?: number; scale?: number }): boolean =>
    requestedKinds.has(candidate.kind)
    && (requestedLayers === undefined || (candidate.layer !== undefined && requestedLayers.has(candidate.layer)))
    && (candidate.kind !== "activation-scaling" || request.searchSpace.activationScales === undefined || (candidate.scale !== undefined && request.searchSpace.activationScales.includes(candidate.scale)));
  if (
    [...result.proposedInterventions, ...result.acceptedInterventions].some((candidate) => !candidateMatchesSearch(candidate))
    || result.developmentRankings.some((ranking) => !candidateMatchesSearch(ranking.candidate)
      || !developmentMatches(ranking.development, ranking.developmentRegressionChecks, request.development, request.developmentRegressionSets))
    || result.iterations.some((iteration) => !candidateMatchesSearch(iteration.candidate)
      || !developmentMatches(iteration.development, iteration.developmentRegressionChecks, request.development, request.developmentRegressionSets))
  ) return false;

  if (result.status === "no-candidate") {
    return result.iterations.length === 0
      && result.proposedInterventions.length === 0
      && result.acceptedInterventions.length === 0
      && result.heldOut === null
      && result.heldOutRegressionSets.length === 0
      && result.statisticalSupport.status === "unverified"
      && result.statisticalSupport.sampleCount === 0
      && result.statisticalSupport.pValue === null
      && result.statisticalSupport.oneSidedLowerConfidenceBound === null;
  }
  if (!result.heldOut || !evaluationSummaryMatches(result.heldOut.baseline, request.heldOut.evaluation)
    || !evaluationSummaryMatches(result.heldOut.modified, request.heldOut.evaluation)
    || result.heldOut.minimumHeldOutImprovement !== request.objective.minimumHeldOutImprovement
    || result.heldOut.statistics.sampleCount !== result.heldOut.pairedImprovements.length
    || result.heldOut.statistics.method !== result.statisticalSupport.method
    || result.heldOut.statistics.alpha !== result.statisticalSupport.alpha
    || result.heldOut.statistics.seed !== result.statisticalSupport.seed
    || result.heldOut.statistics.resamples !== result.statisticalSupport.resamples
    || result.heldOut.statistics.sampleCount !== result.statisticalSupport.sampleCount
    || result.heldOut.statistics.pValue !== result.statisticalSupport.pValue
    || result.heldOut.statistics.oneSidedLowerConfidenceBound !== result.statisticalSupport.oneSidedLowerConfidenceBound) return false;
  if (result.statisticalSupport.alpha !== request.statisticalTest.alpha
    || result.statisticalSupport.seed !== request.statisticalTest.seed
    || result.statisticalSupport.resamples !== request.statisticalTest.resamples) return false;
  if (result.status === "accepted") {
    return result.proposedInterventions.length > 0
      && isDeepStrictEqual(result.acceptedInterventions, result.proposedInterventions)
      && result.heldOut !== null
      && result.heldOut.objectivePassed
      && result.heldOutRegressionSets.every((set) => set.passed)
      && result.statisticalSupport.status === "supported";
  }
  return result.proposedInterventions.length > 0
    && result.acceptedInterventions.length === 0
    && result.heldOut !== null
    && !(result.heldOut.objectivePassed
      && result.heldOutRegressionSets.every((set) => set.passed)
      && result.statisticalSupport.status === "supported");
}

function checkpointExportOutputMatchesRequest(
  request: CheckpointExportRequestV1,
  output: Extract<McpJobOutput, { kind: "checkpoint-export" }>,
  optimization: Extract<McpJobOutput, { kind: "optimization" }> | undefined,
  optimizationRequest: OptimizationRequest | undefined,
  bridgeContext: CheckpointExportBridgeContext,
  manifest: ModelManifest | undefined,
): boolean {
  if (!optimization || !optimizationRequest || !manifest?.checkpointContent) return false;
  const source = optimization.result;
  const result = output.result;
  const history = result.history;
  const acceptedRecords = history.modifications.filter((record) => record.decision.status === "accepted");
  if (
    source.status !== "accepted"
    || source.acceptedInterventions.length === 0
    || optimizationRequest.modelId !== request.modelId
    || request.modelId !== source.modelId
    || request.optimizationId !== source.optimizationId
    || request.expectedSourceCheckpointSha256 !== source.sourceCheckpoint.sha256
    || request.expectedSourceCheckpointSha256 !== manifest.checkpointContent.sha256
    || result.exportId !== request.exportId
    || result.modelId !== request.modelId
    || result.optimizationId !== request.optimizationId
    || result.sourceCheckpointSha256 !== request.expectedSourceCheckpointSha256
    || !isDeepStrictEqual(history.sourceCheckpoint, source.sourceCheckpoint)
    || !isDeepStrictEqual(history.sourceCheckpoint, manifest.checkpointContent)
    || !isDeepStrictEqual(history.currentCheckpoint, result.outputCheckpoint)
    || result.maxAbsLogitDifference > result.absoluteTolerance
    || acceptedRecords.length !== source.acceptedInterventions.length
    || !isDeepStrictEqual(acceptedRecords.map((record) => record.method.configuration), source.acceptedInterventions)
    || history.modifications.some((record) =>
      record.reproducibility.optimizationId !== request.optimizationId
      || record.reproducibility.requestSha256 !== bridgeContext.requestSha256
      || record.reproducibility.resultSha256 !== bridgeContext.resultSha256
      || record.reversal.sourceCheckpointSha256 !== request.expectedSourceCheckpointSha256)
  ) return false;

  const heldOut = source.heldOut;
  const finalAccepted = acceptedRecords.at(-1);
  if (!heldOut || !finalAccepted || finalAccepted.evaluation.scope !== "held-out") return false;
  const objective = finalAccepted.evaluation.objective;
  if (
    objective.metric !== source.objective.metric
    || objective.direction !== source.objective.direction
    || !isDeepStrictEqual(objective.baseline, heldOut.baseline)
    || !isDeepStrictEqual(objective.modified, heldOut.modified)
    || objective.orientedImprovement !== heldOut.orientedImprovement
    || objective.minimumImprovement !== heldOut.minimumHeldOutImprovement
    || objective.passed !== heldOut.objectivePassed
    || finalAccepted.evaluation.regressionSets.length !== source.heldOutRegressionSets.length
  ) return false;
  return finalAccepted.evaluation.regressionSets.every((check, index) => {
    const expected = source.heldOutRegressionSets[index];
    const requested = optimizationRequest.heldOutRegressionSets[index];
    return check.name === expected.name
      && check.metric === requested.evaluation.evaluation.metric
      && check.direction === requested.direction
      && isDeepStrictEqual(check.baseline, expected.baseline)
      && isDeepStrictEqual(check.modified, expected.modified)
      && check.orientedWorsening === expected.orientedWorsening
      && check.maxWorsening === expected.maxWorsening
      && check.passed === expected.passed;
  });
}

function engineError(input: unknown): EngineError | undefined {
  if (!input || typeof input !== "object" || Array.isArray(input)) return undefined;
  const value = input as Record<string, unknown>;
  if (value.schemaVersion !== ALTER_SCHEMA_VERSION || !isEngineErrorCode(value.code) || typeof value.message !== "string" || !value.message || typeof value.retryable !== "boolean") return undefined;
  const details = value.details;
  if (details !== undefined && (!details || typeof details !== "object" || Array.isArray(details) || Object.values(details as Record<string, unknown>).some((item) => !["string", "number", "boolean"].includes(typeof item) && item !== null))) return undefined;
  return value as unknown as EngineError;
}

export class AlterMcpService {
  readonly #limits: McpLimits;
  readonly #now: () => number;
  readonly #apiKeys: ApiKeyAuthenticator;
  readonly #sessions = new Map<string, SessionState>();

  constructor(options: AlterMcpServiceOptions) {
    this.#now = options.now ?? Date.now;
    this.#limits = {
      ...DEFAULT_LIMITS,
      ...options.limits,
      resourceBudget: { ...DEFAULT_LIMITS.resourceBudget, ...options.limits?.resourceBudget },
    };
    this.#apiKeys = new ApiKeyAuthenticator(options.apiKeys);
  }

  get ready(): boolean {
    return this.#apiKeys.configured;
  }

  get limits(): Readonly<McpLimits> {
    return this.#limits;
  }

  authenticateApiKey(key: string | undefined): string | undefined {
    return this.#apiKeys.authenticate(key ? `Bearer ${key}` : undefined);
  }

  createSession(ownerId: string): CreateSessionResult {
    this.#requireReady();
    this.cleanup();
    const active = [...this.#sessions.values()].filter((session) => !session.closedAtMs);
    const owned = active.filter((session) => session.ownerId === ownerId);
    if (this.#sessions.size >= this.#limits.maxSessions || owned.length >= this.#limits.maxSessionsPerPrincipal) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The active session limit has been reached.", 429, true);
    }
    const now = this.#now();
    const sessionId = randomUUID();
    const bridgeToken = createBridgeToken();
    const session: SessionState = {
      sessionId,
      ownerId,
      bridgeTokenDigest: digestBridgeToken(bridgeToken),
      createdAt: iso(now),
      createdAtMs: now,
      lastActiveAtMs: now,
      models: new Map(),
      jobs: new Map(),
      experimentToJob: new Map(),
      drafts: new Map(),
    };
    this.#sessions.set(sessionId, session);
    return {
      session: this.#descriptor(session),
      bridgeToken,
      bridgeBasePath: `/bridge/sessions/${sessionId}`,
    };
  }

  listSessions(ownerId: string): SessionSummary[] {
    this.cleanup();
    return [...this.#sessions.values()]
      .filter((session) => session.ownerId === ownerId && !session.closedAtMs)
      .map((session) => this.#summary(session));
  }

  getCapabilities(ownerId: string): BackendCapabilities[] {
    const models = [...this.#sessions.values()]
      .filter((session) => session.ownerId === ownerId && !session.closedAtMs && !this.#isExpired(session))
      .flatMap((session) => [...session.models.values()].map(({ manifest }) => manifest));
    const operations = [...new Set(models.flatMap((manifest) => manifest.supportedOperations))].sort();
    const interventionKinds = ["mlp-channel-ablation", "attention-head-ablation", "layer-contribution-ablation", "activation-scaling", "weight-masking"]
      .filter((kind) => operations.includes(kind)) as BackendCapabilities["interventionKinds"];
    const architectures = [...new Set(models.map((manifest) => manifest.architecture))].sort();
    const modelFormats = [...new Set(models.map((manifest) => manifest.format))].sort();
    return [{
      schemaVersion: ALTER_SCHEMA_VERSION,
      backend: "pytorch-cpu",
      displayName: "Local Python engine over the Alter bridge",
      available: models.length > 0,
      modelFormats: models.length > 0 ? modelFormats : ["safetensors"],
      architectures,
      operations,
      interventionKinds,
      resourceLimits: structuredClone(this.#limits.resourceBudget),
      limitations: models.length > 0
        ? [...new Set(models.flatMap((manifest) => manifest.limitations))]
        : ["Connect a local Alter bridge and register a model to inspect its engine capabilities."],
    }];
  }

  getSession(ownerId: string, sessionId: string): SessionSummary {
    const session = this.#ownedSession(ownerId, sessionId);
    this.#touch(session);
    return this.#summary(session);
  }

  authenticateBridge(token: string | undefined, sessionId: string): SessionState {
    if (!token) throw new AlterMcpError("AUTHENTICATION_FAILED", "A valid bridge bearer token is required.", 401);
    const session = this.#sessions.get(sessionId);
    if (!session || session.closedAtMs) throw new AlterMcpError("SESSION_EXPIRED", "The bridge session has expired or is unavailable.", 401);
    if (!bridgeTokenMatches(token, session.bridgeTokenDigest)) throw new AlterMcpError("AUTHENTICATION_FAILED", "The bridge bearer token is invalid.", 401);
    if (this.#isExpired(session)) {
      this.#expireSession(session);
      throw new AlterMcpError("SESSION_EXPIRED", "The bridge session has expired or is unavailable.", 401);
    }
    this.#touch(session);
    return session;
  }

  heartbeat(session: SessionState): SessionDescriptor {
    this.#touch(session);
    return this.#descriptor(session);
  }

  bridgeHeartbeat(token: string | undefined, sessionId: string): SessionDescriptor {
    return this.heartbeat(this.authenticateBridge(token, sessionId));
  }

  registerBridgeModel(token: string | undefined, sessionId: string, input: unknown): ModelManifest {
    return this.registerModel(this.authenticateBridge(token, sessionId), input);
  }

  nextBridgeJob(token: string | undefined, sessionId: string): McpJob | undefined {
    const session = this.authenticateBridge(token, sessionId);
    const job = this.nextJob(session);
    if (!job || job.operation !== "export_checkpoint") return job;
    return {
      ...job,
      checkpointExportContext: this.#checkpointExportContext(session, job.request as CheckpointExportRequestV1),
    };
  }

  getBridgeJobForToken(token: string | undefined, sessionId: string, jobId: string): McpJob {
    return this.getBridgeJob(this.authenticateBridge(token, sessionId), jobId);
  }

  getBridgeJobStatusForToken(token: string | undefined, sessionId: string, jobId: string): PublicJobStatus {
    return this.getBridgeJobStatus(this.authenticateBridge(token, sessionId), jobId);
  }

  completeBridgeJobForToken(token: string | undefined, sessionId: string, jobId: string, input: unknown): PublicJobStatus {
    return this.completeBridgeJob(this.authenticateBridge(token, sessionId), jobId, input);
  }

  updateBridgeProgressForToken(token: string | undefined, sessionId: string, jobId: string, input: unknown): PublicJobStatus {
    const session = this.authenticateBridge(token, sessionId);
    const job = session.jobs.get(jobId);
    if (!job) throw new AlterMcpError("INVALID_REQUEST", "The requested bridge job is not available.", 404);
    if (job.status !== "running" || job.cancelRequested) throw new AlterMcpError("INVALID_REQUEST", "Progress updates are accepted only for a running job.", 409);
    if (!input || typeof input !== "object" || Array.isArray(input)) throw inputError("Progress must be an object.");
    const value = input as Record<string, unknown>;
    if (!Number.isSafeInteger(value.completedSteps) || (value.completedSteps as number) < 0 || !Number.isSafeInteger(value.totalSteps) || (value.totalSteps as number) < 1 || (value.completedSteps as number) > (value.totalSteps as number)) {
      throw inputError("Progress steps must be safe integers with 0 <= completedSteps <= totalSteps.");
    }
    if (value.phase !== undefined && (typeof value.phase !== "string" || value.phase.length > 80 || /[\r\n\0]/.test(value.phase))) throw inputError("Progress phase must be a safe string of at most 80 characters.");
    job.progress = { completedSteps: value.completedSteps as number, totalSteps: value.totalSteps as number, ...(typeof value.phase === "string" ? { phase: value.phase } : {}) };
    job.updatedAt = iso(this.#now());
    return makePublicJobStatus(job);
  }

  closeBridgeSession(token: string | undefined, sessionId: string): void {
    this.#expireSession(this.authenticateBridge(token, sessionId));
  }

  registerModel(session: SessionState, input: unknown): ModelManifest {
    if (safeJsonSize(input) > this.#limits.maxResultBytes) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Model metadata exceeds the bridge result size limit.", 413);
    const submitted = input && typeof input === "object" && !Array.isArray(input) ? input as Record<string, unknown> : undefined;
    const nativeModelId = submitted?.nativeModelId;
    const manifestInput = submitted && Object.hasOwn(submitted, "nativeModelId")
      ? Object.fromEntries(Object.entries(submitted).filter(([key]) => key !== "nativeModelId"))
      : input;
    if (nativeModelId !== undefined && (typeof nativeModelId !== "string" || !safeNativeModelId(nativeModelId))) {
      throw inputError("nativeModelId must be a safe model identifier supplied by the authenticated local bridge.");
    }
    const parsed = validateModelManifest(manifestInput);
    if (!parsed.valid || !parsed.value) throw inputError("The model manifest does not match the Alter v1 contract.", { errorCount: parsed.errors.length });
    const manifest = parsed.value;
    if (!safeModelId(manifest.modelId)) throw inputError("Model identifiers must be opaque mdl_ identifiers generated by the local bridge.");
    if (/[\\/\r\n\0]/.test(manifest.displayName)) throw inputError("Model displayName must not contain a local filesystem path.");
    if (manifest.totalFileBytes > this.#limits.maxModelBytes) throw new AlterMcpError("MODEL_TOO_LARGE", "The registered model exceeds the server model-size limit.", 413);
    const existing = session.models.get(manifest.modelId);
    if (!existing && session.models.size >= this.#limits.maxModelsPerSession) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The model limit for this session has been reached.", 429);
    const now = this.#now();
    session.models.set(manifest.modelId, {
      manifest: structuredClone(manifest),
      engineModelId: typeof nativeModelId === "string" ? nativeModelId : existing?.engineModelId ?? manifest.modelId,
      registeredAt: existing?.registeredAt ?? iso(now),
      lastActiveAt: iso(now),
    });
    this.#touch(session);
    return manifest;
  }

  getModelInfo(ownerId: string, sessionId: string, modelId: string): ModelManifest {
    const session = this.#ownedSession(ownerId, sessionId);
    const model = this.#model(session, modelId);
    model.lastActiveAt = iso(this.#now());
    this.#touch(session);
    return structuredClone(model.manifest);
  }

  listTensors(ownerId: string, sessionId: string, modelId: string, offset: number, limit: number): TensorPage {
    if (!Number.isSafeInteger(offset) || offset < 0) throw inputError("offset must be a non-negative safe integer.");
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 200) throw inputError("limit must be between 1 and 200.");
    const session = this.#ownedSession(ownerId, sessionId);
    const model = this.#model(session, modelId);
    const tensors = model.manifest.tensors.slice(offset, offset + limit) as TensorDescriptor[];
    model.lastActiveAt = iso(this.#now());
    this.#touch(session);
    return { modelId, offset, limit, returned: tensors.length, total: model.manifest.tensors.length, tensors: structuredClone(tensors) };
  }

  createExperiment(ownerId: string, sessionId: string, input: Omit<ExperimentSpec, "schemaVersion" | "experimentId" | "modelId"> & { modelId: string }): { experimentId: string; status: "created"; modelId: string; expiresAt: string } {
    const session = this.#ownedSession(ownerId, sessionId);
    if ([...session.drafts.values()].filter((draft) => draft.status === "created").length >= this.#limits.maxDraftsPerSession) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The unqueued experiment draft limit for this session has been reached.", 429, true);
    }
    const model = this.#model(session, input.modelId);
    const experimentId = randomUUID();
    const rawSpec = { ...input, schemaVersion: ALTER_SCHEMA_VERSION, experimentId };
    const parsed = validateExperimentSpec(rawSpec);
    if (!parsed.valid || !parsed.value) throw inputError("The experiment specification does not match the Alter v1 contract.", { errorCount: parsed.errors.length });
    const spec = parsed.value;
    this.#validateExperiment(session, model.manifest, spec);
    const draft: ExperimentDraft = { experimentId, spec: structuredClone(spec), createdAt: iso(this.#now()), status: "created" };
    session.drafts.set(experimentId, draft);
    this.#touch(session);
    return { experimentId, status: "created", modelId: input.modelId, expiresAt: iso(this.#now() + this.#limits.jobTtlMs) };
  }

  runExperiment(ownerId: string, sessionId: string, experimentId: string): PublicJobStatus {
    const session = this.#ownedSession(ownerId, sessionId);
    const draft = session.drafts.get(experimentId);
    if (!draft) throw notFound();
    if (draft.status !== "created") throw inputError("This experiment has already been queued.");
    const model = this.#model(session, draft.spec.modelId);
    this.#validateExperiment(session, model.manifest, draft.spec);
    const job = this.#queue(session, "run_experiment", experimentId, draft.spec);
    draft.status = "queued";
    draft.jobId = job.jobId;
    return makePublicJobStatus(job);
  }

  queueTensorStats(ownerId: string, sessionId: string, modelId: string, tensorName: string, maxElements: number): PublicJobStatus {
    if (!Number.isSafeInteger(maxElements) || maxElements < 1 || maxElements > 1_000_000) throw inputError("maxElements must be between 1 and 1,000,000.");
    if (typeof tensorName !== "string" || tensorName.length < 1 || tensorName.length > 512) throw inputError("tensorName must be a non-empty string of at most 512 characters.");
    const session = this.#ownedSession(ownerId, sessionId);
    const model = this.#model(session, modelId);
    if (!model.manifest.supportedOperations.includes("tensor-statistics")) throw new AlterMcpError("OPERATION_UNSUPPORTED", "The connected model does not support tensor statistics.", 422);
    if (!model.manifest.tensors.some((tensor) => tensor.name === tensorName)) throw inputError("The requested tensor is not registered for this model.");
    const experimentId = randomUUID();
    const request = { modelId, tensorName, maxElements };
    return makePublicJobStatus(this.#queue(session, "get_tensor_stats", experimentId, request));
  }

  queueScan(ownerId: string, sessionId: string, request: ScanRequest): PublicJobStatus {
    const session = this.#ownedSession(ownerId, sessionId);
    const model = this.#model(session, request.modelId);
    const evaluation = validateEvaluationSpec(request.evaluation);
    if (!evaluation.valid) throw inputError("The component scan evaluation does not match the Alter v1 contract.", { errorCount: evaluation.errors.length });
    if (model.manifest.architecture !== "gpt2" && !model.manifest.architecture.toLowerCase().includes("gpt2")) {
      throw new AlterMcpError("MODEL_ARCHITECTURE_UNSUPPORTED", "Component scans are currently supported only for GPT-2 compatible models.", 422);
    }
    if (request.evaluation.examples.length > this.#limits.resourceBudget.maxEvaluationExamples) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Evaluation example count exceeds the MCP server limit.", 413);
    if (request.maxCandidates < 1 || request.maxCandidates > this.#limits.resourceBudget.maxCandidateComponents) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Candidate count exceeds the MCP server limit.", 413);
    if (request.maxCandidates * request.evaluation.examples.length * 2 > this.#limits.resourceBudget.maxForwardPasses) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The requested scan exceeds the MCP forward-pass limit.", 413);
    this.#validateBudget(request.resourceBudget);
    if (request.evaluation.examples.length > request.resourceBudget.maxEvaluationExamples) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Evaluation example count exceeds maxEvaluationExamples.", 413);
    if (request.maxCandidates > request.resourceBudget.maxCandidateComponents) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Candidate count exceeds maxCandidateComponents.", 413);
    if (request.maxCandidates * request.evaluation.examples.length * 2 > request.resourceBudget.maxForwardPasses) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The scan exceeds maxForwardPasses.", 413);
    if (request.resourceBudget.maxModelBytes < model.manifest.totalFileBytes) throw new AlterMcpError("MODEL_TOO_LARGE", "The connected model is larger than the requested maxModelBytes budget.", 413);
    const supportedKind = COMPONENT_TO_INTERVENTIONS[request.component];
    if (!supportedKind) throw new AlterMcpError("OPERATION_UNSUPPORTED", "This component scan type is not supported.", 422);
    const experimentId = randomUUID();
    return makePublicJobStatus(this.#queue(session, "scan_components", experimentId, structuredClone(request)));
  }

  queueOptimization(
    ownerId: string,
    sessionId: string,
    input: Omit<OptimizationRequest, "schemaVersion" | "optimizationId">,
  ): PublicJobStatus {
    const session = this.#ownedSession(ownerId, sessionId);
    const model = this.#model(session, input.modelId);
    if (!model.manifest.supportedOperations.includes("autonomous-optimization")) {
      throw new AlterMcpError("OPERATION_UNSUPPORTED", "The connected model does not explicitly advertise autonomous optimization.", 422);
    }
    if (!model.manifest.checkpointContent) {
      throw new AlterMcpError("MODEL_INVALID", "Autonomous optimization requires a manifest bound to exact checkpoint file hashes.", 422);
    }
    const optimizationId = randomUUID();
    const parsed = validateOptimizationRequest({
      ...input,
      schemaVersion: ALTER_SCHEMA_VERSION,
      optimizationId,
    });
    if (!parsed.valid || !parsed.value) {
      throw inputError("The optimization request does not match the shared v1 contract.", { errorCount: parsed.errors.length });
    }
    const request = parsed.value;
    if (request.resourceBudget.maxGpuBytes !== 0) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Native optimizer requests must set maxGpuBytes to 0.", 413, false, { requested: request.resourceBudget.maxGpuBytes, maximum: 0 });
    }
    this.#validateBudget(request.resourceBudget);
    if (request.searchSpace.maxCandidates > Math.min(OPTIMIZER_MAX_CANDIDATES, request.resourceBudget.maxCandidateComponents)) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Optimizer candidates exceed the native or server limit.", 413, false, { requested: request.searchSpace.maxCandidates, maximum: Math.min(OPTIMIZER_MAX_CANDIDATES, request.resourceBudget.maxCandidateComponents) });
    }
    if (request.maxIterations > OPTIMIZER_MAX_ITERATIONS) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Optimizer iterations exceed the native limit.", 413, false, { requested: request.maxIterations, maximum: OPTIMIZER_MAX_ITERATIONS });
    }
    if (request.statisticalTest.resamples > OPTIMIZER_MAX_RESAMPLES) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Statistical resamples exceed the native optimizer limit.", 413, false, { requested: request.statisticalTest.resamples, maximum: OPTIMIZER_MAX_RESAMPLES });
    }
    const evaluationSets = [
      request.development,
      ...request.developmentRegressionSets.map((set) => set.evaluation),
      request.heldOut,
      ...request.heldOutRegressionSets.map((set) => set.evaluation),
    ];
    const totalExamples = evaluationSets.reduce((sum, set) => sum + set.evaluation.examples.length, 0);
    if (totalExamples > this.#limits.resourceBudget.maxEvaluationExamples || totalExamples > request.resourceBudget.maxEvaluationExamples) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Combined development and held-out examples exceed the optimizer evaluation limit.", 413, false, { requested: totalExamples, maximum: Math.min(this.#limits.resourceBudget.maxEvaluationExamples, request.resourceBudget.maxEvaluationExamples) });
    }
    if (request.searchSpace.interventionKinds.some((kind) => !model.manifest.supportedOperations.includes(kind))) {
      throw new AlterMcpError("OPERATION_UNSUPPORTED", "The connected model does not advertise every requested optimizer intervention.", 422);
    }
    const developmentExamples = request.development.evaluation.examples.length
      + request.developmentRegressionSets.reduce((sum, set) => sum + set.evaluation.evaluation.examples.length, 0);
    const heldOutExamples = request.heldOut.evaluation.examples.length
      + request.heldOutRegressionSets.reduce((sum, set) => sum + set.evaluation.evaluation.examples.length, 0);
    const iterationCount = Math.min(request.maxIterations, request.searchSpace.maxCandidates);
    const candidateEvaluations = Array.from({ length: iterationCount }, (_, index) => request.searchSpace.maxCandidates - index)
      .reduce((sum, count) => sum + count, 0);
    const requiredForwardPasses = candidateEvaluations * developmentExamples * 2 + heldOutExamples * 2;
    if (requiredForwardPasses > request.resourceBudget.maxForwardPasses) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The declared optimizer search and held-out gate exceed maxForwardPasses.", 413, false, { requested: requiredForwardPasses, maximum: request.resourceBudget.maxForwardPasses });
    }
    if (request.resourceBudget.maxModelBytes < model.manifest.totalFileBytes) {
      throw new AlterMcpError("MODEL_TOO_LARGE", "The connected model is larger than the requested maxModelBytes budget.", 413);
    }
    if (model.manifest.estimatedExecutionBytes !== undefined && model.manifest.estimatedExecutionBytes > request.resourceBudget.maxCpuBytes) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The model's estimated execution memory exceeds maxCpuBytes.", 413);
    }
    if (request.resourceBudget.maxConcurrentExperiments !== 1 || this.#limits.resourceBudget.maxConcurrentExperiments !== 1) {
      throw new AlterMcpError("OPERATION_UNSUPPORTED", "The native optimizer supports one concurrent experiment per process.", 422);
    }
    const job = this.#queue(session, "optimize_model", optimizationId, request);
    return makePublicJobStatus(job);
  }

  queueCheckpointExport(
    ownerId: string,
    sessionId: string,
    input: Omit<CheckpointExportRequestV1, "schemaVersion" | "exportId">,
  ): PublicJobStatus {
    if (!safeExportName(input.destinationName)) throw inputError("destinationName must be a safe, portable basename.");
    const session = this.#ownedSession(ownerId, sessionId);
    const model = this.#model(session, input.modelId);
    if (!model.manifest.supportedOperations.includes("autonomous-optimization")) {
      throw new AlterMcpError("OPERATION_UNSUPPORTED", "Checkpoint export requires a model that advertises autonomous optimization.", 422);
    }
    const optimizationJob = this.#completedOptimization(session, input.optimizationId);
    const source = (optimizationJob.output as Extract<McpJobOutput, { kind: "optimization" }>).result;
    if (optimizationJob.request.modelId !== input.modelId || source.modelId !== input.modelId) throw notFound();
    if (source.status !== "accepted" || source.acceptedInterventions.length === 0) {
      throw new AlterMcpError("OPERATION_UNSUPPORTED", "Only an accepted optimization with at least one retained intervention can be exported.", 422);
    }
    if (!model.manifest.checkpointContent || source.sourceCheckpoint.sha256 !== model.manifest.checkpointContent.sha256) {
      throw new AlterMcpError("MODEL_INVALID", "The accepted optimization no longer matches the registered source checkpoint.", 409);
    }
    const exportId = randomUUID();
    const parsed = validateCheckpointExportRequestV1({
      schemaVersion: ALTER_SCHEMA_VERSION,
      exportId,
      ...input,
    });
    if (!parsed.valid || !parsed.value) throw inputError("The checkpoint export request does not match the shared v1 contract.", { errorCount: parsed.errors.length });
    if (parsed.value.expectedSourceCheckpointSha256 !== source.sourceCheckpoint.sha256) {
      throw new AlterMcpError("MODEL_INVALID", "expectedSourceCheckpointSha256 does not match the accepted optimization source.", 409);
    }
    this.#checkpointExportContext(session, parsed.value);
    const job = this.#queue(session, "export_checkpoint", exportId, parsed.value);
    return makePublicJobStatus(job);
  }

  getExperimentStatus(ownerId: string, sessionId: string, experimentId: string): PublicJobStatus {
    const session = this.#ownedSession(ownerId, sessionId);
    const jobId = session.experimentToJob.get(experimentId);
    if (!jobId) throw notFound();
    const job = session.jobs.get(jobId);
    if (!job) throw notFound();
    this.#touch(session);
    return makePublicJobStatus(job);
  }

  getExperimentResult(ownerId: string, sessionId: string, experimentId: string): { experimentId: string; output: McpJobOutput } {
    const session = this.#ownedSession(ownerId, sessionId);
    const jobId = session.experimentToJob.get(experimentId);
    if (!jobId) throw notFound();
    const job = session.jobs.get(jobId);
    if (!job) throw notFound();
    if (job.status !== "completed" || !job.output) {
      throw new AlterMcpError("INVALID_REQUEST", "The experiment has no completed result yet.", 409, true, { status: job.status });
    }
    this.#touch(session);
    return { experimentId, output: structuredClone(job.output) };
  }

  cancelExperiment(ownerId: string, sessionId: string, experimentId: string): PublicJobStatus {
    const session = this.#ownedSession(ownerId, sessionId);
    const jobId = session.experimentToJob.get(experimentId);
    if (!jobId) throw notFound();
    const job = session.jobs.get(jobId);
    if (!job) throw notFound();
    if (job.status === "queued") {
      job.status = "cancelled";
      job.updatedAt = iso(this.#now());
    } else if (job.status === "running") {
      job.cancelRequested = true;
      job.updatedAt = iso(this.#now());
    }
    this.#touch(session);
    return makePublicJobStatus(job);
  }

  compareExperiments(ownerId: string, sessionId: string, firstId: string, secondId: string): {
    modelId: string;
    metric: string;
    firstExperimentId: string;
    secondExperimentId: string;
    firstValue: number;
    secondValue: number;
    delta: number;
  } {
    const session = this.#ownedSession(ownerId, sessionId);
    const first = this.#completedExperiment(session, firstId);
    const second = this.#completedExperiment(session, secondId);
    if (first.kind !== "experiment" || second.kind !== "experiment") throw inputError("Comparison requires two completed experiment runs.");
    if (first.artifact.model.modelId !== second.artifact.model.modelId || first.artifact.model.fingerprint !== second.artifact.model.fingerprint) {
      throw inputError("The artifacts refer to different model identities.");
    }
    if (first.result.baseline.metric !== second.result.baseline.metric) throw inputError("The artifacts use incompatible evaluation metrics.");
    if (JSON.stringify(first.result.baseline.examples) !== JSON.stringify(second.result.baseline.examples)) {
      throw inputError("The artifacts use different evaluation inputs.");
    }
    const firstValue = first.result.modified.value;
    const secondValue = second.result.modified.value;
    this.#touch(session);
    return {
      modelId: first.artifact.model.modelId,
      metric: first.result.modified.metric,
      firstExperimentId: firstId,
      secondExperimentId: secondId,
      firstValue,
      secondValue,
      delta: secondValue - firstValue,
    };
  }

  exportExperiment(ownerId: string, sessionId: string, experimentId: string): { experimentId: string; artifact: unknown } {
    const session = this.#ownedSession(ownerId, sessionId);
    const output = this.#completedExperiment(session, experimentId);
    if (output.kind !== "experiment") throw new AlterMcpError("OPERATION_UNSUPPORTED", "Portable experiment export is available for completed experiment runs.", 422);
    if (safeJsonSize(output.artifact) > this.#limits.maxResultBytes) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The saved artifact exceeds the MCP result limit.", 413);
    this.#touch(session);
    return { experimentId, artifact: structuredClone(output.artifact) };
  }

  nextJob(session: SessionState): McpJob | undefined {
    this.cleanup();
    const running = [...session.jobs.values()].filter((job) => job.status === "running").length;
    if (running >= this.#limits.maxRunningJobsPerSession) return undefined;
    const runningTotal = [...this.#sessions.values()].reduce((total, current) => total + [...current.jobs.values()].filter((job) => job.status === "running").length, 0);
    if (runningTotal >= this.#limits.maxRunningJobsTotal) return undefined;
    const next = [...session.jobs.values()]
      .filter((job) => job.status === "queued")
      .sort((a, b) => Date.parse(a.createdAt) - Date.parse(b.createdAt))[0];
    if (!next) return undefined;
    next.status = "running";
    next.updatedAt = iso(this.#now());
    this.#touch(session);
    return structuredClone(next);
  }

  getBridgeJob(session: SessionState, jobId: string): McpJob {
    const job = session.jobs.get(jobId);
    if (!job) throw new AlterMcpError("INVALID_REQUEST", "The requested bridge job is not available.", 404);
    this.#touch(session);
    return structuredClone(job);
  }

  getBridgeJobStatus(session: SessionState, jobId: string): PublicJobStatus {
    const job = session.jobs.get(jobId);
    if (!job) throw new AlterMcpError("INVALID_REQUEST", "The requested bridge job is not available.", 404);
    this.#touch(session);
    return makePublicJobStatus(job);
  }

  completeBridgeJob(session: SessionState, jobId: string, input: unknown): PublicJobStatus {
    const job = session.jobs.get(jobId);
    if (!job) throw new AlterMcpError("INVALID_REQUEST", "The requested bridge job is not available.", 404);
    if (job.status !== "running") throw new AlterMcpError("INVALID_REQUEST", "The job is no longer running; late or replayed results are rejected.", 409);
    if (safeJsonSize(input) > this.#limits.maxResultBytes) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Bridge result exceeds the configured maximum size.", 413);
    if (!input || typeof input !== "object" || Array.isArray(input)) throw inputError("Bridge completion must be an object.");
    const value = input as Record<string, unknown>;
    if (job.cancelRequested) {
      job.status = "cancelled";
      job.updatedAt = iso(this.#now());
      return makePublicJobStatus(job);
    }
    if (value.error !== undefined) {
      const error = engineError(value.error);
      if (!error) throw inputError("Bridge error does not match the shared EngineError contract.");
      job.error = error;
      job.status = error.code === "EXPERIMENT_CANCELLED" ? "cancelled" : "failed";
      job.updatedAt = iso(this.#now());
      return makePublicJobStatus(job);
    }
    const output = validateJobOutput(job.operation, value.output);
    if (!output) throw inputError("Bridge result does not match the expected result schema for this operation.");
    if (output.kind === "experiment") {
      const request = job.request as ExperimentSpec;
      const manifest = session.models.get(request.modelId)?.manifest;
      if (!experimentOutputMatchesRequest(job.experimentId, request, output, manifest)) throw inputError("Bridge experiment result or artifact does not match the queued request.");
    }
    if (output.kind === "component-scan") {
      const request = job.request as ScanRequest;
      const manifest = session.models.get(request.modelId)?.manifest;
      if (!scanOutputMatchesRequest(request, output, manifest)) throw inputError("Bridge scan result does not match the queued model, metric, candidate bounds, or result contract.");
    }
    if (output.kind === "optimization") {
      const request = job.request as OptimizationRequest;
      const manifest = session.models.get(request.modelId)?.manifest;
      if (!optimizationOutputMatchesRequest(job.experimentId, request, output, manifest)) {
        throw inputError("Bridge optimization result does not match the queued model, dataset provenance, objective, candidate search, budget, or outcome contract.");
      }
    }
    if (output.kind === "checkpoint-export") {
      const request = job.request as CheckpointExportRequestV1;
      const optimizationJob = this.#completedOptimization(session, request.optimizationId);
      const optimizationOutput = optimizationJob.output?.kind === "optimization" ? optimizationJob.output : undefined;
      const optimizationRequest = optimizationJob.request as OptimizationRequest;
      const context = this.#checkpointExportContext(session, request);
      const manifest = session.models.get(request.modelId)?.manifest;
      if (!checkpointExportOutputMatchesRequest(request, output, optimizationOutput, optimizationRequest, context, manifest)) {
        throw inputError("Bridge checkpoint export receipt or history does not match the accepted optimization, source checkpoint, reproducibility hashes, or verified output.");
      }
    }
    job.output = output;
    job.status = "completed";
    job.updatedAt = iso(this.#now());
    this.#touch(session);
    return makePublicJobStatus(job);
  }

  cleanup(): void {
    const now = this.#now();
    for (const session of this.#sessions.values()) {
      if (!session.closedAtMs && now - session.lastActiveAtMs >= this.#limits.sessionIdleMs) this.#expireSession(session);
      for (const [jobId, job] of session.jobs) {
        const age = now - Date.parse(job.updatedAt);
        if ((job.status === "queued" || job.status === "running") && now >= Date.parse(job.expiresAt)) {
          job.status = "expired";
          job.cancelRequested = true;
          job.updatedAt = iso(now);
        }
        if (["completed", "failed", "cancelled", "expired"].includes(job.status) && age >= this.#limits.completedJobRetentionMs) {
          session.jobs.delete(jobId);
          session.experimentToJob.delete(job.experimentId);
        }
      }
      for (const [experimentId, draft] of session.drafts) {
        if (now - Date.parse(draft.createdAt) >= this.#limits.jobTtlMs && draft.status === "created") session.drafts.delete(experimentId);
      }
    }
  }

  sessionModelManifest(session: SessionState, modelId: string): ModelManifest {
    return structuredClone(this.#model(session, modelId).manifest);
  }

  getSessionResourceUsage(session: SessionState): { pendingJobs: number; runningJobs: number } {
    return {
      pendingJobs: [...session.jobs.values()].filter((job) => job.status === "queued").length,
      runningJobs: [...session.jobs.values()].filter((job) => job.status === "running").length,
    };
  }

  closeSession(ownerId: string, sessionId: string): void {
    const session = this.#ownedSession(ownerId, sessionId);
    this.#expireSession(session);
  }

  #queue(session: SessionState, operation: RemoteOperation, experimentId: string, request: McpJob["request"]): McpJob {
    this.cleanup();
    const pending = [...session.jobs.values()].filter((job) => job.status === "queued").length;
    const total = [...this.#sessions.values()].reduce((sum, item) => sum + item.jobs.size, 0);
    if (pending >= this.#limits.maxPendingJobsPerSession || total >= this.#limits.maxJobsTotal) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The bridge job queue is full.", 429, true);
    }
    const now = this.#now();
    const job: McpJob = {
      schemaVersion: ALTER_SCHEMA_VERSION,
      jobId: randomUUID(),
      experimentId,
      sessionId: session.sessionId,
      operation,
      status: "queued",
      createdAt: iso(now),
      updatedAt: iso(now),
      expiresAt: iso(now + this.#limits.jobTtlMs),
      request: structuredClone(request),
      cancelRequested: false,
    };
    session.jobs.set(job.jobId, job);
    session.experimentToJob.set(experimentId, job.jobId);
    this.#touch(session);
    return job;
  }

  #validateExperiment(session: SessionState, manifest: ModelManifest, spec: ExperimentSpec): void {
    if (spec.modelId !== manifest.modelId) throw inputError("The experiment modelId must match a model registered in this session.");
    if (spec.backend !== "pytorch-cpu") throw new AlterMcpError("BACKEND_UNAVAILABLE", "The connected bridge currently accepts only the pytorch-cpu backend.", 422);
    if (!manifest.supportedOperations.includes("next-token-evaluation")) throw new AlterMcpError("OPERATION_UNSUPPORTED", "This model does not support native experiment execution.", 422);
    if (spec.interventions.length !== 1) throw inputError("The native engine currently supports exactly one intervention per experiment.");
    if (spec.evaluation.examples.length > this.#limits.resourceBudget.maxEvaluationExamples) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "Evaluation example count exceeds the MCP server limit.", 413);
    if (spec.evaluation.examples.length * 2 > this.#limits.resourceBudget.maxForwardPasses) throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The experiment exceeds the MCP forward-pass limit.", 413);
    this.#validateBudget(spec.resourceBudget);
    if (spec.resourceBudget.maxModelBytes < manifest.totalFileBytes) throw new AlterMcpError("MODEL_TOO_LARGE", "The connected model is larger than the requested maxModelBytes budget.", 413);
    if (manifest.estimatedExecutionBytes !== undefined && manifest.estimatedExecutionBytes > spec.resourceBudget.maxCpuBytes) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The model's estimated execution memory exceeds maxCpuBytes.", 413);
    }
    if (this.#limits.resourceBudget.maxConcurrentExperiments !== 1) {
      throw new AlterMcpError("INTERNAL_ERROR", "The MCP bridge is configured for an unsupported concurrent execution limit.", 500);
    }
    const kind = spec.interventions[0]?.kind;
    if (!kind || !manifest.supportedOperations.includes(kind)) throw new AlterMcpError("OPERATION_UNSUPPORTED", "This model does not support the requested intervention.", 422);
    if (kind === "weight-masking") {
      const { tensorName, flatIndex } = spec.interventions[0] ?? {};
      if (typeof tensorName !== "string" || !Number.isSafeInteger(flatIndex) || (flatIndex as number) < 0) {
        throw inputError("weight-masking requires a tensorName and non-negative flatIndex.");
      }
      const aliases = new Set([tensorName, tensorName.startsWith("transformer.") ? tensorName.slice("transformer.".length) : `transformer.${tensorName}`]);
      const tensor = manifest.tensors.find((entry) => aliases.has(entry.name));
      if (!tensor || !tensor.name.endsWith(".weight") || tensor.shape.length < 2) {
        throw inputError("weight-masking requires a supported named weight tensor with at least two dimensions.");
      }
      if ((flatIndex as number) >= tensor.elementCount) throw inputError("weight-masking flatIndex is outside the selected tensor.");
    }
    if (spec.interventions[0]?.layer !== undefined && manifest.architectureDetails?.layers !== undefined && spec.interventions[0].layer >= manifest.architectureDetails.layers) {
      throw inputError("Intervention layer is outside the registered model architecture.");
    }
    this.#touch(session);
  }

  #validateBudget(budget: McpLimits["resourceBudget"]): void {
    for (const key of BUDGET_KEYS) {
      if (budget[key] > this.#limits.resourceBudget[key]) {
        throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", `${key} exceeds the MCP server resource limit.`, 413, false, { requested: budget[key], maximum: this.#limits.resourceBudget[key] });
      }
    }
  }

  #completedOptimization(session: SessionState, optimizationId: string): McpJob {
    const jobId = session.experimentToJob.get(optimizationId);
    const job = jobId ? session.jobs.get(jobId) : undefined;
    if (!job || job.operation !== "optimize_model") throw notFound();
    if (job.status !== "completed" || job.output?.kind !== "optimization") {
      throw new AlterMcpError("INVALID_REQUEST", "The requested optimization has no completed result yet.", 409, true, { status: job.status });
    }
    return job;
  }

  #checkpointExportContext(session: SessionState, request: CheckpointExportRequestV1): CheckpointExportBridgeContext {
    const optimizationJob = this.#completedOptimization(session, request.optimizationId);
    const model = this.#model(session, request.modelId);
    const optimizationRequest = optimizationJob.request as OptimizationRequest;
    const optimizationResult = (optimizationJob.output as Extract<McpJobOutput, { kind: "optimization" }>).result;
    if (
      optimizationRequest.modelId !== request.modelId
      || optimizationResult.modelId !== request.modelId
      || optimizationResult.status !== "accepted"
      || optimizationResult.acceptedInterventions.length === 0
      || !model.manifest.checkpointContent
      || optimizationResult.sourceCheckpoint.sha256 !== request.expectedSourceCheckpointSha256
      || optimizationResult.sourceCheckpoint.sha256 !== model.manifest.checkpointContent.sha256
    ) throw new AlterMcpError("MODEL_INVALID", "The accepted optimization no longer matches the registered source checkpoint.", 409);

    const requestJson = JSON.stringify({ ...optimizationRequest, modelId: model.engineModelId });
    const resultJson = JSON.stringify({ ...optimizationResult, modelId: model.engineModelId });
    if (Buffer.byteLength(requestJson, "utf8") > this.#limits.maxRequestBytes) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The optimization request exceeds the MCP bridge transfer limit.", 413);
    }
    if (Buffer.byteLength(resultJson, "utf8") > this.#limits.maxResultBytes) {
      throw new AlterMcpError("MEMORY_BUDGET_EXCEEDED", "The optimization result exceeds the MCP bridge transfer limit.", 413);
    }
    return {
      requestJson,
      resultJson,
      requestSha256: sha256Text(requestJson),
      resultSha256: sha256Text(resultJson),
    };
  }

  #completedExperiment(session: SessionState, experimentId: string): McpJobOutput {
    const jobId = session.experimentToJob.get(experimentId);
    const job = jobId ? session.jobs.get(jobId) : undefined;
    if (!job) throw notFound();
    if (job.status !== "completed" || !job.output) throw new AlterMcpError("INVALID_REQUEST", "The experiment has no completed result yet.", 409, true, { status: job.status });
    return job.output;
  }

  #ownedSession(ownerId: string, sessionId: string): SessionState {
    this.cleanup();
    const session = this.#sessions.get(sessionId);
    if (!session || session.ownerId !== ownerId || session.closedAtMs) throw notFound();
    if (this.#isExpired(session)) {
      this.#expireSession(session);
      throw new AlterMcpError("SESSION_EXPIRED", "The bridge session has expired.", 410);
    }
    this.#touch(session);
    return session;
  }

  #model(session: SessionState, modelId: string): ModelState {
    if (!safeModelId(modelId)) throw inputError("modelId must be an opaque mdl_ identifier returned by Alter.");
    const model = session.models.get(modelId);
    if (!model) throw new AlterMcpError("SESSION_NOT_CONNECTED", "The requested model is not registered in this session.", 409, true);
    model.lastActiveAt = iso(this.#now());
    return model;
  }

  #descriptor(session: SessionState): SessionDescriptor {
    return {
      schemaVersion: ALTER_SCHEMA_VERSION,
      sessionId: session.sessionId,
      createdAt: session.createdAt,
      expiresAt: iso(session.lastActiveAtMs + this.#limits.sessionIdleMs),
      allowedOperations: ["run_experiment", "scan_components", "get_tensor_stats", "optimize_model", "export_checkpoint"],
      connectionMode: "polling",
    };
  }

  #summary(session: SessionState): SessionSummary {
    const usage = this.getSessionResourceUsage(session);
    return {
      session: this.#descriptor(session),
      status: session.models.size > 0 ? "connected" : "waiting",
      lastActiveAt: iso(session.lastActiveAtMs),
      modelIds: [...session.models.keys()],
      pendingJobs: usage.pendingJobs,
      runningJobs: usage.runningJobs,
    };
  }

  #touch(session: SessionState): void {
    session.lastActiveAtMs = this.#now();
  }

  #isExpired(session: SessionState): boolean {
    return this.#now() - session.lastActiveAtMs >= this.#limits.sessionIdleMs;
  }

  #expireSession(session: SessionState): void {
    if (session.closedAtMs) return;
    const now = this.#now();
    session.closedAtMs = now;
    session.models.clear();
    session.jobs.clear();
    session.experimentToJob.clear();
    session.drafts.clear();
    this.#sessions.delete(session.sessionId);
  }

  #requireReady(): void {
    if (!this.ready) throw new AlterMcpError("INTERNAL_ERROR", "MCP authentication is not configured.", 503, true);
  }
}
