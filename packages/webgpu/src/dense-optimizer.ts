import { AlterBrowserError } from "./errors.js";
import { createOptimizedDenseSafetensorsPackage, type LoadedDenseSafetensorsModel } from "./dense-safetensors.js";
import { conservativeBrowserProfile } from "./resource.js";
import type { DenseIntervention, DenseExperimentResult, WebGpuEngine } from "./webgpu.js";

export interface DenseEvaluationExample {
  input: number[];
  targetIndex: number;
}

export interface DenseEvaluationSet {
  datasetId: string;
  revision: string;
  split: string;
  examples: DenseEvaluationExample[];
}

export interface DenseHeldOutRegressionSet extends DenseEvaluationSet {
  name: string;
  maxWorsening: number;
}

export interface DenseOptimizationRequest {
  schemaVersion: "1.0";
  optimizationId: string;
  objective: {
    metric: "target-probability";
    direction: "maximize" | "minimize";
    minimumHeldOutImprovement: number;
    alpha: number;
    bootstrapResamples: number;
  };
  development: DenseEvaluationSet;
  heldOut: DenseEvaluationSet;
  heldOutRegressionSets: DenseHeldOutRegressionSet[];
}

export interface DenseOptimizationSummary {
  metric: "target-probability";
  value: number;
  exampleCount: number;
}

export interface DenseOptimizationRegressionResult {
  name: string;
  baseline: DenseOptimizationSummary;
  modified: DenseOptimizationSummary;
  orientedWorsening: number;
  maxWorsening: number;
  passed: boolean;
}

export interface DenseOptimizationResult {
  schemaVersion: "1.0";
  optimizationId: string;
  modelId: string;
  status: "accepted" | "rejected" | "no-candidate";
  sourceExecutionFingerprintSha256: string;
  optimizedExecutionFingerprintSha256: string | null;
  objective: DenseOptimizationRequest["objective"];
  candidates: Array<{
    intervention: DenseIntervention;
    developmentBaseline: DenseOptimizationSummary;
    developmentModified: DenseOptimizationSummary;
    orientedImprovement: number;
  }>;
  selectedIntervention: DenseIntervention | null;
  datasetProvenance: {
    development: { datasetId: string; revision: string; split: string; examplesSha256: string };
    heldOut: { datasetId: string; revision: string; split: string; examplesSha256: string };
    heldOutRegressionSets: Array<{ name: string; datasetId: string; revision: string; split: string; examplesSha256: string }>;
  };
  heldOut: null | {
    baseline: DenseOptimizationSummary;
    modified: DenseOptimizationSummary;
    pairedImprovements: number[];
    orientedImprovement: number;
    objectivePassed: boolean;
    statistics: {
      method: "one-sided exact paired sign-flip and paired bootstrap percentile";
      alpha: number;
      seed: number;
      resamples: number;
      sampleCount: number;
      pValue: number;
      oneSidedLowerConfidenceBound: number;
    };
  };
  heldOutRegressionSets: DenseOptimizationRegressionResult[];
  statisticalSupport: "supported" | "not-supported" | "unverified";
  checkpointMutation: { occurred: false; originalPreserved: true };
  resourceUsage: { forwardPasses: number; elapsedMs: number };
  artifact: {
    weights: Blob;
    configuration: Blob;
    weightsFileName: string;
    configurationFileName: string;
    executionFingerprintSha256: string;
  } | null;
  warnings: string[];
  limitations: string[];
}

export interface DenseOptimizationOptions {
  signal?: AbortSignal;
  onProgress?: (completedSteps: number, totalSteps: number, phase: string) => void;
}

const MAX_DENSE_OPTIMIZATION_EXAMPLES = conservativeBrowserProfile.maxEvaluationExamples;
const MAX_DENSE_OPTIMIZATION_CANDIDATES = 2;
const EXACT_SIGN_FLIP_MAX_EXAMPLES = 16;

function invalid(message: string): never {
  throw new AlterBrowserError("INVALID_REQUEST", message);
}

function abort(signal?: AbortSignal): void {
  if (!signal?.aborted) return;
  if (signal.reason && typeof signal.reason === "object" && "name" in signal.reason && signal.reason.name === "TimeoutError") {
    throw new AlterBrowserError("OPERATION_TIMEOUT", "Dense optimization exceeded the browser operation time limit.");
  }
  throw new AlterBrowserError("EXPERIMENT_CANCELLED", "Dense optimization was cancelled. The source model was not changed.");
}

function finiteNumber(value: unknown, label: string, min: number, max: number): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < min || value > max) invalid(`${label} must be finite and between ${min} and ${max}.`);
  return value;
}

function exactKeys(value: Record<string, unknown>, allowed: readonly string[], label: string): void {
  if (Object.keys(value).some((key) => !allowed.includes(key))) invalid(`${label} contains an unsupported field.`);
}

function validateSet(value: DenseEvaluationSet, label: string, inputSize: number, outputSize: number, extraKeys: readonly string[] = []): void {
  if (!value || typeof value !== "object" || Array.isArray(value)) invalid(`${label} must be a dataset object.`);
  exactKeys(value as unknown as Record<string, unknown>, ["datasetId", "revision", "split", "examples", ...extraKeys], label);
  for (const [key, text] of [["datasetId", value.datasetId], ["revision", value.revision], ["split", value.split]] as const) {
    if (typeof text !== "string" || !text.trim() || text.length > 128) invalid(`${label}.${key} must be a non-empty string of at most 128 characters.`);
  }
  if (!Array.isArray(value.examples) || value.examples.length === 0) invalid(`${label}.examples must not be empty.`);
  for (const [index, example] of value.examples.entries()) {
    if (!example || typeof example !== "object" || Array.isArray(example)) invalid(`${label}.examples[${index}] must be an object.`);
    exactKeys(example as unknown as Record<string, unknown>, ["input", "targetIndex"], `${label}.examples[${index}]`);
    if (!Array.isArray(example.input) || example.input.length !== inputSize || example.input.some((number) => typeof number !== "number" || !Number.isFinite(number) || Math.abs(number) > 3.4028234663852886e38)) {
      invalid(`${label}.examples[${index}].input must contain ${inputSize} finite F32 values.`);
    }
    if (!Number.isSafeInteger(example.targetIndex) || example.targetIndex < 0 || example.targetIndex >= outputSize) invalid(`${label}.examples[${index}].targetIndex is outside the model output range.`);
  }
}

function setIdentity(value: DenseEvaluationSet): string {
  return `${value.datasetId}\0${value.revision}\0${value.split}`;
}

function exampleIdentity(example: DenseEvaluationExample): string {
  // The same model input cannot appear in both development and held-out data,
  // even if a caller changes its target label between splits.
  return JSON.stringify(example.input);
}

async function hashExamples(examples: readonly DenseEvaluationExample[]): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new AlterBrowserError("OPERATION_UNSUPPORTED", "Web Crypto SHA-256 is required to make the local optimization artifact reproducible.");
  const bytes = new TextEncoder().encode(JSON.stringify(examples.map(({ input, targetIndex }) => ({ input, targetIndex }))));
  const digest = await subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

function validateRequest(request: DenseOptimizationRequest, model: LoadedDenseSafetensorsModel): { candidates: DenseIntervention[]; requiredForwardPasses: number } {
  if (!request || typeof request !== "object" || request.schemaVersion !== "1.0" || typeof request.optimizationId !== "string" || !request.optimizationId.trim() || request.optimizationId.length > 128) {
    invalid("Dense optimization requires schemaVersion 1.0 and a bounded optimizationId.");
  }
  exactKeys(request as unknown as Record<string, unknown>, ["schemaVersion", "optimizationId", "objective", "development", "heldOut", "heldOutRegressionSets"], "Dense optimization request");
  if (request.objective && typeof request.objective === "object") exactKeys(request.objective as unknown as Record<string, unknown>, ["metric", "direction", "minimumHeldOutImprovement", "alpha", "bootstrapResamples"], "Dense optimization objective");
  if (!request.objective || request.objective.metric !== "target-probability" || !["maximize", "minimize"].includes(request.objective.direction)) invalid("Dense optimization supports target-probability maximize/minimize objectives only.");
  finiteNumber(request.objective.minimumHeldOutImprovement, "objective.minimumHeldOutImprovement", 0, 1);
  finiteNumber(request.objective.alpha, "objective.alpha", 0.0001, 0.05);
  if (!Number.isSafeInteger(request.objective.bootstrapResamples) || request.objective.bootstrapResamples < 128 || request.objective.bootstrapResamples > 10_000) invalid("objective.bootstrapResamples must be from 128 to 10000.");

  const outputSize = model.model.layers.at(-1)?.outputSize ?? 0;
  validateSet(request.development, "development", model.model.layers[0]!.inputSize, outputSize);
  validateSet(request.heldOut, "heldOut", model.model.layers[0]!.inputSize, outputSize);
  if (request.development.examples.length !== 1) invalid("The bounded Dense search uses exactly one development example.");
  if (!Array.isArray(request.heldOutRegressionSets) || request.heldOutRegressionSets.length !== 1) invalid("Dense optimization requires exactly one held-out regression set.");
  for (const [index, regression] of request.heldOutRegressionSets.entries()) {
    if (!regression || typeof regression.name !== "string" || !regression.name.trim() || regression.name.length > 128) invalid(`heldOutRegressionSets[${index}].name is required.`);
    finiteNumber(regression.maxWorsening, `heldOutRegressionSets[${index}].maxWorsening`, 0, 1);
    validateSet(regression, `heldOutRegressionSets[${index}]`, model.model.layers[0]!.inputSize, outputSize, ["name", "maxWorsening"]);
  }
  if (request.heldOut.examples.length < 5) invalid("The held-out objective needs at least five examples for the exact paired sign-flip gate.");
  const allSets = [request.development, request.heldOut, ...request.heldOutRegressionSets];
  if (new Set(allSets.map(setIdentity)).size !== allSets.length) invalid("Development, held-out, and regression sets must have distinct dataset/revision/split identities.");
  const seenExamples = new Set<string>();
  for (const set of allSets) {
    for (const example of set.examples) {
      const identity = exampleIdentity(example);
      if (seenExamples.has(identity)) invalid("Evaluation examples must not overlap across development, held-out, or regression splits.");
      seenExamples.add(identity);
    }
  }
  if (seenExamples.size > MAX_DENSE_OPTIMIZATION_EXAMPLES) invalid(`Dense optimization accepts at most ${MAX_DENSE_OPTIMIZATION_EXAMPLES} total examples across all splits.`);

  const hiddenLayerCount = model.model.layers.length - 1;
  const candidates: DenseIntervention[] = hiddenLayerCount === 1
    ? [{ kind: "activation_scale", layer: 0, scale: 0.5 }, { kind: "activation_scale", layer: 0, scale: 1.5 }]
    : [
      { kind: "activation_scale", layer: 0, scale: 0.5 },
      { kind: "activation_scale", layer: hiddenLayerCount - 1, scale: 1.5 },
    ];
  if (candidates.length > MAX_DENSE_OPTIMIZATION_CANDIDATES) invalid("Dense search candidate cap was exceeded.");
  const developmentExampleCount = request.development.examples.length;
  const heldOutExampleCount = request.heldOut.examples.length + request.heldOutRegressionSets.reduce((sum, set) => sum + set.examples.length, 0);
  const requiredForwardPasses = 2 * (candidates.length * developmentExampleCount + heldOutExampleCount);
  if (requiredForwardPasses > conservativeBrowserProfile.maxForwardPasses) {
    throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", `Dense optimization needs ${requiredForwardPasses} forward passes; the browser limit is ${conservativeBrowserProfile.maxForwardPasses}.`);
  }
  return { candidates, requiredForwardPasses };
}

function mean(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function summary(values: readonly number[]): DenseOptimizationSummary {
  return { metric: "target-probability", value: mean(values), exampleCount: values.length };
}

function orientedImprovement(baseline: number, modified: number, direction: "maximize" | "minimize"): number {
  return direction === "maximize" ? modified - baseline : baseline - modified;
}

function signFlipPValue(improvements: readonly number[], nullThreshold: number): number {
  if (improvements.length < 1 || improvements.length > EXACT_SIGN_FLIP_MAX_EXAMPLES) return 1;
  const centeredImprovements = improvements.map((improvement) => improvement - nullThreshold);
  const observed = mean(centeredImprovements);
  const combinations = 1 << improvements.length;
  let atLeastObserved = 0;
  for (let mask = 0; mask < combinations; mask += 1) {
    let sum = 0;
    for (let index = 0; index < centeredImprovements.length; index += 1) sum += ((mask >> index) & 1) ? centeredImprovements[index]! : -centeredImprovements[index]!;
    if (sum / improvements.length >= observed - Number.EPSILON) atLeastObserved += 1;
  }
  return atLeastObserved / combinations;
}

function seededRandom(seed: number): () => number {
  let state = (seed >>> 0) || 0x6d2b79f5;
  return () => {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function bootstrapLowerBound(values: readonly number[], resamples: number, alpha: number, seed: number): number {
  const random = seededRandom(seed);
  const sampledMeans = Array.from({ length: resamples }, () => 0);
  for (let replicate = 0; replicate < resamples; replicate += 1) {
    let total = 0;
    for (let index = 0; index < values.length; index += 1) total += values[Math.floor(random() * values.length)]!;
    sampledMeans[replicate] = total / values.length;
  }
  sampledMeans.sort((left, right) => left - right);
  return sampledMeans[Math.max(0, Math.min(resamples - 1, Math.floor(alpha * resamples)))]!;
}

function targetProbability(result: DenseExperimentResult, modified: boolean): number {
  return modified ? result.modified.targetProbability : result.baseline.targetProbability;
}

async function evaluateSet(
  engine: WebGpuEngine,
  model: LoadedDenseSafetensorsModel,
  set: DenseEvaluationSet,
  intervention: DenseIntervention | null,
  options: DenseOptimizationOptions,
  phase: string,
  progressBase: number,
  totalSteps: number,
): Promise<{ baseline: number[]; modified: number[] }> {
  const baseline: number[] = [];
  const modified: number[] = [];
  for (const [index, example] of set.examples.entries()) {
    abort(options.signal);
    const result = await engine.runDenseExperiment(model.model, example.input, example.targetIndex, intervention ?? { kind: "activation_scale", layer: 0, scale: 1 }, {
      ...(options.signal ? { signal: options.signal } : {}),
      onProgress(completedLayers, totalLayers) {
        options.onProgress?.(progressBase + index, totalSteps, `${phase} · layer ${completedLayers} of ${totalLayers}`);
      },
    });
    baseline.push(targetProbability(result, false));
    modified.push(intervention ? targetProbability(result, true) : targetProbability(result, false));
    options.onProgress?.(progressBase + index + 1, totalSteps, phase);
  }
  return { baseline, modified };
}

function regressionResult(
  name: string,
  baselineValues: readonly number[],
  modifiedValues: readonly number[],
  direction: "maximize" | "minimize",
  maxWorsening: number,
): DenseOptimizationRegressionResult {
  const baseline = summary(baselineValues);
  const modified = summary(modifiedValues);
  const orientedWorsening = direction === "maximize" ? baseline.value - modified.value : modified.value - baseline.value;
  return { name, baseline, modified, orientedWorsening, maxWorsening, passed: orientedWorsening <= maxWorsening };
}

export async function optimizeDenseSafetensorsModel(
  model: LoadedDenseSafetensorsModel,
  request: DenseOptimizationRequest,
  engine: WebGpuEngine,
  options: DenseOptimizationOptions = {},
): Promise<DenseOptimizationResult> {
  const started = performance.now();
  const { candidates } = validateRequest(request, model);
  if (!engine.capabilities.available || engine.capabilities.profileGpuBudgetBytes > conservativeBrowserProfile.maxGpuBytes) {
    throw new AlterBrowserError("WEBGPU_UNAVAILABLE", "Dense optimization requires the bounded browser WebGPU engine.");
  }
  const [developmentHash, heldOutHash, heldOutRegressionHashes] = await Promise.all([
    hashExamples(request.development.examples),
    hashExamples(request.heldOut.examples),
    Promise.all(request.heldOutRegressionSets.map((set) => hashExamples(set.examples))),
  ]);

  const candidateResults: DenseOptimizationResult["candidates"] = [];
  let forwardPassesUsed = 0;
  let progressStep = 0;
  const totalSteps = candidates.length * request.development.examples.length + request.heldOut.examples.length + request.heldOutRegressionSets.reduce((sum, set) => sum + set.examples.length, 0);
  for (const intervention of candidates) {
    const baselineValues: number[] = [];
    const modifiedValues: number[] = [];
    for (const example of request.development.examples) {
      abort(options.signal);
      const result = await engine.runDenseExperiment(model.model, example.input, example.targetIndex, intervention, {
        ...(options.signal ? { signal: options.signal } : {}),
        onProgress(completedLayers, totalLayers) {
          options.onProgress?.(progressStep, totalSteps, `Development candidate · layer ${completedLayers} of ${totalLayers}`);
        },
      });
      forwardPassesUsed += 2;
      baselineValues.push(result.baseline.targetProbability);
      modifiedValues.push(result.modified.targetProbability);
      progressStep += 1;
      options.onProgress?.(progressStep, totalSteps, `Development candidate ${candidateResults.length + 1} of ${candidates.length}`);
    }
    const developmentBaseline = summary(baselineValues);
    const developmentModified = summary(modifiedValues);
    candidateResults.push({ intervention, developmentBaseline, developmentModified, orientedImprovement: orientedImprovement(developmentBaseline.value, developmentModified.value, request.objective.direction) });
  }

  const selected = candidateResults
    .filter((candidate) => candidate.orientedImprovement > 0)
    .sort((left, right) => right.orientedImprovement - left.orientedImprovement)[0];
  const baseResult = {
    schemaVersion: "1.0" as const,
    optimizationId: request.optimizationId,
    modelId: model.model.modelId,
    sourceExecutionFingerprintSha256: model.executionFingerprintSha256,
    optimizedExecutionFingerprintSha256: null,
    objective: request.objective,
    candidates: candidateResults,
    selectedIntervention: selected?.intervention ?? null,
    datasetProvenance: {
      development: { datasetId: request.development.datasetId, revision: request.development.revision, split: request.development.split, examplesSha256: developmentHash },
      heldOut: { datasetId: request.heldOut.datasetId, revision: request.heldOut.revision, split: request.heldOut.split, examplesSha256: heldOutHash },
      heldOutRegressionSets: request.heldOutRegressionSets.map(({ name, datasetId, revision, split }, index) => ({ name, datasetId, revision, split, examplesSha256: heldOutRegressionHashes[index]! })),
    },
    heldOut: null,
    heldOutRegressionSets: [],
    checkpointMutation: { occurred: false as const, originalPreserved: true as const },
    resourceUsage: { forwardPasses: forwardPassesUsed, elapsedMs: performance.now() - started },
    artifact: null,
    warnings: ["The candidate search is deliberately limited to two activation-scale choices and uses only the supplied development examples."],
    limitations: ["This result covers only the supplied Dense v1 examples. It does not establish Transformer or pretrained model quality support."],
  };
  if (!selected) return { ...baseResult, status: "no-candidate", statisticalSupport: "unverified" };

  // Held-out model inference starts only after development ranking selects one candidate.
  const heldOutData = await evaluateSet(engine, model, request.heldOut, selected.intervention, options, "Held-out objective gate", progressStep, totalSteps);
  forwardPassesUsed += request.heldOut.examples.length * 2;
  progressStep += request.heldOut.examples.length;
  const heldOutBaseline = summary(heldOutData.baseline);
  const heldOutModified = summary(heldOutData.modified);
  const pairedImprovements = heldOutData.baseline.map((baseline, index) => orientedImprovement(baseline, heldOutData.modified[index]!, request.objective.direction));
  const orientedHeldOutImprovement = mean(pairedImprovements);
  const pValue = signFlipPValue(pairedImprovements, request.objective.minimumHeldOutImprovement);
  const lowerBound = bootstrapLowerBound(pairedImprovements, request.objective.bootstrapResamples, request.objective.alpha, 17);
  const objectivePassed = orientedHeldOutImprovement >= request.objective.minimumHeldOutImprovement
    && pValue <= request.objective.alpha
    && lowerBound > request.objective.minimumHeldOutImprovement;
  const heldOutResult = {
    baseline: heldOutBaseline,
    modified: heldOutModified,
    pairedImprovements,
    orientedImprovement: orientedHeldOutImprovement,
    objectivePassed,
    statistics: {
      method: "one-sided exact paired sign-flip and paired bootstrap percentile" as const,
      alpha: request.objective.alpha,
      seed: 17,
      resamples: request.objective.bootstrapResamples,
      sampleCount: pairedImprovements.length,
      pValue,
      oneSidedLowerConfidenceBound: lowerBound,
    },
  };

  const regressionResults: DenseOptimizationRegressionResult[] = [];
  for (const regression of request.heldOutRegressionSets) {
    const evaluated = await evaluateSet(engine, model, regression, selected.intervention, options, `Held-out regression · ${regression.name}`, progressStep, totalSteps);
    forwardPassesUsed += regression.examples.length * 2;
    progressStep += regression.examples.length;
    regressionResults.push(regressionResult(regression.name, evaluated.baseline, evaluated.modified, request.objective.direction, regression.maxWorsening));
  }
  const regressionPassed = regressionResults.every((regression) => regression.passed);
  const accepted = objectivePassed && regressionPassed;
  const artifact = accepted ? await createOptimizedDenseSafetensorsPackage(model, selected.intervention, request.optimizationId) : null;
  return {
    ...baseResult,
    status: accepted ? "accepted" : "rejected",
    heldOut: heldOutResult,
    heldOutRegressionSets: regressionResults,
    datasetProvenance: {
      development: baseResult.datasetProvenance.development,
      heldOut: { datasetId: request.heldOut.datasetId, revision: request.heldOut.revision, split: request.heldOut.split, examplesSha256: heldOutHash },
      heldOutRegressionSets: request.heldOutRegressionSets.map(({ name, datasetId, revision, split }, index) => ({ name, datasetId, revision, split, examplesSha256: heldOutRegressionHashes[index]! })),
    },
    statisticalSupport: objectivePassed ? "supported" : "not-supported",
    optimizedExecutionFingerprintSha256: artifact?.executionFingerprintSha256 ?? null,
    resourceUsage: { forwardPasses: forwardPassesUsed, elapsedMs: performance.now() - started },
    artifact,
    warnings: accepted ? baseResult.warnings : [...baseResult.warnings, "The selected intervention was rejected by the held-out objective or regression gate. No optimized checkpoint was created."],
  };
}
