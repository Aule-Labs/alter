import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import Ajv2020 from "ajv/dist/2020.js";
import {
  validateExperimentArtifact,
  validateActivationPatchResult,
  validateDatasetExperimentResult,
  validateExperimentResult,
  validateExperimentSpec,
  validateModelManifest,
  CANONICAL_HOOK_NAMES,
  createCanonicalHookManifest,
  deserializeCanonicalHookManifest,
  deserializeModelSpec,
  estimateModelMemory,
  loadRuntimeLimits,
  modelSpecFromConfig,
  serializeCanonicalHookManifest,
  serializeModelSpec,
  validateConflictRadarReport,
  validateWeightDiffReport,
} from "../../packages/shared/dist/index.js";
import { ArtifactValidationError, parseExperimentArtifact, validateExperimentArtifact as sdkValidate } from "../../packages/sdk/dist/index.js";

const fixture = async (name) => JSON.parse(await readFile(new URL(`./fixtures/${name}`, import.meta.url), "utf8"));

test("ModelSpec and canonical hook manifest round-trip with schema versions", () => {
  const spec = modelSpecFromConfig({
    model_type: "gpt2", n_layer: 12, n_embd: 768, n_head: 12, n_inner: 3072,
    vocab_size: 50257, n_positions: 1024, torch_dtype: "float32", tie_word_embeddings: true,
  }, "a".repeat(64));
  assert.equal(spec.schemaVersion, "1.0");
  assert.equal(spec.familyId, "gpt2");
  assert.equal(spec.numKvHeads, 12);
  assert.equal(spec.headDim, 64);
  assert.deepEqual(deserializeModelSpec(serializeModelSpec(spec)), spec);

  const manifest = createCanonicalHookManifest();
  assert.equal(manifest.schemaVersion, "1.0");
  assert.deepEqual(manifest.hooks.map((hook) => hook.name), CANONICAL_HOOK_NAMES);
  const embedHook = manifest.hooks.find((hook) => hook.name === "embed");
  assert.equal(embedHook?.stage, "at the input to the first transformer layer; positional information may be combined with the token embedding or encoded in attention");
  assert.equal(embedHook?.description, "Embedding stream entering the first transformer layer.");
  assert.deepEqual(deserializeCanonicalHookManifest(serializeCanonicalHookManifest(manifest)), manifest);
});

test("unknown config types remain metadata-only and valid ModelSpec JSON", () => {
  const spec = modelSpecFromConfig({ model_type: "future-architecture", hidden_size: 64 }, "b".repeat(64));
  assert.equal(spec.familyId, "unknown");
  assert.equal(spec.modelType, "future-architecture");
  assert.equal(deserializeModelSpec(serializeModelSpec(spec)).familyId, "unknown");
});

test("memory estimator uses KV heads, exact tensor bytes, and explicit tied aliases", () => {
  const gpt2 = modelSpecFromConfig({
    model_type: "gpt2", n_layer: 12, n_embd: 768, n_head: 12, n_inner: 3072,
    vocab_size: 50257, n_positions: 1024, torch_dtype: "float32", tie_word_embeddings: true,
  }, "f".repeat(64));
  const gpt2Estimate = estimateModelMemory({
    spec: gpt2,
    tensors: [{ name: "gpt2-small-unique-weights", shape: [124_439_808], dtype: "F32", byteLength: 497_759_232 }],
    contextLength: 1024,
  });
  assert.equal(gpt2Estimate.weights.bytes, 497_759_232);
  assert.equal(gpt2Estimate.kvCache.bytes, 75_497_472);

  const llama = modelSpecFromConfig({
    model_type: "llama", num_hidden_layers: 32, hidden_size: 4096, num_attention_heads: 32,
    num_key_value_heads: 32, head_dim: 128, intermediate_size: 11008, vocab_size: 32000,
    max_position_embeddings: 4096, torch_dtype: "float16",
  }, "c".repeat(64));
  const tensor = [{ name: "model.layers.0.weight", shape: [7_000_000_000], dtype: "F16", byteLength: 14_000_000_000 }];
  const llamaEstimate = estimateModelMemory({ spec: llama, tensors: tensor, contextLength: 2048, activationDType: "F16" });
  assert.equal(llamaEstimate.kvCache.bytes, 1_073_741_824);
  assert.equal(llamaEstimate.weights.bytes, 14_000_000_000);
  assert.equal(llamaEstimate.weights.confidence, "exact");

  const gqa = { ...llama, numKvHeads: 8 };
  const gqaEstimate = estimateModelMemory({ spec: gqa, tensors: tensor, contextLength: 2048, activationDType: "F16" });
  assert.equal(gqaEstimate.kvCache.bytes, 268_435_456);
  assert.ok(gqaEstimate.kvCache.bytes < llamaEstimate.kvCache.bytes);

  const tied = { ...llama, tiedEmbeddings: true };
  const tiedEstimate = estimateModelMemory({
    spec: tied,
    tensors: [
      { name: "model.embed_tokens.weight", shape: [10, 4], dtype: "F16", byteLength: 80 },
      { name: "lm_head.weight", shape: [10, 4], dtype: "F16", byteLength: 80, tiedTo: "model.embed_tokens.weight" },
    ],
    contextLength: 8,
    activationDType: "F16",
  });
  assert.equal(tiedEstimate.weights.bytes, 80);
});

test("memory estimator rejects tied-weight cycles and counts valid alias chains once", () => {
  const spec = modelSpecFromConfig({ model_type: "llama", tie_word_embeddings: false }, "a".repeat(64));
  const estimate = (tensors) => estimateModelMemory({ spec, tensors, contextLength: 8 });
  const tensor = (name, tiedTo) => ({ name, shape: [10, 4], dtype: "F16", byteLength: 80, ...(tiedTo === undefined ? {} : { tiedTo }) });

  assert.throws(() => estimate([tensor("self", "self")]), /cannot alias itself/);
  assert.throws(() => estimate([tensor("a", "b"), tensor("b", "a")]), /contains a cycle/);
  assert.throws(() => estimate([{ ...tensor("malformed"), tiedTo: 7 }]), /tiedTo must name a tensor/);
  const chain = estimate([tensor("a", "b"), tensor("b", "c"), tensor("c")]);
  assert.equal(chain.weights.bytes, 80);
  assert.equal(chain.weights.confidence, "exact");

  const tiedSpec = modelSpecFromConfig({ model_type: "llama", tie_word_embeddings: true }, "b".repeat(64));
  const tiedInput = { name: "model.embed_tokens.weight", shape: [10, 4], dtype: "F16", byteLength: 80, tiedTo: "lm_head.weight" };
  const tiedOutput = { name: "lm_head.weight", shape: [10, 4], dtype: "F16", byteLength: 80 };
  const explicitReverse = estimateModelMemory({ spec: tiedSpec, tensors: [tiedInput, tiedOutput], contextLength: 8 });
  assert.equal(explicitReverse.weights.bytes, 80, "the explicit reverse alias must suppress the inferred edge");
  assert.equal(explicitReverse.weights.confidence, "exact");
});

test("memory estimator infers only named tied-embedding pairs and keeps aggregate estimates conservative", () => {
  const pairs = [
    ["gpt2", "transformer.wte.weight", "lm_head.weight"],
    ["gpt_neox", "gpt_neox.embed_in.weight", "embed_out.weight"],
    ["pythia", "gpt_neox.embed_in.weight", "embed_out.weight"],
    ["llama", "model.embed_tokens.weight", "lm_head.weight"],
    ["mistral", "model.embed_tokens.weight", "lm_head.weight"],
    ["qwen2", "model.embed_tokens.weight", "lm_head.weight"],
  ];
  for (const [modelType, inputName, outputName] of pairs) {
    const spec = modelSpecFromConfig({ model_type: modelType, tie_word_embeddings: true }, "b".repeat(64));
    const estimate = (tensors) => estimateModelMemory({ spec, tensors, contextLength: 8 });
    const input = { name: inputName, shape: [10, 4], dtype: "F16", byteLength: 80 };
    const output = { name: outputName, shape: [10, 4], dtype: "F16", byteLength: 80 };
    const matching = estimate([input, output]);
    assert.equal(matching.weights.bytes, 80, `${modelType} output alias should count once`);
    assert.equal(matching.weights.confidence, "estimate");
    assert.match(matching.weights.assumptions.join(" "), /tie_word_embeddings.*metadata cannot verify resident parameter aliasing/);

    const missing = estimate([input]);
    assert.equal(missing.weights.bytes, 80, `${modelType} missing pair must retain all bytes`);
    assert.equal(missing.weights.confidence, "estimate");
    assert.match(missing.weights.assumptions.join(" "), /counted available tensor bytes separately/);

    const mismatched = estimate([input, { ...output, shape: [10, 5], byteLength: 100 }]);
    assert.equal(mismatched.weights.bytes, 180, `${modelType} mismatched pair must retain all bytes`);
    assert.equal(mismatched.weights.confidence, "estimate");
  }

  const aggregateSpec = modelSpecFromConfig({ model_type: "llama", tie_word_embeddings: true }, "c".repeat(64));
  const aggregate = estimateModelMemory({
    spec: aggregateSpec,
    tensors: [{ name: "safetensors-aggregate", shape: [80], dtype: "F16", byteLength: 160 }],
    contextLength: 8,
  });
  assert.equal(aggregate.weights.bytes, 160);
  assert.equal(aggregate.weights.confidence, "estimate");
  assert.match(aggregate.weights.assumptions.join(" "), /no name pair descriptors|not both present/i);
});

test("ModelSpec applies only documented KV-head defaults and keeps incompatible layouts unknown", () => {
  const base = { num_hidden_layers: 2, hidden_size: 128, num_attention_heads: 32, intermediate_size: 64, vocab_size: 100, torch_dtype: "float16" };
  const expected = new Map([
    ["gpt2", 32], ["gpt_neox", 32], ["pythia", 32], ["llama", 32],
    ["mistral", 8], ["mixtral", 8], ["qwen2", 32],
  ]);
  for (const [modelType, kvHeads] of expected) {
    const spec = modelSpecFromConfig({ ...base, model_type: modelType }, "d".repeat(64));
    assert.equal(spec.numKvHeads, kvHeads, `${modelType} KV-head default`);
    const estimate = estimateModelMemory({ spec, tensors: [{ name: "w", shape: [1], dtype: "F16", byteLength: 2 }], contextLength: 4 });
    assert.equal(estimate.kvCache.bytes, 128 * kvHeads, `${modelType} KV-cache estimate`);
  }
  const incompatibleQwen = modelSpecFromConfig({ ...base, model_type: "qwen2", num_attention_heads: 16 }, "e".repeat(64));
  assert.equal(incompatibleQwen.numKvHeads, null);
  const malformedKv = modelSpecFromConfig({ ...base, model_type: "llama", num_key_value_heads: 0 }, "e".repeat(64));
  assert.equal(malformedKv.numKvHeads, null);
  const ambiguous = modelSpecFromConfig({ ...base, model_type: "future-model" }, "f".repeat(64));
  assert.equal(ambiguous.numKvHeads, null);
});

test("ModelSpec and canonical hook manifest match their JSON Schemas", async () => {
  const specSchema = JSON.parse(await readFile(new URL("../../packages/shared/schemas/model-spec.v1.schema.json", import.meta.url), "utf8"));
  const reportSchema = JSON.parse(await readFile(new URL("../../packages/shared/schemas/model-report.v1.schema.json", import.meta.url), "utf8"));
  const hookSchema = JSON.parse(await readFile(new URL("../../packages/shared/schemas/canonical-hooks.v1.schema.json", import.meta.url), "utf8"));
  const validator = new Ajv2020({ strict: false });
  validator.addSchema(specSchema);
  const validSpec = validator.compile(specSchema);
  const validReport = validator.compile(reportSchema);
  const validHooks = validator.compile(hookSchema);
  const spec = modelSpecFromConfig({ model_type: "gpt2", n_layer: 2, n_embd: 8, n_head: 2 }, "1".repeat(64));
  assert.equal(validSpec(spec), true);
  assert.equal(validReport({
    schemaVersion: "1.0", spec, layerCount: 2, attentionLayout: { queryHeads: 2, kvHeads: 2, headDim: 4 },
    parameterCount: 4, parameterCountConfidence: "exact", tensorCount: 1, bytesByDType: { F32: 16 },
    tensorBytes: 16, tensorBytesConfidence: "exact", files: [{ name: "model.safetensors", scope: "header", sha256: "2".repeat(64) }],
    supportStatus: "supported", warnings: [],
  }), true);
  const canonicalHooks = createCanonicalHookManifest();
  assert.equal(validHooks(canonicalHooks), true);
  const invalidEmbedHook = structuredClone(canonicalHooks);
  invalidEmbedHook.hooks[0].stage = "after token and position embeddings are combined";
  assert.equal(validHooks(invalidEmbedHook), false);
});

test("versioned runtime limits are loaded from the shared JSON and match the engine package copy", async () => {
  const shared = JSON.parse(await readFile(new URL("../../packages/shared/src/runtime-limits.v1.json", import.meta.url), "utf8"));
  const engineCopy = JSON.parse(await readFile(new URL("../../packages/engine/src/alter_engine/runtime-limits.v1.json", import.meta.url), "utf8"));
  const schema = JSON.parse(await readFile(new URL("../../packages/shared/schemas/runtime-limits.v1.schema.json", import.meta.url), "utf8"));
  assert.deepEqual(loadRuntimeLimits(), shared);
  assert.deepEqual(engineCopy, shared);
  assert.deepEqual(shared.modelMetadata, {
    browser: { maxShards: 64, maxTensors: 100000 },
    native: { maxShards: 128, maxTensors: 50000 },
  });
  assert.equal(new Ajv2020({ strict: false }).compile(schema)(shared), true);
  const invalidCaps = structuredClone(shared);
  invalidCaps.modelMetadata.native.maxTensors = 0;
  assert.equal(new Ajv2020({ strict: false }).compile(schema)(invalidCaps), false);
});

test("memory estimate grows with context and dtype width and includes requested hooks", () => {
  const spec = modelSpecFromConfig({
    model_type: "llama", num_hidden_layers: 2, hidden_size: 16, num_attention_heads: 4,
    num_key_value_heads: 2, intermediate_size: 32, vocab_size: 100, torch_dtype: "float16",
  }, "d".repeat(64));
  const tensors = [{ name: "w", shape: [16], dtype: "F16", byteLength: 32 }];
  const short = estimateModelMemory({ spec, tensors, contextLength: 16, activationDType: "F16", hooks: [{ name: "attn_pattern", layerCount: 1 }] });
  const long = estimateModelMemory({ spec, tensors, contextLength: 32, activationDType: "F16", hooks: [{ name: "attn_pattern", layerCount: 1 }] });
  const wide = estimateModelMemory({ spec, tensors, contextLength: 16, activationDType: "F32", hooks: [{ name: "attn_pattern", layerCount: 1 }] });
  assert.ok(long.totalBytes > short.totalBytes);
  assert.ok(wide.hooks.bytes > short.hooks.bytes);
  assert.equal(short.hooks.bytes, 4 * 16 * 16 * 2);
});

test("weight report schemas and validators enforce the fixed head-slice cap", async () => {
  const source = {
    kind: "local",
    location: "/models/checkpoint",
    headerSha256: ["a".repeat(64)],
    shardCount: 1,
  };
  const base = {
    schemaVersion: "1.0",
    createdUtc: "2026-12-23T00:00:00.000Z",
    alterCommit: "test",
    noiseFloorPolicy: {
      tau: 0.01,
      selectionRule: "maxComparedDtypeDefault",
      perDtypeDefaults: { F32: 1e-6, F16: 1e-3, BF16: 1e-2 },
      description: "Fixed test policy.",
    },
    limitsApplied: {
      bytesRead: 0,
      peakDecodedBytes: 0,
      selectedTensorCount: 0,
      maxHeaderBytes: 1,
      maxCombinedHeaderBytes: 1,
      maxTensorBytes: 1,
      maxRemoteBytes: 1,
      maxDecodedBytes: 128,
      maxShards: 1,
      maxTensors: 1,
      maxOperationMs: 1,
      maxHeadSlices: 25000,
    },
    summary: {
      selectedTensorCount: 0,
      matchedTensorCount: 0,
      vocabResizedTensorCount: 0,
      shapeMismatchTensorCount: 0,
      missingInBaseCount: 0,
      missingInTargetCount: 0,
      missingInModelACount: 0,
      missingInModelBCount: 0,
      skippedNonFiniteValuesCount: 0,
      skippedUnsupportedDtypeCount: 0,
      matchedElementCount: 0,
    },
    layerRollups: [],
    componentRollups: [],
    tensors: [],
    warnings: [],
    mergeAdvisory: { basis: "weight-geometry-heuristic", summary: "Test only.", recommendations: [] },
  };
  const reports = [
    {
      report: { ...base, operation: "weight-diff", sources: { base: source, target: source } },
      schemaPath: "../../packages/shared/schemas/weight-diff-report.v1.schema.json",
      validate: validateWeightDiffReport,
    },
    {
      report: { ...base, operation: "conflict-radar", sources: { base: source, modelA: source, modelB: source } },
      schemaPath: "../../packages/shared/schemas/conflict-radar-report.v1.schema.json",
      validate: validateConflictRadarReport,
    },
  ];

  for (const { report, schemaPath, validate } of reports) {
    const schema = JSON.parse(await readFile(new URL(schemaPath, import.meta.url), "utf8"));
    const validateSchema = new Ajv2020({ strict: false }).compile(schema);
    assert.equal(schema.properties.headSlices.maxItems, 25000);
    assert.equal(report.limitsApplied.maxHeadSlices, 25000);
    assert.equal(validateSchema(report), true);
    assert.equal(validate(report).valid, true);

    const incorrectCap = structuredClone(report);
    incorrectCap.limitsApplied.maxHeadSlices = 24999;
    assert.equal(validateSchema(incorrectCap), false);
    assert.equal(validate(incorrectCap).valid, false);

    const missingCap = structuredClone(report);
    delete missingCap.limitsApplied.maxHeadSlices;
    assert.equal(validateSchema(missingCap), false);
    assert.equal(validate(missingCap).valid, false);

    const metrics = report.operation === "weight-diff"
      ? { baseL2: 0, targetL2: 0, deltaL2: 0, relativeL2Delta: 0, cosineSimilarity: null, maxAbsDelta: 0, meanAbsDelta: 0, changedFraction: 0 }
      : { deltaAL2: 0, deltaBL2: 0, relativeDeltaA: 0, relativeDeltaB: 0, deltaCosineSimilarity: null, signConflictRate: null, activeOverlapFraction: 0, magnitudeRatio: 0, classification: "dormant" };
    const headSlice = { layerIndex: 0, component: "attn_q", headIndex: 0, tensorName: "model.layers.0.self_attn.q_proj.weight", metrics };
    const overCap = { ...report, headSlices: Array.from({ length: 25001 }, () => headSlice) };
    assert.equal(validateSchema(overCap), false);
    assert.equal(validate(overCap).valid, false);
  }
});

function syncResultMetricAggregates(artifact) {
  const { baseline, modified, metrics } = artifact.result;
  const metricValue = (row, metric) => {
    if (metric === "target-token-probability") return row.probability;
    if (metric === "cross-entropy") return row.crossEntropy;
    if (metric === "perplexity") return Math.exp(row.crossEntropy);
    return row.logitDifference;
  };
  const metric = baseline.metric;
  const average = (rows, valueAt) => rows.reduce((sum, row) => sum + valueAt(row) / rows.length, 0);
  const deltaRows = baseline.examples.map((row, index) => metricValue(modified.examples[index], metric) - metricValue(row, metric));
  const probabilityDeltas = baseline.examples.map((row, index) => modified.examples[index].probability - row.probability);
  metrics.baselineMean = baseline.value;
  metrics.modifiedMean = modified.value;
  metrics.deltaMean = modified.value - baseline.value;
  metrics.meanAbsoluteDelta = average(deltaRows, Math.abs);
  metrics.meanProbabilityDelta = average(probabilityDeltas, (value) => value);
  metrics.meanAbsoluteProbabilityDelta = average(probabilityDeltas, Math.abs);
  if (Math.abs(baseline.value) > 1e-12) metrics.relativeChange = metrics.deltaMean / Math.abs(baseline.value);
  else delete metrics.relativeChange;
}

test("golden experiment specification validates and enforces a single target", async () => {
  const spec = await fixture("experiment-spec.v1.json");
  assert.equal(validateExperimentSpec(spec).valid, true);
  const unexpectedProperty = structuredClone(spec);
  unexpectedProperty.debug = true;
  assert.equal(validateExperimentSpec(unexpectedProperty).valid, false);
  const malformed = structuredClone(spec);
  malformed.evaluation.examples[0].targetTokenId = 1;
  assert.equal(validateExperimentSpec(malformed).valid, false);
});

test("activation patch result validates its explicit alignment and metric rows", () => {
  const row = (inputText, value) => ({
    inputText,
    targetTokenId: 10,
    targetTokenText: " target",
    probability: 0.25,
    targetLogit: value,
    negativeTokenId: 11,
    negativeTokenText: " alternative",
    negativeLogit: 0,
    logitDifference: value,
    crossEntropy: 1.3862943611198906,
    topTokenId: 10,
    topTokenText: " target",
  });
  const result = {
    schemaVersion: "1.0",
    operation: "activation-patching",
    experimentId: "patch-001",
    status: "completed",
    modelId: "fixture",
    metric: "logit-difference",
    reference: row("reference", 2),
    comparison: row("comparison", 0),
    patched: row("comparison", 1),
    patch: { layer: 0, location: "resid_pre", sourcePositions: [1], destinationPositions: [2] },
    metrics: { referenceValue: 2, comparisonValue: 0, patchedValue: 1, normalizedRecovery: 0.5 },
    warnings: [],
    limitations: ["fixture"],
    elapsedMs: 1,
  };
  assert.equal(validateActivationPatchResult(result).valid, true);
  result.patch.destinationPositions = [2, 3];
  assert.equal(validateActivationPatchResult(result).valid, false);
});

test("dataset result type, runtime validator, and v1 JSON Schema agree on valid outcomes", async () => {
  const schema = JSON.parse(await readFile(new URL("../../packages/shared/schemas/dataset-experiment-result.v1.schema.json", import.meta.url), "utf8"));
  const validateSchema = new Ajv2020({ allErrors: true }).compile(schema);
  const result = {
    schemaVersion: "1.0",
    operation: "dataset-experiment",
    experimentId: "dataset-001",
    status: "completed",
    modelId: "local-gpt2",
    metric: "target-token-probability",
    intervention: { kind: "attention-head-ablation", layer: 0, head: 1 },
    exampleCount: 2,
    completedCount: 2,
    failedCount: 0,
    examples: [
      { id: "case-a", baseline: 1, modified: 2, delta: 1, executionTimeMs: 2.5, metric: "target-token-probability" },
      { id: "case-b", baseline: 2, modified: 2, delta: 0, executionTimeMs: 3, metric: "target-token-probability", metadata: { template: "t2" } },
    ],
    failedExamples: [],
    aggregate: {
      baselineMean: 1.5,
      modifiedMean: 2,
      deltaMean: 0.5,
      baselineMedian: 1.5,
      modifiedMedian: 2,
      deltaMedian: 0.5,
      deltaPopulationStdDev: 0.5,
      meanAbsoluteDelta: 0.5,
      bootstrap95Ci: { samples: 100, seed: 17, lower: 0, upper: 1 },
    },
    warnings: [],
    limitations: ["Aggregate effects are conditional on this dataset."],
    elapsedMs: 8,
  };
  assert.equal(validateSchema(result), true);
  assert.equal(validateDatasetExperimentResult(result).valid, true);

  const partial = structuredClone(result);
  partial.status = "partial";
  partial.exampleCount = 3;
  partial.failedCount = 1;
  partial.failedExamples = [{ id: "case-c", code: "INVALID_REQUEST", message: "Invalid target token." }];
  assert.equal(validateSchema(partial), true);
  assert.equal(validateDatasetExperimentResult(partial).valid, true);

  const failed = structuredClone(result);
  failed.status = "failed";
  failed.exampleCount = 1;
  failed.completedCount = 0;
  failed.failedCount = 1;
  failed.examples = [];
  failed.failedExamples = [{ id: "case-a", code: "INVALID_REQUEST", message: "Invalid target token." }];
  failed.aggregate = {
    baselineMean: null,
    modifiedMean: null,
    deltaMean: null,
    baselineMedian: null,
    modifiedMedian: null,
    deltaMedian: null,
    deltaPopulationStdDev: null,
    meanAbsoluteDelta: null,
  };
  assert.equal(validateSchema(failed), true);
  assert.equal(validateDatasetExperimentResult(failed).valid, true);
});

test("dataset result validator rejects inconsistent counts, deltas, and malformed failures", async () => {
  const schema = JSON.parse(await readFile(new URL("../../packages/shared/schemas/dataset-experiment-result.v1.schema.json", import.meta.url), "utf8"));
  const validateSchema = new Ajv2020({ allErrors: true }).compile(schema);
  const result = {
    schemaVersion: "1.0",
    operation: "dataset-experiment",
    experimentId: "dataset-invalid-001",
    status: "partial",
    modelId: "local-gpt2",
    metric: "logit-difference",
    intervention: { kind: "attention-head-ablation", layer: 0, head: 1 },
    exampleCount: 2,
    completedCount: 1,
    failedCount: 1,
    examples: [{ id: "case-a", baseline: 0.25, modified: 0.5, delta: 0.25, executionTimeMs: 2, metric: "logit-difference" }],
    failedExamples: [{ id: "case-b", code: "INVALID_REQUEST", message: "Invalid alternative token." }],
    aggregate: {
      baselineMean: 0.25,
      modifiedMean: 0.5,
      deltaMean: 0.25,
      baselineMedian: 0.25,
      modifiedMedian: 0.5,
      deltaMedian: 0.25,
      deltaPopulationStdDev: 0,
      meanAbsoluteDelta: 0.25,
    },
    warnings: [],
    limitations: [],
    elapsedMs: 3,
  };
  assert.equal(validateSchema(result), true);
  assert.equal(validateDatasetExperimentResult(result).valid, true);

  const countMismatch = structuredClone(result);
  countMismatch.exampleCount = 3;
  // JSON Schema cannot relate scalar counts to array lengths; the runtime validator enforces this arithmetic invariant.
  assert.equal(validateSchema(countMismatch), true);
  assert.equal(validateDatasetExperimentResult(countMismatch).valid, false);
  const rowCountMismatch = structuredClone(result);
  rowCountMismatch.completedCount = 0;
  assert.equal(validateDatasetExperimentResult(rowCountMismatch).valid, false);
  const failureCountMismatch = structuredClone(result);
  failureCountMismatch.failedCount = 0;
  assert.equal(validateDatasetExperimentResult(failureCountMismatch).valid, false);
  const deltaMismatch = structuredClone(result);
  deltaMismatch.examples[0].delta = 9;
  assert.equal(validateDatasetExperimentResult(deltaMismatch).valid, false);
  const aggregateMismatch = structuredClone(result);
  aggregateMismatch.aggregate.deltaMean = 9;
  assert.equal(validateDatasetExperimentResult(aggregateMismatch).valid, false);
  const malformedFailure = structuredClone(result);
  malformedFailure.failedExamples[0].unexpected = true;
  assert.equal(validateSchema(malformedFailure), false);
  assert.equal(validateDatasetExperimentResult(malformedFailure).valid, false);
  const missingFailureMessage = structuredClone(result);
  delete missingFailureMessage.failedExamples[0].message;
  assert.equal(validateSchema(missingFailureMessage), false);
  assert.equal(validateDatasetExperimentResult(missingFailureMessage).valid, false);
  const wrongStatus = structuredClone(result);
  wrongStatus.status = "completed";
  assert.equal(validateSchema(wrongStatus), false);
  assert.equal(validateDatasetExperimentResult(wrongStatus).valid, false);
});

test("golden result and artifact validate through shared and SDK APIs", async () => {
  const artifact = await fixture("experiment-artifact.v1.json");
  assert.equal(validateExperimentResult(artifact.result).valid, true);
  assert.equal(validateExperimentArtifact(artifact).valid, true);
  assert.equal(sdkValidate(artifact).valid, true);
  assert.deepEqual(parseExperimentArtifact(JSON.stringify(artifact)), artifact);
});

test("captured activation summaries validate through shared and SDK APIs", async () => {
  const artifact = await fixture("experiment-artifact.v1.json");
  const artifactSchema = JSON.parse(await readFile(new URL("../../packages/shared/schemas/experiment-artifact.v1.schema.json", import.meta.url), "utf8"));
  artifact.result.captures = [{
    layer: 0,
    component: "mlp",
    baseline: [{ shape: [1, 4, 8], dtype: "float32", mean: 0.25, std: 0.5, min: -1, max: 2, l2Norm: 3.25 }],
    modified: [{ shape: [1, 4, 8], dtype: "float32", mean: 0.2, std: 0.4, min: -0.8, max: 1.8, l2Norm: 2.75 }],
  }];
  assert.equal(validateExperimentResult(artifact.result).valid, true);
  assert.equal(validateExperimentArtifact(artifact).valid, true);
  assert.equal(sdkValidate(artifact).valid, true);
  assert.equal(artifactSchema.properties.result.properties.captures.items.$ref, "#/$defs/capturedActivation");
  assert.deepEqual(Object.keys(artifactSchema.$defs.activationSummary.properties).sort(), ["dtype", "l2Norm", "max", "mean", "min", "shape", "std"]);

  artifact.result.captures[0].baseline[0].l2Norm = -1;
  assert.equal(validateExperimentResult(artifact.result).valid, false);
});

test("SDK rejects malformed JSON and inconsistent artifact measurements", async () => {
  assert.throws(() => parseExperimentArtifact("{"), ArtifactValidationError);
  const artifact = await fixture("experiment-artifact.v1.json");
  artifact.result.modified.examples[0].probability = 1.1;
  const outcome = sdkValidate(artifact);
  assert.equal(outcome.valid, false);
  assert.throws(() => parseExperimentArtifact(artifact), ArtifactValidationError);
});

test("manifest tensor arithmetic rejects mismatched shape and byte length", () => {
  const manifest = {
    schemaVersion: "1.0",
    modelId: "tiny",
    displayName: "Tiny fixture",
    architecture: "gpt2",
    format: "safetensors",
    parameterCount: 6,
    tensorCount: 1,
    totalFileBytes: 32,
    supportedOperations: ["inspect"],
    tensors: [{ name: "w", shape: [2, 3], dtype: "F32", elementCount: 6, byteLength: 24 }],
    limitations: [],
  };
  assert.equal(validateModelManifest(manifest).valid, true);
  manifest.tensors[0].byteLength = 20;
  assert.equal(validateModelManifest(manifest).valid, false);
});

test("shared evaluation contracts validate logit comparison and supported scalar metrics", async () => {
  const spec = await fixture("experiment-spec.v1.json");
  spec.evaluation.metric = "logit-difference";
  spec.evaluation.negativeTokenText = " London";
  assert.equal(validateExperimentSpec(spec).valid, true);

  const missingNegative = structuredClone(spec);
  delete missingNegative.evaluation.negativeTokenText;
  assert.equal(validateExperimentSpec(missingNegative).valid, false);

  const ambiguousNegative = structuredClone(spec);
  ambiguousNegative.evaluation.negativeTokenId = 12;
  assert.equal(validateExperimentSpec(ambiguousNegative).valid, false);

  for (const metric of ["target-token-probability", "cross-entropy", "perplexity"]) {
    const scalarSpec = structuredClone(spec);
    scalarSpec.evaluation.metric = metric;
    delete scalarSpec.evaluation.negativeTokenText;
    assert.equal(validateExperimentSpec(scalarSpec).valid, true);
  }

  const unsupportedNegative = structuredClone(spec);
  unsupportedNegative.evaluation.metric = "cross-entropy";
  assert.equal(validateExperimentSpec(unsupportedNegative).valid, false);
});

test("weight-masking contracts require a named tensor and bounded flat index", async () => {
  const spec = await fixture("experiment-spec.v1.json");
  spec.interventions = [{ kind: "weight-masking", tensorName: "transformer.h.0.mlp.c_fc.weight", flatIndex: 0 }];
  assert.equal(validateExperimentSpec(spec).valid, true);

  spec.interventions[0].maskValue = 100.01;
  assert.equal(validateExperimentSpec(spec).valid, false);
  spec.interventions[0].maskValue = -100;
  assert.equal(validateExperimentSpec(spec).valid, true);

  spec.interventions = [{ kind: "weight-masking", tensorName: "w".repeat(512), flatIndex: 0 }];
  assert.equal(validateExperimentSpec(spec).valid, true);
  spec.interventions[0].tensorName += "w";
  assert.equal(validateExperimentSpec(spec).valid, false);

  spec.interventions = [{ kind: "weight-masking", tensorName: "transformer.h.0.mlp.c_fc.weight", flatIndex: 0 }];
  delete spec.interventions[0].tensorName;
  assert.equal(validateExperimentSpec(spec).valid, false);
});

test("shared artifact validation binds measurement aggregates to per-example evidence", async () => {
  const probabilityArtifact = await fixture("experiment-artifact.v1.json");
  probabilityArtifact.result.baseline.value = 0.99;
  assert.equal(validateExperimentArtifact(probabilityArtifact).valid, false);
  assert.equal(sdkValidate(probabilityArtifact).valid, false);

  const crossEntropyArtifact = await fixture("experiment-artifact.v1.json");
  crossEntropyArtifact.evaluation.metric = "cross-entropy";
  for (const measurement of [crossEntropyArtifact.result.baseline, crossEntropyArtifact.result.modified]) {
    measurement.metric = "cross-entropy";
    measurement.examples[0].crossEntropy = -Math.log(measurement.examples[0].probability);
    measurement.value = measurement.examples[0].crossEntropy;
  }
  syncResultMetricAggregates(crossEntropyArtifact);
  assert.equal(validateExperimentArtifact(crossEntropyArtifact).valid, true);
  crossEntropyArtifact.result.modified.examples[0].crossEntropy += 0.25;
  crossEntropyArtifact.result.modified.value += 0.25;
  assert.equal(validateExperimentArtifact(crossEntropyArtifact).valid, false);

  const perplexityArtifact = await fixture("experiment-artifact.v1.json");
  perplexityArtifact.evaluation.metric = "perplexity";
  for (const measurement of [perplexityArtifact.result.baseline, perplexityArtifact.result.modified]) {
    measurement.metric = "perplexity";
    measurement.examples[0].crossEntropy = -Math.log(measurement.examples[0].probability);
    measurement.value = Math.exp(measurement.examples[0].crossEntropy);
  }
  syncResultMetricAggregates(perplexityArtifact);
  assert.equal(validateExperimentArtifact(perplexityArtifact).valid, true);
  perplexityArtifact.result.baseline.value *= 2;
  assert.equal(validateExperimentArtifact(perplexityArtifact).valid, false);
});

test("shared artifact validation tolerates float32 subnormal probabilities with finite cross entropy", async () => {
  const artifact = await fixture("experiment-artifact.v1.json");
  artifact.evaluation.metric = "cross-entropy";
  const probability = Math.fround(Math.exp(-103.5));
  assert.ok(probability > 0);
  for (const measurement of [artifact.result.baseline, artifact.result.modified]) {
    measurement.metric = "cross-entropy";
    measurement.examples[0].probability = probability;
    measurement.examples[0].crossEntropy = 103.5;
    measurement.value = 103.5;
  }
  syncResultMetricAggregates(artifact);
  assert.equal(validateExperimentArtifact(artifact).valid, true);
  assert.equal(sdkValidate(artifact).valid, true);
});

test("shared and SDK artifact validation bind IDs, aggregates, examples, and exact object shapes", async () => {
  const invalidCases = [
    (artifact) => { artifact.artifactId = "other-experiment.alter"; },
    (artifact) => { artifact.result.metrics.deltaMean = 42; },
    (artifact) => { artifact.result.metrics.baselineMean = 42; },
    (artifact) => { artifact.result.modified.examples[0].inputText = "A different prompt"; },
    (artifact) => { artifact.result.modified.examples[0].targetTokenId += 1; },
    (artifact) => { artifact.result.unrecognized = true; },
    (artifact) => { artifact.result.baseline.examples[0].debug = "untrusted"; },
    (artifact) => { artifact.evaluation.examples[0].debug = "untrusted"; },
    (artifact) => { artifact.model.debug = "untrusted"; },
    (artifact) => { artifact.resourceUsage.debug = "untrusted"; },
    (artifact) => { artifact.interventions[0].debug = "untrusted"; },
    (artifact) => { artifact.result.modelId = "a-different-model"; },
    (artifact) => {
      artifact.result.captures = [{ layer: 0, component: "mlp", baseline: [{ shape: [1], dtype: "float32", mean: 0, std: 1, min: -1, max: 1, l2Norm: 1 }], modified: [{ shape: [1], dtype: "float32", mean: 0, std: 1, min: -1, max: 1, l2Norm: 1 }], debug: true }];
    },
    (artifact) => {
      artifact.result.captures = [{ layer: 0, component: "mlp", baseline: [{ shape: [1], dtype: "float32", mean: 0, std: 1, min: -1, max: 1, l2Norm: 1, debug: true }], modified: [{ shape: [1], dtype: "float32", mean: 0, std: 1, min: -1, max: 1, l2Norm: 1 }] }];
    },
    (artifact) => { artifact.result.status = "failed"; },
  ];
  for (const mutate of invalidCases) {
    const artifact = await fixture("experiment-artifact.v1.json");
    mutate(artifact);
    assert.equal(validateExperimentArtifact(artifact).valid, false);
    assert.equal(sdkValidate(artifact).valid, false);
  }
});

test("artifact timestamps reject impossible dates and compare valid offsets", async () => {
  const impossible = await fixture("experiment-artifact.v1.json");
  impossible.createdAt = "2026-02-30T00:00:00Z";
  assert.equal(validateExperimentArtifact(impossible).valid, false);

  const offset = await fixture("experiment-artifact.v1.json");
  offset.createdAt = "2026-12-17T15:30:00+05:30";
  offset.completedAt = "2026-12-17T10:00:00Z";
  assert.equal(validateExperimentArtifact(offset).valid, true);

  offset.completedAt = "2026-12-17T09:59:59.999999Z";
  assert.equal(validateExperimentArtifact(offset).valid, false);
});

test("artifact measurements support negative logit differences with consistent evidence", async () => {
  const artifact = await fixture("experiment-artifact.v1.json");
  artifact.evaluation.metric = "logit-difference";
  artifact.evaluation.negativeTokenText = " London";
  for (const [measurement, targetLogit, negativeLogit] of [
    [artifact.result.baseline, 3.5, 1.25],
    [artifact.result.modified, 2.0, 3.0],
  ]) {
    measurement.metric = "logit-difference";
    measurement.value = targetLogit - negativeLogit;
    Object.assign(measurement.examples[0], {
      targetLogit,
      negativeTokenId: 22,
      negativeTokenText: " London",
      negativeLogit,
      logitDifference: targetLogit - negativeLogit,
    });
  }
  syncResultMetricAggregates(artifact);
  artifact.interventions = [{ kind: "weight-masking", tensorName: "transformer.h.0.mlp.c_fc.weight", flatIndex: 2, maskValue: 0 }];
  assert.equal(validateExperimentArtifact(artifact).valid, true);
  assert.equal(sdkValidate(artifact).valid, true);

  artifact.result.modified.examples[0].logitDifference = 999;
  assert.equal(validateExperimentArtifact(artifact).valid, false);

  const sameToken = await fixture("experiment-artifact.v1.json");
  sameToken.evaluation.metric = "logit-difference";
  sameToken.evaluation.negativeTokenText = " Paris";
  for (const measurement of [sameToken.result.baseline, sameToken.result.modified]) {
    measurement.metric = "logit-difference";
    Object.assign(measurement.examples[0], {
      targetLogit: 3,
      negativeTokenId: measurement.examples[0].targetTokenId,
      negativeLogit: 1,
      logitDifference: 2,
    });
    measurement.value = 2;
  }
  syncResultMetricAggregates(sameToken);
  assert.equal(validateExperimentArtifact(sameToken).valid, false);
});
