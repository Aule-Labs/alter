import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { EventEmitter } from "node:events";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { validateOptimizationResult } from "@alter/shared";
import { checkpointExportDestination, ensureCheckpointExportTarget, operationArgs } from "../../services/mcp/dist/bridge.js";
import { appendBoundedProgress, isExpiredSessionResponse, terminateChildAndWait } from "../../services/mcp/dist/bridge-runtime.js";
import { AlterMcpError, AlterMcpService } from "../../services/mcp/dist/service.js";

const aliceKey = "alice-test-key-0123456789-0123456789-012345";
const bobKey = "bob-test-key-0123456789-0123456789-0123456";
const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const fixtureCheckpointContent = {
  algorithm: "sha256",
  files: [{ file: "model.safetensors", sizeBytes: 8, sha256: "a".repeat(64) }],
  sha256: "b".repeat(64),
};

function inspectedGpt2Manifest() {
  const directory = mkdtempSync(join(tmpdir(), "alter-mcp-inspected-model-"));
  try {
    writeFileSync(join(directory, "config.json"), JSON.stringify({
      model_type: "gpt2", n_layer: 1, n_head: 1, n_embd: 2, n_inner: 2, vocab_size: 4, n_positions: 8,
    }));
    const header = Buffer.from(JSON.stringify({
      "transformer.h.0.mlp.c_fc.weight": { dtype: "F32", shape: [2, 1], data_offsets: [0, 8] },
    }));
    const paddedHeader = Buffer.concat([header, Buffer.alloc((8 - (header.length % 8)) % 8, 0x20)]);
    const prefix = Buffer.alloc(8);
    prefix.writeBigUInt64LE(BigInt(paddedHeader.length));
    const data = Buffer.alloc(8);
    data.writeFloatLE(0.5, 0);
    data.writeFloatLE(-0.25, 4);
    writeFileSync(join(directory, "model.safetensors"), Buffer.concat([prefix, paddedHeader, data]));

    const python = process.env.ALTER_PYTHON || (process.platform === "win32" ? "py" : "python3");
    const pythonArgs = process.env.ALTER_PYTHON ? [] : process.platform === "win32" ? ["-3"] : [];
    const pythonPath = [resolve(repoRoot, "packages/engine/src"), process.env.PYTHONPATH].filter(Boolean).join(delimiter);
    const manifestJson = execFileSync(python, [
      ...pythonArgs,
      "-c",
      "import json, sys; from alter_engine.safetensors import inspect_model; print(json.dumps(inspect_model(sys.argv[1])))",
      directory,
    ], { cwd: repoRoot, env: { ...process.env, PYTHONPATH: pythonPath }, encoding: "utf8" });
    const inspected = JSON.parse(manifestJson);
    // The local MCP bridge replaces filesystem-derived IDs and display names before registration.
    return { ...inspected, modelId: "mdl_0123456789abcdef0123456789abcdef", displayName: "GPT-2 inspection fixture" };
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
}

function makeService(options = {}) {
  return new AlterMcpService({
    apiKeys: [{ id: "alice", key: aliceKey }, { id: "bob", key: bobKey }],
    ...options,
  });
}

function modelManifest(modelId = "mdl_0123456789abcdef0123456789abcdef") {
  return {
    schemaVersion: "1.0",
    modelId,
    displayName: "gpt2-small",
    architecture: "gpt2",
    format: "safetensors",
    parameterCount: 2,
    tensorCount: 1,
    totalFileBytes: 128,
    supportedOperations: ["safetensors-inspection", "tensor-statistics", "next-token-evaluation", "mlp-channel-ablation", "weight-masking", "component-importance-scan"],
    fingerprint: "manifest-sha256:test-fingerprint",
    checkpointContent: fixtureCheckpointContent,
    tensors: [{ name: "transformer.h.0.mlp.c_fc.weight", shape: [2], dtype: "F32", elementCount: 2, byteLength: 8, layer: 0, component: "mlp" }],
    limitations: ["Test metadata only."],
    architectureDetails: { modelType: "gpt2", layers: 1, attentionHeads: 1, hiddenSize: 2, mlpSize: 8, vocabularySize: 16, contextLength: 8 },
    estimatedExecutionBytes: 1024,
  };
}

function optimizerManifest(modelId = "mdl_abcdef0123456789abcdef0123456789") {
  const manifest = modelManifest(modelId);
  return {
    ...manifest,
    supportedOperations: [...manifest.supportedOperations, "activation-scaling", "autonomous-optimization"],
  };
}

function statsResult() {
  return {
    tensor: "transformer.h.0.mlp.c_fc.weight",
    dtype: "F32",
    shape: [2],
    elementCount: 2,
    sampledElementCount: 2,
    finiteElementCount: 2,
    minimum: -1,
    maximum: 1,
    mean: 0,
    variance: 1,
    standardDeviation: 1,
    l1Norm: 2,
    l2Norm: Math.sqrt(2),
    maxAbsoluteValue: 1,
    zeroCount: 0,
    zeroFraction: 0,
    nonFiniteCount: 0,
    overflowedStatistics: [],
    sampling: { method: "deterministic-stride", seed: 0, approximate: false, stride: 1, offset: 0 },
  };
}

function optimizationBudget(overrides = {}) {
  return {
    maxModelBytes: 10 * 1024 ** 3,
    maxCpuBytes: 8 * 1024 ** 3,
    maxGpuBytes: 0,
    maxContextTokens: 1024,
    maxBatchSize: 1,
    maxCandidateComponents: 8,
    maxEvaluationExamples: 8,
    maxForwardPasses: 96,
    maxOperationMs: 120_000,
    maxConcurrentExperiments: 1,
    ...overrides,
  };
}

function optimizationRequest(modelId = "mdl_0123456789abcdef0123456789abcdef", overrides = {}) {
  const developmentEvaluation = {
    metric: "target-token-probability",
    examples: [{ inputText: "The answer is", targetText: " yes" }],
  };
  const heldOutEvaluation = {
    metric: "target-token-probability",
    examples: [
      { inputText: "The other answer is", targetText: " no" },
      { inputText: "The final answer is", targetText: " maybe" },
    ],
  };
  const regressionEvaluation = {
    metric: "target-token-probability",
    examples: [{ inputText: "The unrelated capability is", targetText: " fine" }],
  };
  return {
    modelId,
    objective: { metric: "target-token-probability", direction: "maximize", minimumHeldOutImprovement: 0 },
    development: {
      evaluation: developmentEvaluation,
      dataset: { datasetId: "fixture", revision: "v1", split: "development", source: "user-supplied", examplesSha256: "a".repeat(64) },
    },
    developmentRegressionSets: [],
    heldOut: {
      evaluation: heldOutEvaluation,
      dataset: { datasetId: "fixture", revision: "v1", split: "held-out", source: "user-supplied", examplesSha256: "b".repeat(64) },
    },
    heldOutRegressionSets: [{
      name: "unrelated-capability",
      evaluation: {
        evaluation: regressionEvaluation,
        dataset: { datasetId: "fixture", revision: "v1", split: "held-out-regression", source: "user-supplied", examplesSha256: "c".repeat(64) },
      },
      direction: "maximize",
      maxWorsening: 0.2,
    }],
    searchSpace: { interventionKinds: ["activation-scaling"], layers: [0], maxCandidates: 1, activationScales: [0.5] },
    maxIterations: 1,
    statisticalTest: { alpha: 0.05, seed: 7, resamples: 128 },
    resourceBudget: optimizationBudget(),
    ...overrides,
  };
}

function optimizationResult(request, optimizationId, status) {
  const candidate = { kind: "activation-scaling", layer: 0, component: "mlp", scale: 0.5 };
  const developmentImprovement = status === "no-candidate" ? 0 : 0.1;
  const development = {
    baseline: { metric: request.objective.metric, value: 0.4, exampleCount: request.development.evaluation.examples.length },
    modified: { metric: request.objective.metric, value: status === "no-candidate" ? 0.4 : 0.5, exampleCount: request.development.evaluation.examples.length },
    orientedImprovement: developmentImprovement,
    exampleCount: request.development.evaluation.examples.length,
  };
  const developmentRankings = [{
    iteration: 1,
    candidateId: "cand-1",
    candidate,
    development,
    developmentRegressionChecks: [],
    rank: 1,
    selected: status !== "no-candidate",
    decisionReasonCode: status === "no-candidate" ? "non-positive-development-improvement" : "selected-for-next-iteration",
  }];
  const iterations = status === "no-candidate" ? [] : [{
    iteration: 1,
    candidateId: "cand-1",
    candidate,
    development,
    developmentRegressionChecks: [],
    decision: "accepted",
    rejectionReason: null,
    selected: true,
  }];
  const statistical = status === "no-candidate"
    ? { status: "unverified", method: "paired-sign-flip-permutation+paired-bootstrap-percentile", alpha: 0.05, seed: 7, resamples: 128, sampleCount: 0, pValue: null, oneSidedLowerConfidenceBound: null, assumptions: ["No held-out gate was run."] }
    : status === "accepted"
      ? { status: "supported", method: "paired-sign-flip-permutation+paired-bootstrap-percentile", alpha: 0.05, seed: 7, resamples: 128, sampleCount: 2, pValue: 0.01, oneSidedLowerConfidenceBound: 0.05, assumptions: ["Fixture contract." ] }
      : { status: "not-supported", method: "paired-sign-flip-permutation+paired-bootstrap-percentile", alpha: 0.05, seed: 7, resamples: 128, sampleCount: 2, pValue: 0.5, oneSidedLowerConfidenceBound: -0.05, assumptions: ["Fixture contract."] };
  return {
    schemaVersion: "1.0",
    operation: "autonomous-optimization",
    optimizationId,
    modelId: request.modelId,
    sourceCheckpoint: fixtureCheckpointContent,
    backend: "pytorch-cpu",
    status,
    objective: request.objective,
    iterations,
    developmentRankings,
    candidateRejections: [],
    proposedInterventions: status === "no-candidate" ? [] : [candidate],
    acceptedInterventions: status === "accepted" ? [candidate] : [],
    datasetProvenance: {
      development: request.development.dataset,
      developmentRegressionSets: [],
      heldOut: request.heldOut.dataset,
      heldOutRegressionSets: request.heldOutRegressionSets.map((set) => ({ name: set.name, dataset: set.evaluation.dataset })),
    },
    heldOut: status === "no-candidate" ? null : {
      baseline: { metric: request.objective.metric, value: 0.4, exampleCount: request.heldOut.evaluation.examples.length },
      modified: { metric: request.objective.metric, value: status === "accepted" ? 0.5 : 0.39, exampleCount: request.heldOut.evaluation.examples.length },
      pairedImprovements: status === "accepted" ? [0.1, 0.1] : [-0.01, -0.02],
      orientedImprovement: status === "accepted" ? 0.1 : -0.01,
      minimumHeldOutImprovement: request.objective.minimumHeldOutImprovement,
      objectivePassed: status === "accepted",
      statistics: {
        method: statistical.method,
        alpha: statistical.alpha,
        seed: statistical.seed,
        resamples: statistical.resamples,
        sampleCount: request.heldOut.evaluation.examples.length,
        pValue: statistical.pValue,
        oneSidedLowerConfidenceBound: statistical.oneSidedLowerConfidenceBound,
      },
    },
    heldOutRegressionSets: status === "no-candidate" ? [] : request.heldOutRegressionSets.map((set) => ({
      name: set.name,
      baseline: { metric: set.evaluation.evaluation.metric, value: 0.6, exampleCount: set.evaluation.evaluation.examples.length },
      modified: { metric: set.evaluation.evaluation.metric, value: 0.59, exampleCount: set.evaluation.evaluation.examples.length },
      orientedWorsening: 0.01,
      maxWorsening: set.maxWorsening,
      passed: true,
    })),
    statisticalSupport: statistical,
    checkpointMutation: { occurred: false, originalPreserved: true, artifactKind: "runtime-intervention-config" },
    resourceUsage: { forwardPasses: 4, modelLoads: 2, elapsedMs: 10 },
    warnings: [],
    limitations: [],
  };
}

function checkpointExportReceipt(request, optimizationRequestValue, optimization, context) {
  const outputCheckpoint = {
    algorithm: "sha256",
    files: [{ file: "model.safetensors", sizeBytes: 8, sha256: "c".repeat(64) }],
    sha256: "d".repeat(64),
  };
  const heldOut = optimization.heldOut;
  const modification = {
    modificationId: "mod-1",
    sequence: 1,
    parentCheckpointSha256: optimization.sourceCheckpoint.sha256,
    resultCheckpointSha256: outputCheckpoint.sha256,
    method: { kind: "gpt2-exact-weight-transform", configuration: optimization.acceptedInterventions[0] },
    evaluation: {
      scope: "held-out",
      objective: {
        metric: optimization.objective.metric,
        direction: optimization.objective.direction,
        baseline: heldOut.baseline,
        modified: heldOut.modified,
        orientedImprovement: heldOut.orientedImprovement,
        minimumImprovement: heldOut.minimumHeldOutImprovement,
        passed: heldOut.objectivePassed,
      },
      regressionSets: optimization.heldOutRegressionSets.map((set, index) => ({
        name: set.name,
        metric: set.baseline.metric,
        direction: optimizationRequestValue.heldOutRegressionSets[index].direction,
        baseline: set.baseline,
        modified: set.modified,
        orientedWorsening: set.orientedWorsening,
        maxWorsening: set.maxWorsening,
        passed: set.passed,
      })),
    },
    decision: { status: "accepted", reason: "Held-out improvement and regression limits passed." },
    reproducibility: {
      optimizationId: request.optimizationId,
      requestSha256: context.requestSha256,
      resultSha256: context.resultSha256,
    },
    reversal: { strategy: "replay-from-source", sourceCheckpointSha256: optimization.sourceCheckpoint.sha256 },
  };
  return {
    schemaVersion: "1.0",
    exportId: request.exportId,
    modelId: request.modelId,
    optimizationId: request.optimizationId,
    sourceCheckpointSha256: optimization.sourceCheckpoint.sha256,
    outputCheckpoint,
    executionVerified: true,
    maxAbsLogitDifference: 0,
    absoluteTolerance: 1e-6,
    history: {
      schemaVersion: "1.0",
      historyId: "history-1",
      modelId: request.modelId,
      sourceCheckpoint: optimization.sourceCheckpoint,
      currentCheckpoint: outputCheckpoint,
      modifications: [modification],
    },
  };
}

test("API keys authenticate by identity and session tokens are scoped and expiring", () => {
  let now = Date.parse("2026-12-18T01:00:00.000Z");
  const service = makeService({ now: () => now, limits: { sessionIdleMs: 1_000 } });
  assert.equal(service.authenticateApiKey(aliceKey), "alice");
  assert.equal(service.authenticateApiKey("wrong-key"), undefined);

  const created = service.createSession("alice");
  assert.equal(created.session.allowedOperations.length, 5);
  assert.equal("bridgeToken" in created.session, false);
  assert.equal(service.listSessions("alice").length, 1);
  assert.equal(service.listSessions("bob").length, 0);
  assert.throws(() => service.getSession("bob", created.session.sessionId), AlterMcpError);
  assert.throws(() => service.bridgeHeartbeat("wrong-token", created.session.sessionId), (error) => error.code === "AUTHENTICATION_FAILED");

  now += 1_001;
  assert.throws(() => service.bridgeHeartbeat(created.bridgeToken, created.session.sessionId), (error) => error.code === "SESSION_EXPIRED");
  assert.equal(service.listSessions("alice").length, 0);
});

test("closed sessions release retained state and capacity immediately", () => {
  const service = makeService({ limits: { maxSessions: 1, maxSessionsPerPrincipal: 1 } });
  for (let index = 0; index < 20; index += 1) {
    const created = service.createSession("alice");
    service.closeSession("alice", created.session.sessionId);
    assert.equal(service.listSessions("alice").length, 0);
  }
  assert.equal(service.createSession("alice").session.sessionId.length, 36);
});

test("model registration rejects file paths and only exposes bounded tensor metadata", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());

  const info = service.getModelInfo("alice", created.session.sessionId, "mdl_0123456789abcdef0123456789abcdef");
  assert.equal(info.modelId, "mdl_0123456789abcdef0123456789abcdef");
  assert.equal(JSON.stringify(info).includes("C:\\Users"), false);
  assert.deepEqual(service.listTensors("alice", created.session.sessionId, info.modelId, 0, 1).tensors[0].shape, [2]);
  assert.throws(() => service.listTensors("alice", created.session.sessionId, info.modelId, 0, 201), (error) => error.code === "INVALID_REQUEST");
  assert.throws(() => service.registerBridgeModel(created.bridgeToken, created.session.sessionId, { ...modelManifest("mdl_9876543210abcdef0123456789abcdef"), displayName: "C:\\private\\model" }), (error) => error.code === "INVALID_REQUEST");
  assert.throws(() => service.getModelInfo("alice", created.session.sessionId, "C:\\private\\model"), (error) => error.code === "INVALID_REQUEST");
});

test("a real inspected GPT-2 manifest advertises and accepts weight-masking", () => {
  const service = makeService();
  const created = service.createSession("alice");
  const manifest = inspectedGpt2Manifest();
  assert.ok(manifest.supportedOperations.includes("weight-masking"));
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, manifest);
  assert.ok(service.getCapabilities("alice")[0].interventionKinds.includes("weight-masking"));

  const draft = service.createExperiment("alice", created.session.sessionId, {
    modelId: manifest.modelId,
    backend: "pytorch-cpu",
    evaluation: { metric: "target-token-probability", examples: [{ inputText: "hello", targetText: " yes" }] },
    interventions: [{ kind: "weight-masking", tensorName: "transformer.h.0.mlp.c_fc.weight", flatIndex: 1 }],
    resourceBudget: {
      maxModelBytes: 10 * 1024 ** 3,
      maxCpuBytes: 8 * 1024 ** 3,
      maxGpuBytes: 0,
      maxContextTokens: 1024,
      maxBatchSize: 1,
      maxCandidateComponents: 32,
      maxEvaluationExamples: 8,
      maxForwardPasses: 96,
      maxOperationMs: 120_000,
      maxConcurrentExperiments: 1,
    },
  });
  assert.equal(draft.status, "created");
});

test("optimizer queue requires the explicit manifest capability and enforces CPU and forward-pass limits", () => {
  const service = makeService();
  const created = service.createSession("alice");
  const unsupportedId = "mdl_0123456789abcdef0123456789abcdef";
  const supportedId = "mdl_abcdef0123456789abcdef0123456789";
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest(unsupportedId));
  assert.throws(
    () => service.queueOptimization("alice", created.session.sessionId, optimizationRequest(unsupportedId)),
    (error) => error.code === "OPERATION_UNSUPPORTED",
  );

  const manifest = optimizerManifest(supportedId);
  assert.ok(manifest.supportedOperations.includes("autonomous-optimization"));
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, manifest);
  assert.throws(
    () => service.queueOptimization("alice", created.session.sessionId, optimizationRequest(supportedId, { resourceBudget: optimizationBudget({ maxGpuBytes: 1 }) })),
    (error) => error.code === "INVALID_REQUEST",
  );
  assert.throws(
    () => service.queueOptimization("alice", created.session.sessionId, optimizationRequest(supportedId, { resourceBudget: optimizationBudget({ maxForwardPasses: 7 }) })),
    (error) => error.code === "MEMORY_BUDGET_EXCEEDED" && error.details.requested === 8,
  );
  assert.throws(
    () => service.queueOptimization("alice", created.session.sessionId, optimizationRequest(supportedId, { resourceBudget: optimizationBudget({ maxEvaluationExamples: 3 }) })),
    (error) => error.code === "MEMORY_BUDGET_EXCEEDED" && error.details.requested === 4,
  );

  const queued = service.queueOptimization("alice", created.session.sessionId, optimizationRequest(supportedId));
  assert.equal(queued.status, "queued");
  assert.equal(queued.operation, "optimize_model");
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const job = service.nextJob(bridgeSession);
  assert.equal(job.operation, "optimize_model");
  assert.equal(job.request.resourceBudget.maxGpuBytes, 0);
  assert.equal(job.request.optimizationId, queued.experimentId);
  assert.equal(job.request.modelId, supportedId);
});

test("optimizer completion preserves request identity, datasets, regressions, and the accepted/rejected/no-candidate outcomes", () => {
  const service = makeService();
  const created = service.createSession("alice");
  const modelId = "mdl_abcdef0123456789abcdef0123456789";
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, optimizerManifest(modelId));
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);

  for (const status of ["accepted", "rejected", "no-candidate"]) {
    const queued = service.queueOptimization("alice", created.session.sessionId, optimizationRequest(modelId));
    const job = service.nextJob(bridgeSession);
    const result = optimizationResult(job.request, queued.experimentId, status);
    const validation = validateOptimizationResult(result);
    assert.equal(validation.valid, true, JSON.stringify(validation.errors));
    const wrongDataset = structuredClone(result);
    wrongDataset.datasetProvenance.development.examplesSha256 = "f".repeat(64);
    assert.throws(
      () => service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "optimization", result: wrongDataset } }),
      (error) => error.code === "INVALID_REQUEST",
    );
    const wrongIdentity = structuredClone(result);
    wrongIdentity.optimizationId = "another-optimization";
    assert.throws(
      () => service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "optimization", result: wrongIdentity } }),
      (error) => error.code === "INVALID_REQUEST",
    );
    if (status !== "no-candidate") {
      const wrongStatisticalRequest = structuredClone(result);
      wrongStatisticalRequest.statisticalSupport.alpha = 0.025;
      wrongStatisticalRequest.heldOut.statistics.alpha = 0.025;
      assert.throws(
        () => service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "optimization", result: wrongStatisticalRequest } }),
        (error) => error.code === "INVALID_REQUEST",
      );
    }
    const completed = service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "optimization", result } });
    assert.equal(completed.status, "completed");
    const retrieved = service.getExperimentResult("alice", created.session.sessionId, queued.experimentId);
    assert.equal(retrieved.output.kind, "optimization");
    assert.equal(retrieved.output.result.status, status);
    assert.deepEqual(retrieved.output.result.datasetProvenance.development, job.request.development.dataset);
    assert.deepEqual(retrieved.output.result.datasetProvenance.heldOut, job.request.heldOut.dataset);
    assert.deepEqual(retrieved.output.result.checkpointMutation, { occurred: false, originalPreserved: true, artifactKind: "runtime-intervention-config" });
    if (status === "no-candidate") {
      assert.equal(retrieved.output.result.heldOut, null);
      assert.equal(retrieved.output.result.statisticalSupport.status, "unverified");
      assert.equal(retrieved.output.result.statisticalSupport.pValue, null);
      assert.equal(retrieved.output.result.statisticalSupport.oneSidedLowerConfidenceBound, null);
    }
  }
});

test("checkpoint export accepts only an in-session accepted optimizer result bound to the registered source", () => {
  const service = makeService();
  const created = service.createSession("alice");
  const modelId = "mdl_abcdef0123456789abcdef0123456789";
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, optimizerManifest(modelId));
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const queued = service.queueOptimization("alice", created.session.sessionId, optimizationRequest(modelId));
  const optimizationJob = service.nextJob(bridgeSession);
  const optimization = optimizationResult(optimizationJob.request, queued.experimentId, "accepted");
  assert.equal(service.completeBridgeJob(bridgeSession, optimizationJob.jobId, { output: { kind: "optimization", result: optimization } }).status, "completed");

  assert.throws(
    () => service.queueCheckpointExport("alice", created.session.sessionId, {
      modelId,
      optimizationId: queued.experimentId,
      expectedSourceCheckpointSha256: "e".repeat(64),
      destinationName: "optimized-model",
    }),
    (error) => error.code === "MODEL_INVALID",
  );
  for (const destinationName of ["../outside", "/tmp/outside", "C:\\outside", "..", "CON"]) {
    assert.throws(
      () => service.queueCheckpointExport("alice", created.session.sessionId, {
        modelId,
        optimizationId: queued.experimentId,
        expectedSourceCheckpointSha256: fixtureCheckpointContent.sha256,
        destinationName,
      }),
      (error) => error.code === "INVALID_REQUEST",
    );
  }

  const rejectedQueued = service.queueOptimization("alice", created.session.sessionId, optimizationRequest(modelId));
  const rejectedJob = service.nextJob(bridgeSession);
  const rejected = optimizationResult(rejectedJob.request, rejectedQueued.experimentId, "rejected");
  assert.equal(service.completeBridgeJob(bridgeSession, rejectedJob.jobId, { output: { kind: "optimization", result: rejected } }).status, "completed");
  assert.throws(
    () => service.queueCheckpointExport("alice", created.session.sessionId, {
      modelId,
      optimizationId: rejectedQueued.experimentId,
      expectedSourceCheckpointSha256: fixtureCheckpointContent.sha256,
      destinationName: "rejected-model",
    }),
    (error) => error.code === "OPERATION_UNSUPPORTED",
  );

  const otherSession = service.createSession("alice");
  service.registerBridgeModel(otherSession.bridgeToken, otherSession.session.sessionId, optimizerManifest(modelId));
  assert.throws(
    () => service.queueCheckpointExport("alice", otherSession.session.sessionId, {
      modelId,
      optimizationId: queued.experimentId,
      expectedSourceCheckpointSha256: fixtureCheckpointContent.sha256,
      destinationName: "foreign-optimization",
    }),
    (error) => error.code === "AUTHORIZATION_FAILED",
  );
});

test("checkpoint export bridge receives only confined source JSON and returns hash-bound history", () => {
  const service = makeService();
  const created = service.createSession("alice");
  const modelId = "mdl_abcdef0123456789abcdef0123456789";
  const nativeModelId = "mdl_13579bdf2468ace013579bdf2468ace0";
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, { ...optimizerManifest(modelId), nativeModelId });
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const queued = service.queueOptimization("alice", created.session.sessionId, optimizationRequest(modelId));
  const optimizationJob = service.nextJob(bridgeSession);
  const optimization = optimizationResult(optimizationJob.request, queued.experimentId, "accepted");
  assert.equal(service.completeBridgeJob(bridgeSession, optimizationJob.jobId, { output: { kind: "optimization", result: optimization } }).status, "completed");

  const queuedExport = service.queueCheckpointExport("alice", created.session.sessionId, {
    modelId,
    optimizationId: queued.experimentId,
    expectedSourceCheckpointSha256: fixtureCheckpointContent.sha256,
    destinationName: "gpt2-optimized-v1",
  });
  assert.equal(queuedExport.operation, "export_checkpoint");
  const exportJob = service.nextBridgeJob(created.bridgeToken, created.session.sessionId);
  assert.equal(exportJob.operation, "export_checkpoint");
  assert.equal(JSON.stringify(exportJob).includes("/Users/"), false, "local source paths must not cross the bridge contract");
  assert.equal(JSON.parse(exportJob.checkpointExportContext.requestJson).modelId, nativeModelId);
  assert.equal(JSON.parse(exportJob.checkpointExportContext.resultJson).modelId, nativeModelId);
  assert.equal(exportJob.checkpointExportContext.requestSha256, createHash("sha256").update(exportJob.checkpointExportContext.requestJson).digest("hex"));
  assert.equal(exportJob.checkpointExportContext.resultSha256, createHash("sha256").update(exportJob.checkpointExportContext.resultJson).digest("hex"));
  const receipt = checkpointExportReceipt(exportJob.request, JSON.parse(exportJob.checkpointExportContext.requestJson), optimization, exportJob.checkpointExportContext);
  const wrongHash = structuredClone(receipt);
  wrongHash.history.modifications[0].reproducibility.resultSha256 = "f".repeat(64);
  assert.throws(
    () => service.completeBridgeJob(bridgeSession, exportJob.jobId, { output: { kind: "checkpoint-export", result: wrongHash } }),
    (error) => error.code === "INVALID_REQUEST",
  );
  const completed = service.completeBridgeJob(bridgeSession, exportJob.jobId, { output: { kind: "checkpoint-export", result: receipt } });
  assert.equal(completed.status, "completed");
  const retrieved = service.getExperimentResult("alice", created.session.sessionId, queuedExport.experimentId);
  assert.equal(retrieved.output.kind, "checkpoint-export");
  assert.equal(retrieved.output.result.history.currentCheckpoint.sha256, "d".repeat(64));
  assert.equal(JSON.stringify(retrieved).includes("/Users/"), false);
});

test("checkpoint export bridge path always stays under the app-owned export root", async () => {
  const home = mkdtempSync(join(tmpdir(), "alter-mcp-export-home-"));
  const sessionId = "11111111-1111-4111-8111-111111111111";
  const expectedRoot = join(home, ".alter", "exports");
  try {
    const destination = await ensureCheckpointExportTarget(sessionId, "checkpoint-one", home);
    assert.equal(destination, checkpointExportDestination(sessionId, "checkpoint-one", expectedRoot));
    assert.equal(destination.startsWith(`${expectedRoot}${process.platform === "win32" ? "\\" : "/"}`), true);
    mkdirSync(destination);
    await assert.rejects(() => ensureCheckpointExportTarget(sessionId, "checkpoint-one", home), /already exists/);
    for (const name of ["../outside", "/tmp/outside", "C:\\outside", "..", "CON"]) {
      assert.throws(() => checkpointExportDestination(sessionId, name, expectedRoot), /safe basename/);
    }
    const job = {
      sessionId,
      operation: "export_checkpoint",
      request: {
        schemaVersion: "1.0",
        exportId: "22222222-2222-4222-8222-222222222222",
        modelId: "mdl_0123456789abcdef0123456789abcdef",
        optimizationId: "33333333-3333-4333-8333-333333333333",
        expectedSourceCheckpointSha256: "b".repeat(64),
        destinationName: "checkpoint-two",
      },
      checkpointExportContext: { requestJson: "{}", resultJson: "{}", requestSha256: "a".repeat(64), resultSha256: "b".repeat(64) },
    };
    const args = operationArgs(job, "/local/model", "/tmp/work", expectedRoot);
    assert.equal(args[0], "experiment");
    assert.equal(args[1], "export-checkpoint");
    assert.equal(args[args.indexOf("--destination") + 1], checkpointExportDestination(sessionId, "checkpoint-two", expectedRoot));
    assert.equal(args[args.indexOf("--export-id") + 1], job.request.exportId);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("tensor statistics are queued, validated, retrievable, and replay is rejected", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const queued = service.queueTensorStats("alice", created.session.sessionId, "mdl_0123456789abcdef0123456789abcdef", "transformer.h.0.mlp.c_fc.weight", 100);
  assert.equal(queued.status, "queued");

  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const job = service.nextJob(bridgeSession);
  assert.equal(job?.status, "running");
  assert.equal(job?.operation, "get_tensor_stats");
  const completed = service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "tensor-stats", stats: statsResult() } });
  assert.equal(completed.status, "completed");
  assert.deepEqual(service.getExperimentResult("alice", created.session.sessionId, queued.experimentId).output, { kind: "tensor-stats", stats: statsResult() });
  assert.throws(() => service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "tensor-stats", stats: statsResult() } }), (error) => error.code === "INVALID_REQUEST");
});

test("tensor statistics accept overflowed and no-finite-value results from the engine", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const enqueue = () => service.queueTensorStats("alice", created.session.sessionId, "mdl_0123456789abcdef0123456789abcdef", "transformer.h.0.mlp.c_fc.weight", 100);

  const overflowQueued = enqueue();
  const overflowJob = service.nextJob(bridgeSession);
  const overflowStats = {
    ...statsResult(),
    minimum: -1e308,
    maximum: 1e308,
    mean: 0,
    variance: null,
    standardDeviation: null,
    l1Norm: null,
    l2Norm: null,
    maxAbsoluteValue: 1e308,
    overflowedStatistics: ["variance", "standardDeviation", "l1Norm", "l2Norm"],
  };
  assert.equal(service.completeBridgeJob(bridgeSession, overflowJob.jobId, { output: { kind: "tensor-stats", stats: overflowStats } }).status, "completed");
  assert.deepEqual(service.getExperimentResult("alice", created.session.sessionId, overflowQueued.experimentId).output.stats.overflowedStatistics, overflowStats.overflowedStatistics);

  const emptyQueued = enqueue();
  const emptyJob = service.nextJob(bridgeSession);
  const emptyStats = {
    tensor: "transformer.h.0.mlp.c_fc.weight", dtype: "F32", shape: [2], elementCount: 2, sampledElementCount: 2, finiteElementCount: 0,
    minimum: null, maximum: null, mean: null, variance: null, standardDeviation: null, l1Norm: null, l2Norm: null, maxAbsoluteValue: null,
    zeroCount: 0, zeroFraction: null, nonFiniteCount: 2, overflowedStatistics: [],
    sampling: { method: "deterministic-stride", seed: 0, approximate: false, stride: 1, offset: 0 },
  };
  assert.equal(service.completeBridgeJob(bridgeSession, emptyJob.jobId, { output: { kind: "tensor-stats", stats: emptyStats } }).status, "completed");
  const result = service.getExperimentResult("alice", created.session.sessionId, emptyQueued.experimentId);
  assert.equal(result.output.stats.finiteElementCount, 0);
  assert.equal(result.output.stats.mean, null);
});

test("component scans accept signed effect deltas and preserve actual candidate metrics", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const resourceBudget = {
    maxModelBytes: 10 * 1024 ** 3,
    maxCpuBytes: 8 * 1024 ** 3,
    maxGpuBytes: 0,
    maxContextTokens: 1024,
    maxBatchSize: 1,
    maxCandidateComponents: 32,
    maxEvaluationExamples: 8,
    maxForwardPasses: 96,
    maxOperationMs: 120_000,
    maxConcurrentExperiments: 1,
  };
  const queued = service.queueScan("alice", created.session.sessionId, {
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    evaluation: { metric: "logit-difference", negativeTokenText: " no", examples: [{ inputText: "test", targetText: " yes" }] },
    component: "mlp-channel",
    maxCandidates: 1,
    resourceBudget,
  });
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const job = service.nextJob(bridgeSession);
  assert.equal(job?.operation, "scan_components");
  const completed = service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "component-scan", result: {
    schemaVersion: "1.0",
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    metric: "logit-difference",
    status: "completed",
    baselineMetric: -0.5,
    candidateCount: 1,
    forwardPasses: 2,
    rankedCandidates: [{
      candidateId: "mlp-channel-ablation/layer=0/neuron=0",
      intervention: { kind: "mlp-channel-ablation", layer: 0, neuron: 0 },
      baselineMetric: -0.5,
      modifiedMetric: -0.75,
      absoluteChange: -0.25,
      relativeChange: -0.5,
      numberOfExamples: 1,
      executionTimeMs: 12,
    metrics: {
      baselineMean: -0.5,
      modifiedMean: -0.75,
      deltaMean: -0.25,
      meanAbsoluteDelta: 0.25,
      meanProbabilityDelta: -0.1,
      meanAbsoluteProbabilityDelta: 0.1,
      relativeChange: -0.5,
    },
    }],
    warnings: [],
    limitations: ["Bounded scan result."],
    elapsedMs: 12,
  } } });
  assert.equal(completed.status, "completed");
  const result = service.getExperimentResult("alice", created.session.sessionId, queued.experimentId);
  assert.equal(result.output.kind, "component-scan");
  assert.equal(result.output.result.rankedCandidates[0].absoluteChange, -0.25);
});

test("component scan completion rejects fabricated candidate aggregates and deltas", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  service.queueScan("alice", created.session.sessionId, {
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    evaluation: { metric: "logit-difference", negativeTokenText: " no", examples: [{ inputText: "test", targetText: " yes" }] },
    component: "mlp-channel",
    maxCandidates: 1,
    resourceBudget: {
      maxModelBytes: 10 * 1024 ** 3,
      maxCpuBytes: 8 * 1024 ** 3,
      maxGpuBytes: 0,
      maxContextTokens: 1024,
      maxBatchSize: 1,
      maxCandidateComponents: 32,
      maxEvaluationExamples: 8,
      maxForwardPasses: 96,
      maxOperationMs: 120_000,
      maxConcurrentExperiments: 1,
    },
  });
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const job = service.nextJob(bridgeSession);
  const result = {
    schemaVersion: "1.0",
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    metric: "logit-difference",
    status: "completed",
    baselineMetric: -0.5,
    candidateCount: 1,
    forwardPasses: 2,
    rankedCandidates: [{
      candidateId: "mlp-channel-ablation/layer=0/neuron=0",
      intervention: { kind: "mlp-channel-ablation", layer: 0, neuron: 0 },
      baselineMetric: -0.5,
      modifiedMetric: -0.75,
      absoluteChange: -0.25,
      relativeChange: -0.5,
      numberOfExamples: 1,
      executionTimeMs: 12,
      metrics: {
        baselineMean: -0.5,
        modifiedMean: -0.75,
        deltaMean: -0.25,
        meanAbsoluteDelta: 0.25,
        meanProbabilityDelta: -0.1,
        meanAbsoluteProbabilityDelta: 0.1,
        relativeChange: -0.5,
      },
    }],
    warnings: [],
    limitations: ["Bounded scan result."],
    elapsedMs: 12,
  };
  const mutations = [
    (candidate) => { candidate.baselineMetric = -0.4; },
    (candidate) => { candidate.absoluteChange = 0.25; },
    (candidate) => { candidate.relativeChange = 0.5; },
    (candidate) => { candidate.metrics.deltaMean = 0.25; },
    (candidate) => { candidate.metrics.baselineMean = -0.4; },
    (candidate) => { candidate.metrics.meanAbsoluteDelta = 0.1; },
    (candidate) => { candidate.metrics.meanProbabilityDelta = 0.5; },
    (candidate) => { candidate.intervention.neuron = "invalid"; },
    (candidate) => { delete candidate.intervention.neuron; },
    (candidate) => { candidate.intervention.unknown = 1; },
    (candidate) => { candidate.candidateId = "different-candidate"; },
    (candidate) => { candidate.intervention.neuron = 8; },
    (candidate) => { candidate.intervention.layer = 1; },
    (candidate) => { delete candidate.metrics.meanProbabilityDelta; },
  ];
  for (const mutate of mutations) {
    const malformed = structuredClone(result);
    mutate(malformed.rankedCandidates[0]);
    assert.throws(() => service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "component-scan", result: malformed } }), (error) => error.code === "INVALID_REQUEST");
  }
});

test("component scans accept a zero baseline without relative-change values", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const queued = service.queueScan("alice", created.session.sessionId, {
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    evaluation: { metric: "logit-difference", negativeTokenText: " no", examples: [{ inputText: "test", targetText: " yes" }] },
    component: "mlp-channel",
    maxCandidates: 1,
    resourceBudget: {
      maxModelBytes: 10 * 1024 ** 3,
      maxCpuBytes: 8 * 1024 ** 3,
      maxGpuBytes: 0,
      maxContextTokens: 1024,
      maxBatchSize: 1,
      maxCandidateComponents: 32,
      maxEvaluationExamples: 8,
      maxForwardPasses: 96,
      maxOperationMs: 120_000,
      maxConcurrentExperiments: 1,
    },
  });
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const job = service.nextJob(bridgeSession);
  const result = {
    schemaVersion: "1.0",
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    metric: "logit-difference",
    status: "completed",
    baselineMetric: 0,
    candidateCount: 1,
    forwardPasses: 2,
    rankedCandidates: [{
      candidateId: "mlp-channel-ablation/layer=0/neuron=0",
      intervention: { kind: "mlp-channel-ablation", layer: 0, neuron: 0 },
      baselineMetric: 0,
      modifiedMetric: 5e-13,
      absoluteChange: 5e-13,
      relativeChange: null,
      numberOfExamples: 1,
      executionTimeMs: 12,
      metrics: {
        baselineMean: 0,
        modifiedMean: 5e-13,
        deltaMean: 5e-13,
        meanAbsoluteDelta: 5e-13,
        meanProbabilityDelta: 0.1,
        meanAbsoluteProbabilityDelta: 0.1,
      },
    }],
    warnings: [],
    limitations: ["Bounded scan result."],
    elapsedMs: 12,
  };
  const fabricatedRelative = structuredClone(result);
  fabricatedRelative.rankedCandidates[0].metrics.relativeChange = 0;
  assert.throws(() => service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "component-scan", result: fabricatedRelative } }), (error) => error.code === "INVALID_REQUEST");
  assert.equal(service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "component-scan", result } }).status, "completed");
  assert.equal(service.getExperimentResult("alice", created.session.sessionId, queued.experimentId).output.result.rankedCandidates[0].relativeChange, null);
});

test("component scan completion rejects a metric different from the queued objective", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const queued = service.queueScan("alice", created.session.sessionId, {
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    evaluation: { metric: "logit-difference", negativeTokenText: " no", examples: [{ inputText: "test", targetText: " yes" }] },
    component: "mlp-channel",
    maxCandidates: 1,
    resourceBudget: {
      maxModelBytes: 10 * 1024 ** 3,
      maxCpuBytes: 8 * 1024 ** 3,
      maxGpuBytes: 0,
      maxContextTokens: 1024,
      maxBatchSize: 1,
      maxCandidateComponents: 32,
      maxEvaluationExamples: 8,
      maxForwardPasses: 96,
      maxOperationMs: 120_000,
      maxConcurrentExperiments: 1,
    },
  });
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const job = service.nextJob(bridgeSession);
  assert.equal(job.operation, "scan_components");

  assert.throws(() => service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "component-scan", result: {
    schemaVersion: "1.0",
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    metric: "target-token-probability",
    status: "completed",
    baselineMetric: 0.5,
    candidateCount: 1,
    forwardPasses: 2,
    rankedCandidates: [{
      candidateId: "mlp-layer-0-channel-0",
      intervention: { kind: "mlp-channel-ablation", layer: 0, neuron: 0 },
      baselineMetric: 0.5,
      modifiedMetric: 0.4,
      absoluteChange: -0.1,
      relativeChange: -0.2,
      numberOfExamples: 1,
      executionTimeMs: 12,
      metrics: { deltaMean: -0.1 },
    }],
    warnings: [],
    limitations: [],
    elapsedMs: 12,
  } } }), (error) => error.code === "INVALID_REQUEST");
  assert.equal(service.getBridgeJobStatus(bridgeSession, job.jobId).status, "running");
  assert.throws(() => service.getExperimentResult("alice", created.session.sessionId, queued.experimentId), (error) => error.code === "INVALID_REQUEST");
});

test("experiment completion rejects an artifact metric that differs from its queued spec", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const modelId = "mdl_0123456789abcdef0123456789abcdef";
  const resourceBudget = {
    maxModelBytes: 10 * 1024 ** 3,
    maxCpuBytes: 8 * 1024 ** 3,
    maxGpuBytes: 0,
    maxContextTokens: 1024,
    maxBatchSize: 1,
    maxCandidateComponents: 32,
    maxEvaluationExamples: 8,
    maxForwardPasses: 96,
    maxOperationMs: 120_000,
    maxConcurrentExperiments: 1,
  };
  const intervention = { kind: "mlp-channel-ablation", layer: 0, neuron: 0 };
  const draft = service.createExperiment("alice", created.session.sessionId, {
    modelId,
    backend: "pytorch-cpu",
    evaluation: { metric: "logit-difference", negativeTokenText: " no", examples: [{ inputText: "test", targetText: " yes" }] },
    interventions: [intervention],
    resourceBudget,
  });
  service.runExperiment("alice", created.session.sessionId, draft.experimentId);
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const job = service.nextJob(bridgeSession);
  const prediction = (probability) => ({ inputText: "test", targetTokenId: 1, probability, topTokenId: 1 });
  const result = {
    schemaVersion: "1.0",
    experimentId: job.experimentId,
    status: "completed",
    baseline: { metric: "target-token-probability", value: 0.5, examples: [prediction(0.5)] },
    modified: { metric: "target-token-probability", value: 0.4, examples: [prediction(0.4)] },
    metrics: { deltaMean: -0.1 },
    evidence: "Target-token probability was measured.",
    warnings: [],
    limitations: [],
    elapsedMs: 10,
  };
  const timestamp = new Date().toISOString();
  const artifact = {
    schemaVersion: "1.0",
    alterVersion: "0.1.0",
    artifactId: `${job.experimentId}.alter`,
    createdAt: timestamp,
    completedAt: timestamp,
    model: { modelId, architecture: "gpt2", fingerprint: "manifest-sha256:test-fingerprint" },
    backend: "pytorch-cpu",
    evaluation: { metric: "target-token-probability", examples: [{ inputText: "test", targetText: " yes" }] },
    interventions: [intervention],
    resourceBudget,
    result,
    resourceUsage: { elapsedMs: 10, forwardPasses: 2 },
    warnings: [],
    limitations: [],
  };

  assert.throws(() => service.completeBridgeJob(bridgeSession, job.jobId, { output: { kind: "experiment", result, artifact } }), (error) => error.code === "INVALID_REQUEST");
  assert.equal(service.getBridgeJobStatus(bridgeSession, job.jobId).status, "running");
});

test("component scan queue rejects invalid metric and negative-token combinations", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const resourceBudget = {
    maxModelBytes: 10 * 1024 ** 3,
    maxCpuBytes: 8 * 1024 ** 3,
    maxGpuBytes: 0,
    maxContextTokens: 1024,
    maxBatchSize: 1,
    maxCandidateComponents: 32,
    maxEvaluationExamples: 8,
    maxForwardPasses: 96,
    maxOperationMs: 120_000,
    maxConcurrentExperiments: 1,
  };
  const request = {
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    component: "mlp-channel",
    maxCandidates: 1,
    resourceBudget,
  };
  assert.throws(() => service.queueScan("alice", created.session.sessionId, {
    ...request,
    evaluation: { metric: "logit-difference", examples: [{ inputText: "test", targetText: " yes" }] },
  }), (error) => error.code === "INVALID_REQUEST");
  assert.throws(() => service.queueScan("alice", created.session.sessionId, {
    ...request,
    evaluation: { metric: "cross-entropy", negativeTokenId: 2, examples: [{ inputText: "test", targetText: " yes" }] },
  }), (error) => error.code === "INVALID_REQUEST");
});

test("queued and running jobs have bounded queues and honest cancellation state", () => {
  const service = makeService({ limits: { maxPendingJobsPerSession: 1 } });
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const first = service.queueTensorStats("alice", created.session.sessionId, "mdl_0123456789abcdef0123456789abcdef", "transformer.h.0.mlp.c_fc.weight", 100);
  assert.throws(() => service.queueTensorStats("alice", created.session.sessionId, "mdl_0123456789abcdef0123456789abcdef", "transformer.h.0.mlp.c_fc.weight", 100), (error) => error.code === "MEMORY_BUDGET_EXCEEDED");

  const cancelled = service.cancelExperiment("alice", created.session.sessionId, first.experimentId);
  assert.equal(cancelled.status, "cancelled");
  assert.equal(service.nextJob(service.authenticateBridge(created.bridgeToken, created.session.sessionId)), undefined);
  assert.throws(() => service.getExperimentResult("alice", created.session.sessionId, first.experimentId), (error) => error.code === "INVALID_REQUEST");

  const runningCandidate = service.queueTensorStats("alice", created.session.sessionId, "mdl_0123456789abcdef0123456789abcdef", "transformer.h.0.mlp.c_fc.weight", 100);
  const bridgeSession = service.authenticateBridge(created.bridgeToken, created.session.sessionId);
  const runningJob = service.nextJob(bridgeSession);
  assert.equal(runningJob.status, "running");
  assert.equal(service.cancelExperiment("alice", created.session.sessionId, runningCandidate.experimentId).cancelRequested, true);
  assert.equal(service.getBridgeJob(bridgeSession, runningJob.jobId).cancelRequested, true);
  assert.equal(service.completeBridgeJob(bridgeSession, runningJob.jobId, { output: { kind: "tensor-stats", stats: statsResult() } }).status, "cancelled");
});

test("running jobs have an aggregate cap across sessions", () => {
  const service = makeService({ limits: { maxRunningJobsTotal: 1 } });
  const first = service.createSession("alice");
  const second = service.createSession("alice");
  service.registerBridgeModel(first.bridgeToken, first.session.sessionId, modelManifest());
  service.registerBridgeModel(second.bridgeToken, second.session.sessionId, modelManifest());
  const firstQueued = service.queueTensorStats("alice", first.session.sessionId, "mdl_0123456789abcdef0123456789abcdef", "transformer.h.0.mlp.c_fc.weight", 100);
  const secondQueued = service.queueTensorStats("alice", second.session.sessionId, "mdl_0123456789abcdef0123456789abcdef", "transformer.h.0.mlp.c_fc.weight", 100);
  const firstBridge = service.authenticateBridge(first.bridgeToken, first.session.sessionId);
  const secondBridge = service.authenticateBridge(second.bridgeToken, second.session.sessionId);

  const running = service.nextJob(firstBridge);
  assert.equal(running.experimentId, firstQueued.experimentId);
  assert.equal(service.nextJob(secondBridge), undefined);
  assert.equal(service.completeBridgeJob(firstBridge, running.jobId, { output: { kind: "tensor-stats", stats: statsResult() } }).status, "completed");
  assert.equal(service.nextJob(secondBridge).experimentId, secondQueued.experimentId);
});

test("bridge progress buffering stays bounded and session expiry requests cancellation", () => {
  const oversized = appendBoundedProgress("", "x".repeat(5000));
  assert.equal(oversized.pending, "");
  const parsed = appendBoundedProgress("", `Experiment progress: 1/2\n${"y".repeat(5000)}\nExperiment progress: 2/2\n`);
  assert.deepEqual(parsed.lines, ["Experiment progress: 1/2", "Experiment progress: 2/2"]);
  assert.equal(parsed.pending, "");
  assert.equal(isExpiredSessionResponse(401, "AUTHENTICATION_FAILED"), true);
  assert.equal(isExpiredSessionResponse(undefined, "SESSION_EXPIRED"), true);
  assert.equal(isExpiredSessionResponse(503, "INTERNAL_ERROR"), false);
});

test("bridge child shutdown waits for close and escalates if graceful termination stalls", async () => {
  const child = new EventEmitter();
  child.exitCode = null;
  child.signalCode = null;
  child.killed = false;
  const signals = [];
  let closeChild;
  const closed = new Promise((resolve) => { closeChild = resolve; });
  child.kill = (signal) => {
    signals.push(signal ?? "SIGTERM");
    child.killed = true;
    if (signal === "SIGKILL") setTimeout(() => { child.signalCode = "SIGKILL"; child.emit("close", null, "SIGKILL"); closeChild(); }, 5);
    return true;
  };

  const stopping = terminateChildAndWait(child, closed, 10);
  await new Promise((resolve) => setTimeout(resolve, 2));
  assert.equal(signals.includes("SIGKILL"), false);
  await stopping;
  assert.deepEqual(signals, ["SIGTERM", "SIGKILL"]);
  assert.equal(child.signalCode, "SIGKILL");
});

test("resource budgets above the service cap are rejected instead of silently clamped", () => {
  const service = makeService();
  const created = service.createSession("alice");
  service.registerBridgeModel(created.bridgeToken, created.session.sessionId, modelManifest());
  const defaultBudget = {
    maxModelBytes: 10 * 1024 ** 3,
    maxCpuBytes: 8 * 1024 ** 3,
    maxGpuBytes: 0,
    maxContextTokens: 1024,
    maxBatchSize: 1,
    maxCandidateComponents: 32,
    maxEvaluationExamples: 8,
    maxForwardPasses: 96,
    maxOperationMs: 120_000,
    maxConcurrentExperiments: 1,
  };
  assert.throws(() => service.createExperiment("alice", created.session.sessionId, {
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    backend: "pytorch-cpu",
    evaluation: { metric: "target-token-probability", examples: [{ inputText: "The answer is", targetText: " yes" }] },
    interventions: [{ kind: "mlp-channel-ablation", layer: 0, neuron: 0 }],
    resourceBudget: { ...defaultBudget, maxCpuBytes: 99 * 1024 ** 3 },
  }), (error) => error.code === "MEMORY_BUDGET_EXCEEDED");
});

test("weight-masking contract maps to bounded native CLI arguments without requiring a layer", () => {
  const intervention = { kind: "weight-masking", tensorName: "transformer.h.0.mlp.c_fc.weight", flatIndex: 3 };
  const request = {
    modelId: "mdl_0123456789abcdef0123456789abcdef",
    interventions: [intervention],
    resourceBudget: {
      maxModelBytes: 10 * 1024 ** 3,
      maxCpuBytes: 8 * 1024 ** 3,
      maxGpuBytes: 0,
      maxContextTokens: 1024,
      maxBatchSize: 1,
      maxCandidateComponents: 32,
      maxEvaluationExamples: 8,
      maxForwardPasses: 96,
      maxOperationMs: 120_000,
      maxConcurrentExperiments: 1,
    },
  };
  const args = operationArgs({ operation: "run_experiment", request }, "C:\\models\\gpt2", "C:\\temp");
  assert.ok(args.includes("--intervention") && args[args.indexOf("--intervention") + 1] === "weight-masking");
  assert.ok(args.includes("--tensor") && args[args.indexOf("--tensor") + 1] === intervention.tensorName);
  assert.ok(args.includes("--flat-index") && args[args.indexOf("--flat-index") + 1] === "3");
  assert.equal(args.includes("--layer"), false);
  assert.equal(args.includes("--mask-value"), false);
  assert.equal(args.includes("--max-gpu-memory"), false);
  assert.equal(args[args.indexOf("--device") + 1], "cpu");

  const customMaskArgs = operationArgs({ operation: "run_experiment", request: { ...request, interventions: [{ ...intervention, maskValue: -2.5 }] } }, "C:\\models\\gpt2", "C:\\temp");
  assert.ok(customMaskArgs.includes("--mask-value") && customMaskArgs[customMaskArgs.indexOf("--mask-value") + 1] === "-2.5");

  const scanArgs = operationArgs({
    operation: "scan_components",
    request: { component: "mlp-channel", maxCandidates: 4, resourceBudget: request.resourceBudget },
  }, "C:\\models\\gpt2", "C:\\temp");
  assert.equal(scanArgs.includes("--max-gpu-memory"), false);
  assert.equal(scanArgs[scanArgs.indexOf("--device") + 1], "cpu");
  assert.ok(scanArgs.includes("--max-memory"));
});
