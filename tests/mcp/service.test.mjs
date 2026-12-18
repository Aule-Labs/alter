import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EventEmitter } from "node:events";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { operationArgs } from "../../services/mcp/dist/bridge.js";
import { appendBoundedProgress, isExpiredSessionResponse, terminateChildAndWait } from "../../services/mcp/dist/bridge-runtime.js";
import { AlterMcpError, AlterMcpService } from "../../services/mcp/dist/service.js";

const aliceKey = "alice-test-key-0123456789-0123456789-012345";
const bobKey = "bob-test-key-0123456789-0123456789-0123456";
const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");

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

    const python = process.platform === "win32" ? "py" : "python3";
    const pythonArgs = process.platform === "win32" ? ["-3"] : [];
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
    tensors: [{ name: "transformer.h.0.mlp.c_fc.weight", shape: [2], dtype: "F32", elementCount: 2, byteLength: 8, layer: 0, component: "mlp" }],
    limitations: ["Test metadata only."],
    architectureDetails: { modelType: "gpt2", layers: 1, attentionHeads: 1, hiddenSize: 2, mlpSize: 8, vocabularySize: 16, contextLength: 8 },
    estimatedExecutionBytes: 1024,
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

test("API keys authenticate by identity and session tokens are scoped and expiring", () => {
  let now = Date.parse("2026-12-18T01:00:00.000Z");
  const service = makeService({ now: () => now, limits: { sessionIdleMs: 1_000 } });
  assert.equal(service.authenticateApiKey(aliceKey), "alice");
  assert.equal(service.authenticateApiKey("wrong-key"), undefined);

  const created = service.createSession("alice");
  assert.equal(created.session.allowedOperations.length, 3);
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

  const customMaskArgs = operationArgs({ operation: "run_experiment", request: { ...request, interventions: [{ ...intervention, maskValue: -2.5 }] } }, "C:\\models\\gpt2", "C:\\temp");
  assert.ok(customMaskArgs.includes("--mask-value") && customMaskArgs[customMaskArgs.indexOf("--mask-value") + 1] === "-2.5");
});
