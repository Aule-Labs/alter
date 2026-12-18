import assert from "node:assert/strict";
import test from "node:test";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { bindArtifactToQueuedExperiment } from "../../services/mcp/dist/bridge-runtime.js";
import { createAlterMcpHttpServer } from "../../services/mcp/dist/http.js";
import { AlterMcpService } from "../../services/mcp/dist/service.js";

const aliceKey = "alice-mcp-protocol-test-0123456789-0123456789";
const bobKey = "bob-mcp-protocol-test-0123456789-0123456789x";
const modelId = "mdl_0123456789abcdef0123456789abcdef";

function manifest() {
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
    fingerprint: "manifest-sha256:protocol-test",
    tensors: [{ name: "transformer.h.0.mlp.c_fc.weight", shape: [2, 1], dtype: "F32", elementCount: 2, byteLength: 8, layer: 0, component: "mlp" }],
    limitations: ["Test metadata only."],
    architectureDetails: { modelType: "gpt2", layers: 1, attentionHeads: 1, hiddenSize: 2, mlpSize: 8, vocabularySize: 16, contextLength: 8 },
    estimatedExecutionBytes: 1024,
  };
}

test("Streamable HTTP discovers typed Alter tools and routes authenticated jobs", async () => {
  const service = new AlterMcpService({ apiKeys: [{ id: "alice", key: aliceKey }, { id: "bob", key: bobKey }] });
  const app = createAlterMcpHttpServer(service);
  const address = await app.listen(0, "127.0.0.1");
  const baseUrl = `http://127.0.0.1:${address.port}`;
  const client = new Client({ name: "alter-mcp-integration-test", version: "0.1.0" }, { capabilities: {} });
  const transport = new StreamableHTTPClientTransport(new URL(`${baseUrl}/mcp`), {
    requestInit: { headers: { Authorization: `Bearer ${aliceKey}` }, redirect: "error" },
  });

  try {
    const health = await fetch(`${baseUrl}/health`);
    assert.equal(health.status, 200);
    assert.deepEqual(await health.json(), { status: "ok" });
    const readiness = await fetch(`${baseUrl}/ready`);
    assert.equal(readiness.status, 200);

    const denied = await fetch(`${baseUrl}/mcp`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    assert.equal(denied.status, 401);

    const createSessionResponse = await fetch(`${baseUrl}/bridge/sessions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${aliceKey}`, "Content-Type": "application/json" },
      body: "{}",
    });
    assert.equal(createSessionResponse.status, 200);
    const created = await createSessionResponse.json();
    assert.equal(typeof created.bridgeToken, "string");
    assert.equal("bridgeToken" in created.session, false);
    const { sessionId } = created.session;

    const badBridge = await fetch(`${baseUrl}${created.bridgeBasePath}/models`, {
      method: "POST",
      headers: { Authorization: "Bearer incorrect-bridge-token", "Content-Type": "application/json" },
      body: JSON.stringify(manifest()),
    });
    assert.equal(badBridge.status, 401);

    const register = await fetch(`${baseUrl}${created.bridgeBasePath}/models`, {
      method: "POST",
      headers: { Authorization: `Bearer ${created.bridgeToken}`, "Content-Type": "application/json" },
      body: JSON.stringify(manifest()),
    });
    assert.equal(register.status, 200);

    await client.connect(transport);
    const { tools } = await client.listTools();
    const names = new Set(tools.map((tool) => tool.name));
    for (const name of ["alter_get_capabilities", "alter_list_sessions", "alter_get_model_info", "alter_list_tensors", "alter_get_tensor_stats", "alter_run_experiment", "alter_cancel_experiment", "alter_export_experiment"]) {
      assert.ok(names.has(name), `missing ${name}`);
    }
    const infoTool = tools.find((tool) => tool.name === "alter_get_model_info");
    assert.ok(infoTool.inputSchema.properties.sessionId);
    assert.ok(infoTool.outputSchema.properties.manifest);

    const capabilities = await client.callTool({ name: "alter_get_capabilities", arguments: {} });
    assert.equal(capabilities.isError, undefined);
    assert.equal(capabilities.structuredContent.backends[0].available, true);
    assert.ok(capabilities.structuredContent.backends[0].operations.includes("tensor-statistics"));
    assert.ok(capabilities.structuredContent.backends[0].operations.includes("weight-masking"));
    assert.ok(capabilities.structuredContent.backends[0].interventionKinds.includes("weight-masking"));

    const modelInfo = await client.callTool({ name: "alter_get_model_info", arguments: { sessionId, modelId } });
    assert.equal(modelInfo.structuredContent.manifest.modelId, modelId);
    assert.equal(JSON.stringify(modelInfo.structuredContent).includes("bridgeToken"), false);

    const tensors = await client.callTool({ name: "alter_list_tensors", arguments: { sessionId, modelId, offset: 0, limit: 10 } });
    assert.equal(tensors.structuredContent.returned, 1);
    assert.equal(tensors.structuredContent.tensors[0].name, "transformer.h.0.mlp.c_fc.weight");

    const queued = await client.callTool({ name: "alter_get_tensor_stats", arguments: { sessionId, modelId, tensorName: "transformer.h.0.mlp.c_fc.weight", maxElements: 100 } });
    assert.equal(queued.structuredContent.status, "queued");
    const nextJob = await fetch(`${baseUrl}${created.bridgeBasePath}/jobs/next`, {
      method: "POST",
      headers: { Authorization: `Bearer ${created.bridgeToken}`, "Content-Type": "application/json" },
      body: "{}",
    });
    assert.equal(nextJob.status, 200);
    const job = await nextJob.json();
    assert.equal(job.experimentId, queued.structuredContent.experimentId);
    assert.equal(job.operation, "get_tensor_stats");

    const progress = await fetch(`${baseUrl}${created.bridgeBasePath}/jobs/${job.jobId}/progress`, {
      method: "POST",
      headers: { Authorization: `Bearer ${created.bridgeToken}`, "Content-Type": "application/json" },
      body: JSON.stringify({ completedSteps: 1, totalSteps: 2, phase: "forward passes" }),
    });
    assert.equal(progress.status, 200);
    const status = await client.callTool({ name: "alter_get_experiment_status", arguments: { sessionId, experimentId: queued.structuredContent.experimentId } });
    assert.deepEqual(status.structuredContent.progress, { completedSteps: 1, totalSteps: 2, phase: "forward passes" });

    const complete = await fetch(`${baseUrl}${created.bridgeBasePath}/jobs/${job.jobId}/complete`, {
      method: "POST",
      headers: { Authorization: `Bearer ${created.bridgeToken}`, "Content-Type": "application/json" },
      body: JSON.stringify({ output: { kind: "tensor-stats", stats: {
        tensor: "transformer.h.0.mlp.c_fc.weight", dtype: "F32", shape: [2], elementCount: 2, sampledElementCount: 2,
        finiteElementCount: 2, minimum: -1, maximum: 1, mean: 0, variance: 1, standardDeviation: 1, l1Norm: 2, l2Norm: Math.sqrt(2),
        maxAbsoluteValue: 1, zeroCount: 0, zeroFraction: 0, nonFiniteCount: 0, overflowedStatistics: [],
        sampling: { method: "deterministic-stride", seed: 0, approximate: false, stride: 1, offset: 0 },
      } } }),
    });
    assert.equal(complete.status, 200);

    const result = await client.callTool({ name: "alter_get_experiment_result", arguments: { sessionId, experimentId: queued.structuredContent.experimentId } });
    assert.equal(result.structuredContent.output.kind, "tensor-stats");
    assert.equal(result.structuredContent.output.stats.mean, 0);

    const emptyQueued = await client.callTool({ name: "alter_get_tensor_stats", arguments: { sessionId, modelId, tensorName: "transformer.h.0.mlp.c_fc.weight", maxElements: 100 } });
    const emptyJobResponse = await fetch(`${baseUrl}${created.bridgeBasePath}/jobs/next`, {
      method: "POST",
      headers: { Authorization: `Bearer ${created.bridgeToken}`, "Content-Type": "application/json" },
      body: "{}",
    });
    const emptyJob = await emptyJobResponse.json();
    assert.equal(emptyJob.experimentId, emptyQueued.structuredContent.experimentId);
    const emptyCompletion = await fetch(`${baseUrl}${created.bridgeBasePath}/jobs/${emptyJob.jobId}/complete`, {
      method: "POST",
      headers: { Authorization: `Bearer ${created.bridgeToken}`, "Content-Type": "application/json" },
      body: JSON.stringify({ output: { kind: "tensor-stats", stats: {
        tensor: "transformer.h.0.mlp.c_fc.weight", dtype: "F32", shape: [2], elementCount: 2, sampledElementCount: 2, finiteElementCount: 0,
        minimum: null, maximum: null, mean: null, variance: null, standardDeviation: null, l1Norm: null, l2Norm: null, maxAbsoluteValue: null,
        zeroCount: 0, zeroFraction: null, nonFiniteCount: 2, overflowedStatistics: [],
        sampling: { method: "deterministic-stride", seed: 0, approximate: false, stride: 1, offset: 0 },
      } } }),
    });
    assert.equal(emptyCompletion.status, 200);
    const emptyResult = await client.callTool({ name: "alter_get_experiment_result", arguments: { sessionId, experimentId: emptyQueued.structuredContent.experimentId } });
    assert.equal(emptyResult.structuredContent.output.stats.mean, null);
    assert.equal(emptyResult.structuredContent.output.stats.finiteElementCount, 0);

    const resourceBudget = {
      maxModelBytes: 10 * 1024 ** 3, maxCpuBytes: 8 * 1024 ** 3, maxGpuBytes: 0, maxContextTokens: 1024, maxBatchSize: 1,
      maxCandidateComponents: 32, maxEvaluationExamples: 8, maxForwardPasses: 96, maxOperationMs: 120_000, maxConcurrentExperiments: 1,
    };
    const evaluation = { metric: "logit-difference", negativeTokenText: " no", examples: [{ inputText: "The answer is", targetText: " yes" }] };
    const intervention = { kind: "weight-masking", tensorName: "transformer.h.0.mlp.c_fc.weight", flatIndex: 1 };
    const draft = await client.callTool({ name: "alter_create_experiment", arguments: { sessionId, modelId, backend: "pytorch-cpu", evaluation, intervention, resourceBudget } });
    const run = await client.callTool({ name: "alter_run_experiment", arguments: { sessionId, experimentId: draft.structuredContent.experimentId } });
    assert.equal(run.structuredContent.status, "queued");
    const experimentJobResponse = await fetch(`${baseUrl}${created.bridgeBasePath}/jobs/next`, {
      method: "POST",
      headers: { Authorization: `Bearer ${created.bridgeToken}`, "Content-Type": "application/json" },
      body: "{}",
    });
    const experimentJob = await experimentJobResponse.json();
    assert.equal(experimentJob.request.evaluation.metric, "logit-difference");
    assert.equal(experimentJob.request.evaluation.negativeTokenText, " no");
    assert.equal(experimentJob.request.interventions[0].kind, "weight-masking");
    const nativeResultBody = {
      schemaVersion: "1.0", experimentId: "native-engine-experiment-id", status: "completed",
      baseline: { metric: "logit-difference", value: 1.5, examples: [{ inputText: "The answer is", targetTokenId: 1, targetTokenText: " yes", probability: 0.5, targetLogit: 2, negativeTokenId: 2, negativeTokenText: " no", negativeLogit: 0.5, logitDifference: 1.5, topTokenId: 1, topTokenText: " yes" }] },
      modified: { metric: "logit-difference", value: 1.2, examples: [{ inputText: "The answer is", targetTokenId: 1, targetTokenText: " yes", probability: 0.48, targetLogit: 1.7, negativeTokenId: 2, negativeTokenText: " no", negativeLogit: 0.5, logitDifference: 1.2, topTokenId: 1, topTokenText: " yes" }] },
      metrics: { deltaMean: -0.3, meanAbsoluteDelta: 0.3, relativeChange: -0.2 }, evidence: "Measured logit difference on the supplied example.", warnings: [], limitations: ["Single example."], elapsedMs: 10,
    };
    const resultBody = { ...nativeResultBody, experimentId: experimentJob.experimentId };
    const completedAt = new Date().toISOString();
    const nativeArtifact = {
      schemaVersion: "1.0", alterVersion: "0.1.0", artifactId: `${nativeResultBody.experimentId}.alter`, createdAt: completedAt, completedAt,
      model: { modelId: "native-local-model-id", architecture: "gpt2", fingerprint: "manifest-sha256:protocol-test" }, backend: "pytorch-cpu", evaluation,
      interventions: [intervention], resourceBudget, result: nativeResultBody,
      resourceUsage: { elapsedMs: 10, forwardPasses: 2, peakCpuBytes: 1024 }, warnings: [], limitations: ["Single example."],
    };
    const artifact = bindArtifactToQueuedExperiment(nativeArtifact, experimentJob.experimentId, modelId, resultBody);
    assert.equal(artifact.artifactId, `${experimentJob.experimentId}.alter`);
    assert.equal(artifact.result.experimentId, experimentJob.experimentId);
    assert.equal(artifact.model.modelId, modelId);
    const experimentCompletion = await fetch(`${baseUrl}${created.bridgeBasePath}/jobs/${experimentJob.jobId}/complete`, {
      method: "POST",
      headers: { Authorization: `Bearer ${created.bridgeToken}`, "Content-Type": "application/json" },
      body: JSON.stringify({ output: { kind: "experiment", result: resultBody, artifact } }),
    });
    assert.equal(experimentCompletion.status, 200);
    const experimentResult = await client.callTool({ name: "alter_get_experiment_result", arguments: { sessionId, experimentId: draft.structuredContent.experimentId } });
    assert.equal(experimentResult.structuredContent.output.kind, "experiment");
    assert.equal(experimentResult.structuredContent.output.artifact.artifactId, `${draft.structuredContent.experimentId}.alter`);
    const exported = await client.callTool({ name: "alter_export_experiment", arguments: { sessionId, experimentId: draft.structuredContent.experimentId } });
    assert.equal(exported.structuredContent.artifact.artifactId, `${draft.structuredContent.experimentId}.alter`);

    const secondClient = new Client({ name: "alter-mcp-other-account-test", version: "0.1.0" }, { capabilities: {} });
    const secondTransport = new StreamableHTTPClientTransport(new URL(`${baseUrl}/mcp`), {
      requestInit: { headers: { Authorization: `Bearer ${bobKey}` }, redirect: "error" },
    });
    try {
      await secondClient.connect(secondTransport);
      const crossAccount = await secondClient.callTool({ name: "alter_get_session", arguments: { sessionId } });
      assert.equal(crossAccount.isError, true);
    } finally {
      await secondClient.close();
    }
  } finally {
    await client.close().catch(() => undefined);
    await app.close();
  }
});
