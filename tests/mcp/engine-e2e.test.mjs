import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import test from "node:test";
import { createAlterMcpHttpServer } from "../../services/mcp/dist/http.js";
import { AlterMcpService } from "../../services/mcp/dist/service.js";

const enabled = process.env.ALTER_MCP_RUN_ENGINE_E2E === "1";
const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const engineSource = resolve(repoRoot, "packages/engine/src");
const cliPath = resolve(repoRoot, "packages/cli/bin/alter.js");
const apiKey = randomBytes(32).toString("base64url");
const evaluation = {
  metric: "logit-difference",
  negativeTokenText: "London",
  examples: [{ inputText: "The capital of France is", targetText: "Paris" }],
};
const intervention = { kind: "activation-scaling", layer: 0, component: "mlp", scale: 0 };
const resourceBudget = {
  maxModelBytes: 64 * 1024 ** 2,
  maxCpuBytes: 512 * 1024 ** 2,
  maxGpuBytes: 0,
  maxContextTokens: 32,
  maxBatchSize: 1,
  maxCandidateComponents: 4,
  maxEvaluationExamples: 1,
  maxForwardPasses: 8,
  maxOperationMs: 120_000,
  maxConcurrentExperiments: 1,
};

let bridgeLogs = "";

function redact(text, modelPath) {
  return String(text)
    .split(apiKey).join("[redacted API key]")
    .split(modelPath).join("[local fixture path]")
    .split(repoRoot).join("[repository]")
    .replace(/file:\/\/\/[^\s"'<>|)]+/g, "file:///[local path]")
    .replace(/(?:[A-Za-z]:\\|\\\\|\/)(?:[^\s"'<>|]+[\\/]?)+/g, "[local path]");
}

function appendBounded(current, chunk, maxLength = 12_000) {
  return (current + chunk.toString("utf8")).slice(-maxLength);
}

function toolData(response, name) {
  if (response?.isError) {
    const detail = response.content?.filter((item) => item.type === "text").map((item) => item.text).join("\n");
    throw new Error(`${name} failed: ${detail || "MCP tool returned an error."}`);
  }
  if (response?.structuredContent) return response.structuredContent;
  const textValue = response?.content?.find((item) => item.type === "text")?.text;
  if (textValue) {
    try { return JSON.parse(textValue); } catch { /* Report the original response below. */ }
  }
  throw new Error(`${name} returned no structured content.`);
}

async function callTool(client, name, args) {
  return toolData(await client.callTool({ name, arguments: args }), name);
}

function pythonCommand() {
  const command = process.env.ALTER_PYTHON || (process.platform === "win32" ? "py" : "python3");
  const prefix = process.platform === "win32" && !process.env.ALTER_PYTHON ? ["-3"] : [];
  return { command, prefix };
}

function fixtureEnvironment() {
  return {
    ...process.env,
    HF_HUB_OFFLINE: "1",
    HF_DATASETS_OFFLINE: "1",
    TRANSFORMERS_OFFLINE: "1",
    PYTHONPATH: [engineSource, process.env.PYTHONPATH].filter(Boolean).join(delimiter),
  };
}

function canonicalJson(value) {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (value && typeof value === "object") {
    return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${canonicalJson(value[key])}`).join(",")}}`;
  }
  return JSON.stringify(value);
}

function datasetFor(evaluation, split) {
  const digest = createHash("sha256").update(canonicalJson(evaluation), "utf8").digest("hex");
  return { datasetId: "locally-initialized-gpt2-fixture", revision: "test-v1", split, source: "user-supplied", examplesSha256: digest };
}

function createTinyGpt2Fixture(modelPath) {
  const { command, prefix } = pythonCommand();
  const script = String.raw`
import sys
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

path = sys.argv[1]
torch.manual_seed(17)
config = GPT2Config(
    vocab_size=8, n_positions=32, n_ctx=32, n_embd=8, n_layer=1, n_head=2,
    n_inner=16, bos_token_id=0, eos_token_id=0, pad_token_id=0,
)
model = GPT2LMHeadModel(config)
model.eval()
model.save_pretrained(path, safe_serialization=True)
tokenizer = Tokenizer(WordLevel({
    "[UNK]": 0, "The": 1, "capital": 2, "of": 3, "France": 4, "is": 5,
    "Paris": 6, "London": 7,
}, unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()
PreTrainedTokenizerFast(
    tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[UNK]", eos_token="[UNK]",
).save_pretrained(path)
`;
  const result = spawnSync(command, [...prefix, "-c", script, modelPath], {
    cwd: repoRoot,
    env: fixtureEnvironment(),
    encoding: "utf8",
    windowsHide: true,
    timeout: 120_000,
  });
  if (result.error || result.status !== 0) {
    const detail = result.stderr || result.error?.message || `python exited with ${result.status}`;
    throw new Error(`Could not create the local tiny GPT-2 fixture: ${redact(detail, modelPath)}`);
  }
}

function waitForExit(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) {
    return Promise.resolve({ code: child?.exitCode ?? null, signal: child?.signalCode ?? null });
  }
  return new Promise((resolveExit) => {
    const onExit = (code, signal) => {
      child.off("error", onError);
      resolveExit({ code, signal });
    };
    const onError = (error) => {
      child.off("exit", onExit);
      resolveExit({ error });
    };
    child.once("exit", onExit);
    child.once("error", onError);
  });
}

async function stopBridge(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  const exited = waitForExit(child);
  child.kill("SIGTERM");
  const graceful = await Promise.race([
    exited.then((result) => ({ done: true, result })),
    new Promise((resolveWait) => setTimeout(() => resolveWait({ done: false }), 5_000)),
  ]);
  if (!graceful.done && child.exitCode === null && child.signalCode === null) {
    child.kill("SIGKILL");
    await exited;
  }
}

async function waitForConnectedModel(client, bridge, modelPath, timeoutMs = 90_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (bridge.exitCode !== null || bridge.signalCode !== null) {
      throw new Error(`Local bridge exited before model registration. ${redact(bridgeLogs, modelPath)}`);
    }
    const listed = await callTool(client, "alter_list_sessions", {});
    const session = listed.sessions?.find((entry) => entry.status === "connected" && entry.modelIds?.length > 0);
    if (session) return { sessionId: session.session.sessionId, modelId: session.modelIds[0] };
    await new Promise((resolveWait) => setTimeout(resolveWait, 400));
  }
  throw new Error(`Timed out waiting for local model registration. ${redact(bridgeLogs, modelPath)}`);
}

async function waitForCompletion(client, sessionId, experimentId, bridge, modelPath, timeoutMs = 300_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (bridge.exitCode !== null || bridge.signalCode !== null) {
      throw new Error(`Local bridge exited during the experiment. ${redact(bridgeLogs, modelPath)}`);
    }
    const status = await callTool(client, "alter_get_experiment_status", { sessionId, experimentId });
    if (status.status === "completed") return status;
    if (["failed", "cancelled", "expired"].includes(status.status)) {
      const logs = redact(bridgeLogs, modelPath).slice(-4_000);
      const diagnostic = logs ? `\nBounded redacted bridge logs:\n${logs}` : "";
      throw new Error(`Experiment ended as ${status.status}: ${JSON.stringify(status.error ?? status)}${diagnostic}`);
    }
    await new Promise((resolveWait) => setTimeout(resolveWait, 400));
  }
  throw new Error(`Timed out waiting for experiment ${experimentId}.`);
}

test("real MCP bridge runs a deterministic locally initialized GPT-2 fixture and exports its engine result", {
  skip: enabled ? false : "Set ALTER_MCP_RUN_ENGINE_E2E=1 to create and run the local GPT-2 fixture; no weights are downloaded.",
  timeout: 360_000,
}, async (t) => {
  const workDirectory = mkdtempSync(join(tmpdir(), "alter-mcp-engine-e2e-test-"));
  const modelPath = join(workDirectory, "tiny-gpt2-fixture");
  const artifactPath = join(workDirectory, "exported-experiment.alter.json");
  const checkpointExportRoot = join(workDirectory, "checkpoint-exports");

  const service = new AlterMcpService({ apiKeys: [{ id: "mcp-engine-e2e", key: apiKey }] });
  const app = createAlterMcpHttpServer(service);
  let bridge;
  let client;
  let transport;
  let listened = false;

  try {
    createTinyGpt2Fixture(modelPath);
    const address = await app.listen(0, "127.0.0.1");
    listened = true;
    const baseUrl = `http://127.0.0.1:${address.port}`;
    client = new Client({ name: "alter-mcp-engine-e2e-test", version: "0.1.0" }, { capabilities: {} });
    transport = new StreamableHTTPClientTransport(new URL(`${baseUrl}/mcp`), {
      requestInit: { headers: { Authorization: `Bearer ${apiKey}` }, redirect: "error" },
    });
    await client.connect(transport);

    const { command, prefix } = pythonCommand();
    const bridgeArgs = [
      resolve(repoRoot, "services/mcp/dist/bridge.js"),
      "--url", baseUrl,
      "--model", modelPath,
      "--engine-source", engineSource,
      "--poll-ms", "250",
      "--python", command,
      ...prefix.flatMap((arg) => ["--python-arg", arg]),
    ];
    bridge = spawn(process.execPath, bridgeArgs, {
      cwd: repoRoot,
      env: { ...fixtureEnvironment(), ALTER_MCP_API_KEY: apiKey, ALTER_ENGINE_PYTHONPATH: engineSource, ALTER_MCP_BRIDGE_DEBUG: "1", ALTER_MCP_EXPORT_ROOT: checkpointExportRoot },
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
    });
    bridge.stdout.on("data", (chunk) => { bridgeLogs = appendBounded(bridgeLogs, chunk); });
    bridge.stderr.on("data", (chunk) => { bridgeLogs = appendBounded(bridgeLogs, chunk); });
    bridge.on("error", (error) => { bridgeLogs = appendBounded(bridgeLogs, error.message); });

    const { sessionId, modelId } = await waitForConnectedModel(client, bridge, modelPath);
    const modelInfo = await callTool(client, "alter_get_model_info", { sessionId, modelId });
    assert.equal(modelInfo.manifest.architecture, "gpt2");
    assert.ok(modelInfo.manifest.supportedOperations.includes("activation-scaling"));
    assert.ok(modelInfo.manifest.supportedOperations.includes("autonomous-optimization"));
    assert.equal(modelInfo.manifest.architectureDetails.modelType, "gpt2");

    const draft = await callTool(client, "alter_create_experiment", {
      sessionId,
      modelId,
      backend: "pytorch-cpu",
      evaluation,
      intervention,
      resourceBudget,
    });
    assert.equal(draft.status, "created");
    assert.ok(draft.experimentId);
    const queued = await callTool(client, "alter_run_experiment", { sessionId, experimentId: draft.experimentId });
    assert.equal(queued.status, "queued");
    await waitForCompletion(client, sessionId, draft.experimentId, bridge, modelPath);

    const retrieved = await callTool(client, "alter_get_experiment_result", { sessionId, experimentId: draft.experimentId });
    assert.equal(retrieved.output.kind, "experiment");
    const actualEngineResult = retrieved.output.result;
    assert.equal(actualEngineResult.experimentId, draft.experimentId);
    assert.equal(actualEngineResult.status, "completed");
    assert.equal(actualEngineResult.baseline.metric, evaluation.metric);
    assert.equal(actualEngineResult.modified.metric, evaluation.metric);
    assert.equal(actualEngineResult.baseline.examples.length, 1);
    assert.equal(actualEngineResult.modified.examples.length, 1);
    assert.ok(Number.isFinite(actualEngineResult.baseline.value));
    assert.ok(Number.isFinite(actualEngineResult.modified.value));
    assert.notEqual(actualEngineResult.baseline.value, actualEngineResult.modified.value, "the real intervention should change this deterministic fixture's measured result");

    const exported = await callTool(client, "alter_export_experiment", { sessionId, experimentId: draft.experimentId });
    const artifact = exported.artifact;
    assert.equal(exported.experimentId, draft.experimentId);
    assert.equal(artifact.artifactId, `${draft.experimentId}.alter`);
    assert.equal(artifact.result.experimentId, draft.experimentId);
    assert.equal(artifact.model.modelId, modelId);
    assert.deepEqual(artifact.evaluation, evaluation);
    assert.deepEqual(artifact.interventions, [intervention]);
    assert.deepEqual(artifact.result, actualEngineResult, "the exported artifact must carry the actual result returned by the bridge and engine");
    assert.ok(artifact.resourceUsage.forwardPasses > 0);

    writeFileSync(artifactPath, `${JSON.stringify(artifact, null, 2)}\n`, { encoding: "utf8", flag: "wx" });
    const verify = spawnSync(process.execPath, [cliPath, "experiment", "verify", artifactPath, "--json"], {
      cwd: repoRoot,
      env: fixtureEnvironment(),
      encoding: "utf8",
      windowsHide: true,
      timeout: 30_000,
    });
    if (verify.error || verify.status !== 0) {
      throw new Error(`CLI artifact verification failed: ${redact(verify.stderr || verify.error?.message || `exit ${verify.status}`, modelPath)}`);
    }
    const verified = JSON.parse(verify.stdout);
    assert.equal(verified.valid, true);
    assert.equal(verified.artifactId, artifact.artifactId);
    assert.equal(verified.experimentId, draft.experimentId);

    const developmentEvaluation = {
      metric: "target-token-probability",
      examples: [{ inputText: "The capital of France is", targetText: "Paris" }],
    };
    const heldOutEvaluation = {
      metric: "target-token-probability",
      examples: [
        { inputText: "France and Paris", targetText: "London" },
        { inputText: "Paris near France", targetText: "London" },
      ],
    };
    const heldOutRegressionEvaluation = {
      metric: "target-token-probability",
      examples: [{ inputText: "London is in France", targetText: "Paris" }],
    };
    const optimizationInput = {
      sessionId,
      modelId,
      objective: { metric: "target-token-probability", direction: "maximize", minimumHeldOutImprovement: 0 },
      development: { evaluation: developmentEvaluation, dataset: datasetFor(developmentEvaluation, "development") },
      developmentRegressionSets: [],
      heldOut: { evaluation: heldOutEvaluation, dataset: datasetFor(heldOutEvaluation, "held-out") },
      heldOutRegressionSets: [{
        name: "unrelated-capability",
        evaluation: { evaluation: heldOutRegressionEvaluation, dataset: datasetFor(heldOutRegressionEvaluation, "held-out-regression") },
        direction: "maximize",
        maxWorsening: 1,
      }],
      searchSpace: { interventionKinds: ["activation-scaling"], layers: [0], maxCandidates: 1, activationScales: [0.5] },
      maxIterations: 1,
      statisticalTest: { alpha: 0.05, seed: 29, resamples: 128 },
      resourceBudget: {
        maxModelBytes: 64 * 1024 ** 2,
        maxCpuBytes: 512 * 1024 ** 2,
        maxGpuBytes: 0,
        maxContextTokens: 32,
        maxBatchSize: 1,
        maxCandidateComponents: 1,
        maxEvaluationExamples: 8,
        maxForwardPasses: 48,
        maxOperationMs: 120_000,
        maxConcurrentExperiments: 1,
      },
    };
    const optimizationQueued = await callTool(client, "alter_optimize_model", optimizationInput);
    assert.equal(optimizationQueued.status, "queued");
    const optimizationStatus = await waitForCompletion(client, sessionId, optimizationQueued.experimentId, bridge, modelPath);
    assert.equal(optimizationStatus.operation, "optimize_model");
    const optimizationRetrieved = await callTool(client, "alter_get_experiment_result", { sessionId, experimentId: optimizationQueued.experimentId });
    assert.equal(optimizationRetrieved.output.kind, "optimization");
    const actualOptimizationResult = optimizationRetrieved.output.result;
    assert.equal(actualOptimizationResult.optimizationId, optimizationQueued.experimentId);
    assert.equal(actualOptimizationResult.modelId, modelId);
    assert.ok(["accepted", "rejected", "no-candidate"].includes(actualOptimizationResult.status));
    assert.deepEqual(actualOptimizationResult.datasetProvenance, {
      development: optimizationInput.development.dataset,
      developmentRegressionSets: [],
      heldOut: optimizationInput.heldOut.dataset,
      heldOutRegressionSets: [{ name: "unrelated-capability", dataset: optimizationInput.heldOutRegressionSets[0].evaluation.dataset }],
    });
    assert.deepEqual(actualOptimizationResult.checkpointMutation, { occurred: false, originalPreserved: true, artifactKind: "runtime-intervention-config" });
    assert.ok(actualOptimizationResult.resourceUsage.forwardPasses <= optimizationInput.resourceBudget.maxForwardPasses);
    assert.equal(actualOptimizationResult.backend, "pytorch-cpu");
    if (actualOptimizationResult.status === "no-candidate") {
      assert.equal(actualOptimizationResult.heldOut, null);
      assert.equal(actualOptimizationResult.statisticalSupport.status, "unverified");
      assert.equal(actualOptimizationResult.statisticalSupport.pValue, null);
      assert.equal(actualOptimizationResult.statisticalSupport.oneSidedLowerConfidenceBound, null);
    } else {
      assert.ok(actualOptimizationResult.heldOut);
      assert.equal(actualOptimizationResult.heldOutRegressionSets.length, 1);
    }

    if (actualOptimizationResult.status === "accepted") {
      const destinationName = `gpt2-optimized-${optimizationQueued.experimentId.slice(0, 8)}`;
      const checkpointQueued = await callTool(client, "alter_export_optimized_checkpoint", {
        sessionId,
        modelId,
        optimizationId: optimizationQueued.experimentId,
        expectedSourceCheckpointSha256: actualOptimizationResult.sourceCheckpoint.sha256,
        destinationName,
      });
      assert.equal(checkpointQueued.status, "queued");
      const checkpointStatus = await waitForCompletion(client, sessionId, checkpointQueued.experimentId, bridge, modelPath);
      assert.equal(checkpointStatus.operation, "export_checkpoint");
      const checkpointRetrieved = await callTool(client, "alter_get_experiment_result", { sessionId, experimentId: checkpointQueued.experimentId });
      assert.equal(checkpointRetrieved.output.kind, "checkpoint-export");
      const receipt = checkpointRetrieved.output.result;
      assert.equal(receipt.exportId, checkpointQueued.experimentId);
      assert.equal(receipt.optimizationId, optimizationQueued.experimentId);
      assert.equal(receipt.sourceCheckpointSha256, actualOptimizationResult.sourceCheckpoint.sha256);
      assert.equal(receipt.history.currentCheckpoint.sha256, receipt.outputCheckpoint.sha256);
      assert.equal(receipt.executionVerified, true);
      assert.ok(receipt.maxAbsLogitDifference <= receipt.absoluteTolerance);
      const outputDirectory = join(checkpointExportRoot, sessionId, destinationName);
      assert.ok(statSync(outputDirectory).isDirectory());
      assert.ok(readdirSync(outputDirectory).some((name) => name.endsWith(".safetensors")));
      assert.equal(JSON.stringify(receipt).includes(modelPath), false, "the MCP export receipt must not expose local paths");
    } else {
      const rejectedExport = await client.callTool({ name: "alter_export_optimized_checkpoint", arguments: {
        sessionId,
        modelId,
        optimizationId: optimizationQueued.experimentId,
        expectedSourceCheckpointSha256: actualOptimizationResult.sourceCheckpoint.sha256,
        destinationName: `rejected-${optimizationQueued.experimentId.slice(0, 8)}`,
      } });
      assert.equal(rejectedExport.isError, true, "MCP must refuse to export a rejected or candidate-free optimization");
    }

    t.diagnostic(`Executed with a deterministic GPT-2 model and tokenizer initialized locally by Transformers. The real MCP-to-bridge-to-CLI optimizer returned ${actualOptimizationResult.status}; no pretrained-model or optimization-improvement claim is made.`);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(redact(detail, modelPath));
  } finally {
    if (client) await client.close().catch(() => undefined);
    if (transport) await transport.close().catch(() => undefined);
    await stopBridge(bridge);
    if (listened) await app.close().catch(() => undefined);
    rmSync(workDirectory, { recursive: true, force: true });
  }
});

const publicE2eEnabled = process.env.ALTER_MCP_RUN_PUBLIC_GPT2_E2E === "1";
const publicModelPath = process.env.ALTER_MCP_E2E_MODEL_PATH;
const publicRequestPath = process.env.ALTER_MCP_E2E_REQUEST_PATH;

test("real MCP optimizer and checkpoint export run a caller-supplied public-data GPT-2 request", {
  skip: publicE2eEnabled && publicModelPath && publicRequestPath
    ? false
    : "Set ALTER_MCP_RUN_PUBLIC_GPT2_E2E=1, ALTER_MCP_E2E_MODEL_PATH, and ALTER_MCP_E2E_REQUEST_PATH to run a local public-data GPT-2 optimization; no weights or data are downloaded.",
  timeout: 1_800_000,
}, async (t) => {
  assert.ok(publicModelPath, "ALTER_MCP_E2E_MODEL_PATH is required for this explicit E2E");
  assert.ok(publicRequestPath, "ALTER_MCP_E2E_REQUEST_PATH is required for this explicit E2E");

  const modelPath = resolve(publicModelPath);
  const requestPath = resolve(publicRequestPath);
  const workDirectory = mkdtempSync(join(tmpdir(), "alter-mcp-public-gpt2-e2e-"));
  const checkpointExportRoot = join(workDirectory, "checkpoint-exports");
  const service = new AlterMcpService({
    apiKeys: [{ id: "mcp-public-gpt2-e2e", key: apiKey }],
    limits: {
      resourceBudget: {
        maxModelBytes: 10 * 1024 ** 3,
        maxCpuBytes: 34 * 1024 ** 3,
        maxGpuBytes: 0,
        maxContextTokens: 1024,
        maxBatchSize: 1,
        maxCandidateComponents: 2,
        maxEvaluationExamples: 108,
        maxForwardPasses: 256,
        maxOperationMs: 1_800_000,
        maxConcurrentExperiments: 1,
      },
    },
  });
  const app = createAlterMcpHttpServer(service);
  let bridge;
  let client;
  let transport;
  let listened = false;

  try {
    const requestBytes = readFileSync(requestPath);
    assert.ok(requestBytes.byteLength <= service.limits.maxRequestBytes, "the caller-supplied request must fit the configured MCP input bound");
    const sourceRequest = JSON.parse(requestBytes.toString("utf8"));
    assert.equal(sourceRequest.schemaVersion, "1.0");
    assert.equal(sourceRequest.resourceBudget.maxGpuBytes, 0, "the public optimization must be CPU only");
    assert.equal(sourceRequest.resourceBudget.maxForwardPasses, 256);
    assert.equal(sourceRequest.searchSpace.maxCandidates, 2);
    assert.equal(sourceRequest.maxIterations, 2);

    const address = await app.listen(0, "127.0.0.1");
    listened = true;
    const baseUrl = `http://127.0.0.1:${address.port}`;
    client = new Client({ name: "alter-mcp-public-gpt2-e2e-test", version: "0.1.0" }, { capabilities: {} });
    transport = new StreamableHTTPClientTransport(new URL(`${baseUrl}/mcp`), {
      requestInit: { headers: { Authorization: `Bearer ${apiKey}` }, redirect: "error" },
    });
    await client.connect(transport);

    const { command, prefix } = pythonCommand();
    const bridgeArgs = [
      resolve(repoRoot, "services/mcp/dist/bridge.js"),
      "--url", baseUrl,
      "--model", modelPath,
      "--engine-source", engineSource,
      "--poll-ms", "250",
      "--python", command,
      ...prefix.flatMap((arg) => ["--python-arg", arg]),
    ];
    bridge = spawn(process.execPath, bridgeArgs, {
      cwd: repoRoot,
      env: {
        ...fixtureEnvironment(),
        ALTER_MCP_API_KEY: apiKey,
        ALTER_ENGINE_PYTHONPATH: engineSource,
        ALTER_MCP_BRIDGE_DEBUG: "1",
        ALTER_MCP_EXPORT_ROOT: checkpointExportRoot,
      },
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
    });
    bridge.stdout.on("data", (chunk) => { bridgeLogs = appendBounded(bridgeLogs, chunk); });
    bridge.stderr.on("data", (chunk) => { bridgeLogs = appendBounded(bridgeLogs, chunk); });
    bridge.on("error", (error) => { bridgeLogs = appendBounded(bridgeLogs, error.message); });

    const { sessionId, modelId } = await waitForConnectedModel(client, bridge, modelPath);
    const modelInfo = await callTool(client, "alter_get_model_info", { sessionId, modelId });
    assert.equal(modelInfo.manifest.architecture, "gpt2");
    assert.equal(modelInfo.manifest.architectureDetails.modelType, "gpt2");
    assert.ok(modelInfo.manifest.supportedOperations.includes("autonomous-optimization"));

    const { schemaVersion: _schemaVersion, optimizationId: _sourceOptimizationId, modelId: _sourceModelId, ...requestBody } = sourceRequest;
    const optimizationInput = { ...requestBody, modelId };
    const queued = await callTool(client, "alter_optimize_model", { sessionId, ...optimizationInput });
    assert.equal(queued.status, "queued");
    const status = await waitForCompletion(client, sessionId, queued.experimentId, bridge, modelPath, 1_800_000);
    assert.equal(status.operation, "optimize_model");

    const retrieved = await callTool(client, "alter_get_experiment_result", { sessionId, experimentId: queued.experimentId });
    assert.equal(retrieved.output.kind, "optimization");
    const result = retrieved.output.result;
    assert.equal(result.optimizationId, queued.experimentId);
    assert.equal(result.modelId, modelId);
    assert.equal(result.status, "accepted", "the public-data optimization must produce the retained candidate before export is tested");
    assert.equal(result.resourceUsage.forwardPasses, 256, "the optimizer must execute the declared 256-pass evaluation plan");
    assert.equal(result.statisticalSupport.status, "supported");
    assert.ok(result.statisticalSupport.pValue <= result.statisticalSupport.alpha);
    assert.ok(result.statisticalSupport.oneSidedLowerConfidenceBound > 0);
    assert.ok(result.acceptedInterventions.length > 0);
    assert.equal(result.heldOutRegressionSets.length, sourceRequest.heldOutRegressionSets.length);
    assert.ok(result.heldOutRegressionSets.every((check) => check.passed), "all unrelated held-out regression limits must pass");
    assert.equal(result.checkpointMutation.occurred, false);
    assert.equal(result.checkpointMutation.originalPreserved, true);

    const destinationName = `winogrande-optimized-${queued.experimentId.slice(0, 8)}`;
    const exportQueued = await callTool(client, "alter_export_optimized_checkpoint", {
      sessionId,
      modelId,
      optimizationId: queued.experimentId,
      expectedSourceCheckpointSha256: result.sourceCheckpoint.sha256,
      destinationName,
    });
    assert.equal(exportQueued.status, "queued");
    const exportStatus = await waitForCompletion(client, sessionId, exportQueued.experimentId, bridge, modelPath);
    assert.equal(exportStatus.operation, "export_checkpoint");
    const exportRetrieved = await callTool(client, "alter_get_experiment_result", { sessionId, experimentId: exportQueued.experimentId });
    assert.equal(exportRetrieved.output.kind, "checkpoint-export");
    const receipt = exportRetrieved.output.result;
    assert.equal(receipt.exportId, exportQueued.experimentId);
    assert.equal(receipt.optimizationId, queued.experimentId);
    assert.equal(receipt.modelId, modelId);
    assert.equal(receipt.sourceCheckpointSha256, result.sourceCheckpoint.sha256);
    assert.equal(receipt.executionVerified, true);
    assert.ok(receipt.maxAbsLogitDifference <= receipt.absoluteTolerance);
    assert.equal(receipt.history.modelId, modelId);
    assert.equal(receipt.history.sourceCheckpoint.sha256, result.sourceCheckpoint.sha256);
    assert.equal(receipt.history.currentCheckpoint.sha256, receipt.outputCheckpoint.sha256);
    assert.equal(receipt.history.modifications.length, result.acceptedInterventions.length);
    for (const record of receipt.history.modifications) {
      assert.equal(record.decision.status, "accepted");
      assert.equal(record.reproducibility.optimizationId, queued.experimentId);
      assert.match(record.reproducibility.requestSha256, /^[0-9a-f]{64}$/);
      assert.match(record.reproducibility.resultSha256, /^[0-9a-f]{64}$/);
    }

    const outputDirectory = join(checkpointExportRoot, sessionId, destinationName);
    const sidecarPath = join(checkpointExportRoot, sessionId, `${destinationName}.alter-history.v1.json`);
    assert.ok(statSync(outputDirectory).isDirectory());
    assert.ok(readdirSync(outputDirectory).some((name) => name.endsWith(".safetensors")));
    const sidecar = JSON.parse(readFileSync(sidecarPath, "utf8"));
    assert.equal(sidecar.modelId, sourceRequest.modelId, "the native sidecar retains the model ID recorded by the engine request");
    assert.deepEqual(sidecar, { ...receipt.history, modelId: sourceRequest.modelId }, "the sidecar must match the MCP-validated history apart from the session-scoped model ID mapping");
    assert.equal(JSON.stringify(receipt).includes(modelPath), false, "the MCP receipt must not expose local model paths");
    assert.equal(JSON.stringify(receipt).includes(requestPath), false, "the MCP receipt must not expose local request paths");

    t.diagnostic(`Executed the caller-supplied GPT-2 checkpoint and public-data request through MCP. Optimization accepted ${result.acceptedInterventions.length} intervention(s), used ${result.resourceUsage.forwardPasses} passes, and exported a checkpoint with verified reload parity; no download occurred.`);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(redact(detail, modelPath));
  } finally {
    if (client) await client.close().catch(() => undefined);
    if (transport) await transport.close().catch(() => undefined);
    await stopBridge(bridge);
    if (listened) await app.close().catch(() => undefined);
    rmSync(workDirectory, { recursive: true, force: true });
  }
});
