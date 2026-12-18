#!/usr/bin/env node

// Opt-in full local MCP -> bridge -> native-engine verification.
// Run after `npm run build -w @alter/shared && npm run build -w @alter/mcp`.

import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve, sep } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { fileURLToPath } from "node:url";
import { createAlterMcpHttpServer } from "../services/mcp/dist/http.js";
import { AlterMcpService } from "../services/mcp/dist/service.js";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const engineSource = resolve(repoRoot, "packages/engine/src");
const cliPath = resolve(repoRoot, "packages/cli/bin/alter.js");
const preferredModelPath = join(tmpdir(), "alter-gpt2-openai-community-607a30d");
const evaluation = {
  metric: "logit-difference",
  negativeTokenText: " London",
  examples: [{ inputText: "The capital of France is", targetText: " Paris" }],
};
const intervention = {
  kind: "weight-masking",
  tensorName: "transformer.h.0.mlp.c_fc.weight",
  flatIndex: 0,
  maskValue: 0,
};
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

let apiKey = "";
let bridgeLogs = "";

function redact(text, modelPath) {
  let safe = String(text);
  if (apiKey) safe = safe.split(apiKey).join("[redacted API key]");
  if (modelPath) safe = safe.split(modelPath).join("[local model path]");
  return safe;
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
  const text = response?.content?.find((item) => item.type === "text")?.text;
  if (text) {
    try { return JSON.parse(text); } catch { /* Surface the original response below. */ }
  }
  throw new Error(`${name} returned no structured content.`);
}

async function callTool(client, name, args) {
  return toolData(await client.callTool({ name, arguments: args }), name);
}

function createTinyFixture(modelPath) {
  const python = process.platform === "win32" ? (process.env.ALTER_PYTHON || "py") : (process.env.ALTER_PYTHON || "python3");
  const pythonArgs = process.platform === "win32" && !process.env.ALTER_PYTHON ? ["-3"] : [];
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
GPT2LMHeadModel(config).save_pretrained(path, safe_serialization=True)
tokenizer = Tokenizer(WordLevel({
    "[UNK]": 0, "The": 1, "capital": 2, "of": 3, "France": 4, "is": 5, "Paris": 6, "London": 7,
}, unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()
PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(path)
`;
  mkdirSync(modelPath, { recursive: true });
  const result = spawnSync(python, [...pythonArgs, "-c", script, modelPath], {
    cwd: repoRoot,
    env: {
      ...process.env,
      PYTHONPATH: [engineSource, process.env.PYTHONPATH].filter(Boolean).join(delimiter),
    },
    encoding: "utf8",
    windowsHide: true,
    timeout: 120_000,
  });
  if (result.error || result.status !== 0) {
    throw new Error(`Could not create the fallback tiny GPT-2 fixture: ${redact(result.stderr || result.error?.message || `exit ${result.status}`, modelPath)}`);
  }
}

function chooseModel(workDirectory) {
  if (existsSync(join(preferredModelPath, "config.json")) && existsSync(join(preferredModelPath, "model.safetensors"))) {
    return { path: preferredModelPath, source: "existing temporary openai-community/gpt2 checkpoint", createdByScript: false };
  }
  const path = join(workDirectory, "tiny-gpt2-fixture");
  createTinyFixture(path);
  return { path, source: "generated tiny GPT-2 fixture (no existing checkpoint found)", createdByScript: true };
}

function waitForExit(child) {
  if (child.exitCode !== null || child.signalCode !== null) return Promise.resolve({ code: child.exitCode, signal: child.signalCode });
  return new Promise((resolveExit) => child.once("exit", (code, signal) => resolveExit({ code, signal })));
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
  throw new Error(`Timed out waiting for the local bridge to register the model. ${redact(bridgeLogs, modelPath)}`);
}

async function waitForCompletion(client, sessionId, experimentId, bridge, modelPath, timeoutMs = 300_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (bridge.exitCode !== null || bridge.signalCode !== null) {
      throw new Error(`Local bridge exited while the experiment was running. ${redact(bridgeLogs, modelPath)}`);
    }
    const status = await callTool(client, "alter_get_experiment_status", { sessionId, experimentId });
    if (status.status === "completed") return status;
    if (["failed", "cancelled", "expired"].includes(status.status)) {
      throw new Error(`Experiment ended as ${status.status}: ${JSON.stringify(status.error ?? status)}`);
    }
    await new Promise((resolveWait) => setTimeout(resolveWait, 500));
  }
  throw new Error(`Timed out waiting for experiment ${experimentId} to finish.`);
}

async function main() {
  assert.ok(existsSync(resolve(repoRoot, "services/mcp/dist/bridge.js")), "build @alter/mcp before running this script");
  assert.ok(existsSync(cliPath), "Alter CLI entry point is missing");
  const workDirectory = mkdtempSync(join(tmpdir(), "alter-mcp-engine-e2e-"));
  let model;
  const artifactPathHolder = { path: "" };
  apiKey = randomBytes(32).toString("base64url");
  const authenticatedService = new AlterMcpService({ apiKeys: [{ id: "mcp-engine-e2e", key: apiKey }] });
  const app = createAlterMcpHttpServer(authenticatedService);
  let bridge;
  let client;
  let transport;
  let succeeded = false;

  try {
    model = chooseModel(workDirectory);
    const address = await app.listen(0, "127.0.0.1");
    const baseUrl = `http://127.0.0.1:${address.port}`;
    client = new Client({ name: "alter-mcp-engine-e2e", version: "0.1.0" }, { capabilities: {} });
    transport = new StreamableHTTPClientTransport(new URL(`${baseUrl}/mcp`), {
      requestInit: { headers: { Authorization: `Bearer ${apiKey}` }, redirect: "error" },
    });
    await client.connect(transport);

    bridge = spawn(process.execPath, [
      resolve(repoRoot, "services/mcp/dist/bridge.js"),
      "--url", baseUrl,
      "--model", model.path,
      "--engine-source", engineSource,
      "--poll-ms", "250",
    ], {
      cwd: repoRoot,
      env: { ...process.env, ALTER_MCP_API_KEY: apiKey, ALTER_ENGINE_PYTHONPATH: engineSource },
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
    });
    bridge.stdout.on("data", (chunk) => { bridgeLogs = appendBounded(bridgeLogs, chunk); });
    bridge.stderr.on("data", (chunk) => { bridgeLogs = appendBounded(bridgeLogs, chunk); });
    bridge.on("error", (error) => { bridgeLogs = appendBounded(bridgeLogs, error.message); });

    const { sessionId, modelId } = await waitForConnectedModel(client, bridge, model.path);
    const modelInfo = await callTool(client, "alter_get_model_info", { sessionId, modelId });
    const manifest = modelInfo.manifest;
    const manifestTensorAliases = new Set([
      intervention.tensorName,
      intervention.tensorName.startsWith("transformer.") ? intervention.tensorName.slice("transformer.".length) : `transformer.${intervention.tensorName}`,
    ]);
    const maskTensor = manifest.tensors.find((tensor) => manifestTensorAliases.has(tensor.name));
    assert.ok(manifest.supportedOperations.includes("weight-masking"), "registered model must advertise weight-masking");
    assert.ok(maskTensor, `model does not contain ${intervention.tensorName}`);
    assert.ok(maskTensor.shape.length >= 2, "weight-mask target must have rank at least two");
    assert.ok(intervention.flatIndex < maskTensor.elementCount, "weight-mask index must be in range");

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
    await waitForCompletion(client, sessionId, draft.experimentId, bridge, model.path);

    const resultResponse = await callTool(client, "alter_get_experiment_result", { sessionId, experimentId: draft.experimentId });
    assert.equal(resultResponse.output.kind, "experiment");
    const result = resultResponse.output.result;
    assert.equal(result.experimentId, draft.experimentId);
    assert.equal(result.baseline.metric, evaluation.metric);
    assert.equal(result.modified.metric, evaluation.metric);
    assert.equal(result.baseline.examples.length, evaluation.examples.length);
    assert.equal(result.modified.examples.length, evaluation.examples.length);
    assert.notEqual(result.baseline.examples[0].targetTokenId, result.baseline.examples[0].negativeTokenId);
    assert.equal(result.baseline.examples[0].negativeTokenId, result.modified.examples[0].negativeTokenId);
    assert.ok(Number.isFinite(result.baseline.value));
    assert.ok(Number.isFinite(result.modified.value));

    const exported = await callTool(client, "alter_export_experiment", { sessionId, experimentId: draft.experimentId });
    const artifact = exported.artifact;
    assert.equal(exported.experimentId, draft.experimentId);
    assert.equal(artifact.artifactId, `${draft.experimentId}.alter`);
    assert.equal(artifact.result.experimentId, draft.experimentId);
    assert.equal(artifact.model.modelId, modelId);
    assert.equal(artifact.evaluation.metric, evaluation.metric);
    assert.deepEqual(artifact.evaluation, evaluation);
    assert.deepEqual(artifact.interventions, [intervention]);
    assert.deepEqual(artifact.result, result);

    const resolvedTemp = resolve(tmpdir());
    artifactPathHolder.path = join(workDirectory, `${draft.experimentId}.alter.json`);
    assert.ok(resolve(artifactPathHolder.path).startsWith(`${resolvedTemp}${sep}`), "exported artifact must stay under the OS temp directory");
    writeFileSync(artifactPathHolder.path, `${JSON.stringify(artifact, null, 2)}\n`, { encoding: "utf8", flag: "wx" });
    const verify = spawnSync(process.execPath, [cliPath, "experiment", "verify", artifactPathHolder.path, "--json"], {
      cwd: repoRoot,
      env: { ...process.env, PYTHONPATH: [engineSource, process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
      encoding: "utf8",
      windowsHide: true,
      timeout: 30_000,
    });
    if (verify.error || verify.status !== 0) throw new Error(`CLI artifact verification failed: ${redact(verify.stderr || verify.error?.message || `exit ${verify.status}`, model.path)}`);
    const verified = JSON.parse(verify.stdout);
    assert.equal(verified.valid, true);
    assert.equal(verified.artifactId, artifact.artifactId);
    assert.equal(verified.experimentId, draft.experimentId);

    succeeded = true;
    const metrics = {
      metric: evaluation.metric,
      baseline: result.baseline.value,
      modified: result.modified.value,
      deltaMean: result.metrics.deltaMean,
      targetTokenId: result.baseline.examples[0].targetTokenId,
      negativeTokenId: result.baseline.examples[0].negativeTokenId,
    };
    process.stdout.write(`${JSON.stringify({
      status: "passed",
      modelSource: model.source,
      modelId,
      sessionId,
      experimentId: draft.experimentId,
      artifactId: artifact.artifactId,
      artifactPath: artifactPathHolder.path,
      verification: "alter experiment verify passed",
      metrics,
      files: [artifactPathHolder.path],
    }, null, 2)}\n`);
  } finally {
    if (client) await client.close().catch(() => undefined);
    if (transport) await transport.close().catch(() => undefined);
    await stopBridge(bridge);
    await app.close().catch(() => undefined);
    if (!succeeded) rmSync(workDirectory, { recursive: true, force: true });
  }
}

try {
  await main();
} catch (error) {
  const message = error instanceof Error ? error.message : String(error);
  process.stderr.write(`MCP-engine E2E failed: ${redact(message, preferredModelPath)}\n`);
  if (bridgeLogs) process.stderr.write(`${redact(bridgeLogs, preferredModelPath)}\n`);
  process.exitCode = 1;
}
