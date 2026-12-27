import { spawn, type ChildProcess } from "node:child_process";
import { randomBytes } from "node:crypto";
import { lstat, mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { basename, delimiter, dirname, resolve, join } from "node:path";
import { homedir, tmpdir } from "node:os";
import { fileURLToPath, pathToFileURL } from "node:url";
import { appendBoundedProgress, bindArtifactToQueuedExperiment, isExpiredSessionResponse, terminateChildAndWait } from "./bridge-runtime.js";
import {
  ALTER_SCHEMA_VERSION,
  isEngineErrorCode,
  validateExperimentArtifact,
  validateExperimentResult,
  validateCheckpointExportResultV1,
  validateOptimizationResult,
  validateModelManifest,
  type EngineError,
  type ExperimentSpec,
  type CheckpointExportRequestV1,
  type OptimizationRequest,
  type ModelManifest,
} from "@alter/shared";
import type { McpJob, PublicJobStatus, ScanRequest } from "./types.js";

let activeChild: ChildProcess | undefined;

interface BridgeOptions {
  baseUrl: string;
  apiKey: string;
  modelPaths: string[];
  pythonCommand: string;
  pythonPrefix: string[];
  engineSource: string;
  pollMs: number;
  exportRoot: string;
}

interface ConnectedModel {
  id: string;
  engineModelId: string;
  localPath: string;
  manifest: ModelManifest;
}

interface ConnectedSession {
  sessionId: string;
  token: string;
  bridgeBasePath: string;
}

class BridgeError extends Error {
  constructor(message: string, readonly code: EngineError["code"] = "INTERNAL_ERROR", readonly retryable = false, readonly statusCode?: number) {
    super(message);
    this.name = "BridgeError";
  }
}

function parseArgs(args: string[], env: NodeJS.ProcessEnv): BridgeOptions {
  let baseUrl = "";
  const modelPaths: string[] = [];
  let pythonCommand = env.ALTER_PYTHON ?? (process.platform === "win32" ? "py" : "python3");
  let pythonPrefix = process.platform === "win32" && !env.ALTER_PYTHON ? ["-3"] : [];
  let engineSource = env.ALTER_ENGINE_PYTHONPATH ?? resolve(dirnameOfBridge(), "../../../packages/engine/src");
  let pollMs = 750;
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    const value = args[i + 1];
    if (arg === "--url" && value) { baseUrl = value; i += 1; }
    else if (arg === "--model" && value) { modelPaths.push(resolve(value)); i += 1; }
    else if (arg === "--python" && value) { pythonCommand = value; pythonPrefix = []; i += 1; }
    else if (arg === "--python-arg" && value) { pythonPrefix.push(value); i += 1; }
    else if (arg === "--engine-source" && value) { engineSource = resolve(value); i += 1; }
    else if (arg === "--poll-ms" && value && /^\d+$/.test(value)) { pollMs = Number(value); i += 1; }
    else if (arg === "--help" || arg === "-h") {
      printBridgeHelp();
      process.exit(0);
    } else throw new Error(`Unknown or incomplete option: ${arg}`);
  }
  if (!baseUrl) throw new Error("--url is required.");
  const parsed = new URL(baseUrl);
  if (!new Set(["http:", "https:"]).has(parsed.protocol)) throw new Error("--url must use http or https.");
  if (parsed.protocol === "http:" && !new Set(["localhost", "127.0.0.1", "[::1]"]).has(parsed.hostname)) {
    throw new Error("Use HTTPS for non-local MCP service URLs so API and bridge tokens are encrypted in transit.");
  }
  if (modelPaths.length === 0) throw new Error("At least one --model path is required.");
  if (modelPaths.length > 4) throw new Error("The bridge supports at most four models in one session.");
  if (new Set(modelPaths).size !== modelPaths.length) throw new Error("A model path may be registered only once per session.");
  if (!Number.isSafeInteger(pollMs) || pollMs < 250 || pollMs > 15_000) throw new Error("--poll-ms must be between 250 and 15000.");
  const apiKey = env.ALTER_MCP_API_KEY;
  if (!apiKey || apiKey.length < 32) throw new Error("Set ALTER_MCP_API_KEY to the account API key; do not pass it on the command line.");
  const exportRoot = env.ALTER_MCP_EXPORT_ROOT ? resolve(env.ALTER_MCP_EXPORT_ROOT) : checkpointExportRoot();
  return { baseUrl: parsed.toString().replace(/\/$/, ""), apiKey, modelPaths, pythonCommand, pythonPrefix, engineSource: resolve(engineSource), pollMs, exportRoot };
}

function printBridgeHelp(): void {
  process.stdout.write(`Alter local MCP bridge

Usage:
  npm --workspace services/mcp run bridge -- --url <MCP service URL> --model <local model path> [options]

Required:
  --url <url>             Alter MCP service, including http://localhost:8787
  --model <path>          Local Safetensors model path (repeat up to four times)

Options:
  --python <command>      Python interpreter (defaults to ALTER_PYTHON, py -3 on Windows, python3 elsewhere)
  --python-arg <arg>      Add one interpreter argument (repeatable)
  --engine-source <path>  alter_engine source directory (defaults to packages/engine/src)
  --poll-ms <250..15000>  Job poll interval (default 750)
  ALTER_MCP_EXPORT_ROOT  Local export root (default ~/.alter/exports); paths are never accepted from MCP callers

Authentication:
  Set ALTER_MCP_API_KEY in the environment. The key is not accepted on the command line or printed.
`);
}

function dirnameOfBridge(): string {
  return fileURLToPath(new URL(".", import.meta.url));
}

function wait(ms: number): Promise<void> {
  return new Promise((resolveWait) => setTimeout(resolveWait, ms));
}

function createOpaqueModelId(): string {
  return `mdl_${randomBytes(16).toString("hex")}`;
}

function sanitizedDisplayName(modelPath: string): string {
  const leaf = basename(modelPath.replace(/[\\/]+$/, ""));
  return leaf && !/[\\/\r\n\0]/.test(leaf) ? leaf.slice(0, 120) : "Local model";
}

function bridgeEnvironment(engineSource: string): NodeJS.ProcessEnv {
  const existing = process.env.PYTHONPATH;
  const childEnvironment = { ...process.env };
  delete childEnvironment.ALTER_MCP_API_KEY;
  delete childEnvironment.ALTER_MCP_API_KEYS;
  return {
    ...childEnvironment,
    PYTHONPATH: [engineSource, existing].filter(Boolean).join(delimiter),
    PYTHONUNBUFFERED: "1",
  };
}

function runEngine(options: BridgeOptions, args: string[], signalHandlers?: { onChild?: (child: ChildProcess, closed: Promise<unknown>) => void; onStderrChunk?: (chunk: string) => void; allowFailure?: boolean }, timeoutMs = 120_000): Promise<{ stdout: string; stderr: string }> {
  const child = spawn(options.pythonCommand, [...options.pythonPrefix, "-m", "alter_engine.cli", ...args], {
    env: bridgeEnvironment(options.engineSource),
    windowsHide: true,
    stdio: ["ignore", "pipe", "pipe"],
  });
  let resolveClosed!: () => void;
  const closed = new Promise<void>((resolveClosedPromise) => { resolveClosed = resolveClosedPromise; });
  child.once("close", resolveClosed);
  signalHandlers?.onChild?.(child, closed);
  activeChild = child;
  return new Promise((resolveRun, rejectRun) => {
    let stdout = "";
    let stderr = "";
    let stdoutBytes = 0;
    let stderrBytes = 0;
    let timedOut = false;
    let outputLimitHit = false;
    const timeoutId = setTimeout(() => {
      timedOut = true;
      void terminateChildAndWait(child, closed);
    }, timeoutMs);
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      stdoutBytes += Buffer.byteLength(chunk, "utf8");
      if (stdoutBytes > 1024 * 1024) { outputLimitHit = true; void terminateChildAndWait(child, closed); return; }
      stdout += chunk;
    });
    child.stderr.on("data", (chunk: string) => {
      stderrBytes += Buffer.byteLength(chunk, "utf8");
      if (stderrBytes <= 64 * 1024) stderr += chunk;
      signalHandlers?.onStderrChunk?.(chunk);
    });
    child.once("error", (error) => {
      clearTimeout(timeoutId);
      if (activeChild === child) activeChild = undefined;
      rejectRun(new BridgeError(`Could not start the Python engine: ${error.message}`, "BACKEND_UNAVAILABLE", true));
    });
    child.once("close", (code, signal) => {
      clearTimeout(timeoutId);
      if (activeChild === child) activeChild = undefined;
      if (outputLimitHit) rejectRun(new BridgeError("The local engine exceeded the 1 MiB output capture limit.", "MEMORY_BUDGET_EXCEEDED"));
      else if (timedOut) rejectRun(new BridgeError("The local engine command exceeded its deadline.", "EXPERIMENT_TIMEOUT", true));
      else if (code === 0 || signalHandlers?.allowFailure) resolveRun({ stdout, stderr });
      else {
        if (process.env.ALTER_MCP_BRIDGE_DEBUG === "1" && stderr.trim()) {
          const redactedStderr = options.modelPaths.reduce((value, modelPath) => redactPath(value, modelPath), stderr)
            .replace(/[\r\n\t]+/g, " ")
            .slice(0, 1_200);
          if (redactedStderr) process.stderr.write(`[alter-mcp-bridge] Native CLI stderr: ${redactedStderr}\n`);
        }
        rejectRun(engineFailure(stderr, code, signal));
      }
    });
  });
}

function redactPath(message: string, modelPath: string): string {
  const normalized = modelPath.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return message.replace(new RegExp(normalized, "gi"), "[local model path]").replace(/(?:[A-Za-z]:\\|\\\\|\/)(?:[^\s"'<>|]+[\\/]?)+/g, "[local path]");
}

function redactExactPath(message: string, modelPath: string): string {
  const normalized = modelPath.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return message.replace(new RegExp(normalized, "gi"), "[local model path]");
}

function engineFailure(stderr: string, code: number | null, signal: NodeJS.Signals | null): BridgeError {
  const trimmed = stderr.trim();
  try {
    const parsed = JSON.parse(trimmed) as { error?: unknown };
    if (parsed.error && typeof parsed.error === "object") {
      const source = parsed.error as Record<string, unknown>;
      const errorCode = isEngineErrorCode(source.code) ? source.code : "INTERNAL_ERROR";
      const message = typeof source.message === "string" ? source.message : "The local engine failed.";
      return new BridgeError(message, errorCode, Boolean(source.retryable));
    }
  } catch { /* stdout/stderr are not required to be JSON on every Python failure. */ }
  if (signal === "SIGINT" || signal === "SIGTERM") return new BridgeError("The local engine process was cancelled.", "EXPERIMENT_CANCELLED");
  return new BridgeError(`The local engine command failed (exit ${code ?? signal ?? "unknown"}).`, "INTERNAL_ERROR", false);
}

function parseJson<T>(source: string, description: string): T {
  try {
    return JSON.parse(source) as T;
  } catch {
    throw new BridgeError(`The local engine returned invalid JSON for ${description}.`, "INTERNAL_ERROR");
  }
}

async function requestJson<T>(url: string, token: string, init: RequestInit = {}): Promise<T | undefined> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);
  headers.set("Content-Type", "application/json");
  const response = await fetch(url, {
    ...init,
    redirect: "error",
    headers,
    signal: init.signal ?? AbortSignal.timeout(30_000),
  });
  if (response.status === 204) return undefined;
  const raw = await response.text();
  let payload: unknown;
  try { payload = raw ? JSON.parse(raw) as unknown : undefined; } catch { payload = undefined; }
  if (!response.ok) {
    const error = payload && typeof payload === "object" && "error" in payload ? (payload as { error?: { code?: unknown; message?: unknown } }).error : undefined;
    const message = typeof error?.message === "string" ? error.message : `Bridge request failed with HTTP ${response.status}.`;
    const code = typeof error?.code === "string" && isEngineErrorCode(error.code) ? error.code : "INTERNAL_ERROR";
    throw new BridgeError(message, code, response.status >= 500 || response.status === 429, response.status);
  }
  return payload as T | undefined;
}

async function createSession(options: BridgeOptions): Promise<ConnectedSession> {
  const response = await fetch(`${options.baseUrl}/bridge/sessions`, {
    method: "POST",
    redirect: "error",
    headers: { Authorization: `Bearer ${options.apiKey}`, "Content-Type": "application/json" },
    body: "{}",
    signal: AbortSignal.timeout(30_000),
  });
  const text = await response.text();
  if (!response.ok) throw new Error(`Could not create an MCP bridge session (HTTP ${response.status}): ${text.slice(0, 500)}`);
  options.apiKey = "";
  const payload = parseJson<{ session: { sessionId: string }; bridgeToken: string; bridgeBasePath: string }>(text, "session creation");
  if (!payload.session?.sessionId || !payload.bridgeToken || !payload.bridgeBasePath) throw new Error("The MCP service returned an incomplete bridge session.");
  return { sessionId: payload.session.sessionId, token: payload.bridgeToken, bridgeBasePath: payload.bridgeBasePath };
}

async function inspectModels(options: BridgeOptions): Promise<ConnectedModel[]> {
  const doctor = await runEngine(options, ["doctor", "--json"], { allowFailure: true });
  const health = parseJson<Record<string, unknown>>(doctor.stdout, "doctor");
  if (health.nativeBackendAvailable !== true) throw new BridgeError("The native Python backend is not available. Install the engine optional dependencies before connecting MCP.", "BACKEND_UNAVAILABLE", true);
  const connected: ConnectedModel[] = [];
  for (const localPath of options.modelPaths) {
    let output: { stdout: string; stderr: string };
    try {
      output = await runEngine(options, ["model", "inspect", localPath, "--max-model-bytes", String(10 * 1024 ** 3), "--json"]);
    } catch (error) {
      const failure = error instanceof BridgeError ? error : new BridgeError("Local model inspection failed.", "MODEL_INVALID");
      throw new BridgeError(redactPath(failure.message, localPath), failure.code, failure.retryable);
    }
    const raw = parseJson<unknown>(output.stdout, "model inspection");
    const validation = validateModelManifest(raw);
    if (!validation.valid || !validation.value) throw new BridgeError("The local engine returned a model manifest that does not match the Alter v1 contract.", "MODEL_INVALID");
    const modelId = createOpaqueModelId();
    const manifest: ModelManifest = {
      ...validation.value,
      modelId,
      displayName: sanitizedDisplayName(localPath),
    };
    connected.push({ id: modelId, engineModelId: validation.value.modelId, localPath, manifest });
  }
  return connected;
}

async function registerModels(options: BridgeOptions, session: ConnectedSession, models: ConnectedModel[]): Promise<void> {
  for (const model of models) {
    await requestJson(`${options.baseUrl}${session.bridgeBasePath}/models`, session.token, { method: "POST", body: JSON.stringify({ ...model.manifest, nativeModelId: model.engineModelId }) });
  }
}

export function operationArgs(job: McpJob, modelPath: string, directory: string, exportRoot = checkpointExportRoot()): string[] {
  const budget = job.request && typeof job.request === "object" && "resourceBudget" in job.request
    ? (job.request as unknown as { resourceBudget: Record<string, number> }).resourceBudget
    : undefined;
  const modelLimit = budget?.maxModelBytes ?? 10 * 1024 ** 3;
  const cpuLimit = budget?.maxCpuBytes ?? 8 * 1024 ** 3;
  const contextLimit = budget?.maxContextTokens ?? 1024;
  const examplesLimit = budget?.maxEvaluationExamples ?? 8;
  const passesLimit = budget?.maxForwardPasses ?? 96;
  const timeoutSeconds = Math.max(1, Math.floor((budget?.maxOperationMs ?? 120_000) / 1000));
  if (job.operation === "get_tensor_stats") {
    const request = job.request as { tensorName: string; maxElements: number };
    return ["model", "stats", modelPath, "--tensor", request.tensorName, "--max-elements", String(request.maxElements), "--max-model-bytes", String(modelLimit), "--json"];
  }
  if (job.operation === "run_experiment") {
    const spec = job.request as ExperimentSpec;
    const intervention = spec.interventions[0];
    if (!intervention) throw new BridgeError("Experiment must contain exactly one intervention.", "INVALID_REQUEST");
    const evaluationPath = join(directory, "evaluation.json");
    const artifactPath = join(directory, "artifact.json");
    const args = ["experiment", "run", modelPath, "--evaluation", evaluationPath, "--intervention", intervention.kind, "--output", artifactPath, "--device", "cpu", "--max-model-bytes", String(modelLimit), "--max-memory", String(cpuLimit), "--max-context", String(contextLimit), "--max-examples", String(examplesLimit), "--max-forward-passes", String(passesLimit), "--timeout", String(timeoutSeconds), "--json"];
    if (intervention.kind !== "weight-masking") {
      if (!Number.isSafeInteger(intervention.layer) || intervention.layer! < 0) throw new BridgeError("The experiment intervention requires a valid layer.", "INVALID_REQUEST");
      args.push("--layer", String(intervention.layer));
    }
    if (intervention.kind === "mlp-channel-ablation") args.push("--channel", String(intervention.neuron));
    else if (intervention.kind === "attention-head-ablation") args.push("--head", String(intervention.head));
    else if (intervention.kind === "layer-contribution-ablation" || intervention.kind === "activation-scaling") args.push("--component", String(intervention.component));
    if (intervention.kind === "activation-scaling") args.push("--scale", String(intervention.scale));
    if (intervention.kind === "weight-masking") {
      if (typeof intervention.tensorName !== "string" || !intervention.tensorName || !Number.isSafeInteger(intervention.flatIndex) || intervention.flatIndex! < 0) {
        throw new BridgeError("weight-masking requires a tensorName and a non-negative flatIndex.", "INVALID_REQUEST");
      }
      args.push("--tensor", intervention.tensorName, "--flat-index", String(intervention.flatIndex));
      if (intervention.maskValue !== undefined) args.push("--mask-value", String(intervention.maskValue));
    }
    if (intervention.tokenPositions?.length) args.push("--token-positions", ...intervention.tokenPositions.map(String));
    return args;
  }
  if (job.operation === "optimize_model") {
    const requestPath = join(directory, "optimization-request.json");
    return ["experiment", "optimize", modelPath, "--request", requestPath, "--device", "cpu", "--json"];
  }
  if (job.operation === "export_checkpoint") {
    const request = job.request as CheckpointExportRequestV1;
    if (!job.checkpointExportContext) throw new BridgeError("Checkpoint export request is missing its validated optimization context.", "INVALID_REQUEST");
    const destination = checkpointExportDestination(job.sessionId, request.destinationName, exportRoot);
    return ["experiment", "export-checkpoint", modelPath,
      "--request", join(directory, "optimization-request.json"),
      "--result", join(directory, "optimization-result.json"),
      "--destination", destination,
      "--export-id", request.exportId,
      "--json"];
  }
  const request = job.request as ScanRequest;
  const evaluationPath = join(directory, "evaluation.json");
  const args = ["experiment", "scan", modelPath, "--evaluation", evaluationPath, "--component", request.component, "--max-components", String(request.maxCandidates), "--device", "cpu", "--max-model-bytes", String(request.resourceBudget.maxModelBytes), "--max-memory", String(request.resourceBudget.maxCpuBytes), "--max-context", String(request.resourceBudget.maxContextTokens), "--max-examples", String(request.resourceBudget.maxEvaluationExamples), "--max-forward-passes", String(request.resourceBudget.maxForwardPasses), "--timeout", String(timeoutSeconds), "--json"];
  if (request.layer !== undefined) args.push("--layer", String(request.layer));
  return args;
}

export function checkpointExportRoot(home = homedir()): string {
  return join(resolve(home), ".alter", "exports");
}

export function checkpointExportDestination(sessionId: string, destinationName: string, exportRoot = checkpointExportRoot()): string {
  if (!/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(sessionId)) {
    throw new BridgeError("Checkpoint export session identifier is invalid.", "INVALID_REQUEST");
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$/.test(destinationName) || destinationName.endsWith(".") || /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?$/i.test(destinationName)) {
    throw new BridgeError("Checkpoint export destinationName must be a safe basename.", "INVALID_REQUEST");
  }
  const sessionRoot = resolve(exportRoot, sessionId);
  const destination = resolve(sessionRoot, destinationName);
  if (dirname(destination) !== sessionRoot) throw new BridgeError("Checkpoint export destination escaped the configured export root.", "INVALID_REQUEST");
  return destination;
}

export async function ensureCheckpointExportTarget(sessionId: string, destinationName: string, home = homedir(), configuredExportRoot?: string): Promise<string> {
  const userHome = resolve(home);
  const alterRoot = join(userHome, ".alter");
  const exportRoot = configuredExportRoot ? resolve(configuredExportRoot) : checkpointExportRoot(userHome);
  const sessionRoot = join(exportRoot, sessionId);
  const ensureOwnedDirectory = async (path: string): Promise<void> => {
    try {
      const info = await lstat(path);
      if (!info.isDirectory() || info.isSymbolicLink()) throw new BridgeError("The local checkpoint export directory must be a real directory, not a symlink.", "INVALID_REQUEST");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      await mkdir(path, { mode: 0o700 });
      const info = await lstat(path);
      if (!info.isDirectory() || info.isSymbolicLink()) throw new BridgeError("The local checkpoint export directory must be a real directory.", "INVALID_REQUEST");
    }
  };
  if (!configuredExportRoot) await ensureOwnedDirectory(alterRoot);
  await ensureOwnedDirectory(exportRoot);
  if (!/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(sessionId)) {
    throw new BridgeError("Checkpoint export session identifier is invalid.", "INVALID_REQUEST");
  }
  await ensureOwnedDirectory(sessionRoot);
  const destination = checkpointExportDestination(sessionId, destinationName, exportRoot);
  try {
    await lstat(destination);
    throw new BridgeError("The checkpoint export destination already exists; choose a new destinationName.", "INVALID_REQUEST");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }
  return destination;
}

function redactObjectStrings(value: unknown, modelPath: string): unknown {
  if (typeof value === "string") return redactExactPath(value, modelPath);
  if (Array.isArray(value)) return value.map((item) => redactObjectStrings(item, modelPath));
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, redactObjectStrings(item, modelPath)]));
  return value;
}

async function parseCliOutput(job: McpJob, output: string, model: ConnectedModel, artifactPath?: string): Promise<unknown> {
  const envelope = parseJson<Record<string, unknown>>(output, `${job.operation} result`);
  if (job.operation === "get_tensor_stats") return { output: { kind: "tensor-stats", stats: envelope } };
  if (job.operation === "run_experiment") {
    const resultValidation = validateExperimentResult(envelope.result);
    if (!resultValidation.valid || !resultValidation.value) throw new BridgeError("The local engine returned an invalid experiment result.", "INTERNAL_ERROR");
    const result = { ...resultValidation.value, experimentId: job.experimentId };
    const artifactSource = artifactPath;
    if (!artifactSource) throw new BridgeError("Experiment artifact path was not created by the local bridge.", "INTERNAL_ERROR");
    const artifactInfo = await stat(artifactSource);
    if (artifactInfo.size > 1024 * 1024) throw new BridgeError("The local experiment artifact exceeds the 1 MiB transfer limit.", "MEMORY_BUDGET_EXCEEDED");
    const artifactText = await readFile(artifactSource, "utf8");
    const rawArtifact = parseJson<unknown>(artifactText, "experiment artifact");
    const artifactValidation = validateExperimentArtifact(rawArtifact);
    if (!artifactValidation.valid || !artifactValidation.value) throw new BridgeError("The local engine wrote an invalid experiment artifact.", "INTERNAL_ERROR");
    const artifact = bindArtifactToQueuedExperiment(artifactValidation.value, job.experimentId, model.id, result);
    return { output: redactObjectStrings({ kind: "experiment", result, artifact }, model.localPath) as { output: unknown } };
  }
  if (job.operation === "optimize_model") {
    const resultValidation = validateOptimizationResult(envelope.result);
    if (!resultValidation.valid || !resultValidation.value) throw new BridgeError("The local engine returned an invalid optimization result.", "INTERNAL_ERROR");
    const request = job.request as OptimizationRequest;
    const result = resultValidation.value;
    if (result.optimizationId !== job.experimentId || result.modelId !== model.engineModelId || request.modelId !== model.id) {
      throw new BridgeError("The local engine returned an optimization result for a different model or request.", "INTERNAL_ERROR");
    }
    return { output: { kind: "optimization", result: { ...result, modelId: request.modelId } } };
  }
  if (job.operation === "export_checkpoint") {
    const validation = validateCheckpointExportResultV1(envelope.result ?? envelope);
    if (!validation.valid || !validation.value) throw new BridgeError("The local engine returned an invalid checkpoint export receipt or history.", "INTERNAL_ERROR");
    const request = job.request as CheckpointExportRequestV1;
    const result = validation.value;
    if (result.exportId !== request.exportId || result.modelId !== model.engineModelId || result.optimizationId !== request.optimizationId) {
      throw new BridgeError("The local engine returned an export receipt for a different queued request.", "INTERNAL_ERROR");
    }
    return {
      output: {
        kind: "checkpoint-export",
        result: {
          ...result,
          modelId: request.modelId,
          history: { ...result.history, modelId: request.modelId },
        },
      },
    };
  }
  const rawResult = envelope.result as Record<string, unknown>;
  if (!rawResult || typeof rawResult !== "object") throw new BridgeError("The local engine returned an invalid component scan result.", "INTERNAL_ERROR");
  return redactObjectStrings({ output: { kind: "component-scan", result: { ...rawResult, modelId: model.id } } }, model.localPath);
}

async function postCompletion(options: BridgeOptions, session: ConnectedSession, job: McpJob, payload: unknown): Promise<void> {
  await requestJson(`${options.baseUrl}${session.bridgeBasePath}/jobs/${job.jobId}/complete`, session.token, { method: "POST", body: JSON.stringify(payload) });
}

async function executeJob(options: BridgeOptions, session: ConnectedSession, job: McpJob, models: Map<string, ConnectedModel>): Promise<void> {
  const modelId = (job.request as { modelId?: string }).modelId;
  const model = typeof modelId === "string" ? models.get(modelId) : undefined;
  if (!model) {
    await postCompletion(options, session, job, { error: { schemaVersion: ALTER_SCHEMA_VERSION, code: "SESSION_NOT_CONNECTED", message: "The local bridge does not have this model registered.", retryable: false } });
    return;
  }
  let child: ChildProcess | undefined;
  let childClosed: Promise<unknown> | undefined;
  let cancelled = false;
  const workDirectory = await mkdtemp(join(tmpdir(), "alter-mcp-"));
  try {
    if (job.operation === "optimize_model") {
      const request = job.request as OptimizationRequest;
      await writeFile(join(workDirectory, "optimization-request.json"), JSON.stringify({ ...request, modelId: model.engineModelId }), { encoding: "utf8", flag: "wx" });
    } else if (job.operation === "export_checkpoint") {
      const context = job.checkpointExportContext;
      if (!context) throw new BridgeError("Checkpoint export job is missing its private optimization context.", "INVALID_REQUEST");
      await writeFile(join(workDirectory, "optimization-request.json"), context.requestJson, { encoding: "utf8", flag: "wx", mode: 0o600 });
      await writeFile(join(workDirectory, "optimization-result.json"), context.resultJson, { encoding: "utf8", flag: "wx", mode: 0o600 });
      await ensureCheckpointExportTarget(job.sessionId, (job.request as CheckpointExportRequestV1).destinationName, homedir(), options.exportRoot);
    } else if (job.operation !== "get_tensor_stats") {
      const request = job.request as ExperimentSpec | ScanRequest;
      await writeFile(join(workDirectory, "evaluation.json"), JSON.stringify(request.evaluation), { encoding: "utf8", flag: "wx" });
    }
    const args = operationArgs(job, model.localPath, workDirectory, options.exportRoot);
    const artifactPath = job.operation === "run_experiment" ? join(workDirectory, "artifact.json") : undefined;
    const deadlineMs = (() => {
      const budget = (job.request as { resourceBudget?: { maxOperationMs?: number } }).resourceBudget;
      return Math.max(1, budget?.maxOperationMs ?? 120_000);
    })();
    let timeoutId: NodeJS.Timeout | undefined;
    let watchId: NodeJS.Timeout | undefined;
    let cancelReason: "cancel" | "timeout" | undefined;
    let watchInFlight = false;
    let progressBuffer = "";
    let progressChain = Promise.resolve();
    const cancelRequested = async () => {
      try {
        const current = await requestJson<PublicJobStatus>(`${options.baseUrl}${session.bridgeBasePath}/jobs/${job.jobId}/status`, session.token, { method: "GET", signal: AbortSignal.timeout(5_000) });
        return current?.cancelRequested === true || current?.status === "cancelled" || current?.status === "expired";
      } catch (error) {
        if (error instanceof BridgeError && isExpiredSessionResponse(error.statusCode, error.code)) return true;
        return false;
      }
    };
    const childPromise = runEngine(options, args, {
      onChild: (process, closed) => { child = process; childClosed = closed; },
      onStderrChunk: (chunk) => {
        const parsed = appendBoundedProgress(progressBuffer, chunk);
        progressBuffer = parsed.pending;
        const lines = parsed.lines;
        for (const line of lines) {
          if (job.operation === "optimize_model") {
            const match = /^alter optimize progress:\s*(\{.*\})$/.exec(line.trim());
            if (!match) continue;
            let event: Record<string, unknown>;
            try {
              const value: unknown = JSON.parse(match[1]);
              if (!value || typeof value !== "object" || Array.isArray(value)) continue;
              event = value as Record<string, unknown>;
            } catch {
              continue;
            }
            const budget = (job.request as OptimizationRequest).resourceBudget;
            if (!Number.isSafeInteger(event.forwardPasses) || (event.forwardPasses as number) < 0 || (event.forwardPasses as number) > budget.maxForwardPasses) continue;
            const stage = typeof event.stage === "string" ? event.stage : "optimization";
            const phase = stage === "development-candidate-completed"
              ? `development ${event.iteration}/${(job.request as OptimizationRequest).maxIterations}, candidate ${event.candidateIndex}/${event.candidateCount}`
              : stage === "held-out-gate-start"
                ? "held-out gate"
                : stage === "held-out-gate-completed"
                  ? "held-out gate complete"
                  : "development search";
            const update = { completedSteps: event.forwardPasses as number, totalSteps: budget.maxForwardPasses, phase };
            progressChain = progressChain.then(() => requestJson(`${options.baseUrl}${session.bridgeBasePath}/jobs/${job.jobId}/progress`, session.token, { method: "POST", body: JSON.stringify(update), signal: AbortSignal.timeout(5_000) }).then(() => undefined).catch(() => undefined));
            continue;
          }
          const match = /^(?:Experiment|Scan) progress:\s*(\d+)\/(\d+)/.exec(line.trim());
          if (!match) continue;
          const update = { completedSteps: Number(match[1]), totalSteps: Number(match[2]), phase: "forward passes" };
          progressChain = progressChain.then(() => requestJson(`${options.baseUrl}${session.bridgeBasePath}/jobs/${job.jobId}/progress`, session.token, { method: "POST", body: JSON.stringify(update), signal: AbortSignal.timeout(5_000) }).then(() => undefined).catch(() => undefined));
        }
      },
    }, deadlineMs + 5_000);
    const monitorPromise = new Promise<void>((resolveMonitor) => {
      watchId = setInterval(() => {
        if (watchInFlight || cancelReason) return;
        watchInFlight = true;
        void cancelRequested().then((requested) => {
          if (requested && child && !cancelReason) {
            cancelReason = "cancel";
            cancelled = true;
            if (childClosed) void terminateChildAndWait(child, childClosed);
            resolveMonitor();
          }
        }).finally(() => { watchInFlight = false; });
      }, 500);
      timeoutId = setTimeout(() => {
        if (child && !cancelReason) {
          cancelReason = "timeout";
          cancelled = true;
          child.kill();
        }
        resolveMonitor();
      }, deadlineMs);
    });
    const outcome = await Promise.race([
      childPromise.then((value) => ({ kind: "completed" as const, value }), (error: unknown) => ({ kind: "error" as const, error })),
      monitorPromise.then(() => ({ kind: "monitor" as const })),
    ]);
    if (timeoutId) clearTimeout(timeoutId);
    if (watchId) clearInterval(watchId);
    await progressChain;
    if (cancelled) {
      await childPromise.catch(() => undefined);
      await postCompletion(options, session, job, cancelReason === "timeout"
        ? { error: { schemaVersion: ALTER_SCHEMA_VERSION, code: "EXPERIMENT_TIMEOUT", message: "The local engine operation exceeded its deadline.", retryable: true } }
        : { error: { schemaVersion: ALTER_SCHEMA_VERSION, code: "EXPERIMENT_CANCELLED", message: "The local engine operation was cancelled.", retryable: false } });
      return;
    }
    if (outcome.kind === "error") {
      const error = outcome.error instanceof BridgeError ? outcome.error : new BridgeError("The local engine operation failed.");
      await postCompletion(options, session, job, { error: { schemaVersion: ALTER_SCHEMA_VERSION, code: error.code, message: redactPath(error.message, model.localPath), retryable: error.retryable } });
      return;
    }
    if (outcome.kind === "monitor") {
      await postCompletion(options, session, job, { error: { schemaVersion: ALTER_SCHEMA_VERSION, code: "EXPERIMENT_TIMEOUT", message: "The local engine exceeded the operation deadline.", retryable: true } });
      return;
    }
    const envelope = await parseCliOutput(job, outcome.value.stdout, model, artifactPath);
    await postCompletion(options, session, job, envelope);
  } catch (error) {
    const failure = error instanceof BridgeError ? error : new BridgeError("The local bridge could not complete the engine job.");
    await postCompletion(options, session, job, { error: { schemaVersion: ALTER_SCHEMA_VERSION, code: failure.code, message: redactPath(failure.message, model.localPath), retryable: failure.retryable } }).catch(() => undefined);
  } finally {
    if (child && childClosed) await terminateChildAndWait(child, childClosed);
    await rm(workDirectory, { recursive: true, force: true }).catch(() => undefined);
  }
}

async function inspectAndCreate(options: BridgeOptions): Promise<{ session: ConnectedSession; models: ConnectedModel[] }> {
  const models = await inspectModels(options);
  const session = await createSession(options);
  await registerModels(options, session, models);
  return { session, models };
}

async function run(): Promise<void> {
  const options = parseArgs(process.argv.slice(2), process.env);
  const { session, models } = await inspectAndCreate(options);
  const modelMap = new Map(models.map((model) => [model.id, model]));
  process.stdout.write(`Alter bridge connected. Session: ${session.sessionId}\n`);
  process.stdout.write(`Registered models: ${models.map((model) => `${model.manifest.displayName} (${model.id})`).join(", ")}\n`);
  process.stdout.write("Keep this process running while Claude uses the session. The bridge token stays in this process.\n");

  let stop = false;
  process.once("SIGINT", () => { stop = true; activeChild?.kill(); });
  process.once("SIGTERM", () => { stop = true; activeChild?.kill(); });
  while (!stop) {
    try {
      const job = await requestJson<McpJob>(`${options.baseUrl}${session.bridgeBasePath}/jobs/next`, session.token, { method: "POST", body: "{}", signal: AbortSignal.timeout(20_000) });
      if (job) await executeJob(options, session, job, modelMap);
      else await wait(options.pollMs);
    } catch (error) {
      if (error instanceof BridgeError && isExpiredSessionResponse(error.statusCode, error.code)) {
        process.stderr.write("Alter bridge session expired or was removed. Stop and restart the bridge to create a new session.\n");
        break;
      }
      const message = error instanceof Error ? error.message : "bridge request failed";
      process.stderr.write(`Alter bridge retry: ${message}\n`);
      await wait(Math.min(options.pollMs * 4, 10_000));
    }
  }
  await fetch(`${options.baseUrl}${session.bridgeBasePath}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${session.token}` },
    redirect: "error",
    signal: AbortSignal.timeout(5_000),
  }).catch(() => undefined);
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  void run().catch((error: unknown) => {
    const message = error instanceof Error ? error.message : "bridge failed";
    process.stderr.write(`Alter bridge error: ${message}\n`);
    process.exitCode = 1;
  });
}
