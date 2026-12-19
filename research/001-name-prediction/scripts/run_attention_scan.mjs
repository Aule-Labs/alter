#!/usr/bin/env node

import { createReadStream } from "node:fs";
import { mkdir, mkdtemp, readFile, writeFile, lstat, rm } from "node:fs/promises";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { basename, dirname, resolve, sep, join } from "node:path";
import { tmpdir } from "node:os";

const MAX_DATASET_BYTES = 16 * 1024 * 1024;
const MAX_DATASET_LINE_BYTES = 1024 * 1024;
const MAX_MODEL_BYTES = 10 * 1024 * 1024 * 1024;
const MAX_MODEL_SHARDS = 128;
const MAX_EXAMPLES = 128;
const MAX_GROUPS = 32;
const MAX_COMPONENTS = 32;
const MAX_TOTAL_FORWARD_PASSES = 4096;
const MAX_TIMEOUT_SECONDS = 1800;

function option(name, fallback = undefined) {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
}

function positiveInteger(value, name, maximum) {
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed <= 0 || parsed > maximum) {
    throw new Error(`${name} must be an integer from 1 to ${maximum}.`);
  }
  return parsed;
}

function readBoundedUtf8(path, maxBytes) {
  return new Promise((resolvePromise, rejectPromise) => {
    const chunks = [];
    let byteCount = 0;
    const stream = createReadStream(path, { highWaterMark: 64 * 1024 });
    stream.on("data", (chunk) => {
      byteCount += chunk.length;
      if (byteCount > maxBytes) {
        stream.destroy();
        rejectPromise(new Error(`Dataset exceeds the ${maxBytes}-byte input limit.`));
        return;
      }
      chunks.push(chunk);
    });
    stream.on("error", rejectPromise);
    stream.on("end", () => {
      try {
        resolvePromise(new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(chunks, byteCount)));
      } catch (error) {
        rejectPromise(new Error(`Dataset must be valid UTF-8: ${error.message}`));
      }
    });
  });
}

function assertNoDuplicateObjectKeys(source) {
  let index = 0;
  const skipWhitespace = () => {
    while (/\s/.test(source[index] ?? "")) index += 1;
  };
  const parseString = () => {
    const start = index;
    index += 1;
    while (index < source.length) {
      const character = source[index];
      if (character === "\\") index += 2;
      else if (character === '"') {
        index += 1;
        return JSON.parse(source.slice(start, index));
      } else index += 1;
    }
    throw new Error("Unterminated JSON string.");
  };
  const parseValue = () => {
    skipWhitespace();
    const character = source[index];
    if (character === '"') {
      parseString();
      return;
    }
    if (character === "{") {
      index += 1;
      skipWhitespace();
      const keys = new Set();
      if (source[index] === "}") {
        index += 1;
        return;
      }
      while (index < source.length) {
        skipWhitespace();
        if (source[index] !== '"') throw new Error("Expected a JSON object key.");
        const key = parseString();
        if (keys.has(key)) throw new Error(`Duplicate JSON object key: ${key}`);
        keys.add(key);
        skipWhitespace();
        if (source[index] !== ":") throw new Error("Expected a colon after JSON object key.");
        index += 1;
        parseValue();
        skipWhitespace();
        if (source[index] === "}") {
          index += 1;
          return;
        }
        if (source[index] !== ",") throw new Error("Expected a comma between JSON object properties.");
        index += 1;
      }
      throw new Error("Unterminated JSON object.");
    }
    if (character === "[") {
      index += 1;
      skipWhitespace();
      if (source[index] === "]") {
        index += 1;
        return;
      }
      while (index < source.length) {
        parseValue();
        skipWhitespace();
        if (source[index] === "]") {
          index += 1;
          return;
        }
        if (source[index] !== ",") throw new Error("Expected a comma between JSON array items.");
        index += 1;
      }
      throw new Error("Unterminated JSON array.");
    }
    while (index < source.length && !/[\s,}\]]/.test(source[index])) index += 1;
    if (index === 0 || source[index] === undefined) {
      if (index === source.length && source.trim()) return;
      throw new Error("Invalid JSON value.");
    }
  };
  parseValue();
  skipWhitespace();
  if (index !== source.length) throw new Error("Unexpected content after JSON value.");
  JSON.parse(source);
}

async function sha256File(path, deadline) {
  const hash = createHash("sha256");
  let bytes = 0;
  for await (const chunk of createReadStream(path, { highWaterMark: 1024 * 1024 })) {
    if (Date.now() >= deadline) throw new Error("Aggregate research-run timeout expired while hashing model weights.");
    hash.update(chunk);
    bytes += chunk.length;
  }
  return { sha256: hash.digest("hex"), bytes };
}

async function fingerprintWeights(modelDirectory, deadline) {
  const directory = resolve(modelDirectory);
  let files;
  try {
    const indexText = await readBoundedUtf8(resolve(directory, "model.safetensors.index.json"), MAX_DATASET_BYTES);
    assertNoDuplicateObjectKeys(indexText);
    const index = JSON.parse(indexText);
    files = [...new Set(Object.values(index.weight_map ?? []))].sort();
    if (!files.length || files.some((name) => typeof name !== "string")) throw new Error("invalid model.safetensors.index.json weight_map");
  } catch (error) {
    if (error.code !== "ENOENT") throw new Error(`Could not read Safetensors shard index: ${error.message}`);
    files = ["model.safetensors"];
  }
  if (files.length > MAX_MODEL_SHARDS) throw new Error(`Model exceeds the ${MAX_MODEL_SHARDS}-shard runner limit.`);

  const candidates = [];
  let combinedBytes = 0;
  for (const name of files) {
    if (typeof name !== "string" || basename(name) !== name || !name.toLowerCase().endsWith(".safetensors")) {
      throw new Error(`Unsafe or unsupported Safetensors filename in model directory: ${String(name)}`);
    }
    const path = resolve(directory, name);
    if (!path.startsWith(`${directory}${sep}`)) throw new Error("Safetensors shard escaped the model directory.");
    const details = await lstat(path);
    if (!details.isFile()) throw new Error(`Model weight is not a regular file: ${name}`);
    combinedBytes += details.size;
    if (combinedBytes > MAX_MODEL_BYTES) throw new Error(`Model weights exceed the ${MAX_MODEL_BYTES}-byte runner limit.`);
    candidates.push({ name, path, bytes: details.size });
  }
  const fingerprints = [];
  for (const candidate of candidates) {
    const fingerprint = await sha256File(candidate.path, deadline);
    if (fingerprint.bytes !== candidate.bytes) throw new Error(`Model weight changed while hashing: ${candidate.name}`);
    fingerprints.push({ name: candidate.name, ...fingerprint });
  }

  if (fingerprints.length === 1) return { weightsSha256: fingerprints[0].sha256, weightFiles: fingerprints };
  const combined = createHash("sha256");
  for (const item of fingerprints) combined.update(`${item.name}\0${item.sha256}\0${item.bytes}\n`);
  return { weightsSha256: combined.digest("hex"), weightFiles: fingerprints };
}

const model = option("--model");
const dataset = option("--dataset", "research/001-name-prediction/dataset/name-preference.jsonl");
const output = option("--output", "research/001-name-prediction/results/name-preference-gpt2-layer0.json");
const layer = Number(option("--layer", "0"));
const maxComponents = positiveInteger(option("--max-components", "12"), "--max-components", MAX_COMPONENTS);
const maxTotalForwardPasses = positiveInteger(option("--max-total-forward-passes", String(MAX_TOTAL_FORWARD_PASSES)), "--max-total-forward-passes", MAX_TOTAL_FORWARD_PASSES);
const timeoutSeconds = positiveInteger(option("--timeout", String(MAX_TIMEOUT_SECONDS)), "--timeout", MAX_TIMEOUT_SECONDS);
const modelRevision = option("--model-revision", "local-unpinned");
if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(modelRevision)) {
  throw new Error("--model-revision must be a short tag or commit identifier without path separators.");
}
const device = option("--device", "cpu");
if (!model || !Number.isSafeInteger(layer) || layer < 0 || !["cpu", "cuda"].includes(device)) {
  console.error("Usage: run_attention_scan.mjs --model <local-gpt2-directory> [--dataset <jsonl>] [--output <json>] [--layer <n>] [--max-components <1..32>] [--max-total-forward-passes <1..4096>] [--timeout <1..1800-seconds>] [--device cpu|cuda]");
  console.error("A local model path is required. This script never downloads weights.");
  process.exit(2);
}

const startedAt = Date.now();
const timeoutMs = timeoutSeconds * 1000;
const deadline = startedAt + timeoutMs;
const remainingMs = () => Math.max(0, timeoutMs - (Date.now() - startedAt));
const boundedDataset = await readBoundedUtf8(resolve(dataset), MAX_DATASET_BYTES);
const datasetBytes = Buffer.byteLength(boundedDataset, "utf8");
const rows = [];
const ids = new Set();
for (const [lineIndex, line] of boundedDataset.split(/\r?\n/).entries()) {
  if (!line.trim()) continue;
  if (Buffer.byteLength(line, "utf8") > MAX_DATASET_LINE_BYTES) throw new Error(`Dataset line ${lineIndex + 1} exceeds the ${MAX_DATASET_LINE_BYTES}-byte limit.`);
  let row;
  try {
    assertNoDuplicateObjectKeys(line);
    row = JSON.parse(line);
  } catch (error) { throw new Error(`Invalid JSON on dataset line ${lineIndex + 1}: ${error.message}`); }
  if (!row || typeof row !== "object" || Array.isArray(row)) throw new Error(`Dataset line ${lineIndex + 1} must contain a JSON object.`);
  if (typeof row.id !== "string" || !row.id.trim() || row.id.length > 128 || ids.has(row.id)) throw new Error(`Dataset line ${lineIndex + 1} needs a unique string id (1..128 characters).`);
  if (typeof row.prompt !== "string" || !row.prompt.trim() || typeof row.target !== "string" || !row.target.trim() || typeof row.alternative !== "string" || !row.alternative.trim()) {
    throw new Error(`Dataset line ${lineIndex + 1} needs non-empty prompt, target, and alternative strings.`);
  }
  if (typeof row.condition !== "string" || !row.condition.trim() || !Number.isSafeInteger(row.template) || row.template < 0) {
    throw new Error(`Dataset line ${lineIndex + 1} needs a condition and a non-negative integer template id.`);
  }
  ids.add(row.id);
  rows.push(row);
  if (rows.length > MAX_EXAMPLES) throw new Error(`Dataset exceeds the ${MAX_EXAMPLES}-example runner limit.`);
}
if (!rows.length) throw new Error("Dataset is empty.");

const datasetSha256 = createHash("sha256").update(boundedDataset).digest("hex");
const groups = new Map();
for (const row of rows) {
  const key = JSON.stringify([row.condition, row.alternative, row.template]);
  const group = groups.get(key) ?? [];
  group.push({ inputText: row.prompt, targetText: row.target, id: row.id, condition: row.condition, template: row.template, templateName: row.templateName, order: row.order });
  groups.set(key, group);
}
if (groups.size > MAX_GROUPS) throw new Error(`Dataset expands to ${groups.size} groups; the runner limit is ${MAX_GROUPS}.`);

const estimatedTotalForwardPasses = rows.length * maxComponents * 2;
if (estimatedTotalForwardPasses > maxTotalForwardPasses) {
  throw new Error(`Estimated total forward passes (${estimatedTotalForwardPasses}) exceed --max-total-forward-passes (${maxTotalForwardPasses}).`);
}

const weightFingerprint = await fingerprintWeights(resolve(model), deadline);
const manifestRun = spawnSync(process.execPath, ["packages/cli/bin/alter.js", "model", "inspect", resolve(model), "--json"], {
  encoding: "utf8", cwd: resolve("."), timeout: Math.max(1, remainingMs()), maxBuffer: 1024 * 1024,
});
if (manifestRun.error || manifestRun.status !== 0) {
  throw new Error(`Model inspection failed or exceeded the run deadline:\n${manifestRun.stdout ?? ""}\n${manifestRun.stderr ?? ""}\n${manifestRun.error?.message ?? ""}`);
}
const manifest = JSON.parse(manifestRun.stdout);
if (manifest.architecture !== "gpt2") throw new Error(`The research scan supports GPT-2 only; inspected architecture was ${manifest.architecture}.`);

const scratch = await mkdtemp(join(tmpdir(), "alter-name-scan-"));
try {
const scans = [];
let groupIndex = 0;
for (const [groupKey, examples] of groups) {
  if (remainingMs() <= 0) throw new Error(`Research scan exceeded its ${timeoutSeconds}-second aggregate timeout before group ${groupIndex + 1}.`);
  const [condition, negativeTokenText, template] = JSON.parse(groupKey);
  const prefix = `group-${String(groupIndex).padStart(3, "0")}`;
  const evaluationPath = resolve(scratch, `${prefix}-evaluation.json`);
  await writeFile(evaluationPath, JSON.stringify({ metric: "logit-difference", negativeTokenText, examples }, null, 2));
  const scanPath = resolve(scratch, `${prefix}-scan.json`);
  const groupForwardPasses = maxComponents * examples.length * 2;
  const groupTimeoutMs = remainingMs();
  const groupTimeoutSeconds = Math.max(1, Math.floor(groupTimeoutMs / 1000));
  const command = [
    "packages/cli/bin/alter.js", "experiment", "scan", resolve(model),
    "--evaluation", evaluationPath,
    "--component", "attention-head",
    "--layer", String(layer),
    "--max-components", String(maxComponents),
    "--max-examples", String(examples.length),
    "--max-forward-passes", String(groupForwardPasses),
    "--timeout", String(groupTimeoutSeconds),
    "--device", device,
    "--output", scanPath,
    "--json",
  ];
  const completed = spawnSync(process.execPath, command, {
    encoding: "utf8", cwd: resolve("."), timeout: groupTimeoutMs, maxBuffer: 1024 * 1024,
  });
  if (completed.error || completed.status !== 0) {
    throw new Error(`Scan failed for condition ${condition}, alternative ${negativeTokenText}, template ${template}, or exceeded the remaining aggregate deadline:\n${completed.stdout ?? ""}\n${completed.stderr ?? ""}\n${completed.error?.message ?? ""}`);
  }
  const parsed = JSON.parse(await readFile(scanPath, "utf8"));
  if (parsed.status !== "completed" || !Array.isArray(parsed.rankedCandidates) || parsed.rankedCandidates.length !== parsed.candidateCount) {
    throw new Error(`Scan returned an incomplete result for condition ${condition}, alternative ${negativeTokenText}, template ${template}.`);
  }
  scans.push({ condition, negativeTokenText, template: Number(template), templateName: examples[0].templateName, exampleCount: examples.length, exampleIds: examples.map((example) => example.id), scan: parsed });
  groupIndex += 1;
}

const elapsedMs = Date.now() - startedAt;
const totalForwardPasses = scans.reduce((sum, group) => sum + Number(group.scan.forwardPasses ?? 0), 0);
if (elapsedMs > timeoutMs) throw new Error(`Research scan exceeded its aggregate timeout of ${timeoutSeconds} seconds.`);
const result = {
  schemaVersion: "1.0",
  study: "001-name-prediction",
  model: {
    modelId: manifest.modelId,
    architecture: manifest.architecture,
    manifestFingerprint: manifest.fingerprint,
    parameterCount: manifest.parameterCount,
    tensorCount: manifest.tensorCount,
    modelRevision,
    modelRevisionSource: modelRevision === "local-unpinned" ? "unspecified" : "operator-supplied",
    ...weightFingerprint,
  },
  dataset: { file: basename(dataset), exampleCount: rows.length, bytes: datasetBytes, sha256: datasetSha256 },
  layer,
  component: "attention-head",
  metric: "logit-difference",
  device,
  generatedAt: new Date().toISOString(),
  elapsedMs,
  resourceBudget: {
    maxDatasetBytes: MAX_DATASET_BYTES,
    maxModelWeightBytes: MAX_MODEL_BYTES,
    maxModelShards: MAX_MODEL_SHARDS,
    maxExamples: MAX_EXAMPLES,
    maxGroups: MAX_GROUPS,
    maxComponentsPerGroup: MAX_COMPONENTS,
    requestedMaxComponents: maxComponents,
    maxTotalForwardPasses,
    estimatedTotalForwardPasses,
    completedTotalForwardPasses: totalForwardPasses,
    aggregateTimeoutSeconds: timeoutSeconds,
  },
  groupCount: scans.length,
  scans,
  limitations: [
    "This is a bounded exploratory study, not a full IOI circuit reproduction.",
    "Each scan uses one alternative token per template evaluation group.",
    "Effects are conditional on these prompts and do not establish a unique mechanism or generalization.",
    "The displayed family of head/template/name comparisons is exploratory; no multiple-comparison correction was applied.",
    "The Hugging Face revision string is operator-supplied metadata; the Safetensors SHA-256 is computed from the local checkpoint by this runner.",
  ],
};
await mkdir(dirname(resolve(output)), { recursive: true });
await writeFile(resolve(output), `${JSON.stringify(result, null, 2)}\n`, "utf8");
process.stdout.write(JSON.stringify({ output: resolve(output), groups: scans.length, examples: rows.length, forwardPasses: totalForwardPasses, elapsedMs }) + "\n");
} finally {
  await rm(scratch, { recursive: true, force: true });
}
