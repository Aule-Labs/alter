#!/usr/bin/env node

import { mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { dirname, resolve } from "node:path";

function option(name, fallback = undefined) {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
}

const model = option("--model");
const dataset = option("--dataset", "research/001-name-prediction/dataset/name-preference.jsonl");
const output = option("--output", "research/001-name-prediction/results/attention-head-scan.json");
const layer = Number(option("--layer", "0"));
const maxComponents = Number(option("--max-components", "12"));
if (!model || !existsSync(resolve(model))) {
  console.error("Usage: run_attention_scan.mjs --model <local-gpt2-directory> [--dataset <jsonl>] [--output <json>] [--layer <n>] [--max-components <n>]");
  console.error("The model path is required; this script never downloads weights.");
  process.exit(2);
}

const rows = (await readFile(resolve(dataset), "utf8"))
  .split(/\r?\n/)
  .filter(Boolean)
  .map((line) => JSON.parse(line));
if (!rows.length) throw new Error("Dataset is empty.");

const groups = new Map();
for (const row of rows) {
  if (!row.prompt || !row.target || !row.alternative) throw new Error(`Invalid dataset row ${row.id}`);
  const group = groups.get(row.alternative) ?? [];
  group.push({ inputText: row.prompt, targetText: row.target, id: row.id, template: row.template, order: row.order });
  groups.set(row.alternative, group);
}

const scratch = resolve(dirname(output), ".generated-evaluations");
await mkdir(scratch, { recursive: true });
const scans = [];
for (const [negativeTokenText, examples] of groups) {
  const evaluationPath = resolve(scratch, `${negativeTokenText.trim().toLowerCase()}-evaluation.json`);
  await writeFile(evaluationPath, JSON.stringify({ metric: "logit-difference", negativeTokenText, examples }, null, 2));
  const scanPath = resolve(scratch, `${negativeTokenText.trim().toLowerCase()}-scan.json`);
  const command = [
    "packages/cli/bin/alter.js", "experiment", "scan", resolve(model),
    "--evaluation", evaluationPath,
    "--component", "attention-head",
    "--layer", String(layer),
    "--max-components", String(maxComponents),
    "--max-forward-passes", String(Math.max(256, maxComponents * examples.length * 2)),
    "--output", scanPath,
    "--json",
  ];
  const completed = spawnSync(process.execPath, command, { encoding: "utf8", cwd: resolve(".") });
  if (completed.status !== 0) {
    throw new Error(`Scan failed for ${negativeTokenText}:\n${completed.stdout}\n${completed.stderr}`);
  }
  const parsed = JSON.parse(await readFile(scanPath, "utf8"));
  scans.push({ negativeTokenText, exampleCount: examples.length, exampleIds: examples.map((example) => example.id), scan: parsed });
}

const result = {
  schemaVersion: "1.0",
  study: "001-name-prediction",
  modelPath: resolve(model),
  datasetPath: resolve(dataset),
  layer,
  component: "attention-head",
  metric: "logit-difference",
  groupCount: scans.length,
  scans,
  limitations: [
    "This is a bounded exploratory study, not a full IOI circuit reproduction.",
    "The current scan contract uses one negative token per evaluation group.",
    "Effects are conditional on these prompts and do not establish unique mechanism or generalization.",
  ],
};
await mkdir(dirname(resolve(output)), { recursive: true });
await writeFile(resolve(output), `${JSON.stringify(result, null, 2)}\n`, "utf8");
process.stdout.write(JSON.stringify({ output: resolve(output), groups: scans.length, examples: rows.length }) + "\n");
