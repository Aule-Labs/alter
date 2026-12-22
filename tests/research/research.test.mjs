import assert from "node:assert/strict";
import { spawnSync, execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const repositoryRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const generator = resolve(repositoryRoot, "research/001-name-prediction/scripts/generate_dataset.mjs");
const scanRunner = resolve(repositoryRoot, "research/001-name-prediction/scripts/run_attention_scan.mjs");
const reportRenderer = resolve(repositoryRoot, "research/001-name-prediction/scripts/render_scan_report.mjs");
const completedReport = resolve(repositoryRoot, "research/001-name-prediction/results/name-preference-gpt2-layer0.json");

test("name-preference dataset is deterministic and balances names and mention order", async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), "alter-dataset-test-"));
  try {
    const firstPath = join(temporaryDirectory, "first.jsonl");
    const secondPath = join(temporaryDirectory, "second.jsonl");
    execFileSync(process.execPath, [generator, "--output", firstPath], { cwd: repositoryRoot });
    execFileSync(process.execPath, [generator, "--output", secondPath], { cwd: repositoryRoot });
    const firstText = await readFile(firstPath, "utf8");
    assert.equal(await readFile(secondPath, "utf8"), firstText);

    const rows = firstText.trimEnd().split("\n").map((line) => JSON.parse(line));
    const taskRows = rows.filter((row) => row.condition === "ioi-task");
    const controlRows = rows.filter((row) => row.condition === "explicit-name-control");
    assert.equal(taskRows.length, 72);
    assert.equal(controlRows.length, 24);
    assert.equal(rows.length, 96);

    const names = ["Alice", "Bob", "Carol", "Dave"];
    for (const name of names) {
      assert.equal(taskRows.filter((row) => row.target.trim() === name).length, 18);
      assert.equal(taskRows.filter((row) => row.alternative.trim() === name).length, 18);
    }

    for (let template = 0; template < 3; template += 1) {
      const templateRows = taskRows.filter((row) => row.template === template);
      assert.equal(templateRows.length, 24);
      assert.equal(templateRows.filter((row) => row.order === "target-first").length, 12);
      assert.equal(templateRows.filter((row) => row.order === "target-second").length, 12);
      assert.equal(templateRows.filter((row) => row.roleOrder === "forward").length, 12);
      assert.equal(templateRows.filter((row) => row.roleOrder === "reverse").length, 12);
      for (const row of templateRows) {
        const introduction = row.prompt.split(/[.!?]/, 1)[0];
        const targetPosition = introduction.indexOf(row.target.trim());
        const alternativePosition = introduction.indexOf(row.alternative.trim());
        assert.notEqual(targetPosition, -1);
        assert.notEqual(alternativePosition, -1);
        assert.equal(targetPosition < alternativePosition, row.order === "target-first");
      }
    }
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});

test("attention scan input rejects duplicate JSON keys before loading a model", async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), "alter-scan-input-test-"));
  try {
    const datasetPath = join(temporaryDirectory, "duplicate.jsonl");
    await writeFile(datasetPath, '{"id":"first","id":"second","prompt":"p","target":" A","alternative":" B","condition":"task","template":0}\n');
    const completed = spawnSync(process.execPath, [
      scanRunner,
      "--model", join(temporaryDirectory, "missing-model"),
      "--dataset", datasetPath,
      "--output", join(temporaryDirectory, "result.json"),
    ], { cwd: repositoryRoot, encoding: "utf8", timeout: 10000 });
    assert.notEqual(completed.status, 0);
    assert.match(completed.stderr, /Duplicate JSON object key: id/);
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});

test("attention scan metadata rejects path-like checkpoint revisions", () => {
  const completed = spawnSync(process.execPath, [
    scanRunner,
    "--model", "missing-model",
    "--model-revision", "C:\\Users\\someone\\private",
  ], { cwd: repositoryRoot, encoding: "utf8", timeout: 10000 });
  assert.notEqual(completed.status, 0);
  assert.match(completed.stderr, /--model-revision must be a short tag or commit identifier/);
});

test("research report names the 12 by 16 completed-cell coverage", async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), "alter-scan-report-test-"));
  try {
    const figurePath = join(temporaryDirectory, "figure.svg");
    const summaryPath = join(temporaryDirectory, "summary.md");
    execFileSync(process.execPath, [reportRenderer,
      "--input", completedReport,
      "--output", figurePath,
      "--summary", summaryPath,
    ], { cwd: repositoryRoot });
    const summary = await readFile(summaryPath, "utf8");
    assert.match(summary, /Coverage: 12 candidate heads × 16 condition\/template\/alternative-name groups = 192 completed cells; 6 examples per group\./);
    assert.match(summary, /ioi-task: 12 groups, 3 template\(s\) × 4 alternative-name groups, 72 examples\./);
    assert.match(summary, /explicit-name-control: 4 groups, 1 template\(s\) × 4 alternative-name groups, 24 examples\./);
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});
