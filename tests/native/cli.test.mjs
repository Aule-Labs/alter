import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { dirname, join, resolve } from "node:path";
import test from "node:test";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const cli = resolve(root, "packages/cli/bin/alter.js");

function run(args) {
  return execFileSync(process.execPath, [cli, ...args], { cwd: root, encoding: "utf8" });
}

test("CLI reports its version without Python", () => {
  assert.equal(run(["--version"]).trim(), "0.1.0");
});

test("CLI top-level help documents available command groups", () => {
  const output = run(["--help"]);
  assert.match(output, /inspect <path>/);
  assert.match(output, /model inspect/);
  assert.match(output, /experiment run/);
  assert.match(output, /experiment patch/);
  assert.match(output, /experiment dataset/);
  assert.match(output, /experiment scan/);
  assert.match(output, /experiment optimize/);
  assert.match(output, /packages\/engine\[native\]/);
});

test("CLI subcommand help does not load the native engine", () => {
  assert.match(run(["inspect", "--help"]), /Tensor payloads are not loaded/);
  assert.match(run(["doctor", "--help"]), /CPU-only native inference/);
  assert.match(run(["model", "inspect", "--help"]), /Validate local Safetensors headers/);
  assert.match(run(["experiment", "run", "--help"]), /activation-scaling/);
  assert.match(run(["experiment", "scan", "--help"]), /max-components/);
  const experimentHelp = run(["experiment", "run", "--help"]);
  assert.match(experimentHelp, /weight-masking/);
  assert.match(experimentHelp, /logit-difference/);
  assert.match(experimentHelp, /--flat-index/);
  assert.match(experimentHelp, /--negative-token/);
  assert.match(experimentHelp, /Native inference is CPU-only/);
  assert.doesNotMatch(experimentHelp, /--max-gpu-memory/);
  const patchHelp = run(["experiment", "patch", "--help"]);
  assert.match(patchHelp, /resid_pre/);
  assert.match(patchHelp, /Native inference is CPU-only/);
  assert.match(patchHelp, /--source-positions/);
  const datasetHelp = run(["experiment", "dataset", "--help"]);
  assert.match(datasetHelp, /failedExamples/);
  assert.match(datasetHelp, /Native inference is CPU-only/);
  const scanHelp = run(["experiment", "scan", "--help"]);
  assert.match(scanHelp, /Native inference is CPU-only/);
  assert.doesNotMatch(scanHelp, /--max-gpu-memory/);
  const optimizeHelp = run(["experiment", "optimize", "--help"]);
  assert.match(optimizeHelp, /--request <json-file>/);
  assert.match(optimizeHelp, /--export-checkpoint <new-directory>/);
  assert.match(optimizeHelp, /development data/);
  assert.match(optimizeHelp, /held-out data/);
  assert.match(optimizeHelp, /new executable GPT-2 Safetensors checkpoint/);
});

test("top-level inspect returns Tier 0 metadata without loading tensor payloads", () => {
  const directory = mkdtempSync(join(tmpdir(), "alter-cli-metadata-"));
  const model = join(directory, "model.safetensors");
  try {
    writeFileSync(join(directory, "config.json"), JSON.stringify({
      model_type: "gpt2", n_layer: 1, n_head: 2, n_embd: 4, n_inner: 8,
      vocab_size: 10, n_positions: 16, torch_dtype: "float32",
    }));
    const tensorHeader = Buffer.from(JSON.stringify({
      values: { dtype: "F32", shape: [4], data_offsets: [0, 16] },
    }));
    const paddedHeader = Buffer.concat([
      tensorHeader,
      Buffer.alloc((8 - (tensorHeader.length % 8)) % 8, 0x20),
    ]);
    const prefix = Buffer.alloc(8);
    prefix.writeBigUInt64LE(BigInt(paddedHeader.length));
    writeFileSync(model, Buffer.concat([prefix, paddedHeader, Buffer.alloc(16)]));

    const report = JSON.parse(run(["inspect", directory, "--json"]));
    assert.equal(report.spec.familyId, "gpt2");
    assert.equal(report.layerCount, 1);
    assert.equal(report.tensorCount, 1);
    assert.equal(report.tensorBytes, 16);
    assert.equal(report.files.find((file) => file.name === "model.safetensors").scope, "header");
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
});

test("CLI adapter returns numerically correct Safetensors statistics", () => {
  const directory = mkdtempSync(join(tmpdir(), "alter-cli-"));
  const model = join(directory, "fixture.safetensors");
  try {
    const tensorHeader = Buffer.from(JSON.stringify({
      values: { dtype: "F32", shape: [4], data_offsets: [0, 16] },
    }));
    const paddedHeader = Buffer.concat([
      tensorHeader,
      Buffer.alloc((8 - (tensorHeader.length % 8)) % 8, 0x20),
    ]);
    const prefix = Buffer.alloc(8);
    prefix.writeBigUInt64LE(BigInt(paddedHeader.length));
    const data = Buffer.alloc(16);
    [1, -2, 0, 3].forEach((value, index) => data.writeFloatLE(value, index * 4));
    writeFileSync(model, Buffer.concat([prefix, paddedHeader, data]));

    const output = JSON.parse(run([
      "model", "stats", model, "--tensor", "values", "--json",
    ]));
    assert.equal(output.minimum, -2);
    assert.equal(output.maximum, 3);
    assert.equal(output.mean, 0.5);
    assert.ok(Math.abs(output.variance - 3.25) < 1e-12);
    assert.equal(output.l1Norm, 6);
    assert.equal(output.zeroCount, 1);
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
});
