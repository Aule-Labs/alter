import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import test from "node:test";
import Ajv2020 from "ajv/dist/2020.js";
import {
  validateConflictRadarReport,
  validateWeightDiffReport,
} from "../../packages/shared/dist/index.js";

const sha = "a".repeat(64);

function source(location = "fixture.safetensors") {
  return { kind: "local", location, headerSha256: [sha], shardCount: 1 };
}

function diffMetrics(overrides = {}) {
  return {
    baseL2: 1,
    targetL2: 1,
    deltaL2: 0,
    relativeL2Delta: 0,
    cosineSimilarity: 1,
    maxAbsDelta: 0,
    meanAbsDelta: 0,
    changedFraction: 0,
    ...overrides,
  };
}

function radarMetrics(overrides = {}) {
  return {
    deltaAL2: 0,
    deltaBL2: 0,
    relativeDeltaA: 0,
    relativeDeltaB: 0,
    deltaCosineSimilarity: null,
    signConflictRate: null,
    activeOverlapFraction: 0,
    magnitudeRatio: 0,
    classification: "dormant",
    ...overrides,
  };
}

function summary(overrides = {}) {
  return {
    selectedTensorCount: 1,
    matchedTensorCount: 1,
    vocabResizedTensorCount: 0,
    shapeMismatchTensorCount: 0,
    missingInBaseCount: 0,
    missingInTargetCount: 0,
    missingInModelACount: 0,
    missingInModelBCount: 0,
    skippedNonFiniteValuesCount: 0,
    skippedUnsupportedDtypeCount: 0,
    matchedElementCount: 1,
    ...overrides,
  };
}

function limits(overrides = {}) {
  return {
    bytesRead: 128,
    peakDecodedBytes: 128,
    selectedTensorCount: 1,
    maxHeaderBytes: 16 * 1024 * 1024,
    maxCombinedHeaderBytes: 32 * 1024 * 1024,
    maxTensorBytes: 8 * 1024 ** 3,
    maxRemoteBytes: 1024 ** 3,
    maxDecodedBytes: 256 * 1024 ** 2,
    maxShards: 128,
    maxTensors: 50_000,
    maxHeadSlices: 25_000,
    maxOperationMs: 120_000,
    ...overrides,
  };
}

function policy(overrides = {}) {
  return {
    tau: 1e-2,
    perDtypeDefaults: { F32: 1e-6, F16: 1e-3, BF16: 1e-2 },
    selectionRule: "maxComparedDtypeDefault",
    description: "Absolute weight difference threshold.",
    ...overrides,
  };
}

function advisory(overrides = {}) {
  return {
    basis: "weight-geometry-heuristic",
    summary: "Weight geometry only; not merge-quality evidence.",
    recommendations: [],
    ...overrides,
  };
}

function validWeightDiffReport() {
  return {
    schemaVersion: "1.0",
    operation: "weight-diff",
    createdUtc: "2026-12-22T22:00:00.000Z",
    alterCommit: "90a5c5463fd0a6a1fc3a4e96fbac3420428ddaa4",
    sources: { base: source("base.safetensors"), target: source("target.safetensors") },
    noiseFloorPolicy: policy(),
    limitsApplied: limits(),
    summary: summary(),
    layerRollups: [{ layerIndex: 0, tensorCount: 1, matchedElementCount: 1, metrics: diffMetrics() }],
    componentRollups: [{ layerIndex: 0, component: "mlp_up", tensorCount: 1, matchedElementCount: 1, metrics: diffMetrics() }],
    tensors: [{
      name: "transformer.h.0.mlp.c_fc.weight",
      status: "matched",
      baseShape: [1],
      targetShape: [1],
      baseDtype: "F32",
      targetDtype: "F32",
      layerIndex: 0,
      component: "mlp_up",
      noiseFloorUsed: 1e-6,
      metrics: diffMetrics(),
    }],
    warnings: [],
    mergeAdvisory: advisory(),
  };
}

function validConflictRadarReport() {
  return {
    schemaVersion: "1.0",
    operation: "conflict-radar",
    createdUtc: "2026-12-22T22:00:00.000Z",
    alterCommit: "90a5c5463fd0a6a1fc3a4e96fbac3420428ddaa4",
    sources: { base: source("base.safetensors"), modelA: source("a.safetensors"), modelB: source("b.safetensors") },
    noiseFloorPolicy: policy(),
    limitsApplied: limits(),
    summary: summary(),
    layerRollups: [{ layerIndex: 0, tensorCount: 1, matchedElementCount: 1, metrics: radarMetrics() }],
    componentRollups: [{ layerIndex: 0, component: "mlp_up", tensorCount: 1, matchedElementCount: 1, metrics: radarMetrics() }],
    tensors: [{
      name: "transformer.h.0.mlp.c_fc.weight",
      status: "matched",
      baseShape: [1],
      modelAShape: [1],
      modelBShape: [1],
      baseDtype: "F32",
      modelADtype: "F32",
      modelBDtype: "F32",
      layerIndex: 0,
      component: "mlp_up",
      noiseFloorUsed: 1e-6,
      missingSources: [],
      metrics: radarMetrics(),
    }],
    warnings: [],
    mergeAdvisory: advisory(),
  };
}

async function schema(name) {
  return JSON.parse(await readFile(new URL(`../../packages/shared/schemas/${name}`, import.meta.url), "utf8"));
}

test("Weight Diff and Conflict Radar reports round-trip through shared runtime validators", () => {
  const diff = validWeightDiffReport();
  const radar = validConflictRadarReport();
  const parsedDiff = JSON.parse(JSON.stringify(diff));
  const parsedRadar = JSON.parse(JSON.stringify(radar));

  assert.equal(validateWeightDiffReport(parsedDiff).valid, true);
  assert.equal(validateConflictRadarReport(parsedRadar).valid, true);
  assert.deepEqual(validateWeightDiffReport(parsedDiff).value, diff);
  assert.deepEqual(validateConflictRadarReport(parsedRadar).value, radar);
});

test("versioned Weight Diff and Radar JSON Schemas match the runtime report shapes", async () => {
  const ajv = new Ajv2020({ allErrors: true, strict: false });
  const diffSchema = await schema("weight-diff-report.v1.schema.json");
  const radarSchema = await schema("conflict-radar-report.v1.schema.json");
  const validateDiff = ajv.compile(diffSchema);
  const validateRadar = ajv.compile(radarSchema);

  assert.equal(validateDiff(validWeightDiffReport()), true, JSON.stringify(validateDiff.errors));
  assert.equal(validateRadar(validConflictRadarReport()), true, JSON.stringify(validateRadar.errors));
});

test("global tensors round-trip with an explicit null layer index in both contracts", async () => {
  const diff = validWeightDiffReport();
  diff.tensors[0].layerIndex = null;
  const radar = validConflictRadarReport();
  radar.tensors[0].layerIndex = null;

  assert.equal(validateWeightDiffReport(diff).valid, true);
  assert.equal(validateConflictRadarReport(radar).valid, true);

  const ajv = new Ajv2020({ allErrors: true, strict: false });
  const validateDiff = ajv.compile(await schema("weight-diff-report.v1.schema.json"));
  const validateRadar = ajv.compile(await schema("conflict-radar-report.v1.schema.json"));
  assert.equal(validateDiff(diff), true, JSON.stringify(validateDiff.errors));
  assert.equal(validateRadar(radar), true, JSON.stringify(validateRadar.errors));
});

test("runtime validators reject non-finite metrics and inconsistent tensor status counts", () => {
  const nonFinite = validWeightDiffReport();
  nonFinite.tensors[0].metrics.deltaL2 = Number.NaN;
  assert.equal(validateWeightDiffReport(nonFinite).valid, false);

  const inconsistent = validWeightDiffReport();
  inconsistent.summary.matchedTensorCount = 0;
  assert.equal(validateWeightDiffReport(inconsistent).valid, false);

  const skippedWithMetrics = validWeightDiffReport();
  skippedWithMetrics.tensors[0].status = "skippedUnsupportedDtype";
  skippedWithMetrics.summary.matchedTensorCount = 0;
  skippedWithMetrics.summary.skippedUnsupportedDtypeCount = 1;
  assert.equal(validateWeightDiffReport(skippedWithMetrics).valid, false);
});

test("shared validators reject credential-bearing remote source locations", () => {
  const report = validWeightDiffReport();
  report.sources.target = { ...source("https://alice:secret@example.test/model.safetensors"), kind: "http" };
  const result = validateWeightDiffReport(report);
  assert.equal(result.valid, false);
  assert.ok(result.errors.some(({ path }) => path.includes("sources.target.location")));
});

test("Radar missing-source statuses preserve every role and give base absence precedence", () => {
  const cases = [
    { missingSources: ["base"], status: "missingInBase", counts: { missingInBaseCount: 1 } },
    { missingSources: ["modelA"], status: "missingInModelA", counts: { missingInModelACount: 1 } },
    { missingSources: ["modelB"], status: "missingInModelB", counts: { missingInModelBCount: 1 } },
    { missingSources: ["modelA", "modelB"], status: "missingInBothCandidates", counts: { missingInModelACount: 1, missingInModelBCount: 1 } },
    { missingSources: ["base", "modelA"], status: "missingInBase", counts: { missingInBaseCount: 1, missingInModelACount: 1 } },
    { missingSources: ["base", "modelB"], status: "missingInBase", counts: { missingInBaseCount: 1, missingInModelBCount: 1 } },
    { missingSources: ["base", "modelA", "modelB"], status: "missingInBase", counts: { missingInBaseCount: 1, missingInModelACount: 1, missingInModelBCount: 1 } },
  ];
  for (const { missingSources, status, counts } of cases) {
    const report = validConflictRadarReport();
    report.tensors[0].status = status;
    report.tensors[0].missingSources = missingSources;
    delete report.tensors[0].metrics;
    report.layerRollups = [];
    report.componentRollups = [];
    report.summary = summary({ matchedTensorCount: 0, ...counts });
    const result = validateConflictRadarReport(report);
    assert.equal(result.valid, true, JSON.stringify({ status, missingSources, errors: result.errors }));
  }
});

test("Radar requires source-specific missing statuses and rejects other-operation statuses", () => {
  const missingTarget = validConflictRadarReport();
  missingTarget.tensors[0].status = "missingInTarget";
  assert.equal(validateConflictRadarReport(missingTarget).valid, false);

  const missingCandidateWithoutSourceList = validConflictRadarReport();
  missingCandidateWithoutSourceList.tensors[0].status = "missingInModelA";
  delete missingCandidateWithoutSourceList.tensors[0].missingSources;
  assert.equal(validateConflictRadarReport(missingCandidateWithoutSourceList).valid, false);

  const wrongPrecedence = validConflictRadarReport();
  wrongPrecedence.tensors[0].status = "missingInModelA";
  wrongPrecedence.tensors[0].missingSources = ["base", "modelA"];
  assert.equal(validateConflictRadarReport(wrongPrecedence).valid, false);

  const diffWithRadarStatus = validWeightDiffReport();
  diffWithRadarStatus.tensors[0].status = "missingInModelA";
  diffWithRadarStatus.tensors[0].missingSources = ["modelA"];
  assert.equal(validateWeightDiffReport(diffWithRadarStatus).valid, false);
});

test("noise-floor report declares the rule used to select the default threshold", () => {
  const missingRule = validWeightDiffReport();
  delete missingRule.noiseFloorPolicy.selectionRule;
  assert.equal(validateWeightDiffReport(missingRule).valid, false);

  const otherRule = validConflictRadarReport();
  otherRule.noiseFloorPolicy.selectionRule = "smallestComparedDtypeDefault";
  assert.equal(validateConflictRadarReport(otherRule).valid, false);
});

test("shipped Node CLI entrypoint exposes both new command help pages", () => {
  const cli = fileURLToPath(new URL("../../packages/cli/bin/alter.js", import.meta.url));
  for (const command of ["diff", "radar"]) {
    const result = spawnSync(process.execPath, [cli, command, "--help"], { encoding: "utf8" });
    assert.equal(result.error, undefined, result.error?.message);
    assert.equal(result.status, 0, result.stderr);
    assert.match(result.stdout, new RegExp(`Usage: alter ${command} `));
    assert.match(result.stdout, /--tensor-pattern/);
    assert.match(result.stdout, /--max-working-memory-bytes/);
    const exitCodes = result.stdout.split("Exit codes:", 2)[1]?.toLowerCase() ?? "";
    assert.ok(/0.*success/.test(exitCodes) || /0.*completed/.test(exitCodes));
    assert.match(exitCodes, /2.*invalid/);
    assert.ok(exitCodes.includes("mismatch") || exitCodes.includes("request-level"));
    assert.match(exitCodes, /3.*limit/);
    assert.match(exitCodes, /time|timeout/);
    assert.match(exitCodes, /4.*fetch/);
    assert.ok(exitCodes.includes("network") || exitCodes.includes("remote"));
  }
});
