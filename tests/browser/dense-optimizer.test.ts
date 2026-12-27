import { describe, expect, it, vi } from "vitest";
import {
  createOptimizedDenseSafetensorsPackage,
  describeDenseSafetensorsModel,
  loadDenseSafetensorsModel,
  type LoadedDenseSafetensorsModel,
} from "../../packages/webgpu/src/dense-safetensors.js";
import {
  optimizeDenseSafetensorsModel,
  type DenseOptimizationRequest,
} from "../../packages/webgpu/src/dense-optimizer.js";
import { type DenseExperimentResult, type DenseIntervention, type DenseNetworkModel, type WebGpuEngine } from "../../packages/webgpu/src/webgpu.js";
import { parseSafetensorsHeader } from "../../packages/webgpu/src/safetensors.js";

function loadedModel(): LoadedDenseSafetensorsModel {
  const model: DenseNetworkModel = {
    schemaVersion: "1.0",
    modelId: "tiny-dense",
    displayName: "Tiny Dense",
    architecture: "alter-dense-v1",
    layers: [
      { inputSize: 2, outputSize: 2, weights: Float32Array.from([1, 0, 0, 1]), bias: Float32Array.from([0, 0]), activation: "relu" },
      { inputSize: 2, outputSize: 2, weights: Float32Array.from([1, 0, 0, 1]), bias: Float32Array.from([0, 0]), activation: "none" },
    ],
  };
  return {
    model,
    configuration: {
      model_type: "alter-dense-safetensors-v1",
      model_id: model.modelId,
      display_name: model.displayName,
      evaluation: { input: [1, 0], target_index: 0 },
      layers: [
        { input_size: 2, output_size: 2, weight: "dense.0.weight", bias: "dense.0.bias", activation: "relu" },
        { input_size: 2, output_size: 2, weight: "dense.1.weight", bias: "dense.1.bias", activation: "none" },
      ],
    },
    weightBytes: 48,
    executionFingerprintSha256: "a".repeat(64),
  };
}

function request(overrides: Partial<DenseOptimizationRequest> = {}): DenseOptimizationRequest {
  return {
    schemaVersion: "1.0",
    optimizationId: "dense-opt-test",
    objective: { metric: "target-probability", direction: "maximize", minimumHeldOutImprovement: 0.05, alpha: 0.05, bootstrapResamples: 4096 },
    development: { datasetId: "fixture", revision: "1", split: "dev", examples: [{ input: [0, 0], targetIndex: 0 }] },
    heldOut: { datasetId: "fixture", revision: "1", split: "held-out", examples: [1, 2, 3, 4, 5].map((value) => ({ input: [value, 0], targetIndex: 0 })) },
    heldOutRegressionSets: [{ name: "unrelated", datasetId: "fixture", revision: "1", split: "held-out-regression", maxWorsening: 0.05, examples: [{ input: [99, 0], targetIndex: 1 }] }],
    ...overrides,
  };
}

function engine(options: { developmentGain?: number; heldOutGain?: number; heldOutGains?: number[]; regressionLoss?: number; baselineProbability?: number } = {}) {
  const calls: Array<{ input: number[]; intervention: DenseIntervention }> = [];
  const runDenseExperiment = vi.fn(async (_model: DenseNetworkModel, input: readonly number[], targetIndex: number, intervention: DenseIntervention): Promise<DenseExperimentResult> => {
    calls.push({ input: [...input], intervention });
    const baselineProbability = options.baselineProbability ?? 0.5;
    const gain = input[0] === 0
      ? (options.developmentGain ?? (intervention.scale === 0.5 ? 0.08 : 0.02))
      : input[0] === 99
        ? -(options.regressionLoss ?? 0.02)
        : (options.heldOutGains?.[input[0]! - 1] ?? options.heldOutGain ?? (intervention.scale === 0.5 ? 0.12 : 0.06));
    const modifiedProbability = Math.max(0, Math.min(1, baselineProbability + gain));
    return {
      schemaVersion: "1.0",
      modelId: "tiny-dense",
      metric: "target_probability",
      targetIndex,
      baseline: { logits: [0, 0], targetProbability: baselineProbability },
      modified: { logits: [0, 0], targetProbability: modifiedProbability },
      difference: modifiedProbability - baselineProbability,
      intervention,
      elapsedMs: 1,
      backend: "webgpu",
      warnings: [],
      limitations: [],
    };
  });
  const value = {
    capabilities: { available: true, adapterLimits: {}, features: [], profileGpuBudgetBytes: 512 * 1024 * 1024 },
    tracker: { bytes: 0, allocatedBytes: 0, releaseAll() {} },
    runDenseExperiment,
    dispose() {},
  } as unknown as WebGpuEngine;
  return { value, calls, runDenseExperiment };
}

function cpuForward(model: DenseNetworkModel, input: readonly number[], interventionLayer: number | null, scale: number): number[] {
  let activation = Float32Array.from(input);
  for (const [index, layer] of model.layers.entries()) {
    const output = new Float32Array(layer.outputSize);
    for (let row = 0; row < layer.outputSize; row += 1) {
      let sum = layer.bias[row]!;
      for (let column = 0; column < layer.inputSize; column += 1) sum = Math.fround(sum + Math.fround(layer.weights[row * layer.inputSize + column]! * activation[column]!));
      output[row] = Math.fround((layer.activation === "relu" ? Math.max(sum, 0) : sum) * (index === interventionLayer ? scale : 1));
    }
    activation = output;
  }
  return [...activation];
}

describe("Dense v1 autonomous optimization", () => {
  it("searches development only, evaluates held-out once, and exports an equivalent new checkpoint on a supported gate", async () => {
    const loaded = loadedModel();
    const { value, calls } = engine();
    const result = await optimizeDenseSafetensorsModel(loaded, request(), value);

    expect(result.status).toBe("accepted");
    expect(result.statisticalSupport).toBe("supported");
    expect(result.sourceExecutionFingerprintSha256).toBe(loaded.executionFingerprintSha256);
    expect(result.optimizedExecutionFingerprintSha256).toBe(result.artifact?.executionFingerprintSha256);
    expect(result.heldOut?.statistics.pValue).toBe(1 / 32);
    expect(result.heldOut?.statistics.oneSidedLowerConfidenceBound).toBeGreaterThan(0.05);
    expect(result.heldOutRegressionSets[0]?.passed).toBe(true);
    expect(result.resourceUsage.forwardPasses).toBe(16);
    expect(result.artifact).not.toBeNull();
    expect(calls.slice(0, 2).map((call) => call.input)).toEqual([[0, 0], [0, 0]]);
    expect(calls.slice(2).map((call) => call.input)).toEqual([[1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [99, 0]]);
    expect(loaded.model.layers[1]!.weights).toEqual(Float32Array.from([1, 0, 0, 1]));
  });

  it("rejects a candidate when the held-out unrelated regression guard fails and creates no checkpoint", async () => {
    const { value } = engine({ regressionLoss: 0.08 });
    const result = await optimizeDenseSafetensorsModel(loadedModel(), request(), value);
    expect(result.status).toBe("rejected");
    expect(result.statisticalSupport).toBe("supported");
    expect(result.heldOutRegressionSets[0]?.passed).toBe(false);
    expect(result.artifact).toBeNull();
  });

  it("does not run held-out inference when development finds no improving candidate", async () => {
    const { value, calls } = engine({ developmentGain: 0, heldOutGain: 0.2 });
    const result = await optimizeDenseSafetensorsModel(loadedModel(), request(), value);
    expect(result.status).toBe("no-candidate");
    expect(result.statisticalSupport).toBe("unverified");
    expect(result.heldOut).toBeNull();
    expect(calls).toHaveLength(2);
    expect(result.artifact).toBeNull();
  });

  it("rejects a search that exceeds the 16-forward-pass ceiling before inference", async () => {
    const { value, runDenseExperiment } = engine();
    const tooLarge = request({
      heldOutRegressionSets: [{ name: "unrelated", datasetId: "fixture", revision: "1", split: "held-out-regression", maxWorsening: 0.05, examples: [{ input: [99, 0], targetIndex: 1 }, { input: [98, 0], targetIndex: 1 }] }],
    });
    await expect(optimizeDenseSafetensorsModel(loadedModel(), tooLarge, value)).rejects.toMatchObject({ code: "MEMORY_BUDGET_EXCEEDED" });
    expect(runDenseExperiment).not.toHaveBeenCalled();
  });

  it("caps the one-sided significance threshold at 0.05", async () => {
    const { value, runDenseExperiment } = engine();
    const invalidAlpha = request({ objective: { ...request().objective, alpha: 0.051 } });
    await expect(optimizeDenseSafetensorsModel(loadedModel(), invalidAlpha, value)).rejects.toMatchObject({ code: "INVALID_REQUEST" });
    expect(runDenseExperiment).not.toHaveBeenCalled();
  });

  it("tests the requested minimum improvement threshold instead of a zero-effect null", async () => {
    const improvements = [0.02, 0.02, 0.02, 0.6, 0.6];
    const candidate = request({
      objective: { ...request().objective, minimumHeldOutImprovement: 0.1 },
      heldOut: { datasetId: "fixture", revision: "1", split: "held-out", examples: improvements.map((_, index) => ({ input: [index + 1, 0], targetIndex: 0 })) },
    });
    const { value } = engine({ baselineProbability: 0.1, heldOutGains: improvements });
    const result = await optimizeDenseSafetensorsModel(loadedModel(), candidate, value);

    expect(result.status).toBe("rejected");
    expect(result.heldOut?.orientedImprovement).toBeGreaterThan(0.1);
    expect(result.heldOut?.statistics.pValue).toBeGreaterThan(0.05);
    expect(result.statisticalSupport).toBe("not-supported");
    expect(result.artifact).toBeNull();
  });

  it("rejects exact row overlap across development and held-out splits before inference", async () => {
    const { value, runDenseExperiment } = engine();
    const overlapping = request({
      heldOut: { datasetId: "fixture", revision: "1", split: "held-out", examples: [{ input: [0, 0], targetIndex: 0 }, { input: [1, 0], targetIndex: 0 }, { input: [2, 0], targetIndex: 0 }, { input: [3, 0], targetIndex: 0 }, { input: [4, 0], targetIndex: 0 }] },
    });
    await expect(optimizeDenseSafetensorsModel(loadedModel(), overlapping, value)).rejects.toMatchObject({ code: "INVALID_REQUEST" });
    expect(runDenseExperiment).not.toHaveBeenCalled();
  });

  it("rejects a repeated model input even when its target label changes between splits", async () => {
    const { value, runDenseExperiment } = engine();
    const overlapping = request({
      heldOut: { datasetId: "fixture", revision: "1", split: "held-out", examples: [{ input: [0, 0], targetIndex: 1 }, { input: [1, 0], targetIndex: 0 }, { input: [2, 0], targetIndex: 0 }, { input: [3, 0], targetIndex: 0 }, { input: [4, 0], targetIndex: 0 }] },
    });
    await expect(optimizeDenseSafetensorsModel(loadedModel(), overlapping, value)).rejects.toMatchObject({ code: "INVALID_REQUEST" });
    expect(runDenseExperiment).not.toHaveBeenCalled();
  });

  it("serializes a separate F32 checkpoint that reloads and matches the accepted activation scale", async () => {
    const original = loadedModel();
    const intervention = { kind: "activation_scale", layer: 0, scale: 0.5 } as const;
    const bundle = await createOptimizedDenseSafetensorsPackage(original, intervention, "serialization-test");
    const parsed = await parseSafetensorsHeader(bundle.weights);
    const selection = describeDenseSafetensorsModel([{ blob: bundle.weights, parsed }], JSON.parse(await bundle.configuration.text()));
    const optimized = await loadDenseSafetensorsModel([{ blob: bundle.weights, parsed }], selection);

    expect(optimized.model.modelId).toBe("tiny-dense-optimized");
    expect(parsed.metadata).toMatchObject({
      alter_source_execution_fingerprint_sha256: original.executionFingerprintSha256,
      alter_optimized_execution_fingerprint_sha256: bundle.executionFingerprintSha256,
      alter_optimization_id: "serialization-test",
    });
    expect(optimized.model.layers[1]!.weights).toEqual(Float32Array.from([0.5, 0, 0, 0.5]));
    expect(cpuForward(optimized.model, [0.2, 0.8], null, 1)).toEqual(cpuForward(original.model, [0.2, 0.8], intervention.layer, intervention.scale));
    expect(original.model.layers[1]!.weights).toEqual(Float32Array.from([1, 0, 0, 1]));
    expect(bundle.weightsFileName).toBe("tiny-dense-optimized.safetensors");
    expect(bundle.configurationFileName).toBe("config.json");
  });

  it("keeps uploaded tensor bytes and fingerprints out of the new file's mutation path", async () => {
    const original = loadedModel();
    const sourceValues = [...original.model.layers[1]!.weights];
    const bundle = await createOptimizedDenseSafetensorsPackage(original, { kind: "activation_scale", layer: 0, scale: 1.5 }, "serialization-test");
    expect([...original.model.layers[1]!.weights]).toEqual(sourceValues);
    expect(bundle.weights.size).toBeGreaterThan(8);
  });
});
