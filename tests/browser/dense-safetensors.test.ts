import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  DENSE_SAFETENSORS_MODEL_TYPE,
  describeDenseSafetensorsModel,
  loadDenseSafetensorsModel,
  MAX_DENSE_SAFETENSORS_WEIGHT_BYTES,
  type DenseSafetensorsFile,
} from "../../packages/webgpu/src/dense-safetensors.js";
import { parseSafetensorsHeader, type ParsedSafetensorsFile, type TensorFileDescriptor } from "../../packages/webgpu/src/safetensors.js";
import { createWebGpuEngine, type DenseNetworkModel, type GPUApiLike, type GPUBufferLike } from "../../packages/webgpu/src/webgpu.js";
import { executeInspectedDenseModel } from "../../packages/webgpu/src/worker/dense-execution.js";
import { optimizeDenseSafetensorsModel } from "../../packages/webgpu/src/dense-optimizer.js";

interface DenseParityFixture {
  model_type: "alter-dense-safetensors-v1";
  model_id: string;
  display_name: string;
  evaluation: { input: number[]; target_index: number };
  layers: Array<{ input_size: number; output_size: number; weight: string; bias: string; activation: "relu" | "none" }>;
  tensors: Record<string, { shape: number[]; values: number[] }>;
  intervention: { kind: "activation_scale"; layer: number; scale: number };
  reference: {
    backend: "pytorch-cpu";
    selected_hidden_activation: number[];
    baseline_logits: number[];
    modified_logits: number[];
    baseline_target_probability: number;
    modified_target_probability: number;
    probability_delta: number;
    absolute_tolerance: number;
    relative_tolerance: number;
  };
}

const parityFixture = JSON.parse(readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), "../parity/dense-v1.json"), "utf8")) as DenseParityFixture;
const { tensors: fixtureTensors } = parityFixture;
const config = {
  model_type: parityFixture.model_type,
  model_id: parityFixture.model_id,
  display_name: parityFixture.display_name,
  evaluation: parityFixture.evaluation,
  layers: parityFixture.layers,
};
const tensorValues = Object.fromEntries(Object.entries(fixtureTensors).map(([name, tensor]) => [name, Float32Array.from(tensor.values)]));
const fixtureShapes = Object.fromEntries(Object.entries(fixtureTensors).map(([name, tensor]) => [name, tensor.shape]));

function makeSafetensors(values: Record<string, Float32Array>, name = "model.safetensors", shapes = fixtureShapes): File {
  const tensors: Record<string, { dtype: "F32"; shape: number[]; data_offsets: [number, number] }> = {};
  let offset = 0;
  for (const [tensorName, data] of Object.entries(values)) {
    tensors[tensorName] = { dtype: "F32", shape: shapes[tensorName] ?? [data.length], data_offsets: [offset, offset + data.byteLength] };
    offset += data.byteLength;
  }
  const header = new TextEncoder().encode(JSON.stringify(tensors));
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength), true);
  return new File([prefix, header, ...Object.values(values)], name);
}

async function filesFor(values: Record<string, Float32Array> = tensorValues): Promise<DenseSafetensorsFile[]> {
  const blob = makeSafetensors(values);
  const parsed = await parseSafetensorsHeader(blob);
  return [{ blob, parsed }];
}

type MockBuffer = GPUBufferLike & { bytes: ArrayBuffer; destroyed: boolean };
type MockPipeline = { code: string };
type MockBindGroup = { buffers: MockBuffer[] };
type MockCommand = { pipeline: MockPipeline; bindGroup: MockBindGroup; copies: Array<{ source: MockBuffer; destination: MockBuffer; sourceOffset: number; destinationOffset: number; size: number }> };

function mockGpu(options: { pendingMap?: boolean; failBufferAt?: number; limits?: Partial<{ maxBufferSize: number; maxStorageBufferBindingSize: number; maxComputeWorkgroupsPerDimension: number }> } = {}): { gpu: GPUApiLike; mapStarted: Promise<void>; releaseMap: () => void; buffers: MockBuffer[] } {
  let started!: () => void;
  let release!: () => void;
  const mapStarted = new Promise<void>((resolve) => { started = resolve; });
  const mapDeferred = new Promise<void>((resolve) => { release = resolve; });
  const buffers: MockBuffer[] = [];
  const limits = { maxBufferSize: 1024 ** 3, maxStorageBufferBindingSize: 1024 ** 3, maxComputeWorkgroupsPerDimension: 65_535, ...options.limits };

  const device = {
    lost: new Promise<{ reason?: string; message?: string }>(() => undefined),
    limits,
    createBuffer({ size }: { size: number }) {
      if (options.failBufferAt === buffers.length + 1) throw new Error("injected GPU buffer allocation failure");
      const buffer: MockBuffer = {
        size,
        bytes: new ArrayBuffer(size),
        destroyed: false,
        destroy() { this.destroyed = true; },
        mapAsync() {
          if (options.pendingMap) {
            started();
            return mapDeferred;
          }
          return Promise.resolve();
        },
        getMappedRange() { return this.bytes; },
        unmap() {},
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule({ code }: { code: string }) { return { code }; },
    createComputePipeline({ compute }: { layout: "auto"; compute: { module: unknown; entryPoint: string } }) {
      return { code: (compute.module as { code: string }).code, getBindGroupLayout() { return {}; } };
    },
    createBindGroup({ entries }: { layout: unknown; entries: Array<{ binding: number; resource: { buffer: GPUBufferLike } }> }) {
      return { buffers: entries.map(({ resource }) => resource.buffer as MockBuffer) };
    },
    createCommandEncoder() {
      let pipeline!: MockPipeline;
      let bindGroup!: MockBindGroup;
      const copies: MockCommand["copies"] = [];
      return {
        beginComputePass() {
          return { setPipeline(value: unknown) { pipeline = value as MockPipeline; }, setBindGroup(_index: number, value: unknown) { bindGroup = value as MockBindGroup; }, dispatchWorkgroups() {}, end() {} };
        },
        copyBufferToBuffer(source: GPUBufferLike, sourceOffset: number, destination: GPUBufferLike, destinationOffset: number, size: number) {
          copies.push({ source: source as MockBuffer, destination: destination as MockBuffer, sourceOffset, destinationOffset, size });
        },
        finish() { return { pipeline, bindGroup, copies } satisfies MockCommand; },
      };
    },
    queue: {
      writeBuffer(buffer: GPUBufferLike, bufferOffset: number, data: ArrayBufferView) {
        new Uint8Array((buffer as MockBuffer).bytes, bufferOffset, data.byteLength)
          .set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      },
      submit(commands: unknown[]) {
        for (const command of commands as MockCommand[]) {
          const code = command.pipeline.code;
          const inputSize = Number(/column < (\d+)u/.exec(code)?.[1]);
          const outputSize = Number(/row >= (\d+)u/.exec(code)?.[1]);
          const [inputBuffer, weightsBuffer, biasBuffer, outputBuffer] = command.bindGroup.buffers;
          const input = new Float32Array(inputBuffer!.bytes);
          const weights = new Float32Array(weightsBuffer!.bytes);
          const bias = new Float32Array(biasBuffer!.bytes);
          const output = new Float32Array(outputBuffer!.bytes);
          for (let row = 0; row < outputSize; row += 1) {
            let sum = bias[row]!;
            for (let column = 0; column < inputSize; column += 1) {
              sum = Math.fround(sum + Math.fround(weights[row * inputSize + column]! * input[column]!));
            }
            output[row] = Math.fround(sum);
          }
          for (const copy of command.copies) {
            new Uint8Array(copy.destination.bytes, copy.destinationOffset, copy.size)
              .set(new Uint8Array(copy.source.bytes, copy.sourceOffset, copy.size));
          }
        }
      },
    },
    destroy() {},
  };
  const gpu: GPUApiLike = {
    async requestAdapter() {
      return {
        features: [],
        limits,
        async requestDevice() { return device; },
      };
    },
  };
  return { gpu, mapStarted, releaseMap: release, buffers };
}

function cpuForward(model: Awaited<ReturnType<typeof loadDenseSafetensorsModel>>["model"], input: readonly number[], interventionLayer: number | null, scale: number): number[] {
  let activations = Float32Array.from(input);
  for (const [index, layer] of model.layers.entries()) {
    const output = new Float32Array(layer.outputSize);
    for (let row = 0; row < layer.outputSize; row += 1) {
      let sum = layer.bias[row]!;
      for (let column = 0; column < layer.inputSize; column += 1) {
        sum = Math.fround(sum + Math.fround(layer.weights[row * layer.inputSize + column]! * activations[column]!));
      }
      const value = layer.activation === "relu" ? Math.max(sum, 0) : sum;
      output[row] = Math.fround(value * (index === interventionLayer ? scale : 1));
    }
    activations = output;
  }
  return [...activations];
}

describe("local Dense Safetensors execution", () => {
  it("loads selected F32 weights, fingerprints them, and matches a CPU reference numerically", async () => {
    const files = await filesFor();
    const selection = describeDenseSafetensorsModel(files, config);
    const loaded = await loadDenseSafetensorsModel(files, selection);
    expect(loaded.model.modelId).toBe(parityFixture.model_id);
    expect(loaded.weightBytes).toBe(104);
    expect(loaded.executionFingerprintSha256).toMatch(/^[a-f0-9]{64}$/);

    const mock = mockGpu();
    const engine = await createWebGpuEngine(mock.gpu);
    const baseline = await executeInspectedDenseModel(files, selection, engine, { kind: "activation_scale", layer: 0, scale: 1 });
    const modified = await executeInspectedDenseModel(files, selection, engine, { kind: "activation_scale", layer: 0, scale: 0 });
    expect(baseline.model.executionFingerprintSha256).toBe(loaded.executionFingerprintSha256);
    expect(baseline.model.denseConfiguration).toEqual(loaded.configuration);
    expect(baseline.result.baseline.logits).toEqual(cpuForward(loaded.model, config.evaluation.input, null, 1));
    expect(baseline.result.modified.logits).toEqual(cpuForward(loaded.model, config.evaluation.input, 0, 1));
    expect(modified.result.modified.logits).toEqual(cpuForward(loaded.model, config.evaluation.input, 0, 0));
    expect(baseline.result.baseline.targetProbability).toBeCloseTo(0.450785, 5);
    expect(baseline.result.limitations.join(" ")).toContain("selected F32 Safetensors weights mapped by an explicit alter-dense-safetensors-v1 config");
    expect(baseline.result.limitations.join(" ")).toContain("Other Safetensors architectures remain inspection-only");
    expect(modified.result.modified.targetProbability).toBeCloseTo(0.425557, 5);
    expect(modified.result.difference).toBeCloseTo(-0.025227, 5);
    expect(engine.tracker.allocatedBytes).toBe(0);
    engine.dispose();
  });

  it("matches the shared PyTorch/browser parity fixture for activations, logits, intervention, and metrics", async () => {
    const files = await filesFor();
    const selection = describeDenseSafetensorsModel(files, config);
    const loaded = await loadDenseSafetensorsModel(files, selection);
    const mock = mockGpu();
    const engine = await createWebGpuEngine(mock.gpu);

    const unchanged = await executeInspectedDenseModel(files, selection, engine, {
      kind: "activation_scale",
      layer: parityFixture.intervention.layer,
      scale: 1,
    });
    const intervened = await executeInspectedDenseModel(files, selection, engine, parityFixture.intervention);
    const tolerance = parityFixture.reference.absolute_tolerance;

    for (const [index, value] of parityFixture.reference.baseline_logits.entries()) {
      expect(unchanged.result.baseline.logits[index]).toBeCloseTo(value, 6);
    }
    for (const [index, value] of parityFixture.reference.modified_logits.entries()) {
      expect(intervened.result.modified.logits[index]).toBeCloseTo(value, 6);
    }
    expect(unchanged.result.baseline.targetProbability).toBeCloseTo(parityFixture.reference.baseline_target_probability, 6);
    expect(intervened.result.modified.targetProbability).toBeCloseTo(parityFixture.reference.modified_target_probability, 6);
    expect(intervened.result.difference).toBeCloseTo(parityFixture.reference.probability_delta, 6);

    // A two-layer identity tail exposes layer 0's selected activation as final logits.
    const firstLayer = loaded.model.layers[parityFixture.intervention.layer]!;
    const hiddenWidth = firstLayer.outputSize;
    const identity: DenseNetworkModel = {
      ...loaded.model,
      modelId: "alter-dense-parity-hidden-v1",
      layers: [firstLayer, {
        inputSize: hiddenWidth,
        outputSize: hiddenWidth,
        weights: Float32Array.from({ length: hiddenWidth * hiddenWidth }, (_, index) => Number(Math.floor(index / hiddenWidth) === index % hiddenWidth)),
        bias: new Float32Array(hiddenWidth),
        activation: "none",
      }],
    };
    const selectedActivation = await engine.runDenseExperiment(
      identity,
      parityFixture.evaluation.input,
      0,
      { kind: "activation_scale", layer: 0, scale: 1 },
    );
    for (const [index, value] of parityFixture.reference.selected_hidden_activation.entries()) {
      expect(selectedActivation.baseline.logits[index]).toBeCloseTo(value, 6);
      expect(Math.abs((selectedActivation.baseline.logits[index] ?? 0) - value)).toBeLessThanOrEqual(tolerance);
    }

    expect(engine.tracker.allocatedBytes).toBe(0);
    engine.dispose();
  });

  it("tiles matrix rows and columns under synthetic adapter buffer limits", async () => {
    const files = await filesFor();
    const loaded = await loadDenseSafetensorsModel(files, describeDenseSafetensorsModel(files, config));
    const mock = mockGpu({ limits: { maxBufferSize: 8, maxStorageBufferBindingSize: 8, maxComputeWorkgroupsPerDimension: 1 } });
    const engine = await createWebGpuEngine(mock.gpu);
    const result = await engine.runDenseExperiment(
      loaded.model,
      config.evaluation.input,
      config.evaluation.target_index,
      parityFixture.intervention,
    );

    for (const [index, value] of cpuForward(loaded.model, config.evaluation.input, null, 1).entries()) {
      expect(result.baseline.logits[index]).toBeCloseTo(value, 5);
    }
    for (const [index, value] of cpuForward(loaded.model, config.evaluation.input, parityFixture.intervention.layer, parityFixture.intervention.scale).entries()) {
      expect(result.modified.logits[index]).toBeCloseTo(value, 5);
    }
    expect(mock.buffers.length).toBeGreaterThan(20);
    expect(mock.buffers.every((buffer) => buffer.bytes.byteLength <= 8)).toBe(true);
    expect(engine.tracker.allocatedBytes).toBe(0);
    engine.dispose();
  });

  it("releases earlier buffers when a later GPU buffer allocation fails", async () => {
    const files = await filesFor();
    const loaded = await loadDenseSafetensorsModel(files, describeDenseSafetensorsModel(files, config));
    const mock = mockGpu({ failBufferAt: 3 });
    const engine = await createWebGpuEngine(mock.gpu);

    await expect(engine.runDenseExperiment(
      loaded.model,
      config.evaluation.input,
      config.evaluation.target_index,
      { kind: "activation_scale", layer: 0, scale: 1 },
    )).rejects.toThrow("injected GPU buffer allocation failure");

    expect(mock.buffers).toHaveLength(2);
    expect(mock.buffers.every((buffer) => buffer.destroyed)).toBe(true);
    expect(engine.tracker.allocatedBytes).toBe(0);
    engine.dispose();
  });

  it("rejects any unmapped, wrong-shaped, or non-F32 tensor", async () => {
    const files = await filesFor({ ...tensorValues, "dense.extra": Float32Array.from([3]) });
    expect(() => describeDenseSafetensorsModel(files, config)).toThrow(/not referenced/);

    const wrongShape = { ...config, layers: [{ ...config.layers[0], output_size: 5 }, { ...config.layers[1], input_size: 5 }] };
    const correctlyShapedFiles = await filesFor();
    expect(() => describeDenseSafetensorsModel(correctlyShapedFiles, wrongShape)).toThrow(/shape/);

    const chunks: Uint8Array[] = [];
    const tensors: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
    let offset = 0;
    for (const [name, data] of Object.entries(tensorValues)) {
      const dtype = name === "dense.0.weight" ? "F16" : "F32";
      const bytes = dtype === "F16" ? new Uint8Array(data.length * 2) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
      tensors[name] = { dtype, shape: fixtureShapes[name]!, data_offsets: [offset, offset + bytes.byteLength] };
      chunks.push(bytes);
      offset += bytes.byteLength;
    }
    const header = new TextEncoder().encode(JSON.stringify(tensors));
    const prefix = new Uint8Array(8);
    new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength), true);
    const mixed = new File([prefix, header, ...chunks], "mixed.safetensors");
    const mixedFiles: DenseSafetensorsFile[] = [{ blob: mixed, parsed: await parseSafetensorsHeader(mixed) }];
    expect(() => describeDenseSafetensorsModel(mixedFiles, config)).toThrow(/must use F32/);
  });

  it("enforces the executable-weight cap before asking a Blob to read data", () => {
    const oversizedBlob = { size: MAX_DENSE_SAFETENSORS_WEIGHT_BYTES + 1, slice() { throw new Error("must reject before reading"); } } as unknown as Blob;
    const tensors: TensorFileDescriptor[] = [];
    const shapes: Array<{ name: string; shape: number[]; bytes: number }> = [
      { name: "dense.0.weight", shape: [2_048, 2_048], bytes: 2_048 * 2_048 * 4 },
      { name: "dense.0.bias", shape: [2_048], bytes: 2_048 * 4 },
      { name: "dense.1.weight", shape: [2_048, 2_048], bytes: 2_048 * 2_048 * 4 },
      { name: "dense.1.bias", shape: [2_048], bytes: 2_048 * 4 },
    ];
    let offset = 0;
    for (const item of shapes) {
      tensors.push({ name: item.name, shape: item.shape, dtype: "F32", elementCount: item.bytes / 4, byteLength: item.bytes, fileName: "oversized.safetensors", dataStart: offset, dataEnd: offset + item.bytes });
      offset += item.bytes;
    }
    const parsed: ParsedSafetensorsFile = { fileName: "oversized.safetensors", fileBytes: oversizedBlob.size, headerBytes: 0, dataStart: 0, tensors };
    const files: DenseSafetensorsFile[] = [{ blob: oversizedBlob, parsed }];
    const oversizedConfig = {
      ...config,
      evaluation: { input: Array.from({ length: 2_048 }, () => 0), target_index: 0 },
      layers: [
        { input_size: 2_048, output_size: 2_048, weight: "dense.0.weight", bias: "dense.0.bias", activation: "relu" },
        { input_size: 2_048, output_size: 2_048, weight: "dense.1.weight", bias: "dense.1.bias", activation: "none" },
      ],
    };
    expect(() => describeDenseSafetensorsModel(files, oversizedConfig)).toThrow(/32 MiB/);
  });

  it("rejects cancellation before loading any tensor bytes", async () => {
    const files = await filesFor();
    const selection = describeDenseSafetensorsModel(files, config);
    const controller = new AbortController();
    controller.abort();
    await expect(loadDenseSafetensorsModel(files, selection, controller.signal)).rejects.toMatchObject({ code: "EXPERIMENT_CANCELLED" });
  });

  it("returns promptly when cancellation occurs during an asynchronous local file read", async () => {
    const files = await filesFor();
    const selection = describeDenseSafetensorsModel(files, config);
    let readStarted!: () => void;
    const started = new Promise<void>((resolve) => { readStarted = resolve; });
    const pendingBlob = {
      size: files[0]!.blob.size,
      slice() {
        return { arrayBuffer() {
          readStarted();
          return new Promise<ArrayBuffer>(() => {});
        } } as Blob;
      },
    } as unknown as Blob;
    const pendingFiles = [{ ...files[0]!, blob: pendingBlob }];
    const controller = new AbortController();
    const load = loadDenseSafetensorsModel(pendingFiles, selection, controller.signal);
    await started;
    controller.abort();
    await expect(load).rejects.toMatchObject({ code: "EXPERIMENT_CANCELLED" });
  });

  it("releases GPU buffers and returns promptly when mapped readback is cancelled", async () => {
    const files = await filesFor();
    const loaded = await loadDenseSafetensorsModel(files, describeDenseSafetensorsModel(files, config));
    const mock = mockGpu({ pendingMap: true });
    const engine = await createWebGpuEngine(mock.gpu);
    const controller = new AbortController();
    const run = engine.runDenseExperiment(loaded.model, config.evaluation.input, config.evaluation.target_index, { kind: "activation_scale", layer: 0, scale: 1 }, { signal: controller.signal });
    await mock.mapStarted;
    controller.abort();
    await expect(run).rejects.toMatchObject({ code: "EXPERIMENT_CANCELLED" });
    expect(engine.tracker.allocatedBytes).toBe(0);
    expect(mock.buffers.every((buffer) => buffer.destroyed)).toBe(true);
    mock.releaseMap();
    engine.dispose();
  });

  it("reports operation timeout separately from user cancellation", async () => {
    const files = await filesFor();
    const loaded = await loadDenseSafetensorsModel(files, describeDenseSafetensorsModel(files, config));
    const mock = mockGpu({ pendingMap: true });
    const engine = await createWebGpuEngine(mock.gpu);
    const controller = new AbortController();
    const run = engine.runDenseExperiment(loaded.model, config.evaluation.input, config.evaluation.target_index, { kind: "activation_scale", layer: 0, scale: 1 }, { signal: controller.signal });
    await mock.mapStarted;
    controller.abort(new DOMException("timeout", "TimeoutError"));
    await expect(run).rejects.toMatchObject({ code: "OPERATION_TIMEOUT" });
    mock.releaseMap();
    engine.dispose();
  });

  it("optimizes uploaded Dense v1 tensors on the WebGPU path and exports a separate executable checkpoint", async () => {
    const shapes = {
      "dense.0.weight": [1, 2], "dense.0.bias": [1],
      "dense.1.weight": [2, 1], "dense.1.bias": [2],
    };
    const values = {
      "dense.0.weight": Float32Array.from([1, 0]),
      "dense.0.bias": Float32Array.from([0]),
      "dense.1.weight": Float32Array.from([1, -1]),
      "dense.1.bias": Float32Array.from([0, 0]),
    };
    const source = makeSafetensors(values, "uploaded-dense.safetensors", shapes);
    const sourceFiles = [{ blob: source, parsed: await parseSafetensorsHeader(source) }];
    const configuration = {
      model_type: DENSE_SAFETENSORS_MODEL_TYPE,
      model_id: "uploaded-dense",
      display_name: "Uploaded Dense",
      evaluation: { input: [1, 0], target_index: 0 },
      layers: [
        { input_size: 2, output_size: 1, weight: "dense.0.weight", bias: "dense.0.bias", activation: "relu" },
        { input_size: 1, output_size: 2, weight: "dense.1.weight", bias: "dense.1.bias", activation: "none" },
      ],
    };
    const loaded = await loadDenseSafetensorsModel(sourceFiles, describeDenseSafetensorsModel(sourceFiles, configuration));
    const mock = mockGpu();
    const engine = await createWebGpuEngine(mock.gpu);
    const result = await optimizeDenseSafetensorsModel(loaded, {
      schemaVersion: "1.0",
      optimizationId: "uploaded-dense-optimization",
      objective: { metric: "target-probability", direction: "maximize", minimumHeldOutImprovement: 0, alpha: 0.05, bootstrapResamples: 1024 },
      development: { datasetId: "uploaded-dense-data", revision: "1", split: "dev", examples: [{ input: [1, 0], targetIndex: 0 }] },
      heldOut: { datasetId: "uploaded-dense-data", revision: "1", split: "held-out", examples: [1.2, 1.4, 1.6, 1.8, 2].map((value) => ({ input: [value, 0], targetIndex: 0 })) },
      heldOutRegressionSets: [{ name: "zero-activation", datasetId: "uploaded-dense-data", revision: "1", split: "held-out-regression", maxWorsening: 0.02, examples: [{ input: [0, 1], targetIndex: 1 }] }],
    }, engine);

    expect(result.status).toBe("accepted");
    expect(result.selectedIntervention).toEqual({ kind: "activation_scale", layer: 0, scale: 1.5 });
    expect(result.statisticalSupport).toBe("supported");
    expect(result.sourceExecutionFingerprintSha256).toBe(loaded.executionFingerprintSha256);
    expect(result.optimizedExecutionFingerprintSha256).toBe(result.artifact?.executionFingerprintSha256);
    expect(result.resourceUsage.forwardPasses).toBeLessThanOrEqual(16);
    expect(result.artifact).not.toBeNull();
    const outputFiles = [{ blob: result.artifact!.weights, parsed: await parseSafetensorsHeader(result.artifact!.weights) }];
    expect(outputFiles[0]!.parsed.metadata?.alter_source_execution_fingerprint_sha256).toBe(loaded.executionFingerprintSha256);
    const outputSelection = describeDenseSafetensorsModel(outputFiles, JSON.parse(await result.artifact!.configuration.text()));
    const exported = await loadDenseSafetensorsModel(outputFiles, outputSelection);
    const expected = cpuForward(loaded.model, [1.6, 0], 0, 1.5);
    const actual = cpuForward(exported.model, [1.6, 0], null, 1);
    expect(actual[0]).toBeCloseTo(expected[0]!, 5);
    expect(actual[1]).toBeCloseTo(expected[1]!, 5);
    expect(loaded.model.layers[1]!.weights).toEqual(Float32Array.from([1, -1]));
    expect(engine.tracker.allocatedBytes).toBe(0);
    engine.dispose();
  });
});
