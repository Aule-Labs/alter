import { AlterBrowserError } from "./errors.js";
import { type ParsedSafetensorsFile, type TensorFileDescriptor } from "./safetensors.js";
import { MAX_COMBINED_SAFETENSORS_HEADER_BYTES } from "./resource.js";
import type { DenseIntervention, DenseLayer, DenseNetworkModel } from "./webgpu.js";

export const DENSE_SAFETENSORS_MODEL_TYPE = "alter-dense-safetensors-v1";
export const MAX_DENSE_SAFETENSORS_LAYERS = 8;
export const MAX_DENSE_SAFETENSORS_DIMENSION = 4_096;
export const MAX_DENSE_SAFETENSORS_WEIGHT_BYTES = 32 * 1024 * 1024;

export interface DenseSafetensorsLayerConfig {
  input_size: number;
  output_size: number;
  weight: string;
  bias: string;
  activation: "relu" | "none";
}

export interface DenseSafetensorsConfiguration {
  model_type: typeof DENSE_SAFETENSORS_MODEL_TYPE;
  model_id: string;
  display_name: string;
  evaluation: { input: number[]; target_index: number };
  layers: DenseSafetensorsLayerConfig[];
}

export interface DenseSafetensorsFile {
  blob: Blob;
  parsed: ParsedSafetensorsFile;
}

export interface DenseSafetensorsSelection {
  configuration: DenseSafetensorsConfiguration;
  weightBytes: number;
  layerCount: number;
  inputSize: number;
  outputSize: number;
  targetIndex: number;
}

export interface LoadedDenseSafetensorsModel {
  model: DenseNetworkModel;
  configuration: DenseSafetensorsConfiguration;
  weightBytes: number;
  executionFingerprintSha256: string;
}

export interface OptimizedDenseSafetensorsPackage {
  weights: Blob;
  configuration: Blob;
  weightsFileName: string;
  configurationFileName: string;
  executionFingerprintSha256: string;
}

function invalid(message: string): never {
  throw new AlterBrowserError("MODEL_ARCHITECTURE_UNSUPPORTED", message);
}

function record(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

function exactKeys(value: Record<string, unknown>, allowed: readonly string[], label: string): void {
  const unknown = Object.keys(value).find((key) => !allowed.includes(key));
  if (unknown) invalid(`${label} contains unsupported field ${unknown}.`);
}

function positiveDimension(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || Number(value) <= 0 || Number(value) > MAX_DENSE_SAFETENSORS_DIMENSION) {
    invalid(`${label} must be an integer from 1 to ${MAX_DENSE_SAFETENSORS_DIMENSION}.`);
  }
  return Number(value);
}

function aborted(signal?: AbortSignal): void {
  if (!signal?.aborted) return;
  const reason = signal.reason;
  if (reason instanceof AlterBrowserError) throw reason;
  if (reason && typeof reason === "object" && "name" in reason && reason.name === "TimeoutError") {
    throw new AlterBrowserError("OPERATION_TIMEOUT", "The local model load exceeded the 120 second operation limit.");
  }
  throw new AlterBrowserError("EXPERIMENT_CANCELLED", "Experiment cancelled while loading local weights.");
}

function awaitWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(aborted(signal));
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const cleanup = () => signal.removeEventListener("abort", onAbort);
    const onAbort = () => {
      settled = true;
      cleanup();
      try {
        aborted(signal);
      } catch (error) {
        reject(error);
      }
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then((value) => {
      if (settled) return;
      cleanup();
      resolve(value);
    }, (error: unknown) => {
      if (settled) return;
      cleanup();
      reject(error);
    });
  });
}

function allTensors(files: readonly DenseSafetensorsFile[]): Map<string, { file: Blob; tensor: TensorFileDescriptor }> {
  const tensors = new Map<string, { file: Blob; tensor: TensorFileDescriptor }>();
  for (const { blob, parsed } of files) {
    for (const tensor of parsed.tensors) {
      if (tensors.has(tensor.name)) invalid(`Tensor ${tensor.name} appears in more than one selected shard.`);
      tensors.set(tensor.name, { file: blob, tensor });
    }
  }
  return tensors;
}

/** Validate the complete config-to-tensor mapping without reading tensor data. */
export function describeDenseSafetensorsModel(
  files: readonly DenseSafetensorsFile[],
  input: unknown,
): DenseSafetensorsSelection {
  if (!record(input) || input.model_type !== DENSE_SAFETENSORS_MODEL_TYPE) {
    invalid(`Browser execution requires config.json model_type "${DENSE_SAFETENSORS_MODEL_TYPE}". Other Safetensors models remain inspection-only.`);
  }
  exactKeys(input, ["model_type", "model_id", "display_name", "evaluation", "layers"], "Dense model config");
  if (typeof input.model_id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(input.model_id)) {
    invalid("Dense model config model_id must be a stable identifier of at most 128 characters.");
  }
  const displayName = typeof input.display_name === "string" ? input.display_name.trim() : input.model_id;
  if (!displayName || displayName.length > 128) invalid("Dense model config display_name must contain 1 to 128 characters.");
  if (!record(input.evaluation)) invalid("Dense model config requires an evaluation object.");
  exactKeys(input.evaluation, ["input", "target_index"], "Dense evaluation");
  if (!Array.isArray(input.evaluation.input) || input.evaluation.input.length === 0 || input.evaluation.input.length > MAX_DENSE_SAFETENSORS_DIMENSION
    || input.evaluation.input.some((value) => typeof value !== "number" || !Number.isFinite(value) || Math.abs(value) > 3.4028234663852886e38)) {
    invalid("Dense evaluation input must contain finite f32 values and match the first layer input size.");
  }
  if (!Number.isSafeInteger(input.evaluation.target_index) || Number(input.evaluation.target_index) < 0) {
    invalid("Dense evaluation target_index must be a non-negative integer.");
  }
  if (!Array.isArray(input.layers) || input.layers.length < 2 || input.layers.length > MAX_DENSE_SAFETENSORS_LAYERS) {
    invalid(`Dense model config must define 2 to ${MAX_DENSE_SAFETENSORS_LAYERS} layers, including a hidden layer and an output layer.`);
  }

  const tensors = allTensors(files);
  const mappedNames = new Set<string>();
  const layers: DenseSafetensorsLayerConfig[] = [];
  let expectedInput = Number.NaN;
  let totalWeightBytes = 0;
  for (const [index, rawLayer] of input.layers.entries()) {
    if (!record(rawLayer)) invalid(`Dense layer ${index} must be an object.`);
    exactKeys(rawLayer, ["input_size", "output_size", "weight", "bias", "activation"], `Dense layer ${index}`);
    const inputSize = positiveDimension(rawLayer.input_size, `Dense layer ${index} input_size`);
    const outputSize = positiveDimension(rawLayer.output_size, `Dense layer ${index} output_size`);
    if (index === 0) expectedInput = inputSize;
    if (inputSize !== expectedInput) invalid(`Dense layer ${index} input_size does not match the preceding layer output_size.`);
    if (typeof rawLayer.weight !== "string" || !rawLayer.weight || typeof rawLayer.bias !== "string" || !rawLayer.bias || rawLayer.weight === rawLayer.bias) {
      invalid(`Dense layer ${index} must name distinct weight and bias tensors.`);
    }
    if (rawLayer.activation !== "relu" && rawLayer.activation !== "none") invalid(`Dense layer ${index} activation must be "relu" or "none".`);
    if (index === input.layers.length - 1 && rawLayer.activation !== "none") invalid('The final dense layer must use activation "none" so its output remains logits.');

    const expectedShapes: Array<[string, number[]]> = [
      [rawLayer.weight, [outputSize, inputSize]],
      [rawLayer.bias, [outputSize]],
    ];
    for (const [name, shape] of expectedShapes) {
      if (mappedNames.has(name)) invalid(`Tensor ${name} is mapped more than once.`);
      const match = tensors.get(name);
      if (!match) invalid(`Dense layer ${index} references missing tensor ${name}.`);
      if (match.tensor.dtype !== "F32") invalid(`Tensor ${name} must use F32; ${match.tensor.dtype} is unsupported for local dense execution.`);
      if (match.tensor.shape.length !== shape.length || match.tensor.shape.some((dimension, axis) => dimension !== shape[axis])) {
        invalid(`Tensor ${name} has shape [${match.tensor.shape.join(", ")}]; config requires [${shape.join(", ")}].`);
      }
      mappedNames.add(name);
      totalWeightBytes += match.tensor.byteLength;
      if (!Number.isSafeInteger(totalWeightBytes) || totalWeightBytes > MAX_DENSE_SAFETENSORS_WEIGHT_BYTES) {
        throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", `Executable dense tensors exceed the ${MAX_DENSE_SAFETENSORS_WEIGHT_BYTES / (1024 * 1024)} MiB local execution limit.`);
      }
    }
    layers.push({ input_size: inputSize, output_size: outputSize, weight: rawLayer.weight, bias: rawLayer.bias, activation: rawLayer.activation });
    expectedInput = outputSize;
  }

  if (Number(input.evaluation.input.length) !== layers[0]!.input_size) invalid("Dense evaluation input length must match the first layer input_size.");
  if (Number(input.evaluation.target_index) >= layers[layers.length - 1]!.output_size) invalid("Dense evaluation target_index is outside the final layer output range.");
  if (mappedNames.size !== tensors.size) {
    const unreferenced = [...tensors.keys()].find((name) => !mappedNames.has(name));
    invalid(`Tensor ${unreferenced ?? "(unknown)"} is not referenced by the dense model config.`);
  }

  const configuration: DenseSafetensorsConfiguration = {
    model_type: DENSE_SAFETENSORS_MODEL_TYPE,
    model_id: input.model_id,
    display_name: displayName,
    evaluation: { input: [...input.evaluation.input] as number[], target_index: Number(input.evaluation.target_index) },
    layers,
  };
  return {
    configuration,
    weightBytes: totalWeightBytes,
    layerCount: layers.length,
    inputSize: layers[0]!.input_size,
    outputSize: layers[layers.length - 1]!.output_size,
    targetIndex: configuration.evaluation.target_index,
  };
}

function canonicalConfiguration(configuration: DenseSafetensorsConfiguration): Uint8Array {
  return new TextEncoder().encode(JSON.stringify(configuration));
}

export async function loadDenseSafetensorsModel(
  files: readonly DenseSafetensorsFile[],
  selection: DenseSafetensorsSelection,
  signal?: AbortSignal,
  onProgress?: (completedTensors: number, totalTensors: number) => void,
): Promise<LoadedDenseSafetensorsModel> {
  const validated = describeDenseSafetensorsModel(files, selection.configuration);
  if (validated.weightBytes !== selection.weightBytes) invalid("Loaded tensor sizes changed after inspection. Select the model files again.");
  aborted(signal);

  const tensors = allTensors(files);
  const configBytes = canonicalConfiguration(selection.configuration);
  const fingerprintInput = new Uint8Array(configBytes.byteLength + selection.weightBytes);
  fingerprintInput.set(configBytes);
  const layers: DenseLayer[] = [];
  const tensorCount = selection.configuration.layers.length * 2;
  let completedTensors = 0;
  let fingerprintOffset = configBytes.byteLength;

  const readTensor = async (name: string): Promise<Float32Array> => {
    aborted(signal);
    const match = tensors.get(name);
    if (!match) invalid(`Tensor ${name} is no longer available. Select the model files again.`);
    const bytes = await awaitWithSignal(match.file.slice(match.tensor.dataStart, match.tensor.dataEnd).arrayBuffer(), signal);
    aborted(signal);
    if (bytes.byteLength !== match.tensor.byteLength || bytes.byteLength % 4 !== 0) invalid(`Tensor ${name} changed after inspection or has an invalid F32 byte length.`);
    fingerprintInput.set(new Uint8Array(bytes), fingerprintOffset);
    fingerprintOffset += bytes.byteLength;
    const values = new Float32Array(bytes.byteLength / 4);
    const view = new DataView(bytes);
    for (let index = 0; index < values.length; index += 1) {
      if ((index & 262_143) === 0) {
        aborted(signal);
        if (index > 0) await new Promise<void>((resolve) => setTimeout(resolve, 0));
      }
      const value = view.getFloat32(index * 4, true);
      if (!Number.isFinite(value)) invalid(`Tensor ${name} contains a non-finite F32 value.`);
      values[index] = value;
    }
    completedTensors += 1;
    onProgress?.(completedTensors, tensorCount);
    return values;
  };

  for (const layer of selection.configuration.layers) {
    const weights = await readTensor(layer.weight);
    const bias = await readTensor(layer.bias);
    layers.push({
      inputSize: layer.input_size,
      outputSize: layer.output_size,
      weights,
      bias,
      activation: layer.activation,
    });
  }

  aborted(signal);
  if (fingerprintOffset !== fingerprintInput.byteLength) invalid("Dense model fingerprint input length is inconsistent.");
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new AlterBrowserError("OPERATION_UNSUPPORTED", "This browser does not provide Web Crypto SHA-256; local dense execution requires a secure context.");
  const digest = await awaitWithSignal(subtle.digest("SHA-256", fingerprintInput), signal);
  aborted(signal);
  const executionFingerprintSha256 = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  return {
    model: {
      schemaVersion: "1.0",
      modelId: selection.configuration.model_id,
      displayName: selection.configuration.display_name,
      architecture: "alter-dense-v1",
      layers,
    },
    configuration: selection.configuration,
    weightBytes: selection.weightBytes,
    executionFingerprintSha256,
  };
}

/** Create a separate executable checkpoint by folding one hidden activation scale into the next layer. */
export async function createOptimizedDenseSafetensorsPackage(
  loaded: LoadedDenseSafetensorsModel,
  intervention: DenseIntervention,
  optimizationId: string,
): Promise<OptimizedDenseSafetensorsPackage> {
  if (intervention.kind !== "activation_scale" || !Number.isSafeInteger(intervention.layer)
    || intervention.layer < 0 || intervention.layer >= loaded.model.layers.length - 1
    || !Number.isFinite(intervention.scale) || Math.abs(intervention.scale) > 10) {
    invalid("The optimized Dense checkpoint requires a supported hidden-layer activation scale.");
  }
  const nextLayerIndex = intervention.layer + 1;
  const outputLayers: DenseLayer[] = loaded.model.layers.map((layer, index) => {
    const weights = Float32Array.from(layer.weights);
    const bias = Float32Array.from(layer.bias);
    if (index === nextLayerIndex) {
      for (let weightIndex = 0; weightIndex < weights.length; weightIndex += 1) {
        const scaled = Math.fround(weights[weightIndex]! * intervention.scale);
        if (!Number.isFinite(scaled)) invalid("Activation scaling would create a non-finite optimized weight.");
        weights[weightIndex] = scaled;
      }
    }
    return { inputSize: layer.inputSize, outputSize: layer.outputSize, weights, bias, ...(layer.activation ? { activation: layer.activation } : {}) };
  });
  const modelIdBase = `${loaded.configuration.model_id.slice(0, 118)}-optimized`;
  const configuration: DenseSafetensorsConfiguration = {
    ...loaded.configuration,
    model_id: modelIdBase,
    display_name: `${loaded.configuration.display_name.slice(0, 112)} (optimized)`,
    layers: loaded.configuration.layers.map((layer) => ({ ...layer })),
  };
  const tensorEntries: Array<{ name: string; shape: number[]; bytes: Uint8Array }> = [];
  for (const [index, layer] of configuration.layers.entries()) {
    const data = outputLayers[index]!;
    tensorEntries.push({ name: layer.weight, shape: [layer.output_size, layer.input_size], bytes: f32Bytes(data.weights) });
    tensorEntries.push({ name: layer.bias, shape: [layer.output_size], bytes: f32Bytes(data.bias) });
  }
  let offset = 0;
  const header: Record<string, { dtype: "F32"; shape: number[]; data_offsets: [number, number] }> = {};
  for (const tensor of tensorEntries) {
    const end = offset + tensor.bytes.byteLength;
    if (!Number.isSafeInteger(end) || end > MAX_DENSE_SAFETENSORS_WEIGHT_BYTES) invalid("The optimized checkpoint exceeds the Dense v1 32 MiB tensor limit.");
    header[tensor.name] = { dtype: "F32", shape: tensor.shape, data_offsets: [offset, end] };
    offset = end;
  }
  const headerText = JSON.stringify(header);
  const configBytes = new TextEncoder().encode(JSON.stringify(configuration));
  const fingerprintInput = new Uint8Array(configBytes.byteLength + offset);
  fingerprintInput.set(configBytes);
  let fingerprintOffset = configBytes.byteLength;
  for (const tensor of tensorEntries) {
    fingerprintInput.set(tensor.bytes, fingerprintOffset);
    fingerprintOffset += tensor.bytes.byteLength;
  }
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new AlterBrowserError("OPERATION_UNSUPPORTED", "Web Crypto SHA-256 is required to bind the exported Dense checkpoint to its source.");
  const digest = await subtle.digest("SHA-256", fingerprintInput);
  const executionFingerprintSha256 = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  const headerRecord = JSON.parse(headerText) as Record<string, unknown>;
  headerRecord.__metadata__ = {
    alter_source_execution_fingerprint_sha256: loaded.executionFingerprintSha256,
    alter_optimized_execution_fingerprint_sha256: executionFingerprintSha256,
    alter_optimization_id: optimizationId,
    alter_intervention: JSON.stringify(intervention),
  };
  const headerTextBytes = new TextEncoder().encode(JSON.stringify(headerRecord));
  const padding = (8 - (headerTextBytes.byteLength % 8)) % 8;
  const headerBytes = new TextEncoder().encode(new TextDecoder().decode(headerTextBytes) + " ".repeat(padding));
  if (headerBytes.byteLength > MAX_COMBINED_SAFETENSORS_HEADER_BYTES) invalid("The optimized Safetensors header exceeds the browser header limit.");
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  const weights = new Blob([toArrayBuffer(prefix), toArrayBuffer(headerBytes), ...tensorEntries.map((tensor) => toArrayBuffer(tensor.bytes))], { type: "application/octet-stream" });
  if (weights.size > MAX_DENSE_SAFETENSORS_WEIGHT_BYTES + MAX_COMBINED_SAFETENSORS_HEADER_BYTES + 8) invalid("The optimized checkpoint exceeds the local export byte limit.");
  return {
    weights,
    configuration: new Blob([JSON.stringify(configuration, null, 2)], { type: "application/json" }),
    weightsFileName: `${configuration.model_id}.safetensors`,
    configurationFileName: "config.json",
    executionFingerprintSha256,
  };
}

function f32Bytes(values: Float32Array | number[]): Uint8Array {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  for (let index = 0; index < values.length; index += 1) view.setFloat32(index * 4, values[index]!, true);
  return bytes;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const copy = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(copy).set(bytes);
  return copy;
}
