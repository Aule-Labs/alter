import { ALTER_SCHEMA_VERSION, RUNTIME_LIMITS_V1, validateModelManifest, type ModelManifest, type TensorDescriptor, type TensorDType } from "@alter/shared";
import { AlterBrowserError } from "./errors.js";
import { parseJsonRejectingDuplicateKeys } from "./strict-json.js";
import {
  checkedByteLength,
  checkedProduct,
  estimateBrowserMemory,
  MAX_COMBINED_SAFETENSORS_HEADER_BYTES,
  MAX_CONFIG_JSON_BYTES,
  MAX_MODEL_BYTES,
  MAX_SAFETENSORS_HEADER_BYTES,
} from "./resource.js";

const MAX_SAFETENSORS_SHARDS = RUNTIME_LIMITS_V1.modelMetadata.browser.maxShards;
const MAX_SAFETENSORS_TENSORS = RUNTIME_LIMITS_V1.modelMetadata.browser.maxTensors;

const DTYPE_BYTES: Record<string, number> = {
  BOOL: 1,
  U8: 1,
  I8: 1,
  U16: 2,
  I16: 2,
  F16: 2,
  BF16: 2,
  U32: 4,
  I32: 4,
  F32: 4,
  U64: 8,
  I64: 8,
  F64: 8,
};

export interface TensorFileDescriptor extends TensorDescriptor {
  fileName: string;
  dataStart: number;
  dataEnd: number;
}

export interface ParsedSafetensorsFile {
  fileName: string;
  fileBytes: number;
  headerBytes: number;
  dataStart: number;
  tensors: TensorFileDescriptor[];
  metadata?: Record<string, string>;
}

/** Minimal random-access source used by local Blobs and explicit HTTP range readers. */
export interface SafetensorsByteSource {
  readonly name?: string;
  readonly size: number;
  readRange(start: number, end: number): Promise<ArrayBuffer>;
}

type SafetensorsInput = (Blob & { name?: string }) | SafetensorsByteSource;

function isByteSource(file: SafetensorsInput): file is SafetensorsByteSource {
  return "readRange" in file && typeof file.readRange === "function";
}

async function readRange(file: SafetensorsInput, start: number, end: number): Promise<ArrayBuffer> {
  return isByteSource(file) ? file.readRange(start, end) : file.slice(start, end).arrayBuffer();
}

interface HeaderTensor {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

async function preflightSafetensorsHeaders(
  files: readonly SafetensorsInput[],
  maxHeaderBytes = MAX_SAFETENSORS_HEADER_BYTES,
  maxCombinedHeaderBytes = MAX_COMBINED_SAFETENSORS_HEADER_BYTES,
): Promise<number[]> {
  if (files.length === 0) throw new AlterBrowserError("MODEL_INVALID", "Select at least one Safetensors file.");
  if (files.length > MAX_SAFETENSORS_SHARDS) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `Selected Safetensors shards exceed the ${MAX_SAFETENSORS_SHARDS}-file limit.`);
  }
  const headerSizes: number[] = [];
  let combinedHeaderBytes = 0;
  for (const file of files) {
    if (!Number.isSafeInteger(file.size) || file.size < 8) {
      throw new AlterBrowserError("MODEL_INVALID", `${file.name ?? "File"} is shorter than a Safetensors header.`);
    }
    const prefix = await readRange(file, 0, 8);
    if (prefix.byteLength !== 8) throw new AlterBrowserError("MODEL_INVALID", `${file.name ?? "File"} has a truncated Safetensors prefix.`);
    const headerBytes = new DataView(prefix).getBigUint64(0, true);
    if (headerBytes <= 0n || headerBytes > BigInt(maxHeaderBytes)) {
      throw new AlterBrowserError("MODEL_INVALID", `Safetensors header length is invalid or exceeds the ${maxHeaderBytes}-byte per-file header limit.`);
    }
    if (headerBytes > BigInt(file.size - 8)) {
      throw new AlterBrowserError("MODEL_INVALID", "Safetensors header extends beyond the selected file.");
    }
    const size = Number(headerBytes);
    combinedHeaderBytes += size;
    if (combinedHeaderBytes > maxCombinedHeaderBytes) {
      throw new AlterBrowserError("MODEL_INVALID", `Combined Safetensors headers exceed the ${maxCombinedHeaderBytes}-byte parsing limit.`);
    }
    headerSizes.push(size);
  }
  return headerSizes;
}

async function parseSafetensorsHeaderWithSize(
  file: SafetensorsInput,
  headerSize: number,
  tensorLimit = MAX_SAFETENSORS_TENSORS,
  allowUnsupportedDtypes = false,
): Promise<ParsedSafetensorsFile> {
  if (file.size < 8) throw new AlterBrowserError("MODEL_INVALID", `${file.name ?? "File"} is shorter than a Safetensors header.`);
  const headerBuffer = await readRange(file, 8, 8 + headerSize);
  if (headerBuffer.byteLength !== headerSize) throw new AlterBrowserError("MODEL_INVALID", `${file.name ?? "File"} has a truncated Safetensors header.`);
  let parsed: unknown;
  try {
    parsed = parseJsonRejectingDuplicateKeys(new TextDecoder("utf-8", { fatal: true }).decode(headerBuffer));
  } catch (cause) {
    throw new AlterBrowserError("MODEL_INVALID", "Safetensors header is not valid UTF-8 JSON or contains duplicate object keys.", { cause });
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new AlterBrowserError("MODEL_INVALID", "Safetensors header must be a JSON object.");
  }

  const header = parsed as Record<string, unknown>;
  const dataStart = 8 + headerSize;
  const tensorEntries: TensorFileDescriptor[] = [];
  const intervals: Array<[number, number, string]> = [];

  let headerTensorCount = 0;
  for (const name in header) {
    if (Object.hasOwn(header, name) && name !== "__metadata__") headerTensorCount += 1;
  }
  if (headerTensorCount > tensorLimit) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `Safetensors header exceeds the configured ${tensorLimit} tensor limit.`);
  }

  for (const [name, raw] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${name} has an invalid descriptor.`);
    }
    const item = raw as Partial<HeaderTensor>;
    if (typeof item.dtype !== "string" || (!allowUnsupportedDtypes && !(item.dtype in DTYPE_BYTES)) || !Array.isArray(item.shape) || !Array.isArray(item.data_offsets) || item.data_offsets.length !== 2) {
      throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${name} uses an unsupported or malformed descriptor.`);
    }
    const shape = item.shape;
    const dtype = item.dtype as TensorDType;
    const elementCount = checkedProduct(shape, `Tensor ${name}`);
    const dtypeByteLength = DTYPE_BYTES[dtype];
    if (dtypeByteLength === undefined && !allowUnsupportedDtypes) {
      throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${name} uses an unsupported dtype.`);
    }
    const [start, end] = item.data_offsets as [number, number];
    const expectedBytes = dtypeByteLength === undefined ? undefined : checkedByteLength(elementCount, dtypeByteLength, `Tensor ${name}`);
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || end > file.size - dataStart || (expectedBytes !== undefined && end - start !== expectedBytes)) {
      throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${name} has offsets inconsistent with its shape and dtype.`);
    }
    intervals.push([start, end, name]);
    const layerMatch = /(?:^|\.)(?:h|layers|blocks)\.(\d+)(?:\.|$)/.exec(name);
    const component = name.includes("attn") || name.includes("attention") ? "attention" : name.includes("mlp") ? "mlp" : undefined;
    tensorEntries.push({
      name,
      shape: [...shape],
      dtype,
      elementCount,
      byteLength: expectedBytes ?? end - start,
      ...(layerMatch ? { layer: Number(layerMatch[1]) } : {}),
      ...(component ? { component } : {}),
      fileName: file.name ?? "model.safetensors",
      dataStart: dataStart + start,
      dataEnd: dataStart + end,
    });
  }

  intervals.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (let index = 1; index < intervals.length; index += 1) {
    const previous = intervals[index - 1]!;
    const current = intervals[index]!;
    if (current[0] < previous[1]) {
      throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${current[2]} overlaps tensor ${previous[2]}.`);
    }
  }

  const rawMetadata = header.__metadata__;
  const metadata = rawMetadata && typeof rawMetadata === "object" && !Array.isArray(rawMetadata)
    ? Object.fromEntries(Object.entries(rawMetadata).filter((entry): entry is [string, string] => typeof entry[1] === "string"))
    : undefined;
  return {
    fileName: file.name ?? "model.safetensors",
    fileBytes: file.size,
    headerBytes: headerSize,
    dataStart,
    tensors: tensorEntries,
    ...(metadata ? { metadata } : {}),
  };
}

export async function parseSafetensorsHeader(file: Blob & { name?: string }): Promise<ParsedSafetensorsFile> {
  return parseSafetensorsHeaderSource(file);
}

export interface ParseSafetensorsSourceOptions {
  tensorLimit?: number;
  maxHeaderBytes?: number;
  maxCombinedHeaderBytes?: number;
  /** Keep unknown storage types as metadata-only descriptors for callers that can skip them safely. */
  allowUnsupportedDtypes?: boolean;
}

export async function parseSafetensorsHeaderSource(file: SafetensorsInput, options: ParseSafetensorsSourceOptions = {}): Promise<ParsedSafetensorsFile> {
  const tensorLimit = options.tensorLimit ?? MAX_SAFETENSORS_TENSORS;
  const maxHeaderBytes = options.maxHeaderBytes ?? MAX_SAFETENSORS_HEADER_BYTES;
  const maxCombinedHeaderBytes = options.maxCombinedHeaderBytes ?? MAX_COMBINED_SAFETENSORS_HEADER_BYTES;
  if (!Number.isSafeInteger(tensorLimit) || tensorLimit < 0) throw new TypeError("tensorLimit must be a non-negative safe integer.");
  if (tensorLimit > MAX_SAFETENSORS_TENSORS) throw new TypeError(`tensorLimit cannot exceed the browser parser cap of ${MAX_SAFETENSORS_TENSORS}.`);
  if (!Number.isSafeInteger(maxHeaderBytes) || maxHeaderBytes <= 0) throw new TypeError("maxHeaderBytes must be a positive safe integer.");
  if (!Number.isSafeInteger(maxCombinedHeaderBytes) || maxCombinedHeaderBytes <= 0) throw new TypeError("maxCombinedHeaderBytes must be a positive safe integer.");
  if (maxHeaderBytes > RUNTIME_LIMITS_V1.maxHeaderBytes) throw new TypeError(`maxHeaderBytes cannot exceed the shared runtime limit v1 ceiling of ${RUNTIME_LIMITS_V1.maxHeaderBytes}.`);
  if (maxCombinedHeaderBytes > RUNTIME_LIMITS_V1.maxTotalHeaderBytes) throw new TypeError(`maxCombinedHeaderBytes cannot exceed the shared runtime limit v1 ceiling of ${RUNTIME_LIMITS_V1.maxTotalHeaderBytes}.`);
  const [headerSize] = await preflightSafetensorsHeaders([file], maxHeaderBytes, maxCombinedHeaderBytes);
  return parseSafetensorsHeaderWithSize(file, headerSize!, tensorLimit, options.allowUnsupportedDtypes ?? false);
}

export interface InspectSafetensorsOptions {
  modelId?: string;
  displayName?: string;
  configurationFile?: Blob;
}

async function readConfigurationFile(file?: Blob): Promise<Record<string, unknown> | undefined> {
  if (!file) return undefined;
  if (!Number.isSafeInteger(file.size) || file.size < 0 || file.size > MAX_CONFIG_JSON_BYTES) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `config.json exceeds the ${MAX_CONFIG_JSON_BYTES / (1024 * 1024)} MiB metadata limit.`);
  }
  let configuration: unknown;
  try {
    const bytes = await file.arrayBuffer();
    if (bytes.byteLength !== file.size) throw new Error("config.json size changed while reading.");
    configuration = parseJsonRejectingDuplicateKeys(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch (cause) {
    throw new AlterBrowserError("MODEL_INVALID", "config.json must be valid UTF-8 JSON without duplicate object keys.", { cause });
  }
  if (!configuration || typeof configuration !== "object" || Array.isArray(configuration)) {
    throw new AlterBrowserError("MODEL_INVALID", "config.json must contain a JSON object.");
  }
  return configuration as Record<string, unknown>;
}

export async function inspectSafetensorsFiles(
  files: readonly (Blob & { name?: string })[],
  options: InspectSafetensorsOptions = {},
): Promise<{ manifest: ModelManifest; parsedFiles: ParsedSafetensorsFile[]; configuration?: Record<string, unknown> }> {
  if (files.length === 0) throw new AlterBrowserError("MODEL_INVALID", "Select at least one Safetensors file.");
  if (files.length > MAX_SAFETENSORS_SHARDS) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `Selected Safetensors shards exceed the ${MAX_SAFETENSORS_SHARDS}-file limit.`);
  }
  const totalFileBytes = files.reduce((sum, file) => {
    if (!Number.isSafeInteger(file.size) || file.size < 0 || sum > Number.MAX_SAFE_INTEGER - file.size) {
      throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined model file size exceeds safe arithmetic limits.");
    }
    return sum + file.size;
  }, 0);
  const configurationBytes = options.configurationFile?.size ?? 0;
  if (!Number.isSafeInteger(configurationBytes) || configurationBytes < 0 || configurationBytes > MAX_CONFIG_JSON_BYTES) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `config.json exceeds the ${MAX_CONFIG_JSON_BYTES / (1024 * 1024)} MiB metadata limit.`);
  }
  if (totalFileBytes > Number.MAX_SAFE_INTEGER - configurationBytes) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined model file size exceeds safe arithmetic limits.");
  }
  const combinedBytes = totalFileBytes + configurationBytes;
  if (combinedBytes > MAX_MODEL_BYTES) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined model files exceed the 3,000,000,000 byte limit.");
  }
  const headerSizes = await preflightSafetensorsHeaders(files);
  const configuration = await readConfigurationFile(options.configurationFile);
  const parsedFiles: ParsedSafetensorsFile[] = [];
  let combinedTensorCount = 0;
  for (const [index, file] of files.entries()) {
    const remainingTensorCount = MAX_SAFETENSORS_TENSORS - combinedTensorCount;
    const parsed = await parseSafetensorsHeaderWithSize(file, headerSizes[index]!, remainingTensorCount);
    combinedTensorCount += parsed.tensors.length;
    if (combinedTensorCount > MAX_SAFETENSORS_TENSORS) {
      throw new AlterBrowserError("MODEL_TOO_LARGE", `Selected Safetensors shards exceed the ${MAX_SAFETENSORS_TENSORS}-tensor limit.`);
    }
    parsedFiles.push(parsed);
  }
  const tensors = parsedFiles.flatMap((file) => file.tensors);
  if (tensors.length === 0) throw new AlterBrowserError("MODEL_INVALID", "No tensors were found in the selected files.");
  const tensorNames = new Set<string>();
  for (const tensor of tensors) {
    if (tensorNames.has(tensor.name)) throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${tensor.name} appears in more than one selected shard.`);
    tensorNames.add(tensor.name);
  }

  const names = tensors.map((tensor) => tensor.name);
  const configModelType = configuration?.model_type;
  const architecture = typeof configModelType === "string"
    ? configModelType
    : names.some((name) => name.startsWith("transformer.h.")) ? "gpt2"
      : "unknown";
  const parameterTotal = tensors.reduce((sum, tensor) => sum + BigInt(tensor.elementCount), 0n);
  if (parameterTotal > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new AlterBrowserError("MODEL_INVALID", "Combined tensor parameter count exceeds safe integer limits.");
  }
  const parameterCount = Number(parameterTotal);
  const details = configuration ?? {};
  const architectureDetails = {
    ...(typeof details.n_layer === "number" && Number.isSafeInteger(details.n_layer) && details.n_layer > 0 ? { layers: details.n_layer } : {}),
    ...(typeof details.n_head === "number" && Number.isSafeInteger(details.n_head) && details.n_head > 0 ? { attentionHeads: details.n_head } : {}),
    ...(typeof details.n_embd === "number" && Number.isSafeInteger(details.n_embd) && details.n_embd > 0 ? { hiddenSize: details.n_embd } : {}),
    ...(typeof details.n_inner === "number" && Number.isSafeInteger(details.n_inner) && details.n_inner > 0 ? { mlpSize: details.n_inner } : {}),
    ...(typeof details.vocab_size === "number" && Number.isSafeInteger(details.vocab_size) && details.vocab_size > 0 ? { vocabularySize: details.vocab_size } : {}),
    ...(typeof details.n_positions === "number" && Number.isSafeInteger(details.n_positions) && details.n_positions > 0 ? { contextLength: details.n_positions } : {}),
  };
  const memoryEstimate = estimateBrowserMemory({
    modelBytes: combinedBytes,
    ...(architectureDetails.hiddenSize ? { hiddenSize: architectureDetails.hiddenSize } : {}),
    ...(architectureDetails.layers ? { layerCount: architectureDetails.layers } : {}),
  });
  const localId = globalThis.crypto?.randomUUID?.() ?? Date.now().toString(36);
  const manifest: ModelManifest = {
    schemaVersion: ALTER_SCHEMA_VERSION,
    modelId: options.modelId ?? `local-${localId}`,
    displayName: options.displayName ?? files[0]?.name ?? "Local model",
    architecture,
    format: "safetensors",
    parameterCount,
    tensorCount: tensors.length,
    totalFileBytes: combinedBytes,
    supportedOperations: ["model-inspection", "tensor-statistics"],
    ...(Object.keys(architectureDetails).length ? { architectureDetails } : {}),
    estimatedExecutionBytes: memoryEstimate.estimatedGpuBytes,
    tensors: tensors.map(({ name, shape, dtype, elementCount, byteLength, layer, component }) => ({ name, shape, dtype, elementCount, byteLength, ...(layer === undefined ? {} : { layer }), ...(component ? { component } : {}) })),
    limitations: ["Browser execution supports only tensors explicitly mapped by an alter-dense-safetensors-v1 config; other Safetensors architectures remain inspection-only."],
  };
  const validation = validateModelManifest(manifest);
  if (!validation.valid) {
    throw new AlterBrowserError("MODEL_INVALID", `Parsed model manifest failed contract validation: ${validation.errors.map(({ path, message }) => `${path} ${message}`).join("; ")}`);
  }
  return { manifest, parsedFiles, ...(configuration ? { configuration } : {}) };
}

export type TensorStatistics = {
  minimum: number;
  maximum: number;
  mean: number;
  standardDeviation: number;
  sampledElements: number;
  totalElements: number;
  sampled: boolean;
  histogram: number[];
};

function decodeHalf(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (mantissa / 1024);
  if (exponent === 31) return mantissa ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}

function decodeValue(view: DataView, byteOffset: number, dtype: string): number {
  switch (dtype) {
    case "F32": return view.getFloat32(byteOffset, true);
    case "F64": return view.getFloat64(byteOffset, true);
    case "F16": return decodeHalf(view.getUint16(byteOffset, true));
    case "BF16": return new Float32Array(new Uint32Array([view.getUint16(byteOffset, true) << 16]).buffer)[0]!;
    case "I8": return view.getInt8(byteOffset);
    case "U8": case "BOOL": return view.getUint8(byteOffset);
    case "I16": return view.getInt16(byteOffset, true);
    case "U16": return view.getUint16(byteOffset, true);
    case "I32": return view.getInt32(byteOffset, true);
    case "U32": return view.getUint32(byteOffset, true);
    default: return Number.NaN;
  }
}

export async function sampleTensorStatistics(
  file: Blob,
  tensor: TensorFileDescriptor,
  maxSampleValues = 32_768,
): Promise<TensorStatistics> {
  const bytesPerElement = DTYPE_BYTES[tensor.dtype];
  if (!bytesPerElement || !Number.isSafeInteger(maxSampleValues) || maxSampleValues <= 0) {
    throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${tensor.name} cannot be sampled with the requested limits.`);
  }
  if (["I64", "U64"].includes(tensor.dtype)) {
    throw new AlterBrowserError("OPERATION_UNSUPPORTED", `Statistics for ${tensor.dtype} tensors are not available in this browser build.`);
  }
  const totalElements = tensor.elementCount;
  const sampleCount = Math.min(totalElements, maxSampleValues);
  let buffer: ArrayBuffer;
  if (sampleCount === totalElements) {
    buffer = await file.slice(tensor.dataStart, tensor.dataEnd).arrayBuffer();
  } else {
    // Read an evenly spaced set of small windows. Total I/O stays bounded to roughly
    // maxSampleValues values and does not materialize the full tensor in CPU memory.
    const values = new Float64Array(sampleCount);
    const maxValuesPerWindow = Math.max(1, Math.floor(256 * 1024 / bytesPerElement));
    const valuesPerWindow = Math.min(maxValuesPerWindow, Math.max(1, Math.ceil(sampleCount / 128)));
    for (let valueIndex = 0; valueIndex < sampleCount; valueIndex += valuesPerWindow) {
      const count = Math.min(valuesPerWindow, sampleCount - valueIndex);
      const firstSample = valueIndex;
      const windowIndex = Math.floor(firstSample / valuesPerWindow);
      const windowCount = Math.ceil(sampleCount / valuesPerWindow);
      const windowStart = Math.floor((windowIndex * totalElements) / windowCount);
      const available = Math.max(0, totalElements - windowStart);
      const actualCount = Math.min(count, available);
      const begin = tensor.dataStart + windowStart * bytesPerElement;
      const chunk = await file.slice(begin, begin + actualCount * bytesPerElement).arrayBuffer();
      const view = new DataView(chunk);
      for (let index = 0; index < actualCount; index += 1) {
        values[valueIndex + index] = decodeValue(view, index * bytesPerElement, tensor.dtype);
      }
      // The last window can be shorter when sample count does not divide the tensor.
      if (actualCount < count) throw new AlterBrowserError("TENSOR_INVALID", `Could not sample a complete range from tensor ${tensor.name}.`);
    }
    return summarize(values, totalElements, true);
  }
  const view = new DataView(buffer);
  const values = new Float64Array(sampleCount);
  for (let index = 0; index < sampleCount; index += 1) values[index] = decodeValue(view, index * bytesPerElement, tensor.dtype);
  return summarize(values, totalElements, sampleCount < totalElements);
}

function summarize(values: Float64Array, totalElements: number, sampled: boolean): TensorStatistics {
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;
  let sum = 0;
  let finiteCount = 0;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);
    sum += value;
    finiteCount += 1;
  }
  if (finiteCount === 0) throw new AlterBrowserError("TENSOR_INVALID", "The sampled tensor contains no finite values.");
  const mean = sum / finiteCount;
  let squared = 0;
  for (const value of values) if (Number.isFinite(value)) squared += (value - mean) ** 2;
  const histogram = Array.from({ length: 32 }, () => 0);
  const span = maximum - minimum || 1;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    const bin = Math.min(histogram.length - 1, Math.floor(((value - minimum) / span) * histogram.length));
    histogram[bin]! += 1;
  }
  return {
    minimum,
    maximum,
    mean,
    standardDeviation: Math.sqrt(squared / finiteCount),
    sampledElements: finiteCount,
    totalElements,
    sampled,
    histogram,
  };
}
