import { modelSpecFromConfig, RUNTIME_LIMITS_V1, type ModelFileDigest, type ModelReport } from "@alter/shared";
import { AlterBrowserError } from "./errors.js";
import { parseJsonRejectingDuplicateKeys } from "./strict-json.js";
import { parseSafetensorsHeaderSource, type ParsedSafetensorsFile, type SafetensorsByteSource } from "./safetensors.js";
const MAX_SAFETENSORS_SHARDS = RUNTIME_LIMITS_V1.modelMetadata.browser.maxShards;
const MAX_SAFETENSORS_TENSORS = RUNTIME_LIMITS_V1.modelMetadata.browser.maxTensors;

export interface ModelMetadataReadLimits {
  maxShards?: number;
  maxTensors?: number;
  maxHeaderBytes?: number;
  maxCombinedHeaderBytes?: number;
  maxConfigBytes?: number;
  maxOperationMs?: number;
}

export interface InspectModelMetadataOptions extends ModelMetadataReadLimits {
  configurationFile: Blob;
  /** Required when more than one shard is supplied. */
  indexFile?: Blob;
}

export interface InspectRemoteModelMetadataOptions extends ModelMetadataReadLimits {
  /** Explicit URL to config.json; calling this function is the user's request to inspect that URL. */
  configUrl: string;
  /** Directory containing the index and Safetensors shards. Defaults to configUrl's directory. */
  baseUrl?: string;
  fetchImpl?: typeof fetch;
}

type NamedBlob = Blob & { name?: string };
type JsonObject = Record<string, unknown>;

interface ResolvedLimits {
  maxShards: number;
  maxTensors: number;
  maxHeaderBytes: number;
  maxCombinedHeaderBytes: number;
  maxConfigBytes: number;
  maxOperationMs: number;
}

function monotonicNow(): number {
  return globalThis.performance?.now() ?? Date.now();
}

function checkOperationDeadline(deadline: number): void {
  if (monotonicNow() >= deadline) {
    throw new AlterBrowserError("OPERATION_TIMEOUT", "Model metadata inspection exceeded the configured operation limit.");
  }
}

function positiveLimit(value: number | undefined, fallback: number, name: string): number {
  const result = value ?? fallback;
  if (!Number.isSafeInteger(result) || result <= 0) throw new TypeError(`${name} must be a positive safe integer.`);
  return result;
}

function sharedLimit(value: number | undefined, maximum: number, name: string): number {
  const result = positiveLimit(value, maximum, name);
  if (result > maximum) throw new TypeError(`${name} cannot exceed the shared runtime limit v1 ceiling of ${maximum}.`);
  return result;
}

function configuredParserLimit(value: number | undefined, maximum: number, name: string): number {
  const result = positiveLimit(value, maximum, name);
  if (result > maximum) throw new TypeError(`${name} cannot exceed the browser parser cap of ${maximum}.`);
  return result;
}

function resolveLimits(options: ModelMetadataReadLimits): ResolvedLimits {
  return {
    maxShards: configuredParserLimit(options.maxShards, MAX_SAFETENSORS_SHARDS, "maxShards"),
    maxTensors: configuredParserLimit(options.maxTensors, MAX_SAFETENSORS_TENSORS, "maxTensors"),
    maxHeaderBytes: sharedLimit(options.maxHeaderBytes, RUNTIME_LIMITS_V1.maxHeaderBytes, "maxHeaderBytes"),
    maxCombinedHeaderBytes: sharedLimit(options.maxCombinedHeaderBytes, RUNTIME_LIMITS_V1.maxTotalHeaderBytes, "maxCombinedHeaderBytes"),
    maxConfigBytes: sharedLimit(options.maxConfigBytes, RUNTIME_LIMITS_V1.maxConfigJsonBytes, "maxConfigBytes"),
    maxOperationMs: sharedLimit(options.maxOperationMs, RUNTIME_LIMITS_V1.maxOperationMs, "maxOperationMs"),
  };
}

function parseObject(bytes: ArrayBuffer, label: string): JsonObject {
  let value: unknown;
  try {
    value = parseJsonRejectingDuplicateKeys(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch (cause) {
    throw new AlterBrowserError("MODEL_INVALID", `${label} must be valid UTF-8 JSON without duplicate keys.`, { cause });
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new AlterBrowserError("MODEL_INVALID", `${label} must contain a JSON object.`);
  }
  return value as JsonObject;
}

async function readBlob(blob: Blob, limit: number, label: string): Promise<ArrayBuffer> {
  if (!Number.isSafeInteger(blob.size) || blob.size < 0 || blob.size > limit) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `${label} exceeds the ${limit}-byte metadata limit.`);
  }
  const bytes = await blob.arrayBuffer();
  if (bytes.byteLength !== blob.size || bytes.byteLength > limit) {
    throw new AlterBrowserError("MODEL_INVALID", `${label} changed while it was being read.`);
  }
  return bytes;
}

async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  if (!globalThis.crypto?.subtle) throw new AlterBrowserError("OPERATION_UNSUPPORTED", "Web Crypto SHA-256 is unavailable in this browser context.");
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

function getWeightMap(index: JsonObject): Record<string, string> {
  const raw = index.weight_map;
  if (!raw || typeof raw !== "object" || Array.isArray(raw) || Object.keys(raw).length === 0) {
    throw new AlterBrowserError("MODEL_INVALID", "model.safetensors.index.json must contain a non-empty weight_map object.");
  }
  const result: Record<string, string> = {};
  for (const [tensorName, fileName] of Object.entries(raw)) {
    if (!tensorName || typeof fileName !== "string" || fileName.length === 0 || fileName.includes("\\") || fileName.startsWith("/") || fileName.split("/").some((part) => part === ".." || part === "." || part === "")) {
      throw new AlterBrowserError("MODEL_INVALID", "model.safetensors.index.json contains an invalid shard path or tensor name.");
    }
    result[tensorName] = fileName;
  }
  return result;
}

function validateContiguousData(parsed: ParsedSafetensorsFile): void {
  const intervals = parsed.tensors
    .map((tensor) => ({ start: tensor.dataStart - parsed.dataStart, end: tensor.dataEnd - parsed.dataStart, name: tensor.name }))
    .sort((left, right) => left.start - right.start || left.end - right.end);
  let cursor = 0;
  for (const interval of intervals) {
    if (interval.start !== cursor) {
      throw new AlterBrowserError("TENSOR_INVALID", `Safetensors payload is not contiguous before tensor ${interval.name}.`);
    }
    cursor = interval.end;
  }
  if (cursor !== parsed.fileBytes - parsed.dataStart) {
    throw new AlterBrowserError("TENSOR_INVALID", `Safetensors payload has ${parsed.fileBytes - parsed.dataStart - cursor} unindexed trailing bytes.`);
  }
}

function sourceFromBlob(file: NamedBlob): SafetensorsByteSource {
  return {
    ...(file.name ? { name: file.name } : {}),
    size: file.size,
    async readRange(start, end) {
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || end > file.size) {
        throw new AlterBrowserError("MODEL_INVALID", "Requested Safetensors byte range is invalid.");
      }
      return file.slice(start, end).arrayBuffer();
    },
  };
}

async function preflightSources(sources: readonly SafetensorsByteSource[], limits: ResolvedLimits): Promise<void> {
  if (sources.length === 0) throw new AlterBrowserError("MODEL_INVALID", "At least one Safetensors shard is required.");
  if (sources.length > limits.maxShards) throw new AlterBrowserError("MODEL_TOO_LARGE", `Model has more than the configured ${limits.maxShards} shard limit.`);
  let headerTotal = 0;
  for (const source of sources) {
    if (!Number.isSafeInteger(source.size) || source.size < 8) throw new AlterBrowserError("MODEL_INVALID", `${source.name ?? "Safetensors file"} is shorter than its 8-byte prefix.`);
    const prefix = await source.readRange(0, 8);
    if (prefix.byteLength !== 8) throw new AlterBrowserError("MODEL_INVALID", `${source.name ?? "Safetensors file"} has a truncated 8-byte prefix.`);
    const headerBytes = new DataView(prefix).getBigUint64(0, true);
    if (headerBytes === 0n || headerBytes > BigInt(limits.maxHeaderBytes) || headerBytes > BigInt(source.size - 8)) {
      throw new AlterBrowserError("MODEL_INVALID", `${source.name ?? "Safetensors file"} has an invalid or oversized header.`);
    }
    headerTotal += Number(headerBytes);
    if (!Number.isSafeInteger(headerTotal) || headerTotal > limits.maxCombinedHeaderBytes) {
      throw new AlterBrowserError("MODEL_INVALID", `Combined Safetensors headers exceed the configured ${limits.maxCombinedHeaderBytes}-byte limit.`);
    }
  }
}

async function buildReport(
  sources: readonly SafetensorsByteSource[],
  configurationBytes: ArrayBuffer,
  indexBytes: ArrayBuffer | undefined,
  limits: ResolvedLimits,
): Promise<ModelReport> {
  await preflightSources(sources, limits);
  const configuration = parseObject(configurationBytes, "config.json");
  const configSha256 = await sha256Hex(configurationBytes);
  const spec = modelSpecFromConfig(configuration, configSha256);
  const parsedFiles: ParsedSafetensorsFile[] = [];
  let combinedTensorCount = 0;
  for (const source of sources) {
    const parsed = await parseSafetensorsHeaderSource(source, {
      tensorLimit: limits.maxTensors - combinedTensorCount,
      maxHeaderBytes: limits.maxHeaderBytes,
      maxCombinedHeaderBytes: limits.maxCombinedHeaderBytes,
    });
    validateContiguousData(parsed);
    combinedTensorCount += parsed.tensors.length;
    if (combinedTensorCount > limits.maxTensors) throw new AlterBrowserError("MODEL_TOO_LARGE", `Model exceeds the configured ${limits.maxTensors}-tensor limit.`);
    parsedFiles.push(parsed);
  }
  const tensors = parsedFiles.flatMap((file) => file.tensors);
  if (tensors.length === 0) throw new AlterBrowserError("MODEL_INVALID", "Safetensors headers describe no tensors.");
  const tensorNames = new Set<string>();
  let parameterCount = 0;
  let tensorBytes = 0;
  const bytesByDType: Record<string, number> = {};
  for (const tensor of tensors) {
    if (tensorNames.has(tensor.name)) throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${tensor.name} appears in multiple shards.`);
    tensorNames.add(tensor.name);
    if (parameterCount > Number.MAX_SAFE_INTEGER - tensor.elementCount || tensorBytes > Number.MAX_SAFE_INTEGER - tensor.byteLength) {
      throw new AlterBrowserError("MODEL_INVALID", "Combined model metadata totals exceed safe integer arithmetic.");
    }
    parameterCount += tensor.elementCount;
    tensorBytes += tensor.byteLength;
    const previous = bytesByDType[tensor.dtype] ?? 0;
    if (previous > Number.MAX_SAFE_INTEGER - tensor.byteLength) throw new AlterBrowserError("MODEL_INVALID", `Storage total for dtype ${tensor.dtype} exceeds safe integer arithmetic.`);
    bytesByDType[tensor.dtype] = previous + tensor.byteLength;
  }

  if (indexBytes) {
    const index = parseObject(indexBytes, "model.safetensors.index.json");
    const weightMap = getWeightMap(index);
    if (Object.keys(weightMap).length > limits.maxTensors) throw new AlterBrowserError("MODEL_TOO_LARGE", `Safetensors index exceeds the configured ${limits.maxTensors}-tensor limit.`);
    const shardNames = new Set(Object.values(weightMap));
    if (shardNames.size !== sources.length) throw new AlterBrowserError("MODEL_INVALID", "Safetensors index shard list does not match the supplied files.");
    const sourceByName = new Map(sources.map((source) => [source.name ?? "model.safetensors", source]));
    for (const shardName of shardNames) if (!sourceByName.has(shardName)) throw new AlterBrowserError("MODEL_INVALID", `Safetensors index references missing shard ${shardName}.`);
    if (Object.keys(weightMap).length !== tensors.length) throw new AlterBrowserError("TENSOR_INVALID", "Safetensors index tensor count does not match parsed headers.");
    for (const tensor of tensors) {
      if (!(tensor.name in weightMap)) throw new AlterBrowserError("TENSOR_INVALID", `Safetensors index does not reference tensor ${tensor.name}.`);
      if (weightMap[tensor.name] !== tensor.fileName) throw new AlterBrowserError("TENSOR_INVALID", `Safetensors index maps tensor ${tensor.name} to the wrong shard.`);
    }
  } else if (sources.length > 1) {
    throw new AlterBrowserError("MODEL_INVALID", "A model.safetensors.index.json is required when multiple shards are supplied.");
  }

  const files: ModelFileDigest[] = [{ name: "config.json", scope: "config", sha256: configSha256 }];
  if (indexBytes) files.push({ name: "model.safetensors.index.json", scope: "full" as const, sha256: await sha256Hex(indexBytes) });
  for (const [index, source] of sources.entries()) {
    const parsed = parsedFiles[index]!;
    const headerBytes = await source.readRange(0, parsed.dataStart);
    if (headerBytes.byteLength !== parsed.dataStart) throw new AlterBrowserError("MODEL_INVALID", `${source.name ?? "Safetensors file"} header changed while it was being read.`);
    files.push({ name: source.name ?? `shard-${index + 1}.safetensors`, scope: "header", sha256: await sha256Hex(headerBytes) });
  }
  const warnings = ["Safetensors file digests cover the 8-byte prefix and JSON header only; tensor payload bytes were not read or hashed."];
  if (spec.familyId === "unknown") warnings.push(`Model type ${spec.modelType ?? "(missing)"} is not recognized; execution is not yet supported.`);
  else if (spec.familyId !== "gpt2") warnings.push(`Family ${spec.familyId} is recognized from config metadata but has no completed execution verification in this report.`);
  return {
    schemaVersion: spec.schemaVersion,
    spec,
    layerCount: spec.numLayers,
    attentionLayout: { queryHeads: spec.numAttentionHeads, kvHeads: spec.numKvHeads, headDim: spec.headDim },
    parameterCount,
    parameterCountConfidence: "exact",
    tensorCount: tensors.length,
    bytesByDType,
    tensorBytes,
    tensorBytesConfidence: "exact",
    files,
    supportStatus: spec.familyId === "gpt2" ? "supported" : "not-yet-supported",
    warnings,
  };
}

async function buildReportWithinDeadline(
  sources: readonly SafetensorsByteSource[],
  configurationBytes: ArrayBuffer,
  indexBytes: ArrayBuffer | undefined,
  limits: ResolvedLimits,
  deadline: number,
): Promise<ModelReport> {
  checkOperationDeadline(deadline);
  const report = await buildReport(sources, configurationBytes, indexBytes, limits);
  checkOperationDeadline(deadline);
  return report;
}

/** Inspect selected local files by reading config/index JSON and Safetensors headers only. */
export async function inspectModelMetadata(files: readonly NamedBlob[], options: InspectModelMetadataOptions): Promise<ModelReport> {
  if (!Array.isArray(files)) throw new AlterBrowserError("MODEL_INVALID", "Safetensors files must be supplied as a list.");
  if (!options || !options.configurationFile || typeof options.configurationFile.arrayBuffer !== "function") {
    throw new AlterBrowserError("MODEL_INVALID", "A config.json Blob is required for Tier 0 metadata inspection.");
  }
  const limits = resolveLimits(options);
  const deadline = monotonicNow() + limits.maxOperationMs;
  const configurationBytes = await readBlob(options.configurationFile, limits.maxConfigBytes, "config.json");
  const indexBytes = options.indexFile ? await readBlob(options.indexFile, limits.maxConfigBytes, "model.safetensors.index.json") : undefined;
  const sources = files.map(sourceFromBlob);
  const report = await buildReportWithinDeadline(sources, configurationBytes, indexBytes, limits, deadline);
  checkOperationDeadline(deadline);
  return report;
}

async function cancelResponseBody(response: Response): Promise<void> {
  try { await response.body?.cancel(); } catch { /* A failed request must still report its original validation error. */ }
}

async function readResponseLimited(response: Response, limit: number, label: string, exactLength?: number): Promise<ArrayBuffer> {
  const length = response.headers.get("content-length");
  let declaredLength: number | undefined;
  if (length !== null) {
    declaredLength = Number(length);
    if (!Number.isSafeInteger(declaredLength) || declaredLength < 0) {
      await cancelResponseBody(response);
      throw new AlterBrowserError("MODEL_INVALID", `${label} has an invalid Content-Length.`);
    }
    if (declaredLength > limit) {
      await cancelResponseBody(response);
      throw new AlterBrowserError("MODEL_TOO_LARGE", `${label} exceeds the ${limit}-byte metadata limit.`);
    }
    if (exactLength !== undefined && declaredLength !== exactLength) {
      await cancelResponseBody(response);
      throw new AlterBrowserError("MODEL_INVALID", `${label} Content-Length does not match the requested byte interval.`);
    }
  }
  if (!response.body) {
    if (exactLength !== undefined && exactLength !== 0) throw new AlterBrowserError("MODEL_INVALID", `${label} response has no body for a non-empty range.`);
    if (declaredLength !== undefined && declaredLength !== 0) throw new AlterBrowserError("MODEL_INVALID", `${label} response body is missing.`);
    return new ArrayBuffer(0);
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  let finished = false;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        finished = true;
        break;
      }
      total += value.byteLength;
      if (total > limit || (exactLength !== undefined && total > exactLength)) throw new AlterBrowserError("MODEL_TOO_LARGE", `${label} exceeds its ${exactLength ?? limit}-byte response bound.`);
      chunks.push(value);
    }
    if (declaredLength !== undefined && total !== declaredLength) throw new AlterBrowserError("MODEL_INVALID", `${label} body length does not match Content-Length.`);
    if (exactLength !== undefined && total !== exactLength) throw new AlterBrowserError("MODEL_INVALID", `${label} response returned a truncated byte interval.`);
  } finally {
    if (!finished) {
      try { await reader.cancel(); } catch { /* Preserve the original read or validation failure. */ }
    }
    reader.releaseLock();
  }
  const result = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) { result.set(chunk, offset); offset += chunk.byteLength; }
  return result.buffer;
}

async function fetchMetadataBytes(fetchImpl: typeof fetch, url: string, limit: number, label: string, signal: AbortSignal): Promise<ArrayBuffer> {
  const response = await fetchImpl(url, { method: "GET", credentials: "omit", cache: "no-store", redirect: "error", signal });
  if (!response.ok) {
    await cancelResponseBody(response);
    throw new AlterBrowserError("MODEL_INVALID", `${label} request failed with HTTP ${response.status}.`);
  }
  return readResponseLimited(response, limit, label);
}

function parseContentRange(value: string | null): { start: number; end: number; size: number } {
  const match = value ? /^bytes (\d+)-(\d+)\/(\d+)$/.exec(value) : null;
  if (!match) throw new AlterBrowserError("MODEL_INVALID", "HTTP range response has an invalid Content-Range header.");
  const [, startText, endText, sizeText] = match;
  const start = Number(startText);
  const end = Number(endText);
  const size = Number(sizeText);
  if (![start, end, size].every(Number.isSafeInteger) || start < 0 || end < start || size <= end) {
    throw new AlterBrowserError("MODEL_INVALID", "HTTP range response has unsafe byte offsets.");
  }
  return { start, end, size };
}

async function fetchRange(fetchImpl: typeof fetch, url: string, start: number, end: number, signal: AbortSignal, expectedSize?: number): Promise<{ bytes: ArrayBuffer; size: number }> {
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start) throw new TypeError("HTTP byte range must be a non-empty safe integer interval.");
  const response = await fetchImpl(url, { method: "GET", headers: { Range: `bytes=${start}-${end - 1}` }, credentials: "omit", cache: "no-store", redirect: "error", signal });
  try {
    if (response.status !== 206) throw new AlterBrowserError("MODEL_INVALID", `Server did not honor HTTP Range for ${url} (HTTP ${response.status}).`);
    const range = parseContentRange(response.headers.get("content-range"));
    if (range.start !== start || range.end !== end - 1 || (expectedSize !== undefined && range.size !== expectedSize)) {
      throw new AlterBrowserError("MODEL_INVALID", `Server returned a mismatched HTTP range for ${url}.`);
    }
    const bytes = await readResponseLimited(response, end - start, `HTTP range for ${url}`, end - start);
    return { bytes, size: range.size };
  } catch (cause) {
    await cancelResponseBody(response);
    throw cause;
  }
}

async function openRemoteSafetensorsSource(fetchImpl: typeof fetch, url: string, name: string, signal: AbortSignal): Promise<SafetensorsByteSource> {
  const first = await fetchRange(fetchImpl, url, 0, 8, signal);
  if (first.size < 8) throw new AlterBrowserError("MODEL_INVALID", `${name} is shorter than a Safetensors prefix.`);
  const cache = new Map<string, ArrayBuffer>([["0:8", first.bytes]]);
  return {
    name,
    size: first.size,
    async readRange(start, end) {
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || end > first.size) {
        throw new AlterBrowserError("MODEL_INVALID", `${name} requested a byte range outside the remote file.`);
      }
      const key = `${start}:${end}`;
      const cached = cache.get(key);
      if (cached) return cached;
      const assembled = new Uint8Array(end - start);
      let cursor = start;
      while (cursor < end) {
        const covering = [...cache.entries()]
          .map(([range, bytes]) => ({ range, bytes, bounds: range.split(":").map(Number) }))
          .filter((item) => item.bounds[0]! <= cursor && item.bounds[1]! > cursor)
          .sort((left, right) => right.bounds[1]! - left.bounds[1]!)[0];
        if (!covering) break;
        const [, cachedEnd] = covering.bounds;
        const takeEnd = Math.min(end, cachedEnd!);
        assembled.set(new Uint8Array(covering.bytes).subarray(cursor - covering.bounds[0]!, takeEnd - covering.bounds[0]!), cursor - start);
        cursor = takeEnd;
      }
      if (cursor === end) return assembled.buffer;
      const result = await fetchRange(fetchImpl, url, start, end, signal, first.size);
      cache.set(key, result.bytes);
      return result.bytes;
    },
  };
}

function shardUrl(base: URL, fileName: string): URL {
  if (!fileName || fileName.startsWith("/") || fileName.includes("\\") || fileName.split("/").some((part) => part === "" || part === "." || part === "..")) {
    throw new AlterBrowserError("MODEL_INVALID", "Remote Safetensors index contains an unsafe shard path.");
  }
  const url = new URL(fileName.split("/").map(encodeURIComponent).join("/"), base);
  if (url.origin !== base.origin || !url.pathname.startsWith(base.pathname)) throw new AlterBrowserError("MODEL_INVALID", "Remote Safetensors shard path escapes the model base URL.");
  return url;
}

/** Inspect an explicitly named remote config and fetch only its index/config and Safetensors header ranges. */
export async function inspectRemoteModelMetadata(options: InspectRemoteModelMetadataOptions): Promise<ModelReport> {
  const limits = resolveLimits(options);
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  if (!fetchImpl) throw new AlterBrowserError("OPERATION_UNSUPPORTED", "Fetch is unavailable in this browser context.");
  const controller = new AbortController();
  const deadline = monotonicNow() + limits.maxOperationMs;
  const timeout = setTimeout(() => controller.abort(new DOMException("Remote metadata request exceeded the shared operation limit.", "TimeoutError")), limits.maxOperationMs);
  try {
  let configUrl: URL;
  try { configUrl = new URL(options.configUrl); } catch (cause) { throw new AlterBrowserError("MODEL_INVALID", "configUrl must be an absolute HTTP or HTTPS URL.", { cause }); }
  if ((configUrl.protocol !== "https:" && configUrl.protocol !== "http:") || configUrl.username || configUrl.password) {
    throw new AlterBrowserError("MODEL_INVALID", "Remote metadata URLs must use HTTP or HTTPS without embedded credentials.");
  }
  const configurationBytes = await fetchMetadataBytes(fetchImpl, configUrl.toString(), limits.maxConfigBytes, "config.json", controller.signal);
  const baseUrl = new URL(options.baseUrl ?? ".", configUrl);
  if (!baseUrl.pathname.endsWith("/")) baseUrl.pathname += "/";
  if (baseUrl.origin !== configUrl.origin || baseUrl.username || baseUrl.password) throw new AlterBrowserError("MODEL_INVALID", "Remote config and model files must use the same credential-free origin.");
  const indexUrl = new URL("model.safetensors.index.json", baseUrl);
  const indexResponse = await fetchImpl(indexUrl.toString(), { method: "GET", credentials: "omit", cache: "no-store", redirect: "error", signal: controller.signal });
  if (indexResponse.status === 404) {
    await cancelResponseBody(indexResponse);
    const weightUrl = new URL("model.safetensors", baseUrl);
    const source = await openRemoteSafetensorsSource(fetchImpl, weightUrl.toString(), "model.safetensors", controller.signal);
    const report = await buildReportWithinDeadline([source], configurationBytes, undefined, limits, deadline);
    checkOperationDeadline(deadline);
    return report;
  }
  if (!indexResponse.ok) {
    await cancelResponseBody(indexResponse);
    throw new AlterBrowserError("MODEL_INVALID", `model.safetensors.index.json request failed with HTTP ${indexResponse.status}.`);
  }
  const indexBytes = await readResponseLimited(indexResponse, limits.maxConfigBytes, "model.safetensors.index.json");
  const index = parseObject(indexBytes, "model.safetensors.index.json");
  const weightMap = getWeightMap(index);
  const shardNames = [...new Set(Object.values(weightMap))];
  if (shardNames.length > limits.maxShards) throw new AlterBrowserError("MODEL_TOO_LARGE", `Remote model exceeds the configured ${limits.maxShards}-shard limit.`);
  if (Object.keys(weightMap).length > limits.maxTensors) throw new AlterBrowserError("MODEL_TOO_LARGE", `Remote index exceeds the configured ${limits.maxTensors}-tensor limit.`);
  const sources = await Promise.all(shardNames.map((name) => openRemoteSafetensorsSource(fetchImpl, shardUrl(baseUrl, name).toString(), name, controller.signal)));
  const report = await buildReportWithinDeadline(sources, configurationBytes, indexBytes, limits, deadline);
  checkOperationDeadline(deadline);
  return report;
  } catch (cause) {
    if (controller.signal.aborted) throw new AlterBrowserError("OPERATION_TIMEOUT", "Remote model metadata inspection exceeded the configured operation limit.", { cause });
    throw cause;
  } finally {
    clearTimeout(timeout);
  }
}
