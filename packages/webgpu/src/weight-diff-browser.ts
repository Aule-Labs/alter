import type {
  CanonicalWeightComponent,
  ConflictClassification,
  ConflictRadarComparisonStatus,
  ConflictRadarMetrics,
  ConflictRadarReport,
  ConflictRadarTensorReport,
  WeightAnalysisLimitsApplied,
  WeightAnalysisWarning,
  WeightDiffMetrics,
  WeightDiffComparisonStatus,
  WeightDiffReport,
  WeightDiffTensorReport,
  WeightReportSource,
  WeightComparisonStatus,
} from "@alter/shared";
import { parseJsonRejectingDuplicateKeys } from "./strict-json.js";
import { parseSafetensorsHeaderSource, type ParsedSafetensorsFile, type SafetensorsByteSource, type TensorFileDescriptor } from "./safetensors.js";
import { AlterBrowserError } from "./errors.js";
import {
  MAX_COMBINED_SAFETENSORS_HEADER_BYTES,
  MAX_CONFIG_JSON_BYTES,
  MAX_MODEL_BYTES,
  MAX_SAFETENSORS_HEADER_BYTES,
  MAX_SAFETENSORS_SHARDS,
  MAX_SAFETENSORS_TENSORS,
  conservativeBrowserProfile,
} from "./resource.js";

const DEFAULT_REMOTE_BYTES = 256 * 1024 * 1024;
const MAX_CHUNK_SOURCE_BYTES = 4 * 1024 * 1024;
const SUPPORTED_DTYPES = new Set(["F32", "F16", "BF16"]);
const DTYPE_BYTES: Record<string, number> = { F32: 4, F16: 2, BF16: 2 };
const DEFAULT_TAU: Record<string, number> = { F32: 1e-6, F16: 1e-3, BF16: 1e-2 };
const REPORT_TAU = Math.max(...Object.values(DEFAULT_TAU));
const CANCELLED = () => new DOMException("Weight analysis was cancelled.", "AbortError");

export interface BrowserCheckpointSelection {
  files?: Blob[];
  configurationFile?: Blob;
  indexFile?: Blob;
  url?: string;
  configurationUrl?: string;
  indexUrl?: string;
  label?: string;
}

export interface BrowserWeightAnalysisOptions {
  layers?: number[];
  components?: CanonicalWeightComponent[];
  tensorPatterns?: string[];
  includeHeads?: boolean;
  noiseFloor?: number;
  maxRemoteBytes?: number;
}

export interface BrowserAnalysisProgress {
  phase: string;
  completedSteps: number;
  totalSteps: number;
}

export type BrowserAnalysisReport = WeightDiffReport | ConflictRadarReport;

type ByteSource = SafetensorsByteSource & {
  readonly kind: "local" | "http";
  readonly accounting: Accounting;
};

interface Accounting {
  bytesRead: number;
  remoteBytesRead: number;
  peakDecodedBytes: number;
  totalSelectedFileBytes: number;
  totalHeaderBytes: number;
  totalTensorCount: number;
}

interface LoadedCheckpoint {
  source: WeightReportSource;
  tensors: Map<string, { source: ByteSource; descriptor: TensorFileDescriptor }>;
  configuration?: Record<string, unknown>;
}

interface RawAccumulator {
  count: number;
  baseSquares: number;
  targetSquares: number;
  deltaASquares: number;
  deltaBSquares: number;
  dot: number;
  absoluteDelta: number;
  maxAbsoluteDelta: number;
  changed: number;
  activeA: number;
  activeB: number;
  activeOverlap: number;
  signConflict: number;
}

class NonFiniteWeightValuesError extends Error {
  constructor(tensorName: string) {
    super(`Tensor ${tensorName} contains a non-finite weight; no metrics are emitted.`);
    this.name = "NonFiniteWeightValuesError";
  }
}

class LocalBlobSource implements ByteSource {
  readonly kind = "local" as const;
  readonly name: string;
  readonly size: number;
  readonly accounting: Accounting;
  constructor(blob: Blob & { name?: string }, accounting: Accounting) {
    this.name = blob.name ?? "model.safetensors";
    this.size = blob.size;
    this.accounting = accounting;
    this.blob = blob;
  }

  private readonly blob: Blob;

  async readRange(start: number, end: number): Promise<ArrayBuffer> {
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start || end > this.size) {
      throw new AlterBrowserError("TENSOR_INVALID", "A local tensor byte range is outside the selected file.");
    }
    const result = await this.blob.slice(start, end).arrayBuffer();
    this.accounting.bytesRead += result.byteLength;
    return result;
  }
}

class HttpRangeSource implements ByteSource {
  readonly kind = "http" as const;
  readonly name: string;
  readonly accounting: Accounting;
  readonly size: number;
  private readonly initialPrefix: Uint8Array;
  private readonly etag: string | undefined;
  private readonly url: URL;
  private readonly maxRemoteBytes: number;
  private readonly signal: AbortSignal;

  private constructor(url: URL, sourceName: string | undefined, size: number, prefix: Uint8Array, etag: string | undefined, accounting: Accounting, maxRemoteBytes: number, signal: AbortSignal) {
    this.url = url;
    this.name = sourceName ?? url.pathname.split("/").at(-1) ?? "remote.safetensors";
    this.size = size;
    this.initialPrefix = prefix;
    this.etag = etag;
    this.accounting = accounting;
    this.maxRemoteBytes = maxRemoteBytes;
    this.signal = signal;
  }

  static async open(rawUrl: string, accounting: Accounting, maxRemoteBytes: number, signal: AbortSignal, sourceName?: string): Promise<HttpRangeSource> {
    const url = safeHttpUrl(rawUrl);
    if (accounting.remoteBytesRead > maxRemoteBytes - 8) throw new AlterBrowserError("MODEL_TOO_LARGE", "The remote byte cap leaves no room for a Safetensors prefix.");
    const response = await fetchRange(url, 0, 8, undefined, signal);
    const range = parseContentRange(response.headers.get("content-range"));
    if (response.status !== 206 || !range || range.start !== 0 || range.end !== 7 || range.total < 8) {
      throw new AlterBrowserError("MODEL_FORMAT_UNSUPPORTED", "The remote server must return an exact HTTP 206 byte range for Safetensors inspection.");
    }
    const bytes = new Uint8Array(response.bytes);
    accounting.bytesRead += bytes.byteLength;
    accounting.remoteBytesRead += bytes.byteLength;
    if (bytes.byteLength !== 8 || accounting.remoteBytesRead > maxRemoteBytes) {
      throw new AlterBrowserError("MODEL_TOO_LARGE", "The remote byte cap was exceeded while reading the Safetensors prefix.");
    }
    const size = range.total;
    if (!Number.isSafeInteger(size) || size < 8) throw new AlterBrowserError("MODEL_INVALID", "The remote Safetensors file size is invalid.");
    return new HttpRangeSource(url, sourceName, size, bytes, response.headers.get("etag") ?? undefined, accounting, maxRemoteBytes, signal);
  }

  async readRange(start: number, end: number): Promise<ArrayBuffer> {
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start || end > this.size) {
      throw new AlterBrowserError("TENSOR_INVALID", "A remote tensor byte range is outside the selected file.");
    }
    if (start === 0 && end <= this.initialPrefix.byteLength) {
      return this.initialPrefix.slice(start, end).buffer;
    }
    const byteLength = end - start;
    const remaining = this.maxRemoteBytes - this.accounting.remoteBytesRead;
    if (byteLength > remaining) throw new AlterBrowserError("MODEL_TOO_LARGE", "Remote tensor ranges exceed the configured network-read cap.");

    // Header JSON may be larger than one bounded network read. Assemble it from
    // exact <=4 MiB ranges so the parser can honor the shared 16 MiB header cap
    // without ever asking fetchRange to retain an oversized response body.
    const assembled = new Uint8Array(byteLength);
    let cursor = start;
    while (cursor < end) {
      if (this.signal.aborted) throw this.signal.reason ?? CANCELLED();
      const chunkEnd = Math.min(end, cursor + MAX_CHUNK_SOURCE_BYTES);
      const response = await fetchRange(this.url, cursor, chunkEnd, this.etag, this.signal);
      const range = parseContentRange(response.headers.get("content-range"));
      if (response.status !== 206 || !range || range.start !== cursor || range.end !== chunkEnd - 1 || range.total !== this.size) {
        throw new AlterBrowserError("MODEL_FORMAT_UNSUPPORTED", "The remote server did not return the requested exact byte range.");
      }
      const bytes = new Uint8Array(response.bytes);
      if (bytes.byteLength !== chunkEnd - cursor) throw new AlterBrowserError("MODEL_INVALID", "The remote server returned a truncated tensor byte range.");
      assembled.set(bytes, cursor - start);
      this.accounting.bytesRead += bytes.byteLength;
      this.accounting.remoteBytesRead += bytes.byteLength;
      if (this.accounting.remoteBytesRead > this.maxRemoteBytes) throw new AlterBrowserError("MODEL_TOO_LARGE", "Remote tensor ranges exceeded the configured network-read cap.");
      cursor = chunkEnd;
    }
    return assembled.buffer;
  }
}

function safeHttpUrl(rawUrl: string): URL {
  let url: URL;
  try { url = new URL(rawUrl); } catch { throw new AlterBrowserError("MODEL_INVALID", "Enter a valid HTTP or HTTPS model URL."); }
  if ((url.protocol !== "http:" && url.protocol !== "https:") || url.username || url.password) {
    throw new AlterBrowserError("MODEL_INVALID", "Remote model URLs must use HTTP or HTTPS without embedded credentials.");
  }
  return url;
}

interface RangedResponse {
  status: number;
  headers: Headers;
  bytes: ArrayBuffer;
}

async function fetchRange(url: URL, start: number, end: number, etag: string | undefined, signal: AbortSignal): Promise<RangedResponse> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(new DOMException("Remote range read timed out.", "TimeoutError")), Math.min(15_000, conservativeBrowserProfile.maxOperationMs));
  const abort = () => controller.abort(signal.reason ?? CANCELLED());
  signal.addEventListener("abort", abort, { once: true });
  try {
    const headers = new Headers({ Range: `bytes=${start}-${end - 1}` });
    if (etag) headers.set("If-Range", etag);
    const response = await fetch(url, { method: "GET", headers, mode: "cors", credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer", signal: controller.signal });
    const contentRange = parseContentRange(response.headers.get("content-range"));
    if (response.status !== 206 || !contentRange || contentRange.start !== start || contentRange.end >= end || contentRange.total <= contentRange.end) {
      await response.body?.cancel();
      throw new AlterBrowserError("MODEL_FORMAT_UNSUPPORTED", "The remote server must return a bounded HTTP 206 byte range.");
    }
    const expectedBytes = contentRange.end - contentRange.start + 1;
    if (expectedBytes <= 0 || expectedBytes > end - start || expectedBytes > MAX_CHUNK_SOURCE_BYTES
      || (contentRange.end + 1 !== end && contentRange.end + 1 !== contentRange.total)) {
      await response.body?.cancel();
      throw new AlterBrowserError("MODEL_TOO_LARGE", "The remote server returned a range larger than the requested bound.");
    }
    if (!response.body) throw new AlterBrowserError("MODEL_INVALID", "The remote range response has no readable body.");
    const reader = response.body.getReader();
    const bytes = new Uint8Array(expectedBytes);
    let received = 0;
    while (true) {
      if (controller.signal.aborted) throw controller.signal.reason ?? CANCELLED();
      const chunk = await reader.read();
      if (chunk.done) break;
      if (chunk.value.byteLength > expectedBytes - received) {
        await reader.cancel();
        throw new AlterBrowserError("MODEL_TOO_LARGE", "The remote server streamed more bytes than the requested range.");
      }
      bytes.set(chunk.value, received);
      received += chunk.value.byteLength;
    }
    if (received !== expectedBytes) throw new AlterBrowserError("MODEL_INVALID", "The remote server returned a truncated range body.");
    return { status: response.status, headers: response.headers, bytes: bytes.buffer };
  } finally {
    clearTimeout(timeout);
    signal.removeEventListener("abort", abort);
  }
}

function parseContentRange(value: string | null): { start: number; end: number; total: number } | null {
  const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(value ?? "");
  if (!match) return null;
  const start = Number(match[1]);
  const end = Number(match[2]);
  const total = Number(match[3]);
  return Number.isSafeInteger(start) && Number.isSafeInteger(end) && Number.isSafeInteger(total) ? { start, end, total } : null;
}

async function readSmallLocalJson(file: Blob, label: string, accounting: Accounting): Promise<{ value: unknown; sha256: string }> {
  if (!Number.isSafeInteger(file.size) || file.size <= 0 || file.size > MAX_CONFIG_JSON_BYTES) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `${label} exceeds the ${MAX_CONFIG_JSON_BYTES}-byte metadata limit.`);
  }
  const bytes = await file.arrayBuffer();
  accounting.bytesRead += bytes.byteLength;
  if (bytes.byteLength !== file.size) throw new AlterBrowserError("MODEL_INVALID", `${label} changed while being read.`);
  try { return { value: parseJsonRejectingDuplicateKeys(new TextDecoder("utf-8", { fatal: true }).decode(bytes)), sha256: await sha256(bytes) }; }
  catch (cause) { throw new AlterBrowserError("MODEL_INVALID", `${label} must be valid UTF-8 JSON with unique object keys.`, { cause }); }
}

async function readSmallRemoteJson(rawUrl: string, label: string, accounting: Accounting, maxRemoteBytes: number, signal: AbortSignal): Promise<{ value: unknown; sha256: string; bytesRead: number }> {
  const url = safeHttpUrl(rawUrl);
  const remaining = Math.min(MAX_CONFIG_JSON_BYTES, maxRemoteBytes - accounting.remoteBytesRead);
  if (remaining <= 0) throw new AlterBrowserError("MODEL_TOO_LARGE", "The remote byte cap leaves no room for model metadata.");
  const response = await fetchRange(url, 0, remaining, undefined, signal);
  const range = parseContentRange(response.headers.get("content-range"));
  if (response.status !== 206 || !range || range.start !== 0 || range.total > MAX_CONFIG_JSON_BYTES || range.end + 1 !== range.total || response.bytes.byteLength !== range.total) {
    throw new AlterBrowserError("MODEL_FORMAT_UNSUPPORTED", `${label} must be served as one bounded HTTP byte range.`);
  }
  const bytes = response.bytes;
  accounting.bytesRead += bytes.byteLength;
  accounting.remoteBytesRead += bytes.byteLength;
  try { return { value: parseJsonRejectingDuplicateKeys(new TextDecoder("utf-8", { fatal: true }).decode(bytes)), sha256: await sha256(bytes), bytesRead: bytes.byteLength }; }
  catch (cause) { throw new AlterBrowserError("MODEL_INVALID", `${label} must be valid UTF-8 JSON with unique object keys.`, { cause }); }
}

function readConfiguration(value: unknown): Record<string, unknown> | undefined {
  if (value === undefined) return undefined;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new AlterBrowserError("MODEL_INVALID", "config.json must contain an object.");
  return value as Record<string, unknown>;
}

function readIndex(value: unknown): { weightMap: Record<string, string>; shards: string[] } | undefined {
  if (value === undefined) return undefined;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new AlterBrowserError("MODEL_INVALID", "model.safetensors.index.json must contain an object.");
  const weightMap = (value as Record<string, unknown>).weight_map;
  if (!weightMap || typeof weightMap !== "object" || Array.isArray(weightMap)) throw new AlterBrowserError("MODEL_INVALID", "The Safetensors index has no valid weight_map.");
  const entries = Object.entries(weightMap);
  if (entries.length > MAX_SAFETENSORS_TENSORS) throw new AlterBrowserError("MODEL_TOO_LARGE", "The Safetensors index exceeds the browser tensor-count limit.");
  const shards = new Set<string>();
  for (const [tensorName, shard] of entries) {
    if (!tensorName || typeof shard !== "string" || shard.length === 0 || shard.startsWith("/") || /^[a-z]+:/i.test(shard)
      || shard.includes("\\") || shard.includes("%")
      || shard.split("/").some((part) => part === ".." || part === "." || part.length === 0)) {
      throw new AlterBrowserError("MODEL_INVALID", "The Safetensors index contains an unsafe shard path.");
    }
    shards.add(shard);
  }
  if (shards.size > MAX_SAFETENSORS_SHARDS) throw new AlterBrowserError("MODEL_TOO_LARGE", "The Safetensors index exceeds the browser shard-count limit.");
  return { weightMap: Object.fromEntries(entries) as Record<string, string>, shards: [...shards].sort() };
}

function directoryUrl(url: URL): URL {
  const result = new URL(url.href);
  result.pathname = result.pathname.slice(0, result.pathname.lastIndexOf("/") + 1);
  result.search = "";
  result.hash = "";
  return result;
}

function sourceLabel(selection: BrowserCheckpointSelection): string {
  if (selection.label) return selection.label.slice(0, 120);
  if (selection.url) {
    const url = safeHttpUrl(selection.url);
    return `${url.origin}${url.pathname}`;
  }
  return "local file selection";
}

function safeLocation(selection: BrowserCheckpointSelection): string {
  if (!selection.url) return sourceLabel(selection);
  const url = safeHttpUrl(selection.url);
  url.username = "";
  url.password = "";
  url.search = "";
  url.hash = "";
  return url.href;
}

async function sha256(bytes: ArrayBuffer): Promise<string> {
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(hash)].map((value) => value.toString(16).padStart(2, "0")).join("");
}

async function loadCheckpoint(selection: BrowserCheckpointSelection, accounting: Accounting, maxRemoteBytes: number, signal: AbortSignal): Promise<LoadedCheckpoint> {
  if (signal.aborted) throw signal.reason ?? CANCELLED();
  if (selection.url && selection.files?.length) throw new AlterBrowserError("INVALID_REQUEST", "Choose local files or one remote URL for each checkpoint, not both.");
  const tensorSources: ByteSource[] = [];
  let configValue: unknown;
  let indexValue: unknown;
  let configSha256: string | undefined;
  let indexBytes = 0;
  let totalSize = 0;

  if (selection.url) {
    const url = safeHttpUrl(selection.url);
    if (selection.indexUrl) {
      const indexUrl = safeHttpUrl(selection.indexUrl);
      if (indexUrl.origin !== url.origin) throw new AlterBrowserError("MODEL_INVALID", "Remote index and checkpoint URL must use the same origin.");
      const indexJson = await readSmallRemoteJson(selection.indexUrl, "model.safetensors.index.json", accounting, maxRemoteBytes, signal);
      indexValue = indexJson.value;
      indexBytes = indexJson.bytesRead;
      const index = readIndex(indexValue)!;
      const shardBase = directoryUrl(indexUrl);
      for (const shardName of index.shards) {
        const shardUrl = new URL(shardName.split("/").map(encodeURIComponent).join("/"), shardBase);
        if (shardUrl.origin !== url.origin) throw new AlterBrowserError("MODEL_INVALID", "Remote index shards must stay on the index origin.");
        const source = await HttpRangeSource.open(shardUrl.href, accounting, maxRemoteBytes, signal, shardName);
        if (totalSize > MAX_MODEL_BYTES - source.size) throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined selected checkpoint files exceed the 3,000,000,000-byte browser limit.");
        totalSize += source.size;
        tensorSources.push(source);
      }
    } else {
      const source = await HttpRangeSource.open(url.href, accounting, maxRemoteBytes, signal);
      totalSize = source.size;
      tensorSources.push(source);
    }
    if (selection.configurationUrl) {
      const configUrl = safeHttpUrl(selection.configurationUrl);
      if (configUrl.origin !== url.origin) throw new AlterBrowserError("MODEL_INVALID", "Remote config.json must use the model source origin.");
      const configJson = await readSmallRemoteJson(selection.configurationUrl, "config.json", accounting, maxRemoteBytes, signal);
      configValue = configJson.value;
      configSha256 = configJson.sha256;
      totalSize += configJson.bytesRead;
    }
  } else {
    const files = selection.files ?? [];
    const weights = files.filter((file) => typeof (file as File).name !== "string" || (file as File).name.toLowerCase().endsWith(".safetensors"));
    if (weights.length === 0) throw new AlterBrowserError("INVALID_REQUEST", "Choose at least one local Safetensors file for each checkpoint.");
    if (weights.length > MAX_SAFETENSORS_SHARDS) throw new AlterBrowserError("MODEL_TOO_LARGE", `Each checkpoint is limited to ${MAX_SAFETENSORS_SHARDS} shards.`);
    for (const file of weights) {
      if (!Number.isSafeInteger(file.size) || file.size < 8 || totalSize > MAX_MODEL_BYTES - file.size) throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined selected checkpoint files exceed the 3,000,000,000-byte browser limit.");
      totalSize += file.size;
      tensorSources.push(new LocalBlobSource(file as Blob & { name?: string }, accounting));
    }
    if (selection.configurationFile) {
      const configJson = await readSmallLocalJson(selection.configurationFile, "config.json", accounting);
      configValue = configJson.value;
      configSha256 = configJson.sha256;
      totalSize += selection.configurationFile.size;
    }
    if (selection.indexFile) {
      const indexJson = await readSmallLocalJson(selection.indexFile, "model.safetensors.index.json", accounting);
      indexValue = indexJson.value;
      indexBytes = selection.indexFile.size;
    }
  }
  totalSize += indexBytes;
  if (totalSize > MAX_MODEL_BYTES) throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined selected checkpoint files exceed the 3,000,000,000-byte browser limit.");
  accounting.totalSelectedFileBytes += totalSize;
  const index = readIndex(indexValue);
  if (index && tensorSources.length !== index.shards.length) throw new AlterBrowserError("MODEL_INVALID", "The selected Safetensors shards do not match the index weight_map.");

  const tensors = new Map<string, { source: ByteSource; descriptor: TensorFileDescriptor }>();
  const headerHashes: string[] = [];
  for (const source of tensorSources) {
    if (signal.aborted) throw signal.reason ?? CANCELLED();
    const parsed: ParsedSafetensorsFile = await parseSafetensorsHeaderSource(source, {
      tensorLimit: MAX_SAFETENSORS_TENSORS - accounting.totalTensorCount,
      maxHeaderBytes: MAX_SAFETENSORS_HEADER_BYTES,
      maxCombinedHeaderBytes: MAX_COMBINED_SAFETENSORS_HEADER_BYTES - accounting.totalHeaderBytes,
      allowUnsupportedDtypes: true,
    });
    accounting.totalTensorCount += parsed.tensors.length;
    accounting.totalHeaderBytes += parsed.headerBytes;
    if (accounting.totalTensorCount > MAX_SAFETENSORS_TENSORS) throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined selected checkpoints exceed the browser tensor-count limit.");
    const prefix = await source.readRange(0, 8);
    const headerBuffer = await source.readRange(8, 8 + parsed.headerBytes);
    const fullHeader = new Uint8Array(prefix.byteLength + headerBuffer.byteLength);
    fullHeader.set(new Uint8Array(prefix), 0);
    fullHeader.set(new Uint8Array(headerBuffer), prefix.byteLength);
    const headerHash = await sha256(fullHeader.buffer);
    headerHashes.push(headerHash);
    for (const descriptor of parsed.tensors) {
      if (tensors.has(descriptor.name)) throw new AlterBrowserError("TENSOR_INVALID", `Tensor ${descriptor.name} appears in multiple shards of one checkpoint.`);
      tensors.set(descriptor.name, { source, descriptor });
    }
  }
  if (index) {
    const sourceByName = new Map(tensorSources.map((source) => [source.name, source]));
    for (const [tensorName, shardName] of Object.entries(index.weightMap)) {
      const expectedSource = sourceByName.get(shardName);
      const actual = tensors.get(tensorName);
      if (!expectedSource || !actual || actual.source !== expectedSource) {
        throw new AlterBrowserError("MODEL_INVALID", `Safetensors index mapping for ${tensorName} does not match the selected shard files.`);
      }
    }
    if (index.weightMap && Object.keys(index.weightMap).length !== tensors.size) {
      throw new AlterBrowserError("MODEL_INVALID", "Safetensors index entries do not match the selected shard tensor headers.");
    }
  }
  if (signal.aborted) throw signal.reason ?? CANCELLED();
  const configuration = readConfiguration(configValue);
  return {
    source: {
      kind: selection.url ? "http" : "local",
      location: safeLocation(selection),
      ...(configSha256 ? { configSha256 } : {}),
      headerSha256: headerHashes,
      shardCount: tensorSources.length,
    },
    tensors,
    ...(configuration ? { configuration } : {}),
  };
}

function canonicalize(name: string): { layerIndex?: number; component: CanonicalWeightComponent } {
  const layerMatch = /(?:^|\.)(?:h|layers|layer|blocks|block)\.(\d+)(?:\.|$)/.exec(name);
  const layerIndex = layerMatch ? Number(layerMatch[1]) : undefined;
  const lower = name.toLowerCase();
  if (/(?:^|\.)(?:embed_tokens|wte|wpe|word_embeddings)(?:\.|$)/.test(lower)) return { component: "embed" };
  if (/(?:^|\.)(?:lm_head|output_projection|embed_out)(?:\.|$)/.test(lower)) return { component: "lm_head" };
  if (/(?:self_attn|attention|\.attn\.)/.test(lower)) {
    if (/(?:c_attn|query_key_value|qkv_proj|in_proj(?:_weight)?|qkv\.(?:weight|bias))(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "attn_qkv" };
    if (/(?:q_proj|query\.(?:weight|bias)|\.q\.(?:weight|bias)|q_attn)(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "attn_q" };
    if (/(?:k_proj|key|\.k\.(?:weight|bias))(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "attn_k" };
    if (/(?:v_proj|value|\.v\.(?:weight|bias))(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "attn_v" };
    if (/(?:o_proj|c_proj|out_proj|dense)(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "attn_o" };
    if (lower.includes("qkv")) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "attn_qkv" };
  }
  if (/(?:gate_proj|w_gate)(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "mlp_gate" };
  if (/(?:up_proj|c_fc|fc_in|dense_h_to_4h|wi_0|wi_1)(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "mlp_up" };
  if (/(?:down_proj|fc_out|dense_4h_to_h|wo)(?:\.|$)/.test(lower) || (/c_proj\./.test(lower) && /(?:mlp|feed_forward)/.test(lower))) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "mlp_down" };
  if (/(?:norm|layernorm|layer_norm)(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "norm" };
  if (/(?:mlp|feed_forward|ffn)(?:\.|$)/.test(lower)) return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "mlp" };
  return { ...(layerIndex === undefined ? {} : { layerIndex }), component: "other" };
}

function matchesFilters(name: string, filters: BrowserWeightAnalysisOptions, layerIndex: number | undefined, component: CanonicalWeightComponent): boolean {
  if (filters.layers?.length && (layerIndex === undefined || !filters.layers.includes(layerIndex))) return false;
  if (filters.components?.length && !filters.components.includes(component)) return false;
  if (filters.tensorPatterns?.length) {
    const matched = filters.tensorPatterns.some((pattern) => {
      const escaped = pattern.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".");
      try { return new RegExp(`^${escaped}$`).test(name); } catch { return false; }
    });
    if (!matched) return false;
  }
  return true;
}

function shapeComparison(base: TensorFileDescriptor | undefined, target: TensorFileDescriptor | undefined, component: CanonicalWeightComponent): { status: WeightDiffComparisonStatus; count: number; addedBase?: number; addedTarget?: number } {
  if (!base) return { status: "missingInBase", count: 0 };
  if (!target) return { status: "missingInTarget", count: 0 };
  if (base.shape.length === target.shape.length && base.shape.every((value, i) => value === target.shape[i])) return { status: "matched", count: base.elementCount };
  const vocabCandidate = component === "embed" || component === "lm_head";
  const sameTail = base.shape.length >= 2 && base.shape.length === target.shape.length && base.shape.slice(1).every((value, i) => value === target.shape[i + 1]);
  if (vocabCandidate && sameTail) {
    const rows = Math.min(base.shape[0]!, target.shape[0]!);
    const rowElements = base.shape.slice(1).reduce((total, value) => total * value, 1);
    return { status: "vocabResized", count: rows * rowElements, addedBase: Math.max(0, base.shape[0]! - rows), addedTarget: Math.max(0, target.shape[0]! - rows) };
  }
  return { status: "shapeMismatch", count: 0 };
}

function shapeComparison3(
  base: TensorFileDescriptor | undefined,
  modelA: TensorFileDescriptor | undefined,
  modelB: TensorFileDescriptor | undefined,
  component: CanonicalWeightComponent,
): { status: ConflictRadarComparisonStatus; count: number; addedBase?: number; addedModelA?: number; addedModelB?: number; missingSources?: Array<"base" | "modelA" | "modelB"> } {
  const missingSources: Array<"base" | "modelA" | "modelB"> = [];
  if (!base) missingSources.push("base");
  if (!modelA) missingSources.push("modelA");
  if (!modelB) missingSources.push("modelB");
  if (missingSources.length) {
    const status: ConflictRadarComparisonStatus = !base ? "missingInBase"
      : !modelA && !modelB ? "missingInBothCandidates"
        : !modelA ? "missingInModelA" : "missingInModelB";
    return { status, count: 0, missingSources };
  }
  if (!base || !modelA || !modelB) return { status: "shapeMismatch", count: 0 };
  const allSame = base.shape.length === modelA.shape.length
    && base.shape.length === modelB.shape.length
    && base.shape.every((value, i) => value === modelA.shape[i] && value === modelB.shape[i]);
  if (allSame) return { status: "matched", count: base.elementCount };
  const sameTail = base.shape.length >= 2
    && base.shape.length === modelA.shape.length
    && base.shape.length === modelB.shape.length
    && base.shape.slice(1).every((value, i) => value === modelA.shape[i + 1] && value === modelB.shape[i + 1]);
  if ((component === "embed" || component === "lm_head") && sameTail) {
    const rows = Math.min(base.shape[0]!, modelA.shape[0]!, modelB.shape[0]!);
    const rowElements = base.shape.slice(1).reduce((total, value) => total * value, 1);
    return {
      status: "vocabResized",
      count: rows * rowElements,
      addedBase: base.shape[0]! - rows,
      addedModelA: modelA.shape[0]! - rows,
      addedModelB: modelB.shape[0]! - rows,
    };
  }
  return { status: "shapeMismatch", count: 0 };
}

function noiseFloorFor(descriptors: Array<TensorFileDescriptor | undefined>, override: number | undefined, fallback: number): number {
  if (override !== undefined) return override;
  const floors = descriptors.map((descriptor) => descriptor ? DEFAULT_TAU[descriptor.dtype] : undefined).filter((value): value is number => value !== undefined);
  return floors.length ? Math.max(...floors) : fallback;
}

function addUndefinedMetricWarnings(metrics: WeightDiffMetrics | ConflictRadarMetrics, tensorName: string, warnings: WeightAnalysisWarning[]): void {
  if ("cosineSimilarity" in metrics && metrics.cosineSimilarity === null) {
    warnings.push({ code: "UNDEFINED_COSINE", message: `Tensor ${tensorName} has a zero-norm vector, so cosine similarity is undefined.`, tensorName });
  }
  if ("deltaCosineSimilarity" in metrics && metrics.deltaCosineSimilarity === null) {
    warnings.push({ code: "UNDEFINED_DELTA_COSINE", message: `Tensor ${tensorName} has a zero-norm delta vector, so delta cosine is undefined.`, tensorName });
  }
  if ("signConflictRate" in metrics && metrics.signConflictRate === null) {
    warnings.push({ code: "UNDEFINED_SIGN_CONFLICT_RATE", message: `Tensor ${tensorName} has no coordinate active in both deltas, so sign-conflict rate is undefined.`, tensorName });
  }
}

function makeAccumulator(): RawAccumulator {
  return { count: 0, baseSquares: 0, targetSquares: 0, deltaASquares: 0, deltaBSquares: 0, dot: 0, absoluteDelta: 0, maxAbsoluteDelta: 0, changed: 0, activeA: 0, activeB: 0, activeOverlap: 0, signConflict: 0 };
}

function mergeAccumulator(into: RawAccumulator, from: RawAccumulator): void {
  for (const key of Object.keys(into) as Array<keyof RawAccumulator>) into[key] += from[key];
}

function toDiffMetrics(value: RawAccumulator): WeightDiffMetrics {
  const baseL2 = Math.sqrt(value.baseSquares);
  const targetL2 = Math.sqrt(value.targetSquares);
  const deltaL2 = Math.sqrt(value.deltaASquares);
  const cosineDenominator = baseL2 * targetL2;
  return {
    baseL2, targetL2, deltaL2,
    relativeL2Delta: deltaL2 / Math.max(baseL2, 1e-12),
    cosineSimilarity: cosineDenominator === 0 ? null : Math.max(-1, Math.min(1, value.dot / cosineDenominator)),
    maxAbsDelta: value.maxAbsoluteDelta,
    meanAbsDelta: value.count ? value.absoluteDelta / value.count : 0,
    changedFraction: value.count ? value.changed / value.count : 0,
  };
}

function toConflictMetrics(value: RawAccumulator): ConflictRadarMetrics {
  const deltaAL2 = Math.sqrt(value.deltaASquares);
  const deltaBL2 = Math.sqrt(value.deltaBSquares);
  const cosineDenominator = deltaAL2 * deltaBL2;
  const cosine = cosineDenominator === 0 ? null : Math.max(-1, Math.min(1, value.dot / cosineDenominator));
  const activeOverlapFraction = value.count ? value.activeOverlap / value.count : 0;
  const signConflictRate = value.activeOverlap ? value.signConflict / value.activeOverlap : null;
  let classification: ConflictClassification;
  if (value.activeA === 0 && value.activeB === 0) classification = "dormant";
  else if (value.activeA === 0 || value.activeB === 0) classification = "single_sided";
  else if (cosine !== null && cosine <= -0.5 && signConflictRate !== null && signConflictRate >= 0.5 && activeOverlapFraction >= 0.1) classification = "high_conflict";
  else if (cosine !== null && cosine >= 0.25) classification = "aligned";
  else if (cosine !== null && Math.abs(cosine) < 0.1) classification = "orthogonal";
  else classification = "mild_conflict";
  return {
    deltaAL2, deltaBL2,
    relativeDeltaA: deltaAL2 / Math.max(Math.sqrt(value.baseSquares), 1e-12),
    relativeDeltaB: deltaBL2 / Math.max(Math.sqrt(value.baseSquares), 1e-12),
    deltaCosineSimilarity: cosine,
    signConflictRate,
    activeOverlapFraction,
    magnitudeRatio: deltaAL2 / Math.max(deltaBL2, 1e-12),
    classification,
  };
}

function decodeHalf(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) return mantissa === 0 ? (sign < 0 ? -0 : 0) : sign * 2 ** -14 * (mantissa / 1024);
  if (exponent === 31) return mantissa ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}

const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

function decodeAt(bytes: ArrayBuffer, byteOffset: number, dtype: string): number {
  const view = new DataView(bytes);
  if (dtype === "F32") return view.getFloat32(byteOffset, true);
  if (dtype === "F16") return decodeHalf(view.getUint16(byteOffset, true));
  if (dtype === "BF16") {
    if (!LITTLE_ENDIAN) throw new AlterBrowserError("TENSOR_INVALID", "BF16 decoding requires a little-endian browser host.");
    const word = view.getUint16(byteOffset, true) << 16;
    return new Float32Array(new Uint32Array([word]).buffer)[0]!;
  }
  throw new AlterBrowserError("TENSOR_INVALID", `Browser weight analysis does not decode ${dtype} tensors.`);
}

async function accumulateTensor(
  base: TensorFileDescriptor,
  baseSource: ByteSource,
  target: TensorFileDescriptor,
  targetSource: ByteSource,
  comparison: "diff" | "radar",
  modelB?: TensorFileDescriptor,
  modelBSource?: ByteSource,
  signal?: AbortSignal,
  onProgress?: (doneBytes: number) => void,
  tau = 1e-3,
  elementCount = base.elementCount,
): Promise<RawAccumulator> {
  const chunkElements = Math.max(1, Math.floor(MAX_CHUNK_SOURCE_BYTES / Math.max(DTYPE_BYTES[base.dtype] ?? 4, DTYPE_BYTES[target.dtype] ?? 4, DTYPE_BYTES[modelB?.dtype ?? ""] ?? 4)));
  const result = makeAccumulator();
  for (let offset = 0; offset < elementCount; offset += chunkElements) {
    if (signal?.aborted) throw signal.reason ?? CANCELLED();
    const length = Math.min(chunkElements, elementCount - offset);
    const baseBytes = await baseSource.readRange(base.dataStart + offset * DTYPE_BYTES[base.dtype]!, base.dataStart + (offset + length) * DTYPE_BYTES[base.dtype]!);
    const targetBytes = await targetSource.readRange(target.dataStart + offset * DTYPE_BYTES[target.dtype]!, target.dataStart + (offset + length) * DTYPE_BYTES[target.dtype]!);
    const modelBBytes = comparison === "radar" && modelB && modelBSource
      ? await modelBSource.readRange(modelB.dataStart + offset * DTYPE_BYTES[modelB.dtype]!, modelB.dataStart + (offset + length) * DTYPE_BYTES[modelB.dtype]!)
      : undefined;
    const liveBytes = baseBytes.byteLength + targetBytes.byteLength + (modelBBytes?.byteLength ?? 0);
    if (liveBytes > conservativeBrowserProfile.maxCpuBytes) throw new AlterBrowserError("MEMORY_BUDGET_EXCEEDED", "One selected tensor chunk exceeds the browser CPU memory budget.");
    baseSource.accounting.peakDecodedBytes = Math.max(baseSource.accounting.peakDecodedBytes, liveBytes);
    targetSource.accounting.peakDecodedBytes = Math.max(targetSource.accounting.peakDecodedBytes, liveBytes);
    if (modelBSource) modelBSource.accounting.peakDecodedBytes = Math.max(modelBSource.accounting.peakDecodedBytes, liveBytes);
    for (let index = 0; index < length; index += 1) {
      const a = decodeAt(baseBytes, index * DTYPE_BYTES[base.dtype]!, base.dtype);
      const b = decodeAt(targetBytes, index * DTYPE_BYTES[target.dtype]!, target.dtype);
      if (!Number.isFinite(a) || !Number.isFinite(b)) throw new NonFiniteWeightValuesError(base.name);
      result.count += 1;
      if (comparison === "diff") {
        const delta = b - a;
        const absolute = Math.abs(delta);
        result.baseSquares += a * a;
        result.targetSquares += b * b;
        result.deltaASquares += delta * delta;
        result.dot += a * b;
        result.absoluteDelta += absolute;
        result.maxAbsoluteDelta = Math.max(result.maxAbsoluteDelta, absolute);
        if (absolute > tau) result.changed += 1;
      } else {
        const c = decodeAt(modelBBytes!, index * DTYPE_BYTES[modelB!.dtype]!, modelB!.dtype);
        if (!Number.isFinite(c)) throw new NonFiniteWeightValuesError(base.name);
        const deltaA = b - a;
        const deltaB = c - a;
        const activeA = Math.abs(deltaA) > tau;
        const activeB = Math.abs(deltaB) > tau;
        result.baseSquares += a * a;
        result.targetSquares += b * b;
        result.deltaASquares += deltaA * deltaA;
        result.deltaBSquares += deltaB * deltaB;
        result.dot += deltaA * deltaB;
        if (activeA) result.activeA += 1;
        if (activeB) result.activeB += 1;
        if (activeA && activeB) {
          result.activeOverlap += 1;
          if (Math.sign(deltaA) !== Math.sign(deltaB)) result.signConflict += 1;
        }
      }
    }
    onProgress?.(length);
  }
  return result;
}

function emptyLimits(accounting: Accounting, selectedTensorCount: number, maxRemoteBytes: number): WeightAnalysisLimitsApplied {
  return {
    bytesRead: accounting.bytesRead,
    peakDecodedBytes: accounting.peakDecodedBytes,
    selectedTensorCount,
    maxHeaderBytes: MAX_SAFETENSORS_HEADER_BYTES,
    maxCombinedHeaderBytes: MAX_COMBINED_SAFETENSORS_HEADER_BYTES,
    maxTensorBytes: MAX_MODEL_BYTES,
    maxRemoteBytes,
    maxDecodedBytes: conservativeBrowserProfile.maxCpuBytes,
    maxShards: MAX_SAFETENSORS_SHARDS,
    maxTensors: MAX_SAFETENSORS_TENSORS,
    maxOperationMs: conservativeBrowserProfile.maxOperationMs,
    maxHeadSlices: 25_000,
  };
}

function reportSourceWithHashes(checkpoint: LoadedCheckpoint): WeightReportSource {
  const source = { ...checkpoint.source, headerSha256: [...checkpoint.source.headerSha256] };
  return source;
}

function reportBase(now: string, alterCommit: string, policyTau: number, override: number | undefined, sources: Record<string, WeightReportSource>, limits: WeightAnalysisLimitsApplied, summary: WeightDiffReport["summary"], warnings: WeightAnalysisWarning[], mergeAdvisory: WeightDiffReport["mergeAdvisory"]) {
  return {
    schemaVersion: "1.0" as const,
    createdUtc: now,
    alterCommit,
    sources,
    noiseFloorPolicy: {
      tau: policyTau,
      ...(override === undefined ? {} : { override }),
      selectionRule: "maxComparedDtypeDefault" as const,
      perDtypeDefaults: { ...DEFAULT_TAU },
      description: "Absolute weight-difference threshold for changed and active element counts. Each tensor uses the largest default for the dtypes compared in that tensor; the report tau is the largest default across supported dtypes unless an explicit override is set.",
    },
    limitsApplied: limits,
    summary,
    warnings,
    mergeAdvisory,
  };
}

function blankSummary(): WeightDiffReport["summary"] {
  return { selectedTensorCount: 0, matchedTensorCount: 0, vocabResizedTensorCount: 0, shapeMismatchTensorCount: 0, missingInBaseCount: 0, missingInTargetCount: 0, missingInModelACount: 0, missingInModelBCount: 0, skippedUnsupportedDtypeCount: 0, skippedNonFiniteValuesCount: 0, matchedElementCount: 0 };
}

function mergeRecommendations(
  tensors: Array<{ layerIndex?: number; name: string; metrics: WeightDiffMetrics | ConflictRadarMetrics }>,
  comparison: "diff" | "radar",
  radarLayers: ConflictRadarReport["layerRollups"] = [],
): WeightDiffReport["mergeAdvisory"] {
  const recommendations: WeightDiffReport["mergeAdvisory"]["recommendations"] = [];
  if (comparison === "radar") {
    for (const layer of radarLayers) {
      const metrics = layer.metrics;
      if (!metrics) continue;
      if (metrics.classification === "high_conflict") recommendations.push({
        kind: "highConflictLayer", layerIndex: layer.layerIndex,
        explanation: "Delta vectors meet the documented high-conflict heuristic; inspect this layer before considering a merge. The label is not merge-quality evidence.",
      });
      if (metrics.magnitudeRatio >= 4 || metrics.magnitudeRatio <= 0.25) recommendations.push({
        kind: "magnitudeImbalance", layerIndex: layer.layerIndex,
        explanation: "The aggregate A/B delta L2 ratio is at least 4:1 or at most 1:4; per-layer scaling is a diagnostic candidate, not a recommendation to merge.",
      });
    }
    for (const tensor of tensors) {
      const metrics = tensor.metrics as ConflictRadarMetrics;
      if (metrics.classification === "dormant") recommendations.push({
        kind: "nearIdentical", tensorName: tensor.name,
        explanation: "Neither candidate delta contains an element above the declared noise floor; this is a weight-geometry observation only.",
      });
    }
  } else {
    for (const tensor of tensors) {
      const metrics = tensor.metrics as WeightDiffMetrics;
      if (metrics.changedFraction < 0.01) recommendations.push({
        kind: "nearIdentical", tensorName: tensor.name,
        explanation: "More than 99% of compared elements are at or below the declared noise floor; this is a weight-geometry observation, not behavioral evidence.",
      });
    }
  }
  return {
    basis: "weight-geometry-heuristic",
    summary: "These recommendations describe weight-space geometry only. They do not evaluate behavioral preservation or merge quality.",
    recommendations: recommendations.slice(0, 100),
  };
}

function recordRollup<T extends { tensorCount: number; matchedElementCount: number }>(map: Map<string, { value: T; accumulator: RawAccumulator }>, key: string, metadata: Omit<T, "tensorCount" | "matchedElementCount">, accumulator: RawAccumulator): void {
  const current = map.get(key) ?? { value: { ...metadata, tensorCount: 0, matchedElementCount: 0 } as T, accumulator: makeAccumulator() };
  current.value.tensorCount += 1;
  current.value.matchedElementCount += accumulator.count;
  mergeAccumulator(current.accumulator, accumulator);
  map.set(key, current);
}

function safeFiniteReportNumbers(value: unknown): void {
  if (typeof value === "number" && !Number.isFinite(value)) throw new AlterBrowserError("TENSOR_INVALID", "A non-finite weight metric cannot be represented in a JSON report.");
  if (Array.isArray(value)) value.forEach(safeFiniteReportNumbers);
  else if (value && typeof value === "object") Object.values(value).forEach(safeFiniteReportNumbers);
}

async function analyzeWithinBounds(
  mode: "diff" | "radar",
  selections: BrowserCheckpointSelection[],
  filters: BrowserWeightAnalysisOptions,
  signal: AbortSignal,
  onProgress?: (progress: BrowserAnalysisProgress) => void,
): Promise<BrowserAnalysisReport> {
  const sourceCount = mode === "radar" ? 3 : 2;
  if (selections.length !== sourceCount) throw new AlterBrowserError("INVALID_REQUEST", `This operation needs ${sourceCount} checkpoint sources.`);
  const maxRemoteBytes = filters.maxRemoteBytes ?? DEFAULT_REMOTE_BYTES;
  if (!Number.isSafeInteger(maxRemoteBytes) || maxRemoteBytes <= 0 || maxRemoteBytes > MAX_MODEL_BYTES) throw new AlterBrowserError("MODEL_INVALID", "Remote byte cap must be between 1 byte and the 3,000,000,000-byte browser limit.");
  if (filters.noiseFloor !== undefined && (!Number.isFinite(filters.noiseFloor) || filters.noiseFloor <= 0 || filters.noiseFloor > 1)) throw new AlterBrowserError("MODEL_INVALID", "Noise floor must be finite, greater than zero, and at most one.");
  const accounting: Accounting = { bytesRead: 0, remoteBytesRead: 0, peakDecodedBytes: 0, totalSelectedFileBytes: 0, totalHeaderBytes: 0, totalTensorCount: 0 };
  const checkpoints: LoadedCheckpoint[] = [];
  const roles = mode === "radar" ? ["base", "model A", "model B"] : ["base", "target"];
  for (let index = 0; index < selections.length; index += 1) {
    if (signal.aborted) throw signal.reason ?? CANCELLED();
    onProgress?.({ phase: `Reading ${roles[index]} headers`, completedSteps: index, totalSteps: selections.length + 1 });
    checkpoints.push(await loadCheckpoint(selections[index]!, accounting, maxRemoteBytes, signal));
    if (accounting.totalSelectedFileBytes > MAX_MODEL_BYTES) throw new AlterBrowserError("MODEL_TOO_LARGE", "Combined checkpoint sources exceed the 3,000,000,000-byte browser limit.");
  }

  const base = checkpoints[0]!;
  const target = checkpoints[1]!;
  const modelB = checkpoints[2];
  const names = [...new Set([...base.tensors.keys(), ...target.tensors.keys(), ...(modelB ? modelB.tensors.keys() : [])])].sort();
  const candidates = names.flatMap((name) => {
    const reference = base.tensors.get(name)?.descriptor ?? target.tensors.get(name)?.descriptor ?? modelB?.tensors.get(name)?.descriptor;
    if (!reference) return [];
    const canonical = canonicalize(name);
    return matchesFilters(name, filters, canonical.layerIndex, canonical.component) ? [{ name, canonical }] : [];
  });
  if (candidates.length > MAX_SAFETENSORS_TENSORS) throw new AlterBrowserError("MODEL_TOO_LARGE", "Filtered tensor count exceeds the browser tensor cap.");
  const warnings: WeightAnalysisWarning[] = [];
  const summary = blankSummary();
  summary.selectedTensorCount = candidates.length;
  const tensorReports: Array<WeightDiffTensorReport | ConflictRadarTensorReport> = [];
  const layerRollups = new Map<string, { value: WeightDiffReport["layerRollups"][number] | ConflictRadarReport["layerRollups"][number]; accumulator: RawAccumulator }>();
  const componentRollups = new Map<string, { value: WeightDiffReport["componentRollups"][number] | ConflictRadarReport["componentRollups"][number]; accumulator: RawAccumulator }>();
  const advisoryRows: Array<{ layerIndex?: number; name: string; metrics: WeightDiffMetrics | ConflictRadarMetrics }> = [];
  const reportTau = filters.noiseFloor ?? REPORT_TAU;

  for (let index = 0; index < candidates.length; index += 1) {
    if (signal.aborted) throw signal.reason ?? CANCELLED();
    const { name, canonical } = candidates[index]!;
    const baseRecord = base.tensors.get(name);
    const targetRecord = target.tensors.get(name);
    const modelBRecord = modelB?.tensors.get(name);
    const baseDescriptor = baseRecord?.descriptor;
    const targetDescriptor = targetRecord?.descriptor;
    const bDescriptor = modelBRecord?.descriptor;
    let status: WeightComparisonStatus;
    let count = 0;
    let addedRowsBase: number | undefined;
    let addedRowsTarget: number | undefined;
    let addedRowsModelB: number | undefined;
    let missingSources: Array<"base" | "modelA" | "modelB"> = [];
    const tensorTau = noiseFloorFor([baseDescriptor, targetDescriptor, ...(mode === "radar" ? [bDescriptor] : [])], filters.noiseFloor, reportTau);
    if (mode === "radar") {
      const compared = shapeComparison3(baseDescriptor, targetDescriptor, bDescriptor, canonical.component);
      status = compared.status;
      missingSources = compared.missingSources ?? [];
      if (missingSources.length) {
        if (!baseDescriptor) summary.missingInBaseCount += 1;
        if (!targetDescriptor) summary.missingInModelACount += 1;
        if (!bDescriptor) summary.missingInModelBCount += 1;
      } else if (status === "matched" || status === "vocabResized") {
        if (!SUPPORTED_DTYPES.has(baseDescriptor!.dtype) || !SUPPORTED_DTYPES.has(targetDescriptor!.dtype) || !SUPPORTED_DTYPES.has(bDescriptor!.dtype)) status = "skippedUnsupportedDtype";
        else {
          count = compared.count;
          addedRowsBase = compared.addedBase;
          addedRowsTarget = compared.addedModelA;
          addedRowsModelB = compared.addedModelB;
        }
      }
    } else {
      const compared = shapeComparison(baseDescriptor, targetDescriptor, canonical.component);
      status = compared.status;
      if (status === "missingInBase") summary.missingInBaseCount += 1;
      else if (status === "missingInTarget") summary.missingInTargetCount += 1;
      if (status === "matched" || status === "vocabResized") {
        if (!SUPPORTED_DTYPES.has(baseDescriptor!.dtype) || !SUPPORTED_DTYPES.has(targetDescriptor!.dtype)) status = "skippedUnsupportedDtype";
        else {
          count = compared.count;
          addedRowsBase = compared.addedBase;
          addedRowsTarget = compared.addedTarget;
        }
      }
    }
    if (status === "shapeMismatch") {
      summary.shapeMismatchTensorCount += 1;
      warnings.push({ code: "SHAPE_MISMATCH", message: `Tensor ${name} has incompatible shapes; metric math was skipped.`, tensorName: name });
    }
    else if (status === "skippedUnsupportedDtype") {
      summary.skippedUnsupportedDtypeCount += 1;
      warnings.push({ code: "SKIPPED_UNSUPPORTED_DTYPE", message: `Tensor ${name} uses a dtype not decoded by browser weight analysis.`, tensorName: name });
    }

    if (status === "matched" || status === "vocabResized") {
      let accumulator: RawAccumulator;
      try {
        accumulator = await accumulateTensor(baseDescriptor!, baseRecord!.source, targetDescriptor!, targetRecord!.source, mode, bDescriptor, modelBRecord?.source, signal, () => { /* operation progress is per tensor */ }, tensorTau, count);
      } catch (error) {
        if (!(error instanceof NonFiniteWeightValuesError)) throw error;
        status = "skippedNonFiniteValues";
        summary.skippedNonFiniteValuesCount += 1;
        warnings.push({ code: "SKIPPED_NONFINITE_VALUES", message: `Tensor ${name} contains non-finite values; no metrics were emitted.`, tensorName: name });
        const report: WeightDiffTensorReport | ConflictRadarTensorReport = mode === "diff"
          ? { name, status: "skippedNonFiniteValues", noiseFloorUsed: tensorTau, baseShape: [...baseDescriptor!.shape], targetShape: [...targetDescriptor!.shape], baseDtype: baseDescriptor!.dtype, targetDtype: targetDescriptor!.dtype, layerIndex: canonical.layerIndex ?? null, component: canonical.component }
          : { name, status: "skippedNonFiniteValues", noiseFloorUsed: tensorTau, baseShape: [...baseDescriptor!.shape], modelAShape: [...targetDescriptor!.shape], modelBShape: [...bDescriptor!.shape], baseDtype: baseDescriptor!.dtype, modelADtype: targetDescriptor!.dtype, modelBDtype: bDescriptor!.dtype, layerIndex: canonical.layerIndex ?? null, component: canonical.component, missingSources: [] };
        tensorReports.push(report);
        onProgress?.({ phase: "Comparing selected tensors", completedSteps: index + 1, totalSteps: candidates.length });
        continue;
      }
      if (status === "matched") summary.matchedTensorCount += 1;
      if (status === "vocabResized") summary.vocabResizedTensorCount += 1;
      summary.matchedElementCount += accumulator.count;
      if (mode === "diff") {
        const metrics = toDiffMetrics(accumulator);
        addUndefinedMetricWarnings(metrics, name, warnings);
        const report: WeightDiffTensorReport = {
          name, status,
          noiseFloorUsed: tensorTau,
          baseShape: [...baseDescriptor!.shape], targetShape: [...targetDescriptor!.shape],
          baseDtype: baseDescriptor!.dtype, targetDtype: targetDescriptor!.dtype,
          layerIndex: canonical.layerIndex ?? null, component: canonical.component,
          ...(addedRowsBase === undefined ? {} : { addedRowsBase }), ...(addedRowsTarget === undefined ? {} : { addedRowsTarget }),
          metrics,
        };
        tensorReports.push(report);
        advisoryRows.push({ ...(canonical.layerIndex === undefined ? {} : { layerIndex: canonical.layerIndex }), name, metrics });
        if (canonical.layerIndex !== undefined) recordRollup(layerRollups as Map<string, { value: WeightDiffReport["layerRollups"][number]; accumulator: RawAccumulator }>, String(canonical.layerIndex), { layerIndex: canonical.layerIndex }, accumulator);
        const rollupLayer = canonical.layerIndex ?? null;
        const rollupKey = `${rollupLayer === null ? "global" : rollupLayer}:${canonical.component}`;
        recordRollup(componentRollups as Map<string, { value: WeightDiffReport["componentRollups"][number]; accumulator: RawAccumulator }>, rollupKey, { layerIndex: rollupLayer, component: canonical.component }, accumulator);
      } else {
        const metrics = toConflictMetrics(accumulator);
        addUndefinedMetricWarnings(metrics, name, warnings);
        const report: ConflictRadarTensorReport = {
          name, status,
          noiseFloorUsed: tensorTau,
          baseShape: [...baseDescriptor!.shape], modelAShape: [...targetDescriptor!.shape], modelBShape: [...bDescriptor!.shape],
          baseDtype: baseDescriptor!.dtype, modelADtype: targetDescriptor!.dtype, modelBDtype: bDescriptor!.dtype,
          layerIndex: canonical.layerIndex ?? null, component: canonical.component,
          ...(addedRowsBase === undefined ? {} : { addedRowsBase }), ...(addedRowsTarget === undefined ? {} : { addedRowsModelA: addedRowsTarget }), ...(addedRowsModelB === undefined ? {} : { addedRowsModelB }),
          missingSources: [],
          metrics,
        };
        tensorReports.push(report);
        advisoryRows.push({ ...(canonical.layerIndex === undefined ? {} : { layerIndex: canonical.layerIndex }), name, metrics });
        if (canonical.layerIndex !== undefined) recordRollup(layerRollups as Map<string, { value: ConflictRadarReport["layerRollups"][number]; accumulator: RawAccumulator }>, String(canonical.layerIndex), { layerIndex: canonical.layerIndex }, accumulator);
        const rollupLayer = canonical.layerIndex ?? null;
        const rollupKey = `${rollupLayer === null ? "global" : rollupLayer}:${canonical.component}`;
        recordRollup(componentRollups as Map<string, { value: ConflictRadarReport["componentRollups"][number]; accumulator: RawAccumulator }>, rollupKey, { layerIndex: rollupLayer, component: canonical.component }, accumulator);
      }
    } else {
      const report: WeightDiffTensorReport | ConflictRadarTensorReport = mode === "diff"
        ? {
          name, status: status as WeightDiffComparisonStatus, noiseFloorUsed: tensorTau,
          ...(baseDescriptor ? { baseShape: [...baseDescriptor.shape], baseDtype: baseDescriptor.dtype } : {}),
          ...(targetDescriptor ? { targetShape: [...targetDescriptor.shape], targetDtype: targetDescriptor.dtype } : {}),
          layerIndex: canonical.layerIndex ?? null, component: canonical.component,
        }
        : {
          name, status: status as ConflictRadarComparisonStatus, noiseFloorUsed: tensorTau,
          ...(baseDescriptor ? { baseShape: [...baseDescriptor.shape], baseDtype: baseDescriptor.dtype } : {}),
          ...(targetDescriptor ? { modelAShape: [...targetDescriptor.shape], modelADtype: targetDescriptor.dtype } : {}),
          ...(bDescriptor ? { modelBShape: [...bDescriptor.shape], modelBDtype: bDescriptor.dtype } : {}),
          layerIndex: canonical.layerIndex ?? null, component: canonical.component,
          missingSources,
        };
      tensorReports.push(report);
    }
    onProgress?.({ phase: "Comparing selected tensors", completedSteps: index + 1, totalSteps: candidates.length });
  }

  if (candidates.length === 0) warnings.push({ code: "EMPTY_SELECTION", message: "The selected filters matched no tensor names." });

  const limits = emptyLimits(accounting, candidates.length, maxRemoteBytes);
  const now = new Date().toISOString();
  const commit = "unknown";
  const layerValues = [...layerRollups.values()].map(({ value, accumulator }) => ({
    ...value,
    metrics: mode === "diff" ? toDiffMetrics(accumulator) : toConflictMetrics(accumulator),
  }));
  const componentValues = [...componentRollups.values()].map(({ value, accumulator }) => ({
    ...value,
    metrics: mode === "diff" ? toDiffMetrics(accumulator) : toConflictMetrics(accumulator),
  }));
  const advisory = mergeRecommendations(
    advisoryRows,
    mode,
    mode === "radar" ? layerValues as ConflictRadarReport["layerRollups"] : [],
  );
  const sources = mode === "diff"
    ? { base: reportSourceWithHashes(base), target: reportSourceWithHashes(target) }
    : { base: reportSourceWithHashes(base), modelA: reportSourceWithHashes(target), modelB: reportSourceWithHashes(modelB!) };
  const common = reportBase(now, commit, reportTau, filters.noiseFloor, sources, limits, summary, warnings, advisory);
  const report: BrowserAnalysisReport = mode === "diff"
    ? { ...common, sources: sources as WeightDiffReport["sources"], operation: "weight-diff", layerRollups: layerValues as WeightDiffReport["layerRollups"], componentRollups: componentValues as WeightDiffReport["componentRollups"], tensors: tensorReports as WeightDiffTensorReport[], ...(filters.includeHeads ? { headSlices: [] } : []) }
    : { ...common, sources: sources as ConflictRadarReport["sources"], operation: "conflict-radar", layerRollups: layerValues as ConflictRadarReport["layerRollups"], componentRollups: componentValues as ConflictRadarReport["componentRollups"], tensors: tensorReports as ConflictRadarTensorReport[], ...(filters.includeHeads ? { headSlices: [] } : []) };
  if (filters.includeHeads) warnings.push({ code: "HEAD_SLICES_UNAVAILABLE", message: "Browser head slices are not emitted unless config head dimensions can be validated and an attention tensor layout is recognized." });
  safeFiniteReportNumbers(report);
  return report;
}

async function analyze(
  mode: "diff" | "radar",
  selections: BrowserCheckpointSelection[],
  filters: BrowserWeightAnalysisOptions = {},
  signal?: AbortSignal,
  onProgress?: (progress: BrowserAnalysisProgress) => void,
): Promise<BrowserAnalysisReport> {
  const controller = new AbortController();
  const propagateCallerAbort = () => controller.abort(signal?.reason ?? CANCELLED());
  if (signal?.aborted) propagateCallerAbort();
  else signal?.addEventListener("abort", propagateCallerAbort, { once: true });
  const timeout = setTimeout(() => controller.abort(new AlterBrowserError("OPERATION_TIMEOUT", "Browser weight analysis exceeded its operation-time limit.")), conservativeBrowserProfile.maxOperationMs);
  try {
    return await analyzeWithinBounds(mode, selections, filters, controller.signal, onProgress);
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener("abort", propagateCallerAbort);
  }
}

export function runBrowserWeightDiff(base: BrowserCheckpointSelection, target: BrowserCheckpointSelection, options: BrowserWeightAnalysisOptions = {}, signal?: AbortSignal, onProgress?: (progress: BrowserAnalysisProgress) => void): Promise<WeightDiffReport> {
  return analyze("diff", [base, target], options, signal, onProgress) as Promise<WeightDiffReport>;
}

export function runBrowserConflictRadar(base: BrowserCheckpointSelection, modelA: BrowserCheckpointSelection, modelB: BrowserCheckpointSelection, options: BrowserWeightAnalysisOptions = {}, signal?: AbortSignal, onProgress?: (progress: BrowserAnalysisProgress) => void): Promise<ConflictRadarReport> {
  return analyze("radar", [base, modelA, modelB], options, signal, onProgress) as Promise<ConflictRadarReport>;
}
