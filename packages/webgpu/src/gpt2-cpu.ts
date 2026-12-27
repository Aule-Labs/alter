import { AlterBrowserError } from "./errors.js";
import { conservativeBrowserProfile, MAX_MODEL_BYTES, type BrowserResourceProfile } from "./resource.js";
import { parseJsonRejectingDuplicateKeys } from "./strict-json.js";
import type { ParsedSafetensorsFile, TensorFileDescriptor } from "./safetensors.js";

const GPT2_PRETOKEN_PATTERN = /'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/giu;
const GPT2_BUFFER_RESERVE_BYTES = 64 * 1024 * 1024;
const GPT2_MAX_PROMPT_CHARS = 4_096;
const GPT2_TOP_K = 5;
const HOST_IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04;

export const GPT2_BROWSER_MAX_CONTEXT_TOKENS = conservativeBrowserProfile.maxContextTokens;

export interface Gpt2CpuConfiguration {
  modelType: "gpt2";
  hiddenSize: number;
  layerCount: number;
  attentionHeads: number;
  innerSize: number;
  vocabularySize: number;
  contextLength: number;
  layerNormEpsilon: number;
}

export interface Gpt2CpuTokenizer {
  encode(text: string): number[];
  decode(tokenIds: readonly number[]): string;
  tokenText(tokenId: number): string;
  vocabularySize: number;
}

export interface Gpt2CpuFile {
  file: Blob & { name?: string };
  parsed: ParsedSafetensorsFile;
}

export interface Gpt2CpuTensorRef {
  file: Blob & { name?: string };
  descriptor: TensorFileDescriptor;
}

export interface Gpt2CpuSelection {
  configuration: Gpt2CpuConfiguration;
  tokenizer: Gpt2CpuTokenizer;
  tensors: ReadonlyMap<string, Gpt2CpuTensorRef>;
  tensorPrefix: "" | "transformer.";
  selectedFileBytes: number;
  requiredWeightBytes: number;
  residentEmbeddingBytes: number;
  maximumLayerWeightBytes: number;
  workspaceBytesAtMaximumContext: number;
  estimatedPeakBytes: number;
}

export interface Gpt2CpuTopToken {
  id: number;
  text: string;
  logit: number;
  probability: number;
}

export interface Gpt2CpuPrediction {
  tokenIds: number[];
  logits: Float32Array;
  topTokens: Gpt2CpuTopToken[];
}

export interface Gpt2CpuComparison {
  tokenIds: number[];
  baseline: Gpt2CpuTopToken[];
  modified: Gpt2CpuTopToken[];
  baselineTopTokenId: number;
  modifiedTopTokenId: number;
  maxAbsoluteLogitDifference: number;
  elapsedMs: number;
  intervention: { kind: "residual-scale"; layer: number; scale: number };
  limitations: string[];
}

export interface Gpt2CpuProgress {
  onProgress?: (completedSteps: number, totalSteps: number, phase: string) => void;
  signal?: AbortSignal;
}

interface ParsedTokenizerJson {
  model?: {
    type?: unknown;
    vocab?: unknown;
    merges?: unknown;
  };
  added_tokens?: unknown;
  pre_tokenizer?: unknown;
  normalizer?: unknown;
}

interface SpecialToken {
  content: string;
  id: number;
}

interface Gpt2LayerRefs {
  ln1Weight: Gpt2CpuTensorRef;
  ln1Bias: Gpt2CpuTensorRef;
  qkvWeight: Gpt2CpuTensorRef;
  qkvBias: Gpt2CpuTensorRef;
  attentionProjectionWeight: Gpt2CpuTensorRef;
  attentionProjectionBias: Gpt2CpuTensorRef;
  ln2Weight: Gpt2CpuTensorRef;
  ln2Bias: Gpt2CpuTensorRef;
  mlpInputWeight: Gpt2CpuTensorRef;
  mlpInputBias: Gpt2CpuTensorRef;
  mlpOutputWeight: Gpt2CpuTensorRef;
  mlpOutputBias: Gpt2CpuTensorRef;
}

interface Gpt2LayerWeights {
  ln1Weight: Float32Array;
  ln1Bias: Float32Array;
  qkvWeight: Float32Array;
  qkvBias: Float32Array;
  attentionProjectionWeight: Float32Array;
  attentionProjectionBias: Float32Array;
  ln2Weight: Float32Array;
  ln2Bias: Float32Array;
  mlpInputWeight: Float32Array;
  mlpInputBias: Float32Array;
  mlpOutputWeight: Float32Array;
  mlpOutputBias: Float32Array;
}

interface Gpt2BaseWeights {
  tokenEmbedding: Float32Array;
  positionEmbedding: Float32Array;
  finalNormWeight: Float32Array;
  finalNormBias: Float32Array;
}

function invalid(message: string): never {
  throw new AlterBrowserError("MODEL_ARCHITECTURE_UNSUPPORTED", message);
}

function parsePositiveInteger(value: unknown, label: string, maximum: number): number {
  if (!Number.isSafeInteger(value) || Number(value) <= 0 || Number(value) > maximum) {
    invalid(`GPT-2 config field ${label} must be a positive integer no greater than ${maximum}.`);
  }
  return Number(value);
}

function decodeUtf8(bytes: ArrayBuffer, label: string): string {
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch (cause) {
    throw new AlterBrowserError("MODEL_INVALID", `${label} is not valid UTF-8.`, { cause });
  }
}

function parseJson(bytes: ArrayBuffer, label: string): unknown {
  try {
    return parseJsonRejectingDuplicateKeys(decodeUtf8(bytes, label));
  } catch (cause) {
    if (cause instanceof AlterBrowserError) throw cause;
    throw new AlterBrowserError("MODEL_INVALID", `${label} must be valid JSON.`, { cause });
  }
}

function makeByteAlphabet(): { byteToCharacter: string[]; characterToByte: Map<string, number> } {
  const visible = [
    ...Array.from({ length: 94 }, (_, index) => index + 33),
    ...Array.from({ length: 12 }, (_, index) => index + 161),
    ...Array.from({ length: 82 }, (_, index) => index + 174),
  ];
  const visibleSet = new Set(visible);
  const codePoints = Array.from({ length: 256 }, () => 0);
  for (const value of visible) codePoints[value] = value;
  let added = 0;
  for (let value = 0; value < 256; value += 1) {
    if (!visibleSet.has(value)) codePoints[value] = 256 + added++;
  }
  const byteToCharacter = Array.from({ length: 256 }, (_, value) => String.fromCodePoint(codePoints[value]!));
  const characterToByte = new Map(byteToCharacter.map((character, value) => [character, value]));
  return { byteToCharacter, characterToByte };
}

const BYTE_ALPHABET = makeByteAlphabet();
const TEXT_ENCODER = new TextEncoder();
const UTF8_DECODER = new TextDecoder("utf-8", { fatal: false });

function parseMerges(raw: unknown): string[] {
  if (!Array.isArray(raw)) invalid("The selected tokenizer.json does not contain a GPT-2 BPE merge list.");
  const result: string[] = [];
  for (const item of raw) {
    let pair: string | undefined;
    if (typeof item === "string") pair = item;
    else if (Array.isArray(item) && item.length === 2 && item.every((entry) => typeof entry === "string")) pair = `${item[0]} ${item[1]}`;
    if (!pair || pair.length === 0 || pair.trim() !== pair || pair.split(" ").length !== 2) {
      invalid("The selected tokenizer.json has a malformed GPT-2 BPE merge entry.");
    }
    result.push(pair);
  }
  return result;
}

function parseTokenizerJson(value: unknown): Gpt2CpuTokenizer {
  if (!value || typeof value !== "object" || Array.isArray(value)) invalid("tokenizer.json must contain a JSON object.");
  const tokenizer = value as ParsedTokenizerJson;
  if (tokenizer.normalizer !== undefined && tokenizer.normalizer !== null) {
    invalid("Only the standard GPT-2 tokenizer without a text normalizer is supported in the browser.");
  }
  if (!tokenizer.model || typeof tokenizer.model !== "object"
    || (tokenizer.model.type !== undefined && tokenizer.model.type !== "BPE")) {
    invalid("Only the GPT-2 ByteLevel BPE tokenizer format is supported in the browser.");
  }
  if (!tokenizer.pre_tokenizer || typeof tokenizer.pre_tokenizer !== "object" || (tokenizer.pre_tokenizer as Record<string, unknown>).type !== "ByteLevel") {
    invalid("The selected tokenizer.json does not use the GPT-2 ByteLevel pre-tokenizer.");
  }
  const preTokenizer = tokenizer.pre_tokenizer as Record<string, unknown>;
  if (preTokenizer.add_prefix_space === true || preTokenizer.use_regex === false) {
    invalid("Only the standard GPT-2 ByteLevel pre-tokenizer settings are supported in the browser.");
  }
  const rawVocab = tokenizer.model.vocab;
  if (!rawVocab || typeof rawVocab !== "object" || Array.isArray(rawVocab)) invalid("The selected tokenizer.json has no GPT-2 BPE vocabulary.");
  const vocab = new Map<string, number>();
  const reverse = new Map<number, string>();
  for (const [piece, rawId] of Object.entries(rawVocab as Record<string, unknown>)) {
    if (!piece || !Number.isSafeInteger(rawId) || Number(rawId) < 0 || Number(rawId) > 1_000_000 || reverse.has(Number(rawId))) {
      invalid("The selected tokenizer.json has a malformed or duplicate vocabulary ID.");
    }
    vocab.set(piece, Number(rawId));
    reverse.set(Number(rawId), piece);
  }
  for (let id = 0; id < vocab.size; id += 1) if (!reverse.has(id)) invalid("The selected GPT-2 tokenizer vocabulary IDs must be contiguous from zero.");
  if (vocab.size < 256) invalid("The selected tokenizer.json is missing the byte-level vocabulary entries.");

  const ranks = new Map<string, number>();
  for (const [index, pair] of parseMerges(tokenizer.model.merges).entries()) {
    if (ranks.has(pair)) invalid("The selected tokenizer.json repeats a GPT-2 BPE merge entry.");
    ranks.set(pair, index);
  }

  const specials: SpecialToken[] = [];
  if (Array.isArray(tokenizer.added_tokens)) {
    for (const token of tokenizer.added_tokens) {
      if (!token || typeof token !== "object" || Array.isArray(token)) continue;
      const item = token as Record<string, unknown>;
      if (item.special === true && typeof item.content === "string" && Number.isSafeInteger(item.id) && Number(item.id) >= 0) {
        specials.push({ content: item.content, id: Number(item.id) });
      }
    }
  }
  specials.sort((left, right) => right.content.length - left.content.length);
  const specialById = new Map(specials.map((special) => [special.id, special.content]));

  function applyBpe(piece: string): string[] {
    const byteValues = TEXT_ENCODER.encode(piece);
    let symbols = Array.from(byteValues, (value) => BYTE_ALPHABET.byteToCharacter[value]!);
    while (symbols.length > 1) {
      let bestRank = Number.POSITIVE_INFINITY;
      let bestIndex = -1;
      for (let index = 0; index < symbols.length - 1; index += 1) {
        const rank = ranks.get(`${symbols[index]} ${symbols[index + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIndex = index;
        }
      }
      if (bestIndex < 0) break;
      symbols.splice(bestIndex, 2, symbols[bestIndex]! + symbols[bestIndex + 1]!);
    }
    return symbols;
  }

  function encodePlain(text: string): number[] {
    const ids: number[] = [];
    GPT2_PRETOKEN_PATTERN.lastIndex = 0;
    const pieces = text.match(GPT2_PRETOKEN_PATTERN) ?? [];
    for (const piece of pieces) {
      for (const token of applyBpe(piece)) {
        const id = vocab.get(token);
        if (id === undefined) invalid("The GPT-2 tokenizer produced a token absent from tokenizer.json.");
        ids.push(id);
      }
    }
    return ids;
  }

  function encode(text: string): number[] {
    if (typeof text !== "string" || text.length > GPT2_MAX_PROMPT_CHARS) invalid(`Prompt text must be a string of at most ${GPT2_MAX_PROMPT_CHARS} characters.`);
    if (specials.length === 0) return encodePlain(text);
    const ids: number[] = [];
    let cursor = 0;
    while (cursor < text.length) {
      let nextSpecial: { start: number; token: SpecialToken } | null = null;
      for (const token of specials) {
        const start = text.indexOf(token.content, cursor);
        if (start >= 0 && (!nextSpecial || start < nextSpecial.start || (start === nextSpecial.start && token.content.length > nextSpecial.token.content.length))) {
          nextSpecial = { start, token };
        }
      }
      if (!nextSpecial) {
        ids.push(...encodePlain(text.slice(cursor)));
        break;
      }
      if (nextSpecial.start > cursor) ids.push(...encodePlain(text.slice(cursor, nextSpecial.start)));
      ids.push(nextSpecial.token.id);
      cursor = nextSpecial.start + nextSpecial.token.content.length;
    }
    return ids;
  }

  function decode(tokenIds: readonly number[]): string {
    const bytes: number[] = [];
    let pending: string[] = [];
    const flushPending = () => {
      for (const character of pending) {
        const byte = BYTE_ALPHABET.characterToByte.get(character);
        if (byte === undefined) bytes.push(...TEXT_ENCODER.encode(character));
        else bytes.push(byte);
      }
      pending = [];
    };
    const segments: string[] = [];
    for (const tokenId of tokenIds) {
      const special = specialById.get(tokenId);
      if (special !== undefined) {
        flushPending();
        segments.push(UTF8_DECODER.decode(Uint8Array.from(bytes)));
        bytes.length = 0;
        segments.push(special);
      } else {
        const piece = reverse.get(tokenId);
        if (piece === undefined) invalid(`Token ID ${tokenId} is not present in the selected GPT-2 tokenizer.`);
        pending.push(...Array.from(piece));
      }
    }
    flushPending();
    segments.push(UTF8_DECODER.decode(Uint8Array.from(bytes)));
    return segments.join("");
  }

  return { encode, decode, tokenText: (tokenId) => decode([tokenId]), vocabularySize: vocab.size };
}

export async function parseGpt2Tokenizer(file: Blob): Promise<Gpt2CpuTokenizer> {
  const maximumTokenizerBytes = 4 * 1024 * 1024;
  if (!Number.isSafeInteger(file.size) || file.size <= 0 || file.size > maximumTokenizerBytes) {
    invalid(`tokenizer.json must be between 1 byte and ${maximumTokenizerBytes} bytes.`);
  }
  return parseTokenizerJson(parseJson(await file.arrayBuffer(), "tokenizer.json"));
}

function validateConfiguration(configuration: Record<string, unknown>, tokenizer: Gpt2CpuTokenizer): Gpt2CpuConfiguration {
  if (configuration.model_type !== "gpt2") invalid("Browser CPU execution supports only model_type=gpt2 checkpoints.");
  const hiddenSize = parsePositiveInteger(configuration.n_embd, "n_embd", 4096);
  const layerCount = parsePositiveInteger(configuration.n_layer, "n_layer", 48);
  const attentionHeads = parsePositiveInteger(configuration.n_head, "n_head", 64);
  const vocabularySize = parsePositiveInteger(configuration.vocab_size, "vocab_size", 100_000);
  const contextLength = parsePositiveInteger(configuration.n_positions ?? configuration.n_ctx, "n_positions", 8192);
  const innerSize = parsePositiveInteger(configuration.n_inner ?? hiddenSize * 4, "n_inner", hiddenSize * 8);
  const layerNormEpsilon = typeof configuration.layer_norm_epsilon === "number" ? configuration.layer_norm_epsilon : 1e-5;
  if (hiddenSize % attentionHeads !== 0) invalid("GPT-2 hidden size must divide evenly into attention heads.");
  if (innerSize !== hiddenSize * 4) invalid("Only the standard GPT-2 four-times-width MLP is supported in the browser.");
  if (configuration.activation_function !== undefined && configuration.activation_function !== "gelu_new") {
    invalid("Only GPT-2 gelu_new activation is supported in the browser.");
  }
  if (typeof configuration.scale_attn_by_inverse_layer_idx === "boolean" && configuration.scale_attn_by_inverse_layer_idx) {
    invalid("GPT-2 inverse-layer attention scaling is not supported in the browser.");
  }
  if (configuration.scale_attn_weights === false) invalid("GPT-2 checkpoints with disabled attention score scaling are not supported in the browser.");
  if (typeof configuration.reorder_and_upcast_attn === "boolean" && configuration.reorder_and_upcast_attn) {
    invalid("GPT-2 upcast attention is not supported in the browser.");
  }
  if (configuration.add_cross_attention === true) invalid("GPT-2 cross-attention checkpoints are not supported in the browser.");
  if (configuration.tie_word_embeddings === false) invalid("Only GPT-2 checkpoints tied to their token embedding table are supported in the browser.");
  if (!Number.isFinite(layerNormEpsilon) || layerNormEpsilon <= 0 || layerNormEpsilon > 1e-2) invalid("GPT-2 layer_norm_epsilon is invalid.");
  if (tokenizer.vocabularySize !== vocabularySize) invalid("GPT-2 tokenizer vocabulary size does not match config.json.");
  return { modelType: "gpt2", hiddenSize, layerCount, attentionHeads, innerSize, vocabularySize, contextLength, layerNormEpsilon };
}

function requiredShape(tensor: TensorFileDescriptor | undefined, shape: readonly number[], name: string): TensorFileDescriptor {
  if (!tensor) invalid(`The selected GPT-2 checkpoint is missing tensor ${name}.`);
  if (tensor.dtype !== "F32" || tensor.shape.length !== shape.length || tensor.shape.some((dimension, index) => dimension !== shape[index])) {
    invalid(`Tensor ${name} must be F32 with shape [${shape.join(", ")}].`);
  }
  return tensor;
}

function tensorReferences(files: readonly Gpt2CpuFile[]): Map<string, Gpt2CpuTensorRef> {
  const byName = new Map<string, Gpt2CpuTensorRef>();
  for (const { file, parsed } of files) {
    if (parsed.fileBytes !== file.size || parsed.fileName !== (file.name ?? parsed.fileName)) invalid(`${file.name ?? "A model file"} changed after its Safetensors header was inspected.`);
    for (const descriptor of parsed.tensors) {
      if (byName.has(descriptor.name)) invalid(`Tensor ${descriptor.name} appears in more than one selected shard.`);
      byName.set(descriptor.name, { file, descriptor });
    }
  }
  return byName;
}

export async function describeGpt2CpuModel(
  files: readonly Gpt2CpuFile[],
  configuration: Record<string, unknown>,
  tokenizerFile: Blob,
  additionalSelectedBytes = 0,
  profile: BrowserResourceProfile = conservativeBrowserProfile,
): Promise<Gpt2CpuSelection> {
  if (files.length === 0) invalid("Select at least one GPT-2 Safetensors shard.");
  const selectedFileBytes = files.reduce((sum, item) => sum + item.file.size, 0) + additionalSelectedBytes + tokenizerFile.size;
  if (!Number.isSafeInteger(selectedFileBytes) || selectedFileBytes > MAX_MODEL_BYTES) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `Combined GPT-2 files exceed the ${MAX_MODEL_BYTES}-byte browser selection limit.`);
  }
  const tokenizer = await parseGpt2Tokenizer(tokenizerFile);
  const spec = validateConfiguration(configuration, tokenizer);
  const allTensors = tensorReferences(files);
  const bareWte = allTensors.has("wte.weight");
  const prefixedWte = allTensors.has("transformer.wte.weight");
  if (bareWte === prefixedWte) invalid("The checkpoint must use one consistent GPT-2 tensor-name prefix.");
  const tensorPrefix = prefixedWte ? "transformer." : "";
  const get = (suffix: string, shape: readonly number[]): Gpt2CpuTensorRef => {
    const name = `${tensorPrefix}${suffix}`;
    const reference = allTensors.get(name);
    requiredShape(reference?.descriptor, shape, name);
    return reference!;
  };
  const hidden = spec.hiddenSize;
  const inner = spec.innerSize;
  get("wte.weight", [spec.vocabularySize, hidden]);
  get("wpe.weight", [spec.contextLength, hidden]);
  get("ln_f.weight", [hidden]);
  get("ln_f.bias", [hidden]);
  let requiredWeightBytes = 0;
  for (const suffix of ["wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias"]) {
    const bytes = get(suffix, suffix === "wte.weight" ? [spec.vocabularySize, hidden] : suffix === "wpe.weight" ? [spec.contextLength, hidden] : [hidden]).descriptor.byteLength;
    requiredWeightBytes += bytes;
  }
  const layerRefs: Gpt2LayerRefs[] = [];
  for (let layer = 0; layer < spec.layerCount; layer += 1) {
    const base = `h.${layer}.`;
    const refs: Gpt2LayerRefs = {
      ln1Weight: get(`${base}ln_1.weight`, [hidden]),
      ln1Bias: get(`${base}ln_1.bias`, [hidden]),
      qkvWeight: get(`${base}attn.c_attn.weight`, [hidden, hidden * 3]),
      qkvBias: get(`${base}attn.c_attn.bias`, [hidden * 3]),
      attentionProjectionWeight: get(`${base}attn.c_proj.weight`, [hidden, hidden]),
      attentionProjectionBias: get(`${base}attn.c_proj.bias`, [hidden]),
      ln2Weight: get(`${base}ln_2.weight`, [hidden]),
      ln2Bias: get(`${base}ln_2.bias`, [hidden]),
      mlpInputWeight: get(`${base}mlp.c_fc.weight`, [hidden, inner]),
      mlpInputBias: get(`${base}mlp.c_fc.bias`, [inner]),
      mlpOutputWeight: get(`${base}mlp.c_proj.weight`, [inner, hidden]),
      mlpOutputBias: get(`${base}mlp.c_proj.bias`, [hidden]),
    };
    layerRefs.push(refs);
    for (const reference of Object.values(refs)) {
      requiredWeightBytes += reference.descriptor.byteLength;
    }
  }
  if (requiredWeightBytes > profile.maxCpuBytes) invalid("The required GPT-2 tensors exceed the browser CPU memory budget.");

  const wte = get("wte.weight", [spec.vocabularySize, hidden]).descriptor.byteLength;
  const wpe = get("wpe.weight", [spec.contextLength, hidden]).descriptor.byteLength;
  const finalNorm = get("ln_f.weight", [hidden]).descriptor.byteLength + get("ln_f.bias", [hidden]).descriptor.byteLength;
  const residentEmbeddingBytes = wte + wpe + finalNorm;
  const maximumLayerWeightBytes = layerRefs.reduce((maximum, refs) => Math.max(maximum, Object.values(refs).reduce((sum, reference) => sum + reference.descriptor.byteLength, 0)), 0);
  const context = Math.min(GPT2_BROWSER_MAX_CONTEXT_TOKENS, spec.contextLength);
  const workspaceBytesAtMaximumContext = (context * (hidden * 5 + hidden * 3 + inner) + spec.vocabularySize + hidden * 8 + inner * 2) * Float32Array.BYTES_PER_ELEMENT;
  const estimatedPeakBytes = selectedFileBytes + residentEmbeddingBytes + maximumLayerWeightBytes + workspaceBytesAtMaximumContext + GPT2_BUFFER_RESERVE_BYTES;
  if (!Number.isSafeInteger(estimatedPeakBytes) || estimatedPeakBytes > profile.maxCpuBytes) {
    throw new AlterBrowserError("MODEL_TOO_LARGE", `GPT-2 streamed execution needs an estimated ${estimatedPeakBytes.toLocaleString()} bytes including selected files, resident tensors, workspace, and a 64 MiB reserve; the browser CPU budget is ${profile.maxCpuBytes.toLocaleString()} bytes.`);
  }
  return {
    configuration: spec,
    tokenizer,
    tensors: allTensors,
    tensorPrefix,
    selectedFileBytes,
    requiredWeightBytes,
    residentEmbeddingBytes,
    maximumLayerWeightBytes,
    workspaceBytesAtMaximumContext,
    estimatedPeakBytes,
  };
}

async function readTensorInto(reference: Gpt2CpuTensorRef, target: Float32Array, signal?: AbortSignal): Promise<void> {
  if (!HOST_IS_LITTLE_ENDIAN) {
    throw new AlterBrowserError("OPERATION_UNSUPPORTED", "The streamed F32 browser path requires a little-endian CPU.");
  }
  if (signal?.aborted) throw signal.reason ?? new DOMException("GPT-2 inference cancelled.", "AbortError");
  if (target.byteLength !== reference.descriptor.byteLength || target.byteLength % Float32Array.BYTES_PER_ELEMENT !== 0) {
    throw new AlterBrowserError("MODEL_INVALID", `Tensor ${reference.descriptor.name} changed or has an invalid F32 byte length.`);
  }
  const source = reference.file.slice(reference.descriptor.dataStart, reference.descriptor.dataEnd);
  if (typeof source.stream !== "function") {
    throw new AlterBrowserError("OPERATION_UNSUPPORTED", "This browser cannot stream local model tensors; GPT-2 CPU execution is unavailable here.");
  }
  const reader = source.stream().getReader();
  const targetBytes = new Uint8Array(target.buffer, target.byteOffset, target.byteLength);
  let offset = 0;
  const onAbort = () => { void reader.cancel(signal?.reason).catch(() => undefined); };
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    while (true) {
      if (signal?.aborted) throw signal.reason ?? new DOMException("GPT-2 inference cancelled.", "AbortError");
      const chunk = await reader.read();
      if (chunk.done) break;
      if (offset > targetBytes.byteLength - chunk.value.byteLength) {
        throw new AlterBrowserError("MODEL_INVALID", `Tensor ${reference.descriptor.name} contains more bytes than its inspected Safetensors header.`);
      }
      targetBytes.set(chunk.value, offset);
      offset += chunk.value.byteLength;
    }
  } finally {
    signal?.removeEventListener("abort", onAbort);
    reader.releaseLock();
  }
  if (offset !== reference.descriptor.byteLength) {
    throw new AlterBrowserError("MODEL_INVALID", `Tensor ${reference.descriptor.name} contains fewer bytes than its inspected Safetensors header.`);
  }
}

function createLayerWeights(selection: Gpt2CpuSelection): Gpt2LayerWeights {
  const hidden = selection.configuration.hiddenSize;
  const inner = selection.configuration.innerSize;
  return {
    ln1Weight: new Float32Array(hidden),
    ln1Bias: new Float32Array(hidden),
    qkvWeight: new Float32Array(hidden * hidden * 3),
    qkvBias: new Float32Array(hidden * 3),
    attentionProjectionWeight: new Float32Array(hidden * hidden),
    attentionProjectionBias: new Float32Array(hidden),
    ln2Weight: new Float32Array(hidden),
    ln2Bias: new Float32Array(hidden),
    mlpInputWeight: new Float32Array(hidden * inner),
    mlpInputBias: new Float32Array(inner),
    mlpOutputWeight: new Float32Array(inner * hidden),
    mlpOutputBias: new Float32Array(hidden),
  };
}

async function loadLayer(selection: Gpt2CpuSelection, layer: number, target: Gpt2LayerWeights, signal?: AbortSignal): Promise<void> {
  const get = (suffix: string) => {
    const reference = selection.tensors.get(`${selection.tensorPrefix}h.${layer}.${suffix}`);
    if (!reference) invalid(`GPT-2 layer ${layer} is missing tensor ${suffix}.`);
    return reference;
  };
  await readTensorInto(get("ln_1.weight"), target.ln1Weight, signal);
  await readTensorInto(get("ln_1.bias"), target.ln1Bias, signal);
  await readTensorInto(get("attn.c_attn.weight"), target.qkvWeight, signal);
  await readTensorInto(get("attn.c_attn.bias"), target.qkvBias, signal);
  await readTensorInto(get("attn.c_proj.weight"), target.attentionProjectionWeight, signal);
  await readTensorInto(get("attn.c_proj.bias"), target.attentionProjectionBias, signal);
  await readTensorInto(get("ln_2.weight"), target.ln2Weight, signal);
  await readTensorInto(get("ln_2.bias"), target.ln2Bias, signal);
  await readTensorInto(get("mlp.c_fc.weight"), target.mlpInputWeight, signal);
  await readTensorInto(get("mlp.c_fc.bias"), target.mlpInputBias, signal);
  await readTensorInto(get("mlp.c_proj.weight"), target.mlpOutputWeight, signal);
  await readTensorInto(get("mlp.c_proj.bias"), target.mlpOutputBias, signal);
}

async function loadBaseWeights(selection: Gpt2CpuSelection, signal?: AbortSignal): Promise<Gpt2BaseWeights> {
  const get = (suffix: string) => {
    const reference = selection.tensors.get(`${selection.tensorPrefix}${suffix}`);
    if (!reference) invalid(`GPT-2 checkpoint is missing tensor ${suffix}.`);
    return reference;
  };
  const { hiddenSize, vocabularySize, contextLength } = selection.configuration;
  const weights: Gpt2BaseWeights = {
    tokenEmbedding: new Float32Array(vocabularySize * hiddenSize),
    positionEmbedding: new Float32Array(contextLength * hiddenSize),
    finalNormWeight: new Float32Array(hiddenSize),
    finalNormBias: new Float32Array(hiddenSize),
  };
  await readTensorInto(get("wte.weight"), weights.tokenEmbedding, signal);
  await readTensorInto(get("wpe.weight"), weights.positionEmbedding, signal);
  await readTensorInto(get("ln_f.weight"), weights.finalNormWeight, signal);
  await readTensorInto(get("ln_f.bias"), weights.finalNormBias, signal);
  return weights;
}

function layerNorm(input: Float32Array, output: Float32Array, weight: Float32Array, bias: Float32Array, rows: number, width: number, epsilon: number): void {
  for (let row = 0; row < rows; row += 1) {
    const base = row * width;
    let mean = 0;
    for (let column = 0; column < width; column += 1) mean += input[base + column]!;
    mean /= width;
    let variance = 0;
    for (let column = 0; column < width; column += 1) {
      const centered = input[base + column]! - mean;
      variance += centered * centered;
    }
    const inverseStd = 1 / Math.sqrt(variance / width + epsilon);
    for (let column = 0; column < width; column += 1) {
      output[base + column] = ((input[base + column]! - mean) * inverseStd) * weight[column]! + bias[column]!;
    }
  }
}

async function dense(input: Float32Array, output: Float32Array, weight: Float32Array, bias: Float32Array, rows: number, inputWidth: number, outputWidth: number, signal?: AbortSignal): Promise<void> {
  for (let row = 0; row < rows; row += 1) {
    throwIfAborted(signal);
    const inputBase = row * inputWidth;
    const outputBase = row * outputWidth;
    for (let column = 0; column < outputWidth; column += 1) output[outputBase + column] = bias[column]!;
    for (let inputIndex = 0; inputIndex < inputWidth; inputIndex += 1) {
      const value = input[inputBase + inputIndex]!;
      const weightBase = inputIndex * outputWidth;
      for (let outputIndex = 0; outputIndex < outputWidth; outputIndex += 1) {
        output[outputBase + outputIndex] = output[outputBase + outputIndex]! + value * weight[weightBase + outputIndex]!;
      }
    }
    if ((row & 7) === 7 && row + 1 < rows) await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
}

async function causalAttention(qkv: Float32Array, output: Float32Array, sequence: number, hidden: number, heads: number, signal?: AbortSignal): Promise<void> {
  const headWidth = hidden / heads;
  const scale = 1 / Math.sqrt(headWidth);
  const scores = new Float64Array(sequence);
  const qWidth = hidden * 3;
  for (let position = 0; position < sequence; position += 1) {
    throwIfAborted(signal);
    for (let head = 0; head < heads; head += 1) {
      const queryStart = position * qWidth + head * headWidth;
      let maximum = Number.NEGATIVE_INFINITY;
      for (let keyPosition = 0; keyPosition <= position; keyPosition += 1) {
        const keyStart = keyPosition * qWidth + hidden + head * headWidth;
        let score = 0;
        for (let dimension = 0; dimension < headWidth; dimension += 1) score += qkv[queryStart + dimension]! * qkv[keyStart + dimension]!;
        score *= scale;
        scores[keyPosition] = score;
        maximum = Math.max(maximum, score);
      }
      let denominator = 0;
      for (let keyPosition = 0; keyPosition <= position; keyPosition += 1) {
        const probability = Math.exp(scores[keyPosition]! - maximum);
        scores[keyPosition] = probability;
        denominator += probability;
      }
      const outputBase = position * hidden + head * headWidth;
      for (let dimension = 0; dimension < headWidth; dimension += 1) {
        let value = 0;
        for (let keyPosition = 0; keyPosition <= position; keyPosition += 1) {
          const valueStart = keyPosition * qWidth + hidden * 2 + head * headWidth;
          value += (scores[keyPosition]! / denominator) * qkv[valueStart + dimension]!;
        }
        output[outputBase + dimension] = value;
      }
    }
    if ((position & 7) === 7 && position + 1 < sequence) await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
}

function geluNew(value: number): number {
  const cubic = value * value * value;
  return 0.5 * value * (1 + Math.tanh(0.7978845608028654 * (value + 0.044715 * cubic)));
}

function topTokens(logits: Float32Array, tokenizer: Gpt2CpuTokenizer, count = GPT2_TOP_K): Gpt2CpuTopToken[] {
  const maximum = logits.reduce((current, value) => Math.max(current, value), Number.NEGATIVE_INFINITY);
  let denominator = 0;
  for (const value of logits) denominator += Math.exp(value - maximum);
  const top: Array<{ id: number; logit: number }> = [];
  for (let id = 0; id < logits.length; id += 1) {
    const logit = logits[id]!;
    if (top.length < count || logit > top[top.length - 1]!.logit) {
      top.push({ id, logit });
      top.sort((left, right) => right.logit - left.logit || left.id - right.id);
      if (top.length > count) top.pop();
    }
  }
  return top.map(({ id, logit }) => ({ id, text: tokenizer.tokenText(id), logit, probability: Math.exp(logit - maximum) / denominator }));
}

function monotonicNow(): number {
  return globalThis.performance?.now() ?? Date.now();
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw signal.reason ?? new DOMException("GPT-2 inference cancelled.", "AbortError");
}

function assertContext(selection: Gpt2CpuSelection, tokenIds: readonly number[]): void {
  if (tokenIds.length === 0) invalid("Enter a prompt that produces at least one GPT-2 token.");
  if (tokenIds.length > GPT2_BROWSER_MAX_CONTEXT_TOKENS || tokenIds.length > selection.configuration.contextLength) {
    invalid(`This CPU path accepts at most ${Math.min(GPT2_BROWSER_MAX_CONTEXT_TOKENS, selection.configuration.contextLength)} prompt tokens.`);
  }
}

async function predictWithBaseWeights(
  selection: Gpt2CpuSelection,
  base: Gpt2BaseWeights,
  tokenIds: readonly number[],
  intervention: { layer: number; scale: number } | undefined,
  layerWeights: Gpt2LayerWeights,
  options: Gpt2CpuProgress,
  stepOffset: number,
  totalSteps: number,
): Promise<Gpt2CpuPrediction> {
  const { hiddenSize: hidden, layerCount, attentionHeads: heads, innerSize: inner, layerNormEpsilon: epsilon } = selection.configuration;
  const sequence = tokenIds.length;
  const x = new Float32Array(sequence * hidden);
  for (let position = 0; position < sequence; position += 1) {
    const tokenId = tokenIds[position]!;
    if (!Number.isSafeInteger(tokenId) || tokenId < 0 || tokenId >= selection.configuration.vocabularySize) invalid(`Prompt token ID ${tokenId} is outside the selected GPT-2 vocabulary.`);
    const source = tokenId * hidden;
    const target = position * hidden;
    const positional = position * hidden;
    for (let column = 0; column < hidden; column += 1) x[target + column] = base.tokenEmbedding[source + column]! + base.positionEmbedding[positional + column]!;
  }
  const normalized = new Float32Array(sequence * hidden);
  const qkv = new Float32Array(sequence * hidden * 3);
  const attention = new Float32Array(sequence * hidden);
  const projected = new Float32Array(sequence * hidden);
  const mlp = new Float32Array(sequence * inner);
  const finalNormalized = new Float32Array(sequence * hidden);

  for (let layer = 0; layer < layerCount; layer += 1) {
    throwIfAborted(options.signal);
    await loadLayer(selection, layer, layerWeights, options.signal);
    layerNorm(x, normalized, layerWeights.ln1Weight, layerWeights.ln1Bias, sequence, hidden, epsilon);
    await dense(normalized, qkv, layerWeights.qkvWeight, layerWeights.qkvBias, sequence, hidden, hidden * 3, options.signal);
    await causalAttention(qkv, attention, sequence, hidden, heads, options.signal);
    await dense(attention, projected, layerWeights.attentionProjectionWeight, layerWeights.attentionProjectionBias, sequence, hidden, hidden, options.signal);
    for (let index = 0; index < x.length; index += 1) x[index] = x[index]! + projected[index]!;
    layerNorm(x, normalized, layerWeights.ln2Weight, layerWeights.ln2Bias, sequence, hidden, epsilon);
    await dense(normalized, mlp, layerWeights.mlpInputWeight, layerWeights.mlpInputBias, sequence, hidden, inner, options.signal);
    for (let index = 0; index < mlp.length; index += 1) mlp[index] = geluNew(mlp[index]!);
    await dense(mlp, projected, layerWeights.mlpOutputWeight, layerWeights.mlpOutputBias, sequence, inner, hidden, options.signal);
    for (let index = 0; index < x.length; index += 1) {
      const residual = x[index]! + projected[index]!;
      const row = Math.floor(index / hidden);
      x[index] = intervention?.layer === layer && row === sequence - 1 ? residual * intervention.scale : residual;
    }
    options.onProgress?.(stepOffset + layer + 1, totalSteps, `CPU forward · layer ${layer + 1} of ${layerCount}`);
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }

  layerNorm(x, finalNormalized, base.finalNormWeight, base.finalNormBias, sequence, hidden, epsilon);
  const last = (sequence - 1) * hidden;
  const logits = new Float32Array(selection.configuration.vocabularySize);
  for (let token = 0; token < selection.configuration.vocabularySize; token += 1) {
    const row = token * hidden;
    let score = 0;
    for (let column = 0; column < hidden; column += 1) score += finalNormalized[last + column]! * base.tokenEmbedding[row + column]!;
    logits[token] = score;
  }
  return { tokenIds: [...tokenIds], logits, topTokens: topTokens(logits, selection.tokenizer) };
}

export async function runGpt2CpuPrediction(
  selection: Gpt2CpuSelection,
  tokenIds: readonly number[],
  options: Gpt2CpuProgress = {},
): Promise<Gpt2CpuPrediction> {
  assertContext(selection, tokenIds);
  const base = await loadBaseWeights(selection, options.signal);
  const layerWeights = createLayerWeights(selection);
  return predictWithBaseWeights(selection, base, tokenIds, undefined, layerWeights, options, 0, selection.configuration.layerCount);
}

export async function runGpt2CpuComparison(
  selection: Gpt2CpuSelection,
  prompt: string,
  intervention: { layer: number; scale: number },
  options: Gpt2CpuProgress = {},
): Promise<Gpt2CpuComparison> {
  if (!Number.isSafeInteger(intervention.layer) || intervention.layer < 0 || intervention.layer >= selection.configuration.layerCount) {
    invalid(`Choose a GPT-2 layer from 0 to ${selection.configuration.layerCount - 1}.`);
  }
  if (!Number.isFinite(intervention.scale) || intervention.scale < 0 || intervention.scale > 2) {
    invalid("Residual scale must be between 0 and 2.");
  }
  const tokenIds = selection.tokenizer.encode(prompt);
  assertContext(selection, tokenIds);
  const started = monotonicNow();
  const base = await loadBaseWeights(selection, options.signal);
  const layerWeights = createLayerWeights(selection);
  const totalSteps = selection.configuration.layerCount * 2;
  const baseline = await predictWithBaseWeights(selection, base, tokenIds, undefined, layerWeights, options, 0, totalSteps);
  throwIfAborted(options.signal);
  const modified = await predictWithBaseWeights(selection, base, tokenIds, intervention, layerWeights, options, selection.configuration.layerCount, totalSteps);
  let maxAbsoluteLogitDifference = 0;
  for (let index = 0; index < baseline.logits.length; index += 1) {
    maxAbsoluteLogitDifference = Math.max(maxAbsoluteLogitDifference, Math.abs(baseline.logits[index]! - modified.logits[index]!));
  }
  return {
    tokenIds,
    baseline: baseline.topTokens,
    modified: modified.topTokens,
    baselineTopTokenId: baseline.topTokens[0]!.id,
    modifiedTopTokenId: modified.topTokens[0]!.id,
    maxAbsoluteLogitDifference,
    elapsedMs: monotonicNow() - started,
    intervention: { kind: "residual-scale", ...intervention },
    limitations: [
      "CPU-only GPT-2 inference; no GPU memory is allocated.",
      `Each run is limited to ${GPT2_BROWSER_MAX_CONTEXT_TOKENS} prompt tokens, two forwards, and the browser CPU budget.`,
      "A one-prompt residual-scale comparison is exploratory and is not an optimization result or a held-out evaluation.",
    ],
  };
}

export async function runGpt2CpuLogits(
  selection: Gpt2CpuSelection,
  tokenIds: readonly number[],
  options: Gpt2CpuProgress = {},
): Promise<Float32Array> {
  return (await runGpt2CpuPrediction(selection, tokenIds, options)).logits;
}

export function estimatedGpt2WorkspaceBytes(contextTokens: number, configuration: Gpt2CpuConfiguration): number {
  const { hiddenSize: hidden, innerSize: inner, vocabularySize } = configuration;
  return (contextTokens * (hidden * 5 + hidden * 3 + inner) + vocabularySize + hidden * 8 + inner * 2) * Float32Array.BYTES_PER_ELEMENT;
}
