import { ALTER_SCHEMA_VERSION } from "./types.js";

export const MODEL_SPEC_SCHEMA_VERSION = ALTER_SCHEMA_VERSION;

export const CANONICAL_HOOK_NAMES = [
  "embed",
  "resid_pre",
  "attn_in",
  "attn_out",
  "attn_pattern",
  "mlp_in",
  "mlp_out",
  "resid_post",
  "ln_final",
  "logits",
] as const;

export type CanonicalHookName = (typeof CANONICAL_HOOK_NAMES)[number];
export type HookAxis = "batch" | "sequence" | "hidden_size" | "attention_heads" | "query_sequence" | "key_sequence" | "vocab_size";
export type HookScope = "model" | "layer";

export interface CanonicalHookDefinition {
  name: CanonicalHookName;
  scope: HookScope;
  stage: string;
  shape: HookAxis[];
  description: string;
}

export interface CanonicalHookManifest {
  schemaVersion: typeof MODEL_SPEC_SCHEMA_VERSION;
  hooks: CanonicalHookDefinition[];
}

export const CANONICAL_HOOKS: readonly CanonicalHookDefinition[] = [
  { name: "embed", scope: "model", stage: "at the input to the first transformer layer; positional information may be combined with the token embedding or encoded in attention", shape: ["batch", "sequence", "hidden_size"], description: "Embedding stream entering the first transformer layer." },
  { name: "resid_pre", scope: "layer", stage: "at the start of a transformer layer, before its attention branch", shape: ["batch", "sequence", "hidden_size"], description: "Residual stream entering a layer." },
  { name: "attn_in", scope: "layer", stage: "after the layer's attention input normalization and before Q/K/V projections", shape: ["batch", "sequence", "hidden_size"], description: "Normalized input to the attention projections." },
  { name: "attn_out", scope: "layer", stage: "after attention aggregation and output projection, before residual addition", shape: ["batch", "sequence", "hidden_size"], description: "Attention branch output in residual-stream width." },
  { name: "attn_pattern", scope: "layer", stage: "after attention scores are normalized, before value aggregation", shape: ["batch", "attention_heads", "query_sequence", "key_sequence"], description: "Per-head attention probabilities." },
  { name: "mlp_in", scope: "layer", stage: "after the layer's MLP input normalization and before its input projection", shape: ["batch", "sequence", "hidden_size"], description: "Normalized input to the MLP branch." },
  { name: "mlp_out", scope: "layer", stage: "after the MLP output projection, before residual addition", shape: ["batch", "sequence", "hidden_size"], description: "MLP branch output in residual-stream width." },
  { name: "resid_post", scope: "layer", stage: "after all residual additions in a transformer layer", shape: ["batch", "sequence", "hidden_size"], description: "Residual stream leaving a layer." },
  { name: "ln_final", scope: "model", stage: "after the final normalization and before the output projection", shape: ["batch", "sequence", "hidden_size"], description: "Final normalized hidden state." },
  { name: "logits", scope: "model", stage: "after the output projection", shape: ["batch", "sequence", "vocab_size"], description: "Unnormalized vocabulary scores." },
];

export type ModelFamilyId = string;
export type DTypeGroup = "default" | "embeddings" | "attention" | "mlp" | "output" | "kvCache";

export interface ModelSpec {
  schemaVersion: typeof MODEL_SPEC_SCHEMA_VERSION;
  familyId: ModelFamilyId;
  /** Original config.json model_type, when supplied. */
  modelType: string | null;
  numLayers: number | null;
  hiddenSize: number | null;
  numAttentionHeads: number | null;
  numKvHeads: number | null;
  headDim: number | null;
  intermediateSize: number | null;
  vocabSize: number | null;
  maxPositionEmbeddings: number | null;
  tensorDTypes: Record<DTypeGroup, string | null>;
  tiedEmbeddings: boolean | null;
  numExperts: number | null;
  expertsPerToken: number | null;
  configSha256: string;
}

export type Confidence = "exact" | "estimate" | "unknown";
export type SupportStatus = "supported" | "not-yet-supported" | "unknown";

export interface ModelFileDigest {
  name: string;
  scope: "config" | "header" | "full";
  sha256: string;
}

export interface ModelReport {
  schemaVersion: typeof MODEL_SPEC_SCHEMA_VERSION;
  spec: ModelSpec;
  /** Layer count copied from validated source configuration, or null when absent. */
  layerCount: number | null;
  /** Attention dimensions copied from validated source configuration, or null when absent. */
  attentionLayout: {
    queryHeads: number | null;
    kvHeads: number | null;
    headDim: number | null;
  };
  parameterCount: number | null;
  parameterCountConfidence: Confidence;
  tensorCount: number;
  bytesByDType: Record<string, number>;
  tensorBytes: number | null;
  tensorBytesConfidence: Confidence;
  files: ModelFileDigest[];
  supportStatus: SupportStatus;
  warnings: string[];
}

export interface ModelTensorStorage {
  name: string;
  shape: number[];
  dtype: string;
  /** Exact storage length from a validated tensor header, when available. */
  byteLength?: number;
  /** Explicit adapter-declared alias for a tied parameter. */
  tiedTo?: string;
}

export interface HookRequest {
  name: CanonicalHookName;
  /** Number of layers captured. Omit for the model's full layer count. */
  layerCount?: number;
}

export interface MemoryEstimateInput {
  spec: ModelSpec;
  tensors: ModelTensorStorage[];
  contextLength: number;
  batchSize?: number;
  kvCacheDType?: string;
  activationDType?: string;
  hooks?: HookRequest[];
  overheadMultiplier?: number;
}

export interface MemoryTermEstimate {
  bytes: number | null;
  confidence: Confidence;
  assumptions: string[];
}

export interface MemoryEstimate {
  schemaVersion: typeof MODEL_SPEC_SCHEMA_VERSION;
  weights: MemoryTermEstimate;
  kvCache: MemoryTermEstimate;
  activations: MemoryTermEstimate;
  hooks: MemoryTermEstimate;
  overhead: MemoryTermEstimate;
  overheadMultiplier: number;
  totalBytes: number | null;
  assumptions: string[];
  unknownTerms: string[];
}

const MODEL_SPEC_KEYS = [
  "schemaVersion", "familyId", "modelType", "numLayers", "hiddenSize", "numAttentionHeads", "numKvHeads", "headDim",
  "intermediateSize", "vocabSize", "maxPositionEmbeddings", "tensorDTypes", "tiedEmbeddings", "numExperts", "expertsPerToken", "configSha256",
] as const;
const DTYPE_GROUPS: readonly DTypeGroup[] = ["default", "embeddings", "attention", "mlp", "output", "kvCache"];
const HEX_SHA256 = /^[a-f0-9]{64}$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isPositiveIntegerOrNull(value: unknown): value is number | null {
  return value === null || (Number.isSafeInteger(value) && Number(value) > 0);
}

export function validateModelSpec(value: unknown): asserts value is ModelSpec {
  if (!isRecord(value)) throw new TypeError("ModelSpec must be a JSON object.");
  const allowed = new Set<string>(MODEL_SPEC_KEYS);
  if (Object.keys(value).some((key) => !allowed.has(key)) || MODEL_SPEC_KEYS.some((key) => !(key in value))) {
    throw new TypeError("ModelSpec has missing or unknown fields.");
  }
  if (value.schemaVersion !== MODEL_SPEC_SCHEMA_VERSION) throw new TypeError("ModelSpec schemaVersion is not supported.");
  if (typeof value.familyId !== "string" || value.familyId.trim() === "") throw new TypeError("ModelSpec familyId must be a non-empty string.");
  if (value.modelType !== null && (typeof value.modelType !== "string" || value.modelType.trim() === "")) throw new TypeError("ModelSpec modelType must be a non-empty string or null.");
  for (const key of MODEL_SPEC_KEYS.slice(3, 11)) {
    if (!isPositiveIntegerOrNull(value[key])) throw new TypeError(`ModelSpec ${key} must be a positive safe integer or null.`);
  }
  const dtypes = value.tensorDTypes;
  if (!isRecord(dtypes) || DTYPE_GROUPS.some((group) => !(group in dtypes))
    || Object.keys(dtypes).some((key) => !DTYPE_GROUPS.includes(key as DTypeGroup))
    || DTYPE_GROUPS.some((group) => dtypes[group] !== null && (typeof dtypes[group] !== "string" || dtypes[group].trim() === ""))) {
    throw new TypeError("ModelSpec tensorDTypes must contain each supported group with a non-empty dtype or null.");
  }
  if (value.tiedEmbeddings !== null && typeof value.tiedEmbeddings !== "boolean") throw new TypeError("ModelSpec tiedEmbeddings must be boolean or null.");
  for (const key of ["numExperts", "expertsPerToken"] as const) {
    if (!isPositiveIntegerOrNull(value[key])) throw new TypeError(`ModelSpec ${key} must be a positive safe integer or null.`);
  }
  if (typeof value.configSha256 !== "string" || !HEX_SHA256.test(value.configSha256)) throw new TypeError("ModelSpec configSha256 must be a lowercase SHA-256 hex digest.");
}

const KNOWN_MODEL_TYPES = new Set(["gpt2", "gpt_neox", "pythia", "llama", "mistral", "mixtral", "qwen2", "qwen2_moe"]);
const KV_HEADS_DEFAULT_TO_QUERY = new Set(["gpt2", "gpt_neox", "pythia", "llama"]);
const KV_HEADS_FIXED_DEFAULT: Readonly<Record<string, number>> = { mistral: 8, mixtral: 8, qwen2: 32 };

function configInteger(config: Record<string, unknown>, keys: readonly string[]): number | null {
  for (const key of keys) {
    const value = config[key];
    if (Number.isSafeInteger(value) && Number(value) > 0) return Number(value);
  }
  return null;
}

function configDType(config: Record<string, unknown>): string | null {
  const value = config.torch_dtype ?? config.dtype;
  if (typeof value !== "string" || value.trim() === "") return null;
  const normalized = value.toLowerCase().replace(/^torch\./, "");
  const aliases: Record<string, string> = { float16: "F16", half: "F16", fp16: "F16", bfloat16: "BF16", bf16: "BF16", float32: "F32", fp32: "F32", float64: "F64", fp64: "F64" };
  return aliases[normalized] ?? value.toUpperCase();
}

/** Build a versioned, family-neutral profile from common Hugging Face config keys. */
export function modelSpecFromConfig(config: Record<string, unknown>, configSha256: string): ModelSpec {
  if (typeof configSha256 !== "string" || !HEX_SHA256.test(configSha256)) throw new TypeError("configSha256 must be a lowercase SHA-256 hex digest.");
  const rawType = typeof config.model_type === "string" && config.model_type.trim() ? config.model_type.trim() : null;
  const normalizedType = rawType?.toLowerCase().replace(/-/g, "_") ?? "";
  const familyId = KNOWN_MODEL_TYPES.has(normalizedType) ? normalizedType : "unknown";
  const numLayers = configInteger(config, ["num_hidden_layers", "n_layer", "num_layers", "n_layers"]);
  const hiddenSize = configInteger(config, ["hidden_size", "n_embd", "d_model"]);
  const numAttentionHeads = configInteger(config, ["num_attention_heads", "n_head", "n_heads"]);
  const kvHeadKeys = ["num_key_value_heads", "num_kv_heads", "n_head_kv"] as const;
  const configuredKvHeads = configInteger(config, kvHeadKeys);
  const hasInvalidConfiguredKvHeads = kvHeadKeys.some((key) => config[key] !== undefined && config[key] !== null) && configuredKvHeads === null;
  const candidateKvHeads = hasInvalidConfiguredKvHeads ? null : configuredKvHeads
    ?? (KV_HEADS_DEFAULT_TO_QUERY.has(normalizedType) ? numAttentionHeads : KV_HEADS_FIXED_DEFAULT[normalizedType] ?? null);
  const numKvHeads = candidateKvHeads !== null && numAttentionHeads !== null
    && (candidateKvHeads > numAttentionHeads || numAttentionHeads % candidateKvHeads !== 0)
    ? null
    : candidateKvHeads;
  const configuredHeadDim = configInteger(config, ["head_dim", "kv_channels"]);
  const headDim = configuredHeadDim ?? (hiddenSize && numAttentionHeads && hiddenSize % numAttentionHeads === 0 ? hiddenSize / numAttentionHeads : null);
  const dtype = configDType(config);
  const spec: ModelSpec = {
    schemaVersion: MODEL_SPEC_SCHEMA_VERSION,
    familyId,
    modelType: rawType,
    numLayers,
    hiddenSize,
    numAttentionHeads,
    numKvHeads,
    headDim,
    intermediateSize: configInteger(config, ["intermediate_size", "n_inner", "ffn_dim", "d_ff"]),
    vocabSize: configInteger(config, ["vocab_size"]),
    maxPositionEmbeddings: configInteger(config, ["max_position_embeddings", "n_positions", "n_ctx"]),
    tensorDTypes: { default: dtype, embeddings: null, attention: null, mlp: null, output: null, kvCache: null },
    tiedEmbeddings: typeof config.tie_word_embeddings === "boolean" ? config.tie_word_embeddings : null,
    numExperts: configInteger(config, ["num_experts", "num_local_experts", "n_experts"]),
    expertsPerToken: configInteger(config, ["experts_per_token", "num_experts_per_tok", "top_k"]),
    configSha256,
  };
  validateModelSpec(spec);
  return spec;
}

export function serializeModelSpec(spec: ModelSpec): string {
  validateModelSpec(spec);
  return JSON.stringify(spec);
}

export function deserializeModelSpec(json: string): ModelSpec {
  let value: unknown;
  try { value = JSON.parse(json) as unknown; } catch (cause) { throw new TypeError("ModelSpec JSON is invalid.", { cause }); }
  validateModelSpec(value);
  return value;
}

export function createCanonicalHookManifest(): CanonicalHookManifest {
  return { schemaVersion: MODEL_SPEC_SCHEMA_VERSION, hooks: CANONICAL_HOOKS.map((hook) => ({ ...hook, shape: [...hook.shape] })) };
}

export function serializeCanonicalHookManifest(manifest = createCanonicalHookManifest()): string {
  if (manifest.schemaVersion !== MODEL_SPEC_SCHEMA_VERSION || manifest.hooks.length !== CANONICAL_HOOKS.length
    || manifest.hooks.some((hook, index) => hook.name !== CANONICAL_HOOKS[index]?.name)) {
    throw new TypeError("Canonical hook manifest does not match the versioned hook vocabulary.");
  }
  return JSON.stringify(manifest);
}

export function deserializeCanonicalHookManifest(json: string): CanonicalHookManifest {
  let value: unknown;
  try { value = JSON.parse(json) as unknown; } catch (cause) { throw new TypeError("Hook manifest JSON is invalid.", { cause }); }
  if (!isRecord(value) || value.schemaVersion !== MODEL_SPEC_SCHEMA_VERSION || !Array.isArray(value.hooks)) {
    throw new TypeError("Canonical hook manifest is invalid.");
  }
  const expected = createCanonicalHookManifest();
  if (JSON.stringify(value) !== JSON.stringify(expected)) throw new TypeError("Canonical hook manifest differs from the versioned vocabulary.");
  return value as unknown as CanonicalHookManifest;
}
