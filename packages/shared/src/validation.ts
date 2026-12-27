import {
  ALTER_SCHEMA_VERSION,
  INTERVENTION_KINDS,
  type EngineErrorCode,
  type ActivationPatchResult,
  type DatasetExperimentResult,
  type EvaluationSpec,
  type ExperimentArtifact,
  type ExperimentResult,
  type ExperimentSpec,
  type InterventionSpec,
  type ModelManifest,
  type ResourceBudget,
  type TensorDescriptor,
} from "./types.js";

export interface ValidationIssue {
  path: string;
  message: string;
}

export interface ValidationResult<T> {
  valid: boolean;
  value?: T;
  errors: ValidationIssue[];
}

const DTYPE_BYTES: Record<TensorDescriptor["dtype"], number> = {
  F64: 8, F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, I16: 2, I8: 1,
  U64: 8, U32: 4, U16: 2, U8: 1, BOOL: 1,
};

const ERROR_CODES: readonly EngineErrorCode[] = [
  "MODEL_TOO_LARGE", "MODEL_FORMAT_UNSUPPORTED", "MODEL_ARCHITECTURE_UNSUPPORTED", "MODEL_INVALID",
  "TENSOR_INVALID", "BACKEND_UNAVAILABLE", "WEBGPU_UNAVAILABLE", "MEMORY_BUDGET_EXCEEDED",
  "GPU_DEVICE_LOST", "EXPERIMENT_TIMEOUT", "EXPERIMENT_CANCELLED", "OPERATION_UNSUPPORTED",
  "SESSION_NOT_CONNECTED", "SESSION_EXPIRED", "AUTHENTICATION_FAILED", "AUTHORIZATION_FAILED",
  "INVALID_REQUEST", "INTERNAL_ERROR",
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function add(errors: ValidationIssue[], path: string, message: string): void {
  errors.push({ path, message });
}

function propertiesAt(obj: Record<string, unknown>, path: string, errors: ValidationIssue[], allowed: readonly string[]): void {
  const allowedSet = new Set(allowed);
  for (const key of Object.keys(obj)) {
    if (!allowedSet.has(key)) add(errors, `${path}.${key}`, "is not an allowed property");
  }
}

function closeEnough(actual: number, expected: number): boolean {
  return Number.isFinite(actual) && Number.isFinite(expected)
    && Math.abs(actual - expected) <= Math.max(1e-8, 1e-6 * Math.max(Math.abs(actual), Math.abs(expected)));
}

function parseIsoDateTime(value: string): bigint | undefined {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(Z|([+-])(\d{2}):(\d{2}))$/.exec(value);
  if (!match) return undefined;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4]);
  const minute = Number(match[5]);
  const second = Number(match[6]);
  if (year < 1 || month < 1 || month > 12 || hour > 23 || minute > 59 || second > 59) return undefined;
  if (match[8] !== "Z" && (Number(match[10]) > 23 || Number(match[11]) > 59)) return undefined;
  const leapYear = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const daysInMonth = [31, leapYear ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if (day < 1 || day > daysInMonth[month - 1]) return undefined;
  const timestampWithoutFraction = Date.parse(`${match[1]}-${match[2]}-${match[3]}T${match[4]}:${match[5]}:${match[6]}${match[8]}`);
  if (!Number.isFinite(timestampWithoutFraction)) return undefined;
  const microseconds = Number((match[7] ?? "").padEnd(6, "0").slice(0, 6));
  return BigInt(timestampWithoutFraction) * 1000n + BigInt(microseconds);
}

function stringAt(obj: Record<string, unknown>, key: string, path: string, errors: ValidationIssue[], min = 1): void {
  if (typeof obj[key] !== "string" || (obj[key] as string).trim().length < min) add(errors, `${path}.${key}`, "must be a non-empty string");
}

function integerAt(obj: Record<string, unknown>, key: string, path: string, errors: ValidationIssue[], min = 0): void {
  if (!Number.isSafeInteger(obj[key]) || (obj[key] as number) < min) add(errors, `${path}.${key}`, `must be a safe integer >= ${min}`);
}

function finiteAt(obj: Record<string, unknown>, key: string, path: string, errors: ValidationIssue[], min = 0): void {
  if (typeof obj[key] !== "number" || !Number.isFinite(obj[key]) || (obj[key] as number) < min) add(errors, `${path}.${key}`, `must be a finite number >= ${min}`);
}

function finiteNumberAt(obj: Record<string, unknown>, key: string, path: string, errors: ValidationIssue[]): void {
  if (typeof obj[key] !== "number" || !Number.isFinite(obj[key])) add(errors, `${path}.${key}`, "must be a finite number");
}

function schemaVersionAt(obj: Record<string, unknown>, path: string, errors: ValidationIssue[]): void {
  if (obj.schemaVersion !== ALTER_SCHEMA_VERSION) add(errors, `${path}.schemaVersion`, `must equal ${ALTER_SCHEMA_VERSION}`);
}

function stringArrayAt(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) add(errors, path, "must be an array of strings");
}

function validateTensor(value: unknown, path: string, errors: ValidationIssue[]): value is TensorDescriptor {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return false; }
  stringAt(value, "name", path, errors);
  if (!Array.isArray(value.shape) || value.shape.some((dimension) => !Number.isSafeInteger(dimension) || dimension <= 0)) {
    add(errors, `${path}.shape`, "must contain only positive safe integers");
  }
  const dtype = value.dtype;
  if (typeof dtype !== "string" || !Object.hasOwn(DTYPE_BYTES, dtype)) add(errors, `${path}.dtype`, "is not a supported tensor dtype");
  integerAt(value, "elementCount", path, errors, 1);
  integerAt(value, "byteLength", path, errors, 1);
  if (Array.isArray(value.shape) && value.shape.every((dimension) => Number.isSafeInteger(dimension) && dimension > 0)) {
    let product = 1;
    for (const dimension of value.shape as number[]) {
      product *= dimension;
      if (!Number.isSafeInteger(product)) break;
    }
    if (!Number.isSafeInteger(product)) add(errors, `${path}.shape`, "element count overflows a safe integer");
    else if (product !== value.elementCount) add(errors, `${path}.elementCount`, "does not equal the product of shape dimensions");
    if (typeof dtype === "string" && Object.hasOwn(DTYPE_BYTES, dtype) && Number.isSafeInteger(product)) {
      const expectedBytes = product * DTYPE_BYTES[dtype as TensorDescriptor["dtype"]];
      if (!Number.isSafeInteger(expectedBytes)) add(errors, `${path}.byteLength`, "expected byte length overflows a safe integer");
      else if (value.byteLength !== expectedBytes) add(errors, `${path}.byteLength`, `must equal ${expectedBytes} for this shape and dtype`);
    }
  }
  if (value.layer !== undefined && (!Number.isSafeInteger(value.layer) || (value.layer as number) < 0)) add(errors, `${path}.layer`, "must be a non-negative safe integer");
  if (value.component !== undefined && typeof value.component !== "string") add(errors, `${path}.component`, "must be a string");
  return errors.every((issue) => !issue.path.startsWith(path));
}

function validateBudget(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  const keys = ["maxModelBytes", "maxCpuBytes", "maxGpuBytes", "maxContextTokens", "maxBatchSize", "maxCandidateComponents", "maxEvaluationExamples", "maxForwardPasses", "maxOperationMs", "maxConcurrentExperiments"];
  propertiesAt(value, path, errors, keys);
  for (const key of keys) {
    integerAt(value, key, path, errors, key === "maxGpuBytes" ? 0 : 1);
  }
}

function validateEvaluation(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, errors, ["examples", "metric", "negativeTokenId", "negativeTokenText", "seed"]);
  const metrics = ["target-token-probability", "logit-difference", "cross-entropy", "perplexity"];
  if (!metrics.includes(String(value.metric))) add(errors, `${path}.metric`, `must be one of ${metrics.join(", ")}`);
  const hasNegativeId = Object.hasOwn(value, "negativeTokenId");
  const hasNegativeText = Object.hasOwn(value, "negativeTokenText");
  if (value.metric === "logit-difference") {
    if (hasNegativeId === hasNegativeText) add(errors, path, "logit-difference requires exactly one of negativeTokenId or negativeTokenText");
    if (hasNegativeId) integerAt(value, "negativeTokenId", path, errors, 0);
    if (hasNegativeText) stringAt(value, "negativeTokenText", path, errors);
  } else if (hasNegativeId || hasNegativeText) {
    add(errors, path, "negativeTokenId and negativeTokenText are only valid for logit-difference");
  }
  if (!Array.isArray(value.examples) || value.examples.length === 0) add(errors, `${path}.examples`, "must contain at least one example");
  else value.examples.forEach((example, index) => {
    const itemPath = `${path}.examples[${index}]`;
    if (!isRecord(example)) { add(errors, itemPath, "must be an object"); return; }
    propertiesAt(example, itemPath, errors, ["inputText", "targetTokenId", "targetText"]);
    stringAt(example, "inputText", itemPath, errors, 0);
    const hasId = Object.hasOwn(example, "targetTokenId");
    const hasText = Object.hasOwn(example, "targetText");
    if (hasId === hasText) add(errors, itemPath, "must provide exactly one of targetTokenId or targetText");
    if (hasId) integerAt(example, "targetTokenId", itemPath, errors, 0);
    if (hasText) stringAt(example, "targetText", itemPath, errors);
  });
  if (value.seed !== undefined) integerAt(value, "seed", path, errors, 0);
}

export function validateEvaluationSpec(input: unknown): ValidationResult<EvaluationSpec> {
  const errors: ValidationIssue[] = [];
  validateEvaluation(input, "$", errors);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as EvaluationSpec, errors };
}

function validateInterventions(value: unknown, path: string, errors: ValidationIssue[]): void {
  const kinds = INTERVENTION_KINDS;
  if (!Array.isArray(value)) { add(errors, path, "must be an array"); return; }
  value.forEach((item, index) => {
    const itemPath = `${path}[${index}]`;
    if (!isRecord(item)) { add(errors, itemPath, "must be an object"); return; }
    if (typeof item.kind !== "string" || !kinds.includes(item.kind as (typeof kinds)[number])) add(errors, `${itemPath}.kind`, `must be one of ${kinds.join(", ")}`);
    const allowedByKind: Record<string, readonly string[]> = {
      "mlp-channel-ablation": ["kind", "layer", "neuron", "tokenPositions"],
      "attention-head-ablation": ["kind", "layer", "head", "tokenPositions"],
      "layer-contribution-ablation": ["kind", "layer", "component", "tokenPositions"],
      "activation-scaling": ["kind", "layer", "component", "scale", "tokenPositions"],
      "weight-masking": ["kind", "tensorName", "flatIndex", "maskValue"],
    };
    const allowed = allowedByKind[String(item.kind)];
    if (allowed) propertiesAt(item, itemPath, errors, allowed);
    if (item.layer !== undefined) integerAt(item, "layer", itemPath, errors, 0);
    if (item.head !== undefined) integerAt(item, "head", itemPath, errors, 0);
    if (item.neuron !== undefined) integerAt(item, "neuron", itemPath, errors, 0);
    if (item.tokenPositions !== undefined && (!Array.isArray(item.tokenPositions) || item.tokenPositions.some((n) => !Number.isSafeInteger(n) || n < 0))) add(errors, `${itemPath}.tokenPositions`, "must contain non-negative safe integers");
    if (item.scale !== undefined && (typeof item.scale !== "number" || !Number.isFinite(item.scale) || Math.abs(item.scale) > 100)) add(errors, `${itemPath}.scale`, "must be a finite number between -100 and 100");
    if (item.tensorName !== undefined) stringAt(item, "tensorName", itemPath, errors);
    if (item.kind === "weight-masking" && typeof item.tensorName === "string" && Array.from(item.tensorName).length > 512) add(errors, `${itemPath}.tensorName`, "must not exceed 512 characters");
    if (item.flatIndex !== undefined) integerAt(item, "flatIndex", itemPath, errors, 0);
    if (item.maskValue !== undefined && (typeof item.maskValue !== "number" || !Number.isFinite(item.maskValue) || Math.abs(item.maskValue) > 100)) add(errors, `${itemPath}.maskValue`, "must be a finite number between -100 and 100");
    if (item.component !== undefined && typeof item.component !== "string") add(errors, `${itemPath}.component`, "must be a string");
    if (item.kind === "attention-head-ablation" && (item.layer === undefined || item.head === undefined)) add(errors, itemPath, "attention-head-ablation requires layer and head");
    if (item.kind === "mlp-channel-ablation" && (item.layer === undefined || item.neuron === undefined)) add(errors, itemPath, "mlp-channel-ablation requires layer and neuron");
    if (item.kind === "layer-contribution-ablation" && (item.layer === undefined || !["attn", "mlp"].includes(String(item.component)))) add(errors, itemPath, "layer-contribution-ablation requires layer and component attn or mlp");
    if (item.kind === "activation-scaling" && (item.layer === undefined || !["attn", "mlp"].includes(String(item.component)) || item.scale === undefined)) add(errors, itemPath, "activation-scaling requires layer, component attn or mlp, and scale");
    if (item.kind === "weight-masking" && (item.tensorName === undefined || item.flatIndex === undefined)) add(errors, itemPath, "weight-masking requires tensorName and flatIndex");
    if (item.kind !== "weight-masking" && (item.tensorName !== undefined || item.flatIndex !== undefined || item.maskValue !== undefined)) add(errors, itemPath, "tensorName, flatIndex, and maskValue are only valid for weight-masking");
  });
}

export function validateInterventionSpecs(input: unknown): ValidationResult<InterventionSpec[]> {
  const errors: ValidationIssue[] = [];
  validateInterventions(input, "$", errors);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as InterventionSpec[], errors };
}

export function validateResourceBudgetSpec(input: unknown): ValidationResult<ResourceBudget> {
  const errors: ValidationIssue[] = [];
  validateBudget(input, "$", errors);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as ResourceBudget, errors };
}

export function validateExperimentSpec(input: unknown): ValidationResult<ExperimentSpec> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  propertiesAt(input, "$", errors, ["schemaVersion", "experimentId", "modelId", "backend", "evaluation", "interventions", "resourceBudget"]);
  schemaVersionAt(input, "$", errors);
  stringAt(input, "experimentId", "$", errors);
  stringAt(input, "modelId", "$", errors);
  stringAt(input, "backend", "$", errors);
  validateEvaluation(input.evaluation, "$.evaluation", errors);
  validateInterventions(input.interventions, "$.interventions", errors);
  validateBudget(input.resourceBudget, "$.resourceBudget", errors);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as ExperimentSpec, errors };
}

export function validateModelManifest(input: unknown): ValidationResult<ModelManifest> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  schemaVersionAt(input, "$", errors);
  for (const key of ["modelId", "displayName", "architecture", "format"]) stringAt(input, key, "$", errors);
  integerAt(input, "parameterCount", "$", errors, 0);
  integerAt(input, "tensorCount", "$", errors, 0);
  integerAt(input, "totalFileBytes", "$", errors, 1);
  stringArrayAt(input.supportedOperations, "$.supportedOperations", errors);
  stringArrayAt(input.limitations, "$.limitations", errors);
  if (input.fingerprint !== undefined) stringAt(input, "fingerprint", "$", errors);
  if (input.checkpointContent !== undefined) {
    if (!isRecord(input.checkpointContent)) add(errors, "$.checkpointContent", "must be an object");
    else {
      const content = input.checkpointContent;
      propertiesAt(content, "$.checkpointContent", errors, ["algorithm", "files", "sha256"]);
      if (content.algorithm !== "sha256") add(errors, "$.checkpointContent.algorithm", "must equal sha256");
      if (typeof content.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(content.sha256)) add(errors, "$.checkpointContent.sha256", "must be a lowercase SHA-256 digest");
      if (!Array.isArray(content.files) || content.files.length < 1 || content.files.length > 64) add(errors, "$.checkpointContent.files", "must contain between 1 and 64 file identities");
      else content.files.forEach((entry, index) => {
        const path = `$.checkpointContent.files[${index}]`;
        if (!isRecord(entry)) add(errors, path, "must be an object");
        else {
          propertiesAt(entry, path, errors, ["file", "sizeBytes", "sha256"]);
          stringAt(entry, "file", path, errors, 0);
          integerAt(entry, "sizeBytes", path, errors, 0);
          if (typeof entry.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(entry.sha256)) add(errors, `${path}.sha256`, "must be a lowercase SHA-256 digest");
        }
      });
    }
  }
  if (!Array.isArray(input.tensors)) add(errors, "$.tensors", "must be an array");
  else {
    input.tensors.forEach((tensor, index) => validateTensor(tensor, `$.tensors[${index}]`, errors));
    if (input.tensorCount !== input.tensors.length) add(errors, "$.tensorCount", "must equal tensors.length");
    const parameterCount = input.tensors.reduce((sum, tensor) => isRecord(tensor) && Number.isSafeInteger(tensor.elementCount) ? sum + (tensor.elementCount as number) : sum, 0);
    if (Number.isSafeInteger(parameterCount) && input.parameterCount !== parameterCount) add(errors, "$.parameterCount", "must equal the sum of tensor element counts");
  }
  if (input.architectureDetails !== undefined) {
    if (!isRecord(input.architectureDetails)) add(errors, "$.architectureDetails", "must be an object");
    else for (const [key, value] of Object.entries(input.architectureDetails)) {
      if (key === "modelType") {
        if (typeof value !== "string" || !value) add(errors, "$.architectureDetails.modelType", "must be a non-empty string");
      } else if (!Number.isSafeInteger(value) || (value as number) < 1) add(errors, `$.architectureDetails.${key}`, "must be a positive safe integer");
    }
  }
  if (input.estimatedExecutionBytes !== undefined) integerAt(input, "estimatedExecutionBytes", "$", errors, 0);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as ModelManifest, errors };
}

function validateMeasurement(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, errors, ["metric", "value", "examples"]);
  const metrics = ["target-token-probability", "logit-difference", "cross-entropy", "perplexity"];
  if (!metrics.includes(String(value.metric))) add(errors, `${path}.metric`, `must be one of ${metrics.join(", ")}`);
  finiteAt(value, "value", path, errors, value.metric === "logit-difference" ? -Number.MAX_VALUE : 0);
  if (value.metric === "target-token-probability" && typeof value.value === "number" && value.value > 1) add(errors, `${path}.value`, "must be at most 1");
  const metricRows: number[] = [];
  const crossEntropyRows: number[] = [];
  if (!Array.isArray(value.examples) || value.examples.length === 0) add(errors, `${path}.examples`, "must contain at least one example");
  else value.examples.forEach((entry, index) => {
    const itemPath = `${path}.examples[${index}]`;
    if (!isRecord(entry)) { add(errors, itemPath, "must be an object"); return; }
    propertiesAt(entry, itemPath, errors, ["inputText", "targetTokenId", "targetTokenText", "probability", "targetLogit", "negativeTokenId", "negativeTokenText", "negativeLogit", "logitDifference", "crossEntropy", "topTokenId", "topTokenText"]);
    stringAt(entry, "inputText", itemPath, errors, 0);
    integerAt(entry, "targetTokenId", itemPath, errors, 0);
    finiteAt(entry, "probability", itemPath, errors, 0);
    if (typeof entry.probability === "number" && entry.probability > 1) add(errors, `${itemPath}.probability`, "must be at most 1");
    if (entry.targetLogit !== undefined && (typeof entry.targetLogit !== "number" || !Number.isFinite(entry.targetLogit))) add(errors, `${itemPath}.targetLogit`, "must be a finite number");
    if (entry.negativeTokenId !== undefined) integerAt(entry, "negativeTokenId", itemPath, errors, 0);
    if (entry.negativeTokenText !== undefined) stringAt(entry, "negativeTokenText", itemPath, errors, 0);
    for (const key of ["negativeLogit", "logitDifference"]) {
      if (entry[key] !== undefined && (typeof entry[key] !== "number" || !Number.isFinite(entry[key]))) add(errors, `${itemPath}.${key}`, "must be a finite number");
    }
    if (entry.crossEntropy !== undefined) {
      finiteAt(entry, "crossEntropy", itemPath, errors, 0);
      if (typeof entry.crossEntropy === "number" && Number.isFinite(entry.crossEntropy)) {
        crossEntropyRows.push(entry.crossEntropy);
      }
    }
    if (value.metric === "logit-difference") {
      for (const key of ["negativeTokenId", "negativeLogit", "logitDifference", "targetLogit"]) {
        if (entry[key] === undefined) add(errors, `${itemPath}.${key}`, "is required for logit-difference");
      }
      if (typeof entry.negativeLogit === "number" && typeof entry.targetLogit === "number" && typeof entry.logitDifference === "number" && !closeEnough(entry.logitDifference, entry.targetLogit - entry.negativeLogit)) {
        add(errors, `${itemPath}.logitDifference`, "must equal targetLogit - negativeLogit within numerical tolerance");
      }
      if (entry.targetTokenId === entry.negativeTokenId) add(errors, itemPath, "positive and negative token IDs must differ");
      if (typeof entry.logitDifference === "number" && Number.isFinite(entry.logitDifference)) metricRows.push(entry.logitDifference);
    }
    if ((value.metric === "cross-entropy" || value.metric === "perplexity") && entry.crossEntropy === undefined) add(errors, `${itemPath}.crossEntropy`, "is required for cross-entropy and perplexity");
    if (value.metric === "target-token-probability" && typeof entry.probability === "number" && Number.isFinite(entry.probability)) metricRows.push(entry.probability);
    if (value.metric === "cross-entropy" && typeof entry.crossEntropy === "number" && Number.isFinite(entry.crossEntropy)) metricRows.push(entry.crossEntropy);
    integerAt(entry, "topTokenId", itemPath, errors, 0);
    if (entry.targetTokenText !== undefined) stringAt(entry, "targetTokenText", itemPath, errors, 0);
    if (entry.topTokenText !== undefined) stringAt(entry, "topTokenText", itemPath, errors, 0);
  });
  if (Array.isArray(value.examples) && value.examples.length > 0) {
    let expectedValue: number | undefined;
    if (value.metric === "perplexity" && crossEntropyRows.length === value.examples.length) {
      const meanCrossEntropy = crossEntropyRows.reduce((sum, row) => sum + row / crossEntropyRows.length, 0);
      expectedValue = Math.exp(meanCrossEntropy);
    } else if (metricRows.length === value.examples.length) {
      expectedValue = metricRows.reduce((sum, row) => sum + row / metricRows.length, 0);
    }
    if (expectedValue !== undefined) {
      if (!Number.isFinite(expectedValue)) add(errors, `${path}.value`, "aggregate exceeds the finite numeric range");
      else if (typeof value.value === "number" && Number.isFinite(value.value) && Math.abs(value.value - expectedValue) > Math.max(1e-8, Math.abs(expectedValue) * 1e-6)) {
        add(errors, `${path}.value`, "must equal the aggregate of the example measurements within numerical tolerance");
      }
    }
  }
}

function validateActivationSummary(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, errors, ["shape", "dtype", "mean", "std", "min", "max", "l2Norm"]);
  if (!Array.isArray(value.shape) || value.shape.some((dimension) => !Number.isSafeInteger(dimension) || dimension <= 0)) {
    add(errors, `${path}.shape`, "must contain only positive safe integers");
  }
  stringAt(value, "dtype", path, errors);
  for (const key of ["mean", "min", "max"]) {
    if (typeof value[key] !== "number" || !Number.isFinite(value[key])) add(errors, `${path}.${key}`, "must be a finite number");
  }
  finiteAt(value, "std", path, errors, 0);
  finiteAt(value, "l2Norm", path, errors, 0);
}

function validateCapturedActivation(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, errors, ["layer", "component", "baseline", "modified"]);
  integerAt(value, "layer", path, errors, 0);
  if (value.component !== "attn" && value.component !== "mlp") add(errors, `${path}.component`, "must be attn or mlp");
  for (const phase of ["baseline", "modified"] as const) {
    const summaries = value[phase];
    if (!Array.isArray(summaries) || summaries.length === 0) add(errors, `${path}.${phase}`, "must contain at least one activation summary");
    else summaries.forEach((summary, index) => validateActivationSummary(summary, `${path}.${phase}[${index}]`, errors));
  }
}

function validatePatchPrediction(value: unknown, path: string, errors: ValidationIssue[]): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  propertiesAt(value, path, errors, ["inputText", "targetTokenId", "targetTokenText", "probability", "targetLogit", "negativeTokenId", "negativeTokenText", "negativeLogit", "logitDifference", "crossEntropy", "topTokenId", "topTokenText"]);
  stringAt(value, "inputText", path, errors, 0);
  integerAt(value, "targetTokenId", path, errors, 0);
  finiteAt(value, "probability", path, errors, 0);
  if (typeof value.probability === "number" && value.probability > 1) add(errors, `${path}.probability`, "must be at most 1");
  integerAt(value, "topTokenId", path, errors, 0);
  for (const key of ["targetLogit", "negativeLogit", "logitDifference"]) if (value[key] !== undefined) finiteNumberAt(value, key, path, errors);
  if (value.crossEntropy !== undefined) finiteAt(value, "crossEntropy", path, errors, 0);
  for (const key of ["targetTokenText", "negativeTokenText", "topTokenText"]) if (value[key] !== undefined) stringAt(value, key, path, errors, 0);
  for (const key of ["negativeTokenId"]) if (value[key] !== undefined) integerAt(value, key, path, errors, 0);
}

export function validateActivationPatchResult(input: unknown): ValidationResult<ActivationPatchResult> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  propertiesAt(input, "$", errors, ["schemaVersion", "operation", "experimentId", "status", "modelId", "metric", "reference", "comparison", "patched", "patch", "metrics", "warnings", "limitations", "elapsedMs"]);
  schemaVersionAt(input, "$", errors);
  if (input.operation !== "activation-patching") add(errors, "$.operation", "must equal activation-patching");
  stringAt(input, "experimentId", "$", errors);
  if (input.status !== "completed") add(errors, "$.status", "must equal completed");
  stringAt(input, "modelId", "$", errors);
  if (!["target-token-probability", "logit-difference", "cross-entropy", "perplexity"].includes(String(input.metric))) add(errors, "$.metric", "must be a supported evaluation metric");
  validatePatchPrediction(input.reference, "$.reference", errors);
  validatePatchPrediction(input.comparison, "$.comparison", errors);
  validatePatchPrediction(input.patched, "$.patched", errors);
  if (!isRecord(input.patch)) add(errors, "$.patch", "must be an object");
  else {
    propertiesAt(input.patch, "$.patch", errors, ["layer", "location", "sourcePositions", "destinationPositions"]);
    integerAt(input.patch, "layer", "$.patch", errors, 0);
    if (!["resid_pre", "resid_post", "attn_out", "mlp_out", "mlp_intermediate"].includes(String(input.patch.location))) add(errors, "$.patch.location", "must be a supported activation location");
    for (const key of ["sourcePositions", "destinationPositions"] as const) {
      const positions = input.patch[key];
      if (!Array.isArray(positions) || positions.length === 0 || positions.some((position) => !Number.isSafeInteger(position) || position < 0)) add(errors, `$.patch.${key}`, "must contain non-negative safe integers");
    }
    if (Array.isArray(input.patch.sourcePositions) && Array.isArray(input.patch.destinationPositions) && input.patch.sourcePositions.length !== input.patch.destinationPositions.length) add(errors, "$.patch", "source and destination positions must have equal lengths");
  }
  if (!isRecord(input.metrics) || Object.values(input.metrics).some((value) => typeof value !== "number" || !Number.isFinite(value))) add(errors, "$.metrics", "must be a record of finite numbers");
  stringArrayAt(input.warnings, "$.warnings", errors);
  stringArrayAt(input.limitations, "$.limitations", errors);
  finiteAt(input, "elapsedMs", "$", errors, 0);
  if (isRecord(input.reference) && isRecord(input.comparison) && isRecord(input.patched)) {
    if (input.comparison.targetTokenId !== input.reference.targetTokenId || input.patched.targetTokenId !== input.reference.targetTokenId) add(errors, "$.patched.targetTokenId", "must match the reference target token");
    if (input.patched.inputText !== input.comparison.inputText) add(errors, "$.patched.inputText", "must match the comparison input");
  }
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as ActivationPatchResult, errors };
}

const DATASET_AGGREGATE_FIELDS = [
  "baselineMean", "modifiedMean", "deltaMean", "baselineMedian", "modifiedMedian",
  "deltaMedian", "deltaPopulationStdDev", "meanAbsoluteDelta",
] as const;

function datasetMean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function datasetMedian(values: number[]): number {
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
}

function validateDatasetAggregate(
  value: unknown,
  path: string,
  completedCount: number | undefined,
  examples: unknown,
  errors: ValidationIssue[],
): void {
  if (!isRecord(value)) { add(errors, path, "must be an object"); return; }
  for (const key of DATASET_AGGREGATE_FIELDS) {
    if (completedCount === 0) {
      if (value[key] !== null) add(errors, `${path}.${key}`, "must be null when there are no completed examples");
    } else finiteNumberAt(value, key, path, errors);
  }

  const validRows = Array.isArray(examples) ? examples.filter((row): row is Record<string, unknown> =>
    isRecord(row)
      && typeof row.baseline === "number" && Number.isFinite(row.baseline)
      && typeof row.modified === "number" && Number.isFinite(row.modified)
      && typeof row.delta === "number" && Number.isFinite(row.delta),
  ) : [];
  if (completedCount !== undefined && completedCount > 0 && validRows.length === completedCount) {
    const baselines = validRows.map((row) => row.baseline as number);
    const modified = validRows.map((row) => row.modified as number);
    const deltas = validRows.map((row) => row.delta as number);
    const mean = datasetMean(deltas);
    const variance = datasetMean(deltas.map((delta) => (delta - mean) ** 2));
    const expected: Record<(typeof DATASET_AGGREGATE_FIELDS)[number], number> = {
      baselineMean: datasetMean(baselines),
      modifiedMean: datasetMean(modified),
      deltaMean: mean,
      baselineMedian: datasetMedian(baselines),
      modifiedMedian: datasetMedian(modified),
      deltaMedian: datasetMedian(deltas),
      deltaPopulationStdDev: Math.sqrt(variance),
      meanAbsoluteDelta: datasetMean(deltas.map(Math.abs)),
    };
    for (const [key, expectedValue] of Object.entries(expected)) {
      const actual = value[key];
      if (typeof actual === "number" && Number.isFinite(actual) && !closeEnough(actual, expectedValue)) {
        add(errors, `${path}.${key}`, "does not match the completed examples");
      }
    }
  }

  if (value.bootstrap95Ci !== undefined) {
    const bootstrapPath = `${path}.bootstrap95Ci`;
    const bootstrap = value.bootstrap95Ci;
    if (!isRecord(bootstrap)) add(errors, bootstrapPath, "must be an object");
    else {
      integerAt(bootstrap, "samples", bootstrapPath, errors, 1);
      if (typeof bootstrap.samples === "number" && bootstrap.samples > 10_000) add(errors, `${bootstrapPath}.samples`, "must be at most 10000");
      if (!Number.isSafeInteger(bootstrap.seed)) add(errors, `${bootstrapPath}.seed`, "must be a safe integer");
      finiteNumberAt(bootstrap, "lower", bootstrapPath, errors);
      finiteNumberAt(bootstrap, "upper", bootstrapPath, errors);
      if (typeof bootstrap.lower === "number" && typeof bootstrap.upper === "number" && bootstrap.lower > bootstrap.upper) add(errors, bootstrapPath, "lower must not exceed upper");
      if (completedCount === 0) add(errors, bootstrapPath, "is not valid when there are no completed examples");
    }
  }
}

/** Validates the versioned dataset experiment summary, including row/count and aggregate consistency. */
export function validateDatasetExperimentResult(input: unknown): ValidationResult<DatasetExperimentResult> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  propertiesAt(input, "$", errors, [
    "schemaVersion", "operation", "experimentId", "status", "modelId", "metric", "intervention",
    "exampleCount", "completedCount", "failedCount", "examples", "failedExamples", "aggregate",
    "warnings", "limitations", "elapsedMs",
  ]);
  schemaVersionAt(input, "$", errors);
  if (input.operation !== "dataset-experiment") add(errors, "$.operation", "must equal dataset-experiment");
  stringAt(input, "experimentId", "$", errors);
  if (!["completed", "partial", "failed"].includes(String(input.status))) add(errors, "$.status", "must be completed, partial, or failed");
  stringAt(input, "modelId", "$", errors, 0);
  const metrics = ["target-token-probability", "logit-difference", "cross-entropy", "perplexity"];
  if (!metrics.includes(String(input.metric))) add(errors, "$.metric", "must be a supported evaluation metric");
  if (!isRecord(input.intervention) || Object.keys(input.intervention).length === 0) add(errors, "$.intervention", "must be a non-empty object");
  integerAt(input, "exampleCount", "$", errors, 1);
  integerAt(input, "completedCount", "$", errors, 0);
  integerAt(input, "failedCount", "$", errors, 0);

  if (!Array.isArray(input.examples)) add(errors, "$.examples", "must be an array");
  else input.examples.forEach((row, index) => {
    const path = `$.examples[${index}]`;
    if (!isRecord(row)) { add(errors, path, "must be an object"); return; }
    stringAt(row, "id", path, errors, 0);
    for (const key of ["baseline", "modified", "delta"]) finiteNumberAt(row, key, path, errors);
    finiteAt(row, "executionTimeMs", path, errors, 0);
    if (!metrics.includes(String(row.metric))) add(errors, `${path}.metric`, "must be a supported evaluation metric");
    if (row.metric !== input.metric) add(errors, `${path}.metric`, "must match the result metric");
    if (row.metadata !== undefined && !isRecord(row.metadata)) add(errors, `${path}.metadata`, "must be an object");
    if (typeof row.baseline === "number" && Number.isFinite(row.baseline)
      && typeof row.modified === "number" && Number.isFinite(row.modified)
      && typeof row.delta === "number" && Number.isFinite(row.delta)
      && !closeEnough(row.delta, row.modified - row.baseline)) {
      add(errors, `${path}.delta`, "must equal modified minus baseline");
    }
  });

  if (!Array.isArray(input.failedExamples)) add(errors, "$.failedExamples", "must be an array");
  else input.failedExamples.forEach((failure, index) => {
    const path = `$.failedExamples[${index}]`;
    if (!isRecord(failure)) { add(errors, path, "must be an object"); return; }
    propertiesAt(failure, path, errors, ["id", "code", "message"]);
    stringAt(failure, "id", path, errors, 0);
    stringAt(failure, "code", path, errors, 0);
    stringAt(failure, "message", path, errors, 0);
  });

  const completedCount = Number.isSafeInteger(input.completedCount) ? input.completedCount as number : undefined;
  const failedCount = Number.isSafeInteger(input.failedCount) ? input.failedCount as number : undefined;
  const exampleCount = Number.isSafeInteger(input.exampleCount) ? input.exampleCount as number : undefined;
  if (Array.isArray(input.examples) && completedCount !== undefined && input.examples.length !== completedCount) add(errors, "$.completedCount", "must equal examples.length");
  if (Array.isArray(input.failedExamples) && failedCount !== undefined && input.failedExamples.length !== failedCount) add(errors, "$.failedCount", "must equal failedExamples.length");
  if (exampleCount !== undefined && completedCount !== undefined && failedCount !== undefined && exampleCount !== completedCount + failedCount) add(errors, "$.exampleCount", "must equal completedCount plus failedCount");
  if (completedCount !== undefined && failedCount !== undefined) {
    if (input.status === "completed" && (completedCount < 1 || failedCount !== 0)) add(errors, "$.status", "completed requires completed examples and no failures");
    if (input.status === "partial" && (completedCount < 1 || failedCount < 1)) add(errors, "$.status", "partial requires both completed and failed examples");
    if (input.status === "failed" && (completedCount !== 0 || failedCount < 1)) add(errors, "$.status", "failed requires failures and no completed examples");
  }

  validateDatasetAggregate(input.aggregate, "$.aggregate", completedCount, input.examples, errors);
  stringArrayAt(input.warnings, "$.warnings", errors);
  stringArrayAt(input.limitations, "$.limitations", errors);
  finiteAt(input, "elapsedMs", "$", errors, 0);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as DatasetExperimentResult, errors };
}

export function validateExperimentResult(input: unknown): ValidationResult<ExperimentResult> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  propertiesAt(input, "$", errors, ["schemaVersion", "modelId", "experimentId", "status", "baseline", "modified", "metrics", "evidence", "warnings", "limitations", "elapsedMs", "captures"]);
  schemaVersionAt(input, "$", errors);
  stringAt(input, "experimentId", "$", errors);
  if (input.modelId !== undefined) stringAt(input, "modelId", "$", errors);
  if (!["completed", "failed", "cancelled"].includes(String(input.status))) add(errors, "$.status", "must be completed, failed, or cancelled");
  validateMeasurement(input.baseline, "$.baseline", errors);
  validateMeasurement(input.modified, "$.modified", errors);
  if (isRecord(input.baseline) && isRecord(input.modified) && input.baseline.metric !== input.modified.metric) add(errors, "$.modified.metric", "must match baseline.metric");
  if (!isRecord(input.metrics) || Object.values(input.metrics).some((value) => typeof value !== "number" || !Number.isFinite(value))) add(errors, "$.metrics", "must be a record of finite numbers");
  if (isRecord(input.baseline) && isRecord(input.modified)) {
    const baseline = input.baseline;
    const modified = input.modified;
    if (baseline.metric !== modified.metric) add(errors, "$.modified.metric", "must match baseline.metric");
    if (Array.isArray(baseline.examples) && Array.isArray(modified.examples)) {
      if (baseline.examples.length !== modified.examples.length) add(errors, "$.modified.examples", "must align with baseline examples");
      const rowCount = Math.min(baseline.examples.length, modified.examples.length);
      for (let index = 0; index < rowCount; index += 1) {
        const base = baseline.examples[index];
        const changed = modified.examples[index];
        if (!isRecord(base) || !isRecord(changed)) continue;
        if (base.inputText !== changed.inputText || base.targetTokenId !== changed.targetTokenId) add(errors, `$.modified.examples[${index}]`, "must use the same input and target as baseline");
        if (base.negativeTokenId !== changed.negativeTokenId) add(errors, `$.modified.examples[${index}].negativeTokenId`, "must match the baseline negative token");
      }
    }
    if (isRecord(input.metrics) && baseline.metric === modified.metric && typeof baseline.value === "number" && Number.isFinite(baseline.value) && typeof modified.value === "number" && Number.isFinite(modified.value)) {
      const metric = baseline.metric;
      const baselineRows = Array.isArray(baseline.examples) ? baseline.examples.filter(isRecord) : [];
      const modifiedRows = Array.isArray(modified.examples) ? modified.examples.filter(isRecord) : [];
      const metricRow = (row: Record<string, unknown>): number | undefined => {
        if (metric === "target-token-probability" && typeof row.probability === "number") return row.probability;
        if (metric === "cross-entropy" && typeof row.crossEntropy === "number") return row.crossEntropy;
        if (metric === "logit-difference" && typeof row.logitDifference === "number") return row.logitDifference;
        if (metric === "perplexity" && typeof row.crossEntropy === "number") return Math.exp(row.crossEntropy);
        return undefined;
      };
      const delta = modified.value - baseline.value;
      const metricDeltas = baselineRows.map((row, index) => {
        const before = metricRow(row);
        const afterRow = modifiedRows[index];
        const after = afterRow ? metricRow(afterRow) : undefined;
        return before === undefined || after === undefined ? undefined : after - before;
      });
      const probabilityDeltas = baselineRows.map((row, index) => {
        const before = row.probability;
        const after = modifiedRows[index]?.probability;
        return typeof before === "number" && typeof after === "number" ? after - before : undefined;
      });
      const expectedMetrics: Record<string, number | undefined> = {
        baselineMean: baseline.value,
        modifiedMean: modified.value,
        deltaMean: delta,
        meanAbsoluteDelta: metricDeltas.length === baselineRows.length && metricDeltas.every((value): value is number => value !== undefined) && metricDeltas.length > 0
          ? metricDeltas.reduce((sum, value) => sum + Math.abs(value) / metricDeltas.length, 0) : undefined,
        meanProbabilityDelta: probabilityDeltas.length === baselineRows.length && probabilityDeltas.every((value): value is number => value !== undefined) && probabilityDeltas.length > 0
          ? probabilityDeltas.reduce((sum, value) => sum + value / probabilityDeltas.length, 0) : undefined,
        meanAbsoluteProbabilityDelta: probabilityDeltas.length === baselineRows.length && probabilityDeltas.every((value): value is number => value !== undefined) && probabilityDeltas.length > 0
          ? probabilityDeltas.reduce((sum, value) => sum + Math.abs(value) / probabilityDeltas.length, 0) : undefined,
      };
      if (Math.abs(baseline.value) > 1e-12) expectedMetrics.relativeChange = delta / Math.abs(baseline.value);
      else if (Object.hasOwn(input.metrics, "relativeChange")) add(errors, "$.metrics.relativeChange", "must be omitted when the baseline metric magnitude is at or below 1e-12");
      for (const [key, expected] of Object.entries(expectedMetrics)) {
        const actual = input.metrics[key];
        if (actual !== undefined && expected !== undefined && Number.isFinite(expected) && !closeEnough(actual as number, expected)) add(errors, `$.metrics.${key}`, "is inconsistent with the measured examples");
        if (actual !== undefined && expected !== undefined && !Number.isFinite(expected)) add(errors, `$.metrics.${key}`, "expected aggregate is outside the finite numeric range");
      }
    }
  }
  stringAt(input, "evidence", "$", errors, 0);
  stringArrayAt(input.warnings, "$.warnings", errors);
  stringArrayAt(input.limitations, "$.limitations", errors);
  finiteAt(input, "elapsedMs", "$", errors, 0);
  if (input.captures !== undefined) {
    if (!Array.isArray(input.captures)) add(errors, "$.captures", "must be an array");
    else input.captures.forEach((capture, index) => validateCapturedActivation(capture, `$.captures[${index}]`, errors));
  }
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as ExperimentResult, errors };
}

export function validateExperimentArtifact(input: unknown): ValidationResult<ExperimentArtifact> {
  const errors: ValidationIssue[] = [];
  if (!isRecord(input)) return { valid: false, errors: [{ path: "$", message: "must be an object" }] };
  propertiesAt(input, "$", errors, ["schemaVersion", "alterVersion", "artifactId", "createdAt", "completedAt", "model", "backend", "evaluation", "interventions", "resourceBudget", "result", "resourceUsage", "warnings", "limitations"]);
  schemaVersionAt(input, "$", errors);
  stringAt(input, "alterVersion", "$", errors);
  stringAt(input, "artifactId", "$", errors);
  const parsedDates = new Map<string, bigint>();
  for (const key of ["createdAt", "completedAt"]) {
    stringAt(input, key, "$", errors);
    if (typeof input[key] === "string") {
      const parsed = parseIsoDateTime(input[key] as string);
      if (parsed === undefined) add(errors, `$.${key}`, "must be a valid ISO date-time with timezone");
      else parsedDates.set(key, parsed);
    }
  }
  if (parsedDates.has("createdAt") && parsedDates.has("completedAt") && parsedDates.get("completedAt")! < parsedDates.get("createdAt")!) add(errors, "$.completedAt", "must not precede createdAt");
  if (!isRecord(input.model)) add(errors, "$.model", "must be an object");
  else {
    propertiesAt(input.model, "$.model", errors, ["modelId", "architecture", "fingerprint"]);
    for (const key of ["modelId", "architecture"]) stringAt(input.model, key, "$.model", errors);
    if (input.model.fingerprint !== undefined) stringAt(input.model, "fingerprint", "$.model", errors);
  }
  stringAt(input, "backend", "$", errors);
  validateEvaluation(input.evaluation, "$.evaluation", errors);
  validateInterventions(input.interventions, "$.interventions", errors);
  validateBudget(input.resourceBudget, "$.resourceBudget", errors);
  const result = validateExperimentResult(input.result);
  if (!result.valid) errors.push(...result.errors.map((issue) => ({ ...issue, path: `$.result${issue.path === "$" ? "" : issue.path.slice(1)}` })));
  if (isRecord(input.result) && input.result.status !== "completed") add(errors, "$.result.status", "must be completed for an artifact");
  if (typeof input.artifactId === "string" && isRecord(input.result) && typeof input.result.experimentId === "string" && input.artifactId !== `${input.result.experimentId}.alter`) add(errors, "$.artifactId", "must match result.experimentId with the .alter suffix");
  if (isRecord(input.model) && isRecord(input.result)) {
    if (typeof input.result.modelId === "string" && input.result.modelId !== input.model.modelId) add(errors, "$.result.modelId", "must match model.modelId");
    if (isRecord(input.evaluation) && isRecord(input.result.baseline) && input.evaluation.metric !== input.result.baseline.metric) add(errors, "$.result.baseline.metric", "must match evaluation.metric");
    if (isRecord(input.evaluation) && isRecord(input.result.modified) && input.evaluation.metric !== input.result.modified.metric) add(errors, "$.result.modified.metric", "must match evaluation.metric");
    if (isRecord(input.evaluation) && Array.isArray(input.evaluation.examples) && isRecord(input.result.baseline) && Array.isArray(input.result.baseline.examples)) {
      const requestedExamples = input.evaluation.examples;
      const baselineExamples = input.result.baseline.examples;
      if (requestedExamples.length !== baselineExamples.length) add(errors, "$.result.baseline.examples", "must align with evaluation.examples");
      for (let index = 0; index < Math.min(requestedExamples.length, baselineExamples.length); index += 1) {
        const requested = requestedExamples[index];
        const measured = baselineExamples[index];
        if (!isRecord(requested) || !isRecord(measured)) continue;
        if (requested.inputText !== measured.inputText) add(errors, `$.result.baseline.examples[${index}].inputText`, "must match evaluation.examples");
        if (requested.targetTokenId !== undefined && requested.targetTokenId !== measured.targetTokenId) add(errors, `$.result.baseline.examples[${index}].targetTokenId`, "must match evaluation.examples");
        if (isRecord(input.evaluation) && input.evaluation.negativeTokenId !== undefined && input.evaluation.negativeTokenId !== measured.negativeTokenId) add(errors, `$.result.baseline.examples[${index}].negativeTokenId`, "must match evaluation.negativeTokenId");
      }
    }
  }
  if (!isRecord(input.resourceUsage)) add(errors, "$.resourceUsage", "must be an object");
  else {
    propertiesAt(input.resourceUsage, "$.resourceUsage", errors, ["elapsedMs", "forwardPasses", "peakCpuBytes", "peakGpuBytes"]);
    finiteAt(input.resourceUsage, "elapsedMs", "$.resourceUsage", errors, 0);
    integerAt(input.resourceUsage, "forwardPasses", "$.resourceUsage", errors, 0);
    if (input.resourceUsage.peakCpuBytes !== undefined) integerAt(input.resourceUsage, "peakCpuBytes", "$.resourceUsage", errors, 0);
    if (input.resourceUsage.peakGpuBytes !== undefined) integerAt(input.resourceUsage, "peakGpuBytes", "$.resourceUsage", errors, 0);
  }
  stringArrayAt(input.warnings, "$.warnings", errors);
  stringArrayAt(input.limitations, "$.limitations", errors);
  return errors.length ? { valid: false, errors } : { valid: true, value: input as unknown as ExperimentArtifact, errors };
}

export function isEngineErrorCode(value: unknown): value is EngineErrorCode {
  return typeof value === "string" && ERROR_CODES.includes(value as EngineErrorCode);
}
