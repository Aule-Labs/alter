import type { SchemaVersion } from "./types.js";

export type CanonicalWeightComponent =
  | "embed"
  | "attn_q"
  | "attn_k"
  | "attn_v"
  | "attn_o"
  | "attn_qkv"
  | "mlp_gate"
  | "mlp_up"
  | "mlp_down"
  | "mlp"
  | "norm"
  | "lm_head"
  | "other";

export type WeightDiffComparisonStatus =
  | "matched"
  | "vocabResized"
  | "shapeMismatch"
  | "missingInBase"
  | "missingInTarget"
  | "skippedNonFiniteValues"
  | "skippedUnsupportedDtype";

export type ConflictRadarComparisonStatus =
  | "matched"
  | "vocabResized"
  | "shapeMismatch"
  | "missingInBase"
  | "missingInModelA"
  | "missingInModelB"
  | "missingInBothCandidates"
  | "skippedNonFiniteValues"
  | "skippedUnsupportedDtype";

export type WeightComparisonStatus = WeightDiffComparisonStatus | ConflictRadarComparisonStatus;
export type MissingWeightSource = "base" | "target" | "modelA" | "modelB";

export interface WeightReportSource {
  kind: "local" | "http";
  /** Local path or credential-redacted HTTP URL. */
  location: string;
  configSha256?: string;
  headerSha256: string[];
  shardCount: number;
}

export interface WeightNoiseFloorPolicy {
  /** Absolute weight-value delta threshold. */
  tau: number;
  /** Explicit caller override, when supplied. */
  override?: number;
  selectionRule: "maxComparedDtypeDefault";
  perDtypeDefaults: Record<string, number>;
  description: string;
}

export interface WeightAnalysisLimitsApplied {
  /** Bytes actually read, including headers and selected tensor ranges. */
  bytesRead: number;
  /** Largest live decoded tensor/chunk allocation reported by the engine. */
  peakDecodedBytes: number;
  selectedTensorCount: number;
  maxHeaderBytes: number;
  maxCombinedHeaderBytes: number;
  maxTensorBytes: number;
  maxRemoteBytes: number;
  maxDecodedBytes: number;
  maxShards: number;
  maxTensors: number;
  maxOperationMs: number;
  /** Fixed upper bound for total head-slice rows in a report. */
  maxHeadSlices: 25000;
}

export interface WeightAnalysisSummary {
  selectedTensorCount: number;
  matchedTensorCount: number;
  vocabResizedTensorCount: number;
  shapeMismatchTensorCount: number;
  missingInBaseCount: number;
  missingInTargetCount: number;
  missingInModelACount: number;
  missingInModelBCount: number;
  skippedNonFiniteValuesCount: number;
  skippedUnsupportedDtypeCount: number;
  matchedElementCount: number;
}

export interface WeightDiffMetrics {
  baseL2: number;
  targetL2: number;
  deltaL2: number;
  relativeL2Delta: number;
  cosineSimilarity: number | null;
  maxAbsDelta: number;
  meanAbsDelta: number;
  changedFraction: number;
}

export type ConflictClassification =
  | "dormant"
  | "single_sided"
  | "aligned"
  | "orthogonal"
  | "mild_conflict"
  | "high_conflict";

export interface ConflictRadarMetrics {
  deltaAL2: number;
  deltaBL2: number;
  relativeDeltaA: number;
  relativeDeltaB: number;
  deltaCosineSimilarity: number | null;
  signConflictRate: number | null;
  activeOverlapFraction: number;
  magnitudeRatio: number;
  classification: ConflictClassification;
}

export interface WeightDiffTensorReport {
  name: string;
  status: WeightDiffComparisonStatus;
  baseShape?: number[];
  targetShape?: number[];
  baseDtype?: string;
  targetDtype?: string;
  layerIndex?: number | null;
  component?: CanonicalWeightComponent;
  noiseFloorUsed: number;
  addedRowsBase?: number;
  addedRowsTarget?: number;
  metrics?: WeightDiffMetrics;
}

export interface ConflictRadarTensorReport {
  name: string;
  status: ConflictRadarComparisonStatus;
  missingSources: Array<Exclude<MissingWeightSource, "target">>;
  baseShape?: number[];
  modelAShape?: number[];
  modelBShape?: number[];
  baseDtype?: string;
  modelADtype?: string;
  modelBDtype?: string;
  layerIndex?: number | null;
  component?: CanonicalWeightComponent;
  noiseFloorUsed: number;
  addedRowsBase?: number;
  addedRowsModelA?: number;
  addedRowsModelB?: number;
  metrics?: ConflictRadarMetrics;
}

export interface WeightDiffRollup {
  layerIndex: number;
  tensorCount: number;
  matchedElementCount: number;
  metrics?: WeightDiffMetrics;
}

export interface WeightDiffComponentRollup {
  layerIndex: number | null;
  component: CanonicalWeightComponent;
  tensorCount: number;
  matchedElementCount: number;
  metrics?: WeightDiffMetrics;
}

export interface ConflictRadarRollup {
  layerIndex: number;
  tensorCount: number;
  matchedElementCount: number;
  metrics?: ConflictRadarMetrics;
}

export interface ConflictRadarComponentRollup {
  layerIndex: number | null;
  component: CanonicalWeightComponent;
  tensorCount: number;
  matchedElementCount: number;
  metrics?: ConflictRadarMetrics;
}

export interface WeightDiffHeadSlice {
  layerIndex: number;
  component: CanonicalWeightComponent;
  headIndex: number;
  tensorName: string;
  metrics: WeightDiffMetrics;
}

export interface ConflictRadarHeadSlice {
  layerIndex: number;
  component: CanonicalWeightComponent;
  headIndex: number;
  tensorName: string;
  metrics: ConflictRadarMetrics;
}

export interface WeightAnalysisWarning {
  code: string;
  message: string;
  tensorName?: string;
  source?: string;
}

export interface MergeAdvisoryRecommendation {
  kind: "highConflictLayer" | "magnitudeImbalance" | "nearIdentical";
  layerIndex?: number;
  component?: CanonicalWeightComponent;
  tensorName?: string;
  explanation: string;
}

export interface WeightMergeAdvisory {
  basis: "weight-geometry-heuristic";
  summary: string;
  recommendations: MergeAdvisoryRecommendation[];
}

export interface WeightDiffReport {
  schemaVersion: SchemaVersion;
  operation: "weight-diff";
  createdUtc: string;
  alterCommit: string;
  sources: { base: WeightReportSource; target: WeightReportSource };
  noiseFloorPolicy: WeightNoiseFloorPolicy;
  limitsApplied: WeightAnalysisLimitsApplied;
  summary: WeightAnalysisSummary;
  layerRollups: WeightDiffRollup[];
  componentRollups: WeightDiffComponentRollup[];
  headSlices?: WeightDiffHeadSlice[];
  tensors: WeightDiffTensorReport[];
  warnings: WeightAnalysisWarning[];
  mergeAdvisory: WeightMergeAdvisory;
}

export interface ConflictRadarReport {
  schemaVersion: SchemaVersion;
  operation: "conflict-radar";
  createdUtc: string;
  alterCommit: string;
  sources: { base: WeightReportSource; modelA: WeightReportSource; modelB: WeightReportSource };
  noiseFloorPolicy: WeightNoiseFloorPolicy;
  limitsApplied: WeightAnalysisLimitsApplied;
  summary: WeightAnalysisSummary;
  layerRollups: ConflictRadarRollup[];
  componentRollups: ConflictRadarComponentRollup[];
  headSlices?: ConflictRadarHeadSlice[];
  tensors: ConflictRadarTensorReport[];
  warnings: WeightAnalysisWarning[];
  mergeAdvisory: WeightMergeAdvisory;
}
