import { useEffect, useMemo, useRef, useState } from "react";
import {
  BrowserWorkerError,
  BrowserWorkerClient,
  requestId,
} from "../lib/browser-worker.js";
import { downloadBlob } from "../lib/download.js";
import { LatestRequestGuard } from "../lib/latest-request.js";
import { runFixtureIfAvailable } from "../lib/fixture-action.js";
import { BrandMark } from "../components/BrandMark.js";
import type { BrowserWorkerResponse, DenseEvaluationSet, DenseExecutionInfo, DenseExperimentResult, DenseHeldOutRegressionSet, DenseOptimizationRequest, DenseOptimizationResult, ExperimentModelReference, Gpt2CpuComparison, Gpt2CpuExecutionInfo, ProbeValue } from "@alter/webgpu";
import { conservativeBrowserProfile, DENSE_SAFETENSORS_MODEL_TYPE, DETERMINISTIC_DENSE_FIXTURE, DETERMINISTIC_DENSE_INPUT, GPT2_BROWSER_MAX_CONTEXT_TOKENS, MAX_CONFIG_JSON_BYTES, MAX_DENSE_SAFETENSORS_WEIGHT_BYTES, MAX_MODEL_BYTES, parseJsonRejectingDuplicateKeys } from "@alter/webgpu";
import { validateConflictRadarReport, validateWeightDiffReport, type CanonicalWeightComponent, type ConflictRadarMetrics, type ConflictRadarReport, type MemoryEstimate, type ModelManifest, type ModelReport, type TensorDescriptor, type WeightDiffMetrics, type WeightDiffReport } from "@alter/shared";
import type { BrowserCheckpointSelection, BrowserWeightAnalysisOptions } from "@alter/webgpu";
import { assessBrowserModel } from "../lib/browser-runtime-assessment.js";
import "../styles/Workbench.css";

type Capability = Extract<BrowserWorkerResponse, { type: "CAPABILITIES" }>["capabilities"];
type RuntimeProfile = Extract<BrowserWorkerResponse, { type: "RUNTIME_PROFILE" }>;
type DenseArtifact = {
  schemaVersion: "1.0";
  format: "alter-browser-dense-experiment";
  artifactId: string;
  createdAt: string;
  backend: "webgpu";
  model: ExperimentModelReference;
  evaluation: { input: number[]; targetIndex: number; metric: "target-class-probability" };
  intervention: { kind: "activation_scale"; layer: number; scale: number };
  result: DenseExperimentResult;
};

type DenseOptimizationDatasetBundle = {
  development: DenseEvaluationSet;
  heldOut: DenseEvaluationSet;
  heldOutRegressionSets: DenseHeldOutRegressionSet[];
};

const HISTORY_KEY = "alter.browser.history.v1";
const MAX_HISTORY = 12;
const MAX_DENSE_OPTIMIZATION_DATASET_BYTES = 1024 * 1024;
const FORMATTER = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });

function parseDenseOptimizationDatasetBundle(value: unknown): DenseOptimizationDatasetBundle {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Choose a JSON object with development, heldOut, and heldOutRegressionSets fields.");
  const bundle = value as Record<string, unknown>;
  const allowed = new Set(["development", "heldOut", "heldOutRegressionSets"]);
  if (Object.keys(bundle).some((key) => !allowed.has(key))) throw new Error("Optimization data has an unsupported top-level field.");
  if (!bundle.development || typeof bundle.development !== "object" || Array.isArray(bundle.development)
    || !bundle.heldOut || typeof bundle.heldOut !== "object" || Array.isArray(bundle.heldOut)
    || !Array.isArray(bundle.heldOutRegressionSets)) {
    throw new Error("Optimization data must include development, heldOut, and heldOutRegressionSets.");
  }
  return bundle as unknown as DenseOptimizationDatasetBundle;
}

function downloadDenseOptimizationEvidence(result: DenseOptimizationResult): void {
  const { artifact: _artifact, ...evidence } = result;
  downloadBlob(new Blob([JSON.stringify(evidence, null, 2)], { type: "application/json" }), `alter-dense-optimization-${result.optimizationId}.json`);
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

function sourceValue<T>(probeValue: ProbeValue<T>, format: (value: T) => string = String): string {
  return probeValue.value === null ? "Unknown" : format(probeValue.value);
}

function SourceTag({ source }: { source: ProbeValue<unknown>["source"] }) {
  return <span className={"runtime-source runtime-source-" + source}>{source}</span>;
}

function RuntimeMetric<T>({ label, value, format }: { label: string; value: ProbeValue<T>; format?: (value: T) => string }) {
  const display = value.value === null
    ? "Unknown"
    : format
      ? format(value.value)
      : String(value.value);
  return <div><dt>{label}</dt><dd><span>{display}</span><SourceTag source={value.source} /></dd></div>;
}

function formatDeviceLimit(name: string, bytes: number): string {
  return /size|buffer/i.test(name) ? formatBytes(bytes) : FORMATTER.format(bytes);
}

const VERDICT_LABELS = {
  runs_in_browser: "Estimated to fit in browser",
  needs_native: "Use the native runner",
  needs_smaller_context: "Reduce context length",
  needs_quantization: "Smaller precision needed",
  does_not_fit: "Exceeds the current guard",
  unknown_device: "Device fit is unknown",
  metadata_only: "Metadata inspection only",
} as const;

function isDenseArtifact(value: unknown): value is DenseArtifact {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const item = value as Partial<DenseArtifact>;
  const result = item.result;
  const model = item.model;
  const evaluation = item.evaluation;
  const intervention = item.intervention;
  if (!model || !evaluation || !intervention || !result) return false;
  return item.schemaVersion === "1.0"
    && item.format === "alter-browser-dense-experiment"
    && typeof item.artifactId === "string"
    && typeof item.createdAt === "string"
    && item.backend === "webgpu"
    && typeof model?.modelId === "string"
    && typeof model.displayName === "string"
    && ((model.architecture === DENSE_SAFETENSORS_MODEL_TYPE
      && model.fixtureRevision === undefined
      && typeof model.executionFingerprintSha256 === "string"
      && /^[a-f0-9]{64}$/.test(model.executionFingerprintSha256)
      && model.denseConfiguration?.model_type === DENSE_SAFETENSORS_MODEL_TYPE
      && model.denseConfiguration.model_id === model.modelId
      && model.denseConfiguration.display_name === model.displayName)
      || (model.architecture === DETERMINISTIC_DENSE_FIXTURE.architecture
        && model.modelId === DETERMINISTIC_DENSE_FIXTURE.modelId
        && model.fixtureRevision === "1.0"
        && model.executionFingerprintSha256 === undefined
        && model.denseConfiguration === undefined))
    && Array.isArray(evaluation.input)
    && evaluation.input.length > 0
    && evaluation.input.length <= 4096
    && evaluation.input.every(Number.isFinite)
    && Number.isSafeInteger(evaluation.targetIndex)
    && evaluation.metric === "target-class-probability"
    && model.targetIndex === evaluation.targetIndex
    && Array.isArray(model?.input)
    && model.input.length === evaluation.input.length
    && model.input.every((value, index) => value === evaluation.input[index])
    && intervention.kind === "activation_scale"
    && Number.isSafeInteger(intervention.layer)
    && Number.isFinite(intervention.scale)
    && Math.abs(intervention.scale) <= 10
    && result.schemaVersion === "1.0"
    && result.backend === "webgpu"
    && result.modelId === model?.modelId
    && result.targetIndex === evaluation.targetIndex
    && result.intervention?.kind === intervention.kind
    && result.intervention.layer === intervention.layer
    && result.intervention.scale === intervention.scale
    && Array.isArray(result.baseline?.logits)
    && result.baseline.logits.length > 0
    && result.baseline.logits.every(Number.isFinite)
    && Array.isArray(result.modified?.logits)
    && result.modified.logits.length === result.baseline.logits.length
    && result.modified.logits.every(Number.isFinite)
    && Number.isFinite(result.baseline?.targetProbability)
    && result.baseline.targetProbability >= 0
    && result.baseline.targetProbability <= 1
    && Number.isFinite(result.modified?.targetProbability)
    && result.modified.targetProbability >= 0
    && result.modified.targetProbability <= 1
    && Number.isFinite(result.difference)
    && Math.abs(result.difference - (result.modified.targetProbability - result.baseline.targetProbability)) < 1e-6
    && Number.isFinite(result.elapsedMs)
    && result.elapsedMs >= 0;
}

function readHistory(): DenseArtifact[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(HISTORY_KEY) ?? "[]");
    return Array.isArray(value) ? value.filter(isDenseArtifact).slice(0, MAX_HISTORY) : [];
  } catch {
    return [];
  }
}

function makeArtifact(result: DenseExperimentResult, model?: ExperimentModelReference): DenseArtifact {
  const selectedModel = model ?? {
    modelId: DETERMINISTIC_DENSE_FIXTURE.modelId,
    displayName: DETERMINISTIC_DENSE_FIXTURE.displayName,
    architecture: DETERMINISTIC_DENSE_FIXTURE.architecture,
    input: [...DETERMINISTIC_DENSE_INPUT],
    targetIndex: result.targetIndex,
    fixtureRevision: "1.0" as const,
  };
  return {
    schemaVersion: "1.0",
    format: "alter-browser-dense-experiment",
    artifactId: requestId(),
    createdAt: new Date().toISOString(),
    backend: "webgpu",
    model: selectedModel,
    evaluation: { input: [...selectedModel.input], targetIndex: selectedModel.targetIndex, metric: "target-class-probability" },
    intervention: result.intervention,
    result,
  };
}

function DownloadLink({ artifact }: { artifact: DenseArtifact }) {
  const download = () => {
    const file = new Blob([JSON.stringify(artifact, null, 2)], { type: "application/json" });
    downloadBlob(file, `alter-${artifact.artifactId}.json`);
  };
  return <button type="button" className="text-button" onClick={download}>Export JSON</button>;
}

function ArchitectureTree({ manifest, selectedTensor, onSelect, query = "" }: {
  manifest: ModelManifest;
  selectedTensor?: string;
  onSelect: (tensor: TensorDescriptor) => void;
  query?: string;
}) {
  const normalizedQuery = query.trim().toLowerCase();
  const visibleTensors = useMemo(() => normalizedQuery
    ? manifest.tensors.filter((tensor) => tensor.name.toLowerCase().includes(normalizedQuery))
    : manifest.tensors, [manifest.tensors, normalizedQuery]);
  const byLayer = useMemo(() => {
    const layers = new Map<number, TensorDescriptor[]>();
    for (const tensor of visibleTensors) {
      if (tensor.layer === undefined) continue;
      const list = layers.get(tensor.layer) ?? [];
      list.push(tensor);
      layers.set(tensor.layer, list);
    }
    return [...layers.entries()].sort(([left], [right]) => left - right);
  }, [visibleTensors]);
  const general = visibleTensors.filter((tensor) => tensor.layer === undefined);

  return (
    <div className="architecture-tree">
      <p className="tree-group-label">{manifest.architecture === "unknown" ? "TENSORS" : manifest.architecture.toUpperCase()}</p>
      {general.map((tensor) => <TensorButton key={tensor.name} tensor={tensor} selected={selectedTensor === tensor.name} onSelect={onSelect} />)}
      {byLayer.map(([layer, tensors]) => (
        <details className="layer-node" key={layer} open={byLayer.length <= 8}>
          <summary>Transformer block {layer}</summary>
          <div className="tensor-children">
            {tensors.map((tensor) => <TensorButton key={tensor.name} tensor={tensor} selected={selectedTensor === tensor.name} onSelect={onSelect} />)}
          </div>
        </details>
      ))}
      {manifest.architectureDetails?.layers && byLayer.length === 0 && !normalizedQuery && (
        <p className="tree-note">Configuration reports {manifest.architectureDetails.layers} layers. Tensor names did not identify layer indices.</p>
      )}
      {normalizedQuery && visibleTensors.length === 0 && <p className="tree-note">No tensor names match “{query}”.</p>}
    </div>
  );
}

function TensorButton({ tensor, selected, onSelect }: { tensor: TensorDescriptor; selected: boolean; onSelect: (tensor: TensorDescriptor) => void }) {
  return (
    <button type="button" className={`tensor-tree-item${selected ? " is-selected" : ""}`} onClick={() => onSelect(tensor)} title={tensor.name}>
      <span>{tensor.name}</span>
    </button>
  );
}

function TensorHistogram({ values }: { values: number[] }) {
  const maximum = Math.max(1, ...values);
  return (
    <div className="histogram" role="img" aria-label="Histogram of sampled tensor values">
      {values.map((value, index) => <span key={index} title={`${value} sampled values`} style={{ height: `${Math.max(2, (value / maximum) * 100)}%` }} />)}
    </div>
  );
}

function MetadataOverview({ report, selectedBytes }: { report: ModelReport; selectedBytes: number }) {
  const architecture = report.spec.modelType ?? report.spec.familyId;
  const attention = report.attentionLayout;
  return (
    <section className="model-overview metadata-overview" aria-label="Metadata-only model summary">
      <div className="overview-line"><span>Architecture</span><strong>{architecture}</strong></div>
      <div className="overview-line"><span>Parameters</span><strong>{report.parameterCount === null ? "Unknown" : FORMATTER.format(report.parameterCount)}</strong></div>
      <div className="overview-line"><span>Layers</span><strong>{report.layerCount === null ? "Unknown" : FORMATTER.format(report.layerCount)}</strong></div>
      <div className="overview-line"><span>Tensors</span><strong>{FORMATTER.format(report.tensorCount)}</strong></div>
      <div className="overview-line"><span>Selected files</span><strong>{formatBytes(selectedBytes)}</strong></div>
      <div className="overview-line"><span>Model family report</span><strong>{report.supportStatus}</strong></div>
      <div className="architecture-facts">
        <span>Query heads <b>{attention.queryHeads === null ? "Unknown" : FORMATTER.format(attention.queryHeads)}</b></span>
        <span>KV heads <b>{attention.kvHeads === null ? "Unknown" : FORMATTER.format(attention.kvHeads)}</b></span>
        <span>Head width <b>{attention.headDim === null ? "Unknown" : FORMATTER.format(attention.headDim)}</b></span>
        <span>Tensor storage bytes <b>{report.tensorBytes === null ? "Unknown" : formatBytes(report.tensorBytes)}</b></span>
      </div>
      <p className="model-support-copy">Metadata only: Alter read the config and Safetensors headers, not the weight payloads. A family match does not confirm that this model can run in the browser.</p>
      {report.warnings.length > 0 && <ul className="model-support-list">{report.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>}
    </section>
  );
}

function MemoryEstimateRows({ estimate }: { estimate: MemoryEstimate }) {
  const terms = [
    ["Weights", estimate.weights],
    ["KV cache", estimate.kvCache],
    ["Activations", estimate.activations],
    ["Hooks", estimate.hooks],
    ["Overhead", estimate.overhead],
  ] as const;
  return (
    <dl className="runtime-memory-terms" aria-label="Estimated memory terms">
      {terms.map(([label, term]) => <div key={label}><dt>{label}</dt><dd>{term.bytes === null ? "Unknown" : formatBytes(term.bytes)} · {term.confidence}</dd></div>)}
    </dl>
  );
}

export function MemoryEstimateAssumptions({ estimate, batchSize, contextLength }: {
  estimate: MemoryEstimate;
  batchSize: number;
  contextLength: number;
}) {
  const terms = [
    ["Weights", estimate.weights],
    ["KV cache", estimate.kvCache],
    ["Activations", estimate.activations],
    ["Hooks", estimate.hooks],
    ["Overhead", estimate.overhead],
  ] as const;
  const hasTermAssumptions = terms.some(([, term]) => term.assumptions.length > 0);
  const overallAssumptions = estimate.assumptions.length > 0
    ? estimate.assumptions.join(" ")
    : "No overall assumptions were reported.";

  return (
    <>
      <p className="runtime-estimate-visible-summary">
        Planning estimate for batch {FORMATTER.format(batchSize)} and context {FORMATTER.format(contextLength)} tokens; not measured device capacity or a fit guarantee. {overallAssumptions}
      </p>
      <details className="runtime-limits runtime-estimate-assumptions">
        <summary>How this estimate is calculated</summary>
        <ul aria-label="Memory estimate assumptions">
          {estimate.assumptions.map((assumption, index) => <li key={`overall-${index}`}><strong>Overall:</strong> {assumption}</li>)}
          {terms.flatMap(([label, term]) => term.assumptions.map((assumption, index) => (
            <li key={`${label}-${index}`}><strong>{label}:</strong> {assumption}</li>
          )))}
          {estimate.assumptions.length === 0 && !hasTermAssumptions && <li>No additional assumptions were reported.</li>}
        </ul>
      </details>
    </>
  );
}

function RuntimePanel({ profile, manifest, modelReport, memoryEstimate, metadataWarning, metadataOnlyReason, denseExecution, denseExecutionReason, gpt2Execution, gpt2ExecutionReason }: {
  profile: RuntimeProfile | null;
  manifest: ModelManifest | null;
  modelReport: ModelReport | null;
  memoryEstimate: MemoryEstimate | null;
  metadataWarning: string | null;
  metadataOnlyReason: string | null;
  denseExecution: DenseExecutionInfo | null;
  denseExecutionReason: string | null;
  gpt2Execution: Gpt2CpuExecutionInfo | null;
  gpt2ExecutionReason: string | null;
}) {
  const estimate = modelReport ? memoryEstimate?.totalBytes ?? null : null;
  const hasModel = manifest !== null || modelReport !== null;
  const browserExecutionAvailable = (denseExecution !== null || gpt2Execution !== null) && metadataOnlyReason === null;
  const verdict = assessBrowserModel(profile, estimate, browserExecutionAvailable);
  const verdictLabel = gpt2Execution
    ? "GPT-2 CPU ready"
    : metadataOnlyReason || (hasModel && !browserExecutionAvailable)
    ? "Metadata only"
    : verdict ? VERDICT_LABELS[verdict.code] : estimate === null ? "Incomplete estimate" : "Waiting for browser probe";
  const verdictReason = metadataOnlyReason
    ?? (gpt2Execution
      ? "GPT-2 runs on CPU with streamed F32 tensors; this path does not allocate WebGPU buffers."
      : hasModel && !browserExecutionAvailable
        ? modelReport?.spec.familyId === "gpt2" ? gpt2ExecutionReason ?? denseExecutionReason ?? "The selected GPT-2 files do not meet the browser CPU checks." : denseExecutionReason ?? "No browser execution adapter is supported for this model."
        : verdict?.reason ?? denseExecutionReason ?? (profile ? "Alter has not produced a complete model estimate." : "Enable browser testing to query adapter availability and per-resource limits."));
  return (
    <section className="runtime-panel" aria-labelledby="runtime-panel-title">
      <div className="section-title-row">
        <div><h3 id="runtime-panel-title">Browser runtime report</h3></div>
      </div>
      {hasModel ? (
        <div className="runtime-model-assessment" role="status" aria-live="polite">
          <div><span>Model-specific memory estimate</span><strong>{estimate === null ? "Unknown" : formatBytes(estimate)}</strong><span className={"runtime-source runtime-source-" + (estimate === null ? "unknown" : "estimate")}>{estimate === null ? "unknown" : "estimate"}</span></div>
          {gpt2Execution && <div><span>Streamed GPT-2 CPU peak</span><strong>{formatBytes(gpt2Execution.estimatedPeakBytes)}</strong><span className="runtime-source runtime-source-estimate">estimate</span></div>}
          <div><span>Browser verdict</span><strong>{verdictLabel}</strong></div>
          <p>{verdictReason}</p>
          {modelReport && memoryEstimate && <>
            <MemoryEstimateRows estimate={memoryEstimate} />
            <MemoryEstimateAssumptions
              estimate={memoryEstimate}
              batchSize={1}
              contextLength={Math.min(modelReport.spec.maxPositionEmbeddings ?? conservativeBrowserProfile.maxContextTokens, conservativeBrowserProfile.maxContextTokens)}
            />
          </>}
          {!modelReport && <p>A model-specific memory estimate needs a selected config.json. Alter does not infer available device memory.</p>}
          {metadataWarning && <p>{metadataWarning}</p>}
        </div>
      ) : (
        <p className="muted-copy runtime-intro">Load a local model to see its memory estimate and browser verdict. Device details appear after you enable browser testing.</p>
      )}
      {profile ? (
        <>
          <dl className="runtime-metrics">
            <RuntimeMetric label="WebGPU availability" value={profile.probe.available} format={(available) => available ? "Available" : "Unavailable"} />
            <RuntimeMetric label="Adapter vendor" value={profile.probe.adapterInfo.vendor} />
            <RuntimeMetric label="Adapter architecture" value={profile.probe.adapterInfo.architecture} />
            <RuntimeMetric label="shader-f16" value={profile.probe.features.shaderF16} format={(enabled) => enabled ? "Reported" : "Not reported"} />
            <RuntimeMetric label="Adapter probe time" value={profile.probe.elapsedMs} format={(milliseconds) => `${milliseconds.toFixed(1)} ms`} />
          </dl>
          <details className="runtime-limits">
            <summary>Reported per-resource limits and WebGPU specification defaults</summary>
            <dl>
              {Object.entries(profile.probe.limits).sort(([a], [b]) => a.localeCompare(b)).map(([name, reported]) => {
                const specificationDefault = profile.probe.specDefaults[name];
                return (
                  <div key={name}>
                    <dt>{name}</dt>
                    <dd>
                      <span>Adapter: {sourceValue(reported, (value) => formatDeviceLimit(name, value))}</span><SourceTag source={reported.source} />
                      <span>Spec default: {specificationDefault ? sourceValue(specificationDefault, (value) => formatDeviceLimit(name, value)) : "Not listed"}</span>
                      {specificationDefault && <SourceTag source={specificationDefault.source} />}
                    </dd>
                  </div>
                );
              })}
            </dl>
          </details>
          {profile.benchmark?.status === "completed" ? (
            <p className="runtime-benchmark" role="status" aria-live="polite">
              Fixed {profile.benchmark.config.matmulSize}×{profile.benchmark.config.matmulSize} matmul: <strong>{profile.benchmark.matmul.gflops.value?.toFixed(3) ?? "Unknown"} GFLOP/s</strong> <SourceTag source={profile.benchmark.matmul.gflops.source} />.
              Tiny causal prefill ({profile.benchmark.forward.tokens} tokens): <strong>{profile.benchmark.forward.tokensPerSecond.value?.toFixed(2) ?? "Unknown"} tokens/s</strong> <SourceTag source={profile.benchmark.forward.tokensPerSecond.source} />.
              {profile.benchmark.cached ? " Cached for this browser session." : " Measured in this browser session."} These rates describe fixed generated workloads and do not predict performance for the selected model.
            </p>
          ) : (
            <p className="runtime-benchmark" role="status" aria-live="polite">
              Fixed WebGPU benchmark {profile.benchmark?.status ?? "unavailable"}: {profile.benchmark?.reason ?? profile.benchmarkReason ?? "No WebGPU device was probed."}
            </p>
          )}
          <p className="runtime-caveat">WebGPU reports per-resource limits, not total free GPU memory. This page also cannot report memory available to a local native runner.</p>
        </>
      ) : (
        <p className="runtime-caveat">No WebGPU probe has run. Enable browser testing to check adapter support and per-resource limits. WebGPU does not reveal total free GPU memory.</p>
      )}
    </section>
  );
}

type WeightReport = WeightDiffReport | ConflictRadarReport;
type WeightReportRow = WeightDiffReport["tensors"][number] | ConflictRadarReport["tensors"][number];
const WEIGHT_COMPONENTS: CanonicalWeightComponent[] = ["embed", "attn_q", "attn_k", "attn_v", "attn_o", "attn_qkv", "mlp_gate", "mlp_up", "mlp_down", "mlp", "norm", "lm_head", "other"];
const MAX_WEIGHT_REPORT_IMPORT_BYTES = 32 * 1024 * 1024;
const MAX_RENDERED_REPORT_ROWS = 200;

function isConflictReport(report: WeightReport): report is ConflictRadarReport {
  return report.operation === "conflict-radar";
}

function reportMetrics(row: WeightReportRow): Record<string, number | string | null> | null {
  if (!row.metrics) return null;
  return row.metrics as unknown as Record<string, number | string | null>;
}

function metricValue(row: WeightReportRow, field: string): number | null {
  const metrics = reportMetrics(row);
  const value = metrics?.[field];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatMetric(value: number | null, digits = 4): string {
  return value === null ? "Undefined" : value.toPrecision(digits);
}

function formatOptionalMetric(value: number | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toPrecision(4) : "Undefined";
}

function reportNoiseFloor(row: WeightReportRow): number | null {
  const value = row.noiseFloorUsed;
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function heatCellValue(report: WeightReport, row: WeightReport["componentRollups"][number]): number | null {
  if (!row.metrics) return null;
  if (isConflictReport(report)) {
    const metrics = row.metrics as ConflictRadarReport["componentRollups"][number]["metrics"];
    return metrics?.signConflictRate ?? null;
  }
  const metrics = row.metrics as WeightDiffReport["componentRollups"][number]["metrics"];
  return metrics?.relativeL2Delta ?? null;
}

function heatCellColor(report: WeightReport, value: number | null): string {
  if (value === null) return "var(--chart-missing)";
  if (isConflictReport(report)) {
    const alpha = Math.min(0.82, 0.2 + Math.max(0, value) * 0.62);
    return `color-mix(in srgb, var(--chart-negative) ${Math.round(alpha * 100)}%, var(--surface-muted))`;
  }
  const alpha = Math.min(0.82, 0.2 + (value / (1 + value)) * 0.62);
  return `color-mix(in srgb, var(--chart-intervention) ${Math.round(alpha * 100)}%, var(--surface-muted))`;
}

function heatCellDescription(report: WeightReport, row: WeightReport["componentRollups"][number]): string {
  const layer = row.layerIndex === null ? "Global" : `Layer ${row.layerIndex}`;
  const values: string[] = [];
  if (isConflictReport(report)) {
    const metrics = row.metrics as ConflictRadarMetrics | undefined;
    if (!metrics) return `${layer}, ${row.component}: metrics unavailable`;
    values.push(
      `signConflictRate ${formatOptionalMetric(metrics.signConflictRate ?? undefined)}`,
      `activeOverlapFraction ${metrics.activeOverlapFraction.toPrecision(4)}`,
      `deltaCosineSimilarity ${formatOptionalMetric(metrics.deltaCosineSimilarity ?? undefined)}`,
      `relativeDeltaA ${metrics.relativeDeltaA.toPrecision(4)}`,
      `relativeDeltaB ${metrics.relativeDeltaB.toPrecision(4)}`,
      `magnitudeRatio ${metrics.magnitudeRatio.toPrecision(4)}`,
      `classification ${metrics.classification}`,
    );
  } else {
    const metrics = row.metrics as WeightDiffMetrics | undefined;
    if (!metrics) return `${layer}, ${row.component}: metrics unavailable`;
    values.push(
      `relativeL2Delta ${metrics.relativeL2Delta.toPrecision(4)}`,
      `cosineSimilarity ${formatOptionalMetric(metrics.cosineSimilarity ?? undefined)}`,
      `deltaL2 ${metrics.deltaL2.toPrecision(4)}`,
      `changedFraction ${metrics.changedFraction.toPrecision(4)}`,
    );
  }
  const headDetails = (report.headSlices ?? [])
    .filter((head) => head.layerIndex === row.layerIndex && head.component === row.component)
    .slice(0, 12)
    .map((head) => {
      if (isConflictReport(report)) {
        const metrics = head.metrics as ConflictRadarMetrics;
        return `head ${head.headIndex} signConflictRate ${formatOptionalMetric(metrics.signConflictRate ?? undefined)}, overlap ${metrics.activeOverlapFraction.toPrecision(4)}`;
      }
      const metrics = head.metrics as WeightDiffMetrics;
      return `head ${head.headIndex} relativeL2Delta ${metrics.relativeL2Delta.toPrecision(4)}, cosine ${formatOptionalMetric(metrics.cosineSimilarity ?? undefined)}`;
    });
  return `${layer}, ${row.component}: ${values.join("; ")}; ${row.matchedElementCount} compared elements; ${row.tensorCount} tensors${headDetails.length ? `; head slices: ${headDetails.join("; ")}` : ""}`;
}

function escapeXml(value: string): string {
  return value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&apos;");
}

function heatmapSvg(report: WeightReport): string {
  const rollups = report.componentRollups.slice().sort((a, b) => (a.layerIndex ?? -1) - (b.layerIndex ?? -1) || a.component.localeCompare(b.component));
  const numericLayers = [...new Set(rollups.map((item) => item.layerIndex).filter((layer): layer is number => layer !== null))].slice(0, 64);
  const layers: Array<number | null> = [...(rollups.some((item) => item.layerIndex === null) ? [null] : []), ...numericLayers];
  const components = [...new Set(rollups.map((item) => item.component))].sort();
  const cellWidth = 82;
  const cellHeight = 22;
  const marginLeft = 120;
  const marginTop = 44;
  const width = marginLeft + components.length * cellWidth + 16;
  const height = marginTop + layers.length * cellHeight + 38;
  const cells = layers.flatMap((layer, rowIndex) => components.map((component, columnIndex) => {
    const rollup = rollups.find((item) => item.layerIndex === layer && item.component === component);
    if (!rollup) return "";
    const value = heatCellValue(report, rollup);
    return `<g><rect x="${marginLeft + columnIndex * cellWidth}" y="${marginTop + rowIndex * cellHeight}" width="${cellWidth - 2}" height="${cellHeight - 2}" rx="2" fill="${value === null ? "#d2d0c8" : isConflictReport(report) ? "#bb5034" : "#c24729"}" fill-opacity="${value === null ? "0.22" : Math.min(0.9, 0.18 + (isConflictReport(report) ? value : value / (1 + value)) * 0.72).toFixed(3)}"><title>${escapeXml(heatCellDescription(report, rollup))}</title></rect></g>`;
  })).join("");
  const headers = components.map((component, index) => `<text x="${marginLeft + index * cellWidth + 3}" y="32" font-family="monospace" font-size="9" fill="#51554f">${escapeXml(component)}</text>`).join("");
  const rowLabels = layers.map((layer, index) => `<text x="12" y="${marginTop + index * cellHeight + 14}" font-family="monospace" font-size="10" fill="#51554f">${escapeXml(layer === null ? "Global" : `Layer ${layer}`)}</text>`).join("");
  const title = isConflictReport(report) ? "Conflict radar · sign conflict rate" : "Weight diff · relative L2 delta";
  const sourceCaption = [report.sources.base.location, ...(isConflictReport(report) ? [report.sources.modelA.location, report.sources.modelB.location] : [report.sources.target.location])].join(" · ");
  const provenance = `Alter ${report.alterCommit} · report τ ${report.noiseFloorPolicy.tau.toExponential(2)} · ${sourceCaption}`.slice(0, 240);
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"><rect width="100%" height="100%" fill="#fffefa"/><text x="12" y="18" font-family="sans-serif" font-size="11" font-weight="600" fill="#20221f">${title}</text>${headers}${rowLabels}${cells}<text x="12" y="${height - 8}" font-family="monospace" font-size="8" fill="#51554f">${escapeXml(provenance)}</text></svg>`;
}

function WeightReportResult({ report, filters }: {
  report: WeightReport;
  filters: string;
}) {
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<"name" | "layer" | "change">("change");
  const [descending, setDescending] = useState(true);
  const [selectedLayer, setSelectedLayer] = useState<number | "global" | null>(null);
  const [selectedComponent, setSelectedComponent] = useState<CanonicalWeightComponent | null>(null);
  const rows = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    const visible = report.tensors.filter((row) => (!normalized || row.name.toLowerCase().includes(normalized))
      && (selectedLayer === null || (selectedLayer === "global" ? row.layerIndex === undefined || row.layerIndex === null : row.layerIndex === selectedLayer))
      && (selectedComponent === null || row.component === selectedComponent));
    return visible.sort((a, b) => {
      let delta = 0;
      if (sortKey === "name") delta = a.name.localeCompare(b.name);
      else if (sortKey === "layer") delta = (a.layerIndex ?? -1) - (b.layerIndex ?? -1);
      else delta = (metricValue(a, isConflictReport(report) ? "signConflictRate" : "relativeL2Delta") ?? -1)
        - (metricValue(b, isConflictReport(report) ? "signConflictRate" : "relativeL2Delta") ?? -1);
      return descending ? -delta : delta;
    });
  }, [report, query, selectedLayer, selectedComponent, sortKey, descending]);

  const downloadJson = () => downloadBlob(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }), `alter-${report.operation}-report.json`);
  const downloadSvg = () => downloadBlob(new Blob([heatmapSvg(report)], { type: "image/svg+xml;charset=utf-8" }), `alter-${report.operation}-heatmap.svg`);
  const toggleSort = (key: "name" | "layer" | "change") => {
    if (key === sortKey) setDescending((current) => !current);
    else { setSortKey(key); setDescending(key !== "name"); }
  };
  const visibleRows = rows.slice(0, MAX_RENDERED_REPORT_ROWS);
  const sortedHeatmapRollups = report.componentRollups.slice().sort((a, b) => (a.layerIndex ?? -1) - (b.layerIndex ?? -1) || a.component.localeCompare(b.component));
  const shownHeatmapLayers = [...new Set(sortedHeatmapRollups.map((item) => item.layerIndex).filter((layer): layer is number => layer !== null))].slice(0, 64);
  const visibleHeatmapRollups = sortedHeatmapRollups.filter((item) => item.layerIndex === null || shownHeatmapLayers.includes(item.layerIndex));
  const heatComponents = [...new Set(visibleHeatmapRollups.map((item) => item.component))].sort();
  const heatLayers: Array<number | null> = [
    ...(visibleHeatmapRollups.some((item) => item.layerIndex === null) ? [null] : []),
    ...shownHeatmapLayers,
  ];
  const heatCellWidth = 112;
  const heatCellHeight = 37;
  const heatLeft = 126;
  const heatTop = 38;
  const heatWidth = heatLeft + heatComponents.length * heatCellWidth + 8;
  const heatHeight = heatTop + heatLayers.length * heatCellHeight + 8;
  const toggleHeatmapCell = (item: WeightReport["componentRollups"][number]) => {
    const layerKey = item.layerIndex === null ? "global" : item.layerIndex;
    const nextLayer = selectedLayer === layerKey ? null : layerKey;
    const nextComponent = selectedComponent === item.component ? null : item.component;
    setSelectedLayer(nextLayer);
    setSelectedComponent(nextComponent);
  };
  const primarySource = report.sources.base;
  const otherSources = isConflictReport(report) ? [report.sources.modelA, report.sources.modelB] : [report.sources.target];
  const renderedHeadSlices = (report.headSlices ?? []).slice(0, MAX_RENDERED_REPORT_ROWS).map((head, index) => {
    const leading = <><td>{head.layerIndex}</td><td>{head.component}</td><td>{head.headIndex}</td><td title={head.tensorName}>{head.tensorName}</td></>;
    return isConflictReport(report)
      ? <tr key={`${head.tensorName}-${head.headIndex}-${index}`}>{leading}{(() => {
        const metrics = head.metrics as ConflictRadarMetrics;
        return <><td>{formatOptionalMetric(metrics.signConflictRate ?? undefined)}</td><td>{metrics.activeOverlapFraction.toPrecision(4)}</td><td>{formatOptionalMetric(metrics.deltaCosineSimilarity ?? undefined)}</td></>;
      })()}</tr>
      : <tr key={`${head.tensorName}-${head.headIndex}-${index}`}>{leading}{(() => {
        const metrics = head.metrics as WeightDiffMetrics;
        return <><td>{metrics.relativeL2Delta.toPrecision(4)}</td><td>{formatOptionalMetric(metrics.cosineSimilarity ?? undefined)}</td><td>{metrics.changedFraction.toPrecision(4)}</td></>;
      })()}</tr>;
  });

  return (
    <section className="weight-report" aria-label="Weight analysis report">
      <div className="section-title-row">
        <div><h3>{isConflictReport(report) ? "Conflict radar report" : "Weight diff report"}</h3><p className="weight-report-meta">Schema {report.schemaVersion} · Alter commit <code>{report.alterCommit}</code> · {new Date(report.createdUtc).toLocaleString()}</p></div>
        <div className="weight-report-actions"><button className="text-button" type="button" onClick={downloadJson}>Download JSON</button><button className="text-button" type="button" onClick={downloadSvg}>Download heatmap SVG</button></div>
      </div>
      <p className="weight-report-assumptions">
        {isConflictReport(report) ? "Conflict labels are weight-geometry heuristics; they do not estimate merge quality." : "Weight differences describe stored parameters and do not establish behavioral change."}
        {" "}Noise floor policy: {report.noiseFloorPolicy.description} Report τ = <code>{report.noiseFloorPolicy.tau.toExponential(2)}</code>.
        {report.noiseFloorPolicy.override !== undefined ? ` Explicit override ${report.noiseFloorPolicy.override.toExponential(2)}.` : " Per-tensor values use the largest dtype default for each comparison."}
      </p>
      <div className="weight-report-provenance">
        <div><strong>Base</strong><span>{primarySource.location}</span><small>{primarySource.kind} · {primarySource.shardCount} shard{primarySource.shardCount === 1 ? "" : "s"}</small></div>
        {otherSources.map((source, index) => <div key={`${source.location}-${index}`}><strong>{isConflictReport(report) ? `Model ${index === 0 ? "A" : "B"}` : "Target"}</strong><span>{source.location}</span><small>{source.kind} · {source.shardCount} shard{source.shardCount === 1 ? "" : "s"}</small></div>)}
        <div><strong>Read</strong><span>{formatBytes(report.limitsApplied.bytesRead)} actual bytes</span><small>Accounted decoded chunk estimate {formatBytes(report.limitsApplied.peakDecodedBytes)} · configured chunk cap {formatBytes(report.limitsApplied.maxDecodedBytes)}. Neither value measures total browser process memory.</small></div>
      </div>
      <div className="weight-report-summary">
        <span>{FORMATTER.format(report.summary.matchedTensorCount)} matched</span>
        <span>{FORMATTER.format(report.summary.vocabResizedTensorCount)} vocabulary resized</span>
        <span>{FORMATTER.format(report.summary.shapeMismatchTensorCount)} shape mismatch</span>
        <span>{FORMATTER.format(report.summary.skippedUnsupportedDtypeCount)} dtype skipped</span>
        <span>{FORMATTER.format(report.summary.skippedNonFiniteValuesCount)} non-finite skipped</span>
        {isConflictReport(report) && <>
          <span>{FORMATTER.format(report.summary.missingInModelACount)} missing in Model A</span>
          <span>{FORMATTER.format(report.summary.missingInModelBCount)} missing in Model B</span>
        </>}
      </div>
      {report.warnings.map((warning, index) => <p className="weight-report-warning" key={`${warning.code}-${warning.tensorName ?? index}`}>{warning.code}: {warning.message}</p>)}
      <h4>Layer by component</h4>
      {report.componentRollups.length > 0 ? (
        <div className="weight-heatmap-scroll" role="group" aria-label={isConflictReport(report) ? "Interactive layer by component sign-conflict heatmap" : "Interactive layer by component relative L2 heatmap"}>
          <svg className="weight-heatmap-svg" width={heatWidth} height={heatHeight} viewBox={`0 0 ${heatWidth} ${heatHeight}`} role="group" aria-label={isConflictReport(report) ? "Layer by component sign conflict rate. Focus a cell for exact conflict, overlap, cosine, magnitude ratio, and head slice metrics." : "Layer by component relative L2 delta. Focus a cell for exact delta, cosine, changed fraction, and head slice metrics."}>
            <text x="8" y="18" className="heatmap-title">{isConflictReport(report) ? "Sign conflict rate" : "Relative L2 delta"}</text>
            {heatComponents.map((component, column) => <text key={component} x={heatLeft + column * heatCellWidth + 5} y="29" className="heatmap-axis-label">{component}</text>)}
            {heatLayers.map((layer, rowIndex) => {
              const layerRollups = visibleHeatmapRollups.filter((item) => item.layerIndex === layer);
              return <g key={layer === null ? "global" : `layer-${layer}`}>
                <text x="8" y={heatTop + rowIndex * heatCellHeight + 21} className="heatmap-axis-label">{layer === null ? "Global" : `Layer ${layer}`}</text>
                {heatComponents.map((component, columnIndex) => {
                  const item = layerRollups.find((rollup) => rollup.component === component);
                  const value = item ? heatCellValue(report, item) : null;
                  const description = item ? heatCellDescription(report, item) : `${layer === null ? "Global" : `Layer ${layer}`}, ${component}: no component rollup`;
                  const x = heatLeft + columnIndex * heatCellWidth;
                  const y = heatTop + rowIndex * heatCellHeight;
                  const selected = !!item && (selectedLayer === (layer === null ? "global" : layer) || selectedComponent === component);
                  const fill = heatCellColor(report, value);
                  const opacity = value === null ? 0.24 : isConflictReport(report) ? Math.min(0.9, 0.2 + value * 0.62) : Math.min(0.9, 0.2 + (value / (1 + value)) * 0.62);
                  return <g key={`${layer}-${component}`}>
                    <rect x={x} y={y} width={heatCellWidth - 4} height={heatCellHeight - 4} rx="2" fill={fill} fillOpacity={opacity} stroke={selected ? "var(--wb-ink)" : "var(--wb-line)"} strokeWidth={selected ? 2 : 1} />
                    {item ? <rect x={x} y={y} width={heatCellWidth - 4} height={heatCellHeight - 4} rx="2" fill="transparent" stroke="transparent" role="button" tabIndex={0} aria-label={`${description}; ${item.tensorCount} tensors`} aria-pressed={selected} onClick={() => toggleHeatmapCell(item)} onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); toggleHeatmapCell(item); }
                    }}><title>{description}</title></rect> : null}
                    <text x={x + (heatCellWidth - 4) / 2} y={y + 22} textAnchor="middle" className="heatmap-cell-value" aria-hidden="true">{value === null ? "—" : value.toPrecision(3)}</text>
                  </g>;
                })}
              </g>;
            })}
          </svg>
          {sortedHeatmapRollups.length > visibleHeatmapRollups.length && <p>Heatmap shows the first 64 layers plus global components. The tensor table retains the full report.</p>}
        </div>
      ) : <p className="muted-copy">No component rollups were found in the selected report.</p>}
      <div className="section-title-row weight-table-heading"><div><h4>Tensor measurements</h4></div><button type="button" className="text-button" onClick={() => { setSelectedLayer(null); setSelectedComponent(null); }}>Clear heatmap filter</button></div>
      <div className="weight-table-controls">
        <label htmlFor="weight-report-search">Filter tensor names</label>
        <input id="weight-report-search" type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search tensor name" />
        <span>{selectedLayer === null ? "All layers" : selectedLayer === "global" ? "Global tensors" : `Layer ${selectedLayer}`}{selectedComponent ? ` · ${selectedComponent}` : ""}</span>
      </div>
      <div className="weight-table-scroll">
        <table className="weight-table">
          <thead><tr>
            <th><button type="button" onClick={() => toggleSort("name")}>Tensor name</button></th>
            <th><button type="button" onClick={() => toggleSort("layer")}>Layer</button></th>
            <th>Status</th><th>Missing sources</th><th>Shape</th><th>Added vocabulary rows</th><th>Dtype</th>
            {isConflictReport(report) ? <><th>Sign conflicts</th><th>Delta cosine</th><th>A/B ratio</th><th>Geometry label</th></> : <><th>Relative L2</th><th>Cosine</th><th>Changed fraction</th></>}<th>τ used</th>
          </tr></thead>
          <tbody>{visibleRows.map((row) => {
            const shape = isConflictReport(report)
              ? (() => { const item = row as ConflictRadarReport["tensors"][number]; return `${item.baseShape?.join("×") ?? "—"} / ${item.modelAShape?.join("×") ?? "—"} / ${item.modelBShape?.join("×") ?? "—"}`; })()
              : (() => { const item = row as WeightDiffReport["tensors"][number]; return `${item.baseShape?.join("×") ?? "—"} / ${item.targetShape?.join("×") ?? "—"}`; })();
            const dtypes = isConflictReport(report)
              ? (() => { const item = row as ConflictRadarReport["tensors"][number]; return [item.baseDtype, item.modelADtype, item.modelBDtype].filter(Boolean).join(" / "); })()
              : (() => { const item = row as WeightDiffReport["tensors"][number]; return [item.baseDtype, item.targetDtype].filter(Boolean).join(" / "); })();
            const noise = reportNoiseFloor(row);
            const missingSources = "missingSources" in row ? row.missingSources ?? [] : [];
            const missingLabel = isConflictReport(report)
              ? missingSources.map((source) => source === "modelA" ? "Model A" : source === "modelB" ? "Model B" : "Base").join(", ")
              : row.status === "missingInBase" ? "Base" : row.status === "missingInTarget" ? "Target" : "";
            const addedRows = row.status !== "vocabResized" ? "—" : isConflictReport(report)
              ? (() => { const item = row as ConflictRadarReport["tensors"][number]; return `Base ${item.addedRowsBase ?? 0} · A ${item.addedRowsModelA ?? 0} · B ${item.addedRowsModelB ?? 0}`; })()
              : (() => { const item = row as WeightDiffReport["tensors"][number]; return `Base ${item.addedRowsBase ?? 0} · Target ${item.addedRowsTarget ?? 0}`; })();
            return <tr key={row.name}>
              <th scope="row" title={row.name}>{row.name}</th><td>{row.layerIndex ?? "Global"}</td><td>{row.status}</td><td>{missingLabel || "—"}</td><td>{shape}</td><td>{addedRows}</td><td>{dtypes || "—"}</td>
              {isConflictReport(report) ? <><td>{formatMetric(metricValue(row, "signConflictRate"))}</td><td>{formatMetric(metricValue(row, "deltaCosineSimilarity"))}</td><td>{formatMetric(metricValue(row, "magnitudeRatio"))}</td><td>{String(reportMetrics(row)?.classification ?? "—")}</td></> : <><td>{formatMetric(metricValue(row, "relativeL2Delta"))}</td><td>{formatMetric(metricValue(row, "cosineSimilarity"))}</td><td>{formatMetric(metricValue(row, "changedFraction"))}</td></>}
              <td className="weight-noise-floor">{noise === null ? "—" : noise.toExponential(1)}</td>
            </tr>;
          })}</tbody>
        </table>
      </div>
      <p className="weight-table-note">Showing {Math.min(visibleRows.length, MAX_RENDERED_REPORT_ROWS)} of {FORMATTER.format(rows.length)} filtered tensors. The table is bounded to {MAX_RENDERED_REPORT_ROWS} rendered rows. {filters || "No input filters recorded in this report."}</p>
      {!!report.headSlices?.length && <details className="weight-advisory weight-head-slices">
        <summary>Attention head slices ({report.headSlices.length})</summary>
        <p>Head-level rows are present in this report. Metrics describe the selected tensor slices and use the report’s stated noise floor.</p>
        <div className="weight-table-scroll">
          <table className="weight-table">
            <thead><tr><th>Layer</th><th>Component</th><th>Head</th><th>Tensor</th>{isConflictReport(report) ? <><th>Sign conflict</th><th>Active overlap</th><th>Delta cosine</th></> : <><th>Relative L2</th><th>Cosine</th><th>Changed fraction</th></>}</tr></thead>
            <tbody>{renderedHeadSlices}</tbody>
          </table>
        </div>
        {report.headSlices.length > MAX_RENDERED_REPORT_ROWS && <p>Showing {MAX_RENDERED_REPORT_ROWS} of {report.headSlices.length} head slices in the browser. The JSON download retains all {report.headSlices.length} slices.</p>}
      </details>}
      {report.mergeAdvisory.recommendations.length > 0 && <details className="weight-advisory"><summary>Diagnostic weight-geometry notes ({report.mergeAdvisory.recommendations.length})</summary><p>{report.mergeAdvisory.summary}</p><ul>{report.mergeAdvisory.recommendations.slice(0, 20).map((recommendation, index) => <li key={`${recommendation.kind}-${recommendation.tensorName ?? index}`}>{recommendation.explanation}</li>)}</ul></details>}
    </section>
  );
}

function parseWeightFileSet(files: File[], label: string): BrowserCheckpointSelection {
  const configurations = files.filter((file) => file.name.toLowerCase() === "config.json");
  const indexes = files.filter((file) => file.name.toLowerCase() === "model.safetensors.index.json");
  const weights = files.filter((file) => file.name.toLowerCase().endsWith(".safetensors"));
  if (configurations.length > 1 || indexes.length > 1) throw new Error(`${label}: select at most one config.json and one Safetensors index.`);
  if (!weights.length) throw new Error(`${label}: select at least one .safetensors file, or enter a remote URL.`);
  if (weights.length > 64) throw new Error(`${label}: browser analysis accepts at most 64 Safetensors shards per checkpoint.`);
  return { files: weights, ...(configurations[0] ? { configurationFile: configurations[0] } : {}), ...(indexes[0] ? { indexFile: indexes[0] } : {}), label };
}

function makeSyntheticSafetensors(label: string, tensors: Array<{ name: string; values: number[] }>): BrowserCheckpointSelection {
  let offset = 0;
  const payload = new Uint8Array(tensors.reduce((total, tensor) => total + tensor.values.length * 4, 0));
  const payloadView = new DataView(payload.buffer);
  const header: Record<string, { dtype: "F32"; shape: [2, 2]; data_offsets: [number, number] }> = {};
  for (const tensor of tensors) {
    if (tensor.values.length !== 4 || tensor.values.some((value) => !Number.isFinite(value))) throw new Error("The bundled synthetic fixture is invalid.");
    const start = offset;
    for (const value of tensor.values) {
      payloadView.setFloat32(offset, value, true);
      offset += 4;
    }
    header[tensor.name] = { dtype: "F32", shape: [2, 2], data_offsets: [start, offset] };
  }
  const serialized = new TextEncoder().encode(JSON.stringify(header));
  const paddedLength = Math.ceil(serialized.byteLength / 8) * 8;
  const headerBytes = new Uint8Array(paddedLength);
  headerBytes.fill(0x20);
  headerBytes.set(serialized);
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  const file = new File([prefix, headerBytes, payload], `${label.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.safetensors`, { type: "application/octet-stream" });
  return { files: [file], label: `${label} · bundled synthetic fixture` };
}

function bundledSyntheticRadarSelections(): [BrowserCheckpointSelection, BrowserCheckpointSelection, BrowserCheckpointSelection] {
  const projection = "model.layers.0.self_attn.q_proj.weight";
  const embedding = "model.embed_tokens.weight";
  return [
    makeSyntheticSafetensors("base", [{ name: projection, values: [0.2, -0.1, 0.4, 0.3] }, { name: embedding, values: [0.1, 0.2, -0.2, 0.3] }]),
    makeSyntheticSafetensors("model-a", [{ name: projection, values: [0.5, -0.1, 0.2, 0.3] }, { name: embedding, values: [0.1, 0.25, -0.2, 0.3] }]),
    makeSyntheticSafetensors("model-b", [{ name: projection, values: [-0.1, 0.1, 0.4, 0.0] }, { name: embedding, values: [0.1, 0.2, -0.2, 0.35] }]),
  ];
}

function WeightAnalysisPanel({ client, workerReady, busy, setBusy }: {
  client: BrowserWorkerClient | null;
  workerReady: boolean;
  busy: string | null;
  setBusy: (value: string | null) => void;
}) {
  const [mode, setMode] = useState<"diff" | "radar" | "load">("diff");
  const [baseFiles, setBaseFiles] = useState<File[]>([]);
  const [targetFiles, setTargetFiles] = useState<File[]>([]);
  const [modelAFiles, setModelAFiles] = useState<File[]>([]);
  const [modelBFiles, setModelBFiles] = useState<File[]>([]);
  const [urls, setUrls] = useState({ base: "", target: "", modelA: "", modelB: "" });
  const [configUrls, setConfigUrls] = useState({ base: "", target: "", modelA: "", modelB: "" });
  const [layerFilter, setLayerFilter] = useState("");
  const [componentFilter, setComponentFilter] = useState<CanonicalWeightComponent[]>([]);
  const [nameFilter, setNameFilter] = useState("");
  const [noiseFloor, setNoiseFloor] = useState("");
  const [remoteLimitMiB, setRemoteLimitMiB] = useState("256");
  const [report, setReport] = useState<WeightReport | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [progress, setProgress] = useState<string | null>(null);
  const basePicker = useRef<HTMLInputElement>(null);
  const targetPicker = useRef<HTMLInputElement>(null);
  const modelAPicker = useRef<HTMLInputElement>(null);
  const modelBPicker = useRef<HTMLInputElement>(null);
  const reportPicker = useRef<HTMLInputElement>(null);
  const activeRequest = useRef<string | null>(null);

  const pickFiles = (setter: (files: File[]) => void) => (event: React.ChangeEvent<HTMLInputElement>) => {
    setter(Array.from(event.target.files ?? []));
    event.target.value = "";
    setMessage(null);
  };

  const makeSelection = (key: keyof typeof urls, files: File[], label: string): BrowserCheckpointSelection => {
    const url = urls[key].trim();
    if (url) {
      if (files.length) throw new Error(`${label}: clear the selected local files or empty the URL before starting.`);
      const indexUrl = /(?:^|\/)model\.safetensors\.index\.json(?:[?#].*)?$/i.test(url) ? url : undefined;
      return { url, ...(indexUrl ? { indexUrl } : {}), ...(configUrls[key].trim() ? { configurationUrl: configUrls[key].trim() } : {}), label };
    }
    return parseWeightFileSet(files, label);
  };

  const readReport = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (file.size > MAX_WEIGHT_REPORT_IMPORT_BYTES) { setMessage(`JSON reports above ${formatBytes(MAX_WEIGHT_REPORT_IMPORT_BYTES)} are rejected before reading.`); return; }
    try {
      const input: unknown = parseJsonRejectingDuplicateKeys(await file.text());
      if (!input || typeof input !== "object" || Array.isArray(input)) throw new Error("Choose a versioned Alter Weight Diff or Conflict Radar JSON report.");
      const operation = (input as { operation?: unknown }).operation;
      const validation = operation === "weight-diff" ? validateWeightDiffReport(input)
        : operation === "conflict-radar" ? validateConflictRadarReport(input)
          : null;
      if (!validation) throw new Error("Choose a versioned Alter Weight Diff or Conflict Radar JSON report.");
      if (!validation.valid || !validation.value) throw new Error(`Report validation failed: ${validation.errors.slice(0, 4).map((item) => `${item.path} ${item.message}`).join("; ")}`);
      setReport(validation.value);
      setMode("load");
      setMessage("Validated report loaded in this browser. Report loading does not read model weights or contact a source URL.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Report could not be loaded.");
    }
  };

  const runAnalysis = async (preset?: { mode: "diff" | "radar"; selections: BrowserCheckpointSelection[] }) => {
    if (!client || !workerReady || busy) return;
    const analysisMode = preset?.mode ?? (mode === "radar" ? "radar" : "diff");
    let options: BrowserWeightAnalysisOptions;
    try {
      let selections = preset?.selections;
      if (preset) {
        options = {};
      } else {
        const layers = layerFilter.trim()
          ? layerFilter.split(",").map((value) => Number(value.trim()))
          : undefined;
        if (layers?.some((layer) => !Number.isSafeInteger(layer) || layer < 0)) throw new Error("Layer filter must be comma-separated non-negative integers.");
        const parsedNoise = noiseFloor.trim() ? Number(noiseFloor) : undefined;
        if (parsedNoise !== undefined && (!Number.isFinite(parsedNoise) || parsedNoise <= 0 || parsedNoise > 1)) throw new Error("Noise floor must be greater than zero and at most one.");
        const remoteBytes = Number(remoteLimitMiB) * 1024 * 1024;
        if (!Number.isSafeInteger(remoteBytes) || remoteBytes < 1024 * 1024 || remoteBytes > 3_000_000_000) throw new Error("Remote byte cap must be between 1 MiB and 3,000,000,000 bytes.");
        options = {
          ...(layers?.length ? { layers } : {}),
          ...(componentFilter.length ? { components: componentFilter } : {}),
          ...(nameFilter.trim() ? { tensorPatterns: [nameFilter.trim()] } : {}),
          ...(parsedNoise === undefined ? {} : { noiseFloor: parsedNoise }),
          maxRemoteBytes: remoteBytes,
        };
        selections = analysisMode === "diff"
          ? [makeSelection("base", baseFiles, "Base"), makeSelection("target", targetFiles, "Target")]
          : [makeSelection("base", baseFiles, "Base"), makeSelection("modelA", modelAFiles, "Model A"), makeSelection("modelB", modelBFiles, "Model B")];
      }
      if (!selections) throw new Error("Checkpoint selection is incomplete.");
      const id = requestId();
      activeRequest.current = id;
      setReport(null);
      setMessage(null);
      setProgress("Preparing bounded tensor reads");
      setBusy(analysisMode === "diff" ? "Comparing checkpoint weights" : "Comparing three checkpoints");
      const response = analysisMode === "diff"
        ? await client.request({ id, type: "RUN_WEIGHT_DIFF", base: selections[0]!, target: selections[1]!, options }, (item) => setProgress(`${item.phase} · ${item.completedSteps ?? 0} of ${item.totalSteps ?? 0}`))
        : await client.request({ id, type: "RUN_CONFLICT_RADAR", base: selections[0]!, modelA: selections[1]!, modelB: selections[2]!, options }, (item) => setProgress(`${item.phase} · ${item.completedSteps ?? 0} of ${item.totalSteps ?? 0}`));
      if (response.type === "CANCELLED") { setProgress("Weight analysis cancelled"); return; }
      const raw = response.type === "WEIGHT_DIFF_REPORT" || response.type === "CONFLICT_RADAR_REPORT" ? response.report : null;
      if (!raw) throw new Error("The worker returned an unexpected weight analysis response.");
      const validation = raw.operation === "weight-diff" ? validateWeightDiffReport(raw)
        : raw.operation === "conflict-radar" ? validateConflictRadarReport(raw) : null;
      if (!validation?.valid || !validation.value) throw new Error("The browser produced a report that failed its shared schema validation.");
      setReport(validation.value);
      setMode(validation.value.operation === "weight-diff" ? "diff" : "radar");
      setMessage(null);
      setProgress(null);
    } catch (error) {
      setMessage(error instanceof BrowserWorkerError ? `${error.code}: ${error.message}` : error instanceof Error ? error.message : "Weight analysis failed.");
      setProgress(null);
    } finally {
      activeRequest.current = null;
      setBusy(null);
    }
  };

  const runBundledSyntheticFixture = () => {
    const selections = bundledSyntheticRadarSelections();
    setMode("radar");
    setBaseFiles(selections[0].files as File[]);
    setModelAFiles(selections[1].files as File[]);
    setModelBFiles(selections[2].files as File[]);
    setTargetFiles([]);
    setUrls({ base: "", target: "", modelA: "", modelB: "" });
    setConfigUrls({ base: "", target: "", modelA: "", modelB: "" });
    void runAnalysis({ mode: "radar", selections });
  };

  const cancelAnalysis = async () => {
    if (!client || !activeRequest.current) return;
    const targetRequestId = activeRequest.current;
    try { await client.request({ id: requestId(), type: "CANCEL_EXPERIMENT", targetRequestId }); }
    catch (error) { setMessage(error instanceof Error ? error.message : "Could not cancel the analysis."); }
  };

  const selectedFilesBySource = { base: baseFiles, target: targetFiles, modelA: modelAFiles, modelB: modelBFiles };
  const clearFilesBySource = { base: () => setBaseFiles([]), target: () => setTargetFiles([]), modelA: () => setModelAFiles([]), modelB: () => setModelBFiles([]) };
  const remoteFields = (key: keyof typeof urls, label: string) => <div className="weight-source-fields">
    <label htmlFor={`weight-source-${key}`}>{label} Safetensors file or index URL</label>
    <input id={`weight-source-${key}`} type="url" value={urls[key]} onChange={(event) => setUrls((current) => ({ ...current, [key]: event.target.value }))} placeholder="https://host/path/model.safetensors" />
    {selectedFilesBySource[key].length > 0 && <button className="text-button" type="button" onClick={clearFilesBySource[key]}>Clear {selectedFilesBySource[key].length} selected local file{selectedFilesBySource[key].length === 1 ? "" : "s"}</button>}
    <label htmlFor={`weight-config-${key}`}>{label} config.json URL (optional fingerprint)</label>
    <input id={`weight-config-${key}`} type="url" value={configUrls[key]} onChange={(event) => setConfigUrls((current) => ({ ...current, [key]: event.target.value }))} placeholder="https://host/path/config.json" />
  </div>;

  return (
    <section className="weight-analysis-section" aria-labelledby="weight-analysis-title">
      <div className="section-title-row"><div><h3 id="weight-analysis-title">Weight Diff &amp; Conflict Radar</h3><p className="muted-copy">Compare selected tensors in bounded chunks. Analysis reads weights locally or from explicit HTTP Range URLs; it does not run a model.</p></div></div>
      <div className="weight-mode-tabs" role="group" aria-label="Weight analysis mode">
        <button type="button" aria-pressed={mode === "diff"} className={mode === "diff" ? "is-active" : ""} onClick={() => setMode("diff")}>2-way diff</button>
        <button type="button" aria-pressed={mode === "radar"} className={mode === "radar" ? "is-active" : ""} onClick={() => setMode("radar")}>3-way conflict radar</button>
        <button type="button" aria-pressed={mode === "load"} className={mode === "load" ? "is-active" : ""} onClick={() => { setMode("load"); reportPicker.current?.click(); }}>Load JSON report</button>
      </div>
      <input ref={basePicker} type="file" multiple accept=".safetensors,.json" className="visually-hidden" tabIndex={-1} aria-label="Choose local base Safetensors shards, optional config.json and index" onChange={pickFiles(setBaseFiles)} />
      <input ref={targetPicker} type="file" multiple accept=".safetensors,.json" className="visually-hidden" tabIndex={-1} aria-label="Choose local target Safetensors shards, optional config.json and index" onChange={pickFiles(setTargetFiles)} />
      <input ref={modelAPicker} type="file" multiple accept=".safetensors,.json" className="visually-hidden" tabIndex={-1} aria-label="Choose local Model A Safetensors shards, optional config.json and index" onChange={pickFiles(setModelAFiles)} />
      <input ref={modelBPicker} type="file" multiple accept=".safetensors,.json" className="visually-hidden" tabIndex={-1} aria-label="Choose local Model B Safetensors shards, optional config.json and index" onChange={pickFiles(setModelBFiles)} />
      <input ref={reportPicker} type="file" accept="application/json,.json" className="visually-hidden" tabIndex={-1} aria-label="Load a versioned Weight Diff or Conflict Radar JSON report" onChange={readReport} />
      {mode !== "load" ? <>
        <div className="weight-source-grid">
          <div className="weight-source-block"><h4>Base checkpoint</h4><button className="button button-secondary" type="button" disabled={busy !== null} onClick={() => basePicker.current?.click()}>{baseFiles.length ? `${baseFiles.length} local files selected` : "Choose local base files"}</button>{remoteFields("base", "Base")}</div>
          {mode === "diff" ? <div className="weight-source-block"><h4>Target checkpoint</h4><button className="button button-secondary" type="button" disabled={busy !== null} onClick={() => targetPicker.current?.click()}>{targetFiles.length ? `${targetFiles.length} local files selected` : "Choose local target files"}</button>{remoteFields("target", "Target")}</div>
            : <><div className="weight-source-block"><h4>Model A</h4><button className="button button-secondary" type="button" disabled={busy !== null} onClick={() => modelAPicker.current?.click()}>{modelAFiles.length ? `${modelAFiles.length} local files selected` : "Choose Model A files"}</button>{remoteFields("modelA", "Model A")}</div><div className="weight-source-block"><h4>Model B</h4><button className="button button-secondary" type="button" disabled={busy !== null} onClick={() => modelBPicker.current?.click()}>{modelBFiles.length ? `${modelBFiles.length} local files selected` : "Choose Model B files"}</button>{remoteFields("modelB", "Model B")}</div></>}
        </div>
        <div className="weight-filter-grid">
          <label>Layer filter<input type="text" value={layerFilter} onChange={(event) => setLayerFilter(event.target.value)} placeholder="0, 14, 31" aria-label="Filter by layer indices" /></label>
          <label>Tensor name glob<input type="text" value={nameFilter} onChange={(event) => setNameFilter(event.target.value)} placeholder="*attn*.weight" aria-label="Filter by tensor name glob" /></label>
          <label>Noise floor τ<input type="number" min="0.000000001" max="1" step="any" value={noiseFloor} onChange={(event) => setNoiseFloor(event.target.value)} placeholder="dtype default" aria-label="Noise floor in absolute weight difference units" /></label>
          <label>Remote byte cap (MiB)<input type="number" min="1" max="2861" step="1" value={remoteLimitMiB} onChange={(event) => setRemoteLimitMiB(event.target.value)} aria-label="Maximum remote bytes to read in MiB" /></label>
          <label className="weight-component-filter">Components<select multiple size={4} value={componentFilter} onChange={(event) => setComponentFilter(Array.from(event.target.selectedOptions, (option) => option.value as CanonicalWeightComponent))} aria-label="Filter by canonical tensor components">{WEIGHT_COMPONENTS.map((component) => <option key={component} value={component}>{component}</option>)}</select></label>
        </div>
        <p className="weight-limit-note">Default noise floor depends on dtype: F32 1e-6, F16 1e-3, BF16 1e-2. Browser comparisons accept up to 3 GB of combined files and do not compute attention-head slices. Use a native CLI report with <code>--heads</code> for those rows. Remote files need CORS and HTTP Range support.</p>
        <div className="weight-run-actions"><button className="button button-primary" type="button" disabled={!workerReady || busy !== null} onClick={() => void runAnalysis()}>{busy ? "Analysis running…" : mode === "diff" ? "Run 2-way diff" : "Run 3-way radar"}</button><button className="button button-secondary" type="button" disabled={!workerReady || busy !== null} onClick={runBundledSyntheticFixture}>Try bundled synthetic fixture</button>{busy && <button className="text-button" type="button" onClick={() => void cancelAnalysis()}>Cancel</button>}</div>
        <p className="weight-limit-note">The bundled fixture uses synthetic tensors. It is not a pretrained checkpoint and does not execute a model.</p>
      </> : <div className="weight-load-note"><p>Load a validated Weight Diff or Conflict Radar JSON report. The report is capped at {formatBytes(MAX_WEIGHT_REPORT_IMPORT_BYTES)} and does not load model weights.</p><button className="button button-secondary" type="button" onClick={() => reportPicker.current?.click()}>Choose JSON report</button></div>}
      {progress && <p className="operation-status" role="status">{progress}</p>}
      {message && <p className="weight-analysis-message" role="alert">{message}</p>}
      {report && <WeightReportResult report={report} filters={mode === "load" ? "Imported report; original input filters are not available unless recorded by the report." : [layerFilter, nameFilter, componentFilter.join(", ")].filter(Boolean).join(" · ")} />}
    </section>
  );
}

export function Workbench() {
  const filePicker = useRef<HTMLInputElement>(null);
  const importPicker = useRef<HTMLInputElement>(null);
  const optimizationPicker = useRef<HTMLInputElement>(null);
  const clientRef = useRef<BrowserWorkerClient | null>(null);
  const runningRequest = useRef<string | null>(null);
  const tensorRequestGuard = useRef(new LatestRequestGuard());
  const [workerReady, setWorkerReady] = useState(false);
  const [capabilities, setCapabilities] = useState<Capability | null>(null);
  const [runtimeProfile, setRuntimeProfile] = useState<RuntimeProfile | null>(null);
  const [executionEnabled, setExecutionEnabled] = useState(false);
  const [checkingGpu, setCheckingGpu] = useState(false);
  const [modelFiles, setModelFiles] = useState<File[]>([]);
  const [fixtureSelected, setFixtureSelected] = useState(false);
  const [manifest, setManifest] = useState<ModelManifest | null>(null);
  const [modelReport, setModelReport] = useState<ModelReport | null>(null);
  const [memoryEstimate, setMemoryEstimate] = useState<MemoryEstimate | null>(null);
  const [metadataWarning, setMetadataWarning] = useState<string | null>(null);
  const [metadataOnlyReason, setMetadataOnlyReason] = useState<string | null>(null);
  const [denseExecution, setDenseExecution] = useState<DenseExecutionInfo | null>(null);
  const [denseExecutionReason, setDenseExecutionReason] = useState<string | null>(null);
  const [gpt2Execution, setGpt2Execution] = useState<Gpt2CpuExecutionInfo | null>(null);
  const [gpt2ExecutionReason, setGpt2ExecutionReason] = useState<string | null>(null);
  const [gpt2Prompt, setGpt2Prompt] = useState("Hello, world!");
  const [gpt2Layer, setGpt2Layer] = useState(0);
  const [gpt2Scale, setGpt2Scale] = useState(0.95);
  const [gpt2Comparison, setGpt2Comparison] = useState<Gpt2CpuComparison | null>(null);
  const [selectedTensor, setSelectedTensor] = useState<TensorDescriptor | null>(null);
  const [tensorQuery, setTensorQuery] = useState("");
  const [statistics, setStatistics] = useState<Extract<BrowserWorkerResponse, { type: "TENSOR_STATS" }>["statistics"] | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<string | null>(null);
  const [result, setResult] = useState<DenseExperimentResult | null>(null);
  const [optimizationData, setOptimizationData] = useState<DenseOptimizationDatasetBundle | null>(null);
  const [optimizationNotice, setOptimizationNotice] = useState<string | null>(null);
  const [optimizationResult, setOptimizationResult] = useState<DenseOptimizationResult | null>(null);
  const [minimumImprovement, setMinimumImprovement] = useState(0.005);
  const [scale, setScale] = useState(0);
  const [history, setHistory] = useState<DenseArtifact[]>(readHistory);
  const [historyNotice, setHistoryNotice] = useState<string | null>(null);

  useEffect(() => {
    const client = new BrowserWorkerClient();
    clientRef.current = client;
    client.onReady = () => {
      setWorkerReady(true);
    };
    return () => {
      client.dispose();
      clientRef.current = null;
    };
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, MAX_HISTORY)));
    } catch {
      setHistoryNotice("History could not be saved in this browser storage.");
    }
  }, [history]);

  const combinedBytes = modelFiles.reduce((sum, file) => sum + file.size, 0);
  const hasInspectableModel = manifest !== null || modelReport !== null;
  const modelDisplayName = manifest?.displayName ?? modelFiles.find((file) => file.name.toLowerCase().endsWith(".safetensors"))?.name ?? null;
  const hasWeights = modelFiles.some((file) => file.name.toLowerCase().endsWith(".safetensors"));
  const hasConfig = modelFiles.some((file) => file.name.toLowerCase() === "config.json");
  const shardCount = modelFiles.filter((file) => file.name.toLowerCase().endsWith(".safetensors")).length;
  const hasIndex = modelFiles.some((file) => file.name.toLowerCase() === "model.safetensors.index.json");
  const canInspect = workerReady && hasWeights && (combinedBytes <= MAX_MODEL_BYTES || (hasConfig && (shardCount <= 1 || hasIndex)));
  const setFailure = (reason: unknown) => {
    setError(reason instanceof BrowserWorkerError ? `${reason.code}: ${reason.message}` : reason instanceof Error ? reason.message : "The operation failed.");
    setBusy(null);
    setProgress(null);
  };

  const selectModelFiles = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files ?? []);
    event.target.value = "";
    if (!files.length) return;
    tensorRequestGuard.current.invalidate();
    setBusy(null);
    setError(null);
    setStatistics(null);
    setManifest(null);
    setModelReport(null);
    setMemoryEstimate(null);
    setMetadataWarning(null);
    setMetadataOnlyReason(null);
    setDenseExecution(null);
    setDenseExecutionReason(null);
    setGpt2Execution(null);
    setGpt2ExecutionReason(null);
    setGpt2Comparison(null);
    setOptimizationData(null);
    setOptimizationNotice(null);
    setOptimizationResult(null);
    setFixtureSelected(false);
    setSelectedTensor(null);
    setTensorQuery("");
    setModelFiles(files);

    const weights = files.filter((file) => file.name.toLowerCase().endsWith(".safetensors"));
    const configs = files.filter((file) => file.name.toLowerCase() === "config.json");
    const indexes = files.filter((file) => file.name.toLowerCase() === "model.safetensors.index.json");
    const tokenizers = files.filter((file) => file.name.toLowerCase() === "tokenizer.json");
    const unsupported = files.filter((file) => !file.name.toLowerCase().endsWith(".safetensors") && !["config.json", "model.safetensors.index.json", "tokenizer.json"].includes(file.name.toLowerCase()));
    if (indexes.length > 0 && configs.length === 0) {
      setError("model.safetensors.index.json requires a config.json for metadata validation.");
      return;
    }
    if (unsupported.length || configs.length > 1 || indexes.length > 1 || tokenizers.length > 1 || weights.length === 0) {
      setError("Choose .safetensors shards and at most one each of config.json, model.safetensors.index.json, and tokenizer.json.");
      return;
    }
    if (configs[0] && configs[0].size > MAX_CONFIG_JSON_BYTES) {
      setError("config.json exceeds the 1 MiB metadata limit.");
      return;
    }
    if (indexes[0] && indexes[0].size > MAX_CONFIG_JSON_BYTES) {
      setError("model.safetensors.index.json exceeds the 1 MiB metadata limit.");
      return;
    }
    if (tokenizers[0] && tokenizers[0].size > 4 * 1024 * 1024) {
      setError("tokenizer.json exceeds the 4 MiB tokenizer limit.");
      return;
    }
    const client = clientRef.current;
    if (!client) return;
    setBusy("Reading model file");
    try {
      const response = await client.request({
        id: requestId(),
        type: "INSPECT_MODEL",
        files: weights,
        displayName: weights[0]!.name.replace(/(?:\.safetensors)$/i, ""),
        ...(configs[0] ? { configurationFile: configs[0] } : {}),
        ...(indexes[0] ? { indexFile: indexes[0] } : {}),
        ...(tokenizers[0] ? { tokenizerFile: tokenizers[0] } : {}),
      });
      if (response.type === "MODEL_METADATA_ONLY") {
        setModelReport(response.modelReport);
        setMemoryEstimate(response.memoryEstimate);
        setMetadataWarning(response.memoryEstimateWarning ?? null);
        setMetadataOnlyReason(response.reason);
        setDenseExecution(null);
        setDenseExecutionReason(response.reason);
        setGpt2Execution(null);
        setGpt2ExecutionReason(response.reason);
        setError(null);
        setBusy(null);
        return;
      }
      if (response.type !== "MODEL_LOADED") throw new Error("The worker returned an unexpected response while inspecting the model.");
      setManifest(response.manifest);
      setModelReport(response.modelReport ?? null);
      setMemoryEstimate(response.memoryEstimate ?? null);
      setMetadataWarning(response.metadataWarning ?? null);
      setMetadataOnlyReason(null);
      setDenseExecution(response.denseExecution.available ? response.denseExecution.info : null);
      setDenseExecutionReason(response.denseExecution.available ? null : response.denseExecution.reason);
      setGpt2Execution(response.gpt2Execution.available ? response.gpt2Execution.info : null);
      setGpt2ExecutionReason(response.gpt2Execution.available ? null : response.gpt2Execution.reason);
      setError(null);
      setBusy(null);
    } catch (reason) {
      setFailure(reason);
    }
  };

  const runGpt2Comparison = async () => {
    const client = clientRef.current;
    if (!client || !gpt2Execution) return;
    const id = requestId();
    runningRequest.current = id;
    setGpt2Comparison(null);
    setResult(null);
    setOptimizationResult(null);
    setError(null);
    setBusy("Running GPT-2 on CPU");
    setProgress("Preparing local prompt tokens");
    try {
      const response = await client.request({
        id,
        type: "RUN_INSPECTED_GPT2_MODEL",
        prompt: gpt2Prompt,
        intervention: { layer: gpt2Layer, scale: gpt2Scale },
      }, (message) => {
        setProgress(`${message.phase} · ${message.completedSteps ?? 0} of ${message.totalSteps ?? 0}`);
      });
      if (response.type === "CANCELLED") {
        setProgress("GPT-2 run cancelled");
        setBusy(null);
        return;
      }
      if (response.type !== "GPT2_COMPARISON_RESULT") throw new Error("The worker returned an unexpected GPT-2 response.");
      setGpt2Comparison(response.result);
      setBusy(null);
      setProgress(null);
    } catch (reason) {
      setFailure(reason);
    } finally {
      runningRequest.current = null;
    }
  };

  const inspectStats = async (tensor: TensorDescriptor) => {
    const client = clientRef.current;
    if (!client) return;
    const requestGeneration = tensorRequestGuard.current.begin();
    setSelectedTensor(tensor);
    setStatistics(null);
    setError(null);
    setBusy("Sampling tensor values");
    try {
      const response = await client.request({ id: requestId(), type: "GET_TENSOR_STATS", tensorName: tensor.name, maxElements: 32_768 });
      if (!tensorRequestGuard.current.isCurrent(requestGeneration)) return;
      if (response.type !== "TENSOR_STATS") throw new Error("The worker returned an unexpected tensor-statistics response.");
      setStatistics(response.statistics);
      setBusy(null);
    } catch (reason) {
      if (!tensorRequestGuard.current.isCurrent(requestGeneration)) return;
      setFailure(reason);
    }
  };

  const runExperiment = async (verifiedCapabilities: Capability | null = capabilities) => {
    const client = clientRef.current;
    if (!client || !verifiedCapabilities?.available) return;
    const id = requestId();
    runningRequest.current = id;
    setResult(null);
    setOptimizationResult(null);
    setError(null);
    setBusy("Running model");
    setProgress("Preparing the device");
    try {
      const runRequest = denseExecution
        ? { id, type: "RUN_INSPECTED_DENSE_MODEL" as const, intervention: { kind: "activation_scale" as const, layer: 0, scale } }
        : { id, type: "RUN_EXPERIMENT" as const, model: DETERMINISTIC_DENSE_FIXTURE, input: [...DETERMINISTIC_DENSE_INPUT], targetIndex: 1, intervention: { kind: "activation_scale" as const, layer: 0, scale } };
      const response = await client.request(runRequest, (message) => {
        setProgress(`${message.phase} · step ${message.completedSteps} of ${message.totalSteps}`);
      });
      if (response.type === "CANCELLED") {
        setProgress("Experiment cancelled");
        setBusy(null);
        return;
      }
      if (response.type !== "RESULT") throw new Error("The worker returned an unexpected experiment response.");
      const artifact = makeArtifact(response.result, response.model);
      setResult(response.result);
      setHistory((current) => [artifact, ...current.filter((item) => item.artifactId !== artifact.artifactId)].slice(0, MAX_HISTORY));
      setBusy(null);
      setProgress(null);
      setHistoryNotice(null);
    } catch (reason) {
      setFailure(reason);
    } finally {
      runningRequest.current = null;
    }
  };

  const importOptimizationData = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    setOptimizationResult(null);
    setOptimizationNotice(null);
    if (!file) return;
    if (file.size > MAX_DENSE_OPTIMIZATION_DATASET_BYTES) {
      setOptimizationData(null);
      setOptimizationNotice("Optimization data exceeds the 1 MiB limit.");
      return;
    }
    try {
      const value = parseJsonRejectingDuplicateKeys(await file.text());
      const bundle = parseDenseOptimizationDatasetBundle(value);
      setOptimizationData(bundle);
      const examples = bundle.development.examples.length + bundle.heldOut.examples.length
        + bundle.heldOutRegressionSets.reduce((sum, set) => sum + set.examples.length, 0);
      setOptimizationNotice(`${examples} local examples loaded across development, held-out, and regression splits.`);
    } catch (reason) {
      setOptimizationData(null);
      setOptimizationNotice(reason instanceof Error ? reason.message : "Optimization data could not be read.");
    }
  };

  const runDenseOptimization = async () => {
    const client = clientRef.current;
    if (!client || !capabilities?.available || !denseExecution || !optimizationData) return;
    const id = requestId();
    runningRequest.current = id;
    setOptimizationResult(null);
    setResult(null);
    setError(null);
    setBusy("Optimizing Dense model");
    setProgress("Preparing the bounded candidate search");
    setOptimizationNotice(null);
    const request: DenseOptimizationRequest = {
      schemaVersion: "1.0",
      optimizationId: id,
      objective: {
        metric: "target-probability",
        direction: "maximize",
        minimumHeldOutImprovement: minimumImprovement,
        alpha: 0.05,
        bootstrapResamples: 4096,
      },
      ...optimizationData,
    };
    try {
      const response = await client.request({ id, type: "RUN_DENSE_OPTIMIZATION", request }, (message) => {
        setProgress(`${message.phase} · ${message.completedSteps ?? 0} of ${message.totalSteps ?? 0}`);
      });
      if (response.type === "CANCELLED") {
        setProgress("Optimization cancelled; the source model is unchanged.");
        setBusy(null);
        return;
      }
      if (response.type !== "DENSE_OPTIMIZATION_RESULT") throw new Error("The worker returned an unexpected optimization response.");
      setOptimizationResult(response.result);
      setOptimizationNotice(response.result.status === "accepted"
        ? "Held-out objective, regression, and statistical gates passed. New checkpoint files are ready to download."
        : response.result.status === "no-candidate"
          ? "Development data did not identify a candidate. Held-out examples were not evaluated."
          : "The candidate failed the held-out objective or regression gate. No optimized checkpoint was created.");
      setBusy(null);
      setProgress(null);
    } catch (reason) {
      setFailure(reason);
    } finally {
      runningRequest.current = null;
    }
  };

  const enableExecution = async (): Promise<Capability | null> => {
    if (!clientRef.current || checkingGpu) return null;
    setCheckingGpu(true);
    setError(null);
    try {
      const response = await clientRef.current.request({ id: requestId(), type: "GET_RUNTIME_PROFILE" });
      if (response.type !== "RUNTIME_PROFILE") throw new Error("The browser returned an unexpected runtime profile response.");
      setRuntimeProfile(response);
      setCapabilities(response.capabilities);
      setExecutionEnabled(response.capabilities.available);
      if (!response.capabilities.available) setError(response.capabilities.reason ?? "WebGPU is unavailable.");
      return response.capabilities;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not check WebGPU availability.");
      return null;
    } finally {
      setCheckingGpu(false);
    }
  };

  const tryBundledFixture = async () => {
    setFixtureSelected(true);
    setScale(0);
    setError(null);
    await runFixtureIfAvailable(enableExecution, async (verifiedCapabilities) => {
      await runExperiment(verifiedCapabilities);
    });
  };

  const cancelExperiment = async () => {
    const targetRequestId = runningRequest.current;
    const client = clientRef.current;
    if (!targetRequestId || !client) return;
    try {
      await client.request({ id: requestId(), type: "CANCEL_EXPERIMENT", targetRequestId });
    } catch (reason) {
      setFailure(reason);
    }
  };

  const importArtifact = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (file.size > 1024 * 1024) {
      setHistoryNotice("Experiment artifact exceeds the 1 MiB import limit.");
      return;
    }
    try {
      const value: unknown = JSON.parse(await file.text());
      if (!isDenseArtifact(value)) throw new Error("This file is not a valid Alter browser experiment artifact.");
      setHistory((current) => [value, ...current.filter((item) => item.artifactId !== value.artifactId)].slice(0, MAX_HISTORY));
      setHistoryNotice("Artifact imported locally. Re-running requires the original weights and config (or fixture revision) plus WebGPU; artifacts do not include model weights.");
    } catch (reason) {
      setHistoryNotice(reason instanceof Error ? reason.message : "Artifact could not be imported.");
    }
  };

  const cancelButtonVisible = busy === "Running model" || busy === "Optimizing Dense model" || busy === "Running GPT-2 on CPU";
  const capabilityLabel = gpt2Execution
    ? "GPT-2 CPU ready"
    : !capabilities
      ? "Inspection only"
      : capabilities.available
        ? denseExecution
          ? "WebGPU adapter found"
          : hasInspectableModel
            ? "Inspection only · this model cannot run here"
            : "WebGPU adapter found"
        : "Inspection only · WebGPU unavailable";
  return (
    <div className="workbench-shell">
      <header className="workbench-header">
        <a className="wordmark" href="/alter-ai/" aria-label="Alter home"><BrandMark />Alter</a>
        <span className="workbench-divider" aria-hidden="true" />
        <div className="workbench-title"><h1>Model inspection</h1></div>
        <div className="workbench-header-actions">
          <span className="workbench-local"><span className="local-indicator" aria-hidden="true" /> Model files are read in this browser</span>
          <a className="workbench-docs" href="/alter-ai/dense-safetensors-v1.md">Dense v1 guide</a>
        </div>
        <a className="workbench-github github-link" href="https://github.com/Aule-Labs/alter" target="_blank" rel="noreferrer" aria-label="Open Alter on GitHub">
          <svg className="github-mark" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.5a9.5 9.5 0 0 0-3 18.51c.48.09.66-.2.66-.46v-1.63c-2.7.59-3.27-1.15-3.27-1.15-.44-1.12-1.08-1.42-1.08-1.42-.88-.6.07-.59.07-.59.97.07 1.49 1 1.49 1 .86 1.48 2.25 1.05 2.8.8.09-.62.34-1.05.62-1.29-2.15-.24-4.42-1.08-4.42-4.8 0-1.06.38-1.92 1-2.6-.1-.24-.43-1.23.1-2.57 0 0 .82-.26 2.67 1a9.25 9.25 0 0 1 4.86 0c1.85-1.26 2.67-1 2.67-1 .53 1.34.2 2.33.1 2.57.62.68 1 1.54 1 2.6 0 3.73-2.27 4.55-4.43 4.79.35.3.66.88.66 1.78v2.51c0 .26.18.56.67.46A9.5 9.5 0 0 0 12 2.5Z" /></svg>
        </a>
      </header>

      <div className="workbench-main">
        <aside className="model-rail" aria-label="Model files and tensor navigation">
          <div className="rail-heading">
            <div><p className="field-label">Model files</p><strong title={modelDisplayName ?? undefined}>{modelDisplayName ?? (fixtureSelected ? "Bundled Dense fixture" : "No model loaded")}</strong></div>
          </div>
          <input ref={filePicker} className="visually-hidden" type="file" tabIndex={-1} multiple accept=".safetensors,.json" onChange={selectModelFiles} aria-label="Select Safetensors model files, optional config.json and model.safetensors.index.json, and optional tokenizer.json" />
          <button className="rail-select" type="button" disabled={busy !== null} onClick={() => filePicker.current?.click()}>
            {hasInspectableModel ? "Choose another model" : "Choose model files"}
          </button>
          <p className="rail-limit"><span className="privacy-check" aria-hidden="true">✓</span> Browser-local file access</p>

          {manifest ? (
            <div className="model-tree-wrap">
              <div className="model-summary">
                <span className="architecture-chip">{manifest.architecture}</span>
                <span>{manifest.tensorCount.toLocaleString()} tensors</span>
              </div>
              <label className="tensor-search" htmlFor="tensor-search-input">
                <span className="field-label">Filter tensors by name</span>
                <input
                  id="tensor-search-input"
                  type="search"
                  value={tensorQuery}
                  onChange={(event) => setTensorQuery(event.target.value)}
                  placeholder="e.g. attn.c_attn.weight"
                  autoComplete="off"
                />
              </label>
              <ArchitectureTree manifest={manifest} query={tensorQuery} {...(selectedTensor ? { selectedTensor: selectedTensor.name } : {})} onSelect={(tensor) => void inspectStats(tensor)} />
            </div>
          ) : modelReport ? (
            <div className="model-tree-wrap metadata-tree-note">
              <div className="model-summary"><span className="architecture-chip">{modelReport.spec.modelType ?? modelReport.spec.familyId}</span><span>{FORMATTER.format(modelReport.tensorCount)} tensors</span></div>
              <p>This selection is too large or is missing a shard index for tensor inspection. Alter read the config and Safetensors headers only.</p>
            </div>
          ) : (
            <div className="rail-empty">{fixtureSelected ? "The bundled fixture is separate from local model files." : "Choose a model file to see its parts."}</div>
          )}

          <div className="rail-resource">
            <details>
              <summary className="field-label">Safety limits</summary>
              <p>These caps apply to Alter’s browser paths. The GPU figure covers Alter-owned WebGPU buffers; other browser and system GPU use is not visible here.</p>
              <dl>
                <div><dt>Combined selected files</dt><dd>{FORMATTER.format(MAX_MODEL_BYTES)} bytes (3 GB)</dd></div>
                <div><dt>Estimated browser CPU memory</dt><dd>{formatBytes(conservativeBrowserProfile.maxCpuBytes)}</dd></div>
                <div><dt>Dense v1 weights and biases</dt><dd>{formatBytes(MAX_DENSE_SAFETENSORS_WEIGHT_BYTES)}</dd></div>
                <div><dt>Alter-owned WebGPU buffer allocations</dt><dd>{formatBytes(conservativeBrowserProfile.maxGpuBytes)}</dd></div>
                <div><dt>Safetensors files</dt><dd>64 shards per checkpoint · 100,000 tensors</dd></div>
              </dl>
            </details>
          </div>
        </aside>

        <main className="workbench-content">
          <div className="workbench-content-head">
            <div><h2>{manifest ? "Model structure" : modelReport ? "Metadata-only model report" : fixtureSelected ? "Explore the bundled fixture" : "Inspect a local model"}</h2></div>
            <span role="status" className={`capability-label${capabilities?.available && (!hasInspectableModel || denseExecution) ? " is-available" : capabilities ? " is-unavailable" : ""}`}>
              {capabilityLabel}
            </span>
          </div>

          <section className="browser-capabilities" aria-label="Browser capabilities">
            <h3>What you can do here</h3>
            <dl>
              <div>
                <dt>Inspect local Safetensors</dt>
                <dd>Read file headers, tensor names and shapes, then request sampled statistics from at most 32,768 values. This does not run the model; selected files stay in this browser.</dd>
              </div>
              <div>
                <dt>Run in this browser</dt>
                <dd>Run a standard GPT-2 checkpoint on CPU with its local config and tokenizer, or run the small Dense v1 graph with WebGPU. GPT-2 browser runs accept up to {GPT2_BROWSER_MAX_CONTEXT_TOKENS} prompt tokens and compare one residual-scale change.</dd>
              </div>
              <div>
                <dt>Optimize and export</dt>
                <dd>The browser does not optimize GPT-2 weights or export an optimized Transformer checkpoint. Use the local native CLI for GPT-2 optimization and checkpoint export.</dd>
              </div>
              <div>
                <dt>Other architectures</dt>
                <dd>Transformer families other than GPT-2 are inspection-only in this browser. Alter does not call hosted inference APIs.</dd>
              </div>
            </dl>
          </section>

          {!manifest && !modelReport && !fixtureSelected ? (
            <section className="empty-workspace">
              <h3>Inspect tensor names, shapes, and values.</h3>
              <p>Select Safetensors files from this device to inspect tensor names, shapes, and sampled values. This inspection does not execute the model.</p>
              <div className="empty-actions">
                <button className="button button-primary" type="button" disabled={busy !== null} onClick={() => filePicker.current?.click()}>Choose model files</button>
                <button className="button button-secondary" type="button" disabled={!workerReady || checkingGpu} onClick={() => void tryBundledFixture()}>
                  Try bundled dense fixture <span aria-hidden="true">→</span>
                </button>
              </div>
              <dl className="empty-supported">
                <div><dt className="field-label">Input</dt><dd>A model file (.safetensors)</dd></div>
                <div><dt className="field-label">Output</dt><dd>Tensor shapes and sampled statistics</dd></div>
              </dl>
            </section>
          ) : manifest ? (
            <section className="model-overview" aria-label="Model summary">
              <div className="overview-line"><span>Architecture</span><strong>{manifest.architecture}</strong></div>
              <div className="overview-line"><span>Parameters</span><strong>{FORMATTER.format(manifest.parameterCount)}</strong></div>
              <div className="overview-line"><span>Tensors</span><strong>{FORMATTER.format(manifest.tensorCount)}</strong></div>
              <div className="overview-line"><span>Selected files</span><strong>{modelFiles.length} · {formatBytes(combinedBytes)}</strong></div>
              <div className="overview-line"><span>Format</span><strong>{manifest.format}</strong></div>
              {manifest.architectureDetails && Object.keys(manifest.architectureDetails).length > 0 && (
                <div className="architecture-facts">
                  {Object.entries(manifest.architectureDetails).map(([key, value]) => <span key={key}>{key.replace(/[A-Z]/g, (letter) => ` ${letter.toLowerCase()}`)} <b>{FORMATTER.format(value)}</b></span>)}
                </div>
              )}
              {manifest.limitations.length > 0 && <ul className="model-support-list">{manifest.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul>}
            </section>
          ) : modelReport ? (
            <MetadataOverview report={modelReport} selectedBytes={combinedBytes} />
          ) : (
            <section className="model-overview fixture-overview" aria-label="Bundled fixture summary">
              <div className="overview-line"><span>Model</span><strong>{DETERMINISTIC_DENSE_FIXTURE.displayName}</strong></div>
              <div className="overview-line"><span>Architecture</span><strong>Alter Dense v1</strong></div>
              <div className="overview-line"><span>Layers</span><strong>2</strong></div>
              <div className="overview-line"><span>Weights</span><strong>Bundled deterministic fixture</strong></div>
              <p className="model-support-copy">Bundled synthetic test data; not a pretrained checkpoint.</p>
            </section>
          )}

          <RuntimePanel profile={runtimeProfile} manifest={manifest} modelReport={modelReport} memoryEstimate={memoryEstimate} metadataWarning={metadataWarning} metadataOnlyReason={metadataOnlyReason} denseExecution={denseExecution} denseExecutionReason={denseExecutionReason} gpt2Execution={gpt2Execution} gpt2ExecutionReason={gpt2ExecutionReason} />

          <WeightAnalysisPanel client={clientRef.current} workerReady={workerReady} busy={busy} setBusy={setBusy} />

          <section className="tensor-section" aria-label="Selected tensor details">
            <div className="section-title-row"><div><p className="field-label">Tensor details</p><h3>{selectedTensor?.name ?? "Choose a part"}</h3></div>
              {selectedTensor && <button className="text-button" type="button" onClick={() => void inspectStats(selectedTensor)}>Sample statistics</button>}
            </div>
            {selectedTensor ? (
              <>
                <div className="tensor-facts">
                  <span>Shape <b>[{selectedTensor.shape.join(", ")}]</b></span>
                  <span>Dtype <b>{selectedTensor.dtype}</b></span>
                  <span>Elements <b>{FORMATTER.format(selectedTensor.elementCount)}</b></span>
                  <span>Bytes <b>{formatBytes(selectedTensor.byteLength)}</b></span>
                </div>
                {statistics ? (
                  <div className="stats-layout">
                    <TensorHistogram values={statistics.histogram} />
                    <div className="stats-numbers">
                      <span>Min <b>{statistics.minimum.toPrecision(5)}</b></span>
                      <span>Max <b>{statistics.maximum.toPrecision(5)}</b></span>
                      <span>Mean <b>{statistics.mean.toPrecision(5)}</b></span>
                      <span>Std. dev. <b>{statistics.standardDeviation.toPrecision(5)}</b></span>
                      <p>{statistics.sampled ? `Sampled ${FORMATTER.format(statistics.sampledElements)} of ${FORMATTER.format(statistics.totalElements)} values.` : `Calculated from all ${FORMATTER.format(statistics.totalElements)} values.`}</p>
                    </div>
                  </div>
                ) : <p className="muted-copy">Statistics are calculated on request from at most 32,768 values.</p>}
              </>
            ) : <p className="muted-copy">Choose a part on the left to see its shape and values.</p>}
          </section>

          <section className="experiment-section" aria-label="Optional browser experiment">
            <div className="section-title-row"><div><h3>Run a browser experiment</h3></div></div>
            <p className="muted-copy">This panel runs Dense v1 with WebGPU. GPT-2 runs separately on CPU below when its local tokenizer is selected.</p>
            {!executionEnabled ? (
              <button className="button button-secondary" type="button" disabled={!workerReady || checkingGpu} onClick={() => void enableExecution()}>
                {checkingGpu ? "Checking browser…" : "Enable browser testing"}
              </button>
            ) : <>
              <div className="section-title-row execution-model-title"><div><h4>{denseExecution?.displayName ?? "Sample model"}</h4></div><span className="fixture-tag">{denseExecution ? `Your model · ${denseExecution.layerCount} layers` : "Sample · 2 layers"}</span></div>
              <p className="muted-copy">{denseExecution
                ? `This is the selected file. Alter will load ${denseExecution.weightBytes.toLocaleString()} validated weight bytes for this browser experiment.`
                : manifest && gpt2Execution
                  ? "The selected GPT-2 model runs in the CPU section below. This sample fixture is separate and does not use its weights."
                  : manifest
                    ? `The selected file remains inspection-only in this browser. ${denseExecutionReason ?? "Its architecture is not mapped to the supported browser execution format."} The sample below is separate and does not run this file.`
                  : "This deterministic fixture is separate from any model file. It shows the experiment flow without downloading or loading a checkpoint."}</p>
              <div className="experiment-controls">
                <label htmlFor="intervention-scale">Layer 0 activation scale <output htmlFor="intervention-scale">{scale.toFixed(2)}</output></label>
                <input id="intervention-scale" type="range" min="-1" max="2" step="0.05" value={scale} onChange={(event) => setScale(Number(event.target.value))} />
                <button className="button button-primary" type="button" disabled={!capabilities?.available || cancelButtonVisible} onClick={() => void runExperiment()}>
                  {busy === "Running model" ? "Running…" : denseExecution ? "Run this model" : "Run sample fixture"}
                </button>
              </div>
            </>}
            {busy && <div className="operation-status" role="status"><span>{progress ?? busy}</span>{cancelButtonVisible && <button className="text-button" type="button" onClick={() => void cancelExperiment()}>Cancel</button>}</div>}
            {result && (
              <div className="result-panel" aria-live="polite">
                <div className="result-column"><span>BASELINE · target class {result.targetIndex}</span><strong>{result.baseline.targetProbability.toFixed(6)}</strong><code>[{result.baseline.logits.map((value) => value.toFixed(4)).join(", ")}]</code></div>
                <div className="result-column"><span>MODIFIED · scale {result.intervention.scale.toFixed(2)}</span><strong>{result.modified.targetProbability.toFixed(6)}</strong><code>[{result.modified.logits.map((value) => value.toFixed(4)).join(", ")}]</code></div>
                <div className="result-difference"><span>CHANGE IN ANSWER</span><strong>{result.difference >= 0 ? "+" : ""}{result.difference.toFixed(6)}</strong><small>{result.elapsedMs.toFixed(1)} ms · browser</small></div>
                <p>{result.limitations.join(" ")}</p>
              </div>
            )}
          </section>

          {gpt2Execution ? (
            <section className="experiment-section gpt2-cpu-section" aria-label="GPT-2 CPU experiment">
              <div className="section-title-row"><div><h3>Run GPT-2 on CPU</h3></div><span className="fixture-tag">Local · no GPU</span></div>
              <p className="muted-copy">The browser streams F32 tensors from the selected local checkpoint, runs one baseline forward pass, then repeats it with a residual scale at one layer. The prompt stays in this page.</p>
              <div className="gpt2-cpu-facts">
                <span>{gpt2Execution.configuration.layerCount} layers</span>
                <span>{gpt2Execution.configuration.hiddenSize} hidden units</span>
                <span>{gpt2Execution.configuration.vocabularySize.toLocaleString()} tokens</span>
                <span>{formatBytes(gpt2Execution.requiredWeightBytes)} F32 weights</span>
                <span>{formatBytes(gpt2Execution.estimatedPeakBytes)} estimated peak of {formatBytes(gpt2Execution.cpuMemoryBudgetBytes)}</span>
              </div>
              <div className="gpt2-cpu-controls">
                <label htmlFor="gpt2-prompt">Prompt</label>
                <textarea id="gpt2-prompt" value={gpt2Prompt} maxLength={4_096} disabled={busy !== null} onChange={(event) => { setGpt2Prompt(event.target.value); setGpt2Comparison(null); }} rows={3} />
                <label htmlFor="gpt2-layer">Residual scale at layer {gpt2Layer}</label>
                <input id="gpt2-layer" type="range" min="0" max={gpt2Execution.configuration.layerCount - 1} step="1" value={gpt2Layer} disabled={busy !== null} onChange={(event) => { setGpt2Layer(Number(event.target.value)); setGpt2Comparison(null); }} />
                <label htmlFor="gpt2-scale">Scale <output htmlFor="gpt2-scale">{gpt2Scale.toFixed(2)}</output></label>
                <input id="gpt2-scale" type="range" min="0" max="2" step="0.05" value={gpt2Scale} disabled={busy !== null} onChange={(event) => { setGpt2Scale(Number(event.target.value)); setGpt2Comparison(null); }} />
                <button className="button button-primary" type="button" disabled={busy !== null || !gpt2Prompt.trim()} onClick={() => void runGpt2Comparison()}>
                  {busy === "Running GPT-2 on CPU" ? "Running GPT-2…" : "Compare next-token scores"}
                </button>
              </div>
              {gpt2ExecutionReason && <p className="operation-status" role="status">{gpt2ExecutionReason}</p>}
              {gpt2Comparison && (
                <div className="result-panel gpt2-cpu-result" aria-live="polite">
                  <div className="result-column">
                    <span>BASELINE · top next tokens</span>
                    {gpt2Comparison.baseline.map((token) => <div className="gpt2-token-row" key={`baseline-${token.id}`}><code>{JSON.stringify(token.text)}</code><strong>{token.probability.toFixed(6)}</strong></div>)}
                  </div>
                  <div className="result-column">
                    <span>MODIFIED · layer {gpt2Comparison.intervention.layer} · scale {gpt2Comparison.intervention.scale.toFixed(2)}</span>
                    {gpt2Comparison.modified.map((token) => <div className="gpt2-token-row" key={`modified-${token.id}`}><code>{JSON.stringify(token.text)}</code><strong>{token.probability.toFixed(6)}</strong></div>)}
                  </div>
                  <div className="result-difference"><span>MAX LOGIT CHANGE</span><strong>{gpt2Comparison.maxAbsoluteLogitDifference.toFixed(6)}</strong><small>{gpt2Comparison.elapsedMs.toFixed(1)} ms · CPU</small></div>
                  <p>This is a one-prompt comparison. It does not establish an improvement or run the held-out optimization gate.</p>
                </div>
              )}
            </section>
          ) : manifest?.architecture === "gpt2" ? (
            <section className="experiment-section gpt2-cpu-section" aria-label="GPT-2 CPU support status">
              <div className="section-title-row"><div><h3>GPT-2 CPU run unavailable</h3></div></div>
              <p className="muted-copy">{gpt2ExecutionReason ?? "Select config.json and tokenizer.json with this GPT-2 checkpoint to run it locally on CPU."}</p>
              <p className="muted-copy">Weights stay in the selected local files. Browser CPU execution is capped at 1 GiB estimated memory; the selected files also have a 3 GB combined size cap.</p>
            </section>
          ) : null}

          <section className="experiment-section" aria-label="Dense v1 optimization">
            <div className="section-title-row"><div><h3>Optimize this Dense v1 model</h3></div></div>
            <p className="muted-copy">Search two activation-scale candidates on one development example. The selected candidate gets one final gate on five held-out objective examples and one held-out regression example. All model files and evaluations stay in this browser.</p>
            <input ref={optimizationPicker} type="file" accept="application/json,.json" className="visually-hidden" tabIndex={-1} onChange={importOptimizationData} aria-label="Choose Dense optimization development, held-out, and regression data" />
            <div className="optimization-controls">
              <button className="button button-secondary" type="button" disabled={busy !== null} onClick={() => optimizationPicker.current?.click()}>
                {optimizationData ? "Replace local evaluation data" : "Choose local evaluation data"}
              </button>
              <label htmlFor="minimum-heldout-improvement">Minimum held-out target-probability gain</label>
              <input id="minimum-heldout-improvement" type="number" min="0" max="1" step="0.001" value={minimumImprovement} disabled={busy !== null} onChange={(event) => setMinimumImprovement(Number(event.target.value))} />
              <button className="button button-primary" type="button" disabled={!capabilities?.available || !denseExecution || !optimizationData || busy !== null} onClick={() => void runDenseOptimization()}>
                {busy === "Optimizing Dense model" ? "Optimizing…" : "Run held-out optimization"}
              </button>
            </div>
            <details className="optimization-format">
              <summary>Required evaluation fields</summary>
              <p>Use a JSON object with <code>development</code>, <code>heldOut</code>, and <code>heldOutRegressionSets</code>. Each set needs a dataset ID, revision, split, and examples. Each example has an <code>input</code> vector matching this model and a <code>targetIndex</code>. Set one dev example, at least five held-out objective examples, and one separate held-out regression example; repeated rows across splits are rejected.</p>
            </details>
            {optimizationNotice && <p className="optimization-notice" role="status">{optimizationNotice}</p>}
            {optimizationResult && (
              <div className="result-panel optimization-result" aria-live="polite">
                <div className="result-column"><span>STATUS</span><strong>{optimizationResult.status}</strong><small>{optimizationResult.selectedIntervention ? `Layer ${optimizationResult.selectedIntervention.layer} · scale ${optimizationResult.selectedIntervention.scale}` : "No selected intervention"}</small></div>
                <div className="result-column"><span>HELD-OUT CHANGE</span><strong>{optimizationResult.heldOut ? `${optimizationResult.heldOut.orientedImprovement >= 0 ? "+" : ""}${optimizationResult.heldOut.orientedImprovement.toFixed(6)}` : "Not run"}</strong><small>{optimizationResult.heldOut ? `p=${optimizationResult.heldOut.statistics.pValue.toFixed(4)} · lower bound ${optimizationResult.heldOut.statistics.oneSidedLowerConfidenceBound.toFixed(6)}` : "No candidate passed development search"}</small></div>
                <div className="result-difference"><span>OBJECTIVE STATISTICAL SUPPORT</span><strong>{optimizationResult.statisticalSupport}</strong><small>{optimizationResult.resourceUsage.forwardPasses} / {conservativeBrowserProfile.maxForwardPasses} model passes</small></div>
                <p>{optimizationResult.heldOutRegressionSets.map((check) => `${check.name}: ${check.passed ? "passed" : "failed"} (worsening ${check.orientedWorsening.toFixed(6)} / max ${check.maxWorsening.toFixed(6)})`).join(" · ") || "No held-out regression checks ran."} {optimizationResult.limitations.join(" ")}</p>
                <p className="optimization-fingerprints">Source execution SHA-256 <code title={optimizationResult.sourceExecutionFingerprintSha256}>{optimizationResult.sourceExecutionFingerprintSha256.slice(0, 16)}…</code> · Optimized execution SHA-256 <code title={optimizationResult.optimizedExecutionFingerprintSha256 ?? undefined}>{optimizationResult.optimizedExecutionFingerprintSha256?.slice(0, 16) ?? "not exported"}…</code></p>
                <div className="optimization-downloads">
                  <button className="text-button" type="button" onClick={() => downloadDenseOptimizationEvidence(optimizationResult)}>Download evidence JSON</button>
                  {optimizationResult.status === "accepted" && optimizationResult.artifact && <>
                    <button className="text-button" type="button" onClick={() => downloadBlob(optimizationResult.artifact!.weights, optimizationResult.artifact!.weightsFileName)}>Download optimized Safetensors</button>
                    <button className="text-button" type="button" onClick={() => downloadBlob(optimizationResult.artifact!.configuration, optimizationResult.artifact!.configurationFileName)}>Download config</button>
                  </>}
                </div>
              </div>
            )}
          </section>

          <section className="history-section">
            <div className="section-title-row"><div><h3>Experiment history</h3></div>
              <div className="history-actions"><button className="text-button" type="button" onClick={() => importPicker.current?.click()}>Import JSON</button><input ref={importPicker} type="file" accept="application/json,.json" className="visually-hidden" tabIndex={-1} onChange={importArtifact} aria-label="Import experiment artifact" />{history.length > 0 && <button className="text-button" type="button" onClick={() => { setHistory([]); setHistoryNotice("Local experiment history cleared."); }}>Clear</button>}</div>
            </div>
            {history.length === 0 ? <p className="muted-copy">Completed results are stored in this browser only. Exported artifacts include config and weight fingerprints, not model weights.</p> : (
              <ul className="history-list">
                {history.map((artifact) => <li key={artifact.artifactId}>
                  <div><strong>{artifact.model.displayName}</strong><span>{new Date(artifact.createdAt).toLocaleString()}</span></div>
                  <div><b>{artifact.result.difference >= 0 ? "+" : ""}{artifact.result.difference.toFixed(6)}</b><DownloadLink artifact={artifact} /></div>
                </li>)}
              </ul>
            )}
            {historyNotice && <p className="history-notice" role="status">{historyNotice}</p>}
          </section>

          {busy === "Reading model file" && <p className="operation-status" role="status">{busy}</p>}
          {error && <div className="error-message" role="alert"><span>{error}</span><button className="text-button" onClick={() => setError(null)} type="button">Dismiss</button></div>}
          {modelFiles.length > 0 && !hasInspectableModel && <p className="selection-summary">{modelFiles.length} selected file{modelFiles.length === 1 ? "" : "s"} · {formatBytes(combinedBytes)}{canInspect ? " · ready to inspect" : ""}</p>}
        </main>
      </div>
    </div>
  );
}
