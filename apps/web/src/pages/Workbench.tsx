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
import type { BrowserWorkerResponse, DenseExecutionInfo, DenseExperimentResult, ExperimentModelReference } from "@alter/webgpu";
import { DENSE_SAFETENSORS_MODEL_TYPE, DETERMINISTIC_DENSE_FIXTURE, DETERMINISTIC_DENSE_INPUT, MAX_CONFIG_JSON_BYTES, MAX_MODEL_BYTES } from "@alter/webgpu";
import type { ModelManifest, TensorDescriptor } from "@alter/shared";
import "../styles/Workbench.css";

type Capability = Extract<BrowserWorkerResponse, { type: "CAPABILITIES" }>["capabilities"];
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

const HISTORY_KEY = "alter.browser.history.v1";
const MAX_HISTORY = 12;
const FORMATTER = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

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

export function Workbench() {
  const filePicker = useRef<HTMLInputElement>(null);
  const importPicker = useRef<HTMLInputElement>(null);
  const clientRef = useRef<BrowserWorkerClient | null>(null);
  const runningRequest = useRef<string | null>(null);
  const tensorRequestGuard = useRef(new LatestRequestGuard());
  const [workerReady, setWorkerReady] = useState(false);
  const [capabilities, setCapabilities] = useState<Capability | null>(null);
  const [executionEnabled, setExecutionEnabled] = useState(false);
  const [checkingGpu, setCheckingGpu] = useState(false);
  const [modelFiles, setModelFiles] = useState<File[]>([]);
  const [fixtureSelected, setFixtureSelected] = useState(false);
  const [manifest, setManifest] = useState<ModelManifest | null>(null);
  const [denseExecution, setDenseExecution] = useState<DenseExecutionInfo | null>(null);
  const [denseExecutionReason, setDenseExecutionReason] = useState<string | null>(null);
  const [selectedTensor, setSelectedTensor] = useState<TensorDescriptor | null>(null);
  const [tensorQuery, setTensorQuery] = useState("");
  const [statistics, setStatistics] = useState<Extract<BrowserWorkerResponse, { type: "TENSOR_STATS" }>["statistics"] | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<string | null>(null);
  const [result, setResult] = useState<DenseExperimentResult | null>(null);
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
  const estimate = manifest?.estimatedExecutionBytes;
  const gpuBudget = capabilities?.available ? capabilities.profileGpuBudgetBytes : null;
  const canInspect = workerReady && modelFiles.some((file) => file.name.toLowerCase().endsWith(".safetensors"));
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
    setDenseExecution(null);
    setDenseExecutionReason(null);
    setFixtureSelected(false);
    setSelectedTensor(null);
    setTensorQuery("");
    setModelFiles(files);

    // Reject combined files before reading any headers or allocating content buffers.
    const bytes = files.reduce((sum, file) => sum + file.size, 0);
    if (!Number.isSafeInteger(bytes) || bytes > MAX_MODEL_BYTES) {
      setError("Combined selected files exceed the 3,000,000,000 byte model limit.");
      return;
    }
    const weights = files.filter((file) => file.name.toLowerCase().endsWith(".safetensors"));
    const configs = files.filter((file) => file.name.toLowerCase() === "config.json");
    const unsupported = files.filter((file) => !file.name.toLowerCase().endsWith(".safetensors") && file.name.toLowerCase() !== "config.json");
    if (unsupported.length || configs.length > 1 || weights.length === 0) {
      setError("Choose one or more .safetensors shards and optionally one config.json file.");
      return;
    }
    if (configs[0]) {
      if (configs[0].size > MAX_CONFIG_JSON_BYTES) {
        setError("config.json exceeds the 1 MiB metadata limit.");
        return;
      }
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
      });
      if (response.type !== "MODEL_LOADED") throw new Error("The worker returned an unexpected response while inspecting the model.");
      setManifest(response.manifest);
      setDenseExecution(response.denseExecution.available ? response.denseExecution.info : null);
      setDenseExecutionReason(response.denseExecution.available ? null : response.denseExecution.reason);
      setError(null);
      setBusy(null);
    } catch (reason) {
      setFailure(reason);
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

  const enableExecution = async (): Promise<Capability | null> => {
    if (!clientRef.current || checkingGpu) return null;
    setCheckingGpu(true);
    setError(null);
    try {
      const response = await clientRef.current.request({ id: requestId(), type: "GET_CAPABILITIES" });
      if (response.type !== "CAPABILITIES") throw new Error("The browser returned an unexpected WebGPU response.");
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

  const cancelButtonVisible = busy === "Running model";
  const capabilityLabel = !capabilities
    ? "Inspection only"
    : capabilities.available
      ? denseExecution
        ? "WebGPU adapter found"
        : manifest
          ? "Inspection only · this model cannot run here"
          : "WebGPU adapter found"
      : "Inspection only · WebGPU unavailable";
  return (
    <div className="workbench-shell">
      <header className="workbench-header">
        <a className="wordmark" href="/alter-ai/" aria-label="Alter home"><BrandMark />Alter</a>
        <span className="workbench-divider" aria-hidden="true" />
        <div className="workbench-title"><span className="field-label">RESEARCH WORKSPACE</span><h1>Model inspection</h1></div>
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
            <div><p className="field-label">LOCAL MODEL</p><strong title={manifest?.displayName}>{manifest?.displayName ?? (fixtureSelected ? "Bundled Dense fixture" : "No model loaded")}</strong></div>
          </div>
          <input ref={filePicker} className="visually-hidden" type="file" tabIndex={-1} multiple accept=".safetensors,.json" onChange={selectModelFiles} aria-label="Select Safetensors model files and optional config" />
          <button className="rail-select" type="button" disabled={busy !== null} onClick={() => filePicker.current?.click()}>
            {manifest ? "Choose another model" : "Choose model files"}
          </button>
          <p className="rail-limit"><span className="privacy-check" aria-hidden="true">✓</span> Browser-local file access</p>

          {manifest ? (
            <div className="model-tree-wrap">
              <div className="model-summary">
                <span className="architecture-chip">{manifest.architecture}</span>
                <span>{manifest.tensorCount.toLocaleString()} tensors</span>
              </div>
              <label className="tensor-search" htmlFor="tensor-search-input">
                <span className="field-label">FIND A TENSOR</span>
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
          ) : (
            <div className="rail-empty">{fixtureSelected ? "The bundled fixture is separate from local model files." : "Choose a model file to see its parts."}</div>
          )}

          <div className="rail-resource">
            <p className="field-label">SAFETY LIMITS</p>
            <dl>
              <div><dt>Model files</dt><dd>3.00 GB</dd></div>
              <div><dt>Execution weights</dt><dd>32 MiB</dd></div>
              <div><dt>GPU budget</dt><dd>512 MiB</dd></div>
              <div><dt>Batch</dt><dd>1</dd></div>
            </dl>
          </div>
        </aside>

        <main className="workbench-content">
          <div className="workbench-content-head">
            <div><p className="field-label">INSPECTION / {manifest ? manifest.displayName : fixtureSelected ? "BUNDLED FIXTURE" : "NO MODEL"}</p><h2>{manifest ? "Model structure" : fixtureSelected ? "Explore the bundled fixture" : "Inspect a local model"}</h2></div>
            <span role="status" className={`capability-label${capabilities?.available && (!manifest || denseExecution) ? " is-available" : capabilities ? " is-unavailable" : ""}`}>
              {capabilityLabel}
            </span>
          </div>

          {!manifest && !fixtureSelected ? (
            <section className="empty-workspace">
              <div className="empty-workspace-mark" aria-hidden="true"><span /><span /><span /><span /><span /><span /><span /><span /><b /></div>
              <span className="empty-kicker">LOCAL INSPECTION · NO UPLOAD</span>
              <h3>Begin with the weights.</h3>
              <p>Select Safetensors files from this device to inspect tensor names, shapes, and sampled values. Inspection does not execute the model.</p>
              <div className="empty-actions">
                <button className="button button-primary" type="button" disabled={busy !== null} onClick={() => filePicker.current?.click()}>Choose model files</button>
                <button className="button button-secondary" type="button" disabled={!workerReady || checkingGpu} onClick={() => void tryBundledFixture()}>
                  Try bundled dense fixture <span aria-hidden="true">→</span>
                </button>
              </div>
              <dl className="empty-supported">
                <div><dt className="field-label">YOU PROVIDE</dt><dd>A model file (.safetensors)</dd></div>
                <div><dt className="field-label">ALTER SHOWS</dt><dd>Its layers and numbers</dd></div>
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
              {estimate !== undefined && <p className={`estimate-line${gpuBudget !== null && estimate > gpuBudget ? " estimate-warning" : ""}`}>
                Estimated execution memory {formatBytes(estimate)}{gpuBudget !== null ? ` · ${formatBytes(gpuBudget)} tracked GPU budget` : ""}. This estimate includes decoded weights, activations, readback, and conservative runtime overhead.
              </p>}
              {manifest.limitations.map((limitation) => <p key={limitation} className="limitation-line">{limitation}</p>)}
            </section>
          ) : (
            <section className="model-overview fixture-overview" aria-label="Bundled fixture summary">
              <div className="overview-line"><span>Model</span><strong>{DETERMINISTIC_DENSE_FIXTURE.displayName}</strong></div>
              <div className="overview-line"><span>Architecture</span><strong>Alter Dense v1</strong></div>
              <div className="overview-line"><span>Layers</span><strong>2</strong></div>
              <div className="overview-line"><span>Weights</span><strong>Bundled deterministic fixture</strong></div>
              <p className="estimate-line">This fixture is included with Alter. It is separate from local model files and is not a pretrained model result.</p>
            </section>
          )}

          <section className="tensor-section" aria-label="Selected tensor details">
            <div className="section-title-row"><div><p className="field-label">NUMBERS IN THIS PART</p><h3>{selectedTensor?.name ?? "Choose a part"}</h3></div>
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
            <div className="section-title-row"><div><p className="field-label">OPTIONAL TEST</p><h3>See the model respond</h3></div></div>
            <p className="muted-copy">This is off by default. Turn on browser testing only when you want to run the model.</p>
            {!executionEnabled ? (
              <button className="button button-secondary" type="button" disabled={!workerReady || checkingGpu} onClick={() => void enableExecution()}>
                {checkingGpu ? "Checking browser…" : "Enable browser testing"}
              </button>
            ) : <>
              <div className="section-title-row execution-model-title"><div><h4>{denseExecution?.displayName ?? "Sample model"}</h4></div><span className="fixture-tag">{denseExecution ? `Your model · ${denseExecution.layerCount} layers` : "Sample · 2 layers"}</span></div>
              <p className="muted-copy">{denseExecution
                ? `This is the selected file. Alter will load ${denseExecution.weightBytes.toLocaleString()} validated weight bytes for this browser experiment.`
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

          <section className="history-section">
            <div className="section-title-row"><div><p className="field-label">YOUR RECORDS</p><h3>Recent experiments</h3></div>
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
          {modelFiles.length > 0 && !manifest && <p className="selection-summary">{modelFiles.length} selected file{modelFiles.length === 1 ? "" : "s"} · {formatBytes(combinedBytes)}{canInspect ? " · ready to inspect" : ""}</p>}
        </main>
      </div>
    </div>
  );
}
