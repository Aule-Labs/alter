import {
  loadDenseSafetensorsModel,
  type DenseSafetensorsConfiguration,
  type DenseSafetensorsFile,
  type DenseSafetensorsSelection,
} from "../dense-safetensors.js";
import type {
  DenseExperimentResult,
  DenseIntervention,
  WebGpuEngine,
} from "../webgpu.js";

export interface DenseExecutionModelReference {
  modelId: string;
  displayName: string;
  architecture: "alter-dense-safetensors-v1";
  input: number[];
  targetIndex: number;
  executionFingerprintSha256: string;
  denseConfiguration: DenseSafetensorsConfiguration;
}

export interface DenseExecutionOutput {
  result: DenseExperimentResult;
  model: DenseExecutionModelReference;
}

export interface DenseExecutionOptions {
  signal?: AbortSignal;
  onProgress?: (completedSteps: number, totalSteps: number, phase: string) => void;
}

/** Load selected local tensor bytes and run the same path used by the analysis worker. */
export async function executeInspectedDenseModel(
  files: readonly DenseSafetensorsFile[],
  selection: DenseSafetensorsSelection,
  getEngine: WebGpuEngine | (() => Promise<WebGpuEngine>),
  intervention: DenseIntervention,
  options: DenseExecutionOptions = {},
): Promise<DenseExecutionOutput> {
  const loaded = await loadDenseSafetensorsModel(files, selection, options.signal, (completed, total) => {
    options.onProgress?.(completed, total, "Loading selected Safetensors weights");
  });
  const engine = typeof getEngine === "function" ? await getEngine() : getEngine;
  const configuration = loaded.configuration;
  const result = await engine.runDenseExperiment(
    loaded.model,
    configuration.evaluation.input,
    configuration.evaluation.target_index,
    intervention,
    {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.onProgress === undefined ? {} : { onProgress: options.onProgress }),
    },
  );
  return {
    result,
    model: {
      modelId: configuration.model_id,
      displayName: configuration.display_name,
      architecture: "alter-dense-safetensors-v1",
      input: [...configuration.evaluation.input],
      targetIndex: configuration.evaluation.target_index,
      executionFingerprintSha256: loaded.executionFingerprintSha256,
      denseConfiguration: configuration,
    },
  };
}
