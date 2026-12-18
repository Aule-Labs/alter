import type { DenseNetworkModel } from "./webgpu.js";

/** Explicit, bundled fixture used to verify the GPU path without downloading a model. */
export const DETERMINISTIC_DENSE_FIXTURE = Object.freeze({
  schemaVersion: "1.0",
  modelId: "alter-deterministic-dense-v1",
  displayName: "Deterministic dense fixture",
  architecture: "alter-dense-v1",
  layers: [
    {
      inputSize: 3,
      outputSize: 4,
      weights: [1, 0, 0, 0, -1, 0, 0, 0, 0.5, 0.5, 0.5, 0.5],
      bias: [0.1, 0.2, -0.1, 0],
      activation: "relu",
    },
    {
      inputSize: 4,
      outputSize: 2,
      weights: [1, -0.3, 0.2, 0.1, -0.2, 0.4, 0.5, -0.1],
      bias: [0.1, -0.2],
      activation: "none",
    },
  ],
} satisfies DenseNetworkModel);

export const DETERMINISTIC_DENSE_INPUT = [0.25, -0.5, 0.75] as const;
