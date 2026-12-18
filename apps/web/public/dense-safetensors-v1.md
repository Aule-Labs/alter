# Alter Dense Safetensors v1

This format lets the browser run a small, fully specified dense network using the selected local Safetensors weights. The analysis worker reads the weights; the static site never receives them.

## Limits

- Select one or more `.safetensors` shards and exactly one `config.json`.
- The config file may not exceed 1 MiB.
- The combined selected files, including the config, may not exceed 3,000,000,000 bytes.
- Safetensors selection is limited to 64 shards, 16 MiB of header JSON per file and 32 MiB total header JSON, and 100,000 tensor entries across all shards. The app checks each 8-byte prefix and aggregate header size before reading any header JSON.
- All weight and bias tensors must use `F32`. Quantized, half-precision, sparse, convolutional, attention, residual, and other graph formats are not supported for execution.
- Every tensor in the selected Safetensors shards must be mapped exactly once by the config. Unused tensors are rejected for execution.
- The network must have 2–8 layers, including a hidden layer and a final logits layer. Each declared input/output dimension is 1–4,096.
- Mapped weights and biases together may not exceed 32 MiB. This is an execution cap separate from the 3 GB file-selection cap.
- The UI currently scales the activation after hidden layer 0, from −1 to 2. The final layer must use `none` activation so it produces logits.
- WebGPU is required to execute a model. Other architectures may still be inspected and sampled in a browser without WebGPU.
- Each operation has a 120 second deadline. The 512 MiB GPU tracker accounts for Alter-owned GPU buffers; browser and driver allocations are not observable through WebGPU.

## Configuration

The config must use `model_type: "alter-dense-safetensors-v1"`. Names in `weight` and `bias` must match tensor names in the selected Safetensors shards. Matrix weights use row-major shape `[output_size, input_size]`; biases use `[output_size]`.

```json
{
  "model_type": "alter-dense-safetensors-v1",
  "model_id": "example-dense-v1",
  "display_name": "Example dense model",
  "evaluation": {
    "input": [0.25, -0.5, 0.75],
    "target_index": 1
  },
  "layers": [
    {
      "input_size": 3,
      "output_size": 4,
      "weight": "dense.0.weight",
      "bias": "dense.0.bias",
      "activation": "relu"
    },
    {
      "input_size": 4,
      "output_size": 2,
      "weight": "dense.1.weight",
      "bias": "dense.1.bias",
      "activation": "none"
    }
  ]
}
```

The configured evaluation input is used for both baseline and intervention runs. The target index selects the output logit whose softmax probability is recorded. No model-supplied code is run.

## Results and reproducibility

The JSON artifact records the normalized config, evaluation, intervention, baseline and modified logits/probabilities, elapsed time, and `executionFingerprintSha256`. The fingerprint hashes the normalized config and the raw mapped tensor bytes in config order. The artifact does not contain weight data; rerunning it requires the original Safetensors files and config. The worker checks cancellation while reading tensors and while awaiting GPU readback, releases tracked buffers on cancellation, and rejects runs that exceed the 120 second limit.

Safetensors files remain in the browser and are not uploaded. The browser still accepts other Safetensors models for inspection and bounded tensor statistics; they remain inspection-only unless they satisfy this exact Dense format.
