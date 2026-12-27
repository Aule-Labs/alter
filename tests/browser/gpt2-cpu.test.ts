import { describe, expect, it } from "vitest";
import {
  describeGpt2CpuModel,
  parseGpt2Tokenizer,
  runGpt2CpuComparison,
  runGpt2CpuPrediction,
} from "../../packages/webgpu/src/gpt2-cpu.js";
import { parseSafetensorsHeader } from "../../packages/webgpu/src/safetensors.js";
import { installBrowserAnalysisWorker } from "../../packages/webgpu/src/worker/analysis.worker.js";
import type { BrowserWorkerResponse } from "../../packages/webgpu/src/worker/protocol.js";

function byteAlphabet(): string[] {
  const visible = [
    ...Array.from({ length: 94 }, (_, index) => index + 33),
    ...Array.from({ length: 12 }, (_, index) => index + 161),
    ...Array.from({ length: 82 }, (_, index) => index + 174),
  ];
  const visibleSet = new Set(visible);
  const codePoints = Array.from({ length: 256 }, () => 0);
  for (const value of visible) codePoints[value] = value;
  let added = 0;
  for (let value = 0; value < 256; value += 1) if (!visibleSet.has(value)) codePoints[value] = 256 + added++;
  return codePoints.map((codePoint) => String.fromCodePoint(codePoint!));
}

function makeSafetensors(tensors: Record<string, { shape: number[]; values: Float32Array }>, name = "tiny-gpt2.safetensors"): File {
  const header: Record<string, unknown> = {};
  const chunks: Uint8Array[] = [];
  let offset = 0;
  for (const [tensorName, tensor] of Object.entries(tensors)) {
    const bytes = new Uint8Array(tensor.values.buffer, tensor.values.byteOffset, tensor.values.byteLength).slice();
    header[tensorName] = { dtype: "F32", shape: tensor.shape, data_offsets: [offset, offset + bytes.byteLength] };
    chunks.push(bytes);
    offset += bytes.byteLength;
  }
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  return new File([prefix, headerBytes, ...chunks], name);
}

function sequence(length: number, formula: (index: number) => number): Float32Array {
  return Float32Array.from({ length }, (_, index) => formula(index));
}

async function makeTinySelection() {
  const alphabet = byteAlphabet();
  const vocab = Object.fromEntries(alphabet.map((piece, id) => [piece, id]));
  vocab.ab = 256;
  const configuration = {
    model_type: "gpt2",
    n_embd: 4,
    n_layer: 1,
    n_head: 2,
    n_inner: 16,
    vocab_size: 257,
    n_positions: 8,
    activation_function: "gelu_new",
    layer_norm_epsilon: 1e-5,
  };
  const tokenizerFile = new File([JSON.stringify({
    model: { type: "BPE", vocab, merges: ["a b"] },
    pre_tokenizer: { type: "ByteLevel", add_prefix_space: false },
  })], "tokenizer.json");
  const zeros = (length: number) => new Float32Array(length);
  const tensors: Record<string, { shape: number[]; values: Float32Array }> = {
    "wte.weight": { shape: [257, 4], values: sequence(257 * 4, (index) => ((Math.floor(index / 4) + index % 4 * 3) % 19 - 9) * 0.013) },
    "wpe.weight": { shape: [8, 4], values: sequence(8 * 4, (index) => (index % 7 - 3) * 0.02) },
    "ln_f.weight": { shape: [4], values: new Float32Array([1, 1, 1, 1]) },
    "ln_f.bias": { shape: [4], values: new Float32Array([0.1, -0.2, 0.3, -0.4]) },
    "h.0.ln_1.weight": { shape: [4], values: new Float32Array([1, 1, 1, 1]) },
    "h.0.ln_1.bias": { shape: [4], values: zeros(4) },
    "h.0.attn.c_attn.weight": { shape: [4, 12], values: zeros(4 * 12) },
    "h.0.attn.c_attn.bias": { shape: [12], values: zeros(12) },
    "h.0.attn.c_proj.weight": { shape: [4, 4], values: zeros(4 * 4) },
    "h.0.attn.c_proj.bias": { shape: [4], values: zeros(4) },
    "h.0.ln_2.weight": { shape: [4], values: new Float32Array([1, 1, 1, 1]) },
    "h.0.ln_2.bias": { shape: [4], values: zeros(4) },
    "h.0.mlp.c_fc.weight": { shape: [4, 16], values: zeros(4 * 16) },
    "h.0.mlp.c_fc.bias": { shape: [16], values: zeros(16) },
    "h.0.mlp.c_proj.weight": { shape: [16, 4], values: zeros(16 * 4) },
    "h.0.mlp.c_proj.bias": { shape: [4], values: zeros(4) },
  };
  const weights = makeSafetensors(tensors);
  const parsed = await parseSafetensorsHeader(weights);
  const tokenizer = await parseGpt2Tokenizer(tokenizerFile);
  const configurationFile = new File([JSON.stringify(configuration)], "config.json");
  const selection = await describeGpt2CpuModel([{ file: weights, parsed }], configuration, tokenizerFile, configurationFile.size);
  return { selection, tokenizer, weights, configuration, configurationFile, tokenizerFile };
}

describe("streamed GPT-2 browser CPU path", () => {
  it("encodes and decodes with GPT-2 ByteLevel BPE merge rules", async () => {
    const { tokenizer } = await makeTinySelection();
    const ids = tokenizer.encode("abx");
    expect(ids).toEqual([256, 120]);
    expect(tokenizer.decode(ids)).toBe("abx");
  });

  it("runs real tensor operations and compares a layer residual intervention", async () => {
    const { selection } = await makeTinySelection();
    const baseline = await runGpt2CpuPrediction(selection, [256]);
    const comparison = await runGpt2CpuComparison(selection, "ab", { layer: 0, scale: 0 });
    expect(baseline.logits).toHaveLength(257);
    expect(baseline.logits.every(Number.isFinite)).toBe(true);
    expect(comparison.tokenIds).toEqual([256]);
    expect(comparison.baselineTopTokenId).toBe(baseline.topTokens[0]!.id);
    expect(comparison.maxAbsoluteLogitDifference).toBeGreaterThan(0);
    expect(comparison.intervention).toEqual({ kind: "residual-scale", layer: 0, scale: 0 });
    expect(comparison.limitations).toContain("A one-prompt residual-scale comparison is exploratory and is not an optimization result or a held-out evaluation.");
  });

  it("routes GPT-2 inspection and CPU execution through the browser worker without WebGPU", async () => {
    const fixture = await makeTinySelection();
    const responses: BrowserWorkerResponse[] = [];
    const dispatch = installBrowserAnalysisWorker({
      addEventListener() {},
      postMessage(response) { responses.push(response); },
    }, { gpuApi: () => null });

    await dispatch({
      id: "inspect-gpt2",
      type: "INSPECT_MODEL",
      files: [fixture.weights],
      configurationFile: fixture.configurationFile,
      tokenizerFile: fixture.tokenizerFile,
    });
    expect(responses).toContainEqual(expect.objectContaining({
      id: "inspect-gpt2",
      type: "MODEL_LOADED",
      gpt2Execution: expect.objectContaining({ available: true, info: expect.objectContaining({ backend: "cpu-streamed-f32" }) }),
    }));

    await dispatch({ id: "run-gpt2", type: "RUN_INSPECTED_GPT2_MODEL", prompt: "ab", intervention: { layer: 0, scale: 0 } });
    expect(responses).toContainEqual(expect.objectContaining({
      id: "run-gpt2",
      type: "GPT2_COMPARISON_RESULT",
      result: expect.objectContaining({ tokenIds: [256], intervention: { kind: "residual-scale", layer: 0, scale: 0 } }),
    }));
  });

  it("rejects a streamed selection whose estimated peak exceeds the 1 GiB CPU budget", async () => {
    const alphabet = byteAlphabet();
    const vocab = Object.fromEntries(alphabet.map((piece, id) => [piece, id]));
    vocab.ab = 256;
    const tokenizerFile = new File([JSON.stringify({ model: { type: "BPE", vocab, merges: ["a b"] }, pre_tokenizer: { type: "ByteLevel" } })], "tokenizer.json");
    const { selection } = await makeTinySelection();
    const weights = selection.tensors.get("wte.weight")!.file as File;
    const parsed = await parseSafetensorsHeader(weights);
    await expect(describeGpt2CpuModel(
      [{ file: weights, parsed }],
      { model_type: "gpt2", n_embd: 4, n_layer: 1, n_head: 2, n_inner: 16, vocab_size: 257, n_positions: 8, activation_function: "gelu_new" },
      tokenizerFile,
      1_020_000_000,
    )).rejects.toThrow("browser CPU budget");
  });
});
