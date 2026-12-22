import { describe, expect, it, vi } from "vitest";
import { RUNTIME_LIMITS_V1 } from "@alter/shared";
import { inspectModelMetadata, inspectRemoteModelMetadata } from "../../packages/webgpu/src/metadata-reader.js";
import { MAX_COMBINED_SAFETENSORS_HEADER_BYTES, MAX_CONFIG_JSON_BYTES, MAX_SAFETENSORS_HEADER_BYTES, MAX_SAFETENSORS_SHARDS, MAX_SAFETENSORS_TENSORS, conservativeBrowserProfile } from "../../packages/webgpu/src/resource.js";

const encoder = new TextEncoder();

function safetensors(name: string, header: Record<string, unknown>, payloadBytes: number): File {
  const headerBytes = encoder.encode(JSON.stringify(header));
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  return new File([prefix, headerBytes, new Uint8Array(payloadBytes)], name);
}

function config(value: unknown = {
  model_type: "llama",
  num_hidden_layers: 3,
  hidden_size: 16,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  head_dim: 4,
  intermediate_size: 32,
  vocab_size: 100,
  torch_dtype: "float16",
}) {
  return new File([JSON.stringify(value)], "config.json");
}

describe("Tier 0 metadata reader", () => {
  it("uses shared header, config, operation, shard, and tensor parser caps", () => {
    expect(MAX_SAFETENSORS_HEADER_BYTES).toBe(RUNTIME_LIMITS_V1.maxHeaderBytes);
    expect(MAX_COMBINED_SAFETENSORS_HEADER_BYTES).toBe(RUNTIME_LIMITS_V1.maxTotalHeaderBytes);
    expect(MAX_CONFIG_JSON_BYTES).toBe(RUNTIME_LIMITS_V1.maxConfigJsonBytes);
    expect(conservativeBrowserProfile.maxOperationMs).toBe(RUNTIME_LIMITS_V1.maxOperationMs);
    expect(MAX_SAFETENSORS_SHARDS).toBe(RUNTIME_LIMITS_V1.modelMetadata.browser.maxShards);
    expect(MAX_SAFETENSORS_TENSORS).toBe(RUNTIME_LIMITS_V1.modelMetadata.browser.maxTensors);
  });

  it("treats shared v1 limits as ceilings while allowing stricter caller limits", async () => {
    const valid = config();
    const ceilingCases: Array<[string, Record<string, number>]> = [
      ["maxHeaderBytes", { maxHeaderBytes: RUNTIME_LIMITS_V1.maxHeaderBytes + 1 }],
      ["maxCombinedHeaderBytes", { maxCombinedHeaderBytes: RUNTIME_LIMITS_V1.maxTotalHeaderBytes + 1 }],
      ["maxConfigBytes", { maxConfigBytes: RUNTIME_LIMITS_V1.maxConfigJsonBytes + 1 }],
      ["maxOperationMs", { maxOperationMs: RUNTIME_LIMITS_V1.maxOperationMs + 1 }],
    ];
    for (const [name, override] of ceilingCases) {
      await expect(inspectModelMetadata([], { configurationFile: valid, ...override })).rejects.toThrow(`${name} cannot exceed the shared runtime limit v1 ceiling`);
    }
    await expect(inspectModelMetadata([], { configurationFile: valid, maxHeaderBytes: RUNTIME_LIMITS_V1.maxHeaderBytes - 1 }))
      .rejects.toThrow(/At least one Safetensors shard/);
    await expect(inspectModelMetadata([], { configurationFile: valid, maxShards: MAX_SAFETENSORS_SHARDS + 1 }))
      .rejects.toThrow(`maxShards cannot exceed the browser parser cap of ${MAX_SAFETENSORS_SHARDS}`);
    await expect(inspectModelMetadata([], { configurationFile: valid, maxTensors: MAX_SAFETENSORS_TENSORS + 1 }))
      .rejects.toThrow(`maxTensors cannot exceed the browser parser cap of ${MAX_SAFETENSORS_TENSORS}`);
  });

  it("reports config-derived dimensions, exact dtype bytes, scoped hashes, and GQA layout", async () => {
    const file = safetensors("model.safetensors", {
      "model.layers.0.attn.weight": { dtype: "F16", shape: [2], data_offsets: [0, 4] },
      "model.layers.0.mlp.weight": { dtype: "F32", shape: [2], data_offsets: [4, 12] },
    }, 12);
    const report = await inspectModelMetadata([file], { configurationFile: config() });
    expect(report).toMatchObject({
      schemaVersion: "1.0",
      layerCount: 3,
      attentionLayout: { queryHeads: 4, kvHeads: 2, headDim: 4 },
      parameterCount: 4,
      tensorCount: 2,
      bytesByDType: { F16: 4, F32: 8 },
      tensorBytes: 12,
      tensorBytesConfidence: "exact",
      supportStatus: "not-yet-supported",
    });
    expect(report.spec.familyId).toBe("llama");
    expect(report.files.map(({ scope }) => scope)).toEqual(["config", "header"]);
    expect(report.files.every(({ sha256 }) => /^[a-f0-9]{64}$/.test(sha256))).toBe(true);
    expect(report.warnings.join(" ")).toContain("payload bytes were not read or hashed");
  });

  it("maps unknown model types to unknown with a clear unsupported warning", async () => {
    const report = await inspectModelMetadata([
      safetensors("model.safetensors", { weight: { dtype: "I8", shape: [1], data_offsets: [0, 1] } }, 1),
    ], { configurationFile: config({ model_type: "future-arch" }) });
    expect(report.spec.familyId).toBe("unknown");
    expect(report.supportStatus).toBe("not-yet-supported");
    expect(report.warnings.join(" ")).toContain("future-arch is not recognized");
  });

  it("validates a shard index and applies the configured shard/tensor caps", async () => {
    const first = safetensors("part-1.safetensors", { a: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }, 4);
    const second = safetensors("part-2.safetensors", { b: { dtype: "F16", shape: [1], data_offsets: [0, 2] } }, 2);
    const index = new File([JSON.stringify({ weight_map: { a: "part-1.safetensors", b: "part-2.safetensors" } })], "model.safetensors.index.json");
    const report = await inspectModelMetadata([first, second], { configurationFile: config({ model_type: "gpt2", n_layer: 1, n_head: 2, n_embd: 4 }), indexFile: index });
    expect(report.parameterCount).toBe(2);
    expect(report.attentionLayout).toEqual({ queryHeads: 2, kvHeads: 2, headDim: 2 });
    expect(report.supportStatus).toBe("supported");
    expect(report.files).toHaveLength(4);
    await expect(inspectModelMetadata([first, second], { configurationFile: config(), indexFile: index, maxShards: 1 }))
      .rejects.toThrow(/shard limit/);
    await expect(inspectModelMetadata([first, second], { configurationFile: config(), indexFile: index, maxTensors: 1 }))
      .rejects.toThrow(/tensor limit/);
  });

  it("rejects missing indexes for multiple shards and malformed config JSON", async () => {
    const first = safetensors("part-1.safetensors", { a: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }, 4);
    const second = safetensors("part-2.safetensors", { b: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }, 4);
    await expect(inspectModelMetadata([first, second], { configurationFile: config() })).rejects.toThrow(/index.json is required/);
    await expect(inspectModelMetadata([first], { configurationFile: new File(['{"model_type":"x","model_type":"y"}'], "config.json") }))
      .rejects.toThrow(/duplicate keys/);
    await expect(inspectModelMetadata([first], { configurationFile: new File(["[]"], "config.json") })).rejects.toThrow(/JSON object/);
    await expect(inspectModelMetadata([first], {} as { configurationFile: File }))
      .rejects.toThrow(/config.json Blob is required/);
  });

  it("rejects truncated, oversized, out-of-bounds, overlapping, and shape-mismatched headers", async () => {
    await expect(inspectModelMetadata([new File([new Uint8Array([1, 2, 3])], "short.safetensors")], { configurationFile: config() }))
      .rejects.toThrow(/8-byte prefix/);
    const valid = safetensors("large-header.safetensors", { x: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }, 4);
    await expect(inspectModelMetadata([valid], { configurationFile: config(), maxHeaderBytes: 2 })).rejects.toThrow(/oversized header/);
    await expect(inspectModelMetadata([safetensors("bounds.safetensors", { x: { dtype: "F32", shape: [2], data_offsets: [0, 4] } }, 4)], { configurationFile: config() }))
      .rejects.toThrow(/offsets inconsistent/);
    await expect(inspectModelMetadata([safetensors("overlap.safetensors", {
      x: { dtype: "F32", shape: [2], data_offsets: [0, 8] },
      y: { dtype: "F32", shape: [2], data_offsets: [4, 12] },
    }, 12)], { configurationFile: config() })).rejects.toThrow(/overlaps/);
    await expect(inspectModelMetadata([safetensors("gap.safetensors", {
      x: { dtype: "F32", shape: [1], data_offsets: [4, 8] },
    }, 8)], { configurationFile: config() })).rejects.toThrow(/not contiguous/);
  });

  it("uses only HTTP range requests for remote weight metadata", async () => {
    const header = encoder.encode(JSON.stringify({ weight: { dtype: "BF16", shape: [2], data_offsets: [0, 4] } }));
    const prefix = new Uint8Array(8);
    new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength), true);
    const modelBytes = new Uint8Array(8 + header.byteLength + 4);
    modelBytes.set(prefix, 0);
    modelBytes.set(header, 8);
    const configBytes = encoder.encode(JSON.stringify({ model_type: "mistral", num_hidden_layers: 2, hidden_size: 8, num_attention_heads: 2, num_key_value_heads: 1, head_dim: 4 }));
    const ranges: string[] = [];
    const fetchImpl = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("config.json")) return new Response(configBytes, { status: 200 });
      if (url.endsWith("model.safetensors.index.json")) return new Response(null, { status: 404 });
      const range = new Headers(init?.headers).get("Range");
      if (!range) return new Response("full download forbidden", { status: 200 });
      ranges.push(range);
      const match = /^bytes=(\d+)-(\d+)$/.exec(range);
      if (!match) return new Response(null, { status: 416 });
      const start = Number(match[1]);
      const end = Number(match[2]);
      return new Response(modelBytes.slice(start, end + 1), {
        status: 206,
        headers: { "Content-Range": `bytes ${start}-${end}/${modelBytes.byteLength}` },
      });
    }) as typeof fetch;
    const report = await inspectRemoteModelMetadata({ configUrl: "https://example.test/model/config.json", fetchImpl });
    expect(report.attentionLayout).toEqual({ queryHeads: 2, kvHeads: 1, headDim: 4 });
    expect(report.bytesByDType).toEqual({ BF16: 4 });
    expect(ranges).toEqual(["bytes=0-7", `bytes=8-${7 + header.byteLength}`]);
  });

  it("cancels an oversized HTTP Range body before buffering it", async () => {
    let cancelled = false;
    let pulls = 0;
    const fetchImpl = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("config.json")) return new Response(JSON.stringify({ model_type: "gpt2" }), { status: 200 });
      if (url.endsWith("model.safetensors.index.json")) return new Response(null, { status: 404 });
      return new Response(new ReadableStream<Uint8Array>({
        pull(controller) {
          pulls += 1;
          controller.enqueue(new Uint8Array(9 * 1024 * 1024));
        },
        cancel() { cancelled = true; },
      }), {
        status: 206,
        headers: { "Content-Range": "bytes 0-7/64" },
      });
    }) as typeof fetch;
    await expect(inspectRemoteModelMetadata({ configUrl: "https://example.test/model/config.json", fetchImpl }))
      .rejects.toThrow(/exceeds its 8-byte response bound/);
    expect(cancelled).toBe(true);
    expect(pulls).toBeLessThan(3);
  });

  it("cancels a Range response when its Content-Range does not match", async () => {
    let cancelled = false;
    const fetchImpl = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("config.json")) return new Response(JSON.stringify({ model_type: "gpt2" }), { status: 200 });
      if (url.endsWith("model.safetensors.index.json")) return new Response(null, { status: 404 });
      return new Response(new ReadableStream<Uint8Array>({
        pull(controller) { controller.enqueue(new Uint8Array(8)); },
        cancel() { cancelled = true; },
      }), {
        status: 206,
        headers: { "Content-Range": "bytes 8-15/64" },
      });
    }) as typeof fetch;
    await expect(inspectRemoteModelMetadata({ configUrl: "https://example.test/model/config.json", fetchImpl }))
      .rejects.toThrow(/mismatched HTTP range/);
    expect(cancelled).toBe(true);
  });

  it("returns OPERATION_TIMEOUT when report hashing finishes after the deadline", async () => {
    const header = encoder.encode(JSON.stringify({ weight: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }));
    const modelBytes = new Uint8Array(8 + header.byteLength + 4);
    new DataView(modelBytes.buffer).setBigUint64(0, BigInt(header.byteLength), true);
    modelBytes.set(header, 8);
    const configBytes = encoder.encode(JSON.stringify({ model_type: "gpt2" }));
    const fetchImpl = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("config.json")) return new Response(configBytes, { status: 200 });
      if (url.endsWith("model.safetensors.index.json")) return new Response(null, { status: 404 });
      const value = new Headers(init?.headers).get("Range");
      const match = value ? /^bytes=(\d+)-(\d+)$/.exec(value) : null;
      if (!match) return new Response(null, { status: 416 });
      const start = Number(match[1]);
      const end = Number(match[2]);
      return new Response(modelBytes.slice(start, end + 1), {
        status: 206,
        headers: { "Content-Range": `bytes ${start}-${end}/${modelBytes.byteLength}` },
      });
    }) as typeof fetch;
    const subtle = globalThis.crypto.subtle;
    const originalDigest = subtle.digest.bind(subtle);
    const digestSpy = vi.spyOn(subtle, "digest").mockImplementation(async (algorithm, data) => {
      await new Promise((resolve) => setTimeout(resolve, 250));
      return originalDigest(algorithm, data);
    });
    try {
      await expect(inspectRemoteModelMetadata({
        configUrl: "https://example.test/model/config.json",
        fetchImpl,
        maxOperationMs: 200,
      })).rejects.toMatchObject({ code: "OPERATION_TIMEOUT" });
      expect(digestSpy).toHaveBeenCalled();
    } finally {
      digestSpy.mockRestore();
    }
  });

  it("rejects credentialed URLs and aborts remote metadata work at its configured deadline", async () => {
    const neverResponds = (async (_input: RequestInfo | URL, init?: RequestInit) => new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
    })) as typeof fetch;
    await expect(inspectRemoteModelMetadata({ configUrl: "https://user:secret@example.test/model/config.json", fetchImpl: neverResponds }))
      .rejects.toThrow(/without embedded credentials/);
    await expect(inspectRemoteModelMetadata({ configUrl: "https://example.test/model/config.json", fetchImpl: neverResponds, maxOperationMs: 5 }))
      .rejects.toMatchObject({ code: "OPERATION_TIMEOUT" });
  });
});
