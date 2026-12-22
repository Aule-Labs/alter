import { describe, expect, it } from "vitest";
import { RUNTIME_LIMITS_V1 } from "@alter/shared";
import { AlterBrowserError } from "../../packages/webgpu/src/errors.js";
import { inspectSafetensorsFiles, parseSafetensorsHeader, parseSafetensorsHeaderSource, sampleTensorStatistics } from "../../packages/webgpu/src/safetensors.js";
import { parseJsonRejectingDuplicateKeys } from "../../packages/webgpu/src/strict-json.js";
import { MAX_CONFIG_JSON_BYTES, MAX_MODEL_BYTES, MAX_SAFETENSORS_HEADER_BYTES, MAX_SAFETENSORS_SHARDS, MAX_SAFETENSORS_TENSORS } from "../../packages/webgpu/src/resource.js";

function fileWithTensors(
  tensors: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>,
  values: Float32Array,
  name = "fixture.safetensors",
): File {
  const header = new TextEncoder().encode(JSON.stringify(tensors));
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength), true);
  return new File([prefix, header, values], name);
}

function prefixOnlyFile(name: string, headerBytes: bigint) {
  const calls: Array<[number, number]> = [];
  const blob = {
    name,
    size: 8 + Number(headerBytes) + 1,
    slice(start = 0, end = 0) {
      calls.push([start, end]);
      const prefix = new ArrayBuffer(8);
      new DataView(prefix).setBigUint64(0, headerBytes, true);
      return new Blob([prefix]);
    },
  } as unknown as Blob & { name: string };
  return { blob, calls };
}

function fileWithRawHeader(headerText: string, name = "raw.safetensors"): File {
  const unpaddedHeader = new TextEncoder().encode(headerText);
  const padding = (8 - (unpaddedHeader.byteLength % 8)) % 8;
  const header = new Uint8Array(unpaddedHeader.byteLength + padding);
  header.set(unpaddedHeader);
  header.fill(0x20, unpaddedHeader.byteLength);
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength), true);
  return new File([prefix, header, new Uint8Array(4)], name);
}

function fileWithManyTensors(count: number, name: string): File {
  const tensors: Record<string, { dtype: "F32"; shape: number[]; data_offsets: [number, number] }> = {};
  for (let index = 0; index < count; index += 1) {
    tensors[`tensor.${index}`] = { dtype: "F32", shape: [1], data_offsets: [index * 4, (index + 1) * 4] };
  }
  const header = new TextEncoder().encode(JSON.stringify(tensors));
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength), true);
  return new File([prefix, header, new Uint8Array(count * 4)], name);
}

describe("Safetensors browser inspector", () => {
  it("reads actual tensor names, shape, dtype, and byte spans", async () => {
    const file = fileWithTensors({ "transformer.h.0.attn.c_proj.weight": { dtype: "F32", shape: [2, 2], data_offsets: [0, 16] } }, new Float32Array([1, 2, 3, 4]));
    const parsed = await parseSafetensorsHeader(file);
    expect(parsed.tensors).toMatchObject([{ name: "transformer.h.0.attn.c_proj.weight", shape: [2, 2], dtype: "F32", elementCount: 4, byteLength: 16, layer: 0, component: "attention" }]);
    expect(parsed.tensors[0]?.dataEnd - parsed.tensors[0]?.dataStart).toBe(16);
  });

  it("rejects truncated headers, bad offsets, and impossible dimensions", async () => {
    await expect(parseSafetensorsHeader(new File([new Uint8Array([1, 2, 3])], "short.safetensors"))).rejects.toMatchObject({ code: "MODEL_INVALID" });
    const wrongBytes = fileWithTensors({ x: { dtype: "F32", shape: [2], data_offsets: [0, 4] } }, new Float32Array([1]));
    await expect(parseSafetensorsHeader(wrongBytes)).rejects.toMatchObject({ code: "TENSOR_INVALID" });

    const hugeShape = fileWithTensors({ x: { dtype: "F32", shape: [2_147_483_647, 2_147_483_647], data_offsets: [0, 8] } }, new Float32Array([1, 2]));
    await expect(parseSafetensorsHeader(hugeShape)).rejects.toMatchObject({ code: "TENSOR_INVALID" });
  });

  it("rejects a direct header tensor-limit override above the browser parser cap", async () => {
    await expect(parseSafetensorsHeaderSource(new File([], "empty.safetensors"), { tensorLimit: MAX_SAFETENSORS_TENSORS + 1 }))
      .rejects.toThrow(`tensorLimit cannot exceed the browser parser cap of ${MAX_SAFETENSORS_TENSORS}`);
  });

  it("rejects overlapping tensor ranges", async () => {
    const file = fileWithTensors({
      a: { dtype: "F32", shape: [2], data_offsets: [0, 8] },
      b: { dtype: "F32", shape: [2], data_offsets: [4, 12] },
    }, new Float32Array([1, 2, 3]));
    await expect(parseSafetensorsHeader(file)).rejects.toThrow(/overlaps/);
  });

  it("keeps direct header parser overrides under shared v1 ceilings", async () => {
    const file = fileWithTensors({ x: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }, new Float32Array([1]));
    await expect(parseSafetensorsHeaderSource(file, { maxHeaderBytes: RUNTIME_LIMITS_V1.maxHeaderBytes + 1 }))
      .rejects.toThrow(/maxHeaderBytes cannot exceed the shared runtime limit v1 ceiling/);
    await expect(parseSafetensorsHeaderSource(file, { maxCombinedHeaderBytes: RUNTIME_LIMITS_V1.maxTotalHeaderBytes + 1 }))
      .rejects.toThrow(/maxCombinedHeaderBytes cannot exceed the shared runtime limit v1 ceiling/);
  });

  it("rejects duplicate tensor names and nested header keys", async () => {
    const duplicateTensorNames = fileWithRawHeader('{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}');
    await expect(parseSafetensorsHeader(duplicateTensorNames)).rejects.toMatchObject({ code: "MODEL_INVALID" });

    const duplicateMetadataKeys = fileWithRawHeader('{"__metadata__":{"format":"one","format":"two"},"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}');
    await expect(parseSafetensorsHeader(duplicateMetadataKeys)).rejects.toMatchObject({ code: "MODEL_INVALID" });
  });

  it("rejects duplicate properties in selected config JSON, including decoded keys", () => {
    expect(() => parseJsonRejectingDuplicateKeys('{"model_type":"gpt2","model_type":"bert"}'))
      .toThrow("Duplicate JSON object key.");
    expect(() => parseJsonRejectingDuplicateKeys('{"model_type":"gpt2","nested":{"n_layer":1,"n_layer":2}}'))
      .toThrow("Duplicate JSON object key.");
    expect(() => parseJsonRejectingDuplicateKeys('{"model_type":"gpt2","model\\u005ftype":"bert"}'))
      .toThrow("Duplicate JSON object key.");
    expect(parseJsonRejectingDuplicateKeys('{"model_type":"gpt2","n_layer":2}'))
      .toEqual({ model_type: "gpt2", n_layer: 2 });
  });

  it("checks combined selected weight sizes before reading headers", async () => {
    const unreadableLargeShard = {
      size: 2_000_000_000,
      name: "large-a.safetensors",
      slice() { throw new Error("must reject before read"); },
    } as unknown as Blob & { name: string };
    const otherLargeShard = {
      size: 1_000_000_001,
      name: "large-b.safetensors",
      slice() { throw new Error("must reject before read"); },
    } as unknown as Blob & { name: string };
    await expect(inspectSafetensorsFiles([unreadableLargeShard, otherLargeShard])).rejects.toMatchObject({ code: "MODEL_TOO_LARGE" });
  });

  it("counts the actual config Blob in the exact combined 3 GB limit", async () => {
    const file = fileWithTensors({ weight: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }, new Float32Array([1]));
    const configurationFile = new File(["{}"], "config.json");
    const largeWeightFile = {
      name: file.name,
      size: MAX_MODEL_BYTES - configurationFile.size,
      slice: (start?: number, end?: number) => file.slice(start, end),
    } as Blob & { name: string };
    const exactLimit = await inspectSafetensorsFiles([largeWeightFile], { configurationFile });
    expect(exactLimit.manifest.totalFileBytes).toBe(MAX_MODEL_BYTES);

    const unreadableOverLimitFile = {
      name: file.name,
      size: largeWeightFile.size + 1,
      slice() { throw new Error("must reject before reading headers"); },
    } as unknown as Blob & { name: string };
    await expect(inspectSafetensorsFiles([unreadableOverLimitFile], { configurationFile }))
      .rejects.toMatchObject({ code: "MODEL_TOO_LARGE" });
  });

  it("rejects oversized or duplicate-key config JSON before model execution", async () => {
    const file = fileWithTensors({ weight: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }, new Float32Array([1]));
    const oversizedConfiguration = {
      size: MAX_CONFIG_JSON_BYTES + 1,
      arrayBuffer() { throw new Error("must reject before reading config"); },
    } as unknown as Blob;
    await expect(inspectSafetensorsFiles([file], { configurationFile: oversizedConfiguration }))
      .rejects.toMatchObject({ code: "MODEL_TOO_LARGE" });

    const duplicateConfiguration = new File(['{"model_type":"first","model_type":"second"}'], "config.json");
    await expect(inspectSafetensorsFiles([file], { configurationFile: duplicateConfiguration }))
      .rejects.toMatchObject({ code: "MODEL_INVALID" });
  });

  it("preflights per-file and combined header limits using only 8-byte prefixes", async () => {
    const tooLarge = prefixOnlyFile("oversized.safetensors", BigInt(MAX_SAFETENSORS_HEADER_BYTES + 1));
    await expect(inspectSafetensorsFiles([tooLarge.blob])).rejects.toMatchObject({ code: "MODEL_INVALID" });
    expect(tooLarge.calls).toEqual([[0, 8]]);

    const headerBytes = BigInt(Math.ceil(MAX_SAFETENSORS_HEADER_BYTES * 0.75));
    const shards = [
      prefixOnlyFile("first.safetensors", headerBytes),
      prefixOnlyFile("second.safetensors", headerBytes),
      prefixOnlyFile("third.safetensors", headerBytes),
    ];
    await expect(inspectSafetensorsFiles(shards.map(({ blob }) => blob))).rejects.toMatchObject({ code: "MODEL_INVALID" });
    for (const shard of shards) expect(shard.calls).toEqual([[0, 8]]);
  });

  it("rejects excessive shard and tensor counts", async () => {
    const unreadableShard = {
      size: 8,
      slice() { throw new Error("must reject before reading any prefix"); },
    } as unknown as Blob;
    await expect(inspectSafetensorsFiles(Array.from({ length: MAX_SAFETENSORS_SHARDS + 1 }, () => unreadableShard)))
      .rejects.toMatchObject({ code: "MODEL_TOO_LARGE" });

    const file = fileWithManyTensors(MAX_SAFETENSORS_TENSORS + 1, "too-many-tensors.safetensors");
    await expect(inspectSafetensorsFiles([file])).rejects.toMatchObject({ code: "MODEL_TOO_LARGE" });

    const firstShard = fileWithManyTensors(MAX_SAFETENSORS_TENSORS - 1, "first-shard.safetensors");
    const secondShard = fileWithRawHeader('{"malformed-a":{},"malformed-b":{}}', "second-shard.safetensors");
    await expect(inspectSafetensorsFiles([firstShard, secondShard])).rejects.toMatchObject({ code: "MODEL_TOO_LARGE" });
  });

  it("reports manifest metadata through the shared contract", async () => {
    const file = fileWithTensors({ "transformer.h.0.mlp.c_fc.weight": { dtype: "F32", shape: [2, 2], data_offsets: [0, 16] } }, new Float32Array([1, 2, 3, 4]));
    const configurationFile = new File([JSON.stringify({ model_type: "gpt2", n_layer: 1, n_head: 1, n_embd: 2 })], "config.json");
    const { manifest } = await inspectSafetensorsFiles([file], { configurationFile });
    expect(manifest).toMatchObject({ architecture: "gpt2", parameterCount: 4, tensorCount: 1, architectureDetails: { layers: 1, attentionHeads: 1, hiddenSize: 2 } });
    expect(manifest.supportedOperations).toEqual(["model-inspection", "tensor-statistics"]);
  });

  it("calculates finite-value statistics and marks bounded samples", async () => {
    const values = Float32Array.from({ length: 100_000 }, (_, index) => index);
    const file = fileWithTensors({ weight: { dtype: "F32", shape: [values.length], data_offsets: [0, values.byteLength] } }, values);
    const parsed = await parseSafetensorsHeader(file);
    const tensor = parsed.tensors[0]!;
    const stats = await sampleTensorStatistics(file, tensor, 512);
    expect(stats.sampled).toBe(true);
    expect(stats.sampledElements).toBe(512);
    expect(stats.totalElements).toBe(100_000);
    expect(stats.minimum).toBe(0);
    expect(stats.maximum).toBeGreaterThan(99_000);
    expect(stats.histogram).toHaveLength(32);
  });

  it("returns actionable typed errors", () => {
    const error = new AlterBrowserError("MODEL_TOO_LARGE", "over limit");
    expect(error).toMatchObject({ code: "MODEL_TOO_LARGE", message: "over limit" });
  });
});
