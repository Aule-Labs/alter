import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { validateConflictRadarReport, validateWeightDiffReport } from "@alter/shared";
import { runBrowserConflictRadar, runBrowserWeightDiff, type BrowserCheckpointSelection } from "../../packages/webgpu/src/weight-diff-browser.js";
import { installBrowserAnalysisWorker } from "../../packages/webgpu/src/worker/analysis.worker.js";
import { validateBrowserWorkerRequest, type BrowserWorkerRequest, type BrowserWorkerResponse } from "../../packages/webgpu/src/worker/protocol.js";
import { Workbench } from "../../apps/web/src/pages/Workbench.js";

function makeSafetensors(name: string, values: number[]): File {
  const header = new TextEncoder().encode(JSON.stringify({
    [name]: { dtype: "F32", shape: [values.length], data_offsets: [0, values.length * 4] },
  }));
  const padding = new Uint8Array((8 - (header.byteLength % 8)) % 8).fill(0x20);
  const prefix = new Uint8Array(8);
  new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength + padding.byteLength), true);
  return new File([prefix, header, padding, new Float32Array(values)], "weights.safetensors");
}

function select(name: string, values: number[]): BrowserCheckpointSelection {
  return { files: [makeSafetensors(name, values)] };
}

function workerHarness() {
  const responses: BrowserWorkerResponse[] = [];
  const scope = {
    addEventListener() {},
    postMessage(response: BrowserWorkerResponse) { responses.push(response); },
  };
  const dispatch = installBrowserAnalysisWorker(scope);
  return { dispatch, responses };
}

async function waitForResponse(responses: BrowserWorkerResponse[], predicate: (response: BrowserWorkerResponse) => boolean): Promise<void> {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (responses.some(predicate)) return;
    await new Promise((resolve) => setTimeout(resolve, 1));
  }
  throw new Error("Timed out waiting for the browser analysis worker response.");
}

describe("browser Weight Diff and Conflict Radar", () => {
  it("emits reports that round-trip through shared validators", async () => {
    const name = "transformer.h.0.mlp.c_fc.weight";
    const diff = await runBrowserWeightDiff(select(name, [0, 0]), select(name, [1, -1]));
    expect(validateWeightDiffReport(JSON.parse(JSON.stringify(diff))).valid).toBe(true);
    expect(diff.operation).toBe("weight-diff");
    expect(diff.tensors[0]?.metrics?.deltaL2).toBeCloseTo(Math.sqrt(2));

    const radar = await runBrowserConflictRadar(select(name, [0, 0]), select(name, [1, 0]), select(name, [0, 1]));
    expect(validateConflictRadarReport(JSON.parse(JSON.stringify(radar))).valid).toBe(true);
    expect(radar.operation).toBe("conflict-radar");
    expect(radar.tensors[0]?.metrics?.classification).toBe("orthogonal");

    const { dispatch, responses } = workerHarness();
    await dispatch({
      id: "radar-report",
      type: "RUN_CONFLICT_RADAR",
      base: select(name, [0, 0]),
      modelA: select(name, [1, 0]),
      modelB: select(name, [0, 1]),
    });
    const workerResponse = responses.find((item) => item.id === "radar-report" && item.type === "CONFLICT_RADAR_REPORT");
    expect(workerResponse?.type).toBe("CONFLICT_RADAR_REPORT");
    if (workerResponse?.type === "CONFLICT_RADAR_REPORT") {
      expect(validateConflictRadarReport(JSON.parse(JSON.stringify(workerResponse.report))).valid).toBe(true);
    }
  });

  it("matches identical rank-one bias tensors in Conflict Radar", async () => {
    const name = "transformer.h.0.layer_norm.bias";
    const report = await runBrowserConflictRadar(
      select(name, [1, -2]),
      select(name, [1, -2]),
      select(name, [1, -2]),
    );

    expect(report.tensors[0]?.status).toBe("matched");
    expect(report.tensors[0]?.metrics?.classification).toBe("dormant");
    expect(report.summary.matchedTensorCount).toBe(1);
    expect(report.summary.missingInBaseCount).toBe(0);
    expect(report.summary.missingInModelACount).toBe(0);
    expect(report.summary.missingInModelBCount).toBe(0);
  });

  it("uses native canonical attention, output, MLP, and layer names", async () => {
    const cases = [
      { name: "transformer.h.0.attn.q_attn.weight", component: "attn_q", layerIndex: 0 },
      { name: "transformer.h.0.attn.qkv.weight", component: "attn_qkv", layerIndex: 0 },
      { name: "transformer.layer.0.attn.q_attn.weight", component: "attn_q", layerIndex: 0 },
      { name: "transformer.blocks.0.attn.qkv.weight", component: "attn_qkv", layerIndex: 0 },
      { name: "transformer.block.0.attn.qkv.weight", component: "attn_qkv", layerIndex: 0 },
      { name: "model.layers.2.self_attn.q_proj.weight", component: "attn_q", layerIndex: 2 },
      { name: "model.layers.0.attn.qkv_proj.weight", component: "attn_qkv", layerIndex: 0 },
      { name: "model.layers.0.q_proj.weight", component: "other", layerIndex: 0 },
      { name: "model.layers.0.qkv_proj.weight", component: "other", layerIndex: 0 },
      { name: "model.layers.0.mlp.w1.weight", component: "mlp", layerIndex: 0 },
      { name: "model.layers.0.mlp.w2.weight", component: "mlp", layerIndex: 0 },
      { name: "output_projection.weight", component: "lm_head", layerIndex: null },
    ] as const;
    for (const item of cases) {
      const report = await runBrowserWeightDiff(select(item.name, [0]), select(item.name, [1]), {
        ...(item.layerIndex === null ? {} : { layers: [item.layerIndex] }),
        components: [item.component],
      });
      expect(report.tensors).toHaveLength(1);
      expect(report.tensors[0]).toMatchObject({ name: item.name, component: item.component, layerIndex: item.layerIndex });
    }
  });

  it("enforces file and byte caps before payload reads", async () => {
    const validSelection = select("weight", [1]);
    const oversizedFiles = Array.from({ length: 65 }, () => makeSafetensors("weight", [1]));
    expect(validateBrowserWorkerRequest({
      id: "too-many-files",
      type: "RUN_WEIGHT_DIFF",
      base: { files: oversizedFiles },
      target: validSelection,
    })).toBe(false);

    class DeclaredOversizeBlob extends Blob {
      override get size(): number { return 3_000_000_001; }
    }
    const oversize = new DeclaredOversizeBlob([]);
    Object.defineProperty(oversize, "name", { value: "oversize.safetensors" });
    await expect(runBrowserWeightDiff({ files: [oversize] }, validSelection)).rejects.toMatchObject({ code: "MODEL_TOO_LARGE" });
    await expect(runBrowserWeightDiff(validSelection, validSelection, { maxRemoteBytes: 3_000_000_001 })).rejects.toMatchObject({ code: "MODEL_INVALID" });
  });

  it("rejects percent-encoded remote index traversal before requesting a shard", async () => {
    const indexUrl = "https://example.test/model/model.safetensors.index.json";
    const indexBytes = new TextEncoder().encode(JSON.stringify({
      weight_map: { weight: "%2e%2e%2foutside.safetensors" },
    }));
    const requestedUrls: string[] = [];
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      requestedUrls.push(url);
      const match = /^bytes=(\d+)-(\d+)$/.exec(new Headers(init?.headers).get("Range") ?? "");
      if (url !== indexUrl || !match) return new Response(null, { status: 416 });
      const start = Number(match[1]);
      const end = Number(match[2]);
      return new Response(indexBytes.slice(start, end + 1), {
        status: 206,
        headers: { "Content-Range": `bytes ${start}-${Math.min(end, indexBytes.byteLength - 1)}/${indexBytes.byteLength}` },
      });
    }) as typeof fetch;

    try {
      await expect(runBrowserWeightDiff(
        { url: "https://example.test/model/model.safetensors", indexUrl },
        select("weight", [1]),
      )).rejects.toMatchObject({ code: "MODEL_INVALID" });
      expect(requestedUrls).toEqual([indexUrl]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("accepts a remote header above 4 MiB through bounded ranges", async () => {
    const headerJson = new TextEncoder().encode(JSON.stringify({
      __metadata__: { padding: "x".repeat(4 * 1024 * 1024 + 128) },
      weight: { dtype: "F32", shape: [1], data_offsets: [0, 4] },
    }));
    const header = new Uint8Array(headerJson.byteLength + ((8 - (headerJson.byteLength % 8)) % 8)).fill(0x20);
    header.set(headerJson);
    expect(header.byteLength).toBeGreaterThan(4 * 1024 * 1024);
    expect(header.byteLength).toBeLessThanOrEqual(16 * 1024 * 1024);
    const prefix = new Uint8Array(8);
    new DataView(prefix.buffer).setBigUint64(0, BigInt(header.byteLength), true);
    const modelBytes = new Uint8Array(8 + header.byteLength + 4);
    modelBytes.set(prefix);
    modelBytes.set(header, 8);
    new DataView(modelBytes.buffer).setFloat32(8 + header.byteLength, 3, true);
    const requestedRanges: Array<{ start: number; length: number }> = [];
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
      const match = /^bytes=(\d+)-(\d+)$/.exec(new Headers(init?.headers).get("Range") ?? "");
      if (!match) return new Response(null, { status: 416 });
      const start = Number(match[1]);
      const end = Number(match[2]);
      if (start < 0 || end >= modelBytes.byteLength) return new Response(null, { status: 416 });
      requestedRanges.push({ start, length: end - start + 1 });
      return new Response(modelBytes.slice(start, end + 1), {
        status: 206,
        headers: { "Content-Range": `bytes ${start}-${end}/${modelBytes.byteLength}` },
      });
    }) as typeof fetch;

    try {
      const report = await runBrowserWeightDiff(
        { url: "https://example.test/model/model.safetensors" },
        select("weight", [2]),
      );
      expect(report.tensors[0]?.status).toBe("matched");
      expect(requestedRanges.length).toBeGreaterThan(2);
      expect(Math.max(...requestedRanges.map((range) => range.length))).toBeLessThanOrEqual(4 * 1024 * 1024);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("cancels an active worker analysis and suppresses its report", async () => {
    const { dispatch, responses } = workerHarness();
    let releaseRead!: () => void;
    const readGate = new Promise<void>((resolve) => { releaseRead = resolve; });
    class GatedBlob extends Blob {
      override async arrayBuffer(): Promise<ArrayBuffer> {
        await readGate;
        return super.arrayBuffer();
      }
    }
    const file = makeSafetensors("weight", [1]);
    const originalSlice = file.slice.bind(file);
    Object.defineProperty(file, "slice", {
      configurable: true,
      value: (start?: number, end?: number, contentType?: string) => new GatedBlob([originalSlice(start, end, contentType)]),
    });
    const request: BrowserWorkerRequest = {
      id: "diff-running",
      type: "RUN_WEIGHT_DIFF",
      base: { files: [file] },
      target: select("weight", [2]),
    };
    expect(validateBrowserWorkerRequest(request)).toBe(true);
    const running = dispatch(request);
    await waitForResponse(responses, (item) => item.id === "diff-running" && item.type === "PROGRESS");
    await dispatch({ id: "cancel-request", type: "CANCEL_EXPERIMENT", targetRequestId: "diff-running" });
    releaseRead();
    await running;

    expect(responses).toContainEqual({ id: "cancel-request", type: "CANCELLED" });
    expect(responses).toContainEqual({ id: "diff-running", type: "CANCELLED" });
    expect(responses.some((item) => item.id === "diff-running" && item.type === "WEIGHT_DIFF_REPORT")).toBe(false);
  });

  it("exposes report import and analysis controls in the Workbench UI", () => {
    const previousStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      value: { getItem: () => "[]", setItem: () => undefined },
    });
    try {
      const html = renderToStaticMarkup(createElement(Workbench));
      expect(html).toContain("Weight Diff &amp; Conflict Radar");
      expect(html).toContain("Load JSON report");
      expect(html).toContain("aria-label=\"Load a versioned Weight Diff or Conflict Radar JSON report\"");
      expect(html).toContain("2-way diff");
      expect(html).toContain("3-way conflict radar");
      expect(html).toContain("Layer filter");
      expect(html).toContain("Noise floor τ");
      expect(html).toContain("Remote byte cap (MiB)");
      expect(html).toContain("Try bundled synthetic fixture");
      expect(html).toContain("Browser comparisons accept up to 3 GB of combined files and do not compute attention-head slices");
    } finally {
      if (previousStorage) Object.defineProperty(globalThis, "localStorage", previousStorage);
      else Reflect.deleteProperty(globalThis, "localStorage");
    }
  });
});
