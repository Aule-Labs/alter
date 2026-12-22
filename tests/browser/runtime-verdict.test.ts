import { describe, expect, it } from "vitest";
import { decideRuntimeVerdict, type RuntimeBackend, type RuntimeCandidate, type RuntimeValue } from "../../apps/web/src/lib/runtime-verdict.js";

const known = <T>(value: T, source: RuntimeValue<T>["source"] = "measured"): RuntimeValue<T> => ({ value, source });

function candidate(backend: RuntimeBackend, options: Partial<RuntimeCandidate> = {}): RuntimeCandidate {
  return {
    backend,
    available: known(true),
    supportsModel: known(true),
    usableMemoryBytes: known(2_000),
    maxBufferBytes: known(2_000),
    largestRequiredBufferBytes: 500,
    supportsTiling: true,
    ...options,
  };
}

describe("runtime verdict", () => {
  it("selects browser when browser and native constraints tie", () => {
    const tied = [
      candidate("webgpu", { usableMemoryBytes: known(1_000) }),
      candidate("cpu", { usableMemoryBytes: known(1_000) }),
    ];
    const result = decideRuntimeVerdict({ fixedBytes: 500, requestedContextTokens: 5, kvBytesPerToken: 100 }, tied);
    expect(result.code).toBe("runs_in_browser");
    expect(result.backend).toBe("webgpu");
  });

  it("routes supported models to native when the browser adapter does not support them", () => {
    const result = decideRuntimeVerdict({ fixedBytes: 500, requestedContextTokens: 1, kvBytesPerToken: 0 }, [
      candidate("webgpu", { supportsModel: known(false) }),
      candidate("cpu"),
    ]);
    expect(result).toMatchObject({ code: "needs_native", backend: "cpu" });
  });

  it("checks every native backend before reporting a fit", () => {
    const result = decideRuntimeVerdict({ fixedBytes: 500, requestedContextTokens: 1, kvBytesPerToken: 0 }, [
      candidate("webgpu", { supportsModel: known(false) }),
      candidate("cpu", { usableMemoryBytes: known(400) }),
      candidate("cuda", { usableMemoryBytes: known(1_000) }),
    ]);
    expect(result).toMatchObject({ code: "needs_native", backend: "cuda" });
  });

  it("reports the largest context that fits", () => {
    const result = decideRuntimeVerdict({ fixedBytes: 500, requestedContextTokens: 10, kvBytesPerToken: 100 }, [
      candidate("cpu", { usableMemoryBytes: known(1_000) }),
    ]);
    expect(result).toMatchObject({ code: "needs_smaller_context", maxContextTokens: 5, estimatedBytes: 1_000 });
  });

  it("labels quantization as a future sizing suggestion", () => {
    const result = decideRuntimeVerdict({
      fixedBytes: 900,
      requestedContextTokens: 1,
      kvBytesPerToken: 0,
      quantizedAlternatives: [{ name: "int8", estimatedBytes: 500 }],
    }, [candidate("cpu", { usableMemoryBytes: known(600) })]);
    expect(result).toMatchObject({ code: "needs_quantization", suggestedQuantization: "int8", estimatedBytes: 500 });
    expect(result.reason).toContain("does not mean that quantized execution is implemented");
  });

  it("reports a known memory failure", () => {
    const result = decideRuntimeVerdict({ fixedBytes: 1_500, requestedContextTokens: 1, kvBytesPerToken: 0 }, [
      candidate("cpu", { usableMemoryBytes: known(1_000) }),
    ]);
    expect(result).toMatchObject({ code: "does_not_fit", availableBytes: 1_000 });
  });

  it("keeps unknown device memory unknown", () => {
    const result = decideRuntimeVerdict({ fixedBytes: 500, requestedContextTokens: 1, kvBytesPerToken: 0 }, [
      candidate("webgpu", { usableMemoryBytes: known(null, "unknown") }),
    ]);
    expect(result.code).toBe("unknown_device");
  });

  it("returns metadata-only when all available adapters reject the architecture", () => {
    const result = decideRuntimeVerdict({ fixedBytes: 500, requestedContextTokens: 1, kvBytesPerToken: 0 }, [
      candidate("webgpu", { supportsModel: known(false) }),
      candidate("cpu", { supportsModel: known(false) }),
    ]);
    expect(result.code).toBe("metadata_only");
  });

  it("respects a per-buffer constraint when the backend has no tiling", () => {
    const result = decideRuntimeVerdict({ fixedBytes: 500, requestedContextTokens: 1, kvBytesPerToken: 0 }, [
      candidate("webgpu", { maxBufferBytes: known(128), largestRequiredBufferBytes: 256, supportsTiling: false }),
    ]);
    expect(result.code).toBe("does_not_fit");
  });

  it("does not suggest a quantized fit when its largest buffer exceeds the device limit", () => {
    const result = decideRuntimeVerdict({
      fixedBytes: 900,
      requestedContextTokens: 1,
      kvBytesPerToken: 0,
      quantizedAlternatives: [{ name: "int8", estimatedBytes: 500 }],
    }, [candidate("webgpu", {
      usableMemoryBytes: known(600),
      maxBufferBytes: known(128),
      largestRequiredBufferBytes: 256,
      supportsTiling: false,
    })]);
    expect(result.code).toBe("does_not_fit");
  });

  it("returns unknown instead of overflowing a byte estimate", () => {
    const result = decideRuntimeVerdict({
      fixedBytes: Number.MAX_SAFE_INTEGER,
      requestedContextTokens: Number.MAX_SAFE_INTEGER,
      kvBytesPerToken: Number.MAX_SAFE_INTEGER,
    }, [candidate("cpu")]);
    expect(result.code).toBe("unknown_device");
    expect(result.reason).toContain("represent safely");
  });
});
