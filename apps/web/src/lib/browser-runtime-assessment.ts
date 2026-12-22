import type { BrowserWorkerResponse } from "@alter/webgpu";
import { decideRuntimeVerdict, type RuntimeVerdict } from "./runtime-verdict.js";

type RuntimeProfile = Extract<BrowserWorkerResponse, { type: "RUNTIME_PROFILE" }>;

/** Build a browser-only verdict without treating per-buffer limits as free VRAM. */
export function assessBrowserModel(
  profile: RuntimeProfile | null,
  estimatedBytes: number | null,
  supportsDenseExecution: boolean,
): RuntimeVerdict | null {
  if (!profile) return null;
  if (supportsDenseExecution && estimatedBytes === null) {
    return {
      code: "unknown_device",
      backend: null,
      estimatedBytes: null,
      availableBytes: null,
      maxContextTokens: null,
      suggestedQuantization: null,
      reason: "The model memory estimate is incomplete, and WebGPU does not report total free memory; Alter cannot give a fit verdict.",
      sources: [profile.probe.available.source, "unknown"],
    };
  }

  const storageLimit = profile.probe.limits.maxStorageBufferBindingSize;
  const candidate = {
    backend: "webgpu" as const,
    available: {
      value: profile.probe.available.value,
      source: profile.probe.available.source,
      ...(profile.probe.available.detail ? { note: profile.probe.available.detail } : {}),
    },
    supportsModel: {
      value: supportsDenseExecution,
      source: "reported" as const,
      note: "The existing Dense v1 validator determines browser execution support.",
    },
    usableMemoryBytes: {
      value: null,
      source: "unknown" as const,
      note: "WebGPU does not report total free VRAM; per-buffer limits cannot determine cumulative fit.",
    },
    maxBufferBytes: {
      value: storageLimit?.value ?? null,
      source: storageLimit?.source ?? "unknown" as const,
      ...(storageLimit?.detail ? { note: storageLimit.detail } : {}),
    },
    largestRequiredBufferBytes: null,
    supportsTiling: supportsDenseExecution,
  };

  return decideRuntimeVerdict(
    { fixedBytes: estimatedBytes ?? 0, requestedContextTokens: 1, kvBytesPerToken: 0 },
    [candidate],
  );
}
