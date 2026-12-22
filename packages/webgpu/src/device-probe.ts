export type ProbeValueSource = "measured" | "reported" | "default" | "unknown";

export interface ProbeValue<T> {
  value: T | null;
  source: ProbeValueSource;
  detail?: string;
}

export interface WebGpuAdapterInfoLike {
  vendor?: unknown;
  architecture?: unknown;
  device?: unknown;
  description?: unknown;
}

export interface WebGpuAdapterProbeLike {
  readonly limits?: Record<string, unknown>;
  readonly features?: Iterable<string>;
  readonly info?: WebGpuAdapterInfoLike;
}

export interface WebGpuApiProbeLike {
  requestAdapter(): Promise<WebGpuAdapterProbeLike | null>;
}

export interface BrowserDeviceProbe {
  schemaVersion: "1.0";
  runtime: "browser-webgpu";
  available: ProbeValue<boolean>;
  adapterInfo: {
    vendor: ProbeValue<string>;
    architecture: ProbeValue<string>;
    device: ProbeValue<string>;
    description: ProbeValue<string>;
  };
  limits: Record<string, ProbeValue<number>>;
  specDefaults: Record<string, ProbeValue<number>>;
  features: {
    names: ProbeValue<string[]>;
    shaderF16: ProbeValue<boolean>;
  };
  elapsedMs: ProbeValue<number>;
  notes: string[];
}

/**
 * The default values below are WebGPU's baseline device limits. Adapter-reported
 * limits are returned separately; these defaults are not used as fallback
 * capabilities or memory estimates.
 */
export const WEBGPU_SPEC_DEFAULT_LIMITS = Object.freeze({
  maxBufferSize: 256 * 1024 * 1024,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxComputeWorkgroupStorageSize: 16 * 1024,
  maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupsPerDimension: 65_535,
});

const REQUIRED_LIMITS = Object.keys(WEBGPU_SPEC_DEFAULT_LIMITS);
const INFO_KEYS = ["vendor", "architecture", "device", "description"] as const;

function value<T>(item: T, source: ProbeValueSource, detail?: string): ProbeValue<T> {
  return detail === undefined ? { value: item, source } : { value: item, source, detail };
}

function unknown<T>(detail: string): ProbeValue<T> {
  return { value: null, source: "unknown", detail };
}

function infoValue(info: WebGpuAdapterInfoLike | undefined, key: typeof INFO_KEYS[number]): ProbeValue<string> {
  try {
    const field = info?.[key];
    return typeof field === "string" && field.length > 0
      ? value(field, "reported")
      : unknown("This browser did not expose this adapter information.");
  } catch {
    return unknown("Reading adapter information was blocked by the browser.");
  }
}

function reportedLimits(limits: Record<string, unknown> | undefined): Record<string, ProbeValue<number>> {
  const names = new Set([...REQUIRED_LIMITS, ...Object.keys(limits ?? {})]);
  const result: Record<string, ProbeValue<number>> = {};
  for (const name of [...names].sort()) {
    try {
      const item = limits?.[name];
      result[name] = typeof item === "number" && Number.isSafeInteger(item) && item >= 0
        ? value(item, "reported")
        : unknown("The adapter did not report this limit.");
    } catch {
      result[name] = unknown("Reading this adapter limit was blocked by the browser.");
    }
  }
  return result;
}

function defaultLimits(): Record<string, ProbeValue<number>> {
  return Object.fromEntries(Object.entries(WEBGPU_SPEC_DEFAULT_LIMITS).map(([name, item]) => [name, value(item, "default")])) as Record<string, ProbeValue<number>>;
}

function unavailable(detail: string, source: ProbeValueSource, elapsedMs: number): BrowserDeviceProbe {
  const unknownInfo = Object.fromEntries(INFO_KEYS.map((key) => [key, unknown<string>(detail)])) as BrowserDeviceProbe["adapterInfo"];
  const unknownFeatures: BrowserDeviceProbe["features"] = {
    names: unknown<string[]>(detail),
    shaderF16: unknown<boolean>(detail),
  };
  return {
    schemaVersion: "1.0",
    runtime: "browser-webgpu",
    available: value(false, source, detail),
    adapterInfo: unknownInfo,
    limits: reportedLimits(undefined),
    specDefaults: defaultLimits(),
    features: unknownFeatures,
    elapsedMs: value(elapsedMs, "measured"),
    notes: ["WebGPU availability and per-resource limits do not reveal total free GPU memory."],
  };
}

function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("WebGPU adapter probe timed out.")), timeoutMs);
    promise.then(
      (result) => { clearTimeout(timer); resolve(result); },
      (error: unknown) => { clearTimeout(timer); reject(error); },
    );
  });
}

/** Describe an adapter already acquired by a worker, avoiding a second requestAdapter call. */
export function describeWebGpuAdapter(adapter: WebGpuAdapterProbeLike | null, elapsedMs = 0): BrowserDeviceProbe {
  if (adapter === null) return unavailable("No WebGPU adapter was returned by the browser.", "measured", Math.max(0, elapsedMs));
  let featureNames: string[] | null = null;
  try {
    featureNames = adapter.features ? [...adapter.features].sort() : null;
  } catch {
    featureNames = null;
  }
  return {
    schemaVersion: "1.0",
    runtime: "browser-webgpu",
    available: value(true, "measured"),
    adapterInfo: {
      vendor: infoValue(adapter.info, "vendor"),
      architecture: infoValue(adapter.info, "architecture"),
      device: infoValue(adapter.info, "device"),
      description: infoValue(adapter.info, "description"),
    },
    limits: reportedLimits(adapter.limits),
    specDefaults: defaultLimits(),
    features: {
      names: featureNames === null ? unknown("The browser did not expose adapter features.") : value(featureNames, "reported"),
      shaderF16: featureNames === null
        ? unknown("The browser did not expose adapter features.")
        : value(featureNames.includes("shader-f16"), "reported"),
    },
    elapsedMs: value(Math.max(0, elapsedMs), "measured"),
    notes: ["Adapter limits are per-resource constraints; WebGPU does not expose total free GPU memory."],
  };
}

/** Query the browser's WebGPU adapter without creating a device or allocating model buffers. */
export async function probeWebGpuDevice(
  gpu: WebGpuApiProbeLike | null | undefined,
  options: { timeoutMs?: number; now?: () => number } = {},
): Promise<BrowserDeviceProbe> {
  const timeoutMs = options.timeoutMs ?? 1_000;
  const now = options.now ?? (() => performance.now());
  const started = now();
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    return unavailable("The probe timeout must be a positive finite number.", "unknown", Math.max(0, now() - started));
  }
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    return unavailable("navigator.gpu is unavailable in this browser context.", "reported", Math.max(0, now() - started));
  }

  let adapter: WebGpuAdapterProbeLike | null;
  try {
    adapter = await withTimeout(gpu.requestAdapter(), timeoutMs);
  } catch (error) {
    const detail = error instanceof Error ? error.message : "The browser failed to query a WebGPU adapter.";
    return unavailable(detail, "unknown", Math.max(0, now() - started));
  }
  const elapsedMs = Math.max(0, now() - started);
  return describeWebGpuAdapter(adapter, elapsedMs);
}

