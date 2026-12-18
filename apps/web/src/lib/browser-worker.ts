import type { BrowserWorkerRequest, BrowserWorkerResponse } from "@alter/webgpu";

export class BrowserWorkerError extends Error {
  constructor(readonly code: string, message: string) {
    super(message);
    this.name = "BrowserWorkerError";
  }
}

type PendingRequest = {
  resolve: (response: BrowserWorkerResponse) => void;
  reject: (error: BrowserWorkerError) => void;
  onProgress?: (response: Extract<BrowserWorkerResponse, { type: "PROGRESS" }>) => void;
};

export class BrowserWorkerClient {
  private readonly worker: Worker;
  private readonly pending = new Map<string, PendingRequest>();
  private disposed = false;
  onReady?: () => void;

  constructor() {
    this.worker = new Worker(new URL("../workers/analysis.worker.ts", import.meta.url), { type: "module", name: "alter-browser-engine" });
    this.worker.addEventListener("message", this.receive);
    this.worker.addEventListener("error", this.failAll);
    this.worker.addEventListener("messageerror", this.failAll);
  }

  request<T extends BrowserWorkerRequest>(request: T, onProgress?: PendingRequest["onProgress"]): Promise<BrowserWorkerResponse> {
    if (this.disposed) return Promise.reject(new BrowserWorkerError("WORKER_DISPOSED", "The browser analysis worker has been disposed."));
    if (this.pending.has(request.id)) return Promise.reject(new BrowserWorkerError("INVALID_REQUEST", "Request IDs must be unique while an operation is running."));
    return new Promise((resolve, reject) => {
      this.pending.set(request.id, { resolve, reject, ...(onProgress ? { onProgress } : {}) });
      this.worker.postMessage(request);
    });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    const disposeId = requestId();
    this.worker.postMessage({ id: disposeId, type: "DISPOSE" } satisfies BrowserWorkerRequest);
    this.worker.removeEventListener("message", this.receive);
    this.worker.removeEventListener("error", this.failAll);
    this.worker.removeEventListener("messageerror", this.failAll);
    for (const pending of this.pending.values()) pending.reject(new BrowserWorkerError("WORKER_DISPOSED", "The browser analysis worker has been disposed."));
    this.pending.clear();
    window.setTimeout(() => this.worker.terminate(), 50);
  }

  private receive = (event: MessageEvent<BrowserWorkerResponse>) => {
    const response = event.data;
    if (response.type === "READY" && response.id === "worker:init") {
      this.onReady?.();
      return;
    }
    const pending = this.pending.get(response.id);
    if (!pending) return;
    if (response.type === "PROGRESS") {
      pending.onProgress?.(response);
      return;
    }
    this.pending.delete(response.id);
    if (response.type === "ERROR") pending.reject(new BrowserWorkerError(response.code, response.message));
    else pending.resolve(response);
  };

  private failAll = () => {
    const error = new BrowserWorkerError("WORKER_FAILED", "The browser analysis worker stopped unexpectedly. Reload the workbench and try again.");
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
  };
}

export function requestId(): string {
  return globalThis.crypto?.randomUUID?.() ?? `req-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}
