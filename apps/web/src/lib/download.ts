export const DOWNLOAD_URL_REVOKE_DELAY_MS = 60_000;

export interface DownloadEnvironment {
  createObjectURL(blob: Blob): string;
  revokeObjectURL(url: string): void;
  createAnchor(): HTMLAnchorElement;
  appendAnchor(anchor: HTMLAnchorElement): void;
  scheduleCleanup(callback: () => void, delayMs: number): unknown;
}

const browserEnvironment: DownloadEnvironment = {
  createObjectURL: (blob) => URL.createObjectURL(blob),
  revokeObjectURL: (url) => URL.revokeObjectURL(url),
  createAnchor: () => document.createElement("a"),
  appendAnchor: (anchor) => { document.body.appendChild(anchor); },
  scheduleCleanup: (callback, delayMs) => globalThis.setTimeout(callback, delayMs),
};

export function downloadBlob(
  blob: Blob,
  fileName: string,
  environment: DownloadEnvironment = browserEnvironment,
): void {
  const url = environment.createObjectURL(blob);
  const anchor = environment.createAnchor();
  anchor.href = url;
  anchor.download = fileName;
  try {
    environment.appendAnchor(anchor);
    anchor.click();
  } catch (error) {
    environment.revokeObjectURL(url);
    throw error;
  } finally {
    anchor.remove();
  }
  environment.scheduleCleanup(() => environment.revokeObjectURL(url), DOWNLOAD_URL_REVOKE_DELAY_MS);
}
