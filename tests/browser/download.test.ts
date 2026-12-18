import { describe, expect, it, vi } from "vitest";
import {
  DOWNLOAD_URL_REVOKE_DELAY_MS,
  downloadBlob,
  type DownloadEnvironment,
} from "../../apps/web/src/lib/download.js";

describe("browser artifact downloads", () => {
  it("clicks a named JSON download before deferring object URL cleanup", () => {
    const anchor = { href: "", download: "", click: vi.fn(), remove: vi.fn() } as unknown as HTMLAnchorElement;
    const revoke = vi.fn();
    let cleanup: (() => void) | undefined;
    const environment: DownloadEnvironment = {
      createObjectURL: vi.fn(() => "blob:alter-artifact"),
      revokeObjectURL: revoke,
      createAnchor: vi.fn(() => anchor),
      appendAnchor: vi.fn(),
      scheduleCleanup: vi.fn((callback, delayMs) => {
        expect(delayMs).toBe(DOWNLOAD_URL_REVOKE_DELAY_MS);
        cleanup = callback;
      }),
    };
    const artifactBlob = new Blob([JSON.stringify({ artifactId: "run-1" })], { type: "application/json" });

    downloadBlob(artifactBlob, "alter-run-1.json", environment);

    expect(anchor.href).toBe("blob:alter-artifact");
    expect(anchor.download).toBe("alter-run-1.json");
    expect(anchor.click).toHaveBeenCalledOnce();
    expect(anchor.remove).toHaveBeenCalledOnce();
    expect(revoke).not.toHaveBeenCalled();
    expect(cleanup).toBeTypeOf("function");
    cleanup!();
    expect(revoke).toHaveBeenCalledWith("blob:alter-artifact");
  });

  it("revokes the object URL immediately if the browser cannot start the download", () => {
    const anchor = { href: "", download: "", click: vi.fn(() => { throw new Error("download failed"); }), remove: vi.fn() } as unknown as HTMLAnchorElement;
    const revoke = vi.fn();
    const scheduleCleanup = vi.fn();
    const environment: DownloadEnvironment = {
      createObjectURL: () => "blob:failed-download",
      revokeObjectURL: revoke,
      createAnchor: () => anchor,
      appendAnchor() {},
      scheduleCleanup,
    };

    expect(() => downloadBlob(new Blob(["artifact"]), "alter-failed.json", environment)).toThrow("download failed");
    expect(anchor.remove).toHaveBeenCalledOnce();
    expect(revoke).toHaveBeenCalledWith("blob:failed-download");
    expect(scheduleCleanup).not.toHaveBeenCalled();
  });
});
