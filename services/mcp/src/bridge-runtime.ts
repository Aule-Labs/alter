import { setTimeout as delay } from "node:timers";
import type { ExperimentArtifact, ExperimentResult } from "@alter/shared";

export interface KillableChild {
  exitCode: number | null;
  signalCode: NodeJS.Signals | null;
  killed: boolean;
  kill(signal?: NodeJS.Signals | number): boolean;
}

const terminationPromises = new WeakMap<KillableChild, Promise<void>>();

export function appendBoundedProgress(pending: string, chunk: string, maxLineLength = 4096): { pending: string; lines: string[] } {
  const combined = pending + chunk;
  const parts = combined.split(/\r?\n/);
  const tail = parts.pop() ?? "";
  return {
    pending: tail.length <= maxLineLength ? tail : "",
    lines: parts.filter((line) => line.length <= maxLineLength),
  };
}

export function isExpiredSessionResponse(statusCode: number | undefined, code: string | undefined): boolean {
  return statusCode === 401 || statusCode === 410 || code === "SESSION_EXPIRED";
}

export function bindArtifactToQueuedExperiment(
  artifact: ExperimentArtifact,
  experimentId: string,
  modelId: string,
  result: ExperimentResult,
): ExperimentArtifact {
  return {
    ...artifact,
    artifactId: `${experimentId}.alter`,
    model: { ...artifact.model, modelId },
    result,
  };
}

export function terminateChildAndWait(child: KillableChild, closed: Promise<unknown>, graceMs = 1000): Promise<void> {
  const existing = terminationPromises.get(child);
  if (existing) return existing;

  const operation = (async () => {
    let escalation: NodeJS.Timeout | undefined;
    if (child.exitCode === null && child.signalCode === null) {
      if (!child.killed) {
        try { child.kill(); } catch { /* Wait for the child close event; a failed kill is escalated below. */ }
      }
      escalation = delay(() => {
        if (child.exitCode === null && child.signalCode === null) {
          try { child.kill("SIGKILL"); } catch { /* The close promise remains the source of truth. */ }
        }
      }, graceMs);
      escalation.unref();
    }
    try { await closed; } finally { if (escalation) clearTimeout(escalation); }
  })();
  terminationPromises.set(child, operation);
  return operation;
}
