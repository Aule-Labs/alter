import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { MemoryEstimate } from "@alter/shared";
import { MemoryEstimateAssumptions, Workbench } from "../../apps/web/src/pages/Workbench.js";

describe("Workbench runtime report", () => {
  it("shows clear browser boundaries and user-facing safety limits", () => {
    const oldStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      value: { getItem: () => "[]", setItem: () => undefined },
    });
    try {
      const html = renderToStaticMarkup(createElement(Workbench));
      expect(html).toContain("Browser runtime report");
      expect(html).toContain("No WebGPU probe has run.");
      expect(html).toContain("Safety limits");
      expect(html).toContain("3,000,000,000 bytes (3 GB)");
      expect(html).toMatch(/32(?:\.0)? MiB/);
      expect(html).toMatch(/512(?:\.0)? MiB/);
      expect(html).toContain("1.00 GiB");
      expect(html).toContain("Alter-owned WebGPU buffer allocations");
      expect(html).not.toContain("MAX_MODEL_BYTES");
      expect(html).not.toContain("CONSERVATIVE_GPU_BUDGET_BYTES");
      expect(html).toContain("WebGPU does not reveal total free GPU memory.");
      expect(html).not.toContain('class="limitation-line"');
      expect(html).not.toContain('class="estimate-line"');
      const capabilitiesStart = html.indexOf('aria-label="Browser capabilities"');
      expect(capabilitiesStart).toBeGreaterThanOrEqual(0);
      const capabilitiesEnd = html.indexOf("</section>", capabilitiesStart);
      const capabilities = html.slice(capabilitiesStart, capabilitiesEnd);
      expect(capabilities).toContain("Inspect local Safetensors");
      expect(capabilities).toContain("sampled statistics");
      expect(capabilities).toContain("Run in this browser");
      expect(capabilities).toContain("Dense v1");
      expect(capabilities).toContain("WebGPU");
      expect(capabilities).toContain("standard GPT-2 checkpoint on CPU");
      expect(capabilities).toContain("residual-scale change");
      expect(capabilities).toContain("Optimize and export");
      expect(capabilities).toContain("does not optimize GPT-2 weights");
      expect(capabilities).toContain("native CLI");
      expect(capabilities).toContain("Other architectures");
      expect(capabilities).toContain("hosted inference APIs");
      expect(capabilities).toContain("Transformer");
      expect(html).toContain("aria-label=\"Optional browser experiment\"");
      expect(html).toContain("aria-labelledby=\"runtime-panel-title\"");
    } finally {
      if (oldStorage) Object.defineProperty(globalThis, "localStorage", oldStorage);
      else Reflect.deleteProperty(globalThis, "localStorage");
    }
  });

  it("renders actual top-level and per-term memory estimate assumptions accessibly", () => {
    const estimate: MemoryEstimate = {
      schemaVersion: "1.0",
      weights: { bytes: 1_024, confidence: "estimate", assumptions: ["Tied output storage assumes the loader honors tie_word_embeddings."] },
      kvCache: { bytes: 2_048, confidence: "estimate", assumptions: ["Uses 8 KV heads and BF16 KV values."] },
      activations: { bytes: 4_096, confidence: "estimate", assumptions: ["Estimates one layer of activation workspace."] },
      hooks: { bytes: 0, confidence: "exact", assumptions: ["No activation hooks requested."] },
      overhead: { bytes: 850, confidence: "estimate", assumptions: ["Adds 850 bytes using multiplier 1.2."] },
      overheadMultiplier: 1.2,
      totalBytes: 8_018,
      assumptions: ["Overhead multiplier 1.2 is a heuristic, not a device guarantee."],
      unknownTerms: [],
    };
    const context = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(2_048);
    const html = renderToStaticMarkup(createElement(MemoryEstimateAssumptions, {
      estimate,
      batchSize: 1,
      contextLength: 2_048,
    }));

    const visibleSummaryIndex = html.indexOf('class="runtime-estimate-visible-summary"');
    const disclosureIndex = html.indexOf("<details");
    expect(visibleSummaryIndex).toBeGreaterThanOrEqual(0);
    expect(visibleSummaryIndex).toBeLessThan(disclosureIndex);
    const visibleSummary = html.slice(visibleSummaryIndex, disclosureIndex);
    expect(visibleSummary).toContain(`batch 1 and context ${context} tokens`);
    expect(visibleSummary).toContain("Overhead multiplier 1.2 is a heuristic");
    expect(html).toContain("<details");
    expect(html).toContain("How this estimate is calculated");
    expect(html).toContain("not measured device capacity or a fit guarantee");
    expect(html).toContain("aria-label=\"Memory estimate assumptions\"");
    expect(html).toContain("Overall:");
    expect(html).toContain("Weights:");
    expect(html).toContain("tie_word_embeddings");
    expect(html).toContain("KV cache:");
    expect(html).toContain("Uses 8 KV heads and BF16 KV values.");
  });
});
