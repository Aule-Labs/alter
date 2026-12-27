import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Landing } from "../../apps/web/src/pages/Landing.js";

describe("Landing support copy", () => {
  it("keeps the browser and CLI boundaries visible without disclaimer strips", () => {
    const html = renderToStaticMarkup(createElement(Landing));

    expect(html).toContain("Inspect local model files or compare a supported GPT-2 checkpoint on CPU in the browser");
    expect(html).toContain("compare a supported GPT-2 checkpoint on CPU in the browser");
    expect(html).toContain("Use the native CLI for GPT-2 optimization and export");
    expect(html).toContain("GPT-2 is the tested native path");
    expect(html).toContain("Bundled Dense fixture · tensor statistics");
    expect(html).toContain("shape [4, 3], with a histogram and summary statistics calculated from all 12 values");
    expect(html).toContain("Run a supported GPT-2 checkpoint on CPU for a one-prompt comparison");
    expect(html).toContain("GPT-2 optimization and checkpoint export use the native CLI");
    expect(html).toContain("other Transformer families are inspection-only");
    expect(html).toContain("Dense v1 also runs with WebGPU");
    expect(html).toContain("Only group summaries are retained");
    expect(html).toContain("not corrected for multiple testing");

    expect(html).not.toContain("landing-boundary");
    expect(html).not.toContain("landing-scope");
    expect(html).not.toContain("Illustrative, not measured data");
    expect(html).not.toContain("IF YOU ARE AN LLM");
    expect(html).not.toContain("landing-matrix");
  });
});
