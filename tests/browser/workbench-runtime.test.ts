import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Workbench } from "../../apps/web/src/pages/Workbench.js";

describe("Workbench runtime report", () => {
  it("shows accessible probe guidance and keeps fixed guard names discoverable", () => {
    const oldStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      value: { getItem: () => "[]", setItem: () => undefined },
    });
    try {
      const html = renderToStaticMarkup(createElement(Workbench));
      expect(html).toContain("Browser runtime report");
      expect(html).toContain("No device probe has run.");
      expect(html).toContain("CURRENT SAFETY GUARDS");
      expect(html).toContain("MAX_MODEL_BYTES");
      expect(html).toContain("MAX_DENSE_SAFETENSORS_WEIGHT_BYTES");
      expect(html).toContain("CONSERVATIVE_GPU_BUDGET_BYTES");
      expect(html).toContain("WebGPU does not reveal total free GPU memory.");
      expect(html).toContain("aria-label=\"Optional browser experiment\"");
      expect(html).toContain("aria-labelledby=\"runtime-panel-title\"");
    } finally {
      if (oldStorage) Object.defineProperty(globalThis, "localStorage", oldStorage);
      else Reflect.deleteProperty(globalThis, "localStorage");
    }
  });
});
