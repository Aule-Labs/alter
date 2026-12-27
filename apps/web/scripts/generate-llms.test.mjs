import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { renderLlms } from "./generate-llms.mjs";

const workspaceDirectory = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("public llms.txt is generated from the maintained product guide", async () => {
  const [source, generated] = await Promise.all([
    readFile(path.join(workspaceDirectory, "llms-content.md"), "utf8"),
    readFile(path.join(workspaceDirectory, "public", "llms.txt"), "utf8"),
  ]);

  assert.equal(generated, renderLlms(source));
  assert.match(generated, /https:\/\/github\.com\/Aule-Labs\/alter/);
  assert.match(generated, /## Browser workbench: support and data flow/);
  assert.match(generated, /## Maintenance and generated output/);
  assert.match(generated, /selected from 12\s+candidate heads/);
  assert.match(generated, /prompt-level outcome values are not\s+available/);
  assert.match(generated, /no multiple-comparison\s+correction/i);
  assert.doesNotMatch(generated, /Private source repository/);
});

test("landing copy states native model limits, the local-file boundary, and selection context", async () => {
  const landing = await readFile(path.join(workspaceDirectory, "src", "pages", "Landing.tsx"), "utf8");
  assert.match(landing, /Inspect local model files or compare a supported GPT-2 checkpoint on CPU in the browser/);
  assert.match(landing, /GPT-2 optimization and checkpoint export use the native CLI/);
  assert.doesNotMatch(landing, /Llama has limited CPU-only interventions/);
  assert.match(landing, /The browser reads selected files on your device/);
  assert.match(landing, /href=\{workbenchHref\}>Open Workbench <span aria-hidden="true">→<\/span>/);
  assert.match(landing, /Selected from 12 heads/);
  assert.match(landing, /Only group summaries are retained/);
  assert.match(landing, /not corrected for multiple testing/i);
  assert.doesNotMatch(landing, /No cloud upload/);
});

test("generator normalizes line endings and requires the guide headings", () => {
  assert.equal(renderLlms("# Alter\r\n\r\n## Canonical entry points\r\n\r\n## Maintenance and generated output\r\n"),
    "# Alter\n\n## Canonical entry points\n\n## Maintenance and generated output\n");
  assert.throws(() => renderLlms("# Alter\n\n## Canonical entry points\n"), /missing its required/);
});
