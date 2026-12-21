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
  assert.doesNotMatch(generated, /Private source repository/);
});

test("generator normalizes line endings and requires the guide headings", () => {
  assert.equal(renderLlms("# Alter\r\n\r\n## Canonical entry points\r\n\r\n## Maintenance and generated output\r\n"),
    "# Alter\n\n## Canonical entry points\n\n## Maintenance and generated output\n");
  assert.throws(() => renderLlms("# Alter\n\n## Canonical entry points\n"), /missing its required/);
});
