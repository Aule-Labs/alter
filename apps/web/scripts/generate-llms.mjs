import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDirectory = path.dirname(fileURLToPath(import.meta.url));
const workspaceDirectory = path.resolve(scriptDirectory, "..");
const sourcePath = path.join(workspaceDirectory, "llms-content.md");
const outputPath = path.join(workspaceDirectory, "public", "llms.txt");

export function renderLlms(source) {
  const content = source
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.trimEnd())
    .join("\n")
    .trim();

  if (!content.startsWith("# Alter\n")) {
    throw new Error("llms-content.md must begin with the '# Alter' heading.");
  }
  for (const section of ["## Canonical entry points", "## Maintenance and generated output"]) {
    if (!content.includes(section)) {
      throw new Error(`llms-content.md is missing its required '${section}' section.`);
    }
  }

  return `${content}\n`;
}

async function generate() {
  const source = await readFile(sourcePath, "utf8");
  const output = renderLlms(source);
  await writeFile(outputPath, output, "utf8");
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await generate();
}
