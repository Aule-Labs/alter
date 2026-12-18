import { copyFile, mkdir } from "node:fs/promises";
import { join } from "node:path";

const output = new URL("../dist/", import.meta.url);
const workbench = new URL("../dist/workbench/", import.meta.url);
await mkdir(workbench, { recursive: true });
await copyFile(new URL("../dist/index.html", import.meta.url), new URL("../dist/workbench/index.html", import.meta.url));
console.log(`Created static workbench entry: ${join(output.pathname, "workbench", "index.html")}`);
