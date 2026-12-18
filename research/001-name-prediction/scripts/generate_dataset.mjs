#!/usr/bin/env node

import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";

const args = process.argv.slice(2);
const outputIndex = args.indexOf("--output");
if (outputIndex < 0 || !args[outputIndex + 1]) {
  console.error("Usage: generate_dataset.mjs --output <jsonl-path>");
  process.exit(2);
}

const output = resolve(args[outputIndex + 1]);
const names = ["Alice", "Bob", "Carol", "Dave"];
const pairs = [];
for (let left = 0; left < names.length; left += 1) {
  for (let right = left + 1; right < names.length; right += 1) {
    pairs.push([names[left], names[right]]);
  }
}

const templates = [
  (a, b) => `When ${a} and ${b} went to the store, ${a} gave a book to ${b}. ${b} gave the book to`,
  (a, b) => `At the library, ${a} handed ${b} a note. Later, ${b} returned the note to`,
  (a, b) => `${a} met ${b} after class and passed ${b} a message. ${b} passed it back to`,
];

const rows = [];
let index = 0;
for (let templateIndex = 0; templateIndex < templates.length; templateIndex += 1) {
  for (const [first, second] of pairs) {
    for (const [target, alternative, order] of [[first, second, "forward"], [second, first, "reverse"]]) {
      rows.push({
        id: `name-${String(index).padStart(3, "0")}`,
        prompt: templates[templateIndex](target, alternative),
        target: ` ${target}`,
        alternative: ` ${alternative}`,
        template: templateIndex,
        pair: [first, second],
        order,
      });
      index += 1;
    }
  }
}

await mkdir(dirname(output), { recursive: true });
await writeFile(output, `${rows.map((row) => JSON.stringify(row)).join("\n")}\n`, "utf8");
process.stdout.write(JSON.stringify({ output, count: rows.length, templates: templates.length, pairs: pairs.length }) + "\n");
