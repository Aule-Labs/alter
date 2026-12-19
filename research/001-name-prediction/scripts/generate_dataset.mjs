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
  {
    name: "Repeated giving",
    render: (target, alternative, targetFirst) => {
      const [first, second] = targetFirst ? [target, alternative] : [alternative, target];
      return `When ${first} and ${second} went to the store, ${target} gave a book to ${alternative}. ${alternative} gave the book to`;
    },
  },
  {
    name: "Library handoff",
    render: (target, alternative, targetFirst) => {
      const [first, second] = targetFirst ? [target, alternative] : [alternative, target];
      return `At the library, ${first} and ${second} studied together. ${target} handed ${alternative} a note. Later, ${alternative} returned the note to`;
    },
  },
  {
    name: "After-class exchange",
    render: (target, alternative, targetFirst) => {
      const [first, second] = targetFirst ? [target, alternative] : [alternative, target];
      return `After class, ${first} met ${second}. ${target} passed ${alternative} a message. ${alternative} passed it back to`;
    },
  },
];

const rows = [];
let index = 0;
for (let templateIndex = 0; templateIndex < templates.length; templateIndex += 1) {
  for (const [first, second] of pairs) {
    for (const [target, alternative, roleOrder] of [[first, second, "forward"], [second, first, "reverse"]]) {
      for (const targetFirst of [true, false]) {
        rows.push({
          id: `name-${String(index).padStart(3, "0")}`,
          prompt: templates[templateIndex].render(target, alternative, targetFirst),
          target: ` ${target}`,
          alternative: ` ${alternative}`,
          condition: "ioi-task",
          template: templateIndex,
          templateName: templates[templateIndex].name,
          pair: [first, second],
          roleOrder,
          order: targetFirst ? "target-first" : "target-second",
        });
        index += 1;
      }
    }
  }
}

// Positive control: the prompt names the requested answer explicitly, while
// independently balancing which candidate appears first.
let controlIndex = 0;
for (const [first, second] of pairs) {
  for (const [target, alternative] of [[first, second], [second, first]]) {
    for (const targetFirst of [true, false]) {
      const candidates = targetFirst ? [target, alternative] : [alternative, target];
      rows.push({
        id: `control-${String(controlIndex).padStart(3, "0")}`,
        prompt: `For this control, choose ${target}. Candidate options: ${candidates[0]} or ${candidates[1]}. Answer:`,
        target: ` ${target}`,
        alternative: ` ${alternative}`,
        condition: "explicit-name-control",
        template: 3,
        templateName: "Explicit-name selection control",
        pair: [first, second],
        order: targetFirst ? "target-first" : "target-second",
      });
      controlIndex += 1;
    }
  }
}

await mkdir(dirname(output), { recursive: true });
await writeFile(output, `${rows.map((row) => JSON.stringify(row)).join("\n")}\n`, "utf8");
process.stdout.write(JSON.stringify({ output, count: rows.length, templates: templates.length, controls: controlIndex, pairs: pairs.length }) + "\n");
