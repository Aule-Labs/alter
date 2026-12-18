#!/usr/bin/env node

import { readFile, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";

function option(name) {
  const index = process.argv.indexOf(name);
  return index >= 0 ? process.argv[index + 1] : undefined;
}

const input = option("--input");
const output = option("--output");
if (!input || !output) {
  console.error("Usage: render_scan_report.mjs --input <scan-json> --output <svg>");
  process.exit(2);
}

const report = JSON.parse(await readFile(resolve(input), "utf8"));
const cells = (report.scans ?? []).flatMap((group) => (group.scan?.rankedCandidates ?? []).map((candidate) => ({
  label: `${group.negativeTokenText} · ${candidate.candidateId}`,
  effect: Number(candidate.absoluteChange),
  examples: candidate.numberOfExamples,
}))).filter((cell) => Number.isFinite(cell.effect));
const width = 920;
const rowHeight = 30;
const height = Math.max(180, 90 + cells.length * rowHeight);
const origin = 450;
const scale = Math.max(1e-12, ...cells.map((cell) => Math.abs(cell.effect)));
const rows = cells.map((cell, index) => {
  const y = 68 + index * rowHeight;
  const bar = Math.abs(cell.effect) / scale * 300;
  const x = cell.effect < 0 ? origin - bar : origin;
  const color = cell.effect < 0 ? "#d66b55" : "#72d5b7";
  return `<text x="24" y="${y + 5}" fill="#e7ebf0" font-family="ui-monospace,monospace" font-size="12">${cell.label}</text><rect x="${x}" y="${y - 8}" width="${bar}" height="16" rx="2" fill="${color}"/><text x="${cell.effect < 0 ? x - 8 : x + bar + 8}" y="${y + 5}" text-anchor="${cell.effect < 0 ? "end" : "start"}" fill="#e7ebf0" font-family="ui-monospace,monospace" font-size="12">${cell.effect >= 0 ? "+" : ""}${cell.effect.toFixed(6)}</text>`;
}).join("");
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc"><title id="title">Signed attention-head effects</title><desc id="desc">Measured modified-minus-baseline logit-difference effects from an Alter scan. Green is positive and coral is negative.</desc><rect width="100%" height="100%" fill="#0b0d10"/><text x="24" y="28" fill="#e7ebf0" font-family="system-ui,sans-serif" font-size="18" font-weight="600">Signed attention-head effects</text><text x="24" y="48" fill="#929ca9" font-family="system-ui,sans-serif" font-size="12">Modified minus baseline · zero at center · exploratory, prompt-conditional measurement</text><line x1="${origin}" y1="58" x2="${origin}" y2="${height - 18}" stroke="#929ca9" stroke-width="1"/>${rows || `<text x="24" y="90" fill="#929ca9" font-family="system-ui,sans-serif" font-size="13">No completed cells were available.</text>`}</svg>`;
await writeFile(resolve(output), `${svg}\n`, "utf8");
process.stdout.write(JSON.stringify({ output: resolve(output), cells: cells.length, maxAbsoluteEffect: scale }) + "\n");
