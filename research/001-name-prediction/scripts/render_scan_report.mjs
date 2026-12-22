#!/usr/bin/env node

import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

function option(name) {
  const index = process.argv.indexOf(name);
  return index >= 0 ? process.argv[index + 1] : undefined;
}

const input = option("--input");
const output = option("--output");
const summaryPath = option("--summary");
if (!input || !output || !summaryPath) {
  console.error("Usage: render_scan_report.mjs --input <scan-json> --output <figure.svg> --summary <summary.md>");
  process.exit(2);
}

const report = JSON.parse(await readFile(resolve(input), "utf8"));
if (report.schemaVersion !== "1.0" || report.component !== "attention-head" || report.metric !== "logit-difference") {
  throw new Error("Input is not a supported attention-head logit-difference result.");
}
if ("modelPath" in report || "datasetPath" in report) throw new Error("Raw result contains local filesystem paths; refusing to publish it.");

const groups = report.scans ?? [];
const templateMap = new Map();
for (const group of groups) {
  const key = Number(group.template);
  const entry = { template: key, condition: group.condition ?? "unspecified", name: group.templateName ?? `Template ${key}` };
  const previous = templateMap.get(key);
  if (previous && (previous.condition !== entry.condition || previous.name !== entry.name)) throw new Error(`Template ${key} has inconsistent condition/name metadata.`);
  templateMap.set(key, entry);
}
const templateRows = [...templateMap.values()].sort((a, b) => a.template - b.template);
const alternatives = [...new Set(groups.map((group) => group.negativeTokenText))].sort();
const heads = [...new Set(groups.flatMap((group) => (group.scan?.rankedCandidates ?? [])
  .map((candidate) => Number(candidate.intervention?.head))))].sort((a, b) => a - b);
if (!templateRows.length || !alternatives.length || !heads.length) throw new Error("Result has no completed groups or candidate heads.");

const keyOf = (condition, template, alternative, head) => JSON.stringify([condition, Number(template), alternative, Number(head)]);
const cellMap = new Map();
for (const group of groups) {
  for (const candidate of group.scan?.rankedCandidates ?? []) {
    const head = Number(candidate.intervention?.head);
    const effect = Number(candidate.metrics?.deltaMean ?? candidate.absoluteChange);
    const baseline = Number(candidate.baselineMetric);
    if (!Number.isInteger(head) || !Number.isFinite(effect) || !Number.isFinite(baseline)) continue;
    const condition = group.condition ?? "unspecified";
    cellMap.set(keyOf(condition, group.template, group.negativeTokenText, head), {
      condition,
      template: Number(group.template),
      templateName: group.templateName ?? `Template ${group.template}`,
      alternative: group.negativeTokenText,
      head,
      effect,
      baseline,
      exampleCount: Number(candidate.numberOfExamples ?? group.exampleCount),
      elapsedMs: Number(candidate.executionTimeMs),
    });
  }
}

const getCell = (templateRow, alternative, head) => cellMap.get(keyOf(templateRow.condition, templateRow.template, alternative, head));
const expectedCells = templateRows.length * alternatives.length * heads.length;
const missingCells = [];
for (const templateRow of templateRows) for (const alternative of alternatives) for (const head of heads) {
  if (!getCell(templateRow, alternative, head)) missingCells.push({ ...templateRow, alternative, head });
}
const observedEffects = [...cellMap.values()].map((cell) => cell.effect);
const observedBaselines = [...cellMap.values()].map((cell) => cell.baseline);
const effectScale = Math.max(1e-12, ...observedEffects.map(Math.abs));
const baselineScale = Math.max(1e-12, ...observedBaselines.map(Math.abs));

function mean(values) { return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null; }
function populationSd(values) {
  if (!values.length) return null;
  const average = mean(values);
  return Math.sqrt(mean(values.map((value) => (value - average) ** 2)));
}
function escapeXml(value) {
  return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}
function signed(value, digits = 3) { return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`; }
function colorFor(value, scale) {
  const intensity = Math.min(1, Math.abs(value) / Math.max(scale, 1e-12));
  const neutral = [238, 240, 242];
  const target = value < 0 ? [166, 73, 62] : [43, 90, 153];
  const color = neutral.map((base, index) => Math.round(base + (target[index] - base) * intensity));
  return `rgb(${color.join(",")})`;
}

const conditions = [...new Set(templateRows.map((row) => row.condition))];
const conditionSummaries = conditions.map((condition) => ({
  condition,
  heads: heads.map((head) => {
    const values = [...cellMap.values()].filter((cell) => cell.condition === condition && cell.head === head);
    const count = values.reduce((sum, cell) => sum + cell.exampleCount, 0);
    const value = values.reduce((sum, cell) => sum + cell.effect * cell.exampleCount, 0) / Math.max(count, 1);
    return { head, mean: value, count };
  }),
}));
const taskCondition = conditions.find((condition) => condition === "ioi-task") ?? conditions[0];
const taskSummary = conditionSummaries.find((summary) => summary.condition === taskCondition);
const rankedHeads = [...heads].sort((a, b) => Math.abs(taskSummary.heads.find((item) => item.head === b).mean) - Math.abs(taskSummary.heads.find((item) => item.head === a).mean));
const pooledScale = Math.max(1e-12, ...conditionSummaries.flatMap((summary) => summary.heads.map((row) => Math.abs(row.mean))));

const width = 1120;
const heatX = 300;
const heatY = 112;
const cellWidth = 61;
const cellHeight = 42;
const baselineY = heatY + templateRows.length * cellHeight + 136;
const baselineRowHeight = 31;
const rankY = baselineY + templateRows.length * baselineRowHeight + 92;
const rankRowHeight = 30;
const height = rankY + rankedHeads.length * rankRowHeight + 82;
const elements = [];
elements.push(`<rect width="100%" height="100%" fill="#ffffff"/>`);
elements.push(`<text x="32" y="38" fill="#17202b" font-family="system-ui,sans-serif" font-size="22" font-weight="650">GPT-2 layer-0 attention-head ablation</text>`);
elements.push(`<text x="32" y="63" fill="#465362" font-family="system-ui,sans-serif" font-size="13">Signed change in target-minus-alternative next-token logit difference · modified − baseline</text>`);
elements.push(`<text x="32" y="94" fill="#17202b" font-family="system-ui,sans-serif" font-size="15" font-weight="650">Mean effect by prompt template and head</text>`);
elements.push(`<text x="32" y="109" fill="#596573" font-family="system-ui,sans-serif" font-size="11">Each cell averages four alternative-name groups; task and explicit-answer control rows are kept separate. Shared scale: ±${effectScale.toFixed(3)}.</text>`);

heads.forEach((head, column) => {
  const x = heatX + column * cellWidth;
  elements.push(`<text x="${x + cellWidth / 2}" y="${heatY - 10}" text-anchor="middle" fill="#465362" font-family="ui-monospace,monospace" font-size="11">H${head}</text>`);
});
templateRows.forEach((templateRow, row) => {
  const y = heatY + row * cellHeight;
  const rowGroups = groups.filter((group) => Number(group.template) === templateRow.template && (group.condition ?? "unspecified") === templateRow.condition);
  const exampleCount = rowGroups.reduce((sum, group) => sum + Number(group.exampleCount), 0);
  elements.push(`<text x="32" y="${y + 15}" fill="#17202b" font-family="system-ui,sans-serif" font-size="11" font-weight="600">${escapeXml(templateRow.name)}</text>`);
  elements.push(`<text x="32" y="${y + 31}" fill="#596573" font-family="system-ui,sans-serif" font-size="10">${exampleCount} examples</text>`);
  heads.forEach((head, column) => {
    const x = heatX + column * cellWidth;
    const values = alternatives.map((alternative) => getCell(templateRow, alternative, head)).filter(Boolean);
    if (!values.length) {
      elements.push(`<rect x="${x + 1}" y="${y + 1}" width="${cellWidth - 2}" height="${cellHeight - 2}" fill="#e6e8eb" stroke="#ffffff"/><text x="${x + cellWidth / 2}" y="${y + 25}" text-anchor="middle" fill="#6b7280" font-family="system-ui,sans-serif" font-size="11">n/a</text>`);
      return;
    }
    const value = mean(values.map((cell) => cell.effect));
    const betweenGroupSd = populationSd(values.map((cell) => cell.effect));
    const count = values.reduce((sum, cell) => sum + cell.exampleCount, 0);
    const tooltip = `${templateRow.name}, head ${head}: mean ${value}; SD across alternative-name group means ${betweenGroupSd}; ${count} examples. This SD is group dispersion, not within-example uncertainty.`;
    elements.push(`<rect x="${x + 1}" y="${y + 1}" width="${cellWidth - 2}" height="${cellHeight - 2}" fill="${colorFor(value, effectScale)}" stroke="#ffffff"><title>${escapeXml(tooltip)}</title></rect><text x="${x + cellWidth / 2}" y="${y + 25}" text-anchor="middle" fill="${Math.abs(value) / effectScale > 0.55 ? "#ffffff" : "#17202b"}" font-family="ui-monospace,monospace" font-size="10">${escapeXml(signed(value))}</text>`);
  });
});
elements.push(`<text x="32" y="${heatY + templateRows.length * cellHeight + 20}" fill="#596573" font-family="system-ui,sans-serif" font-size="11">Negative values lower the target’s relative preference; positive values raise it. Hover a cell for descriptive group spread.</text>`);
const legendY = heatY + templateRows.length * cellHeight + 38;
[-effectScale, -effectScale / 2, 0, effectScale / 2, effectScale].forEach((value, index) => {
  const x = 320 + index * 92;
  elements.push(`<rect x="${x}" y="${legendY}" width="18" height="12" fill="${colorFor(value, effectScale)}" stroke="#c8cdd2"/><text x="${x + 24}" y="${legendY + 10}" fill="#465362" font-family="ui-monospace,monospace" font-size="10">${signed(value, 2)}</text>`);
});

elements.push(`<text x="32" y="${baselineY - 30}" fill="#17202b" font-family="system-ui,sans-serif" font-size="15" font-weight="650">Baseline target preference by alternative name</text>`);
elements.push(`<text x="32" y="${baselineY - 12}" fill="#596573" font-family="system-ui,sans-serif" font-size="11">Unablated group means; task and explicit-control groups have n=6. Shared scale: ±${baselineScale.toFixed(3)}.</text>`);
const baselineColumnWidth = 180;
alternatives.forEach((alternative, column) => {
  elements.push(`<text x="${220 + column * baselineColumnWidth + baselineColumnWidth / 2}" y="${baselineY - 1}" text-anchor="middle" fill="#465362" font-family="ui-monospace,monospace" font-size="11">${escapeXml(alternative.trim())}</text>`);
});
templateRows.forEach((templateRow, row) => {
  const y = baselineY + row * baselineRowHeight;
  elements.push(`<text x="32" y="${y + 18}" fill="#17202b" font-family="system-ui,sans-serif" font-size="11" font-weight="600">${escapeXml(templateRow.name)}</text>`);
  alternatives.forEach((alternative, column) => {
    const cell = getCell(templateRow, alternative, heads[0]);
    const x = 220 + column * baselineColumnWidth;
    if (!cell) {
      elements.push(`<rect x="${x}" y="${y + 1}" width="${baselineColumnWidth - 4}" height="${baselineRowHeight - 3}" fill="#e6e8eb" stroke="#ffffff"/><text x="${x + baselineColumnWidth / 2}" y="${y + 20}" text-anchor="middle" fill="#717983" font-family="system-ui,sans-serif" font-size="11">unavailable</text>`);
      return;
    }
    elements.push(`<rect x="${x}" y="${y + 1}" width="${baselineColumnWidth - 4}" height="${baselineRowHeight - 3}" fill="${colorFor(cell.baseline, baselineScale)}" stroke="#ffffff"><title>${escapeXml(templateRow.name)}, alternative ${escapeXml(alternative)}, baseline group mean ${cell.baseline}, n=${cell.exampleCount}</title></rect><text x="${x + (baselineColumnWidth - 4) / 2}" y="${y + 20}" text-anchor="middle" fill="${Math.abs(cell.baseline) / baselineScale > 0.55 ? "#ffffff" : "#17202b"}" font-family="ui-monospace,monospace" font-size="11">${signed(cell.baseline, 3)}</text>`);
  });
});

elements.push(`<text x="32" y="${rankY - 30}" fill="#17202b" font-family="system-ui,sans-serif" font-size="15" font-weight="650">Ranked signed effects: IOI task and explicit-name control</text>`);
elements.push(`<text x="32" y="${rankY - 12}" fill="#596573" font-family="system-ui,sans-serif" font-size="11">Ranked by absolute pooled IOI-task mean; bars share a zero point. Blue = IOI task; purple = control.</text>`);
const rankOrigin = 650;
const rankMaxWidth = 260;
elements.push(`<line x1="${rankOrigin}" y1="${rankY - 1}" x2="${rankOrigin}" y2="${rankY + rankedHeads.length * rankRowHeight - 3}" stroke="#8a929a" stroke-width="1"/>`);
rankedHeads.forEach((head, index) => {
  const y = rankY + index * rankRowHeight;
  elements.push(`<text x="32" y="${y + 19}" fill="#17202b" font-family="ui-monospace,monospace" font-size="11">Head ${head}</text>`);
  conditionSummaries.forEach((summary, seriesIndex) => {
    const value = summary.heads.find((item) => item.head === head);
    const rowY = y + seriesIndex * 13;
    const barWidth = Math.abs(value.mean) / pooledScale * rankMaxWidth;
    const x = value.mean < 0 ? rankOrigin - barWidth : rankOrigin;
    const color = summary.condition === "ioi-task" ? "#315f9b" : "#7751a1";
    elements.push(`<rect x="${x}" y="${rowY + 1}" width="${barWidth}" height="10" fill="${color}"/><text x="${value.mean < 0 ? x - 4 : x + barWidth + 4}" y="${rowY + 10}" text-anchor="${value.mean < 0 ? "end" : "start"}" fill="#17202b" font-family="ui-monospace,monospace" font-size="9">${signed(value.mean, 3)} · n=${value.count}</text>`);
  });
});
elements.push(`<text x="32" y="${height - 26}" fill="#596573" font-family="system-ui,sans-serif" font-size="10">The control is an explicit-name selection task, not an IOI example. SD is across alternative-name group means; the scan omits per-example deltas, so no confidence intervals are shown. No multiple-comparison correction.</text>`);

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc"><title id="title">GPT-2 attention-head ablation results with explicit-name control</title><desc id="desc">${escapeXml(`${cellMap.size} completed attention-head measurements across ${report.dataset?.exampleCount ?? "unknown"} prompts. Shows per-template signed effects, baseline group means, and pooled comparisons between the IOI-style task and explicit-name control. Missing cells: ${missingCells.length}.`)}</desc>${elements.join("")}</svg>`;
await writeFile(resolve(output), `${svg}\n`, "utf8");

const templateSummaries = templateRows.map((templateRow) => ({
  ...templateRow,
  examples: groups.filter((group) => Number(group.template) === templateRow.template && (group.condition ?? "unspecified") === templateRow.condition).reduce((sum, group) => sum + Number(group.exampleCount), 0),
  heads: heads.map((head) => {
    const values = alternatives.map((alternative) => getCell(templateRow, alternative, head)).filter(Boolean);
    return { head, mean: mean(values.map((cell) => cell.effect)), groupSd: populationSd(values.map((cell) => cell.effect)), exampleCount: values.reduce((sum, cell) => sum + cell.exampleCount, 0), groupCount: values.length };
  }),
}));
const baselineRows = templateRows.flatMap((templateRow) => alternatives.map((alternative) => {
  const cell = getCell(templateRow, alternative, heads[0]);
  return { ...templateRow, alternative, mean: cell?.baseline ?? null, n: cell?.exampleCount ?? 0 };
}));
const totalForwardPasses = Number(report.resourceBudget?.completedTotalForwardPasses ?? groups.reduce((sum, group) => sum + Number(group.scan?.forwardPasses ?? 0), 0));
const cumulativeNativeMs = groups.reduce((sum, group) => sum + Number(group.scan?.elapsedMs ?? 0), 0);
const totalWarnings = groups.reduce((sum, group) => sum + (group.scan?.warnings?.length ?? 0), 0);
const groupSizes = [...new Set(groups.map((group) => Number(group.exampleCount)))].sort((a, b) => a - b);
const groupSizeLabel = groupSizes.length === 1
  ? `${groupSizes[0]} examples per group`
  : `${groupSizes.join("–")} examples per group`;
const conditionGroupSummaries = conditions.map((condition) => {
  const conditionGroups = groups.filter((group) => (group.condition ?? "unspecified") === condition);
  return `- ${condition}: ${conditionGroups.length} groups, ${new Set(conditionGroups.map((group) => Number(group.template))).size} template(s) × ${new Set(conditionGroups.map((group) => group.negativeTokenText)).size} alternative-name groups, ${conditionGroups.reduce((sum, group) => sum + Number(group.exampleCount), 0)} examples.`;
});
const summary = [
  "# GPT-2 layer-0 attention-head scan",
  "",
  `Execution date: ${String(report.generatedAt ?? "not recorded").slice(0, 10)} (UTC timestamp in raw result).`,
  "",
  "## Checkpoint and design",
  "",
  `- Model: ${report.model?.modelId ?? "unknown"} (${report.model?.architecture ?? "unknown"}), ${report.model?.parameterCount ?? "unknown"} parameters and ${report.model?.tensorCount ?? "unknown"} tensors.`,
  `- Hugging Face revision supplied by the operator: ${report.model?.modelRevision ?? "not recorded"}; this text is not independently checked against a Hub response.`,
  `- Weights SHA-256, computed from the local Safetensors files by the runner: ${report.model?.weightsSha256 ?? "not recorded"}.`,
  ...(report.model?.weightFiles ?? []).map((file) => `- Weight file ${file.name}: ${file.bytes} bytes; SHA-256 ${file.sha256}.`),
  `- Alter manifest fingerprint: ${report.model?.manifestFingerprint ?? "not recorded"}.`,
  `- Dataset: ${report.dataset?.exampleCount ?? "unknown"} examples across ${templateRows.length} templates; ${report.dataset?.bytes ?? "unknown"} bytes; SHA-256 ${report.dataset?.sha256 ?? "not recorded"}.`,
  `- Execution: ${report.device ?? "unknown"}; GPT-2 layer ${report.layer}; all ${heads.length} heads scanned.`,
  `- Completed cells: ${cellMap.size}/${expectedCells}; missing cells: ${missingCells.length}; scan warnings: ${totalWarnings}.`,
  `- Coverage: ${heads.length} candidate heads × ${groups.length} condition/template/alternative-name groups = ${cellMap.size} completed cells; ${groupSizeLabel}.`,
  ...conditionGroupSummaries,
  `- Forward passes: ${totalForwardPasses} completed (runner estimate ${report.resourceBudget?.estimatedTotalForwardPasses ?? "not recorded"}; configured cap ${report.resourceBudget?.maxTotalForwardPasses ?? "not recorded"}).`,
  `- Runner wall time: ${Number(report.elapsedMs ?? 0).toFixed(0)} ms including hashing, child-process startup, and orchestration; cumulative native scan time was ${cumulativeNativeMs.toFixed(3)} ms and excludes runner overhead.`,
  `- Aggregate limits: ${report.resourceBudget?.maxDatasetBytes ?? "unknown"} dataset bytes, ${report.resourceBudget?.maxModelWeightBytes ?? "unknown"} weight bytes, ${report.resourceBudget?.maxExamples ?? "unknown"} rows, ${report.resourceBudget?.maxGroups ?? "unknown"} groups, ${report.resourceBudget?.maxComponentsPerGroup ?? "unknown"} candidates per group, ${report.resourceBudget?.maxTotalForwardPasses ?? "unknown"} forwards, ${report.resourceBudget?.aggregateTimeoutSeconds ?? "unknown"} seconds.`,
  "- The IOI-style task has 72 prompts over three templates; target identity and whether target or alternative is introduced first are balanced within each template. The explicit-name selection control has 24 prompts with target identity and candidate-list order balanced.",
  "",
  "## Measurements",
  "",
  "Effect is modified minus baseline for target-token logit difference (target logit minus alternative logit). Positive values raise the target’s relative preference; negative values lower it. The attention-head scan ranks individual layer-0 head ablations.",
  "",
  "### Pooled signed effects by condition",
  "",
  "| Condition | Head | Mean Δ | Prompts |",
  "|---|---:|---:|---:|",
  ...conditionSummaries.flatMap((summary) => summary.heads.map((row) => `| ${summary.condition} | ${row.head} | ${signed(row.mean, 6)} | ${row.count} |`)),
  "",
  "### Per-template effects",
  "",
  "The SD column is population SD across the four alternative-name group means. It describes between-group spread, not sampling uncertainty within prompts.",
  "",
  "| Condition | Template | Head | Mean Δ | SD across name-group means | Prompts | Groups |",
  "|---|---:|---:|---:|---:|---:|---:|",
  ...templateSummaries.flatMap((templateRow) => templateRow.heads.map((row) => `| ${templateRow.condition} | ${templateRow.name} | ${row.head} | ${row.mean === null ? "unavailable" : signed(row.mean, 6)} | ${row.groupSd === null ? "unavailable" : row.groupSd.toFixed(6)} | ${row.exampleCount} | ${row.groupCount} |`)),
  "",
  "### Baseline group means",
  "",
  "Each value is the unablated target-minus-alternative logit difference averaged over six task examples or six explicit-control examples.",
  "",
  "| Condition | Template | Alternative name | Baseline mean | Prompts |",
  "|---|---|---|---:|---:|",
  ...baselineRows.map((row) => `| ${row.condition} | ${row.name} | ${row.alternative.trim()} | ${row.mean === null ? "unavailable" : row.mean.toFixed(6)} | ${row.n} |`),
  "",
  "## Interpretation and limitations",
  "",
  "- These are measured conditional effects on generated prompts using real pretrained GPT-2 weights and Alter’s native CPU engine.",
  "- The explicit-name selection control checks how the same name metric responds when the requested answer is stated directly. It is a separate positive control and is not evidence that the IOI-style behavior has been isolated.",
  "- Head effects vary by prompt template and alternative-name group; ablation effects alone do not establish a unique mechanism or generalize beyond this dataset.",
  `- The scan recorded ${cellMap.size} of ${expectedCells} expected head/group cells. Missing cells are listed below and shown as unavailable; they are not treated as zero.`,
  "- The scan contract reports group means but not per-example effects. No within-group confidence intervals can be calculated; the group SD is descriptive only.",
  `- The ${expectedCells}-cell family is exploratory; no multiple-comparison correction was applied.`,
  "- Name-pair and ordering balance are controls for lexical and position effects. The positive control does not replace a matched neutral-context control.",
  "- This is an educational bounded ablation study, not a full reproduction of published IOI-circuit research and not a novelty claim.",
  "",
  "## Missing cells",
  "",
  ...(missingCells.length ? missingCells.map((cell) => `- ${cell.condition}, ${cell.name}, alternative ${cell.alternative.trim()}, head ${cell.head}.`) : ["- None."]),
  "",
  "Raw JSON contains no local checkpoint paths. The checkpoint remains local and is not included in the repository.",
  "",
].join("\n");
await writeFile(resolve(summaryPath), summary, "utf8");
process.stdout.write(JSON.stringify({ output: resolve(output), summary: resolve(summaryPath), completedCells: cellMap.size, expectedCells, missingCells: missingCells.length, heads: heads.length, groups: groups.length }) + "\n");
