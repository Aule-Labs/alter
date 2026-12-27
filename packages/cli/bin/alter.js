#!/usr/bin/env node

import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

const packageRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const { version } = JSON.parse(readFileSync(resolve(packageRoot, "package.json"), "utf8"));
const args = process.argv.slice(2);
const pythonLauncher = process.platform === "win32" ? "py -3" : "python3";
const engineInstallCommand = `${pythonLauncher} -m pip install -e "packages/engine[native]"`;

function printHelp() {
  process.stdout.write(`Alter ${version} — inspect local neural networks and run CPU-only native experiments.

Usage:
  alter <command>

Commands:
  doctor                         Check CPU-only native engine capabilities
  inspect <path>                 Read config and tensor headers without loading weights
  model inspect <path>           Inspect a Safetensors model manifest
  model tensors <path>           List bounded tensor metadata
  model stats <path>             Calculate statistics for one tensor
  model evaluate <path>          Score sequences or multiple-choice examples on GPT-2
  diff <base> <target>           Compare matching checkpoint tensor weights
  radar <base> <model-a> <model-b> Compare two candidate deltas against a base
  experiment run <path>          Compare a baseline with one intervention
  experiment patch <path>        Patch an aligned activation between prompts
  experiment dataset <path>      Run one intervention across local JSONL rows
  experiment scan <path>         Rank a bounded set of component ablations
  experiment optimize <path>     Search development candidates and gate one final stack
  experiment compare <a> <b>     Compare saved experiment measurements
  experiment verify <artifact>   Validate a saved experiment artifact

Options:
  -h, --help                     Show command help
  -V, --version                  Show CLI version

Example:
  alter inspect ./model --json
  alter model inspect ./model --json
  alter experiment run ./model --prompt "The capital of France is" --target-token " Paris" \\
  --intervention mlp-channel-ablation --layer 0 --channel 12 --output experiment.alter.json

From a source checkout, install the native backend separately so Alter does not download PyTorch automatically:
  ${engineInstallCommand}
`);
}

function printCommandHelp(command) {
  const helps = {
    doctor: "Usage: alter doctor [--json]\nCheck CPU-only native inference dependencies and explicit architecture adapter capabilities. CUDA/MPS availability and device-wide free GPU memory are not queried.",
    inspect: "Usage: alter inspect <path> [--json] [--max-model-bytes <n>]\nRead local config and Safetensors headers only. Tensor payloads are not loaded.",
    diff: "Usage: alter diff <base> <target> [--json] [--out <file>] [--html <file>] [--layers 0,14,31] [--component attn,mlp] [--tensor-pattern <glob>] [--tensor-regex <expression>] [--heads] [--max-remote-bytes <bytes>] [--max-working-memory-bytes <bytes>] [--noise-floor <value>]\nStream selected tensor ranges on CPU and write per-tensor, layer, and component comparisons. Tensor regex searches have a 10 ms per-name timeout. Per-tensor shapeMismatch rows are reported without changing the success exit code. `--html` creates a self-contained report with inline SVG and a sortable/filterable tensor table. Local model files stay local; HTTP(S) inputs use byte ranges and the configured cap.\nExit codes: 0 analysis completed (including shapeMismatch rows); 2 invalid input/request-level data; 3 configured size, memory, or time limit exceeded; 4 remote fetch/range failure.",
    radar: "Usage: alter radar <base> <model-a> <model-b> [--json] [--out <file>] [--html <file>] [--layers 0,14,31] [--component attn,mlp] [--tensor-pattern <glob>] [--tensor-regex <expression>] [--heads] [--max-remote-bytes <bytes>] [--max-working-memory-bytes <bytes>] [--noise-floor <value>]\nStream selected tensor ranges and compare candidate deltas from the base. Tensor regex searches have a 10 ms per-name timeout. Per-tensor shapeMismatch rows are reported without changing the success exit code. Conflict labels are weight-geometry heuristics and do not predict merge quality. `--html` creates a self-contained report with inline SVG and a sortable/filterable tensor table.\nExit codes: 0 analysis completed (including shapeMismatch rows); 2 invalid input/request-level data; 3 configured size, memory, or time limit exceeded; 4 remote fetch/range failure.",
    "model inspect": "Usage: alter model inspect <path> [--json] [--max-model-bytes <n>]\nValidate local Safetensors headers and report model metadata.",
    "model evaluate": "Usage: alter model evaluate <path> --input <evaluation.json> [--output <result.json>] [--json] [limits]\nRun bounded CPU-only scoring on a local GPT-2-compatible checkpoint. Sequence mode reports greedy exact-match accuracy and teacher-forced token NLL; multiple-choice mode reports accuracy, 10-bin expected calibration error, and multiclass Brier score. The input file supplies all prompts, targets and answer options. No model or dataset is downloaded. Limits include --max-model-bytes, --max-memory, --max-context, --max-examples, --max-target-tokens, --max-forward-passes and --timeout.",
    "model tensors": "Usage: alter model tensors <path> [--name <text>] [--layer <n>] [--component attn|mlp] [--dtype <dtype>] [--limit <n>] [--json]\nList bounded tensor metadata without dumping weight values.",
    "model stats": "Usage: alter model stats <path> --tensor <name> [--max-elements <n>] [--json]\nCalculate actual statistics, using a deterministic stride when sampling large tensors.",
    "experiment run": "Usage: alter experiment run <path> --intervention <kind> [--layer <n> | --tensor <name> --flat-index <n>] [--evaluation <file> | --prompt <text> --target-token <text>] [--metric <kind>] [options]\nNative inference is CPU-only; CUDA, MPS, and MLX are disabled.\nInterventions: mlp-channel-ablation, attention-head-ablation, layer-contribution-ablation, activation-scaling, weight-masking.\nMetrics: target-token-probability, logit-difference, cross-entropy, perplexity. Logit-difference needs --negative-token <text> or an evaluation file negative token. Perplexity is next-token perplexity over one-token targets. Weight masks are temporary, set one flattened weight to --mask-value (default 0), and are restored after the run.\nResource flags include --max-model-bytes, --max-memory, --max-context, --max-examples, --max-forward-passes, and --timeout.",
    "experiment patch": "Usage: alter experiment patch <path> --reference-prompt <text> --comparison-prompt <text> --target-token <text> --layer <n> --location <location> --source-positions <n> [<n> ...] --destination-positions <n> [<n> ...] [options]\nNative inference is CPU-only; CUDA, MPS, and MLX are disabled.\nLocations: resid_pre, resid_post, attn_out, mlp_out, mlp_intermediate. Patches explicit source positions from the reference prompt into destination positions in the comparison prompt and reports baseline/patched metrics. No implicit token alignment is performed.",
    "experiment dataset": "Usage: alter experiment dataset <path> --dataset <jsonl> --intervention <kind> [options]\nNative inference is CPU-only; CUDA, MPS, and MLX are disabled.\nEach row contains id, prompt, target, optional alternative, and optional metadata. Rows run independently; failures remain in failedExamples. Reports mean/median/dispersion and optional deterministic bootstrap intervals. No row is silently dropped.",
    "experiment scan": "Usage: alter experiment scan <path> --evaluation <file> --component <kind> [options]\nNative inference is CPU-only; CUDA, MPS, and MLX are disabled.\nRanks a bounded set of MLP-channel, attention-head, or layer-contribution ablations.\nResource flags include --max-components, --max-model-bytes, --max-memory, --max-context, --max-examples, --max-forward-passes, and --timeout.",
    "experiment optimize": "Usage: alter experiment optimize <path> --request <json-file> [--output <result.json>] [--export-checkpoint <new-directory>] --json\nNative inference and checkpoint export are CPU-only. The request includes JCS-hashed development and heldOut EvaluationSets, dataset provenance, a bounded searchSpace, regression sets, resourceBudget, and statisticalTest settings. Search uses development data only; the cumulative candidate stack is tested once on held-out data. `--output` writes the unchanged optimizer result JSON; `--export-checkpoint` separately writes the accepted global intervention stack as a new executable GPT-2 Safetensors checkpoint with tokenizer files. Export refuses existing destinations and verifies reloaded logits against the runtime hook stack. Random fixtures do not establish pretrained-model improvement.",
    "experiment compare": "Usage: alter experiment compare <baseline-artifact> <modified-artifact> [--json]\nCompare the recorded modified objective values for the same model identifier.",
    "experiment verify": "Usage: alter experiment verify <artifact> [--json]\nValidate a saved Alter experiment artifact.",
  };
  process.stdout.write(`${helps[command] ?? `Usage: alter ${command} [options]`}\n`);
}

if (args.length === 0 || args.includes("--help") || args.includes("-h")) {
  if (args.length > 0 && args[0] !== "--help" && args[0] !== "-h") {
    const command = args[0] === "model" || args[0] === "experiment" ? args.slice(0, 2).join(" ") : args[0];
    printCommandHelp(command);
  } else {
    printHelp();
  }
  process.exit(0);
}

if (args.length === 1 && (args[0] === "--version" || args[0] === "-V")) {
  process.stdout.write(`${version}\n`);
  process.exit(0);
}

const pythonArgs = ["-m", "alter_engine.cli", ...args];
const env = { ...process.env, ALTER_NODE_VERSION: process.version };
const configuredPython = process.env.ALTER_PYTHON;
const candidates = configuredPython
  ? [{ command: configuredPython, prefix: [] }]
  : process.platform === "win32"
    ? [{ command: "py", prefix: ["-3"] }, { command: "python", prefix: [] }]
    : [{ command: "python3", prefix: [] }, { command: "python", prefix: [] }];

const localEngineSource = resolve(packageRoot, "../engine/src");
if (existsSync(resolve(localEngineSource, "alter_engine"))) {
  env.PYTHONPATH = [localEngineSource, env.PYTHONPATH].filter(Boolean).join(process.platform === "win32" ? ";" : ":");
}

let result;
for (const candidate of candidates) {
  const prefix = candidate.prefix;
  const check = spawnSync(candidate.command, [...prefix, "-c", "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('alter_engine') else 3)"], { stdio: "ignore", env, windowsHide: true });
  if (check.error?.code === "ENOENT" && !configuredPython) continue;
  if (check.error) {
    result = check;
    break;
  }
  if (check.status === 0) {
    result = spawnSync(candidate.command, [...prefix, ...pythonArgs], { stdio: "inherit", env, windowsHide: true });
    break;
  }
}

if (result?.error) {
  process.stderr.write(`alter: Could not start Python (${result.error.message}). Install Python 3.11 or newer and the engine from the repository root:\n  ${engineInstallCommand}\n`);
  process.exit(1);
}
if (!result) {
  process.stderr.write(`alter: The Python engine package is not installed. From a source checkout, install it with:\n  ${engineInstallCommand}\nThen set ALTER_PYTHON if the CLI should use another Python environment.\n`);
  process.exit(1);
}
if (result?.status === null) process.exit(1);
process.exit(result?.status ?? 1);
