# 2026-12-26 — Alter full-product implementation memo

## Scope

This memo records the implementation slice completed in the isolated worktree
`codex/full-product-2026-12-26`, based on `origin/main` at
`5ba335b35e0bbe38734b5d5e1a02c7b633d746a7`. The original dirty checkout was
not modified. The user authorized a pinned public GPT-2 checkpoint and public
evaluation data to be downloaded to a temporary directory. No weights or raw
dataset rows were added to the repository. No push, deployment, or package
publication was performed.

## Implemented behavior

- Added a bounded deterministic GPT-2 CPU optimizer with iterative candidate
  selection, held-out objective and regression gates, statistical checks, and
  automatic candidate rejection. It supports MLP-channel ablation,
  attention-head ablation, layer-contribution ablation, and activation scaling.
- Added versioned request/result, checkpoint-export, checkpoint-history, and
  framework-support contracts with shared validation and SDK validation
  helpers. Evaluation descriptors are hashed; exact semantic row overlap
  between development and held-out examples is rejected. Dataset source and
  split independence remain caller-attested.
- Exposed optimization in the native CLI and MCP. The MCP bridge verifies
  source identity, bounds the native operation, binds the result to its opaque
  model ID, and keeps local checkpoint paths out of returned public results.
- Added native GPT-2 Safetensors export. It preserves the source, verifies the
  accepted intervention stack, writes a history sidecar bound to exact request
  and result bytes, reloads the output, and checks logit parity. The CLI and
  MCP expose export; the browser Workbench does not expose native GPT-2 export.
- Added native CLI restore of the exact original checkpoint into a new
  destination after validating the original, exported checkpoint, and
  accepted-history fingerprint chain. It refuses an existing destination and
  leaves the source and export untouched. Undo of one history entry and
  reevaluation of the shorter stack remain unsupported: the current optimizer
  searches a new candidate pool rather than evaluating a caller-pinned stack,
  so it could select the removed intervention again. A safe implementation
  needs a fixed-stack evaluator on a fresh held-out request and versioned
  result/history provenance for the removal. This cannot reuse old held-out
  rows after choosing which entry to remove, and requires coordinated engine,
  CLI, shared/SDK/MCP contract, and test changes.
- Added a standalone bounded GPT-2 evaluator for sequence negative
  log-likelihood, perplexity, greedy exact match, and multiple-choice
  accuracy/ECE/Brier. These metrics are not integrated into the autonomous
  optimizer.
- Added bounded browser GPT-2 CPU execution for baseline/one residual-scale
  comparison. The path requires compatible local F32 weights/config/tokenizer,
  supports up to 128 prompt tokens and two forward passes, and reports an
  estimated CPU allocation under 1 GiB. GPT-2 browser execution makes no
  WebGPU allocations. A separate Dense v1 browser optimizer/export remains on
  WebGPU with a 512 MiB Alter-owned allocation cap.
- Reworked Landing and Workbench wording, images, and layout around verified
  product behavior. The small gray disclaimer strips were removed. The copy
  review used the private Notion AI-OS, writing, UI, and anti-slop references.
- Added a versioned framework support matrix with explicit unsupported
  TensorFlow/Keras, JAX/Flax, ONNX Runtime, MLX, and additional family paths.

## Pretrained experiment

The experiment used a pinned `openai-community/gpt2` checkpoint and public
WinoGrande and ARC-Challenge data. The accepted held-out objective was
correct-answer-marker probability on 80 WinoGrande examples. Its mean changed
from `0.0115215455` to `0.0202296320` (`+0.0087080865`). The one-sided paired
sign-flip value was `p = 0.0002440810`; the one-sided bootstrap lower bound was
`+0.0056169138`. An 18-example ARC-Challenge regression set improved by
`0.0023038857` and stayed within its `0.02` maximum-worsening limit.

The optimizer selected attention-head ablation at layer 0/head 0, followed by
MLP-channel ablation at layer 0/neuron 0. It used CPU, exactly 256 forward
passes, four model loads, and approximately 7.4 seconds. The `+0.001` minimum
lift was selected after a pilot. A separate answer-accuracy check found no
change: 50/80 WinoGrande and 4/18 ARC answers were correct before and after.
Thus the result supports only the narrow probability objective; it does not
show an accuracy, reasoning, factuality, hallucination, calibration, or general
capability improvement.

A same-sample rerun matched intervention choices, metrics, history fingerprint,
and Safetensors hash. The exported checkpoint was independently reloaded and
executed; maximum logit difference was `0.0` at tolerance `1e-5`. The public
experiment bundle is under
`docs/research/experiments/2026-12-26-gpt2-public-evaluation/`. The runner
replayed successfully from a separate clean local clone at commit `c8d8d13`.
The regenerated request/result hashes and export-history binding are recorded
in that experiment README. The commit has not been pushed, so public-repository
reproduction remains open.

## Integrated verification

- `env PATH=/tmp/alter-full-product-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-full-product-py-env/bin/python npm test` — 203 passed, 0 failed, 2 optional MCP E2Es skipped: contracts/research 57, CLI 5, WebGPU 114, web copy 3, MCP 24.
- `PYTHONPATH=packages/engine/src:tests/native /tmp/alter-full-product-py-env/bin/python -m pytest -q tests/native` — 340 passed.
- `npm run build` — shared, SDK, WebGPU, web, and MCP builds passed.
- `npm run lint` — passed without warnings after removing two unused type imports.
- `/tmp/alter-full-product-py-env/bin/ruff check packages/engine/src tests/native scripts/reproduce-gpt2-public-evaluation.py` — passed after the final restore regression was added.
- `env ALTER_SKIP_RUNTIME_PROBE=1 npm run test:browser -w @alter/web` — 12 route/viewport cases passed with axe WCAG 2.0/2.1 A/AA; no overflow, clipped controls, page errors, or external requests. This checks light mode; dark mode is not implemented.
- Public GPT-2 MCP optimize/export E2E — 25 passed, 0 failed, one separate fixture E2E skipped. It accepted two interventions, used 256 forward passes, exported and reloaded the checkpoint, and verified logit parity and history hashes.
- Exact MCP E2E command: `env ALTER_MCP_RUN_PUBLIC_GPT2_E2E=1 ALTER_MCP_E2E_MODEL_PATH=/tmp/alter-public-optimization-2026-12-26/gpt2 ALTER_MCP_E2E_REQUEST_PATH=/tmp/alter-public-optimization-2026-12-26/experiment-7-reproduction/request.json ALTER_PYTHON=/tmp/alter-full-product-py-env/bin/python npm test -w @alter/mcp`. The caller-supplied request SHA-256 was `c2b35dd258dcdf532d765596d1a17e680057be965426c6d48fbc74b416434d78`; the result SHA-256 was `f11d2d179e91dd3cae692e0a5d34655ef48f28a1d6d603d5aad0e47861b3db21`. The test does not download weights or data.
- Native restore of the actual pinned pretrained export succeeded. Separate standalone CPU evaluator invocations loaded both the optimized export and restored original and returned finite sequence metrics; the restore result reported the exact original source checkpoint hash.
- Browser parity used the pinned local GPT-2 checkpoint. Token IDs matched in the tested prompts; three prompt maximum absolute logit errors were `0.0003052`, `0.0002441`, and `0.0001907`. Built Chromium 161 completed a comparison in 941.6 ms; estimated peak was 807,431,592 bytes under 1 GiB.
- `node --test tests/contracts/contracts.test.mjs` — 39 passed, including the maintained framework support matrix against its schema and shared/SDK validators.
- `git diff --check` passed after these final handoff edits.

## Remaining gaps and risks

- The Workbench does not offer the complete native GPT-2 optimize/export
  workflow without terminal use. A local companion or desktop integration
  needs its own design, implementation, and browser/security verification.
- Original checkpoint restore is available only in the native CLI. One-entry
  undo and reevaluation are unsupported; MCP and Workbench do not expose restore.
- Sequence and choice metrics are evaluator-only. The optimizer does not yet
  optimize accuracy, sequence NLL, calibration, Brier, speed, memory, or model
  size. Fine-tuning, quantization, ROME/MEMIT, and other knowledge-editing
  methods remain unsupported.
- TensorFlow/Keras, JAX/Flax, ONNX Runtime, MLX, and the user-requested broad
  framework/model-family support are outside this GPT-2 implementation slice.
- The accepted statistical result is conditional on the selected benchmark
  rows and paired-test assumptions. Because the minimum lift was chosen after a
  pilot, protocol-locked replication remains needed.
- The positive experiment is locally reproducible but has not been released
  from a clean public checkout. Do not claim the full Definition of Done is
  complete.

## Next action

Complete the root integration test/build/lint matrix and update this memo with
its exact outcomes. Review the local Landing and Workbench before release. Add
an externally reproducible, protocol-locked experiment and decide the separate
Workbench-to-native architecture. Keep all unsupported operations explicit,
and do not deploy or publish without authorization.
