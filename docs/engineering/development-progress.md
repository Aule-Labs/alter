# Development progress

Last updated: 2026-12-27 (isolated full-product worktree verification)

This is the dependency-ordered coordination record for the current engineering
program. It intentionally distinguishes implementation from evidence.

| Capability | Status | Owner | Evidence / next checkpoint |
|---|---|---|---|
| Engineering standards and coordination | IMPLEMENTED | root | `AGENTS.md` and `docs/engineering/` standards |
| Native numerical validation | REFERENCE PARITY | root | Independent direct HF/PyTorch match on real GPT-2 CPU, layer 0/head 0 |
| Activation capture | CHECKPOINT RUN | root | Bounded GPT-2 capture; real CPU patch run |
| Activation patching | CHECKPOINT RUN | root | Real GPT-2 CPU patch output passed shared runtime validation |
| Dataset experiments | CHECKPOINT RUN | root | Bounded JSONL runner; two-row GPT-2 run passed shared runtime validation |
| Component scan matrix output | CHECKPOINT RUN | root | Order-balanced GPT-2 layer-0 scan: 192/192 cells, 96 examples, 2,304 forward passes |
| GPT-2 autonomous optimization | PARTIAL | root | Native CPU optimizer accepted a narrow held-out correct-answer-marker probability lift; separate task accuracy did not change; threshold followed a pilot |
| GPT-2 checkpoint export and original restore | TESTED | root | Accepted pretrained export reloaded/executed; CLI restored the exact source checkpoint from a verified history and both checkpoints passed separate evaluation |
| GPT-2 sequence/choice evaluator | TESTED | root | Bounded NLL/perplexity/exact match and choice accuracy/ECE/Brier; not integrated into optimizer |
| Framework adapter foundation | PARTIAL | root | GPT-2 is the pretrained native path; Llama has fixture-only limited execution; Mistral/Qwen2/GPT-NeoX/Pythia have parity fixtures only |
| GPT-NeoX/Pythia | FIXTURE PARITY ONLY | root | 24-family fixture checks across supported fixtures; no pretrained inference or experiments |
| Llama | LIMITED FIXTURE EXECUTION | root | Tiny CPU fixture covers baseline and selected interventions; no pretrained parity or quality evidence |
| Workbench redesign | TESTED | workbench_frontend | Local GPT-2 CPU comparison and Dense v1 WebGPU optimization/export; no native GPT-2 optimizer/export flow in the Workbench |
| Research case study | CHECKPOINT RUN | root | Balanced 96-example dataset, measured scan and SVG, exact selected HF parity, documented limits |
| Release/onboarding audit | TESTED | adapters_release | Python wheel/sdist and clean Python 3.14 install; npm tarball local install; not published |
| Final integration matrix | TESTED | root | Current isolated worktree: 203 JavaScript tests (2 optional skips), 340 native tests, five builds, lint/Ruff, contract validation, and 12 browser/axe cases |
| GitHub source publication | NOT PUBLISHED | root | Current changes are local on `codex/full-product-2026-12-26`; no push or PR was opened |
| Static site deployment | NOT DEPLOYED | root | New copy/layout changes are local only; previous public deployment is unchanged |
| Render MCP deployment | BLOCKED | root | Requires configured Render service and production `ALTER_MCP_API_KEY` |

Agents must update only their owned rows with concrete evidence; the
coordinator owns final status changes. “IN PROGRESS” deployment rows are not
complete until a pushed revision and live endpoint have been checked.
