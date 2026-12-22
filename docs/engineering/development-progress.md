# Development progress

Last updated: 2026-12-22 (integrated source and release closeout)

This is the dependency-ordered coordination record for the current engineering
program. It intentionally distinguishes implementation from evidence.

| Capability | Status | Owner | Evidence / next checkpoint |
|---|---|---|---|
| Engineering standards and coordination | IMPLEMENTED | root | `AGENTS.md` and `docs/engineering/` standards |
| Native numerical validation | REFERENCE VERIFIED | root | Independent direct HF/PyTorch match on real GPT-2 CPU, layer 0/head 0 |
| Activation capture | PRETRAINED CHECKPOINT VERIFIED | root | Bounded GPT-2 capture; real CPU patch run |
| Activation patching | PRETRAINED CHECKPOINT VERIFIED | root | Real GPT-2 CPU patch output passed shared runtime validation |
| Dataset experiments | PRETRAINED CHECKPOINT VERIFIED | root | Bounded JSONL runner; two-row GPT-2 run passed shared runtime validation |
| Component scan matrix output | PRETRAINED CHECKPOINT VERIFIED | root | Order-balanced GPT-2 layer-0 scan: 192/192 cells, 96 examples, 2,304 forward passes |
| Architecture adapter foundation | SYNTHETICALLY VERIFIED | root | GPT-2 execution plus canonical fixture parity for Llama, Mistral, Qwen2, and GPT-NeoX/Pythia; non-GPT-2 pretrained execution remains unsupported |
| GPT-NeoX/Pythia | FIXTURE PARITY ONLY | root | 24-family fixture checks across supported fixtures; no pretrained inference or experiments |
| Llama | FIXTURE PARITY ONLY | root | Loader/hook/logit parity on synthetic fixtures; no pretrained inference or experiments |
| Workbench redesign | TESTED | workbench_frontend | Production build and browser tests; physical GPU/model-picker run unverified |
| Research case study | PRETRAINED CHECKPOINT VERIFIED | root | Balanced 96-example dataset, measured scan and SVG, exact selected HF parity, documented limits |
| Release/onboarding audit | TESTED | adapters_release | Python wheel/sdist and clean Python 3.14 install; npm tarball local install; not published |
| Final integration matrix | TESTED | root | Canonical record `docs/dev/test-counts.md`: build, 149 JS tests, 218 native tests, lint/Ruff, and 12 Playwright/axe cases |
| GitHub source publication | IN PROGRESS | root | Final product integration branch is ready for the source release PR and exact-head CI |
| Static site deployment | IN PROGRESS | root | Head 10 qualifier and current Alter bundle are staged for preview through the site's GitHub/Vercel flow |
| Render MCP deployment | BLOCKED | root | Requires configured Render service and production `ALTER_MCP_API_KEY` |

Agents must update only their owned rows with concrete evidence; the
coordinator owns final status changes. “IN PROGRESS” deployment rows are not
complete until a pushed revision and live endpoint have been verified.
