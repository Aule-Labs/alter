# Development progress

Last updated: 2026-12-19 (final integration checkpoint)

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
| Architecture adapter foundation | TESTED | adapters_release | Explicit GPT-2 capabilities; unsupported architectures rejected/reported |
| GPT-NeoX/Pythia | DEFERRED | adapters_release | No verified native adapter; not supported |
| Llama | DEFERRED | adapters_release | No verified native adapter; not supported |
| Workbench redesign | TESTED | workbench_frontend | Production build and browser tests; physical GPU/model-picker run unverified |
| Research case study | PRETRAINED CHECKPOINT VERIFIED | root | Balanced 96-example dataset, measured scan and SVG, exact selected HF parity, documented limits |
| Release/onboarding audit | TESTED | adapters_release | Python wheel/sdist and clean Python 3.14 install; npm tarball local install; not published |
| Final integration matrix | TESTED | root | `npm run build`, 76 JS tests, lint, and 98 native tests passed; `git diff --check` clean |
| GitHub source publication | IN PROGRESS | root | Public repository; final integration commit and CI still to push/observe |
| Static site deployment | IN PROGRESS | root | Existing Vercel Git integration; updated bundle still to build, push, and verify |
| Render MCP deployment | BLOCKED | root | Requires configured Render service and production `ALTER_MCP_API_KEY` |

Agents must update only their owned rows with concrete evidence; the
coordinator owns final status changes. “IN PROGRESS” deployment rows are not
complete until a pushed revision and live endpoint have been verified.
