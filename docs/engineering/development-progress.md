# Development progress

Last updated: 2026-12-18

This is the dependency-ordered coordination record for the current engineering
program. It intentionally distinguishes implementation from evidence.

| Capability | Status | Owner | Evidence / next checkpoint |
|---|---|---|---|
| Engineering standards and coordination | IMPLEMENTED | root | `AGENTS.md` and this directory |
| Native numerical validation | REFERENCE VERIFIED | scientific_validation | Independent metric and attention-head parity tests |
| Activation capture | PRETRAINED CHECKPOINT VERIFIED | interpretability_features | Bounded GPT-2 locations; real CPU patch path |
| Activation patching | PRETRAINED CHECKPOINT VERIFIED | root + interpretability_features | Real CPU recovery run and shared result validation |
| Dataset experiments | TESTED | root | JSONL runner, failure retention, aggregates, bootstrap; real two-row CPU smoke |
| Component scan matrix output | IMPLEMENTED / INTEGRATION REVIEW | root + adapters_release | Existing bounded scans; verify output semantics |
| Architecture adapter foundation | TESTED | adapters_release | GPT-2 capability report; unsupported architectures explicit |
| GPT-NeoX/Pythia | DEFERRED UNTIL VERIFIED | adapters_release | No claims without parity tests |
| Llama | DEFERRED UNTIL VERIFIED | adapters_release | No claims without parity tests |
| Workbench redesign | TESTED | workbench_frontend | Build passed; visual review completed at localhost |
| Research case study | PRETRAINED CHECKPOINT VERIFIED | root | 36-row generator, 8-cell real scan, SVG, independent parity |
| Release/onboarding audit | TESTED | adapters_release | npm pack and local wheel build; Python `build` module unavailable |
| Final integration matrix | TESTED | root | npm build/test/lint plus 67 native tests |

Agents must update only their owned rows with concrete evidence; the
coordinator owns final status changes.
