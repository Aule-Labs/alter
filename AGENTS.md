# Alter engineering instructions

## Mission

Alter is a local-first neural-network interpretability workbench. Prefer
scientific correctness, reproducibility, explicit support boundaries, and
maintainable code over feature count or marketing claims.

## Non-negotiable rules

- Read the existing implementation and tests before changing behavior.
- Keep local model files local. Never commit weights, credentials, tokens, or
  personal records.
- Never download a model automatically. A user or an explicit test command must
  provide consent and a destination outside the repository.
- Never replace a real execution path with a mock or fabricated output.
- Never weaken, delete, or skip a test to make CI pass.
- Do not claim pretrained, browser, GPU, architecture, or deployment support
  without running the corresponding verification.
- Preserve versioned shared contracts; add migrations for incompatible changes.
- Keep Python engine ownership separate from TypeScript/React ownership.
- Bound model size, memory, time, concurrency, and captured data before work.
- Treat sampled statistics as sampled and exploratory ablations as conditional
  evidence, not proof of a complete mechanism.
- Keep static hosting separate from native inference and remote MCP work.
- Do not publish packages, deploy services, or push protected branches unless
  the user explicitly authorizes it.
- Run relevant builds and tests, record commands and outcomes in
  `docs/execution/`, and report failures honestly.

## Multi-agent protocol

Before parallel work, the coordinator assigns non-overlapping file ownership
and records the interface that dependent work will consume. Each agent must
report changed files, tests and exact outcomes, limitations, and unresolved
issues. Agents must not revert concurrent edits. The coordinator reviews the
integrated diff and runs the final verification matrix rather than trusting
summaries.

## Change discipline

Make the smallest maintainable change that fixes the root cause. Add a
behavioral regression test for every bug fix or new capability. If a feature
cannot be completed and independently verified, mark it `DEFERRED` or
`UNSUPPORTED` in the capability matrix and do not expose it as available.

## Runway check

Before a multi-step task, run `limitcheck status --json`. Read every reported
window, use the lowest remaining percentage as the conservative runway, and
write the required handoff if the command reports `handoff.required: true`.
