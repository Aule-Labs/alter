# Phase 0 limits and Research 001 audit

## Changes

- Added `docs/dev/audit-limits.md`, mapping source-defined browser, Dense v1,
  native, MCP and bridge limits to public documentation and classifying each
  as a safety, spec or product bound. It records documentation omissions,
  backend-specific parser differences and the stale test-count claims for the
  coordinator's canonical source update.
- Corrected Research 001's 192-cell explanation to state the full cross
  product: 12 heads × 16 evaluation groups, with 12 task groups and four
  explicit-name-control groups of six examples each. Updated methodology,
  README, landing copy and LLM guide, including its generated `llms.txt`.
- Updated the report generator to preserve the group decomposition, and added
  a regression test. Landing copy now says all 12 head results are shown and
  identifies Head 10 as the largest-magnitude pooled task mean selected from
  those candidates, with the multiple-comparison caveat visible.

## Verification

- `node research/001-name-prediction/scripts/render_scan_report.mjs --input research/001-name-prediction/results/name-preference-gpt2-layer0.json --output research/001-name-prediction/figures/name-preference-gpt2-layer0.svg --summary research/001-name-prediction/results/name-preference-gpt2-layer0-summary.md`: passed; 192/192 cells, 12 heads, 16 groups, no missing cells.
- `node apps/web/scripts/generate-llms.mjs`: passed and regenerated `apps/web/public/llms.txt` from the maintained source.
- `PATH=/tmp/alter-py-env/bin:$PATH npm test`: passed 84/84 JavaScript tests (contracts/research 19, CLI 4, WebGPU 40, web guide 2, MCP 19).
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m pytest -q tests/native`: passed 98/98.
- `npm run build`: passed across all workspaces; TypeScript and Vite emitted no warnings.
- `git diff --check`: passed.
- The first web build attempt failed because this isolated worktree had no installed TypeScript binary. After `npm ci --ignore-scripts`, the full workspace build passed. No dependency manifest changes were made.

## Limitations and next action

This is a source and documentation audit. I did not change runtime limits or
verify the separate personal-site deployment. Several implementation bounds
remain intentionally listed as source-only details in the audit. The parent
coordinator owns updating the canonical current test count to 84 after
integrating all parallel changes; dated historical test reports should retain
their original totals.
