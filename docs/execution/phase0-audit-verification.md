# Phase 0 limits and research verification

Date: 2026-12-21. Branch: `codex/phase0-audit-research`.

| Command | Outcome |
| --- | --- |
| `node research/001-name-prediction/scripts/render_scan_report.mjs --input research/001-name-prediction/results/name-preference-gpt2-layer0.json --output research/001-name-prediction/figures/name-preference-gpt2-layer0.svg --summary research/001-name-prediction/results/name-preference-gpt2-layer0-summary.md` | Passed; 192/192 cells, 12 heads, 16 groups, zero missing cells. |
| `node apps/web/scripts/generate-llms.mjs` | Passed; generated public guide from `apps/web/llms-content.md`. |
| `PATH=/tmp/alter-py-env/bin:$PATH npm test` | Passed 84/84 JavaScript tests. Counts: contracts/research 19, CLI 4, WebGPU 40, web guide 2, MCP 19. |
| `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m pytest -q tests/native` | Passed 98/98. |
| `npm run build` | Passed across all workspaces; no TypeScript or Vite warnings. |
| `git diff --check` | Passed. |

The first build attempt lacked installed TypeScript dependencies and failed at
`tsc: command not found`. After `npm ci --ignore-scripts`, the full build and
test commands above passed. No dependency manifest changes were made. This
verification does not include deployment of the separate personal-site repo.
