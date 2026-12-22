# Engineering memo — visible memory-estimate assumptions

Added an accessible, collapsed Workbench disclosure that renders the actual overall and per-term `MemoryEstimate.assumptions` strings. The UI states the batch size and context used and says the number is a planning estimate, not measured device capacity or a fit guarantee. Added a browser SSR regression test covering the disclosure, context, top-level assumption, and multiple term assumptions. Updated the Workbench guide.

Verification in `codex/runtime-web-ui`:

- `npm exec --yes --package=node@24 -- ./node_modules/.bin/vitest run tests/browser/workbench-runtime.test.ts` — **2 passed**.
- `npm exec --yes --package=node@24 -- npm run build` — passed across all five workspaces; no TypeScript or Vite warnings.
- `npm exec --yes --package=node@24 -- npm run lint` — passed with no warnings.
- `git diff --check` — passed.

The UI only displays assumptions provided by the estimator. It does not make the estimate a measurement of system/GPU memory, verify physical-device capacity, or prove a model will fit. This is a small transplantable change on a branch with a different Workbench base; the coordinator must transplant it onto the final Workbench and rerun the integrated tests after prerequisite branches land.
