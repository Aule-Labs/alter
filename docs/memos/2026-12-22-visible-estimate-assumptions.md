# Engineering memo — visible memory-estimate assumptions

Added a visible inline summary with the batch size, context, and overall `MemoryEstimate.assumptions`, followed by an accessible, collapsed Workbench disclosure that renders all overall and per-term assumption strings. The UI says the number is a planning estimate, not measured device capacity or a fit guarantee. Added a browser SSR regression test that checks the inline assumptions appear before the disclosure and that the disclosure includes multiple term assumptions. Updated the Workbench guide.

Verification in `codex/runtime-web-ui`:

- `npm exec --yes --package=node@24 -- ./node_modules/.bin/vitest run tests/browser/workbench-runtime.test.ts` — **2 passed**.
- `npm exec --yes --package=node@24 -- npm run build` — passed across all five workspaces; no TypeScript or Vite warnings.
- `npm exec --yes --package=node@24 -- npm run lint` — passed with no warnings.
- `git diff --check` — passed.

The UI only displays assumptions provided by the estimator. It does not make the estimate a measurement of system/GPU memory, verify physical-device capacity, or prove a model will fit. This is a small transplantable change on a branch with a different Workbench base; the coordinator must transplant it onto the final Workbench and rerun the integrated tests after prerequisite branches land.
