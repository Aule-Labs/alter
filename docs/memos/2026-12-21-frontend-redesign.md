# 2026-12-21 — Frontend identity and workbench redesign

## Scope and why

Rework the landing page and browser workbench as one research instrument, with a recognizable Alter identity and clear browser support boundaries. No backend, scientific calculation, shared contract, or model loading behavior was changed by the frontend redesign.

## Changes

- Replaced the layered legacy stylesheet with semantic paper, ink, and signal-orange tokens, shared type/spacing/radius roles, accessible focus styling, and reduced-motion handling.
- Added the matrix intervention brand mark as a React component and favicon. Updated the theme color and favicon metadata.
- Rebuilt the landing page with responsive editorial layout, an explicitly schematic intervention illustration, local-first setup information, and concrete execution limits.
- Reworked the workbench presentation while retaining the existing worker calls and browser capability gates. Added responsive selection, inspection, experiment, result, and history presentation.
- Clarified the workbench privacy note as “Model files are read in this browser” and changed its marker to a quiet orange square without a glow, so it does not imply live runtime status.
- The follow-up hides the native file inputs with the accessible visually-hidden pattern, separates the empty-state labels and values into aligned key/value rows, removes the unlabeled plus control, and adds a one-click bundled fixture action. Sidebar spacing was regularized. The fixture action uses the existing deterministic fixture and does not present it as a pretrained model result.
- Inspected both reference repositories directly: unslop's README and `skills/unslop/SKILL.md`, plus unsloppify's README, `SKILL.md`, baseline and tests README. Applied their product-specific art direction, restrained chrome, one meaningful signature illustration, spacing and contrast checks, and factual copy rules. No third-party code or assets were copied.
- Added [the frontend design system](../frontend/design-system.md) as the token and support-boundary reference.

## Verification

- Command: `npm run build`
- Result: pass across the full workspace after the final Workbench UI changes; no TypeScript or Vite warnings.
- Command: `npm run lint`
- Result: pass, exit 0.
- Command: `git diff --check`
- Result: pass.
- Command: `PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python npm test`
- Result: pass, 82 total (contracts/research 18, CLI 5, WebGPU 40, MCP 19).
- Command: `PATH=/tmp/alter-py-env/bin:$PATH /tmp/alter-py-env/bin/python -m pytest -q tests/native`
- Result: pass, 103 tests.
- Command: `PATH=/tmp/alter-py-env/bin:$PATH /tmp/alter-py-env/bin/ruff check packages/engine tests/native`
- Result: pass, all checks passed.
- Command: `npm test -w @alter/webgpu`
- Result: pass, 40/40, including the added Workbench fixture action regressions.
- Environment: the checks used a temporary Python 3.12.16 virtual environment at `/tmp/alter-py-env` with the engine native/test extras. No repository dependency files were changed.
- Browser checks: Chromium/Playwright covered both landing and Workbench at 16 viewport widths (320, 360, 375, 390, 412, 650, 651, 768, 820, 900, 901, 1024, 1280, 1366, 1440, 1920px), 32 route/viewport combinations. All had no horizontal overflow, no axe-core violations, no external requests, and no page errors; all four responsive screenshot image requests loaded. The landing overflow first observed at 768px and 390px was fixed.
- The landing page presents two actual product states with four responsive images: `apps/web/public/workbench-inspection-desktop.png` and `workbench-inspection-mobile.png` show a local Dense parity fixture with `dense.0.weight` selected and statistics visible; `workbench-fixture-desktop.png` and `workbench-fixture-mobile.png` show the bundled deterministic fixture result, intervention scale, baseline/modified values, difference, and local history/export. The inspection screenshot is explicitly test data; the bundled fixture result is not a pretrained result.
- Software WebGPU fixture run: baseline 0.450785 → modified 0.425557, delta −0.025227. This is one deterministic fixture run through a software adapter; physical GPU support is not established.
- Reconstructed screenshot baseline: a clean worktree at tracked HEAD `a7a7f0f87b2fa444f39aad67ad80db0d3ab2294b` was rendered on localhost:4174 with Chromium. Full-page landing and empty Workbench screenshots are under `/tmp/alter-ui-review/baseline/`. Desktop widths matched their viewports; the tracked-HEAD landing at 390px had a 473px document width, and the empty Workbench showed its unlabeled plus control. This reconstructs tracked HEAD and does not represent the original dirty workspace before edits.
- Final screenshots after the landing fix are under `/tmp/alter-ui-review/final/`, including landing at 1440px, 1920px, 768px, and 390px and the reviewed Workbench states.
- Site PR [TaxCollector23/ranganbalaji#2](https://github.com/TaxCollector23/ranganbalaji/pull/2) merged at `62b9701b8f30d6210c1634fb88d5096197568151`. The production [landing page](https://rangan.xyz/alter-ai/) and direct [Workbench](https://rangan.xyz/alter-ai/workbench) are live. HTTP 200 checks passed for the landing, Workbench, `llms.txt`, Dense guide, and all four screenshot assets; their exact URLs are listed in the [execution record](../execution/frontend-redesign.md). Live Chromium/Playwright at 390px and 1440px on both routes found no overflow, axe violations, external requests, or page errors.
- The live bundled fixture ran through software WebGPU with baseline 0.450785, modified 0.425557, delta −0.025227. This remains a deterministic fixture sample, not pretrained evidence or physical GPU verification.
- Alter source PRs #1, #2, and #3 are pushed as stacked drafts; CI for foundation PR #1 passed. Review/merge of the source PRs remains separate from the merged static-site PR.
- Deployment incident: a Vercel CLI operation ran in the wrong project/scope context and did not establish evidence that Alter had deployed. The temporary protection-bypass secret was revoked; the final check showed 0 bypass entries. No other Vercel setting was changed. Deployment is established by the merged site PR and live route/browser checks above.
- Preview route smoke check: `npm run preview -w @alter/web -- --host 127.0.0.1`, then `curl -sS -o /dev/null -w '%{http_code} %{url_effective}\n'` for `/alter-ai/`, `/alter-ai/workbench`, `/alter-ai/workbench/`, `/alter-ai/llms.txt`, and `/alter-ai/dense-safetensors-v1.md`. All five returned HTTP 200. This is route serving evidence only.
- Static accessibility/style review: focus-visible and reduced-motion rules are present; the landing page adds its own visible keyboard focus treatment. Chromium verified both routes at 16 viewport widths for overflow, accessibility, network, and page errors; responsive stacking was not separately asserted as a layout behavior.

## Failures and limitations

With the default system Python 3.9, the first npm run produced CLI 3/5 and MCP 18/19 because those child processes could not import `typing.Self`. With `/tmp/alter-py-env/bin` first on `PATH` and `ALTER_PYTHON=/tmp/alter-py-env/bin/python`, the complete suite passed 82/82. Native pytest passed 103/103 and Ruff passed. Full workspace build, lint and diff checks also pass. The Vercel preview requires SAML authentication. Site PR #2 is merged at `62b9701b8f30d6210c1634fb88d5096197568151`; the production landing and direct Workbench are live and the required routes/assets returned HTTP 200. Source PRs #1–#3 are pushed stacked drafts, and CI for foundation PR #1 passed. A Vercel CLI operation earlier used the wrong project/scope context; the temporary protection-bypass secret was revoked with 0 bypass entries remaining and no other Vercel setting changed. Physical GPU support and browser transformer inference remain outside the demonstrated product capability.

## Next action

The production landing and direct Workbench have been verified live through the site PR. The remaining release action is review/merge of the stacked Alter source draft PRs; the source worktree also retains unrelated pre-existing dirty changes that must stay isolated.
