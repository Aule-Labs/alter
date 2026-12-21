# Frontend redesign verification record

Date: 2026-12-21

## Build and source checks

| Command or check | Result |
| --- | --- |
| npm run build | Pass across the full Alter workspace; no TypeScript or Vite warnings. |
| npm run lint | Root lint passed. |
| git diff --check | Pass. |
| PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python npm test | Pass, 81 total: contracts/research 18, CLI 4, WebGPU 40, MCP 19. |
| PATH=/tmp/alter-py-env/bin:$PATH /tmp/alter-py-env/bin/python -m pytest -q tests/native | Pass, 98 tests. |
| PATH=/tmp/alter-py-env/bin:$PATH /tmp/alter-py-env/bin/ruff check packages/engine tests/native | Pass. |
| npm run build --prefix web/landing && node scripts/build-static.mjs | Site build passed in the separate TaxCollector23/ranganbalaji checkout. |
| npm run lint --prefix web/landing -- src | Pass for site source files. |
| npm run lint --prefix web/landing | Exit 0; emitted warnings from minified generated JavaScript under public/. |

The Python-backed commands used the temporary Python 3.12 environment at /tmp/alter-py-env. With system Python 3.9, interpreter selection caused three CLI/MCP test failures. Those failures are not counted as passes.

## Final landing changes

The landing changes are in Alter source PR #3, commit e647a37. The final polish removed all kickers, set the approved hero and workflow copy, kept one tensor-inspection figure with desktop/mobile variants, removed fixture screenshots from the landing bundle, retained Fig. 01, exposed the Research 001 SVG on mobile, added 24px total section-boundary spacing, and enabled tabular lining figures.

The remaining screenshot files are:

- apps/web/public/workbench-inspection-desktop.png
- apps/web/public/workbench-inspection-mobile.png

They show local Dense tensor inspection labeled as test data. They do not demonstrate pretrained-model behavior. The bundled Workbench fixture remains a separate evaluation action; its former landing screenshot files are not included in the bundle.

QA found that a font shorthand on .landing-research-result strong reset fontVariantNumeric to normal. The correction is commit 5e25c23 on Alter source PR #3; the source build and diff check passed, and site PR #4 deployed it. QA subsequently confirmed computed fontVariantNumeric as lining-nums tabular-nums at each of the four checked local and live widths.

## Browser evidence and baseline

The pre-final-polish local Chromium/Playwright matrix covered the landing and Workbench at 320, 360, 375, 390, 412, 650, 651, 768, 820, 900, 901, 1024, 1280, 1366, 1440, and 1920px (32 route/viewport combinations). All combinations had no horizontal overflow, axe-core violations, external requests, or page errors, and all four then-present screenshot images loaded. This is pre-polish evidence. After final polish and site PR #4 deployment, QA checked local and live landing/Workbench routes at 320, 390, 768, and 1440px. At each width, documentWidth equaled the viewport; there were no axe WCAG 2A/2AA/2.1A/2.1AA violations, page or console errors, external requests, or HTTP responses >=400. The final hero/workflow copy matched, there were zero kickers and one product figure, screenshots and the Research SVG decoded and were visible, and .landing-research-result strong computed fontVariantNumeric as lining-nums tabular-nums.

For the comparison baseline, a clean worktree of tracked HEAD a7a7f0f87b2fa444f39aad67ad80db0d3ab2294b was rendered on localhost:4174 with Chromium. Full-page landing and empty Workbench images are in /tmp/alter-ui-review/baseline/. The baseline landing at 390px had a 473px document width, and the empty Workbench showed an unlabeled plus control. This reconstructs tracked HEAD; no screenshot of the original dirty workspace was captured before editing.

## Route and deployment evidence

Local and live production HTTP checks returned 200 for the landing, both direct Workbench routes, llms.txt, the Dense guide, both inspection screenshot variants, and the Research 001 SVG. The checked live SVG is [name-preference-gpt2-layer0-zmuKgIec.svg](https://www.rangan.xyz/alter-ai/assets/name-preference-gpt2-layer0-zmuKgIec.svg), built from research/001-name-prediction/figures/name-preference-gpt2-layer0.svg. The removed workbench-fixture-desktop.png and workbench-fixture-mobile.png paths return HTTP 404. Production JavaScript contains the final hero/workflow copy and no fixture screenshot reference.

Site PR [TaxCollector23/ranganbalaji#3](https://github.com/TaxCollector23/ranganbalaji/pull/3) merged at a4c3a31b5c7cf4dc373e748222978f3d398fba21. The live landing is at [rangan.xyz/alter-ai](https://rangan.xyz/alter-ai/) and direct Workbench is at [rangan.xyz/alter-ai/workbench](https://rangan.xyz/alter-ai/workbench). Site PR [#4](https://github.com/TaxCollector23/ranganbalaji/pull/4), which publishes the CSS correction from source commit 5e25c23, merged at bc8242b. The post-deploy local/live four-width matrix passed as recorded above.

Alter source PRs [#1](https://github.com/Aule-Labs/alter/pull/1), [#2](https://github.com/Aule-Labs/alter/pull/2), [#3](https://github.com/Aule-Labs/alter/pull/3), and [#4](https://github.com/Aule-Labs/alter/pull/4) remain drafts. Foundation PR #1 CI passed. Source PR status and deployed site status are separate.

Earlier deployment diagnosis used a Vercel CLI session in the wrong project/scope context. A temporary protection-bypass secret was revoked and verified to have zero entries; no other Vercel protection setting changed. The preview remains SAML-protected.

## Support limits

The latest CSS correction is deployed through site PR #4 and QA confirmed the computed style at four widths. The reconstructed baseline is not the original dirty-worktree state. The landing screenshot is inspection test data. No physical GPU or pretrained browser inference verification is claimed.
