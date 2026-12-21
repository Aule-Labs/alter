# 2026-12-21 — Frontend identity and Workbench redesign

## Scope and why

Rework the landing page and browser Workbench as one research instrument, with a recognizable Alter identity and clear browser support boundaries. No backend calculation, shared contract, or model-loading behavior changed in this UI work.

## Changes

- Replaced layered styling with semantic paper, ink, and signal-orange tokens, shared type/spacing/radius roles, accessible focus styling, reduced-motion handling, a React matrix mark, and favicon metadata.
- Rebuilt the landing page with local-first information, clear capability limits, and a focused research-workbench presentation.
- Fixed Workbench file-input visibility and activation, empty-state key/value alignment, the unlabeled plus control, sidebar spacing, and the deterministic fixture action.
- Final landing polish removed all kickers, set the approved hero and workflow copy, kept one tensor-inspection figure with desktop/mobile variants, removed fixture screenshot files from the landing bundle, retained Fig. 01, exposed the Research 001 SVG on mobile, added 24px total section-boundary spacing, and enabled tabular lining figures.
- Adapted product-specific guidance from the reviewed unslop and unsloppify material; no third-party code or artwork was copied.

## Verification

- Root npm run build passed without TypeScript or Vite warnings; root npm run lint and git diff --check passed.
- With /tmp/alter-py-env/bin first on PATH and ALTER_PYTHON=/tmp/alter-py-env/bin/python, npm test passed 81/81: contracts/research 18, CLI 4, WebGPU 40, MCP 19. Native pytest passed 98/98; Ruff passed in the same Python 3.12 environment.
- The separate site build passed. Site source lint npm run lint --prefix web/landing -- src passed. Unscoped site lint exited 0 with warnings from minified generated JavaScript in public/.
- The 16-width Chromium/Playwright matrix passed before final landing polish and is recorded as pre-polish. After site PR #4 deployed CSS correction 5e25c23, QA checked local and live landing/Workbench routes at 320, 390, 768, and 1440px. At each width, documentWidth equaled the viewport; there were no axe WCAG 2A/2AA/2.1A/2.1AA violations, page/console errors, external requests, or HTTP responses >=400. Hero/workflow copy matched, kicker count was 0, product figure count was 1, screenshots and the Research SVG decoded and were visible, and .landing-research-result strong computed fontVariantNumeric as lining-nums tabular-nums.
- The reconstructed baseline came from a clean tracked-HEAD worktree at a7a7f0f87b2fa444f39aad67ad80db0d3ab2294b; it is not a capture of the original dirty workspace.

## Deployment and release state

- Alter source PR #3 contains final landing polish at e647a37 and its later CSS correction at 5e25c23. Alter source PRs #1-#4 remain drafts; foundation PR #1 CI passed.
- In the separate site repository, PR #3 merged at a4c3a31b5c7cf4dc373e748222978f3d398fba21. The [production landing](https://rangan.xyz/alter-ai/) and direct [Workbench](https://rangan.xyz/alter-ai/workbench) are live. Current route checks returned HTTP 200 for the landing, both Workbench routes, llms.txt, Dense guide, the two inspection images, and Research 001 SVG. The removed fixture screenshot paths return 404; production JavaScript has the final hero/workflow copy and no fixture screenshot reference.
- Site PR [#4](https://github.com/TaxCollector23/ranganbalaji/pull/4) merged at bc8242b and deployed the CSS correction from source commit 5e25c23. Live HTTP route/asset checks and the four-width local/live browser matrix passed, including the selector's lining-nums tabular-nums computed style.
- Earlier deployment diagnosis used a Vercel CLI session in the wrong project/scope. The temporary protection-bypass secret was revoked with zero bypass entries remaining; no other Vercel setting changed.

## Limits and next action

The inspected tensor screenshot is test data, not a pretrained result. The Workbench fixture was verified only through a software WebGPU adapter; physical GPU support and pretrained browser inference remain unverified. System Python 3.9 routing caused three CLI/MCP test failures; the supported Python 3.12 environment passed. The Notion page in Rangan Balaji's Space is updated and the previous PDF is attached. The coordinator will replace it with the final PDF after preparation and can add the post-fix QA result when confirmed.
