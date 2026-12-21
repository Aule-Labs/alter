# Alter frontend redesign handoff

Updated: 2026-12-21

This is the copy-ready local handoff for the existing Alter project page in the Rangan Balaji's Space Notion workspace. The final two-page PDF summary is docs/execution/frontend-ui-run-summary.pdf.

## Final UI state

- The landing uses the final approved hero and workflow copy with all kicker labels removed.
- One tensor-inspection figure remains with desktop and mobile variants. It is labeled as local inspection test data. Fixture screenshot files were removed from the landing bundle; the Workbench fixture action remains separate.
- Fig. 01 remains, and the Research 001 SVG is visible on mobile.
- Section-boundary spacing increased by 24px total. Numeric displays use tabular lining figures.
- Workbench file inputs are accessibly hidden and opened through labeled actions; empty-state labels and values align; the unlabeled plus control is removed; sidebar spacing is regularized.
- No third-party code or artwork was copied. No backend calculation, shared contract, or model-loading behavior changed in the UI work.

## Verification

- Root npm run build passed without TypeScript or Vite warnings. Root npm run lint and git diff --check passed.
- With /tmp/alter-py-env/bin first on PATH and ALTER_PYTHON=/tmp/alter-py-env/bin/python, the JavaScript suite passed 81/81 (contracts/research 18, CLI 4, WebGPU 40, MCP 19). Native pytest passed 98/98; Ruff passed in the same Python 3.12 environment.
- The separate site build passed. Site source lint npm run lint --prefix web/landing -- src passed; unscoped site lint exited 0 with warnings from minified generated JavaScript in public/.
- Local and live route checks returned HTTP 200 for the landing, both direct Workbench routes, llms.txt, the Dense guide, desktop/mobile inspection screenshots, and the Research 001 SVG. The old fixture screenshot paths return 404.
- The 16-width Chromium/Playwright matrix passed before final landing polish. After site PR #4 deployed the CSS correction, QA checked local and live landing/Workbench routes at 320, 390, 768, and 1440px. At each width, documentWidth equaled the viewport; there were no axe WCAG 2A/2AA/2.1A/2.1AA violations, page/console errors, external requests, or HTTP responses >=400. Hero/workflow copy matched, kicker count was 0, product figure count was 1, screenshots and Research SVG decoded and were visible, and .landing-research-result strong computed fontVariantNumeric as lining-nums tabular-nums.

## Source PRs and production site

- Alter source PRs [#1](https://github.com/Aule-Labs/alter/pull/1), [#2](https://github.com/Aule-Labs/alter/pull/2), [#3](https://github.com/Aule-Labs/alter/pull/3), and [#4](https://github.com/Aule-Labs/alter/pull/4) remain drafts. PR #3 contains polish commit e647a37 and CSS correction 5e25c23; foundation PR #1 CI passed.
- Separate site PR [#3](https://github.com/TaxCollector23/ranganbalaji/pull/3) merged at a4c3a31b5c7cf4dc373e748222978f3d398fba21. The [landing](https://rangan.xyz/alter-ai/) and direct [Workbench](https://rangan.xyz/alter-ai/workbench) are live.
- Site PR [#4](https://github.com/TaxCollector23/ranganbalaji/pull/4) merged at bc8242b and deployed the CSS correction. Live HTTP route/asset checks and the four-width local/live matrix passed, including the selector's lining-nums tabular-nums computed style.
- Earlier deployment diagnosis used a Vercel CLI session in the wrong project/scope. The temporary protection-bypass secret was revoked and verified to have zero entries; no other Vercel protection setting changed.

## Limitations and Notion status

- The tensor screenshot is inspection test data, not pretrained-model evidence. Physical GPU support and pretrained browser inference are unverified. The tracked-HEAD screenshot baseline was reconstructed from a clean worktree, not captured from the original dirty workspace.
- System Python 3.9 routing caused three CLI/MCP test failures; the supported Python 3.12 environment passed the recorded verification.
- The user reconnected Notion. The existing Alter page in Rangan Balaji's Space is updated and the previous PDF is attached. The coordinator will replace that attachment with this final PDF after it is ready.
