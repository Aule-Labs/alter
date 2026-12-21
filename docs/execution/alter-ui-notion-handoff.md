# Alter frontend redesign handoff

Updated: 2026-12-21

This is a copy-ready handoff for the existing Alter project page in the Rangan Balaji Notion workspace. The two-page PDF report is saved at `docs/execution/frontend-ui-run-summary.pdf`.

## Changes

- Replaced layered styling with warm paper, dark ink, and restrained orange; added shared type and spacing tokens, accessible focus and reduced-motion styles, a matrix mark, and favicon.
- Rebuilt the landing page with a responsive editorial layout, accurate local-first capability copy, and two authentic product states.
- Hid the native Workbench file input accessibly and opened it from labeled buttons; aligned the “YOU PROVIDE / ALTER SHOWS” rows; removed the unlabeled plus button; added the capability-gated “Try bundled dense fixture” action; regularized sidebar spacing.
- Added four responsive screenshots for local Dense tensor inspection and a separate deterministic fixture result. No third-party code or visual assets were copied.
- No backend calculation, shared contract, or model-loading behavior changed in the UI source PRs.

## Delegated agents

| Agent/workstream | Contribution |
| --- | --- |
| `foundation` | Shared UI tokens, brand mark/favicon, and build organization; source PR #1. |
| `landing` | Landing layout, capability copy, and product-state presentation; source PR #3. |
| `workbench_fix` | Requested Workbench input, empty-state, fixture CTA, and sidebar fixes; source PR #2. |
| `research_audit` | Reviewed unslop and unsloppify references; adapted product-specific guidance without copying code or assets. |
| `ui_review` | Independent UI/evidence review; surfaced screenshot and documentation gaps. |
| `independent_qa` | Responsive, accessibility, interaction, build, and test review. |
| `site_deployment` | Site integration and Vercel project/access diagnosis. |
| `deployment` | Deployment follow-through; root verified production after site PR merge. |
| `docs_closeout` | Updated execution record, engineering memo, and project status. |

These specialized roles were requested as GPT-6 Luna with max reasoning. Runtime does not expose each agent’s effective settings.

## Verification

- `npm run build` passed with no TypeScript or Vite warnings; `npm run lint` and `git diff --check` passed.
- With the supported temporary Python 3.12 environment first on `PATH`, `npm test` passed 82/82 (contracts/research 18, CLI 5, WebGPU 40, MCP 19); native pytest passed 103/103; Ruff passed.
- Local Playwright/Chromium checked landing and Workbench at 16 viewport widths (32 route/viewport combinations). There was no horizontal overflow, axe WCAG 2.1 A/AA finding, external request, or page error; all four images loaded.
- Production checks at 390px and 1440px passed those same checks. The deterministic fixture ran in software WebGPU: baseline 0.450785, modified 0.425557, delta −0.025227.
- Local preview: `http://127.0.0.1:4173/alter-ai/`.

## Deployment and remaining work

- Site PR [TaxCollector23/ranganbalaji #2](https://github.com/TaxCollector23/ranganbalaji/pull/2) merged on 2026-12-21 at `62b9701b8f30d6210c1634fb88d5096197568151`. Landing, direct Workbench, `llms.txt`, Dense guide, and four screenshot assets return HTTP 200 at [rangan.xyz/alter-ai](https://rangan.xyz/alter-ai/).
- Alter changes are pushed as stacked drafts: [#1 foundation](https://github.com/Aule-Labs/alter/pull/1), [#2 Workbench](https://github.com/Aule-Labs/alter/pull/2), and [#3 landing](https://github.com/Aule-Labs/alter/pull/3). PR #1 CI passed. Review/merge #1 → #2 → #3 remains. No direct push to Alter `main` was made.
- The shared checkout contains unrelated dirty files; they are outside these UI PRs. No further site push is needed.
- During deployment diagnosis, a Vercel CLI session targeted the wrong team/project. The temporary protection-bypass secret created in that route was revoked and verified to have zero entries; no other protection setting changed.

## Limitations

- The fixture result is from a software WebGPU adapter; it does not verify physical GPU support or pretrained-model behavior.
- The screenshot baseline was reconstructed from clean tracked HEAD, not captured from the original dirty worktree.
- With system Python 3.9, three CLI/MCP tests fail because existing interpreter selection can choose an unsupported Python. The supported Python 3.12 environment passes the reported matrix.
- Render deployment and npm publication remain deferred.

## Notion status

The first Notion update was blocked by the workspace free-block limit. After the user cleared the blocks, the retry returned `UNAUTHORIZED` with “This app connection requires reauthentication”; the Alter page was not changed. Reconnect the Notion app to the Rangan Balaji workspace, then add this handoff and attach the PDF to the existing Alter project page.
