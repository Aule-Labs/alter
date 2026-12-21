# Alter capability status

This source-oriented snapshot reflects the frontend redesign and LLM guide integrated through the final Alter source PR #6. The static site is published from the separate TaxCollector23/ranganbalaji repository.

| Status | Capabilities |
| --- | --- |
| Fully implemented within stated limits | Safetensors metadata inspection and bounded tensor statistics; native GPT-2-compatible local inference for documented metrics/interventions; bounded component scans; activation capture/patching; dataset experiments and artifacts; browser inspection; browser Dense v1 execution; MCP session/job orchestration; SDK artifact validation. |
| Partially implemented | Architecture recognition vs execution; native GPT-2 backend has explicit hooks, but only one family; WebGPU is a narrow Dense graph; CLI/MCP/SDK do not yet offer a complete end-to-end behavioral debugging product; persistence is file/localStorage or in-memory, not durable. |
| Experimental/research | Name-preference attention scan and related research artifacts under research/001-name-prediction/; results are conditional and have documented controls/limitations. |
| Planned | Hierarchical behavioral debugging; held-out intervention evaluation; broad checkpoint analysis/restoration; performance benchmark suite; extensible architecture adapters; durable, resumable experiment orchestration; public high-level SDK. |
| Unsupported/unverified | Native Llama/Qwen/GPT-NeoX inference; native quantized execution; CUDA parity/performance claims; browser transformer inference; physical GPU WebGPU execution, parity, or performance (the browser fixture was verified only with a software adapter); large-model memory mapping/streaming beyond current bounded inspection; checkpoint modification/export as a completed transaction workflow. |

## Evidence and discrepancies

- packages/engine/src/alter_engine/adapters.py advertises native execution only for GPT-2; GPT-NeoX/Pythia and Llama are inspection-only.
- packages/webgpu/src/dense-safetensors.ts implements only the explicit Dense v1 config; worker protocol tests do not imply general model support.
- The current root verification passed 83/83 JavaScript tests (contracts/research 18, CLI 4, WebGPU 40, web guide 2, MCP 19), native pytest 98/98, and the full workspace build. The supported Python 3.12 test commands are recorded in [execution status](execution/STATUS.md).
- Stacked source PRs [#1](https://github.com/Aule-Labs/alter/pull/1)–[#5](https://github.com/Aule-Labs/alter/pull/5) are merged into their dependency branches. Final integration PR [#6](https://github.com/Aule-Labs/alter/pull/6) brings the complete stack into `main`. Site PRs [#5](https://github.com/TaxCollector23/ranganbalaji/pull/5) and [#6](https://github.com/TaxCollector23/ranganbalaji/pull/6) are merged and deployed.

## Frontend redesign status

- The landing page, Workbench presentation, shared visual tokens, and Alter matrix mark are implemented in apps/web/. The design direction and token roles are in [the frontend design system](frontend/design-system.md).
- Workbench file inputs use the accessible visually-hidden pattern; empty-state values align with their labels; the unlabeled plus control is removed; and the one-click deterministic fixture action remains available.
- Final landing polish removed all kickers, set the approved hero and workflow copy, retained one tensor-inspection figure with desktop and mobile variants, retained Fig. 01, and made the Research 001 SVG visible on mobile. Fixture screenshot files were removed from the landing bundle. Section boundaries gained 24px total spacing and numeric displays use tabular lining figures.
- The landing screenshot variants are apps/web/public/workbench-inspection-desktop.png and apps/web/public/workbench-inspection-mobile.png. They show local Dense tensor inspection and are test data, not pretrained-model evidence.
- The earlier 16-width Chromium/Playwright matrix covered both routes (32 route/viewport combinations) before final landing polish. It found no horizontal overflow, axe-core violations, external requests, or page errors; all four then-present screenshot images loaded. After polish and deployment, QA checked both local and live routes at 320, 390, 768, and 1440px. At each width, documentWidth equaled the viewport; there were no axe WCAG 2A/2AA/2.1A/2.1AA violations, page or console errors, external requests, or HTTP responses >=400. Hero/workflow copy matched, kicker count was 0, the product figure count was 1, screenshots and the Research SVG decoded and were visible, and .landing-research-result strong computed fontVariantNumeric as lining-nums tabular-nums.
- Root verification passed npm run build without TypeScript or Vite warnings and git diff --check. With /tmp/alter-py-env/bin first on PATH, npm test passed 83/83 and native pytest passed 98/98. The final integration PR contains the latest results.
- Local and live production HTTP checks returned 200 for /alter-ai/, /alter-ai/workbench, /alter-ai/workbench/, /alter-ai/llms.txt, /alter-ai/dense-safetensors-v1.md, both workbench-inspection image variants, and the Research 001 SVG. The checked live SVG is https://www.rangan.xyz/alter-ai/assets/name-preference-gpt2-layer0-zmuKgIec.svg. The removed workbench-fixture-desktop.png and workbench-fixture-mobile.png paths return 404. Production JavaScript contains the final hero/workflow copy and no fixture screenshot reference.
- Site PR [TaxCollector23/ranganbalaji#3](https://github.com/TaxCollector23/ranganbalaji/pull/3) merged at a4c3a31b5c7cf4dc373e748222978f3d398fba21. The CSS correction shipped in separate site PR [#4](https://github.com/TaxCollector23/ranganbalaji/pull/4), merged at bc8242b. The post-deploy four-width local/live review confirmed expected routes/assets and the computed numeric style described above.
- The site root `robots.txt` and the generated Alter guide/footer are live from merged site PRs #5 and #6. Direct requests from GPTBot, OAI-SearchBot, and ChatGPT-User returned HTTP 200; the connected search tool still refuses to open the domain.

The reconstructed screenshot baseline uses a clean worktree at tracked HEAD a7a7f0f87b2fa444f39aad67ad80db0d3ab2294b; it is not a capture of the original dirty workspace before redesign. System Python 3.9 routing caused three CLI/MCP test failures; the supported Python 3.12 environment passed the recorded matrix. Physical GPU behavior and pretrained browser inference remain unverified. Earlier deployment diagnosis used a Vercel CLI session in the wrong project/scope context; the temporary protection-bypass secret was revoked and verified to have zero entries, with no other Vercel setting changed.

## Update rule

For each change, update this table only with evidence: implementation path, test command, result, support boundary, and relevant limitations. Use UNSUPPORTED until the path actually works; use NOT VERIFIED where code exists without required evidence.
