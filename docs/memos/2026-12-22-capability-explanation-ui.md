# Capability explanation UI memo

Date: 2026-12-22 UTC
Branch: `feat/workbench-deslop`
Base: `292f6dfd5d5ce72b63804f15c1b20b4c8274d589` (`origin/main`)
Current head: `75fd357b6d3b349f2a169fd518b5b6c03017b905`
Source state: committed and pushed; draft PR [#23](https://github.com/Aule-Labs/alter/pull/23); no deployment.

## Change and reason

The UI now explains what Alter does in terms of user questions. Landing separates local file inspection from behavior testing and from the narrow browser execution path. It says directly that tensor statistics do not tell the user how a model behaves and that hosted model API inference is not connected. Workbench lists local Safetensors inspection, Dense v1 browser execution, local GPT-2 CLI experiments, and unsupported browser Transformer/API inference. The guide and generated `llms.txt` repeat those same boundaries.

This copy responds to the product problem that inspecting or reconstructing weights is not useful by itself. The interface points users who have a behavior question to a prompt-specific native GPT-2 experiment. It does not add model-family support or a general behavioral-debugging product.

Earlier presentation edits in the same branch also remove the visible native file-input chrome, retain the single labeled file-picker action and fixture action, keep the empty-state input/output list, remove decorative landing kickers, and use the 2× landing screenshot variants. The fixtures and execution behavior were not changed.

## Verification

- `npm run build` — passed for shared, SDK, WebGPU, web, and MCP. TypeScript and Vite emitted no warnings.
- `npm run lint` — passed; no warnings.
- `env PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python npm test` — 149/149 passed before the final CSS/copy-only edits: contracts/research 33/33, native CLI 5/5, WebGPU 89/89, web guide 3/3, MCP 19/19.
- `ALTER_SKIP_RUNTIME_PROBE=1 npm run test:browser -w @alter/web` — 12/12 route/viewport cases passed across Landing and Workbench at 320, 375, 768, 1024, 1280, and 1920 px. WCAG 2.0/2.1 A/AA had zero violations; no horizontal overflow, clipped controls, or page errors. This skips the fixed GPU probe. A separate Playwright assertion checked both hidden Workbench file inputs. DPR 2 selected the desktop/mobile 2× landing image sources.
- `npm test -w @alter/web` after adding the safe probe skip — 3/3 passed.
- Exact-head PR CI run `51173929478` — JavaScript/build and native engine jobs both passed.
- Screenshots: `/Users/rangan/AIOS/alter/screenshots/after/landing-375.png`, `landing-1280.png`, `workbench-375.png`, and `workbench-1280.png`. Desktop and mobile captures were visually inspected.
- `git diff --check` — passed.

No model, bundled fixture action, or benchmark was run. The browser script now supports `ALTER_SKIP_RUNTIME_PROBE=1`, so the full layout/accessibility matrix can run without the fixed WebGPU probe. One initial build caught two missing closing `div` tags in `Landing.tsx`; fixed before the passing build. One initial browser harness assertion assumed a single file input; it was corrected to inspect both actual hidden inputs and the complete matrix then passed.

## Limitations and next action

The draft PR is not merged or deployed. The last available Limitcheck snapshot was checked at 19:54 UTC and showed 63% remaining in the tightest (weekly) window; it is stale, and a fresh provider snapshot was unavailable. Keep the PR draft-only. Non-GPT-2 pretrained inference and browser Transformer inference remain unsupported.
