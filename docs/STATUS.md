# Alter capability status

## Active local implementation — Weight Diff and Conflict Radar

The CPU-native CLI and browser Workbench compare selected Safetensors tensor
ranges with versioned reports. Diff compares a base and target; Radar compares
two candidate deltas against one base. Both report weight geometry and explicit
limits. Neither runs models or evaluates behavior. Canonical family-name
mapping categorizes tensors; it does not add inference support. Browser
comparisons do not emit head slices, though the UI can load a native JSON report.

Local build and tests passed on code/test tree
`927526ccfcfd65dd5346052605712e6009b516ba`: 167 JavaScript tests and 279 native
tests. Build, lint, Ruff check, wheel build, package dry-run, 12 Playwright/axe
route-width cases, and a loaded-fixture 375 px check passed. Exact counts and
commands are in [`docs/dev/test-counts.md`](dev/test-counts.md). Headless after
screenshots at 1280 px and 375 px were visually inspected for both routes. The
Workbench table scrolls within the viewport at 375 px without page overflow.
Runtime device probes were skipped; there is no physical-GPU or dark-mode claim.
The implementation report and safety boundaries are in
[`docs/dev/weight-diff-radar-report.md`](dev/weight-diff-radar-report.md).

The full Ruff format check reports 28 files that would be reformatted and 14
already formatted. The seven touched Python engine/test files pass the scoped
format check. `packages/engine/src/alter_engine/cli.py` and
`docs/tools/generate_full_summary_pdf.py` remain in their pre-existing
unformatted style from `origin/main`; they were not reformatted to avoid
unrelated churn. Cross-engine canonical-name mapping has regression coverage
for the tested aliases. Native `--heads` emits slices only when every compared
source has the same complete query-head, KV-head, and head-dimension tuple;
otherwise it omits slices with a structured warning and retains ordinary
metrics.

At this snapshot, source PR, exact pushed-head CI, merge, static-site copy, and
deployment remain pending. The code/test SHA above was locally verified; the
current closeout documentation and LLM guide edits are uncommitted and need to
be included in the source PR. After merge, build the bundle from source `main`,
prepare the separate static-site PR, and run local plus production route and
accessibility checks. ADR-0003 remains proposed until those release steps are
complete.

## Latest integrated release — 2026-12-22

The runtime-aware Workbench source merged through PR #20 at
`af3e7f322196331e8edec21fdd15c3b5ba1e8c67`; both exact-head CI jobs passed on
run `51139845215`. The corresponding static-site release merged through
TaxCollector23/ranganbalaji PR #8 at
`17780faa38af0c96eebddfe63f174775ed1fbcc5`. Production routes, root crawler
policy, sitemap, LLM guide, and the Landing/Workbench Playwright/axe matrix
passed after deployment. Exact details are in
[`docs/dev/run-report.md`](dev/run-report.md), with the single canonical local
test-count source in [`docs/dev/test-counts.md`](dev/test-counts.md).

The Vercel preview deployments are protected and returned a Vercel login page
to direct checks. The exact static bundle passed local route and browser checks;
production passed equivalent post-deploy checks. No preview response was
reported as a successful site route.

This source-oriented snapshot covers the frontend/LLM guide, Tier 0 metadata and native fixture adapters, runtime verdict, selection-aware statistics, and run receipts integrated through source PR #20. The public site is published from the separate TaxCollector23/ranganbalaji repository.

| Status | Capabilities |
| --- | --- |
| Fully implemented within stated limits | Versioned ModelSpec/canonical hook contracts; Tier 0 config and Safetensors metadata reports from local files or explicit HTTP Range requests without tensor-payload reads; native GPT-2-compatible local inference for documented metrics/interventions; bounded component scans; activation capture/patching; dataset experiments and artifacts; browser inspection; browser Dense v1 execution; MCP session/job orchestration; SDK artifact validation. |
| Partially implemented | Native GPT-2 execution plus deterministic canonical loader/hook fixture parity for Llama, Mistral, Qwen2, and GPT-NeoX/Pythia; those four families do not support native experiments or pretrained inference. WebGPU is a narrow Dense graph; CLI/MCP/SDK do not yet offer a complete end-to-end behavioral debugging product; persistence is file/localStorage or in-memory, not durable. |
| Experimental/research | Name-preference attention scan and related research artifacts under research/001-name-prediction/; results are conditional and have documented controls/limitations. |
| Planned | Pretrained Llama/Mistral/Qwen2/GPT-NeoX/Pythia execution; hierarchical behavioral debugging; held-out intervention evaluation; broad checkpoint analysis/restoration; measured performance benchmark suite; durable, resumable experiment orchestration; public high-level SDK. |
| Unsupported/not exercised | Pretrained native Llama/Mistral/Qwen2/GPT-NeoX/Pythia inference and interventions; native quantized execution; CUDA parity/performance claims; browser transformer inference; physical GPU WebGPU execution, parity, or performance (browser fixture tests used only a software adapter); large-model memory mapping/streaming beyond current bounded inspection; checkpoint modification/export as a completed transaction workflow. |

## Evidence and discrepancies

- Current integrated verification is recorded in [`docs/dev/test-counts.md`](dev/test-counts.md) and [`docs/dev/run-report.md`](dev/run-report.md). At source commit `81560d8dcf886bbff028585897108009ae912068`, the five-workspace build passed without TypeScript/Vite warnings; JavaScript tests passed 149/149, native pytest 218/218, lint and Ruff passed, and 12 local browser route/viewport cases passed Playwright/axe. Headless Chromium reported WebGPU and its fixed probe unavailable, so there is no physical-GPU claim.

- `packages/engine/src/alter_engine/adapters.py` advertises runtime execution only for GPT-2. `family_adapters.py` has deterministic fixture-parity loaders for Llama, Mistral, Qwen2, and GPT-NeoX/Pythia; these are not pretrained inference adapters.
- packages/webgpu/src/dense-safetensors.ts implements only the explicit Dense v1 config; worker protocol tests do not imply general model support.
- `packages/shared/src/runtime-limits.v1.json` sets shared v1 bounds for per-header bytes, aggregate header bytes, config JSON bytes, JSON control requests, operation duration, and backend-specific model metadata caps (browser 64 shards/100,000 tensors; native 128/50,000). Browser and native metadata readers derive their parser caps from this contract and accept stricter per-call limits.
- The native JSON-lines runner consumes the shared header/config/request/deadline values; its serialized request cap is 256 KiB. Browser structured-clone Blob and typed-array messages have no equivalent serialized-request cap. Native family loaders preflight config dimensions and estimated memory before Transformers model allocation, but this admission estimate is not a peak-memory guarantee.
- The model report's Safetensors hashes cover each 8-byte prefix and JSON header, not the tensor payload. Unknown `model_type` values remain inspectable with `familyId: "unknown"` and `supportStatus: "not-yet-supported"`.
- Canonical `embed` marks the embedding stream at the input to the first transformer layer; positional information may be combined with token embeddings or encoded in attention. The reader's default native remote path is killable at the outer operation deadline, while injected openers have cooperative in-process deadline checks. Browser Fetch can deliver one oversized chunk before JavaScript observes and cancels it; the reader bounds retained bytes but cannot preempt that allocation.
- PR #11 merged at `b31b9c465d3d404702565b43c45d47245ebbac06`. Its final pushed head `62addc0c6c3b7a7535a31d3a001ba9d302dad5f8` passed GitHub CI run 51124383162; local verification at implementation commit `aa7c3da` passed all five workspace builds, JavaScript tests 135/135, native pytest 144/144, Ruff, and diff check. `npm run lint` exited 0 with one existing unused-import warning in `tests/browser/device-benchmark.test.ts`. Exact evidence is in the [model IR memo](memos/2026-12-21-model-ir-metadata.md).
- PR #9 merged after rebase onto #11; its exact-head CI run 51127354079 passed, and local native pytest passed 184/184, including 24 fixture-parity cases. PRs #14 and #16 document the adapter and public support boundaries; PRs #18 and #19 add research statistics and reproducible receipts. Their exact evidence and current limitations are recorded in the run report.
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

The reconstructed screenshot baseline uses a clean worktree at tracked HEAD a7a7f0f87b2fa444f39aad67ad80db0d3ab2294b; it is not a capture of the original dirty workspace before redesign. System Python 3.9 routing caused three CLI/MCP test failures; the supported Python 3.12 environment passed the recorded matrix. Physical GPU behavior and pretrained browser inference have not been exercised. Earlier deployment diagnosis used a Vercel CLI session in the wrong project/scope context; the temporary protection-bypass secret was revoked and checked as absent, with no other Vercel setting changed.

## Update rule

For each change, update this table only with evidence: implementation path, test command, result, support boundary, and relevant limitations. Use UNSUPPORTED until the path actually works; use NOT ESTABLISHED where code exists without required evidence.

## Capability explanation UI — 2026-12-22

On branch `feat/workbench-deslop` at base `292f6dfd5d5ce72b63804f15c1b20b4c8274d589` (uncommitted), Landing now directs users to three concrete questions: file contents, whether a supported intervention changes a GPT-2 result, and whether a model fits the narrow browser Dense path. It says tensor statistics do not explain behavior and hosted model APIs are not connected. Workbench describes four paths: local Safetensors inspection, bounded Dense v1 browser execution, native local GPT-2 experiments, and unsupported browser Transformer/hosted API inference. `docs/browser/workbench.md` and generated `apps/web/llms-content.md` carry the same boundaries. No inference, estimator, probe, or verdict behavior changed.

The full workspace suite `env PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python npm test` passed 149/149 before the last presentation-only CSS/copy edits (33 contracts/research, 5 CLI, 89 WebGPU, 3 web guide, 19 MCP). On the final source content, `npm run build` passed across shared, SDK, WebGPU, web, and MCP with no TypeScript/Vite warnings; `npm run lint` passed with no warnings; `ALTER_SKIP_RUNTIME_PROBE=1 npm run test:browser -w @alter/web` passed 12/12 Landing/Workbench cases at 320, 375, 768, 1024, 1280, and 1920 px with zero WCAG 2.0/2.1 A/AA violations, overflow, clipped controls, or page errors; and `npm test -w @alter/web` passed 3/3. Both Workbench file inputs were visually hidden in a separate Playwright assertion. The 2× landing image sources loaded at DPR 2. Exact-head GitHub CI run `51173153740` passed JavaScript/build and native engine jobs. No model, fixture action, or benchmark ran. After screenshots are in `/Users/rangan/AIOS/alter/screenshots/after/`.

Draft PR [#23](https://github.com/Aule-Labs/alter/pull/23) is open on branch `feat/workbench-deslop` at `75fd357b6d3b349f2a169fd518b5b6c03017b905`. Exact-head GitHub CI run `51173929478` passed both the JavaScript/build and native engine jobs. The PR remains draft-only; no merge or deployment occurred. The original checkout was not modified.
