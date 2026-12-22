# Alter integration and release run report

Date: 2026-12-22 UTC

Integration tree reviewed: `5dbe62f0906016c93e4828acaaaa466b8500c57d` on
`codex/alter-product-rebased`.

## Integrated source

The branch includes the current source mainline plus the runtime-aware browser
Workbench, visible estimator assumptions, the full memory verdict, public
crawler-policy documentation, and current support boundaries. Earlier source
PRs #9, #11, #14, #16, #18, and #19 are merged. The integrated product branch
still needs its own source PR and exact-head CI before it can be called
released.

The implementation supports Tier 0 local/explicit-URL metadata inspection,
native GPT-2 local experiments, deterministic family-adapter fixture parity,
and the documented browser Dense v1 path. Synthetic parity for Llama, Mistral,
Qwen2, and GPT-NeoX/Pythia does not mean pretrained inference or interventions
are supported. Runtime verdicts display their estimate assumptions; WebGPU
adapter limits are not presented as total free memory.

## Verification

The canonical local matrix is in [`test-counts.md`](test-counts.md): 149/149
JavaScript tests, 218/218 native tests, five-workspace build, lint, Ruff, and
12 local Playwright/axe cases all passed on the exact source tree above. The
headless browser had no WebGPU adapter, so no physical-device result is claimed.
Research 001 reports a 96-example, 192-cell scan. Its Head 10 pooled task result
was selected from 12 candidate heads, with no multiple-comparison correction
or held-out prompt validation.

## Release sequence and current state

1. Open the integrated source release PR from `codex/alter-product-rebased`.
2. Wait for all checks on its exact head; merge through GitHub when green.
3. Rebuild the web app from merged source `main` and refresh the static-site
   worktree with those assets and the Head 10 candidate-count qualifier.
4. Open the static-site PR and verify the Vercel preview: Landing, Workbench,
   `llms.txt`, `robots.txt`, sitemap, route status, and Playwright/axe.
5. Merge the site PR and repeat the route, crawler, and browser checks against
   production.

Source PR #20 is open at `6da7c6735874100140cc32cec1c2ae4c7894f96c`; both
required CI jobs passed on exact-head run `51137572958`. It still needs the
current docs-only follow-up check and merge. The static-site correction remains
on its local branch; no new preview or production deploy has yet been verified.
Its bundle matches the source Workbench build, the copy-boundary script passed,
and its local static build/browser/route checks passed. The existing public
crawler policy is live. Vercel's normal GitHub integration is the deployment
path; direct Vercel CLI deployment is not used because its authenticated
account does not own the connected project.

The Render MCP service is a separate deployment. `render.yaml` keeps automatic
deployment disabled, and this run has not verified a Render service or
configured production API key. npm packages remain unpublished. Neither is
required for the static website release.

## Boundaries that remain after the release

- Closed/API-only model adapters and cloud inference are not implemented.
- Pretrained Llama, Mistral, Qwen2, and GPT-NeoX/Pythia execution is unsupported;
  their adapter evidence is synthetic fixture parity only.
- CUDA, MLX, and physical-WebGPU inference/performance have not been verified.
- Browser transformer inference and interventions are unsupported.
- Estimate values are bounded admission guidance, not peak-memory guarantees;
  browser `adapter.limits` are per-resource constraints, not total free VRAM.
- Research effects are conditional on the supplied prompts, metric, and
  interventions. Head 10 was selected from the same 12-candidate set.
