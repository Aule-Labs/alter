# Current blocker status

Updated 2026-12-22 after the integrated source and website releases. This file separates release state from capabilities that remain deliberately unsupported or unevidenced.

## Closed release gates

- **Alter source:** PR #20 merged to `main` as `af3e7f322196331e8edec21fdd15c3b5ba1e8c67`, from exact head `4bfd0c188cb78a7cf8457bc1e74f6e8443c7e826`. Both required CI jobs passed on run `51139845215`. The merged tree matches the local test-count source at `81560d8dcf886bbff028585897108009ae912068`; see [`docs/dev/test-counts.md`](../dev/test-counts.md).
- **Static site:** TaxCollector23/ranganbalaji PR #8 merged as `17780faa38af0c96eebddfe63f174775ed1fbcc5`. It publishes the matching Workbench bundle and states that Head 10 was selected from 12 candidate heads.
- **Local site verification:** `npm run build --prefix web/landing`, `node scripts/build-static.mjs`, and `npm run test:alter-copy` passed. The generated static root served the Alter landing, Workbench, LLM guide, Dense format guide, root `robots.txt`, and sitemap with HTTP 200. The 12-case Playwright/axe matrix passed against this exact static output.
- **Production verification:** After merge, `/robots.txt`, `/sitemap.xml`, `/alter-ai/`, `/alter-ai/workbench/`, `/alter-ai/llms.txt`, and `/alter-ai/dense-safetensors-v1.md` returned HTTP 200. GPTBot, OAI-SearchBot, ChatGPT-User, and Googlebot requests to `/robots.txt` returned HTTP 200. The sitemap includes `/alter-ai/`. The production Playwright/axe matrix passed 12 Landing/Workbench viewport cases with no WCAG A/AA violations, overflow, clipped controls, page errors, or external requests.
- **Canonical evidence:** Current integrated test counts and commands have one source at [`docs/dev/test-counts.md`](../dev/test-counts.md); source and production release details are in [`docs/dev/run-report.md`](../dev/run-report.md).

## Preview access limitation

Both Vercel preview deployment checks passed, but direct requests to the preview URLs returned Vercel's deployment-protection login HTML, including for `/robots.txt` and `/alter-ai/llms.txt`. Those HTTP 200 login pages were not counted as successful route checks. The exact local static build and production deployment passed equivalent route and browser checks. Preview authentication remains a hosting-access limitation; it does not block the released public production site.

## Separate work that is not part of this static-site release

- The Render MCP service remains undeployed. `render.yaml` keeps automatic deployment disabled, and no configured production service or API key was used. Do not place secrets in the repository or Notion.
- npm packages remain unpublished.
- Pretrained Llama, Mistral, Qwen2, and GPT-NeoX/Pythia execution, CUDA/MLX parity, physical-WebGPU inference/performance, and browser transformer interventions remain unsupported or unverified. Family-adapter results are synthetic fixture parity only; the evidence-backed execution boundaries are native GPT-2 CPU and browser Dense v1.
- Browser adapter limits are per-resource constraints, not total free VRAM. Memory estimates guide admission and are not peak-memory guarantees.
- Research 001 is exploratory. Head 10 is selected from the same 12-candidate set; no multiple-comparison correction or held-out prompt validation is claimed.

There is no remaining source or static-site deployment blocker for the merged release.
