# Alter integrated release report

Date: 2026-12-22 UTC

## Source release

Alter PR #20 merged as `af3e7f322196331e8edec21fdd15c3b5ba1e8c67` from exact
head `4bfd0c188cb78a7cf8457bc1e74f6e8443c7e826`. Both required GitHub Actions
jobs passed on run `51139845215`. The merged source tree matches tested commit
`81560d8dcf886bbff028585897108009ae912068`; its sole current count record is
[`test-counts.md`](test-counts.md).

The integration contains the runtime-aware browser Workbench, visible memory
estimate assumptions, metadata-only Tier 0 inspection, synthetic family-adapter
fixture parity, selection-aware research statistics, reproducible run receipts,
and current support boundaries. The full local matrix on the count-source tree
passed: five-workspace build without TypeScript/Vite warnings, JavaScript tests
149/149, native pytest 218/218, lint, Ruff check/format, and whitespace check.

## Static-site release

TaxCollector23/ranganbalaji PR #8 merged as
`17780faa38af0c96eebddfe63f174775ed1fbcc5`. The site bundle was built from the
same source tree recorded above. Its LLM guide retains model-family limitations
and qualifies the Research 001 Head 10 result as selected from 12 candidate
heads.

Local static-site verification passed:

- `npm run build --prefix web/landing`
- `node scripts/build-static.mjs`
- `npm run test:alter-copy`
- The browser command against the exact local static root:

  ```sh
  ALTER_SITE_BASE_URL=http://127.0.0.1:42736/alter-ai \
  ALTER_WORKBENCH_URL=http://127.0.0.1:42736/alter-ai/workbench \
  npm run test:browser -w @alter/web
  ```

  It passed 12 Landing/Workbench viewport cases at 320, 375, 768, 1024, 1280,
  and 1920px; no WCAG 2.0/2.1 A/AA violations, horizontal overflow, clipped
  controls, page errors, or external requests. It also checked the hidden file
  input, fixture action, runtime source labels, and browser probe status.

Both Vercel preview deployment checks passed, but the preview host returned its
`Login – Vercel` deployment-protection page instead of site content. Preview
HTTP 200 login pages were not counted as route passes. Production was checked
after merge:

| Route or request | Result |
| --- | --- |
| `/robots.txt` | HTTP 200; allows GPTBot, OAI-SearchBot, ChatGPT-User, and `*` |
| `/sitemap.xml` | HTTP 200; includes `/alter-ai/` |
| `/alter-ai/` | HTTP 200 |
| `/alter-ai/workbench/` | HTTP 200 |
| `/alter-ai/llms.txt` | HTTP 200; includes “selected from 12 candidate heads” |
| `/alter-ai/dense-safetensors-v1.md` | HTTP 200 |
| GPTBot, OAI-SearchBot, ChatGPT-User, Googlebot requests to `/robots.txt` | HTTP 200 each |

The production browser command was:

```sh
ALTER_SITE_BASE_URL=https://www.rangan.xyz/alter-ai \
ALTER_WORKBENCH_URL=https://www.rangan.xyz/alter-ai/workbench \
npm run test:browser -w @alter/web
```

The 12-case production Playwright/axe matrix passed with the same accessibility,
layout, and runtime boundaries as the local run. In headless Chromium, WebGPU
was unavailable and the fixed matmul/prefill probe did not run. This is not
physical-GPU evidence.

## Product boundaries and separate deployment work

Synthetic family fixture parity does not establish pretrained Llama, Mistral,
Qwen2, or GPT-NeoX/Pythia inference. CUDA, MLX, and physical-WebGPU performance
remain unverified; browser transformer execution and interventions are
unsupported. Estimate values are bounded admission guidance, not peak-memory
proofs. Research 001 remains conditional on its prompts and metric; Head 10 was
selected from 12 candidates without held-out prompt validation or
multiple-comparison correction.

Render MCP deployment and npm publication were not part of the static release.
The Render deployment remains disabled and unverified; npm packages remain
unpublished. These are separate release tracks and are not blockers for the
public static Workbench.

The root crawler decision and production evidence are recorded in
[`../browser/crawler-policy.md`](../browser/crawler-policy.md) and
[`../decisions/ADR-0002-public-crawler-access.md`](../decisions/ADR-0002-public-crawler-access.md).
