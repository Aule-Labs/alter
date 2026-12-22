# Integrated blocker closeout

Date: 2026-12-22 UTC

## Result

Source PR #20 and static-site PR #8 are merged and deployed. The source merged
at `af3e7f322196331e8edec21fdd15c3b5ba1e8c67`; both exact-head checks passed on
run `51139845215`. The site merged at `17780faa38af0c96eebddfe63f174775ed1fbcc5`.
The original dirty checkout was left untouched.

The browser guide says Head 10 was selected from 12 candidate heads and keeps
family support bounded to synthetic fixture parity for non-GPT-2 families.
Production robots, sitemap, landing, Workbench, guide, and Dense format routes
returned HTTP 200. GPTBot, OAI-SearchBot, ChatGPT-User, and Googlebot received
HTTP 200 for `robots.txt`. Production Playwright/axe passed all 12 Landing and
Workbench viewport cases.

## Verification and outcomes

The single canonical test-count record is
[`docs/dev/test-counts.md`](../dev/test-counts.md), tied to source commit
`81560d8dcf886bbff028585897108009ae912068`: build passed, JavaScript tests
149/149, native tests 218/218, lint/Ruff/format/whitespace checks passed, and
12 local Playwright/axe cases passed. Exact-head CI also passed for the merged
source PR.

The static site passed `npm run build --prefix web/landing`,
`node scripts/build-static.mjs`, and `npm run test:alter-copy`. The 12-case
browser matrix passed against both the exact local static root and deployed
production. Headless Chromium had no WebGPU adapter and the fixed benchmark was
unavailable; no physical WebGPU, CUDA, or broad pretrained-family evidence is
claimed.

## Limitations and failure handling

Vercel reported both preview deployments ready, but direct preview requests
showed a deployment-protection login page. Those responses were not counted as
route passes. Production was verified after merge instead. One initial local
browser attempt targeted an already-running Vite process from the original
checkout and timed out on stale markup; it was discarded. The exact PR static
bundle and production runs passed.

Render MCP deployment and npm package publication remain separate and
uncompleted. Pretrained Llama/Mistral/Qwen2/GPT-NeoX/Pythia inference, CUDA/MLX
parity, physical-WebGPU performance, and browser transformer interventions
remain unsupported or unverified. Memory estimates are admission guidance,
not peak-memory guarantees. Research 001 is conditional; Head 10 was selected
from 12 candidates without a correction or held-out prompt validation.

## Next action

No source or static-site deployment blocker remains. Recheck production routes
and crawler policy after future site releases. Keep unrelated Render and npm
release work on their separate tracks.
