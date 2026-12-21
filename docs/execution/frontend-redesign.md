# Frontend redesign verification record

Date: 2026-12-21

## Build and source checks

| Command | Result |
| --- | --- |
| `npm run build` | Pass across the full workspace after the final Workbench UI changes; no TypeScript or Vite warnings. |
| `npm test -w @alter/webgpu` | Pass, 40/40. |
| `PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python npm test` | Pass, 82 total: contracts/research 18, CLI 5, WebGPU 40, MCP 19. |
| `PATH=/tmp/alter-py-env/bin:$PATH /tmp/alter-py-env/bin/python -m pytest -q tests/native` | Pass: 103 tests. |
| `PATH=/tmp/alter-py-env/bin:$PATH /tmp/alter-py-env/bin/ruff check packages/engine tests/native` | Pass: all checks passed. |
| `npm run lint` | Pass, exit 0. |
| `git diff --check` | Pass. |

The passing Python-backed commands use a temporary Python 3.12 virtual environment at `/tmp/alter-py-env` with the engine's documented native and test extras. The initial run with the system Python 3.9 had CLI 3/5 and MCP 18/19 failures because those child processes selected Python 3.9 and could not import `typing.Self`. Putting the supported environment first on `PATH` and setting `ALTER_PYTHON=/tmp/alter-py-env/bin/python` resolved those environment-routing failures. No repository dependency files were changed.

## Preview route smoke check

Started the Vite preview with:

```sh
npm run preview -w @alter/web -- --host 127.0.0.1
```

Checked each path with `curl -sS -o /dev/null -w '%{http_code} %{url_effective}\n' 'http://127.0.0.1:4173<path>'`. All returned HTTP 200:

- `/alter-ai/`
- `/alter-ai/workbench`
- `/alter-ai/workbench/`
- `/alter-ai/llms.txt`
- `/alter-ai/dense-safetensors-v1.md`

These status checks establish that the preview served those paths; they do not establish pixel-level correctness or functional interaction behavior.

## Browser review status

Chromium/Playwright checked both the landing page and Workbench at 16 viewport widths: 320, 360, 375, 390, 412, 650, 651, 768, 820, 900, 901, 1024, 1280, 1366, 1440, and 1920px. All 32 route/viewport combinations had no horizontal overflow, no axe-core violations, no external requests, and no page errors. All four responsive product screenshot images loaded successfully.

Two product states are shown in the landing page using four responsive image files. `apps/web/public/workbench-inspection-desktop.png` and `workbench-inspection-mobile.png` show a local Dense parity fixture with `dense.0.weight` selected and its shape, dtype, and statistics; the caption identifies the data as test data and inspection-only. `apps/web/public/workbench-fixture-desktop.png` and `workbench-fixture-mobile.png` show a separate run of the bundled deterministic fixture, its scale control, baseline/modified values, difference, and local history/export action. The latter software WebGPU run returned baseline 0.450785, modified 0.425557, delta −0.025227. This is one deterministic fixture run through a software adapter, not pretrained evidence or physical GPU verification.

The Workbench interaction review also covered hidden native file inputs, the fixture action, local Dense Safetensors inspection/statistics, unsupported architecture messaging, invalid-file errors, and artifact export/import. The local preview is available at `http://127.0.0.1:4173/alter-ai/`.

For a reconstructed baseline, a clean worktree of tracked HEAD `a7a7f0f87b2fa444f39aad67ad80db0d3ab2294b` was rendered on localhost:4174 with Chromium. Full-page landing and empty Workbench screenshots are in `/tmp/alter-ui-review/baseline/` (`landing-desktop.png`, `landing-mobile.png`, `workbench-desktop.png`, `workbench-mobile.png`). Desktop widths matched their viewport widths; the original landing rendered at 390px had a document width of 473px, and the empty Workbench showed the unlabeled plus control. This is a reconstructed tracked-HEAD baseline, not a screenshot of the original dirty working tree before edits.

The initial landing overflow at 768px and 390px was fixed; the 16-width matrix now passes for both routes. A reconstructed baseline was also captured from clean tracked HEAD as detailed below. The tested matrix reports page errors, network requests, overflow, axe findings, and responsive image loads; it does not establish physical WebGPU support or complete every possible keyboard-only workflow.

Final landing screenshots are in `/tmp/alter-ui-review/final/landing-1440.png`, `landing-1920.png`, `landing-768.png`, and `landing-390.png`. The Workbench state review includes empty, tensor inspection, unsupported execution, invalid-file error, fixture configuration, and completed fixture screenshots under the same directory. The two paired product states on the public landing page are the inspection fixture and the separate bundled-fixture result described above.

The tracked-HEAD baseline is useful for comparison but does not capture the original dirty workspace before edits. The responsive fix and final rendered state were checked in Chromium; this before/after comparison uses the reconstructed tracked baseline.

## Static site integration

In the isolated `TaxCollector23/ranganbalaji` checkout at `/tmp/ranganbalaji-alter-ui` on branch `codex/alter-ui-rebrand`, `npm run build --prefix web/landing && node scripts/build-static.mjs` passed. Local static route checks returned HTTP 200 for `/alter-ai/`, `/alter-ai/workbench`, `/alter-ai/workbench/`, `/alter-ai/workbench/index.html`, `/alter-ai/llms.txt`, and `/alter-ai/dense-safetensors-v1.md`. Site PR #2 was subsequently merged and live route verification passed as recorded below. The preview itself remains SAML-protected.

Site PR [TaxCollector23/ranganbalaji#2](https://github.com/TaxCollector23/ranganbalaji/pull/2) was merged at commit `62b9701b8f30d6210c1634fb88d5096197568151`. The production landing page at [rangan.xyz/alter-ai](https://rangan.xyz/alter-ai/) and direct [Workbench](https://rangan.xyz/alter-ai/workbench) are live. HTTP 200 was verified for:

- `https://rangan.xyz/alter-ai/`
- `https://rangan.xyz/alter-ai/workbench`
- `https://rangan.xyz/alter-ai/llms.txt`
- `https://rangan.xyz/alter-ai/dense-safetensors-v1.md`
- `https://rangan.xyz/alter-ai/workbench-inspection-desktop.png`
- `https://rangan.xyz/alter-ai/workbench-inspection-mobile.png`
- `https://rangan.xyz/alter-ai/workbench-fixture-desktop.png`
- `https://rangan.xyz/alter-ai/workbench-fixture-mobile.png`

Live Chromium/Playwright checks at 390px and 1440px on both routes reported no horizontal overflow, axe-core violations, external requests, or page errors. The live bundled fixture returned baseline 0.450785, modified 0.425557, delta −0.025227 through software WebGPU.

## Source PRs and Vercel incident record

Alter source PRs [#1](https://github.com/Aule-Labs/alter/pull/1), [#2](https://github.com/Aule-Labs/alter/pull/2), and [#3](https://github.com/Aule-Labs/alter/pull/3) are pushed as stacked draft PRs. CI for foundation PR #1 passed.

During deployment work, a Vercel CLI operation ran in the wrong project/scope context and did not establish deployment evidence for this Alter site. A temporary Vercel protection-bypass secret was subsequently revoked; the final check showed zero bypass entries. No other Vercel setting was changed. The merged site PR and verified live HTTP/browser checks above establish the actual deployment status.

The Vercel preview remains SAML-protected. This did not block local static build verification or post-merge live route checks.

See [the session memo](../memos/2026-12-21-frontend-redesign.md) for design and implementation scope.
