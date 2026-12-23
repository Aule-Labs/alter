# Weight Diff and Conflict Radar test counts

This is the single local matrix count record for this feature. The committed
code/test tree is **`927526ccfcfd65dd5346052605712e6009b516ba`** on
`feat/weight-diff-radar`. The full matrix ran on its identical working-tree
content at parent `66b06f750f3224a8fb28100593d115eae13ccd5c` with the one-line
root test registration present; that change was then committed without further
code or test edits. Closeout documentation in the current worktree is not part
of this code/test commit. The local matrix is supplemented by exact pushed-head
CI and production checks below.

**Run:** 2026-12-23 23:06:36-23:07:02 UTC
**Environment:** Node.js 26.13.0; Python 3.12.16 (`/tmp/alter-py-env`);
Ruff 0.17.8; headless Chromium 161.0.8219.4.

## Results

| Check | Result | Scope and limits |
| --- | ---: | --- |
| JavaScript workspace tests | **167/167 passed** | Root contracts/research 43; CLI 5; WebGPU 97; web guide 3; MCP 19 |
| Native Python tests | **279/279 passed** | `tests/native`, Python 3.12.16 |
| Workspace build | **Passed** | Shared, SDK, WebGPU, web/Vite, MCP; no TypeScript or Vite warnings |
| Lint | **Passed** | `npm run lint` |
| Ruff check | **Passed** | `packages/engine` and `tests/native` |
| Ruff format, changed-file scope | **Passed** | Seven changed engine/test files |
| Ruff format, full engine and native test tree | **Not clean** | 28 files would be reformatted; 14 are already formatted |
| Browser routes and accessibility | **12/12 passed** | Landing and Workbench at 320, 375, 768, 1024, 1280, and 1920 px, light mode; axe WCAG 2.0/2.1 A/AA |
| Loaded Workbench fixture at 375 px | **Passed** | Document width 375 px; tensor table scrolls inside viewport and exposes sort controls/final column |
| Python wheel | **Built** | `alter_engine-0.1.0-py3-none-any.whl`; SHA-256 `513fc68cc5b612ca6904afa59477bb0651974ce7019409ecf9b8863b7c3c70cb` |
| Node CLI package | **Dry run passed** | `npm pack --dry-run --workspace @aule-labs/alter` |
| Diff whitespace check | **Passed** | `git diff --check` |

The browser suite used `ALTER_SKIP_RUNTIME_PROBE=1`. It checked the local
static build, the fixture-loaded mobile state, hidden Workbench file inputs,
the bundled fixture action, viewport overflow, clipped controls, page errors,
external requests, and axe violations. Runtime device probes were skipped;
dark mode and remote sources were not tested. No pretrained model was
downloaded or run, and these results establish no physical GPU parity or
performance.

Visual captures were saved outside the repository. The Workbench baseline is
at:

- `/Users/rangan/AIOS/alter/screenshots/weight-diff-before/workbench-1280.png`
- `/Users/rangan/AIOS/alter/screenshots/weight-diff-before/workbench-375.png`

The after captures are:

- `/Users/rangan/AIOS/alter/screenshots/weight-diff-after/workbench-1280-after.png`
- `/Users/rangan/AIOS/alter/screenshots/weight-diff-after/workbench-375-after.png`
- `/Users/rangan/AIOS/alter/screenshots/weight-diff-after/landing-1280-after.png`
- `/Users/rangan/AIOS/alter/screenshots/weight-diff-after/landing-375-after.png`

All four after images were visually reviewed. The 375 px Workbench image shows
the loaded synthetic report table scrolling inside the page; the viewport has
no horizontal page overflow. The Landing files were not changed by this
feature. No feature-specific Landing before captures were made.

The whole-tree format command reports 28 would-reformat files and 14 already
formatted. The touched-file check passed for seven changed Python files;
`packages/engine/src/alter_engine/cli.py` and
`docs/tools/generate_full_summary_pdf.py` were excluded because both are
unformatted on `origin/main`. Their pre-existing format style was left alone.

## Exact pushed-head CI and production checks

Source PR [#24](https://github.com/Aule-Labs/alter/pull/24) merged as
`ed48ea0dff04bb063391a2330c310488a7dd3417`. Exact head
`a55d68ee51559383230a37d2ceeb3e92be1ccdbe` passed both **Build and test
JavaScript packages** and **Test native engine** on GitHub Actions run
`51463193697`. The first JavaScript attempt failed because the job's Python
environment omitted the native engine's `regex` dependency. PR #24 now sets up
Python 3.12 and installs `packages/engine` before `npm test`; a local run with
that minimal environment passed 167/167. The corrected exact-head run passed.

Site PR [#9](https://github.com/TaxCollector23/ranganbalaji/pull/9) merged as
`9a032b028a0d58c3294c58cc3335447aa0cfb383`; exact site head was
`8fa383828fae4653a3fde61fbdcf5ad350c275f6`. Both Vercel project checks passed.
Production route checks returned HTTP 200 for `/`, `/robots.txt`,
`/sitemap.xml`, `/alter-ai/`, `/alter-ai/workbench`, `/alter-ai/llms.txt`, and
`/alter-ai/dense-safetensors-v1.md`. GPTBot, OAI-SearchBot, and ChatGPT-User
each received 200 for `/robots.txt`, `/alter-ai/`, and `/alter-ai/llms.txt`.
The robots policy explicitly allows the three named agents and `*`.

The same Playwright/axe command passed 12/12 Landing/Workbench viewport cases
against both the local static copy and production. It checked widths 320, 375,
768, 1024, 1280, and 1920 px with no axe WCAG 2.0/2.1 A/AA violations, overflow,
clipped controls, page errors, or external requests. The suite ran the
synthetic Dense inspection fixture at 375 px. A separate production Workbench
smoke confirmed the 2-way Diff, 3-way Radar, and JSON-report controls, ran the
bundled synthetic Radar fixture, and received a valid report with two tensor
rows and no page errors.

Vercel preview access remained protected; its login page was not used as route
verification. The configured Vercel static pipeline installs only the
`web/landing` dependency tree. Separate site-maintenance observations:
`CI=1 npm run lint` at the portfolio root exits 1 because the existing
deprecated `next lint` script requests a missing root ESLint configuration.
`npm run lint --prefix web/landing` exits 0 with warnings on minified public
assets. Root `npm ci` reported 16 advisories (8 moderate, 6 high, 2 critical);
a separate `npm audit --omit=dev` listed 15 advisories in the root dependency
tree. Dependency remediation was not included in this static release.

## Commands

```sh
npm run lint
npm run build
PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python npm test
env PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python PYTHONPATH=packages/engine/src /tmp/alter-py-env/bin/python -m pytest -q tests/native
/tmp/alter-py-env/bin/ruff check packages/engine tests/native
/tmp/alter-py-env/bin/ruff format --check packages/engine/src/alter_engine/__init__.py packages/engine/src/alter_engine/_weight_sources.py packages/engine/src/alter_engine/conflict_radar.py packages/engine/src/alter_engine/weight_diff.py tests/native/test_conflict_radar.py tests/native/test_weight_cli.py tests/native/test_weight_diff.py
/tmp/alter-py-env/bin/ruff format --check packages/engine tests/native
env ALTER_SKIP_RUNTIME_PROBE=1 npm run test:browser -w @alter/web
/tmp/alter-py-env/bin/python -m pip wheel --no-deps --no-build-isolation --wheel-dir /tmp/alter-engine-66b06-matrix ./packages/engine
npm pack --dry-run --workspace @aule-labs/alter
git diff --check
npm ci --prefix web/landing
npm run build --prefix web/landing
node scripts/build-static.mjs
npm run test:alter-copy
env ALTER_SKIP_RUNTIME_PROBE=1 ALTER_SITE_BASE_URL=http://127.0.0.1:4175/alter-ai ALTER_WORKBENCH_URL=http://127.0.0.1:4175/alter-ai/workbench npm run test:browser -w @alter/web
env ALTER_SKIP_RUNTIME_PROBE=1 ALTER_SITE_BASE_URL=https://www.rangan.xyz/alter-ai ALTER_WORKBENCH_URL=https://www.rangan.xyz/alter-ai/workbench npm run test:browser -w @alter/web
CI=1 npm run lint
npm run lint --prefix web/landing
npm audit --omit=dev
```

The final three commands are separate portfolio-maintenance checks, not part
of Alter's passing source or Vercel static release gates. Their outcomes are
recorded above; the root lint script exits 1, Landing lint exits 0 with
warnings on minified public files, and the root production dependency audit
lists 15 advisories.

The one-off production smoke used Playwright against
`https://www.rangan.xyz/alter-ai/workbench`, checked the three analysis mode
controls, clicked **Try bundled synthetic fixture**, and verified the
Conflict Radar report heading, two rows, visible no-inference boundary, and no
page errors. The fixture is deterministic browser test data, not a model.
