# Engineering memo: Weight Diff and Conflict Radar release

**Date:** 2026-12-23 UTC
**Source branch:** `feat/weight-diff-radar`
**Source PR:** [#24](https://github.com/Aule-Labs/alter/pull/24)
**Source merge:** `ed48ea0dff04bb063391a2330c310488a7dd3417`
**Static-site PR:** [#9](https://github.com/TaxCollector23/ranganbalaji/pull/9)
**Site merge:** `9a032b028a0d58c3294c58cc3335447aa0cfb383`

## Changed and why

Added CPU-streaming Weight Diff and Conflict Radar across shared versioned
contracts, the native engine and CLI, browser Worker, Workbench, maintained LLM
guide, and public static site. The feature compares tensor values and reports
weight geometry; it does not run either checkpoint or predict model behavior.
The UI shows input roles, report assumptions, safety limits, results, and
download actions. Native family-name mapping does not imply inference support.

Follow-up fixes align native/browser canonical component names, conservatively
map ambiguous tensor names to `other`, omit native head slices unless every
source has one complete identical head layout, and keep the loaded report table
inside the mobile viewport. Source PR #24 also fixed a real CI gap: the
JavaScript job now installs Python 3.12 and the engine's core dependencies
before invoking Python-backed CLI/MCP tests.

## Verification

- Local source matrix: **167/167 JavaScript**, **279/279 native**. Build, lint,
  Ruff check, seven-file Ruff format, wheel build, npm pack dry-run, and diff
  check passed. The full Ruff format tree still has 28 files to reformat and
  14 already formatted; existing formatting in `cli.py` and the PDF generator
  was not changed.
- GitHub Actions exact source head `a55d68e`, run `51463193697`: JavaScript
  build/tests and native engine both passed. The prior JavaScript failure
  (`51462740652`) was the missing `regex` package in its Python environment;
  the workflow fix was verified in the corrected CI run.
- Local static site build and copy guard passed. Local static Playwright/axe
  passed 12 Landing/Workbench route-width cases at 320, 375, 768, 1024, 1280,
  and 1920 px. Production passed the same 12 cases with no WCAG 2.0/2.1 A/AA
  violations, clipped controls, overflow, page errors, or external requests.
- A separate production Workbench Playwright smoke found the 2-way Diff,
  3-way Radar, and JSON-report actions; the bundled synthetic Radar fixture
  produced a validated report with two tensor rows and no page errors.
- Production HTTP 200 checks covered `/`, `/robots.txt`, `/sitemap.xml`,
  `/alter-ai/`, `/alter-ai/workbench`, `/alter-ai/llms.txt`, and
  `/alter-ai/dense-safetensors-v1.md`. GPTBot, OAI-SearchBot, and ChatGPT-User
  each received 200 for robots, Landing, and `llms.txt`.
- Headless screenshots of Landing and Workbench at 1280 px and 375 px were
  visually reviewed under
  `/Users/rangan/AIOS/alter/screenshots/weight-diff-after/`.
- An 8-page Alter summary PDF was generated and visually inspected. The
  generator, source commit, and output paths are recorded in the AIOS handoff.

Exact commands, counts, limitations, and release SHAs are in
[`docs/dev/test-counts.md`](../dev/test-counts.md) and
[`docs/dev/run-report.md`](../dev/run-report.md).

## Limits and remaining maintenance

No model, benchmark, or runtime device probe ran. No pretrained model was
downloaded or executed. Dark mode, physical GPU parity/performance, and
pretrained non-GPT-2 inference remain unverified or unsupported. Browser
comparisons do not emit head slices; the Workbench can load native JSON reports.
The 256 MiB native value accounts decoded numeric chunk arrays, not total
process memory. Vercel preview access was protected and not counted as route
evidence.

Separate portfolio maintenance remains: the root `CI=1 npm run lint` invokes a
deprecated interactive `next lint` script without an ESLint configuration;
Landing oxlint exits 0 but warns on minified checked-in public assets; and root
`npm ci` reported 16 dependency advisories, including two critical. The
configured Vercel build installs only `web/landing`. No unrelated lint or
dependency change was included in the site release.

No source or static-site push remains for this feature. Render MCP and npm
package publication are separate release tracks.
