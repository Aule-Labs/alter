# LLM-readable product guide execution record

Date: 2026-12-21

## Change

- Added `apps/web/llms-content.md` as the maintained, detailed product guide.
- Added a Node generator that normalizes the guide and writes
  `apps/web/public/llms.txt` before web development and production builds.
- Added the `IF YOU ARE AN LLM` footer link and a responsive outlined-button
  treatment. Corrected the adjacent Support limits link to the existing
  `docs/research/limitations.md` page.
- Documented guide ownership and regeneration in browser docs, the docs index,
  implementation status, this record, and the engineering memo.

## Verification

- `npm ci`: succeeded in the isolated worktree. npm warned that the install
  scripts for `esbuild` and `fsevents` were not approved; the installed toolchain
  still completed the following production build.
- `npm test --workspace @alter/web`: passed, 2 tests.
- `npm run build`: passed for `@alter/shared`, `@alter/sdk`, `@alter/webgpu`,
  `@alter/web`, and `@alter/mcp`. The web prebuild generated the static guide.
  TypeScript and Vite emitted no warnings. Vite created `dist/workbench/index.html`.
- `npm run lint`: passed.
- Plain `npm test` initially failed two Python-dependent tests because the
  system Python 3.9 lacks `typing.Self`. Rerunning with the existing native
  venv selected passed the full suite: `env
  PATH=/tmp/alter-py-env/bin:$PATH npm test` (83/83). The native Python suite
  also passed: `env PATH=/tmp/alter-py-env/bin:$PATH
  PYTHONPATH=packages/engine/src python -m pytest -q tests/native` (98/98).
- Local Vite preview on port 4187 returned HTTP 200 for the landing and
  workbench routes. A successful `curl -f` request returned the generated guide
  at `/alter-ai/llms.txt`.

## Boundaries and next action

The generator publishes the maintained Markdown source automatically; someone
still needs to edit and review that source when the UI, support matrix,
resource limits, research claims, or public links change. The source guide is
included in final Alter integration PR #6. Site PR #6 is merged and production
serves the generated guide and footer link. The connected search tool still
reports the site as inaccessible despite successful direct and bot-user-agent
HTTP checks.
