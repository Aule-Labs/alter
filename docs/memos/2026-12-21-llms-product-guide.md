# Engineering memo: LLM-readable product guide

The landing page now links to a detailed, maintained `llms.txt` guide. Its
single source is `apps/web/llms-content.md`; predev and prebuild hooks regenerate
the public asset, and a regression test checks that the checked-in output stays
in sync. The guide describes the workbench UI, exact browser/native support
boundaries, resource limits, privacy behavior, research caveats, and source
documentation. The footer link is an outlined, keyboard-accessible anchor and
the existing Support limits link now targets the current limitations document.

Verification: `npm test --workspace @alter/web` passed 2/2; `npm run build`
passed across all five workspaces with no TypeScript or Vite warnings;
`npm run lint` passed; local preview served the landing page, workbench, and
guide. Plain `npm test` initially selected unsupported system Python 3.9. With
the existing native venv first on `PATH`, `env
PATH=/tmp/alter-py-env/bin:$PATH npm test` passed all 83/83 tests, and
`env PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python
-m pytest -q tests/native` passed 98/98.

The guide source still needs editorial review when product support changes;
automatic generation does not infer new behavior from code. It is included in
final source integration PR #6. The rebuilt bundle and guide are live from
site PR #6. Direct requests from GPTBot, OAI-SearchBot, and ChatGPT-User receive
HTTP 200; the connected search tool's separate denial remains a connector
issue.
