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
guide. `npm test` remains failed overall because two Python-dependent tests
select system Python 3.9, which lacks `typing.Self`; the available Python 3.12
interpreter has no PyTorch. The independent contract/research (18/18), browser/
WebGPU (40/40), and guide (2/2) suites passed. CLI passed 3/4 and MCP 18/19.

Unresolved: the guide source must be reviewed when product support changes;
automatic generation does not infer new behavior from code. This source branch
has not been pushed or deployed. Next action: review and release through the
static-site publication path.
