# Implementation references reviewed

Reviewed on 2026-12-18 as requested by the Alter implementation mandate. These are architecture and design references; Alter does not reuse their product-specific validators, hardware tools, credentials, or user data. The SimAPI landing-page source review was read-only and records only relevant design references and source paths, not copied source code or unrelated private implementation details.

## SimAPI landing page

Source repository: private [TaxCollector23/simAPI](https://github.com/TaxCollector23/simAPI). The public landing page is [simapilander.vercel.app](https://simapilander.vercel.app). The read-only source paths used as design references are `web/app/page.tsx`, `web/components/hero.tsx`, `web/components/hero-signal-chart.tsx`, `web/components/nav.tsx`, and `web/components/robotics-capabilities.tsx`. This is the identified live source; earlier public mirrors are not used as the source reference.

The page uses a short product-specific headline, one explanatory sentence, two direct next actions, a visible CLI install command, and a restrained domain illustration. The next section explains a concrete workflow with evidence-oriented details. Navigation has a direct primary action and an accessible mobile menu. Styles use a warm paper/ink landing treatment with an amber accent; the Alter prompt explicitly requests a blue accent, so Alter follows the layout and information hierarchy while using its required blue accent and Aule Labs identity.

Alter applies that structure with product-specific copy, direct workbench/CLI/documentation actions, measured capability limits, and no generic AI claims. It does not reuse SimAPI's robotics copy, chart, or exact visual assets.

## Nomo engine and MCP

Repositories reviewed: [TaxCollector23/nomo-engine](https://github.com/TaxCollector23/nomo-engine) (also listed in the prompt as `Aule-Labs/nomo-engine`) and [TaxCollector23/nomo-mcp](https://github.com/TaxCollector23/nomo-mcp) (listed as `Aule-Labs/nomo-mcp`). Source reviewed includes the Nomo Engine README, the Nomo MCP README, `src/engine/adapter.py`, `src/mcp_server/app.py`, and `src/mcp_server/tools.py`.

Nomo MCP separates a typed engine adapter from MCP tool definitions and its HTTP application. The adapter pins its engine commit and fails explicitly if the engine dependency is unavailable. Tool results carry evidence classifications and reproducibility metadata. The HTTP app applies authentication and rate limiting before tool dispatch, sets security headers, scopes a request user context, and reports readiness based on actual engine availability. The engine repository also keeps planner, server, and browser surfaces in distinct directories.

Patterns used in Alter: explicit engine adapter boundaries, strict failure instead of silent fallback, evidence and limitation fields in artifacts, and independent liveness/readiness checks. Alter's supported GPT-2 experiment engine and local-file bridge are different from Nomo's architecture-search, hardware simulation, and RTL workflows; those domain implementations were not copied.

## Resulting project decisions

- `packages/engine` owns local model inspection and controlled native execution; CLI and MCP are interfaces over it.
- `services/mcp` stays lightweight and dispatches fixed jobs to the local bridge; it does not load weights.
- Shared contracts and exported artifacts label the exact metric, interventions, measurements, resource usage, warnings, and limitations.
- The landing page uses the reference's concise hierarchy but follows Alter's requested blue accent and no-slop design requirements.
