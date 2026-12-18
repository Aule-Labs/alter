# Vercel deployment

Alter is hosted as static files under `https://rangan.xyz/alter-ai/`. The production site is owned by the separate personal website repository `TaxCollector23/ranganbalaji`, branch `main`, and Vercel project `ranganbalaji`. The source repository `Aule-Labs/alter` remains private.

## Static route build

The website's Vercel project uses:

- Framework: `null` (static build script)
- Install command: `npm ci --prefix web/landing`
- Build command: `npm run build --prefix web/landing && node scripts/build-static.mjs`
- Output directory: `dist`

The Alter static bundle is checked into `web/landing/public/alter-ai`; Vite copies it to `web/landing/dist/alter-ai`, and `scripts/build-static.mjs` copies that directory to the root `dist/alter-ai`. This preserves the root site and existing routes. The app is built with Vite base `/alter-ai/` and includes a nested `workbench/index.html` so direct navigation and refresh work.

The current redesign is deployed from `TaxCollector23/ranganbalaji` commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`. Both Vercel deployments succeeded. Live landing, workbench, documentation, `llms.txt`, and all seven assets returned HTTP 200. The final `apps/web/dist` bundle measured 323,443 bytes across 11 files. This is a static client bundle; Vercel does not run model inference.

The landing build dependencies were updated to Vite 8.4.4 and source-map-js 1.3.0 to clear the scoped npm audit findings; `npm audit --prefix web/landing` reported zero vulnerabilities after the update.

## Rebuild after changing Alter

From the Alter checkout, build the app:

```sh
npm ci
npm run build -w @alter/web
```

Copy the resulting `apps/web/dist` contents into `web/landing/public/alter-ai` in the personal-site checkout, then run the configured site install/build commands there. Before pushing, verify:

```text
/alter-ai/
/alter-ai/workbench
/alter-ai/workbench/
/alter-ai/llms.txt
```

Check all script, CSS, and worker asset URLs. Vercel serves static assets only; model execution remains local. Do not add an Alter serverless inference function or automatic npm/Render deployment.

## Deployment verification limits

The existing Vercel Git integration deployed the site. Vercel CLI account discovery was unavailable in this environment because the CLI could not reach its OpenID configuration URL. Successful GitHub deployment statuses and live route/asset checks are the evidence for the deployment above. Physical browser GPU execution and manual selected-file picker/download interactions were not verified; the user stopped Computer Use before those checks.
