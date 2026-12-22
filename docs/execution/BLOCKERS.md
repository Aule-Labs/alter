# Current release gates

Updated 2026-12-22. This file lists gates that can still prevent the current
integrated source and website release. Product capabilities that are explicitly
unsupported are listed separately so they are not mistaken for completed work.

## Release gates

1. **Integrated Alter source PR:** the product branch
   `codex/alter-product-rebased` contains the tested runtime-aware Workbench,
   visible memory-estimate assumptions, corrected support documentation, and
   the merged source dependencies. Open it as a PR, wait for every required
   check on the exact head, then merge through GitHub. The original dirty
   checkout `/Users/rangan/Desktop/Code/Alter` must remain untouched.
2. **Static-site release:** after source `main` includes the integrated tree,
   rebuild and copy the exact merged Workbench bundle into the separate
   `TaxCollector23/ranganbalaji` site branch. Its local bundle already has the
   Head 10 “selected from 12 candidates” qualifier. Open a site PR, verify its
   Vercel preview routes/assets and Playwright/axe results, merge, then repeat
   route, crawler, and browser checks against production.
3. **Final records:** after the two release gates pass, update the canonical
   run report and engineering memo, regenerate and visually inspect the Full
   Summary PDF, and sync the final evidence to the Alter AIOS Notion page.

## Resolved upstream gates

- PR #11's shared runtime contract and backend-specific shard/tensor caps are
  merged; Tier 0 `alter inspect` is available and covered by the integrated
  tests.
- PR #9 is rebased onto #11 and merged. Its non-GPT-2 family adapters establish
  synthetic fixture parity only; they do not enable pretrained inference.
- PRs #14 and #16 align adapter contracts and public support boundaries.
- PR #17's reduced-context runtime verdict fix is merged. The browser does not
  report total free memory; a fit verdict stays unknown when evidence is
  incomplete.
- PRs #18 and #19 add selection-aware statistics and reproducible run receipts.
- One canonical test-count record is now at `docs/dev/test-counts.md` and is
  tied to one exact source commit. The run report is `docs/dev/run-report.md`.

## Separate deployment and product boundaries

- The public static site serves browser assets only. GPTBot, OAI-SearchBot,
  ChatGPT-User, and general crawlers are allowed by the live root policy; this
  does not make search indexing immediate or guaranteed.
- The Render MCP service remains separate and undeployed. Its manifest keeps
  automatic deployment disabled; no verified production Render service/key was
  used for this static-site release. Do not copy a key into the repository or
  Notion.
- npm packages remain unpublished.
- Pretrained Llama, Mistral, Qwen2, and GPT-NeoX/Pythia execution, CUDA/MLX
  parity, physical-WebGPU execution, and browser transformer interventions are
  unsupported or unverified. The verified execution boundaries remain native
  GPT-2 CPU and browser Dense v1.
- Browser adapter limits are per-resource bounds, not total free VRAM. Memory
  estimates are admission guidance and not peak-memory guarantees.
- Research 001 is exploratory. Head 10 is selected from 12 candidate heads;
  no multiple-comparison correction or held-out prompt validation is claimed.
