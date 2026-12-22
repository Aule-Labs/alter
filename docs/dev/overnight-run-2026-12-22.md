# Overnight run handoff — 2026-12-22

## 1. Scope and decisions

Implemented the selection-aware research statistics helpers and reproducible run receipts on isolated branches. The metadata-only `alter inspect` CLI was preflighted but not implemented because the versioned contract on `origin/main` does not provide all required limits. Figure provenance work is deferred until the metadata interface has a safe contract. No model weights were loaded by implementation or focused verification.

## 2. Branches and pull requests

- `feat/research-stats` is pushed with implementation commit `9194131a699abdda182fb8e8cd0a01e39ba45b0e` and follow-up documentation commit `ffbe559`; no PR was opened.
- `feat/run-receipts` is pushed with implementation commit `766903ab25725e6d5f1b99bfb89be9cb53abad09` and docs/handoff follow-ups; no PR was opened.
- `feat/tier0-inspect-cli` remains local and unchanged at `origin/main` (`7bb05e3e5152445f950074b69b87f0d65864755e`).
- The original `/Users/rangan/Desktop/Code/Alter` checkout remains untouched, dirty, and eight commits behind `origin/main`; all new branch work used isolated `/tmp` worktrees.
- Existing PR #9 remains draft/open at `d1f956d8242f3ffdde8c5c1f43415d2a1da0048d`; its current JS and native checks passed on run `50949885720`. PR #11 remains draft/open at `0ba92557594c5711e56e2e7ef815d8b49576ac51`; its current JS and native checks passed on run `50947898658`.
- No branches were merged. No CI was triggered for the new statistics/receipt branches. The uncommitted #11 follow-up remains in `/tmp/alter-model-ir` and was not modified in this run.

## 3. Files changed by implementation

- Statistics branch: `packages/engine/src/alter_engine/research_stats.py`, `tests/native/test_research_stats.py`, and `docs/research/selection-stats.md`.
- Receipts branch: `packages/engine/src/alter_engine/run_receipts.py`, `packages/engine/src/alter_engine/run-receipt.v1.schema.json`, `packages/engine/MANIFEST.in`, `tests/native/test_run_receipts.py`, `tests/contracts/run-receipts.test.mjs`, `tests/native/fixtures/run-receipt.v1.json`, `package.json`, and `docs/research/run-receipts.md`.
- Run details and the independent data/contract reviews are recorded in `/Users/rangan/AIOS/alter/` (`research-001-data-audit.md`, `item-b-preflight.md`, and `run-receipts-review.md`).

## 4. Verification evidence

- Statistics at `9194131`: focused Python tests **11 passed**; Ruff check and format check passed; workspace build passed across five packages without TypeScript or Vite warnings; lint exited 0 with one existing unused `GPUBufferLike` warning in `tests/browser/device-benchmark.test.ts:4`.
- Receipts at `766903a`: focused Python tests **23 passed**; Ajv JSON Schema contract tests **5 passed**; Ruff check and format check passed; JSON parse and `git diff --check` passed; wheel contents and import-from-wheel check passed (wheel SHA-256 `f61e7ef4ba11768116193fe775e86a781801c8703c09852a5bd687662dbfe9de`). The workspace build passed across five packages with no TypeScript or Vite warnings. Lint exited 0 with the same existing unused-import warning.
- A full JavaScript suite was run once on the statistics branch and reported **111/111**. Review afterward found it executes the synthetic Dense fixture forward path and a mocked benchmark workload. No pretrained checkpoint or physical GPU was used, but that run crossed the stated no-inference boundary; it is disclosed and is not acceptance evidence. An agent reported **114/114** on receipt commit `4ec79e3`, but the exact transcript was not retained and the run also included the synthetic fixture tests. The full suite was not rerun after receipt hardening at `766903a`.
- Full native pytest and GitHub CI for the new statistics/receipt branches were not run. They would cross the overnight no-inference limit or trigger it through PR CI. The upstream PR #9/#11 checks listed in section 2 are separate and do not verify these branches.

## 5. Deployment status

There are no website changes in these branches, so there is no applicable preview or production deployment. Both `feat/research-stats` and `feat/run-receipts` are pushed. No PR, merge, package publication, or deploy has occurred. The existing crawler deployment is unchanged.

## 6. Blockers and deferred work

The current mainline runtime-limit contract omits `maxShards` and `maxTensors`. The uncommitted PR #11 follow-up is an 18-file local diff in `/tmp/alter-model-ir`; it covers tied-weight aliases, family KV-head defaults, and source-specific caps, but does not add the shared count-cap contract. Current shard/tensor ceilings differ by parser: browser 64/100k and native 128/50k. The Tier 0 CLI must stay blocked until these limits are versioned and reconciled; do not guess values. One estimate-confidence assumption also needs review: returning exact weight confidence after skipping a named tied output is valid only if the eventual loader honors `tie_word_embeddings`.

PR #9 remains based on `0044453`, not the current PR #11 tip, so it needs the prescribed rebase after #11 lands. It registers synthetic fixture-parity loaders for Llama, Mistral, Qwen2, and GPT-NeoX/Pythia, but not pretrained inference or native experiments. Its public capability docs need reconciliation: `docs/models/compatibility.md` says some families have no native adapter, the matrix omits Mistral/Qwen2, and `docs/STATUS.md` omits Mistral from the unsupported/unverified list. Keep the family evidence labeled fixture parity and fix those summaries after rebase; these docs live in the #9 review boundary and were not edited here.

The Tier 0 `ModelSpec` report is not yet wired into the user-facing inspect flow: `alter model inspect` and the runner's `inspect-model` operation still use the older `inspect_model` path. Treat a new metadata-only `alter inspect` command as separate pending integration after the shared cap contract is complete.

Figure provenance remains deferred. Research 001 does not expose prompt-level outcomes, so the new helpers do not manufacture them or claim a corrected Head 10 result. The already deployed Landing and `llms.txt` still need the visible Head 10 “selected from 12 candidates” qualifier; that site copy was outside this no-site-change run.

No unified test-count file or regenerated Full Summary PDF was produced: the A and C evidence belongs to separate unmerged commits, and no integrated commit exists to support a single consolidated count. Keep the counts above tied to their exact commits; regenerate the shared count file and PDF after integration.

## 7. Assumptions and support boundaries

Statistics require caller-supplied independent groups or aligned permutation blocks; the bootstrap is IID over those groups, the Holm helper requires exactly 12 hypotheses, and the max-stat permutation preserves the caller's blocks. These helpers do not establish exchangeability between the structurally different task and positive-control prompts. Receipt device values are evidence-tagged, source identifiers are labels rather than paths, all required input files must be readable and hashed, and result files must resolve beside the receipt. Cross-field prompt/token-count length validation is enforced by Python because standard JSON Schema cannot compare sibling array lengths.

## 8. Morning checklist

1. Refresh `limitcheck` from a live provider payload and honor the tightest window before long work.
2. Review and preserve the uncommitted 18-file PR #11 follow-up in `/tmp/alter-model-ir`; resolve the tied-weight confidence assumption and shared count-cap contract, then run the complete permitted matrix on its exact head, push, and wait for full CI.
3. After #11 is updated and merged, rebase PR #9 onto that exact head, rerun the required matrix and CI, then merge in dependency order.
4. Add `maxShards` and `maxTensors` to the versioned contract after #11 lands, reconcile the differing caps, and wire the `ModelSpec` report into a metadata-only `alter inspect` command.
5. After the no-inference restriction lifts, rebase these isolated feature branches onto their dependencies, open draft PRs, and wait for exact-head CI before considering merge.
6. After integration, generate one shared test-count file from that exact commit, point the Full Summary and handoffs to it, and regenerate/inspect the PDF. Do not combine results from separate commits as one run.
7. Revisit figure provenance only after A/B/C gates pass. Run preview and production route/robots/`llms.txt`/Playwright/axe checks only when an authorized site change is actually deployed.
8. After #9 is rebased, align the capability docs with fixture-parity evidence, add Mistral/Qwen2 matrix rows, include Mistral in status, and avoid implying pretrained/native experiment support.
