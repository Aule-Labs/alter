# Full Product Plan: Integration Ownership

## Current progress — 2026-12-26

The isolated worktree now has a bounded native GPT-2 optimizer, versioned
shared/SDK contracts, CLI and MCP routes, one-shot checkpoint export, and a
history sidecar bound to exact request/result bytes. The exporter preserves the
source and checks the output by independent reload and logit parity.

A pinned public GPT-2 run passed a narrow held-out correct-answer-marker
probability gate on 80 WinoGrande rows, and its 18-row ARC regression set
passed. A same-sample rerun matched the selected interventions, aggregate
statistics, history fingerprint, and Safetensors hash. The optimizer used CPU
only. A separate choice-accuracy check found no change: 50/80 WinoGrande and
4/18 ARC answers were correct before and after. The `+0.001` minimum lift was
chosen after a pilot, so the positive result supports only this probability
objective; protocol-locked replication is still needed.

The Workbench has a real local GPT-2 CPU baseline/residual-scale comparison,
with a 1 GiB estimated CPU allocation limit and a 128-token cap. It does not
call the native multi-iteration optimizer or export GPT-2. Dense v1 keeps its
separate 512 MiB Alter-owned WebGPU limit. The actual pinned GPT-2 checkpoint
ran in built Chromium with no WebGPU allocation; browser CPU logits were
compared with Hugging Face in bounded parity cases.

The Landing and Workbench were revised against the private AI-OS and voice
guides. The small gray disclaimer strips were removed. The versioned support
matrix records the verified GPT-2 slices and explicit unsupported frameworks;
the requested major-framework expansion remains deferred.

The full Definition of Done is not complete. The Workbench cannot offer the
whole native optimize/export flow. The native CLI can restore the exact
original checkpoint into a new directory after validating the accepted history
chain, but undoing one entry and reevaluating the remaining stack is not
implemented. ROME/MEMIT knowledge editing, fine-tuning, quantization, and
optimizer integration for the broader evaluator metrics remain open; the
accepted objective did not change answer accuracy. The experiment bundle is
replayable in this worktree but has not been published from a clean public
checkout. The root integration matrix now passes: 203 JavaScript tests, 340
native tests, all five package builds, lint, Ruff, and the 12-case browser
route/accessibility check. The real public-checkpoint MCP optimize/export E2E
and a pretrained native restore/re-execution check also pass.

## Next implementation phase — GPT-2 only

The user supplied a stricter complete-engine request. Keep this phase GPT-2
only and do not add other families or unrelated infrastructure. Existing
implementation remains the baseline; extend it instead of rebuilding it.

Shared artifact interface for this phase:

- Keep `OptimizationResult` v1 as the measured decision record. Only an
  `accepted` result with a non-empty `acceptedInterventions` stack can be
  exported.
- Exported checkpoint history uses a versioned JSON record with a stable
  modification ID, parent checkpoint SHA-256, exact intervention kind/target
  and configuration, objective and regression measurements, decision/reason,
  source and output checkpoint SHA-256 values, and a reproducibility reference.
- The source checkpoint remains immutable. Exact-original restore writes to a
  new destination after validating source and history fingerprints. Removing
  one accepted history entry and reevaluating the shorter stack is still
  unsupported and must not be presented as available.
- Native GPT-2 evaluation and optimization remain CPU-only. The browser GPT-2
  comparison is an actual streamed CPU path; only the separate Dense v1 graph
  runs through WebGPU under its application-accounted cap. Never present a
  mock result as model execution.

Parallel file ownership for the next phase:

| Agent | Files and responsibility | Consumed interface |
| --- | --- | --- |
| `alter-cli` | `packages/engine/**`, `packages/cli/**`, `tests/native/**` — persistent/reversible GPT-2 history, exact export behavior, multi-token evaluation where feasible | Existing `OptimizationResult` v1 plus the history record above; report any schema change before editing shared files |
| `alter-web` | `apps/web/**`, `packages/webgpu/**`, `tests/browser/**` — bounded GPT-2 CPU comparison and separate Dense v1 WebGPU optimization/export; retain explicit no-native-optimizer browser limit | Existing browser worker/runtime contracts; do not describe GPT-2 as WebGPU |
| `alter-sdk` | `packages/shared/**`, `packages/sdk/**`, `tests/contracts/**` — versioned checkpoint-history/export contracts and validators, backward compatible | The history record above; preserve OptimizationResult v1 and add migration only if a breaking change proves necessary |
| `alter-mcp` | `services/mcp/**`, `tests/mcp/**` — expose only verified native optimizer/export operations through the existing local bridge; include validated history in export receipts | Existing optimizer result and new history/export contracts; do not store or execute arbitrary user paths |

The coordinator owns documentation, public-evaluation protocol, integration
review, and cross-package verification. Agents must not edit each other's
owned files and must report changed files, exact commands/results, limitations,
and unresolved dependencies before integration.

## Workbench/native integration direction

The public Workbench is a static browser app and cannot start the native
Python engine or read arbitrary directory paths from the user's machine. Keep
native model files local and keep the remote MCP service separate. The working
direction is a narrowly scoped, installed loopback companion for the public
Workbench, with a native folder picker or bounded local upload, short-lived
pairing, exact `Origin`/`Host` checks, and binding only to loopback. The
Workbench must report limited browser support if local-network permission or
directory access is unavailable. Chrome's Local Network Access prompt covers
public-origin requests to local companion services starting in Chrome 142;
support differs across browsers, so this path needs a real browser matrix
before it can be called end-to-end. See the [Chrome LNA adoption guide](https://developer.chrome.com/docs/modern-web-guidance/guides/security/local-network-access?hl=en)
and [MDN compatibility notes](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Permissions-Policy/local-network-access).

This is an implementation direction, not an accepted architecture change yet.
The existing native runner remains JSON Lines and does not expose a network
port. Add a separate local service and an ADR only after the local protocol,
pairing, file-ingest cap, and browser permission checks are tested. If the
public-origin loopback flow cannot meet the no-terminal workflow securely,
package the same Workbench with a desktop companion and keep the public site
in its current browser-only mode.

## Base and boundaries

- Base: `origin/main` at `5ba335b35e0bbe38734b5d5e1a02c7b633d746a7`.
- Working branch: `codex/full-product-2026-12-26`.
- The original `main` checkout contains substantial staged changes and is 94 commits behind `origin/main`. Leave it untouched.
- The standalone product plan is `docs/memos/2026-12-26-alter-full-product-and-website-plan.md`.
- The user asked to continue using the current window toward 0% before its reset at 2026-12-27 00:36:47 UTC. Fresh Limitcheck at 2026-12-27 00:15:41 UTC showed 7% remaining in the primary window and 85% in the secondary, about 21 minutes until reset. Recheck before any expensive phase; if the primary window reaches 0% or the reset time arrives, stop and leave a handoff. Below 5%, run the required Limitcheck handoff and keep it current.
- No agent may push, deploy, publish packages, auto-download model weights, or edit another owner's files.

## Interface consumed by workers

The current versioned contracts in `packages/shared` are the integration boundary. The SDK/contracts owner may add compatible versioned support declarations and schemas. Other owners consume the base contracts and report any needed change to the coordinator before changing shared files. No worker silently invents a second capability schema or breaks an existing schema version.

Every support claim must identify the framework/runtime, model family, checkpoint format, operation, and verification level. A loader or metadata recognizer alone does not establish executable or intervention support. Synthetic fixtures can test deterministic code paths, but they are not pretrained-model or physical-GPU evidence.

## File ownership

| Owner | Files | Goal |
| --- | --- | --- |
| SDK/contracts | `packages/shared/**`, `packages/sdk/**`, `tests/contracts/**` | Review/add a versioned framework and capability support contract without breaking existing artifacts; provide contract tests and a concrete interface for the other layers. |
| Native engine/CLI | `packages/engine/**`, `packages/cli/**`, `tests/native/**` | Audit adapters and actual intervention paths; implement a bounded, testable native capability improvement with explicit support checks and rollback behavior where possible. Do not claim a framework without executable evidence. |
| Workbench/WebGPU | `apps/web/**`, `packages/webgpu/**`, `tests/browser/**` | Remove the requested gray disclaimer boxes, rewrite product copy against actual capabilities, improve useful visual hierarchy, and audit/enforce the browser allocation budget without claiming device-wide free GPU memory. |
| MCP | `services/mcp/**`, `tests/mcp/**` | Verify shared-engine capability routing, explicit unsupported errors, bounds, and artifact behavior through MCP. Do not add a fake engine path. |
| Integration testing | `tests/integration/**` | Independently map DoD items to evidence and add only cross-package integration tests not already covered by package-owned tests. |
| Coordinator | `docs/**`, cross-workspace integration, root verification and review | Keep the support matrix and status accurate, resolve interface proposals, integrate evidence, run final matrix, and maintain this coordination record. |

Owners may add tests only in their assigned test trees. The coordinator owns cross-package integration tests and final review. Workers must report files changed, commands and exact results, support limitations, and unresolved issues. No agent should revert or replace another owner's edits.

## Order and gates

1. Record a clean baseline from this worktree before source edits.
2. Read each subsystem's current implementation and tests; confirm task feasibility without model downloads.
3. Work in non-overlapping file ownership. Report shared-contract needs before dependent edits.
4. Re-run focused tests per owner, then the full requested build/test/lint/native matrix from this clean branch.
5. Update capability documentation only from evidence. If major framework coverage cannot be verified in this run, leave the target explicit and mark unverified cells honestly.
