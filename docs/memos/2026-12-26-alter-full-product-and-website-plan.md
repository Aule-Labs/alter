# 2026-12-26 — Alter full product and website plan

## Scope and why

This is a planning memo requested by Rangan. It records the intended product end state, the current evidence boundaries, the decisions still needed, and a staged way to reach it. It is not an implementation or a completion claim.

## Execution update — 2026-12-26

A separate implementation memo records the current verified slice:
[`2026-12-26-alter-full-product-implementation.md`](2026-12-26-alter-full-product-implementation.md).
The bounded GPT-2 CPU optimizer, shared contracts, SDK, CLI, MCP export/history
path, native checkpoint exporter, and Landing copy cleanup are implemented.
One pinned pretrained run passed its narrow held-out correct-answer-marker
probability gate, and an exact rerun matched the result and exported checkpoint
fingerprint. A separate choice-accuracy check found no accuracy change. The
Workbench has a real GPT-2 CPU forward/comparison path, but it still cannot run
the native multi-iteration optimizer or export GPT-2 checkpoints. Knowledge editing, per-entry undo/re-evaluation, and several requested
evaluation objectives remain unsupported. The native CLI now restores the
exact original checkpoint after validating its export history. The full definition of done and broad framework support remain
open; see the implementation memo for current evidence.

The project target is [Aule-Labs/alter](https://github.com/Aule-Labs/alter), with the public site at [rangan.xyz/alter-ai](https://rangan.xyz/alter-ai/). The requested goal is much larger than the currently supported GPT-2 transformer family. The user wants Alter to support every major AI model framework, provide the full import-to-optimization workflow below, and feel carefully made rather than generic.

## Current baseline to recheck

The latest project records in Notion are dated December 23, 2026. Treat them as historical evidence and verify the current source before implementation.

- Native transformer execution and intervention support is documented for GPT-2 family checkpoints.
- The browser workbench has a narrow F32 Dense v1 execution path and bundled fixtures. This is not general pretrained transformer inference in the browser.
- Other architectures have inspection-only or unsupported boundaries. Non-GPT-2 pretrained inference and physical GPU behavior were not established in the latest release handoff.
- The recorded 3,000,000,000-byte browser input cap is a file-size limit. It is not evidence of an enforced 3 GB GPU-memory budget.
- The latest release record reports 167/167 JavaScript tests and 279/279 native tests passing, with local and production browser/axe checks passing 12/12. These are historical release results, not verification of the current checkout.
- At the start of this planning task, the current local checkout was on `main`, 94 commits behind `origin/main`, with many staged additions and modifications. Preserve those staged changes. Before source work, identify the intended current base and make a clean isolated worktree or branch. Do not reset, clean, or restage the current checkout.

## Requested product definition of done

### Objective

Alter is an autonomous model engineering engine that lets users upload, inspect, modify, evaluate, and optimize AI models. Users should be able to improve measurable capabilities without manually editing weights or writing machine-learning code.

### Core workflow

- **Import:** Load supported model architectures, validate checkpoints, and identify internal components.
- **Inspect:** Explore weights, tensors, layers, attention heads, neurons, and activations.
- **Evaluate:** Establish a baseline with configurable benchmarks and trusted datasets.
- **Modify:** Support targeted weight editing, activation steering, pruning, selective fine-tuning, and quantization where the model and runtime support them.
- **Optimize:** Find weaknesses, choose interventions, evaluate candidates, and retain successful changes autonomously.
- **Compare:** Show measurable differences between original and modified models.
- **Export:** Export modified checkpoints, intervention configurations, and reproducible experiment results.
- **Restore:** Reverse individual modifications or restore the original checkpoint.

The complete workflow should be available in the web workbench. A user should be able to upload a supported model, choose an objective, run an experiment, and export the result without using a terminal. Every visible action must work. Unsupported operations must be named plainly.

### Optimization objectives

The product should support measured work toward:

- Factual accuracy
- Hallucination reduction
- Reasoning performance
- Confidence calibration
- Domain-specific knowledge
- Instruction following
- Inference speed
- Memory consumption
- Model size

### Scientific and autonomy requirements

The engine must select components and interventions, test multiple candidate modifications, and reject unsuccessful changes. Use independent held-out evaluation data. Measure unrelated capabilities for regression. Automatically revert failed candidates and preserve the original checkpoint.

At least one optimization must produce a reproducible, statistically supported improvement on held-out data. Document the model, objective, dataset split, intervention, metrics, seeds and deterministic limits, statistical method, regression limits, resource use, and observed outcomes. Do not treat an exploratory ablation as proof of a complete mechanism. Never display synthetic results as real experiments.

### Acceptance criteria

Alter is complete only when:

- [x] A supported model can be imported and executed — verified on the native CPU GPT-2 path.
- [x] Its internal components can be inspected and modified — verified for the bounded native GPT-2 interventions.
- [x] The engine autonomously performs multiple optimization iterations — the accepted native run kept two interventions.
- [x] At least one optimization produces a reproducible, statistically supported improvement on held-out data — narrow correct-answer-marker probability objective; exact same-sample rerun matched. The threshold was selected after a pilot, and answer accuracy did not change.
- [x] Unrelated capabilities are checked for regressions — the run evaluated ARC regression data and a separate multiple-choice accuracy check; no accuracy change was observed.
- [x] Failed candidate modifications are automatically rejected and the original source remains unchanged. Per-entry undo after a later accepted export is still unsupported.
- [x] An optimized checkpoint exported, reloaded, and executed through an independent CLI evaluation process on a one-example smoke request.
- [ ] The complete workflow is available in the web workbench without terminal use — the Workbench still lacks native GPT-2 optimization and export.
- [x] Exposed functionality has automated coverage, and docs identify unsupported operations; full no-terminal end-to-end workflow remains open.
- [x] Documentation reflects current implementation boundaries in the local worktree.
- [ ] A complete optimization experiment is publicly reproducible from a clean external checkout — replay passed from a separate clean local clone at `c8d8d13`, with exact request hash, matching result/export binding, and the same checkpoint fingerprint. The commit has not been pushed, so public-repository reproduction remains open.
- [ ] A versioned support matrix covers the agreed major frameworks and records actual per-framework/model-family support — the matrix exists, but the framework list and broad support remain incomplete.

Universal compatibility and guaranteed improvement are not required. The target is a scientifically defensible pipeline for explicitly supported models. The main measure is a demonstrably better model under a defined objective and acceptable regression limits.

## Framework and architecture scope

“Every major AI model framework” needs an explicit, testable meaning before code work. Framework/runtime and model family are separate axes.

Candidate framework/runtime examples for planning discussion, not an approved or exhaustive list, include PyTorch, TensorFlow/Keras, JAX/Flax, ONNX Runtime, and Apple MLX. Candidate model-family examples include GPT-2, BERT, T5, Llama, Mistral, and Qwen. Check current official documentation and support requirements before adopting a list.

For each framework, model family, checkpoint format, version, dtype, and execution target, record separate support for:

1. Checkpoint import and validation.
2. Tensor and component inspection.
3. Baseline inference and evaluation.
4. Each intervention method.
5. Automated optimization.
6. Comparison and regression measurement.
7. Export and independent execution.
8. Restore and provenance.
9. CPU/WebGPU compatibility, resource limits, and deterministic behavior.

Do not imply that a framework supports every operation just because its weights can be loaded. Use explicit states such as supported, partial, unsupported, or unverified. Never download model weights automatically; require an explicit user-provided model and destination.

## Compute policy

The user has set a constrained choice, not a final decision:

- **Option A:** no GPU use.
- **Option B:** limited WebGPU for explicitly supported browser workloads, with an enforced 3 GB GPU-memory budget.

Do not assume CUDA or another GPU backend while this constraint stands. Decide whether the 3 GB limit refers to Alter-accounted allocations or total physical device memory. Existing project records state that WebGPU exposes per-resource limits but does not report total free GPU memory. If total device usage cannot be measured, do not claim that it is known. A WebGPU design must account for all Alter-controlled resident and temporary allocations, reject work before exceeding its defined budget, check per-resource limits, and report unknown device-wide capacity honestly. If this cannot meet the user's meaning of “enforced 3 GB,” choose CPU-only or return to the decision with concrete evidence.

The browser file-size cap, adapter resource limits, and an allocation budget must never be conflated. Compatibility checks must state the model, operations, device, memory accounting method, and known limits before execution.

## Website copy and visual cleanup

Rangan says the current writing does not sound like him, the site has small gray disclaimer boxes, and the site should have taste without generic AI slop. This is a planned design and copy pass for the Landing page and Workbench, not a request to invent broader marketing claims.

- Review every heading, paragraph, card, label, button, empty state, error, and disclaimer.
- Rewrite generic AI marketing, hollow sentences, repeated caveats, inflated claims, and filler into direct, natural, specific product language.
- Remove the small gray disclaimer boxes the user identified. Keep essential capability limits in readable copy near the relevant action or in the support documentation, not in low-contrast tiny boxes.
- Remove decorative labels, redundant cards, useless badges, nested or repeated borders, generic gradients/glows/dots, and UI elements that do not help a user act or understand evidence.
- Use one coherent visual direction with readable typography, clear hierarchy, purposeful whitespace, and visuals that explain real model behavior.
- Make product claims match the support matrix and measured evidence. Do not hide unsupported capabilities or create fake loading, telemetry, or results.
- Preserve working behavior. Every button, input, route, and state shown on screen must work or be explicitly unavailable.
- Review actual desktop and mobile screenshots, keyboard use, contrast, loading/error/empty states, and reduced motion where supported. Do not claim a visual pass without inspecting rendered pages.

The quality bar is deliberate product language, useful information density, and a coherent interface that feels made for this tool. Do not add decorative complexity just to make the page look “AI-powered.”

## Proposed sequence

### Phase 0 — Establish the real starting point

- Confirm repository ownership, branch, worktrees, dirty/staged state, and current upstream head.
- Read the maintained architecture, status, limitations, roadmap, relevant ADRs, and the owning implementation/tests.
- Reconcile the current code with the December 23 Notion handoff. Mark every claim as implemented, partial, unsupported, or unverified.
- Protect staged user work. Select a clean isolated branch/worktree for all changes.

**Exit:** a verified current-state report and safe source base.

### Phase 1 — Make a precise scope and support matrix

- Define the framework/runtime list and supported versions.
- Define model families, formats, dtypes, hardware targets, and the exact capability cells.
- Choose support states and the evidence needed to move each cell to supported.
- Decide CPU-only versus bounded WebGPU, including what the 3 GB budget measures and how the engine enforces it.
- Name what remains unsupported and how the product will show that boundary.

**Exit:** a reviewable support matrix and compute policy, with no ambiguous “supports all models” claim.

### Phase 2 — De-text-slop the website

- Capture a before-state of the Landing and Workbench at agreed mobile and desktop widths.
- Build a visible-copy inventory and mark each line as factual, necessary instruction, limitation, redundant, or promotional filler.
- Remove the gray disclaimer boxes and rewrite the remaining copy in a natural, concrete product voice.
- Remove visuals and wrappers that add no meaning. Keep accessible support boundaries and the project's recognizable direction.
- Check every visible action and state against actual behavior.

**Exit:** a specific text/visual diff and a verified working interface. Do not deploy as part of this planning pass.

### Phase 3 — Prove one complete optimization slice

Start with one fully supported small model path, likely the existing native GPT-2 path if the source confirms it. Select one objective and a real intervention. Specify:

- A trusted training/development source and an independent held-out set.
- Baseline and modified metrics.
- Regression capabilities and acceptable limits.
- Seed and deterministic controls.
- Statistical method and uncertainty reporting.
- Resource and time bounds.
- Automatic rejection and rollback.
- Exported artifact, provenance, and independent re-execution.

**Exit:** a real, reproducible experiment with evidence of improvement or a well-supported no-improvement result. A no-improvement result must not be dressed up as success.

### Phase 4 — Expand framework coverage

Implement adapters against the shared contracts, one verified framework/model capability slice at a time. Add real intervention tests and import/export parity tests. Keep framework-specific operations out of shared claims until evidence is available. Use versioned migrations for incompatible contract changes.

**Exit:** the agreed framework matrix is covered by actual tests and published support limits, not just loader stubs.

### Phase 5 — Complete the workbench and delivery path

Make import, objective selection, experiment execution, progress/error states, results, comparison, export, and restore available in the web workbench. Reuse the same engine semantics across workbench, CLI, MCP, and SDK. Keep native inference and remote MCP separate from static hosting.

**Exit:** the end-to-end workflow works with an actual supported model and exported artifacts execute independently.

### Phase 6 — Public reproducibility and documentation

Publish one complete experiment package with exact data source, model/checkpoint instructions, code/configuration, versions, seeds, metrics, statistical method, regression analysis, limits, and reproduction commands. Do not put private weights, credentials, or personal records in the repository. Update docs and capability matrix from tested behavior.

**Exit:** another person can reproduce the reported result without relying on simulated output or undocumented local state.

## Tomorrow-morning planning deliverables

The first session should produce decisions and an execution order, not claim that the full product will be completed in one morning:

1. A current repository and capability audit that preserves the staged checkout.
2. A concrete framework/runtime and model-family support matrix draft.
3. A CPU-only versus bounded-WebGPU decision, with the 3 GB semantics defined.
4. A Landing/Workbench copy inventory and a list of gray disclaimer boxes and other slop to remove.
5. A first complete experiment protocol with objective, held-out data, regression limits, and statistical method.
6. A phased implementation plan with dependencies and verification gates.

## Verification and limitations for this memo

- This memo records planning requirements only.
- No source code, website, tests, build, benchmark, deployment, package publication, or branch was changed by writing this plan.
- Existing release numbers and capability statements above come from the latest available project records and need confirmation against current source before implementation.
- The user selected a CPU-first policy with limited, application-capped WebGPU only for supported browser work. The current GPT-2 browser path is CPU-only; Dense v1 remains capped at 512 MiB of Alter-owned WebGPU buffers.
- The first public GPT-2 experiment is recorded in the linked experiment bundle, including failed pilots, the accepted narrow probability result, unchanged answer accuracy, and exact replay command. The `+0.001` gate was chosen after a pilot, so protocol-locked replication remains open.
- The exact meaning and supported-version list for “every major AI model framework,” and the overall milestone schedule, remain undecided. Framework expansion stays deferred.

## Next action

Next, finish the active integration and verification pass, update the project wiki and handoff from measured evidence, and keep knowledge editing, restoration, broader objectives, and family expansion explicitly open until they have working paths and tests.
