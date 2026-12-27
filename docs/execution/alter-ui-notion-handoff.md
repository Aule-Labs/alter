# Alter project handoff

Updated: 2026-12-26

## Current worktree

- Repository target: [Aule-Labs/alter](https://github.com/Aule-Labs/alter).
- Requested public site: [rangan.xyz/alter-ai](https://rangan.xyz/alter-ai/).
- Working branch: `codex/full-product-2026-12-26`, based on `origin/main` at
  `5ba335b35e0bbe38734b5d5e1a02c7b633d746a7` in the isolated worktree
  `/Users/rangan/Desktop/Code/Alter-worktrees/full-product-2026-12-26`.
- Public branch head at the clean-clone replay: `ac5b78b` on GitHub.
- The original dirty checkout at `/Users/rangan/Desktop/Code/Alter` was left
  untouched. The feature branch is public; it has not been merged to `main`.
  No deployment or package publication was performed.
- Local preview is available at [Landing](http://localhost:5173/alter-ai/)
  and [Workbench](http://localhost:5173/alter-ai/workbench). Both routes
  returned HTTP 200 in the local check on 2026-12-26.

## What works in this slice

- A bounded GPT-2 CPU optimizer is available through the engine, SDK, CLI,
  and MCP. It chooses and evaluates multiple interventions, checks held-out
  objective and regression gates, and rejects candidates that fail.
- The CLI and MCP can export an accepted GPT-2 result to a new Safetensors
  checkpoint. Export preserves the source, writes a versioned history sidecar
  bound to exact request/result bytes, reloads the output, and checks logits
  against the accepted intervention stack.
- The native CLI can restore the exact original checkpoint into a new
  directory after verifying the source, optimized checkpoint, and history
  chain. It does not remove one history entry or reevaluate the shortened
  intervention stack. Restore is not exposed in the Workbench or MCP.
- A standalone `alter model evaluate` command reports sequence negative
  log-likelihood, perplexity, greedy exact match, and multiple-choice accuracy,
  ECE, and Brier score for bounded local GPT-2 examples. These metrics are not
  connected to the autonomous optimizer.
- The Workbench runs a local GPT-2 CPU baseline and one residual-scale
  comparison. It accepts compatible F32 checkpoints, caps prompt length at 128
  tokens, runs two forward passes per comparison, and estimates a peak of
  `807,431,592` bytes against its 1 GiB CPU allocation budget. It does not use
  WebGPU for GPT-2.
- A separate Dense v1 Workbench path runs bounded optimization and Safetensors
  export through WebGPU with a 512 MiB Alter-owned allocation cap. Device-wide
  free GPU memory is unknown.
- Landing and Workbench copy was revised against the private Notion AI-OS,
  design/anti-slop, UI, and voice guidance. The small gray disclaimer strips
  were removed, and visible capability statements now match the implemented
  boundaries.

## Pretrained result and limits

One pinned public GPT-2 run passed the configured held-out correct-answer-marker
probability gate on 80 WinoGrande examples. Mean probability changed from
`0.0115215455` to `0.0202296320` (`+0.0087080865`); the one-sided paired
sign-flip test gave `p = 0.0002440810`, and the one-sided bootstrap lower bound
was `+0.0056169138`. An 18-row ARC-Challenge regression set improved by
`0.0023038857` and passed the `0.02` limit. The configured `+0.001` minimum
lift was selected after a pilot. The same-sample rerun matched selected edits,
metrics, and checkpoint hashes.

A separate answer-accuracy check showed no change: WinoGrande was 50/80 before
and after, and ARC was 4/18 before and after. The supported result is limited
to correct-answer-marker probability on that set; it does not establish better
answer accuracy, reasoning, factuality, hallucination reduction, calibration,
or general capability. Protocol-locked replication is still needed.

The experiment protocol, selected examples, results, export summary, hashes,
and local reproduction instructions are in
[`docs/research/experiments/2026-12-26-gpt2-public-evaluation/`](../research/experiments/2026-12-26-gpt2-public-evaluation/README.md).
The positive run replayed from a clean clone of the public branch at commit
`ac5b78b`. The replayed request hash was
`c2b35dd258dcdf532d765596d1a17e680057be965426c6d48fbc74b416434d78`; the
committed result hash is `71f505c15685a6ee0692e63414020e3da142b26d1e6e1a770c8029d51c74c343`.
The export history binds to both and the remote-clone replay matched the
checkpoint fingerprint `b6772ebd92ad4d1e3a4aaf211f93900614613791fab6043d8c9e1a92c4426951`.

## Integrated verification

- `env PATH=/tmp/alter-full-product-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-full-product-py-env/bin/python npm test` — passed 203 JavaScript tests, 0 failures, 2 optional MCP E2Es skipped (57 contract/research, 5 CLI, 114 WebGPU, 3 web copy, 24 MCP).
- `PYTHONPATH=packages/engine/src:tests/native /tmp/alter-full-product-py-env/bin/python -m pytest -q tests/native` — 340 passed.
- `npm run build` — shared, SDK, WebGPU, web, and MCP builds passed; the static Workbench route was generated.
- `npm run lint` — passed without warnings.
- `/tmp/alter-full-product-py-env/bin/ruff check packages/engine/src tests/native scripts/reproduce-gpt2-public-evaluation.py` — passed after the final restore regression was added.
- `env ALTER_SKIP_RUNTIME_PROBE=1 npm run test:browser -w @alter/web` — 12 Landing/Workbench route, viewport, and light-scheme cases passed; axe WCAG 2.0/2.1 A/AA passed. Dark mode is not implemented.
- The public GPT-2 MCP optimize/export E2E passed 25 tests, with one separate fixture E2E skipped. It accepted two interventions, used 256 forward passes, exported/reloaded, and checked parity/history hashes.
- Reproduction command for that real MCP test (no checkpoint/data download):
  `env ALTER_MCP_RUN_PUBLIC_GPT2_E2E=1 ALTER_MCP_E2E_MODEL_PATH=/tmp/alter-public-optimization-2026-12-26/gpt2 ALTER_MCP_E2E_REQUEST_PATH=/tmp/alter-public-optimization-2026-12-26/experiment-7-reproduction/request.json ALTER_PYTHON=/tmp/alter-full-product-py-env/bin/python npm test -w @alter/mcp`. Request SHA-256: `c2b35dd258dcdf532d765596d1a17e680057be965426c6d48fbc74b416434d78`; result SHA-256: `f11d2d179e91dd3cae692e0a5d34655ef48f28a1d6d603d5aad0e47861b3db21`.
- The native restore command passed against the pinned pretrained GPT-2 export and restored the byte-identical original checkpoint. Separate `alter model evaluate` invocations then loaded both the exported checkpoint and restored original (3 CPU forward passes each, finite sequence NLL/perplexity output).
- Browser parity on the pinned GPT-2 checkpoint: exact tokenizer IDs in three tested prompts; maximum logit errors `0.0003052`, `0.0002441`, and `0.0001907`. Built Chromium 161 completed the Workbench comparison in 941.6 ms at the recorded estimated peak of 807,431,592 bytes under 1 GiB.
- `node --test tests/contracts/contracts.test.mjs` — 39 passed, including the maintained framework support matrix against its schema and shared/SDK validators.
- `git diff --check` passed after the final documentation consistency edits.

## Remaining work

- The Workbench cannot run native GPT-2 optimization or export a GPT-2
  checkpoint without a native interface. A no-terminal path needs a separately
  designed local companion or packaged app and its own security/browser tests.
- Undoing one history item and reevaluating the remaining intervention stack is
  unsupported. The current optimizer searches a new candidate pool instead of
  evaluating a caller-pinned stack, so it could choose the removed entry again.
  A safe feature needs a fixed-stack evaluator, a fresh held-out request, and
  versioned result/history provenance across the engine and shared surfaces.
- The optimizer does not optimize sequence NLL, accuracy, calibration, Brier,
  speed, memory, or model size. Fine-tuning, quantization, ROME/MEMIT, and
  domain-edit methods remain unsupported.
- TensorFlow/Keras, JAX/Flax, ONNX Runtime, MLX, and broad additional family
  support are not implemented. Keep the support matrix explicit; do not claim
  all-major-framework support.
- A protocol-locked positive replication remains open. The experiment is
  publicly reproducible from the feature branch, but the branch is not merged
  to `main`. Overall Definition of Done is not complete.

## Next handoff steps

1. Append the current implementation state, accepted-result caveat, restore
   verification, and remaining acceptance gaps to the Alter project page in
   Notion.
2. Keep framework-family expansion separate from this GPT-2 slice. The full
   Definition of Done remains open because the Workbench lacks the native
   optimizer/export workflow and one-entry undo is unsupported.

The full product implementation record is in
[`docs/memos/2026-12-26-alter-full-product-implementation.md`](../memos/2026-12-26-alter-full-product-implementation.md).
The original requested end state remains in
[`docs/memos/2026-12-26-alter-full-product-and-website-plan.md`](../memos/2026-12-26-alter-full-product-and-website-plan.md).
