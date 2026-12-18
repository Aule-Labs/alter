# Native engine and CLI handoff

Agent: `alter-cli`<br>
Role: local Python engine and Node CLI<br>
Requested runtime: GPT-6 Luna Max; the runtime does not expose effective model or reasoning settings.<br>
State: implementation audited, extended, and verified locally. No commit or deployment was made by this agent.

## Implementation state

- The engine parses local Safetensors files and model directories, including shard indexes; rejects invalid headers, byte ranges, and escaping shard paths; provides bounded tensor metadata and deterministic sampled statistics. It preflights every shard's 8-byte header prefix before JSON parsing and caps individual headers at 16 MiB, aggregate headers at 32 MiB, shard count at 128, and total tensors at 50,000.
- Native execution loads local GPT-2 compatible checkpoints with `local_files_only=True`, Safetensors weights, and `trust_remote_code=False`. It supports target-token probability, logit difference, cross-entropy, and token-level perplexity on identical one-token-target inputs before and during one intervention.
- Supported interventions are MLP-channel ablation, attention-head value-projection ablation, layer contribution ablation, activation scaling, and reversible one-element weight masking. Selected intermediate captures report shape, dtype, mean, standard deviation, minimum, maximum, and L2 norm.
- Bounded MLP-channel, attention-head, and layer-component scans report ranked effects. Model, CPU/GPU, context, examples, forward passes, candidates, timeout, and cancellation controls are enforced at the native request boundary. Deadline and cancellation checks run after every forward pass, after each scan candidate, and before returning completed results. CLI `Ctrl+C` exits as cancelled.
- Experiment artifacts include model metadata, evaluation, intervention, budgets, results, elapsed time, and forward-pass count. Artifact verification and same-model comparison are available in the CLI. Python artifact validation matches the shared contract for strict object fields, schema version, ISO date-times, resource budgets, finite bounded probabilities, optional captures, measurement/metric consistency, and the `<experimentId>.alter` artifact ID.
- The shared result type, runtime validator, and artifact schema accept the actual optional `result.captures` shape. The MCP bridge now rebinds the native artifact ID and embedded result to the queued MCP experiment UUID before posting results.
- `@aule-labs/alter` is marked private and includes MIT metadata/license. Its README and help use source-checkout setup instructions; Windows commands match the default `py -3` launcher. No package was published.

## Verification

- `py -3 -m pytest -q tests/native` — 35 passed, including a local tiny GPT-2 run covering all four interventions and captures, deterministic mocked final-forward/scan deadline overruns, Safetensors preflight/count limits, and negative artifact-contract cases.
- `npm --workspace services/mcp test` — 12 passed, including the MCP artifact identity adapter regression; the command builds TypeScript before running the MCP tests.
- `npm test --workspace @aule-labs/alter` — 4 passed, including an end-to-end Node-to-Python Safetensors statistics check.
- `npm run build --workspace @alter/shared` — passed.
- `npm run build --workspace @alter/sdk` — passed.
- `node --test tests/contracts/contracts.test.mjs` — 5 passed, including captured activation acceptance and rejection checks.
- Draft 2020-12 validation of a capture-enabled artifact against `packages/shared/schemas/experiment-artifact.v1.schema.json` — passed.
- `python -m pip wheel --no-deps --no-build-isolation --wheel-dir $env:TEMP packages/engine` — passed; the wheel includes `alter_engine-0.1.0.dist-info/licenses/LICENSE`.
- `npm pack --dry-run --workspace @aule-labs/alter` — passed; preview contained `LICENSE`, `README.md`, `bin/alter.js`, and `package.json`. This was a dry run only.
- `node packages/cli/bin/alter.js doctor --json` — reports native backend available under the Windows CLI's `py -3` interpreter: Python 3.14.0, PyTorch 2.14.1+cu130, Transformers 4.57.3, Safetensors 0.7.0, CUDA available.

## Numerical execution evidence

The CLI and engine tests used a locally initialized, random-weight one-layer GPT-2 checkpoint (seed 17, vocabulary 4, hidden size 8, two attention heads, MLP size 16), with a local WordLevel tokenizer. Execution used the CPU backend and did not download a pretrained model. Every supported intervention produced a nonzero change:

| Intervention | Baseline target probability | Modified probability | Delta |
| --- | ---: | ---: | ---: |
| MLP channel 0 ablation, layer 0 | 0.23446764051914215 | 0.23446059226989746 | -7.048249244689941e-06 |
| Attention head 0 ablation, layer 0 | 0.23446764051914215 | 0.2345224767923355 | +5.4836273193359375e-05 |
| Layer 0 MLP contribution ablation | 0.23446764051914215 | 0.23455703258514404 | +8.939206600189209e-05 |
| Layer 0 attention activation scaled by 0.5 | 0.23446764051914215 | 0.23432636260986328 | -0.00014127790927886963 |

- CLI input `hello`, target token `world`; `experiment verify` accepted the generated artifact.
- A one-candidate MLP-channel scan completed 2 forward passes and reproduced the same delta for `mlp-channel-ablation/layer=0/neuron=0`.
- The generated run and scan files are under `C:\Users\Rangan Balaji\AppData\Local\Temp\alter-gpt2-a7a50763-5f46-4af0-9629-d79e9e287e1c`.

This agent's synthetic-model run verifies the local loading, forward-pass, intervention, scan, and artifact paths. The orchestrator later completed a separate CPU smoke run on a pinned public GPT-2 checkpoint, recorded below. CUDA was detected by the runtime, but inference verification used CPU.

## Limits and next work

- Native model execution remains limited to local GPT-2 compatible checkpoints with usable tokenizer files and Safetensors weights. Model-supplied code is disabled.
- Timeout and cancellation checks cannot interrupt a Transformers load already in progress or stop an individual PyTorch forward pass mid-call; they report overrun/cancellation immediately after that call returns.
- On this host, bare `python` resolves to `C:\Python314\python.exe`, which does not have Transformers or Safetensors. The CLI defaults to `py -3`, which has the verified native dependencies. Use `ALTER_PYTHON` to pin another interpreter and install the engine dependencies into that same interpreter.
- `py -3 -m ruff check packages/engine tests/native` could not run in this agent's configured Python 3.14 interpreter. A later security review ran Ruff 0.17.8 in an isolated environment and passed. At handoff time, this workspace was on branch `main` with uncommitted/untracked contents; root integration, private source push/CI, and redesign deployment remain separate follow-up work. npm publication and Render deployment remain deferred.

## Current metric and weight-masking checkpoint — 2026-12-18

The later native rerun passed `py -3 -m pytest -q tests/native` (50 tests), and the CLI suite passed 4/4. The pinned GPT-2 CPU run exercised weight masking on `transformer.h.0.mlp.c_fc.weight` at flat index 0 with replacement value 0 and logit difference for `Paris` versus `London`; the artifact passed `experiment verify`, and the checkpoint SHA-256 remained unchanged. Exact commands and numerical values are in [verification.md](../../testing/verification.md#pretrained-weight-masking-and-logit-difference-run).

At this 03:17 checkpoint, the earlier four MCP/metric findings had passing regressions and the pretrained GPT-2 weight-mask/logit-difference MCP E2E had passed; shared artifact-validator/scan findings and root integration were still pending. Those contract/scan/seed findings were later fixed and the 03:47 integrated matrix passed. After that run, two browser races were identified and remain under fix; see the final-audit checkpoint and current status. The static route is deployed at `TaxCollector23/ranganbalaji` commit `a5d3436d2069aa0073e919e30eb178051f80a7e0`; redesign redeployment, private GitHub push/CI, and public npm/Render deployment remain pending.


## 2026-12-18 separate public pretrained checkpoint smoke run

The orchestrator downloaded openai-community/gpt2 from commit 607a30d783dfa663caf39e06633721c8d4cfcd7e using the commit-pinned HTTPS endpoint, then verified model.safetensors SHA-256 against the Hugging Face Hub API LFS hash (prefix 248dfc, suffix d3a707). The Hugging Face model card labels the checkpoint pretrained and lists the MIT license. The checkpoint remained at %TEMP%\alter-gpt2-openai-community-607a30d; it is not in the repository.

Offline CPU commands from the repository root:

~~~powershell
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$modelRoot = Join-Path $env:TEMP 'alter-gpt2-openai-community-607a30d'
node packages/cli/bin/alter.js model inspect $modelRoot --json
node packages/cli/bin/alter.js experiment run $modelRoot --prompt 'The capital of France is' --target-token ' Paris' --intervention mlp-channel-ablation --layer 0 --channel 0 --device cpu --max-model-bytes 1000000000 --max-context 64 --max-examples 1 --max-forward-passes 2 --timeout 300 --output (Join-Path $modelRoot 'real-gpt2-ablation.alter.json') --json
node packages/cli/bin/alter.js experiment verify (Join-Path $modelRoot 'real-gpt2-ablation.alter.json') --json
~~~

Inspection reported GPT-2, 137,022,720 parameters, 160 tensors, and 550,959,737 model bytes. The 1-example, 2-forward run took 3432.187 ms and changed target-token probability from 0.03224492073059082 to 0.03393387421965599 (delta +0.0016889534890651703). Artifact e25d643f-7294-406b-8aa0-db65b421cde7.alter passed verification. This is a bounded compatibility smoke test, not a quality benchmark or evidence of CUDA execution.

## Latest integration follow-up — 2026-12-18 03:27 UTC

The later pinned pretrained weight-masking/logit-difference run also passed artifact verification; its details and exact command are in [verification.md](../../testing/verification.md#pretrained-weight-masking-and-logit-difference-run). The real MCP-to-engine E2E passed separately and is recorded in [test results](../TEST-RESULTS.md).

The latest native suite passed 54 tests after rejecting negative tensor-statistics seeds. This was a focused component run; the full root verification matrix is still pending. The real MCP-to-engine E2E and pinned pretrained CPU artifact both passed verification. New shared-contract edge cases found by the security recheck remain open; no package was published and no deployment was made by this agent.
