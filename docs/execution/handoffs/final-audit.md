# Independent integrated audit handoff

Agent: `final_audit` (GPT-6 Luna xhigh requested; effective settings are not observable)<br>
Updated: 2026-12-18 01:42 UTC<br>
Scope: integrated browser, native engine/CLI, MCP service and bridge, contracts, CI, packaging, and deployment documentation. This handoff records a read-only source audit and verification runs; it does not commit code.

## Integrated verification

On the current workspace revision:

- `npm run lint` — passed, no warnings.
- `npm run build` — passed for shared, SDK, WebGPU, browser app, and MCP.
- `npm test` — passed 38 tests: 5 contract, 4 CLI, 17 browser/WebGPU, and 12 MCP.
- `py -3 -m pytest -q tests/native` — passed 29 tests.
- `npm audit --json` — 0 vulnerabilities.
- `npm audit --prefix ..\ranganbalaji-inspection\web\landing` — 0 vulnerabilities.
- `npm pack --dry-run --workspace @aule-labs/alter` — passed; package preview contained the executable, README, package manifest, and MIT license. No publication occurred.

The final browser selected-file workflow has not been manually run in a browser after the Dense Safetensors follow-up. Unit tests exercise CPU reference parity and a mocked WebGPU device. Previous browser evidence covers the bundled fixture on a real local WebGPU adapter.

## Real MCP-to-engine run

This run used the official `@modelcontextprotocol/sdk` `Client` and `StreamableHTTPClientTransport`, a local `AlterMcpService` with `createAlterMcpHttpServer` bound to an ephemeral `127.0.0.1` port, and the real local bridge subprocess. The MCP HTTP call path was real; service state and the API key existed only in this process.

Bridge invocation:

```text
node services/mcp/dist/bridge.js --url http://127.0.0.1:<ephemeral-port> --model "C:/Users/Rangan Balaji/AppData/Local/Temp/alter-gpt2-a7a50763-5f46-4af0-9629-d79e9e287e1c"
```

The local model fixture was created for the earlier native engine verification. It is a tiny, randomly initialized, one-layer GPT-2-compatible Safetensors model (seed 17, vocabulary 4, hidden size 8, two attention heads, MLP size 16) with local tokenizer files. Its native inference had already been verified on CPU; this run newly verified the MCP/bridge path. The fixture is under the operating-system temporary directory and was not modified or deleted by this audit.

The official MCP client performed `alter_list_sessions`, `alter_get_model_info`, `alter_create_experiment`, `alter_run_experiment`, polled `alter_get_experiment_status`, then called `alter_get_experiment_result` and `alter_export_experiment`.

Exact experiment request (the session and model IDs are per-run opaque identifiers):

```json
{
  "backend": "pytorch-cpu",
  "evaluation": {
    "metric": "target-token-probability",
    "examples": [{ "inputText": "hello", "targetText": "world" }]
  },
  "intervention": {
    "kind": "mlp-channel-ablation",
    "layer": 0,
    "neuron": 0
  },
  "resourceBudget": {
    "maxModelBytes": 10737418240,
    "maxCpuBytes": 8589934592,
    "maxGpuBytes": 0,
    "maxContextTokens": 1024,
    "maxBatchSize": 1,
    "maxCandidateComponents": 32,
    "maxEvaluationExamples": 8,
    "maxForwardPasses": 96,
    "maxOperationMs": 120000,
    "maxConcurrentExperiments": 1
  }
}
```

The request completed with one real CPU baseline and one modified forward pass. Full MCP result:

```json
{
  "schemaVersion": "1.0",
  "experimentId": "39764572-3819-4add-87ae-1f98461a7c2f",
  "status": "completed",
  "baseline": {
    "metric": "target-token-probability",
    "value": 0.23446764051914215,
    "examples": [{
      "inputText": "hello",
      "targetTokenId": 2,
      "targetTokenText": "world",
      "probability": 0.23446764051914215,
      "topTokenId": 1,
      "topTokenText": "hello"
    }]
  },
  "modified": {
    "metric": "target-token-probability",
    "value": 0.23446059226989746,
    "examples": [{
      "inputText": "hello",
      "targetTokenId": 2,
      "targetTokenText": "world",
      "probability": 0.23446059226989746,
      "topTokenId": 1,
      "topTokenText": "hello"
    }]
  },
  "metrics": {
    "baselineMean": 0.23446764051914215,
    "modifiedMean": 0.23446059226989746,
    "deltaMean": -0.000007048249244689941,
    "meanAbsoluteDelta": 0.000007048249244689941
  },
  "evidence": "Target-token probability measured on the same tokenized evaluation inputs before and during the intervention.",
  "warnings": [],
  "limitations": [
    "Target-token probability measures next-token behavior for the supplied examples; it does not establish a broad capability or a complete mechanism.",
    "The native backend currently executes local GPT-2 compatible models only and does not execute model-supplied code.",
    "maxOperationMs is checked between native operations; it cannot interrupt a Transformers model or tokenizer load already in progress."
  ],
  "elapsedMs": 3166.775
}
```

The exported artifact, before the identity fix, was:

```json
{
  "schemaVersion": "1.0",
  "alterVersion": "0.1.0",
  "artifactId": "e2653450-fadf-4567-a557-40e2ae245b15.alter",
  "createdAt": "2026-12-18T01:41:39Z",
  "completedAt": "2026-12-18T01:41:39Z",
  "model": {
    "modelId": "mdl_0a43fc2b6900e77ea34c64c9432ca27b",
    "architecture": "gpt2",
    "fingerprint": "manifest-sha256:281aa178d4dc3b99a3df3e375dbe7e51c027406a44a60195314804d5ba194285"
  },
  "backend": "pytorch-cpu",
  "evaluation": {
    "examples": [{ "inputText": "hello", "targetText": "world" }],
    "metric": "target-token-probability"
  },
  "interventions": [{ "kind": "mlp-channel-ablation", "layer": 0, "neuron": 0 }],
  "resourceBudget": {
    "maxModelBytes": 10737418240,
    "maxCpuBytes": 8589934592,
    "maxGpuBytes": 0,
    "maxContextTokens": 1024,
    "maxBatchSize": 1,
    "maxCandidateComponents": 32,
    "maxEvaluationExamples": 8,
    "maxForwardPasses": 96,
    "maxOperationMs": 120000,
    "maxConcurrentExperiments": 1
  },
  "result": {
    "schemaVersion": "1.0",
    "experimentId": "39764572-3819-4add-87ae-1f98461a7c2f",
    "status": "completed",
    "baseline": {
      "metric": "target-token-probability",
      "value": 0.23446764051914215,
      "examples": [{ "inputText": "hello", "targetTokenId": 2, "targetTokenText": "world", "probability": 0.23446764051914215, "topTokenId": 1, "topTokenText": "hello" }]
    },
    "modified": {
      "metric": "target-token-probability",
      "value": 0.23446059226989746,
      "examples": [{ "inputText": "hello", "targetTokenId": 2, "targetTokenText": "world", "probability": 0.23446059226989746, "topTokenId": 1, "topTokenText": "hello" }]
    },
    "metrics": {
      "baselineMean": 0.23446764051914215,
      "modifiedMean": 0.23446059226989746,
      "deltaMean": -0.000007048249244689941,
      "meanAbsoluteDelta": 0.000007048249244689941
    },
    "evidence": "Target-token probability measured on the same tokenized evaluation inputs before and during the intervention.",
    "warnings": [],
    "limitations": [
      "Target-token probability measures next-token behavior for the supplied examples; it does not establish a broad capability or a complete mechanism.",
      "The native backend currently executes local GPT-2 compatible models only and does not execute model-supplied code.",
      "maxOperationMs is checked between native operations; it cannot interrupt a Transformers model or tokenizer load already in progress."
    ],
    "elapsedMs": 3166.775
  },
  "resourceUsage": { "elapsedMs": 3166.775, "forwardPasses": 2 },
  "warnings": [],
  "limitations": [
    "Target-token probability measures next-token behavior for the supplied examples; it does not establish a broad capability or a complete mechanism.",
    "The native backend currently executes local GPT-2 compatible models only and does not execute model-supplied code.",
    "maxOperationMs is checked between native operations; it cannot interrupt a Transformers model or tokenizer load already in progress."
  ]
}
```

### Finding from the real bridge path

The job result was rewritten to MCP's `experimentId`, but the native CLI's artifact identifier was not. The exported artifact therefore had ID `e2653450-fadf-4567-a557-40e2ae245b15.alter` while its embedded `result.experimentId` was `39764572-3819-4add-87ae-1f98461a7c2f`. This is an integration mismatch missed by the protocol test's hand-authored fixture. The bridge owner was asked to set the exported artifact ID to `${job.experimentId}.alter` and add a real bridge-level regression; rerun this same cross-component check after the patch.

## Other actionable findings sent to owners

- Native wall-clock enforcement checks the deadline before each forward pass but does not check immediately after the final pass. A slow final PyTorch call can exceed `maxOperationMs` and still return a completed result. Add a post-operation check and regression test; scan should enforce the deadline after each candidate.
- Safetensors headers permit 100 MiB per browser file and 64 MiB per native shard. Browser aggregate header size is checked only after each file has already been read, decoded, parsed, and converted into descriptor/interval arrays. A single high-descriptor-count header can expand memory several-fold. Add preflight aggregate header limits and explicit shard/tensor-count bounds.
- Browser artifact download revokes the object URL immediately after `anchor.click()`, which can race asynchronous download handling. Defer revocation and exercise export in a browser.

## Cleanup

The MCP API key was an ephemeral random test value and was not printed or saved. The loopback service was closed, the official MCP client was closed, the bridge received SIGTERM and exited, the bridge deleted its temporary per-job workspace and closed its session, and the service's in-memory state was discarded. No repo source files were changed by the test. The pre-existing model fixture and its native verification files were left untouched in the OS temp directory.

## 2026-12-18 MCP rerun after bridge identity fix

Updated: 2026-12-18 01:50 UTC. Repeated the same real local bridge test after `bindArtifactToQueuedExperiment` was added. The official SDK client called the authenticated local Streamable HTTP MCP endpoint, registered the existing tiny GPT-2 fixture through the bridge, queued `alter_create_experiment` / `alter_run_experiment`, fetched the result and exported the artifact. The fixed bridge output now satisfies `artifactId === result.experimentId + ".alter"`.

Run IDs: session `33018422-bbe2-49ab-a7f8-da0339be5583`; model `mdl_10521d16c932537b4f8dc4b6da0adac7`; experiment `e7efa294-8063-4459-a668-77f4f7bee1ae`; job `a14ecfe3-b472-4e0e-a0e7-8d93365b0098`; ephemeral service URL `http://127.0.0.1:51741`.

Experiment outcome:

```json
{
  "schemaVersion": "1.0",
  "experimentId": "e7efa294-8063-4459-a668-77f4f7bee1ae",
  "status": "completed",
  "baseline": { "metric": "target-token-probability", "value": 0.23446764051914215, "examples": [{ "inputText": "hello", "targetTokenId": 2, "targetTokenText": "world", "probability": 0.23446764051914215, "topTokenId": 1, "topTokenText": "hello" }] },
  "modified": { "metric": "target-token-probability", "value": 0.23446059226989746, "examples": [{ "inputText": "hello", "targetTokenId": 2, "targetTokenText": "world", "probability": 0.23446059226989746, "topTokenId": 1, "topTokenText": "hello" }] },
  "metrics": { "baselineMean": 0.23446764051914215, "modifiedMean": 0.23446059226989746, "deltaMean": -0.000007048249244689941, "meanAbsoluteDelta": 0.000007048249244689941 },
  "evidence": "Target-token probability measured on the same tokenized evaluation inputs before and during the intervention.",
  "warnings": [],
  "limitations": [
    "Target-token probability measures next-token behavior for the supplied examples; it does not establish a broad capability or a complete mechanism.",
    "The native backend currently executes local GPT-2 compatible models only and does not execute model-supplied code.",
    "maxOperationMs is checked between native operations; it cannot interrupt a Transformers model or tokenizer load already in progress."
  ],
  "elapsedMs": 3360.044
}
```

Corrected exported artifact identity and values:

```json
{
  "schemaVersion": "1.0",
  "alterVersion": "0.1.0",
  "artifactId": "e7efa294-8063-4459-a668-77f4f7bee1ae.alter",
  "createdAt": "2026-12-18T01:49:38Z",
  "completedAt": "2026-12-18T01:49:38Z",
  "model": {
    "modelId": "mdl_10521d16c932537b4f8dc4b6da0adac7",
    "architecture": "gpt2",
    "fingerprint": "manifest-sha256:281aa178d4dc3b99a3df3e375dbe7e51c027406a44a60195314804d5ba194285"
  },
  "backend": "pytorch-cpu",
  "evaluation": { "examples": [{ "inputText": "hello", "targetText": "world" }], "metric": "target-token-probability" },
  "interventions": [{ "kind": "mlp-channel-ablation", "layer": 0, "neuron": 0 }],
  "resourceBudget": {
    "maxModelBytes": 10737418240,
    "maxCpuBytes": 8589934592,
    "maxGpuBytes": 0,
    "maxContextTokens": 1024,
    "maxBatchSize": 1,
    "maxCandidateComponents": 32,
    "maxEvaluationExamples": 8,
    "maxForwardPasses": 96,
    "maxOperationMs": 120000,
    "maxConcurrentExperiments": 1
  },
  "result": {
    "schemaVersion": "1.0",
    "experimentId": "e7efa294-8063-4459-a668-77f4f7bee1ae",
    "status": "completed",
    "baseline": { "metric": "target-token-probability", "value": 0.23446764051914215, "examples": [{ "inputText": "hello", "targetTokenId": 2, "targetTokenText": "world", "probability": 0.23446764051914215, "topTokenId": 1, "topTokenText": "hello" }] },
    "modified": { "metric": "target-token-probability", "value": 0.23446059226989746, "examples": [{ "inputText": "hello", "targetTokenId": 2, "targetTokenText": "world", "probability": 0.23446059226989746, "topTokenId": 1, "topTokenText": "hello" }] },
    "metrics": { "baselineMean": 0.23446764051914215, "modifiedMean": 0.23446059226989746, "deltaMean": -0.000007048249244689941, "meanAbsoluteDelta": 0.000007048249244689941 },
    "evidence": "Target-token probability measured on the same tokenized evaluation inputs before and during the intervention.",
    "warnings": [],
    "limitations": [
      "Target-token probability measures next-token behavior for the supplied examples; it does not establish a broad capability or a complete mechanism.",
      "The native backend currently executes local GPT-2 compatible models only and does not execute model-supplied code.",
      "maxOperationMs is checked between native operations; it cannot interrupt a Transformers model or tokenizer load already in progress."
    ],
    "elapsedMs": 3360.044
  },
  "resourceUsage": { "elapsedMs": 3360.044, "forwardPasses": 2 },
  "warnings": [],
  "limitations": [
    "Target-token probability measures next-token behavior for the supplied examples; it does not establish a broad capability or a complete mechanism.",
    "The native backend currently executes local GPT-2 compatible models only and does not execute model-supplied code.",
    "maxOperationMs is checked between native operations; it cannot interrupt a Transformers model or tokenizer load already in progress."
  ]
}
```

Cleanup repeated successfully: closed client and service, sent SIGTERM to bridge and observed exit/session closure, and left the pre-existing model unchanged. The random API key was not logged or saved.

## Independent final audit — 2026-12-18 02:24 UTC

I inspected current source in the native engine, Safetensors readers, WebGPU worker, MCP HTTP/service/bridge, shared contracts, CLI package, and browser UI. I also reviewed the complete mandate acceptance sections and the existing implementation handoffs. I did not edit product source, deploy, publish, or commit.

### Fresh verification

- `npm run lint` — passed.
- `npm run build` — passed for shared, SDK, WebGPU, browser app, and MCP. The Vite app emitted 46 modules; the largest React chunk was 223.18 kB (69.22 kB gzip), and the analysis worker was 37.19 kB.
- `npm test` — passed 42 tests: 5 contract, 4 CLI, 21 browser/WebGPU, and 12 MCP.
- `py -3 -m pytest -q tests/native` — passed 35 tests. This supersedes the stale 29 and 34 counts in earlier checkpoints.
- `npm audit --json` — 0 vulnerabilities.
- `npm audit --prefix ..\ranganbalaji-inspection\web\landing --json` — 0 vulnerabilities.
- `npm pack --dry-run --workspace @aule-labs/alter` — passed; 4 package files, 3.8 kB tarball preview. No package was published.
- `codex app-server --print-startup-config --strict-config` — passed.
- `py -3 -m ruff check packages/engine tests/native` — passed with Ruff 0.17.8 in an isolated temporary virtual environment; no project dependencies were changed.

The complete JavaScript and native test runs are from this audit checkpoint. The docs and Notion may have newer updates, but the repo has no commits yet at this checkpoint.

### Source audit findings

- Native execution loads only local files, uses `local_files_only=True`, `use_safetensors=True`, and `trust_remote_code=False`. It estimates memory, checks cancellation and operation limits after model forwards, and removes intervention/capture hooks in `finally` blocks.
- Native Safetensors parsing validates model-directory paths, caps config/index JSON at 2 MiB, preflights shard headers before decoding, caps each header at 16 MiB and combined headers at 32 MiB, and caps shards/tensors. Checked dimension and byte arithmetic is used before tensor data reads.
- Browser selection applies the combined 3,000,000,000-byte bound before reading headers. Safetensors headers are prefetched with an 8-byte read before parsing, with 16 MiB per file, 32 MiB aggregate, 64-shard, and 100,000-tensor limits. Browser execution is explicitly limited to the documented F32 `alter-dense-safetensors-v1` format and at most 32 MiB of mapped weights; other Safetensors are inspection-only.
- MCP requests use API keys and per-session bridge tokens; API/session authorization and opaque model IDs are enforced. The server bounds request/result size, active sessions, queues and jobs, validates bridge results, expires state, and rejects late completions. The bridge requires HTTPS for non-loopback service URLs, uses argument-array process spawning, and keeps model paths local to the user-started bridge. Key revocation by environment removal plus service restart is documented.
- Source scan found no `dangerouslySetInnerHTML`, browser-side network submission path, or credential pattern in the inspected source files. The browser uses worker-based local file processing; network calls found in code belong to the MCP bridge/client path.
- No high-severity exploitable finding was identified in the reviewed paths. This is a source audit, not a penetration test.

### End-to-end numerical evidence

The real official TypeScript MCP client → Streamable HTTP service → local bridge → Python engine run is recorded in the rerun section above. It completed a CPU forward pass and intervention on a locally generated, seed-17, one-layer GPT-2-compatible fixture; the exported artifact ID was corrected to `${experimentId}.alter` and the embedded result ID matched. For the `hello` → `world` example, target-token probability changed from `0.23446764051914215` to `0.23446059226989746` (delta `-0.000007048249244689941`). The native CLI handoff records all four supported intervention types changing this metric on the same synthetic fixture.

The real pretrained-model acceptance is now covered by a second, direct CLI run on `openai-community/gpt2`, pinned by the implementation owner to Hub commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The official Hugging Face model page identifies the checkpoint as pretrained and lists the MIT license ([model card](https://huggingface.co/openai-community/gpt2)). The local `model.safetensors` is 548,105,171 bytes and its independently computed SHA-256 is `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`; CLI inspection reports GPT-2, 137,022,720 parameters, 160 tensors, and 550,959,737 bytes total model-directory size. An offline CPU experiment used input `The capital of France is`, target ` Paris`, and layer 0 MLP channel 0 ablation. Baseline target probability was `0.03224492073059082`; modified was `0.03393387421965599`; delta was `+0.0016889534890651703`; two forward passes took `3432.187 ms`. I independently ran `experiment verify` on `real-gpt2-ablation.alter.json`; it returned `valid: true`, artifact ID `e25d643f-7294-406b-8aa0-db65b421cde7.alter`. The model is in OS Temp, outside the repository. This is one short behavioral measurement, not evidence of broad capability or mechanism discovery.

The browser worker has numerical tests with a mocked WebGPU device and the app has previously run the bundled deterministic fixture on a real local WebGPU adapter. The selected-model file-picker-to-export UI path was not manually verified in this session because the user stopped Computer Use. The deferred object URL revocation is unit-tested, but it is not a substitute for that UI check.

### Prompt items not implemented in this initial surface

This section records the 02:24 pre-extension audit only; its current-tense statements are historical. See the superseding checkpoint at the end of this handoff.

- The core engine, contracts, CLI, and MCP currently expose four reversible interventions: MLP-channel ablation, attention-head ablation, component contribution ablation, and activation scaling. The prompt's separate weight-masking intervention is not implemented in `packages/shared/src/types.ts` or `packages/engine/src/alter_engine/experiments.py`.
- The native evaluation contract accepts only `target-token-probability`. It computes probability deltas/absolute deltas, but does not accept logit difference, cross-entropy, perplexity, or distribution divergence as primary metrics. This is explicit in `packages/shared/src/types.ts` and the engine metric guard.
- Browser execution is a documented, narrow F32 Dense network format, not the GPT-2 transformer used by the native engine. Current browser numerical tests compare the WebGPU worker path to a CPU reference with a mocked device; they do not establish native/browser parity for the same model as described in the mandate's parity section.

These omissions are accurately scoped in the UI/docs as unsupported or inspection-only, but they remain deviations from literal completion of every listed feature in mandate Sections 9.9, 9.11, and 19.6. Do not claim those subitems are implemented unless they are added or the final scope explicitly defers them.

### Delivery state and limits

- The Alter source repository is verified private, but this checkout still has no commits or push at the time of this audit. Do not mark GitHub delivery complete until the reviewed source is pushed and CI is checked.
- The production refresh was verified at an earlier checkpoint from site commit `a44d72e25be357aacd0ece56003d6d08c78eeede`; it was superseded by the later deployed commit `a5d3436d2069aa0073e919e30eb178051f80a7e0`, recorded below.
- Render deployment and npm publication remain intentionally deferred by the mandate.
- The source repo push/CI and selected-browser-model UI/export verification remain open. Earlier verification counts in this handoff are historical checkpoints.

## Superseding feature and delivery checkpoint — 2026-12-18 03:17 UTC

The earlier “Prompt items not implemented in this initial surface” section describes the pre-extension state and is superseded for native/shared/CLI implementation. Reversible one-element weight masking and target-token probability, logit-difference, cross-entropy, and token-level perplexity are now present. The latest reported component results are 50 native tests, 9 contract tests, 4 CLI tests, 24 browser/WebGPU tests, and 17 MCP tests. The shared browser/native parity fixture passed 8 browser-file tests and 1 native PyTorch parity test; browser execution uses a mocked adapter. The root verification matrix is in progress, so these are not final integrated totals.

A real pretrained GPT-2 MCP-to-engine run also passed with weight masking plus logit difference. `node scripts/verify-mcp-engine-e2e.mjs` used the official MCP SDK, Streamable HTTP service, local bridge, Python engine, artifact export, and CLI verification. Experiment `5e451e3a-6555-4e61-b959-f488aa93dab0` exported `5e451e3a-6555-4e61-b959-f488aa93dab0.alter`; verification returned valid with matching IDs. Baseline logit difference was 2.7228546142578125; modified was 2.7230606079101562; delta was +0.00020599365234375. This is one bounded pretrained run, not general model validation. The protocol test suite itself still supplies bridge output manually.

The earlier four MCP/metric integration findings now have passing regression coverage in contracts 9/9 and MCP 17/17. A final independent review found additional TypeScript artifact-validator gaps (incorrect artifact IDs, arbitrary result metric aggregates, and mismatched modified-example input text) and MCP scan-output gaps (baseline metric, signed absolute change, relative change, and candidate metric agreement). Root is adding regression coverage; contract/parity and scan-output acceptance remain pending. Root's full test/build/lint/audit matrix is active. The source repository remains private and unpushed; CI is unverified.

The currently deployed static site is `TaxCollector23/ranganbalaji` commit `a5d3436d2069aa0073e919e30eb178051f80a7e0`, with Vercel success and live route/asset checks. The web agent reports that final polish fixes and its latest build passed; root's matrix must confirm the final browser count and exact bundle size. Static redeploy and live checks for the redesigned page remain pending. Render and npm publishing remain deferred. The user stopped Computer Use, so selected-file picker/download UI is not manually verified.

## Focused follow-up results — 2026-12-18 03:32 UTC

Root reports focused regressions passing: contracts 10/10 for the previously identified artifact ID/aggregate/example-alignment findings; MCP 18/18 for scan-output consistency; native pytest 54 passed after the negative tensor-statistics seed fix. Ruff's module and executable were unavailable. These checks do not close the full integration matrix.

The security recheck then identified six additional shared-contract edge cases that remain open: candidate intervention shape and required metrics, tensor-name length, cross-entropy subnormal parity, strict date handling, specification root extras, and deeper nested extras/model-ID binding. The security agent is assigned to close these. Web reliability review and final browser tests remain open; no final bundle size or redesign deployment is verified.

## Integrated matrix and later browser findings — 2026-12-18 03:47–03:49 UTC

The 03:47 integrated matrix passed `npm test` 65/65, build, lint (exit 0 with one unused-variable warning), audit (0 vulnerabilities/262 dependencies), and native pytest 54/54. The six contract edge cases were implemented and passed in the 12-test contract suite; MCP passed 19/19. The tested browser distribution measured 323,040 bytes/11 files; local preview returned HTTP 200 for `/alter-ai/` and `/alter-ai/workbench/`.

After that matrix, the root audit found two races: concurrent model inspections can install a stale model, and tensor statistics can complete after model unload. These are active and need regression coverage plus another browser/full matrix run and bundle measurement. The 03:47 build is pre-fix and must not be deployed. The current public site remains on commit `a5d3436d2069aa0073e919e30eb178051f80a7e0`; source push, CI, and redesigned deployment remain pending.

## Final delivery checkpoint — 2026-12-18 04:13 UTC

The later race fixes and remaining shared-contract/MCP regressions are implemented and covered. The integrated local matrix passed 70 JavaScript tests, 54 native tests, build, lint, and the dependency audit (0 vulnerabilities across 262 dependencies). GitHub Actions run `50222350473` passed both JavaScript and native jobs, including Ruff. The source repository is private at commit `1df9843808284d2f58c963b0f915ce813f5982a8`; the redesigned static site is deployed at `TaxCollector23/ranganbalaji` commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`. Both Vercel production deployments and live route/asset checks passed. The existing Notion page records the passing CI checkpoint. Render deployment and npm publication remain deferred. Manual selected-file picker/download and physical browser GPU verification remain unverified because the user stopped Computer Use.
