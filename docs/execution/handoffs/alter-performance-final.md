# Final performance and resource audit

Agent: `/root/alter_performance_metrics`<br>
Role: bounded performance and resource audit<br>
Requested model: `gpt-6-luna`<br>
Effective model: not separately observable in the runtime<br>
Requested reasoning: `max` (highest supported Luna effort listed by the runtime)<br>
Effective reasoning: not separately observable in the runtime<br>
Task: Refresh final browser bundle measurements and sample one bounded local pretrained-model weight-masking run.<br>
Status: Completed<br>
Completed: 2026-12-18 02:50 UTC

## Measured results

### Browser distribution

The current `apps/web/dist` contains **11 files totaling 320,782 bytes** (raw file sizes; no gzip estimate). Inventory:

| File | Bytes |
| --- | ---: |
| `assets/analysis.worker-CYtvCT8D.js` | 38,266 |
| `assets/browser-engine-B1n2vtut.js` | 1,506 |
| `assets/contracts-l0sNRNKZ.js` | 1 |
| `assets/index-Bd6uN7Lf.css` | 18,847 |
| `assets/index-D321e6rg.js` | 8,593 |
| `assets/react-Bg9W9dCp.js` | 223,175 |
| `assets/Workbench-BcUooci0.js` | 23,175 |
| `dense-safetensors-v1.md` | 3,514 |
| `index.html` | 692 |
| `llms.txt` | 2,321 |
| `workbench/index.html` | 692 |

### Bounded native CLI experiment

One offline CPU run used the local `openai-community/gpt2` checkpoint pinned at Hub commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The checkpoint remained in `%TEMP%\alter-gpt2-openai-community-607a30d`; its post-run `model.safetensors` SHA256 was `248DFC3911869EC493C76E65BF2FCF7F615828B0254C12B473182F0F81D3A707`, matching the recorded Hub LFS hash.

The run used the prompt `The capital of France is`, positive target ` Paris`, negative target ` London`, `logit-difference`, and `weight-masking` on `transformer.h.0.mlp.c_fc.weight`, flat index `0`, mask value `0`. Limits were a 1,000,000,000-byte model cap, 64 context tokens, one example, two forward passes, and a 300-second timeout. Transformers and Hub offline mode were enabled. The Python backend ran on CPU.

- Alter-reported engine elapsed time: **3,480.137 ms**.
- Enclosing CLI process wall time: **4,460.050 ms** (single run, measured from immediately before process launch through process exit).
- Baseline logit difference: **2.7228546142578125**; masked logit difference: **2.7230606079101562**; delta: **+0.00020599365234375**.
- Target-token probability delta: **+0.000016201287508014**.
- Process-tree WorkingSet peak: **1,333,084,160 bytes (1,271.33 MiB)**. At the peak sample, the tree comprised Node 42,573,824 B, Python launcher 11,853,824 B, and Python 1,278,656,512 B. Summing per-process working sets may count shared pages more than once.
- The sampler targeted a 25 ms delay. It collected **139** process-tree memory samples with an observed mean interval of **31.991 ms** (range **24.344–46.093 ms**); the native process-tree membership snapshot was refreshed every 20 samples to limit measurement overhead. These are observed single-run samples, not a strict 25 ms cadence guarantee.
- Experiment artifact: `%TEMP%\alter-gpt2-openai-community-607a30d\real-gpt2-weight-mask-logitdiff-sampled25ms.alter.json`, ID `570b1b2a-d47a-4a77-8a25-d7343bfee548.alter`. `experiment verify` returned `valid: true`. Model and artifact are outside the repository.

This is one environment-specific run, not a benchmark or speed claim. It does not generalize to other models, devices, or machines.

## Reproduction

Run from the repository root in PowerShell with the pinned checkpoint already present in `%TEMP%`:

```powershell
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$modelRoot = Join-Path $env:TEMP 'alter-gpt2-openai-community-607a30d'
$artifact = Join-Path $modelRoot 'real-gpt2-weight-mask-logitdiff-sampled25ms.alter.json'
node packages/cli/bin/alter.js experiment run $modelRoot `
  --prompt 'The capital of France is' --target-token ' Paris' `
  --negative-token ' London' --metric logit-difference `
  --intervention weight-masking --tensor 'transformer.h.0.mlp.c_fc.weight' `
  --flat-index 0 --mask-value 0 --device cpu `
  --max-model-bytes 1000000000 --max-context 64 `
  --max-examples 1 --max-forward-passes 2 --timeout 300 `
  --output $artifact --json
node packages/cli/bin/alter.js experiment verify $artifact --json
```

For the sampled run, a PowerShell launcher sampled the Node process and descendants. Win32 Toolhelp32 snapshots refreshed descendant membership every 20 samples; `GetProcessMemoryInfo` read each currently tracked process's working set on every loop, followed by the requested 25 ms sleep. The observed intervals above include sampler and scheduler overhead.

## Configured limits and estimates

These values are configuration inspection, not measurements of available host memory or hard OS enforcement.

### Browser

- Combined selected model files: hard rejection above 3,000,000,000 bytes.
- Safetensors header preflight: 16 MiB per file, 32 MiB combined; at most 64 shards and 100,000 tensor entries.
- Dense-format execution parameters: 32 MiB total weights and biases.
- Conservative profile: 1 GiB CPU estimate, 512 MiB tracked Alter-owned GPU allocations, 128 context tokens, 8 evaluation examples, 16 forward passes, one concurrent experiment, 8 scan candidates, and 120 seconds per operation.
- The CPU and GPU estimates do not represent queried free memory. Browsers and GPU drivers can allocate outside Alter's accounting; already submitted GPU commands may finish after cancellation.
- This audit did not measure an actual browser GPU run or user-selected file-picker flow.

### Native engine

- Defaults include a 10 GiB model-file cap, 32 GiB declared CPU budget, zero GPU budget, 1,024 context tokens, 32 candidates, 128 examples, 256 forward passes, and a 30-minute operation deadline.
- The sampled experiment explicitly lowered limits to a 1,000,000,000-byte model cap, 64 context tokens, one example, two forward passes, and a 300-second deadline; the CPU budget remained the engine default of 32 GiB.
- These are engine-side checks and estimates, not an operating-system memory sandbox. The sampled Windows working set is a measurement of process memory observed by the sampler, not proof of a hard memory cap.

### MCP

- Defaults include a 10 GiB registered-model cap, an 8 GiB declared CPU budget, zero GPU budget, 1,024 context tokens, 8 examples, 96 forward passes, and a 120-second operation limit.
- Service limits include 32 sessions, 8 sessions per principal, 4 models per session, 128 total jobs, 4 concurrent jobs across sessions, 256 KiB requests, 1 MiB results, and 15-minute idle session expiration.
- The MCP service does not apply an operating-system memory limit. Its declared engine memory budget is not a process-level sandbox.

## Limitations

- Only one GPT-2 checkpoint and one short CPU weight-masking experiment were measured; results do not generalize to other models or machines.
- The memory peak is the maximum observed by a sampler, not a proof of peak allocation. The sampler's actual mean interval was about 32 ms despite a requested 25 ms delay.
- No end-to-end browser GPU, native file-picker, or browser artifact-download UI memory/performance measurement was performed.
- MCP memory isolation is not enforced by an OS-level limit.
- No product source or configuration was changed for this audit. The sampled run artifact and model files remain in the temporary directory and must not be committed.

## Bundle measurement status — 2026-12-18 03:27 UTC

The 320,782-byte inventory above describes the pre-redesign bundle only. The redesign and later polish changed the web sources after that measurement; a 323,065-byte intermediate redesign build was also measured before subsequent source edits. Neither number is the final current bundle size. The root clean build and verification matrix must record the final size before release.
