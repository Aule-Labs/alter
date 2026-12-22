# Native runner and family adapter verification

## Scope

The local native runner uses protocol `1.0` over JSON Lines on stdin/stdout. It
does not open a socket, fetch a remote checkpoint, or enable
`trust_remote_code`. Requests identify a local model path. Responses include
the engine, Python, PyTorch, Transformers, and Safetensors versions; requested
and actual devices; parameter dtype; model file SHA-256 digests; and the
Safetensors manifest fingerprint. Model shards are hashed in 1 MiB chunks
after local size and format checks. Each JSON request is capped at 256 KiB,
matching the shared runtime-limits v1 request value. Reads are bounded to one
cap plus one character. An oversized line with its newline already in that
read is rejected and the next line can run; an oversized unterminated line is
rejected and the stdio session closes immediately instead of waiting to drain
attacker-controlled input. Browser worker messages use structured-clone Blob
and typed-array data and do not have this serialized JSON-line cap.

The runner and native Tier 0 reader share 16 MiB per-header, 32 MiB aggregate
header, 1 MiB config/index JSON, and 120,000 ms operation caps. The runner
includes preflight/hash time in that deadline and clamps any longer experiment
budget to the remaining duration. The legacy standalone native CLI keeps its
separate 30-minute experiment budget. Browser shard/tensor limits remain
64/100,000; native metadata shard/tensor limits remain 128/50,000. Native and
browser metadata reader override parameters are upper-bounded by shared v1.

Native experiment loading retains the GPT-2 intervention boundary. Family
adapters for GPT-2, Llama, Mistral, Qwen2, and GPT-NeoX/Pythia load local
Safetensors through Transformers and map the shared canonical hook vocabulary
to family modules. Their fixture parity status validates a deterministic
Transformers reference comparison only. It does not enable experiments or
represent a pretrained-checkpoint check for Llama, Mistral, Qwen2, or
GPT-NeoX/Pythia.

Before Transformers allocates local family weights, the adapter estimates
construction bytes from validated config dimensions and Safetensors headers,
then compares that estimate with measured available host RAM. It uses the
Unix `sysconf` available-page count first, then falls back to
`psutil.virtual_memory().available`. The native extra includes psutil for
platforms where `sysconf` cannot report available pages. If neither source returns a valid measurement, loading
fails with `MEMORY_BUDGET_EXCEEDED`; the 32 GiB adapter ceiling is only an
upper policy bound and never stands in for measured RAM. This check is an
admission estimate, not a measured peak-memory guarantee.

## CPU fixture parity

Environment: Python 3.12.8 locally and Python 3.12.16 in CI. Native CI
dependencies are pinned in `packages/engine/requirements-verification.txt` to
PyTorch 2.16.0; CI installs it from the official CPU-only index before the
remaining dependencies (the macOS wheel omits the local `+cpu` suffix, so tests
assert `torch.version.cuda is None`),
Transformers 4.57.6, Safetensors 0.8.0, and tokenizers 0.22.2. The full native
verification suite requires Python 3.12 or newer; the engine package itself
continues to declare Python 3.11 or newer.
Each row uses a synthetic one-layer Transformers model assigned fixed
parameters by `integer-formula-v1`, then saved locally as Safetensors (GPT-2
uses two layers). This avoids PyTorch RNG differences across CPU wheel builds
and machine architectures while preserving strict golden file hashes. For
each parameter in Transformers `named_parameters()` order, the initializer
computes `phase = (i*97 + i*i*17 + parameter_index*193 + seed*271) % 8191`
and sets `value = (phase - 4095) / 131072`. For parameters whose name ends in
`weight` and contains `norm`, `.ln_`, or `layernorm` (case-insensitive), it
adds `1.0` to each value. The division is an exact binary fraction. The seed
remains recorded per fixture and affects every assigned value. The local
adapter is compared with the in-memory Transformers reference on token IDs
`[1, 2, 3, 4]`. Top-5 token sets must agree at every output position. The
absolute tolerance is `1e-6` for logits and all captured hooks.

| Family | Safetensors SHA-256 | Hooks captured | Max logit error | Top-5 agreement | Max hook error |
| --- | --- | ---: | ---: | ---: | ---: |
| GPT-2, 2 layers | `1a93c6ba8191b38d2d28640b07d4712a159340106890171878bdecbaf9d1e2c0` | 17 | 0.0 | 1.0 | 0.0 |
| Llama, `attention_bias=false` | `152cf6e8790a6b8fcbafc42e57302924b9d3d2e0ac9f1f569df6563a570675ff` | 10 | 0.0 | 1.0 | 0.0 |
| Llama, `attention_bias=true` | `7058d24440a084f61ac7535b40025d3f3361e38da2421501a827154b3ec777e0` | 10 | 0.0 | 1.0 | 0.0 |
| Mistral, bias-free Q/K/V | `152cf6e8790a6b8fcbafc42e57302924b9d3d2e0ac9f1f569df6563a570675ff` | 10 | 0.0 | 1.0 | 0.0 |
| Qwen2, GQA, `rope_theta=10,000` | `0c73735147c4509bea7b7f88e9e24fecb653eadc22e3c094ecdad9bc5a1e25eb` | 10 | 0.0 | 1.0 | 0.0 |
| Qwen2, GQA, `rope_theta=50,000` | `0c73735147c4509bea7b7f88e9e24fecb653eadc22e3c094ecdad9bc5a1e25eb` | 10 | 0.0 | 1.0 | 0.0 |
| GPT-NeoX (`gpt_neox`) | `9967b39c6253b4fc4ad5fb78c447796bcded9c20e3e75a1c2e00d074e863d79d` | 10 | 0.0 | 1.0 | 0.0 |

The pinned test fixture file is
`tests/native/fixtures/family-adapter-reference.v1.json`. It stores the
library versions, config and weight hashes, generated fixture revision hash,
seeded config, the full `integer-formula-v1` definition, explicit prompt token
IDs (no tokenizer is used), final position logits, and selected hidden-state
values at every canonical hook.
The expected outputs were generated from the Hugging Face Transformers
reference in the pinned environment. Tolerance is `1e-6`: these are float32
CPU comparisons of the same deterministically initialized reference model and
its Safetensors reload,
so the test allows small serialization/operation round-off while remaining far
tighter than fp16 tolerances. All named hook errors are zero in this run.
GPT-2 captures the
global hooks and layer-scoped `resid_pre`, `attn_in`, `attn_out`,
`attn_pattern`, `mlp_in`, `mlp_out`, and `resid_post` for both layers. Each
one-layer case captures all ten canonical names. These hashes
identify only the generated weight files; their configs and model types are
separate. Llama and Mistral happen to share a deterministic weight-file digest
for these same-shaped bias-free fixtures. Transformers 4.57.6's Qwen2
implementation creates Q/K/V projections with bias unconditionally; its
configuration has no bias toggle, so the tests assert those parameters exist
instead of inventing an unbiased Qwen2 variant. Llama's real
`attention_bias` setting is tested both ways. Mistral's pinned reference uses
bias-free Q/K/V projections. Qwen2 uses one KV head for two attention heads in
both RoPE fixtures.

Command:

```sh
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.16.0"
python -m pip install -c packages/engine/requirements-verification.txt -e "packages/engine[native,test]"
/tmp/alter-cpu-verification/bin/ruff check packages/engine tests/native
/tmp/alter-cpu-verification/bin/python -m pytest -q tests/native
```

The memory preflight uses `sysconf` first and psutil's available-memory report
as a fallback. If both probes fail, it returns unknown and the adapter rejects
loading with `MEMORY_BUDGET_EXCEEDED`; it does not substitute the 32 GiB policy
ceiling for a measurement. Unit tests cover both unavailable probes, sysconf
priority, and a measured 1 GiB host budget rejecting an estimate of 2 GiB.
Verification pins psutil 7.2.2; the native extra accepts psutil >=5.9.8,<8.

Outcome after this fix: **164 passed** in
`/tmp/alter-cpu-verification/bin/python -m pytest -q tests/native`. The
family-specific suite passed **24/24**; Ruff and `git diff --check` passed.
The native extra and verification constraint installed psutil 7.2.2, and its
real `virtual_memory().available` probe returned a valid measurement on this
macOS host. PR #9 commit `0011971` passed both jobs in CI run `50949550259`;
the native job installed the CPU-only Torch wheel and pinned psutil version,
then passed Ruff and all native tests.

The same CPU-index install sequence was also run in a fresh local Python 3.12
environment at `/tmp/alter-cpu-verification`. It installed Torch `2.16.0` with
`torch.version.cuda is None`; the seven regenerated golden family fixture
hashes and parities passed (`test_family_adapters.py`: **24 passed**) after
switching from RNG initialization to the deterministic integer formula. CI
run `50945839084` showed that CPU-only wheel selection by itself did not make
RNG-based serialized weights portable across CPU architectures. The new
formula removes that source of variation. On PR #9 head `f3ca00f`, Linux CI
run `50947007172` passed the full native suite, including all seven stored
hashes and reference comparisons.

## MPS and MLX boundary

The current host reports `torch.backends.mps.is_available() == True`. A
locally generated tiny GPT-2 Safetensors fixture completed one evaluation on
MPS with runtime output `actualDevices: ["mps:0"]` and
`computeDtype: "float32"`. Admission control checked the configured
`maxGpuBytes` against PyTorch's MPS recommended memory minus current
allocation. This verifies the MPS path on this machine for that fixture; it
does not verify a pretrained checkpoint or other architectures on MPS.

MLX is **unsupported**. The engine's loader is `AutoModelForCausalLM` from
PyTorch Transformers; MLX models require a separate loading and execution
backend. The active Python environment has no `mlx` package installed, and
the native optional dependencies do not include one. A request for device
`mlx` returns `BACKEND_UNAVAILABLE` with the separate-backend explanation.

## Exact evidence boundary

- GPT-2 remains the only family enabled for bounded interventions and native
  experiment artifacts.
- Llama, Mistral, Qwen2, and GPT-NeoX/Pythia have deterministic fixture loader
  and hook parity only; pretrained checkpoints, tokenizers, metrics, and
  interventions remain unverified for those families.
- MPS has one local GPT-2 fixture run on the current host. CUDA was not tested
  in this work.
- The native runner is a versioned local stdio interface. It is not an HTTP
  server and does not expose a network port.

## Rebased PR #9 exact-head result (2026-12-22)

PR #9 source head `61950945224896f67896d820d9b76c5707de134a` merged as
`54b1b2eae654a0472882e600749012eb9ea39eff`. GitHub Actions run
[51127354079](https://github.com/Aule-Labs/alter/actions/runs/51127354079)
passed both required jobs on that exact source head. The full local matrix on
the rebased code passed `npm run build` across all five workspaces, JavaScript
tests 135/135, native pytest 184/184, Ruff, and `git diff --check`. The native
suite includes the 24 family fixture tests; they remain synthetic loader and
hook parity evidence. `npm run lint` exited 0 with one pre-existing unused
import warning in `tests/browser/device-benchmark.test.ts`.

These results do not establish pretrained Llama, Mistral, Qwen2, or
GPT-NeoX/Pythia inference, native experiment metrics or interventions, CUDA
parity, or general MPS behavior. The current host's one GPT-2 MPS fixture is
recorded above and does not generalize to other models or machines.
