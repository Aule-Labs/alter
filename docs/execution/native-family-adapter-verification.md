# Native runner and family adapter verification

## Scope

The local native runner uses protocol `1.0` over JSON Lines on stdin/stdout. It
does not open a socket, fetch a remote checkpoint, or enable
`trust_remote_code`. Requests identify a local model path. Responses include
the engine, Python, PyTorch, Transformers, and Safetensors versions; requested
and actual devices; parameter dtype; model file SHA-256 digests; and the
Safetensors manifest fingerprint. Model shards are hashed in 1 MiB chunks
after local size and format checks. Each JSON request is capped at 1 MiB and
read incrementally; oversized lines are drained without unbounded line
buffering, and the following request can still run.

Native experiment loading retains the GPT-2 intervention boundary. Family
adapters for GPT-2, Llama, Mistral, Qwen2, and GPT-NeoX/Pythia load local
Safetensors through Transformers and map the shared canonical hook vocabulary
to family modules. Their fixture parity status validates a deterministic
Transformers reference comparison only. It does not enable experiments or
represent a pretrained-checkpoint check for Llama, Mistral, Qwen2, or
GPT-NeoX/Pythia.

## CPU fixture parity

Environment: Python 3.12.8, PyTorch 2.16.0, Transformers 4.57.6, Safetensors
0.8.0. Each row uses a seeded, randomly initialized one-layer Transformers
model saved locally as Safetensors (GPT-2 uses two layers), then compares the
local adapter against the in-memory Transformers reference on token IDs
`[1, 2, 3, 4]`. Top-5 token sets must agree at every output position. The
absolute tolerance is `1e-6` for logits and all captured hooks.

| Family | Safetensors SHA-256 | Hooks captured | Max logit error | Top-5 agreement | Max hook error |
| --- | --- | ---: | ---: | ---: | ---: |
| GPT-2 | `6e4b5ac6c6d156c1b20b4df64f28260da3d272b37affb59ab0072689372ffc5d` | 17 | 0.0 | 1.0 | 0.0 |
| Llama | `1c554e14bc3840200b1a960d13d5ec448f288a7576670a1a710c0972b9e3c58b` | 10 | 0.0 | 1.0 | 0.0 |
| Mistral | `1c554e14bc3840200b1a960d13d5ec448f288a7576670a1a710c0972b9e3c58b` | 10 | 0.0 | 1.0 | 0.0 |
| Qwen2 | `50cb85299a73623ba2553519f26efc42d5d5587bf7bc172dfa14600175e14800` | 10 | 0.0 | 1.0 | 0.0 |
| GPT-NeoX (`gpt_neox`) | `3a87165f8ab8ee9348f8f158d87664ec9f630d05b66a97f395ea0190cf23fbf7` | 10 | 0.0 | 1.0 | 0.0 |

All named hook errors are zero in these comparisons. GPT-2 captures the
global hooks and layer-scoped `resid_pre`, `attn_in`, `attn_out`,
`attn_pattern`, `mlp_in`, `mlp_out`, and `resid_post` for both layers. The
other four cases capture all ten canonical names on one layer. These hashes
identify only the generated weight files; their configs and model types are
separate. Llama and Mistral happen to share a deterministic weight-file digest
for these same-shaped fixtures.

Command:

```sh
/tmp/alter-py-env/bin/python -m pytest -q tests/native
```

Outcome: **124 passed** on this host. The MPS fixture test is skipped on hosts
without PyTorch MPS. Ruff passed for the changed native modules and tests;
`git diff --check` was clean.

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
