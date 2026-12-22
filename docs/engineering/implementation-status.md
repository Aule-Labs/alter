# Implementation status

This document reports repository evidence, not a roadmap promise. See the
capability matrix in `docs/testing/verification-matrix.md` for the detailed
status of each operation.

## Current verified surface

- Safetensors inspection and bounded tensor metadata: implemented and covered
  by native and browser tests.
- Deterministic tensor statistics: implemented and covered by native tests.
- Local GPT-2-compatible CPU inference: implemented and exercised on an
  explicitly supplied local public GPT-2 checkpoint. The local weight digest
  is recorded; the revision string was supplied by the operator and was not
  independently checked against the Hub.
- Local GPT-2-compatible MPS inference: one deterministic tiny-fixture run
  completed on the current host with a reported `mps:0` device and float32
  parameters. This does not upgrade pretrained MPS verification.
- Local native JSON-lines runner: protocol `1.0` over stdio, with local-only
  checkpoint loading and model file digests in every response.
- The runner and Tier 0 native metadata reader consume the shared versioned
  request/header/config/operation limits. Family adapter loading performs
  metadata-first dimension and host/device memory admission checks before
  Transformers allocates model tensors.
- Canonical family adapter fixtures: GPT-2, Llama, Mistral, Qwen2, and
  GPT-NeoX/Pythia loader and hook parity pass against deterministic
  Transformers fixtures. The added families do not yet support native
  experiments or have pretrained-checkpoint verification.
- Target probability, logit difference, cross-entropy, and one-token
  perplexity: implemented; independent/reference coverage is maintained by the
  numerical validation suite.
- MLP-channel, attention-head, layer-contribution, activation-scaling, and
  reversible one-element weight masking: implemented for the explicitly
  supported GPT-2 layout; limitations remain architecture-specific.
- Explicit GPT-2 activation capture and reference-to-comparison activation
  patching: implemented and exercised on a real CPU checkpoint; patching uses
  explicit source/destination positions and reports normalized recovery only
  when its denominator is non-zero.
- Bounded JSONL dataset experiments: implemented with per-row isolation,
  retained failures, mean/median/dispersion, and optional deterministic
  bootstrap summaries; a two-row real CPU smoke run is recorded.
- Versioned experiment artifacts and verification: implemented; artifact
  verification is not the same as scientific reproduction.
- Public LLM-readable product guide: maintained in `apps/web/llms-content.md`
  and regenerated into the static site before web development and production
  builds. Its claims are editorially maintained and still require review when
  implementation support changes.

## Explicit boundaries

- Browser inspection is broader than browser inference. WebGPU execution is
  limited to the explicitly mapped dense Safetensors format.
- Native execution does not execute model-supplied code.
- The adapter memory check is an estimate and does not prove peak-memory fit;
  no arbitrary or pretrained support claim follows from synthetic fixture
  parity tests.
- Llama, Mistral, Qwen2, and GPT-NeoX/Pythia native experiment execution is
  unsupported; passing fixture loader/hook parity does not enable metrics or
  interventions.
- MLX execution is unsupported because the current runner is PyTorch-based
  and no separate MLX model backend is implemented.
- Permanent pruning, quantization, fine-tuning, and system-prompt erasure are
  not implied by tensor mapping or reversible ablations.

Status is updated only after tests or a documented reason for deferral.
