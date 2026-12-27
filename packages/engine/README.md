# Alter engine

The `alter-engine` Python package provides local Safetensors inspection,
bounded tensor statistics, and controlled experiments for explicitly
supported model architectures. Model files remain on the machine running the
engine. The package does not download model weights or execute model-supplied
code.

## Install

The Python distribution is not published. From the Alter source repository,
inspection-only commands do not require PyTorch or Transformers:

```sh
python -m pip install -e packages/engine
```

Native inference requires the optional dependencies:

```sh
python -m pip install -e "packages/engine[native]"
```

The `alter-engine` console command provides the Python CLI; the
`@aule-labs/alter` Node CLI is available from the repository checkout.

Run `alter-engine --help` to list commands and `alter-engine doctor --json` to
check the local runtime. All native inference, interventions, activation
operations, and benchmarks run on CPU only. CUDA, MPS, and MLX execution are
disabled; device-wide free GPU memory is unknown because native tools do not
query GPU runtimes. The browser workbench's supported WebGPU path remains
separate and bounds Alter-owned GPU allocations to 512 MiB. That budget is not
a measurement of device-wide free GPU memory.

GPT-2-compatible models support the full tested native experiment set,
including activation capture and patching. Llama supports a narrow CPU-only
experiment path for MLP channel ablation, attention/MLP output scaling or
ablation, and reversible one-element weight masking. The Llama path has been
tested with a tiny locally generated Transformers model; pretrained checkpoint
parity and quality improvement are not verified. Llama activation capture,
activation patching, head ablation, and component scans remain unsupported.
Other architectures may be inspectable while remaining unsupported for
execution. See the repository's model compatibility and CLI documentation for
the evidence-backed capability matrix.

## Autonomous optimization

`alter-engine experiment optimize <model-path> --request <json-file> --json`
searches a deterministic pool of up to eight generated GPT-2 intervention
candidates. It evaluates candidate stacks only on the development objective
and named development regression sets, reloading the original local model
between candidates. It evaluates the final cumulative stack once on disjoint
held-out objective and regression sets. The final stack is accepted only when
the objective threshold, all regression limits, the paired sign-flip test, and
the one-sided paired bootstrap lower bound pass. The result contains a runtime
intervention configuration; optimizer search does not modify or export
checkpoint weights. Add `--export-checkpoint <new-directory>` to ask the same
command to materialize an accepted result as a separate executable checkpoint.
Export refuses an existing destination, requires it to be outside the source
directory, writes Safetensors plus local tokenizer/config files, reloads the
output, and checks logits against the runtime hooks before publishing it. The
source directory is never rewritten.

For an accepted result saved from `experiment optimize`, use
`alter-engine experiment export-checkpoint <model-path> --request <request.json>
--result <result.json> --destination <new-directory> --json`. The command
requires the original OptimizationRequest v1 and accepted OptimizationResult
v1 files, binds their exact UTF-8 bytes by SHA-256, checks their model,
optimization, objective, and dataset identities, and writes the versioned
CheckpointExportResult v1. It also writes a sibling
`<new-directory-name>.alter-history.v1.json` sidecar with the immutable source
fingerprint, each serialized intervention prefix fingerprint, held-out gate
evidence for the final cumulative stack, and a replay-from-source reversal
strategy. Both the checkpoint directory and sidecar must be new. The source
model is unchanged. The sidecar records the replay recipe, but the CLI does not
yet offer a command to exclude one intervention and re-evaluate the resulting
stack; do not treat intermediate prefixes as independently held-out validated.

Export currently supports only global GPT-2-compatible interventions with
exact tensor mappings: an MLP channel zeros the corresponding `c_proj` input
row; an attention head zeros its context rows in attention `c_proj`; a whole
attention or MLP ablation zeros that component's `c_proj` weight and bias; and
activation scaling multiplies both by the scale. Token-position-specific
interventions, weight masks, and unverified model families are rejected. A
successful parity check demonstrates executable checkpoint parity for the
selected runtime intervention stack, not a quality improvement on pretrained
weights.

Each evaluation set requires a dataset descriptor and lowercase SHA-256 of
the full `EvaluationSpec` encoded as RFC 8785/JCS UTF-8 bytes. Hash checking
verifies the supplied evaluation payload; source and split provenance remain
caller-attested, and distinct split labels or row keys do not prove independent
data provenance. The current optimizer supports target-token probability,
logit difference, and cross-entropy as directly paired objective metrics. It
does not use held-out examples during search or provide a general quality
claim. Statistical support assumes independent paired examples and a
sign-symmetric null; those assumptions are not established by the engine.

## Standalone GPT-2 sequence and choice evaluation

`alter-engine model evaluate <model-path> --input <evaluation.json> --output
<result.json> --json` runs a bounded CPU-only evaluation against a local
GPT-2-compatible Safetensors directory. It does not download models or
datasets. `mode: "sequence"` accepts `inputText` and multi-token `targetText`
examples and reports teacher-forced token NLL, sequence NLL, token perplexity,
and greedy exact-match accuracy. `mode: "multiple-choice"` accepts an input
string, two to eight explicit single-token answer options, and `targetLabel`;
it reports accuracy, expected calibration error in ten fixed equal-width bins,
and multiclass Brier score. Multiple-choice option probabilities are
normalized across the supplied options.

Both modes use strict schema version 1.0, reject unknown fields and duplicate
JSON keys, preserve the exact request-file SHA-256, and report the source
checkpoint fingerprint. Defaults cap model files at 10 GiB, estimated CPU
memory at 32 GiB, prompt-plus-target context at 1,024 tokens, examples at 128,
sequence targets at 128 tokens, forwards at 256, and duration at 30 minutes.
The model-size estimate is admission control, not a measured peak-memory
guarantee. This evaluator is a separate descriptive command; its metrics do not
change OptimizationResult v1 or the optimizer's current single-token objective
support.
