# Troubleshooting

## `doctor` reports missing or incompatible dependencies

Install `torch`, `transformers` 4.x, and `safetensors` into the same Python
environment that runs Alter. On Windows, select an interpreter explicitly with
`ALTER_PYTHON` if `py -3` is not the intended environment. `doctor` returns exit
code 1 when native operations are unavailable; model inspection/help may still
work without the optional inference dependencies.

## A model can be inspected but not run

Inspection reads Safetensors metadata and does not prove architecture support.
Native pretrained execution is GPT-2-compatible only. GPT-NeoX/Pythia and
Llama-family execution are unsupported. The native loader requires local
Safetensors weights and a usable local tokenizer; it does not execute
model-supplied code or download missing files.

## The CLI says a target does not map to one token

Target and negative text must each map to exactly one token for next-token
metrics. Include leading spaces where the tokenizer requires them, then check
the tokenization with the same local tokenizer. Do not split or combine tokens
without changing the evaluation definition.

## Browser testing is unavailable

Static inspection does not require WebGPU. Browser experiments are optional and
must be enabled explicitly. The bundled fixture and the supported dense format
have separate execution paths. If WebGPU is missing or the selected model does
not match `alter-dense-safetensors-v1`, the workbench reports the limitation;
it does not execute another architecture as a fallback.

## A run stops at a resource limit

Reduce the number of examples, model size, context, components, or execution
time. Read the JSON error for the exceeded limit. Limits are admission bounds,
not a guarantee of peak memory usage. A cancelled native forward pass cannot
be interrupted until the active PyTorch call returns.

See [CLI commands](cli/commands.md), [browser resource limits](browser/resource-limits.md),
and [model compatibility](models/compatibility.md).
