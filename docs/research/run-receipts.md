# Run receipts

Run receipt v1 is a portable provenance record for a future Alter run. It
records the code revision, model/configuration file hashes, prompt text and
hashes, tokenizer counts, requested canonical hooks, interventions, random
seed and sampling settings, runtime versions, tagged device observations,
results, and limits applied. It does not run a model, validate model-family
support, or reproduce numerical results.

## Writing a receipt

`alter_engine.run_receipts.write_run_receipt(path, ...)` takes the source model
files and configuration file as local paths. It hashes each file as a stream
with a 1 MiB buffer and computes a UTF-8 SHA-256 for every prompt. If a required
file cannot be read or changes during hashing, the writer raises
`RunReceiptError` and does not create a receipt. Result values can be embedded
as JSON, or a result file can be named and hashed by the writer. The writer
refuses to overwrite an existing destination and creates new receipt files
with owner-only permissions.

Example call shape:

```python
from alter_engine.run_receipts import write_run_receipt

write_run_receipt(
    "run-receipt.json",
    alter_commit="0123456789abcdef0123456789abcdef01234567",
    created_utc="2026-12-22T07:00:00Z",
    model_source="local://model-id",
    model_files={"model.safetensors": "/local/model/model.safetensors"},
    config_file="/local/model/config.json",
    family_id="gpt2",
    prompts=["The capital is"],
    tokenizer_name="local-tokenizer",
    tokenizer_revision="local-revision",
    token_counts_per_prompt=[3],
    hooks=[{"name": "resid_pre", "shape": [1, 3, 768], "dtype": "float32"}],
    interventions=[],
    seed=17,
    sampling_parameters={"bootstrap_resamples": 1000},
    runtime_backend="cpu",
    compute_dtype="float32",
    library_versions={"python": "3.12"},
    device={"backend": {"value": "cpu", "source": "reported"}},
    limits_applied=[{"name": "max_context_tokens", "value": 1024, "unit": "tokens"}],
    result_values={"example_count": 1},
)
```

The example values are illustrative. Callers must use the full commit that
actually produced the run and read `limits_applied` values from the active
resource contract. A placeholder, guessed device value, or placeholder hash is
not acceptable evidence.

## Validation and boundaries

The JSON Schema is
[`run-receipt.v1.schema.json`](../../packages/engine/src/alter_engine/run-receipt.v1.schema.json).
`validate_run_receipt()` applies the corresponding v1 field and type rules,
rejects unknown schema versions and extra fields, checks that prompt hashes
match their text, requires a token count for every prompt, and requires every
device field to carry one of `measured`, `reported`, `default`, or `unknown`.
An `unknown` field must have a null value. The validator does not read the
model files or independently verify their recorded hashes after the writer has
finished; those files intentionally are not referenced by local paths in the
receipt. `model.source` must be a stable non-path label or URI; absolute POSIX
and Windows paths, relative path-like labels, `.`/`..`, and `file:` URIs are
rejected. Opaque labels and non-file URIs remain valid. `created_utc` must use
the `Z` or `+00:00` UTC suffix; the JSON Schema pattern and Python validator
both enforce it.

In the JSON Schema, `results.values` and `results.file` are declared on the
`results` object itself because `additionalProperties` only sees properties
declared in the same schema object. Its `oneOf` branches enforce that callers
provide exactly one result representation.

`token_counts_per_prompt` must have the same number of entries as `prompts`.
Portable JSON Schema cannot compare those two array lengths, so
`validate_run_receipt()` enforces this semantic constraint. A consumer that
uses only the JSON Schema does not get this cross-field check.

For `results.file`, `name` is a basename relative to the receipt's directory.
The writer resolves both locations and rejects the write unless the result
file is in the same resolved directory, before hashing any result bytes.

`model.model_spec` is an optional JSON object. This branch does not import the
unmerged ModelSpec contract, so it preserves the supplied snapshot without
claiming that its nested fields match a specific ModelSpec version. Reconcile
and tighten that field after the owning contract change lands.

This module is not wired into the CLI or experiment execution path. The
checked-in fixture is generated only from synthetic bytes and a synthetic
prompt; it is not an inference result or a performance measurement. Receipts
contain prompt text and model source labels. Review them for sensitive content
before sharing. The writer does not upload receipts, weights, prompts, or
configuration files.

## Packaging

The first wheel inspection showed that setuptools omitted the JSON Schema.
The branch adds `packages/engine/MANIFEST.in` with
`recursive-include src/alter_engine *.json`; this packages the schema without
changing `pyproject.toml`, which is owned by PR #9 and PR #11. The Python API
loads the resource through `importlib.resources`, so installed wheels expose
the same schema that source-tree tests read. The final wheel inspection and
resource-load result are listed below.

## Evidence

On branch `feat/run-receipts`, the targeted test builds a receipt from small
synthetic files and compares it to the checked-in writer-generated fixture.
No model was loaded or inference run in the receipt-specific Python tests.

- `PYTHONPATH=packages/engine/src /tmp/alter-py-env/bin/python -m pytest -q tests/native/test_run_receipts.py` — **23 passed** (Python 3.12.16), including relative POSIX/Windows path rejection, timestamp suffix, token-count alignment, and result-file location checks.
- `npm exec --yes --package=node@24 -- node --test tests/contracts/run-receipts.test.mjs` — **5 passed** with Node 24.24.0. Ajv Draft 2020-12 validates the checked-in fixture and rejects path-like sources, non-UTC suffixes, unknown versions, missing fields, untagged device values, and both result forms at once.
- `node_modules/.bin/oxlint tests/contracts/run-receipts.test.mjs` — passed.
- At prior head `4ec79e3`, `PATH=/tmp/alter-py-env/bin:$PATH npm exec --yes --package=node@24 -- npm test` — **114 passed**, exit 0 (22 root contract/research tests, 4 CLI tests, 67 WebGPU tests, 2 web tests, 19 MCP tests). That historical run included the old receipt schema tests and a deterministic synthetic Dense fixture forward computation on a mocked GPU; it crossed the overnight no-inference boundary and is not an acceptance gate for this hardened revision. The full suite was not rerun.
- At prior head `4ec79e3`, the five-workspace build passed without TypeScript or Vite warnings; full Oxlint exited 0 with one unrelated unused import warning at `tests/browser/device-benchmark.test.ts:4:30` (`GPUBufferLike`).
- `/tmp/alter-py-env/bin/ruff check packages/engine/src/alter_engine/run_receipts.py tests/native/test_run_receipts.py` — passed.
- `/tmp/alter-py-env/bin/ruff format --check packages/engine/src/alter_engine/run_receipts.py tests/native/test_run_receipts.py` — passed; both files already formatted.
- `/tmp/alter-py-env/bin/python -m json.tool packages/engine/src/alter_engine/run-receipt.v1.schema.json` and the same command for `tests/native/fixtures/run-receipt.v1.json` — both JSON documents parsed successfully. The initial attempt used `python`, which is not available as a shell alias here (exit 127); rerunning with the Python 3.12 environment succeeded. Ajv also compiled the hardened schema.
- `git diff --check` — passed.
- `mkdir -p /tmp/alter-run-receipts-wheel-hardened-20261222 && /tmp/alter-py-env/bin/python -m pip wheel --no-deps --no-build-isolation --wheel-dir /tmp/alter-run-receipts-wheel-hardened-20261222 packages/engine` — built `alter_engine-0.1.0-py3-none-any.whl`, SHA-256 `32f44e79195b1046a0a442339d6fbdc1202c38ee428f5ad825daca5862d4a6a9`. Zip inspection found both `alter_engine/run_receipts.py` and `alter_engine/run-receipt.v1.schema.json`; `load_run_receipt_schema()` loaded the schema successfully from the wheel through `importlib.resources`.

The full workspace run above was performed at the prior head before this
source/UTC/result-path hardening. It is recorded for transparency and is not
the Item C acceptance gate. Do not rerun the full workspace suite during this
run. The hardened revision uses only the receipt-specific Ajv and Python
tests, Ruff/Oxlint checks, JSON parsing, and wheel resource check. No real
checkpoint was loaded and no physical benchmark was run for this hardening.
