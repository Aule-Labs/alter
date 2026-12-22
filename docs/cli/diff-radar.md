# CLI: Weight Diff and Conflict Radar

The local Node CLI runs CPU-only tensor comparisons through `alter-engine`.
It does not load a model or perform inference. Give it local checkpoint paths,
or explicitly opt into a remote HTTP/HTTPS source. Remote operation uses
headers and selected Safetensors byte ranges only.

## Compare two checkpoints

```sh
node packages/cli/bin/alter.js diff <base> <target> [options]
```

## Compare two changes from a common base

```sh
node packages/cli/bin/alter.js radar <base> <model-a> <model-b> [options]
```

Both commands print a plain-text summary by default. Use `--json` to print a
validated versioned report, or `--out <file>` to write the JSON report without
overwriting an existing file. `--html <file>` writes one self-contained HTML
report with inline SVG and no external scripts, fonts, or network assets.

## Filters and bounds

| Option | Effect |
| --- | --- |
| `--layers 0,14,31` | Read selected transformer layers only. |
| `--component attn_q,mlp_up` | Read selected canonical components only. |
| `--tensor-pattern <glob>` | Add a tensor-name glob filter; may be repeated. |
| `--tensor-regex <pattern>` | Add a validated tensor-name regular expression; may be repeated. |
| `--heads` | Add per-head slices when config dimensions and tensor layout are known. |
| `--noise-floor <float>` | Use one explicit positive threshold for the run. |
| `--max-working-memory-bytes <bytes>` | Lower the 256 MiB decoded working-set ceiling. |
| `--max-remote-bytes <bytes>` | Lower the operation-wide remote-read cap. |

Filters apply after reading and validating bounded headers but before payload
bytes. Glob and regular-expression inputs are length-bounded and rejected when
invalid. In remote mode, every tensor payload request must correspond to a
selected tensor. Re-sharding does not change name-based matching.

## Report fields and exit status

Reports use the versioned `WeightDiffReport` or `ConflictRadarReport`
contract. They include source identifiers and scoped config/header hashes,
resource accounting, dtype/noise-floor assumptions, per-tensor outcomes,
layer and component rollups, warnings, and (for Radar) heuristic merge
advisories. Undefined metrics are null. A report never contains raw tensor
values or checkpoint bytes.

| Exit code | Meaning |
| ---: | --- |
| `0` | Report created. |
| `2` | Invalid input, unsupported format, or requested comparison mismatch. |
| `3` | A resource limit was exceeded. |
| `4` | A remote fetch or HTTP Range operation failed. |

Do not interpret a Radar label as model behavior or merge quality. For a
behavior question, use the native GPT-2 experiment command with a specific
local checkpoint, prompt, target, metric, and intervention. See the
[weight analysis interpretation and limits](../models/weight-diff-radar.md).
