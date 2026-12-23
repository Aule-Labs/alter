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
| `--tensor-regex <pattern>` | Add a validated tensor-name regular expression; up to 256 patterns of 4,096 characters each. |
| `--heads` | Add per-head slices only when every source has the same complete query/KV-head and head-dimension tuple and the tensor layout is known. Query/KV head counts and head dimension cap at 4,096; output caps at 4,096 slices per tensor and 25,000 per run. |
| `--noise-floor <float>` | Use one explicit positive threshold for the run. |
| `--max-working-memory-bytes <bytes>` | Lower the 256 MiB accounted decoded numeric working-set ceiling; header and report metadata use additional memory. |
| `--max-remote-bytes <bytes>` | Lower the operation-wide remote-read cap. |

Filters apply after reading and validating bounded headers but before payload
bytes. Glob and regular-expression inputs are length-bounded and rejected when
invalid. Regex matching also uses a per-search timeout and the operation
deadline, so a pathological pattern cannot hold the command beyond its stated
time cap; a timeout returns exit code `3`. In remote mode, every tensor payload
request must correspond to a selected tensor. Re-sharding does not change
name-based matching.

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
| `2` | Invalid input, unsupported format, or request-level mismatch that prevents report creation. |
| `3` | A resource or operation-time limit was exceeded. |
| `4` | A remote fetch or HTTP Range operation failed. |

Incompatible shapes for individual tensor names are included as
`shapeMismatch` rows while compatible tensors still receive metrics; these
rows do not make the command fail.
The report records `maxHeadSlices: 25000` in `limitsApplied`; exceeding the
head-slice bound returns exit code `3` before retaining more selector objects.
When source head layouts are incomplete or differ, the report omits head slices
with `head_layout_unavailable` or `head_layout_mismatch`; ordinary tensor
metrics remain. An operation timeout, including a regex search timeout, also
returns `3`.

Do not interpret a Radar label as model behavior or merge quality. For a
behavior question, use the native GPT-2 experiment command with a specific
local checkpoint, prompt, target, metric, and intervention. See the
[weight analysis interpretation and limits](../models/weight-diff-radar.md).
