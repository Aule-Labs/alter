# Weight Diff and Conflict Radar

Weight Diff compares the values stored in two local or explicitly supplied
remote Safetensors checkpoints. Conflict Radar compares the changes from one
base checkpoint to two candidate checkpoints. The reports describe weight
geometry; they do not run either model, predict output behavior, or measure
whether a merge will work.

## What the reports mean

Diff matches tensors by exact name, regardless of which shard contains each
tensor. For equal shapes it decodes F32, F16, and BF16 values to float32 and
accumulates the metrics in float64. It reports base/target/delta L2 norms,
relative L2 change, cosine similarity, maximum and mean absolute change, and
the fraction of values whose absolute difference exceeds the declared noise
floor.

Radar computes each candidate delta from the base, then reports each delta's
L2 norm and relative size, cosine similarity between deltas, sign-conflict
rate among jointly active values, active-overlap fraction, and the delta
magnitude ratio. Labels (`dormant`, `single_sided`, `aligned`, `orthogonal`,
`mild_conflict`, `high_conflict`) are weight-geometry heuristics. They are not
merge-quality grades and do not evaluate a merged model.

The default absolute noise floors are F32 `1e-6`, F16 `1e-3`, and BF16
`1e-2`. Without an override, each tensor uses the largest default for its
compared dtypes. A positive `--noise-floor` sets one explicit threshold for
the whole run. Reports store the policy and the actual per-tensor threshold.
Zero-norm cosine and sign-conflict rate with no jointly active values are
reported as undefined (`null`), not as zero.

## Shape, dtype, and architecture handling

Equal shapes are compared directly. Recognized embedding and output-head
tensors can have a changed vocabulary size on axis 0; Radar compares their
common row prefix and records the number of added rows on each side. Other
shape differences and missing tensors are reported without metric math.
Recognized but unsupported integer or floating-point dtypes are skipped with
warnings. An unrecognized dtype name is a malformed header because its byte
width cannot be validated. Inf or NaN values are also reported as skipped;
they never produce non-finite JSON.

Layer and component filters apply to validated headers before payload bytes
are read. Canonical components cover embeddings, attention projections,
MLP projections, norms, output heads, and an `other` fallback. GPT-2,
Llama/Mistral/Qwen2, and GPT-NeoX/Pythia tensor naming may map to these labels;
this mapping is for weight comparison only. It does not enable inference or
interventions for any additional family.
Regex filtering accepts at most 256 expressions, each no longer than 4,096
characters. Each tensor-name search has a 10 ms timeout and also observes the
operation deadline; overlong patterns are rejected before compilation.

When `--heads` is requested, every compared source must provide a complete,
valid `(query_heads, kv_heads, head_dim)` tuple and all tuples must agree.
If any layout is incomplete or unavailable, slices are omitted with the
`head_layout_unavailable` warning. If complete layouts differ, slices are
omitted with `head_layout_mismatch`. Ordinary tensor metrics remain available
in both cases. Unknown or ambiguous tensor matrix layouts also remain unsliced
with a warning.
To bound selector and report memory, query-head and KV-head counts and
`head_dim` each cap at 4,096, one tensor can emit at most 4,096 head slices,
and a run can emit at most 25,000. The effective run cap appears in
`limitsApplied.maxHeadSlices`; an exceeded cap aborts with the resource-limit
exit code before large selector lists are retained.

## Streaming and resource bounds

The CPU reader inspects bounded config/index JSON and Safetensors headers,
then reads selected tensor byte ranges in bounded row chunks. It does not load
an entire checkpoint into memory. Local files remain local. Remote HTTP/HTTPS
sources use exact Range requests; servers that ignore Range are rejected. The
reader rejects unsafe index shard paths and validates headers, tensor counts,
shard counts, byte offsets, time, operation memory, and remote bytes before
returning a report.

The implementation reuses the native metadata parser's ceilings: 16 MiB per
header, 32 MiB combined headers, 1 MiB config/index JSON, 128 shards, 50,000
tensors, and a 120 second operation limit. Source bytes are capped by the
existing 10 GiB native model-file limit. The accounted decoded numeric working
set defaults to 256 MiB and may be lowered. This is not a total process-memory
cap: parsed headers, descriptors, rollups, report rows, and retained head slices
use additional memory. `--max-remote-bytes` lowers the operation's total
remote-read allowance. Actual bytes read and peak decoded memory accounting
appear in each report. `peakDecodedBytes` estimates live numeric chunk arrays;
it is not a measured process RSS value.

## Interpretation limits

These reports do not establish that a model can run on a given machine. They
do not reconstruct model behavior, prove neuron or head function, or validate
an adapter. A small weight difference need not imply similar outputs; a large
or conflicting weight difference need not imply different task behavior.
Use a supported native experiment with a defined prompt, target, metric, and
intervention when the question is about behavior. A merge recommendation is
only a diagnostic suggestion from tensor geometry.

See the [CLI guide](../cli/diff-radar.md), [model compatibility](compatibility.md),
and the [integration interface](../dev/weight-diff-radar-interface.md).
