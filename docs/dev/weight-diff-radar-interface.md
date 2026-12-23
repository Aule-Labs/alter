# Weight Diff and Conflict Radar interface

This is the integration contract for the CPU-streaming diff/radar work. It is
owned by the coordinator; each implementation worktree may implement only its
assigned paths. Persisted and worker messages use camelCase JSON fields and the
versioned schemas in `packages/shared/schemas/`.

## Report contract

`WeightDiffReport` uses schema id `weight-diff-report.v1`; `ConflictRadarReport`
uses `conflict-radar-report.v1`. Both reports contain:

- `schemaVersion`, `createdUtc`, and `alterCommit`.
- `sources` with named base/target (and modelA/modelB) entries. Each source
  records a redacted location, local/HTTP kind, config SHA-256 when present,
  header SHA-256 values, and shard count.
- `noiseFloorPolicy` with the selected report-level fallback `tau`, any
  explicit override, dtype defaults, `selectionRule`, and policy description.
  Without an override, report-level `tau` is the maximum listed default, while
  each tensor records the actual dtype-based `noiseFloorUsed`.
- `limitsApplied` with actual bytes read, peak decoded bytes, selected tensor
  count, the active byte/tensor/header caps, and `maxHeadSlices: 25000`.
- `summary`, `layerRollups`, `componentRollups`, optional `headSlices`,
  per-tensor `tensors`, and structured `warnings`.
  Summary reports missing counts separately for base, target, modelA, and
  modelB, with zeroes for sources not used by that operation.

Tensor entries are keyed by exact tensor name and report shapes and one of
`matched`, `vocabResized`, `shapeMismatch`, `missingInBase`, or
`missingInTarget` for Diff. Radar also distinguishes `missingInModelA`,
`missingInModelB`, and `missingInBothCandidates`, and records all missing
sources for each tensor as `missingSources: ('base' | 'modelA' | 'modelB')[]`.
This preserves overlapping absences (for example, a name missing in both the
base and modelA). Both reports can use
`skippedUnsupportedDtype` and
`skippedNonFiniteValues`. Recognized but unsupported Safetensors dtypes and
decoded Inf/NaN values are represented as warnings and skipped statuses; they
never abort unrelated tensors and must not yield non-finite JSON metrics.
Unrecognized dtype names are rejected as malformed headers because their byte
width cannot be validated. Metric fields are absent for skipped or
incompatible pairs. A vocabulary resize is
allowed only for a recognized embedding or output-head tensor whose only
shape difference is axis 0; metrics use the common row prefix and record both
added-row counts.

Every present metric is a finite JSON number; mathematically undefined cosine
or sign-conflict values are `null`, with a warning, never NaN/Infinity. The
2-way metrics are base/target/delta L2, relative L2 delta, cosine similarity,
max and mean absolute delta, and changed fraction at the per-tensor
`noiseFloorUsed`. The 3-way metrics are A/B delta L2, relative A/B delta,
delta cosine, sign-conflict rate, active-overlap fraction, and magnitude
ratio. Cosine is `null` if either compared vector has zero norm; sign-conflict
rate is `null` if there are no elements above tau in both deltas. A report
never includes raw tensor values.

The default absolute noise floors are F32 `1e-6`, F16 `1e-3`, and BF16 `1e-2`.
Without a user override, use the largest default for the supported dtypes in
that pair (or trio). A finite positive `--noise-floor` overrides all defaults
for the run. These floors are explicit numerical comparison policies, not
measured errors or evidence that a weight change is behaviorally meaningful.

Canonical component names are `embed`, `attn_q`, `attn_k`, `attn_v`, `attn_o`,
`attn_qkv`, `mlp_gate`, `mlp_up`, `mlp_down`, `mlp`, `norm`, `lm_head`, and
`other`. Layer rollups use `layerIndex`; component rollups use the compound
key `(layerIndex, component)` so the heatmap cannot hide layer boundaries.
Global embedding, norm, and output-head tensors use `layerIndex: null`, not a
fabricated layer 0. Rollups recompute metrics from accumulated element counts,
squared norms, dot products, absolute deltas, and active/conflict counts;
they do not take unweighted averages of per-tensor metrics. Unknown names
safely map to `other`.

Conflict labels are explicitly heuristic weight-geometry labels. Apply in this
order: `dormant` if both deltas have no element above tau; `single_sided` if
exactly one delta has no element above tau; `high_conflict` if cosine is at
most -0.5, sign-conflict rate is at least 0.5, and active overlap is at least
0.1; `aligned` if cosine is at least 0.25; `orthogonal` if absolute cosine is
less than 0.1; otherwise `mild_conflict`. Labels do not estimate merge quality.

## Engine API and CLI behavior

The native engine provides two public operations with the same filters and
resource controls: a base/target diff and a base/modelA/modelB radar. Each
reads one tensor pair at a time, or bounded row chunks for a tensor larger
than the configured memory ceiling. `layers`, canonical `components`, and
glob/regex tensor-name filters apply before fetching tensor bytes. Shards are
matched strictly by tensor name, independent of shard layout. An HTTP source
may read only the length prefix, bounded JSON header, selected tensor byte
ranges, and explicitly required config/index JSON. It must not fetch
unselected tensor payloads. `index.json` shard paths reject traversal.

The Node CLI exposes `alter diff` and `alter radar`, with plain-text and JSON
output, `--out`, self-contained `--html`, `--layers`, `--component`, repeated
`--tensor-pattern` glob or `--tensor-regex` filters, optional `--heads`,
`--noise-floor`, `--max-working-memory-bytes`, and `--max-remote-bytes`. Exit
codes are 0 report created, 2 invalid input or request-level format/mismatch
error, 3 resource/time limit, and 4 remote network/fetch failure. Per-tensor shape
mismatches are represented as `shapeMismatch` rows in an otherwise successful
report and do not change the exit code. It never downloads a complete remote
checkpoint.

Native `--heads` output requires every compared source to have a complete,
valid `(query_heads, kv_heads, head_dim)` tuple and all tuples to match. An
unavailable layout omits slices with `head_layout_unavailable`; differing
layouts omit slices with `head_layout_mismatch`. Ordinary tensor metrics remain
available.

The Workbench downloads versioned JSON reports and SVG visualizations. The
`--html` self-contained report is a native CLI output; it is not a Workbench
download action.

## Browser and Workbench contract

Browser analysis runs in a Web Worker and uses `File.slice()` or HTTP Range.
The Workbench adds Diff, Radar, and Load JSON Report modes. The synthetic
fixture is labelled synthetic. The result view shows the schema version,
source provenance, selected filters, noise-floor assumptions, decoded dtype,
resize rows, bytes read, heuristic label caveat, an interactive layer by
component heatmap, a filterable/sortable tensor table, and JSON/SVG downloads.
Existing estimator and capability boundaries remain visible. Landing files,
copy, styles, and tests are out of scope.

## Memory and safety invariants

- CPU-only NumPy decoding. F32/F16/BF16 decode to F32; BF16 uses explicit
  little-endian bit-shift decoding and rejects unsupported host endianness.
- I8/U8/unknown dtypes are skipped with structured warnings.
- Head metadata is bounded before selector allocation: query/KV head counts
  and head dimension each cap at 4,096; a tensor may emit at most 4,096 slices
  and a run at most 25,000. Exceeding a head resource cap fails with the
  structured resource-limit exit code.
- Emit native head slices only when every compared source has the same complete
  query-head, KV-head, and head-dimension tuple. Omit them with a structured
  `head_layout_unavailable` or `head_layout_mismatch` warning otherwise; keep
  ordinary tensor metrics.
- Validate file sizes, header lengths, offsets, non-overlap, shard count,
  tensor count, per-tensor size, network bytes, timeout, and cancellation
  before/while reading. Reject unsafe shard paths.
- Regex filters use a timeout-capable engine with a per-search deadline and
  the operation deadline; a pathological expression fails as a timed-out
  operation instead of blocking header filtering.
- Report actual read/decode accounting; never infer it from tensor count.
- No weight files are committed. Tests use generated temporary synthetic
  Safetensors only.
- No model, benchmark, or fixture run is performed by default during this work.

If the existing source contract makes an item above impossible, the owning
agent must report the exact conflict before changing the interface. The
coordinator owns any contract revision and records the reason here.
