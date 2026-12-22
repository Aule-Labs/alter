# Selection-aware statistics helpers

`alter_engine.research_stats` contains pure functions for caller-supplied
per-observation effects. It does not read checkpoints, run a model, infer
prompt-level values from group summaries, or publish study results.

## Functions

### Bootstrap mean difference

`bootstrap_mean_difference(group_a, group_b, ...)` estimates
`mean(group_a) - mean(group_b)` and returns a percentile confidence interval.
It independently samples each group with replacement, preserves each observed
group size, uses the requested seed, and linearly interpolates percentile
endpoints. The groups may have different sizes. This is an independent-sample
method; it does not infer paired observations from equal lengths. The caller
must supply the correct experimental unit. The target is the difference in
arithmetic means of the two supplied sample distributions, under an IID
per-observation sampling assumption. The function does not claim population
uncertainty for convenience-sampled or dependent prompts. Clustered or
repeated observations need a cluster-aware or stratified bootstrap, which is
not implemented here.

The result includes the observed difference, interval endpoints, confidence
level, seed, resample count, and input counts. Resampling is bounded to 100,000
iterations. The default confidence level is 95% and the default seed is zero;
callers should record their chosen values with the result.

The resample ceiling bounds iteration count, not total work. The bootstrap
samples every input observation on each iteration and sorts the resample
statistics; the permutation helper likewise revisits every observation for
each candidate head and iteration. Callers must bound input sizes and choose
the resample count for their available CPU budget. These helpers do not
provide a wall-clock guarantee.

### Template breakdown

`template_breakdown(observations, head_id)` groups explicit records with
`head`, `template`, and `effect` fields and returns each matching template's
prompt count and mean effect. It expects raw per-observation values and does
not accept group-mean tables as if they were prompts.

### Holm-Bonferroni correction

`holm_bonferroni(p_values)` takes exactly twelve p-values, one for each
predeclared candidate head. It sorts the tests, applies descending Holm
multipliers, enforces monotonic adjusted values, and restores the input order.
Holm controls family-wise error under arbitrary dependence when the input
p-values themselves are valid. It cannot make invalid or post-selected
uncorrected p-values valid.

### Max-statistic permutation

`max_statistic_permutation_test(effects_by_head, group_labels, blocks, ...)`
requires aligned per-prompt effects for twelve heads and two group labels.
It permutes group labels independently within each caller-supplied block while
preserving that block's group counts. For every permutation it computes all
head-wise absolute mean differences and retains the maximum. The reported
Monte Carlo p-value for the observed selected top head compares its absolute
effect with this family-wise maximum distribution and uses the plus-one
correction. Equal absolute observed effects select the smallest head ID for a
stable result.

The caller must justify exchangeability of group labels within every block.
Every block must contain observations from both groups. The function does not
establish exchangeability, random assignment, or causal identification. It
returns the null maximum distribution so callers can inspect the exact
resampling output and its resolution.

## Research 001 boundary

The checked-in Research 001 dataset stores prompts and design labels. Its
result JSON stores group-level summaries, not per-prompt intervention effects.
The summary cells cannot be expanded into prompt-level values. The task and
explicit-name control also use structurally different prompt templates, so a
valid group-label permutation and exchangeable block definition have not been
established. These helpers are not run on Research 001, and this change
produces no corrected p-value, confidence interval, or revised head claim.

The dataset reuses unordered name pairs across task templates. Treating each
prompt as an independent bootstrap draw would ignore that repeated design
structure. A future analysis must retain prompt-level effects and resample at
the justified cluster or stratum level before interpreting an interval as
population uncertainty; this implementation only supplies the IID method.

If a future run retains each prompt's effect for each candidate head, it must
also define and justify the estimand, experimental unit, group labels, and
permutation blocks before reporting a selection-adjusted result. Until then,
keep the existing selected-head context attached to any description of the
exploratory finding and do not treat aggregate summaries as raw observations.

## Test scope

`tests/native/test_research_stats.py` checks hand-computed bootstrap,
template, and Holm examples; deterministic seeds; family size; invalid values;
configured minimum prompt counts; mismatched prompt arrays; and permutation
block requirements. These are synthetic helper tests. They do not execute
Research 001 or establish a scientific result for that study.
