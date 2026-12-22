# Methodology

## Question

Measure whether removing one GPT-2 attention head changes the next-token
logit difference between a named target and an alternative in a bounded,
indirect-object-style continuation.

## Dataset construction

`scripts/generate_dataset.mjs` deterministically expands three IOI-style
templates over four names and six unordered pairs. For each pair, both names
take both target/alternative roles, and the target is introduced both before
and after the alternative. This yields 72 task prompts. Each name appears as
target and alternative equally often, and introduction order is balanced
within each template. Each record contains an identifier, prompt, target,
alternative, template, pair, role-order, and introduction-order metadata.
Targets are written with a leading space because GPT-2 tokenization is
whitespace-sensitive.

The dataset also includes 24 explicit-name selection control examples: all six
unordered name pairs, both choices of target, and both candidate-list orders.
The control states which name to select, so it checks whether measured effects
also occur in a simpler task where the answer is named directly. It is a
positive control, not a neutral-context control and not an IOI example.

The runner groups examples by condition, alternative token, and template
because Alter's scan contract uses one negative token per evaluation. It
creates 16 evaluation groups: three task templates crossed with four
alternative-name tokens (12 groups), plus the explicit-name control crossed
with the same four alternative tokens (four groups). Each group contains six
examples. The raw result retains group identity. The native engine verifies
that each target and alternative maps to exactly one token.

## Measurement

The metric is `logit-difference`:

```text
logit(target) - logit(alternative)
```

For every candidate head, Alter runs the same examples once without the
intervention and once with that head's value-projection slice zeroed. Effects
are paired as modified minus baseline. The scan ranks by absolute effect but
retains signed values, example counts, and warnings.

The complete run measures all 12 layer-0 heads in each of 16 groups, for 192
head/group cells: 144 IOI-style cells and 48 positive-control cells. Thus the
cell count is 12 candidate heads × 16 condition/template/alternative-name
groups, not 12 heads × two broad conditions. Per-template
effects are the example-count-weighted means across four alternative-name
groups. The reported within-template SD is the population SD across those four
group means; it is descriptive between-group spread, not a confidence interval.
The scan does not emit individual per-example deltas, so within-group
uncertainty is not estimated.

## Interpretation

An effect is evidence that the selected head changed this metric on these
prompts. It is not proof that the head uniquely implements name retrieval, that
the behavior generalizes, or that the ablated head is part of a complete
causal circuit. Multiple comparisons and correlated templates require caution.
The positive control helps identify effects that also occur when the target
name is explicitly stated; a difference between conditions does not prove
mechanistic specificity. The task's recipient/subject roles still differ by
design, and the positive control is not a matched neutral-context control.

The study is educational and bounded, not a full reproduction of the published
IOI circuit investigation. That work studies a much broader circuit using
multiple causal-intervention methods: Kevin Ro Wang, Alexandre Variengien,
Arthur Conmy, Buck Shlegeris, and Jacob Steinhardt, “Interpretability in the
Wild: A Circuit for Indirect Object Identification in GPT-2 Small,” ICLR 2023,
[arXiv:2211.00593](https://arxiv.org/abs/2211.00593).
