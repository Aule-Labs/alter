# Methodology

## Question

Measure whether removing one GPT-2 attention head changes the next-token
logit difference between a named target and an alternative in a bounded,
indirect-object-style continuation.

## Dataset construction

`dataset/generate_dataset.mjs` deterministically expands three templates over
four names and six unordered pairs. Every pair is evaluated in both role
orders, so each name appears as the target and alternative equally often.
Each record contains an identifier, prompt, target, alternative, template,
pair, and ordering metadata. Targets are written with a leading space because
GPT-2 tokenization is whitespace-sensitive.

The runner groups examples by alternative token because the current Alter scan
contract uses one negative token per evaluation. It creates one evaluation file
per alternative group and preserves the group identity in the aggregate output.
The native engine remains the authority for the single-token validation.

## Measurement

The metric is `logit-difference`:

```text
logit(target) - logit(alternative)
```

For every candidate head, Alter runs the same examples once without the
intervention and once with that head's value-projection slice zeroed. Effects
are paired as modified minus baseline. The scan ranks by absolute effect but
retains signed values, example counts, and warnings.

## Interpretation

An effect is evidence that the selected head changed this metric on these
prompts. It is not proof that the head uniquely implements name retrieval, that
the behavior generalizes, or that the ablated head is part of a complete
causal circuit. Multiple comparisons and correlated templates require caution.
