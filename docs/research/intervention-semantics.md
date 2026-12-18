# Intervention semantics

Alter interventions are controlled comparisons. The model is evaluated
on identical tokenized examples before and during one temporary
intervention. An observed metric delta is evidence about that intervention
on those examples; it is not proof of a complete mechanism or a uniquely
responsible component.

## Supported native operations

| Operation | Mathematical operation | Restoration | Scientific limitation |
| --- | --- | --- | --- |
| MLP-channel ablation | Set one intermediate `c_fc` channel to zero at every selected token position | Hook removed after the run | Does not prove the channel is necessary for a broad capability |
| Attention-head ablation | Set the selected head's slice of GPT-2's fused Q/K/V value projection to zero before attention consumes it | Hook removed after the run | Specific to the validated fused GPT-2 layout |
| Layer contribution ablation | Replace the selected attention or MLP module output by zero | Hook removed after the run | Removes a residual contribution, not the whole layer or all downstream effects |
| Activation scaling | Multiply one selected attention or MLP module output by a bounded finite factor | Hook removed after the run | Scaling can interact nonlinearly with normalization and later layers |
| Weight masking | Temporarily replace one flattened contiguous rank-2-or-higher weight value | Original in-memory value restored | Does not export a changed checkpoint or establish a useful pruning rule |
| Activation capture | Detach an explicitly selected GPT-2 location to CPU, optionally selecting token positions | Hook removed deterministically | Captures summaries/values for the supplied run; it does not assign semantic meaning |
| Activation patching | Replace explicit destination positions in a comparison activation with source positions from a reference prompt | Hook removed after the patched forward | Requires equal explicit position lists and measures only the selected behavior |

Token-position restrictions are explicit. The engine rejects empty or
out-of-range position lists and does not silently align positions across
different prompts.

## Required controls

Every intervention test should include, where applicable:

- a no-op control (for example activation scale `1`);
- an independent reference operation;
- repeated execution with a clean model;
- restoration after success and after an exception or cancellation;
- validation that unrelated parameters remain unchanged.

## Interpretation boundaries

An importance scan ranks bounded candidate ablations by measured effect on
the supplied examples. It is exploratory and is not ACDC, a proof of a
circuit, or evidence that the highest-ranked component uniquely controls a
behavior. Multiple comparisons, prompt selection, tokenization, and
metric direction all affect interpretation.

The native backend currently executes local GPT-2-compatible causal
language models only. Inspection of other Safetensors architectures is a
separate, weaker compatibility level.

Dataset experiments repeat a single intervention over independent JSONL rows,
retain failures, and compute paired aggregates over completed rows. They do
not turn a small exploratory dataset into population evidence.
