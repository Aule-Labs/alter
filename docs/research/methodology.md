# Experimental methodology

Alter experiments compare a defined metric before and after one controlled intervention under the same model, inputs, backend, and resource budget. Each artifact should record a model identifier and fingerprint, architecture, backend, evaluation examples, intervention parameters, baseline and modified measurements, aggregate deltas, warnings, and limitations.

## Evaluation design

Use a measurable objective such as the probability of an explicitly identified target token at a specified prediction position. Keep discovery and verification examples separate when investigating candidate components. Report per-example values and aggregate mean and median when available. Do not infer statistical confidence without a stated sampling method and assumptions.

## Intervention design

An intervention should name its component, layer, channel or head, token positions, and transformation. The engine must execute the unmodified baseline and intervention on the same examples, clean up hooks even after failure, and report when an intervention is outside the supported model structure. Treat layer ablation, MLP channel ablation, attention-head ablation, activation scaling, and weight masking as distinct operations.

## Interpretation

An observed score change is causal evidence for that intervention on that metric and example set, subject to implementation correctness. It does not establish that the component uniquely implements a broad ability, that no redundant pathways exist, or that the intervention fully removes a capability. Combined ablations may interact and need direct evaluation.

## Reproducibility

Save a versioned portable JSON artifact. Include only metadata and measured results by default. Do not include weights or large activation dumps. Record deterministic seeds, library versions, evaluation details, execution device, resource caps, elapsed time, and exact model fingerprint wherever supported. Validate imported artifacts against the versioned schema and reject inconsistent measurements.
