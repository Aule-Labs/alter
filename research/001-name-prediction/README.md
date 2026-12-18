# Name preference under attention-head ablation

This is Alter's first reproducible mechanistic-interpretability case study.
It asks a narrow educational question:

> How does ablating individual GPT-2 attention heads change the relative
> preference between two candidate names in a bounded indirect-object-style
> continuation task?

This is **not** a reproduction of the published indirect-object
identification circuit literature and makes no novelty claim. It is a small
workflow for measuring conditional effects with Alter's real native engine.

The study requires an explicitly supplied local GPT-2-compatible checkpoint.
Scripts never download weights. Results are exploratory and must be interpreted
with the dataset size, multiple comparisons, tokenizer constraints, and the
engine's architecture limits in mind.

## Layout

- `dataset/` — deterministic JSONL generator and selection notes.
- `configs/` — generated evaluation files are intentionally local artifacts;
  `README.md` explains their shape.
- `scripts/` — generation and bounded attention-head scan runner.
- `results/` — raw scan outputs are local and ignored; no model files belong in
  the repository.
- `figures/` — visualization input/output notes.
- `methodology.md` — task design and metric semantics.
- `reproduction.md` — exact commands.
- `limitations.md` — what the experiment cannot establish.

## Current evidence status

The pipeline is implemented and can be run against a user-supplied local
checkpoint. A result is considered **executed on a real pretrained checkpoint**
only when the runner output records the model path, checkpoint fingerprint, and
completed scan cells. No result is included here unless that command has
actually completed.
