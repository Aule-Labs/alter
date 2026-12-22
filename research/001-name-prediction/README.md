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
- `results/` — path-scrubbed raw scan JSON and a measured summary; no model
  files or absolute local paths belong in the repository.
- `figures/` — visualization input/output notes.
- `methodology.md` — task design and metric semantics.
- `reproduction.md` — exact commands.
- `limitations.md` — what the experiment cannot establish.

## Completed real-checkpoint run

The case study includes a completed 96-example run on a local
`openai-community/gpt2` checkpoint using Alter's native CPU engine. All 12
layer-0 attention heads were measured in each of 16 evaluation groups, for
192/192 head/group cells (144 task cells and 48 explicit-name control cells;
no warnings). The 16 groups are three IOI-style templates crossed with four
alternative-name groups (12 task groups), plus one explicit-name control crossed
with the same four alternative-name groups (four control groups). Each group
contains six examples. The task dataset balances target identity and whether
the target or alternative name is introduced first. The raw result
records the checkpoint manifest fingerprint, locally computed weight-file
SHA-256, dataset SHA-256, counts, resource limits, and device, without exposing
a local model path. The Hugging Face revision string is operator-supplied
metadata.

Read [the measured results](results/name-preference-gpt2-layer0-summary.md),
[the methodology](methodology.md), and [the limitations](limitations.md).
The report distinguishes measured effects from interpretation and does not
claim a full IOI-circuit reproduction or a novel finding. The checkpoint stays
outside the repository. Reproduction requires a user-supplied local copy; the
scripts do not download model weights.
