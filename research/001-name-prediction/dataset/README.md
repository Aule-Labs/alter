# Dataset

Run the deterministic generator from the repository root:

```powershell
node research/001-name-prediction/scripts/generate_dataset.mjs `
  --output research/001-name-prediction/dataset/name-preference.jsonl
```

The generator writes no model files and has no network dependency. It produces
72 IOI-style prompts across three templates and 24 explicit-name selection
positive-control prompts. For each name pair, it varies which name fills the
target role and which candidate is introduced first; both factors are balanced
within each template. The control also balances target identity and
candidate-list order. The output is a research input, not a result.
The native engine validates that every target and alternative resolves to
exactly one tokenizer token before a scan is accepted.
