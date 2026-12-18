# Dataset

Run the deterministic generator from the repository root:

```powershell
node research/001-name-prediction/scripts/generate_dataset.mjs `
  --output research/001-name-prediction/dataset/name-preference.jsonl
```

The generator writes no model files and has no network dependency. The output
is a research input, not a result. The native engine must still validate that
every target and alternative resolves to exactly one tokenizer token before a
scan is accepted.
