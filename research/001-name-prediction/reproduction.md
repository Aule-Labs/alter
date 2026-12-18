# Reproduction

These commands are intentionally explicit about the model path. Alter does
not download weights.

```powershell
node research/001-name-prediction/scripts/generate_dataset.mjs `
  --output research/001-name-prediction/dataset/name-preference.jsonl

node research/001-name-prediction/scripts/run_attention_scan.mjs `
  --model C:\path\to\local\gpt2 `
  --dataset research/001-name-prediction/dataset/name-preference.jsonl `
  --layer 0 `
  --max-components 12 `
  --output research/001-name-prediction/results/attention-head-scan.json
```

The runner invokes the real CLI and native Python engine. It fails rather than
substituting a fixture when the checkpoint, tokenizer, target token, or scan
cell is unsupported. Inspect the generated JSON for per-group raw results,
signed effects, warnings, and limitations.
