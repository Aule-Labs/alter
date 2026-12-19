# Reproduction

These commands are intentionally explicit about the model path. Alter does
not download weights.

```powershell
node research/001-name-prediction/scripts/generate_dataset.mjs `
  --output research/001-name-prediction/dataset/name-preference.jsonl

node research/001-name-prediction/scripts/run_attention_scan.mjs `
  --model C:\path\to\local\gpt2 `
  --dataset research/001-name-prediction/dataset/name-preference.jsonl `
  --model-revision ca2fb2126851846203760056ed55b201030ee9d5 `
  --layer 0 --max-components 12 --device cpu `
  --max-total-forward-passes 4096 --timeout 1800 `
  --output research/001-name-prediction/results/name-preference-gpt2-layer0.json

node research/001-name-prediction/scripts/render_scan_report.mjs `
  --input research/001-name-prediction/results/name-preference-gpt2-layer0.json `
  --output research/001-name-prediction/figures/name-preference-gpt2-layer0.svg `
  --summary research/001-name-prediction/results/name-preference-gpt2-layer0-summary.md
```

The runner invokes the real CLI and native Python engine. It fails rather than
substituting a fixture when the checkpoint, tokenizer, target token, or scan
cell is unsupported. The paths above reproduce the committed dataset and scan
configuration. `--model` must point to a local copy; the runner computes
SHA-256 from the local Safetensors files. The revision is operator-supplied
metadata and is not verified against the Hub. The tool never downloads weights.
The raw result contains condition/template/name-group scan outputs and omits
absolute local paths.

The separate reference check uses direct Hugging Face model operations and
does not call Alter's measurement functions:

```powershell
py -3 research/001-name-prediction/scripts/reference_attention_head.py `
  --model C:\path\to\local\gpt2 `
  --prompt "When Alice and Bob went to the store, Alice gave a book to Bob. Bob gave the book to" `
  --target " Alice" --negative " Bob" --layer 0 --head 0
```
