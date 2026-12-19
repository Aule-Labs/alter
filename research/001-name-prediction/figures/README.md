# Figures

Figures must be generated from completed scan JSON files. The current figure
keeps the IOI-style task and explicit-name positive control separate. It uses a
signed diverging scale with an explicit zero and shows missing cells as
unavailable rather than zero. It does not use fixture data.

Generate an accessible SVG from completed data:

```powershell
node research/001-name-prediction/scripts/render_scan_report.mjs `
  --input research/001-name-prediction/results/name-preference-gpt2-layer0.json `
  --output research/001-name-prediction/figures/name-preference-gpt2-layer0.svg `
  --summary research/001-name-prediction/results/name-preference-gpt2-layer0-summary.md
```

The renderer emits per-template head effects, baseline group means, ranked
signed effects by condition, and an ARIA description. It does not invent
missing cells or normalize away the zero baseline.
