# Figures

Figures must be generated from completed `results/attention-head-scan.json`
files. Use a signed diverging scale with an explicit zero and show missing
cells as unavailable rather than zero. Do not commit a chart that contains
fabricated or fixture data without labeling it as such.

Generate an accessible SVG from completed data:

```powershell
node research/001-name-prediction/scripts/render_scan_report.mjs `
  --input <scan-json> `
  --output <figure.svg>
```

The renderer emits a signed bar view and an ARIA description; it does not
invent missing cells or normalize away the zero baseline.
