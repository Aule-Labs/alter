# Superseded preliminary scan summary

**Historical result:** this earlier two-head, 36-example scan is not the
flagship case-study result. It predates the balanced target-introduction-order
dataset. The current full scan is documented in
[`name-preference-gpt2-layer0-summary.md`](name-preference-gpt2-layer0-summary.md).

Execution date: 2026-12-18

This summary records one completed bounded scan, not a benchmark or a claim of
mechanistic discovery.

## Checkpoint and configuration

- Model: `openai-community/gpt2`
- Hugging Face revision: `ca2fb2126851846203760056ed55b201030ee9d5`
- `model.safetensors` SHA-256:
  `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`
- Alter manifest fingerprint:
  `manifest-sha256:d882ee859c7e1931d17237849bccb8c0ac4892aa8d1dee715ceebbad1a5d0397`
- Dataset: 36 deterministic examples, 3 templates, 6 name pairs, both role
  orders.
- Engine: native `pytorch-cpu`.
- Intervention: layer-0 GPT-2 attention-head ablation, heads 0 and 1.
- Metric: mean positive-minus-negative next-token logit difference.
- Completed groups: 4 negative-token groups, 9 examples per group.
- Total candidate cells: 8; all completed with no scan warnings.

## Observed cells

| Negative token | Head | Baseline | Modified | Signed change | Runtime (ms) |
|---|---:|---:|---:|---:|---:|
| ` Bob` | 0 | 1.97609498765734 | 2.65111117892795 | +0.675016191270616 | 4681.811 |
| ` Bob` | 1 | 1.97609498765734 | 2.27838982476128 | +0.302294837103950 | 1052.497 |
| ` Alice` | 0 | 2.27365324232313 | 2.03369140625000 | -0.239961836073133 | 3811.472 |
| ` Alice` | 1 | 2.27365324232313 | 2.31534576416016 | +0.041692521837023 | 1066.860 |
| ` Carol` | 0 | 0.853235032823351 | 1.87688869900174 | +1.023653666178390 | 3823.741 |
| ` Carol` | 1 | 0.853235032823351 | 1.13441933525933 | +0.281184302435981 | 1051.354 |
| ` Dave` | 0 | 1.76299455430773 | 2.52690972222222 | +0.763915167914497 | 3848.521 |
| ` Dave` | 1 | 1.76299455430773 | 1.33772108289931 | -0.425273471408420 | 1052.000 |

## What can be inferred

The two tested layer-0 heads changed the measured relative preference on these
examples, with signed effects that vary by negative-token group. That is the
measured result.

It does **not** establish that either head uniquely implements indirect-object
identification, that the effect generalizes to other layers or prompts, or
that this is the same circuit studied in published IOI work. The sample is
small, the scan is exploratory, and no correction for multiple comparisons was
applied.

The raw JSON was kept outside the repository because it contains the local
checkpoint path. Re-run the commands in `../reproduction.md` to regenerate it.
