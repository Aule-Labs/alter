# Independent reference comparison

The reference script uses direct Hugging Face/PyTorch operations and does not
import Alter's intervention or metric helpers. It zeros the selected value
projection slice directly in GPT-2's fused Q/K/V output, then calculates the
target-minus-alternative next-token logit difference.

## Completed comparison

On 2026-12-18, Alter's native CPU engine and the independent reference were run
on the same first generated example (`name-000`), using the pinned local
`openai-community/gpt2` checkpoint, float32, layer 0, head 0. Both encode the
target and alternative as one token. The comparison was run after the full scan
completed, using a one-row copy of the committed dataset row.

Checkpoint identity recorded by the scan: the operator supplied revision
`ca2fb2126851846203760056ed55b201030ee9d5` (not checked against a live Hub
response), local weight-file SHA-256
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`, and
Alter manifest fingerprint
`manifest-sha256:d882ee859c7e1931d17237849bccb8c0ac4892aa8d1dee715ceebbad1a5d0397`.
The model path is excluded from the committed result.

| Measurement | Alter native engine | Direct Hugging Face reference | Absolute difference |
|---|---:|---:|---:|
| Baseline logit difference | 3.3051376342773438 | 3.3051376342773438 | 0.0 |
| Ablated logit difference | 3.0233078002929688 | 3.0233078002929688 | 0.0 |
| Modified − baseline | -0.281829833984375 | -0.281829833984375 | 0.0 |

This is exact agreement at the values emitted by both float32 CPU runs for this
one prompt, intervention, checkpoint, and metric. It does not validate other
layers, prompts, models, devices, or intervention types.

The bibliography for the broader IOI investigation is Kevin Ro Wang, Alexandre
Variengien, Arthur Conmy, Buck Shlegeris, and Jacob Steinhardt,
“Interpretability in the Wild: A Circuit for Indirect Object Identification in
GPT-2 Small,” ICLR 2023, [arXiv:2211.00593](https://arxiv.org/abs/2211.00593).
Alter's case study is a bounded educational investigation, not a reproduction
of that paper.
