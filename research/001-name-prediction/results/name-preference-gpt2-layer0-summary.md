# GPT-2 layer-0 attention-head scan

Execution date: 2026-12-19 (UTC timestamp in raw result).

## Checkpoint and design

- Model: local-gpt2-d882ee859c7e1931 (gpt2), 137022720 parameters and 160 tensors.
- Hugging Face revision supplied by the operator: ca2fb2126851846203760056ed55b201030ee9d5; this text is not independently checked against a Hub response.
- Weights SHA-256, computed from the local Safetensors files by the runner: 248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707.
- Weight file model.safetensors: 548105171 bytes; SHA-256 248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707.
- Alter manifest fingerprint: manifest-sha256:d882ee859c7e1931d17237849bccb8c0ac4892aa8d1dee715ceebbad1a5d0397.
- Dataset: 96 examples across 4 templates; 28524 bytes; SHA-256 02383baea5995af79c443ddcfe2e7c999a07222d379f63506c4dba8f14f545b0.
- Execution: cpu; GPT-2 layer 0; all 12 heads scanned.
- Completed cells: 192/192; missing cells: 0; scan warnings: 0.
- Coverage: 12 candidate heads × 16 condition/template/alternative-name groups = 192 completed cells; 6 examples per group.
- ioi-task: 12 groups, 3 template(s) × 4 alternative-name groups, 72 examples.
- explicit-name-control: 4 groups, 1 template(s) × 4 alternative-name groups, 24 examples.
- Forward passes: 2304 completed (runner estimate 2304; configured cap 4096).
- Runner wall time: 250091 ms including hashing, child-process startup, and orchestration; cumulative native scan time was 232825.944 ms and excludes runner overhead.
- Aggregate limits: 16777216 dataset bytes, 10737418240 weight bytes, 128 rows, 32 groups, 32 candidates per group, 4096 forwards, 1800 seconds.
- The IOI-style task has 72 prompts over three templates; target identity and whether target or alternative is introduced first are balanced within each template. The explicit-name selection control has 24 prompts with target identity and candidate-list order balanced.

## Measurements

Effect is modified minus baseline for target-token logit difference (target logit minus alternative logit). Positive values raise the target’s relative preference; negative values lower it. The attention-head scan ranks individual layer-0 head ablations.

### Pooled signed effects by condition

| Condition | Head | Mean Δ | Prompts |
|---|---:|---:|---:|
| ioi-task | 0 | +0.655030 | 72 |
| ioi-task | 1 | -0.187314 | 72 |
| ioi-task | 2 | -0.030878 | 72 |
| ioi-task | 3 | -0.003282 | 72 |
| ioi-task | 4 | -0.041855 | 72 |
| ioi-task | 5 | -0.010303 | 72 |
| ioi-task | 6 | +0.015942 | 72 |
| ioi-task | 7 | -0.214197 | 72 |
| ioi-task | 8 | -0.016065 | 72 |
| ioi-task | 9 | +0.182247 | 72 |
| ioi-task | 10 | -1.621464 | 72 |
| ioi-task | 11 | +0.079965 | 72 |
| explicit-name-control | 0 | +0.362308 | 24 |
| explicit-name-control | 1 | +0.749364 | 24 |
| explicit-name-control | 2 | -0.235266 | 24 |
| explicit-name-control | 3 | +0.319839 | 24 |
| explicit-name-control | 4 | +0.059401 | 24 |
| explicit-name-control | 5 | +0.288806 | 24 |
| explicit-name-control | 6 | -0.145575 | 24 |
| explicit-name-control | 7 | -0.157602 | 24 |
| explicit-name-control | 8 | -0.075572 | 24 |
| explicit-name-control | 9 | +0.075986 | 24 |
| explicit-name-control | 10 | +0.594914 | 24 |
| explicit-name-control | 11 | -0.065952 | 24 |

### Per-template effects

The SD column is population SD across the four alternative-name group means. It describes between-group spread, not sampling uncertainty within prompts.

| Condition | Template | Head | Mean Δ | SD across name-group means | Prompts | Groups |
|---|---:|---:|---:|---:|---:|---:|
| ioi-task | Repeated giving | 0 | +0.244754 | 0.718723 | 24 | 4 |
| ioi-task | Repeated giving | 1 | -0.061308 | 0.351108 | 24 | 4 |
| ioi-task | Repeated giving | 2 | -0.061236 | 0.174926 | 24 | 4 |
| ioi-task | Repeated giving | 3 | +0.071711 | 0.149543 | 24 | 4 |
| ioi-task | Repeated giving | 4 | -0.068932 | 0.131494 | 24 | 4 |
| ioi-task | Repeated giving | 5 | +0.094416 | 0.120294 | 24 | 4 |
| ioi-task | Repeated giving | 6 | +0.010439 | 0.154946 | 24 | 4 |
| ioi-task | Repeated giving | 7 | -0.736703 | 0.854900 | 24 | 4 |
| ioi-task | Repeated giving | 8 | -0.120800 | 0.157873 | 24 | 4 |
| ioi-task | Repeated giving | 9 | +0.339531 | 0.265778 | 24 | 4 |
| ioi-task | Repeated giving | 10 | -2.018949 | 0.309260 | 24 | 4 |
| ioi-task | Repeated giving | 11 | +0.080703 | 0.091978 | 24 | 4 |
| ioi-task | Library handoff | 0 | +1.968322 | 1.459423 | 24 | 4 |
| ioi-task | Library handoff | 1 | -0.100336 | 0.395911 | 24 | 4 |
| ioi-task | Library handoff | 2 | +0.122122 | 0.202572 | 24 | 4 |
| ioi-task | Library handoff | 3 | +0.084253 | 0.268581 | 24 | 4 |
| ioi-task | Library handoff | 4 | -0.073093 | 0.082006 | 24 | 4 |
| ioi-task | Library handoff | 5 | +0.018883 | 0.068957 | 24 | 4 |
| ioi-task | Library handoff | 6 | -0.015313 | 0.141562 | 24 | 4 |
| ioi-task | Library handoff | 7 | +0.261823 | 0.261321 | 24 | 4 |
| ioi-task | Library handoff | 8 | +0.047683 | 0.153117 | 24 | 4 |
| ioi-task | Library handoff | 9 | -0.008041 | 0.432030 | 24 | 4 |
| ioi-task | Library handoff | 10 | -1.369901 | 0.746893 | 24 | 4 |
| ioi-task | Library handoff | 11 | +0.010352 | 0.076263 | 24 | 4 |
| ioi-task | After-class exchange | 0 | -0.247986 | 0.167906 | 24 | 4 |
| ioi-task | After-class exchange | 1 | -0.400298 | 0.433563 | 24 | 4 |
| ioi-task | After-class exchange | 2 | -0.153520 | 0.106822 | 24 | 4 |
| ioi-task | After-class exchange | 3 | -0.165809 | 0.177822 | 24 | 4 |
| ioi-task | After-class exchange | 4 | +0.016459 | 0.042552 | 24 | 4 |
| ioi-task | After-class exchange | 5 | -0.144208 | 0.116447 | 24 | 4 |
| ioi-task | After-class exchange | 6 | +0.052698 | 0.148701 | 24 | 4 |
| ioi-task | After-class exchange | 7 | -0.167711 | 0.311763 | 24 | 4 |
| ioi-task | After-class exchange | 8 | +0.024921 | 0.138838 | 24 | 4 |
| ioi-task | After-class exchange | 9 | +0.215252 | 0.211404 | 24 | 4 |
| ioi-task | After-class exchange | 10 | -1.475541 | 0.422212 | 24 | 4 |
| ioi-task | After-class exchange | 11 | +0.148839 | 0.078701 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 0 | +0.362308 | 0.991421 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 1 | +0.749364 | 0.261164 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 2 | -0.235266 | 0.569617 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 3 | +0.319839 | 0.331902 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 4 | +0.059401 | 0.144482 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 5 | +0.288806 | 0.201373 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 6 | -0.145575 | 0.078711 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 7 | -0.157602 | 0.743375 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 8 | -0.075572 | 0.153825 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 9 | +0.075986 | 0.353285 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 10 | +0.594914 | 0.111903 | 24 | 4 |
| explicit-name-control | Explicit-name selection control | 11 | -0.065952 | 0.066732 | 24 | 4 |

### Baseline group means

Each value is the unablated target-minus-alternative logit difference averaged over six task examples or six explicit-control examples.

| Condition | Template | Alternative name | Baseline mean | Prompts |
|---|---|---|---:|---:|
| ioi-task | Repeated giving | Alice | 2.434100 | 6 |
| ioi-task | Repeated giving | Bob | 1.694546 | 6 |
| ioi-task | Repeated giving | Carol | 1.985808 | 6 |
| ioi-task | Repeated giving | Dave | 1.547390 | 6 |
| ioi-task | Library handoff | Alice | 0.837344 | 6 |
| ioi-task | Library handoff | Bob | 1.581665 | 6 |
| ioi-task | Library handoff | Carol | 0.770114 | 6 |
| ioi-task | Library handoff | Dave | 1.358121 | 6 |
| ioi-task | After-class exchange | Alice | 1.729595 | 6 |
| ioi-task | After-class exchange | Bob | 1.446838 | 6 |
| ioi-task | After-class exchange | Carol | 2.357467 | 6 |
| ioi-task | After-class exchange | Dave | 1.719034 | 6 |
| explicit-name-control | Explicit-name selection control | Alice | 0.340005 | 6 |
| explicit-name-control | Explicit-name selection control | Bob | -0.124924 | 6 |
| explicit-name-control | Explicit-name selection control | Carol | 0.580652 | 6 |
| explicit-name-control | Explicit-name selection control | Dave | 0.813508 | 6 |

## Interpretation and limitations

- These are measured conditional effects on generated prompts using real pretrained GPT-2 weights and Alter’s native CPU engine.
- The explicit-name selection control checks how the same name metric responds when the requested answer is stated directly. It is a separate positive control and is not evidence that the IOI-style behavior has been isolated.
- Head effects vary by prompt template and alternative-name group; ablation effects alone do not establish a unique mechanism or generalize beyond this dataset.
- The scan recorded 192 of 192 expected head/group cells. Missing cells are listed below and shown as unavailable; they are not treated as zero.
- The scan contract reports group means but not per-example effects. No within-group confidence intervals can be calculated; the group SD is descriptive only.
- The 192-cell family is exploratory; no multiple-comparison correction was applied.
- Name-pair and ordering balance are controls for lexical and position effects. The positive control does not replace a matched neutral-context control.
- This is an educational bounded ablation study, not a full reproduction of published IOI-circuit research and not a novelty claim.

## Missing cells

- None.

Raw JSON contains no local checkpoint paths. The checkpoint remains local and is not included in the repository.
