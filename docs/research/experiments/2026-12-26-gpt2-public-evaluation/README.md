# Public GPT-2 optimization evaluation

This bundle records the bounded CPU optimizer's negative pilots, one accepted
target-token-probability run, its exact rerun, and a separate answer-accuracy
check. The result is narrow: it shows the exported checkpoint assigns more
probability to the correct answer marker on the selected WinoGrande rows. It
did not improve multiple-choice accuracy on those rows.

## Accepted run

The source was `openai-community/gpt2`, revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`. Its source checkpoint manifest
fingerprint is
`a4c9b44474bcb1e3684c3381045a93abe1950ff1e72f8826cf14cea65ad58d2c`.

The 80-row held-out WinoGrande objective mean correct-answer-marker
probability rose from `0.0115215455` to `0.0202296320`, an absolute lift of
`0.0087080865`. The run used the configured minimum lift `0.001`, one-sided
paired sign-flip test `p = 0.0002440810`, and one-sided 95% bootstrap lower
bound `0.0056169138`. The independent ARC-Challenge validation regression set
(18 examples) improved by `0.0023038857`, within its maximum allowed worsening
of `0.02`.

The optimizer selected two edits in sequence: ablate attention head 0 in layer
0, then ablate MLP neuron 0 in layer 0. It used CPU only, `256/256` allowed
forward passes, four model loads, and about 7.4 seconds. Export wrote a
Safetensors checkpoint, recorded two reversible history entries with hashes of
the original request and result bytes, reloaded the model, and measured a
maximum logit difference of `0.0` against tolerance `1e-5`. The exported
Safetensors SHA-256 is
`5db2ceed7bd32d27269179faed9b105e4d511edc08766906250178ecb7581fa5`; the full
output checkpoint fingerprint is
`b6772ebd92ad4d1e3a4aaf211f93900614613791fab6043d8c9e1a92c4426951`.

The runner was repeated with the same pinned inputs and exclusion protocols.
The objective metrics, selected interventions, output checkpoint fingerprint,
and Safetensors hash matched exactly.

## Accuracy and scope

The separate exact-choice check used the labels shown in each prompt and
compared the source and exported models on the same rows:

| Split | Source accuracy | Exported accuracy | Paired gains / losses |
| --- | ---: | ---: | ---: |
| WinoGrande dev, 80 examples | 50/80 (62.5%) | 50/80 (62.5%) | 0 / 0 |
| ARC-Challenge validation, 18 examples | 4/18 (22.2%) | 4/18 (22.2%) | 0 / 0 |

The one-sided exact McNemar p-value is `1.0` on both sets because there were no
discordant predictions. The accepted metric is correct-answer-marker
probability; it is not a gain in answer accuracy, factuality, hallucination
resistance, reasoning, or calibration. The evaluation remains conditional on
these selected examples and does not establish broad capability improvement.
The paired sign-flip test assumes sign-symmetric paired deltas, and the
bootstrap assumes independent examples; this experiment does not establish
those assumptions.

The `+0.001` minimum lift was chosen after a 48-example pilot and before the
80-example held-out run. Earlier runs used `+0.01` and were rejected. Across
five gate-bearing optimizer runs (two initial 30-example tasks, one 48-example
run at `+0.01`, one 48-example run at `+0.001`, and this 80-example run), the
Bonferroni-adjusted p-value for the accepted run is `0.0012204052`. The final
80 held-out row IDs were excluded from the preceding protocol files. Because
the gate was adjusted after pilot results, a future replication with the
protocol locked before any pilot would give stronger independent confirmation.

## Reproduce

The tested source is the public branch
[`codex/full-product-2026-12-26`](https://github.com/Aule-Labs/alter/tree/codex/full-product-2026-12-26).
Clone that branch before running the command below:

```sh
git clone --branch codex/full-product-2026-12-26 https://github.com/Aule-Labs/alter.git
cd alter
```

The repository does not contain model weights, dataset rows, or generated
request prompts. Obtain the public inputs to a temporary directory. The runner
does not download them. It verifies the model and dataset pins before
execution. Required local layout:

- `gpt2/`: the pinned `openai-community/gpt2` snapshot, including
  `model.safetensors` and tokenizer/config files.
- `winogrande-1.1.zip`: the official WinoGrande 1.1 archive.
- `arc-challenge/`: the ARC-Challenge train and validation parquet files.

Run from the repository root with the engine verification dependencies
installed:

```sh
PYTHONPATH=packages/engine/src python3 scripts/reproduce-gpt2-public-evaluation.py \
  --model-dir /tmp/alter-public-optimization-2026-12-26/gpt2 \
  --winogrande-zip /tmp/alter-public-optimization-2026-12-26/winogrande-1.1.zip \
  --arc-dir /tmp/alter-public-optimization-2026-12-26/arc-challenge/ARC-Challenge \
  --sample-profile high-power \
  --minimum-improvement 0.001 \
  --exclude-protocol docs/research/experiments/2026-12-26-gpt2-public-evaluation/winogrande-protocol.json \
  --exclude-protocol docs/research/experiments/2026-12-26-gpt2-public-evaluation/arc-test-protocol.json \
  --exclude-protocol docs/research/experiments/2026-12-26-gpt2-public-evaluation/pilot-powered-48/protocol.json \
  --exclude-protocol docs/research/experiments/2026-12-26-gpt2-public-evaluation/pilot-threshold-001-48/protocol.json \
  --output-dir /tmp/alter-public-optimization-2026-12-26/reproduced
```

The script writes `request.json`, `result.json`, `protocol.json`, `export.json`,
and `behavioral-check.json` in the output directory. `request.json` contains
the generated public dataset prompts and should stay out of source control. The
committed protocol, result, export, and behavioral-check files contain the
selected public row IDs and aggregate evidence, not prompt text or raw rows.

The command above was replayed from a separate clean clone of the public branch
at commit `ac5b78b`. The regenerated request SHA-256 was
`c2b35dd258dcdf532d765596d1a17e680057be965426c6d48fbc74b416434d78`; the
committed result SHA-256 is
`71f505c15685a6ee0692e63414020e3da142b26d1e6e1a770c8029d51c74c343`. The
export history binds to both committed hashes. A second clean clone replay
returned the same held-out lift (`+0.0087080865`), statistical result
(`p = 0.0002440810`), and checkpoint fingerprint
`b6772ebd92ad4d1e3a4aaf211f93900614613791fab6043d8c9e1a92c4426951`.
Runtime duration and generated export/history IDs vary by run, so the result
file digest also varies with timing; each generated export binds to its exact
request and result digests.

## Dataset and model pins

- Model: [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2),
  revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`; Safetensors SHA-256
  `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
- WinoGrande 1.1: [authors' repository](https://github.com/allenai/winogrande),
  official archive SHA-256
  `3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318`.
- ARC-Challenge: [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc),
  revision `210d026faf9955653af8916fad021475a3f00453`; train parquet SHA-256
  `e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb`,
  validation parquet SHA-256
  `395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05`, and
  test parquet SHA-256
  `62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9`.

Examples are selected by SHA-256 ordering over a fixed seed, split name, and
public row ID. Each protocol records the selected IDs and hashes for the
generated evaluation specs. The objective metric is the mean softmax
probability assigned to the correct single-token answer marker (` A`, ` B`,
` C`, or ` D`).

## Recorded runs

| Run | Held-out objective | Lift | Minimum | p-value | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Initial WinoGrande, 30 rows | 0.009236 → 0.012037 | +0.002801 | +0.01 | 1.0 | Rejected |
| Initial ARC-Challenge test, 30 rows | 0.009349 → 0.007147 | −0.002201 | +0.01 | 1.0 | Rejected |
| Powered WinoGrande pilot, 48 rows | 0.009022 → 0.012312 | +0.003290 | +0.01 | 1.0 | Rejected |
| WinoGrande threshold pilot, 48 rows | 0.007779 → 0.011523 | +0.003744 | +0.001 | 0.062973 | Rejected |
| Accepted WinoGrande run, 80 rows | 0.011522 → 0.020230 | +0.008708 | +0.001 | 0.000244 | Accepted |

All failed candidates were rejected before export. The evidence files are in
this directory and its `pilot-*` and `accepted-heldout-80` subdirectories. The
accepted checkpoint itself is not checked in.

## Verification

- Native engine and evaluator: `340 passed` in
  `PYTHONPATH=packages/engine/src:tests/native python -m pytest -q tests/native`.
- Shared/SDK contract tests: `39 passed` in the direct framework/optimization
  contract suite; the full JavaScript workspace suite passed 203 tests with
  two optional MCP E2Es skipped.
- The public-checkpoint MCP optimize/export E2E passed 25 tests with one
  separate optional fixture E2E skipped. It accepted two interventions, used
  256 passes, exported/reloaded, and verified history hashes and logit parity.
- The native restore command restored the pinned original GPT-2 from its
  accepted export history. Separate evaluator runs loaded both the exported
  checkpoint and restored original and returned finite sequence metrics.
- Five workspace builds, lint, Ruff, and the 12-case browser route/accessibility
  check passed; full commands are in the local implementation memo and handoff.
- The reproducible experiment run above reported `256` optimizer forward
  passes; the additional answer-accuracy check reported `196` forward passes
  and two model loads.

The experiment is publicly reproducible from the branch above. It is not merged
to `main`, and the Landing page changes have not been deployed.
