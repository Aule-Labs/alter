# Verification commands

Run the JavaScript workspace checks from the repository root:

~~~powershell
npm ci
npm run lint
npm run build
npm test
npm audit
npm pack --dry-run --workspace @aule-labs/alter
~~~

Run the native checks from the repository root after installing the optional dependencies:

~~~powershell
py -3 -m pip install -e "packages/engine[native,test]"
py -3 -m ruff check packages/engine tests/native
py -3 -m pytest -q tests/native
~~~

On this Windows host, py -3 is the Python interpreter used for native execution. The bare python command resolves to a different interpreter without the verified native dependencies. Set ALTER_PYTHON if the CLI or bridge should use another interpreter, and install dependencies into that same environment. The CLI honors ALTER_PYTHON; the bridge also accepts --python, repeated --python-arg, ALTER_ENGINE_PYTHONPATH, or --engine-source.

The root npm test runs contract fixtures and package workspaces; native Python tests run separately. Ruff must be installed from the test extra before its check can pass.

## Numerical runs

The native handoff documents a seeded, randomly initialized, one-layer GPT-2-compatible fixture exercised on CPU with all four interventions, capture, bounded scan, and artifact verification.
A shared browser/native parity fixture is stored at tests/parity/dense-v1.json and read by tests/browser/dense-safetensors.test.ts and tests/native/test_dense_parity.py. It compares hidden activations, baseline logits, layer-0 scale-to-zero intervention logits, target probability, and delta against PyTorch CPU golden values (atol/rtol 1e-6). The browser side uses the existing mocked GPU adapter; this verifies numerical implementation parity, not a physical browser GPU or selected-file UI flow. Latest targeted results were 8/8 browser-file tests and 1/1 native parity test.

A separate public-checkpoint smoke run used openai-community/gpt2 at commit 607a30d783dfa663caf39e06633721c8d4cfcd7e. The model.safetensors SHA-256 was checked against the Hub API LFS hash. The model remained in the OS temp folder; no weights were added to the repository. The following commands ran offline after that download and hash check:

~~~powershell
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$modelRoot = Join-Path $env:TEMP 'alter-gpt2-openai-community-607a30d'
node packages/cli/bin/alter.js model inspect $modelRoot --json
node packages/cli/bin/alter.js experiment run $modelRoot --prompt 'The capital of France is' --target-token ' Paris' --intervention mlp-channel-ablation --layer 0 --channel 0 --device cpu --max-model-bytes 1000000000 --max-context 64 --max-examples 1 --max-forward-passes 2 --timeout 300 --output (Join-Path $modelRoot 'real-gpt2-ablation.alter.json') --json
node packages/cli/bin/alter.js experiment verify (Join-Path $modelRoot 'real-gpt2-ablation.alter.json') --json
~~~

Inspection reported 137,022,720 parameters, 160 tensors, and 550,959,737 model bytes. The one-example, two-forward CPU run measured baseline 0.03224492073059082 and modified 0.03393387421965599 target-token probability (delta +0.0016889534890651703); elapsed time was 3432.187 ms. Artifact e25d643f-7294-406b-8aa0-db65b421cde7.alter verified successfully. This bounded smoke test confirms one supported pretrained checkpoint path, not a general quality benchmark or CUDA support.

## Pretrained weight-masking and logit-difference run

This offline CPU run used the pinned GPT-2 checkpoint described above. The model.safetensors SHA-256 matched the Hub LFS hash before and after the experiment. The model file remained unchanged; no weights were added to the repository.

~~~powershell
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$modelRoot = Join-Path $env:TEMP 'alter-gpt2-openai-community-607a30d'
$artifact = Join-Path $modelRoot 'real-gpt2-weight-mask-logitdiff.alter.json'
node packages/cli/bin/alter.js experiment run $modelRoot --prompt 'The capital of France is' --target-token ' Paris' --negative-token ' London' --metric logit-difference --intervention weight-masking --tensor 'transformer.h.0.mlp.c_fc.weight' --flat-index 0 --mask-value 0 --device cpu --max-model-bytes 1000000000 --max-context 64 --max-examples 1 --max-forward-passes 2 --timeout 300 --output $artifact --json
node packages/cli/bin/alter.js experiment verify $artifact --json
~~~

Baseline logit difference was 2.7228546142578125; modified was 2.7230606079101562; delta was +0.00020599365234375; target-probability delta was +0.000016201287508014; elapsed time was 3365.057 ms. Artifact e85133ed-242f-417d-81fb-af510ba7ff97.alter verified successfully. The model.safetensors SHA-256 was identical before and after: 248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707.
For delivery verification, build the personal-site static output and check /alter-ai/, /alter-ai/workbench/, nested route refresh, static JS/CSS assets, and /alter-ai/llms.txt. Production deployment claims require successful Vercel deployment status and live HTTP checks. Render and npm publication remain deferred.

See execution test results and native engine architecture for timestamped evidence and limitations. A command should be described as passed only after it has actually been run against the integrated revision.
