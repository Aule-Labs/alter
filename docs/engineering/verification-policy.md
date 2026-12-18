# Verification policy

Every capability is reported with separate evidence levels:

- **IMPLEMENTED** — code exists and is reachable through a supported path.
- **SYNTHETICALLY VERIFIED** — deterministic fixture tests pass.
- **REFERENCE VERIFIED** — an independent calculation agrees within a stated
  tolerance.
- **PRETRAINED CHECKPOINT VERIFIED** — a real, explicitly supplied checkpoint
  was run and its identity/hash is recorded.
- **HARDWARE VERIFIED** — the named hardware path was actually exercised.
- **NOT VERIFIED** — implementation or evidence is incomplete.
- **UNSUPPORTED** — the engine rejects the capability explicitly.

Schema validation, artifact consistency checks, and scientific reproduction are
different claims. A valid JSON artifact proves contract consistency; it does
not prove that a result can be numerically reproduced without rerunning the
same model, tokenizer, dependencies, device, precision, seed, and inputs.

Required evidence for numerical changes:

1. A deterministic synthetic regression.
2. An independent reference calculation where practical.
3. Explicit tolerances and the reason for them.
4. Cleanup/restoration tests for success, failure, and cancellation.
5. A recorded command and actual result in `docs/execution/`.
