# MCP tools

The MCP endpoint exposes typed operations scoped to the authenticated API-key principal and to sessions created by that principal's local bridge. Tool inputs and outputs use strict runtime schemas.

## Discovery and session/model inspection

- `alter_get_capabilities` reports supported backend operations.
- `alter_list_sessions` and `alter_get_session` show sessions opened by the local bridge.
- `alter_get_model_info` returns a registered model manifest.
- `alter_list_tensors` returns paginated tensor metadata.
- `alter_get_tensor_stats` queues bounded statistics for a selected tensor.

The bridge creates sessions and registers model paths. Those actions are not MCP tools. The bridge sends metadata to the server and keeps filesystem paths and model weights on the local machine.

## Experiments and analysis

- `alter_create_experiment` validates a baseline evaluation and one supported intervention.
- `alter_run_experiment` queues the registered experiment for the local engine bridge.
- `alter_get_experiment_status`, `alter_get_experiment_result`, and `alter_cancel_experiment` report, retrieve, or cancel work.
- `alter_compare_experiments` compares completed measurements.
- `alter_export_experiment` returns the versioned artifact.
- `alter_scan_components` queues a bounded intervention scan and reports ranked candidates.

The MCP schemas describe four native metrics—target-token probability, positive-minus-negative logit difference, cross-entropy, and perplexity over one-token targets—and five interventions, including reversible one-element weight masking. The final integrated `npm test` passed 19 MCP tests and 12 contract tests, including artifact, scan-output, and security-recheck regressions. A pretrained GPT-2 run passed through the official MCP SDK, Streamable HTTP service, local bridge, Python engine, artifact export, and CLI verification. The full JavaScript suite passed 70 tests. See [execution status](../execution/STATUS.md). Weight masks are applied in memory and restored; model files are not rewritten.

Evaluation examples, candidate count, forward passes, model size, wall time, jobs, payloads, and concurrency are capped. Each session can run one engine job at a time, with an aggregate service cap across sessions.

Remote execution is performed by the local bridge. Results are conditional evidence for the selected model, examples, metric and intervention; they are not a general explanation of model behavior.
