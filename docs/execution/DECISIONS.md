# Decisions

## 2026-12-18 — Use local computation and a static hosted interface

Decision: keep model selection and expensive execution in the local browser or CLI. Vercel serves only static assets. Render remains a future MCP host and is not deployed during this run.

Reason: this preserves local model privacy and matches the mandate’s hosting and cost limits.

## 2026-12-18 — Shared contracts are authoritative

Decision: use versioned interfaces and JSON schemas from `packages/shared` across the engine, browser, MCP, and SDK.

Tradeoff: agents depend on the shared package build before integration. The contracts package and SDK currently build, with 5 contract tests passing.

## 2026-12-18 — Add Alter under the verified personal-site route

Decision: integrate Alter into `TaxCollector23/ranganbalaji` under `/alter-ai` as a static build while leaving the root site and its existing routes intact.

Evidence: the repository CNAME is `rangan.xyz`, the default branch is `main`, GitHub reports successful production checks for the `ranganbalaji` Vercel project, DNS resolves to Vercel, and the production domain returns HTTP 200. The unrelated `TaxCollector23/myportfolio` repository is not the production source.

## 2026-12-18 — Keep Aule-Labs/alter private

Decision: repository visibility is private, per the user's direct request on 2026-12-18.

Evidence: `gh repo edit Aule-Labs/alter --visibility private --accept-visibility-change-consequences` completed successfully, and `gh api repos/Aule-Labs/alter` returned `private: true` and `visibility: private`.

## 2026-12-18 — Keep browser execution narrowly specified

Decision: run only the explicit `alter-dense-safetensors-v1` F32 dense graph format in the browser; keep other valid Safetensors models available for static inspection.

Reason: Safetensors weights do not define a graph or tokenizer. The browser format includes a strict layer/tensor map and one defined evaluation input, so a measured baseline/intervention difference is reproducible rather than guessed from weight names. Execution tensors have a 32 MiB cap, separate from the 3 GB selected-file cap.

## 2026-12-18 — Use the highest Luna reasoning level listed by the runtime

Decision: keep GPT-6.2 Sol as the primary (`low`, the installed client configuration for Light) and request GPT-6 Luna for specialized agents. The installed agent roster lists Luna reasoning levels `low`, `medium`, `high`, and `max`; it does not list `xhigh`. Project subagent defaults and role definitions therefore use Luna `max`, the highest listed level.

Evidence: `functions.list_agent_models` showed the supported Luna level list. `codex app-server --print-startup-config --strict-config` accepted the project configuration. The runtime does not expose effective per-agent reasoning settings, so the registry reports them as unobservable. Earlier launches that requested `xhigh` are not reported as effective `xhigh`.
