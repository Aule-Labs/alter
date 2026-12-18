Agent: contracts (initial SDK and contracts role)
Role: shared schemas, validation, and SDK foundation
Requested model: gpt-6-luna
Effective model: not observable from the runtime
Requested reasoning: xhigh
Effective reasoning: not observable from the runtime
Task: publish authoritative versioned shared contracts and scaffold a valid minimal SDK.
Completed work: shared TypeScript types, JSON schemas, runtime validation, SDK public exports, README files, and golden contract fixtures.
Files changed: packages/shared/, packages/sdk/, tests/contracts/
Commands executed: npm run build; node --test tests/contracts/contracts.test.mjs; Python jsonschema Draft 2020-12 validation.
Tests: 4 contract tests passed; shared and SDK builds passed; schema fixtures passed.
Results: complete for the assigned initial task.
Known limitations: SDK is intentionally a small framework for artifact validation and future methods. Its status must remain clearly labeled.
Dependencies: packages/shared is canonical for all engine, web, MCP, and SDK payloads.
Next actions: integration review against engine, browser, and MCP artifacts.
