# Blockers and remaining verification

Updated 2026-12-19.

## Deployment blocker

Render MCP is not deployed. The repository has `autoDeployTrigger: off`, no
verified Render service connection, and no configured `RENDER_API_KEY` or
production `ALTER_MCP_API_KEY` in this environment. Deployment requires a
production key to be configured securely in Render and matched by the local
bridge. Do not claim the hosted MCP service is live or invent a secret. Source
and static-site deployment can proceed independently.

## Unsupported or unverified capabilities

- Native execution is implemented and verified for GPT-2-compatible models on
  CPU. GPT-NeoX/Pythia and Llama-family native execution are unsupported; adding
  them requires architecture-specific implementation, local checkpoints, and
  independent numerical verification.
- CUDA has not been tested.
- Browser transformer interventions are unsupported. The browser workbench
  inspects supported Safetensors data and offers only its explicitly bounded
  dense-format experiment path.
- Physical browser GPU and manual selected-file picker/download behavior have
  not been verified in this final pass. Automated browser tests use a mocked
  adapter.
- The remote MCP service has session and job limits but no application-level
  request-rate limiter. Add one before broad hosted use; the service is not
  deployed.

## Release boundaries

- npm packages remain unpublished by design.
- The research case study is exploratory and does not establish a complete
  circuit, generalization, or a novel finding.
