# Delivery status

Updated 2026-12-19 after final local verification.

| Workstream | State | Evidence / remaining limit |
|---|---|---|
| Engineering standards and shared contracts | TESTED | `AGENTS.md`, engineering policies, versioned shared schemas, TypeScript runtime validation, and Python/TypeScript contract tests. |
| Native engine and CLI | TESTED | 98 native tests; bounded GPT-2 CPU inference, scan, dataset experiment, activation capture/patching, masking, model inspection, and artifact verification. |
| Research case study | REFERENCE VERIFIED | Real local GPT-2 run: 96 prompts, 192/192 layer/head-by-group cells, 2,304 forwards, exact selected HF/PyTorch parity; outputs and limits documented. |
| SDK and artifact contracts | TESTED | TypeScript build and contract tests; SDK is a type/validation foundation, not a transport client. |
| MCP service and local bridge | TESTED | 19 MCP tests and real pretrained GPT-2 E2E through export and CLI verification. Hosted Render service is blocked by missing credentials/key setup. |
| Browser workbench | TESTED | Production build and 35 browser/WebGPU tests. Physical GPU and manual file-picker/download flow not verified. |
| Python and npm packaging | TESTED | Python 3.14 wheel/sdist and clean wheel install; npm pack and local tarball install. No package published. |
| GitHub source delivery | IN PROGRESS | Public repository and authenticated push access. Final integration commit and CI result pending. |
| Static site | IN PROGRESS | Existing Vercel Git integration is active. Updated route bundle is being built, pushed, and checked live. |
| Render MCP deployment | BLOCKED | No Render credentials/service access or production `ALTER_MCP_API_KEY` configured. |

## Deferred support

- GPT-NeoX/Pythia and Llama-family native execution require explicit
  architecture adapters and independent checkpoint validation; they remain
  unsupported.
- CUDA numerical parity and physical browser GPU behavior remain unverified.
- npm publication is out of scope; the npm workspace remains private.
