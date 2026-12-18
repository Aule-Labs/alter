# Security policy

Report vulnerabilities privately to the repository maintainers through GitHub Security Advisories. Do not include credentials, private model files, or personal data in an issue.

Alter processes user-selected model files locally. Treat model headers, tensor metadata, archive paths, experiment artifacts, and MCP requests as untrusted input. Keep resource limits enabled, reject malformed files before reading tensor payloads, and do not log authentication tokens or model contents.

The MCP service is intended for constrained deployments. Configure a strong service token, bind only to the expected interface, and do not expose it publicly without HTTPS and authentication. Remote execution is limited to orchestration and metadata. Model computation stays with the user’s local engine.

Supported versions and coordinated disclosure procedures will be documented after an initial release is published.
