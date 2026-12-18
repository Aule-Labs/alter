# npm package preparation

No package is published to npm. Publishing is explicitly deferred.

Current package status:

- `@aule-labs/alter` is a private CLI workspace with a `bin` entry and MIT license metadata. `npm pack --dry-run --workspace @aule-labs/alter` has been verified; it contains the executable, README, package manifest, and license.
- `@alter/shared`, `@alter/sdk`, `@alter/webgpu`, and `@alter/mcp` are private workspaces. The SDK is framework-only and should not be published yet.
- The native Python package `alter-engine` builds a wheel with an MIT license file; it has not been published to PyPI.

For a future release, first choose and verify the package scopes/owners, bump versions, run the full CI and artifact checks, inspect the tarball contents, and review the license and dependency audit. Remove each package's `private` flag only as part of an explicitly authorized release. No automatic npm publication workflow is configured.

Source checkout and install instructions are in [CLI installation](../cli/installation.md). Do not tell users to run `npm install -g @aule-labs/alter` until the package is actually published.
