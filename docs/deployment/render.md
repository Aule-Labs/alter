# Render deployment preparation

The MCP service is prepared for Render but is **not deployed**. Manual Render deployment is explicitly deferred.

The root [`render.yaml`](../../render.yaml) defines one free Node web service named `alter-mcp`, with build and start commands, `/ready` health check, automatic deployment disabled, and `ALTER_MCP_API_KEY` marked `sync: false`.

Before a manual deploy:

1. Create a strong random API key of at least 32 characters in a secure local environment.
2. Configure `ALTER_MCP_API_KEY` in the Render service environment without committing the value.
3. Confirm the `ready` endpoint reports healthy only after authentication is configured.
4. Deploy the MCP web process.
5. Start the separate `alter` local bridge on the machine that can read the model files, using the matching API key.
6. Configure Claude Code to connect over HTTPS using the bearer header described in [MCP setup](../mcp/setup.md).

The web service does not load model weights. The bridge runs locally and submits bounded metadata and experiment results. MCP session/job state is in memory and is lost on restart or sleep; free Render instances can sleep. Review [MCP limitations](../architecture/mcp.md) before using it for long-running work.

Do not create automatic Render deploy workflows or paid resources as part of this setup.
