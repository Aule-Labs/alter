# MCP setup

The MCP service is prepared for deployment, but is not deployed. The remote service needs an `ALTER_MCP_API_KEY` with at least 32 characters. The local bridge uses the same key to authenticate to the service and opens a session. Never commit the key or place it in a checked-in config file.

## Run locally

From the repository root:

```powershell
npm ci
npm run build
$env:ALTER_MCP_API_KEY = "<local secret of at least 32 characters>"
$env:PORT = "8787"
npm run start --workspace @alter/mcp
```

In a second terminal, start the bridge against the local service:

```powershell
$env:ALTER_MCP_API_KEY = "<same local secret>"
npm run bridge --workspace @alter/mcp -- --url http://127.0.0.1:8787 --model "D:\models\gpt2-small"
```

The bridge needs Python and the local engine dependencies installed. Pass one or more `--model` paths that the bridge process can read. It executes jobs locally and posts bounded progress/results. Check `GET /health` for process liveness and `GET /ready` for configured authentication. `POST /mcp` uses authenticated Streamable HTTP with a bearer header.

## Claude Code connection

After the service is deployed behind HTTPS and `ALTER_MCP_API_KEY` has been configured, add an HTTP MCP server to Claude Code with the endpoint and secret stored through Claude's local secret/configuration mechanism. Use `https://<service-host>/mcp` and the header `Authorization: Bearer <key>`. Start the local bridge on the machine that can access model files. A connected Claude client without a running bridge can discover the tools but queued work will not complete.

Render configuration and manual deployment steps are in [Render preparation](../deployment/render.md). Deployment and package publication are intentionally deferred.

Session and job state are in memory. A service restart invalidates sessions; restart the bridge to create a new session. See [MCP architecture](../architecture/mcp.md) for security and operational limits.
