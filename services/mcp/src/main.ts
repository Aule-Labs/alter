import { ApiKeyAuthenticator, parseApiKeys } from "./auth.js";
import { createAlterMcpHttpServer } from "./http.js";
import { AlterMcpService } from "./service.js";

async function main(): Promise<void> {
  const apiKeys = parseApiKeys();
  const authenticator = new ApiKeyAuthenticator(apiKeys);
  const service = new AlterMcpService({ apiKeys });
  const portValue = Number(process.env.PORT ?? 8787);
  if (!Number.isSafeInteger(portValue) || portValue < 1 || portValue > 65_535) throw new Error("PORT must be an integer between 1 and 65535.");
  const host = process.env.HOST ?? "0.0.0.0";
  const app = createAlterMcpHttpServer(service);
  const address = await app.listen(portValue, host);
  process.stderr.write(`Alter MCP listening on ${address.host}:${address.port}; API authentication ${authenticator.configured ? "configured" : "not configured"}.\n`);

  const shutdown = () => {
    void app.close().finally(() => process.exit(0));
  };
  process.once("SIGINT", shutdown);
  process.once("SIGTERM", shutdown);
}

void main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : "startup failed";
  process.stderr.write(`Alter MCP startup failed: ${message}\n`);
  process.exitCode = 1;
});
