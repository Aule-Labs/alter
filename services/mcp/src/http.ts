import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { createAlterMcpServer } from "./mcp.js";
import { AlterMcpError, AlterMcpService } from "./service.js";

class RequestBodyTooLarge extends Error {}
class InvalidJsonBody extends Error {}

function responseHeaders(res: ServerResponse): void {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "no-referrer");
}

function writeJson(res: ServerResponse, status: number, value: unknown): void {
  responseHeaders(res);
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(JSON.stringify(value));
}

async function readJsonBody(req: IncomingMessage, maxBytes: number): Promise<unknown> {
  const contentLength = Number(req.headers["content-length"]);
  if (Number.isFinite(contentLength) && contentLength > maxBytes) throw new RequestBodyTooLarge();
  const chunks: Buffer[] = [];
  let total = 0;
  try {
    for await (const rawChunk of req) {
      const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk);
      total += chunk.byteLength;
      if (total > maxBytes) {
        chunks.length = 0;
        req.resume();
        throw new RequestBodyTooLarge();
      }
      chunks.push(chunk);
    }
  } catch (error) {
    if (error instanceof RequestBodyTooLarge) throw error;
    throw new InvalidJsonBody();
  }
  if (total === 0) return {};
  try {
    return JSON.parse(Buffer.concat(chunks, total).toString("utf8")) as unknown;
  } catch {
    throw new InvalidJsonBody();
  }
}

function bearer(req: IncomingMessage): string | undefined {
  const value = req.headers.authorization;
  return Array.isArray(value) ? value[0] : value;
}

function requireMethod(req: IncomingMessage, method: string, res: ServerResponse): boolean {
  if (req.method === method) return true;
  res.setHeader("Allow", method);
  writeJson(res, 405, { error: { code: "METHOD_NOT_ALLOWED", message: `Use ${method} for this endpoint.` } });
  return false;
}

function publicError(error: unknown): { status: number; body: unknown } {
  if (error instanceof AlterMcpError) {
    return {
      status: error.statusCode,
      body: { error: error.toEngineError() },
    };
  }
  return {
    status: 500,
    body: { error: { schemaVersion: "1.0", code: "INTERNAL_ERROR", message: "The request could not be completed.", retryable: true } },
  };
}

async function withJsonBody<T>(req: IncomingMessage, res: ServerResponse, maxBytes: number, work: (body: unknown) => T | Promise<T>): Promise<void> {
  try {
    const body = await readJsonBody(req, maxBytes);
    const result = await work(body);
    writeJson(res, 200, result);
  } catch (error) {
    if (error instanceof RequestBodyTooLarge) {
      writeJson(res, 413, { error: { code: "MEMORY_BUDGET_EXCEEDED", message: `Request body exceeds the ${maxBytes}-byte limit.` } });
      return;
    }
    if (error instanceof InvalidJsonBody) {
      writeJson(res, 400, { error: { code: "INVALID_REQUEST", message: "Request body must be valid JSON." } });
      return;
    }
    const failure = publicError(error);
    writeJson(res, failure.status, failure.body);
  }
}

function bearerToken(authorization: string | undefined): string | undefined {
  if (!authorization) return undefined;
  return /^Bearer ([A-Za-z0-9._~+/-]+=*)$/.exec(authorization)?.[1];
}

async function handleMcp(req: IncomingMessage, res: ServerResponse, service: AlterMcpService): Promise<void> {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    writeJson(res, 405, { error: { code: "METHOD_NOT_ALLOWED", message: "The stateless MCP endpoint accepts POST requests only." } });
    return;
  }
  if (!service.ready) {
    writeJson(res, 503, { error: { schemaVersion: "1.0", code: "INTERNAL_ERROR", message: "MCP authentication is not configured.", retryable: true } });
    return;
  }
  const principalId = service.authenticateApiKey(bearerToken(bearer(req)));
  if (!principalId) {
    writeJson(res, 401, { error: { schemaVersion: "1.0", code: "AUTHENTICATION_FAILED", message: "A valid bearer API key is required.", retryable: false } });
    return;
  }
  try {
    const contentType = req.headers["content-type"] ?? "";
    if (!contentType.toLowerCase().startsWith("application/json")) {
      writeJson(res, 415, { error: { schemaVersion: "1.0", code: "INVALID_REQUEST", message: "MCP requests must use application/json.", retryable: false } });
      return;
    }
    const body = await readJsonBody(req, service.limits.maxRequestBytes);
    const server = createAlterMcpServer(service, principalId);
    const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true });
    try {
      await server.connect(transport);
      await transport.handleRequest(req, res, body);
    } finally {
      await server.close();
      await transport.close();
    }
  } catch (error) {
    const failure = publicError(error);
    if (!res.headersSent) writeJson(res, failure.status, failure.body);
    else res.destroy();
  }
}

function createHandler(service: AlterMcpService) {
  return async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    const host = req.headers.host ?? "127.0.0.1";
    const url = new URL(req.url ?? "/", `http://${host}`);
    const path = url.pathname;
    if (path === "/health") {
      if (!requireMethod(req, "GET", res)) return;
      writeJson(res, 200, { status: "ok" });
      return;
    }
    if (path === "/ready") {
      if (!requireMethod(req, "GET", res)) return;
      writeJson(res, service.ready ? 200 : 503, { status: service.ready ? "ready" : "not_ready" });
      return;
    }
    if (path === "/mcp") {
      await handleMcp(req, res, service);
      return;
    }

    if (path === "/bridge/sessions") {
      if (!requireMethod(req, "POST", res)) return;
      const ownerId = service.authenticateApiKey(bearerToken(bearer(req)));
      if (!ownerId) {
        writeJson(res, 401, { error: { schemaVersion: "1.0", code: "AUTHENTICATION_FAILED", message: "A valid bearer API key is required.", retryable: false } });
        return;
      }
      await withJsonBody(req, res, service.limits.maxRequestBytes, () => service.createSession(ownerId));
      return;
    }

    const modelRoute = /^\/bridge\/sessions\/([0-9a-f-]{36})\/models$/.exec(path);
    const heartbeatRoute = /^\/bridge\/sessions\/([0-9a-f-]{36})\/heartbeat$/.exec(path);
    const nextRoute = /^\/bridge\/sessions\/([0-9a-f-]{36})\/jobs\/next$/.exec(path);
    const closeSessionRoute = /^\/bridge\/sessions\/([0-9a-f-]{36})$/.exec(path);
    const progressRoute = /^\/bridge\/sessions\/([0-9a-f-]{36})\/jobs\/([0-9a-f-]{36})\/progress$/.exec(path);
    const jobRoute = /^\/bridge\/sessions\/([0-9a-f-]{36})\/jobs\/([0-9a-f-]{36})(?:\/(status|complete))?$/.exec(path);
    if (closeSessionRoute) {
      if (!requireMethod(req, "DELETE", res)) return;
      try {
        service.closeBridgeSession(bearerToken(bearer(req)), closeSessionRoute[1]);
        responseHeaders(res);
        res.statusCode = 204;
        res.end();
      } catch (error) {
        const failure = publicError(error);
        writeJson(res, failure.status, failure.body);
      }
      return;
    }
    if (modelRoute) {
      if (!requireMethod(req, "POST", res)) return;
      await withJsonBody(req, res, service.limits.maxResultBytes, (body) => service.registerBridgeModel(bearerToken(bearer(req)), modelRoute[1], body));
      return;
    }
    if (heartbeatRoute) {
      if (!requireMethod(req, "POST", res)) return;
      await withJsonBody(req, res, service.limits.maxRequestBytes, () => service.bridgeHeartbeat(bearerToken(bearer(req)), heartbeatRoute[1]));
      return;
    }
    if (nextRoute) {
      if (!requireMethod(req, "POST", res)) return;
      try {
        await readJsonBody(req, service.limits.maxRequestBytes);
        const job = service.nextBridgeJob(bearerToken(bearer(req)), nextRoute[1]);
        if (!job) {
          responseHeaders(res);
          res.statusCode = 204;
          res.end();
        } else writeJson(res, 200, job);
      } catch (error) {
        if (error instanceof RequestBodyTooLarge) writeJson(res, 413, { error: { code: "MEMORY_BUDGET_EXCEEDED", message: `Request body exceeds the ${service.limits.maxRequestBytes}-byte limit.` } });
        else if (error instanceof InvalidJsonBody) writeJson(res, 400, { error: { code: "INVALID_REQUEST", message: "Request body must be valid JSON." } });
        else {
          const failure = publicError(error);
          writeJson(res, failure.status, failure.body);
        }
      }
      return;
    }
    if (progressRoute) {
      if (!requireMethod(req, "POST", res)) return;
      await withJsonBody(req, res, 2 * 1024, (body) => service.updateBridgeProgressForToken(bearerToken(bearer(req)), progressRoute[1], progressRoute[2], body));
      return;
    }
    if (jobRoute) {
      const [, sessionId, jobId, action] = jobRoute;
      if (action === "status") {
        if (!requireMethod(req, "GET", res)) return;
        try {
          writeJson(res, 200, service.getBridgeJobStatusForToken(bearerToken(bearer(req)), sessionId, jobId));
        } catch (error) {
          const failure = publicError(error);
          writeJson(res, failure.status, failure.body);
        }
        return;
      }
      if (action === "complete") {
        if (!requireMethod(req, "POST", res)) return;
        await withJsonBody(req, res, service.limits.maxResultBytes, (body) => service.completeBridgeJobForToken(bearerToken(bearer(req)), sessionId, jobId, body));
        return;
      }
      if (!action && req.method === "POST") {
        writeJson(res, 404, { error: { code: "NOT_FOUND", message: "Unknown bridge job endpoint." } });
        return;
      }
    }
    writeJson(res, 404, { error: { code: "NOT_FOUND", message: "The requested endpoint does not exist." } });
  };
}

export interface AlterMcpHttpServer {
  server: Server;
  listen(port: number, host?: string): Promise<{ port: number; host: string }>;
  close(): Promise<void>;
}

export function createAlterMcpHttpServer(service: AlterMcpService): AlterMcpHttpServer {
  const cleanupTimer = setInterval(() => service.cleanup(), 60_000);
  cleanupTimer.unref();
  const server = createServer((req, res) => {
    void createHandler(service)(req, res).catch(() => {
      if (!res.headersSent) writeJson(res, 500, { error: { schemaVersion: "1.0", code: "INTERNAL_ERROR", message: "The request could not be completed.", retryable: true } });
      else res.destroy();
    });
  });
  return {
    server,
    listen(port, host = "0.0.0.0") {
      return new Promise((resolve, reject) => {
        const onError = (error: Error) => reject(error);
        server.once("error", onError);
        server.listen(port, host, () => {
          server.off("error", onError);
          const address = server.address();
          const actualPort = address && typeof address === "object" ? address.port : port;
          resolve({ port: actualPort, host });
        });
      });
    },
    close() {
      clearInterval(cleanupTimer);
      return new Promise((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
    },
  };
}
