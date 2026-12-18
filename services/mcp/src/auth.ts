import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import type { ApiKeyConfig } from "./types.js";

function digest(value: string): Buffer {
  return createHash("sha256").update(value, "utf8").digest();
}

function constantTimeDigestMatch(candidate: string, expectedDigest: Buffer): boolean {
  const actual = digest(candidate);
  return actual.length === expectedDigest.length && timingSafeEqual(actual, expectedDigest);
}

export function parseApiKeys(env: NodeJS.ProcessEnv = process.env): ApiKeyConfig[] {
  const rawList = env.ALTER_MCP_API_KEYS;
  if (rawList) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawList);
    } catch {
      throw new Error("ALTER_MCP_API_KEYS must be a JSON array of {id,key} objects.");
    }
    if (!Array.isArray(parsed) || parsed.length === 0) throw new Error("ALTER_MCP_API_KEYS must be a non-empty JSON array.");
    const entries = parsed.map((entry, index) => {
      if (!entry || typeof entry !== "object") throw new Error(`ALTER_MCP_API_KEYS[${index}] must be an object.`);
      const { id, key } = entry as Record<string, unknown>;
      if (typeof id !== "string" || !/^[a-zA-Z0-9._-]{1,64}$/.test(id)) throw new Error(`ALTER_MCP_API_KEYS[${index}].id is invalid.`);
      if (typeof key !== "string" || key.length < 32) throw new Error(`ALTER_MCP_API_KEYS[${index}].key must contain at least 32 characters.`);
      return { id, key };
    });
    if (new Set(entries.map(({ id }) => id)).size !== entries.length) throw new Error("ALTER_MCP_API_KEYS ids must be unique.");
    return entries;
  }

  const key = env.ALTER_MCP_API_KEY;
  if (!key) return [];
  if (key.length < 32) throw new Error("ALTER_MCP_API_KEY must contain at least 32 characters.");
  return [{ id: "default", key }];
}

export class ApiKeyAuthenticator {
  readonly #keys: Array<{ id: string; digest: Buffer }>;

  constructor(keys: readonly ApiKeyConfig[]) {
    this.#keys = keys.map(({ id, key }) => ({ id, digest: digest(key) }));
  }

  get configured(): boolean {
    return this.#keys.length > 0;
  }

  authenticate(authorization: string | undefined): string | undefined {
    if (!authorization) return undefined;
    const match = /^Bearer ([A-Za-z0-9._~+/-]+=*)$/.exec(authorization);
    if (!match) return undefined;
    const token = match[1];
    let owner: string | undefined;
    for (const configured of this.#keys) {
      if (constantTimeDigestMatch(token, configured.digest)) owner = configured.id;
    }
    return owner;
  }
}

export function createBridgeToken(): string {
  return randomBytes(32).toString("base64url");
}

export function digestBridgeToken(token: string): Buffer {
  return digest(token);
}

export function bridgeTokenMatches(token: string, expectedDigest: Buffer): boolean {
  return constantTimeDigestMatch(token, expectedDigest);
}

export function parseBearer(authorization: string | undefined): string | undefined {
  if (!authorization) return undefined;
  const match = /^Bearer ([A-Za-z0-9._~+/-]+=*)$/.exec(authorization);
  return match?.[1];
}
