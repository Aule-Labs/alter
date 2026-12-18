const JSON_WHITESPACE = new Set([" ", "\t", "\r", "\n"]);

/** Parse JSON only after checking every object for duplicate decoded property names. */
export function parseJsonRejectingDuplicateKeys(source: string): unknown {
  let cursor = 0;

  const fail = (): never => {
    throw new SyntaxError("JSON contains an invalid structure or duplicate object key.");
  };

  const skipWhitespace = (): void => {
    while (cursor < source.length && JSON_WHITESPACE.has(source[cursor]!)) cursor += 1;
  };

  const readString = (): string => {
    if (source[cursor] !== '"') return fail();
    const start = cursor;
    cursor += 1;
    while (cursor < source.length) {
      const character = source[cursor]!;
      if (character === '"') {
        cursor += 1;
        return JSON.parse(source.slice(start, cursor)) as string;
      }
      if (character === "\\") {
        cursor += 2;
        continue;
      }
      if (source.charCodeAt(cursor) < 0x20) return fail();
      cursor += 1;
    }
    return fail();
  };

  const parseValue = (): void => {
    skipWhitespace();
    const character = source[cursor];
    if (character === "{") {
      parseObject();
      return;
    }
    if (character === "[") {
      parseArray();
      return;
    }
    if (character === '"') {
      readString();
      return;
    }
    const start = cursor;
    while (cursor < source.length && !JSON_WHITESPACE.has(source[cursor]!) && !",}]".includes(source[cursor]!)) cursor += 1;
    if (cursor === start) return fail();
  };

  const parseObject = (): void => {
    cursor += 1;
    skipWhitespace();
    if (source[cursor] === "}") {
      cursor += 1;
      return;
    }
    const keys = new Set<string>();
    while (cursor < source.length) {
      skipWhitespace();
      const key = readString();
      if (keys.has(key)) throw new SyntaxError("Duplicate JSON object key.");
      keys.add(key);
      skipWhitespace();
      if (source[cursor] !== ":") return fail();
      cursor += 1;
      parseValue();
      skipWhitespace();
      if (source[cursor] === "}") {
        cursor += 1;
        return;
      }
      if (source[cursor] !== ",") return fail();
      cursor += 1;
    }
    return fail();
  };

  const parseArray = (): void => {
    cursor += 1;
    skipWhitespace();
    if (source[cursor] === "]") {
      cursor += 1;
      return;
    }
    while (cursor < source.length) {
      parseValue();
      skipWhitespace();
      if (source[cursor] === "]") {
        cursor += 1;
        return;
      }
      if (source[cursor] !== ",") return fail();
      cursor += 1;
    }
    return fail();
  };

  parseValue();
  skipWhitespace();
  if (cursor !== source.length) return fail();
  return JSON.parse(source) as unknown;
}
