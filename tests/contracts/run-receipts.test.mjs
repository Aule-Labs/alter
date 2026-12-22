import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";

const readJson = async (relativePath) =>
  JSON.parse(await readFile(new URL(relativePath, import.meta.url), "utf8"));

const [schema, fixture] = await Promise.all([
  readJson("../../packages/engine/src/alter_engine/run-receipt.v1.schema.json"),
  readJson("../native/fixtures/run-receipt.v1.json"),
]);
const ajv = new Ajv2020({ allErrors: true, strict: true });
addFormats(ajv);
const validate = ajv.compile(schema);

test("synthetic run receipt fixture validates with the v1 JSON Schema", () => {
  assert.equal(validate(fixture), true, JSON.stringify(validate.errors));
});

test("run receipt schema rejects unknown versions, missing fields, and untagged device values", () => {
  const unknownVersion = structuredClone(fixture);
  unknownVersion.schema_version = "2.0";
  assert.equal(validate(unknownVersion), false);

  const missingRuntime = structuredClone(fixture);
  delete missingRuntime.runtime;
  assert.equal(validate(missingRuntime), false);

  const untaggedDevice = structuredClone(fixture);
  untaggedDevice.device.adapter = { value: "software" };
  assert.equal(validate(untaggedDevice), false);
});

test("run receipt results accept either values or a hashed file, but not both", () => {
  const fileResult = structuredClone(fixture);
  fileResult.results = {
    file: { name: "result.json", sha256: "a".repeat(64) },
  };
  assert.equal(validate(fileResult), true, JSON.stringify(validate.errors));

  const both = structuredClone(fixture);
  both.results.file = { name: "result.json", sha256: "a".repeat(64) };
  assert.equal(validate(both), false);
});
