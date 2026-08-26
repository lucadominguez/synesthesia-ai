#!/usr/bin/env node
/**
 * Generate deterministic TypeScript types from the committed JSON Schema
 * (which itself is generated deterministically from the Python contracts).
 *
 *   node scripts/generate.mjs            write generated/contracts.ts
 *   node scripts/generate.mjs --check    exit 1 if committed output differs
 *
 * Generation is fully deterministic and requires no network access after
 * dependencies are installed. Check mode regenerates in memory and fails
 * closed on any drift.
 */
import { compile } from "json-schema-to-typescript";
import { readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

const PKG_DIR = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
export const SCHEMA_PATH = path.join(PKG_DIR, "generated", "contracts.schema.json");
export const OUT_PATH = path.join(PKG_DIR, "generated", "contracts.ts");

const BANNER = [
  "/* TypeScript */",
  "//",
  "// THIS FILE IS GENERATED FROM contracts.schema.json (which itself is",
  "// generated from the synesthesia-contracts Python package).",
  "// DO NOT EDIT BY HAND. Regenerate with:",
  "//   npm run generate --workspace packages/schema",
  "//",
].join("\n");

/** Render the full TypeScript payload for the committed schema. */
export async function render() {
  const schema = JSON.parse(await readFile(SCHEMA_PATH, "utf8"));
  const ts = await compile(schema, "ContractsBundle", {
    bannerComment: BANNER,
    additionalProperties: false,
    unreachableDefinitions: true,
  });
  // Normalise to a single trailing newline for a stable, byte-identical output.
  return ts.replace(/\s+$/, "\n");
}

function usage() {
  process.stderr.write(
    "usage: node scripts/generate.mjs [--check] [--output <path>]\n"
  );
  process.exit(2);
}

async function main() {
  const args = process.argv.slice(2);
  const check = args.includes("--check");
  let output;
  const outputIdx = args.indexOf("--output");
  if (outputIdx !== -1) {
    output = args[outputIdx + 1];
    if (!output) usage();
  }
  if (args.some((a) => a !== "--check" && a !== "--output" && a !== output)) usage();

  const ts = await render();

  if (check) {
    const target = output ?? OUT_PATH;
    let existing = null;
    try {
      existing = await readFile(target, "utf8");
    } catch {
      existing = null;
    }
    if (existing !== ts) {
      process.stderr.write(
        `check FAILED: ${target} does not match generated output.\n` +
          "Regenerate with `npm run generate --workspace packages/schema` and commit the result.\n"
      );
      process.exit(1);
    }
    process.stdout.write(`check passed: ${target} matches generated output\n`);
    return 0;
  }

  const target = output ?? OUT_PATH;
  await writeFile(target, ts);
  process.stdout.write(`wrote ${target}\n`);
  return 0;
}

export { main };

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main().then(
    (code) => process.exitCode = code,
    (err) => {
      process.stderr.write(String(err?.stack ?? err) + "\n");
      process.exitCode = 1;
    }
  );
}