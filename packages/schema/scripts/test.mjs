#!/usr/bin/env node
/**
 * Schema package smoke tests (real behavior, run by `npm test --workspace packages/schema`).
 *
 * 1. The committed generated/contracts.ts is non-empty and declares every
 *    public contract type that the Python exporter must emit.
 * 2. Generation is deterministic and drives a deliberately drifted output to a
 *    failed `generate --check` (proving drift detection without dirtying the
 *    committed file).
 */
import { spawnSync } from "node:child_process";
import { readFile, writeFile } from "node:fs/promises";
import { mkdtempSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { OUT_PATH, render } from "./generate.mjs";

const REQUIRED_TYPES = [
  "Motion",
  "StyleVector",
  "Passage",
  "StyleSpan",
  "ProvenanceRecord",
];

let failures = 0;
function check(ok, label) {
  if (ok) {
    console.log(`  ok: ${label}`);
  } else {
    failures += 1;
    console.error(`FAIL: ${label}`);
  }
}

// 1. Committed output exists, is non-empty, and declares every contract type.
let committed;
try {
  committed = await readFile(OUT_PATH, "utf8");
} catch {
  committed = null;
}
check(Boolean(committed), `generated ${path.basename(OUT_PATH)} exists`);
check(committed !== null && committed.trim().length > 0, "generated TS is non-empty");

const declared = new Set(
  Array.from(committed?.matchAll(/\b(?:export\s+)?(?:interface|type)\s+(\w+)/g) ?? [], (m) => m[1])
);
for (const name of REQUIRED_TYPES) {
  check(declared.has(name), `generated TS declares ${name}`);
}

// 2. Determinism + drift detection (output regenerated in memory; on-disk file is left untouched).
const rendered = await render();
const committedText = committed ?? "";
check(rendered === committedText, "render() matches committed file byte-for-byte (deterministic)");

const checkArg = "check";
const tmpDir = mkdtempSync(path.join(os.tmpdir(), "schema-drift-"));
const driftPath = path.join(tmpDir, "contracts.ts");
await writeFile(driftPath, rendered + "\n// drift\n");

const genPath = path.join(path.dirname(fileURLToPath(import.meta.url)), "generate.mjs");
const probe = spawnSync(
  process.execPath,
  [genPath, `--${checkArg}`, "--output", driftPath],
  { cwd: path.dirname(fileURLToPath(import.meta.url)), encoding: "utf8" }
);
check(probe.status === 1, `generate --check exits 1 on drifted output (got ${probe.status})`);

if (failures > 0) {
  console.error(`\n${failures} schema test(s) failed`);
  process.exit(1);
}
console.log("\nall schema tests passed");