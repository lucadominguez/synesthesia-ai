"""Deterministic JSON Schema export for the neural style contracts.

Run as a module::

    python -m synesthesia_contracts.export            # write schema file
    python -m synesthesia_contracts.export --check    # fail if committed file drifted

The exporter is deterministic: the same model definitions always produce the
same bytes (sorted keys, fixed indent, trailing newline). ``--check``
regenerates in memory and exits non-zero when the committed file does not
match, so drift is always an explicit, failing signal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from synesthesia_contracts.models import (
    Motion,
    Passage,
    ProvenanceRecord,
    StyleSpan,
    StyleVector,
)

# Committed home of the generated schema/tooling.
PACKAGE_SCHEMA_DIR = Path(__file__).resolve().parents[3] / "schema" / "generated"
SCHEMA_PATH = PACKAGE_SCHEMA_DIR / "contracts.schema.json"

SCHEMA_URI = "https://synesthesia.ai/contracts/contracts.schema.json"
SCHEMA_DESCRIPTION = (
    "Canonical neural style contracts for the Synesthesia AI pipeline. "
    "Passage and StyleSpan offsets are half-open Unicode code-point offsets, "
    "NOT UTF-16 indexes or byte offsets."
)


class _ContractsBundle(BaseModel):
    """Root bundle that pulls every contract definition into one schema."""

    model_config = ConfigDict(extra="forbid")

    motion: Motion | None = None
    style_vector: StyleVector | None = None
    passage: Passage | None = None
    style_span: StyleSpan | None = None
    provenance: ProvenanceRecord | None = None


def _draft07(schema):
    """Recursively convert a draft-2020-12 Pydantic schema into a valid
    draft-07 document.

    * ``prefixItems`` tuple schemas become draft-07 array-valued ``items``,
      which json-schema-to-typescript renders as named, element-typed
      TypeScript tuples (``prefixItems`` would otherwise degrade the tuple to
      an ``[unknown, unknown, unknown]`` escape hatch).
    * ``$defs`` become draft-07 ``definitions``.
    """
    if isinstance(schema, dict):
        if "$defs" in schema:
            schema["definitions"] = schema.pop("$defs")
        for key, value in list(schema.items()):
            if key == "prefixItems" and isinstance(value, list):
                schema["items"] = value
                del schema["prefixItems"]
            elif isinstance(value, dict):
                _draft07(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        _draft07(item)
    return schema


def build_schema() -> dict:
    """Return the combined, deterministic JSON Schema dict for all contracts."""
    bundle = _ContractsBundle.model_json_schema(
        ref_template="#/definitions/{model}"
    )
    bundle = _draft07(bundle)
    # Replace the machine-chosen bundle title with a public summary/URI while
    # keeping every contract under the draft-07 `definitions` collection.
    bundle = dict(bundle)
    bundle["$schema"] = "http://json-schema.org/draft-07/schema#"
    bundle["$id"] = SCHEMA_URI
    bundle["title"] = "ContractsBundle"
    bundle["description"] = SCHEMA_DESCRIPTION
    return bundle


def schema_text() -> str:
    """Serialise the schema deterministically (sorted keys, indent 2, trailing newline)."""
    return json.dumps(build_schema(), indent=2, sort_keys=True) + "\n"


def write_schema(output: Path | None = None) -> Path:
    target = Path(output) if output is not None else SCHEMA_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(schema_text(), encoding="utf-8")
    return target


def check_schema(path: Path | None = None) -> bool:
    target = Path(path) if path is not None else SCHEMA_PATH
    if not target.exists():
        return False
    return target.read_text(encoding="utf-8") == schema_text()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None, help="schema output path (default: %(default)s is SCHEMA_PATH)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate in memory and exit 1 if the committed schema differs",
    )
    args = parser.parse_args(argv)

    if args.check:
        if check_schema(args.output):
            print("schema check passed: committed contracts.schema.json matches generated output")
            return 0
        print(
            "schema check FAILED: committed contracts.schema.json has drifted "
            "from the Python contract models; run `python -m synesthesia_contracts.export` "
            "to regenerate.",
            file=sys.stderr,
        )
        return 1

    written = write_schema(args.output)
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())