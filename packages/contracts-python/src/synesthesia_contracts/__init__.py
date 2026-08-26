"""synesthesia-contracts package.

Canonical neural style contract models (source of truth) plus deterministic
JSON Schema / TypeScript export of those contracts.
"""

from synesthesia_contracts.models import (
    Motion,
    Passage,
    ProvenanceRecord,
    StyleSpan,
    StyleVector,
)

__all__ = [
    "Motion",
    "Passage",
    "StyleSpan",
    "StyleVector",
    "ProvenanceRecord",
]