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
from synesthesia_contracts.segmentation import (
    TextSpan,
    assert_text_identity,
    segment_text,
    segment_words,
    spans_with_gaps,
)

__all__ = [
    "Motion",
    "Passage",
    "StyleSpan",
    "StyleVector",
    "ProvenanceRecord",
    "TextSpan",
    "segment_text",
    "segment_words",
    "spans_with_gaps",
    "assert_text_identity",
]