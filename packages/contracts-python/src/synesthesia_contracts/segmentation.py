"""Unicode-safe segmentation and exact text identity guards.

The segmentation layer defines the canonical split of source text into ordered,
non-overlapping ``TextSpan``\\ s. Every span uses half-open Unicode code-point
offsets (``start``/``end``), never byte offsets and never UTF-16 (JS ``string``)
indexes -- the browser layer bridges those conversions explicitly.

Three invariants are enforced everywhere (see ``assert_text_identity``):

1. Full ordered coverage: spans tile the source with no gaps and no overlap.
2. Exact per-span slices: ``span.text == source[span.start:span.end]``.
3. Exact concatenation: ``"".join(text) == source``.

Segmentation is done with the third-party ``regex`` package's ``\\X`` extended
grapheme clusters so no span boundary ever splits an extended grapheme cluster
(emoji with ZWJ / skin tone, combining marks, Hangul syllables, etc.). Unicode
is never normalized: the exact input code points are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import regex

SpanKind = Literal["word", "whitespace", "punctuation"]

# Extended grapheme clusters: every match is one cluster, text preserved.
_CLUSTER_RE = regex.compile(r"\X", regex.UNICODE)
# A cluster is word-like if it contains any Unicode letter, number, mark, or _.
_WORD_CHAR = regex.compile(r"[\p{L}\p{N}\p{M}_]", regex.UNICODE)
# A cluster is whitespace-only if every char matches \s (Unicode whitespace).
_WHITESPACE = regex.compile(r"\s+")


@dataclass(frozen=True)
class TextSpan:
    """An immutable slice of source text.

    ``start``/``end`` are half-open Unicode code-point offsets; ``end > start``
    and ``text`` is the exact ``source[start:end]`` slice.
    """

    start: int
    end: int
    kind: SpanKind
    text: str

    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.end) is not int:
            raise TypeError("span offsets must be integers")
        if not isinstance(self.text, str):
            raise TypeError("span text must be a string")
        if not isinstance(self.kind, str):
            raise TypeError("span kind must be a string")
        if self.start < 0:
            raise ValueError("start must be >= 0")
        if self.end <= self.start:
            raise ValueError("end must be strictly greater than start")
        if self.kind not in ("word", "whitespace", "punctuation"):
            raise ValueError(f"invalid span kind: {self.kind!r}")
        if not self.text:
            raise ValueError("text must be non-empty")


def _cluster_kind(cluster: str) -> SpanKind:
    """Classify a single grapheme cluster."""
    if _WORD_CHAR.search(cluster):
        return "word"
    if _WHITESPACE.fullmatch(cluster):
        return "whitespace"
    return "punctuation"


def _grapheme_boundaries(source: str) -> set[int]:
    """Set of valid code-point offsets at which a grapheme may start/end."""
    bounds = {0}
    if not source:
        return bounds
    offset = 0
    for m in _CLUSTER_RE.finditer(source):
        offset = m.end()
        bounds.add(offset)
    return bounds


def segment_text(source: str) -> list[TextSpan]:
    """Split ``source`` into ordered, non-overlapping ``TextSpan``\\ s covering
    every code point exactly once. Empty source returns ``[]``."""
    if not source:
        return []
    spans: list[TextSpan] = []
    cur_start = 0
    cur_kind: SpanKind | None = None
    for m in _CLUSTER_RE.finditer(source):
        kind = _cluster_kind(m.group())
        if cur_kind is None:
            cur_start, cur_kind = m.start(), kind
        elif kind != cur_kind:
            spans.append(TextSpan(cur_start, m.start(), cur_kind, source[cur_start : m.start()]))
            cur_start, cur_kind = m.start(), kind
    spans.append(TextSpan(cur_start, len(source), cur_kind or "word", source[cur_start:]))
    return spans


def segment_words(source: str) -> list[TextSpan]:
    """Return only the word-kind spans of ``segment_text``."""
    return [s for s in segment_text(source) if s.kind == "word"]


def spans_with_gaps(source: str, spans: Sequence[TextSpan]) -> list[TextSpan]:
    """Validate an ordered, non-overlapping span sequence and return full source
    coverage by inserting exact gap spans between them.

    Rejects out-of-range, overlapping, unsorted, text-mismatched, or
    grapheme-splitting spans. Gap spans are derived from ``segment_text`` on the
    intervening slice, so mixed gaps yield canonical subspans."""
    if not source:
        if spans:
            raise ValueError("spans provided for an empty source")
        return []
    n = len(source)
    bounds = _grapheme_boundaries(source)
    result: list[TextSpan] = []
    prev_end = 0
    for span in spans:
        if span.start < prev_end:
            raise ValueError("spans overlapping or unsorted")
        if span.start < 0 or span.end > n or span.end <= span.start:
            raise ValueError("span out of range")
        if span.start not in bounds or span.end not in bounds:
            raise ValueError("span boundary lands inside a grapheme cluster")
        if source[span.start : span.end] != span.text:
            raise ValueError("span text does not match the source slice")
        _fill_gap(source, prev_end, span.start, result)
        result.append(span)
        prev_end = span.end
    _fill_gap(source, prev_end, n, result)
    return result


def _fill_gap(source: str, start: int, end: int, out: list[TextSpan]) -> None:
    if end <= start:
        return
    gap_text = source[start:end]
    out.extend(
        TextSpan(s.start + start, s.end + start, s.kind, s.text)
        for s in segment_text(gap_text)
    )


def assert_text_identity(source: str, spans: Sequence[TextSpan]) -> None:
    """Require full ordered coverage, exact per-span slices, and exact
    concatenation of ``spans`` against ``source``. Raise ``ValueError`` on any
    discrepancy."""
    n = len(source)
    if n == 0:
        if spans:
            raise ValueError("empty source must have no spans")
        return
    if not spans:
        raise ValueError("no spans cover a non-empty source")
    if spans[0].start != 0:
        raise ValueError("coverage does not begin at code-point offset 0")
    pos = 0
    for span in spans:
        if span.start != pos:
            raise ValueError(f"gap or overlap at code-point offset {pos}")
        if span.end <= span.start:
            raise ValueError("span end must be strictly greater than start")
        if span.end > n:
            raise ValueError("span extends beyond the source")
        if source[span.start : span.end] != span.text:
            raise ValueError("span text does not equal the exact source slice")
        pos = span.end
    if pos != n:
        raise ValueError("coverage ends before the end of the source")
    if "".join(s.text for s in spans) != source:
        raise ValueError("concatenated span text does not equal the source")


__all__ = ["TextSpan", "segment_text", "segment_words", "spans_with_gaps", "assert_text_identity"]