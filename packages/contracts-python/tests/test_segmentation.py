"""Tests for Unicode-safe segmentation and exact text identity guards.

The segmentation layer defines the Python code-point offset contract that the
browser (Task 3 TypeScript) must bridge from UTF-16. Every test here focuses on
preserving the exact source bytes/code points -- segmentation must never
normalize, skip, or reorder a single code point.
"""

from __future__ import annotations

import random

import pytest

from synesthesia_contracts.segmentation import (
    TextSpan,
    assert_text_identity,
    segment_text,
    segment_words,
    spans_with_gaps,
)

# Combine: "Cafe" + combining acute accent on final e (5 code points, one grapheme).
COMBINING = "Cafe\u0301"
# Emoji: black woman + medium-skin-tone, ZWJ, rocket (one extended grapheme cluster).
ZWJ_EMOJI = "\U0001F469\U0001F3FD\u200D\U0001F680"
RTL = "\u05E9\u05DC\u05D5\u05DD"
PUNCT_SAMPLE = '\u201CCaf\u00E9,\u201D \u2014 \u201Creal\u201D\n\r\n'


def _kinds(spans):
    return [s.kind for s in spans]


def _texts(spans):
    return [s.text for s in spans]


def test_empty_source_returns_empty_list():
    assert segment_text("") == []
    assert segment_words("") == []


def test_ascii_words_punct_whitespace_newlines():
    source = "The quick, brown fox!\nJumped.\r\n"
    spans = segment_text(source)
    assert spans[0].kind == "word"
    assert spans[0].text == "The"
    assert any(s.kind == "whitespace" for s in spans)
    assert any(s.kind == "punctuation" for s in spans)
    # Full coverage, adjacency.
    assert spans[0].start == 0
    assert spans[-1].end == len(source)
    assert all(
        spans[i].end == spans[i + 1].start for i in range(len(spans) - 1)
    )
    assert "".join(s.text for s in spans) == source
    # \r\n stays together as one whitespace run.
    assert "\r\n" in _texts(spans)


def test_combining_sequence_remains_intact():
    spans = segment_text(COMBINING)
    assert "".join(_texts(spans)) == COMBINING
    # The whole "Cafe\u0301" is one word-like grapheme cluster.
    assert len(spans) == 1
    assert spans[0].kind == "word"
    assert spans[0].text == COMBINING


def test_zwj_emoji_not_split():
    source = f"go {ZWJ_EMOJI} now"
    spans = segment_text(source)
    assert "".join(_texts(spans)) == source
    emoji_spans = [s for s in spans if ZWJ_EMOJI in s.text]
    assert emoji_spans
    # The cluster appears verbatim and never straddles a span boundary.
    assert all(s.text == ZWJ_EMOJI for s in emoji_spans)


def test_rtl_preserves_order():
    source = f"a {RTL} b {RTL} c"
    spans = segment_text(source)
    assert "".join(_texts(spans)) == source
    rtls = [s.text for s in spans if RTL in s.text]
    assert rtls == [RTL, RTL]


def test_curly_quotes_and_em_dash_preserved():
    source = "\u201Cquoted\u201D\u2014word\u2026"
    spans = segment_text(source)
    assert "".join(_texts(spans)) == source
    assert any("\u201C" in s.text for s in spans)
    assert any("\u2014" in s.text for s in spans)
    assert any("\u2026" in s.text for s in spans)


def test_mixed_punctuation_only_sample():
    src = "\u2026\u2014\u2018\u2019\u201C\u201D\u00AB\u00BB"
    spans = segment_text(src)
    assert "".join(_texts(spans)) == src
    assert all(s.kind in ("punctuation",) for s in spans)


def test_codepoint_length_differs_from_utf16_for_emoji():
    # Python counts code points; JS string.length counts UTF-16 units.
    assert len(ZWJ_EMOJI) == 4
    assert len("\U0001F469") == 1


def test_segment_words_returns_word_spans_within_bounds():
    source = "one, two\nthree!"
    spans = segment_words(source)
    assert all(s.kind == "word" for s in spans)
    assert _texts(spans) == ["one", "two", "three"]
    assert all(s.start >= 0 and s.end > s.start for s in spans)


def test_spans_with_gaps_reconstructs_source():
    source = "The quick brown\nfox jumps. Next!"
    words = segment_words(source)
    complete = spans_with_gaps(source, words)
    assert complete[0].start == 0
    assert complete[-1].end == len(source)
    assert "".join(_texts(complete)) == source
    assert all(complete[i].end == complete[i + 1].start for i in range(len(complete) - 1))
    # The word spans appear verbatim.
    assert [c.text for c in complete if c.kind == "word"] == [
        w.text for w in words
    ]


def test_spans_with_gaps_classifies_adjacent_gap_words_apart():
    source = "a b"
    words = segment_words(source)
    complete = spans_with_gaps(source, words)
    kinds = _kinds(complete)
    assert kinds == ["word", "whitespace", "word"]


def test_spans_with_gaps_handles_empty():
    assert spans_with_gaps("", []) == []


def test_spans_with_gaps_rejects_unsorted():
    source = "a b"
    words = segment_words(source)
    with pytest.raises(ValueError):
        spans_with_gaps(source, sorted(words, key=lambda s: -s.start))


def test_spans_with_gaps_rejects_overlap():
    source = "a b"
    spans = [
        TextSpan(start=0, end=2, kind="word", text="a "),
        TextSpan(start=1, end=3, kind="word", text=" b"),
    ]
    with pytest.raises(ValueError):
        spans_with_gaps(source, spans)


def test_spans_with_gaps_rejects_out_of_range():
    with pytest.raises(ValueError):
        spans_with_gaps("abc", [TextSpan(0, 5, "word", "abcde")])
    with pytest.raises(ValueError):
        spans_with_gaps("abc", [TextSpan(-1, 2, "word", "ab")])


def test_spans_with_gaps_rejects_mismatched_text():
    with pytest.raises(ValueError):
        spans_with_gaps("abc", [TextSpan(0, 2, "word", "xx")])


def test_spans_with_gaps_rejects_boundary_inside_grapheme():
    source = f"x{ZWJ_EMOJI}y"
    # 4..5 lands in the middle of the surrogate codepoints of the emoji.
    with pytest.raises(ValueError):
        spans_with_gaps(source, [TextSpan(0, 4, "word", "x"), ])
    with pytest.raises(ValueError):
        spans_with_gaps(source, [TextSpan(0, 1, "word", "x"), TextSpan(1, 3, "word", ZWJ_EMOJI[:2])])


def test_assert_text_identity_ok():
    source = "The quick  brown\\n fox"
    spans = segment_text(source.replace("\\n", "\n"))
    assert_text_identity(source.replace("\\n", "\n"), spans)


def test_assert_text_identity_rejects_missing_gap():
    source = "a b"
    with pytest.raises(ValueError):
        assert_text_identity(source, [TextSpan(0, 1, "word", "a")])


def test_assert_text_identity_rejects_mutated_text():
    source = "ab"
    mutated = [TextSpan(0, 2, "word", "az")]
    with pytest.raises(ValueError):
        assert_text_identity(source, mutated)


def test_assert_text_identity_rejects_wrong_range():
    with pytest.raises(ValueError):
        assert_text_identity("ab", [TextSpan(1, 2, "word", "b")])


def test_assert_text_identity_rejects_duplicate_overlap():
    with pytest.raises(ValueError):
        assert_text_identity("ab", [TextSpan(0, 1, "word", "a"), TextSpan(0, 1, "word", "a")])


def test_assert_text_identity_rejects_reordered():
    with pytest.raises(ValueError):
        assert_text_identity("ab", [TextSpan(1, 2, "word", "b"), TextSpan(0, 1, "word", "a")])


def test_assert_text_identity_rejects_cover_missing_tail():
    with pytest.raises(ValueError):
        assert_text_identity("abc", segment_text("ab"))


def test_assert_empty_ok_and_no_data_ok():
    assert_text_identity("", [])
    with pytest.raises(ValueError):
        assert_text_identity("", [TextSpan(0, 1, "word", "a")])
    with pytest.raises(ValueError):
        assert_text_identity("a", [])


def test_randomized_mixed_unicode_preserves_identity():
    rng = random.Random(1234)
    pools = [
        "abc XYZ",
        "\u201Cquoted\u201D\u2014word\u2026",
        COMBINING,
        ZWJ_EMOJI,
        RTL,
        "\u2026\u2014\u2018\u2019",
        " \t\n\r",
        "0123456789",
        "\u00C9\u00E9",
    ]
    for _ in range(200):
        chars = [rng.choice(pools) for _ in range(rng.randint(1, 5))]
        source = "".join(chars)
        spans = segment_text(source)
        assert "".join(_texts(spans)) == source
        assert_text_identity(source, spans)
        complete = spans_with_gaps(source, segment_words(source))
        assert "".join(_texts(complete)) == source


def test_span_validation():
    with pytest.raises(ValueError):
        TextSpan(start=-1, end=2, kind="word", text="ab")
    with pytest.raises(ValueError):
        TextSpan(start=1, end=1, kind="word", text="")
    with pytest.raises(ValueError):
        TextSpan(start=0, end=0, kind="word", text="")
    with pytest.raises(ValueError):
        TextSpan(start=0, end=2, kind="bogus", text="ab")


@pytest.mark.parametrize(
    "start,end",
    [
        (0.5, 1.5),
        (False, True),
        ("0", 1),
        (0, "1"),
    ],
)
def test_span_rejects_non_integer_offsets(start, end):
    with pytest.raises(TypeError, match="offsets must be integers"):
        TextSpan(start=start, end=end, kind="word", text="a")


@pytest.mark.parametrize("text", [["a"], 1, True, b"a"])
def test_span_rejects_non_string_text(text):
    with pytest.raises(TypeError, match="text must be a string"):
        TextSpan(start=0, end=1, kind="word", text=text)


@pytest.mark.parametrize("kind", [1, True, b"word", ["word"]])
def test_span_rejects_non_string_kind(kind):
    with pytest.raises(TypeError, match="kind must be a string"):
        TextSpan(start=0, end=1, kind=kind, text="a")