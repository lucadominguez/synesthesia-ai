import { describe, expect, it } from "vitest";

import {
  assertTextIdentity,
  codePointLength,
  codePointToUtf16Index,
  segmentText,
  segmentWords,
  spansWithGaps,
  sliceByCodePoints,
  utf16ToCodePointIndex,
  type TextSpan,
} from "./textIdentity";

const COMBINING = "Cafe\u0301"; // 5 code points, four graphemes.
const ZWJ_EMOJI = "\u{1F469}\u{1F3FD}\u200D\u{1F680}"; // woman + skin + ZWJ + rocket
const RTL = "\u05e9\u05dc\u05d5\u05dd";

function kinds(spans: readonly TextSpan[]): string[] {
  return spans.map((s) => s.kind);
}

function texts(spans: readonly TextSpan[]): string[] {
  return spans.map((s) => s.text);
}

describe("code-point vs UTF-16 conversions", () => {
  it("codePointLength counts code points, not UTF-16 units", () => {
    expect(codePointLength("abc")).toBe(3);
    expect(codePointLength(COMBINING)).toBe(5); // C a f e + combining acute
    expect(codePointLength(ZWJ_EMOJI)).toBe(4); // 👩 🏽 \u200D 🚀
    expect(ZWJ_EMOJI.length).toBeGreaterThan(codePointLength(ZWJ_EMOJI)); // UTF-16 longer
  });

  it("codePointToUtf16Index maps emoji offsets via surrogate pairs", () => {
    expect(codePointToUtf16Index(ZWJ_EMOJI, 0)).toBe(0);
    expect(codePointToUtf16Index(ZWJ_EMOJI, 1)).toBe(2); // after 👩(2 units)
    expect(codePointToUtf16Index(ZWJ_EMOJI, 2)).toBe(4); // after skin tone
    expect(codePointToUtf16Index(ZWJ_EMOJI, 4)).toBe(ZWJ_EMOJI.length);
  });

  it("utf16ToCodePointIndex maps UTF-16 boundaries back", () => {
    expect(utf16ToCodePointIndex(ZWJ_EMOJI, 0)).toBe(0);
    expect(utf16ToCodePointIndex(ZWJ_EMOJI, 2)).toBe(1);
    expect(utf16ToCodePointIndex(ZWJ_EMOJI, 7)).toBe(4);
  });

  it("utf16ToCodePointIndex rejects offsets inside a surrogate pair", () => {
    // Units: 👩(0,1) 🏽(2,3) U+200D(4) 🚀(5,6); the pair interiors 1,3,6 must throw.
    expect(() => utf16ToCodePointIndex(ZWJ_EMOJI, 1)).toThrow();
    expect(() => utf16ToCodePointIndex(ZWJ_EMOJI, 3)).toThrow();
    expect(() => utf16ToCodePointIndex(ZWJ_EMOJI, 6)).toThrow();
  });

  it("rejects non-integer and out-of-range offsets", () => {
    expect(() => codePointToUtf16Index("ab", -1)).toThrow();
    expect(() => codePointToUtf16Index("ab", 3)).toThrow();
    expect(() => codePointToUtf16Index("ab", 0.5)).toThrow();
    expect(() => utf16ToCodePointIndex("ab", -1)).toThrow();
    expect(() => utf16ToCodePointIndex("ab", 3)).toThrow();
    expect(() => utf16ToCodePointIndex("ab", 0.5)).toThrow();
  });

  it("round-trips valid boundaries", () => {
    const cp = codePointLength(ZWJ_EMOJI);
    for (let i = 0; i <= cp; i++) {
      const utf16 = codePointToUtf16Index(ZWJ_EMOJI, i);
      expect(utf16ToCodePointIndex(ZWJ_EMOJI, utf16)).toBe(i);
    }
  });

  it("sliceByCodePoints slices by code-point boundary", () => {
    const s = "a\u{1F469}b";
    expect(sliceByCodePoints(s, 0, 2)).toBe("a\u{1F469}");
    expect(sliceByCodePoints(s, 1, 2)).toBe("\u{1F469}");
    expect(sliceByCodePoints(s, 0, 0)).toBe("");
  });
});

describe("segmentText", () => {
  it("empty source yields []", () => {
    expect(segmentText("")).toEqual([]);
    expect(segmentWords("")).toEqual([]);
  });

  it("ASCII words/punct/whitespace/newlines", () => {
    const source = "The quick, brown fox!\nJumped.\r\n";
    const spans = segmentText(source);
    expect(spans[0].kind).toBe("word");
    expect(spans[0].text).toBe("The");
    expect(kinds(spans)).toContain("whitespace");
    expect(kinds(spans)).toContain("punctuation");
    expect(spans[0].start).toBe(0);
    expect(spans[spans.length - 1].end).toBe(codePointLength(source));
    for (let i = 0; i < spans.length - 1; i++) {
      expect(spans[i].end).toBe(spans[i + 1].start);
    }
    expect(texts(spans).join("")).toBe(source);
    // \r\n stays together.
    expect(texts(spans)).toContain("\r\n");
  });

  it("combining sequence stays intact as one word grapheme", () => {
    const spans = segmentText(COMBINING);
    expect(spans.length).toBe(1);
    expect(spans[0].kind).toBe("word");
    expect(spans[0].text).toBe(COMBINING);
    expect(spans[0].start).toBe(0);
    expect(spans[0].end).toBe(codePointLength(COMBINING));
  });

  it("ZWJ emoji never split across spans", () => {
    const source = "go " + ZWJ_EMOJI + " now";
    const spans = segmentText(source);
    expect(texts(spans).join("")).toBe(source);
    const emoji = spans.filter((s) => s.text.includes(ZWJ_EMOJI));
    expect(emoji.length).toBeGreaterThan(0);
    for (const s of emoji) expect(s.text).toBe(ZWJ_EMOJI);
  });

  it("RTL retains byte-for-byte order", () => {
    const source = "a " + RTL + " b " + RTL + " c";
    const spans = segmentText(source);
    expect(texts(spans).join("")).toBe(source);
    expect(texts(spans).filter((t) => t.includes(RTL))).toEqual([RTL, RTL]);
  });

  it("curly quotes and em punctuation preserved", () => {
    const source = "\u201Cquoted\u201D\u2014word\u2026";
    const spans = segmentText(source);
    expect(texts(spans).join("")).toBe(source);
    expect(texts(spans).join("")).toContain("\u201C");
    expect(texts(spans).join("")).toContain("\u2014");
    expect(texts(spans).join("")).toContain("\u2026");
  });

  it("word spans crack out of a full segmentation", () => {
    const source = "one, two\nthree!";
    const words = segmentWords(source);
    for (const w of words) expect(w.kind).toBe("word");
    expect(texts(words)).toEqual(["one", "two", "three"]);
  });
});

describe("spansWithGaps", () => {
  it("reconstructs source from words", () => {
    const source = "The quick brown\nfox jumps. Next!";
    const words = segmentWords(source);
    const complete = spansWithGaps(source, words);
    expect(complete[0].start).toBe(0);
    expect(complete[complete.length - 1].end).toBe(codePointLength(source));
    expect(texts(complete).join("")).toBe(source);
    for (let i = 0; i < complete.length - 1; i++) {
      expect(complete[i].end).toBe(complete[i + 1].start);
    }
    // Word spans appear verbatim, in order.
    expect(complete.filter((s) => s.kind === "word").map((s) => s.text)).toEqual(
      words.map((s) => s.text)
    );
  });

  it("classifies adjacent gaps as whitespace between words", () => {
    const complete = spansWithGaps("a b", segmentWords("a b"));
    expect(kinds(complete)).toEqual(["word", "whitespace", "word"]);
  });

  it("empty source ok", () => {
    expect(spansWithGaps("", [])).toEqual([]);
  });

  it("rejects unsorted", () => {
    expect(() => {
      const w = segmentWords("a b");
      spansWithGaps("a b", [...w].reverse());
    }).toThrow();
  });

  it("rejects overlap", () => {
    const dup: TextSpan[] = [
      { start: 0, end: 2, kind: "word", text: "a " },
      { start: 1, end: 3, kind: "word", text: " b" },
    ];
    expect(() => spansWithGaps("a b", dup)).toThrow();
  });

  it("rejects out-of-range", () => {
    expect(() =>
      spansWithGaps("abc", [{ start: 0, end: 50, kind: "word", text: "x" }])
    ).toThrow();
    expect(() =>
      spansWithGaps("abc", [{ start: -1, end: 2, kind: "word", text: "ab" }])
    ).toThrow();
  });

  it("rejects mismatched text", () => {
    const bad: TextSpan[] = [{ start: 0, end: 2, kind: "word", text: "xx" }];
    expect(() => spansWithGaps("abc", bad)).toThrow();
  });

  it("rejects an end boundary inside a grapheme cluster", () => {
    const source = "x" + ZWJ_EMOJI + "y";
    expect(() =>
      spansWithGaps(source, [
        {
          start: 0,
          end: 4,
          kind: "word",
          text: sliceByCodePoints(source, 0, 4),
        },
      ])
    ).toThrowError("span boundary lands inside a grapheme cluster");
  });

  it("rejects a start boundary inside a grapheme cluster", () => {
    const source = "x" + ZWJ_EMOJI + "y";
    expect(() =>
      spansWithGaps(source, [
        {
          start: 2,
          end: 6,
          kind: "word",
          text: sliceByCodePoints(source, 2, 6),
        },
      ])
    ).toThrowError("span boundary lands inside a grapheme cluster");
  });
});

describe("assertTextIdentity", () => {
  it("accepts exact full coverage", () => {
    const source = "The quick brown fox";
    const spans = segmentText(source);
    expect(() => assertTextIdentity(source, spans)).not.toThrow();
  });

  it("rejects missing gap", () => {
    expect(() =>
      assertTextIdentity("a b", [{ start: 0, end: 1, kind: "word", text: "a" }])
    ).toThrow();
  });

  it("rejects mutated text", () => {
    expect(() =>
      assertTextIdentity("ab", [{ start: 0, end: 2, kind: "word", text: "az" }])
    ).toThrow();
  });

  it("rejects wrong range", () => {
    expect(() =>
      assertTextIdentity("ab", [{ start: 1, end: 2, kind: "word", text: "b" }])
    ).toThrow();
  });

  it("rejects duplicate/overlap", () => {
    expect(() =>
      assertTextIdentity(
        "ab",
        [
          { start: 0, end: 1, kind: "word", text: "a" },
          { start: 0, end: 1, kind: "word", text: "a" },
        ]
      )
    ).toThrow();
  });

  it("rejects reordered spans", () => {
    expect(() =>
      assertTextIdentity(
        "ab",
        [
          { start: 1, end: 2, kind: "word", text: "b" },
          { start: 0, end: 1, kind: "word", text: "a" },
        ]
      )
    ).toThrow();
  });
});

describe("Intl vs forced fallback equivalence", () => {
  it("intl and fallback produce identical coverage for mixed Unicode", () => {
    const sources = [
      "The quick\u0301 brown!",
      "a\u{1F469}\u{1F3FD}\u200D\u{1F680}b c",
      RTL + " " + COMBINING,
      "\u201Cemo, \u2019\u2014 done\u2026",
    ];
    for (const source of sources) {
      const viaIntl = segmentText(source);
      const viaFallback = segmentText(source, { useFallback: true });
      expect(viaFallback.map((s) => s.kind)).toEqual(viaIntl.map((s) => s.kind));
      expect(viaFallback.map((s) => s.text)).toEqual(viaIntl.map((s) => s.text));
      expect(viaIntl.map((s) => s.start)).toEqual(viaFallback.map((s) => s.start));
      expect(viaIntl.map((s) => s.end)).toEqual(viaFallback.map((s) => s.end));
      expect(viaFallback.map((s) => s.text).join("")).toBe(source);
      expect(viaIntl.map((s) => s.text).join("")).toBe(source);
    }
  });
});

// Deterministic randomized property check: sample pool covers layout chars,
// combining marks, emoji, RTL, punctuation and CRLF; identity must always hold.
describe("randomized identity", () => {
  it("preserves identity across mixed samples", () => {
    const pools = [
      "abc XYZ",
      "\u201Cquoted\u201D\u2014word\u2026",
      COMBINING,
      ZWJ_EMOJI,
      RTL,
      "\u2026\u2014\u2018\u2019",
      " \t\n\r",
      "0123456789",
      "\u00C9\u00E9",
    ];
    let seed = 20240826;
    const rand = () => {
      // minimal deterministic LCG to avoid a property-testing dependency
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff;
    };
    for (let n = 0; n < 150; n++) {
      const parts: string[] = [];
      const k = 1 + Math.floor(rand() * 5);
      for (let i = 0; i < k; i++) parts.push(pools[Math.floor(rand() * pools.length)]);
      const source = parts.join("");
      const spans = segmentText(source);
      assertTextIdentity(source, spans);
      expect(spans.map((s) => s.text).join("")).toBe(source);
      expect(spans[0].start).toBe(0);
      expect(spans[spans.length - 1].end).toBe(codePointLength(source));
      const complete = spansWithGaps(source, segmentWords(source));
      expect(complete.map((s) => s.text).join("")).toBe(source);
      // fallback agrees
      const fb = segmentText(source, { useFallback: true });
      expect(fb.map((s) => s.text).join("")).toBe(source);
      assertTextIdentity(source, fb);
    }
  });
});