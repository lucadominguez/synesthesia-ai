/**
 * Unicode-safe segmentation and exact text identity guards for the browser.
 *
 * All span offsets in this module are half-open Unicode *code-point* offsets,
 * matching the Python contract in `synesthesia-contracts`. The JS platform
 * exposes strings as UTF-16 code units, so the converters here are explicit and
 * rejection-based: `codePointToUtf16Index` / `utf16ToCodePointIndex` — never an
 * implicit `.length` lookup on a code-point offset.
 *
 * Grapheme framing uses `Intl.Segmenter` when available and otherwise a small
 * maintained fallback (`graphemer`), so no span boundary ever splits an
 * extended grapheme cluster (ZWJ emoji, skin tone, combining marks, ...).
 * Segmentation never normalizes the source.
 */

import Graphemer from "graphemer";

export type SpanKind = "word" | "whitespace" | "punctuation";

export interface TextSpan {
  /** Half-open Unicode code-point start offset. */
  readonly start: number;
  /** Half-open Unicode code-point end offset. */
  readonly end: number;
  readonly kind: SpanKind;
  /** Exact `source[start:end]` slice. */
  readonly text: string;
}

export interface SegmentTextOptions {
  /** Force the graphemer fallback instead of Intl.Segmenter (tests). */
  useFallback?: boolean;
}

const WORD_CHAR = /[\p{L}\p{N}\p{M}_]/u;
const WHITESPACE_ONLY = /^\s+$/u;

function clusterKind(cluster: string): SpanKind {
  if (WORD_CHAR.test(cluster)) return "word";
  if (WHITESPACE_ONLY.test(cluster)) return "whitespace";
  return "punctuation";
}

/** Number of Unicode code points in `source`. */
export function codePointLength(source: string): number {
  return Array.from(source).length;
}

/**
 * Map a code-point offset to the equivalent UTF-16 index. Rejects negative,
 * non-integer, or out-of-range offsets.
 */
export function codePointToUtf16Index(source: string, cpOffset: number): number {
  if (!Number.isInteger(cpOffset) || cpOffset < 0) {
    throw new RangeError("code-point offset must be a non-negative integer");
  }
  let cp = 0;
  let i = 0;
  const len = source.length;
  while (i < len) {
    if (cp === cpOffset) return i;
    const first = source.codePointAt(i)!;
    i += first > 0xffff ? 2 : 1;
    cp += 1;
  }
  if (cp === cpOffset) return len; // offset == codePointLength(source)
  throw new RangeError("code-point offset is out of range");
}

/**
 * Map a UTF-16 index back to a code-point offset. Rejects positions that fall
 * *inside* a surrogate pair, plus negative / non-integer / out-of-range values.
 */
export function utf16ToCodePointIndex(source: string, offset: number): number {
  if (!Number.isInteger(offset) || offset < 0 || offset > source.length) {
    throw new RangeError("UTF-16 offset must be an integer within the string");
  }
  const len = source.length;
  let cp = 0;
  let i = 0;
  while (i < len) {
    if (offset === i) return cp;
    const first = source.codePointAt(i)!;
    const step = first > 0xffff ? 2 : 1;
    if (offset === i + 1 && step === 2) {
      throw new RangeError("offset points inside a surrogate pair");
    }
    i += step;
    cp += 1;
  }
  return cp; // offset === source.length
}

/** Slice by code-point offsets (returns a fresh substring). */
export function sliceByCodePoints(source: string, start: number, end: number): string {
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start) {
    throw new RangeError("invalid code-point interval");
  }
  const pts = Array.from(source);
  if (end > pts.length) throw new RangeError("slice end out of range");
  return pts.slice(start, end).join("");
}

interface GraphemeSpan {
  readonly text: string;
  readonly cpStart: number;
  readonly cpEnd: number;
}

let cachedIntl: Intl.Segmenter | undefined;

/** Lazily build a grapheme Intl.Segmenter, or undefined if unsupported. */
function intlSegmenter(): Intl.Segmenter | undefined {
  if (typeof Intl.Segmenter !== "function") return undefined;
  if (cachedIntl === undefined) {
    cachedIntl = new Intl.Segmenter(undefined, { granularity: "grapheme" });
  }
  return cachedIntl;
}

const graphemer = new Graphemer();

/** Split into graphemes using Intl.Segmenter (default) or graphemer fallback. */
function splitGraphemes(text: string, opts?: SegmentTextOptions): string[] {
  const useFallback = opts?.useFallback === true;
  if (!useFallback) {
    const intl = intlSegmenter();
    if (intl) {
      const cluster: string[] = [];
      for (const part of intl.segment(text)) cluster.push(part.segment);
      return cluster;
    }
  }
  return graphemer.splitGraphemes(text);
}

/** Frame text into grapheme clusters with code-point offsets. */
function graphemeSpans(text: string, opts?: SegmentTextOptions): GraphemeSpan[] {
  const clusters = splitGraphemes(text, opts);
  const out: GraphemeSpan[] = [];
  let cpStart = 0;
  for (const cluster of clusters) {
    const cpEnd = cpStart + Array.from(cluster).length;
    out.push({ text: cluster, cpStart, cpEnd });
    cpStart = cpEnd;
  }
  return out;
}

/** Ordered set (array) of code-point offsets at grapheme boundaries. */
function graphemeBoundaries(text: string): Set<number> {
  const bounds = new Set<number>([0]);
  let cp = 0;
  for (const cluster of splitGraphemes(text)) {
    cp += Array.from(cluster).length;
    bounds.add(cp);
  }
  return bounds;
}

/** Full segmentation of `source` into word/whitespace/punctuation spans. */
export function segmentText(source: string, options?: SegmentTextOptions): TextSpan[] {
  if (source === "") return [];
  const spans: TextSpan[] = [];
  let curStart = -1;
  let curKind: SpanKind | null = null;
  for (const g of graphemeSpans(source, options)) {
    const kind = clusterKind(g.text);
    if (curKind === null) {
      curStart = g.cpStart;
      curKind = kind;
    } else if (kind !== curKind) {
      spans.push({
        start: curStart,
        end: g.cpStart,
        kind: curKind,
        text: sliceByCodePoints(source, curStart, g.cpStart),
      });
      curStart = g.cpStart;
      curKind = kind;
    }
  }
  spans.push({
    start: curStart,
    end: codePointLength(source),
    kind: curKind ?? "word",
    text: sliceByCodePoints(source, curStart, codePointLength(source)),
  });
  return spans;
}

/** Word-kind spans only. */
export function segmentWords(source: string, options?: SegmentTextOptions): TextSpan[] {
  return segmentText(source, options).filter((s) => s.kind === "word");
}

function validateSpanForGaps(source: string, span: TextSpan): void {
  const n = codePointLength(source);
  if (!Number.isInteger(span.start) || !Number.isInteger(span.end)) {
    throw new RangeError("span offsets must be integers");
  }
  if (span.start < 0 || span.end > n || span.end <= span.start) {
    throw new RangeError("span is out of range");
  }
  if (sliceByCodePoints(source, span.start, span.end) !== span.text) {
    throw new Error("span text does not match the source slice");
  }
}

/**
 * Validate an ordered, non-overlapping span sequence and return full source
 * coverage by inserting exact gap spans. Rejects overlapping/unsorted/
 * out-of-range/mismatched/grapheme-splitting spans.
 */
export function spansWithGaps(
  source: string,
  spans: readonly TextSpan[]
): TextSpan[] {
  if (source === "") {
    if (spans.length > 0) throw new Error("spans provided for an empty source");
    return [];
  }
  const n = codePointLength(source);
  const bounds = graphemeBoundaries(source);
  const result: TextSpan[] = [];
  let prevEnd = 0;
  for (const span of spans) {
    if (span.start < prevEnd) {
      throw new Error("spans are overlapping or unsorted");
    }
    validateSpanForGaps(source, span);
    if (!bounds.has(span.start) || !bounds.has(span.end)) {
      throw new Error("span boundary lands inside a grapheme cluster");
    }
    fillGap(source, prevEnd, span.start, result);
    result.push(span);
    prevEnd = span.end;
  }
  fillGap(source, prevEnd, n, result);
  return result;
}

function fillGap(source: string, start: number, end: number, out: TextSpan[]): void {
  if (end <= start) return;
  const gapText = sliceByCodePoints(source, start, end);
  for (const s of segmentText(gapText)) {
    out.push({
      start: s.start + start,
      end: s.end + start,
      kind: s.kind,
      text: s.text,
    });
  }
}

/**
 * Require full ordered coverage, exact per-span slices, and exact
 * concatenation of `spans` against `source`. Throws on any discrepancy.
 */
export function assertTextIdentity(source: string, spans: readonly TextSpan[]): void {
  const n = codePointLength(source);
  if (n === 0) {
    if (spans.length > 0) {
      throw new Error("empty source must have no spans");
    }
    return;
  }
  if (spans.length === 0) throw new Error("no spans cover a non-empty source");
  if (spans[0].start !== 0) {
    throw new Error("coverage does not begin at code-point offset 0");
  }
  let pos = 0;
  for (const span of spans) {
    if (span.start !== pos) {
      throw new Error(`gap or overlap at code-point offset ${pos}`);
    }
    if (span.end <= span.start || span.end > n) {
      throw new Error("span range invalid");
    }
    if (sliceByCodePoints(source, span.start, span.end) !== span.text) {
      throw new Error("span text does not equal the exact source slice");
    }
    pos = span.end;
  }
  if (pos !== n) {
    throw new Error("coverage ends before the end of the source");
  }
  if (spans.map((s) => s.text).join("") !== source) {
    throw new Error("concatenated span text does not equal the source");
  }
}