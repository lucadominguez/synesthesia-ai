import Graphemer from 'graphemer';
import type { SpanProvenance, StyledSpan } from './renderer';

/** Designed visual grammar, not another model or independently inferred letters. */
export const DIRECTIONS_VERSION = 'neural-type-directions-1.0.0';
const clamp = (value: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, value));
export const directionFeatures = (record: SpanProvenance): number[] => record.neural_summary.map(v => v / (.003 + Math.abs(v)));
const interpolate = (f: number[], x: number): number => {
  const p = clamp(x, 0, 1) * (f.length - 1), i = Math.floor(p), a = p - i;
  return f[i]! * (1 - a) + f[Math.min(i + 1, f.length - 1)]! * a;
};
const color = (x: number, y: number, strength: number): string => {
  const magnitude = Math.hypot(x, y);
  return `oklch(${magnitude < .32 ? .28 : .43} ${magnitude < .32 ? 0 : clamp(.075 + .11 * strength * magnitude, 0, .16)} ${(Math.atan2(y, x) * 180 / Math.PI + 360) % 360})`;
};
const calibration = (record: SpanProvenance, name: string): number => {
  const value = record.calibrators[name]?.value;
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new Error('Invalid reading-model value. Original text preserved.');
  }
  return value;
};

export function spatialWord(span: StyledSpan, record: SpanProvenance, whitespaceAfter: boolean): HTMLSpanElement {
  const word = document.createElement('span');
  word.dataset.neuralSpan = 'true';
  word.dataset.provenanceId = span.provenance_id;
  word.textContent = span.text;
  const f = directionFeatures(record);
  const size = clamp(40 + 28 * f[3]! + 12 * (calibration(record, 'salience') - .5), 26, 72);
  const weight = Math.round(clamp(510 + 340 * f[6]!, 320, 900));
  const width = clamp(101 + 44 * f[0]!, 60, 145);
  word.style.fontFamily = '"Roboto Flex Variable", sans-serif';
  word.style.setProperty('--direction-size', `${size}px`);
  word.style.fontSize = `${size}px`;
  word.style.fontWeight = String(weight);
  word.style.fontVariationSettings = `"wght" ${weight}, "wdth" ${width}, "slnt" ${-10 * Math.max(0, f[5]!)}, "opsz" ${75 + 60 * f[4]!}, "GRAD" ${140 * f[1]!}, "XTRA" ${468 + 95 * f[2]!}, "YTLC" ${493 + 65 * f[4]!}`;
  word.style.color = color(f[3]!, f[6]!, span.confidence);
  word.style.letterSpacing = `${-.03 + .02 * f[4]!}em`;
  word.style.marginInlineEnd = `${whitespaceAfter ? .06 + .22 * calibration(record, 'processing') : 0}em`;
  word.style.position = 'relative';
  word.style.top = `${.05 * f[2]!}em`;
  return word;
}

/** Sentence boundaries are an explicit layout rule, not an inferred neural signal. */
export function composeSpatialPhrases(fragment: DocumentFragment, records: Map<string, SpanProvenance>): void {
  const output = document.createDocumentFragment();
  let phrase = document.createElement('span');
  let features: number[] = [];
  const flush = (): void => {
    if (!phrase.hasChildNodes()) return;
    phrase.dataset.neuralPhrase = 'true';
    const mean = features.length ? features.reduce((a, b) => a + b, 0) / features.length : 0;
    phrase.style.setProperty('--direction-indent', `${clamp(5 + 18 * mean, 0, 15)}%`);
    output.append(phrase);
    phrase = document.createElement('span');
    features = [];
  };
  for (const node of [...fragment.childNodes]) {
    phrase.append(node);
    if (node instanceof HTMLElement && node.dataset.provenanceId) {
      features.push(directionFeatures(records.get(node.dataset.provenanceId)!)[4]!);
    } else if (/[.!?;](?:\s|$)/u.test(node.textContent ?? '')) flush();
  }
  flush();
  fragment.replaceChildren(output);
}

export function continuousWord(span: StyledSpan, record: SpanProvenance, whitespaceAfter: boolean): HTMLSpanElement {
  const word = document.createElement('span');
  word.dataset.neuralSpan = 'true';
  word.dataset.provenanceId = span.provenance_id;
  const f = directionFeatures(record);
  word.style.fontFamily = '"Fraunces Variable", serif';
  word.style.fontSize = `${1 + .16 * f[6]!}em`;
  word.style.letterSpacing = `${-.01 + .017 * f[0]!}em`;
  word.style.marginInlineEnd = `${whitespaceAfter ? .04 + .12 * calibration(record, 'processing') : 0}em`;
  // Preserve contextual shaping in non-Latin scripts; never split joining runs.
  const clusters = /^[\p{Script=Latin}\p{M}\p{N}'’-]+$/u.test(span.text)
    ? new Graphemer().splitGraphemes(span.text) : [span.text];
  for (const [index, text] of clusters.entries()) {
    const x = clusters.length === 1 ? .5 : index / (clusters.length - 1);
    const p = interpolate(f, x), q = interpolate(f, 1 - x);
    const glyph = document.createElement('span');
    glyph.dataset.neuralGlyph = 'true';
    glyph.dataset.neuralPosition = String(x);
    glyph.textContent = text;
    const weight = Math.round(clamp(500 + 260 * f[3]! + 130 * p * span.confidence, 360, 850));
    glyph.style.fontWeight = String(weight);
    glyph.style.fontVariationSettings = `"wght" ${weight}, "opsz" ${clamp(65 + 75 * p, 9, 144)}, "SOFT" ${clamp(50 + 50 * q, 0, 100)}, "WONK" ${q > 0 ? 1 : 0}`;
    glyph.style.color = color(p, q, span.confidence);
    glyph.style.position = 'relative';
    glyph.style.top = `${.025 * f[2]! * p}em`;
    word.append(glyph);
  }
  return word;
}
