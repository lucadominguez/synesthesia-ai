import { displayStyle, DISPLAY_VERSION, type DisplayMode } from "./display-style";
import Graphemer from "graphemer";
import { continuousWord, spatialWord, composeSpatialPhrases, DIRECTIONS_VERSION } from "./typography-directions";
import {neuralGlyphStyle, TEXTURE_VERSION} from "./neural-texture";
import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";

import {
  spansWithGaps,
  type TextSpan,
} from "./lib/textIdentity";

export interface NeuralMotion {
  kind: "none" | "pulse" | "drift" | "tremor";
  amplitude: number;
  period_ms: number;
}

export interface NeuralStyle {
  font_family: string;
  oklch: [number, number, number];
  font_weight: number;
  font_width: number;
  font_slant: number;
  scale: number;
  letter_spacing_em: number;
  word_spacing_em: number;
  baseline_em: number;
  motion: NeuralMotion;
}

export interface StyledSpan {
  start: number;
  end: number;
  text: string;
  style: NeuralStyle;
  confidence: number;
  provenance_id: string;
}

export interface SpanProvenance {
  id: string;
  start: number;
  end: number;
  text: string;
  source_sha256: string;
  prediction_sha256: string;
  word_prediction_sha256: string;
  tribe_source_revision: string;
  tribe_checkpoint_revision: string;
  device: Record<string, string | number | boolean>;
  event_index: number | null;
  segment_index: number | null;
  alignment_flag: string;
  alignment_confidence: number;
  summary_version: string;
  neural_summary: number[];
  neural_features_sha256: string;
  calibrators: Record<string, Record<string, unknown>>;
  policy_version: string;
  style_sha256: string;
  experimental_label: string;
}

export interface AnalysisResponse {
  source_sha256: string;
  model: {
    mode: "real" | "fixture";
    source_revision: string;
    checkpoint_revision: string;
    prediction_sha256: string;
  };
  device: Record<string, string | number | boolean>;
  policy_version: string;
  spans: StyledSpan[];
  provenance: SpanProvenance[];
}

const SHA256 = /^sha256:[0-9a-f]{64}$/u;
const CALIBRATORS = ["attention", "processing", "surprisal", "salience"] as const;

export function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (value !== null && typeof value === "object") {
    const record = value as Record<string, unknown>;
    return `{${Object.keys(record).sort().map(key => `${JSON.stringify(key)}:${canonicalJson(record[key])}`).join(",")}}`;
  }
  if (typeof value === "number" && !Number.isFinite(value)) throw new Error("nonfinite JSON");
  const encoded = JSON.stringify(value);
  if (encoded === undefined) throw new Error("invalid JSON value");
  return encoded;
}

export async function sha256Text(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  const subtle = globalThis.crypto?.subtle;
  if (subtle !== undefined) {
    const digest = await subtle.digest("SHA-256", bytes);
    return `sha256:${bytesToHex(new Uint8Array(digest))}`;
  }
  return `sha256:${bytesToHex(sha256(bytes))}`;
}

export async function renderAnalysis(
  reader: HTMLElement,
  source: string,
  response: AnalysisResponse,
  reducedMotion: boolean,
  displayMode: DisplayMode = "standard",
): Promise<void> {
  if (!(reader instanceof HTMLElement)) {
    throw new TypeError("reader must be an HTMLElement");
  }
  if (response.model.mode !== "real") {
    throw new Error("rendering requires real neural inference");
  }
  if (response.spans.length === 0) throw new Error("The model returned no styled words. Original text preserved.");
  const sourceHash = await sha256Text(source);
  if (response.source_sha256 !== sourceHash) {
    throw new Error("response source hash does not match pasted text");
  }
  if (!SHA256.test(response.model.prediction_sha256)) {
    throw new Error("model prediction hash is invalid");
  }
  if (response.policy_version !== "tribe-spatial-typography-0.2.0") {
    throw new Error("unsupported typography policy");
  }

  const provenance = new Map<string, SpanProvenance>();
  for (const record of response.provenance) {
    validateProvenance(record, response, sourceHash);
    if (provenance.has(record.id)) {
      throw new Error("duplicate provenance id");
    }
    const {id, ...lineage} = record;
    if (id !== await sha256Text(canonicalJson(lineage))) {
      throw new Error("provenance checksum mismatch");
    }
    provenance.set(record.id, record);
  }

  const sourceSpans: TextSpan[] = response.spans.map((span) => {
    validateStyledSpan(span);
    const record = provenance.get(span.provenance_id);
    if (record === undefined) {
      throw new Error("styled span is missing provenance");
    }
    if (
      record.start !== span.start ||
      record.end !== span.end ||
      record.text !== span.text ||
      record.style_sha256.length === 0
    ) {
      throw new Error("styled span provenance does not match source span");
    }
    return {
      start: span.start,
      end: span.end,
      text: span.text,
      kind: "word",
    };
  });
  if (provenance.size !== response.spans.length) {
    throw new Error("provenance must map one-to-one to styled spans");
  }
  for (const span of response.spans) {
    if (await sha256Text(canonicalJson(span.style)) !== provenance.get(span.provenance_id)!.style_sha256) {
      throw new Error("style checksum mismatch");
    }
  }
  const complete = spansWithGaps(source, sourceSpans);
  const styledByInterval = new Map(
    response.spans.map((span) => [`${span.start}:${span.end}`, span]),
  );
  const fragment = document.createDocumentFragment();
  for (const sourceSpan of complete) {
    const styled = styledByInterval.get(`${sourceSpan.start}:${sourceSpan.end}`);
    if (styled === undefined) {
      fragment.append(document.createTextNode(sourceSpan.text));
      continue;
    }
    if (displayMode === "continuous" || displayMode === "spatial") {
      const next = complete[complete.indexOf(sourceSpan) + 1];
      fragment.append((displayMode === "continuous" ? continuousWord : spatialWord)(styled, provenance.get(styled.provenance_id)!, Boolean(next && /^\s/u.test(next.text))));
      continue;
    }
    const element = document.createElement("span");
    element.dataset.neuralSpan = "true";
    element.dataset.provenanceId = styled.provenance_id;
    const displayed = displayStyle(styled.style, displayMode);
    applyTextStyle(element, displayed, reducedMotion);
    const next = complete[complete.indexOf(sourceSpan) + 1];
    if (next !== undefined && /^\s/u.test(next.text)) element.style.marginInlineEnd = `${displayed.word_spacing_em}em`;
    // Preserve joining scripts as whole shaping runs.
    if (displayMode === "synaesthetic" && /^[\p{Script=Latin}\p{M}\p{N}'’-]+$/u.test(sourceSpan.text)) {
      const record = provenance.get(styled.provenance_id)!;
      const clusters = new Graphemer().splitGraphemes(sourceSpan.text);
      for (const [index, text] of clusters.entries()) {
        const glyph = document.createElement("span");
        glyph.dataset.neuralGlyph = "true";
        glyph.dataset.neuralChannel = String(index % 7);
        const projected = neuralGlyphStyle(displayed, record.neural_summary, index, styled.confidence);
        // Avoid multiplying the reader-relative scale twice.
        applyTextStyle(glyph, {...projected, scale:projected.scale/displayed.scale, baseline_em:0}, true);
        glyph.textContent = text;
        element.append(glyph);
      }
    } else element.append(document.createTextNode(sourceSpan.text));
    fragment.append(element);
  }
  if (displayMode === "spatial") composeSpatialPhrases(fragment, provenance);
  if (fragment.textContent !== source) {
    throw new Error("rendered DOM text differs from source");
  }
  const requiredFont = displayMode === "continuous" ? 'Fraunces Variable'
    : displayMode === "spatial" || response.spans.some(s => s.style.font_family === "Roboto Flex Variable") ? 'Roboto Flex Variable' : null;
  if (document.fonts && requiredFont) {
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const loaded = await Promise.race([
        document.fonts.load(`16px "${requiredFont}"`, 'Aa'),
        new Promise<never>((_, reject) => {timer = setTimeout(() => reject(new Error('font timeout')), 10000);}),
      ]);
      if (!loaded.length) throw new Error('font missing');
    } catch {
      throw new Error('Neural font could not load. Original text preserved. Reload the page and try again.');
    } finally { if (timer !== undefined) clearTimeout(timer); }
  }
  reader.replaceChildren(fragment);
  // CSS sentence blocks must never insert layout-only newlines into copied prose.
  reader.oncopy = (event): void => {
    const selection = window.getSelection();
    if (!selection?.rangeCount || !event.clipboardData) return;
    const range = selection.getRangeAt(0);
    if (!reader.contains(range.commonAncestorContainer)) return;
    event.clipboardData.setData('text/plain', range.cloneContents().textContent ?? '');
    event.preventDefault();
  };
  reader.dataset.displayMode = displayMode;
  reader.dataset.displayVersion = (displayMode === "continuous" || displayMode === "spatial") ? DIRECTIONS_VERSION : DISPLAY_VERSION;
  reader.dataset.textureVersion = displayMode === "synaesthetic" ? TEXTURE_VERSION : "none";
}

function validateStyledSpan(span: StyledSpan): void {
  if (
    !Number.isInteger(span.start) ||
    !Number.isInteger(span.end) ||
    span.start < 0 ||
    span.end <= span.start ||
    span.text.length === 0
  ) {
    throw new Error("styled span offsets are invalid");
  }
  if (!Number.isFinite(span.confidence) || span.confidence < 0 || span.confidence > 1) {
    throw new Error("styled span confidence is invalid");
  }
  if (span.provenance_id.length === 0) {
    throw new Error("styled span provenance id is missing");
  }
  validateStyle(span.style);
}

function validateStyle(style: NeuralStyle): void {
  const [lightness, chroma, hue] = style.oklch;
  const finite = [
    lightness,
    chroma,
    hue,
    style.font_weight,
    style.font_width,
    style.font_slant,
    style.scale,
    style.letter_spacing_em,
    style.word_spacing_em,
    style.baseline_em,
    style.motion.amplitude,
    style.motion.period_ms,
  ].every(Number.isFinite);
  if (!finite || !["Roboto Flex Variable", "ui-serif", "ui-sans-serif"].includes(style.font_family) || !["none", "pulse", "drift", "tremor"].includes(style.motion.kind)) {
    throw new Error("neural style is malformed or nonfinite");
  }
  if (
    lightness < 0 || lightness > 1 || chroma < 0 || chroma > 0.4 || hue < 0 || hue >= 360 ||
    style.font_weight < 100 || style.font_weight > 900 ||
    style.font_width < 75 || style.font_width > 125 ||
    style.font_slant < -12 || style.font_slant > 0 ||
    style.scale < 0.8 || style.scale > 1.25 ||
    style.letter_spacing_em < -0.04 || style.letter_spacing_em > 0.18 ||
    style.word_spacing_em < -0.02 || style.word_spacing_em > 0.2 ||
    style.baseline_em < -0.1 || style.baseline_em > 0.1 ||
    style.motion.amplitude < 0 || style.motion.amplitude > 1 ||
    style.motion.period_ms < 0 || style.motion.period_ms > 20_000
  ) {
    throw new Error("neural style exceeds readability bounds");
  }
}

function validateProvenance(
  record: SpanProvenance,
  response: AnalysisResponse,
  sourceHash: string,
): void {
  if (
    record.id.length === 0 ||
    record.source_sha256 !== sourceHash ||
    record.prediction_sha256 !== response.model.prediction_sha256 ||
    !SHA256.test(record.word_prediction_sha256) ||
    !SHA256.test(record.neural_features_sha256) ||
    !SHA256.test(record.style_sha256) ||
    record.tribe_source_revision !== response.model.source_revision ||
    record.tribe_checkpoint_revision !== response.model.checkpoint_revision ||
    record.summary_version !== "tribe-spatial-dct-0.2.0" ||
    record.policy_version !== response.policy_version ||
    record.experimental_label !== "experimental predicted neural typography"
  ) {
    throw new Error("provenance is incomplete or inconsistent");
  }
  if (record.neural_summary.length !== 7 || !record.neural_summary.every(Number.isFinite)) {
    throw new Error("provenance neural summary is invalid");
  }
  if (
    CALIBRATORS.some((name) => {
      const calibrator = record.calibrators[name];
      return (
        calibrator === undefined ||
        calibrator.training_tier !== "real-target-text-baseline" ||
        calibrator.tribe_enhanced !== false ||
        typeof calibrator.artifact_sha256 !== "string" ||
        !SHA256.test(calibrator.artifact_sha256)
      );
    })
  ) {
    throw new Error("provenance calibrator evidence is incomplete");
  }
}

function applyTextStyle(
  element: HTMLSpanElement,
  style: NeuralStyle,
  reducedMotion: boolean,
): void {
  element.style.fontFamily = style.font_family;
  element.style.color = `oklch(${style.oklch[0]} ${style.oklch[1]} ${style.oklch[2]})`;
  element.style.fontWeight = String(style.font_weight);
  element.style.fontStretch = `${style.font_width}%`;
  element.style.fontStyle =
    style.font_slant === 0 ? "normal" : `oblique ${Math.abs(style.font_slant)}deg`;
  element.style.display = "inline";
  element.style.fontSize = `${style.scale}em`;
  element.style.fontVariationSettings = `"wght" ${style.font_weight}, "wdth" ${style.font_width}, "slnt" ${Math.max(-10, style.font_slant)}`;
  element.style.position = "relative";
  element.style.top = `${style.baseline_em}em`;
  element.style.letterSpacing = `${style.letter_spacing_em}em`;
  element.style.wordSpacing = `${style.word_spacing_em}em`;
  element.style.setProperty("--neural-baseline", `${style.baseline_em}em`);
  if (!reducedMotion && style.motion.kind !== "none" && style.motion.amplitude > 0) {
    element.style.setProperty("--neural-motion", `${style.motion.amplitude}em`);
    element.style.animationName = "neural-pulse";
    element.style.animationDuration = `${style.motion.period_ms}ms`;
    element.style.animationTimingFunction = "ease-in-out";
    element.style.animationIterationCount = "infinite";
  }
}
