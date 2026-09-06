// @vitest-environment jsdom

import { beforeEach, describe, expect, it } from "vitest";

import {
  canonicalJson,
  renderAnalysis,
  sha256Text,
  type AnalysisResponse,
  type NeuralStyle,
} from "./renderer";

const SOURCE = "Cafe\u0301 beta.";
const HASH = (digit: string): string => `sha256:${digit.repeat(64)}`;

const STYLE: NeuralStyle = {
  font_family: "ui-serif",
  oklch: [0.35, 0.08, 210],
  font_weight: 620,
  font_width: 108,
  font_slant: -4,
  scale: 1.06,
  letter_spacing_em: 0.03,
  word_spacing_em: 0.05,
  baseline_em: 0.01,
  motion: { kind: "pulse", amplitude: 0.08, period_ms: 2400 },
};

async function payload(): Promise<AnalysisResponse> {
  const sourceHash = await sha256Text(SOURCE);
  const calibrators = Object.fromEntries(
    ["attention", "processing", "surprisal", "salience"].map((name, index) => [
      name,
      {
        version: "reading-text-baselines-0.1.0",
        artifact_sha256: HASH(String(index + 1)),
        training_tier: "real-target-text-baseline",
        tribe_enhanced: false,
        value: 0.5,
        uncertainty: 0.2,
      },
    ]),
  );
  const provenance = [
    { id: "p1", start: 0, end: 5, text: "Cafe\u0301" },
    { id: "p2", start: 6, end: 10, text: "beta" },
  ].map((record, index) => ({
    ...record,
    source_sha256: sourceHash,
    prediction_sha256: HASH("a"),
    word_prediction_sha256: HASH(index ? "b" : "c"),
    tribe_source_revision: "af58661791a351a448a489042a28f6c37e1c14b7",
    tribe_checkpoint_revision: "hf:f894e783020944dcd96e5568550afe2aa9743f9f",
    device: {
      requested: "cpu",
      cuda_available: false,
      name: "cpu",
      total_vram_bytes: 0,
    },
    event_index: index,
    segment_index: index,
    alignment_flag: "matched_event",
    alignment_confidence: 1,
    summary_version: "tribe-spatial-dct-0.2.0",
    neural_summary: [0, 1, 2, 3, 4, 5, 6],
    neural_features_sha256: HASH("d"),
    calibrators,
    policy_version: "tribe-spatial-typography-0.2.0",
    style_sha256: HASH(index ? "e" : "f"),
    experimental_label: "experimental predicted neural typography",
  }));
  for (const record of provenance) {
    record.style_sha256 = await sha256Text(canonicalJson(STYLE));
    const {id: _id, ...lineage} = record;
    record.id = await sha256Text(canonicalJson(lineage));
  }
  return {
    source_sha256: sourceHash,
    model: {
      mode: "real",
      source_revision: "af58661791a351a448a489042a28f6c37e1c14b7",
      checkpoint_revision: "hf:f894e783020944dcd96e5568550afe2aa9743f9f",
      prediction_sha256: HASH("a"),
    },
    device: {
      requested: "cpu",
      name: "cpu",
      cuda_available: false,
      total_vram_bytes: 0,
      route_reason: "cuda_unavailable",
      minimum_cuda_vram_bytes: 40_000_000_000,
    },
    policy_version: "tribe-spatial-typography-0.2.0",
    spans: [
      {
        start: 0,
        end: 5,
        text: "Cafe\u0301",
        style: STYLE,
        confidence: 0.8,
        provenance_id: provenance[0]!.id,
      },
      {
        start: 6,
        end: 10,
        text: "beta",
        style: STYLE,
        confidence: 0.8,
        provenance_id: provenance[1]!.id,
      },
    ],
    provenance,
  };
}

describe("renderAnalysis", () => {
  let reader: HTMLElement;

  beforeEach(() => {
    document.body.replaceChildren();
    reader = document.createElement("main");
    reader.id = "reader";
    reader.textContent = SOURCE;
    document.body.append(reader);
  });

  it("renders styled exact slices while keeping reader text identical", async () => {
    await renderAnalysis(reader, SOURCE, await payload(), false);

    expect(reader.textContent).toBe(SOURCE);
    expect(reader.querySelectorAll("span[data-neural-span]")).toHaveLength(2);
    expect(reader.querySelector("img, svg, canvas, aside, article")).toBeNull();
    expect(reader.querySelector("[data-provenance-id]")?.textContent).toBe("Cafe\u0301");
    expect(reader.querySelector("span")?.style.color).toContain("oklch");
  });

  it("renders neural channels without splitting grapheme clusters or changing provenance", async () => {
    const response=await payload();
    const before=JSON.stringify(response);
    await renderAnalysis(reader,SOURCE,response,true,"synaesthetic");
    expect(reader.textContent).toBe(SOURCE);
    const glyphs=reader.querySelectorAll<HTMLElement>('[data-neural-glyph]');
    expect(glyphs).toHaveLength(8);
    expect(glyphs[3]!.textContent).toBe('e\u0301');
    expect(new Set([...glyphs].map(g=>g.style.fontVariationSettings)).size).toBeGreaterThan(1);
    expect(JSON.stringify(response)).toBe(before);
    expect(reader.dataset.textureVersion).toBe('neural-channel-glyphs-1.1.0');
    await renderAnalysis(reader,SOURCE,response,true,'standard');
    expect(reader.querySelectorAll('[data-neural-glyph]')).toHaveLength(0);
    expect(reader.textContent).toBe(SOURCE);
  });

  it("renders continuous prose with sculpted serif glyphs and unchanged model lineage", async () => {
    const response = await payload();
    const before = JSON.stringify(response);
    await renderAnalysis(reader, SOURCE, response, true, "continuous");
    expect(reader.textContent).toBe(SOURCE);
    const words = [...reader.querySelectorAll<HTMLElement>('[data-neural-span]')];
    const glyphs = [...reader.querySelectorAll<HTMLElement>('[data-neural-glyph]')];
    expect(words).toHaveLength(2);
    expect(words[0]!.style.fontFamily).toContain('Fraunces');
    expect(glyphs).toHaveLength(8);
    expect(glyphs[3]!.textContent).toBe('e\u0301');
    expect(glyphs.every(g => g.style.fontVariationSettings.includes('"SOFT"'))).toBe(true);
    expect(new Set(glyphs.map(g => g.style.fontVariationSettings)).size).toBeGreaterThan(1);
    expect(words[1]!.style.marginInlineEnd).toBe('0em'); // No gap before punctuation.
    expect(reader.dataset.displayVersion).toBe('neural-type-directions-1.0.0');
    expect(JSON.stringify(response)).toBe(before);
  });

  it("composes spatial typography from the same validated response", async () => {
    const response = await payload();
    const before = JSON.stringify(response);
    await renderAnalysis(reader, SOURCE, response, true, "spatial");
    expect(reader.textContent).toBe(SOURCE);
    expect(reader.querySelectorAll('[data-neural-phrase]')).toHaveLength(1);
    expect(reader.querySelectorAll('[data-neural-glyph]')).toHaveLength(0);
    const words = [...reader.querySelectorAll<HTMLElement>('[data-neural-span]')];
    expect(words).toHaveLength(2);
    expect(words.every(w => w.style.fontVariationSettings.includes('"GRAD"'))).toBe(true);
    expect(words.every(w => w.style.fontSize.endsWith('px'))).toBe(true);
    expect(words[1]!.style.marginInlineEnd).toBe('0em');
    expect(JSON.stringify(response)).toBe(before);
    await renderAnalysis(reader, SOURCE, response, true, "continuous");
    expect(reader.querySelectorAll('[data-neural-phrase]')).toHaveLength(0);
    expect(reader.textContent).toBe(SOURCE);
  });

  it("fails open if the continuous serif font cannot load", async () => {
    const previous = Object.getOwnPropertyDescriptor(document, 'fonts');
    Object.defineProperty(document, 'fonts', {configurable: true, value: {load: async () => []}});
    try {
      await expect(renderAnalysis(reader, SOURCE, await payload(), true, 'continuous')).rejects.toThrow('font');
      expect(reader.textContent).toBe(SOURCE);
      expect(reader.childElementCount).toBe(0);
    } finally {
      if (previous) Object.defineProperty(document, 'fonts', previous);
      else Reflect.deleteProperty(document, 'fonts');
    }
  });

  it("copies spatial text from source nodes without layout line breaks", async () => {
    await renderAnalysis(reader, SOURCE, await payload(), true, 'spatial');
    const range = document.createRange();
    range.selectNodeContents(reader);
    const selection = window.getSelection()!;
    selection.removeAllRanges();
    selection.addRange(range);
    let copied = '';
    const event = new Event('copy', {bubbles: true, cancelable: true});
    Object.defineProperty(event, 'clipboardData', {value: {setData: (_type: string, text: string) => { copied = text; }}});
    reader.dispatchEvent(event);
    expect(copied).toBe(SOURCE);
    expect(event.defaultPrevented).toBe(true);
    selection.removeAllRanges();
  });

  it("rejects altered styles even when the old provenance hashes look valid", async () => {
    const response = await payload();
    response.spans[0] = {...response.spans[0], style: {...response.spans[0].style, font_weight: 333}};
    await expect(renderAnalysis(reader, SOURCE, response, false)).rejects.toThrow("style checksum");
    expect(reader.childElementCount).toBe(0);
  });

  it("renders font axes with layout-aware size instead of transform scale", async () => {
    await renderAnalysis(reader, SOURCE, await payload(), false);
    const span = reader.querySelector("span")!;
    expect(span.style.fontSize).toBe("1.06em");
    expect(span.style.fontVariationSettings).toContain('"wdth" 108');
    expect(span.style.transform).not.toContain("scale");
    expect(span.style.display).toBe("inline");
  });

  it("rejects an empty style result instead of claiming text was transformed", async () => {
    const response = await payload();
    const reader = document.createElement("main");
    reader.textContent = SOURCE;
    await expect(renderAnalysis(reader, SOURCE, {...response, spans:[], provenance:[]}, false)).rejects.toThrow("no styled words");
    expect(reader.textContent).toBe(SOURCE);
  });

  it("rejects fixture mode before mutating plain text", async () => {
    const response = await payload();
    response.model.mode = "fixture";

    await expect(renderAnalysis(reader, SOURCE, response, false)).rejects.toThrow(
      "real neural inference",
    );
    expect(reader.childElementCount).toBe(0);
    expect(reader.textContent).toBe(SOURCE);
  });

  it("rejects missing provenance and a grapheme-splitting span", async () => {
    const missing = await payload();
    missing.provenance = missing.provenance.slice(1);
    await expect(renderAnalysis(reader, SOURCE, missing, false)).rejects.toThrow(
      "provenance",
    );

    const split = await payload();
    split.spans[0] = { ...split.spans[0], end: 4, text: "Cafe" };
    split.provenance[0] = { ...split.provenance[0], end: 4, text: "Cafe" };
    const {id: _id, ...lineage} = split.provenance[0]!;
    split.provenance[0]!.id = await sha256Text(canonicalJson(lineage));
    split.spans[0]!.provenance_id = split.provenance[0]!.id;
    await expect(renderAnalysis(reader, SOURCE, split, false)).rejects.toThrow(
      "grapheme",
    );
    expect(reader.textContent).toBe(SOURCE);
  });

  it("reduced motion suppresses neural animation", async () => {
    await renderAnalysis(reader, SOURCE, await payload(), true);

    for (const span of reader.querySelectorAll<HTMLElement>("span[data-neural-span]")) {
      expect(span.style.animationName).toBe("");
    }
  });
});

describe("sha256Text", () => {
  it("hashes identically when Web Crypto is unavailable on tailnet HTTP", async () => {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, "crypto");
    Object.defineProperty(globalThis, "crypto", {
      value: {},
      configurable: true,
    });
    try {
      await expect(sha256Text("abc")).resolves.toBe(
        "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
      );
    } finally {
      if (descriptor !== undefined) {
        Object.defineProperty(globalThis, "crypto", descriptor);
      }
    }
  });
});
