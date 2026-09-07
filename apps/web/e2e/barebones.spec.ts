import { canonicalJson } from "../src/renderer";

import { createHash } from "node:crypto";

import { expect, test, type Page } from "@playwright/test";

const SOURCE = "Alpha beta.";
const hash = (value: string): string =>
  `sha256:${createHash("sha256").update(value).digest("hex")}`;
const fixedHash = (digit: string): string => `sha256:${digit.repeat(64)}`;

function response(source: string): object {
  const calibrators = Object.fromEntries(
    ["attention", "processing", "surprisal", "salience"].map((name, index) => [
      name,
      {
        version: "reading-text-baselines-0.1.0",
        artifact_sha256: fixedHash(String(index + 1)),
        training_tier: "real-target-text-baseline",
        tribe_enhanced: false,
        value: 0.5,
        uncertainty: 0.2,
      },
    ]),
  );
  const style = {
    font_family: "Roboto Flex Variable",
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
  const words = Array.from(source.matchAll(/\p{L}[\p{L}\p{M}]*/gu)).map((match, index) => ({
    id: `p${index+1}`, text: match[0],
    start: Array.from(source.slice(0,match.index)).length,
    end: Array.from(source.slice(0,match.index!+match[0].length)).length,
  }));
  const predictionHash = fixedHash("a");
  const result = {
    source_sha256: hash(source),
    model: {
      mode: "real",
      source_revision: "af58661791a351a448a489042a28f6c37e1c14b7",
      checkpoint_revision: "hf:f894e783020944dcd96e5568550afe2aa9743f9f",
      prediction_sha256: predictionHash,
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
    spans: words.map((word) => ({
      start: word.start,
      end: word.end,
      text: word.text,
      style,
      confidence: 0.8,
      provenance_id: word.id,
    })),
    provenance: words.map((word, index) => ({
      ...word,
      source_sha256: hash(source),
      prediction_sha256: predictionHash,
      word_prediction_sha256: fixedHash(index ? "b" : "c"),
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
      neural_features_sha256: fixedHash("d"),
      calibrators,
      policy_version: "tribe-spatial-typography-0.2.0",
      style_sha256: fixedHash(index ? "e" : "f"),
      experimental_label: "experimental predicted neural typography",
    })),
  };
  for (const [index, record] of result.provenance.entries()) {
    record.style_sha256 = hash(canonicalJson(style));
    const {id: _id, ...lineage} = record;
    record.id = hash(canonicalJson(lineage));
    result.spans[index]!.provenance_id = record.id;
  }
  return result;
}

async function interceptSuccess(page: Page): Promise<void> {
  await page.route("**/v1/analyze", async (route) => {
    const request = route.request().postDataJSON() as { text: string };
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(response(request.text)),
    });
  });
}

test('optional sound and motion stop on original and reduced motion', async ({page}) => {
  await interceptSuccess(page);
  await page.goto('/');
  await page.locator('#source').fill(SOURCE);
  await page.locator('#analyze').click();
  await expect(page.locator('#sensory-controls')).toBeVisible();
  await expect(page.locator('[data-sound]')).toHaveAttribute('aria-pressed', 'false');
  await page.locator('[data-motion]').click();
  await expect(page.locator('[data-motion]')).toHaveAttribute('aria-pressed', 'true');
  expect(await page.locator('#reader').evaluate(e => e.getAnimations({subtree:true}).length)).toBeGreaterThan(0);
  await page.locator('[data-sound]').click();
  await expect(page.locator('#sensory-controls')).toHaveAttribute('data-audio-state', 'playing');
  await page.locator('#compare').click();
  await expect(page.locator('[data-sound]')).toHaveAttribute('aria-pressed', 'false');
  expect(await page.locator('#reader').evaluate(e => e.getAnimations({subtree:true}).length)).toBe(0);
  await page.locator('#compare').click();
  await page.emulateMedia({reducedMotion:'reduce'});
  await page.locator('[data-motion]').click();
  await expect(page.locator('[data-motion]')).toHaveAttribute('aria-pressed', 'false');
});

test("status rail shows elapsed responsive inference before completion", async ({
  page,
}, testInfo) => {
  let releaseAnalysis: () => void = () => {
    throw new Error("analysis gate was not initialized");
  };
  const analysisGate = new Promise<void>((resolve) => {
    releaseAnalysis = resolve;
  });
  await page.route("**/healthz", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ status: "ok" }),
    }),
  );
  await page.route("**/v1/analyze", async (route) => {
    const request = route.request().postDataJSON() as { text: string };
    await analysisGate;
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(response(request.text)),
    });
  });
  await page.goto("/");
  await page.locator("#source").fill(SOURCE);
  await page.getByRole("button", { name: "Analyze" }).click();

  const rail = page.locator("#inference-status");
  await expect(rail).toBeVisible();
  await expect(rail).toHaveAttribute("data-state", "running");
  await expect(page.locator("#inference-estimate")).toContainText("left");
  await expect(page.locator("#inference-estimate")).toContainText("allow up to");
  await expect(page.locator("#inference-progress")).not.toHaveAttribute("value");
  await expect(page.locator("#status")).toHaveText(
    "Server responsive - real TRIBE CPU inference running.",
    { timeout: 7_000 },
  );
  await expect(page.locator("#inference-elapsed")).not.toHaveText("00:00");
  await expect(page.locator("#source")).toBeDisabled();
  await page.screenshot({ path: testInfo.outputPath("running-status.png"), fullPage: true });

  releaseAnalysis();
  await expect(rail).toHaveAttribute("data-state", "complete");
  await expect(page.locator("#inference-progress")).toHaveAttribute("value", "1");
  await expect(page.locator("#reader")).toHaveText(SOURCE);
  await expect(page.locator("#status")).toHaveText("Neural typography applied.");
});

test("result stays visible when clicking text, with technical JSON below it", async ({page}) => {
  await interceptSuccess(page);
  await page.goto("/");
  await page.locator("#source").fill(SOURCE);
  await page.locator("#analyze").click();
  await expect(page.locator("#status")).toHaveText("Neural typography applied.");
  expect(await page.locator('#reader [data-neural-glyph]').count()).toBeGreaterThan(0);
  await page.locator('#reader [data-neural-glyph]').first().click();
  await expect(page.locator("#provenance")).not.toHaveAttribute("open");
  await expect(page.locator("#result-title")).toHaveText("Neural text");
  expect(await page.locator("#reader").evaluate(e => e.getBoundingClientRect().top < innerHeight)).toBe(true);
  expect(await page.evaluate(() => Boolean(document.querySelector('#reader')!.compareDocumentPosition(document.querySelector('#provenance')!) & Node.DOCUMENT_POSITION_FOLLOWING))).toBe(true);
  await page.locator("#compare").click();
  await expect(page.locator("#result-title")).toHaveText("Original text");
  expect(await page.locator('#reader [data-neural-glyph]').evaluateAll(es => new Set(es.map(e=>getComputedStyle(e).color)).size)).toBe(1);
  expect(await page.locator('#reader [data-neural-glyph]').evaluateAll(es => es.every(e=>getComputedStyle(e).fontVariationSettings==='normal'))).toBe(true);
  await page.locator("#compare").click();
  await expect(page.locator("#result-title")).toHaveText("Neural text");
});

test("display controls visibly change text without another analysis request", async ({page}) => {
  let calls = 0;
  page.on("request", r => {if (r.url().endsWith('/v1/analyze')) calls++;});
  await interceptSuccess(page);
  await page.goto('/');
  await page.locator('#source').fill(SOURCE);
  await page.locator('#analyze').click();
  await expect(page.locator('#reader')).toHaveAttribute('data-display-mode', 'continuous');
  await page.locator('#display-mode').selectOption('synaesthetic');
  await expect(page.locator('#reader')).toHaveAttribute('data-display-mode', 'synaesthetic');
  const weight = () => page.locator('#reader span').first().evaluate(e => Number(getComputedStyle(e).fontWeight));
  const vivid = await weight();
  await page.locator('#display-mode').selectOption('standard');
  await expect(page.locator('#reader')).toHaveAttribute('data-display-mode', 'standard');
  expect(await weight()).toBeLessThan(vivid);
  await page.locator('#compare').click();
  expect(await weight()).toBe(400);
  await page.locator('#compare').click();
  expect(await weight()).toBe(620);
  expect(calls).toBe(1);
  await page.locator('#editor summary').click();
  await page.locator('#source').fill('Different text');
  await expect(page.locator('#reader span')).toHaveCount(0);
  await expect(page.locator('#compare')).toBeDisabled();
});

test("both approved directions preserve text, copying, and original layout", async ({page}) => {
  let calls = 0;
  page.on('request', r => { if (r.url().endsWith('/v1/analyze')) calls++; });
  await interceptSuccess(page);
  await page.emulateMedia({reducedMotion:'reduce'});
  await page.goto('/');
  const source = "Café beta.  Gamma delta!\nNext paragraph 👩‍🔬.";
  await page.locator('#source').fill(source);
  await page.locator('#analyze').click();
  await expect(page.locator('#reader')).toHaveAttribute('data-display-mode','continuous');
  for (const mode of ['spatial','continuous','spatial']) {
    await page.locator('#display-mode').selectOption(mode);
    await expect(page.locator('#reader')).toHaveAttribute('data-display-mode',mode);
    expect(await page.locator('#reader').textContent()).toBe(source);
    if (mode === 'spatial') {
      await expect(page.locator('[data-neural-phrase]')).toHaveCount(3);
      expect(await page.locator('[data-neural-phrase]').first().evaluate(e=>getComputedStyle(e).display)).toBe('block');
    }
    const copied = await page.locator('#reader').evaluate(e => {
      const range = document.createRange(); range.selectNodeContents(e);
      const selection = getSelection()!; selection.removeAllRanges(); selection.addRange(range);
      const data = new DataTransfer();
      e.dispatchEvent(new ClipboardEvent('copy', {bubbles:true, cancelable:true, clipboardData:data}));
      selection.removeAllRanges(); return data.getData('text/plain');
    });
    expect(copied).toBe(source);
    expect(await page.locator('#reader [data-neural-span], #reader [data-neural-glyph]').evaluateAll(es=>es.every(e=>getComputedStyle(e).animationName==='none'))).toBe(true);
    await page.locator('#compare').click();
    expect(await page.locator('#reader [data-neural-phrase]').evaluateAll(es=>es.every(e=>getComputedStyle(e).display==='inline'))).toBe(true);
    expect(await page.locator('#reader [data-neural-span], #reader [data-neural-glyph]').evaluateAll(es=>es.every(e=>getComputedStyle(e).fontVariationSettings==='normal'))).toBe(true);
    await page.locator('#compare').click();
    for (const width of [320,768,1024,1440]) {
      await page.setViewportSize({width,height:1000});
      expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
    }
  }
  expect(calls).toBe(1);
});

test("unavailable serif font preserves original instead of claiming success", async ({page}) => {
  await interceptSuccess(page);
  await page.route('**/*fraunces*.woff2', route => route.abort());
  await page.goto('/');
  await page.locator('#source').fill(SOURCE);
  await page.locator('#analyze').click();
  await expect(page.locator('#status')).toContainText('font could not load');
  await expect(page.locator('#result-title')).toHaveText('Original text (not transformed)');
  expect(await page.locator('#reader').textContent()).toBe(SOURCE);
  await expect(page.locator('#reader [data-neural-span]')).toHaveCount(0);
  await expect(page.locator('#display-mode')).toBeDisabled();
});

test("long styled words wrap without horizontal overflow", async ({page}) => {
  await interceptSuccess(page);
  await page.setViewportSize({width:320,height:800});
  await page.goto("/");
  const source = "W".repeat(600);
  await page.locator("#source").fill(source);
  await page.locator("#analyze").click();
  await expect(page.locator("#status")).toHaveText("Neural typography applied.");
  await expect(page.locator("#reader")).toHaveText(source);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});


test("paste and render keeps exact text with no non-text reader content", async ({
  page,
}, testInfo) => {
  await interceptSuccess(page);
  await page.goto("/");
  await page.locator("#source").fill(SOURCE);
  await page.getByRole("button", { name: "Analyze" }).click();

  const reader = page.locator("#reader");
  await expect(reader).toHaveText(SOURCE);
  await expect(reader.locator("span[data-neural-span]")).toHaveCount(2);
  await expect(reader.locator("img, svg, canvas, aside, article")).toHaveCount(0);
  await expect(page.locator("#status")).toHaveText("Neural typography applied.");
  await expect(page.locator("#provenance")).toBeVisible();
  expect(await reader.textContent()).toBe(SOURCE);
  await page.screenshot({ path: testInfo.outputPath("styled.png"), fullPage: true });
});

test("blocked variable font reports an unrendered result rather than silent fallback", async ({page}) => {
  await page.route('**/*.woff2', r => r.abort());
  await interceptSuccess(page);
  await page.goto('/');
  await page.locator('#source').fill(SOURCE);
  await page.locator('#analyze').click();
  await expect(page.locator('#status')).toContainText('font');
  await expect(page.locator('#result-title')).toHaveText('Original text (not transformed)');
  await expect(page.locator('#reader')).toHaveText(SOURCE);
  await expect(page.locator('#reader span')).toHaveCount(0);
  await expect(page.locator('#compare')).toBeDisabled();
});

test("real inference failure leaves exact plain text", async ({ page }) => {
  await page.route("**/v1/analyze", (route) =>
    route.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({ detail: "HF_TOKEN is required" }),
    }),
  );
  await page.goto("/");
  await page.locator("#source").fill(SOURCE);
  await page.getByRole("button", { name: "Analyze" }).click();

  await expect(page.locator("#reader")).toHaveText(SOURCE);
  await expect(page.locator("#reader span")).toHaveCount(0);
  await expect(page.locator("#status")).toHaveText("HF_TOKEN is required");
});

test("reduced motion suppresses neural animation", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await interceptSuccess(page);
  await page.goto("/");
  await page.locator("#source").fill(SOURCE);
  await page.getByRole("button", { name: "Analyze" }).click();

  await expect(page.locator('#status')).toHaveText('Neural typography applied.');
  await expect(page.locator('#reader span[data-neural-span]')).toHaveCount(2);
  const names = await page
    .locator("#reader span[data-neural-span]")
    .evaluateAll((spans) => spans.map((span) => getComputedStyle(span).animationName));
  expect(names).toEqual(["none", "none"]);
});
