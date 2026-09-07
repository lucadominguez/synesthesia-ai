import { mountSensory } from './sensory';
import { showResultDetails } from "./results";
import { countWords, estimateAnalysis, readTimingSamples, rememberTiming } from "./analysis-eta";
import type { DisplayMode } from "./display-style";
import { requestAnalysis, requestHealth } from "./analyze";
import { createInferenceStatus, type InferenceStatusController } from "./inference-status";
import { renderAnalysis, type AnalysisResponse } from "./renderer";
import "@fontsource-variable/roboto-flex/full.css";
import "./styles.css";
import './research.css';
import "./typography-directions.css";

type RequestFunction = (text: string, motion: boolean) => Promise<AnalysisResponse>;
type RenderFunction = (reader: HTMLElement, source: string, response: AnalysisResponse, reducedMotion: boolean, displayMode?: DisplayMode) => Promise<void>;
interface MountOptions {
  request?: RequestFunction;
  render?: RenderFunction;
  reducedMotion?: () => boolean;
  statusController?: InferenceStatusController;
}

export function mountApp(options: MountOptions = {}): void {
  const form = required<HTMLFormElement>("#analysis-form");
  const textarea = required<HTMLTextAreaElement>("#source");
  const button = required<HTMLButtonElement>("#analyze");
  const status = required<HTMLElement>("#status");
  const reader = required<HTMLElement>("#reader");
  const provenance = required<HTMLDetailsElement>("#provenance");
  const compare = required<HTMLButtonElement>("#compare");
  const result = required<HTMLElement>("#result");
  const title = required<HTMLElement>("#result-title");
  const summary = required<HTMLElement>("#render-summary");
  const editor = required<HTMLDetailsElement>("#editor");
  const display = required<HTMLSelectElement>("#display-mode");
  const displayNote = required<HTMLElement>("#display-note");
  const sensoryControls = document.querySelector<HTMLElement>('#sensory-controls');
  const sensory = sensoryControls ? mountSensory(reader, sensoryControls) : undefined;
  const updateSensory = (response: AnalysisResponse): void => {
    sensory?.setAtoms(response.provenance.filter((_, i) => i % 5 === 0).map(p => ({signal: p.neural_summary[4] ?? 0})));
  };
  const updateDisplayNote = (): void => {
    displayNote.hidden = reader.classList.contains('plain-view') || display.value === 'standard';
    displayNote.textContent = display.value === 'continuous'
      ? "Serif softness, optical size and weight vary within words using the same neural output. Designed interpolation, not independently predicted letter responses. Switching modes does not rerun inference."
      : display.value === 'spatial'
      ? "Sentence blocks, size and stroke structure compose the same text and predictions. Sentence grouping is a layout rule, not a new neural signal. Switching modes does not rerun inference."
      : "Color, weight, width, slant, size and spacing visualize real neural and reading-model outputs. Within-word variation displays word-context channels, not independently predicted letter responses.";
  };
  let lastResult: {source: string; response: AnalysisResponse} | undefined;
  const request = options.request ?? requestAnalysis;
  const render = options.render ?? renderAnalysis;
  const reducedMotion = options.reducedMotion ?? (() => globalThis.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const inferenceStatus = options.statusController ?? createInferenceStatus({
    container: required<HTMLElement>("#inference-status"),
    stage: required<HTMLElement>("#inference-stage"),
    elapsed: required<HTMLTimeElement>("#inference-elapsed"),
    progress: required<HTMLProgressElement>("#inference-progress"),
    estimate: required<HTMLElement>("#inference-estimate"),
    liveStatus: status,
  }, { heartbeat: requestHealth });

  compare.addEventListener("click", () => {
    sensory?.stop();
    const plain = reader.classList.toggle("plain-view");
    if (sensoryControls) sensoryControls.hidden = plain;
    compare.textContent = plain ? "Show neural" : "Show original";
    compare.setAttribute("aria-pressed", String(plain));
    title.textContent = plain ? "Original text" : "Neural text";
    display.disabled = plain;
    updateDisplayNote();
  });
  const resetResult = (): void => {
    sensory?.setAtoms([]);
    reader.classList.remove("plain-view");
    reader.onclick = null;
    delete reader.dataset.displayMode;
    delete reader.dataset.displayVersion;
    delete reader.dataset.textureVersion;
    compare.disabled = true;
    compare.textContent = "Show original";
    compare.setAttribute("aria-pressed", "false");
    provenance.hidden = true;
    provenance.open = false;
    lastResult = undefined;
    display.disabled = true;
    displayNote.hidden = true;
    title.textContent = "Text preview";
    summary.textContent = "Original text stays readable while inference runs.";
  };
  textarea.addEventListener("input", () => {
    resetResult();
    reader.textContent = textarea.value;
    result.hidden = !textarea.value;
    inferenceStatus.reset();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (button.disabled) return;
    const source = textarea.value;
    if (!source.trim()) {
      status.textContent = "Paste a short passage first.";
      textarea.focus();
      return;
    }
    void analyzeSource(source);
  });
  async function analyzeSource(source: string): Promise<void> {
    resetResult();
    button.disabled = true;
    textarea.disabled = true;
    form.setAttribute("aria-busy", "true");
    const started = performance.now();
    inferenceStatus.start(estimateAnalysis(source, readTimingSamples()));
    reader.textContent = source;
    result.hidden = false;
    try {
      const response = await request(source, false);
      const elapsed = (performance.now() - started) / 1000;
      await render(reader, source, response, reducedMotion(), display.value as DisplayMode);
      lastResult = {source, response};
      updateSensory(response);
      const cache = (response as AnalysisResponse & {cache?:{hit:boolean}}).cache;
      if (cache?.hit === false) rememberTiming(countWords(source), elapsed);
      showResultDetails(provenance, reader, response);
      compare.disabled = false;
      display.disabled = false;
      updateDisplayNote();
      provenance.hidden = false;
      inferenceStatus.complete();
      status.textContent = "Neural typography applied.";
      title.textContent = "Neural text";
      summary.textContent = `${response.spans.length} words rendered. Switch between Continuous prose and Spatial typography, or compare with the original. One analysis powers every view.`;
      editor.open = false;
      result.scrollIntoView?.({block:"start", behavior:"instant"});
      reader.focus({preventScroll:true});
    } catch (error) {
      reader.textContent = source;
      editor.open = true;
      title.textContent = "Original text (not transformed)";
      summary.textContent = "Typography was not applied. Your original text is preserved; see the error above.";
      inferenceStatus.fail();
      status.textContent = error instanceof Error ? error.message : "Real neural inference failed.";
    } finally {
      button.disabled = false;
      textarea.disabled = false;
      form.removeAttribute("aria-busy");
    }
  }
  display.addEventListener("change", () => {
    sensory?.stop();
    const current = lastResult;
    if (!current) return;
    display.disabled = compare.disabled = button.disabled = textarea.disabled = true;
    void render(reader, current.source, current.response, reducedMotion(), display.value as DisplayMode)
      .then(() => {
        showResultDetails(provenance, reader, current.response);
        updateSensory(current.response);
        updateDisplayNote();
      }).catch((error: unknown) => {
        reader.textContent = current.source;
        delete reader.dataset.displayMode;
        lastResult = undefined;
        provenance.hidden = true;
        displayNote.hidden = true;
        title.textContent = "Original text (not transformed)";
        summary.textContent = "Typography was not applied. Your original text is preserved; see the error above.";
        status.textContent = error instanceof Error ? error.message : "Rendering failed.";
      }).finally(() => {
        display.disabled = compare.disabled = !lastResult;
        button.disabled = textarea.disabled = false;
      });
  });
}
function required<T extends Element>(selector: string): T {
  const value = document.querySelector<T>(selector);
  if (value === null) throw new Error(`required element is missing: ${selector}`);
  return value;
}
if (document.querySelector("#analysis-form") !== null) mountApp();
