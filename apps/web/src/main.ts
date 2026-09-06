import { showResultDetails } from "./results";
import { requestAnalysis, requestHealth } from "./analyze";
import {
  createInferenceStatus,
  type InferenceStatusController,
} from "./inference-status";
import {
  renderAnalysis,
  type AnalysisResponse,
} from "./renderer";
import "@fontsource-variable/roboto-flex/full.css";
import "./styles.css";

type RequestFunction = (
  text: string,
  motion: boolean,
) => Promise<AnalysisResponse>;
type RenderFunction = (
  reader: HTMLElement,
  source: string,
  response: AnalysisResponse,
  reducedMotion: boolean,
) => Promise<void>;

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
  compare.addEventListener("click", () => {
    const plain = reader.classList.toggle("plain-view");
    compare.textContent = plain ? "Show neural" : "Show original";
    compare.setAttribute("aria-pressed", String(plain));
  });
  const resetResult = (): void => {
    reader.classList.remove("plain-view");
    reader.onclick = null;
    compare.disabled = true;
    compare.textContent = "Show original";
    compare.setAttribute("aria-pressed", "false");
    provenance.hidden = true;
  };
  const request = options.request ?? requestAnalysis;
  const render = options.render ?? renderAnalysis;
  const reducedMotion =
    options.reducedMotion ??
    (() => globalThis.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const inferenceStatus =
    options.statusController ??
    createInferenceStatus(
      {
        container: required<HTMLElement>("#inference-status"),
        stage: required<HTMLElement>("#inference-stage"),
        elapsed: required<HTMLTimeElement>("#inference-elapsed"),
        progress: required<HTMLProgressElement>("#inference-progress"),
        liveStatus: status,
      },
      { heartbeat: requestHealth },
    );

  textarea.addEventListener("input", () => {
    resetResult();
    reader.textContent = textarea.value;
    provenance.hidden = true;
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
    inferenceStatus.start();
    reader.textContent = source;
    provenance.hidden = true;
    try {
      const response = await request(source, false);
      await render(reader, source, response, reducedMotion());
      showResultDetails(provenance, reader, response);
      compare.disabled = false;
      provenance.hidden = false;
      inferenceStatus.complete();
      status.textContent = "Neural typography applied.";
      reader.focus();
    } catch (error) {
      reader.textContent = source;
      inferenceStatus.fail();
      status.textContent =
        error instanceof Error ? error.message : "Real neural inference failed.";
    } finally {
      button.disabled = false;
      textarea.disabled = false;
      form.removeAttribute("aria-busy");
    }
  }
}

function required<T extends Element>(selector: string): T {
  const value = document.querySelector<T>(selector);
  if (value === null) {
    throw new Error(`required element is missing: ${selector}`);
  }
  return value;
}

if (document.querySelector("#analysis-form") !== null) {
  mountApp();
}
