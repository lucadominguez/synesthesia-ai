import { requestAnalysis } from "./analyze";
import {
  renderAnalysis,
  type AnalysisResponse,
} from "./renderer";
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
}

export function mountApp(options: MountOptions = {}): void {
  const form = required<HTMLFormElement>("#analysis-form");
  const textarea = required<HTMLTextAreaElement>("#source");
  const button = required<HTMLButtonElement>("#analyze");
  const status = required<HTMLElement>("#status");
  const reader = required<HTMLElement>("#reader");
  const provenance = required<HTMLDetailsElement>("#provenance");
  const provenanceText = required<HTMLElement>("#provenance pre");
  const request = options.request ?? requestAnalysis;
  const render = options.render ?? renderAnalysis;
  const reducedMotion =
    options.reducedMotion ??
    (() => globalThis.matchMedia("(prefers-reduced-motion: reduce)").matches);

  textarea.addEventListener("input", () => {
    reader.textContent = textarea.value;
    provenance.hidden = true;
    status.textContent = "";
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const source = textarea.value;
    if (!source.trim()) {
      status.textContent = "Paste a short passage first.";
      textarea.focus();
      return;
    }
    void analyzeSource(source);
  });

  async function analyzeSource(source: string): Promise<void> {
    button.disabled = true;
    textarea.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.textContent = "Running real neural inference. CPU mode may take time.";
    reader.textContent = source;
    provenance.hidden = true;
    try {
      const response = await request(source, false);
      await render(reader, source, response, reducedMotion());
      provenanceText.textContent = JSON.stringify(
        {
          model: response.model,
          device: response.device,
          policy_version: response.policy_version,
          source_sha256: response.source_sha256,
          styled_spans: response.spans.length,
        },
        null,
        2,
      );
      provenance.hidden = false;
      status.textContent = "Neural typography applied.";
      reader.focus();
    } catch (error) {
      reader.textContent = source;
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
