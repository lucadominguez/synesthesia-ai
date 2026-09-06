import type { AnalysisResponse } from "./renderer";

/** All displayed values come from the already-validated response. */
export function showResultDetails(details: HTMLDetailsElement, reader: HTMLElement, response: AnalysisResponse): void {
  const summary = document.createElement("summary");
  summary.textContent = "Technical details / JSON (optional)";
  const explanation = document.createElement("p");
  explanation.textContent = `${response.spans.length} words · ${response.device.name} · ${response.policy_version}. Fixed one-second-per-word text stimulus, not measured reading time. The colors are an experimental spatial projection, not decoded color perception.`;
  const label = document.createElement("label");
  label.htmlFor = "inspect-word";
  label.textContent = "Inspect a word";
  const select = document.createElement("select");
  select.id = "inspect-word";
  for (const [index, span] of response.spans.entries()) {
    const option = document.createElement("option");
    option.value = span.provenance_id;
    option.textContent = `${index + 1}. ${span.text}`;
    select.append(option);
  }
  const pre = document.createElement("pre");
  pre.tabIndex = 0;
  pre.setAttribute("aria-label", "Selected word provenance");
  const update = (): void => {
    const record = response.provenance.find(item => item.id === select.value);
    const span = response.spans.find(item => item.provenance_id === select.value);
    const word=[...reader.querySelectorAll<HTMLElement>('[data-neural-span]')].find(e=>e.dataset.provenanceId===select.value);
    const glyphs=[...(word?.querySelectorAll<HTMLElement>('[data-neural-glyph]')??[])].map(e=>({text:e.textContent,...(e.dataset.neuralChannel === undefined ? {signal_position:Number(e.dataset.neuralPosition)} : {channel:Number(e.dataset.neuralChannel)}),applied_css:e.style.cssText}));
    pre.textContent = JSON.stringify({word: span?.text, base_policy_style: span?.style, display: {mode:reader.dataset.displayMode, version:reader.dataset.displayVersion, texture:reader.dataset.textureVersion, applied_word_css:word?.style.cssText, glyphs, note:"Designed visualization of word-context channels, not independently measured letter responses"}, provenance: record, model: response.model}, null, 2);
    for (const element of reader.querySelectorAll<HTMLElement>("[data-neural-span]")) {
      element.dataset.inspected = String(element.dataset.provenanceId === select.value);
    }
  };
  select.addEventListener("change", update);
  // Replace the previous handler rather than accumulating stale response closures.
  reader.onclick = (event): void => {
    if (!(event.target instanceof HTMLElement)) return;
    const target = event.target.closest<HTMLElement>("[data-provenance-id]");
    if (!target || target.dataset.provenanceId === undefined) return;
    select.value = target.dataset.provenanceId;
    update();
  };
  details.replaceChildren(summary, explanation, label, select, pre);
  details.open = false;
  update();
}
