import type { AnalysisResponse } from "./renderer";

/** All displayed values come from the already-validated response. */
export function showResultDetails(details: HTMLDetailsElement, reader: HTMLElement, response: AnalysisResponse): void {
  const summary = document.createElement("summary");
  summary.textContent = "Provenance and word inspector";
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
    pre.textContent = JSON.stringify({word: span?.text, style: span?.style, provenance: record, model: response.model}, null, 2);
    for (const element of reader.querySelectorAll<HTMLElement>("[data-neural-span]")) {
      element.dataset.inspected = String(element.dataset.provenanceId === select.value);
    }
  };
  select.addEventListener("change", update);
  // Replace the previous handler rather than accumulating stale response closures.
  reader.onclick = (event): void => {
    const target = event.target;
    if (!(target instanceof HTMLElement) || target.dataset.provenanceId === undefined) return;
    select.value = target.dataset.provenanceId;
    details.open = true;
    update();
  };
  details.replaceChildren(summary, explanation, label, select, pre);
  update();
}
