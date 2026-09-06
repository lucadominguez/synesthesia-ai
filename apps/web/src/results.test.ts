// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { showResultDetails } from "./results";
import type {AnalysisResponse} from "./renderer";

describe("inspectable provenance", () => {
  it("shows the actual selected word's vector and policy, not only run metadata", () => {
    const details = document.createElement("details");
    const reader = document.createElement("main");
    const response = {model: {input_protocol: "text-only-1s-word-1.0.0"}, policy_version:"test-policy", device:{name:"cpu"}, spans:[{text:"Alpha", provenance_id:"one", style:{font_weight:500}},{text:"beta", provenance_id:"two", style:{font_weight:650}}], provenance:[{id:"one", text:"Alpha", neural_summary:[0.1]}, {id:"two", text:"beta", neural_summary:[0.9]}]} as unknown as AnalysisResponse;
    showResultDetails(details, reader, response);
    const select = details.querySelector("select")!;
    expect(select.options.length).toBe(2);
    select.value = "two";
    select.dispatchEvent(new Event("change"));
    expect(details.querySelector("pre")?.textContent).toContain('"beta"');
    expect(details.querySelector("pre")?.textContent).toContain("650");
    expect(details.querySelector("pre")?.textContent).toContain("0.9");
  });
});
