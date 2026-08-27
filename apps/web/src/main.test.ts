// @vitest-environment jsdom

import { beforeEach, describe, expect, it, vi } from "vitest";

import { mountApp } from "./main";
import type { AnalysisResponse } from "./renderer";

function markup(): void {
  document.body.innerHTML = `
    <form id="analysis-form">
      <label for="source">Paste text</label>
      <textarea id="source"></textarea>
      <button id="analyze" type="submit">Analyze</button>
    </form>
    <p id="status" role="status"></p>
    <main id="reader"></main>
    <details id="provenance"><summary>Provenance</summary><pre></pre></details>
  `;
}

function response(): AnalysisResponse {
  return {
    source_sha256: "sha256:" + "a".repeat(64),
    model: {
      mode: "real",
      source_revision: "source",
      checkpoint_revision: "checkpoint",
      prediction_sha256: "sha256:" + "b".repeat(64),
    },
    device: { requested: "cpu" },
    policy_version: "tribe-summary-typography-0.1.0",
    spans: [],
    provenance: [],
  };
}

describe("mountApp", () => {
  beforeEach(markup);

  it("mirrors plain text immediately and renders only after analysis", async () => {
    let resolvePending: (value: AnalysisResponse) => void = () => {
      throw new Error("pending response resolver was not initialized");
    };
    const pending = new Promise<AnalysisResponse>((resolve) => {
      resolvePending = resolve;
    });
    const request = vi.fn(() => pending);
    const render = vi.fn(async () => undefined);
    mountApp({ request, render, reducedMotion: () => true });
    const textarea = document.querySelector<HTMLTextAreaElement>("#source")!;
    const form = document.querySelector<HTMLFormElement>("#analysis-form")!;

    textarea.value = "Alpha beta";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
    expect(document.querySelector("#reader")?.textContent).toBe("Alpha beta");
    form.dispatchEvent(new SubmitEvent("submit", { bubbles: true, cancelable: true }));
    expect(document.querySelector("#status")?.textContent).toContain("real neural inference");
    expect(document.querySelector<HTMLButtonElement>("#analyze")?.disabled).toBe(true);

    resolvePending(response());
    await pending;
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(request).toHaveBeenCalledWith("Alpha beta", false);
    expect(render).toHaveBeenCalledWith(
      document.querySelector("#reader"),
      "Alpha beta",
      expect.any(Object),
      true,
    );
    expect(document.querySelector("#status")?.textContent).toBe("Neural typography applied.");
  });

  it("keeps plain source text when analysis fails", async () => {
    mountApp({
      request: async () => {
        throw new Error("HF_TOKEN is required");
      },
      render: async () => undefined,
      reducedMotion: () => false,
    });
    const textarea = document.querySelector<HTMLTextAreaElement>("#source")!;
    textarea.value = "Alpha";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));

    document
      .querySelector<HTMLFormElement>("#analysis-form")!
      .dispatchEvent(new SubmitEvent("submit", { bubbles: true, cancelable: true }));
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(document.querySelector("#reader")?.textContent).toBe("Alpha");
    expect(document.querySelector("#status")?.textContent).toBe(
      "HF_TOKEN is required",
    );
    expect(document.querySelector<HTMLButtonElement>("#analyze")?.disabled).toBe(false);
  });
});
