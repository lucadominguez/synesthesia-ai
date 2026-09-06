// @vitest-environment jsdom

import { beforeEach, describe, expect, it, vi } from "vitest";

import { mountApp } from "./main";
import type { InferenceStatusController } from "./inference-status";
import type { AnalysisResponse } from "./renderer";

function markup(): void {
  document.body.innerHTML = `
    <form id="analysis-form">
      <label for="source">Paste text</label>
      <textarea id="source"></textarea>
      <button id="compare" type="button" disabled>Show original</button>
      <button id="analyze" type="submit">Analyze</button>
    </form>
    <section id="inference-status" hidden>
      <span id="inference-stage"></span>
      <time id="inference-elapsed">00:00</time>
      <progress id="inference-progress" max="1"></progress>
    </section>
    <p id="status" role="status"></p>
    <main id="reader"></main>
    <details id="provenance"><summary>Provenance</summary><pre></pre></details>
  `;
}

function statusController(): InferenceStatusController {
  return {
    start: vi.fn(() => {
      document.querySelector("#status")!.textContent =
        "Running real neural inference. CPU mode may take time.";
    }),
    complete: vi.fn(),
    fail: vi.fn(),
    reset: vi.fn(() => {
      document.querySelector("#status")!.textContent = "";
    }),
  };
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
    const inferenceStatus = statusController();
    mountApp({
      request,
      render,
      reducedMotion: () => true,
      statusController: inferenceStatus,
    });
    const textarea = document.querySelector<HTMLTextAreaElement>("#source")!;
    const form = document.querySelector<HTMLFormElement>("#analysis-form")!;

    textarea.value = "Alpha beta";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
    expect(document.querySelector("#reader")?.textContent).toBe("Alpha beta");
    expect(inferenceStatus.reset).toHaveBeenCalledTimes(1);
    form.dispatchEvent(new SubmitEvent("submit", { bubbles: true, cancelable: true }));
    expect(inferenceStatus.start).toHaveBeenCalledTimes(1);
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
    expect(inferenceStatus.complete).toHaveBeenCalledTimes(1);
    expect(inferenceStatus.fail).not.toHaveBeenCalled();
  });

  it("compares with the original without rerunning inference", async () => {
    const request = vi.fn(async () => response());
    mountApp({request, render: async () => undefined, reducedMotion: () => true, statusController: statusController()});
    const textarea = document.querySelector<HTMLTextAreaElement>("#source")!;
    textarea.value = "Alpha beta";
    document.querySelector("form")!.dispatchEvent(new SubmitEvent("submit", {bubbles:true,cancelable:true}));
    await new Promise(resolve => setTimeout(resolve, 0));
    const compare = document.querySelector<HTMLButtonElement>("#compare")!;
    compare.click();
    expect(document.querySelector("#reader")?.classList.contains("plain-view")).toBe(true);
    compare.click();
    expect(document.querySelector("#reader")?.classList.contains("plain-view")).toBe(false);
    expect(request).toHaveBeenCalledTimes(1);
  });

  it("keeps plain source text when analysis fails", async () => {
    const inferenceStatus = statusController();
    mountApp({
      request: async () => {
        throw new Error("HF_TOKEN is required");
      },
      render: async () => undefined,
      reducedMotion: () => false,
      statusController: inferenceStatus,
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
    expect(inferenceStatus.start).toHaveBeenCalledTimes(1);
    expect(inferenceStatus.fail).toHaveBeenCalledTimes(1);
    expect(inferenceStatus.complete).not.toHaveBeenCalled();
  });
});
