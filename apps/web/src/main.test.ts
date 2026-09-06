// @vitest-environment jsdom
/// <reference types="vite/client" />

import { beforeEach, describe, expect, it, vi } from "vitest";
import html from "../index.html?raw";

import { mountApp } from "./main";
import type { InferenceStatusController } from "./inference-status";
import type { AnalysisResponse } from "./renderer";

function markup(): void {

  document.body.innerHTML = html.split("<body>")[1]!.split("</body>")[0]!;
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
      "continuous",
    );
    expect(document.querySelector("#status")?.textContent).toBe("Neural typography applied.");
    expect(inferenceStatus.complete).toHaveBeenCalledTimes(1);
    expect(inferenceStatus.fail).not.toHaveBeenCalled();
  });

  it("offers both directions and switches using one analysis", async () => {
    const result = response();
    const request = vi.fn(async () => result);
    const render = vi.fn(async () => undefined);
    mountApp({request, render, reducedMotion: () => true, statusController: statusController()});
    const display = document.querySelector<HTMLSelectElement>('#display-mode')!;
    expect(display.value).toBe('continuous');
    expect([...display.options].map(o => o.textContent)).toEqual(expect.arrayContaining(['Continuous prose', 'Spatial typography']));
    const textarea = document.querySelector<HTMLTextAreaElement>('#source')!;
    textarea.value = 'Alpha beta';
    document.querySelector('form')!.dispatchEvent(new SubmitEvent('submit', {bubbles: true, cancelable: true}));
    await vi.waitFor(() => expect(display.disabled).toBe(false));
    for (const mode of ['spatial', 'continuous']) {
      display.value = mode;
      display.dispatchEvent(new Event('change', {bubbles: true}));
      await vi.waitFor(() => expect(display.disabled).toBe(false));
      expect(render).toHaveBeenLastCalledWith(document.querySelector('#reader'), 'Alpha beta', result, true, mode);
      expect(document.querySelector('#display-note')!.textContent).toContain(mode === 'continuous' ? 'Serif' : 'Sentence');
    }
    expect(request).toHaveBeenCalledTimes(1);
  });

  it("does not claim rendered typography after a mode switch fails", async () => {
    const render = vi.fn().mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error('Neural font could not load.'));
    mountApp({request: async () => response(), render, reducedMotion: () => true, statusController: statusController()});
    document.querySelector<HTMLTextAreaElement>('#source')!.value = 'Alpha beta';
    document.querySelector('form')!.dispatchEvent(new SubmitEvent('submit', {bubbles:true,cancelable:true}));
    const display = document.querySelector<HTMLSelectElement>('#display-mode')!;
    await vi.waitFor(() => expect(display.disabled).toBe(false));
    display.value = 'spatial'; display.dispatchEvent(new Event('change'));
    await vi.waitFor(() => expect(document.querySelector('#status')!.textContent).toContain('font could not load'));
    expect(document.querySelector('#reader')!.textContent).toBe('Alpha beta');
    expect(document.querySelector('#render-summary')!.textContent).toContain('Typography was not applied');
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
