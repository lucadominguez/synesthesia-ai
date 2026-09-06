// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  createInferenceStatus,
  type InferenceStatusElements,
} from "./inference-status";

function fixture(): InferenceStatusElements {
  document.body.innerHTML = `
    <section id="inference-status" hidden>
      <span id="inference-stage"></span>
      <time id="inference-elapsed">00:00</time>
      <progress id="inference-progress" max="1"></progress>
    </section>
    <p id="status" role="status"></p>
  `;
  return {
    container: required<HTMLElement>("#inference-status"),
    stage: required<HTMLElement>("#inference-stage"),
    elapsed: required<HTMLTimeElement>("#inference-elapsed"),
    progress: required<HTMLProgressElement>("#inference-progress"),
    liveStatus: required<HTMLElement>("#status"),
  };
}

function required<T extends Element>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (element === null) {
    throw new Error(`missing test element: ${selector}`);
  }
  return element;
}

describe("createInferenceStatus", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-08-27T20:00:00Z"));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("reveals an indeterminate starting state at zero elapsed time", () => {
    const elements = fixture();
    const controller = createInferenceStatus(elements, {
      heartbeat: vi.fn().mockResolvedValue(undefined),
      now: () => Date.now(),
    });

    controller.start();

    expect(elements.container.hidden).toBe(false);
    expect(elements.container.dataset.state).toBe("running");
    expect(elements.progress.hasAttribute("value")).toBe(false);
    expect(elements.elapsed.textContent).toBe("00:00");
    expect(elements.stage.textContent).toBe("Starting real TRIBE inference");
    expect(elements.liveStatus.textContent).toBe(
      "Running real neural inference. CPU mode may take time.",
    );
  });

  it("advances visible elapsed time without flooding the live region", async () => {
    const elements = fixture();
    const controller = createInferenceStatus(elements, {
      heartbeat: vi.fn().mockResolvedValue(undefined),
      now: () => Date.now(),
    });
    controller.start();
    const startingAnnouncement = elements.liveStatus.textContent;

    await vi.advanceTimersByTimeAsync(4_000);

    expect(elements.elapsed.textContent).toBe("00:04");
    expect(elements.liveStatus.textContent).toBe(startingAnnouncement);
  });

  it("confirms a responsive server while inference runs", async () => {
    const elements = fixture();
    const heartbeat = vi.fn().mockResolvedValue(undefined);
    const controller = createInferenceStatus(elements, {
      heartbeat,
      now: () => Date.now(),
    });
    controller.start();

    await vi.advanceTimersByTimeAsync(5_000);

    expect(heartbeat).toHaveBeenCalledTimes(1);
    expect(elements.stage.textContent).toBe("Inference running");
    expect(elements.liveStatus.textContent).toBe(
      "Server responsive - real TRIBE CPU inference running.",
    );
  });

  it("explains slow CPU inference after ninety seconds", async () => {
    const elements = fixture();
    const controller = createInferenceStatus(elements, {
      heartbeat: vi.fn().mockResolvedValue(undefined),
      now: () => Date.now(),
    });
    controller.start();

    await vi.advanceTimersByTimeAsync(90_000);

    expect(elements.elapsed.textContent).toBe("01:30");
    expect(elements.stage.textContent).toBe("Inference still running");
    expect(elements.liveStatus.textContent).toBe(
      "Server responsive - CPU inference can take several minutes.",
    );
  });

  it("warns after two heartbeat failures and recovers on success", async () => {
    const elements = fixture();
    const heartbeat = vi
      .fn()
      .mockRejectedValueOnce(new Error("offline"))
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValueOnce(undefined);
    const controller = createInferenceStatus(elements, {
      heartbeat,
      now: () => Date.now(),
    });
    controller.start();

    await vi.advanceTimersByTimeAsync(5_000);
    expect(elements.liveStatus.textContent).toBe(
      "Running real neural inference. CPU mode may take time.",
    );

    await vi.advanceTimersByTimeAsync(5_000);
    expect(elements.stage.textContent).toBe("Heartbeat lost");
    expect(elements.liveStatus.textContent).toBe(
      "Server heartbeat lost - the request may be stuck.",
    );

    await vi.advanceTimersByTimeAsync(5_000);
    expect(elements.stage.textContent).toBe("Inference running");
    expect(elements.liveStatus.textContent).toBe(
      "Server responsive - real TRIBE CPU inference running.",
    );
  });

  it("completes the rail and clears all timers", async () => {
    const elements = fixture();
    const controller = createInferenceStatus(elements, {
      heartbeat: vi.fn().mockResolvedValue(undefined),
      now: () => Date.now(),
    });
    controller.start();
    await vi.advanceTimersByTimeAsync(1_000);

    controller.complete();

    expect(vi.getTimerCount()).toBe(0);
    expect(elements.container.dataset.state).toBe("complete");
    expect(elements.progress.value).toBe(1);
    expect(elements.stage.textContent).toBe("Inference complete");
    expect(elements.elapsed.textContent).toBe("00:01");
  });

  it("shows the estimate immediately, counts down and reports overrun", async () => {
    const elements = fixture();
    const estimate = document.createElement("p");
    const controller = createInferenceStatus({...elements, estimate}, {heartbeat: async () => undefined});
    controller.start({typicalSeconds:20, upperSeconds:45, basis:"CPU measurements; approximate"});
    expect(estimate.textContent).toContain("20s");
    expect(estimate.textContent).toContain("45s");
    await vi.advanceTimersByTimeAsync(5000);
    expect(estimate.textContent).toContain("15s");
    expect(elements.progress.hasAttribute("value")).toBe(false);
    await vi.advanceTimersByTimeAsync(41000);
    expect(estimate.textContent).toContain("Longer than estimated");
    controller.complete();
    expect(estimate.textContent).toContain("Finished in");
    controller.reset();
    expect(estimate.textContent).toBe("");
  });

  it("marks failure and clears all timers", () => {
    const elements = fixture();
    const controller = createInferenceStatus(elements, {
      heartbeat: vi.fn().mockResolvedValue(undefined),
      now: () => Date.now(),
    });
    controller.start();

    controller.fail();

    expect(vi.getTimerCount()).toBe(0);
    expect(elements.container.dataset.state).toBe("failed");
    expect(elements.progress.value).toBe(0);
    expect(elements.stage.textContent).toBe("Inference failed");
  });

  it("resets to a hidden idle state without timer leaks", () => {
    const elements = fixture();
    const controller = createInferenceStatus(elements, {
      heartbeat: vi.fn().mockResolvedValue(undefined),
      now: () => Date.now(),
    });
    controller.start();

    controller.reset();

    expect(vi.getTimerCount()).toBe(0);
    expect(elements.container.hidden).toBe(true);
    expect(elements.liveStatus.textContent).toBe("");
  });
});
