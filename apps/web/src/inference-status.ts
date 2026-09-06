import { remainingEstimate, type AnalysisEstimate } from "./analysis-eta";

export interface InferenceStatusElements {
  container: HTMLElement;
  stage: HTMLElement;
  elapsed: HTMLTimeElement;
  progress: HTMLProgressElement;
  liveStatus: HTMLElement;
  estimate?: HTMLElement;
}

export interface InferenceStatusController {
  start(estimate?: AnalysisEstimate): void;
  complete(): void;
  fail(): void;
  reset(): void;
}

interface InferenceStatusDependencies {
  heartbeat: () => Promise<void>;
  now?: () => number;
  setInterval?: typeof globalThis.setInterval;
  clearInterval?: typeof globalThis.clearInterval;
}

const STARTING_COPY = "Starting real TRIBE inference";
const RUNNING_COPY = "Running real neural inference. CPU mode may take time.";
const RESPONSIVE_COPY = "Server responsive - real TRIBE CPU inference running.";
const SLOW_CPU_COPY = "Server responsive - CPU inference can take several minutes.";

type TimerHandle = ReturnType<typeof globalThis.setInterval>;

export function createInferenceStatus(
  elements: InferenceStatusElements,
  dependencies: InferenceStatusDependencies,
): InferenceStatusController {
  const schedule = dependencies.setInterval ?? globalThis.setInterval.bind(globalThis);
  const cancel = dependencies.clearInterval ?? globalThis.clearInterval.bind(globalThis);
  const now = dependencies.now ?? Date.now;
  let elapsedTimer: TimerHandle | undefined;
  let heartbeatTimer: TimerHandle | undefined;
  let startedAt = 0;
  let estimate: AnalysisEstimate | undefined;
  let generation = 0;
  let active = false;
  let heartbeatInFlight = false;
  let consecutiveHeartbeatFailures = 0;

  function elapsedSeconds(): number {
    return Math.max(0, Math.floor((now() - startedAt) / 1000));
  }

  function updateElapsed(): void {
    elements.elapsed.textContent = formatElapsed(elapsedSeconds());
    if (elements.estimate && estimate) elements.estimate.textContent = remainingEstimate(estimate, elapsedSeconds());
  }

  async function updateHeartbeat(runGeneration: number): Promise<void> {
    if (!active || heartbeatInFlight || runGeneration !== generation) {
      return;
    }
    heartbeatInFlight = true;
    try {
      await dependencies.heartbeat();
      if (!active || runGeneration !== generation) {
        return;
      }
      const slow = elapsedSeconds() >= 90;
      consecutiveHeartbeatFailures = 0;
      elements.stage.textContent = slow
        ? "Inference still running"
        : "Inference running";
      elements.liveStatus.textContent = slow ? SLOW_CPU_COPY : RESPONSIVE_COPY;
    } catch {
      if (!active || runGeneration !== generation) {
        return;
      }
      consecutiveHeartbeatFailures += 1;
      if (consecutiveHeartbeatFailures >= 2) {
        elements.stage.textContent = "Heartbeat lost";
        elements.liveStatus.textContent =
          "Server heartbeat lost - the request may be stuck.";
      }
    } finally {
      if (runGeneration === generation) {
        heartbeatInFlight = false;
      }
    }
  }

  function cleanup(): void {
    active = false;
    generation += 1;
    heartbeatInFlight = false;
    if (elapsedTimer !== undefined) {
      cancel(elapsedTimer);
      elapsedTimer = undefined;
    }
    if (heartbeatTimer !== undefined) {
      cancel(heartbeatTimer);
      heartbeatTimer = undefined;
    }
  }

  function start(value?: AnalysisEstimate): void {
    estimate = value;
    cleanup();
    active = true;
    startedAt = now();
    consecutiveHeartbeatFailures = 0;
    const runGeneration = generation;
    elements.container.hidden = false;
    elements.container.dataset.state = "running";
    elements.progress.removeAttribute("value");
    elements.elapsed.textContent = "00:00";
    elements.stage.textContent = STARTING_COPY;
    elements.liveStatus.textContent = RUNNING_COPY;
    updateElapsed();
    if (elements.estimate) elements.estimate.title = estimate?.basis ?? "";
    elapsedTimer = schedule(updateElapsed, 1000);
    heartbeatTimer = schedule(() => {
      void updateHeartbeat(runGeneration);
    }, 5000);
  }

  function reset(): void {
    cleanup();
    elements.container.hidden = true;
    delete elements.container.dataset.state;
    elements.progress.removeAttribute("value");
    elements.elapsed.textContent = "00:00";
    elements.stage.textContent = "";
    elements.liveStatus.textContent = "";
    if (elements.estimate) elements.estimate.textContent = "";
  }

  function complete(): void {
    updateElapsed();
    cleanup();
    elements.container.dataset.state = "complete";
    elements.progress.value = 1;
    elements.stage.textContent = "Inference complete";
    if (elements.estimate) elements.estimate.textContent = `Finished in ${formatElapsed(elapsedSeconds())}.`;
  }

  function fail(): void {
    updateElapsed();
    cleanup();
    elements.container.dataset.state = "failed";
    elements.progress.value = 0;
    elements.stage.textContent = "Inference failed";
    if (elements.estimate) elements.estimate.textContent = "Estimate stopped. Original text preserved.";
  }

  return {
    start,
    complete,
    fail,
    reset,
  };
}

export function formatElapsed(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  const remainder = seconds % 60;
  return `${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`;
}
