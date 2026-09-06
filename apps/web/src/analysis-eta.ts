export interface TimingSample { words: number; seconds: number }
export interface AnalysisEstimate { typicalSeconds: number; upperSeconds: number; basis: string }
const HISTORY_KEY = 'synesthesia-text-only-timings-v1';
const rounded = (seconds: number): number => Math.ceil(seconds / 5) * 5;
export const countWords = (text: string): number => Math.max(1, text.match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu)?.length ?? 0);

/** Heuristic, not a calibrated probability: short CPU runs were ~10-31s;
 * a fresh 29-word passage took 104s. Feature-cache warmth and load vary. */
export function estimateAnalysis(text: string, samples: TimingSample[]): AnalysisEstimate {
  const words = countWords(text);
  const valid = samples.filter(s => Number.isFinite(s.words) && s.words >= 1 && s.words <= 120 &&
    Number.isFinite(s.seconds) && s.seconds >= 2 && s.seconds <= 900 &&
    (s.words <= 15) === (words <= 15) &&
    Math.abs(s.words - words) <= Math.max(10, words * .5)).slice(-12);
  if (valid.length >= 3) {
    const times = valid.map(s => s.seconds).sort((a,b) => a-b);
    const typical = rounded(times[Math.floor(times.length / 2)]!);
    return {typicalSeconds: typical, upperSeconds: rounded(Math.max(typical * 1.3, times[times.length-1]! * 1.2)), basis: `${valid.length} recent runs in this browser; approximate`};
  }
  const extra = Math.max(0, words - 15);
  return {typicalSeconds: rounded(Math.min(600,20 + extra * 6)), upperSeconds: rounded(Math.min(900,45 + extra * 9)),
    basis: words <= 15 ? 'CPU short-passage measurements; approximate' : 'CPU estimate from a fresh 29-word run; extrapolated, not guaranteed'};
}

export function remainingEstimate(estimate: AnalysisEstimate, elapsed: number): string {
  if (elapsed >= estimate.upperSeconds) return 'Longer than estimated. Still waiting for the real result; no reliable time remaining.';
  if (elapsed >= estimate.typicalSeconds) return `Past the usual estimate; allow about ${Math.ceil(estimate.upperSeconds-elapsed)}s more. Not guaranteed.`;
  return `About ${Math.ceil(estimate.typicalSeconds-elapsed)}s left; allow up to ${Math.ceil(estimate.upperSeconds-elapsed)}s. Cached results may be faster.`;
}

export function readTimingSamples(): TimingSample[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(HISTORY_KEY) ?? '[]');
    return Array.isArray(value) ? value.filter(v => v !== null && typeof v === 'object' && typeof v.words === 'number' && typeof v.seconds === 'number').slice(-12) : [];
  } catch { return []; }
}
export function rememberTiming(words: number, seconds: number): void {
  if (!Number.isFinite(seconds) || seconds < 2 || seconds > 900) return;
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify([...readTimingSamples(), {words, seconds}].slice(-12))); }
  catch { /* Private browsing or full storage must never block rendering. */ }
}
