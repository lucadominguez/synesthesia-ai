import {describe, expect, it} from 'vitest';
import {estimateAnalysis, remainingEstimate} from './analysis-eta';

describe('analysis-time estimates', () => {
  it('gives a rounded range immediately, not a completion promise', () => {
    const e = estimateAnalysis('hello world', []);
    expect(e.typicalSeconds).toBe(20);
    expect(e.upperSeconds).toBe(45);
    expect(e.basis).toContain('CPU');
    expect(remainingEstimate(e, 5)).toContain('15s');
    expect(remainingEstimate(e, 5)).toContain('40s');
  });
  it('budgets more time for long passages and rejects corrupt history', () => {
    const short = estimateAnalysis('hello', []);
    const long = estimateAnalysis('word '.repeat(120), [{words:2, seconds:NaN}]);
    expect(long.typicalSeconds).toBeGreaterThan(short.typicalSeconds);
    expect(Number.isFinite(long.upperSeconds)).toBe(true);
  });
  it('learns from completed runs of similar lengths without storing text', () => {
    const e = estimateAnalysis('hello world', [{words:2,seconds:50},{words:3,seconds:60},{words:2,seconds:55}]);
    expect(e.typicalSeconds).toBe(55);
    expect(e.upperSeconds).toBeGreaterThanOrEqual(70);
    expect(e.basis).toContain('3 recent');
  });
  it('covers the measured cold 29-word run instead of only short feature-cache hits', () => {
    const e = estimateAnalysis('word '.repeat(29), []);
    expect(e.typicalSeconds).toBeGreaterThanOrEqual(100);
    expect(e.upperSeconds).toBeGreaterThanOrEqual(150);
    const mixed = estimateAnalysis('word '.repeat(29), [{words:15,seconds:10},{words:15,seconds:11},{words:15,seconds:12}]);
    expect(mixed.typicalSeconds).toBe(e.typicalSeconds);
  });
  it('admits overruns instead of counting down to zero forever', () => {
    expect(remainingEstimate(estimateAnalysis('hello', []), 60)).toContain('Longer than estimated');
    expect(remainingEstimate(estimateAnalysis('hello', []), 25)).toContain('usual estimate');
  });
});
