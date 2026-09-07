import {describe, it, expect} from 'vitest';
import * as sensory from './sensory';

describe('bounded deterministic sensory score', () => {
  it('uses fixed family pitches with bounded duration and gain', () => {
    const a = sensory.createScore([{family: 'matter', signal: .4}, {family: 'life', signal: -.2}]);
    const b = sensory.createScore([{family: 'matter', signal: .4}, {family: 'life', signal: -.2}]);
    expect(a).toEqual(b);
    expect(a[0]!.frequency).not.toEqual(a[1]!.frequency);
    expect(a.every(n => n.frequency >= 120 && n.frequency <= 600 && n.gain <= .12)).toBe(true);
    expect(sensory.createScore(Array.from({length: 10000}, () => ({family:'matter', signal:0})))).toHaveLength(24);
    expect(() => sensory.createScore([{family:'matter',signal:NaN}])).toThrow();
  });
});
