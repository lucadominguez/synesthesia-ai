import {describe, expect, it} from 'vitest';
import {neuralGlyphStyle} from './neural-texture';
import {displayStyle} from './display-style';
import type {NeuralStyle} from './renderer';
const base:NeuralStyle={font_family:'Roboto Flex Variable',oklch:[.4,.12,160],font_weight:500,font_width:100,font_slant:0,scale:1,letter_spacing_em:.02,word_spacing_em:.03,baseline_em:0,motion:{kind:'none',period_ms:0,amplitude:0}};
// Representative projection-scale unit inputs, not claimed as a live inference.
const signal=[-.018,.003,.014,-.008,.0003,.0001,.005];
describe('multi-channel neural texture',()=>{
 it('encodes different neural channels in glyphs without consulting letters or hashes',()=>{
   const styles=Array.from({length:7},(_,i)=>neuralGlyphStyle(base,signal,i,.48));
   expect(new Set(styles.map(s=>s.oklch[2])).size).toBeGreaterThanOrEqual(4);
   for(const key of ['font_weight','font_width','font_slant','scale','letter_spacing_em'] as const) expect(new Set(styles.map(s=>s[key])).size).toBeGreaterThan(1);
   expect(styles.some(s=>s.oklch[1]===0)).toBe(true);
 });
 it('changes when model features change, and is deterministic for identical inputs',()=>{
   const first=neuralGlyphStyle(base,signal,0,.48);
   expect(neuralGlyphStyle(base,signal,0,.48)).toEqual(first);
   expect(neuralGlyphStyle(base,signal.map(x=>-x),0,.48)).not.toEqual(first);
   expect(neuralGlyphStyle(base,signal,7,.48)).toEqual(first);
 });
 it('keeps thin real-scale predictions thick enough for color to be visible',()=>{
   const word=displayStyle({...base,font_weight:331},'synaesthetic');
   const weights=Array.from({length:7},(_,i)=>neuralGlyphStyle(word,signal,i,.48).font_weight);
   expect(Math.min(...weights)).toBeGreaterThanOrEqual(300);
   expect(Math.max(...weights)-Math.min(...weights)).toBeGreaterThan(50);
 });
 it('does not fabricate texture from a zero signal or uncertainty of one',()=>{
   expect(neuralGlyphStyle(base,Array(7).fill(0),3,.48)).toEqual(base);
   expect(neuralGlyphStyle(base,signal,3,0)).toEqual(base);
   expect(()=>neuralGlyphStyle(base,[NaN],0,.48)).toThrow();
 });
});
