import {describe,expect,it} from 'vitest';
import {displayStyle} from './display-style';
import type {NeuralStyle} from './renderer';
const style: NeuralStyle = {font_family:'Roboto Flex Variable',oklch:[.418,.12,160],font_weight:331,font_width:103,font_slant:-2,scale:1.086,letter_spacing_em:.03,word_spacing_em:.04,baseline_em:.01,motion:{kind:'none',amplitude:0,period_ms:0}};
describe('visible display amplification',()=>{
  it('amplifies only the existing style deltas, preserving hue and original payload',()=>{
    const before=JSON.stringify(style), vivid=displayStyle(style,'vivid');
    expect(vivid.font_weight).toBeLessThan(250);
    expect(vivid.font_width).toBeGreaterThan(106);
    expect(vivid.scale).toBeGreaterThan(1.15);
    expect(vivid.oklch[2]).toBe(style.oklch[2]);
    expect(JSON.stringify(style)).toBe(before);
    expect(displayStyle(style,'standard')).toEqual(style);
  });
  it('bounds large inputs, preserving direction and suppressing manufactured motion',()=>{
    const vivid=displayStyle({...style,font_weight:900,font_width:125,scale:1.25},'vivid');
    expect(vivid.font_weight).toBeLessThanOrEqual(900);
    expect(vivid.font_width).toBeLessThanOrEqual(125);
    expect(vivid.scale).toBeLessThanOrEqual(1.25);
    expect(vivid.motion.kind).toBe('none');
  });
});
