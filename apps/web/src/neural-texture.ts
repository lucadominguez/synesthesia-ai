import type {NeuralStyle} from './renderer';
export const TEXTURE_VERSION = 'neural-channel-glyphs-1.1.0';
const clamp=(value:number,lo:number,hi:number):number=>Math.max(lo,Math.min(hi,value));
/** A display of the word's seven real spatial projections, not per-letter
 * neural predictions. Fixed channel order, no letters, hashes or randomness. */
export function neuralGlyphStyle(base:NeuralStyle, summary:number[], index:number, confidence:number):NeuralStyle {
  if(summary.length!==7 || !summary.every(Number.isFinite) || !Number.isFinite(confidence) || confidence<0 || confidence>1 || !Number.isInteger(index) || index<0) throw new Error('Invalid neural texture input');
  if(confidence===0 || summary.every(v=>v===0)) return base;
  const f=summary.map(v=>Math.tanh(v/.005));
  const channel=(offset:number):number=>f[(index+offset)%7]!;
  const magnitude=Math.hypot(channel(0),channel(1));
  const chroma=Math.min(.16,.3*confidence*clamp((magnitude-.7)/.4,0,1));
  const hue=(Math.atan2(channel(1),channel(0))*180/Math.PI+360)%360;
  return {...base,
    oklch:[chroma===0 ? .27 : .43+.025*confidence*channel(2),chroma,hue],
    font_weight:Math.round(clamp(base.font_weight+150*confidence*channel(3),300,850)),
    font_width:clamp(base.font_width+12*confidence*channel(4),75,125),
    font_slant:clamp(base.font_slant-5*confidence*Math.max(0,channel(5)),-10,0),
    scale:clamp(base.scale+.075*confidence*channel(6),.85,1.25),
    letter_spacing_em:clamp(base.letter_spacing_em+.015*confidence*channel(2),-.02,.12),
    motion:{kind:'none',amplitude:0,period_ms:0},
  };
}
