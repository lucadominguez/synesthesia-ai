import type {NeuralStyle} from './renderer';
export type DisplayMode = 'standard' | 'vivid' | 'synaesthetic' | 'continuous' | 'spatial';
export const DISPLAY_VERSION = 'fixed-gain-2.5-v2';
const clamp = (v:number, lo:number, hi:number):number => Math.max(lo, Math.min(hi,v));
/** Explicit presentation gain after checksum validation. No text hashes, ranks,
 * random colors, altered prediction identity, or new motion. */
export function displayStyle(style: NeuralStyle, mode: DisplayMode): NeuralStyle {
  if (mode === 'standard') return style;
  const amplify = (v:number, baseline:number, lo:number, hi:number):number => clamp(baseline + 2.5*(v-baseline),lo,hi);
  return {...style,
    // More stroke area makes chromatic texture visible at normal reading sizes.
    font_weight:Math.round(clamp(amplify(style.font_weight,400,180,900)+(mode==='synaesthetic'?100:0),180,900)),
    font_width:amplify(style.font_width,100,75,125),
    font_slant:amplify(style.font_slant,0,-10,0),
    scale:amplify(style.scale,1,.85,1.25),
    letter_spacing_em:amplify(style.letter_spacing_em,0,-.04,.12),
    word_spacing_em:amplify(style.word_spacing_em,0,0,.2),
    baseline_em:amplify(style.baseline_em,0,-.08,.08),
    oklch:style.oklch[1] > 0 ? [Math.min(.47,style.oklch[0]+.025), Math.min(.16,style.oklch[1]*1.2),style.oklch[2]] : style.oklch,
  };
}
