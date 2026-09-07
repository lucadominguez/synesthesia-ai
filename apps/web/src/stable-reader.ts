import {sha256Text} from './renderer';
export const FAMILIES = ['matter','life','people','place','time','quantity','thought','action'] as const;
export interface SemanticWord {start:number; end:number; text:string; concept_id:string; family:string; active:boolean; similarity:number; morphology?:number[]}
export interface SemanticResult {source_sha256:string; policy_version:string; features:number[]; words:SemanticWord[]}
export async function renderStable(reader: HTMLElement, source: string, response: SemanticResult): Promise<void> {
  if (await sha256Text(source) !== response.source_sha256 || response.policy_version !== 'stable-semantic-families-1') throw new Error('Semantic source or policy mismatch. Original text preserved.');
  const points = Array.from(source), fragment = document.createDocumentFragment();
  let end = 0;
  for (const word of response.words) {
    if (!Number.isInteger(word.start) || !Number.isInteger(word.end) || word.start < end || word.end <= word.start || word.end > points.length || points.slice(word.start,word.end).join('') !== word.text || !FAMILIES.includes(word.family as typeof FAMILIES[number]) || !/^[a-f0-9]{24}$/.test(word.concept_id)) throw new Error('Invalid semantic span. Original text preserved.');
    fragment.append(document.createTextNode(points.slice(end, word.start).join('')));
    const span = document.createElement('span');
    span.textContent = word.text;
    span.dataset.conceptId = word.concept_id;
    if (word.active) span.dataset.family = word.family;
    span.title = `${word.family}: designed cue; model similarity ${word.similarity.toFixed(2)}, not confidence`;
    if (word.active && word.morphology) {
      if (word.morphology.length !== 3 || word.morphology.some(n => !Number.isFinite(n) || Math.abs(n) > 1)) throw new Error('Invalid concept morphology.');
      const bases: Record<string, number[]> = {matter:[660,108,0],life:[460,108,-3],people:[550,102,0],place:[550,114,0],time:[490,91,-5],quantity:[660,91,0],thought:[430,102,-6],action:[590,101,-8]};
      const base=bases[word.family]!, m=word.morphology;
      span.style.fontVariationSettings=`"wght" ${(base[0]!+m[0]!*60).toFixed(3)}, "wdth" ${(base[1]!+m[1]!*8).toFixed(3)}, "slnt" ${Math.min(0,Math.max(-10,base[2]!+m[2]!*2)).toFixed(3)}`;
    }
    if (/^(not|never|unless|except|however|although|because|therefore)$/i.test(word.text)) span.dataset.roleCue = 'qualifier';
    fragment.append(span);
    end = word.end;
  }
  fragment.append(document.createTextNode(points.slice(end).join('')));
  reader.replaceChildren(fragment);
  reader.dataset.displayMode = 'stable';
  reader.dataset.displayVersion = response.policy_version;
}
