import {renderStable, FAMILIES, type SemanticResult} from './stable-reader';
import {renderAnalysis, type AnalysisResponse} from './renderer';
import {mountSensory} from './sensory';
import '@fontsource-variable/roboto-flex/full.css';
import './styles.css';
import './typography-directions.css';
import './research.css';

type Passage = {index:number; start:number; end:number; section:number; words:number};
type Book = {id:string; title:string; text:string; passages:Passage[]; sections:{title:string}[]; coverage:{source_codepoints:number; covered_codepoints:number}; relations:{start:number; end:number; roles:string[]}[]; warnings:string[]};
type Trial = {index:number; passage:number; condition:string; active_seconds:number; seconds_required:number; started_at?:number; score?:number; answer?:string; expected?:string; question?:string; confidence?:number};
type Study = {id:string; title:string; status:string; index:number; track:string; days:number; due_at?:number; trials:Trial[]; self_report?:Record<string,number>};
type Snapshot = {profile:{trained:boolean; training_score?:number}; books:{id:string; title:string; passages:number}[]; studies:Study[]; training:string[]; now:number; fits:unknown[]};
type Payload = {semantic:SemanticResult; neural?:AnalysisResponse; personalization?:{recommendation:string|null; warning?:string; status:string}};
const $ = <T extends HTMLElement>(id:string) => document.getElementById(id) as T;
const value = (id:string) => $<HTMLInputElement>(id).value;
const status = (text:string) => {$('research-status').textContent=text;};
const reader = $('book-reader'), sensory = mountSensory(reader, $('book-sensory'));
let snapshot: Snapshot, book: Book | undefined, current = 0, plain = false, epoch = 0;
let last: Payload | undefined, source = '', timer: ReturnType<typeof setInterval> | undefined, studyId = '';

async function api<T=unknown>(path:string, body?:unknown, method?:string): Promise<T> {
  const response = await fetch('/v1/research'+path, {method:method ?? (body === undefined ? 'GET':'POST'), credentials:'same-origin',
    headers:body instanceof FormData ? {} : body === undefined ? {} : {'Content-Type':'application/json'},
    body:body === undefined ? undefined : body instanceof FormData ? body : JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail ?? 'Research request failed.');
  return data as T;
}
function act(id:string, action:()=>Promise<unknown>) {
  $(id).addEventListener('click', () => {void run(action, $(id));});
}
async function run(action:()=>Promise<unknown>, button?:HTMLElement) {
  if (button instanceof HTMLButtonElement) button.disabled=true;
  try {await action();} catch(error) {status(error instanceof Error ? error.message : 'Operation failed.');}
  finally {if(button instanceof HTMLButtonElement) button.disabled=false;}
}
function option(select:HTMLSelectElement, label:string, val:string) {const o=document.createElement('option');o.textContent=label;o.value=val;select.append(o);}
function text(parent:HTMLElement, tag:string, content:string) {const e=document.createElement(tag);e.textContent=content;parent.append(e);return e;}
function button(parent:HTMLElement, label:string, action:()=>Promise<unknown>) {const b=document.createElement('button');b.type='button';b.textContent=label;b.onclick=()=>{void run(action,b);};parent.append(b);return b;}
function legend(parent:HTMLElement) {for(const family of FAMILIES) {const s=text(parent,'span',family);s.dataset.family=family;}}
legend($('cue-legend'));legend($('training-legend'));
$('book-file').addEventListener('change',()=>{$('selected-filename').textContent=$<HTMLInputElement>('book-file').files?.[0]?.name ?? 'No file selected';});
for (const f of FAMILIES) option($<HTMLSelectElement>('cue-family'), f, f);

async function refresh() {
  snapshot=await api<Snapshot>('/state');
  const selected=value('book-select'), select=$<HTMLSelectElement>('book-select');select.replaceChildren();
  if(!snapshot.books.length) option(select,'No source imported yet','');
  for(const b of snapshot.books) option(select,`${b.title} · ${b.passages} passages`,b.id);
  if(snapshot.books.some(b=>b.id===selected)) select.value=selected;
  $('study-list').replaceChildren();
  for(const study of snapshot.studies) {
    const row=text($('study-list'),'section','');row.className='study-row';
    text(row,'h3',study.title);
    text(row,'p',`${study.track} · ${study.status} · ${study.index}/${study.trials.length} passages${study.due_at ? ' · due '+new Date(study.due_at*1000).toLocaleString() : ''}`);
    if(study.status==='reading') {
      const trial=study.trials[study.index];
      if(trial && trial.active_seconds>=trial.seconds_required) button(row,'Record completed exposure',async()=>{await api(`/studies/${study.id}/finish`,{});await refresh();status('Completed exposure recorded without revealing the source again.');});
      else button(row,trial?.started_at ? 'Resume timed passage':'Prepare next passage',()=>prepareStudy(study));
    }
    if(study.status==='waiting' && study.track==='assisted') button(row,'Optional retrieval practice',()=>practice(study));
    if((study.status==='waiting' && snapshot.now >= (study.due_at ?? Infinity)) || study.status==='answering') button(row,'Take delayed assessment',()=>assessment(study));
    if(study.status==='complete') button(row,'Review measured results',async()=>review(study));
  }
  if(!snapshot.studies.length) text($('study-list'),'p','No studies yet. Imported sources are not automatically enrolled or scored.');
  $('training-status').textContent=snapshot.profile.trained ? `Code-recognition exercise completed (${snapshot.profile.training_score}/8). This does not establish a memory gain.`:'No formal code training completed.';
}

$('import-form').addEventListener('submit', e=>{e.preventDefault();void run(async()=>{
  const file=$<HTMLInputElement>('book-file').files?.[0];if(!file) return;
  const form=new FormData();form.set('file',file);status('Importing and checking exact source coverage…');
  const imported=await api<Book>('/import',form);await refresh();$<HTMLSelectElement>('book-select').value=imported.id;
  status(`Imported ${imported.title}. ${imported.coverage.covered_codepoints} extracted characters retained. Enroll before opening if you want a first-exposure study.`);
},$('import-form').querySelector('button')!);});

function stopStudy() {clearInterval(timer);timer=undefined;studyId='';$('trial-actions').hidden=true;}
function showBookControls(show:boolean) {for(const id of ['book-navigation','book-compare','cue-details']) $(id).hidden=!show;}
async function paint(payload:Payload, mode:string, textSource:string) {
  delete reader.dataset.displayMode;
  if(mode==='plain') {reader.textContent=textSource;return;}
  if(mode==='stable') await renderStable(reader,textSource,payload.semantic);
  else {
    if(!payload.neural) throw new Error('Neural presentation missing. Original text preserved.');
    await renderAnalysis(reader,textSource,payload.neural,matchMedia('(prefers-reduced-motion: reduce)').matches,mode==='spatial'?'spatial':'continuous');
  }
}
async function readPassage() {
  if(!book) return;
  stopStudy();sensory.setAtoms([]);showBookControls(true);
  const serial=++epoch,p=book.passages[current]!;
  source=Array.from(book.text).slice(p.start,p.end).join('');plain=false;last=undefined;
  reader.hidden=false;reader.textContent=source;delete reader.dataset.displayMode;$('book-view').hidden=false;
  $('book-title').textContent=book.title;$('book-compare').textContent='Show original';
  $<HTMLSelectElement>('passage-select').value=String(current);
  $<HTMLButtonElement>('previous-passage').disabled=current===0;$<HTMLButtonElement>('next-passage').disabled=current===book.passages.length-1;
  $('source-coverage').textContent=`${book.coverage.covered_codepoints}/${book.coverage.source_codepoints} canonical source characters retained. ${book.warnings.join(' ')}`;
  const mode=value('book-mode');$('book-progress').textContent=`Passage ${current+1}/${book.passages.length} · source ${p.start}–${p.end}. ${mode==='stable'?'Applying local semantic code.':'Real TRIBE CPU inference. Original remains readable; this can take several minutes.'}`;
  $<HTMLButtonElement>('book-compare').disabled=true;
  try {
    if(!p.words) return;
    const payload=await api<Payload>('/presentation',{text:source,neural:mode!=='stable'});
    if(serial!==epoch) return;
    last=payload;
    const selected=mode==='personalized'?(payload.personalization?.recommendation ?? 'stable'):mode;
    await paint(payload,selected,source);
    sensory.setAtoms(payload.semantic.words.filter((_,i)=>i%5===0).map(w=>({family:w.family,signal:w.similarity})));
    // Concept IDs are identifiers only. Morphology comes from fixed encoder coordinates.
    const copied = reader.textContent;
    if (copied !== source) throw new Error('Reader source changed during rendering.');
    const select=$<HTMLSelectElement>('cue-word');select.replaceChildren();
    for(const w of payload.semantic.words) option(select,`${w.text} · ${w.family}`,w.concept_id);
    $<HTMLSelectElement>('cue-family').value=payload.semantic.words[0]?.family ?? 'matter';
    $('book-progress').textContent=`Passage ${current+1}/${book.passages.length} · exact source ${p.start}–${p.end} · ${selected}. ${mode==='personalized'?(payload.personalization?.warning ?? 'No fitted policy with held-out gain. Showing the untrained stable code, not a personalized result.'):'Experimental mapping, not a memory claim.'}`;
    $('source-relations').replaceChildren();
    for(const relation of book.relations.filter(r=>r.start>=p.start && r.start<p.end).slice(0,12)) text($('source-relations'),'p',`${relation.roles.join(' / ')} · source ${relation.start}–${relation.end} · ${Array.from(book.text).slice(relation.start,relation.end).join('')}`);
    reader.focus({preventScroll:true});
  } catch(error) {if(serial===epoch) {last=undefined;reader.textContent=source;delete reader.dataset.displayMode;$('book-progress').textContent='Original text, not transformed.';}throw error;}
  finally {if(serial===epoch)$<HTMLButtonElement>('book-compare').disabled=!last;}
}
act('open-book',async()=>{if(!value('book-select')) throw new Error('Import a source first.');book=await api<Book>('/books/'+value('book-select'));current=0;const select=$<HTMLSelectElement>('passage-select');select.replaceChildren();for(const p of book.passages)option(select,`${book.sections[p.section]!.title} · ${p.index+1}`,String(p.index));await readPassage();$<HTMLDetailsElement>('source-library').open=false;document.body.classList.add('book-open');$('book-view').scrollIntoView({block:'start'});status('Reader open. This source is now marked as previously seen.');});
act('previous-passage',async()=>{current=Math.max(0,current-1);await readPassage();});
act('next-passage',async()=>{current=Math.min((book?.passages.length ?? 1)-1,current+1);await readPassage();});
$('passage-select').addEventListener('change',()=>{current=Number(value('passage-select'));void run(readPassage);});
$('book-mode').addEventListener('change',()=>{void run(readPassage);});
act('book-compare',async()=>{sensory.setAtoms([]);plain=!plain;if(!last)return;await paint(last,plain?'plain':value('book-mode')==='personalized'?(last.personalization?.recommendation ?? 'stable'):value('book-mode'),source);$('book-compare').textContent=plain?'Show transformed':'Show original';if(!plain)sensory.setAtoms(last.semantic.words.filter((_,i)=>i%5===0).map(w=>({family:w.family,signal:w.similarity})));});
$('cue-word').addEventListener('change',()=>{$<HTMLSelectElement>('cue-family').value=last?.semantic.words.find(w=>w.concept_id===value('cue-word'))?.family ?? 'matter';});
reader.addEventListener('click', e=>{const target=(e.target as HTMLElement).closest<HTMLElement>('[data-concept-id]');if(target){$<HTMLSelectElement>('cue-word').value=target.dataset.conceptId!;$<HTMLSelectElement>('cue-family').value=last?.semantic.words.find(w=>w.concept_id===target.dataset.conceptId)?.family ?? 'matter';}});
act('save-cue',async()=>{await api('/cue',{concept_id:value('cue-word'),family:value('cue-family')});await readPassage();status('Cue correction saved. Existing study grammars stay frozen; fitted recommendations were invalidated.');});
act('delete-book',async()=>{const id=value('book-select');if(!id||!confirm('Delete this book, its study and fitted policies?'))return;await api('/books/'+id,undefined,'DELETE');epoch++;stopStudy();sensory.setAtoms([]);book=undefined;$('book-view').hidden=true;await refresh();status('Book and study deleted.');});

const TRAINING_FAMILIES=['matter','life','people','place','time','quantity','thought','action'];
async function init() {
  await refresh();
  snapshot.training.forEach((word,i)=>{const label=text($('training-words'),'label','');const cue=text(label,'span',word);cue.dataset.family=TRAINING_FAMILIES[i];const select=document.createElement('select');select.required=true;select.id=`training-${i}`;select.setAttribute('aria-label',`Family for ${word}`);option(select,'Choose family','');for(const family of FAMILIES)option(select,family,family);label.append(select);});
  status('Private browser profile ready. Import a source or continue a saved study.');
}
$('training-form').addEventListener('submit',e=>{e.preventDefault();void run(async()=>{const result=await api<{score:number;total:number;trained:boolean;answers:Record<string,string>}>('/train-code',{choices:snapshot.training.map((_,i)=>value(`training-${i}`))});$('training-status').textContent=`${result.score}/${result.total} correct. ${result.trained?'Trained track unlocked.':'Study the legend and try again.'} ${Object.entries(result.answers).map(([w,f])=>`${w}: ${f}`).join('; ')}`;});});
$('enroll-form').addEventListener('submit',e=>{e.preventDefault();void run(async()=>{await api('/enroll',{book_id:value('book-select'),track:value('track'),days:Number(value('horizon'))});await refresh();status('Randomized study saved. Prepare the first passage below. No reading exposure has started.');});});

async function prepareStudy(study:Study) {
  epoch++;stopStudy();sensory.setAtoms([]);reader.textContent='';$('book-view').hidden=true;
  status('Preparing real semantic and cortical features. The source stays concealed until you start timed reading. CPU inference can take several minutes.');
  await api(`/studies/${study.id}/prepare`,{});
  $('assessment').hidden=false;const host=$('assessment-body');host.replaceChildren();
  text(host,'p','Ready. Starting reveals this passage and begins its matched exposure budget. Keep this tab visible. No motion or sound is used in the controlled trial.');
  button(host,'Start timed reading',()=>startStudy(study));
  status('Passage prepared. Click Start timed reading when ready.');
}
async function startStudy(study:Study) {
  const result=await api<{text:string;condition:string;payload:Payload}>(`/studies/${study.id}/start`,{});
  studyId=study.id;$('assessment').hidden=true;$('book-view').hidden=false;showBookControls(false);
  $('book-title').textContent=study.title;reader.textContent='';reader.hidden=false;
  await paint(result.payload,result.condition,result.text);
  $('book-progress').textContent=`Randomized ${result.condition} · passage ${study.index+1}/${study.trials.length} · one exposure. CPU preparation time is excluded.`;
  $('trial-actions').hidden=false;$<HTMLButtonElement>('finish-passage').disabled=true;reader.scrollIntoView({block:'center'});
  clearInterval(timer);
  let busy=false;
  const tick=async()=>{if(busy||!studyId)return;busy=true;try{const t=await api<{active_seconds:number;seconds_required:number}>(`/studies/${studyId}/tick`,{visible:!document.hidden});$('trial-clock').textContent=`${Math.min(t.seconds_required,Math.floor(t.active_seconds))} / ${t.seconds_required} visible seconds`;$<HTMLButtonElement>('finish-passage').disabled=t.active_seconds<t.seconds_required;if(t.active_seconds>=t.seconds_required){reader.hidden=true;clearInterval(timer);$('trial-clock').textContent+=' · source concealed; finish to advance';}}catch(error){status(String(error));}finally{busy=false;}};
  timer=setInterval(()=>{void tick();},2000);await tick();
}
act('finish-passage',async()=>{await api(`/studies/${studyId}/finish`,{});stopStudy();reader.textContent='';$('book-view').hidden=true;await refresh();status('Exposure recorded. Continue with the next passage, or return when the delayed assessment is due.');});
document.addEventListener('visibilitychange',()=>{if(studyId)void api(`/studies/${studyId}/tick`,{visible:!document.hidden}).catch(()=>{});});

function field(host:HTMLElement, label:string, id:string, type='textarea') {const l=text(host,'label',label);const input=document.createElement(type==='textarea'?'textarea':'input');input.id=id;if(input instanceof HTMLInputElement){input.type='number';input.min='0';input.max=type==='count'?'10000':'100';input.value=type==='count'?'0':'50';}else input.maxLength=10000;l.append(input);return input;}
async function assessment(study:Study) {
  stopStudy();sensory.setAtoms([]);$('book-view').hidden=true;$('assessment').hidden=false;const host=$('assessment-body');host.replaceChildren();
  if(study.status==='waiting') {
    text(host,'p','Without reopening the source: record everything you remember, explain the central relationships, and give a new application. Submit locks these responses before any cues appear.');
    field(host,'Unaided recall','recall-answer');field(host,'Explain relationships and evidence','comprehension-answer');field(host,'Apply an idea to a new situation','application-answer');
    button(host,'Lock unaided responses',async()=>{const next=await api<Study>(`/studies/${study.id}/recall`,{answer:value('recall-answer'),comprehension:value('comprehension-answer'),application:value('application-answer')});await assessment(next);});
  } else {
    const questions=await api<{index:number;prompt:string}[]>(`/studies/${study.id}/questions`);const q=questions[0];if(!q){await refresh();return;}
    text(host,'p',`Cued exact recall · ${questions.length} item(s) remaining. Case and surrounding whitespace are ignored; paraphrases are not auto-graded.`);
    text(host,'blockquote',q.prompt);field(host,'Missing source word or number','cloze-answer');field(host,'Confidence, 0–100','answer-confidence','number');
    button(host,'Lock answer',async()=>{const next=await api<Study>(`/studies/${study.id}/answer`,{index:q.index,answer:value('cloze-answer'),confidence:Number(value('answer-confidence'))});if(next.status==='complete'){await refresh();review(next);}else await assessment(next);});
  }
  $('assessment').scrollIntoView({block:'start'});
}
function review(study:Study) {
  $('assessment').hidden=false;const host=$('assessment-body');host.replaceChildren();
  text(host,'h3',study.title+' · measured delayed outcomes');
  for(const condition of ['plain','continuous','spatial','stable']) {const trials=study.trials.filter(t=>t.condition===condition), correct=trials.reduce((n,t)=>n+(t.score ?? 0),0);text(host,'p',`${condition}: ${correct}/${trials.length} exact cued-recall items. Descriptive, not a causal benefit estimate.`);}
  text(host,'p','These sampled cloze scores do not grade your unaided prose, understanding or application. Review source evidence below, then record those as self-ratings. Unsupported details are self-reported, not an automatic hallucination detector.');
  for(const t of study.trials) {const d=document.createElement('details');text(d,'summary',`Item ${t.index+1} · ${t.score?'matched':'not matched'}`);text(d,'p',t.question ?? '');text(d,'p',`Your answer: ${t.answer ?? ''} · source: ${t.expected ?? ''} · confidence ${t.confidence ?? 0}`);host.append(d);}
  for(const [label,id,type] of [['Unaided recall self-rating, 0–100','recall-rating','number'],['Comprehension self-rating, 0–100','comprehension-rating','number'],['Application self-rating, 0–100','application-rating','number'],['Unsupported details noticed','false-memories','count']])field(host,label!,id!,type!);
  if(study.self_report) for(const [key,rating] of Object.entries(study.self_report)) {
    const input=document.getElementById(key.replaceAll('_','-'));
    if(input instanceof HTMLInputElement) input.value=String(rating);
  }
  button(host,'Save separate self-ratings',async()=>{await api(`/studies/${study.id}/self-rate`,{recall_rating:Number(value('recall-rating')),comprehension_rating:Number(value('comprehension-rating')),application_rating:Number(value('application-rating')),false_memories:Number(value('false-memories'))});status('Self-ratings saved separately from exact cued-recall scores.');await refresh();});
}
async function practice(study:Study) {
  $('assessment').hidden=false;const host=$('assessment-body');host.replaceChildren();
  let index=0;const prompt=text(host,'blockquote','');field(host,'Practice answer, not a delayed test score','practice-answer');
  const load=async()=>{const q=await api<{prompt:string}>(`/studies/${study.id}/practice`,{index});prompt.textContent=q.prompt;};
  button(host,'Check practice answer',async()=>{const q=await api<{expected:string}>(`/studies/${study.id}/practice`,{index,answer:value('practice-answer')});text(host,'p','Source answer: '+q.expected);});
  button(host,'Next practice item',async()=>{index=(index+1)%study.trials.length;$<HTMLInputElement>('practice-answer').value='';await load();});await load();
}
act('fit-model',async()=>{$('fit-status').textContent='Fitting only eligible delayed outcomes…';const result=await api<{status:string;reason?:string;outcomes:number;books:number;models?:{name:string;held_out_brier:number;baseline_brier:number}[]}>('/fit',{track:value('track'),days:Number(value('horizon'))});$('fit-status').textContent=`${result.status} · ${result.outcomes} delayed outcomes · ${result.books} books. ${result.reason ?? 'Book-held-out predictive models fitted. This is not efficacy proof.'}`;$('fit-details').textContent=JSON.stringify(result,null,2);});
act('export-data',async()=>{const data=await api('/export');const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='synesthesia-research.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);status('Research export downloaded. Keep this private; it contains your source text and answers.');});
void run(init);
