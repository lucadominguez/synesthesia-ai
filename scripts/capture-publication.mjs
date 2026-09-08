import { chromium } from 'playwright';
import {mkdir,writeFile,readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const base=process.env.PREVIEW_URL;
if(!base) throw new Error('Set PREVIEW_URL to your real running reader. No fixture server is accepted.');
const out=resolve('docs/assets');
const frames=resolve(process.env.PREVIEW_FRAMES ?? '/tmp/synesthesia-publication-frames');
await mkdir(out,{recursive:true});await mkdir(frames,{recursive:true});
const source='At dusk, Mara opened a book beside the river. The bridge carried the last trains home. Each page joined a person to a place, an action to a consequence, a question to an answer. She watched the words change shape without changing what they said. Later, with the book closed, she tried to rebuild the scene from memory.';
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const context=await browser.newContext({viewport:{width:1280,height:1000},deviceScaleFactor:1});
const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
let bookId;
const evidence={source,source_sha256:createHash('sha256').update(source).digest('hex'),scope:'Authored fictional example rendered by the real app, not a retention case study',modes:[],frames:[]};
try {
 await page.goto(base+'/research');await page.waitForFunction(()=>document.querySelector('#research-status').textContent.includes('profile ready'));
 const real=await context.request.post(base+'/v1/research/presentation',{data:{text:source,neural:true},timeout:950000});
 const payload=await real.json();assert.equal(real.status(),200,JSON.stringify(payload));assert.equal(payload.neural.model.mode,'real');
 evidence.model=payload.neural.model;evidence.semantic_model=payload.semantic.model;
 await writeFile(out+'/example-response.json',JSON.stringify(payload.neural,null,2));
 await page.locator('#book-file').setInputFiles({name:'River at dusk.txt',mimeType:'text/plain',buffer:Buffer.from(source)});
 await page.getByRole('button',{name:'Import book',exact:true}).click();await page.waitForFunction(()=>document.querySelector('#book-select').value.length>0);
 bookId=await page.locator('#book-select').inputValue();
 await page.getByRole('button',{name:'Open reader',exact:true}).click();await page.waitForFunction(()=>document.querySelector('#book-reader').dataset.displayMode==='stable');
 const reader=page.locator('#book-reader');
 async function shot(mode) {
   assert.equal(await reader.textContent(),source);
   await page.evaluate(()=>document.fonts.ready);
   await reader.screenshot({path:out+'/'+mode+'.png',animations:'disabled'});
   const stats=await reader.evaluate(e=>({display_mode:e.dataset.displayMode,word_nodes:e.querySelectorAll('[data-family],[data-neural-span]').length,scroll_width:e.scrollWidth,client_width:e.clientWidth}));
   evidence.modes.push({mode,exact_text:true,file:mode+'.png',...stats});
 }
 await shot('stable');
 await page.locator('#book-compare').click();await shot('original');await page.locator('#book-compare').click();
 for(const mode of ['continuous','spatial']) {
   await page.locator('#book-mode').selectOption(mode);
   await page.waitForFunction(m=>document.querySelector('#book-reader').dataset.displayMode===m&&!document.querySelector('#book-compare').disabled,mode,{timeout:950000});
   await shot(mode);
 }
 await page.locator('#book-view').screenshot({path:out+'/reader-interface.png'});
 await page.locator('#book-mode').selectOption('stable');await page.waitForFunction(()=>document.querySelector('#book-reader').dataset.displayMode==='stable');
 await page.locator('#book-sensory [data-motion]').click();
 assert(await reader.evaluate(e=>e.getAnimations({subtree:true}).length)>0);
 const animationStarted=Date.now();
 for(let i=0;i<18;i++) {
   const name=`motion-${String(i).padStart(3,'0')}.png`;
   const elapsed_ms=Date.now()-animationStarted;
   await reader.screenshot({path:frames+'/'+name});
   evidence.frames.push({file:name,elapsed_ms});await page.waitForTimeout(250);
 }
 assert.equal(new Set(evidence.modes.map(x=>x.mode)).size,4);assert.equal(errors.length,0);
 await writeFile(out+'/example-provenance.json',JSON.stringify(evidence,null,2));
 console.log(JSON.stringify({model:evidence.model.mode,modes:evidence.modes,frames:evidence.frames.length,output:out}));
} finally {
 if(bookId){const del=await context.request.delete(base+'/v1/research/books/'+bookId);assert.equal(del.status(),200);const state=await(await context.request.get(base+'/v1/research/state')).json();assert.equal(state.books.length,0);assert.equal(state.studies.length,0);}
 await browser.close();
}
