import {chromium} from 'playwright';
import {build} from 'esbuild';
import AxeBuilder from '@axe-core/playwright';
import {mkdir,writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
const url=process.env.VERIFY_URL ?? 'http://127.0.0.1:18012';
const out=process.env.VERIFY_OUT ?? '/tmp/synesthesia-memory-evidence';
await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const context=await browser.newContext({viewport:{width:1440,height:1000}});
const page=await context.newPage(), errors=[];
page.on('pageerror',e=>errors.push(e.message));
const evidence={url,verified_at:new Date().toISOString(),scope:'Software verification, authored text, no human retention outcomes',errors,responsive:[]};
try {
  await page.goto(url+'/research');
  await page.waitForFunction(()=>document.querySelector('#research-status').textContent.includes('profile ready'));
  const source='Energy moves matter. Living cells grow. People remember earlier events. Numbers measure distant places.';
  const started=Date.now();
  const real=await context.request.post(url+'/v1/research/presentation',{data:{text:source,neural:true},timeout:950000});
  const payload=await real.json();
  assert.equal(real.status(),200,JSON.stringify(payload));
  assert.equal(payload.neural.model.mode,'real');
  assert.equal(payload.neural.research_features.values.length,32);
  assert(payload.neural.research_features.values.every(Number.isFinite));
  evidence.real_inference={seconds:(Date.now()-started)/1000,model:payload.neural.model,projection:payload.neural.research_features,semantic_model:payload.semantic.model};
  await writeFile(out+'/real-response.json',JSON.stringify(payload,null,2));
  await page.locator('#book-file').setInputFiles({name:'Software verification source.txt',mimeType:'text/plain',buffer:Buffer.from(source)});
  await page.getByRole('button',{name:'Import book',exact:true}).click();
  await page.waitForFunction(()=>document.querySelector('#book-select').value.length>0);
  await page.getByRole('button',{name:'Open reader',exact:true}).click();
  await page.waitForFunction(()=>document.querySelector('#book-reader').dataset.displayMode==='stable');
  assert.equal(await page.locator('#book-reader').textContent(),source);
  await page.evaluate(()=>document.fonts.ready);
  const cdp=await context.newCDPSession(page);await cdp.send('DOM.enable');await cdp.send('CSS.enable');
  const {root}=await cdp.send('DOM.getDocument');const {nodeId}=await cdp.send('DOM.querySelector',{nodeId:root.nodeId,selector:'#book-reader [data-family]'});
  evidence.fonts=(await cdp.send('CSS.getPlatformFontsForNode',{nodeId})).fonts;
  assert(evidence.fonts.some(f=>f.isCustomFont && f.glyphCount>0));await cdp.detach();
  await page.locator('#book-sensory [data-motion]').click();
  assert(await page.locator('#book-reader').evaluate(e=>e.getAnimations({subtree:true}).length)>0);
  await page.locator('#book-sensory [data-sound]').click();
  await page.waitForFunction(()=>document.querySelector('#book-sensory').dataset.audioState==='playing');
  for(const width of [1440,1024,768,320]) {
    await page.setViewportSize({width,height:1000});
    await page.locator('#book-view').scrollIntoViewIfNeeded();
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    const path=out+`/stable-${width}.png`;await page.screenshot({path,fullPage:true});
    evidence.responsive.push({width,screenshot:path,exact_text:await page.locator('#book-reader').textContent()===source});
  }
  await page.locator('#book-compare').click();
  assert.equal(await page.locator('#book-sensory [data-sound]').getAttribute('aria-pressed'),'false');
  assert.equal(await page.locator('#book-reader').evaluate(e=>e.getAnimations({subtree:true}).length),0);
  await page.locator('#book-compare').click();
  await page.emulateMedia({reducedMotion:'reduce'});
  await page.locator('#book-sensory [data-motion]').click();
  assert.equal(await page.locator('#book-sensory [data-motion]').getAttribute('aria-pressed'),'false');
  const bundle=await build({stdin:{contents:`import {createScore,scheduleScore} from './apps/web/src/sensory.ts';window.verifyAudio=async()=>{const c=new OfflineAudioContext(1,48000*4,48000);const gain=c.createGain();gain.gain.value=.08;gain.connect(c.destination);scheduleScore(c,createScore([{family:'matter',signal:.3},{family:'life',signal:-.2}]),gain,0);const rendered=await c.startRendering();return Array.from(rendered.getChannelData(0));};`,resolveDir:process.cwd()},bundle:true,write:false,format:'iife'});
  await page.addScriptTag({content:bundle.outputFiles[0].text});
  const samples=await page.evaluate(()=>window.verifyAudio());
  const peak=Math.max(...samples.slice(0,96000).map(Math.abs));
  const rms=Math.sqrt(samples.reduce((n,x)=>n+x*x,0)/samples.length);
  assert(peak>0 && peak<.02 && rms>0);
  assert(samples.slice(-24000).every(x=>Math.abs(x)<1e-7));
  const wav=Buffer.alloc(44+samples.length*2);wav.write('RIFF');wav.writeUInt32LE(wav.length-8,4);wav.write('WAVEfmt ',8);wav.writeUInt32LE(16,16);wav.writeUInt16LE(1,20);wav.writeUInt16LE(1,22);wav.writeUInt32LE(48000,24);wav.writeUInt32LE(96000,28);wav.writeUInt16LE(2,32);wav.writeUInt16LE(16,34);wav.write('data',36);wav.writeUInt32LE(samples.length*2,40);samples.forEach((s,i)=>wav.writeInt16LE(Math.round(Math.max(-1,Math.min(1,s))*32767),44+i*2));
  await writeFile(out+'/actual-web-audio.wav',wav);
  evidence.audio={sample_rate:48000,samples:samples.length,peak,rms,ends_silent:true,wav:out+'/actual-web-audio.wav'};
  // Each approved direction uses the real response cache, never a network fixture.
  evidence.neural_directions=[];
  for (const mode of ['continuous','spatial']) {
    await page.setViewportSize({width:1440,height:1000});
    await page.locator('#book-mode').selectOption(mode);
    await page.waitForFunction(m=>document.querySelector('#book-reader').dataset.displayMode===m && !document.querySelector('#book-compare').disabled,mode,{timeout:950000});
    assert.equal(await page.locator('#book-reader').textContent(),source);
    await page.evaluate(()=>document.fonts.ready);
    const session=await context.newCDPSession(page);await session.send('DOM.enable');await session.send('CSS.enable');
    const {root:doc}=await session.send('DOM.getDocument');
    const {nodeId:wordId}=await session.send('DOM.querySelector',{nodeId:doc.nodeId,selector:'#book-reader [data-neural-glyph], #book-reader [data-neural-span]'});
    const faces=(await session.send('CSS.getPlatformFontsForNode',{nodeId:wordId})).fonts;
    assert(faces.some(f=>f.isCustomFont && f.glyphCount>0));await session.detach();
    for(const width of [1440,320]) {
      await page.setViewportSize({width,height:1000});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      await page.screenshot({path:out+`/${mode}-${width}.png`,fullPage:true});
    }
    evidence.neural_directions.push({mode,exact_source:true,fonts:faces});
  }
  await page.locator('#book-mode').selectOption('stable');
  await page.waitForFunction(()=>document.querySelector('#book-reader').dataset.displayMode==='stable' && !document.querySelector('#book-compare').disabled);
  const axe=await new AxeBuilder({page}).analyze();evidence.accessibility=axe.violations.map(v=>({id:v.id,impact:v.impact,nodes:v.nodes.map(n=>n.target)}));
  assert.equal(evidence.accessibility.length,0,JSON.stringify(evidence.accessibility));
  assert.equal(errors.length,0,JSON.stringify(errors));
  const verificationBook=await page.locator('#book-select').inputValue();
  const deleted=await context.request.delete(url+'/v1/research/books/'+verificationBook);
  assert.equal(deleted.status(),200);
  const clean=await (await context.request.get(url+'/v1/research/state')).json();
  assert.equal(clean.books.length,0);assert.equal(clean.studies.length,0);assert.equal(clean.fits.length,0);
  evidence.verification_profile_cleanup={books:clean.books.length,studies:clean.studies.length,fits:clean.fits.length};
  await writeFile(out+'/evidence.json',JSON.stringify(evidence,null,2));
  console.log(JSON.stringify(evidence,null,2));
} finally {await browser.close();}
