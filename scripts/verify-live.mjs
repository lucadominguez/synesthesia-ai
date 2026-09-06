import {chromium} from 'playwright';
import AxeBuilder from '@axe-core/playwright';
import {writeFile, mkdir} from 'node:fs/promises';
import assert from 'node:assert/strict';
const url=process.env.VERIFY_URL ?? 'http://127.0.0.1:8011';
const out=process.env.VERIFY_OUT ?? '/tmp/synesthesia-verification';
await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const context=await browser.newContext({viewport:{width:1440,height:1000},reducedMotion:'reduce'});
const page=await context.newPage();
const errors=[];
page.on('pageerror',e=>errors.push(e.message));
const evidence={url,cases:[],responsive:[],errors};
try {
  await page.goto(url);
  const cases=[
    'Fire burns crimson. Ice freezes blue. A violin whispers softly while thunder shakes the mountains.',
    'hello world',
    "Hello 👩‍🔬 café é.\nCan't stop... <img src=x onerror=alert(1)>",
    "When the city went quiet, Mira heard rain ticking against the window. She imagined warm sunlight crossing a field, then opened the book and returned to the unfinished sentence.",
    "A copper train crossed the valley at sunrise. Behind the glass, a child traced the river with one finger while an old musician remembered a melody. Nothing moved inside the station except a loose page turning in the warm wind."
  ];
  for (const [index,source] of cases.entries()) {
    if (!await page.locator('#editor').evaluate(e=>e.open)) await page.locator('#editor summary').click();
    await page.locator('#source').fill(source);
    const started=Date.now();
    const pending=page.waitForResponse(r=>r.url().endsWith('/v1/analyze'),{timeout:950000});
    await page.locator('#analyze').click();
    const estimateAtStart=await page.locator('#inference-estimate').textContent();
    if (index===4) await page.screenshot({path:`${out}/analyzing.png`,fullPage:true});
    assert.equal(await page.locator('#reader').textContent(),source,'source must remain readable during inference');
    const response=await pending;
    const inferenceSeconds=(Date.now()-started)/1000;
    const body=await response.json();
    await writeFile(`${out}/response-${index}.json`,JSON.stringify(body,null,2));
    assert.equal(response.status(),200,JSON.stringify(body));
    await page.waitForFunction(()=>document.querySelector('#status').textContent==='Neural typography applied.',{},{timeout:15000});
    assert.equal(await page.locator('#reader').textContent(),source);
    assert.equal(await page.locator('#reader img, #reader canvas, #reader svg').count(),0);
    assert.equal(body.model.input_protocol,'text-only-1s-word-1.0.0');
    assert.equal(body.model.mode,'real');
    assert.equal(await page.locator('#provenance').evaluate(e=>e.open),false);
    assert.equal(await page.locator('#result-title').textContent(),'Neural text');
    // This legacy verifier explicitly exercises the earlier glyph renderer.
    await page.locator('#display-mode').selectOption('synaesthetic');
    await page.waitForFunction(()=>document.querySelector('#reader').dataset.displayMode==='synaesthetic' && !document.querySelector('#display-mode').disabled);
    assert.equal(await page.locator('#reader').getAttribute('data-display-mode'),'synaesthetic');
    assert.equal(body.provenance.length,body.spans.length);
    const hashes=new Set(body.provenance.map(s=>s.word_prediction_sha256));
    if(index===1) assert.equal(hashes.size,2,'hello/world must have distinct real bins');
    const renderedGlyphs='#reader [data-neural-glyph], #reader [data-neural-span]:not(:has([data-neural-glyph]))';
    const metrics=await page.locator(renderedGlyphs).evaluateAll(spans=>{
      const canvas=document.createElement('canvas'); canvas.width=canvas.height=1;
      const ctx=canvas.getContext('2d');
      const rgb=css=>{ctx.fillStyle=css;ctx.fillRect(0,0,1,1);return [...ctx.getImageData(0,0,1,1).data].slice(0,3);};
      const lum=v=>v.map(x=>x/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4).reduce((s,v,i)=>s+v*[.2126,.7152,.0722][i],0);
      const bg=lum(rgb(getComputedStyle(document.documentElement).backgroundColor));
      return spans.map(s=>{const c=getComputedStyle(s),l=lum(rgb(c.color)); return {text:s.textContent,color:c.color,weight:Number(c.fontWeight),font:c.fontFamily,axes:c.fontVariationSettings,fontSize:c.fontSize,animation:c.animationName,contrast:(Math.max(bg,l)+.05)/(Math.min(bg,l)+.05)};});
    });
    assert(metrics.every(m=>m.contrast>=4.5),'all neural text must meet 4.5:1 contrast');
    assert(metrics.every(m=>m.animation==='none'));
    await page.evaluate(()=>document.fonts.ready);
    const cdp=await context.newCDPSession(page);
    await cdp.send('DOM.enable'); await cdp.send('CSS.enable');
    const {root}=await cdp.send('DOM.getDocument');
    const {nodeId}=await cdp.send('DOM.querySelector',{nodeId:root.nodeId,selector:renderedGlyphs});
    const fonts=await cdp.send('CSS.getPlatformFontsForNode',{nodeId});
    assert(fonts.fonts.some(f=>f.isCustomFont && f.glyphCount>0),'bundled variable font must actually render glyphs');
    await cdp.detach();
    await page.screenshot({path:`${out}/neural-${index}.png`,fullPage:true});
    await page.locator('#reader').screenshot({path:`${out}/text-neural-${index}.png`});
    await page.locator(renderedGlyphs).first().click();
    assert.equal(await page.locator('#provenance').evaluate(e=>e.open),false);
    assert(await page.locator('#reader').evaluate(e=>e.getBoundingClientRect().top<innerHeight));
    await page.locator('#compare').click();
    assert.equal(await page.locator('#reader').textContent(),source);
    assert(await page.locator('#reader').evaluate(e=>e.classList.contains('plain-view')));
    assert.equal(await page.locator(renderedGlyphs).evaluateAll(es=>new Set(es.map(e=>getComputedStyle(e).color)).size),1);
    assert(await page.locator(renderedGlyphs).evaluateAll(es=>es.every(e=>getComputedStyle(e).fontVariationSettings==='normal')));
    assert.equal(await page.locator('#reader').evaluate(e=>{const r=document.createRange();r.selectNodeContents(e);const s=window.getSelection();s.removeAllRanges();s.addRange(r);const text=s.toString();s.removeAllRanges();return text;}),source);
    await page.screenshot({path:`${out}/original-${index}.png`,fullPage:true});
    await page.locator('#reader').screenshot({path:`${out}/text-original-${index}.png`});
    await page.locator('#compare').click();
    await page.locator('#provenance summary').click();
    await page.locator('#inspect-word').selectOption(body.spans.at(-1).provenance_id);
    assert((await page.locator('#provenance pre').textContent()).includes(body.spans.at(-1).text));
    const axe = await new AxeBuilder({page}).analyze();
    await writeFile(`${out}/accessibility-${index}.json`,JSON.stringify(axe,null,2));
    assert.equal(axe.violations.length,0,JSON.stringify(axe.violations.map(v=>({id:v.id,nodes:v.nodes.map(n=>n.target)}))));
    await page.locator('#provenance summary').click();
    evidence.cases.push({source,inferenceSeconds,estimateAtStart,seconds:(Date.now()-started)/1000,spans:body.spans.length,uniquePredictionHashes:hashes.size,cache:body.cache,fonts:fonts.fonts,metrics});
    if(index===0){
      assert(new Set(metrics.map(m=>m.color)).size>=8);
      assert(Math.max(...metrics.map(m=>m.weight))-Math.min(...metrics.map(m=>m.weight))>=80);
    }
  }
  // Actual same-source cache hit, not a fixture response or browser interception.
  const source=cases.at(-1);
  const started=Date.now();
  const repeated=await page.request.post(`${url}/v1/analyze`,{data:{text:source,motion:false}});
  assert.equal(repeated.status(),200);
  const cached=await repeated.json(); assert.equal(cached.cache.hit,true);
  evidence.cachedSeconds=(Date.now()-started)/1000;
  for(const width of [320,768,1024,1440]){
    await page.setViewportSize({width,height:1000});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),'viewport overflow');
    await page.screenshot({path:`${out}/responsive-${width}.png`,fullPage:true});
    evidence.responsive.push(width);
  }
  assert.equal(errors.length,0);
} finally {
  await writeFile(`${out}/browser-evidence.json`,JSON.stringify(evidence,null,2));
  await browser.close();
}
console.log(JSON.stringify({cases:evidence.cases.map(({source,metrics,...r})=>({...r,minimumContrast:Math.min(...metrics.map(m=>m.contrast)),weightRange:[Math.min(...metrics.map(m=>m.weight)),Math.max(...metrics.map(m=>m.weight))]})),responsive:evidence.responsive,cachedSeconds:evidence.cachedSeconds,errors},null,2));
