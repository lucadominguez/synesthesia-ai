import {chromium} from 'playwright';
import AxeBuilder from '@axe-core/playwright';
import {mkdir, writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
const url = process.env.VERIFY_URL ?? 'http://127.0.0.1:8000';
const out = process.env.VERIFY_OUT ?? 'artifacts/verification/integrated-directions-1.0';
await mkdir(out, {recursive:true});
const evidence = {schema_version:1, url, verified_at:new Date().toISOString(), cases:[], errors:[], status:'running'};
const browser = await chromium.launch({headless:true, args:['--no-sandbox']});
const context = await browser.newContext({viewport:{width:1440,height:1000}, reducedMotion:'reduce'});
const page = await context.newPage();
page.on('pageerror', e=>evidence.errors.push(e.message));
let analysisRequests = 0;
page.on('request', r=>{if (r.url().endsWith('/v1/analyze')) analysisRequests++;});
const save = () => writeFile(`${out}/browser-evidence.json`, JSON.stringify(evidence,null,2));
const glyphSelector = '#reader [data-neural-glyph], #reader [data-neural-span]:not(:has([data-neural-glyph]))';
try {
  assert.equal((await page.goto(url)).status(),200);
  assert.equal(await page.locator('#display-mode').inputValue(),'continuous');
  const sources = [
    'Beyond the station, a silver river caught the last sunlight. The violin fell silent, and a woman folded her letter beside the window. Outside, rain softened the footsteps on the empty platform.',
    'hello world',
    'Hello 👩‍🔬 café é.\nThe rain is quiet. <img src=x onerror=alert(1)>'
  ];
  for (const [index,source] of sources.entries()) {
    if (!await page.locator('#editor').evaluate(e=>e.open)) await page.locator('#editor summary').click();
    await page.locator('#source').fill(source);
    const started = Date.now();
    const beforeRequests = analysisRequests;
    const pending = page.waitForResponse(r=>r.url().endsWith('/v1/analyze'),{timeout:950000});
    await page.locator('#analyze').click();
    assert.equal(await page.locator('#reader').textContent(),source);
    const response = await pending;
    const body = await response.json();
    assert.equal(response.status(),200,JSON.stringify(body));
    assert.equal(body.model.mode,'real');
    assert.equal(body.model.input_protocol,'text-only-1s-word-1.0.0');
    await writeFile(`${out}/response-${index}.json`,JSON.stringify(body,null,2));
    await page.waitForFunction(()=>document.querySelector('#status').textContent==='Neural typography applied.',null,{timeout:15000});
    const record = {source, inference_seconds:(Date.now()-started)/1000, prediction_hash:body.model.prediction_sha256, cache:body.cache, word_predictions:body.spans.length, modes:[]};
    for (const mode of ['continuous','spatial']) {
      await page.locator('#display-mode').selectOption(mode);
      await page.waitForFunction(mode=>document.querySelector('#reader').dataset.displayMode===mode && !document.querySelector('#display-mode').disabled,mode);
      assert.equal(await page.locator('#reader').textContent(),source);
      assert.equal(await page.locator('#reader img, #reader svg, #reader canvas').count(),0);
      assert.equal(await page.locator('#reader [data-neural-span]').count(),body.spans.length);
      const metrics = await page.locator(glyphSelector).evaluateAll(elements=>{
        const c=document.createElement('canvas').getContext('2d');
        const rgb=color=>{c.fillStyle=color;c.fillRect(0,0,1,1);return [...c.getImageData(0,0,1,1).data].slice(0,3);};
        const lum=rgb=>rgb.map(x=>x/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4).reduce((s,v,i)=>s+v*[.2126,.7152,.0722][i],0);
        const bg=lum(rgb(getComputedStyle(document.documentElement).backgroundColor));
        return elements.map(e=>{const s=getComputedStyle(e), l=lum(rgb(s.color));return {text:e.textContent, font:s.fontFamily,axes:s.fontVariationSettings,weight:Number(s.fontWeight),size:s.fontSize,animation:s.animationName,contrast:(Math.max(bg,l)+.05)/(Math.min(bg,l)+.05)};});
      });
      assert(metrics.length>0);
      assert(metrics.every(m=>m.animation==='none' && m.contrast>=4.5),'contrast or motion failure');
      const cdp = await context.newCDPSession(page);
      await cdp.send('DOM.enable'); await cdp.send('CSS.enable');
      const {root} = await cdp.send('DOM.getDocument');
      const {nodeId} = await cdp.send('DOM.querySelector',{nodeId:root.nodeId,selector:glyphSelector});
      const {fonts} = await cdp.send('CSS.getPlatformFontsForNode',{nodeId});
      assert(fonts.some(f=>f.isCustomFont && f.glyphCount>0 && f.familyName.toLowerCase().includes(mode==='continuous'?'fraunces':'roboto')),'intended font must actually draw text');
      await cdp.detach();
      const copied = await page.locator('#reader').evaluate(e=>{
        const range=document.createRange();range.selectNodeContents(e);
        const s=getSelection();s.removeAllRanges();s.addRange(range);
        const clipboardData=new DataTransfer();e.dispatchEvent(new ClipboardEvent('copy',{bubbles:true,cancelable:true,clipboardData}));
        s.removeAllRanges();return clipboardData.getData('text/plain');
      });
      assert.equal(copied,source,'copy must exclude layout line breaks');
      for (const width of [320,768,1024,1440]) {
        await page.setViewportSize({width,height:1000});
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),`overflow ${mode} ${width}`);
        if (index===0 && [320,1440].includes(width)) await page.screenshot({path:`${out}/${mode}-${width}.png`,fullPage:true});
      }
      if (index===1) await page.locator('#reader').screenshot({path:`${out}/${mode}-hello.png`});
      const axe=await new AxeBuilder({page}).analyze();
      assert.equal(axe.violations.length,0,JSON.stringify(axe.violations.map(v=>({id:v.id,targets:v.nodes.map(n=>n.target)}))));
      await page.locator('#compare').click();
      assert.equal(await page.locator('#reader').textContent(),source);
      assert(await page.locator(glyphSelector).evaluateAll(es=>es.every(e=>getComputedStyle(e).fontVariationSettings==='normal')));
      assert(await page.locator('#reader [data-neural-phrase]').evaluateAll(es=>es.every(e=>getComputedStyle(e).display==='inline')));
      await page.locator('#compare').click();
      record.modes.push({mode,fonts,metrics,accessibility_violations:axe.violations.length,copy_exact:true,responsive_widths:[320,768,1024,1440]});
    }
    assert.equal(analysisRequests-beforeRequests,1,'switching must never repeat inference');
    evidence.cases.push(record); await save();
  }
  assert.equal(evidence.cases.length,3); assert.equal(evidence.errors.length,0);
  evidence.status='passed';
} catch (error) {
  evidence.status='failed'; evidence.errors.push(error.stack); throw error;
} finally { await save(); await browser.close(); }
console.log(JSON.stringify({status:evidence.status,cases:evidence.cases.length,analysisRequests,modes:evidence.cases.map(c=>({source:c.source,inference_seconds:c.inference_seconds,modes:c.modes.map(m=>({mode:m.mode,fonts:m.fonts,minimum_contrast:Math.min(...m.metrics.map(x=>x.contrast))}))})),errors:evidence.errors},null,2));
