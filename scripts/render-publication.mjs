import { chromium } from 'playwright';
import {readFile,writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const dir=resolve('docs/assets');
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1600,height:1000}});
try {
 for(const [name,height] of [['hero',800],['architecture',1040]]) {
   await page.setViewportSize({width:1600,height});
   await page.goto(pathToFileURL(dir+'/'+name+'.html').href);
   await page.evaluate(()=>document.fonts.ready);
   await page.screenshot({path:dir+'/'+name+'.png'});
 }
 const styles=`@font-face{font-family:F;src:url('../../apps/web/src/assets/fraunces-latin-full-normal.woff2')}@font-face{font-family:R;src:url('../../node_modules/@fontsource-variable/roboto-flex/files/roboto-flex-latin-full-normal.woff2')}*{box-sizing:border-box}body{margin:0;width:1440px;padding:52px;background:#f2efe5;color:#20322e;font-family:R,Arial}h1{font:52px F;margin:12px 0}p{font-size:23px;color:#576258;margin:10px 0 35px}.kicker{font-size:15px;letter-spacing:2px;color:#637363}section{background:#faf9f2;border:1px solid #d2d7c7;padding:25px 30px;margin:24px 0;border-radius:8px}h2{font:29px F;margin:0 0 15px;display:flex;justify-content:space-between;align-items:center}h2 span{font:16px R;color:#6b746a;letter-spacing:1px}img{display:block;width:100%;height:auto}footer{font-size:17px;color:#6b746a;margin-top:30px}`;
 const labels=[['original','01 / Original','UNCHANGED SOURCE'],['continuous','02 / Continuous prose','TRIBE + FRAUNCES'],['spatial','03 / Spatial typography','TRIBE + ROBOTO FLEX']];
 const html='<!doctype html><meta charset="utf-8"><title>Real renderer examples</title><style>'+styles+'</style><div class="kicker">ACTUAL APP OUTPUT / ONE AUTHORED EXAMPLE</div><h1>Same passage. Different encoding.</h1><p>These are real reader captures, not a redesigned mockup.</p>'+labels.map(([file,title,note])=>`<section><h2>${title}<span>${note}</span></h2><img src="${file}.png" alt="${title} rendering of the same passage"></section>`).join('')+'<footer>Layout and typography change. The source text does not. Retention improvement remains an open research question.</footer>';
 await writeFile(dir+'/comparison.html',html);
 await page.goto(pathToFileURL(dir+'/comparison.html').href);await page.evaluate(()=>document.fonts.ready);
 await page.waitForFunction(()=>[...document.images].every(i=>i.complete&&i.naturalWidth>0));
 await page.setViewportSize({width:1440,height:Math.ceil(await page.evaluate(()=>document.body.getBoundingClientRect().height))});
 await page.screenshot({path:dir+'/comparison.png',fullPage:true});
 console.log('Rendered hero.png, architecture.png and comparison.png');
} finally {await browser.close();}
