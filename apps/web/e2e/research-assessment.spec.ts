import {expect,test} from '@playwright/test';

// Explicit UI-only fixture. Real HTTP lifecycle and clock gates are covered in pytest;
// no simulated participant or completion is inserted into any server database here.
test('delayed UI locks unaided responses first and persists separate self-ratings',async({page})=>{
  const study:any={id:'ui-only-fixture',title:'UI-only assessment fixture',track:'strict',days:1,status:'waiting',index:4,due_at:1000,
    trials:['plain','continuous','spatial','stable'].map((condition,index)=>({index,passage:index,condition,question:'Energy causes ____.',expected:'motion',active_seconds:40,seconds_required:40}))};
  const seen:string[]=[];
  await page.route('**/v1/research/**',async route=>{
    const path=new URL(route.request().url()).pathname;const body=route.request().postDataJSON() ?? {};
    let response:any;
    if(path.endsWith('/state')) response={profile:{trained:false},books:[],studies:[study],training:[],families:[],now:2000,fits:[]};
    else if(path.endsWith('/recall')) {expect(body.answer).toBe('Energy causes motion.');seen.push('unaided');Object.assign(study,{status:'answering',free_recall:body.answer});response=study;}
    else if(path.endsWith('/questions')) {expect(seen).toContain('unaided');response=study.trials.filter((t:any)=>t.answer===undefined).map((t:any)=>({index:t.index,prompt:t.question}));}
    else if(path.endsWith('/answer')) {expect(seen).toContain('unaided');Object.assign(study.trials[body.index],{answer:body.answer,score:Number(body.answer==='motion'),confidence:body.confidence});if(study.trials.every((t:any)=>t.answer!==undefined))study.status='complete';response=study;}
    else if(path.endsWith('/self-rate')) {study.self_report=body;response=study;}
    else {throw new Error('Unexpected UI fixture request '+path);}
    await route.fulfill({json:response});
  });
  await page.goto('/research');
  await page.getByRole('button',{name:'Take delayed assessment'}).click();
  await page.getByLabel('Unaided recall',{exact:true}).fill('Energy causes motion.');
  await page.getByLabel('Explain relationships and evidence').fill('The claim connects energy to movement.');
  await page.getByLabel('Apply an idea to a new situation').fill('A motor converts energy into motion.');
  await page.getByRole('button',{name:'Lock unaided responses'}).click();
  for(let i=0;i<4;i++){await page.getByLabel('Missing source word or number').fill('motion');await page.getByRole('button',{name:'Lock answer',exact:true}).click();}
  await expect(page.locator('#assessment-body')).toContainText('measured delayed outcomes');
  await page.getByLabel('Unaided recall self-rating, 0–100').fill('23');
  await page.getByLabel('Comprehension self-rating, 0–100').fill('67');
  await page.getByLabel('Application self-rating, 0–100').fill('41');
  await page.getByLabel('Unsupported details noticed').fill('2');
  await page.getByRole('button',{name:'Save separate self-ratings'}).click();
  await expect(page.locator('#research-status')).toContainText('Self-ratings saved');
  await page.reload();await page.getByRole('button',{name:'Review measured results'}).click();
  await expect(page.getByLabel('Unaided recall self-rating, 0–100')).toHaveValue('23');
  await expect(page.getByLabel('Unsupported details noticed')).toHaveValue('2');
});

test('an already consumed exposure can be acknowledged without rereading',async({page})=>{
  const study:any={id:'consumed-ui-fixture',title:'Consumed exposure fixture',status:'reading',index:3,track:'strict',days:1,trials:[0,1,2,3].map(index=>({index,passage:index,condition:'plain',active_seconds:40,seconds_required:40,started_at:1}))};
  await page.route('**/v1/research/**',async route=>{
    const path=new URL(route.request().url()).pathname;
    if(path.endsWith('/finish')){study.status='waiting';study.index=4;study.due_at=90000;await route.fulfill({json:study});return;}
    expect(path).toMatch(/\/state$/);
    await route.fulfill({json:{profile:{trained:false},books:[],studies:[study],training:[],now:2000,fits:[]}});
  });
  await page.goto('/research');
  await page.getByRole('button',{name:'Record completed exposure'}).click();
  await expect(page.locator('#study-list')).toContainText('waiting');
  await expect(page.locator('#book-reader')).toBeEmpty();
});
