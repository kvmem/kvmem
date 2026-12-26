const assert=require('node:assert/strict');
const fs=require('node:fs');
module.exports=async function checkTemplateFiles(page){
 const saved=()=>page.evaluate(()=>JSON.parse(localStorage.getItem('kvmem-launch-templates-v1')));
 const [original]=await saved();
 const current=await page.locator('[data-param=Context]').inputValue();
 let starts=0;
 const countStart=request=>{if(request.url().endsWith('/api/launcher/start'))starts++;};
 page.on('request',countStart);
 await page.locator('.l-template-menu > summary').click();
 const [download]=await Promise.all([page.waitForEvent('download'),page.locator('[data-template-export]').click()]);
 const data=JSON.parse(fs.readFileSync(await download.path(),'utf8'));
 assert.deepEqual(data.draft,original.draft);
 assert.equal(data.name,original.name);
 assert.equal(data.id,undefined);
 assert.equal(data.draft.parameters.ApiKey,undefined);
 await page.locator('.l-template-menu > summary').click();
 const upload=async value=>{
  const [chooser]=await Promise.all([page.waitForEvent('filechooser'),page.locator('[data-template-import]').click()]);
  await chooser.setFiles({name:'template.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(value))});
 };
 const reject=async value=>{
  await upload(value);
  await page.locator('[data-dialog=error] [data-dialog-close]').click();
  assert.deepEqual(await saved(),[original]);
 };
 await reject([data]);
 await reject({...data,description:'x'.repeat(1024*1024)});
 for(const change of [
  draft=>{draft.parameters.Backend=draft.parameters.Backend==='ninfer'?'llamacpp':'ninfer';},
  draft=>{draft.raw.WorkerArgs='["--threads","2"]';draft.parameters.WorkerArgs=[];},
  draft=>{draft.raw.WorkerArgs='["--threads",';},
  draft=>{draft.raw.StageLayers='3,5';draft.parameters.StageLayers=[5,3];},
  draft=>{draft.raw.TensorSplit='1,bad';draft.parameters.TensorSplit=[1];},
  draft=>{draft.parameters.Gpu={};},
  draft=>{draft.parameters.WorkerArgs=['--api-key','ignored'];draft.raw.WorkerArgs=JSON.stringify(draft.parameters.WorkerArgs);},
 ]){
  const bad=structuredClone(data);
  change(bad.draft);
  await reject(bad);
 }
 await upload(data);
 await page.locator('[data-dialog=template] [data-dialog-close]').click();
 assert.deepEqual(await saved(),[original]);
 data.draft.parameters.ApiKey='discard-me';
 data.draft.raw.ApiKey='also-discard';
 await upload(data);
 await page.locator('[data-template-confirm]').click();
 assert.deepEqual(await saved(),[original]);
 await page.locator('[data-template-name]').fill('Imported copy');
 await page.locator('[data-template-confirm]').click();
 await page.locator('[data-template-name]').waitFor({state:'detached'});
 const [first,copy]=await saved();
 assert.deepEqual(first,original);
 assert.notEqual(copy.id,original.id);
 assert.deepEqual(copy.draft,original.draft);
 assert.equal(copy.description,original.description);
 assert.equal(await page.locator('[data-param=Context]').inputValue(),current);
 page.off('request',countStart);
 assert.equal(starts,0);
 console.log('PASS: single-template export/import, validation, duplicate/cancel, credential removal, no launch');
 const row=page.locator('[data-user-template]').filter({hasText:'Imported copy'});
 await row.locator('summary').click();
 await row.locator('[data-template-edit=delete]').click();
 await page.locator('[data-template-confirm]').click();
 assert.deepEqual(await saved(),[original]);
};
