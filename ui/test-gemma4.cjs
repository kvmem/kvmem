/* Unified PolyStrata preset auto-adapts across Qwen4, Qwen3.5/3.6, Gemma 4 and Inkling 2; no worker is started. */
const assert=require('node:assert/strict');
module.exports=async({browser,base,info})=>{
 const context=await browser.newContext({viewport:{width:1440,height:1100}});
 try{
  const page=await context.newPage(),errors=[],inspections=[];
  page.on('pageerror',error=>errors.push(error.message));
  const parameters={...info.draft.parameters,QueryMaxTokens:512,QueryReplayMaxTokens:2048,Backend:'polystrata',Model:'',Gpu:'GPU-gemma-fixture',SpeculativeMode:'none',DraftTokens:0,DraftPolicy:'fixed',NgramDrafts:0,KvType:'f16'};
  const gpus=[
   {uuid:parameters.Gpu,name:'Fixture GPU 8GB',memory_mib:'8151',vendor:'nvidia'},
   {uuid:'GPU-gemma-fixture-16gb',name:'Fixture GPU 16GB',memory_mib:'16384',vendor:'nvidia'},
   {uuid:'GPU-gemma-fixture-6gb',name:'Fixture GPU 6GB',memory_mib:'6144',vendor:'nvidia'}
  ];
  await page.route('**/api/launcher/info',r=>r.fulfill({json:{...info,model_inspection_version:1,gpus,status:{state:'stopped'},draft:{schema_version:1,parameters}}}));
  await page.route('**/api/launcher/status',r=>r.fulfill({json:{state:'stopped'}}));
  let busyOnce=true, releaseSlow=null;
  await page.route('**/api/launcher/inspect-model',async r=>{
   const p=r.request().postDataJSON().parameters;inspections.push(p);
   const m=String(p.Model||'').toLowerCase();
   if(m.includes('qwen4-slow')&&!releaseSlow){
    await new Promise(resolve=>{releaseSlow=resolve;});
    return r.fulfill({json:{schema_version:1,can_start:true,status:'ready',model:{architecture:'qwen4exp',kv_types:['f16','q8_0']},features:{mtp:'present'}}});
   }
   if(m.includes('qwen4-busy')&&busyOnce){
    busyOnce=false;
    return r.fulfill({json:{schema_version:1,can_start:true,status:'unchecked',checks:[]}});
   }
   if(m.includes('qwen4-vision'))return r.fulfill({json:{schema_version:1,can_start:true,status:'ready',model:{architecture:'qwen4exp',kv_types:['f16','q8_0'],vision_auto_ready:true,vision_overlay_supported:true},features:{mtp:'present',dmtp:'present',vision:'present'}}});
   if(m.includes('qwen4-dmtp'))return r.fulfill({json:{schema_version:1,can_start:true,status:'ready',model:{architecture:'qwen4exp',kv_types:['f16','q8_0']},features:{mtp:'present',dmtp:'present'}}});
   if(m.includes('qwen4'))return r.fulfill({json:{schema_version:1,can_start:true,status:'ready',model:{architecture:'qwen4exp',kv_types:['f16','q8_0','nvfp4']},features:{mtp:'present'}}});
   if(m.includes('qwen'))return r.fulfill({json:{schema_version:1,can_start:true,status:'ready',model:{architecture:'qwen35moe',kv_types:['f16','q8_0']},features:{mtp:'present'}}});
   if(m.includes('inkling'))return r.fulfill({json:{schema_version:1,can_start:true,status:'ready',model:{architecture:'inkling2_loop',kv_types:['f16','fp8','q8_0','q4_0']},features:{mtp:'external'}}});
   return r.fulfill({json:{schema_version:1,can_start:p.KvType!=='q8_0',status:p.KvType==='q8_0'?'blocked':'ready',model:{architecture:'gemma4',kv_types:['f16','int8','int8k']},features:{mtp:'unsupported'}}});
  });
  await page.goto(base+'/monitor/#config');
  await page.locator('[data-param=Backend]').waitFor();
  assert.ok((await page.locator('[data-preset=polystrata-default]').textContent()).includes('Qwen4'));
  await page.locator('[data-preset=polystrata-default]').click();
  const f=name=>page.locator(`[data-param=${name}]`);
  assert.equal(await f('Budget').inputValue(),'16384');
  assert.equal(await f('Reserve').inputValue(),'2048');
  assert.equal(await f('Prefill').inputValue(),'1024');
  assert.equal(await f('HostMiB').inputValue(),'12288');
  assert.equal(await f('KvType').inputValue(),'q8_0');
  assert.equal(await f('ThinkingMode').inputValue(),'on');
  assert.equal(await f('SpeculativeMode').inputValue(),'none');
  assert.equal(await f('DraftTokens').inputValue(),'0');
  await f('Model').fill('C:/fixture/gemma.gguf');
  const health=state=>page.waitForFunction(expected=>document.querySelector('[data-model-health]')?.dataset.state===expected,state);
  await page.waitForFunction(()=>document.querySelector('[data-param=KvType]')?.value==='f16'&&document.querySelector('[data-model-health]')?.dataset.state==='ready');
  assert.equal(inspections.at(-1).KvType,'f16');
  await f('KvType').selectOption('int8k');
  await health('ready');assert.equal(inspections.at(-1).KvType,'int8k');
  await f('Model').fill('C:/fixture/qwen.gguf');
  await page.waitForFunction(()=>document.querySelector('[data-param=KvType]')?.value==='q8_0'&&document.querySelector('[data-param=SpeculativeMode]')?.value==='mtp'&&document.querySelector('[data-model-health]')?.dataset.state==='ready');
  assert.equal(await f('DraftTokens').inputValue(),'3');
  await f('Model').fill('C:/fixture/qwen4.gguf');
  await page.waitForFunction(()=>document.querySelector('[data-param=KvType]')?.value==='q8_0'&&document.querySelector('[data-param=SpeculativeMode]')?.value==='mtp'&&document.querySelector('[data-model-health]')?.dataset.state==='ready');
  assert.equal(await f('DraftTokens').inputValue(),'3');
  await f('KvType').selectOption('nvfp4');
  await health('ready');assert.equal(inspections.at(-1).KvType,'nvfp4');
  await f('Model').fill('C:/fixture/inkling.gguf');
  await page.waitForFunction(()=>document.querySelector('[data-param=SpeculativeMode]')?.value==='none'&&document.querySelector('[data-model-health]')?.dataset.state==='ready');
  assert.equal(await f('KvType').inputValue(),'q8_0');assert.equal(await f('DraftTokens').inputValue(),'0');
  await f('KvType').selectOption('q4_0');
  assert.equal(await f('KvType').inputValue(),'q4_0');
  await page.locator('#launch-tab-1').click();
  await f('SpeculativeMode').selectOption('mtp');
  assert.equal(await f('DraftModel').isEnabled(),true);
  await f('DraftModel').fill('C:/fixture/dspark.gguf');
  await page.locator('[data-preset=polystrata-default]').click();
  assert.equal(await f('DraftModel').inputValue(),'','default preset drops stale DraftModel so embedded MTP can auto-enable');
  await page.locator('#launch-tab-1').click();
  await f('SpeculativeMode').selectOption('mtp');
  assert.equal(await f('DraftModel').isEnabled(),true);
  await f('DraftModel').fill('C:/fixture/dspark.gguf');
  await page.locator('[data-preset=polystrata-quality]').click();
  assert.equal(await f('DraftModel').inputValue(),'','quality preset also drops stale DraftModel');
  assert.equal(await f('Budget').inputValue(),'32768');
  assert.equal(await f('Reserve').inputValue(),'4096');
  assert.equal(await f('SinkTokens').inputValue(),'8192');
  assert.equal(await f('RecentTokens').inputValue(),'8192');
  assert.equal(await f('RetainedSessions').inputValue(),'3');
  assert.equal(await f('CacheMinTokens').inputValue(),'2048');
  assert.equal(await f('Prefill').inputValue(),'2048');
  await page.locator('[data-preset=polystrata-default]').click();
  assert.equal(await f('SinkTokens').inputValue(),'');
  assert.equal(await f('RecentTokens').inputValue(),'');
  assert.equal(await f('RetainedSessions').inputValue(),'1');
  assert.equal(await f('CacheMinTokens').inputValue(),'0');
  await f('Model').fill('C:/fixture/qwen4-slow.gguf');
  await page.waitForFunction(()=>document.querySelector('[data-model-health]')?.dataset.state==='checking');
  assert.equal(await page.locator('[data-action=start]').isDisabled(),true,'start waits while unadapted PolyStrata model is inspecting');
  await page.waitForFunction(()=>typeof window!=='undefined');
  while(!releaseSlow)await new Promise(r=>setTimeout(r,20));
  releaseSlow();
  await page.waitForFunction(()=>document.querySelector('[data-param=SpeculativeMode]')?.value==='mtp'&&document.querySelector('[data-model-health]')?.dataset.state==='ready');
  assert.equal(await page.locator('[data-action=start]').isEnabled(),true);
  await f('Model').fill('C:/fixture/qwen4-busy.gguf');
  await page.locator('[data-preset=polystrata-default]').click();
  await page.waitForFunction(()=>document.querySelector('[data-param=SpeculativeMode]')?.value==='mtp'&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  assert.equal(await f('DraftTokens').inputValue(),'3');
  await page.locator('[data-preset=polystrata-quality]').click();
  await page.waitForFunction(()=>document.querySelector('[data-param=SpeculativeMode]')?.value==='mtp'&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  assert.equal(await f('DraftTokens').inputValue(),'3');
  // VRAM-aware DMTP auto-adaptation: <= 8 GB stays on MTP-3, >= 10 GB auto-enables DMTP-7, manual override sticks.
  await f('Model').fill('C:/fixture/qwen4-dmtp.gguf');
  await page.locator('[data-preset=polystrata-quality]').click();
  await page.waitForFunction(()=>document.querySelector('[data-param=SpeculativeMode]')?.value==='mtp'&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  assert.equal(await f('DraftTokens').inputValue(),'3','8 GB GPU prefers embedded MTP-3 over DMTP');
  await page.locator('[data-gpu-choice="GPU-gemma-fixture"]').uncheck();
  await page.locator('[data-gpu-choice="GPU-gemma-fixture-16gb"]').check();
  await page.waitForFunction(()=>document.querySelector('[data-param=SpeculativeMode]')?.value==='dmtp'&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  assert.equal(await f('DraftTokens').inputValue(),'7','16 GB GPU auto-enables DMTP-7');
  assert.equal(await f('DmtpDir').inputValue(),'auto');
  await page.locator('[data-gpu-choice="GPU-gemma-fixture-16gb"]').uncheck();
  await page.locator('[data-gpu-choice="GPU-gemma-fixture"]').check();
  await page.waitForFunction(()=>document.querySelector('[data-param=SpeculativeMode]')?.value==='mtp'&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  assert.equal(await f('DraftTokens').inputValue(),'3','switching back to 8 GB GPU reverts auto-selected DMTP to MTP-3');
  await page.locator('#launch-tab-1').click();
  await f('SpeculativeMode').selectOption('dmtp');
  assert.equal(await f('DraftTokens').inputValue(),'7');
  await page.locator('[data-gpu-choice="GPU-gemma-fixture"]').uncheck();
  await page.locator('[data-gpu-choice="GPU-gemma-fixture-16gb"]').check();
  await health('ready');
  await page.locator('[data-gpu-choice="GPU-gemma-fixture-16gb"]').uncheck();
  await page.locator('[data-gpu-choice="GPU-gemma-fixture"]').check();
  await health('ready');
  assert.equal(await f('SpeculativeMode').inputValue(),'dmtp','manual DMTP override on 8 GB GPU is never reverted');
  // Auto-vision: enables Vision + GPU Overlay on 8/16 GB NVIDIA, switches to CPU on 6 GB, disables on text-only, respects manual uncheck.
  await page.locator('[data-preset=polystrata-quality]').click();
  await f('Model').fill('C:/fixture/qwen4-vision.gguf');
  await page.waitForFunction(()=>document.querySelector('[data-param=Vision]')?.checked===true&&document.querySelector('[data-param=VisionResidency]')?.value==='overlay'&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  await page.locator('[data-gpu-choice="GPU-gemma-fixture"]').uncheck();
  await page.locator('[data-gpu-choice="GPU-gemma-fixture-6gb"]').check();
  await page.waitForFunction(()=>document.querySelector('[data-param=Vision]')?.checked===true&&document.querySelector('[data-param=VisionResidency]')?.value==='cpu'&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  await f('Model').fill('C:/fixture/qwen4.gguf');
  await page.waitForFunction(()=>document.querySelector('[data-param=Vision]')?.checked===false&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  await f('Model').fill('C:/fixture/qwen4-vision.gguf');
  await page.waitForFunction(()=>document.querySelector('[data-param=Vision]')?.checked===true&&document.querySelector('[data-model-health]')?.dataset.state==='ready',{timeout:8000});
  await page.locator('#launch-tab-4').click();
  await f('Vision').uncheck();
  await page.locator('[data-gpu-choice="GPU-gemma-fixture-6gb"]').uncheck();
  await page.locator('[data-gpu-choice="GPU-gemma-fixture-16gb"]').check();
  await health('ready');
  assert.equal(await f('Vision').isChecked(),false,'manual Vision uncheck is never overridden on GPU switch');
  assert.deepEqual(errors,[]);
  console.log('PASS: PolyStrata unified preset auto-adapts KV/MTP/DMTP/Vision across Qwen4, Qwen3.5/3.6, Gemma 4 and Inkling 2');
 }finally{await context.close();}
};
