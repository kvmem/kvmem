/* Production controls with an offline PolyStrata capability and preview fixture. */
const assert=require('node:assert/strict');
const path=require('node:path');
module.exports=async({browser,base,info,task,preview,set})=>{
  const context=await browser.newContext({viewport:{width:1440,height:1150}});
  const page=await context.newPage(),errors=[];
  page.setDefaultTimeout(11000);
  page.on('pageerror',e=>errors.push(e.message));
  const field=k=>page.locator('[data-param='+k+']');
  const quick=k=>page.locator('[data-recall-quick='+k+']');
  const tab=()=>page.getByRole('tab',{name:/Recall policy|召回策略/}).click();
  const ready=()=>page.waitForFunction(()=>document.querySelector('[data-param=RecallStrategy]')?.dataset.capabilityState==='ready');
  const baseProfile={available:true,model_architectures:['qwen4exp'],max_concurrency:1,max_devices:1,
    kv_formats:['f16','q8_0'],minimum_reserve_blocks:3,speculative:{none:{available:true}}};
  const full={...baseProfile,qsa_indexer:true,indexer_half_life:true,working_set_pins:true,dynamic_pin_budget:true,
    speculative:{...baseProfile.speculative,mtp:{available:true,max_draft_tokens:3,adaptive:true,
      history_policies:['first-layer'],default_history_policy:'first-layer',state_modes:['native']}}};
  let profile=full,gpu='cuda',probeFailure=false;
  const parameters={...info.draft.parameters,Backend:'polystrata',Model:'C:/Models/Qwen4-35B-A3B.gguf',
    Worker:'C:/KVMem/strata-poly.exe',KvType:'q8_0',Context:262144,Budget:16384,Reserve:2048,
    HostMiB:16384,Prefill:1024,RetainedSessions:2,MaxTokens:1024,ThinkingMode:'on',BlockTokens:32};
  await page.route('**/api/launcher/info',r=>r.fulfill({json:{...info,draft:{schema_version:1,parameters}}}));
  await page.route('**/api/launcher/worker-capabilities',r=>{
    if(probeFailure)return r.fulfill({status:503,json:{error:'Probe failed'}});
    const p=r.request().postDataJSON().parameters;
    return r.fulfill({json:{schema_version:1,backend:p.Backend,strategy:p.RecallStrategy,requested_worker:p.Worker,
      worker:{path:p.Worker,executable_sha256:'a'.repeat(64),gpu_backend:gpu},profile}});
  });
  async function snapshot(file){
    await page.evaluate(()=>document.fonts.ready);
    await page.locator('.l-recall-panel').screenshot({path:path.join(task,file+'.png'),animations:'disabled'});
  }
  async function reload(){await page.reload();await tab();await ready();}
  try{
    await page.goto(base+'/monitor/?lang=en#config');await tab();await ready();
    assert.equal(await quick('legacy').getAttribute('aria-pressed'),'true');
    await page.locator('[data-preset=polystrata-default]').click();await tab();await ready();
    const before=await preview(page);
    assert.equal(before.Budget,16384);assert.equal(before.RecallStrategy,'legacy');
    await quick('mean').click();
    let p=await preview(page);
    assert.deepEqual([p.LayerwiseQueryScorer,p.LayerwisePrefillScorer],['mean_k','attention']);
    assert(!('LayerwiseIndexerHalfLife' in p));
    await quick('qsa').click();p=await preview(page);
    assert.deepEqual([p.LayerwiseQueryScorer,p.LayerwisePrefillScorer,p.LayerwiseIndexerHalfLife],['qsa_indexer','indexer_raw',4096]);
    for(const k of ['Budget','Reserve','Model','ThinkingMode','Context','SpeculativeMode','KvType','Prefill'])assert.equal(p[k],before[k],k);
    assert(!('PinEditSteps' in p)&&!('PinEnabled' in p));
    await page.locator('[data-recall-advanced=poly] summary').click();
    await field('PinEnabled').check();
    for(const [k,v] of Object.entries({PinEditSteps:20,PinRereadSteps:40,PinReadSteps:20,PinRatio:.2}))await set(page,k,v);
    p=await preview(page);assert.equal(p.PinRatio,.2);assert.equal(p.PinRereadSteps,40);assert(!('PinCap' in p));
    await snapshot('poly-recall-en');
    await page.locator('[data-preset=polystrata-quality]').click();await tab();await ready();
    p=await preview(page);
    assert.deepEqual([p.Budget,p.Reserve,p.PinRereadSteps,p.LayerwiseIndexerHalfLife],[32768,4096,40,4096]);
    assert.equal(await quick('qsa').getAttribute('aria-pressed'),'true');
    await page.locator('[data-recall-advanced=poly] summary').click();
    await set(page,'PinCap',0);await set(page,'LayerwiseIndexerHalfLife',0);
    assert.match(await page.locator('[data-recall-description]').textContent(),/Custom/);
    p=await preview(page);assert.equal(p.PinCap,0);assert.equal(p.LayerwiseIndexerHalfLife,0);
    await snapshot('poly-recall-custom');
    await set(page,'LayerwisePrefillScorer','attention');
    assert(await field('LayerwiseIndexerHalfLife').isDisabled());
    p=await preview(page);assert(!('LayerwiseIndexerHalfLife' in p));
    await set(page,'PinCap',8192);await set(page,'PinRatio',.125);
    await page.waitForFunction(()=>JSON.parse(localStorage.getItem('kvmem-launch-draft-v2')||'{}').parameters?.PinRatio===.125);
    await reload();p=await preview(page);
    assert.deepEqual([p.PinCap,p.PinRatio,p.LayerwiseQueryScorer,p.LayerwisePrefillScorer],[8192,.125,'qsa_indexer','attention']);
    await quick('legacy').click();p=await preview(page);
    assert(!Object.keys(p).some(k=>/^(Pin|Layerwise)/.test(k)));assert.equal(p.QueryScorer,before.QueryScorer);
    await quick('qsa').click();
    await field('Backend').selectOption('ninfer');await field('Backend').selectOption('polystrata');
    await tab();await ready();assert.equal(await field('PinCap').inputValue(),'8192');
    assert.equal(await quick('qsa').getAttribute('aria-pressed'),'true');
    assert.equal(await field('KvType').inputValue(),'q8_0');
    assert(await field('SpeculativeMode').locator('option[value=dmtp]').evaluate(o=>o.disabled));
    await set(page,'SpeculativeMode','mtp');assert.equal(await field('DraftPolicy').inputValue(),'adaptive');
    for(const n of [1,2,3]){
      await set(page,'DraftTokens',n);p=await preview(page);assert.equal(p.DraftTokens,n);
    }
    await set(page,'DraftModel','C:/Models/external.gguf');await tab();
    assert.match(await page.locator('[data-recall-warning]').textContent(),/external draft model/);
    await set(page,'DraftModel','');
    await tab();assert(await field('LayerwiseMtpHistory').locator('option[value=upstream-global]').evaluate(o=>o.disabled));
    await set(page,'LayerwiseMtpHistory','first-layer');p=await preview(page);assert.equal(p.LayerwiseMtpHistory,'first-layer');
    await set(page,'Concurrency',2);await tab();assert.match(await page.locator('[data-recall-warning]').textContent(),/concurrency 1/);
    await set(page,'Concurrency',1);await set(page,'SpeculativeMode','none');await tab();
    for(const [key,reason] of [['Vision',/vision/],['DiskEnabled',/SSD/]]){
      const panel=await field(key).evaluate(el=>el.closest('[role=tabpanel]').id);
      await page.locator('[aria-controls='+panel+']').click();await field(key).check();await tab();
      assert.match(await page.locator('[data-recall-warning]').textContent(),reason);
      await page.locator('[aria-controls='+panel+']').click();await field(key).uncheck();await tab();
      assert(await page.locator('[data-recall-warning]').isHidden());
    }
    await page.waitForFunction(()=>JSON.parse(localStorage.getItem('kvmem-launch-draft-v2')||'{}').parameters?.SpeculativeMode==='none');
    const mtp={...full.speculative.mtp,external_mtp_gguf:true};
    profile={...full,vision_residency:['cpu','resident','overlay'],
      speculative:{...full.speculative,mtp,dmtp:{...mtp,max_draft_tokens:7}}};
    await reload();
    await set(page,'SpeculativeMode','dmtp');
    assert.equal(await field('DraftTokens').inputValue(),'7');
    assert.equal(await field('DmtpDir').inputValue(),'auto');
    await set(page,'LayerwiseMtpHistory','first-layer');
    await set(page,'DraftModel','C:/Models/qwen4-mtp.gguf');
    const vtab=await field('Vision').evaluate(el=>el.closest('[role=tabpanel]').id);
    await page.locator('[aria-controls='+vtab+']').click();await field('Vision').check();
    for(const placement of ['cpu','resident','overlay']){
      await set(page,'VisionResidency',placement);await tab();
      assert(await page.locator('[data-recall-warning]').isHidden());
      const a=await preview(page);
      assert.deepEqual([a.Vision,a.VisionResidency,a.SpeculativeMode,a.DraftTokens,a.DraftModel,a.LayerwiseMtpHistory],
        [true,placement,'dmtp',7,'C:/Models/qwen4-mtp.gguf','first-layer']);
    }
    await quick('legacy').click();await ready();
    await quick('qsa').click();await ready();
    assert(await page.locator('[data-recall-warning]').isHidden());
    p=await preview(page);
    assert.deepEqual([p.RecallStrategy,p.LayerwiseQueryScorer,p.Vision,p.VisionResidency,p.SpeculativeMode,
        p.DraftTokens,p.DmtpDir,p.DraftModel,p.LayerwiseMtpHistory],
      ['layerwise','qsa_indexer',true,'overlay','dmtp',7,'auto','C:/Models/qwen4-mtp.gguf','first-layer']);
    await set(page,'SpeculativeMode','mtp');
    assert.equal(await field('DraftTokens').inputValue(),'3');
    await set(page,'DraftModel','');await set(page,'SpeculativeMode','none');await page.locator('[aria-controls='+vtab+']').click();await field('Vision').uncheck();
    await page.waitForFunction(()=>JSON.parse(localStorage.getItem('kvmem-launch-draft-v2')||'{}').parameters?.Vision===false);
    await page.goto(base+'/monitor/?lang=zh-CN#config');await tab();await ready();
    await page.locator('[data-recall-advanced=poly] summary').click();
    await snapshot('poly-recall-zh');
    await page.setViewportSize({width:390,height:900});await snapshot('poly-recall-mobile');
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    profile=baseProfile;await reload();
    assert(await quick('qsa').isDisabled());assert(await page.locator('[data-recall-warning]').isVisible());
    await quick('mean').click();await page.locator('[data-recall-advanced=poly] summary').click();
    await field('PinEnabled').uncheck();
    assert(await page.locator('[data-recall-warning]').isHidden());
    gpu='hip';profile=full;await reload();
    assert(await quick('mean').isDisabled());assert(await quick('qsa').isDisabled());
    assert.match(await page.locator('[data-recall-warning]').textContent(),/CUDA/);
    await quick('legacy').click();assert(await page.locator('[data-recall-warning]').isHidden());
    probeFailure=true;gpu='cuda';await page.reload();await tab();
    await page.locator('[data-recall-retry]').waitFor();assert(await quick('qsa').isDisabled());
    probeFailure=false;await page.locator('[data-recall-retry]').click();await ready();
    assert(await quick('qsa').isEnabled());
    profile={...full,kv_formats:['f16','q8_0','sk4v4','sk4v2']};
    await page.route('**/api/launcher/inspect-model',r=>r.fulfill({json:{
      schema_version:1,status:'ready',can_start:true,checks:[],features:{},
      model:{architecture:'qwen4exp',kv_types:profile.kv_formats}}}));
    await page.goto(base+'/monitor/?lang=en#config');await tab();await ready();
    await page.getByRole('tab',{name:/Cache & history|缓存与历史/}).click();
    for(const format of ['sk4v4','sk4v2']){
      await field('KvType').selectOption(format);
      await ready();
      const launch=await preview(page);
      assert.deepEqual([launch.KvType,launch.RecallStrategy,launch.BlockTokens,launch.Concurrency,
        launch.SpeculativeMode,launch.LayerwiseQueryScorer,launch.LayerwisePrefillScorer],
        [format,'layerwise',64,1,'none','qsa_indexer','indexer_raw']);
      assert(!launch.Vision&&!launch.DiskMiB);
    }
    await tab();await quick('mean').click();
    assert.match(await page.locator('[data-recall-warning]').textContent(),/SealKV/);
    assert.deepEqual(errors,[]);
    console.log('PASS PolyStrata recall shortcuts, custom scoring, pin windows, templates, drafts, backend changes, old worker, MTP, CUDA/HIP and probe retry');
  }catch(e){
    await page.screenshot({path:path.join(task,'poly-test-error.png')});
    console.error(errors,await page.locator('[data-recall-warning]').allTextContents());throw e;
  }finally{await context.close();}
};
