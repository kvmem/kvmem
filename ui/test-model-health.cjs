/* Static inspection and browser races only; never starts an inference worker. */
const assert=require('node:assert/strict');
const fs=require('node:fs'),os=require('node:os'),path=require('node:path');
const {spawn,spawnSync}=require('node:child_process');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(__dirname,'..'),state=fs.mkdtempSync(path.join(os.tmpdir(),'kvmem-health-test-'));
const python=process.env.PYTHON||'python',port=Number(process.env.CONSOLE_TEST_PORT||18437),base=`http://127.0.0.1:${port}`;
const model=path.join(state,'text.ninfer'),broken=path.join(state,'broken.ninfer'),worker=path.join(state,'worker.exe'),rad=path.join(state,'ordinary.rad');
fs.writeFileSync(worker,'not executed');fs.writeFileSync(broken,'broken');
const prepare=spawnSync(python,['-c',"import sys;from pathlib import Path;sys.path.insert(0,'tests');from test_model_health import ninfer;ninfer(Path(sys.argv[1]));sys.path.insert(0,'backends/radiance/tests');from draft_control_test import container;container(Path(sys.argv[2]),['dflash.fc.weight'],[('draft.architectures','DFlash2Model'),('draft.dflash_config.block_size','8'),('mtp_num_hidden_layers',1)])",model,rad],{cwd:root,encoding:'utf8',windowsHide:true});
assert.equal(prepare.status,0,prepare.stderr);
const ggufModels={
  qwen35moe:path.join(state,'moe.gguf'),
  gemma4:path.join(state,'gemma.gguf'),
  inkling2_loop:path.join(state,'inkling.gguf'),
  qwen4exp:path.join(state,'qwen4.gguf'),
  qwen38:path.join(state,'qwen38.gguf')
};
const prepareGguf=spawnSync(python,['-c',[
  'import sys',
  'from pathlib import Path',
  "sys.path.insert(0,'tests')",
  'from test_model_health import gguf',
  'q4_tpl = "{%- set reasoning_effort = reasoning_effort | default(none) -%}{%- if reasoning_effort is not none and reasoning_effort not in (\'xhigh\', \'high\', \'low\', \'off\') -%}{%- endif -%}{%- set effort = reasoning_effort if reasoning_effort is not none else \'high\' -%}"',
  'q38_tpl = "{%- set resolved_reasoning_effort = reasoning_effort|default(\'xhigh\') %}{%- if resolved_reasoning_effort not in (\'xhigh\', \'medium\', \'low\') %}{%- endif %}"',
  'bin_tpl = "{%- if enable_thinking is defined and enable_thinking is false -%}off{%- endif -%}"',
  'extras = {"qwen4exp": {"qwen4exp.nextn_predict_layers": 1, "tokenizer.chat_template": q4_tpl}, "qwen38": {"general.architecture": "qwen35", "tokenizer.chat_template": q38_tpl}, "gemma4": {"tokenizer.chat_template": bin_tpl}}',
  "for arch, path in zip(sys.argv[1::2], sys.argv[2::2]): meta = {'general.architecture': arch}; meta.update(extras.get(arch, {})); gguf(Path(path), meta=meta)"
].join('\n'),...Object.entries(ggufModels).flat()],{cwd:root,encoding:'utf8',windowsHide:true});
assert.equal(prepareGguf.status,0,prepareGguf.stderr);
fs.writeFileSync(path.join(state,'worker-paths.json'),JSON.stringify({llamacpp:worker,ninfer:worker,polystrata:worker,radiance:worker}));
const child=spawn(python,['-B',path.join(root,'scripts/local-console.py'),'--port',String(port),'--state-dir',state],{cwd:root,windowsHide:true});
let stderr='',browser;child.stderr.on('data',data=>stderr+=data);
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function until(fn){for(let i=0;i<100;i++){try{if(await fn())return;}catch{}await delay(100);}throw Error('Timed out: '+stderr);}
(async()=>{
 let info;await until(async()=>{const r=await fetch(base+'/api/launcher/info');if(r.ok){info=await r.json();return true;}});
 assert.equal(info.model_inspection_version,1);
 const post=(action,parameters,token=info.token)=>fetch(base+'/api/launcher/'+action,{method:'POST',headers:{'Content-Type':'application/json','X-KVMem-Token':token},body:JSON.stringify({schema_version:1,parameters})});
 const params={Backend:'ninfer',Model:model,Worker:worker};
 assert.equal((await post('inspect-model',params,'wrong-token')).status,403);
 const live=await (await post('inspect-model',params)).json();assert.equal(live.status,'ready');
 const rejected=await post('start',{...params,Model:broken});assert.equal(rejected.status,400);assert.match((await rejected.json()).error,/inspection blocked/);
 browser=await chromium.launch({headless:true,args:['--disable-gpu'],...(process.env.CHROMIUM?{executablePath:process.env.CHROMIUM}:{})});
 const page=await browser.newPage({viewport:{width:1440,height:1100}}),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/monitor/?lang=en#config');await page.locator('[data-param=Backend]').waitFor();
 await page.locator('[data-param=Backend]').selectOption('ninfer');
 await page.locator('[data-param=SpeculativeMode]').evaluate(el=>{el.value='none';el.dispatchEvent(new Event('change',{bubbles:true}));});
 await page.locator('[data-param=Vision]').evaluate(el=>{el.checked=false;el.dispatchEvent(new Event('change',{bubbles:true}));});
 await page.locator('[data-param=Model]').fill(model);
 const card=page.locator('[data-model-health]'),start=page.locator('[data-action=start]');
 await until(async()=>await card.getAttribute('data-state')==='ready');
 assert.equal(await start.isEnabled(),true);
 await page.getByRole('tab',{name:'Hardware & acceleration'}).click();
 await page.locator('[data-param=SpeculativeMode]').selectOption('mtp');
 await until(async()=>await card.getAttribute('data-state')==='blocked');
 await card.locator('[data-health-fix=disable_speculative]').click();
 await until(async()=>await card.getAttribute('data-state')==='ready');
 assert.equal(await page.locator('[data-param=SpeculativeMode]').inputValue(),'none');
 await page.getByRole('tab',{name:'Templates & vision'}).click();
 await page.locator('[data-param=Vision]').check();
 await until(async()=>await card.getAttribute('data-state')==='blocked');
 assert.equal(await start.isDisabled(),true);
 await card.locator('[data-health-fix=disable_vision]').click();
 await until(async()=>await card.getAttribute('data-state')==='ready');
 assert.equal(await start.isEnabled(),true);
 await page.locator('[data-param=Model]').fill(broken);
 await until(async()=>await card.getAttribute('data-state')==='blocked');
 await page.waitForTimeout(2200); // Status polling must not re-enable a blocked launch.
 assert.equal(await start.isDisabled(),true);
 await page.locator('[data-param=Model]').fill(model);
 await until(async()=>await card.getAttribute('data-state')==='ready');
 await page.locator('[data-language-select]').selectOption('zh-CN');
 await until(async()=>await card.getAttribute('data-state')==='ready');
 assert.match(await card.textContent(),/静态检查通过/);
 await card.locator('summary').click();assert.match(await card.textContent(),/Worker 加载兼容性未验证/);
 if(process.env.HEALTH_SCREENSHOT_DIR){fs.mkdirSync(process.env.HEALTH_SCREENSHOT_DIR,{recursive:true});await page.screenshot({path:path.join(process.env.HEALTH_SCREENSHOT_DIR,'health-desktop.png'),fullPage:true});}
 // Late results for an old model cannot replace the current report.
 let delayed=false;
 await page.route('**/api/launcher/inspect-model',async route=>{
   const data=route.request().postDataJSON();
   if(data.parameters.Model.endsWith('slow.ninfer')){delayed=true;await delay(1400);try{await route.fulfill({json:{...live,status:'blocked',can_start:false}});}catch{}return;}
   await route.continue();
 });
 await page.locator('[data-param=Model]').fill(path.join(state,'slow.ninfer'));
 await until(()=>delayed);
 await page.locator('[data-param=Model]').fill(model);
 await until(async()=>await card.getAttribute('data-state')==='ready');
 await page.waitForTimeout(1600);assert.equal(await card.getAttribute('data-state'),'ready');assert.equal(await start.isEnabled(),true);
 await page.unroute('**/api/launcher/inspect-model');
 await page.route('**/api/launcher/inspect-model',route=>route.fulfill({status:503,json:{error:'unavailable'}}));
 await card.locator('[data-health-retry]').click();
 await until(async()=>await card.getAttribute('data-state')==='unavailable');
 assert.equal(await start.isEnabled(),true);
 await page.unroute('**/api/launcher/inspect-model');
 if(process.env.POLYSTRATA_FP8_TEST_WORKER)assert.ok(info.backends.includes('polystrata'));
 if(info.backends.includes('polystrata')){
  // Each PolyStrata architecture gets its own list after file inspection.
  await page.locator('[data-param=Backend]').selectOption('polystrata');
  await page.getByRole('tab',{name:/缓存与历史|Cache & history/}).click();
  await page.locator('[data-param=SpeculativeMode]').evaluate(el=>{el.value='none';el.dispatchEvent(new Event('change',{bubbles:true}));});
  const modelInput=page.locator('[data-param=Model]'),kv=page.locator('[data-param=KvType]');
  const options=()=>kv.locator('option').evaluateAll(items=>items.map(item=>item.value));
  await modelInput.fill('');
  assert.equal((await options()).includes('fp8'),false,'FP8 requires positive model and worker inspection');
  await modelInput.fill(ggufModels.qwen35moe);
  await until(async()=>JSON.stringify(await options())===JSON.stringify(['f16','q8_0']));
  await kv.selectOption('q8_0');
  await until(async()=>await card.getAttribute('data-state')==='ready');
  assert.equal(await kv.inputValue(),'q8_0','reinspection keeps a supported format');
  await modelInput.fill(ggufModels.gemma4);
  await until(async()=>JSON.stringify(await options())===JSON.stringify(['f16','int8','int8k']));
  await until(async()=>await card.getAttribute('data-state')==='ready');
  assert.equal(await kv.inputValue(),'f16','switching from Qwen to Gemma replaces incompatible q8_0');
  await kv.selectOption('int8k');
  // The older worker fixture supports one Inkling session.
  await page.locator('[data-param=RetainedSessions]').evaluate(input=>{
    input.value='0';input.dispatchEvent(new Event('input',{bubbles:true}));
  });
  await modelInput.fill(ggufModels.inkling2_loop);
  await until(async()=>JSON.stringify(await options())===JSON.stringify(['f16']));
  await until(async()=>await card.getAttribute('data-state')==='ready');
  assert.equal(await kv.inputValue(),'f16','switching to Inkling replaces incompatible int8k');
  await modelInput.fill(ggufModels.qwen35moe);
  await until(async()=>JSON.stringify(await options())===JSON.stringify(['f16','q8_0']));
  assert.equal(await kv.inputValue(),'f16','switching back restores Qwen options and keeps compatible f16');
  if(process.env.POLYSTRATA_FP8_TEST_WORKER){
    const setWorker=value=>page.locator('[data-param=Worker]').evaluate((el,path)=>{
      el.value=path;el.dispatchEvent(new Event('input',{bubbles:true}));
    },value);
    await setWorker(process.env.POLYSTRATA_FP8_TEST_WORKER);
    await modelInput.fill(ggufModels.inkling2_loop);
    await until(async()=>JSON.stringify(await options())===JSON.stringify(['f16','fp8']));
    await kv.selectOption('fp8');
    await until(async()=>await card.getAttribute('data-state')==='ready');
    assert.equal(await kv.inputValue(),'fp8');
    await setWorker(worker);
    await until(async()=>JSON.stringify(await options())===JSON.stringify(['f16']));
    await until(async()=>await card.getAttribute('data-state')==='ready');
    assert.equal(await kv.inputValue(),'f16','switching to an older worker replaces incompatible FP8');
  }
 }
 // The real RAD inspector uses metadata and weights, and changing only depth rechecks it.
 await page.locator('[data-param=Backend]').selectOption('radiance');
 await page.locator('[data-param=Vision]').evaluate(el=>{el.checked=false;el.dispatchEvent(new Event('change',{bubbles:true}));});
 await page.locator('[data-param=Model]').fill(rad);
 await page.getByRole('tab',{name:/硬件与加速|Hardware & acceleration/}).click();
 await page.locator('[data-param=SpeculativeMode]').selectOption('dflash2');
 await until(async()=>await card.getAttribute('data-state')==='ready');
 const draftFeature=card.locator('[data-feature=dflash2]');
 assert.equal(await draftFeature.getAttribute('data-state'),'present');
 assert.match(await draftFeature.textContent(),/已包含/);
 assert.equal(await card.locator('[data-feature=mtp]').getAttribute('data-state'),'absent');
 for(const feature of ['tokenizer','template']){
   assert.equal(await card.locator(`[data-feature=${feature}]`).getAttribute('data-state'),'present');
   assert.match(await card.locator(`[data-feature=${feature}]`).textContent(),/已包含/);
 }
 await page.locator('[data-language-select]').selectOption('en');
 await until(async()=>await card.getAttribute('data-state')==='ready');
 assert.match(await draftFeature.textContent(),/Included/);
 for(const feature of ['tokenizer','template'])assert.match(await card.locator(`[data-feature=${feature}]`).textContent(),/Included/);
 // A verified external override must update the feature badge, not claim it is missing.
 const customTemplate=path.join(state,'custom.jinja');fs.writeFileSync(customTemplate,'{{ messages }}');
 await page.getByRole('tab',{name:'Templates & vision'}).click();
 await page.locator('[data-param=ChatTemplateFile]').evaluate((el,value)=>{el.value=value;el.dispatchEvent(new Event('input',{bubbles:true}));},customTemplate);
 await until(async()=>await card.locator('[data-feature=template]').getAttribute('data-state')==='external_ready');
 assert.match(await card.locator('[data-feature=template]').textContent(),/External file selected/);
 await page.locator('[data-param=ChatTemplateFile]').evaluate(el=>{el.value='';el.dispatchEvent(new Event('input',{bubbles:true}));});
 await until(async()=>await card.locator('[data-feature=template]').getAttribute('data-state')==='present');
 await page.getByRole('tab',{name:'Hardware & acceleration'}).click();
 await page.locator('[data-param=DraftTokens]').fill('3');
 await until(async()=>await card.getAttribute('data-state')==='blocked');
 assert.match(await card.textContent(),/requires 7/);
 assert.equal(await draftFeature.getAttribute('data-state'),'present','a depth mismatch does not remove the component');
 assert.equal(await start.isDisabled(),true);
 await page.locator('[data-param=DraftTokens]').fill('7');
 await until(async()=>await card.getAttribute('data-state')==='ready');
 await page.locator('[data-param=SpeculativeMode]').selectOption('mtp');
 await until(async()=>await card.getAttribute('data-state')==='blocked');
 await card.locator('[data-health-fix=disable_speculative]').click();
 await until(async()=>await card.getAttribute('data-state')==='ready');
 assert.equal(await draftFeature.getAttribute('data-state'),'present','turning speculation off does not hide embedded weights');
 if(process.env.HEALTH_SCREENSHOT_DIR)await page.screenshot({path:path.join(process.env.HEALTH_SCREENSHOT_DIR,'health-radiance.png'),fullPage:true});
 if(info.backends.includes('llamacpp')){
   // llama.cpp auto-adapts MTP and template reasoning effort levels per GGUF model.
   await page.locator('[data-param=Backend]').selectOption('llamacpp');
   const llamaModel=page.locator('[data-param=Model]'),llamaSpec=page.locator('[data-param=SpeculativeMode]'),llamaEffort=page.locator('[data-param=ReasoningEffort]');
   const effortOpts=()=>llamaEffort.locator('option').evaluateAll(items=>items.map(item=>item.value));
   await llamaModel.fill(ggufModels.qwen4exp);
   await until(async()=>await card.getAttribute('data-state')==='ready'&&await llamaSpec.inputValue()==='mtp');
   assert.equal(await page.locator('[data-param=DraftTokens]').inputValue(),'3');
   assert.deepEqual(await effortOpts(),['','low','high','xhigh']);
   await llamaModel.fill(ggufModels.qwen38);
   await until(async()=>await card.getAttribute('data-state')==='ready'&&await llamaSpec.inputValue()==='none');
   assert.deepEqual(await effortOpts(),['','low','medium','xhigh']);
   await page.getByRole('tab',{name:/Thinking settings|思考设置/}).click();
   await llamaEffort.selectOption('medium');
   await llamaModel.fill(ggufModels.qwen4exp);
   await until(async()=>await card.getAttribute('data-state')==='ready'&&await llamaEffort.inputValue()==='high');
   await llamaModel.fill(ggufModels.gemma4);
   await until(async()=>await card.getAttribute('data-state')==='ready'&&await llamaSpec.inputValue()==='none'&&await llamaEffort.getAttribute('data-effort-unsupported')==='true');
   assert.equal(await llamaEffort.isDisabled(),true);
   await page.locator('[data-preset="llamacpp-qwen4-16gb-fast"]').click();
   assert.equal(await page.locator('[data-param=Context]').inputValue(),'262144');
   assert.equal(await page.locator('[data-param=HostMiB]').inputValue(),'4096');
   assert.equal(await page.locator('[data-param=RetainedSessions]').inputValue(),'1');
   assert.deepEqual(JSON.parse(await page.locator('[data-native]').inputValue()),['--load-mode','dio','--n-cpu-moe','20','--moe-cache-mib','2048']);
   await llamaModel.fill(ggufModels.qwen4exp);
   await until(async()=>await card.getAttribute('data-state')==='ready'&&await llamaSpec.inputValue()==='none');
   assert.deepEqual(await effortOpts(),['','low','high','xhigh']);
 }
 // A backend switch clears the previous report and checks the new backend's file format.
 for(const backend of info.backends){
   await page.locator('[data-param=Backend]').selectOption(backend);
   await page.locator('[data-param=Model]').fill(broken);
   await until(async()=>await card.getAttribute('data-state')==='blocked');
 }
 await page.setViewportSize({width:390,height:844});
 assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
 if(process.env.HEALTH_SCREENSHOT_DIR)await page.screenshot({path:path.join(process.env.HEALTH_SCREENSHOT_DIR,'health-mobile.png'),fullPage:true});
 assert.deepEqual(errors,[]);
 console.log('PASS: authenticated live inspection, fresh launch gate, vision recovery, polling, localization, stale response isolation, unavailable fallback, RAD drafter detection/depth changes, installed backends and mobile layout');
})().catch(error=>{console.error(error);process.exitCode=1;}).finally(async()=>{if(browser)await browser.close();child.kill();});
