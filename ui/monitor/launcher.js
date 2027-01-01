/* Configuration stays separate from the running service. No shell text is accepted. */
"use strict";
(() => {
  const root = document.querySelector('[data-launch-root]');
  const tr = (zh,en) => window.monitorI18n.language === 'en' ? en : zh;
  let info, busy=false, activeTab=0, runtime=null, startPending=false, launchFailure="";
  let budgetPending=false, budgetAdjustment=null;
  let health=null, healthKey='', healthTimer=null, healthRetryTimer=null, healthRetries=0, healthAbort=null, healthSequence=0, healthState='idle';
  let modelKv=null, modelEffort=null, polyAdaptedModel='', polyAutoSpecMode='', polyAutoDraftModel='', polySpecManuallySet=false, polyAutoVision=false, polyVisionManuallySet=false, polyModelSwitched=false, healthModelKey='';
  let llamaAdaptedModel='', llamaAutoSpecMode='', llamaAutoDraftModel='', llamaVisionManuallySet=false, llamaSpecManuallySet=false;
  let effortManuallySet=false, effortApplyDefault=false;
  let lastModelPath='', activePolyDraftPaths=null, refreshGpuValidation=()=>{};
  const POLY_DMTP_MIN_VRAM_MIB=10240;
  const POLY_VISION_OVERLAY_MIN_VRAM_MIB=7168;
  let workerContract=null, workerKey='', workerTimer=null, workerAbort=null, workerSequence=0, workerError='';
  // A running process owns the displayed configuration; browser drafts cannot replace it.
  let configLocked=false, configUncertain=false, runningParameters=null, pendingParameters=null, runningView='';
  const lockedControls=new WeakMap();
  const configurationLocked=()=>configLocked||startPending||configUncertain;
  function applyConfigurationLock(){
    const locked=configurationLocked();root.toggleAttribute('data-running-config',locked);
    if(locked)closeRecent();
    root.querySelectorAll('form input,form select,form textarea,form button:not(.l-help):not([role=tab]),.l-presets button:not(.l-help),.l-draft-actions button').forEach(el=>{
      if(locked){if(!lockedControls.has(el))lockedControls.set(el,el.disabled);el.dataset.launchLocked=String(!lockedControls.get(el));if(!el.disabled)el.disabled=true;}
      else if(lockedControls.has(el)){el.disabled=lockedControls.get(el);lockedControls.delete(el);delete el.dataset.launchLocked;}
    });
    root.querySelectorAll('.l-draft-actions button').forEach(el=>el.disabled=locked||busy);
    const start=root.querySelector('[data-action=start]'),stop=root.querySelector('[data-action=stop]'); if(start)start.disabled=locked||busy||runtime?.budget_planning||healthBlocks()||workerBlocks(); if(stop)stop.disabled=busy||!['starting','ready'].includes(runtime?.state);
    const title=root.querySelector('.l-intro h1');if(title)title.textContent=locked?tr('当前启动参数','Current launch parameters'):tr('启动配置','Launch configuration');
    const healthBox=root.querySelector('[data-model-health]');if(healthBox)healthBox.hidden=locked;
    const key=root.querySelector('[data-param=ApiKey]');
    if(key){
      if(locked){
        key.value='';key.dataset.launchKeyHidden='true';
        const configured=startPending?!!pendingParameters?.ApiKey:runtime?.api_key_configured;
        key.placeholder=configured?tr('已设置 · 密钥不回显','Configured · Key not displayed'):tr('未设置','Not configured');
      }else if(key.dataset.launchKeyHidden==='true'){
        key.value=launchKeys[root.querySelector('[data-param=Backend]')?.value]||'';
        key.placeholder='';delete key.dataset.launchKeyHidden;
      }
    }
    draftStatus();renderBudgetAdjustment();syncRecallOptions();renderHostCapacityHint();
  }
  function syncRunningConfiguration(status){
    const running=['starting','ready'].includes(status.state);
    if(running){
      const parameters=status.active_config?.parameters||runningParameters||pendingParameters||captureDraft().parameters;
      const key=(status.instance||status.pid||'running')+':'+JSON.stringify(parameters);
      if(!configLocked){saveEditing();clearTimeout(healthTimer);healthAbort?.abort();healthSequence++;}
      configLocked=true;runningParameters=structuredClone(parameters);delete runningParameters.ApiKey;
      if(runningView!==key){runningView=key;selectedPreset='';presetUndo=null;render(runningParameters);}
    }else if(configLocked&&!startPending&&!busy&&!configUncertain){
      const parameters=runningParameters;configLocked=false;runningView='';runningParameters=null;
      render(parameters);scheduleSave();
    }
    if(running&&status.effective_scoring?.strategy==='layerwise'){
      for(const [key,native] of Object.entries(layerwiseResources)){
        const value=status.effective_scoring[native],input=root.querySelector(`[data-param=${key}]`);
        if(input&&Number.isSafeInteger(value)&&value>=0&&value%1048576===0)input.value=String(value/1048576);
      }
    }
    applyConfigurationLock();
  }
  const perBackend = {};
  // Credentials are kept in memory only, separate from drafts and templates.
  const launchKeys = {};
  let pickingModel = false, activeRefreshRecent = null;
  function recentModels(backend) {
    try {
      const items = JSON.parse(localStorage.getItem('kvmem-recent-models-'+backend) || '[]');
      return Array.isArray(items) ? items.filter(x => typeof x === 'string' && x.length < 8192).slice(0,8) : [];
    } catch { return []; }
  }
  function rememberModel(backend, path) {
    try { localStorage.setItem('kvmem-recent-models-'+backend, JSON.stringify([path,...recentModels(backend).filter(x=>x!==path)].slice(0,8))); } catch {}
  }
  function forgetRecentModel(backend, path) {
    try {
      const next = recentModels(backend).filter(x => x !== path);
      if (next.length) localStorage.setItem('kvmem-recent-models-'+backend, JSON.stringify(next));
      else localStorage.removeItem('kvmem-recent-models-'+backend);
    } catch {}
  }
  function recentModelLabel(path, items) {
    const parts = path.split(/[\\/]/).filter(Boolean), name = parts.at(-1) || path;
    const peers = items.filter(other => other !== path && other.split(/[\\/]/).at(-1)?.toLowerCase() === name.toLowerCase());
    if (!peers.length) return name;
    const parents = parts.slice(0,-1);
    for (let depth=1;depth<=parents.length;depth++) {
      const suffix = parents.slice(-depth).join('/');
      if (peers.every(other => other.split(/[\\/]/).filter(Boolean).slice(0,-1).slice(-depth).join('/').toLowerCase() !== suffix.toLowerCase())) {
        return name+' · '+suffix;
      }
    }
    return name+' · '+parents.join('/');
  }
  let selectedPreset = '', presetUndo = null;
  const DRAFT_KEY='kvmem-launch-draft-v2', TEMPLATE_KEY='kvmem-launch-templates-v1';
  function mtpHistoryDefault(spec){const value=spec?.default_history_policy;return ['first-layer','upstream-global'].includes(value)&&Array.isArray(spec?.history_policies)&&spec.history_policies.includes(value)?value:null;}
  const layerwiseResources={LayerwiseActivationRamMiB:'activation_ram_bytes',LayerwiseActivationDiskMiB:'activation_disk_bytes',LayerwiseStagingMiB:'staging_bytes',LayerwiseMetadataMiB:'metadata_bytes',LayerwiseActivationMetadataMiB:'activation_metadata_bytes'};
  // Existing concrete recipes keep their explicit values. Recipes without
  // resource overrides display the selected worker's native defaults.
  const explicitLayerwiseRecipeResources={
    llamacpp:{LayerwiseActivationRamMiB:256,LayerwiseActivationDiskMiB:0,LayerwiseStagingMiB:16,LayerwiseMetadataMiB:256,LayerwiseActivationMetadataMiB:128},
    polystrata:{LayerwiseActivationRamMiB:256,LayerwiseActivationDiskMiB:0,LayerwiseStagingMiB:16,LayerwiseMetadataMiB:256,LayerwiseActivationMetadataMiB:128},
    radiance:{LayerwiseActivationRamMiB:256,LayerwiseActivationDiskMiB:0,LayerwiseStagingMiB:16,LayerwiseMetadataMiB:256,LayerwiseActivationMetadataMiB:128}
  };
  let saveTimer=null, dirty=false, saveError=false, templateTab='builtin';
  // Paths and physical GPU placement are local choices, never baked into recipes.
  const commonPreset={Context:262144,Budget:47104,Reserve:2048,HostMiB:12288,MaxTokens:0,
    SinkTokens:'',RecentTokens:'',Concurrency:1,RetainedSessions:1,ThinkingBudget:16384,
    ReasoningEffort:'xhigh',PreserveThinking:true,SpeculativeMode:'mtp',VisionResidency:'cpu',VisionTokens:1024,
    QueryScorer:'page-softmax',GraphAlpha:0.2,Lrfu:false,ScoreAggregation:'mean',QueryMaxTokens:512,QueryReplayMaxTokens:2048};
  const ninferDefaultPreset={...commonPreset,Backend:'ninfer',QueryMaxTokens:0,QueryReplayMaxTokens:0,ThinkingMode:'on',ThinkingBudget:0,KvType:'int8',Prefill:256,DraftTokens:4,DraftPolicy:'adaptive',NgramDrafts:31,NgramMinMatch:12,FastPrefill:true,DeviceProfile:'auto',Vision:true};
  const presets = [
    {id:'radiance',title:['RX 9000 系列 16GB · 极速档','RX 9000 Series 16GB · Speed'],note:['256K 上下文 · 36K KV · CPU 视觉','256K context · 36K KV · CPU vision'],parameters:{...commonPreset,"Backend":"radiance","Budget":36864,"Reserve":4096,"KvType":"fp8","StateCacheType":"f32","Prefill":256,"SpeculativeMode":"dflash2","DraftTokens":7,"DraftPolicy":"fixed","Vision":true,"ThinkingMode":"on","ThinkingBudget":0,"VramReserveMiB":256,"EmbeddingPlacement":"ram","CpuThreads":8,"VisionCacheMiB":64,"VisionTokens":256,"NgramDrafts":0,"NgramMinMatch":12}},
    {id:'ninfer-speed',title:['NInfer · 极速档','NInfer · Speed'],
      parameters:{...ninferDefaultPreset,SpeculativeMode:'dflash2',DraftTokens:5,DraftPolicy:'fixed',Budget:36*1024,Reserve:4*1024,NgramDrafts:0},
      note:['启用 DFlash2，历史 KV 预算较少，侧重响应速度。','Uses DFlash2 with a smaller history KV budget, prioritizing response speed.']},
    {id:'ninfer-quality',title:['NInfer · 质量档','NInfer · Quality'],
      parameters:{...ninferDefaultPreset,SpeculativeMode:'mtp',DraftTokens:3,Budget:48*1024,Reserve:4*1024,NgramDrafts:0},
      note:['启用 MTP，历史 KV 预算较大，侧重保留更多历史信息。','Uses MTP with a larger history KV budget, retaining more historical context.']},
    {id:'ninfer-bonsai-8gb',title:['Bonsai 2.5 27B · 8 GB 单卡','Bonsai 2.5 27B · 8 GB single GPU'],
      parameters:{Backend:'ninfer',RecallStrategy:'layerwise',Context:262144,Budget:26944,Reserve:4096,
        Prefill:256,MaxTokens:0,HostMiB:8192,SinkTokens:'',RecentTokens:'',KvType:'rk4v4',
        Concurrency:1,RetainedSessions:2,SpeculativeMode:'mtp',DraftTokens:3,DraftPolicy:'adaptive',
        NgramDrafts:0,FastPrefill:false,DeviceProfile:'off',ThinkingMode:'off',PreserveThinking:false,
        Vision:true,VisionResidency:'overlay',VisionTokens:1024,
        EmbeddingPlacement:'ram',WorkerArgs:['--cuda-graph-allowance-mib','16']},
      note:['适用于 Bonsai 2.5 27B T5 Vision，256K 上下文、RK4V4、Host 嵌入和 Overlay 视觉。',
        'For Bonsai 2.5 27B T5 Vision with 256K context, RK4V4, host embeddings and overlay vision.']},
    {id:'llamacpp-default',title:['llama.cpp · 默认模板','llama.cpp · Default template'],parameters:{...commonPreset,Backend:'llamacpp',ThinkingMode:'on',ReasoningEffort:'medium',KvTypeK:'q8_0',KvTypeV:'q8_0',Prefill:512,SpeculativeMode:'none',DraftTokens:0,DraftPolicy:'fixed',Vision:false}},
    {id:'llamacpp-glimmer-1m',title:['Glimmer 1.5 · 1M 上下文（12G+ · DFlash2）','Glimmer 1.5 · 1M Context (12GB+ · DFlash2)'],
      note:['12G+ 通用 · 1M 上下文 · 96K 驻留 · DFlash2 (15) 加速（需另选草稿 GGUF；如显存紧张可适当调低预算）','12GB+ · 1M context · 96K budget · DFlash2 (15) (select draft GGUF; lower budget if VRAM is tight)'],
      parameters:{...commonPreset,Backend:'llamacpp',Context:1048576,Budget:98304,Reserve:2048,HostMiB:12288,Prefill:512,KvTypeK:'q8_0',KvTypeV:'q8_0',SpeculativeMode:'dflash2',DraftTokens:15,DraftPolicy:'fixed',Vision:false,ThinkingMode:'on',ReasoningEffort:'medium',ThinkingBudget:0,PreserveThinking:true,MaxTokens:0,RetainedSessions:1}},
    {id:'polystrata-default',title:['PolyStrata · 极速档','PolyStrata · Speed'],parameters:{...commonPreset,Backend:'polystrata',Budget:16384,Reserve:2048,ThinkingBudget:8192,ThinkingMode:'on',ReasoningEffort:'medium',KvType:'q8_0',Prefill:1024,SpeculativeMode:'none',DraftTokens:0,DraftPolicy:'fixed',Vision:false,RetainedSessions:2,VramReserveMiB:256,WorkerArgs:['--elastic-experts-headroom','--elastic-headroom-mib','auto','--elastic-physical-reserve-mib','512']},
      note:['6 GB+ 通用（Qwen4 等）· 16K 驻留 · 8K 思考上限 · 2K 预留，侧重速度','6 GB+ (Qwen4, etc.) · 16K budget · 8K thinking cap · 2K reserve, prioritizes speed']},
    {id:'polystrata-quality',title:['PolyStrata · 质量档','PolyStrata · Quality'],parameters:{...commonPreset,Backend:'polystrata',Budget:32768,Reserve:4096,SinkTokens:8192,RecentTokens:8192,CacheMinTokens:2048,ThinkingBudget:16384,ThinkingMode:'on',ReasoningEffort:'medium',KvType:'q8_0',Prefill:2048,SpeculativeMode:'none',DraftTokens:0,DraftPolicy:'fixed',Vision:false,RetainedSessions:4,VramReserveMiB:256,WorkerArgs:['--elastic-experts-headroom','--elastic-headroom-mib','auto','--elastic-physical-reserve-mib','512']},
      note:['6 GB+ 通用 · 32K 驻留 · 16K 思考上限 · 8K+8K 首尾保留 · 3 空闲会话，侧重长思考与 Agent 多轮','6 GB+ · 32K budget · 16K thinking cap · 8K sink + 8K recent · 3 idle sessions, better for Agents & long thinking']},
    {id:'polystrata-skydive',title:['PolyStrata · Fly 语音桌面','PolyStrata · Fly Voice Desktop'],
      parameters:{...commonPreset,Backend:'polystrata',Budget:16384,Reserve:2048,
        ThinkingBudget:4096,ThinkingMode:'on',ReasoningEffort:'medium',KvType:'q8_0',Prefill:1024,
        SpeculativeMode:'none',DraftTokens:0,DraftPolicy:'fixed',
        Vision:true,VisionResidency:'cpu',VisionTokens:1024,
        RetainedSessions:8,VramReserveMiB:256,
        WorkerArgs:['--elastic-experts-headroom','--elastic-headroom-mib','auto','--elastic-physical-reserve-mib','512','--shared-prefix-mib','512']},
      note:['Fly 语音桌面推荐 · 8 会话保留 · 512 MiB 全局静态前缀锚点 · CPU 视觉 · 全双工预填（需多模态 GGUF 与配套 mmproj；未选 mmproj 时可在模板与图像页指定或关闭视觉）',
        'Fly Voice Desktop · 8 retained sessions · 512 MiB shared prefix anchor · CPU vision · full-duplex prefill (multimodal GGUF + mmproj; pick mmproj in Templates & vision or disable vision for text-only)']},
    {id:'polystrata-inkling2-16gb',title:['PolyStrata · Inkling 2 Mini · 16GB 加速版','PolyStrata · Inkling 2 Mini · 16GB Fast (dSpark)'],
      parameters:{...commonPreset,Backend:'polystrata',Context:262144,Budget:16384,Reserve:2048,HostMiB:12288,
        KvType:'q8_0',Prefill:1024,ThinkingMode:'on',ThinkingBudget:0,ReasoningEffort:'medium',
        SpeculativeMode:'mtp',DraftTokens:3,DraftPolicy:'adaptive',ModelAlias:'kvmem-polystrata-inkling2',Vision:false,
        RetainedSessions:2,VramReserveMiB:256,WorkerArgs:[]},
      note:['16GB 显卡 · 16K 驻留 · 2K 预留 · dSpark 加速（需另选 dSpark GGUF）','16GB GPU · 16K budget · 2K reserve · dSpark MTP (select matching dSpark GGUF)']},
    {id:'ninfer-layerwise',title:['NInfer · 分层召回（实验）','NInfer · Layerwise (Experimental)'],
      note:['文本、无草稿起点；仍需当前 worker 确认该组合。','Text without drafts; the selected worker must qualify this combination.'],
      parameters:{Backend:'ninfer',RecallStrategy:'layerwise',Context:262144,Budget:32768,Reserve:1024,HostMiB:16384,
        Prefill:256,MaxTokens:1024,Concurrency:1,RetainedSessions:1,
        SpeculativeMode:'none',DraftTokens:0,DraftPolicy:'fixed',Vision:false,ThinkingMode:'on',
        SinkTokens:'',RecentTokens:'',KvType:'bf16'}},
  ].map(p=>({...p,note:p.note||['256K 上下文 · 46K 驻留 · 2K 生成预留','256K context · 46K resident · 2K reserve']}));
  // A PolyStrata recipe does not know the model yet. Only a manual choice overrides the GGUF default.
  for(const preset of presets)if(preset.parameters.Backend==='polystrata')delete preset.parameters.PreserveThinking;
  const enginePreset=backend=>structuredClone(presets.find(p=>p.parameters.Backend===backend).parameters);
  const BACKENDS_KEY='kvmem-launch-backends-v1';
  const defaults={Backend:'ninfer',Model:'',Worker:'',Gpu:'',Context:262144,Budget:32768,HostMiB:16384,Reserve:1024,Prefill:128,MaxTokens:1024,Port:18200,ListenHost:'127.0.0.1',SinkTokens:'',RecentTokens:''};
  function computeAutoKeepTokens(budget, block) {
    if (!Number.isInteger(block) || block <= 0 || !Number.isInteger(budget) || budget < 2 * block) return null;
    const alignedBudget = Math.floor(budget / block) * block;
    if (alignedBudget < 2 * block) return null;
    const budgetBlocks = Math.floor(alignedBudget / block);
    const onePct = Math.floor((alignedBudget + 99) / 100);
    const rawTokens = Math.min(2048, Math.max(1024, onePct));
    const rawBlocks = Math.floor((rawTokens + block - 1) / block);
    const capBlocks = Math.max(1, Math.floor(budgetBlocks / 4));
    return Math.min(rawBlocks, capBlocks) * block;
  }
  // Resource and feature edits belong to each engine; placement and listener stay explicit.
  const sharedSettings=['Gpu','Port','ListenHost','PluginLiveCompact','PluginLiveCompactBudgetGuard','PluginLiveCompactFailureEvidence','PluginLiveCompactDelayedEvidence','PluginLiveCompactFocusedEvidence'];
  const names={llamacpp:'llama.cpp · Dense',ninfer:'NInfer · Dense',polystrata:'PolyStrata · MoE',radiance:'Radiance · AMD'};
  const modelFormat=b=>info?.backend_capabilities?.[b]?.model_format||(b==='radiance'?'.rad':b==='ninfer'?'.ninfer':'.gguf');
  const groups=[['缓存与历史','Cache & history'],['硬件与加速','Hardware & acceleration'],['多卡设置','Multi-GPU'],['思考设置','Thinking settings'],['模板与图像','Templates & vision'],['服务与并发','Service & concurrency'],['召回策略','Recall policy']];
  const make=(tag,attrs={},text)=>{const el=document.createElement(tag);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));if(text!==undefined)el.textContent=text;return el;};
  function healthParameters(){
    const parameters={};
    const backend=root.querySelector('[data-param=Backend]')?.value;
    const keys=['Backend','Model','Worker','Vision','Mmproj','VisionWorker','Tokenizer','ChatTemplateFile','SpeculativeMode','MtpDrafts','DraftTokens','DraftModel','KvType','RecallStrategy'];
    if(backend==='polystrata')keys.push('Concurrency','RetainedSessions','VisionResidency','Gpu','RocmPath','DmtpDir','DmtpWeights','DraftScreen','Leviathan','BatchMtpCap','DraftVocabFile');
    if(backend==='llamacpp')keys.push('Gpu','RocmPath');
    if(backend==='ninfer')keys.push('Gpu','VisionResidency','FastPrefill','Context','HostMiB','DiskEnabled','DiskMiB','Budget','Reserve','Concurrency');
    for(const key of keys){
      const el=root.querySelector(`[data-param=${key}]`);
      if(!el||el.disabled)continue;
      if(el.type==='checkbox')parameters[key]=el.checked;
      else if(el.multiple){
        const val=Array.from(el.selectedOptions,x=>x.value).filter(Boolean).join(',');
        if(val)parameters[key]=val;
      }else if(el.value!==''){
        const val=el.dataset.booleanSelect==='true'?el.value==='true':(el.type==='number'||el.dataset.valueType==='number')?Number(el.value):el.value;
        if(typeof val==='number'&&(!Number.isInteger(val)||val<0||val>2147483647))continue;
        parameters[key]=val;
      }
    }
    if(parameters.RetainedSessions!==undefined)parameters.RetainedSessions+=1;
    return parameters;
  }
  function selectedGpuMemoryMiB(gpuSpec){
    const ids=String(gpuSpec||'').split(',').map(s=>s.trim()).filter(Boolean);
    const devices=Array.isArray(info?.gpus)?info.gpus:[];
    if(!ids.length||!devices.length)return null;
    const values=ids.map(id=>Number(devices.find(g=>g.uuid===id)?.memory_mib)).filter(v=>Number.isFinite(v)&&v>0);
    return values.length?Math.min(...values):null;
  }
  function polyVramDmtpAllowed(gpuSpec){
    const vramMiB=selectedGpuMemoryMiB(gpuSpec);
    return vramMiB===null||vramMiB>=POLY_DMTP_MIN_VRAM_MIB;
  }
  function polyGpuIsHip(gpuSpec){
    const ids=String(gpuSpec||'').split(',').map(s=>s.trim()).filter(Boolean);
    return ids.some(id=>{
      const vendor=info?.gpus?.find(g=>g.uuid===id)?.vendor;
      return (vendor&&vendor.toLowerCase()==='amd')||/^GPU-[0-9a-fA-F]{32}$|^[0-9]{1,10}$/.test(id);
    });
  }
  function polyVisionOverlayAllowed(gpuSpec,result){
    const ids=String(gpuSpec||'').split(',').map(s=>s.trim()).filter(Boolean);
    if(ids.length>1||polyGpuIsHip(gpuSpec))return false;
    if(root.querySelector('[data-param=RocmPath]')?.value?.trim())return false;
    if(result?.model?.vision_overlay_supported===false||workerContract?.worker?.vision_overlay===false)return false;
    const vramMiB=selectedGpuMemoryMiB(gpuSpec);
    return vramMiB===null||vramMiB>=POLY_VISION_OVERLAY_MIN_VRAM_MIB;
  }
  function polyAdaptationKey(parameters){
    const ids=String(parameters.Gpu||'').split(',').map(s=>s.trim()).filter(Boolean);
    const vramMiB=selectedGpuMemoryMiB(parameters.Gpu);
    const vramTier=vramMiB===null?'unknown':vramMiB>=POLY_DMTP_MIN_VRAM_MIB?'ge10g':vramMiB>=POLY_VISION_OVERLAY_MIN_VRAM_MIB?'ge7g':'lt7g';
    const gpuTier=`${vramTier}:${polyGpuIsHip(parameters.Gpu)?'hip':'cuda'}:${ids.length>1?'multi':'single'}`;
    return JSON.stringify([parameters.Backend,parameters.Model,parameters.Worker,parameters.RocmPath||'',parameters.ChatTemplateFile||'',gpuTier]);
  }
  function llamaAdaptationKey(parameters){
    const ids=String(parameters.Gpu||'').split(',').map(s=>s.trim()).filter(Boolean);
    const dflashCap=info?.speculative_capabilities?.llamacpp?.dflash2;
    const dflashMaxDevices=Number.isInteger(dflashCap?.max_devices)?dflashCap.max_devices:1;
    const gpuTier=ids.length>dflashMaxDevices?'multi':'single';
    return JSON.stringify([parameters.Backend,parameters.Model,parameters.Worker,parameters.RocmPath||'',parameters.ChatTemplateFile||'',gpuTier]);
  }
  function healthBlocks(){
    if(health?.can_start===false)return true;
    if(healthState==='checking'&&info?.model_inspection_version===1){
      const p=healthParameters();
      if(p.Backend==='polystrata'&&p.Model?.trim()&&p.RecallStrategy!=='layerwise'){
        const key=polyAdaptationKey(p);
        if(polyAdaptedModel!==key)return true;
      }
      if(p.Backend==='llamacpp'&&p.Model?.trim()){
        const key=llamaAdaptationKey(p);
        if(llamaAdaptedModel!==key)return true;
      }
    }
    return false;
  }
  function workerSelection(){
    const backend=root.querySelector('[data-param=Backend]')?.value;
    const rocm=['polystrata','llamacpp'].includes(backend)?root.querySelector('[data-param=RocmPath]')?.value||'':'';
    const gpuEl=root.querySelector('[data-param=Gpu]');
    const gpu=(backend==='polystrata'||backend==='llamacpp')&&gpuEl?(gpuEl.multiple?Array.from(gpuEl.selectedOptions,x=>x.value).filter(Boolean).join(','):gpuEl.value||''):'';
    return {Backend:backend,
      Worker:root.querySelector('[data-param=Worker]')?.value||'',
      ...(rocm?{RocmPath:rocm}:{}),
      ...(gpu?{Gpu:gpu}:{}),
      RecallStrategy:root.querySelector('[data-param=RecallStrategy]')?.value||'legacy'};
  }
  function workerProbeSelection(){return {...workerSelection(),RecallStrategy:'layerwise'};}
  function currentWorkerProfile(){return workerSelection().RecallStrategy==='layerwise'&&workerKey===JSON.stringify(workerProbeSelection())?workerContract?.profile:null;}
  function workerTokenConstraints(profile,cap,concurrency){
    const limit=(owner,key)=>{
      if(!owner||!Object.hasOwn(owner,key))return null;
      const value=owner[key];
      if(!Number.isInteger(value)||value<1||value>2147483647)throw Error('Invalid worker token constraint: '+key);
      return value;
    };
    const minimum=limit(profile,'minimum_window_tokens'),maximum=limit(cap,'max_ngram_draft_tokens'),concurrent=limit(cap,'max_ngram_draft_tokens_concurrent');
    return {minimum,maximum:concurrency>1&&concurrent!==null?(maximum===null?concurrent:Math.min(maximum,concurrent)):maximum};
  }
  function syncWorkerTokenConstraints(profile,cap,layerwise,enabled){
    const get=key=>root.querySelector(`[data-param=${key}]`),budget=get('Budget'),reserve=get('Reserve'),ngram=get('NgramDrafts');
    let limits={minimum:null,maximum:null},error='';
    if(layerwise){try{limits=workerTokenConstraints(profile,cap,Number(get('Concurrency')?.value||1));}catch(failure){error=failure.message;}}
    const window=Number(budget?.value)+Number(reserve?.value);
    budget?.setCustomValidity(error||(layerwise&&limits.minimum!==null&&budget?.value!==''&&reserve?.value!==''&&window<limits.minimum?
      tr('此 worker 要求 Budget + Reserve 至少为 ','This worker requires Budget + Reserve of at least ')+limits.minimum+' tokens.':''));
    if(ngram){
      ngram.max=String(limits.maximum??63);
      const requested=Number(ngram.value);
      ngram.setCustomValidity(error||(layerwise&&enabled&&requested>0&&(cap.ngram!==true||limits.maximum!==null&&requested>limits.maximum)?
        cap.ngram!==true?tr('此 worker 未验证 N-gram；当前选择已保留。','This worker does not qualify N-gram drafts; your selection is retained.'):
        tr('此 worker 在所选并发下的 N-gram 上限为 ','This worker limits N-gram drafts at this concurrency to ')+limits.maximum+tr('；当前选择已保留。','; your selection is retained.'):''));
    }
  }
  function workerResourceDefaults(profile){
    const supplied=profile?.default_resources;
    if(supplied===undefined)return {};
    if(!supplied||typeof supplied!=='object'||Array.isArray(supplied))throw Error('Invalid worker resource defaults');
    const values={};
    for(const [key,native] of Object.entries(layerwiseResources)){
      if(!Object.hasOwn(supplied,native))continue;
      const value=supplied[native],zeroAllowed=['LayerwiseActivationRamMiB','LayerwiseActivationDiskMiB'].includes(key);
      if(!Number.isSafeInteger(value)||value<0||value>2147483647*1048576||(!zeroAllowed&&value===0))throw Error('Invalid worker resource default: '+native);
      if(value%1048576===0)values[key]=value/1048576;
    }
    return values;
  }
  function syncWorkerResourceDefaults(profile){
    const key=JSON.stringify(workerSelection()),values=workerResourceDefaults(profile);
    for(const name of Object.keys(layerwiseResources)){
      const input=root.querySelector(`[data-param=${name}]`);if(!input)continue;
      if(input.dataset.workerDefault!==undefined&&(!profile||input.dataset.defaultWorker!==key||!Object.hasOwn(values,name))){
        if(input.value===input.dataset.workerDefault)input.value='';
        delete input.dataset.workerDefault;delete input.dataset.defaultWorker;delete input.dataset.uiOnly;
      }
      const autoDefault=(name==='LayerwiseMetadataMiB'&&profile?.checkpoint_retention?.metadata_default==='auto')||
        (name==='LayerwiseStagingMiB'&&profile?.staging_default==='auto');
      input.placeholder=autoDefault?tr('自动','Auto'):tr('未报告','Not reported');
      if(input.value===''&&Object.hasOwn(values,name)){
        input.value=String(values[name]);input.dataset.workerDefault=input.value;input.dataset.defaultWorker=key;input.dataset.uiOnly='true';
      }else if(input.dataset.workerDefault!==undefined&&input.value===input.dataset.workerDefault&&Object.hasOwn(values,name)){
        input.value=String(values[name]);input.dataset.workerDefault=input.value;
      }
    }
  }
  function resourceOverride(input){return input.dataset.workerDefault===undefined||input.value!==input.dataset.workerDefault;}
  function syncRecallOptions(){
    const select=root.querySelector('[data-param=RecallStrategy]');if(!select)return;
    const option=select.querySelector('option[value=layerwise]');
    const current=workerKey===JSON.stringify(workerProbeSelection());
    const state=configurationLocked()?'running':!current?'checking':workerError?(workerContract?'unsupported':'error'):workerContract?.profile?.available===true?'ready':'checking';
    const suffix={checking:tr('（正在检查支持情况）',' (Checking support)'),unsupported:tr('（此推理后端暂不支持）',' (Not yet supported by this backend)'),error:tr('（暂时无法确认支持）',' (Support could not be checked)')};
    select.dataset.capabilityState=state;
    option.disabled=state!=='ready'&&!(state==='running'&&select.value==='layerwise');
    option.textContent=tr('分层召回 · 当前层 Q（实验）','Layerwise recall · current-layer Q (Experimental)')+(suffix[state]||'');
    select.setCustomValidity(select.value==='layerwise'&&option.disabled?option.textContent:'');
  }
  function polyLayerwiseIssue(){
    const backend=root.querySelector('[data-param=Backend]')?.value;
    if(backend!=='polystrata'||root.querySelector('[data-param=RecallStrategy]')?.value!=='layerwise')return '';
    const gpuEl=root.querySelector('[data-param=Gpu]');
    const gpus=gpuEl?.multiple?Array.from(gpuEl.selectedOptions,o=>o.value):(gpuEl?.value||'').split(',').filter(Boolean);
    const hip=workerContract?.worker?.gpu_backend==='hip'||!!root.querySelector('[data-param=RocmPath]')?.value?.trim()||polyGpuIsHip(gpus.join(','));
    const arch=health?.model?.architecture_id||health?.model?.architecture;
    const contract=workerContract?.profile;
    const wrongModel=Boolean(arch&&contract?.model_architectures?.length&&!contract.model_architectures.includes(arch));
    if(hip||wrongModel)return tr('此分层策略需要 CUDA 单卡和兼容的 Qwen4 模型。','This Layerwise profile requires one CUDA GPU and a compatible Qwen4 model.');
    return '';
  }
  function workerBlocks(){return workerSelection().RecallStrategy==='layerwise'&&(currentWorkerProfile()?.available!==true||Boolean(polyLayerwiseIssue()));}
  function scheduleWorkerCapabilities(force=false){
    if(!info||configurationLocked())return;
    // Probe before selection, so unsupported strategies are already disabled.
    const parameters=workerProbeSelection(),key=JSON.stringify(parameters);
    if(!force&&key===workerKey){syncWorkerResourceDefaults(currentWorkerProfile());return;}
    workerKey=key;workerContract=null;workerError='';clearTimeout(workerTimer);workerAbort?.abort();
    syncWorkerResourceDefaults(null);
    const sequence=++workerSequence;
    if(info.worker_capabilities_version!==1){workerError=tr('请更新控制台以读取当前 worker 能力。','Update the console to read the selected worker capabilities.');return;}
    workerTimer=setTimeout(async()=>{
      const controller=new AbortController();workerAbort=controller;
      const timeout=setTimeout(()=>controller.abort(),12000);
      try{
        const response=await fetch('/api/launcher/worker-capabilities',{method:'POST',headers:{'Content-Type':'application/json','X-KVMem-Token':info.token},body:JSON.stringify({schema_version:1,parameters}),signal:controller.signal});
        const result=await response.json();
        if(!response.ok)throw Error(result.error||'Worker capability check failed');
        if(result.schema_version!==1||result.backend!==parameters.Backend||result.strategy!==parameters.RecallStrategy||result.requested_worker!==parameters.Worker||!result.worker?.executable_sha256)throw Error('Worker capability response mismatch');
        if(sequence!==workerSequence||key!==JSON.stringify(workerProbeSelection()))return;
        workerContract=result;
        syncWorkerResourceDefaults(currentWorkerProfile());
        if(result.profile?.available!==true)workerError=tr('此 worker 未声明支持所选召回策略。','This worker does not declare the selected recall strategy.');
      }catch(error){if(sequence!==workerSequence||key!==JSON.stringify(workerProbeSelection()))return;workerContract=null;workerError=error.message;}
      finally{clearTimeout(timeout);if(sequence===workerSequence&&!configurationLocked()){syncDependencies();if(typeof renderHealth==='function'&&typeof healthState!=='undefined'&&healthState!=='checking')renderHealth();updateStatus(runtime);}}
    },force?0:250);
  }
  const isSealKv=value=>value==='sk4v4'||value==='sk4v2'||value==='sk2v2';
  const kvLabel=value=>isSealKv(value)?'SealKV · '+value:value;
  function selectSealKv(){
    const get=key=>root.querySelector(`[data-param=${key}]`);
    if(!isSealKv(get('KvType').value))return;
    // Apply the compatible settings once. Keep later manual edits visible for validation.
    const halfLife=workerContract?.profile?.indexer_half_life===false?'':4096;
    for(const [key,value] of Object.entries({RecallStrategy:'layerwise',BlockTokens:64,
      LayerwiseQueryScorer:'qsa_indexer',LayerwisePrefillScorer:'indexer_raw',LayerwiseIndexerHalfLife:halfLife,
      Concurrency:1,SpeculativeMode:'none',DraftTokens:0,DraftPolicy:'fixed',DmtpDir:'',DraftVocabFile:'',BatchMtpCap:'',LayerwiseActivationDiskMiB:0})){
      if(get(key)){get(key).value=String(value);if(key==='DmtpDir')get(key).title='';}
    }
    for(const key of ['Vision','DiskEnabled','DraftScreen','Leviathan'])if(get(key))get(key).checked=false;
    polyAutoSpecMode='';polyAutoDraftModel='';polyAutoVision=false;
    polyAdaptedModel=polyAdaptationKey(healthParameters());
  }
  function kvTypes(backend,current){
    if(backend==='polystrata'){
      const types=['f16','q8_0','int8','int8k'];
      if(current==='fp8'||current==='nvfp4'||current==='q4_0'||isSealKv(current))types.push(current);
      return types;
    }
    if(backend==='radiance')return ['fp8','bf16','fp8_v4','k6_v4'];
    return ['int8','bf16','fp8','nvfp4','k8v4','rk8v4','rk4v4','rk4v4-e8','rk2v4-e8'];
  }
  function preferredKvType(backend,arch,types,previous){
    if(types.includes(previous))return previous;
    if(backend==='polystrata'&&(arch==='qwen35moe'||arch==='qwen4exp'||arch==='inkling2_loop'||arch==='inkling2')&&types.includes('q8_0'))return 'q8_0';
    return types[0];
  }
  function syncKvTypes(backend,modelKey){
    const select=root.querySelector('[data-param=KvType]');
    if(!select)return null;
    const previous=select.value;
    const checked=modelKv?.key===modelKey;
    const notice=root.querySelector('[data-kv-change]');
    if(notice&&!checked)notice.hidden=true;
    const detected=checked?modelKv.types:null;
    const types=Array.isArray(detected)&&detected.length?detected:kvTypes(backend,checked?null:previous);
    if([...select.options].map(option=>option.value).join(',')===types.join(','))return null;
    select.replaceChildren(...types.map(value=>make('option',{value},kvLabel(value))));
    select.value=preferredKvType(backend,checked?(modelKv.arch||''):'',types,previous);
    if(notice&&checked&&previous&&previous!==select.value&&Array.isArray(detected)&&detected.length){
      notice.textContent=tr(
        `当前 ${modelKv.arch} 配置不支持 ${previous}，已切换到 ${select.value}。可选格式为 ${types.join('、')}。`,
        `The current ${modelKv.arch} configuration does not support ${previous}. Switched to ${select.value}. Available formats include ${types.join(', ')}.`);
      notice.hidden=false;
    }
    return select.value!==previous?select.value:null;
  }
  function defaultBackendEfforts(backend){
    if(backend==='polystrata')return ['low','medium','xhigh'];
    if(backend==='radiance')return ['low','medium','high','xhigh','max'];
    return ['minimal','low','medium','high','xhigh','max'];
  }
  function syncReasoningEfforts(backend,modelKey){
    const select=root.querySelector('[data-param=ReasoningEffort]');
    if(!select)return null;
    const previous=select.value;
    const matched=Boolean(modelKey)&&modelEffort?.key===modelKey&&Array.isArray(modelEffort.efforts);
    const poly=backend==='polystrata';
    if(matched&&modelEffort.efforts.length===0){
      const label=tr('当前模型仅支持思考开/关（无强度分档）','Binary thinking on/off only (no effort levels)');
      const curVals=[...select.options].map(o=>o.value).join(',');
      if(curVals!==''||select.dataset.effortUnsupported!=='true'){
        select.replaceChildren(make('option',{value:''},label));
      }
      select.value='';
      select.dataset.effortUnsupported='true';
      select.disabled=true;
      return previous!==''?'':null;
    }
    delete select.dataset.effortUnsupported;
    const list=(matched&&modelEffort.efforts.length>0)?modelEffort.efforts:defaultBackendEfforts(backend);
    const coeffs=matched?(modelEffort.coeffs||{}):{};
    const opts=[...(!poly?[['',tr('不设置强度','No effort override')]]:[]),
      ...list.map(lv=>[lv,coeffs[lv]!==undefined?`${lv} (${coeffs[lv]})`:lv])];
    const sig=opts.map(([v,t])=>`${v}=${t}`).join('|');
    if(select.dataset.effortSignature!==sig){
      select.replaceChildren(...opts.map(([value,label])=>make('option',{value},label)));
      select.dataset.effortSignature=sig;
    }
    const valid=new Set(opts.map(([v])=>v));
    const useDefault=matched&&effortApplyDefault&&!effortManuallySet&&Boolean(modelEffort.defaultEffort)&&valid.has(modelEffort.defaultEffort);
    let nextVal=useDefault?modelEffort.defaultEffort:(valid.has(previous)?previous:(matched&&valid.has(modelEffort.defaultEffort)?modelEffort.defaultEffort:(poly?(valid.has('medium')?'medium':list[0]||''):'')));
    if(matched)effortApplyDefault=false;
    if(!nextVal&&poly&&list.length)nextVal=list[0];
    select.value=nextVal;
    if(!configurationLocked()){
      const thinking=root.querySelector('[data-param=ThinkingMode]')?.value==='on';
      select.disabled=!thinking;
    }
    return select.value!==previous?select.value:null;
  }
  function adaptPolyModelDefaults(parameters,adaptKey,result){
    if(parameters.Backend!=='polystrata'||!result.model?.architecture||polyAdaptedModel===adaptKey)return false;
    polyAdaptedModel=adaptKey;
    const spec=root.querySelector('[data-param=SpeculativeMode]');
    if(!spec)return false;
    const layerwise=parameters.RecallStrategy==='layerwise';
    const draftTokens=root.querySelector('[data-param=DraftTokens]');
    const draftPolicy=root.querySelector('[data-param=DraftPolicy]');
    const draftModel=root.querySelector('[data-param=DraftModel]');
    const dmtpDir=root.querySelector('[data-param=DmtpDir]');
    const arch=result.model.architecture;
    const mtpPath=typeof result.model.mtp_auto_path==='string'?result.model.mtp_auto_path.trim():'';
    const dsparkPath=typeof result.model.dspark_auto_path==='string'?result.model.dspark_auto_path.trim():'';
    const currentDraft=draftModel?.value?.trim()||'';
    const isAutoDraft=Boolean(currentDraft&&(currentDraft===polyAutoDraftModel||currentDraft===mtpPath||currentDraft===dsparkPath));
    if(isAutoDraft){
      polyAutoDraftModel=currentDraft;
      if(spec.value==='mtp'&&!polyAutoSpecMode)polyAutoSpecMode='mtp';
    }
    const hasDraftModel=Boolean(currentDraft&&!isAutoDraft);
    const concurrency=Number(root.querySelector('[data-param=Concurrency]')?.value||1);
    const canAutoSpec=!polySpecManuallySet&&(spec.value==='none'||(polyAutoSpecMode&&spec.value===polyAutoSpecMode));
    let changed=false;
    if(!layerwise){
      if(arch==='qwen35moe'||arch==='qwen4exp'){
        const dmtpReady=arch==='qwen4exp'&&result.features?.dmtp==='present'&&result.features?.mtp==='present'&&!hasDraftModel&&concurrency===1;
        if(dmtpReady&&(canAutoSpec||polyModelSwitched)&&polyVramDmtpAllowed(parameters.Gpu)){
          if(spec.value!=='dmtp'||draftTokens?.value!=='7'||draftPolicy?.value!=='adaptive'||(dmtpDir&&!dmtpDir.value.trim())||(draftModel&&currentDraft)){
            spec.value='dmtp';
            if(draftModel&&currentDraft){draftModel.value='';draftModel.title='';}
            if(draftTokens)draftTokens.value='7';
            if(draftPolicy)draftPolicy.value='adaptive';
            if(dmtpDir&&!dmtpDir.value.trim()){dmtpDir.value='auto';dmtpDir.title='auto';}
            changed=true;
          }
          polyAutoSpecMode='dmtp';polyAutoDraftModel='';
        }else if(arch==='qwen35moe'&&spec.value==='dmtp'){
          if(result.features?.mtp==='present'||hasDraftModel){
            spec.value='mtp';
            if(!hasDraftModel&&draftModel&&currentDraft){draftModel.value='';draftModel.title='';}
            if(draftTokens)draftTokens.value='3';
            if(draftPolicy)draftPolicy.value='adaptive';
            if(dmtpDir){dmtpDir.value='';dmtpDir.title='';}
            polyAutoSpecMode=hasDraftModel?'':'mtp';polyAutoDraftModel='';
          }else if(mtpPath&&result.features?.mtp!=='unsupported'){
            spec.value='mtp';
            if(draftModel){draftModel.value=mtpPath;draftModel.title=mtpPath;}
            if(draftTokens)draftTokens.value='3';
            if(draftPolicy)draftPolicy.value='adaptive';
            if(dmtpDir){dmtpDir.value='';dmtpDir.title='';}
            polyAutoSpecMode='mtp';polyAutoDraftModel=mtpPath;
          }else{
            spec.value='none';
            if(draftModel&&currentDraft){draftModel.value='';draftModel.title='';}
            if(draftTokens)draftTokens.value='0';
            if(draftPolicy)draftPolicy.value='fixed';
            if(dmtpDir){dmtpDir.value='';dmtpDir.title='';}
            polyAutoSpecMode='';polyAutoDraftModel='';
          }
          changed=true;
        }else if(result.features?.mtp==='present'&&(canAutoSpec||polyModelSwitched)&&!hasDraftModel){
          if(spec.value!=='mtp'||draftTokens?.value!=='3'||draftPolicy?.value!=='adaptive'||(draftModel&&currentDraft)||(dmtpDir&&dmtpDir.value.trim())){
            spec.value='mtp';
            if(draftModel&&currentDraft){draftModel.value='';draftModel.title='';}
            if(draftTokens)draftTokens.value='3';
            if(draftPolicy)draftPolicy.value='adaptive';
            if(dmtpDir&&dmtpDir.value.trim()){dmtpDir.value='';dmtpDir.title='';}
            changed=true;
          }
          polyAutoSpecMode='mtp';polyAutoDraftModel='';
        }else if(mtpPath&&result.features?.mtp!=='unsupported'&&(canAutoSpec||polyModelSwitched)&&!hasDraftModel){
          if(spec.value!=='mtp'||currentDraft!==mtpPath||draftTokens?.value!=='3'||draftPolicy?.value!=='adaptive'||(dmtpDir&&dmtpDir.value.trim())){
            spec.value='mtp';
            if(draftModel){draftModel.value=mtpPath;draftModel.title=mtpPath;}
            if(draftTokens)draftTokens.value='3';
            if(draftPolicy)draftPolicy.value='adaptive';
            if(dmtpDir&&dmtpDir.value.trim()){dmtpDir.value='';dmtpDir.title='';}
            changed=true;
          }
          polyAutoSpecMode='mtp';polyAutoDraftModel=mtpPath;
        }else if(!hasDraftModel&&(canAutoSpec||polyModelSwitched)&&(spec.value==='dmtp'||(spec.value==='mtp'&&result.features?.mtp!=='present'&&!mtpPath))){
          spec.value='none';
          if(draftModel&&currentDraft){draftModel.value='';draftModel.title='';}
          if(draftTokens)draftTokens.value='0';
          if(draftPolicy)draftPolicy.value='fixed';
          if(dmtpDir){dmtpDir.value='';dmtpDir.title='';}
          polyAutoSpecMode='';polyAutoDraftModel='';
          changed=true;
        }
      }else if(arch==='gemma4'){
        if((result.features?.mtp==='unsupported'||spec.value==='dmtp'||(spec.value!=='none'&&(canAutoSpec||polyModelSwitched)&&!hasDraftModel))&&spec.value!=='none'){
          spec.value='none';
          if(draftModel&&isAutoDraft){draftModel.value='';draftModel.title='';}
          if(draftTokens)draftTokens.value='0';
          if(draftPolicy)draftPolicy.value='fixed';
          if(dmtpDir){dmtpDir.value='';dmtpDir.title='';}
          polyAutoSpecMode='';polyAutoDraftModel='';
          changed=true;
        }
      }else if(arch==='inkling2_loop'||arch==='inkling2'){
        const canAutoInkling=canAutoSpec||polyModelSwitched||spec.value==='dmtp'||(selectedPreset==='polystrata-inkling2-16gb'&&spec.value==='mtp'&&!currentDraft);
        if(dsparkPath&&result.features?.mtp!=='unsupported'&&!hasDraftModel&&canAutoInkling){
          if(spec.value!=='mtp'||currentDraft!==dsparkPath||draftTokens?.value!=='3'||draftPolicy?.value!=='adaptive'||(dmtpDir&&dmtpDir.value.trim())){
            spec.value='mtp';
            if(draftModel){draftModel.value=dsparkPath;draftModel.title=dsparkPath;}
            if(draftTokens)draftTokens.value='3';
            if(draftPolicy)draftPolicy.value='adaptive';
            if(dmtpDir&&dmtpDir.value.trim()){dmtpDir.value='';dmtpDir.title='';}
            changed=true;
          }
          polyAutoSpecMode='mtp';polyAutoDraftModel=dsparkPath;
        }else if(spec.value==='dmtp'||(selectedPreset!=='polystrata-inkling2-16gb'&&spec.value!=='none'&&!hasDraftModel)){
          spec.value='none';
          if(draftModel&&currentDraft){draftModel.value='';draftModel.title='';}
          if(draftTokens)draftTokens.value='0';
          if(draftPolicy)draftPolicy.value='fixed';
          if(dmtpDir){dmtpDir.value='';dmtpDir.title='';}
          polyAutoSpecMode='';polyAutoDraftModel='';
          changed=true;
        }
        if(result.checks?.some(c=>c.code==='inkling_multi_session_worker')){
          const conc=root.querySelector('[data-param=Concurrency]'),ret=root.querySelector('[data-param=RetainedSessions]');
          if(conc&&conc.value!=='1'){conc.value='1';changed=true;}
          if(ret&&ret.value!=='0'){ret.value='0';changed=true;}
        }
      }else{
        if(spec.value==='dmtp'||(polyAutoSpecMode&&spec.value===polyAutoSpecMode)){
          spec.value='none';
          if(draftModel&&isAutoDraft){draftModel.value='';draftModel.title='';}
          if(draftTokens)draftTokens.value='0';
          if(draftPolicy)draftPolicy.value='fixed';
          if(dmtpDir){dmtpDir.value='';dmtpDir.title='';}
          polyAutoSpecMode='';polyAutoDraftModel='';
          changed=true;
        }
      }
    }else if(arch!=='qwen4exp'){
      const unsupportedArch=!['qwen35moe','qwen4exp','gemma4','inkling2_loop','inkling2'].includes(arch);
      if(spec.value==='dmtp'||(unsupportedArch&&polyAutoSpecMode&&spec.value===polyAutoSpecMode)){
        spec.value='none';
        if(draftModel&&isAutoDraft){draftModel.value='';draftModel.title='';}
        if(draftTokens)draftTokens.value='0';
        if(draftPolicy)draftPolicy.value='fixed';
        if(dmtpDir){dmtpDir.value='';dmtpDir.title='';}
        polyAutoSpecMode='';polyAutoDraftModel='';
        changed=true;
      }
    }
    const visionInput=root.querySelector('[data-param=Vision]');
    const visionRes=root.querySelector('[data-param=VisionResidency]');
    const mmprojInput=root.querySelector('[data-param=Mmproj]');
    const hasManualMmproj=Boolean(mmprojInput?.value?.trim());
    const supportedPolyArch=['qwen35moe','qwen4exp','gemma4','inkling2_loop','inkling2'].includes(arch);
    const overlayAllowed=polyVisionOverlayAllowed(parameters.Gpu,result);
    const visionReady=supportedPolyArch&&!isSealKv(parameters.KvType)&&spec.value!=='dflash2'&&result.model?.vision_auto_ready===true&&result.features?.vision!=='unsupported';
    const canClearAutoVision=(polyAutoVision||polyModelSwitched)&&!hasManualMmproj;
    polyModelSwitched=false;
    if(visionInput&&!polyVisionManuallySet){
      const targetRes=overlayAllowed?'overlay':'cpu';
      if(layerwise){
        if(!visionReady&&canClearAutoVision&&visionInput.checked){
          visionInput.checked=false;
          polyAutoVision=false;
          if(visionRes&&visionRes.value==='overlay'&&!overlayAllowed)visionRes.value='cpu';
          changed=true;
        }else if(visionInput.checked&&visionRes&&visionRes.value==='overlay'&&!overlayAllowed){
          visionRes.value='cpu';
          changed=true;
        }else if(visionReady&&visionInput.checked){
          polyAutoVision=true;
        }
      }else if(visionReady&&(!visionInput.checked||polyAutoVision)){
        if(!visionInput.checked){visionInput.checked=true;changed=true;}
        if(visionRes&&visionRes.value!==targetRes){visionRes.value=targetRes;changed=true;}
        polyAutoVision=true;
      }else if(visionReady&&visionInput.checked){
        if(visionRes&&visionRes.value==='overlay'&&!overlayAllowed){visionRes.value='cpu';changed=true;}
        polyAutoVision=true;
      }else if(!visionReady&&canClearAutoVision&&visionInput.checked){
        visionInput.checked=false;
        polyAutoVision=false;
        if(visionRes&&visionRes.value==='overlay'&&!overlayAllowed)visionRes.value='cpu';
        changed=true;
      }
    }
    if(changed)syncDependencies();
    return changed;
  }
  function adaptLlamaModelDefaults(parameters,adaptKey,result){
    if(parameters.Backend!=='llamacpp'||!result.model?.architecture||llamaAdaptedModel===adaptKey)return false;
    llamaAdaptedModel=adaptKey;
    let changed=false;
    const visionInput=root.querySelector('[data-param=Vision]');
    const mmprojInput=root.querySelector('[data-param=Mmproj]');
    if(visionInput&&!llamaVisionManuallySet&&typeof result.model.vision_auto_ready==='boolean'){
      if(result.model.vision_auto_ready&&!visionInput.checked){
        visionInput.checked=true;changed=true;
      }else if(!result.model.vision_auto_ready&&visionInput.checked&&!mmprojInput?.value?.trim()){
        visionInput.checked=false;changed=true;
      }
    }
    const spec=root.querySelector('[data-param=SpeculativeMode]');
    const draftTokens=root.querySelector('[data-param=DraftTokens]');
    const draftPolicy=root.querySelector('[data-param=DraftPolicy]');
    const draftModel=root.querySelector('[data-param=DraftModel]');
    if(spec){
      const gpuEl=root.querySelector('[data-param=Gpu]');
      const selectedGpuCount=gpuEl?.multiple?gpuEl.selectedOptions.length:(parameters.Gpu||'').split(',').filter(Boolean).length;
      const mtpState=result.features?.mtp??result.model?.mtp;
      const mtpPath=typeof result.model.mtp_auto_path==='string'?result.model.mtp_auto_path.trim():'';
      const dflashPath=typeof result.model.dflash_auto_path==='string'?result.model.dflash_auto_path.trim():'';
      const currentDraft=draftModel?.value?.trim()||'';
      const isAutoDraft=Boolean(currentDraft&&(currentDraft===llamaAutoDraftModel||currentDraft===dflashPath||currentDraft===mtpPath));
      if(isAutoDraft)llamaAutoDraftModel=currentDraft;
      const hasManualDraft=Boolean(currentDraft&&!isAutoDraft);
      const canAutoSpec=!llamaSpecManuallySet||(llamaAutoSpecMode&&spec.value===llamaAutoSpecMode);
      const mtpOpt=spec.querySelector('option[value=mtp]');
      const mtpCap=info?.speculative_capabilities?.llamacpp?.mtp;
      const maxMtpTok=Number.isInteger(mtpCap?.max_draft_tokens)?mtpCap.max_draft_tokens:5;
      const mtpMaxDevices=Number.isInteger(mtpCap?.max_devices)?mtpCap.max_devices:8;
      const mtpAllowed=Boolean(mtpOpt&&!mtpOpt.disabled&&selectedGpuCount<=mtpMaxDevices);
      const dflashOpt=spec.querySelector('option[value=dflash2]');
      const dflashCap=info?.speculative_capabilities?.llamacpp?.dflash2;
      const dflashMaxDevices=Number.isInteger(dflashCap?.max_devices)?dflashCap.max_devices:1;
      const dflashReadyOpt=Boolean(dflashOpt&&!dflashOpt.disabled&&selectedGpuCount<=dflashMaxDevices);
      const dflashAllowed=Boolean(dflashPath&&dflashReadyOpt);
      if(mtpState==='present'&&mtpAllowed){
        if(canAutoSpec&&!hasManualDraft){
          const needMode=spec.value!=='mtp';
          const needClearDraft=Boolean(currentDraft);
          const needTok=Boolean(draftTokens&&(Number(draftTokens.value)<=0||Number(draftTokens.value)>maxMtpTok||needMode));
          if(needMode||needClearDraft||needTok){
            spec.value='mtp';
            if(draftModel&&currentDraft){draftModel.value='';draftModel.title='';}
            if(draftTokens&&(Number(draftTokens.value)<=0||Number(draftTokens.value)>maxMtpTok||needMode))draftTokens.value='3';
            if(draftPolicy&&!mtpCap?.adaptive)draftPolicy.value='fixed';
            changed=true;
          }
          llamaAutoSpecMode='mtp';llamaAutoDraftModel='';
        }
      }else if(mtpPath&&mtpAllowed&&canAutoSpec&&!hasManualDraft){
        const needMode=spec.value!=='mtp';
        const needDraft=currentDraft!==mtpPath;
        const needTok=Boolean(draftTokens&&(Number(draftTokens.value)<=0||Number(draftTokens.value)>maxMtpTok||needMode));
        if(needMode||needDraft||needTok){
          spec.value='mtp';
          if(draftModel){draftModel.value=mtpPath;draftModel.title=mtpPath;}
          if(draftTokens&&(Number(draftTokens.value)<=0||Number(draftTokens.value)>maxMtpTok||needMode))draftTokens.value='3';
          if(draftPolicy&&!mtpCap?.adaptive)draftPolicy.value='fixed';
          changed=true;
        }
        llamaAutoSpecMode='mtp';llamaAutoDraftModel=mtpPath;
      }else if(dflashAllowed&&canAutoSpec&&!hasManualDraft){
        const maxTok=Number.isInteger(dflashCap?.max_draft_tokens)?dflashCap.max_draft_tokens:15;
        const targetTok=String(Math.min(selectedPreset==='llamacpp-glimmer-1m'?15:5,maxTok));
        const needMode=spec.value!=='dflash2';
        const needDraft=currentDraft!==dflashPath;
        const needTok=Boolean(draftTokens&&(Number(draftTokens.value)<=0||Number(draftTokens.value)>maxTok||needMode));
        if(needMode||needDraft||needTok){
          spec.value='dflash2';
          if(draftModel){draftModel.value=dflashPath;draftModel.title=dflashPath;}
          if(draftTokens&&(Number(draftTokens.value)<=0||Number(draftTokens.value)>maxTok||needMode))draftTokens.value=targetTok;
          if(draftPolicy&&!dflashCap?.adaptive)draftPolicy.value='fixed';
          changed=true;
        }
        llamaAutoSpecMode='dflash2';llamaAutoDraftModel=dflashPath;
      }else if(!hasManualDraft&&canAutoSpec){
        const preserveGlimmerPreset=selectedPreset==='llamacpp-glimmer-1m'&&dflashReadyOpt&&spec.value==='dflash2';
        if(preserveGlimmerPreset){
          if(draftModel&&currentDraft){draftModel.value='';draftModel.title='';changed=true;}
          llamaAutoSpecMode='dflash2';llamaAutoDraftModel='';
        }else{
          const needFallback=(spec.value==='mtp'&&((mtpState&&mtpState!=='present')||!mtpAllowed))||(spec.value==='dflash2'&&(!dflashAllowed||!currentDraft));
          if(needFallback||currentDraft){
            if(spec.value!=='none'){spec.value='none';changed=true;}
            if(draftModel&&currentDraft){draftModel.value='';draftModel.title='';changed=true;}
            if(draftTokens&&draftTokens.value!=='0'){draftTokens.value='0';changed=true;}
            if(draftPolicy&&draftPolicy.value!=='fixed'){draftPolicy.value='fixed';changed=true;}
          }
          llamaAutoSpecMode='none';llamaAutoDraftModel='';
        }
      }
    }
    if(changed)syncDependencies();
    return changed;
  }
  function clearStaleModelAssets(nextPath){
    const trimmed=String(nextPath||'').trim();
    if(!trimmed)return;
    if(lastModelPath!==trimmed){
      effortManuallySet=false;effortApplyDefault=true;
    }
    if(lastModelPath&&lastModelPath!==trimmed){
      const mmproj=root.querySelector('[data-param=Mmproj]');
      if(mmproj&&mmproj.value){mmproj.value='';mmproj.title='';}
      const draftModel=root.querySelector('[data-param=DraftModel]');
      if(draftModel&&draftModel.value){draftModel.value='';draftModel.title='';}
      const dmtpDir=root.querySelector('[data-param=DmtpDir]');
      if(dmtpDir&&dmtpDir.value.trim()&&dmtpDir.value.trim().toLowerCase()!=='auto'){
        dmtpDir.value=root.querySelector('[data-param=SpeculativeMode]')?.value==='dmtp'?'auto':'';
        dmtpDir.title=dmtpDir.value;
      }
      activePolyDraftPaths?.clear();
      polyAutoDraftModel='';polySpecManuallySet=false;polyVisionManuallySet=false;polyModelSwitched=true;
      llamaAdaptedModel='';llamaAutoSpecMode='';llamaAutoDraftModel='';llamaVisionManuallySet=false;llamaSpecManuallySet=false;
    }
    lastModelPath=trimmed;
  }
  function scheduleHealth(force=false){
    if(!info||configurationLocked())return;
    const parameters=healthParameters(),modelKey=JSON.stringify([parameters.Backend,parameters.Model,parameters.Worker,parameters.RocmPath||'',parameters.ChatTemplateFile||'']),adaptKey=polyAdaptationKey(parameters),llamaAdaptKey=llamaAdaptationKey(parameters);
    if(healthModelKey!==modelKey){
      if(healthModelKey){
        let prevBackend='';try{prevBackend=JSON.parse(healthModelKey)[0]||'';}catch{}
        if(prevBackend===parameters.Backend){
          polyVisionManuallySet=false;polySpecManuallySet=false;llamaVisionManuallySet=false;llamaSpecManuallySet=false;effortManuallySet=false;effortApplyDefault=true;
        }
      }
      healthModelKey=modelKey;healthRetries=0;
    }
    if(modelKv?.key!==modelKey)modelKv=null;
    if(modelEffort?.key!==modelKey)modelEffort=null;
    const autoHistory=root.querySelector('[data-param=PreserveThinking][data-model-default]');
    if(autoHistory&&!modelKv){
      autoHistory.checked=true;
      autoHistory.dataset.uiOnly='true';
    }
    if(!parameters.Model?.trim()){polyAdaptedModel='';polyAutoSpecMode='';polyAutoDraftModel='';polySpecManuallySet=false;polyAutoVision=false;polyVisionManuallySet=false;polyModelSwitched=false;llamaAdaptedModel='';llamaAutoSpecMode='';llamaAutoDraftModel='';llamaVisionManuallySet=false;llamaSpecManuallySet=false;effortManuallySet=false;effortApplyDefault=false;}
    const kv=syncKvTypes(parameters.Backend,modelKey);
    if(kv!==null){
      parameters.KvType=kv;
      scheduleSave();
    }
    const effort=syncReasoningEfforts(parameters.Backend,modelKey);
    if(effort!==null){
      if(effort)parameters.ReasoningEffort=effort;
      else delete parameters.ReasoningEffort;
      scheduleSave();
    }
    const key=JSON.stringify(parameters);
    if(!force&&key===healthKey)return;
    healthKey=key;health=null;clearTimeout(healthTimer);clearTimeout(healthRetryTimer);healthAbort?.abort();
    const sequence=++healthSequence;
    healthState=parameters.Model?.trim()?'checking':'idle';renderHealth();updateStatus(runtime);
    if(healthState==='idle')return;
    if(info.model_inspection_version!==1){healthState='unavailable';renderHealth();updateStatus(runtime);return;}
    healthTimer=setTimeout(async()=>{
      const controller=new AbortController();healthAbort=controller;
      const timeout=setTimeout(()=>controller.abort(),12000);
      try{
        const response=await fetch('/api/launcher/inspect-model',{method:'POST',headers:{'Content-Type':'application/json','X-KVMem-Token':info.token},body:JSON.stringify({schema_version:1,parameters}),signal:controller.signal});
        const result=await response.json();
        if(!response.ok||result.schema_version!==1||typeof result.can_start!=='boolean')throw Error('Inspection unavailable');
        if(sequence!==healthSequence)return;
        health=result;healthState=result.status;
        if((result.status==='unavailable'||result.status==='unchecked')&&(parameters.Backend==='polystrata'||parameters.Backend==='llamacpp')&&!result.model?.architecture&&parameters.Model?.trim()&&healthRetries<2){
          healthRetries++;
          healthRetryTimer=setTimeout(()=>{if(sequence===healthSequence&&!configurationLocked())scheduleHealth(true);},1000);
        }
        let effortChanged=false;
        if(Array.isArray(result.model?.reasoning_efforts)){
          modelEffort={
            key:modelKey,
            arch:result.model.architecture||'',
            efforts:result.model.reasoning_efforts,
            source:result.model.reasoning_effort_source||'',
            defaultEffort:result.model.default_reasoning_effort||'',
            coeffs:result.model.reasoning_effort_coeffs||{},
          };
          effortChanged=syncReasoningEfforts(parameters.Backend,modelKey)!==null;
        }
        if(result.model?.architecture){
          healthRetries=0;
          modelKv={key:modelKey,arch:result.model.architecture,types:result.model.kv_types};
          if(autoHistory?.hasAttribute('data-model-default')){
            autoHistory.checked=modelKv.arch!=='qwen4exp';
            delete autoHistory.dataset.uiOnly;
          }
          const kvChanged=syncKvTypes(parameters.Backend,modelKey)!==null;
          const specChanged=parameters.Backend==='llamacpp'
            ?adaptLlamaModelDefaults(parameters,llamaAdaptKey,result)
            :adaptPolyModelDefaults(parameters,adaptKey,result);
          if((parameters.Backend==='polystrata'&&!specChanged)||(parameters.Backend==='ninfer'&&kvChanged))syncDependencies();
          if(kvChanged||specChanged||effortChanged){
            scheduleSave();
            scheduleHealth(true);
          }
        }else if(effortChanged){
          scheduleSave();
          scheduleHealth(true);
        }
      }catch(error){if(sequence!==healthSequence)return;healthState='unavailable';}
      finally{clearTimeout(timeout);if(sequence===healthSequence){
        if(parameters.Backend==='polystrata'&&!configurationLocked())syncDependencies();
        renderHealth();updateStatus(runtime);
      }}
    },force?0:400);
  }
  function renderHostCapacityHint(){
    const hint=root.querySelector('[data-host-capacity-hint]');if(!hint)return;
    const cap=!configurationLocked()?health?.model?.host_kv_capacity:null;
    if(!cap||!Number.isInteger(cap.max_retained_tokens)||!cap.page_bytes){
      hint.hidden=true;hint.textContent='';delete hint.dataset.severity;return;
    }
    const pageMiB=(cap.page_bytes/1048576).toFixed(2);
    const fmtInt=v=>Number(v).toLocaleString(window.monitorI18n.language);
    const modeTag=cap.kv_type+(cap.backend_full_attention_layers>0?' + '+String(cap.speculative_mode||'').toUpperCase():'');
    if(cap.ssd_headroom_shortfall){
      hint.dataset.severity='warning';
      hint.textContent=tr(
        `启用 SSD 时 RAM 历史预算需至少 ${fmtInt(cap.ssd_headroom_mib)} MiB 容纳 B+R 传输窗口；当前 ${modeTag} 建议至少 ${fmtInt(cap.recommended_host_mib)} MiB（单页 ${pageMiB} MiB）。`,
        `SSD mode requires at least ${fmtInt(cap.ssd_headroom_mib)} MiB RAM for the active B+R transfer window; ${modeTag} needs at least ${fmtInt(cap.recommended_host_mib)} MiB (${pageMiB} MiB/64-token page).`
      );
    }else if(!cap.covers_full_context){
      hint.dataset.severity='warning';
      const shortfall=cap.max_retained_tokens<cap.context_tokens;
      hint.textContent=shortfall
        ?tr(
          `当前 ${modeTag} 最多容纳 ${fmtInt(cap.max_retained_tokens)} tokens（低于上下文 ${fmtInt(cap.context_tokens)}）；单会话满上下文至少需 ${fmtInt(cap.recommended_host_mib)} MiB（单页 ${pageMiB} MiB）。`,
          `With ${modeTag}, this budget holds at most ${fmtInt(cap.max_retained_tokens)} tokens (below ${fmtInt(cap.context_tokens)} context); 1 full session needs at least ${fmtInt(cap.recommended_host_mib)} MiB (${pageMiB} MiB/64-token page).`
        )
        :tr(
          `当前 ${modeTag} 可容纳 ${fmtInt(cap.max_retained_tokens)} tokens，但缺少满上下文预填充余量；单会话至少需 ${fmtInt(cap.recommended_host_mib)} MiB（单页 ${pageMiB} MiB）。`,
          `With ${modeTag}, this budget fits ${fmtInt(cap.max_retained_tokens)} tokens but lacks full-context prefill headroom; 1 full session needs at least ${fmtInt(cap.recommended_host_mib)} MiB (${pageMiB} MiB/64-token page).`
        );
    }else{
      delete hint.dataset.severity;
      hint.textContent=tr(
        `预计最多容纳 ${fmtInt(cap.max_retained_tokens)} tokens（单会话满上下文需 ${fmtInt(cap.required_mib)} MiB，单页 ${pageMiB} MiB）。`,
        `Estimated capacity: up to ${fmtInt(cap.max_retained_tokens)} tokens (1 full session needs ${fmtInt(cap.required_mib)} MiB; ${pageMiB} MiB/64-token page).`
      );
    }
    hint.hidden=false;
  }
  function renderKvGuidance(){
    const note=root.querySelector('[data-kv-guidance]');
    if(!note)return;
    const model=health?.model,format=root.querySelector('[data-param=KvType]')?.value;
    const {Backend,Gpu,RocmPath}=workerSelection();
    let text='';
    if(Backend==='ninfer'&&model?.architecture_id==='MuseGlimmerForCausalLM'){
      text=tr('Muse Glimmer 的 KVMem 模式仅支持单卡。请选择 bf16 并关闭快速预填充。',
        'Muse Glimmer with KVMem requires one GPU. Select bf16 and turn off fast prefill.');
    }else if(Backend==='polystrata'&&model?.architecture==='qwen4exp'&&!isSealKv(format)){
      const hip=polyGpuIsHip(Gpu)||RocmPath?.trim()||workerContract?.worker?.gpu_backend==='hip';
      if(hip){
        text=tr('Qwen4 在 HIP 上不支持 NVFP4 KV。建议使用 q8_0 和经典召回。',
          'Qwen4 on HIP does not support NVFP4 KV. Use q8_0 with Legacy recall.');
      }else if(format==='nvfp4'&&root.querySelector('[data-param=SpeculativeMode]')?.value==='dflash2'){
        text=tr('Qwen4 使用 NVFP4 KV 时请关闭 DFlash2。','Turn off DFlash2 to use NVFP4 KV with Qwen4.');
      }else if(format==='nvfp4'||(Array.isArray(model.kv_types)&&!model.kv_types.includes('nvfp4'))){
        text=tr('Qwen4 的 NVFP4 KV 需要 CUDA SM80+ 和声明支持该格式的 worker。',
          'Qwen4 NVFP4 KV requires CUDA SM80+ and a worker that advertises NVFP4 KV.');
      }
      if(text&&!hip&&info.platform==='linux'){
        text+=tr(' Linux 控制台请选分层召回和单张 NVIDIA 显卡。',' In the Linux console, select Layerwise recall and one NVIDIA GPU.');
      }
    }
    if(note.textContent!==text)note.textContent=text;
    note.hidden=!text;
  }
  function renderHealth(){
    const box=root.querySelector('[data-model-health]');if(!box)return;
    renderKvGuidance();
    const expanded=box.querySelector('details')?.open||false;
    box.replaceChildren();box.dataset.state=healthState;
    box.setAttribute('aria-busy',String(healthState==='checking'));
    const titles={idle:['选择模型后自动体检','Select a model for automatic inspection'],checking:['正在检查模型文件…','Inspecting model files…'],ready:['静态检查通过','Static checks passed'],warning:['检查完成，有待确认项','Checked with items to review'],blocked:['当前配置无法启动','Current configuration cannot start'],unavailable:['体检未完成，可尝试启动','Inspection incomplete; launch may be attempted']};
    const head=make('div',{class:'l-health-head'}),title=make('strong',{'data-health-summary':'',role:'status','aria-live':'polite'},tr(...(titles[healthState]||titles.unavailable)));
    head.append(title);
    if(healthState!=='idle'){
      const retry=make('button',{type:'button',class:'s-button','data-health-retry':''},tr('重新检查','Recheck'));
      retry.disabled=healthState==='checking';retry.onclick=()=>scheduleHealth(true);head.append(retry);
    }
    box.append(head);
    if(healthState==='idle'){renderHostCapacityHint();return;}
    const model=health?.model||{},facts=[model.format,model.architecture,model.files?tr(`${model.files} 个文件`,`${model.files} file(s)`):'',model.bytes?`${(model.bytes/1024**3).toFixed(2)} GiB`:''].filter(Boolean);
    if(facts.length)box.append(make('p',{class:'l-health-meta'},facts.join(' · ')));
    box.append(make('p',{class:'l-health-note'},tr('仅检查文件与资源；worker 加载、显存用量与推理结果尚未验证。','Files and resources only; worker loading, VRAM use and inference remain unverified.')));
    const features=make('div',{class:'l-health-features'}),states={present:['已包含','Included'],absent:['未包含','Absent'],missing:['未检测到','Not found'],unknown:['未确认','Unverified'],unsupported:['暂不支持','Unsupported'],external:['需外部文件','External file'],external_ready:['外部文件已选','External file selected']};
    for(const [key,zh,en] of [['text','文本','Text'],['vision','图像','Vision'],['mtp','MTP','MTP'],['dmtp','DMTP','DMTP'],['dflash2','DFlash2','DFlash2'],['tokenizer','分词器','Tokenizer'],['template','聊天模板','Chat template']]){
      const state=health?.features?.[key];if(!state)continue;
      features.append(make('span',{'data-feature':key,'data-state':state},tr(zh,en)+' · '+tr(...(states[state]||states.unknown))));
    }
    if(features.children.length)box.append(features);
    const checks=health?.checks||[],issues=checks.filter(c=>c.status==='error'||c.status==='warning'||(c.status==='unknown'&&c.code!=='worker_compatibility'));
    const lwIssue=typeof polyLayerwiseIssue==='function'?polyLayerwiseIssue():'';
    const hasBackendLwCheck=issues.some(c=>c.fix==='switch_to_legacy'||c.fix==='use_legacy_recall'||(c.code&&c.code.includes('layerwise')));
    if(lwIssue&&!hasBackendLwCheck){
      if(box.dataset.state==='ready'||box.dataset.state==='warning'){
        box.dataset.state='blocked';
        title.textContent=tr(...titles.blocked);
      }
      const line=make('div',{class:'l-health-issue','data-severity':'error'});
      line.append(make('strong',{},tr('当前配置不支持分层召回（实验）','Layerwise recall (Experimental) is unsupported for this configuration')),make('span',{},lwIssue));
      box.append(line);
    }
    for(const item of issues.slice(0,4)){
      const line=make('div',{class:'l-health-issue','data-severity':item.status});
      line.append(make('strong',{},tr(item.zh,item.en)),make('span',{},item.detail||''));box.append(line);
    }
    const fixes=new Set(issues.map(c=>c.fix));
    if(lwIssue||fixes.has('switch_to_legacy')||fixes.has('use_legacy_recall')){
      const action=make('button',{type:'button',class:'s-button','data-health-fix':'switch_to_legacy'},
        tr('切换为 Legacy 召回，重新检查','Switch to Legacy recall and recheck'));
      action.onclick=()=>{
        const rs=root.querySelector('[data-param=RecallStrategy]');
        if(!rs)return;
        rs.value='legacy';
        const kvEl=root.querySelector('[data-param=KvType]');
        if(kvEl&&typeof isSealKv==='function'&&isSealKv(kvEl.value)){
          const fallback=[...kvEl.options].find(o=>!isSealKv(o.value))?.value||'q8_0';
          kvEl.value=fallback;
        }
        if(typeof polyAdaptedModel!=='undefined')polyAdaptedModel='';
        rs.dispatchEvent(new Event('change',{bubbles:true}));
        scheduleHealth(true);
      };
      box.append(action);
    }
    if(issues.some(c=>c.code==='projector_missing')){
      const openMmproj=make('button',{type:'button',class:'s-button','data-health-fix':'open_mmproj'},
        tr('前往选择图像投影文件 (mmproj)','Select vision projector (mmproj)'));
      openMmproj.onclick=()=>{
        root.querySelector('#launch-tab-4')?.click();
        const assets=root.querySelector('[data-vision-assets]');
        if(assets)assets.open=true;
        const mm=root.querySelector('[data-param=Mmproj]');
        if(mm){mm.scrollIntoView({block:'nearest',behavior:'smooth'});mm.focus();}
      };
      box.append(openMmproj);
    }
    for(const fix of ['disable_vision','disable_speculative','clear_tokenizer']){
      if(!fixes.has(fix))continue;
      const label=fix==='disable_vision'?tr('关闭图像，重新检查','Disable vision and recheck'):fix==='disable_speculative'?tr('关闭推测解码，重新检查','Disable speculation and recheck'):tr('改用模型自带分词器，重新检查','Use model built-in tokenizer and recheck');
      const action=make('button',{type:'button',class:'s-button','data-health-fix':fix},label);
      action.onclick=()=>{const key=fix==='disable_vision'?'Vision':fix==='disable_speculative'?'SpeculativeMode':'Tokenizer',el=root.querySelector(`[data-param=${key}]`);if(!el)return;if(el.type==='checkbox')el.checked=false;else if(fix==='clear_tokenizer'){el.value='';el.dispatchEvent(new Event('input',{bubbles:true}));}else el.value='none';el.dispatchEvent(new Event('change',{bubbles:true}));};box.append(action);
    }
    if(fixes.has('single_session')){
      const action=make('button',{type:'button',class:'s-button','data-health-fix':'single_session'},
        tr('切换为单会话，重新检查','Switch to single session and recheck'));
      action.onclick=()=>{
        const conc=root.querySelector('[data-param=Concurrency]'),ret=root.querySelector('[data-param=RetainedSessions]');
        if(conc){conc.value='1';conc.dispatchEvent(new Event('change',{bubbles:true}));}
        if(ret){ret.value='0';ret.dispatchEvent(new Event('change',{bubbles:true}));}
        scheduleHealth(true);
      };
      box.append(action);
    }
    const hostCap=health?.model?.host_kv_capacity;
    if(fixes.has('raise_host_mib')&&Number.isInteger(hostCap?.recommended_host_mib)&&hostCap.recommended_host_mib>0){
      const targetMib=hostCap.recommended_host_mib;
      const action=make('button',{type:'button',class:'s-button','data-health-fix':'raise_host_mib'},
        tr(`将 RAM 历史缓存调至 ${targetMib} MiB，重新检查`,`Raise RAM history cache to ${targetMib} MiB and recheck`));
      action.onclick=()=>{const el=root.querySelector('[data-param=HostMiB]');if(!el)return;el.value=String(targetMib);el.dispatchEvent(new Event('input',{bubbles:true}));scheduleHealth(true);};
      box.append(action);
    }
    renderHostCapacityHint();
    if(checks.length){
      const details=make('details',{'data-health-details':''});details.open=expanded;details.append(make('summary',{},tr('查看检查详情','View check details')));
      const labels={file:['文件结构','File structure'],config:['所选配置','Selected configuration'],worker:['引擎兼容性','Worker compatibility']};
      for(const layer of ['file','config','worker']){
        const items=checks.filter(c=>c.layer===layer);if(!items.length)continue;
        details.append(make('h4',{},tr(...labels[layer])));
        for(const item of items){const line=make('p',{'data-severity':item.status});line.append(make('strong',{},({pass:'✓ ',error:'✕ ',warning:'! ',unknown:'? '}[item.status]||'')+tr(item.zh,item.en)));if(item.detail)line.append(make('small',{},item.detail));details.append(line);}
      }
      const copy=make('button',{type:'button',class:'s-button','data-health-copy':''},tr('复制检查报告','Copy inspection report'));
      copy.onclick=async()=>{try{await navigator.clipboard.writeText(JSON.stringify(health,null,2));copy.textContent=tr('已复制','Copied');}catch{copy.textContent=tr('复制失败，请重试','Copy failed; retry');}};details.append(copy);box.append(details);
    }
  }
  let openHelp=null,helpOpenTimer=null,helpCloseTimer=null,helpId=0;
  let openRecent=null;
  function closeRecent(restoreFocus=false){
    if(!openRecent)return;
    const current=openRecent;openRecent=null;
    current.menu.hidden=true;
    current.trigger.setAttribute('aria-expanded','false');
    current.wrap.classList.remove('is-open');
    if(restoreFocus&&current.trigger.isConnected&&!current.trigger.disabled&&!current.wrap.hidden)current.trigger.focus();
  }
  function closeHelp(){
    clearTimeout(helpOpenTimer);clearTimeout(helpCloseTimer);
    if(!openHelp)return;
    const current=openHelp;openHelp=null;current.pinned=false;
    current.button.setAttribute('aria-expanded','false');
    if(current.tip.hidePopover&&current.tip.matches(':popover-open'))current.tip.hidePopover();
    current.tip.hidden=true;
  }
  function showHelp(item){
    clearTimeout(helpOpenTimer);clearTimeout(helpCloseTimer);
    if(!item.button.isConnected)return;
    item.reason.textContent=item.input?.dataset.disabledReason||'';item.reason.hidden=!item.reason.textContent;
    if(openHelp!==item){closeHelp();openHelp=item;item.tip.hidden=false;if(item.tip.showPopover)item.tip.showPopover();}
    item.button.setAttribute('aria-expanded','true');
    const anchor=item.button.getBoundingClientRect(),box=item.tip.getBoundingClientRect(),edge=12;
    item.tip.style.left=Math.max(edge,Math.min(anchor.left,innerWidth-box.width-edge))+'px';
    const below=anchor.bottom+8,top=below+box.height<=innerHeight-edge?below:anchor.top-box.height-8;
    item.tip.style.top=Math.max(edge,Math.min(top,innerHeight-box.height-edge))+'px';
  }
  function help(parent,title,text,input=null){
    const id='launch-tooltip-'+(++helpId),button=make('button',{type:'button',class:'l-help','aria-label':tr('关于：','About: ')+title,'aria-describedby':id,'aria-expanded':'false'},'i');
    const tip=make('div',{id,class:'l-help-popover',role:'tooltip',popover:'manual',hidden:''}),reason=make('p',{class:'l-help-reason',hidden:''});tip.append(make('strong',{},title),make('p',{},text),reason);root.append(tip);parent.append(button);
    if(input)input.setAttribute('aria-describedby',id);
    const item={button,tip,input,reason,pinned:false,hover:false,focused:false};
    const leave=()=>{clearTimeout(helpOpenTimer);clearTimeout(helpCloseTimer);helpCloseTimer=setTimeout(()=>{if(openHelp===item&&!item.hover&&!item.focused&&!item.pinned)closeHelp();},140);};
    button.addEventListener('pointerenter',()=>{item.hover=true;clearTimeout(helpCloseTimer);helpOpenTimer=setTimeout(()=>showHelp(item),180);});
    button.addEventListener('pointerleave',()=>{item.hover=false;leave();});
    tip.addEventListener('pointerenter',()=>{item.hover=true;clearTimeout(helpCloseTimer);});
    tip.addEventListener('pointerleave',()=>{item.hover=false;leave();});
    button.addEventListener('focus',()=>{item.focused=true;showHelp(item);});
    button.addEventListener('blur',()=>{item.focused=false;leave();});
    button.addEventListener('click',event=>{event.preventDefault();event.stopPropagation();if(openHelp===item&&item.pinned)closeHelp();else{showHelp(item);item.pinned=true;}});
    return button;
  }
  document.addEventListener('pointerdown',event=>{
    if(openHelp&&!openHelp.button.contains(event.target)&&!openHelp.tip.contains(event.target))closeHelp();
    if(openRecent&&!openRecent.wrap.contains(event.target))closeRecent();
  },true);
  document.addEventListener('keydown',event=>{
    if(event.key==='Escape'){
      if(openHelp){closeHelp();event.preventDefault();event.stopPropagation();}
      else if(openRecent){closeRecent(true);event.preventDefault();event.stopPropagation();}
    }
  },true);
  window.addEventListener('scroll',event=>{if(openHelp&&event.target!==openHelp.tip)closeHelp();},true);
  window.addEventListener('resize',closeHelp);
  document.addEventListener('change',event=>{if(event.target.matches('[data-density-select]')){closeHelp();closeRecent();}});
  function captureDraft(){
    const parameters={};
    root.querySelectorAll('[data-param]').forEach(el=>{
      if((el.disabled&&el.dataset.keepDraft!=='true')||el.dataset.secret==='true')return;
      if(el.dataset.modelDefault==='true'||el.dataset.param==='QueryAggregation')return;
      if(el.dataset.param==='CudaGraphAllowanceMiB')return;
      if(['LayerwiseCheckpointTarget','LayerwiseSampleThinking','SinkTokens','RecentTokens','BatchMtpCap','DraftVocabFile'].includes(el.dataset.param)&&el.value==='')return;
      if(Object.hasOwn(layerwiseResources,el.dataset.param)&&(el.value===''||!resourceOverride(el)))return;
      const value=el.dataset.booleanSelect==='true'?el.value==='true':el.type==='checkbox'?(el.dataset.inverted==='true'?!el.checked:el.checked):el.multiple?Array.from(el.selectedOptions).map(x=>x.value).join(','):(el.type==='number'||el.dataset.valueType==='number')&&el.value!==''?Number(el.value):el.value;
      parameters[el.dataset.param]=el.dataset.idleSessions==='true'&&value!==''?Number(value)+1:value;
    });
    const raw={StageLayers:String(parameters.StageLayers||''),TensorSplit:String(parameters.TensorSplit||''),WorkerArgs:root.querySelector('[data-native]')?.value||'[]'};
    parameters.StageLayers=raw.StageLayers.trim()?raw.StageLayers.split(',').map(x=>Number(x.trim())).filter(Number.isFinite):[];
    parameters.TensorSplit=raw.TensorSplit.trim()?raw.TensorSplit.split(',').map(x=>Number(x.trim())).filter(Number.isFinite):[];
    try{parameters.WorkerArgs=JSON.parse(raw.WorkerArgs);}catch{parameters.WorkerArgs=[];}
    return {version:2,parameters,raw};
  }
  function validDraft(value){return value&&value.version===2&&value.parameters&&typeof value.parameters==='object'&&typeof value.parameters.Backend==='string'&&Array.isArray(value.parameters.StageLayers||[])&&Array.isArray(value.parameters.TensorSplit||[])&&(!value.raw||typeof value.raw==='object');}
  function usableDraft(value){return validDraft(value)&&info.backends.includes(value.parameters.Backend);}
  function restoreBackendDrafts(){
    const drafts=JSON.parse(localStorage.getItem(BACKENDS_KEY)||'{}');
    for(const [key,value] of Object.entries(drafts)){
      if(!Object.hasOwn(names,key)||!validDraft(value)||value.parameters.Backend!==key)continue;
      delete value.parameters.ApiKey;
      if(info.backends.includes(key)){
        perBackend[key]=preferBundledWorker(value);
      }else{
        // Preserve paths belonging to another package until its backend is available.
        perBackend[key]=value;
      }
    }
  }
  function preferBundledWorker(draft){
    if(!info?.prefer_bundled_worker||!draft?.parameters)return draft;
    const backend=draft.parameters.Backend;
    const worker=info.workers?.[backend];
    const resets=Array.isArray(info.bundled_runtime_resets?.[backend])?info.bundled_runtime_resets[backend]:[];
    let migrated=null;
    const ensure=()=>{migrated||=structuredClone(draft);};
    if(worker?.available&&draft.parameters.Worker!==worker.path){ensure();migrated.parameters.Worker=worker.path;}
    for(const key of resets)if(draft.parameters[key]){ensure();delete migrated.parameters[key];}
    return migrated||draft;
  }
  function draftStatus(){
    const el=root.querySelector('[data-draft-state]');if(!el)return;
    if(configurationLocked()){el.textContent=configUncertain?tr('正在确认服务状态，暂不可修改参数','Checking service state; settings remain locked'):tr('本次启动参数 · 停止服务后可修改','Parameters for this run · Stop the service to edit');el.classList.remove('l-error');el.disabled=true;return;}
    el.textContent=saveError?tr('保存失败，点击重试','Save failed. Click to retry'):dirty?tr('正在保存编辑…','Saving edits…'):tr('编辑已自动保存 · 下次启动生效','Edits saved automatically · Apply on next launch');
    el.classList.toggle('l-error',saveError);el.disabled=!saveError;
  }
  function saveEditing(){
    clearTimeout(saveTimer);if(configurationLocked()||(!dirty&&!saveError))return;
    try{const draft=captureDraft();perBackend[draft.parameters.Backend]=draft;localStorage.setItem(DRAFT_KEY,JSON.stringify(draft));localStorage.setItem(BACKENDS_KEY,JSON.stringify(perBackend));dirty=false;saveError=false;}
    catch{saveError=true;}
    draftStatus();
  }
  function scheduleSave(){if(configurationLocked())return;dirty=true;saveError=false;draftStatus();clearTimeout(saveTimer);saveTimer=setTimeout(saveEditing,400);}
  function migrateLegacyEmbedding(parameters,args=parameters.WorkerArgs){
    if(parameters.Backend!=='ninfer'||!Array.isArray(args))return parameters;
    const flag='--embedding-residency',index=args.indexOf(flag);
    if(index<0||index!==args.lastIndexOf(flag))return parameters;
    const value=args[index+1];
    if(value!=='host'&&value!=='device')return parameters;
    const placement=value==='host'?'ram':'vram';
    if(parameters.EmbeddingPlacement&&parameters.EmbeddingPlacement!==placement)return parameters;
    return {...parameters,EmbeddingPlacement:placement,WorkerArgs:[...args.slice(0,index),...args.slice(index+2)]};
  }
  function restoreDraft(draft){
    draft=preferBundledWorker(draft);
    polyAutoSpecMode='';polyAutoDraftModel='';polySpecManuallySet=false;polyAutoVision=false;polyVisionManuallySet=false;polyModelSwitched=false;
    llamaAdaptedModel='';llamaAutoSpecMode='';llamaAutoDraftModel='';llamaVisionManuallySet=false;llamaSpecManuallySet=false;
    effortManuallySet=false;effortApplyDefault=false;
    if(configurationLocked()){render(runningParameters||pendingParameters||draft.parameters);return;}
    let parameters=draft.parameters;
    let nativeArgs=draft.raw?.WorkerArgs;
    if(typeof nativeArgs==='string'){
      try{
        parameters=migrateLegacyEmbedding(parameters,JSON.parse(nativeArgs));
        if(parameters!==draft.parameters)nativeArgs=JSON.stringify(parameters.WorkerArgs);
      }catch{}
    }
    render(parameters);
    if(draft.raw){const weights=root.querySelector('[data-param=TensorSplit]');if(weights&&typeof draft.raw.TensorSplit==='string'){weights.value=draft.raw.TensorSplit;weights.dispatchEvent(new Event('input'));}const layers=root.querySelector('[data-param=StageLayers]');if(layers&&typeof draft.raw.StageLayers==='string'){layers.value=draft.raw.StageLayers;layers.dispatchEvent(new Event('input'));}const native=root.querySelector('[data-native]');if(native&&typeof nativeArgs==='string'){native.value=nativeArgs;native.dispatchEvent(new Event('input'));}}
    draftStatus();
  }
  function markResourceEdit(event){if(Object.hasOwn(layerwiseResources,event.target.dataset.param)){delete event.target.dataset.workerDefault;delete event.target.dataset.defaultWorker;delete event.target.dataset.uiOnly;}}
  // The backend change handler saves the outgoing draft before rendering the
  // new backend. Its preceding input event must not rewrite the old KV list.
  root.addEventListener('input',event=>{if(event.target.dataset.param!=='Backend'&&!configurationLocked()&&event.target.matches('[data-param], [data-native]')){markResourceEdit(event);if(!budgetPending)budgetAdjustment=null;syncDependencies();scheduleSave();scheduleHealth();renderBudgetAdjustment();}});
  root.addEventListener('change',event=>{if(!configurationLocked()&&event.target.matches('[data-param], [data-native]')){markResourceEdit(event);if(!budgetPending)budgetAdjustment=null;syncDependencies();scheduleSave();scheduleHealth();renderBudgetAdjustment();}});
  window.addEventListener('pagehide',saveEditing);
  function readTemplates(){
    const values=JSON.parse(localStorage.getItem(TEMPLATE_KEY)||'[]');
    if(!Array.isArray(values))throw Error(tr('个人模板数据无法读取','Cannot read personal templates'));
    // Packages on the same origin share storage. Filter by installed backend only for display.
    return values.filter(x=>x&&typeof x.id==='string'&&typeof x.name==='string'&&validDraft(x.draft)).slice(0,100).map(x=>{delete x.draft.parameters.ApiKey;return x;});
  }
  function writeTemplates(values){if(values.length>100)throw Error(tr('最多保存 100 个模板','Up to 100 templates can be saved'));localStorage.setItem(TEMPLATE_KEY,JSON.stringify(values));}
  function portableDraft(draft){
    const invalid=Error(tr('模板参数无效，请检查原生参数和显卡分配。','Invalid template settings. Check native arguments and GPU assignments.'));
    if(!usableDraft(draft))throw invalid;
    const {version,parameters,raw}=draft;
    const clean={...parameters};
    for(const key of Object.keys(clean)){
      if(/^api[-_]?key$/i.test(key)){delete clean[key];continue;}
      if(['__proto__','prototype','constructor'].includes(key))throw invalid;
      if(['WorkerArgs','StageLayers','TensorSplit'].includes(key))continue;
      const value=clean[key];
      if(typeof value!=='string'&&typeof value!=='boolean'&&!Number.isFinite(value))throw invalid;
    }
    if(typeof clean.Model!=='string'||(Object.hasOwn(clean,'Gpu')&&typeof clean.Gpu!=='string')||
       !raw||!['TensorSplit','StageLayers','WorkerArgs'].every(key=>typeof raw[key]==='string'))throw invalid;
    // The editor restores raw values over the parsed fields. Never accept a
    // second, different set of arguments hidden in the editable text.
    let args;
    try{args=JSON.parse(raw.WorkerArgs);}catch{throw invalid;}
    const options=info.native_options[clean.Backend];
    if(!Array.isArray(args)||args.length>20||JSON.stringify(args)!==JSON.stringify(clean.WorkerArgs)||
       args.some(arg=>typeof arg!=='string'||/[\0\r\n]/.test(arg)||
         (/^-{1,2}[a-z]/i.test(arg)&&!options.includes(arg)&&!(clean.Backend==='ninfer'&&arg==='--embedding-residency'))))throw invalid;
    for(const key of ['TensorSplit','StageLayers']){
      const values=raw[key].trim()?raw[key].split(',').map(Number):[];
      if(values.length>8||values.some(x=>!Number.isFinite(x)||x<=0||(key==='StageLayers'&&!Number.isInteger(x)))||
         JSON.stringify(values)!==JSON.stringify(clean[key]))throw invalid;
    }
    return {version,parameters:clean,raw:{TensorSplit:raw.TensorSplit,StageLayers:raw.StageLayers,WorkerArgs:raw.WorkerArgs}};
  }
  function exportTemplate({name,description,draft}){
    const data={format:'kvmem-template-v1',name,description,draft:portableDraft(draft)};
    const file=new Blob([JSON.stringify(data,null,2)],{type:'application/json'});
    if(file.size>1024*1024)throw Error(tr('模板文件不能超过 1 MiB','Template file exceeds 1 MiB'));
    const url=URL.createObjectURL(file);
    const link=make('a',{href:url,download:'kvmem-'+name.replace(/[^a-zA-Z0-9一-龥_-]/g,'_')+'.json'});
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  async function importTemplate(file){
    if(!file||configurationLocked())return;
    try{
      if(file.size>1024*1024)throw Error(tr('模板文件不能超过 1 MiB','Template file exceeds 1 MiB'));
      const invalid=Error(tr('请选择有效的单个 KVMem 模板 JSON 文件','Select a valid single KVMem template JSON file'));
      const text=await file.text();
      if(configurationLocked())return;
      let data;
      try{data=JSON.parse(text);}catch{throw invalid;}
      const {name,description='',draft}=data||{};
      if(data?.format!=='kvmem-template-v1'||typeof name!=='string'||!name.trim()||name.length>80||
         typeof description!=='string'||description.length>240||!validDraft(draft))throw invalid;
      if(draft.parameters.Backend!==root.querySelector('[data-param=Backend]').value)
        throw Error(tr('请先切换到模板对应的引擎','Switch to the matching backend before importing'));
      templateEditor('import',{name,description,draft:portableDraft(draft)});
    }catch(error){showError(error);}
  }
  function dialog(title,kind){
    closeHelp();closeRecent();
    const el=make('dialog',{class:'l-dialog','data-dialog':kind,'aria-label':title});
    const head=make('div',{class:'l-heading'}),close=make('button',{type:'button',class:'s-button','data-dialog-close':''},tr('关闭','Close'));
    head.append(make('h2',{class:'s-title'},title),close);el.append(head);root.append(el);
    close.onclick=()=>el.close();el.addEventListener('close',()=>el.remove());el.showModal();return el;
  }
  function showError(error){const el=dialog(tr('操作未完成','Action could not complete'),'error');el.append(make('p',{class:'l-error',role:'alert'},error.message||String(error)));}
  function refreshTemplates(sharedItems){const current=root.querySelector('.l-presets');if(current){const side=current.parentElement;current.querySelectorAll('.l-help').forEach(button=>{if(openHelp?.button===button)closeHelp();document.getElementById(button.getAttribute('aria-describedby'))?.remove();});current.remove();
    presetPanel(side,sharedItems);}}
  function templateEditor(mode='create',item=null){
    const importing=mode==='import',snapshot=importing?item.draft:captureDraft();
    const title=importing?tr('导入模板','Import template'):mode==='delete'?tr('删除模板','Delete template'):mode==='rename'?tr('重命名模板','Rename template'):mode==='update'?tr('更新模板','Update template'):tr('另存为模板','Save as template');
    const el=dialog(title,'template'),form=make('form'),error=make('p',{class:'l-error',role:'alert'});
    const label=make('label',{class:'l-field'},tr('模板名称','Template name')),name=make('input',{required:'',maxlength:'80','data-template-name':''});
    name.value=item?.name||'';label.append(name);
    const descLabel=make('label',{class:'l-field'},tr('说明（可选）','Description (optional)')),description=make('textarea',{maxlength:'240',rows:'2','data-template-description':''});description.value=item?.description||'';descLabel.append(description);
    if(mode==='delete')form.append(make('p',{},tr(`删除“${item.name}”？已填入编辑区的配置不受影响。`,`Delete “${item.name}”? The current draft will remain unchanged.`)));
    else form.append(label,descLabel,make('p',{class:'l-muted'},importing?tr('仅导入可信来源的模板。使用前请检查模型路径和启动参数。保存不会启动服务。','Only import trusted templates. Review paths and worker arguments before use. Saving does not start a service.'):mode==='rename'?tr('仅修改名称和说明。','Only the name and description change.'):tr('保存当前模型路径、显卡顺序和参数；不保存 API 密钥。模板保存在当前浏览器，保存不会启动服务。','Save the current model path, GPU order and settings, excluding the API key. Templates stay in this browser; saving does not start a service.')));
    const submit=make('button',{type:'submit',class:'s-button l-primary','data-template-confirm':''},mode==='delete'?tr('删除模板','Delete template'):mode==='update'?tr('确认更新','Update template'):tr('保存模板','Save template'));
    form.append(error,submit);el.append(form);if(mode!=='delete')name.focus();
    form.onsubmit=event=>{event.preventDefault();try{
      const list=readTemplates(),index=item&&!importing?list.findIndex(x=>x.id===item.id):-1;
      if(item&&!importing&&index<0)throw Error(tr('模板已不存在，请重新打开列表','Template no longer exists. Reopen the list.'));
      const trimmed=name.value.trim();if(mode!=='delete'&&!trimmed)throw Error(tr('请填写模板名称','Enter a template name'));
      if(mode!=='delete'&&list.some(x=>x.id!==item?.id&&x.draft.parameters.Backend===snapshot.parameters.Backend&&x.name.toLocaleLowerCase()===trimmed.toLocaleLowerCase()))throw Error(tr('已有同名模板，请使用其他名称','A template with this name already exists'));
      if(mode==='delete')list.splice(index,1);
      else{const entry={id:item?.id||(crypto.randomUUID?.()||Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('')),name:trimmed,description:description.value.trim(),draft:mode==='rename'?item.draft:snapshot};if(index<0)list.push(entry);else list[index]=entry;}
      writeTemplates(list);templateTab='mine';el.close();refreshTemplates();message(mode==='delete'?tr('模板已删除。','Template deleted.'):tr('模板已保存到“我的模板”。','Saved to My templates.'));
    }catch(e){error.textContent=e.message;}};
  }
  function focusSetting(key){
    let el=key==='WorkerArgs'?root.querySelector('[data-native]'):root.querySelector(`[data-param=${key}]`);
    if(key==='Gpu')el=root.querySelector('[data-gpu-choice]')||el;
    const panel=el?.closest('[role=tabpanel]');if(panel)root.querySelector(`[aria-controls=${panel.id}]`)?.click();
    for(let details=el?.closest('details');details;details=details.parentElement?.closest('details'))details.open=true;
    el?.scrollIntoView({block:'center',behavior:'smooth'});el?.focus();
  }
  function reportLaunchValidity(){
    const form=root.querySelector('form');
    // Reveal only the first invalid field before the browser focuses it.
    // Passive checks in the configuration dialog must not switch tabs.
    const invalid=Array.from(form.elements).find(el=>el.willValidate&&!el.validity.valid);
    if(invalid){
      for(let parent=invalid.parentElement;parent&&parent!==form;parent=parent.parentElement)if(parent.tagName==='DETAILS')parent.open=true;
      const panel=invalid.closest('[role=tabpanel]');
      if(panel?.hidden)root.querySelector('#'+panel.getAttribute('aria-labelledby'))?.click();
    }
    return form.reportValidity();
  }
  function launchData(){
    const issue=root.querySelector('[data-recall-warning]');
    if(issue&&!issue.hidden)throw Error(issue.textContent);
    const data=collect(),p=data.parameters;
    if(!['on','off'].includes(p.ThinkingMode))throw Error(tr('请为思考选择开启或关闭。','Choose On or Off for Thinking.'));
    if(p.RecallStrategy==='layerwise'&&info.recall_strategy_version!==1)throw Error(tr('请更新完整控制台以使用分层召回。','Update the complete console to use layerwise recall.'));
    if(info.query_scoring_version!==2)throw Error(tr('启动配置已更新，请完整更新并重启控制台，再刷新页面。','Launch settings changed. Update and restart the complete console, then refresh.'));
    if(p.Backend==='llamacpp'&&info.kv_cache_version!==1)throw Error(tr('K/V 独立格式设置已更新，请先关闭原启动窗口并重新启动控制台，然后刷新页面。','Independent K/V settings have been updated. Close the original startup window, restart the console, then refresh this page.'));
    const disk=root.querySelector('[data-param=DiskEnabled]');
    const activationDisk=p.RecallStrategy==='layerwise'&&p.LayerwiseActivationDiskMiB>0;
    if(disk?.checked&&!disk.disabled){
      if(!p.DiskPath?.trim())throw Error(tr('启用 SSD 缓存后，请填写 SSD 缓存目录。','Enter an SSD cache directory when SSD cache is enabled.'));
      if(p.DiskMiB!==undefined&&p.DiskMiB<=0)throw Error(tr('启用 SSD 缓存后，SSD 缓存预算必须大于 0。','The SSD cache budget must be positive when SSD cache is enabled.'));
    }else if(activationDisk){
      if(!p.DiskPath?.trim())throw Error(tr('前向暂存 SSD 需要存储目录。','Forward storage SSD requires a storage directory.'));
      p.DiskMiB=0;
    }else{delete p.DiskPath;delete p.DiskMiB;}
    if(!p.Vision){delete p.VisionResidency;delete p.VisionTokens;}
    return data;
  }
  async function checkConfiguration(){
    const el=dialog(tr('检查配置','Check configuration'),'check'),summary=make('p',{'data-check-summary':'',role:'status'},tr('正在检查…','Checking…')),list=make('div',{class:'l-check-list'});el.append(summary,list);
    const errors=[];
    function row(label,value,key,ok=true){const card=make('div',{class:'l-check-row'});card.append(make('strong',{},label),make('span',{class:ok?'':'l-error'},String(value)));if(key){const fix=make('button',{type:'button',class:'s-button'},tr('前往修改','Edit setting'));fix.onclick=()=>{el.close();focusSetting(key);};card.append(fix);}list.append(card);if(!ok)errors.push(label);}
    let data;
    try{
      data=launchData();const p=data.parameters;
      row(tr('推理引擎','Backend'),names[p.Backend]||p.Backend,'Backend');
      row(tr('模型文件','Model file'),p.Model||tr('请选择模型','Choose a model'),'Model',!!p.Model);
      const ids=(p.Gpu||'').split(',').filter(Boolean),missing=ids.filter(id=>!info.gpus.some(g=>g.uuid===id));
      const gpuIssue=root.querySelector('[data-gpu-choice]')?.validationMessage||'';
      const gpuSummary=ids.length?ids.map((id,i)=>`${i+1}. ${info.gpus.find(g=>g.uuid===id)?.name||id}${p.StageLayers?.[i]?tr(` · ${p.StageLayers[i]} 层`,` · ${p.StageLayers[i]} layers`):''}`).join('\n'):tr('请选择显卡','Choose a GPU');
      row(tr('显卡顺序','GPU order'),gpuSummary+(gpuIssue?'\n'+gpuIssue:''),'Gpu',ids.length>0&&!missing.length&&!gpuIssue);
      row(tr('上下文 / GPU 历史 / RAM 缓存','Context / GPU history / RAM cache'),`${p.Context??'—'} tokens / ${p.Budget??'—'} tokens / ${p.HostMiB??'—'} MiB`,'Context');
      if(p.Backend==='ninfer'&&health?.model?.host_kv_capacity){
        const cap=health.model.host_kv_capacity;
        const pageMiB=(cap.page_bytes/1048576).toFixed(2);
        const text=cap.covers_full_context
          ?tr(`预计最多 ${cap.max_retained_tokens.toLocaleString()} tokens · 单会话满上下文需 ${cap.required_mib.toLocaleString()} MiB（单页 ${pageMiB} MiB）`,
              `Up to ${cap.max_retained_tokens.toLocaleString()} tokens · 1 full session needs ${cap.required_mib.toLocaleString()} MiB (${pageMiB} MiB/page)`)
          :cap.max_retained_tokens<cap.context_tokens
            ?tr(`⚠ 最多 ${cap.max_retained_tokens.toLocaleString()} tokens（低于上下文 ${cap.context_tokens.toLocaleString()}）；单会话满上下文至少需 ${cap.recommended_host_mib.toLocaleString()} MiB（单页 ${pageMiB} MiB）`,
                `⚠ Holds at most ${cap.max_retained_tokens.toLocaleString()} tokens (below ${cap.context_tokens.toLocaleString()} context); 1 full session needs at least ${cap.recommended_host_mib.toLocaleString()} MiB (${pageMiB} MiB/page)`)
            :tr(`⚠ 可容纳 ${cap.max_retained_tokens.toLocaleString()} tokens，但缺少满上下文预填充余量；单会话至少需 ${cap.recommended_host_mib.toLocaleString()} MiB（单页 ${pageMiB} MiB）`,
                `⚠ Fits ${cap.max_retained_tokens.toLocaleString()} tokens but lacks full-context prefill headroom; 1 full session needs at least ${cap.recommended_host_mib.toLocaleString()} MiB (${pageMiB} MiB/page)`);
        row(tr('历史池容量核算','History pool capacity'),text,'HostMiB',true);
      }
      row(tr('KV 缓存格式','KV cache format'),p.Backend==='llamacpp'?(isSealKv(p.KvTypeK)&&p.KvTypeK===p.KvTypeV?kvLabel(p.KvTypeK):`K: ${p.KvTypeK||'—'} / V: ${p.KvTypeV||'—'}`):p.KvType||'—',p.Backend==='llamacpp'?'KvTypeK':'KvType');
      const specExtras=[];
      if(p.SpeculativeMode==='dmtp'){
        specExtras.push(p.DmtpDir?`DMTP: ${p.DmtpDir}`:'DMTP: auto');
        if(p.DmtpWeights&&p.DmtpWeights!=='auto')specExtras.push(p.DmtpWeights);
      }
      if(p.Backend==='polystrata'&&(p.BatchMtpCap!==undefined||p.WorkerArgs?.includes('--batch-mtp')))specExtras.push(tr('并发 MTP','Batch MTP')+(p.BatchMtpCap?' ≤ '+p.BatchMtpCap:''));
      if(p.DraftVocabFile)specExtras.push(tr('精选草稿词表','Draft vocabulary')+' '+p.DraftVocabFile);
      if(p.DraftScreen)specExtras.push('Draft Screen');
      if(p.Leviathan)specExtras.push('Leviathan');
      const specSummary=p.SpeculativeMode&&p.SpeculativeMode!=='none'
        ?`${p.SpeculativeMode.toUpperCase()} · ${p.DraftTokens??'—'} tokens${p.DraftPolicy==='adaptive'?tr(' · 自动调整',' · Adaptive'):''}${specExtras.length?' · '+specExtras.join(' · '):''}`
        :tr('关闭','Off');
      row(tr('草稿加速','Speculative decoding'),specSummary,'SpeculativeMode');
      if(p.Backend==='radiance')row(tr('循环状态缓存格式','Recurrent state cache format'),p.StateCacheType||'f32','StateCacheType');
      for(const input of root.querySelectorAll('form [data-param]'))if(input.dataset.param!=='Gpu'&&input.willValidate&&!input.checkValidity())row(input.getAttribute('aria-label')||input.dataset.param,input.validationMessage,input.dataset.param,false);
      if(errors.length){summary.textContent=tr('需要补全或修改配置','Some settings need attention');return;}
      const result=await api('preview',data);if(!el.isConnected)return;
      row(tr('后端程序','Backend executable'),result.native_argv?.[0]||result.argv[0],'Worker');
      const recall=result.resolved_scoring;
      if(recall?.query_peak_percent!=null)
        row(tr('Query 行聚合','Query row aggregation'),queryAggregationLabel(recall.query_peak_percent),'QueryAggregation');
      if(recall?.strategy==='layerwise'){
        row(tr('召回策略','Recall policy'),tr('分层召回（实验）','Layerwise (Experimental)'),'RecallStrategy');
        if(recall.query_scorer)row(tr('Query 历史评分','Query scoring'),recall.query_scorer,'LayerwiseQueryScorer');
        if(recall.prefill_scorer)row(tr('Prefill 淘汰评分','Prefill eviction scoring'),recall.prefill_scorer,'LayerwisePrefillScorer');
        if(recall.indexer_half_life!=null)row(tr('Indexer 半衰期','Indexer half-life'),recall.indexer_half_life,'LayerwiseIndexerHalfLife');
        if(recall.mtp_history)row(tr('MTP 历史来源','MTP history'),recall.mtp_history,'LayerwiseMtpHistory');
        if(recall.pins_enabled!=null)row(tr('文件保护 · 编辑 / 重读 / 读取','File protection · edit / re-read / read'),
          recall.pins_enabled?[recall.pin_edit_steps,recall.pin_reread_steps,recall.pin_read_steps].join(' / ')+
            ' · '+recall.pin_ratio_ppm/10000+'% · '+(recall.pin_cap==='unlimited'?tr('不限','Unlimited'):recall.pin_cap+' tokens'):tr('关闭','Off'),'PinEnabled');
      }
      if(result.token_settings){
        const plan=result.token_settings,labels={Budget:tr('历史 KV 预算','History KV budget'),Reserve:tr('生成预留空间','Generation reserve'),Prefill:tr('预填充块大小','Prefill chunk'),SinkTokens:tr('保留前缀','Retained prefix'),RecentTokens:tr('保留后缀','Retained suffix')};
        row(tr('实际 KV 块大小','Effective KV block size'),`${plan.block_tokens} tokens`,p.Backend==='polystrata'?'BlockTokens':null);
        for(const [key,label] of Object.entries(labels)){
          const before=plan.requested[key],after=plan.effective[key];
          if(plan.sources?.[key]==='auto'){row(label,tr(`自动（${after} tokens）`,`Auto (${after} tokens)`),key);}
          else{row(label,`${before===after?after:`${before} → ${after}`} tokens`+(before===after?'':tr(' · 已自动调整',' · Adjusted automatically')),key);}
        }
      }
      row(tr('对外模型名','Served model name'),result.effective_settings?.model_alias||p.ModelAlias||tr('未设置别名','No alias configured'),'ModelAlias');
      row(tr('API 访问密钥','API access key'),p.ApiKey?tr('已设置 · 预览隐藏密钥','Configured · Hidden in preview'):tr('未设置','Not configured'),'ApiKey');
      const reserveAt=result.argv.indexOf(p.Backend==='polystrata'?'--reserve':'--kvmem-gen-reserve'),outputAt=result.argv.indexOf(p.Backend==='polystrata'?'--max-tokens':p.Backend==='ninfer'?'--default-max-tokens':'-n');
      if(reserveAt>=0&&outputAt>=0){const reserve=Number(result.argv[reserveAt+1]),requested=Number(result.argv[outputAt+1]);row(tr('默认输出预算 / 追加空间','Default output budget / append workspace'),`${requested} / ${reserve} tokens · `+tr('追加空间可循环复用，输出预算可超过 R','Append workspace is reusable; output budget may exceed R'),'Reserve');}
      const port=result.preflight?.port??p.Port??18200,available=result.preflight?.port_available;
      row(tr('服务端口','Service port'),`${result.preflight?.listen_host||p.ListenHost||'127.0.0.1'}:${port} · `+(available===true?tr('可用','Available'):available===false?tr('已占用或无法绑定；启动前需释放或更换','In use or unavailable; release or change before starting'):tr('启动时检查','Checked on start')),'Port',available!==false);
      summary.textContent=errors.length?tr('配置需要调整','Configuration needs attention'):tr('启动前检查通过','Preflight checks passed');
      if(result.warnings)el.append(make('p',{class:'l-muted'},result.warnings));
      const advanced=make('details',{class:'l-check-command'});advanced.append(make('summary',{},tr('高级：查看启动命令','Advanced: launch command')));
      const quoted=result.argv.map(x=>"'"+x.replaceAll("'","''")+"'").join(' ');
      const command=Object.entries(result.environment||{}).map(([k,v])=>`$env:${k} = '${String(v).replaceAll("'","''")}'`).join('\n')+'\n& '+quoted;
      const code=make('pre',{class:'l-result'},command),copy=make('button',{type:'button',class:'s-button','data-copy-command':''},tr('复制启动命令','Copy launch command'));copy.onclick=async()=>{try{await navigator.clipboard.writeText(command);copy.textContent=tr('已复制','Copied');}catch{copy.textContent=tr('复制失败，请手动选择文本','Copy failed; select the text manually');}};advanced.append(code,copy);el.append(advanced);
      if(p.ApiKey)advanced.append(make('p',{class:'l-muted'},tr('复制的命令含 <redacted> 占位符，手动运行前需替换为密钥。页面启动服务会使用当前填写的密钥。','The copied command contains a <redacted> placeholder. Replace it before running manually. Starting here uses the key entered on this page.')));
    }catch(error){if(!el.isConnected)return;summary.textContent=tr('检查未通过','Check failed');const text=error.message||String(error);const key=['BlockTokens','Prefill','Budget','Reserve','Context','MaxTokens','SinkTokens','RecentTokens','HostMiB','RetainedSessions','VramReserveMiB','DmtpDir','DmtpWeights'].find(k=>text.includes(k))||(/JSON|原生参数|WorkerArgs/i.test(text)?'WorkerArgs':/Worker|后端程序/i.test(text)?'Worker':/Model|模型/i.test(text)?'Model':/StageLayers|层数/i.test(text)?'StageLayers':/Gpu|GPU|显卡/i.test(text)?'Gpu':/Port|端口/i.test(text)?'Port':null);row(tr('需要处理','Needs attention'),text,key,false);}
    finally{if(el.isConnected)el.append(make('p',{class:'l-muted'},tr('检查不会加载模型。兼容性和实际资源需求仍需启动验证；检查通过也不会自动启动。','This check does not load a model. Compatibility and resource needs are verified at startup; passing does not start a service.')));}
  }
  function message(text,error=false){const el=root.querySelector('[data-launch-message]');if(el){el.textContent=text;el.classList.toggle('l-error',error);el.setAttribute('role',error?'alert':'status');}}
  async function api(path,data,timeout=60000){const response=await fetch('/api/launcher/'+path,{method:data===undefined?'GET':'POST',headers:data===undefined?{}:{'Content-Type':'application/json','X-KVMem-Token':info.token},body:data===undefined?undefined:JSON.stringify(data),signal:AbortSignal.timeout(timeout)});const value=await response.json();if(!response.ok)throw Error(value.error||'HTTP '+response.status);return value;}
  function collect(){const params={};root.querySelectorAll('[data-param]').forEach(el=>{if(el.disabled||el.dataset.uiOnly==='true')return;const k=el.dataset.param;if(el.type==='checkbox'){const checked=el.dataset.inverted==='true'?!el.checked:el.checked;if(checked||el.dataset.explicitBoolean==='true'||k==='PreserveThinking')params[k]=checked;}else if(el.multiple){params[k]=Array.from(el.selectedOptions).map(x=>x.value).join(',');}else if(el.value!==''){params[k]=el.dataset.booleanSelect==='true'?el.value==='true':(el.type==='number'||el.dataset.valueType==='number')?Number(el.value)+(el.dataset.idleSessions==='true'?1:0):el.value;}});for(const key of ['StageLayers','TensorSplit'])if(params[key])params[key]=params[key].split(',').map(x=>Number(x.trim()));const raw=root.querySelector('[data-native]');if(raw&&!raw.checkValidity())throw Error(raw.validationMessage);if(raw?.value.trim()){const args=JSON.parse(raw.value);if(!Array.isArray(args))throw Error(tr('原生参数必须为 JSON 数组','Native arguments must be a JSON array'));params.WorkerArgs=args;}return {schema_version:1,parameters:params};}
  const cudaGraphFlag='--cuda-graph-allowance-mib';
  function cudaGraphAllowanceControl(parent,raw){
    const key='CudaGraphAllowanceMiB';
    const input=field(parent,{},key,'CUDA Graph 预留 · MiB','CUDA Graph allowance · MiB','number',null,[
      '为 CUDA Graph 驱动状态预留显存。留空或填 0 由 NInfer 自动规划。',
      'Reserve GPU memory for CUDA Graph driver state. Leave blank or enter 0 for NInfer automatic planning.'
    ]);
    input.dataset.uiOnly='true';input.max='999999';input.placeholder=tr('自动','Auto');
    const error=tr('原生参数须为 JSON 字符串数组，CUDA Graph 预留只能设置一次，且为 0–999999 的整数。','Native options must be a JSON string array. Set CUDA Graph allowance once, using an integer from 0 to 999999.');
    function parse(){
      const args=JSON.parse(raw.value.trim()||'[]');
      if(!Array.isArray(args)||args.some(value=>typeof value!=='string'))throw Error(error);
      const index=args.indexOf(cudaGraphFlag);
      if(index>=0&&(!/^\d{1,6}$/.test(args[index+1]??'')||args.indexOf(cudaGraphFlag,index+1)>=0))throw Error(error);
      return {args,index};
    }
    function read(){
      try{
        const {args,index}=parse();
        input.value=index<0?'':args[index+1];
        raw.setCustomValidity('');
      }catch{
        input.value='';
        raw.setCustomValidity(error);
      }
      dependency(key,raw.validity.valid,error);
      applyConfigurationLock();
    }
    function write(){
      if(configurationLocked())return;
      if(!input.checkValidity()){raw.setCustomValidity(input.validationMessage);return;}
      try{
        const {args,index}=parse();
        const value=input.value===''?[]:[cudaGraphFlag,String(input.valueAsNumber)];
        args.splice(index<0?args.length:index,index<0?0:2,...value);
        raw.value=JSON.stringify(args);
        raw.setCustomValidity('');
      }catch{read();}
    }
    for(const event of ['input','change']){
      raw.addEventListener(event,read);
      input.addEventListener(event,write);
    }
    read();
  }
  function elasticControls(parent,p,raw){
    const section=make('section',{class:'l-elastic l-wide','data-elastic-controls':''});
    section.append(make('h3',{class:'s-title'},tr('专家缓存','Expert cache')));
    const grid=make('div',{class:'l-fields'});section.append(grid);parent.prepend(section);
    const mode=field(grid,{},'ElasticExpertsMode','弹性专家','Elastic experts','text',[
      ['off',tr('关闭','Off')],['workspace',tr('弹性分配','Elastic allocation')],
      ['headroom',tr('弹性分配 + 显存借用','Elastic allocation + VRAM borrowing')],
      ['headroom-auto',tr('弹性分配 + 自适应显存借用','Elastic allocation + adaptive VRAM borrowing')]
    ],['生成阶段将空闲工作空间用于专家缓存；显存借用在 Windows 上进一步按显存余量扩大缓存，自适应模式会随本机显存与前台负载动态调节上限。','Reuse idle workspace for the expert cache during generation. On Windows, VRAM borrowing expands the cache further; adaptive mode scales the ceiling dynamically from free VRAM and competing apps.']);
    mode.closest('label').classList.add('l-wide');
    const ceiling=field(grid,{ElasticHeadroomMiB:p.ElasticHeadroomMiB??128},'ElasticHeadroomMiB','额外借用上限 · MiB','Borrowing ceiling · MiB','number',null,
      ['可超出系统显存预算的上限，范围 0–1024 MiB；不是保证分配的数量。','Maximum excess above the system VRAM budget, 0–1024 MiB; not a guaranteed allocation.']);ceiling.max='1024';
    const reserve=field(grid,{ElasticPhysicalReserveMiB:p.ElasticPhysicalReserveMiB??512},'ElasticPhysicalReserveMiB','物理显存保留 · MiB','Physical VRAM reserve · MiB','number',null,
      ['借用时至少保留的物理空闲显存，范围 256–4096 MiB。','Minimum physical free VRAM while borrowing, 256–4096 MiB.']);reserve.min='256';reserve.max='4096';
    for(const input of [mode,ceiling,reserve]){input.dataset.uiOnly='true';input.dataset.keepDraft='true';}
    const switches=new Set(['--elastic-experts','--elastic-experts-headroom']);
    const numbers=new Map([['--elastic-headroom-mib',ceiling],['--elastic-physical-reserve-mib',reserve]]);
    function parse(){
      const args=JSON.parse(raw.value||'[]');if(!Array.isArray(args)||args.some(x=>typeof x!=='string'))throw Error('array');
      const other=[],seen=new Set(),values={};let workspace=false,headroom=false;
      for(let i=0;i<args.length;i++){
        const flag=args[i];
        if(switches.has(flag)||numbers.has(flag)){
          if(seen.has(flag))throw Error('duplicate');seen.add(flag);
          if(flag==='--elastic-experts')workspace=true;
          else if(flag==='--elastic-experts-headroom')headroom=true;
          else{
            const input=numbers.get(flag),value=args[++i];
            if(flag==='--elastic-headroom-mib'&&value==='auto'){values[flag]='auto';continue;}
            if(!/^\d{1,6}$/.test(value??'')||Number(value)<Number(input.min)||Number(value)>Number(input.max))throw Error('range');
            values[flag]=value;
          }
        }else other.push(flag);
      }
      return {other,values,mode:headroom?(values['--elastic-headroom-mib']==='auto'?'headroom-auto':'headroom'):workspace?'workspace':'off'};
    }
    function dependencies(valid){
      const reason=valid?tr('选择“弹性分配 + 显存借用”后可设置。','Select elastic allocation + VRAM borrowing first.'):tr('请先修正引擎专属参数中的原生 JSON。','Correct the native JSON in engine-specific settings first.');
      const autoReason=valid?tr('自适应模式由引擎按本机显存余量动态计算上限。','Adaptive mode computes the borrowing ceiling dynamically.'):reason;
      const borrows=mode.value==='headroom'||mode.value==='headroom-auto';
      dependency('ElasticExpertsMode',valid,reason);
      dependency('ElasticHeadroomMiB',valid&&mode.value==='headroom',mode.value==='headroom-auto'?autoReason:reason);
      dependency('ElasticPhysicalReserveMiB',valid&&borrows,reason);
      ceiling.required=valid&&mode.value==='headroom';
      reserve.required=valid&&borrows;
      applyConfigurationLock();
    }
    function read(){
      try{
        const parsed=parse();mode.value=parsed.mode;
        for(const [flag,input] of numbers){
          if(parsed.values[flag]!==undefined){
            if(parsed.values[flag]!=='auto')input.value=parsed.values[flag];
          }else if(parsed.mode==='headroom'||parsed.mode==='headroom-auto')input.value=input===ceiling?'128':'512';
        }
        raw.setCustomValidity('');dependencies(true);
      }catch{
        raw.setCustomValidity(tr('原生参数须为 JSON 字符串数组，弹性参数不可重复且需在范围内。','Native options must be a JSON string array with unique, valid elastic settings.'));
        dependencies(false);
      }
    }
    function write(){
      if(configurationLocked())return;
      try{
        const parsed=parse(),args=parsed.other;
        dependencies(true);
        if(mode.value==='workspace')args.push('--elastic-experts');
        if(mode.value==='headroom'){
          if(!ceiling.checkValidity()||!reserve.checkValidity()){
            raw.setCustomValidity(tr('请检查弹性专家的借用上限与物理显存保留范围。','Check the elastic borrowing ceiling and physical VRAM reserve ranges.'));return;
          }
          args.push('--elastic-experts-headroom','--elastic-headroom-mib',ceiling.value,'--elastic-physical-reserve-mib',reserve.value);
        }
        if(mode.value==='headroom-auto'){
          if(!reserve.checkValidity()){
            raw.setCustomValidity(tr('请检查弹性专家的物理显存保留范围。','Check the elastic physical VRAM reserve range.'));return;
          }
          args.push('--elastic-experts-headroom','--elastic-headroom-mib','auto','--elastic-physical-reserve-mib',reserve.value);
        }
        raw.value=JSON.stringify(args);raw.setCustomValidity('');
      }catch{read();}
    }
    raw.addEventListener('input',read);raw.addEventListener('change',read);
    for(const input of [mode,ceiling,reserve]){input.addEventListener('input',write);input.addEventListener('change',write);}
    read();
  }
  function field(parent,p,key,zh,en,type='text',options=null,note=null,disabled=false){
    const label=make('label',{class:'l-field l-row'}),title=tr(zh,en);
    if(type==='checkbox'){
      label.classList.add('l-toggle');
      const copy=make('span',{class:'l-toggle-copy'});copy.append(make('span',{},title));
      const input=make('input',{type:'checkbox',role:'switch','aria-label':title,'data-param':key});
      input.checked=!!p[key];input.disabled=disabled;input.dataset.backendSupported=String(!disabled);
      if(note||disabled)help(copy.firstChild,title,(disabled?tr('当前启动器对此后端暂未开放此设置。','This launcher does not expose this setting for this backend yet. '):'')+(note?tr(...note):''),input);
      const control=make('span',{class:'l-toggle-control'}),state=make('span',{class:'l-toggle-state','aria-hidden':'true'});
      state.append(make('span',{'data-toggle-on':''},tr('已开启','On')),make('span',{'data-toggle-off':''},tr('已关闭','Off')),make('span',{'data-toggle-unavailable':''},tr('不可用','Unavailable')));
      control.append(input,state);label.append(copy,control);parent.append(label);return input;
    }
    label.append(make('span',{},title));let input;
    if(options){input=make('select');options.forEach(([value,text])=>input.append(make('option',{value},text)));}else input=make('input',{type});
    input.dataset.param=key;input.disabled=disabled;input.dataset.backendSupported=String(!disabled);input.setAttribute('aria-label',title);
    if(type==='number'){input.dataset.valueType='number';input.min='0';input.step='1';}input.value=p[key]??'';label.append(input);
    if(note||disabled)help(label.firstChild,title,(disabled?tr('当前启动器对此后端暂未开放此设置。','This launcher does not expose this setting for this backend yet. '):'')+(note?tr(...note):''),input);
    if(disabled)label.append(make('small',{class:'l-unavailable'},tr('此后端暂不可用','Unavailable for this backend')));
    parent.append(label);return input;
  }

  function dependency(key,enabled,reason){
    const input=root.querySelector(`[data-param=${key}]`);
    if(!input||input.dataset.backendSupported==='false')return;
    // Disabled by a feature dependency, not unsupported by this backend.
    // Preserve values for drafts/templates while collect() omits the override.
    input.dataset.keepDraft='true';input.disabled=!enabled;input.dataset.disabledReason=enabled?'':reason;
    const state=input.closest('label')?.querySelector('[data-toggle-unavailable]');
    if(state)state.textContent=tr('未生效','Inactive');
  }
  function queryAggregationLabel(percent){
    if(percent===0)return tr('原生聚合','Native');
    if(percent===100)return tr('跨行峰值','Row peak');
    return tr('原生 '+(100-percent)+'% · 峰值 '+percent+'%','Native '+(100-percent)+'% · Peak '+percent+'%');
  }
  function queryAggregationControls(parent,p){
    // Persist a single integer. The two endpoints are the original single-channel policies.
    const initial=p.QueryPeakPercent??50;
    const mode=field(parent,{QueryAggregation:initial===0?'native':initial===100?'peak':'quota'},
      'QueryAggregation','Query 行聚合','Query row aggregation','text',[
        ['quota',tr('页面配额 · 默认','Page quota · Default')],
        ['native',tr('原生聚合','Native')],
        ['peak',tr('跨行峰值','Row peak')]
      ],['在各行累加的分数和单行峰值之间分配可选页面。固定保留页不占配额。','Split free pages between accumulated scores and peak scores across query rows. Protected pages are excluded.']);
    mode.dataset.uiOnly='true';
    const percent=field(parent,{QueryPeakPercent:initial},'QueryPeakPercent','峰值通道占比 · %','Peak share · %','number',null,
      ['输入 0 到 100 的整数。页面去重后，按相同比例补齐。','Enter an integer from 0 to 100. Duplicate pages are counted once and remaining slots use the same split.']);
    percent.max='100';percent.required=true;
    const summary=make('p',{class:'l-wide l-recall-description','data-query-quota-summary':'','aria-live':'polite'});
    parent.append(summary);
    let lastQuota=initial>0&&initial<100?initial:50;
    mode.addEventListener('change',()=>{
      if(percent.valueAsNumber>0&&percent.valueAsNumber<100&&percent.validity.valid)lastQuota=percent.valueAsNumber;
      percent.value=String(mode.value==='quota'?lastQuota:mode.value==='peak'?100:0);
    });
  }
  function syncQueryAggregation(get,layerwise){
    const mode=get('QueryAggregation'),percent=get('QueryPeakPercent');
    if(!mode||!percent)return;
    const available=layerwise?get('LayerwiseQueryScorer')?.value==='qsa_indexer':
      get('QueryScorer')?.value==='page-softmax'&&get('ScoreAggregation')?.value==='mean'&&!get('Lrfu')?.checked;
    mode.disabled=percent.disabled=!available;
    mode.closest('label').hidden=!available;
    percent.closest('label').hidden=!available||mode.value!=='quota';
    const summary=root.querySelector('[data-query-quota-summary]');
    summary.hidden=!available||mode.value!=='quota';
    summary.textContent=percent.validity.valid?queryAggregationLabel(percent.valueAsNumber):
      tr('请输入 0 到 100 的整数。','Enter an integer from 0 to 100.');
  }
  function polyRecallControls(parent,p,choice,advanced){
    const choices=make('div',{class:'l-wide l-recall-choices',role:'group','aria-label':tr('召回快捷选择','Recall shortcuts')});
    for(const [id,title,caption] of [
      ['legacy',tr('Legacy · 经典召回','Legacy · Classic'),tr('默认策略','Default policy')],
      ['mean', tr('Layerwise · Mean-K（实验）','Layerwise · Mean-K (Experimental)'),tr('Mean-K + 注意力','Mean-K + attention')],
      ['qsa', tr('Layerwise · QSA（实验）','Layerwise · QSA (Experimental)'),tr('原始索引 · 半衰期 4096','Raw index · 4096 half-life')]
    ]){
      const button=make('button',{type:'button','data-recall-quick':id});
      button.append(make('strong',{},title),make('span',{},caption));
      button.onclick=()=>{
        if(configurationLocked()||button.disabled)return;
        choice.value=id==='legacy'?'legacy':'layerwise';
        // Changing retrieval must not re-run the automatic vision/draft recipe.
        polyAdaptedModel=polyAdaptationKey(healthParameters());
        if(id!=='legacy'){
          query.value=id==='qsa'?'qsa_indexer':'mean_k';
          prefill.value=id==='qsa'?'indexer_raw':'attention';
          life.value=id==='qsa'?'4096':'';
        }
        choice.dispatchEvent(new Event('change',{bubbles:true}));
      };
      choices.append(button);
    }
    const summary=make('p',{class:'l-wide l-recall-description','data-recall-summary':'','aria-live':'polite'});
    const warning=make('p',{class:'l-wide l-error','data-recall-warning':'',role:'alert'});
    const retry=make('button',{class:'s-button l-secondary',type:'button','data-recall-retry':'',hidden:''},tr('重新检测 worker','Retry worker check'));
    retry.onclick=()=>{scheduleWorkerCapabilities(true);syncDependencies();updateStatus(runtime);};
    parent.append(choices,summary,retry,warning);
    queryAggregationControls(parent,p);
    const fields=advanced(parent,'poly','高级设置 · 评分与文件保护','Advanced · Scoring and file protection');
    const query=field(fields,{LayerwiseQueryScorer:'mean_k',...p},'LayerwiseQueryScorer','Query 历史评分','Query scoring','text',[
      ['mean_k','Mean-K'],['qsa_indexer','QSA Indexer']]);
    const prefill=field(fields,{LayerwisePrefillScorer:'attention',...p},'LayerwisePrefillScorer','Prefill 淘汰评分','Prefill eviction scoring','text',[
      ['attention',tr('注意力 · Attention','Attention')],['indexer_raw',tr('原始索引 · Indexer Raw','Indexer Raw')]]);
    const life=field(fields,p,'LayerwiseIndexerHalfLife','Indexer 半衰期 · tokens','Indexer half-life · tokens','number');
    life.max='4294967295';life.placeholder='0';
    fields.append(make('p',{class:'l-recall-description'},tr('仅原始索引可用。0 表示原始累计，正数表示按 token 衰减的平均值。','Indexer Raw only. Zero sums raw scores. Positive values give a decayed mean over tokens.')));
    const windows=['PinEditSteps','PinRereadSteps','PinReadSteps'];
    const pins=field(fields,{PinEnabled:p.PinEnabled??windows.some(k=>Number(p[k])>0)},'PinEnabled','Agent 文件工作集保护','Agent file protection','checkbox');
    pins.dataset.uiOnly='true';
    pins.addEventListener('change',()=>{
      if(!pins.checked||windows.some(k=>group.querySelector('[data-param='+k+']').value!==''))return;
      // Seed the documented example only on an explicit first opt-in.
      for(const [i,key] of windows.entries())group.querySelector('[data-param='+key+']').value=String([20,40,20][i]);
    });
    pins.closest('label').classList.add('l-wide','l-pin-toggle');
    const group=make('div',{class:'l-wide l-fields','data-pin-settings':''});
    fields.append(group);
    for(const [key,zh,en] of [['PinEditSteps','编辑文件保护步数','Edit steps'],['PinRereadSteps','重复读取保护步数','Re-read steps'],['PinReadSteps','普通读取保护步数','Read steps']]){
      const input=field(group,p,key,zh,en,'number');
      input.placeholder='0';input.max='2147483647';
    }
    const ratio=field(group,p,'PinRatio','动态预算比例 · 0–1','Dynamic budget fraction · 0–1','number');
    ratio.max='1';ratio.step='0.000001';ratio.placeholder='0.20';
    const cap=field(group,p,'PinCap','绝对上限 · tokens','Absolute cap · tokens','number');
    cap.max='4294967295';cap.placeholder=tr('不限','Unlimited');
    group.append(make('p',{class:'l-recall-description','data-pin-status':''}),
      make('p',{class:'l-wide l-recall-description'},tr(
        '每次助手回复计一步。按编辑、重复读取、普通读取的顺序保护文件，步数为 0 时跳过该类。每层扣除已保护页后，按剩余历史预算的比例（默认 20%）和可选上限取较小值，向下取整到整页。比例或上限为 0 时关闭保护。',
        'Each assistant turn counts as one step. Edits, re-reads and reads are prioritized in order. Zero steps skips a category. Each layer uses the smaller of the remaining unprotected history share (default 20%) and optional cap, rounded down to whole pages. Zero fraction or cap turns protection off.')));
  }

  function syncPolyRecall(get,profile,layerwise,mode,gpus){
    const choices=root.querySelector('.l-recall-choices');
    if(!choices)return;
    const select=get('RecallStrategy'),contract=workerContract?.profile;
    const qwen=contract?.model_architectures?.includes('qwen4exp')||contract?.qsa_indexer===true;
    const ready=select.dataset.capabilityState==='ready';
    const indexer=ready&&contract?.qsa_indexer===true;
    const halfLife=indexer&&contract.indexer_half_life===true;
    const pins=ready&&contract?.working_set_pins===true&&contract?.dynamic_pin_budget===true;
    const hip=workerContract?.worker?.gpu_backend==='hip'||!!get('RocmPath')?.value.trim()||polyGpuIsHip(gpus.join(','));
    const arch=health?.model?.architecture_id||health?.model?.architecture;
    const wrongModel=arch&&contract?.model_architectures?.length&&!contract.model_architectures.includes(arch);
    const supported=ready&&!hip&&!wrongModel;
    const query=get('LayerwiseQueryScorer'),prefill=get('LayerwisePrefillScorer'),life=get('LayerwiseIndexerHalfLife');
    const raw=prefill.value==='indexer_raw',qsa=query.value==='qsa_indexer',decay=Number(life.value||0);
    const enabled=get('PinEnabled').checked;
    const selected=!layerwise?'legacy':!qsa&&!raw?'mean':qsa&&raw&&decay===4096?'qsa':'custom';
    // Keep the generic strategy selector for different PolyStrata profiles.
    const generic=ready&&!qwen&&!pins&&!qsa&&!raw&&!enabled;
    choices.hidden=generic;
    select.closest('label').hidden=!generic;
    for(const button of choices.children){
      const key=button.dataset.recallQuick;
      button.setAttribute('aria-pressed',String(key===selected));
      button.disabled=configurationLocked()||(key!=='legacy'&&(!supported||(key==='qsa'&&!halfLife)));
    }
    const summary=root.querySelector('[data-recall-summary]');
    root.querySelector('[data-recall-retry]').hidden=select.dataset.capabilityState!=='error';
    const advanced=root.querySelector('[data-recall-advanced=poly]');
    advanced.hidden=!layerwise||generic||(!indexer&&!pins&&!qsa&&!raw&&!enabled&&!configurationLocked());
    const unavailable=tr('当前 worker 未声明该能力。','This worker does not advertise this feature.');
    for(const el of [query,prefill]){
      dependency(el.dataset.param,layerwise&&indexer,unavailable);
      el.dataset.keepDraft=String(indexer||qsa||raw);
    }
    dependency('LayerwiseIndexerHalfLife',layerwise&&raw&&halfLife,tr('需要 Indexer Raw 和半衰期支持。','Requires Indexer Raw and half-life support.'));
    dependency('PinEnabled',layerwise&&(pins||enabled),unavailable);
    get('PinEnabled').closest('label').hidden=!pins&&!enabled&&!configurationLocked();
    const pinFields=root.querySelector('[data-pin-settings]');
    pinFields.hidden=!enabled;
    for(const el of pinFields.querySelectorAll('[data-param]'))dependency(el.dataset.param,layerwise&&enabled&&pins,unavailable);
    const ratio=Number(get('PinRatio').value||.2),cap=get('PinCap').value;
    const active=['PinEditSteps','PinRereadSteps','PinReadSteps'].some(k=>Number(get(k).value)>0)&&ratio>0&&(cap===''||Number(cap)>0);
    root.querySelector('[data-pin-status]').textContent=active?
      tr('剩余历史预算的 ','Of unprotected history · ')+Number((ratio*100).toFixed(4))+'%':
      tr('当前未生效。请设置正步数、正比例，并留空上限或设为正数。','Inactive. Set positive steps and fraction, and leave the cap blank or positive.');
    const capState=select.dataset.capabilityState;
    const cudaQwenReason=tr('此分层策略需要 CUDA 单卡和兼容的 Qwen4 模型。','This Layerwise profile requires one CUDA GPU and a compatible Qwen4 model.');
    const reasons=[];
    if((hip||wrongModel)&&capState!=='checking'&&capState!=='error'&&!configurationLocked())reasons.push(cudaQwenReason);
    else if(!ready&&!configurationLocked())reasons.push(select.querySelector('option[value=layerwise]').textContent);
    else if(!halfLife&&!configurationLocked()&&!generic)reasons.push(tr('当前 worker 不支持完整 QSA 组合。','The full QSA shortcut is unavailable on this worker.'));
    const errors=[];
    const format=get('KvType')?.value,seal=isSealKv(format);
    const note=root.querySelector('[data-sealkv-note]');
    if(note)note.hidden=!seal;
    if(seal&&!configurationLocked()){
      if(!layerwise||!qsa||!raw||Number(get('BlockTokens')?.value)!==64)
        errors.push(tr('SealKV 需要分层 QSA、Indexer Raw 和 64 token 块。','SealKV requires Layerwise QSA, Indexer Raw and 64-token blocks.'));
      if(mode!=='none'||get('Vision')?.checked||hip)
        errors.push(tr('SealKV 仅支持 CUDA 纯文本，请关闭草稿和视觉。','SealKV requires CUDA text only. Turn off drafting and vision.'));
      if(Number(get('RecentTokens')?.value)>0&&Number(get('RecentTokens')?.value)<128)
        errors.push(tr('SealKV 至少要保留最近 128 token。','SealKV requires at least 128 recent tokens.'));
    }
    if(layerwise&&!configurationLocked()){
      if(hip||wrongModel)errors.push(cudaQwenReason);
      if(ready&&((!indexer&&(raw||qsa))||(!halfLife&&raw&&life.value!=='')))errors.push(tr('已保留评分设置，请换用支持它的 worker 或选择 Mean-K。','Scoring settings retained. Select a compatible worker or choose Mean-K.'));
      if(ready&&enabled&&!pins)errors.push(tr('当前 worker 不支持动态文件保护。请关闭保护或更换 worker。','Dynamic file protection is unavailable. Turn it off or switch worker.'));
      if(qwen){
        if(root.querySelector('[data-native]')?.value.includes('"--batch-mtp"'))errors.push(tr('请从原生参数中移除并发 MTP。','Remove --batch-mtp from native arguments.'));
        const placement=get('VisionResidency')?.value||'resident';
        if(get('Vision')?.checked&&!profile?.vision_residency?.includes(placement))
          errors.push(tr('此 worker 的分层召回不支持当前视觉模式。请更新 worker 或更改图像输入设置。','This worker does not support the selected Layerwise vision mode. Update the worker or change vision settings.'));
        if(get('DiskEnabled')?.checked||Number(get('LayerwiseActivationDiskMiB')?.value)>0)errors.push(tr('请关闭 SSD 缓存和前向暂存 SSD。','Turn off SSD history and activation spill.'));
        if(Number(get('Concurrency')?.value)>1||gpus.length>1)errors.push(tr('仅支持单卡、并发 1。','Select one GPU and concurrency 1.'));
        const draft=profile?.speculative?.[mode],max=draft?.max_draft_tokens;
        if(mode!=='none'){
          if(!['mtp','dmtp'].includes(mode)||draft?.available!==true)
            errors.push(tr('此 worker 的分层召回不支持 ','This Layerwise worker does not support ')+mode.toUpperCase()+tr('。请更新 worker 或切换草稿方式。','. Update the worker or change draft method.'));
          else{
            if(get('DraftModel')?.value.trim()&&draft.external_mtp_gguf!==true)
              errors.push(tr('此 worker 不支持分层召回的外部 MTP。请更新 worker 或清空外部草稿模型。','Update the worker or clear the external draft model for Layerwise MTP.'));
            const width=Number(get('DraftTokens')?.value);
            if(!Number.isInteger(width)||width<1||width>max)
              errors.push(tr('请将草稿长度设为 1–','Set draft length to 1–')+max+' tokens.');
            if(draft.adaptive===true&&get('DraftPolicy')?.value==='fixed')
              errors.push(tr('请选择自动调整草稿长度，填写的 token 数是上限。','Select Adaptive. The token count is a ceiling.'));
          }
        }
        const formats=profile?.kv_formats||['f16','q8_0'];
        if(!formats.includes(format))errors.push(tr(
          `当前后端的分层召回不支持 ${format}。${formats.length?'请选择 '+formats.join('、')+'。':'请切换到经典召回。'}`,
          `This worker does not support ${format} for Layerwise recall. ${formats.length?'Choose from '+formats.join(', ')+'.':'Switch to Legacy recall.'}`));
        if(Number(get('Reserve')?.value)<3*Number(get('BlockTokens')?.value||32))errors.push(tr('生成预留至少需要三页。','Reserve at least three pages.'));
      }
    }
    const warning=root.querySelector('[data-recall-warning]');
    warning.textContent=errors.join(' ');warning.hidden=!errors.length;
    summary.textContent=errors.length?'':reasons.join(' ');
    summary.hidden=!summary.textContent;
    const description=root.querySelector('[data-recall-description]');
    description.classList.add('l-wide');
    if(!generic&&layerwise)description.textContent=(selected==='custom'?tr('自定义 · ','Custom · '):'')+
      query.value+' / '+prefill.value+(raw?' · '+tr('半衰期 ','Half-life ')+decay:'');
    if(errors.length)select.setCustomValidity(warning.textContent);
  }

  function syncDependencies(){
    const get=key=>root.querySelector(`[data-param=${key}]`);
    if(!get('Backend'))return;
    dependency('LoraScale',!!get('Lora')?.value.trim(),tr('先选择 LoRA 适配器。','Select a LoRA adapter first.'));
    scheduleWorkerCapabilities();
    dependency('DiskEnabled',true,'');
    const disk=!!get('DiskEnabled')?.checked&&!get('DiskEnabled').disabled,vision=!!get('Vision')?.checked;
    const activationDisk=get('RecallStrategy')?.value==='layerwise'&&Number(get('LayerwiseActivationDiskMiB')?.value)>0;
    dependency('DiskPath',disk||activationDisk,tr('先开启 canonical 或前向暂存 SSD。','Enable canonical or forward storage SSD first.'));
    dependency('DiskMiB',disk,tr('先开启 canonical SSD 缓存。','Enable canonical SSD cache first.'));
    if(get('DiskPath'))get('DiskPath').required=disk||activationDisk;
    for(const key of ['VisionTokens','VisionResidency'])dependency(key,vision,tr('先开启图像输入。','Enable vision input first.'));
    const mmprojGuide=root.querySelector('[data-mmproj-guidance]');
    if(mmprojGuide){
      const missingManualMmproj=vision&&!get('Mmproj')?.value?.trim();
      mmprojGuide.hidden=!missingManualMmproj;
    }
    const thinking=get('ThinkingMode')?.value==='on';
    dependency('ThinkingBudget',thinking,tr('先开启思考。','Enable thinking first.'));
    const effortUnsupported=get('ReasoningEffort')?.dataset.effortUnsupported==='true';
    dependency('ReasoningEffort',thinking&&!effortUnsupported,effortUnsupported?tr('当前模型仅支持思考开/关（无强度分档）。','This model supports binary thinking on/off only.'):tr('先开启思考。','Enable thinking first.'));
    const thinkingWarning=root.querySelector('[data-thinking-worker-warning]');
    if(thinkingWarning){
      const oldWorker=workerContract?.worker?.explicit_thinking_switches===false;
      const blocked=oldWorker&&(thinking||get('PreserveThinking')?.value==='false');
      const reason=tr('当前 NInfer 后端不支持在启动时显式开启思考或关闭历史思考保留。请更新后端，或改选可用设置。','This NInfer worker cannot explicitly enable thinking or disable reasoning history at startup. Update the worker or choose supported settings.');
      thinkingWarning.hidden=!blocked;
      thinkingWarning.textContent=blocked?reason:'';
      for(const [key,value] of [['ThinkingMode','on'],['PreserveThinking','false']]){
        const input=get(key);
        const option=Array.from(input.options).find(item=>item.value===value);
        if(option)option.disabled=oldWorker;
        input.setCustomValidity(oldWorker&&input.value===value?reason:'');
      }
    }
    const history=!!get('Lrfu')?.checked;
    for(const key of ['LrfuLambda','LrfuTopFraction'])dependency(key,history,tr('先开启历史累计。','Enable LRFU history first.'));
    const fraction=get('LrfuTopFraction');if(fraction)fraction.setCustomValidity(fraction.value!==''&&Number(fraction.value)<=0?tr('候选比例必须大于 0。','The reward fraction must be greater than 0.'): '');
    const backend=get('Backend').value,mode=get('SpeculativeMode')?.value||'none';
    const layerwise=get('RecallStrategy')?.value==='layerwise';
    const scoringSection=root.querySelector('[data-graph-recall]');if(scoringSection)scoringSection.hidden=layerwise;
    const description=root.querySelector('[data-recall-description]');if(description)description.textContent=layerwise?
      tr('每层使用当前 Q 选择相关历史。下方可调整分层暂存预算。','Each layer selects relevant history with its current Q. Adjust layerwise storage budgets below.'):
      tr('按当前问题检索历史，可组合评分算法、图传播与历史累计。','Retrieve history for the current question using scoring, graph propagation and accumulated relevance.');
    const layerwiseSection=root.querySelector('[data-layerwise-budgets]');if(layerwiseSection)layerwiseSection.hidden=!layerwise;
    for(const key of ['QueryScorer','ScoreAggregation','GraphAlpha','Lrfu','LrfuLambda','LrfuTopFraction','QueryMaxTokens','QueryReplayMaxTokens']){
      dependency(key,!layerwise&&(key!=='LrfuLambda'&&key!=='LrfuTopFraction'||history),tr('这些设置仅用于 Legacy 召回。','These settings apply to Legacy recall.'));
      const label=get(key)?.closest('label');if(label)label.hidden=layerwise;
    }
    for(const key of Object.keys(layerwiseResources))dependency(key,layerwise,tr('先选择分层召回。','Select layerwise recall first.'));
    get('LayerwiseActivationRamMiB')?.setCustomValidity(layerwise&&get('LayerwiseActivationRamMiB')?.value==='0'&&get('LayerwiseActivationDiskMiB')?.value==='0'?tr('前向暂存 RAM 或 SSD 预算必须大于 0。','Forward storage RAM or SSD budget must be positive.'):'');
    const nativeHistory=mode==='mtp'||(backend==='polystrata'&&mode==='dmtp');
    dependency('LayerwiseMtpHistory',layerwise&&nativeHistory,tr('仅分层召回的 OWN MTP 使用此选择。','Applies only to layerwise OWN MTP.'));
    const draftSection=root.querySelector('[data-layerwise-drafts]');if(draftSection)draftSection.hidden=!layerwise||!['mtp','dmtp','dflash2','guess'].includes(mode);
    if(get('LayerwiseMtpHistory'))get('LayerwiseMtpHistory').closest('label').hidden=!nativeHistory;
    const keepBlock=backend==='radiance'?128:backend==='ninfer'?64:backend==='polystrata'?Number(get('BlockTokens')?.value||32):32;
    const autoKeep=computeAutoKeepTokens(Number(get('Budget')?.value),keepBlock);
    for(const key of ['SinkTokens','RecentTokens']){const el=get(key);if(el){el.required=false;el.placeholder=autoKeep!==null?tr(`自动（${autoKeep}）`,`Auto (${autoKeep})`):tr('自动','Auto');}}
    const note=root.querySelector('[data-layerwise-draft-note]');if(note){note.hidden=!layerwise;note.textContent=mode==='dflash2'?tr('DFlash2 保留独立、完整的原生滑窗，不按目标层选页裁剪。','DFlash2 keeps its independent complete native sliding window; target selections do not trim it.'):mode==='guess'?tr('Gemma Guess 使用原生 SharedTarget/SWA 视图，不使用 OWN MTP 历史策略。','Gemma Guess uses its native SharedTarget/SWA view, without an OWN MTP history policy.'):tr('主模型逐层使用当前 Q。MTP 历史来源留空使用 worker 声明的默认值；未声明默认时必须选择。','The target uses current Q at each layer. Omit MTP history to use the worker-declared default; an explicit choice is required when none is declared.');}
    const profile=currentWorkerProfile();
    const retention=profile?.checkpoint_retention,target=get('LayerwiseCheckpointTarget');
    if(target){
      const available=Number.isInteger(retention?.max_target);
      const show=layerwise&&(available||target.value!=='');
      target.closest('label').hidden=!show;
      dependency('LayerwiseCheckpointTarget',show,tr('所选 worker 需支持实例级保留目标。','Requires worker support for a checkpoint target.'));
      target.placeholder=available&&Number.isInteger(retention.default_target)?String(retention.default_target):'';
      target.max=available?String(retention.max_target):'';
      target.setCustomValidity(show&&!available?tr('所选 worker 未声明检查点目标。','This worker does not declare checkpoint retention.'):'');
      const metadata=get('LayerwiseMetadataMiB');
      if(metadata)metadata.placeholder=retention?.metadata_default==='auto'?tr('自动','Auto'):'';
    }
    const staging=get('LayerwiseStagingMiB');
    if(staging&&profile?.staging_default==='auto')staging.placeholder=tr('自动','Auto');
    const sampleThinking=get('LayerwiseSampleThinking');
    if(sampleThinking){
      const available=typeof profile?.sample_thinking_default==='boolean';
      const show=layerwise&&(available||sampleThinking.value!=='');
      sampleThinking.closest('label').hidden=!show;
      dependency('LayerwiseSampleThinking',show,tr('所选 worker 需支持思考期采样开关。','Requires worker support for thinking-phase attention sampling.'));
      const blank=[...sampleThinking.options].find(option=>!option.value);
      if(blank)blank.textContent=available?tr('后端默认：','Worker default: ')+(profile.sample_thinking_default?tr('开启','On'):tr('关闭','Off')):tr('后端默认','Worker default');
      sampleThinking.setCustomValidity(show&&!available&&sampleThinking.value!==''?tr('所选 worker 未声明思考期采样开关。','This worker does not declare thinking-phase attention sampling.'):'');
    }
    const profiles=layerwise?(profile?.speculative||{}):(info.speculative_capabilities?.[backend]||{none:{},...(backend==='ninfer'?{mtp:{max_draft_tokens:15,adaptive:true,ngram:true,max_concurrency:8,max_devices:8}}:{})});
    const baseCap=profiles[mode]||{},historyDefault=mtpHistoryDefault(baseCap),selectedHistory=get('LayerwiseMtpHistory')?.value||historyDefault;
    const historyInput=get('LayerwiseMtpHistory');if(historyInput){historyInput.required=layerwise&&nativeHistory&&!historyDefault;const blank=[...historyInput.options].find(option=>!option.value);if(blank)blank.textContent=historyDefault?tr('后端默认：','Worker default: ')+historyDefault:tr('请选择，无默认值','Choose; no default');}
    const policyCap=nativeHistory?baseCap.history_policy_caps?.[selectedHistory]:null;
    const cap=policyCap?{...baseCap,...policyCap}:baseCap,enabled=mode!=='none';
    const nativeMtp=backend==='polystrata'&&layerwise&&nativeHistory&&cap.adaptive===true;
    const fixed=get('DraftPolicy')?.querySelector('option[value=fixed]');
    if(fixed)fixed.disabled=nativeMtp;
    dependency('DraftTokens',enabled,tr('先选择草稿方式。','Select a draft method first.'));
    if(get('DraftTokens')){get('DraftTokens').required=enabled;if(layerwise&&!Number.isInteger(cap.max_draft_tokens))get('DraftTokens').removeAttribute('max');else get('DraftTokens').max=String(cap.max_draft_tokens||15);}
    dependency('DraftPolicy',enabled&&(layerwise||!!cap.adaptive),tr('所选后端或草稿方式仅支持固定长度。','The selected backend or draft method supports fixed length only.'));
    get('DraftPolicy')?.setCustomValidity(layerwise&&enabled&&get('DraftPolicy').value==='adaptive'&&cap.adaptive!==true?tr('此 worker 未验证所选方式的自动草稿长度；当前选择已保留。','This worker does not qualify adaptive drafts for this mode; your selection is retained.'):'');
    dependency('NgramDrafts',enabled&&(!!cap.ngram||layerwise&&Number(get('NgramDrafts')?.value)>0),tr('所选后端或草稿方式不支持 N-gram。','The selected backend or draft method does not support N-gram.'));
    syncWorkerTokenConstraints(profile,cap,layerwise,enabled);
    dependency('NgramMinMatch',enabled&&!!cap.ngram&&Number(get('NgramDrafts')?.value)>0,tr('先启用 N-gram 草稿。','Enable N-gram drafts first.'));
    dependency('DraftModel',enabled&&['llamacpp','polystrata'].includes(backend),tr('NInfer 使用模型内置草稿组件；llama.cpp 需先选择草稿方式。','NInfer uses an embedded draft component. Select a draft method for llama.cpp first.'));
    if(get('DraftModel'))get('DraftModel').required=enabled&&['required_gguf','required_safetensors'].includes(cap.draft_asset);
    const polyDmtp=backend==='polystrata'&&mode==='dmtp';
    const polySpec=backend==='polystrata'&&(mode==='dmtp'||mode==='mtp');
    dependency('DmtpDir',polyDmtp,tr('选择 Qwen4 DMTP 草稿方式后生效。','Applies when Qwen4 DMTP draft method is selected.'));
    if(get('DmtpDir')){get('DmtpDir').closest('label').hidden=!polyDmtp;get('DmtpDir').required=polyDmtp;}
    for(const btn of root.querySelectorAll('[data-browse-dmtp],[data-reset-dmtp]'))btn.disabled=!polyDmtp||configurationLocked()||pickingModel;
    dependency('DmtpWeights',polyDmtp,tr('选择 Qwen4 DMTP 草稿方式后生效。','Applies when Qwen4 DMTP draft method is selected.'));
    if(get('DmtpWeights'))get('DmtpWeights').closest('label').hidden=!polyDmtp;
    const qwenDraft=polySpec&&modelKv?.arch==='qwen4exp';
    const lanes=Number(get('Concurrency')?.value||1);
    const batchControl=get('BatchMtpCap');
    if(batchControl){
      const available=qwenDraft&&mode==='mtp'&&!layerwise&&lanes>1&&!get('DraftModel')?.value.trim()&&
        !polyGpuIsHip(get('Gpu')?.value)&&['nvfp4','q8_0'].includes(get('KvType')?.value);
      dependency('BatchMtpCap',available,tr('需 Qwen4 单卡 CUDA、Legacy 和内置并发 MTP。','Requires Qwen4 on CUDA with Legacy and embedded MTP.'));
      batchControl.closest('label').hidden=!available;
      for(const option of batchControl.options)option.disabled=Number(option.value)>lanes;
      batchControl.setCustomValidity(available&&Number(batchControl.value)>lanes?tr('草稿槽位上限不能超过并发数。','The draft limit cannot exceed concurrency.'):'');
    }
    dependency('DraftVocabFile',qwenDraft,tr('需 Qwen4 MTP 或 DMTP。','Requires Qwen4 MTP or DMTP.'));
    if(get('DraftVocabFile'))get('DraftVocabFile').closest('label').hidden=!qwenDraft;
    dependency('DraftScreen',polySpec,tr('开启 PolyStrata MTP 或 DMTP 后生效。','Applies when PolyStrata MTP or DMTP is enabled.'));
    if(get('DraftScreen'))get('DraftScreen').closest('label').hidden=!polySpec;
    dependency('Leviathan',polySpec,tr('开启 PolyStrata MTP 或 DMTP 后生效。','Applies when PolyStrata MTP or DMTP is enabled.'));
    if(get('Leviathan'))get('Leviathan').closest('label').hidden=!polySpec;
    const selectedGpu=get('Gpu');
    const selectedGpuIds=selectedGpu?.multiple?Array.from(selectedGpu.selectedOptions,o=>o.value):(selectedGpu?.value||'').split(',').filter(Boolean);
    const selectedCount=selectedGpuIds.length;
    const placement=get('VisionResidency'),overlay=placement?.querySelector('option[value=overlay]');
    if(overlay){
      let reason='';
      if(selectedCount>1){
        reason=tr('GPU Overlay 仅支持单卡。','GPU Overlay requires a single GPU.');
      }else if(backend==='polystrata'){
        const hasHipGpu=selectedGpuIds.some(id=>{
          const vendor=info.gpus.find(g=>g.uuid===id)?.vendor;
          return (vendor&&vendor.toLowerCase()==='amd')||/^GPU-[0-9a-fA-F]{32}$|^[0-9]{1,10}$/.test(id);
        });
        const hasRocm=!!get('RocmPath')?.value?.trim();
        if(hasHipGpu||hasRocm||workerContract?.worker?.vision_overlay===false){
          reason=tr('PolyStrata GPU Overlay 仅支持 NVIDIA CUDA 单卡，暂不支持 AMD HIP。','PolyStrata GPU Overlay requires a single NVIDIA CUDA GPU and is not supported on AMD HIP.');
        }else if(layerwise&&!profile?.vision_residency?.includes('overlay')){
          reason=tr('此 worker 未声明分层召回的 GPU Overlay 支持。','This worker does not advertise GPU Overlay for Layerwise recall.');
        }
      }else if(workerContract?.worker?.vision_overlay===false){
        reason=tr('所选 NInfer 后端不支持 GPU Overlay。','The selected NInfer worker does not support GPU Overlay.');
      }
      overlay.disabled=!!reason;
      placement.setCustomValidity(vision&&placement.value==='overlay'?reason:'');
    }
    const embeddingPlacement=get('EmbeddingPlacement');
    if(backend==='ninfer'&&embeddingPlacement){
      const host=embeddingPlacement.querySelector('option[value=ram]');
      const locked=configurationLocked();
      const selected=embeddingPlacement.value==='ram';
      const supported=workerContract?.worker?.host_embedding===true;
      host.disabled=!supported&&!(locked&&selected);
      host.textContent=host.disabled?tr('RAM（需后端支持）','RAM (requires worker support)'):'RAM';
      embeddingPlacement.setCustomValidity(selected&&workerContract&&host.disabled
        ? tr('所选 NInfer 后端不支持将文本嵌入表放在 RAM。','The selected NInfer worker does not support host embeddings.'):'');
    }
    const specReason=(layerwise&&(workerBlocks()||cap.available!==true))?(workerError||tr('正在读取所选 worker 的实际能力…','Reading the selected worker capabilities…')):enabled&&(!profiles[mode]||Number(get('Concurrency')?.value||1)>(cap.max_concurrency||profile?.max_concurrency||1)||selectedCount>(cap.max_devices||profile?.max_devices||1))?
      tr('当前草稿方式不支持所选并发或显卡数量。','The selected draft method does not support this concurrency or GPU count.'):'';
    get('SpeculativeMode')?.setCustomValidity(specReason);
    for(const option of get('SpeculativeMode')?.options||[]){const c=profiles[option.value];option.disabled=!c||layerwise&&c.available!==true||(option.value==='guess'&&!layerwise)||(option.value!=='none'&&(Number(get('Concurrency')?.value||1)>(c.max_concurrency||profile?.max_concurrency||1)||selectedCount>(c.max_devices||profile?.max_devices||1)));}
    const historyChoice=get('LayerwiseMtpHistory');
    if(historyChoice){
      const defaultOption=Array.from(historyChoice.options).find(option=>option.value===baseCap.default_history_policy);
      historyChoice.options[0].textContent=defaultOption
        ? tr('自动 · '+defaultOption.textContent,'Auto · '+defaultOption.textContent)
        : tr('请选择历史来源','Choose a history source');
    }
    historyChoice?.setCustomValidity(layerwise&&nativeHistory&&historyChoice.value&&!baseCap.history_policies?.includes(historyChoice.value)?tr('此 worker 未验证所选 MTP 历史策略；当前选择已保留。','This worker does not qualify the selected MTP history policy; your selection is retained.'):'');
    for(const option of historyChoice?.options||[])option.disabled=layerwise&&nativeHistory&&!!option.value&&!baseCap.history_policies?.includes(option.value);
    syncRecallOptions();
    refreshGpuValidation();
    if(backend==='polystrata'){
      syncPolyRecall(get,profile,layerwise,mode,selectedGpuIds);
      syncQueryAggregation(get,layerwise);
    }
    dependency('FastPrefill',['int8','rk8v4','rk4v4','rk4v4-e8','rk2v4-e8'].includes(get('KvType')?.value),tr('当前 KV 格式不支持快速预填充。','The current KV format does not support fast prefill.'));
    const gpu=get('Gpu'),gpuCount=gpu?.multiple?gpu.selectedOptions.length:(gpu?.value||'').split(',').filter(Boolean).length;
    const gpuLimit=root.querySelector('[data-gpu-limit]'),selectionError=gpuLimit&&!gpuLimit.hidden?gpuLimit.textContent:'';
    const supportsMulti=backend==='ninfer'||backend==='radiance'&&(info.backend_capabilities?.radiance?.supported_combinations?.text?.max_devices||1)>1;
    const multiGpu=supportsMulti&&gpuCount>1&&!selectionError;
    const multiStatus=root.querySelector('[data-multi-gpu-status]');
    if(multiStatus){
      multiStatus.dataset.enabled=String(multiGpu);
      multiStatus.textContent=configurationLocked()
        ?tr(`本次启动使用 ${gpuCount} 张显卡。停止服务后可修改多卡设置。`,`This run uses ${gpuCount} GPU(s). Stop the service to edit multi-GPU settings.`)
        :!supportsMulti?tr('当前后端仅开放单卡运行，暂不能配置多卡。','This backend currently exposes single-GPU execution only.')
        :gpuCount<2
        ?tr(`已选择 ${gpuCount} 张显卡。请在上方“推理显卡”中勾选至少两张兼容显卡，再配置多卡选项。`,`Selected ${gpuCount} GPU(s). Select at least two compatible GPUs under Inference GPUs above to configure multiple GPUs.`)
        :selectionError||tr(`已选择 ${gpuCount} 张显卡。以下设置按当前显卡顺序生效。`,`Selected ${gpuCount} GPUs. Settings below follow the displayed GPU order.`);
    }
    const tensor=get('TensorParallel');
    const multiReason=selectionError||tr('请先在上方选择至少两张兼容显卡。','Select at least two compatible GPUs above first.');
    dependency('TensorParallel',backend==='ninfer'&&multiGpu,multiReason);
    const heads=!!tensor?.checked&&!tensor.disabled;
    dependency('StageLayers',multiGpu&&!heads,multiGpu?tr('张量并行已开启，改用下方 TP 权重分配。','Tensor parallelism is on; configure TP weights instead.'):multiReason);
    dependency('TensorSplit',multiGpu&&heads,multiGpu?tr('先启用张量并行。','Enable tensor parallelism first.'):multiReason);
    const weights=get('TensorSplit');
    if(weights){const parts=weights.value.split(',');weights.setCustomValidity(heads&&weights.value.trim()&&(parts.length!==gpuCount||parts.some(x=>!x.trim()||!Number.isFinite(Number(x))||Number(x)<=0)||!Number.isFinite(parts.reduce((total,x)=>total+Number(x),0)))?tr('请按显卡顺序填写等量的正数权重，或留空自动分配。','Enter one positive weight per GPU in order, or leave empty for automatic allocation.'):'');}
    const keyType=get('KvTypeK'),valueType=get('KvTypeV'),pairStatus=root.querySelector('[data-kv-pair-status]');
    const llamaSealNote=root.querySelector('[data-llamacpp-sealkv-note]');
    if(keyType&&valueType){
      const quantized=['q8_0','q5_0','q4_0'];
      const sealK=isSealKv(keyType.value),sealV=isSealKv(valueType.value),anySeal=sealK||sealV;
      const badSeal=anySeal&&keyType.value!==valueType.value;
      const mixed=!anySeal&&keyType.value&&valueType.value&&quantized.includes(keyType.value)!==quantized.includes(valueType.value);
      const reason=badSeal
        ?tr('SealKV 需要 K 和 V 同时选择相同模式（sk4v4、sk4v2 或 sk2v2）。','SealKV requires identical K and V modes (sk4v4, sk4v2 or sk2v2).')
        :mixed
        ?tr('当前后端不能混用浮点与量化 K/V。请两边都选 q8_0、q5_0 或 q4_0，或两边都选 f16、f32。','This backend cannot mix floating-point and quantized K/V. Use q8_0, q5_0 or q4_0 for both sides, or f16/f32 for both.')
        :'';
      keyType.setCustomValidity(reason);valueType.setCustomValidity(reason);
      if(pairStatus){pairStatus.textContent=reason;pairStatus.hidden=!reason;}
      const sealReady=sealK&&sealV&&!badSeal;
      if(llamaSealNote){llamaSealNote.hidden=!sealReady;}
    }
    if(openHelp)showHelp(openHelp);
  }

  function inputActions(input){
    const row=make('div',{class:'l-input-actions'});input.replaceWith(row);row.append(input);return row;
  }

  function formatFsBytes(bytes){
    if(!Number.isFinite(bytes)||bytes<0)return '';
    const [label,div]=bytes>=1024**3?['GiB',1024**3]:bytes>=1024**2?['MiB',1024**2]:bytes>=1024?['KiB',1024]:['B',1];
    return `${(bytes/div).toLocaleString(window.monitorI18n.language,{maximumFractionDigits:div===1?0:2})} ${label}`;
  }

  function openFileBrowser({mode,backend,currentPath,titleZh,titleEn,onSelect}){
    return new Promise(resolve=>{
      const host=root.closest('.s-launch')||root;
      host.querySelectorAll('[data-fs-dialog]').forEach(el=>{try{el.close();}catch{}el.remove();});
      const el=make('dialog',{class:'l-model-dialog l-fs-dialog','data-fs-dialog':'','aria-labelledby':'kvmem-fs-title'});
      const head=make('div',{class:'l-heading'});
      const closeBtn=make('button',{type:'button',class:'s-button'},tr('关闭','Close'));
      head.append(make('h2',{id:'kvmem-fs-title',class:'s-title'},tr(titleZh,titleEn)),closeBtn);

      const rootsRow=make('div',{class:'l-fs-roots','data-fs-roots':''});
      const pathRow=make('form',{class:'l-fs-pathbar'});
      const upBtn=make('button',{type:'button',class:'s-button','data-fs-up':''},tr('上级','Up'));
      const pathInput=make('input',{type:'text','data-fs-path':'','aria-label':tr('当前目录','Current folder'),
        placeholder:tr('输入目录路径后回车前往','Enter a folder path and press Enter')});
      const goBtn=make('button',{type:'submit',class:'s-button'},tr('前往','Go'));
      pathRow.append(upBtn,pathInput,goBtn);

      const toolbar=make('div',{class:'l-fs-toolbar'});
      const filterInput=make('input',{type:'search','data-fs-filter':'','aria-label':tr('筛选当前目录','Filter current folder'),
        placeholder:tr('按名称筛选当前目录…','Filter current folder…')});
      toolbar.append(filterInput);
      let showAll=false;
      let showAllBox=null;
      if(mode!=='folder'){
        const showAllLabel=make('label',{class:'l-fs-toggle'});
        showAllBox=make('input',{type:'checkbox','data-fs-show-all':''});
        showAllLabel.append(showAllBox,make('span',{},tr('显示全部文件','Show all files')));
        toolbar.append(showAllLabel);
      }

      const statusLine=make('p',{class:'l-muted l-fs-status','data-fs-status':''});
      const listBox=make('div',{class:'l-fs-list','data-fs-list':''});

      const footer=make('div',{class:'l-fs-footer'});
      const selectedHint=make('p',{class:'l-muted l-fs-selected','data-fs-selected':''});
      const footerActions=make('div',{class:'l-actions'});
      const cancelBtn=make('button',{type:'button',class:'s-button'},tr('取消','Cancel'));
      const confirmBtn=make('button',{type:'button',class:'s-button l-primary','data-fs-confirm':''},
        mode==='folder'?tr('选择当前文件夹','Select this folder'):tr('选择此文件','Select file'));
      confirmBtn.disabled=true;
      footerActions.append(cancelBtn,confirmBtn);
      footer.append(selectedHint,footerActions);

      el.append(head,rootsRow,pathRow,toolbar,statusLine,listBox,footer);
      host.append(el);

      let latest=null, selectedPath='', seq=0, activeCtrl=null, settled=false;
      const rememberKey=`kvmem-fs-last-${mode}`;
      function rememberDir(dir){try{localStorage.setItem(rememberKey,dir);}catch{}}
      function lastDir(){try{return localStorage.getItem(rememberKey)||'';}catch{return '';}}

      function finish(result){
        if(settled)return;
        settled=true;
        activeCtrl?.abort();
        try{if(el.open)el.close();}catch{}
        el.remove();
        resolve(result||null);
      }

      function setStatus(text,isError=false){
        statusLine.textContent=text||'';
        statusLine.classList.toggle('l-error',isError);
        statusLine.classList.toggle('l-muted',!isError);
        statusLine.setAttribute('role',isError?'alert':'status');
      }

      function updateFooter(){
        if(mode==='folder'){
          const canSelect=!!latest?.can_select_folder;
          confirmBtn.disabled=!canSelect;
          selectedHint.textContent=latest
            ?(canSelect
              ?tr('将选用文件夹：','Folder: ')+latest.path
              :tr('盘符根目录不可作为模型目录，请进入具体子文件夹。','Drive roots cannot be used; open a subfolder.'))
            :'';
        }else{
          confirmBtn.disabled=!selectedPath;
          selectedHint.textContent=selectedPath
            ?tr('已选中：','Selected: ')+selectedPath
            :tr('单击文件选中，双击可直接确认。','Click a file to select, or double-click to confirm.');
        }
      }

      function renderQuickPills(data){
        rootsRow.replaceChildren();
        const curLower=(data.path||'').toLowerCase();
        const items=[...(data.roots||[]).map(r=>({...r,kind:'root'})),...(data.shortcuts||[])];
        const seen=new Set();
        for(const item of items){
          const key=(item.path||'').toLowerCase();
          if(!key||seen.has(key))continue;
          seen.add(key);
          const pill=make('button',{type:'button',class:'s-button l-fs-pill'+(key===curLower?' is-active':''),title:item.path},item.label||item.path);
          pill.onclick=()=>loadDir(item.path);
          rootsRow.append(pill);
        }
      }

      function renderEntries(){
        if(!latest)return;
        const query=filterInput.value.trim().toLocaleLowerCase();
        const entries=(latest.entries||[]).filter(item=>!query||item.name.toLocaleLowerCase().includes(query));
        listBox.replaceChildren();
        if(!entries.length){
          listBox.append(make('p',{class:'l-scan-empty'},query
            ?tr('当前目录中没有匹配筛选条件的项目。','No entries in this folder match your filter.')
            :(mode==='folder'
              ?tr('此目录下没有子文件夹；可直接点击右下角“选择当前文件夹”。','No subfolders here; you can click Select this folder below.')
              :tr('当前目录中没有匹配格式的文件；可进入子文件夹，或勾选“显示全部文件”。','No matching files in this folder; open a subfolder or enable Show all files.'))));
          updateFooter();
          return;
        }
        for(const item of entries){
          const isDir=item.kind==='dir';
          const isSel=!isDir&&selectedPath===item.path;
          const rowBtn=make('button',{
            type:'button',
            class:'l-fs-row'+(isDir?' is-dir':' is-file')+(isSel?' is-selected':'')+(item.matches===false?' is-muted':''),
            'data-fs-entry-kind':item.kind,
            'data-fs-entry-path':item.path,
            'aria-selected':isSel?'true':'false',
          });
          rowBtn.append(
            make('span',{class:'l-fs-badge'},isDir?tr('目录','DIR'):tr('文件','FILE')),
            make('span',{class:'l-fs-name'},item.name),
            make('span',{class:'l-fs-size'},isDir?'›':formatFsBytes(item.bytes))
          );
          if(isDir){
            rowBtn.onclick=()=>loadDir(item.path);
          }else{
            rowBtn.onclick=()=>{
              selectedPath=item.path;
              listBox.querySelectorAll('.l-fs-row.is-file').forEach(btn=>{
                const active=btn===rowBtn;
                btn.classList.toggle('is-selected',active);
                btn.setAttribute('aria-selected',active?'true':'false');
              });
              updateFooter();
            };
            rowBtn.ondblclick=()=>{
              selectedPath=item.path;
              confirmSelection();
            };
          }
          listBox.append(rowBtn);
        }
        updateFooter();
      }

      async function loadDir(requestedPath=''){
        const mySeq=++seq;
        activeCtrl?.abort();
        activeCtrl=new AbortController();
        setStatus(tr('正在读取目录…','Loading folder…'));
        upBtn.disabled=true;
        try{
          const payload={backend,mode,path:requestedPath,current_path:currentPath||lastDir(),show_all:showAll};
          const response=await fetch('/api/launcher/browse-fs',{
            method:'POST',
            headers:{'Content-Type':'application/json','X-KVMem-Token':info.token},
            body:JSON.stringify(payload),
            signal:AbortSignal.any([activeCtrl.signal,AbortSignal.timeout(15000)]),
          });
          const data=await response.json();
          if(!response.ok)throw Error(data.error||'HTTP '+response.status);
          if(mySeq!==seq||!el.isConnected)return;
          latest=data;
          selectedPath='';
          pathInput.value=data.path||'';
          upBtn.disabled=!data.parent;
          renderQuickPills(data);
          const countText=tr(`共 ${data.entries.length} 项`,`${data.entries.length} items`);
          const extText=data.extensions?.length?` · ${data.extensions.join(' / ')}`:'';
          const truncText=data.truncated?tr('（目录项过多，仅显示前 1500 项）',' (showing first 1500 items)'):'';
          setStatus(countText+extText+truncText,false);
          renderEntries();
        }catch(err){
          if(err?.name==='AbortError'&&mySeq!==seq)return;
          if(mySeq!==seq||!el.isConnected)return;
          upBtn.disabled=!latest?.parent;
          setStatus(err?.message||String(err),true);
          updateFooter();
        }
      }

      async function confirmSelection(){
        const chosen=mode==='folder'?(latest?.can_select_folder?latest.path:''):selectedPath;
        if(!chosen)return;
        if(mode==='folder')rememberDir(chosen);
        else if(latest?.path)rememberDir(latest.path);
        finish(chosen);
        if(onSelect)await onSelect(chosen);
      }

      closeBtn.onclick=()=>finish(null);
      cancelBtn.onclick=()=>finish(null);
      el.addEventListener('cancel',e=>{e.preventDefault();finish(null);});
      upBtn.onclick=()=>{if(latest?.parent)loadDir(latest.parent);};
      pathRow.onsubmit=e=>{e.preventDefault();const v=pathInput.value.trim();if(v)loadDir(v);};
      filterInput.oninput=()=>renderEntries();
      if(showAllBox){
        showAllBox.onchange=()=>{showAll=showAllBox.checked;loadDir(latest?.path||'');};
      }
      confirmBtn.onclick=()=>confirmSelection();

      el.showModal();
      loadDir('');
    });
  }

  function hasFileBrowser(){
    return Number(info.file_browser_version||0)>=1;
  }

  function hasPickerButton(){
    return hasFileBrowser()||info.native_picker!==false;
  }

  async function pickLocalPath({mode,backend,currentPath,legacyEndpoint,legacyBackend,titleZh,titleEn,onSelect}){
    if(hasFileBrowser()){
      return openFileBrowser({mode,backend,currentPath,titleZh,titleEn,onSelect});
    }
    const result=await api(legacyEndpoint,{backend:legacyBackend||backend,current_path:currentPath||''},315000);
    if(result.path&&onSelect)await onSelect(result.path);
    return result.path||null;
  }

  function credentialField(parent,p){
    const input=field(parent,{ApiKey:launchKeys[p.Backend]||''},'ApiKey','API 访问密钥（可选）','API access key (optional)','password',null,['仅在当前页面保留，不写入草稿或模板；刷新后如需重启服务，请重新填写。监控自动连接当前服务；外部聊天客户端需填写此密钥。','Kept only on this page, excluded from drafts and templates. Re-enter after refreshing to restart. Monitoring connects automatically; external chat clients need this key.']);
    input.closest('label').classList.add('l-wide');input.dataset.secret='true';input.autocomplete='off';input.spellcheck=false;input.maxLength=512;input.pattern='[A-Za-z0-9._~+\\x2f\\x2d]+=*';
    input.addEventListener('input',()=>{launchKeys[p.Backend]=input.value;});
    const row=inputActions(input),show=make('button',{type:'button',class:'s-button','aria-pressed':'false'},tr('显示','Show')),generate=make('button',{type:'button',class:'s-button','data-generate-key':''},tr('生成','Generate'));
    show.onclick=()=>{const visible=input.type==='password';input.type=visible?'text':'password';show.setAttribute('aria-pressed',String(visible));show.textContent=visible?tr('隐藏','Hide'):tr('显示','Show');};
    generate.onclick=()=>{const bytes=crypto.getRandomValues(new Uint8Array(32));input.value=Array.from(bytes,x=>x.toString(16).padStart(2,'0')).join('');input.dispatchEvent(new Event('input',{bubbles:true}));};
    row.append(show,generate);
  }

  function templateFileField(parent,p){
    const advanced=make('details',{class:'l-advanced l-wide'});advanced.append(make('summary',{},tr('高级 · 自定义聊天模板','Advanced · Custom chat template')));const grid=make('div',{class:'l-fields l-template-fields'});advanced.append(grid);parent.append(advanced);
    const input=field(grid,p,'ChatTemplateFile','模板文件（可选）','Template file (optional)','text',null,['可选择 Jinja 文件覆盖内置聊天模板。','Select a Jinja file to override the built-in chat template.']);input.closest('label').classList.add('l-wide');
    input.placeholder=tr('使用内置聊天模板','Use built-in chat template');
    const row=inputActions(input),browse=make('button',{type:'button',class:'s-button','data-browse-template':''},tr('选择…','Choose…')),reset=make('button',{type:'button',class:'s-button','data-reset-template':''},tr('使用内置模板','Use built-in template'));
    browse.onclick=async()=>{
      if(pickingModel||busy||configurationLocked())return;
      pickingModel=true;browse.disabled=true;
      const original=input.value;
      try{
        await pickLocalPath({
          mode:'template',backend:p.Backend,currentPath:original||p.Model||'',
          legacyEndpoint:'browse-template',
          titleZh:'选择聊天模板文件',titleEn:'Select chat template file',
          onSelect:chosen=>{
            if(!configurationLocked()&&input.isConnected&&input.value===original){
              input.value=chosen;input.title=chosen;
              input.dispatchEvent(new Event('input',{bubbles:true}));
              input.dispatchEvent(new Event('change',{bubbles:true}));
            }else message(tr('选择期间配置已改变，保留当前路径。','Configuration changed while choosing; the current path was kept.'));
          },
        });
      }catch(error){showError(error);}
      finally{pickingModel=false;browse.disabled=configurationLocked();}
    };
    reset.onclick=()=>{input.value='';input.dispatchEvent(new Event('input',{bubbles:true}));};row.append(browse,reset);
    if(!hasPickerButton())browse.hidden=true;
  }

  function svgIcon(width,height,viewBox,paths,extra={}){
    const ns='http://www.w3.org/2000/svg';
    const svg=document.createElementNS(ns,'svg');
    for(const [k,v] of [['width',String(width)],['height',String(height)],['viewBox',viewBox],['fill','none'],['aria-hidden','true'],['focusable','false'],...Object.entries(extra)])svg.setAttribute(k,v);
    for(const d of paths){
      const p=document.createElementNS(ns,'path');
      p.setAttribute('d',d);p.setAttribute('stroke','currentColor');p.setAttribute('stroke-width','1.4');p.setAttribute('stroke-linecap','round');p.setAttribute('stroke-linejoin','round');
      svg.append(p);
    }
    return svg;
  }

  function modelPicker(parent, p) {
    const box = make('div', {class:'l-field l-model-picker'});
    const label = make('label', {for:'launch-model'}, tr('模型文件','Model file'));
    const row = make('div', {class:'l-model-row'});
    const input = make('input', {id:'launch-model', type:'text', 'data-param':'Model', required:'',
      placeholder:tr('点击选择模型，也可粘贴文件路径','Choose a model, or paste a file path')});
    input.value = p.Model || '';
    input.title = input.value;
    input.addEventListener('input',()=>{input.title=input.value;clearStaleModelAssets(input.value);});
    input.addEventListener('change',()=>{input.title=input.value;clearStaleModelAssets(input.value);});
    const browse = make('button', {type:'button', class:'s-button', 'data-browse-model':''}, tr('选择模型…','Choose model…'));
    browse.disabled = pickingModel;
    if(!hasPickerButton()){browse.hidden=true;input.placeholder=tr('输入此 Linux 主机上的模型完整路径','Enter the full model path on this Linux host');}
    row.append(input, browse);box.append(label, row);
    const recent = make('div', {class:'l-recent-models', 'data-recent-model':''});
    const recentTrigger = make('button', {type:'button', class:'l-recent-trigger', 'data-recent-toggle':'', 'aria-haspopup':'listbox', 'aria-expanded':'false'});
    const recentTriggerLabel = make('span', {class:'l-recent-trigger-label', 'data-recent-label':''});
    const recentChevron = svgIcon(12,12,'0 0 12 12',['M3 4.5L6 7.5L9 4.5'],{class:'l-recent-chevron'});
    recentTrigger.append(recentTriggerLabel, recentChevron);
    const recentMenu = make('div', {class:'l-recent-menu', 'data-recent-list':'', role:'listbox', 'aria-label':tr('最近选择的模型','Recently selected models'), hidden:''});
    recent.append(recentTrigger, recentMenu);
    function refreshRecent(keepOpen=false) {
      const items = recentModels(p.Backend);
      recentTriggerLabel.textContent = tr(`最近选择（${items.length}）`,`Recent models (${items.length})`);
      recentMenu.setAttribute('aria-label', tr('最近选择的模型','Recently selected models'));
      recent.hidden = !items.length;
      recentMenu.replaceChildren();
      if (!items.length) {
        if (openRecent?.wrap === recent) closeRecent();
        return;
      }
      for (const path of items) {
        const itemLabel = recentModelLabel(path, items);
        const isCurrent = input.value === path;
        const itemRow = make('div', {class:'l-recent-item', 'data-recent-item':''});
        const pick = make('button', {
          type:'button',
          class:'l-recent-pick'+(isCurrent?' is-current':''),
          'data-recent-pick':'',
          'data-value':path,
          role:'option',
          'aria-selected':String(isCurrent),
          title:path
        }, itemLabel);
        pick.onclick = () => {
          if (configurationLocked()) return;
          closeRecent();
          if (input.value !== path) {
            input.value = path;
            input.title = path;
            input.dispatchEvent(new Event('input', {bubbles:true}));
          }
          input.focus();
        };
        const del = make('button', {
          type:'button',
          class:'l-recent-delete',
          'data-recent-delete':'',
          'data-value':path,
          title:tr('从最近选择中移除','Remove from recent models'),
          'aria-label':tr(`从最近选择中移除：${itemLabel}`,`Remove from recent models: ${itemLabel}`)
        });
        del.append(svgIcon(14,14,'0 0 16 16',['M2.5 4.25h11','M6 2.5h4','M4.25 4.25l.6 8.5a1 1 0 0 0 1 .95h4.3a1 1 0 0 0 1-.95l.6-8.5','M6.75 6.75v4.5','M9.25 6.75v4.5']));
        del.onclick = event => {
          event.preventDefault();
          event.stopPropagation();
          if (configurationLocked()) return;
          const idx = items.indexOf(path);
          forgetRecentModel(p.Backend, path);
          refreshRecent(true);
          const remaining = recentMenu.querySelectorAll('[data-recent-delete]');
          if (!remaining.length) {
            closeRecent();
            input.focus();
          } else {
            remaining[Math.min(idx, remaining.length - 1)].focus();
          }
          message(tr('已从最近选择中移除（未删除本地文件）。','Removed from recent models (local file unchanged).'));
        };
        itemRow.append(pick, del);
        recentMenu.append(itemRow);
      }
      if (!keepOpen && openRecent?.wrap === recent) closeRecent();
    }
    function openRecentMenu(focusFirst=false) {
      if (configurationLocked() || recentTrigger.disabled) return;
      closeHelp();
      closeRecent();
      refreshRecent(true);
      if (recent.hidden) return;
      recentMenu.hidden = false;
      recentTrigger.setAttribute('aria-expanded', 'true');
      recent.classList.add('is-open');
      openRecent = {wrap:recent, trigger:recentTrigger, menu:recentMenu};
      if (focusFirst) recentMenu.querySelector('[data-recent-pick]')?.focus();
    }
    recentTrigger.onclick = () => {
      if (openRecent?.wrap === recent) closeRecent();
      else openRecentMenu();
    };
    recentTrigger.onkeydown = event => {
      if (event.key === 'ArrowDown') { event.preventDefault(); openRecentMenu(true); }
    };
    recentMenu.onkeydown = event => {
      if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
      const picks = [...recentMenu.querySelectorAll('[data-recent-pick]')];
      if (!picks.length) return;
      const curRow = event.target.closest('[data-recent-item]');
      const idx = curRow ? [...recentMenu.children].indexOf(curRow) : -1;
      const next = event.key === 'ArrowDown' ? (idx + 1) % picks.length : (idx - 1 + picks.length) % picks.length;
      event.preventDefault();
      picks[next].focus();
    };
    refreshRecent();
    activeRefreshRecent=()=>input.isConnected&&refreshRecent();
    box.append(recent);
    const scan = make('button',{type:'button',class:'s-button l-scan-trigger','data-scan-models':''},tr('查找模型…','Find models…'));
    const modelTools=make('div',{class:'l-model-tools'});
    modelTools.append(make('small',{},(modelFormat(p.Backend))+tr(' · 本机文件',' · Local file')),scan);
    const dialog = make('dialog',{class:'l-model-dialog','aria-labelledby':'model-scan-title'});
    const head = make('div',{class:'l-heading'});
    const close = make('button',{type:'button',class:'s-button'},tr('关闭','Close'));
    head.append(make('h2',{id:'model-scan-title',class:'s-title'},tr('查找模型','Find models')+' · '+(modelFormat(p.Backend))),close);
    const folderLabel=make('label',{class:'l-field'},tr('模型所在文件夹','Model folder'));
    const directory=make('input',{type:'text','data-scan-directory':'',placeholder:tr('粘贴文件夹路径，或点击浏览文件夹','Paste a folder path, or browse for a folder')});
    folderLabel.append(directory);
    const folderActions=make('div',{class:'l-actions l-scan-actions'});
    const other=make('button',{type:'button',class:'s-button','data-scan-folder':''},tr('浏览文件夹…','Browse folder…'));
    const submit=make('button',{type:'button',class:'s-button l-primary','data-scan-submit':''},tr('扫描此目录并记住','Scan and remember folder'));
    const rescan=make('button',{type:'button',class:'s-button','data-scan-all':'','aria-describedby':'model-scan-locations-help'},tr('扫描常用位置','Scan known locations'));
    folderActions.append(other,submit,rescan);
    if(!hasPickerButton()){other.hidden=true;directory.placeholder=tr('输入此 Linux 主机上的文件夹路径','Enter a folder path on this Linux host');}
    const locationHelp=make('p',{id:'model-scan-locations-help',class:'l-muted l-scan-help'},tr('常用位置：已记住的模型目录、当前模型所在文件夹、程序所在文件夹，以及附近名为 models 或 model 的文件夹。不会扫描整个硬盘；其他位置请在上方选择或粘贴目录。本次具体位置见“扫描范围”。','Known locations include remembered model folders, the current model’s folder, the program folders, and nearby folders named models or model. This does not scan entire drives. For other locations, choose or paste a folder above. Expand Search locations to see the actual folders searched.'));
    const savedRow=make('div',{class:'l-scan-saved-row'});
    const saved=make('select',{'data-scan-saved':'','aria-label':tr('已记住的模型目录','Remembered model folders')});
    const forget=make('button',{type:'button',class:'s-button','data-scan-forget':'',disabled:'',title:tr('只移除目录记录，不删除模型文件','Remove the folder record; keep all model files')},tr('移除目录记录','Forget folder'));
    savedRow.append(saved,forget);
    const folderError=make('p',{class:'l-error',role:'alert','data-scan-folder-error':'',hidden:''});
    const progress = make('p',{class:'l-muted','aria-live':'polite','data-scan-status':''});
    const scope = make('details',{class:'l-scan-scope'});scope.append(make('summary',{},tr('扫描范围','Search locations')));
    const paths = make('div',{class:'l-muted'});scope.append(paths);
    const filter=make('input',{type:'search','data-scan-filter':'','aria-label':tr('筛选模型','Filter models'),placeholder:tr('按模型名称或路径筛选结果','Filter results by name or path')});
    const formatHint=make('p',{class:'l-muted','data-scan-format-hint':'',hidden:''});
    const results = make('div',{class:'l-scan-results','data-scan-results':''});
    dialog.append(head,folderLabel,folderActions,locationHelp,savedRow,folderError,
      make('p',{class:'l-muted'},tr('扫描指定目录后会记住位置，下次可直接选择。模型文件保留在本机。','Scanned folders are remembered for next time. Model files stay on this computer.')),
      progress,scope,filter,formatHint,results,make('p',{class:'l-muted'},tr('选择结果只填入启动配置。文件名和大小不能证明模型兼容，启动时还会检查。','Selecting a result only fills the launch settings. File names and sizes do not prove compatibility; startup checks still apply.')));
    box.append(modelTools,dialog);
    close.onclick=()=>dialog.close();
    let scanning=false, scanTask=null, scanGeneration=0, latest=null;
    function folderMessage(text='',error=true){folderError.textContent=text;folderError.hidden=!text;folderError.classList.toggle('l-error',error);folderError.classList.toggle('l-muted',!error);folderError.setAttribute('role',error?'alert':'status');}
    async function refreshLocations(selected='',generation=scanGeneration){
      const data=await api('model-directories');
      if(!dialog.isConnected||!dialog.open||generation!==scanGeneration)return;
      saved.replaceChildren(make('option',{value:''},tr('已记住的目录（选择后扫描）','Remembered folders (select to scan)')));
      for(const item of data.directories||[])saved.append(make('option',{value:item.path},item.path+(item.available?'':tr(' · 当前不可访问',' · Unavailable'))));
      saved.value=selected;forget.disabled=!saved.value;
    }
    function showLocations(result){
      paths.replaceChildren();
      const labels={scanned:['已扫描','Scanned'],covered:['已包含','Included'],partial:['部分扫描','Partly scanned'],unavailable:['不存在或无法访问','Missing or inaccessible'],pending:['尚未扫描','Not scanned']};
      for(const item of result.locations||result.roots.map(path=>({path,status:'scanned'}))){
        const row=make('div',{class:'l-scan-location'});
        row.append(make('span',{},item.path),make('small',{},tr(...(labels[item.status]||labels.pending))));paths.append(row);
      }
      if(!paths.childElementCount)paths.textContent=tr('尚未找到常用模型目录，请在上方选择模型文件夹。','No known model folder was found. Choose a model folder above.');
      scope.open=!result.models.length||result.limited||!!result.skipped;
    }
    function renderResults(){
      if(!latest)return;
      const query=filter.value.trim().toLocaleLowerCase(),models=latest.models.filter(model=>(model.name+' '+model.path).toLocaleLowerCase().includes(query));
      results.replaceChildren();
      progress.textContent=query?tr(`显示 ${models.length} / ${latest.models.length} 个候选模型`,`Showing ${models.length} of ${latest.models.length} candidate models`):tr(`找到 ${latest.models.length} 个候选模型`,`Found ${latest.models.length} candidate models`);
      const reasons={time:['扫描时间已达上限','Time limit reached'],entries:['检查的文件数量已达上限','Entry limit reached'],results:['候选数量已达上限','Result limit reached'],depth:['部分目录层级较深','Some folders are too deeply nested']};
      if(latest.limited)progress.textContent+=tr(' · 仅显示部分结果：',' · Partial results: ')+(latest.limit_reasons?.length?latest.limit_reasons.map(key=>tr(...(reasons[key]||['已达扫描限制','Scan limit reached']))).join('；'):tr('已达扫描限制','Scan limit reached'))+tr('，可选择更具体的文件夹。','; choose a more specific folder.');
      if(latest.skipped)progress.textContent+=tr(' · 部分文件或目录无法读取。',' · Some files or folders could not be read.');
      if(!models.length)results.append(make('p',{class:'l-scan-empty'},query?tr('没有符合筛选条件的模型。','No models match this filter.'):tr(`扫描范围内未找到 ${modelFormat(p.Backend)} 模型。请在上方添加实际存放模型的文件夹，或直接使用“选择模型”。`,`No ${modelFormat(p.Backend)} models were found in these locations. Add the folder containing your models above, or use Choose model.`)));
      for(const model of models){
        const pick=make('button',{type:'button',class:'l-model-candidate','data-model-candidate':model.path});
        const empty=model.bytes===0||model.warnings?.includes('empty');
        pick.disabled=!!empty;
        const unit=model.bytes>=1024**3?['GiB',1024**3]:model.bytes>=1024**2?['MiB',1024**2]:model.bytes>=1024?['KiB',1024]:['B',1];
        pick.append(make('span',{},model.name),make('small',{},`${(model.bytes/unit[1]).toLocaleString(window.monitorI18n.language,{maximumFractionDigits:2})} ${unit[0]} · ${model.format}`),make('small',{class:'l-candidate-path'},model.path));
        if(empty)pick.append(make('small',{class:'l-error'},tr('文件为空，可能尚未下载完成。','This file is empty; its download may be incomplete.')));
        pick.onclick=()=>{if(!input.isConnected||!dialog.open)return;input.value=model.path;rememberModel(p.Backend,model.path);refreshRecent();input.dispatchEvent(new Event('input',{bubbles:true}));dialog.close();input.focus();message(tr('已选用候选模型；下次启动生效。','Candidate selected; applies on next launch.'));};
        results.append(pick);
      }
      const different=p.Backend==='ninfer'?'gguf':'ninfer',count=latest.other_formats?.[different]||0;
      formatHint.hidden=!count;formatHint.textContent=count?tr(`扫描范围还发现 ${count} 个 .${different} 文件；当前后端需要 ${modelFormat(p.Backend)} 模型。`,`The scanned locations also contain ${count} .${different} files; this backend needs ${modelFormat(p.Backend)} models.`):'';
    }
    dialog.addEventListener('close',()=>{scanGeneration++;scanTask?.abort();scanning=false;});
    filter.oninput=renderResults;
    async function runScan(searchDirectory='') {
      if(scanning||!dialog.open)return;
      const generation=++scanGeneration,controller=new AbortController();scanTask=controller;
      const timer=setTimeout(()=>controller.abort(),12000);
      scanning=true;other.disabled=true;submit.disabled=true;rescan.disabled=true;saved.disabled=true;forget.disabled=true;filter.disabled=true;results.replaceChildren();formatHint.hidden=true;folderMessage();
      progress.textContent=tr('正在扫描模型目录…','Scanning model folders…');paths.textContent=tr('正在确定扫描范围…','Determining search locations…');
      try {
        const response=await fetch('/api/launcher/scan-models',{method:'POST',headers:{'Content-Type':'application/json','X-KVMem-Token':info.token},body:JSON.stringify({backend:p.Backend,current_path:input.value,worker_path:root.querySelector('[data-param=Worker]')?.value||'',...(searchDirectory?{directory:searchDirectory}:{})}),signal:controller.signal});
        const result=await response.json();if(!response.ok)throw Error(result.error||'HTTP '+response.status);
        if(generation!==scanGeneration||!dialog.open||!input.isConnected)return;
        latest=result;showLocations(result);
        if(searchDirectory&&result.roots[0])directory.value=result.roots[0];
        try{await refreshLocations(searchDirectory?directory.value:'',generation);}catch(error){if(generation===scanGeneration&&dialog.open)folderMessage(error.message);}
        if(generation===scanGeneration&&dialog.open&&input.isConnected)renderResults();
      }catch(error){if(generation===scanGeneration&&dialog.open){latest=null;progress.textContent=tr('本次扫描未完成，可以修改目录后重试。','This scan did not complete. Adjust the folder and try again.');folderMessage(error.name==='AbortError'?tr('扫描超时，请选择更具体的模型文件夹，或直接选择模型文件。','The scan timed out. Choose a more specific folder or select the model file directly.'):error.message);}}
      finally{clearTimeout(timer);if(generation===scanGeneration){scanning=false;other.disabled=false;submit.disabled=false;rescan.disabled=false;saved.disabled=false;forget.disabled=!saved.value;filter.disabled=false;scanTask=null;}}
    }
    scan.onclick=()=>{if(busy)return;if(info.model_library_version!==1){showError(Error(tr('模型查找功能已更新，请先关闭原启动窗口并重新启动控制台，然后刷新页面。','Model discovery has been updated. Close the original startup window, restart the console, then refresh this page.')));return;}dialog.showModal();other.disabled=false;submit.disabled=false;rescan.disabled=false;filter.disabled=false;filter.value='';runScan();};
    submit.onclick=()=>{const value=directory.value.trim();if(!value){folderMessage(tr('请先填写模型文件夹路径，或点击“浏览文件夹”。','Enter a model folder path or click Browse folder first.'));directory.focus();return;}filter.value='';runScan(value);};
    directory.onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();submit.click();}};
    rescan.onclick=()=>{directory.value='';filter.value='';runScan();};
    saved.onchange=()=>{forget.disabled=!saved.value;if(saved.value){directory.value=saved.value;filter.value='';runScan(saved.value);}};
    forget.onclick=async()=>{if(!saved.value||scanning)return;try{await api('model-directories',{action:'remove',path:saved.value});directory.value='';await refreshLocations();runScan();}catch(error){folderMessage(error.message);}};
    other.onclick=async()=>{
      if(pickingModel||scanning)return;
      pickingModel=true;other.disabled=true;
      try {
        if(!hasFileBrowser())folderMessage(tr('请在系统窗口中选择模型文件夹；也可取消后直接粘贴路径。','Choose the model folder in the system dialog, or cancel and paste its path.'),false);
        const chosen=await pickLocalPath({
          mode:'folder',backend:p.Backend,currentPath:directory.value||input.value,
          legacyEndpoint:'browse-model-folder',
          titleZh:'选择模型文件夹',titleEn:'Select model folder',
        });
        if(!dialog.open||!input.isConnected)return;
        if(chosen){directory.value=chosen;filter.value='';await runScan(chosen);}
        else folderMessage(tr('已取消选择，当前扫描结果保持不变。','Folder selection cancelled; current results are unchanged.'),false);
      }catch(error){if(dialog.open)folderMessage(error.message);}
      finally{pickingModel=false;other.disabled=false;}
    };
    browse.onclick = async () => {
      if(pickingModel || busy || configurationLocked()) return;
      pickingModel = true; browse.disabled = true;
      const original = input.value;
      if(!hasFileBrowser()){
        browse.textContent = tr('等待选择…','Waiting…');
        message(tr('请在系统文件选择窗口中选择模型。','Choose a model in the system file picker.'));
      }
      try {
        const chosen=await pickLocalPath({
          mode:'model',backend:p.Backend,currentPath:original,
          legacyEndpoint:'browse-model',
          titleZh:'选择模型文件',titleEn:'Select model file',
          onSelect:path=>{
            rememberModel(p.Backend,path);
            if(!configurationLocked() && input.isConnected && input.value === original){
              input.value=path;input.title=path;
              input.dispatchEvent(new Event('input',{bubbles:true}));
              refreshRecent();
              message(tr('已选择模型；下次启动生效。','Model selected; applies on next launch.'));
            }else{
              activeRefreshRecent?.();
              if(configurationLocked())applyConfigurationLock();
              message(tr('已加入该引擎的最近选择列表。','Added to the recent models for that backend.'));
            }
          },
        });
        if(!chosen)message(tr('已取消，原模型保持不变。','Cancelled; the original model is unchanged.'));
      } catch(error) {message(error.message,true);}
      finally {
        pickingModel=false;
        root.querySelectorAll('[data-browse-model]').forEach(button=>{
          if(lockedControls.has(button))lockedControls.set(button,false);
          button.disabled=configurationLocked();
          button.textContent=tr('选择模型…','Choose model…');
        });
      }
    };
    parent.append(box);
  }
  function applyPreset(preset) {
    if (busy || !info.backends.includes(preset.parameters.Backend)) return;
    try {
      const before = captureDraft().parameters;
      presetUndo = {draft: captureDraft(), selected: selectedPreset, tab: activeTab};
      perBackend[before.Backend] = captureDraft();
      const assets = perBackend[preset.parameters.Backend]?.parameters || {};
      const next = {...defaults, ...structuredClone(preset.parameters)};
      if(before.Backend==='polystrata'&&next.Backend==='polystrata'){
        // Speed and Quality change launch settings, independently of retrieval.
        for(const [key,value] of Object.entries(before)){
          if(key==='RecallStrategy'||key.startsWith('Layerwise')||key.startsWith('Pin'))next[key]=value;
        }
      }
      for (const key of ['Model','Worker','ChatTemplateFile','Mmproj','Lora','VisionWorker','Tokenizer','PolystrataSource','RocmPath','Python','DraftModel','DmtpDir','DiskPath']) {
        if (key === 'DraftModel' && (preset.id === 'polystrata-default' || preset.id === 'polystrata-quality' || preset.id === 'polystrata-skydive' || preset.id === 'llamacpp-default' || preset.id === 'llamacpp-glimmer-1m')) continue;
        if (key === 'DmtpDir' && preset.parameters.SpeculativeMode !== 'dmtp') continue;
        if (assets[key]) next[key] = assets[key];
      }
      if (assets.Lora && Object.hasOwn(assets,'LoraScale')) next.LoraScale = assets.LoraScale;
      next.Port = before.Port ?? defaults.Port;
      next.ListenHost = before.ListenHost ?? defaults.ListenHost;
      next.Gpu = before.Gpu || '';
      next.StageLayers=before.Backend===next.Backend?before.StageLayers||[]:[];next.TensorParallel=before.Backend===next.Backend?!!before.TensorParallel:false;next.TensorSplit=before.Backend===next.Backend?before.TensorSplit||[]:[];
      selectedPreset = preset.id;
      polyAdaptedModel = '';
      polyAutoSpecMode = '';
      polyAutoDraftModel = '';
      polySpecManuallySet = false;
      polyAutoVision = false;
      polyVisionManuallySet = false;
      polyModelSwitched = false;
      llamaAdaptedModel = '';
      llamaAutoSpecMode = '';
      llamaAutoDraftModel = '';
      llamaVisionManuallySet = false;
      llamaSpecManuallySet = false;
      effortManuallySet = false;
      effortApplyDefault = true;
      activeTab = 0;
      const normalized = preferBundledWorker({version: 2, parameters: next, raw: {}}).parameters;
      render(normalized);
      scheduleSave();
      if(preset.id==='polystrata-skydive'&&!normalized.Mmproj){
        const assetsBox=root.querySelector('[data-vision-assets]');
        if(assetsBox)assetsBox.open=true;
        message(tr(
          '已套用 Fly 语音桌面模板（8 会话保留 + CPU 视觉）。留空 mmproj 时将自动匹配模型同目录唯一的 mmproj GGUF；如未配套或需手动指定，请前往「模板与图像 → 图像配套文件」选择，或关闭视觉先以纯文本启动。',
          'Applied Fly Voice Desktop preset (8 retained sessions + CPU vision). An adjacent unique mmproj GGUF will be auto-detected; otherwise pick Mmproj under Templates & vision > Vision assets, or disable Vision for text-only startup.'
        ));
      }else{
        message(tr('模板已填入编辑区，尚未启动。可以撤销本次套用。','Template applied to the draft; no service started. You can undo this change.'));
      }
      root.querySelector(`[data-preset="${preset.id}"]`).focus();
    } catch (error) { message(error.message, true); }
  }
  function confirmSharedTemplate(item,deleting=false){
    if(configurationLocked()||busy||info.shared_templates!==true)return;
    const title=deleting?tr('删除共享模板','Delete shared template'):tr('保存到控制台','Save to console');
    const el=dialog(title,'shared-template'),form=make('form');
    const name=make('input',{required:'',maxlength:'80','data-share-name':''});
    if(deleting){
      form.append(make('p',{},tr('删除共享模板“'+item.name+'”？所有访问者都将无法再使用这份共享副本。浏览器中的个人模板不受影响。',
        'Delete “'+item.name+'” for everyone using this console? Personal browser copies will be kept.')));
    }else{
      const label=make('label',{class:'l-field'},tr('共享模板名称','Shared template name'));
      name.value=item.name;label.append(name);
      form.append(label,make('p',{},tr(
        '所有能访问此控制台的人都可以查看和删除共享副本。模板包含说明、模型路径和启动参数，不含 API 密钥。请先检查是否包含其他敏感信息。',
        'Anyone with access to this console can view or delete this copy. It includes the description, model paths and launch settings. The API key is excluded. Check for other sensitive information before sharing.')));
    }
    const error=make('p',{class:'l-error',role:'alert'});
    const submit=make('button',{type:'submit',class:'s-button l-primary','data-share-confirm':''},title);
    form.append(error,submit);el.append(form);
    if(!deleting)name.focus();
    form.onsubmit=async event=>{
      event.preventDefault();
      if(configurationLocked()||busy||submit.disabled)return;
      submit.disabled=true;
      try{
        const data=deleting?{action:'delete',id:item.id}:
          {action:'save',name:name.value.trim(),description:item.description||'',draft:portableDraft(item.draft)};
        const result=await api('templates',data);
        if(!el.open)return;
        el.close();templateTab='shared';refreshTemplates(result.templates);
        message(deleting?tr('共享模板已删除。','Shared template deleted.'):tr('模板已保存到控制台。','Template saved to console.'));
      }catch(e){error.textContent=e.message;submit.disabled=false;}
    };
  }
  function savedTemplateButton(item,shared=false){
    const id=shared?'shared-'+item.id:item.id;
    const button=make('button',{type:'button',class:'l-preset','data-apply-template':id,'aria-pressed':String(selectedPreset===id)});
    button.append(make('span',{},item.name),make('small',{},item.description||names[item.draft.parameters.Backend]));
    if(shared)button.append(make('small',{},item.draft.parameters.Model));
    button.onclick=()=>{
      if(busy||configurationLocked())return;
      try{
        const draft=shared?portableDraft(item.draft):item.draft;
        presetUndo={draft:captureDraft(),selected:selectedPreset,tab:activeTab};selectedPreset=id;
        restoreDraft(structuredClone(draft));
        const hasExplicitSpec=Boolean(draft.parameters&&(typeof draft.parameters.SpeculativeMode==='string'||typeof draft.parameters.MtpEnabled==='boolean'||Number.isFinite(draft.parameters.MtpDrafts)));
        if(hasExplicitSpec){
          if(draft.parameters.Backend==='llamacpp'){llamaSpecManuallySet=true;llamaAutoSpecMode='';}
          else if(draft.parameters.Backend==='polystrata'){polySpecManuallySet=true;polyAutoSpecMode='';}
        }
        scheduleSave();
        message(tr('模板已填入编辑区，尚未启动。可以撤销本次套用。','Template applied to the draft; no service started. You can undo this change.'));
      }catch(e){showError(e);}
    };
    return button;
  }
  async function sharedTemplateList(list,templates){
    const refresh=make('button',{type:'button',class:'s-button','data-share-refresh':''},tr('刷新共享模板','Refresh shared templates'));
    refresh.onclick=()=>refreshTemplates();
    list.append(refresh);
    const pending=make('p',{class:'l-muted',role:'status'},tr('正在读取共享模板…','Loading shared templates…'));
    try{
      if(!templates){
        list.append(pending);
        templates=(await api('templates')).templates;
        // Refresh, language and backend changes replace the entire panel.
        if(!list.isConnected)return;
      }
      const backend=root.querySelector('[data-param=Backend]').value;
      const visible=templates.filter(item=>item.draft.parameters.Backend===backend);
      list.append(make('p',{class:'l-muted'},visible.length
        ?tr('仅套用可信模板。请先核对模型、程序路径和启动参数。','Only apply trusted templates. Check the model, worker paths and launch settings.')
        :tr('当前引擎暂无共享模板。打开“我的模板”，在“管理”中选择“保存到控制台”。','No shared templates for this backend. In My templates, choose Manage and then Save to console.')));
      for(const item of visible){
        const row=make('div',{class:'l-user-template','data-shared-template':item.id});
        const menu=make('details',{class:'l-template-menu'});
        const copy=make('button',{type:'button',class:'s-button','data-share-copy':''},tr('复制到我的模板','Copy to My templates'));
        copy.onclick=()=>{
          try{templateEditor('import',{name:item.name,description:item.description,draft:portableDraft(item.draft)});}
          catch(e){showError(e);}
        };
        const remove=make('button',{type:'button',class:'s-button','data-share-delete':''},tr('删除共享模板','Delete shared template'));
        remove.onclick=()=>confirmSharedTemplate(item,true);
        menu.append(make('summary',{},tr('管理','Manage')),copy,remove);
        row.append(savedTemplateButton(item,true),menu);list.append(row);
      }
    }catch(e){list.append(make('p',{class:'l-error',role:'alert'},e.message));}
    finally{
      pending.remove();
      if(list.isConnected&&configurationLocked())applyConfigurationLock();
    }
  }
  function presetPanel(side,sharedItems) {
    const panel = make('section', {class:'s-card l-presets'});
    const title=make('h2',{class:'s-title'},tr('启动模板','Launch templates'));panel.append(title);
    help(title,tr('启动模板','Launch templates'),tr('套用参数后再点击启动，模型路径按引擎保留。草稿与个人模板保存在当前浏览器，不包含 API 密钥；清除网站数据会删除这些设置。','Apply a recipe, then start. Model paths are retained per backend. Drafts and templates stay in this browser without API keys; clearing site data removes them.'));
    const list = make('div', {class:'l-preset-list'});
    const switcher=make('div',{class:'l-template-tabs'});
    const tabs=[['builtin','内置模板','Built-in'],['mine','我的模板','My templates']];
    if(info.shared_templates===true)tabs.push(['shared','共享模板','Shared']);
    for(const [id,zh,en] of tabs){const tab=make('button',{type:'button',class:'s-button','data-template-tab':id,'aria-pressed':String(templateTab===id)},tr(zh,en));tab.onclick=()=>{templateTab=id;refreshTemplates();};switcher.append(tab);}panel.append(switcher);
    for (const preset of templateTab==='builtin'?presets.filter(p=>p.parameters.Backend===root.querySelector('[data-param=Backend]').value):[]) {
      const available = info.backends.includes(preset.parameters.Backend);
      const button = make('button', {type:'button', class:'l-preset', 'data-preset':preset.id,
        'aria-pressed':String(selectedPreset === preset.id)});
      button.disabled = busy || !available;
      button.append(make('span', {}, tr(...preset.title)), make('small', {},
        available ? tr(...preset.note) : tr('当前后端目录未安装此引擎','Not installed in this backend checkout')));
      button.onclick = () => applyPreset(preset);
      list.append(button);
    }
    if(templateTab==='shared'&&info.shared_templates===true)sharedTemplateList(list,sharedItems);
    if(templateTab==='mine'){
      try{
        const picker=make('input',{type:'file',accept:'.json,application/json',hidden:'','data-template-file':''});
        const load=make('button',{type:'button',class:'s-button','data-template-import':''},tr('导入 JSON','Import JSON'));
        load.onclick=()=>picker.click();
        picker.onchange=()=>{const file=picker.files[0];picker.value='';importTemplate(file);};
        list.append(load,picker);
        const saved=readTemplates().filter(item=>item.draft.parameters.Backend===root.querySelector('[data-param=Backend]').value);
        if(!saved.length)list.append(make('p',{class:'l-muted'},tr('还没有个人模板。点击页面顶部“另存为模板”保存当前设置。','No templates yet. Use Save as template above to keep these settings.')));
        for(const item of saved){
          const wrapper=make('div',{class:'l-user-template','data-user-template':item.id}),button=savedTemplateButton(item);
          const menu=make('details',{class:'l-template-menu'});menu.append(make('summary',{},tr('管理','Manage')));
          for(const [mode,zh,en] of [['update','用当前设置更新','Update from current settings'],['rename','重命名','Rename'],['delete','删除','Delete']]){const action=make('button',{type:'button',class:'s-button','data-template-edit':mode},tr(zh,en));action.onclick=()=>templateEditor(mode,item);menu.append(action);}
          const download=make('button',{type:'button',class:'s-button','data-template-export':item.id},tr('导出 JSON','Export JSON'));
          download.onclick=()=>{try{exportTemplate(item);}catch(error){showError(error);}};
          menu.append(download);
          if(info.shared_templates===true){
            const share=make('button',{type:'button',class:'s-button','data-template-share':''},tr('保存到控制台','Save to console'));
            share.onclick=()=>confirmSharedTemplate(item);
            menu.append(share);
          }
          wrapper.append(button,menu);list.append(wrapper);
        }
      }catch(error){list.append(make('p',{class:'l-error'},error.message));}
    }
    panel.append(list);
    if (presetUndo) {
      const undo = make('button', {type:'button', class:'s-button l-secondary', 'data-preset-undo':''}, tr('撤销套用','Undo template'));
      undo.disabled = busy;
      undo.onclick = () => {
        if (busy) return;
        const previous = presetUndo;
        presetUndo = null; selectedPreset = previous.selected; activeTab = previous.tab;
        restoreDraft(previous.draft);scheduleSave();
        message(tr('已恢复套用模板前的配置。','Restored the configuration before applying the template.'));
        root.querySelector('[data-param=Backend]').focus();
      };
      panel.append(undo);
    }
    const log=side.querySelector('.l-log');if(log)side.insertBefore(panel,log);else side.append(panel);
  }
  const DISMISSED_UPDATE_KEY = 'kvmem-dismissed-update-v1';
  const ALLOWED_RELEASE_HOSTS = new Set(['github.com', 'kvmem.ai', 'www.kvmem.ai', 'updates.kvmem.ai']);
  let updatePollTimer = null;
  let pendingUpdateRequests = 0;
  function safeReleaseUrl(url) {
    if (typeof url !== 'string' || !url) return '';
    try {
      const parsed = new URL(url);
      if (parsed.protocol !== 'https:' || !ALLOWED_RELEASE_HOSTS.has(parsed.hostname.toLowerCase())) return '';
      if (parsed.hostname.toLowerCase() === 'github.com' && parsed.pathname !== '/kvmem/kvmem/releases' && !parsed.pathname.startsWith('/kvmem/kvmem/releases/')) return '';
      return parsed.href;
    } catch { return ''; }
  }
  function isDismissedUpdate(version) {
    try { return Boolean(version && localStorage.getItem(DISMISSED_UPDATE_KEY) === version); } catch { return false; }
  }
  function dismissUpdateVersion(version) {
    try { if (version) localStorage.setItem(DISMISSED_UPDATE_KEY, version); } catch {}
  }
  function syncAllUpdateViews(state) {
    if (!info) return;
    info.update_check = state;
    document.querySelectorAll('[data-update-card]').forEach(card => card._syncUpdate?.(state));
    const banner = root.querySelector('[data-update-banner]');
    if (banner) banner._syncUpdate?.(state);
  }
  async function requestUpdateStatus(path, data, timeout, attempts = 0) {
    clearTimeout(updatePollTimer);
    const previous = info.update_check;
    pendingUpdateRequests++;
    try {
      const updated = await api(path, data, timeout);
      if (data === undefined) {
        // Never overwrite a pending or completed user action with an older read.
        if (pendingUpdateRequests > 1 || info.update_check !== previous) return;
        // Avoid repeating unchanged announcements in the live regions.
        if (JSON.stringify(updated) === JSON.stringify(previous)) return;
      }
      syncAllUpdateViews(updated);
    } finally {
      pendingUpdateRequests--;
      if (!pendingUpdateRequests) scheduleUpdateRefresh(previous?.checking ? attempts + 1 : 0);
    }
  }
  function scheduleUpdateRefresh(attempts = 0) {
    const state = info?.update_check;
    if (!state?.supported || (!state.enabled && !state.checking)) return;
    // Read only the console's cached status. Back off after four quick reads.
    const idleDelay = 60_000;
    const delay = state.checking ? Math.min(idleDelay, 1200 * 2 ** Math.max(0, attempts - 3)) : idleDelay;
    updatePollTimer = setTimeout(() => {
      requestUpdateStatus('update-check', undefined, 5000, attempts).catch(() => {});
    }, delay);
  }
  function updateBanner() {
    const box = make('section', {class:'l-notice', 'data-update-banner':'', role:'status', hidden:'',
      style:'display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;border-color:var(--s-info);background:var(--s-info-tint)'});
    const textWrap = make('div', {style:'min-width:0;flex:1 1 240px'});
    const headline = make('strong', {style:'display:block;font-size:13px;color:var(--s-info-text)'});
    const noteEl = make('span', {class:'l-muted', style:'display:block;font-size:12px;margin-top:2px'});
    textWrap.append(headline, noteEl);
    const actions = make('div', {class:'l-actions', style:'gap:8px'});
    const link = make('a', {class:'s-button l-primary', target:'_blank', rel:'noopener noreferrer', style:'text-decoration:none'}, tr('前往下载 ↗','Download ↗'));
    const dismiss = make('button', {type:'button', class:'s-button'}, tr('暂不提示','Dismiss'));
    actions.append(link, dismiss);
    box.append(textWrap, actions);
    let currentLatest = '';
    dismiss.onclick = () => {
      dismissUpdateVersion(currentLatest);
      box.hidden = true;
      box.style.display = 'none';
    };
    box._syncUpdate = (state) => {
      const href = safeReleaseUrl(state?.release_url);
      const show = Boolean(state?.update_available && state?.latest_version && href && !isDismissedUpdate(state.latest_version));
      currentLatest = state?.latest_version || '';
      box.hidden = !show;
      box.style.display = show ? 'flex' : 'none';
      if (!show) return;
      headline.textContent = tr(`发现 KVMem 新版本 v${state.latest_version}`, `KVMem v${state.latest_version} is available`);
      const summary = tr(state.notes_zh || state.notes_en || '', state.notes_en || state.notes_zh || '');
      noteEl.textContent = summary || tr(`当前版本：v${state.current_version || '—'} · 不会自动下载或安装`, `Current version: v${state.current_version || '—'} · Updates are never installed automatically`);
      link.href = href;
    };
    box._syncUpdate(info?.update_check);
    return box;
  }
  function createUpdateCard(scope) {
    const initial = info?.update_check;
    if (!initial || !initial.supported) return null;
    const isAbout = scope === 'about';
    const panel = make('section', {class: isAbout ? 's-card s-cache' : 's-card l-updates', 'data-update-card':scope});
    const title = make('h2', {class:'s-title'}, tr('检查更新','Update check'));
    panel.append(title);
    const helpText = tr(
      '手动或自动检查成功后，UTC+8 当天不再自动检查。自动检查失败时，控制台会等待一小时再自动重试。请求只包含版本号、安装包类型、系统、检查方式、首次标记和用于活跃统计的间隔天数（active_gap_days，无历史记录时为 new，其余为 0–31）。不上传设备标识、硬件信息、日期、时间戳、路径或对话内容。边缘节点剥离 IP。不会自动下载或安装更新。',
      'After a successful manual or automatic check, background checks pause until midnight UTC+8. Failed automatic checks can retry after an hour. Requests contain only version, package channel, OS, mode, first-run flags and the gap used to count activity (active_gap_days, new or 0–31). They exclude device IDs, hardware, dates, timestamps, paths and conversations. The edge strips IPs. Updates are never downloaded or installed automatically.');
    if (isAbout) {
      panel.append(make('p', {class:'s-small s-muted', style:'margin:6px 0 8px;line-height:1.55'}, helpText));
    } else {
      help(title, tr('检查更新','Update check'), helpText);
    }
    const versionEl = make('p', {class:'s-small s-muted', 'data-update-check-version':'', style:'margin:8px 0 6px;font-size:12px;line-height:1.5'});
    const alertBox = make('div', {'data-update-check-available':'', hidden:'',
      style:'margin:8px 0;padding:10px 12px;border:1px solid var(--s-info);border-radius:10px;background:var(--s-info-tint)'});
    const alertTitle = make('strong', {style:'display:block;font-size:13px;color:var(--s-info-text)'});
    const alertNote = make('p', {class:'s-small s-muted', style:'margin:4px 0 8px;font-size:12px;line-height:1.5'});
    const alertLink = make('a', {class: isAbout ? 's-button' : 's-button l-primary', target:'_blank', rel:'noopener noreferrer', style:'display:inline-flex;align-items:center;text-decoration:none'}, tr('前往下载 ↗','Download ↗'));
    alertBox.append(alertTitle, alertNote, alertLink);
    const label = make('label', {style:'display:flex;align-items:flex-start;gap:10px;cursor:pointer;font-size:13px;margin:10px 0 8px'});
    const toggle = make('input', {type:'checkbox', 'data-update-check-toggle':'', style:'flex:none;margin:2px 0 0;width:16px;height:16px;accent-color:var(--s-info)'});
    label.append(toggle, make('span', {}, tr('每天自动检查更新（UTC+8）','Check for updates daily (UTC+8)')));
    const actionRow = make('div', {style:'display:flex;align-items:center;justify-content:flex-start;gap:8px;flex-wrap:wrap;margin:6px 0'});
    const checkBtn = make('button', {type:'button', class:'s-button', 'data-update-check-now':''}, tr('立即检查','Check now'));
    actionRow.append(checkBtn);
    const statusEl = make('p', {class:'s-small s-muted', 'data-update-check-status':'', role:'status', style:'margin:6px 0 0;font-size:12px;line-height:1.55'});
    const metaEl = make('p', {class:'s-small s-muted', 'data-update-check-meta':'', style:'margin:6px 0 0;font-size:11px;line-height:1.5;overflow-wrap:anywhere'});
    const details = make('details', {class:'s-cache-details', style:'margin-top:8px'});
    const summary = make('summary', {style:'font-size:12px'}, tr('查看最近一次请求','Last request details'));
    const jsonPre = make('pre', {'data-update-check-json':'', style:'margin:6px 0 0;padding:8px 10px;border:1px solid var(--s-line);border-radius:8px;background:var(--s-soft);font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere'});
    details.append(summary, jsonPre);
    panel.append(versionEl, alertBox, label, actionRow, statusEl, metaEl, details);
    function sync(state) {
      if (!state) return;
      versionEl.textContent = tr(
        `当前版本：${state.current_version ? 'v' + state.current_version : '未知'} · 通道：${state.channel || '—'}`,
        `Current version: ${state.current_version ? 'v' + state.current_version : 'Unknown'} · Channel: ${state.channel || '—'}`);
      const href = safeReleaseUrl(state.release_url);
      const hasUpdate = Boolean(state.update_available && state.latest_version && href);
      alertBox.hidden = !hasUpdate;
      if (hasUpdate) {
        alertTitle.textContent = tr(`发现新版本 v${state.latest_version}`, `New version available: v${state.latest_version}`);
        const note = tr(state.notes_zh || state.notes_en || '', state.notes_en || state.notes_zh || '');
        alertNote.textContent = note;
        alertNote.hidden = !note;
        alertLink.href = href;
      }
      const locked = Boolean(state.do_not_track || ['env_enabled','env_disabled','invalid_endpoint'].includes(state.source));
      toggle.checked = locked ? Boolean(state.enabled) : Boolean(state.preference);
      toggle.disabled = locked;
      label.style.cursor = locked ? 'default' : 'pointer';
      checkBtn.disabled = Boolean(state.checking || state.source === 'invalid_endpoint' || !state.supported);
      checkBtn.textContent = state.checking ? tr('正在检查…','Checking…') : tr('立即检查','Check now');
      const policyNotes = {
        do_not_track: ['自动检查已由 DO_NOT_TRACK=1 关闭（仍可手动点击“立即检查”）。','Automatic checks disabled by DO_NOT_TRACK=1 (manual check remains available).'],
        env_disabled: ['自动检查已由环境变量（KVMEM_NO_UPDATE_CHECK=1 / KVMEM_UPDATE_CHECK=0）在本次会话关闭。','Automatic checks disabled for this session by environment variable.'],
        env_enabled: ['自动检查已由 KVMEM_UPDATE_CHECK=1 在本次会话开启。','Automatic checks enabled for this session by KVMEM_UPDATE_CHECK=1.'],
        invalid_endpoint: ['环境变量 KVMEM_UPDATE_CHECK_URL 无效，当前已停用。','Disabled because KVMEM_UPDATE_CHECK_URL is invalid.'],
        opt_out_file: ['自动检查已由本地 no_update_check 标记文件关闭。','Automatic checks disabled by local no_update_check marker file.'],
        preference_off: ['自动检查已关闭（跨版本保存；未开启时不发起后台请求）。','Automatic checks off (saved across releases; no background requests).'],
        preference_on: ['自动检查已开启，设置跨版本保存。','Automatic checks enabled. This setting applies across releases.'],
        default_on: ['默认开启，可随时关闭。','Enabled by default. You can turn it off anytime.'],
      };
      const parts = [];
      if (state.checking) {
        parts.push(tr('正在检查新版本…','Checking for updates…'));
      } else if (hasUpdate) {
        parts.push(tr(`可更新至 v${state.latest_version}。`,`Update available: v${state.latest_version}.`));
      } else if (state.last_check_ok === true && state.latest_version) {
        parts.push(tr(`当前已是最新版本（v${state.latest_version}）。`,`You are up to date (v${state.latest_version}).`));
      } else if (state.last_check_ok === false) {
        parts.push(tr('上次检查未连接到更新服务器（不影响离线使用）。','Last check could not reach the update server (offline use unaffected).'));
      }
      parts.push(tr(...(policyNotes[state.source] || policyNotes.default_on)));
      statusEl.textContent = parts.join(' ');
      metaEl.textContent = state.endpoint_host
        ? tr(`更新源：${state.endpoint_host} · 不上传设备标识或时间戳`,
             `Endpoint: ${state.endpoint_host} · No device IDs or timestamps sent`)
        : '';
      if (state.last_request) {
        jsonPre.textContent = JSON.stringify({
          checked_at: state.last_checked_at,
          mode: state.last_check_mode,
          ok: state.last_check_ok,
          error: state.last_error,
          request: state.last_request,
          latest_version: state.latest_version,
        }, null, 2);
      } else {
        jsonPre.textContent = tr('尚未发起更新检查请求。','No update check request has been sent yet.');
      }
    }
    panel._syncUpdate = sync;
    sync(initial);
    toggle.onchange = async () => {
      const desired = toggle.checked;
      toggle.disabled = true;
      try {
        await requestUpdateStatus('update-check', {enabled: desired});
      } catch (error) {
        toggle.checked = !desired;
        sync(info.update_check || initial);
        statusEl.textContent = error.message || String(error);
      }
    };
    checkBtn.onclick = async () => {
      checkBtn.disabled = true;
      checkBtn.textContent = tr('正在检查…','Checking…');
      try {
        await requestUpdateStatus('update-check/run', {}, 10000);
      } catch (error) {
        sync(info.update_check || initial);
        statusEl.textContent = error.message || String(error);
      }
    };
    return panel;
  }
  function updatePanel(side) {
    const card = createUpdateCard('sidebar');
    if (card) side.append(card);
  }
  function syncAboutUpdateCard() {
    const aboutView = document.querySelector('[data-view="about"]');
    if (!aboutView || !info?.update_check?.supported) return;
    aboutView.querySelector('[data-update-card="about"]')?.remove();
    const card = createUpdateCard('about');
    if (!card) return;
    const cards = aboutView.querySelectorAll(':scope > .s-card');
    if (cards.length) aboutView.insertBefore(card, cards[cards.length - 1]);
    else aboutView.append(card);
  }
  function render(p){
    p=migrateLegacyEmbedding(p);
    if(configLocked&&runningParameters)p=runningParameters;
    // Migrate old templates in memory; only canonical fields are submitted.
    const explicitFixed=p.DraftPolicy==='fixed';
    const resolvedSpecMode=p.SpeculativeMode??(p.DmtpDir?'dmtp':p.MtpEnabled===false?'none':Number(p.MtpDrafts)>0?'mtp':'none');
    p={...p,SpeculativeMode:resolvedSpecMode,
      DraftTokens:p.DraftTokens??p.MtpDrafts??(p.RecallStrategy==='layerwise'?undefined:resolvedSpecMode==='dmtp'?7:p.Backend==='polystrata'?3:4),DraftPolicy:p.DraftPolicy??(p.AdaptiveMtp?'adaptive':'fixed')};
    const legacyScoring=!p.QueryScorer&&('NoLrfu' in p||'LrfuLambda' in p||'LrfuTopFraction' in p);
    const scorer=p.QueryScorer||(legacyScoring&&(!p.NoLrfu||p.ScoreAggregation==='max'||'LrfuLambda' in p||'LrfuTopFraction' in p)?'meanq-cosine':'page-softmax');
    p={...p,QueryScorer:scorer,ScoreAggregation:p.ScoreAggregation??(scorer==='meanq-cosine'?'max':'mean'),
      GraphAlpha:p.GraphAlpha??(scorer==='meanq-cosine'?0:0.2),Lrfu:p.Lrfu??('NoLrfu' in p?!p.NoLrfu:scorer==='meanq-cosine'),
      QueryMaxTokens:p.QueryMaxTokens??(p.Backend==='ninfer'?0:512),QueryReplayMaxTokens:p.QueryReplayMaxTokens??(p.Backend==='ninfer'?0:2048)};
    let refreshGpuOrder=()=>{};
    const b=p.Backend,n=b==='ninfer',l=b==='llamacpp',poly=b==='polystrata',rad=b==='radiance';
    if(n)p.CheckpointExtraRecomputeTokens??=0;
    p.CacheMinTokens??=0;
    // Resolve the launcher's omitted values before rendering; keep explicit 0/false.
    const concreteDefaults={Prefill:rad?256:poly?1024:l?512:defaults.Prefill,ThinkingBudget:0,Concurrency:1,VisionTokens:1024,NgramDrafts:0,NgramMinMatch:12,
      DeviceProfile:'off',LogLevel:'info',QueryMaxTokens:n?0:512,ReplayMaxTokens:2048};
    for(const [key,value] of Object.entries(concreteDefaults))if(p[key]===undefined||p[key]===null||p[key]==='')p[key]=value;
    if(p.RetainedSessions===undefined||p.RetainedSessions===null||p.RetainedSessions==='')p.RetainedSessions=poly?Math.max(4,Number(p.Concurrency)+1):4;
    if(p.ReasoningEffort==='none'||(rad&&p.ReasoningEffort==='minimal')){
      p.ThinkingMode='off';delete p.ReasoningEffort;
    }else if(!p.ThinkingMode||(p.ThinkingMode==='default'&&(l||poly)))p.ThinkingMode=l?'off':'on';
    if(poly&&!p.ReasoningEffort)p.ReasoningEffort='medium';
    if(poly&&['mtp','dmtp','dflash2','guess'].includes(p.SpeculativeMode)&&
        !(p.RecallStrategy==='layerwise'&&p.SpeculativeMode==='mtp'&&explicitFixed))p.DraftPolicy='adaptive';
    if(poly&&p.BlockTokens===undefined)p.BlockTokens=32;
    if(poly&&p.VramReserveMiB===undefined)p.VramReserveMiB=256;
    if(rad&&p.VramReserveMiB===undefined)p.VramReserveMiB=1024;
    closeHelp();closeRecent();root.replaceChildren();
    lastModelPath=(p.Model||'').trim();
    activePolyDraftPaths=null;
    activeRefreshRecent=null;
    refreshGpuValidation=()=>{};
    const heading=make('div',{class:'l-heading l-page-heading'}),intro=make('div',{class:'l-intro'}),savedState=make('button',{type:'button',class:'l-save-state l-muted','data-draft-state':'','aria-live':'polite'});savedState.onclick=saveEditing;intro.append(make('h1',{},tr('启动配置','Launch configuration')),savedState);heading.append(intro);root.append(heading);
    const layout=make('div',{class:'l-layout'}),main=make('div',{class:'l-main'}),side=make('aside',{class:'l-side'});layout.append(main,side);root.append(layout);
    const form=make('form',{'aria-label':tr('启动配置','Launch configuration')});form.style.display='contents';main.append(form);form.addEventListener('submit',e=>e.preventDefault());
    const core=make('section',{class:'s-card l-essential'});core.append(make('h2',{class:'s-title'},tr('模型与资源','Model & resources')));const fields=make('div',{class:'l-fields l-core'});core.append(fields);form.append(core);
    const backend=field(fields,p,'Backend','推理引擎','Backend','text',Object.entries(names).filter(([v])=>info.backends.includes(v)||v===p.Backend).map(([v,t])=>[v,t]),['按 KVMem 当前支持范围区分：Dense 为稠密模型，MoE 为混合专家模型。PolyStrata 支持 Qwen4-35B-A3B、Qwen3.5 MoE（包括 Tiel）、Gemma 4 26B-A4B 和 Inkling 2 Mini。','Labels describe current KVMem support: Dense for dense models, MoE for mixture-of-experts models. PolyStrata supports Qwen4-35B-A3B, Qwen3.5 MoE (including Tiel), Gemma 4 26B-A4B and Inkling 2 Mini.']);Array.from(backend.options).forEach(o=>{o.disabled=!info.backends.includes(o.value);if(o.disabled)o.textContent+=' · '+tr('未安装','not installed');});
    modelPicker(fields,p);
    fields.append(make('section',{class:'l-model-health l-wide','data-model-health':'','aria-label':tr('模型体检','Model inspection')}));
    const gpu=field(fields,p,'Gpu','推理显卡','Inference GPUs','text',info.gpus.map(g=>[g.uuid,g.name+' · '+g.uuid.slice(-8)]),['选择要使用的显卡。勾选至少两张兼容显卡后，在“多卡设置”页签调整执行顺序与分配；切换引擎保留当前选择。','Choose the GPUs to use. Select at least two compatible GPUs, then adjust their order and allocation in Multi-GPU. Switching engines retains your selection.']);
    gpu.closest('label').classList.add('l-gpu-field');
    gpu.multiple=true;gpu.size=2;Array.from(gpu.options).forEach(o=>o.selected=(p.Gpu||'').split(',').includes(o.value));
    gpu.required=true;
    if(!info.gpus.length){gpu.replaceChildren(make('option',{value:''},tr('未检测到显卡','No GPU detected')));}
    if(info.gpus.length){
      const old=gpu.closest('label'),box=make('div',{class:old.className});
      box.append(...old.childNodes);old.replaceWith(box);
      gpu.hidden=true;gpu.required=false;gpu.setAttribute('aria-hidden','true');
      const choices=make('div',{class:'l-gpu-choices',role:'group','aria-label':tr('推理显卡','Inference GPUs')});
      const checks=[],options=new Map(Array.from(gpu.options).map(option=>[option.value,option]));
      let order=[...new Set((p.Gpu||'').split(',').filter(id=>options.has(id)))];
      const ordered=make('div',{class:'l-gpu-order','data-gpu-order':'','aria-label':tr('显卡执行顺序','GPU execution order')});
      const gpuLimit=make('p',{class:'l-muted l-gpu-limit','data-gpu-limit':'',hidden:''});
      function clearLayers(){
        let cleared=false;
        for(const key of ['StageLayers','TensorSplit']){const input=root.querySelector(`[data-param=${key}]`);if(input?.value.trim()){input.value='';cleared=true;}}
        if(cleared)message(tr('显卡选择已改变，原分配已清空，请重新设置。','GPU selection changed. Previous allocation cleared; configure it again.'));
      }
      for(const device of info.gpus){
        const option=Array.from(gpu.options).find(x=>x.value===device.uuid);
        const card=make('label',{class:'l-gpu-choice'}),check=make('input',{type:'checkbox','data-gpu-choice':device.uuid});
        check.checked=option.selected;
        const caption=make('span');caption.append(make('strong',{},device.name.replace(/^NVIDIA GeForce /,'')),make('small',{},'UUID · '+device.uuid.slice(-8)));
        card.append(check,caption);choices.append(card);checks.push(check);
        check.onchange=()=>{clearLayers();order=check.checked?[...order.filter(id=>id!==device.uuid),device.uuid]:order.filter(id=>id!==device.uuid);sync();gpu.dispatchEvent(new Event('input',{bubbles:true}));};
      }
      function drawOrder(){
        ordered.replaceChildren();ordered.hidden=order.length<2;
        if(order.length<2)return;
        ordered.append(make('span',{class:'l-muted'},tr('执行顺序 · 从前到后','Execution order · first to last')));
        const input=root.querySelector('[data-param=StageLayers]'),layers=(input?.value||'').split(',').map(x=>x.trim());
        const valid=layers.length===order.length&&layers.every(x=>/^[1-9]\d*$/.test(x));
        const tensor=root.querySelector('[data-param=TensorParallel]'),split=root.querySelector('[data-param=TensorSplit]');
        const heads=!!tensor?.checked&&tensor.dataset.backendSupported!=='false'&&gpuLimit.hidden,weights=(split?.value||'').split(',').map(x=>x.trim());
        const validWeights=weights.length===order.length&&weights.every(x=>x&&Number.isFinite(Number(x))&&Number(x)>0)&&Number.isFinite(weights.reduce((total,x)=>total+Number(x),0));
        order.forEach((id,i)=>{
          const device=info.gpus.find(g=>g.uuid===id),row=make('div',{class:'l-gpu-order-row','data-ordered-gpu':id,tabindex:'-1'});
          const allocation=rad?tr('张量并行','Tensor parallel'):heads?(validWeights?tr('权重 '+weights[i],'Weight '+weights[i]):split?.value.trim()?tr('待校验','Needs validation'):tr('自动分配','Automatic')):(valid?tr(layers[i]+' 层',layers[i]+' layers'):input?.value.trim()?tr('待校验','Needs validation'):tr('自动分配','Automatic'));
          row.append(make('span',{class:'l-gpu-position'},String(i+1)),make('span',{class:'l-gpu-order-name'},device.name.replace(/^NVIDIA GeForce /,'')+' · '+id.slice(-8)),make('small',{'data-gpu-layers':''},allocation));
          for(const [delta,zh,en] of [[-1,'前移','Move earlier'],[1,'后移','Move later']]){
            const move=make('button',{type:'button',class:'s-button','data-gpu-move':String(delta),'aria-label':tr(zh,en)+' · '+device.name+' · '+id.slice(-8)},tr(zh,en));
            move.disabled=i+delta<0||i+delta>=order.length||!gpuLimit.hidden;
            move.onclick=()=>{
              const target=i+delta;
              if(input?.value.trim()){
                if(valid){[layers[i],layers[target]]=[layers[target],layers[i]];input.value=layers.join(',');}
                else{input.value='';message(tr('原层数分配不完整，已清空；请按新的显卡顺序重新设置。','Incomplete layer allocation cleared; configure it for the new GPU order.'));}
              }
              const split=root.querySelector('[data-param=TensorSplit]');
              if(split?.value.trim()){const weights=split.value.split(',').map(x=>x.trim());if(weights.length===order.length&&weights.every(x=>x&&Number.isFinite(Number(x))&&Number(x)>0)){[weights[i],weights[target]]=[weights[target],weights[i]];split.value=weights.join(',');}else{split.value='';message(tr('原 TP 权重不完整，已清空，请重新设置。','Incomplete TP weights cleared; configure them again.'));}}
              [order[i],order[target]]=[order[target],order[i]];sync();gpu.dispatchEvent(new Event('input',{bubbles:true}));
              Array.from(ordered.querySelectorAll('[data-ordered-gpu]')).find(el=>el.dataset.orderedGpu===id)?.focus();
            };
            row.append(move);
          }
          ordered.append(row);
        });
      }
      function sync(){
        for(const id of [...order,...info.gpus.map(g=>g.uuid).filter(id=>!order.includes(id))]){const option=options.get(id);gpu.append(option);option.selected=order.includes(id);}
        checks.forEach(check=>{check.checked=order.includes(check.dataset.gpuChoice);check.closest('label').classList.toggle('is-selected',check.checked);});
        const maxDevices=rad?(info.backend_capabilities?.[b]?.supported_combinations?.text?.max_devices||1):(l||poly)?1:8;
        const tooMany=order.length>maxDevices;
        const selectedVendor=id=>info.gpus.find(g=>g.uuid===id)?.vendor?.toLowerCase()||'';
        const workerGpuBackend=(l||poly)&&workerContract?.backend===b?workerContract?.worker?.gpu_backend:null;
        const foreignRad=rad&&order.some(id=>{const v=selectedVendor(id);return v&&v!=='amd';});
        const foreignHip=workerGpuBackend==='hip'&&order.some(id=>{const v=selectedVendor(id);return v&&v!=='amd';});
        const foreignCuda=workerGpuBackend==='cuda'&&order.some(id=>{const v=selectedVendor(id);return v&&v!=='nvidia';});
        const foreignGpu=foreignRad||foreignHip||foreignCuda;
        const foreignReason=foreignRad?tr('Radiance 需要 AMD 显卡，请更改当前选择。','Radiance requires an AMD GPU; change the selected device.'):
          foreignHip?tr('当前为 AMD HIP 后端，需要 AMD 显卡，请更改当前选择。','This AMD HIP worker requires an AMD GPU; change the selected device.'):
          foreignCuda?tr('当前为 NVIDIA CUDA 后端，需要 NVIDIA 显卡，请更改当前选择。','This NVIDIA CUDA worker requires an NVIDIA GPU; change the selected device.'):'';
        const reason=tooMany?(rad?tr(`当前后端最多支持 ${maxDevices} 张显卡。请调整选择后启动。`,`This backend supports up to ${maxDevices} GPUs. Adjust the selection before starting.`):tr('当前后端仅接入单卡。已保留原选择，请只勾选一张显卡后再启动。','This backend currently exposes one GPU. Your selection is retained; select just one GPU before starting.')):foreignGpu?foreignReason:!order.length?tr('请至少选择一张显卡','Select at least one GPU'):'';
        gpuLimit.textContent=reason;gpuLimit.hidden=!reason;gpuLimit.classList.toggle('l-error',tooMany||foreignGpu);
        checks[0].setCustomValidity(reason);choices.setAttribute('aria-invalid',String(!!reason));drawOrder();
      }
      gpu.addEventListener('change',()=>{order=Array.from(gpu.selectedOptions).map(option=>option.value);sync();});sync();gpu.after(choices);box.append(ordered,gpuLimit);
      refreshGpuOrder=drawOrder;
      refreshGpuValidation=sync;
    }
    field(fields,p,'Context','最大上下文 · tokens','Context limit · tokens','number');
    const outputLimit=field(fields,p,'MaxTokens','默认最大输出 · tokens','Default output limit · tokens','number',null,['聊天请求可以覆盖默认输出预算。温度、top-p 等采样参数由聊天请求设置。','Chat requests can override the default output budget. Temperature, top-p and other sampling controls are set by chat requests.']);
    const outputMode=make('select',{'data-output-mode':'','aria-label':tr('输出上限模式','Output limit mode')});
    for(const [value,label] of [['unlimited',tr('不单设输出上限','No separate output cap')],['limited',tr('指定上限','Token limit')]])outputMode.append(make('option',{value},label));
    outputMode.value=p.MaxTokens!==''&&Number(p.MaxTokens)===0?'unlimited':'limited';
    outputLimit.before(outputMode);outputLimit.hidden=outputMode.value==='unlimited';
    outputLimit.addEventListener('input',()=>{outputMode.value=outputLimit.value!==''&&Number(outputLimit.value)===0?'unlimited':'limited';outputLimit.hidden=outputMode.value==='unlimited';});
    outputMode.onchange=()=>{outputLimit.value=outputMode.value==='unlimited'?'0':String(Number(outputLimit.value)||16384);outputLimit.hidden=outputMode.value==='unlimited';outputLimit.dispatchEvent(new Event('input',{bubbles:true}));};
    if(poly)field(fields,p,'BlockTokens','KV 管理块大小 · tokens','KV block size · tokens','number',[[32,'32'],[64,'64']],['启动时固定；32 提供更细的召回粒度，并增加统计与评分开销。','Fixed at startup. 32 enables finer recall and increases statistics and scoring overhead.']);
    const budgetInput=field(fields,p,'Budget','GPU 历史 KV 预算 · tokens','GPU history KV budget · tokens','number',null,['每条活动请求选中的历史 KV，不含生成预留空间；不是整卡显存上限','Selected history KV per active request, excluding append workspace; not a device VRAM limit']);
    if(p.Backend==='ninfer'&&info.budget_adjustment!==false){
      const row=make('div',{class:'l-budget-value'}),button=make('button',{type:'button',class:'s-button l-budget-auto','data-budget-auto':''},tr('自动调整','Auto adjust'));
      budgetInput.replaceWith(row);row.append(budgetInput,button);
      help(row,tr('自动调整 budget','Automatically adjust budget'),tr('根据其他设置自动调整 budget：保持当前 gen reserve、KV 类型等设置，加载一次模型并测算带显存余量的最大 budget。仅填回 budget，不启动服务；仍需实际启动验证。','Adjust budget from the other settings: keep gen reserve, KV type and other options, load the model once and estimate the largest budget with memory headroom. Fill in budget without starting the service; startup validation is still needed.'),button);
      row.after(make('small',{'data-budget-status':'',role:'status','aria-live':'polite',hidden:''}));
      button.onclick=event=>{event.preventDefault();adjustBudget();};
    }
    field(fields,p,'Reserve','生成预留空间 · tokens','Generation reserve · tokens','number',null,['每条活动请求的追加 KV 工作空间；可循环复用，输出预算可以超过此值','Append KV workspace per active request; reusable, so output budget may exceed this value']);
    const resourceFields=make('div',{class:'l-resource-grid l-wide'});
    for(const key of ['Context','MaxTokens','Budget','Reserve']){
      const label=fields.querySelector(`[data-param=${key}]`).closest('label');
      label.classList.add('l-resource-field');resourceFields.append(label);
    }
    fields.append(resourceFields);
    const section=make('section',{class:'s-card'}),tabs=make('div',{class:'l-tabs',role:'tablist','aria-label':tr('共性参数分组','Common settings groups')});section.append(tabs);form.append(section);const panels=[];
    const visibleGroups=poly?[...groups,['弹性专家','Elastic experts'],['插件','Plugins']]:[...groups,['插件','Plugins']];
    const pluginsTabIndex=visibleGroups.length-1;
    // Plugins moves when switching to or from a backend with Elastic experts.
    if(activeTab!=='plugins'&&activeTab>=pluginsTabIndex)activeTab=1;
    visibleGroups.forEach((g,i)=>{
      const key=i===pluginsTabIndex?'plugins':i;
      const tab=make('button',{type:'button',class:'l-tab',role:'tab',id:'launch-tab-'+i,'aria-selected':String(activeTab===key),'aria-controls':'launch-panel-'+i,...(i===pluginsTabIndex?{'data-plugin-tab':''}:{})},tr(...g));
      tabs.append(tab);
      const panel=make('div',{class:'l-panel',id:'launch-panel-'+i,role:'tabpanel','aria-labelledby':tab.id,...(i===pluginsTabIndex?{'data-plugins-panel':''}:{})});
      panel.hidden=activeTab!==key;
      const grid=make('div',{class:'l-fields'});panel.append(grid);panels.push(grid);section.append(panel);
      tab.onclick=()=>{activeTab=key;tabs.querySelectorAll('button').forEach((x,j)=>x.setAttribute('aria-selected',String(i===j)));section.querySelectorAll('.l-panel').forEach((x,j)=>x.hidden=i!==j);};
    });
    const multi=panels[2];multi.classList.add('l-multi-gpu');
    multi.append(make('p',{class:'l-multi-status l-wide','data-multi-gpu-status':'',role:'status','aria-live':'polite'}));
    const orderView=root.querySelector('[data-gpu-order]');if(orderView)multi.append(orderView);
    multi.append(make('p',{class:'l-muted l-wide'},n
      ?tr('默认由后端自动分配。关闭张量并行时可指定每卡层数；开启后可指定 TP 权重。更换显卡会清空原分配，调整顺序会同步调整分配。','Allocation is automatic by default. Specify layers per GPU with tensor parallelism off, or TP weights with it on. Changing devices clears allocation; reordering also reorders allocation.')
      :rad&&(info.backend_capabilities?.radiance?.supported_combinations?.text?.max_devices||1)>1?tr('Radiance 选择多张兼容显卡后自动使用张量并行，无需手动设置层数或 TP 权重。可用显卡数量以当前后端支持范围为准。','Radiance automatically uses tensor parallelism with multiple compatible GPUs. No manual layer split or TP weights are needed. The GPU count is limited by the current backend.')
      :tr('请在上方“推理显卡”中选择一张显卡。','Select one GPU under Inference GPUs above.')));
    const hostMibInput=field(panels[0],p,'HostMiB','RAM 历史缓存 · MiB','RAM history cache · MiB','number',null,['活动与空闲历史共享的原生 KV 数据硬预算；不含模型、统计索引等其他内存；1024 MiB = 1 GiB','Shared hard budget for active and idle native KV data; excludes model weights, statistics and other memory; 1024 MiB = 1 GiB']);
    if(n)hostMibInput.closest('label').append(make('small',{class:'l-host-capacity-hint','data-host-capacity-hint':'',hidden:''}));
    if(l){
      const kv=['q8_0','q5_0','q4_0','f16','f32','sk4v4','sk4v2','sk2v2'],aliases={fp16:'f16',fp32:'f32',q8:'q8_0',q5:'q5_0',q4:'q4_0'};
      const canonical=value=>aliases[value]||value;
      const types={KvTypeK:canonical(p.KvTypeK||p.KvType||'q8_0'),KvTypeV:canonical(p.KvTypeV||p.KvType||'q8_0')};
      const kvField=make('div',{class:'l-field l-row l-kv-field',role:'group','aria-label':tr('KV 格式','KV format')});
      const kvTitle=make('span',{},tr('KV 格式','KV format')),pair=make('div',{class:'l-kv-pair'});
      const keyType=field(pair,types,'KvTypeK','K 缓存格式','K cache format','text',kv.map(v=>[v,kvLabel(v)]));
      const valueType=field(pair,types,'KvTypeV','V 缓存格式','V cache format','text',kv.map(v=>[v,kvLabel(v)]));
      for(const [input,side] of [[keyType,'K'],[valueType,'V']]){const label=input.closest('label');label.className='l-kv-side';label.firstChild.textContent=side;}
      keyType.required=true;valueType.required=true;
      const syncLlamaSealKv=src=>{
        if(!isSealKv(src.value))return;
        const other=src===keyType?valueType:keyType;
        other.value=src.value;
      };
      keyType.addEventListener('change',()=>syncLlamaSealKv(keyType));
      valueType.addEventListener('change',()=>syncLlamaSealKv(valueType));
      help(kvTitle,tr('KV 格式','KV format'),tr('K 和 V 可分别选择。q8_0、q5_0、q4_0 可互配，f16、f32 可互配；SealKV（sk4v4、sk4v2、sk2v2）需 K/V 一致且仅支持 CUDA SM80+，兼容多并发、MTP/DFlash2 推测解码与视觉输入。浮点与量化不能混搭。需要 8 位 K 和 4 位 V 时分别选 q8_0 和 q4_0。NInfer 另有 k8v4 格式。','Choose K and V independently within the quantized group (q8_0, q5_0, q4_0) or the floating-point group (f16, f32); SealKV (sk4v4, sk4v2, sk2v2) requires matching K/V on CUDA SM80+ and supports multi-concurrency, MTP/DFlash2 speculation, and vision input. For 8-bit K and 4-bit V, select q8_0 and q4_0 respectively. NInfer uses its own k8v4 format.'));
      kvField.append(kvTitle,pair,make('p',{class:'l-muted l-error l-kv-status','data-kv-pair-status':'','aria-live':'polite',hidden:''}));panels[0].append(kvField);
      panels[0].append(make('p',{class:'l-wide l-muted','data-llamacpp-sealkv-note':'',hidden:''},tr(
        'SealKV 需要 CUDA SM80+ 和 128 或 256 维注意力头。llama.cpp 使用原生压缩缓存，关闭 KVMem 召回，支持多路并发、MTP/DFlash2 推测解码、状态序列化与视觉输入。请按完整上下文预留显存。',
        'SealKV requires CUDA SM80+ and head dimension 128 or 256. llama.cpp uses native compressed KV cache (KVMem retrieval off) and supports multi-concurrency, MTP/DFlash2 speculation, KV state IO, and vision input. Allow VRAM for the full context.')));
    }else{
      const kv=kvTypes(b,p.KvType);
      const kvHelp=poly?[
        '模型权重和 KV 缓存可采用不同精度。Qwen4 可用 q8_0 或 f16。nvfp4 和分层召回的 SealKV 需 CUDA SM80+。q4_0 仅限 Inkling 2 Mini，需 Windows CUDA SM80+、单路并发和 Flash Attention。',
        'KV precision is independent of weight quantization. Qwen4 accepts q8_0 or f16. NVFP4 and Layerwise SealKV require CUDA SM80+. Only Inkling 2 Mini accepts q4_0 on Windows CUDA SM80+ with one stream and Flash Attention.'
      ]:n?[
        'NInfer 的 k8v4 与 llama.cpp 的独立 K/V 缓存选项不同。Muse Glimmer 使用 bf16，并关闭快速预填充。',
        'NInfer k8v4 differs from the separate llama.cpp K/V formats. For Muse Glimmer choose bf16 and turn off fast prefill.'
      ]:null;
      const format=field(panels[0],{...p,KvType:p.KvType||kv[0]},'KvType','KV 格式','KV format','text',kv.map(v=>[v,kvLabel(v)]),kvHelp);
      if(poly||n){
        const notice=make('p',{class:'l-wide l-muted','data-kv-change':'','aria-live':'polite',hidden:''});
        format.addEventListener('change',()=>{notice.hidden=true;});
        panels[0].append(notice,make('p',{class:'l-wide l-muted','data-kv-guidance':'','aria-live':'polite',hidden:''}));
      }
      if(poly){
        format.addEventListener('change',selectSealKv);
        panels[0].append(make('p',{class:'l-wide l-muted','data-sealkv-note':'',hidden:''},tr(
          'SealKV 实验模式 · Qwen4 CUDA SM80+。选择后切换至分层 QSA、64 token 块、单路文本和内存缓存，关闭草稿、视觉与 CUDA 图。SK4V4 使用 4 位 K/V，SK4V2 将 V 降为 2 位。',
          'Experimental SealKV for Qwen4 CUDA SM80+. Selecting it sets Layerwise QSA, 64-token blocks, one text stream and RAM history. Drafts, vision and CUDA graphs are off. SK4V4 uses 4-bit K/V. SK4V2 uses 2-bit V.')));
      }
    }
    if(b==='llamacpp'){
      field(panels[4],p,'Lora','LoRA 适配器路径 · GGUF','LoRA adapter path · GGUF');
      const scale=field(panels[4],p,'LoraScale','LoRA 强度','LoRA scale','number');
      scale.removeAttribute('min');scale.step='any';scale.placeholder='1';
    }
    if(rad)field(panels[0],{...p,StateCacheType:p.StateCacheType||'f32'},'StateCacheType','循环状态缓存格式','Recurrent state cache format','text',[['f32','FP32'],['f16','FP16']],['FP16 可减少循环状态缓存显存，可能改变模型输出。','FP16 reduces recurrent-state memory and may change model output.']);
    // UI state only: the worker still receives the existing path/budget pair.
    const diskEnabled=field(panels[0],{DiskEnabled:typeof p.DiskEnabled==='boolean'?p.DiskEnabled:!!p.DiskPath?.trim()&&p.DiskMiB!==0},'DiskEnabled','启用 canonical SSD 缓存','Enable canonical SSD cache','checkbox',null,['关闭仅停用 canonical SSD；前向暂存 SSD 可独立使用下方目录。目录与预算仍保存在草稿和模板中。','Off disables canonical SSD only. Forward storage SSD can independently use the directory below. The directory and budget stay in drafts and templates.']);
    diskEnabled.dataset.uiOnly='true';diskEnabled.closest('label').classList.add('l-wide');
    field(panels[0],p,'DiskPath','SSD 存储目录','SSD storage directory','text',null,['canonical 或前向暂存 SSD 任一启用时必填；两者配额分别计费。','Required when either canonical or forward storage SSD is enabled; their quotas remain separate.']);
    const diskBudget=field(panels[0],{DiskMiB:4096,...p},'DiskMiB','SSD 缓存预算 · MiB','SSD cache budget · MiB','number');
    diskBudget.min='1';
    const keepNote=['留空或填 0 表示自动（按历史 KV 预算的 1%，限制在 1024–2048 tokens，并按 KV 块向上对齐；极小预算自动收缩至每端不超过 25% 且至少 1 块）。填写正整数则固定该端保留长度。','Leave blank or enter 0 for automatic sizing (1% of history KV budget clamped to 1024–2048 tokens, rounded up to KV blocks; capped at 25% per band and at least 1 block on small budgets). Enter a positive integer to fix this band.'];
    const sinkInput=field(panels[0],p,'SinkTokens','保留开头 · tokens','Keep prefix · tokens','number',null,keepNote);
    const recentInput=field(panels[0],p,'RecentTokens','保留最近 · tokens','Keep recent · tokens','number',null,keepNote);
    sinkInput.required=false;recentInput.required=false;
    const retentionHelp=poly?
      ['不含活动会话。多路并发时，空闲会话数不足会自动提高到并发数。降低并发不会减少保留数，实际保留量受共享内存预算限制。','Excludes the active session. With concurrent requests, the launcher raises this limit to at least the concurrency setting. Lowering concurrency keeps the limit. Actual retention depends on shared memory.']:
      ['不含活动会话，实际保留量受共享内存预算限制。','Excludes active sessions. Retention is also bounded by the shared memory budget.'];
    const retained=field(panels[0],{...p,RetainedSessions:poly?Math.max(0,p.RetainedSessions-1):p.RetainedSessions},'RetainedSessions','额外保留的空闲会话','Idle sessions to retain','number',null,retentionHelp);
    if(poly){retained.dataset.idleSessions='true';retained.max='15';}
    const recallSection=(zh,en,noteZh,noteEn)=>{
      const box=make('section',{class:'l-recall-section l-wide'}),head=make('div',{class:'l-recall-heading'}),title=make('h3',{class:'s-title'},tr(zh,en));
      head.append(title);
      const fields=make('div',{class:'l-fields'});box.append(head,make('p',{class:'l-recall-description'},tr(noteZh,noteEn)),fields);panels[6].append(box);return fields;
    };
    const recallAdvanced=(parent,key,zh,en)=>{
      const details=make('details',{class:'l-recall-advanced l-wide',['data-recall-advanced']:key});
      details.append(make('summary',{},tr(zh,en)));
      const fields=make('div',{class:'l-fields'});details.append(fields);parent.append(details);return fields;
    };
    panels[6].classList.add('l-recall-panel');
    const strategy=recallSection('召回方式','Recall method','选择如何从长对话中找回相关历史。','Choose how to retrieve relevant history from long conversations.');
    strategy.parentElement.classList.add('l-recall-strategy');
    const recallChoice=field(strategy,{RecallStrategy:'legacy',...p},'RecallStrategy','召回策略','Recall strategy','text',[
      ['legacy',tr('经典召回 · Legacy','Classic recall · Legacy')],['layerwise',tr('分层召回 · 当前层 Q（实验）','Layerwise recall · current-layer Q (Experimental)')]
    ]);
    recallChoice.addEventListener('focus',()=>{if(workerError&&!workerContract&&!configurationLocked()){scheduleWorkerCapabilities(true);syncDependencies();updateStatus(runtime);}});
    strategy.append(make('p',{class:'l-recall-description','data-recall-description':''}));
    if(poly){
      polyRecallControls(strategy,p,recallChoice,recallAdvanced);
      strategy.querySelector('.l-recall-choices').after(strategy.querySelector('[data-recall-description]'));
    }
    const scoring=recallSection('历史检索','History retrieval','调整经典召回的相关性评分。','Tune relevance scoring for classic recall.');
    scoring.parentElement.setAttribute('data-graph-recall','');
    const layerwise=recallSection('分层暂存','Layerwise storage',
      '暂存前向计算数据，独立于 KV 历史预算。留空使用后端默认值。',
      'Store forward-pass data separately from the KV history budget. Leave blank for backend defaults.');
    layerwise.parentElement.setAttribute('data-layerwise-budgets','');
    const layerwiseAdvanced=recallAdvanced(layerwise,'resources','传输与元数据预算','Transfer and metadata budgets');
    for(const [key,zh,en] of [
      ['LayerwiseActivationRamMiB','前向暂存 RAM · MiB','Forward storage RAM · MiB'],
      ['LayerwiseActivationDiskMiB','前向暂存 SSD · MiB','Forward storage SSD · MiB'],
      ['LayerwiseStagingMiB','传输暂存 · MiB','Transfer staging · MiB'],
      ['LayerwiseMetadataMiB','历史状态与索引 · MiB','History state and index · MiB'],
      ['LayerwiseActivationMetadataMiB','前向描述信息 · MiB','Forward descriptors · MiB']
    ]){const input=field(key==='LayerwiseActivationRamMiB'||key==='LayerwiseActivationDiskMiB'?layerwise:layerwiseAdvanced,p,key,zh,en,'number',null,['留空使用所选 worker 的原生默认值；填写数值才覆盖，已保存的数值保持不变。','Leave blank for the selected worker default. Enter a value to override; saved explicit values are preserved.']);input.min=key==='LayerwiseActivationRamMiB'||key==='LayerwiseActivationDiskMiB'?'0':'1';input.max='2147483647';input.required=false;}
    layerwise.append(layerwiseAdvanced.parentElement);
    const sampleThinking=field(layerwise,{LayerwiseSampleThinking:typeof p.LayerwiseSampleThinking==='boolean'?String(p.LayerwiseSampleThinking):''},
      'LayerwiseSampleThinking','思考期注意力采样','Sample thinking attention','text',[
        ['',tr('后端默认','Worker default')],['true',tr('开启','On')],['false',tr('关闭','Off')]
      ],['分层召回在解码思考阶段（<think>）是否采集注意力分数用于 Pressure 淘汰。开启可避免思考期历史分数缺失；关闭则仅采样非思考输出，新追加的尾部页仍受保护。','Sample attention during <think> decoding for layerwise Pressure eviction. On keeps scores fresh through long thinking; Off samples non-thinking output only while still protecting newly appended tail pages.']);
    sampleThinking.dataset.booleanSelect='true';
    const drafts=make('div',{class:'l-recall-drafts l-wide','data-layerwise-drafts':''});layerwise.append(drafts);
    field(drafts,p,'LayerwiseMtpHistory','MTP 历史来源','MTP history','text',[
      ['',tr('请选择历史来源','Choose a history source')],['upstream-global',tr('上游全局 · 私有探测','Upstream global · private probe')],['first-layer',tr('首个目标层 · fresh Q','First target layer · fresh Q')]
    ],['两种选项都使用 fresh-Q 分层召回。此设置决定草稿 OWN KV 从哪里读取历史 ID。有可用的自动选项时，下拉列表会显示实际来源。','Both choices use fresh-Q layerwise recall. This sets where draft-owned KV reads history IDs. When automatic selection is available, the list names the source.']);
    drafts.append(make('p',{class:'l-recall-description','data-layerwise-draft-note':''}));
    const retention=recallSection('历史保留','History retention',
      '设置始终保护的开头、最近内容及空闲会话数量。会话保留仍受共享内存预算限制。',
      'Protect prefix and recent tokens, and retain idle sessions within the shared memory budget.');
    ['SinkTokens','RecentTokens','RetainedSessions'].forEach(k=>{const el=panels[0].querySelector(`[data-param="${k}"]`);if(el)retention.append(el.closest('label'));});
    const target=field(retention,p,'LayerwiseCheckpointTarget','实例热检查点目标','Hot checkpoints per instance','number');
    target.min='1';target.required=false;
    {const minimum=field(retention,p,'CacheMinTokens','会话缓存最低长度 · tokens','Minimum cached history · tokens','number',null,['0 关闭。保存时按可恢复的完整会话长度判断，包含历史输入和已提交的输出；短会话不占保留名额，仍可读取已有缓存。','0 disables filtering. At save time, count the complete restorable history, including input and committed output. Short histories do not use a retention slot; existing prefixes remain reusable.']);minimum.min='0';minimum.max='2147483647';minimum.required=true;}
    if(n){const extra=field(retention,p,'CheckpointExtraRecomputeTokens','快照额外重算上限 · tokens','Checkpoint extra recompute limit · tokens','number',null,['0 关闭。允许用附近较早点替代低收益快照；执行中的 Query 回放点仍受保护。重试可能需要重新保存快照或读取 SSD，因此该值不是耗时上限。','0 disables this optimization. Nearby earlier states can replace low-value checkpoints; active Query replay points remain protected. Retries may rebuild checkpoints or read SSD, so this is not a latency limit.']);extra.min='0';extra.max='2147483647';extra.required=true;}
    if(legacyScoring)scoring.before(make('p',{class:'l-muted','data-scoring-migration':''},tr('已将旧检索设置转换为明确参数；请检查下方评分器和历史累计选项。','Legacy retrieval settings were converted to explicit controls. Review the scorer and LRFU settings below.')));
    field(scoring,p,'QueryScorer','召回评分算法','Recall scoring algorithm','text',[['page-softmax','Page softmax'],['meanq-cosine','Mean-Q cosine']],['评分器、图传播与历史累计可以独立组合。','Scorer, graph propagation and LRFU can be combined independently.']);
    field(scoring,p,'ScoreAggregation','分组查询聚合','GQA score aggregation','text',[['mean',tr('平均','Mean')],['max',tr('最大','Max')]]);
    const alpha=field(scoring,p,'GraphAlpha','图传播强度','Graph strength','number',null,['范围 0–1；0 关闭传播。cosine 仅传播正向证据，负分保留在原页。','Range 0–1; 0 disables propagation. Cosine transports positive evidence and retains negative residuals locally.']);alpha.max='1';alpha.step='any';alpha.required=true;
    const history=field(scoring,p,'Lrfu','历史累计 · LRFU','LRFU history','checkbox',null,['对历次问题的重要性做衰减累计。top-fraction 只筛正向奖励，负分仍保留。','Accumulate decayed relevance across queries. Top-fraction gates positive rewards while retaining negative evidence.']);history.dataset.explicitBoolean='true';
    const decay=field(scoring,{LrfuLambda:0.5,...p},'LrfuLambda','历史衰减系数','History decay','number');decay.max='1';decay.step='any';decay.required=true;
    const fraction=field(scoring,{LrfuTopFraction:0.9,...p},'LrfuTopFraction','正向奖励候选比例','Positive reward fraction','number');fraction.min='0';fraction.max='1';fraction.step='any';fraction.required=true;
    for(const [key,zh,en,note] of [['QueryMaxTokens','问题评分上限 · tokens','Query score limit · tokens',['仅使用当前问题末尾的这些 tokens 评分。','Score with at most this many trailing tokens of the current question.']],['QueryReplayMaxTokens','完整回放上限 · tokens','Causal replay limit · tokens',['超过上限时保持驻留视图并使用 Pressure；不会截断因果回放。','Above this limit, retain the resident view with Pressure; causal replay is not truncated.']]]){const limit=field(scoring,p,key,zh,en,'number',null,note);limit.min=p.Backend==='ninfer'?'0':'1';limit.required=true;if(p.Backend==='ninfer')limit.title=tr('0 表示不限制长度；正数设置上限。','0 means unlimited; a positive value sets a cap.');}
    const scoringAdvanced=recallAdvanced(scoring,'scoring','评分与回放细节','Scoring and replay details');
    for(const key of ['ScoreAggregation','LrfuLambda','LrfuTopFraction','QueryMaxTokens','QueryReplayMaxTokens'])scoringAdvanced.append(scoring.querySelector(`[data-param=${key}]`).closest('label'));
    field(panels[1],p,'Prefill','预填充块大小 · tokens','Prefill chunk · tokens','number');
    if(poly||rad){const vram=field(panels[1],p,'VramReserveMiB','显存预留 · MiB','VRAM reserve · MiB','number',null,['原生引擎最低为 256 MiB；与生成追加空间的 token 预算分别设置。','Worker minimum: 256 MiB. Separate from the generation workspace measured in tokens.']);vram.min='256';vram.max='65536';}
    const tensor=field(multi,p,'TensorParallel','张量并行 · heads','Tensor parallelism · heads','checkbox',null,
      ['将每层计算分配到多张显卡。默认关闭；启用后只使用 heads 注意力。','Distribute each layer across GPUs. Off by default; uses heads attention.'],!n);
    const tensorSplit=field(multi,{...p,TensorSplit:(p.TensorSplit||[]).join(',')},'TensorSplit','TP 权重（可选）','TP weights (optional)','text',null,
      ['依次对应上方显卡，例如 3,1；留空由后端根据可用显存和连接情况分配。实际比例受 head 和量化分块约束。','In GPU order, e.g. 3,1. Empty lets the backend allocate using available memory and links. Heads and quantization constrain the actual split.'],!n);
    tensor.addEventListener('change',refreshGpuOrder);tensorSplit.addEventListener('input',refreshGpuOrder);
    const layerSplit=field(multi,{...p,StageLayers:(p.StageLayers||[]).join(',')},'StageLayers','多卡层数分配（可选）','Layer split (optional)','text',null,[n?'依次对应上方第 1、2…张显卡，用逗号分隔；留空由后端分配':'当前接入暂不支持设置多卡层数',n?'Comma-separated counts for GPU 1, 2, … above; empty uses backend allocation':'Layer assignment is unavailable in this integration'],!n);
    for(const input of [tensor,tensorSplit,layerSplit])input.closest('label').hidden=!n;
    layerSplit.addEventListener('input',refreshGpuOrder);refreshGpuOrder();
    const specModes=info.speculative_capabilities?.[b]||{none:{},...(n?{mtp:{max_draft_tokens:15,adaptive:true,ngram:true,max_concurrency:8,max_devices:8,draft_asset:'embedded'}}:{})};
    const specMode=field(panels[1],p,'SpeculativeMode','草稿方式','Draft method','text',[
      ['none',tr('关闭','Off')],['mtp','MTP'],...(poly?[['dmtp','Qwen4 DMTP']]:[]),['dflash2','DFlash2'],...(poly?[['guess','Gemma SharedTarget Guess']]:[])
    ],poly?['Qwen4 的 MTP 与 DFlash2 二选一，运行中不会相互切换。选择 MTP 后，Qwen4 / Qwen3.5 MoE 默认使用内置头，也可指定同架构 MTP GGUF。Qwen4 并发 MTP 默认关闭。使用 CUDA、Legacy 召回、Q8_0 或 NVFP4 KV、内置 MTP 和 2–8 路并发时，可在「并发 MTP」中选择自动分配或每步上限。Qwen4 支持 DMTP 级联草稿（最多 7 tokens，需本地 DMTP 权重目录或填 auto 自动发现）；Inkling 2 Mini 可用配套 dSpark GGUF 并发生成。','Choose either MTP or DFlash2 for Qwen4. The worker keeps that choice until restart. MTP uses the embedded Qwen4 / Qwen3.5 MoE head unless overridden with a matching GGUF. Qwen4 batch MTP defaults to off. To enable it with CUDA, Legacy recall, Q8_0 or NVFP4 KV, embedded MTP and 2–8 slots, choose automatic allocation or a slot limit under Batch MTP. Qwen4 also supports DMTP cascade drafting (up to 7 tokens; local DMTP directory or "auto"). Inkling 2 Mini uses a matching dSpark GGUF.']:['需要模型支持。可用选项取决于后端、并发和显卡数量。','Requires model support. Availability depends on backend, concurrency and GPU count.']);
    for(const option of specMode.options)option.disabled=!specModes[option.value];
    const draftTokens=field(panels[1],p,'DraftTokens','草稿长度 · tokens','Draft length · tokens','number',null,
      ['主模型会验证草稿；分层模式须显式填写当前 worker 支持的长度。Radiance DFlash2 长度须匹配容器训练块。','The target verifies the drafts. Layerwise mode requires an explicit width qualified by the selected worker. Radiance DFlash2 depth must match the trained container block.']);
    draftTokens.min='1';
    const draftPolicy=field(panels[1],p,'DraftPolicy','草稿长度策略','Draft length policy','text',[
      ['fixed',tr('固定','Fixed')],['adaptive',tr('自动调整','Adaptive')]
    ],['自动调整仅在后端和所选草稿方式支持时生效。','Adaptive mode applies only when supported by the backend and draft method.']);
    // Switching between the embedded head and an external drafter should
    // not pass a safetensors file to MTP, or a GGUF to DFlash2.
    const polyDraftPaths=new Map();
    if(poly)activePolyDraftPaths=polyDraftPaths;
    let lastPolyDraftKind=specMode.value==='dflash2'?'safetensors':'gguf';
    specMode.addEventListener('change',()=>{
      polyAutoSpecMode='';polyAutoDraftModel='';
      if(poly)polySpecManuallySet=true;
      if(l){llamaSpecManuallySet=true;llamaAutoSpecMode='';}
      if(poly){
        const file=root.querySelector('[data-param=DraftModel]');
        if(file){
          const path=file.value.trim();
          const kind=specMode.value==='dflash2'?'safetensors':'gguf';
          const ext=path.match(/\.(gguf|safetensors)$/i)?.[1].toLowerCase();
          if(kind!==lastPolyDraftKind){
            if(path)polyDraftPaths.set(ext||lastPolyDraftKind,path);
            else polyDraftPaths.delete(lastPolyDraftKind);
            file.value=polyDraftPaths.get(kind)||'';
            lastPolyDraftKind=kind;
          }
        }
      }
      if(root.querySelector('[data-param=RecallStrategy]')?.value==='layerwise'){
        const spec=currentWorkerProfile()?.speculative?.[specMode.value];
        if(poly&&spec?.available&&['mtp','dmtp'].includes(specMode.value)){
          if(spec.adaptive)draftPolicy.value='adaptive';
          if(specMode.value==='dmtp'||Number(draftTokens.value)<=0||Number(draftTokens.value)>spec.max_draft_tokens)
            draftTokens.value=String(spec.max_draft_tokens);
          const dir=root.querySelector('[data-param=DmtpDir]');
          if(specMode.value==='dmtp'&&dir&&!dir.value.trim())dir.value='auto';
        }
        return;
      }
      if(specMode.value==='dmtp'){
        draftTokens.value='7';
        draftPolicy.value='adaptive';
        const dmtpInput=root.querySelector('[data-param=DmtpDir]');
        if(dmtpInput&&!dmtpInput.value.trim())dmtpInput.value='auto';
      }else if(specMode.value==='dflash2'){
        draftTokens.value=String(rad?7:5);
        if(poly){
          draftPolicy.value='adaptive';
          const dmtpInput=root.querySelector('[data-param=DmtpDir]');
          if(dmtpInput?.value==='auto')dmtpInput.value='';
          const vision=root.querySelector('[data-param=Vision]');
          if(vision&&polyAutoVision&&!polyVisionManuallySet){vision.checked=false;polyAutoVision=false;}
        }
      }else if(specMode.value!=='none'){
        if(poly)draftPolicy.value='adaptive';
        if(Number(draftTokens.value)<=0||(poly&&Number(draftTokens.value)>3))draftTokens.value=String(rad||poly?3:4);
      }
    });
    const draftModel=field(panels[1],p,'DraftModel',poly?'草稿模型文件':'草稿模型 GGUF',poly?'Draft model file':'Draft model GGUF','text',null,
      poly?['Qwen4 DFlash2 请选择与 config.json 同目录的 model.safetensors。仅支持 CUDA、1–8 路并发、传统召回、Q8_0 KV 和纯文本。其他草稿模式请选择匹配的 GGUF。','For Qwen4 DFlash2 select model.safetensors beside config.json. Use CUDA, 1–8 requests, legacy recall, Q8_0 KV and text only. Other draft methods use GGUF.']:
      l?['llama.cpp DFlash2 需要配套的 DFlash2 草稿 GGUF；若同目录存在唯一匹配的 dflash*.gguf 会自动发现并填入。使用外部 MTP GGUF 时也可在此指定。','llama.cpp DFlash2 requires a matching DFlash2 draft GGUF (auto-detected when a unique compatible dflash*.gguf sits beside the model). You may also specify an external MTP draft GGUF here.']:
      ['此后端使用模型内置草稿组件，无需外部草稿 GGUF。','This backend uses embedded draft weights and does not require an external draft GGUF.'],n||rad);
    if(l)draftModel.addEventListener('input',()=>{if(draftModel.value!==llamaAutoDraftModel)llamaAutoDraftModel='';});
    if(poly)draftModel.addEventListener('input',()=>{if(draftModel.value!==polyAutoDraftModel)polyAutoDraftModel='';});
    if(!n&&!rad&&hasPickerButton()){
      const row=inputActions(draftModel),choose=make('button',{type:'button',class:'s-button l-secondary','data-browse-draft':''},tr('选择文件','Choose file'));row.append(choose);
      choose.onclick=async()=>{
        if(pickingModel||busy||configurationLocked())return;
        const original=draftModel.value,modelInput=root.querySelector('[data-param=Model]'),originalModel=modelInput?.value||'';
        pickingModel=true;choose.disabled=true;
        try{
          await pickLocalPath({
            mode:'draft',backend:b,currentPath:original||originalModel,
            legacyEndpoint:'browse-model',legacyBackend:'llamacpp',
            titleZh:poly?'选择草稿模型文件':'选择草稿模型 GGUF',titleEn:poly?'Select draft model file':'Select draft model GGUF',
            onSelect:chosen=>{
              if(draftModel.isConnected&&!configurationLocked()&&draftModel.value===original&&(modelInput?.value||'')===originalModel){
                draftModel.value=chosen;draftModel.title=chosen;
                draftModel.dispatchEvent(new Event('input',{bubbles:true}));
                draftModel.dispatchEvent(new Event('change',{bubbles:true}));
              }else message(tr('选择期间配置已改变，保留当前路径。','Configuration changed while choosing; the current path was kept.'));
            },
          });
        }catch(e){message(e.message,true);}
        finally{pickingModel=false;choose.disabled=configurationLocked();}
      };
    }
    if(poly){
      const dmtpDir=field(panels[1],{DmtpDir:p.DmtpDir??(p.SpeculativeMode==='dmtp'?'auto':'')},'DmtpDir','DMTP 权重目录','DMTP weights directory','text',null,
        ['指向包含 config.json 和 model.safetensors 的本地目录（如 Piggy12/Qwen4-35B-A3B-dmtp）；填 auto 自动查找模型同级目录，未找到时自动回退到 MTP-3。自动适配在显存 >= 10 GB 时优先启用 DMTP，<= 8 GB 优先内置 MTP-3 以留足专家缓存，仍可手动切换。','Local folder containing config.json and model.safetensors (e.g. Piggy12/Qwen4-35B-A3B-dmtp). Enter "auto" to detect an adjacent folder with automatic fallback to MTP-3. Auto-adaptation enables DMTP on >= 10 GB VRAM GPUs and prefers embedded MTP-3 on <= 8 GB GPUs for larger expert cache; manual selection is always respected.']);
      dmtpDir.placeholder=tr('auto（自动发现同级目录）','auto (auto-detect adjacent folder)');
      dmtpDir.title=dmtpDir.value;
      dmtpDir.addEventListener('input',()=>{dmtpDir.title=dmtpDir.value;});
      const dmtpRow=inputActions(dmtpDir);
      if(hasPickerButton()){
        const chooseDmtp=make('button',{type:'button',class:'s-button l-secondary','data-browse-dmtp':''},tr('选择目录','Choose folder'));
        dmtpRow.append(chooseDmtp);
        chooseDmtp.onclick=async()=>{
          if(pickingModel||busy||configurationLocked())return;
          const original=dmtpDir.value,modelInput=root.querySelector('[data-param=Model]'),originalModel=modelInput?.value||'';
          pickingModel=true;chooseDmtp.disabled=true;
          try{
            await pickLocalPath({
              mode:'folder',backend:b,currentPath:(original&&original.toLowerCase()!=='auto'?original:'')||originalModel,
              legacyEndpoint:'browse-model-folder',
              titleZh:'选择 DMTP 权重目录',titleEn:'Select DMTP weights directory',
              onSelect:chosen=>{
                if(dmtpDir.isConnected&&!configurationLocked()&&dmtpDir.value===original&&(modelInput?.value||'')===originalModel){
                  dmtpDir.value=chosen;dmtpDir.title=chosen;
                  dmtpDir.dispatchEvent(new Event('input',{bubbles:true}));
                  dmtpDir.dispatchEvent(new Event('change',{bubbles:true}));
                }else message(tr('选择期间配置已改变，保留当前路径。','Configuration changed while choosing; the current path was kept.'));
              },
            });
          }catch(e){message(e.message,true);}
          finally{pickingModel=false;syncDependencies();}
        };
      }
      const resetDmtp=make('button',{type:'button',class:'s-button','data-reset-dmtp':''},tr('自动','Auto'));
      resetDmtp.onclick=()=>{dmtpDir.value='auto';dmtpDir.title='auto';dmtpDir.dispatchEvent(new Event('input',{bubbles:true}));dmtpDir.dispatchEvent(new Event('change',{bubbles:true}));};
      dmtpRow.append(resetDmtp);
      field(panels[1],{DmtpWeights:'auto',...p},'DmtpWeights','DMTP 权重精度','DMTP weight format','text',[
        ['auto',tr('自动（Blackwell 用 NVFP4，其余用 Q8）','Auto (NVFP4 on Blackwell, Q8 elsewhere)')],
        ['nvfp4','NVFP4 (sm_120+)'],
        ['q8','Q8 (sm_80/86/89 & HIP)'],
        ['bf16','BF16']
      ],['控制 DMTP 草稿模块的权重精度。默认 auto 在 RTX 50 系启用 NVFP4，其余显卡使用 Q8。','Weight format for the DMTP drafter. Auto selects NVFP4 on Blackwell (RTX 50) and Q8 on Ampere/Ada/HIP.']);
      const batchLimit=field(panels[1],p,'BatchMtpCap','并发 MTP · 每步草稿上限','Batch MTP · draft slots per step','text',[
        ['',tr('默认（不覆盖原生参数）','Default (use native flags)')],['0',tr('开启 · 自动分配','Enable · automatic')],
        ...Array.from({length:8},(_,i)=>[String(i+1),tr('开启 · 最多 '+(i+1)+' 路','Enable · up to '+(i+1)+' slots')])
      ],['选择自动或数字即开启并发 MTP。每步轮换选择草稿槽位，其他请求照常解码。','Selecting automatic or a limit enables batch MTP. Draft slots rotate while other requests decode normally.']);
      batchLimit.dataset.valueType='number';
      const vocabOptions=[['',tr('模型默认','Model default')],['en-cjk',tr('内置 · 英文和中日韩文','Bundled · English and CJK')]];
      if(p.DraftVocabFile&&p.DraftVocabFile!=='en-cjk')vocabOptions.push([p.DraftVocabFile,p.DraftVocabFile]);
      field(panels[1],p,'DraftVocabFile','草稿候选词表','Draft vocabulary','text',vocabOptions,
        ['只限制 Qwen4 草稿的候选词元，目标模型保留完整词表。','Restricts Qwen4 draft candidates. The target model keeps its full vocabulary.']);
      field(panels[1],p,'DraftScreen','草稿词表预筛 · Draft Screen','Draft vocab screen · Draft Screen','checkbox',null,
        ['使用共享 2-bit 短列表加速草稿 LM head（额外占约 160 MiB 显存）。在 8 GB 显卡长上下文下可明显提速，16 GB 显卡默认关闭即可。','Use a shared 2-bit shortlist to speed up the draft LM head (+160 MiB VRAM). Helpful on 8 GB GPUs at long context; usually unnecessary on 16 GB+ GPUs.']);
      field(panels[1],p,'Leviathan','非贪婪精确采样 · Leviathan','Exact rejection sampling · Leviathan','checkbox',null,
        ['开启温度采样（temperature > 0）时使用精确 Leviathan 拒绝采样，保持与无草稿采样分布一致。','Use exact Leviathan rejection sampling when temperature > 0 to match target sampling distribution.']);
    }
    if(n)field(panels[1],p,'FastPrefill','启用快速预填充','Enable fast prefill','checkbox',null,['支持 int8、rk8v4、rk4v4、rk4v4-e8、rk2v4-e8；还需模型支持。与 MTP、普通预填充块大小分别设置。','Supports int8, rk8v4, rk4v4, rk4v4-e8 and rk2v4-e8; model support is also required. Independent of MTP and the standard prefill chunk size.'],!n);
    const thinkingOptions=[['on',tr('开启','On')],['off',tr('关闭','Off')]];
    if(p.ThinkingMode==='default')thinkingOptions.unshift(['default',tr('请选择开启或关闭','Choose On or Off')]);
    const thinking=field(panels[3],p,'ThinkingMode','思考','Thinking','text',thinkingOptions,['这是服务的启动设置。聊天请求可单独覆盖。开启思考需要当前模型和聊天模板支持。','This is the startup setting. A chat request can override it. Thinking requires a compatible model and chat template.']);
    if(p.ThinkingMode==='default')thinking.options[0].disabled=true;
    const thinkingBudget=field(panels[3],p,'ThinkingBudget','默认思考预算 · tokens','Default thinking budget · tokens','number',null,(poly||l)?['0：根据输出上限自动给答案留空间；正数：思考 token 上限，也受总输出预算约束。','0: automatically reserve answer space within the output limit. Positive values cap reasoning tokens, subject to the total output budget.']:['0：不设置单独的思考限额，仍受总输出预算约束。正数：思考 token 上限。','0: no separate reasoning cap; the total output budget still applies. Positive values cap reasoning tokens.']);
    thinkingBudget.required=true;
    const effortSelect=field(panels[3],p,'ReasoningEffort','默认思考强度（可选）','Default reasoning effort (optional)','text',[
      ...(!poly?[['',tr('不设置强度','No effort override')]]:[]),...(poly?['low','medium','xhigh']:rad?['low','medium','high','xhigh','max']:['minimal','low','medium','high','xhigh','max']).map(x=>[x,x])
    ],['默认思考强度，具体支持取决于模型；与思考 token 预算分别设置。','Default reasoning effort; supported levels depend on the model. Separate from the thinking-token budget.']);
    effortSelect.addEventListener('change',()=>{effortManuallySet=true;effortApplyDefault=false;});
    if(n){
      const preserve=field(panels[3],{PreserveThinking:p.PreserveThinking===true?'true':'false'},'PreserveThinking','保留历史思考','Preserve previous reasoning','text',[['true',tr('开启','On')],['false',tr('关闭','Off')]],['控制后续提示是否保留已结束轮次的思考内容。聊天请求可单独覆盖。','Control whether later prompts retain reasoning from finished turns. A chat request can override it.']);preserve.dataset.booleanSelect='true';
      panels[3].append(make('p',{class:'l-error l-wide','data-thinking-worker-warning':'',role:'status',hidden:''}));
    }else{
      const preserve=field(panels[3],p,'PreserveThinking','保留历史思考','Preserve previous reasoning','checkbox',null,poly?['Qwen4 默认关闭，避免复读历史思考。关闭后也会移除同轮工具调用中的旧思考，保留正文、调用和结果。其他模型默认开启。','Off by default for Qwen4 to prevent reasoning replay, including between tool calls. Answers, calls and results are kept. On by default for other models.']:['在后续提示中保留已结束轮次的 assistant 思考内容。','Retain closed-turn assistant reasoning in later prompts.']);
      if(poly&&p.PreserveThinking===undefined){
        preserve.dataset.modelDefault='true';
        preserve.checked=modelKv?.arch!=='qwen4exp';
        if(!modelKv)preserve.dataset.uiOnly='true';
        preserve.addEventListener('input',()=>{
          delete preserve.dataset.modelDefault;
          delete preserve.dataset.uiOnly;
        });
      }
    }
    const visionBox=field(panels[4],p,'Vision','启用图像输入','Enable vision','checkbox',null,poly?['需要模型及配套资源支持。PolyStrata 检测到匹配的视觉投影（mmproj）与视觉程序时会自动开启（8 GB+ NVIDIA 单卡优先 GPU Overlay，6 GB 或 AMD 优先 CPU）；手动取消勾选后保持关闭。','Requires compatible model and resources. PolyStrata auto-enables vision when a matching mmproj projector and vision worker are found (GPU Overlay on 8 GB+ single NVIDIA GPU, CPU on 6 GB or AMD HIP); manual changes are always respected.']:['需要模型及配套资源支持','Requires compatible model and resources']);
    field(panels[4],p,'VisionTokens','图像 token 上限（可选）','Image token limit (optional)','number',null,['开启图像输入时生效。','Applies when vision input is enabled.']);
    const placements=[['resident',(n||poly)?tr('GPU 常驻','GPU resident'):'GPU'],['cpu','CPU']];
    if(n)placements.splice(1,0,['overlay','GPU Overlay']);
    else if(poly)placements.splice(1,0,['overlay',tr('GPU Overlay · 按需加载与自动卸载','GPU Overlay · On-demand load & idle unload')]);
    const visionResField=field(panels[4],{VisionResidency:'resident',...p},'VisionResidency','图像编码器存放位置','Vision encoder placement','text',placements,
      n?['GPU Overlay 在处理图片时临时借用模型显存，需要支持该模式的 NInfer 和单张 GPU。','GPU Overlay temporarily borrows model VRAM for image encoding. Requires a compatible NInfer worker and one GPU.']:
      poly?['GPU 常驻：启动即占用显存；GPU Overlay：来图时收缩专家缓存按需加载视觉头，空闲自动卸载并归还显存（仅支持单张 NVIDIA 显卡，显存不足时自动回退 CPU）；CPU：纯 CPU 按需编码。',
            'GPU resident keeps the encoder in VRAM; GPU Overlay shrinks expert cache on image arrival, loads the GPU vision encoder on demand, and unloads it when idle to return expert VRAM (single NVIDIA GPU only, with automatic CPU fallback when VRAM is tight); CPU runs on-demand CPU encoding.']:
      ['开启图像输入时生效；关闭后保留原选择。','Applies when vision input is enabled; the selection is retained when off.']);
    if(poly){
      visionBox.addEventListener('change',()=>{polyAutoVision=false;polyVisionManuallySet=true;});
      visionResField.addEventListener('change',()=>{polyVisionManuallySet=true;});
    }
    if(l){
      visionBox.addEventListener('change',()=>{llamaVisionManuallySet=true;});
    }
    templateFileField(panels[4],p);
    field(panels[5],{ListenHost:'127.0.0.1',...p},'ListenHost','监听地址','Listen address','text',[['127.0.0.1',tr('127.0.0.1 · 仅本机','127.0.0.1 · This computer')],['0.0.0.0',tr('0.0.0.0 · 所有网卡','0.0.0.0 · All interfaces')]],['选择所有网卡后，其他设备可通过本机 IP 和端口访问推理服务','All interfaces allows other devices to access inference through this computer’s IP and port']);field(panels[5],p,'Port','服务端口','Service port','number');
    const concurrency=field(panels[5],p,'Concurrency','同时处理的请求数（可选）','Simultaneous requests (optional)','number',null,(n||rad)?['范围 1–8；留空为 1。并发增加会提高 KV 和显存需求。','Range 1–8; empty uses 1. More concurrent requests require more KV and VRAM.']:['范围 1–8；留空为 1。当前控制台使用单卡；并发增加会提高 KV 和显存需求。','Range 1–8; empty uses 1. This console uses one GPU; more concurrent requests require more KV and VRAM.']);concurrency.min='1';concurrency.max='8';
    if(poly){
      const raiseIdleRetention=()=>{
        if(configurationLocked()||!concurrency.validity.valid||!retained.validity.valid)return;
        const count=concurrency.valueAsNumber;
        // The UI counts idle sessions. Draft and launch serialization add the active owner.
        if(count>1&&retained.valueAsNumber<count)retained.valueAsNumber=count;
      };
      concurrency.addEventListener('input',raiseIdleRetention);
      concurrency.addEventListener('change',raiseIdleRetention);
      // Wait for a committed edit so users can type two-digit limits.
      retained.addEventListener('change',raiseIdleRetention);
      raiseIdleRetention();
    }
    credentialField(panels[5],p);
    const serviceAdvanced=make('details',{class:'l-advanced l-wide'});serviceAdvanced.append(make('summary',{},tr('高级 · 服务标识与日志','Advanced · Service identity & logs')));const serviceFields=make('div',{class:'l-fields l-service-fields'});serviceAdvanced.append(serviceFields);panels[5].append(serviceAdvanced);
    const alias=field(serviceFields,p,'ModelAlias','API 模型别名（可选）','API model alias (optional)','text',null,['填写客户端要使用的固定名称。留空时，启动后在监控里查看服务名称。','Enter a stable name for API clients. When blank, see the served name in the monitor after startup.']);
    alias.placeholder=tr('未设置别名','No alias configured');
    field(serviceFields,p,'LogLevel','日志级别','Log level','text',[['info','Info'],['debug','Debug'],['trace','Trace'],['warning','Warning'],['error','Error'],['off',tr('关闭日志','Off')]],['通常使用 Info；排查问题时可临时选择 Debug。','Use Info normally; select Debug temporarily for troubleshooting.']);
    if(n){
      const ngram=field(panels[1],p,'NgramDrafts','N-gram 推测 token 数','N-gram draft tokens','number',null,['依赖支持 N-gram 的草稿方式；0 或留空关闭。Layerwise 的宽度及并发上限来自当前 worker，超限保留原值并拒绝启动。','Requires a draft method supporting N-gram. 0 or empty disables it. Layerwise width and concurrency limits come from the selected worker; an excessive value is retained and blocks launch.']);ngram.max='63';
      const minMatch=field(panels[1],p,'NgramMinMatch','N-gram 最短匹配','N-gram minimum match','number',null,['启用 N-gram 时生效，范围 4–64。','Applies when N-gram is enabled; range 4–64.']);minMatch.min='4';minMatch.max='64';
      field(panels[1],p,'DeviceProfile','设备性能配置','Device profile','text',[['off',tr('关闭','Off')],['auto',tr('按显卡自动选择','Select by GPU')]]);

    }
    if(poly||l){
      const mmprojGuide=make('p',{class:'l-muted l-wide','data-mmproj-guidance':'',hidden:''},tr(
        '提示：已启用图像输入且未手动指定图像投影文件（mmproj）。启动时将自动查找模型同目录唯一的 mmproj GGUF；若模型同目录没有配套 mmproj，请在下方「图像配套文件」中选择，或取消勾选「启用图像输入」以纯文本模式启动。',
        'Note: Vision is enabled with no explicit Mmproj selected. A unique adjacent mmproj GGUF will be auto-detected; if none is adjacent, select one in Vision assets below or disable Vision for text-only startup.'
      ));
      panels[4].append(mmprojGuide);
      const assets=make('details',{class:'l-advanced l-wide','data-vision-assets':''});assets.append(make('summary',{},tr('图像配套文件','Vision assets')));
      if(selectedPreset==='polystrata-skydive'&&!p.Mmproj)assets.open=true;
      const grid=make('div',{class:'l-fields l-vision-assets'});assets.append(grid);panels[4].append(assets);
      for(const [key,zh,en] of [...(poly?[['VisionWorker','图像编码程序','Vision encoder executable']]:[]),['Mmproj','图像投影 GGUF','Vision projection GGUF']]){
        const input=field(grid,p,key,zh,en,'text',null,key==='Mmproj'?['选择与主模型配套的 GGUF，文件名不限。留空时优先查找同名配套文件，否则使用同目录唯一的 mmproj GGUF；多个候选时请手动选择。','Choose a GGUF matching the model; any filename is accepted. If empty, prefer a model-named projector, then the only adjacent mmproj GGUF. Select explicitly when ambiguous.']:['留空时自动检测同目录视觉程序：CUDA 使用 strata-vision.exe；AMD HIP 的 GPU 模式优先使用 strata-vision-hip.exe 并以 strata-vision.exe 作为 CPU 回退，CPU 模式优先使用 strata-vision.exe。','Leave empty to auto-detect beside the worker: CUDA uses strata-vision.exe; AMD HIP GPU mode prefers strata-vision-hip.exe with strata-vision.exe CPU fallback, and CPU mode prefers strata-vision.exe.']);input.placeholder=tr('自动检测','Auto-detect');input.closest('label').classList.remove('l-row');input.title=input.value;
        if(key==='Mmproj'&&hasPickerButton()&&!info.script_export_version){
          const row=inputActions(input),choose=make('button',{type:'button',class:'s-button l-secondary','data-browse-mmproj':''},tr('选择文件','Choose file'));row.append(choose);
          choose.onclick=async()=>{
            if(pickingModel||busy||configurationLocked())return;
            const original=input.value,modelInput=root.querySelector('[data-param=Model]'),originalModel=modelInput?.value||'';
            pickingModel=true;choose.disabled=true;
            try{
              await pickLocalPath({
                mode:'mmproj',backend:b,currentPath:original||originalModel,
                legacyEndpoint:'browse-mmproj',
                titleZh:'选择图像投影 GGUF',titleEn:'Select vision projection GGUF',
                onSelect:chosen=>{
                  if(input.isConnected&&!configurationLocked()&&input.value===original&&(modelInput?.value||'')===originalModel){
                    input.value=chosen;input.title=chosen;
                    input.dispatchEvent(new Event('input',{bubbles:true}));
                    input.dispatchEvent(new Event('change',{bubbles:true}));
                  }else message(tr('选择期间配置已改变，保留当前路径。','Configuration changed while choosing; the current path was kept.'));
                },
              });
            }catch(e){message(e.message,true);}
            finally{pickingModel=false;choose.disabled=configurationLocked();}
          };
        }
      }
    }
    const native=make('details',{class:'s-card l-native'});
    const nativeSummary=make('summary',{class:'l-engine-summary'});
    nativeSummary.append(make('span',{},tr('高级设置','Advanced settings')),make('span',{class:'l-engine-badge'},names[b].split(' · ')[0]));native.append(nativeSummary);
    function engineDisclosure(key,zh,en,badge){
      const box=make('details',{class:'l-engine-disclosure',['data-engine-'+key]:''});
      const summary=make('summary',{});summary.append(make('span',{},tr(zh,en)));
      const status=make('span',{class:'l-engine-status'},badge);summary.append(status);box.append(summary);native.append(box);
      const grid=make('div',{class:'l-fields l-engine-fields'});box.append(grid);return {box,grid,status};
    }
    const environment=engineDisclosure('environment','自定义运行环境','Custom runtime',tr('自动配置','Automatic'));
    const ng=environment.grid;
    const detected=info.workers?.[b];
    const worker=field(ng,p,'Worker','后端程序','Backend executable','text',null,
      detected?.available?['留空使用已检测到的程序：'+detected.path,'Leave empty to use the detected executable: '+detected.path]:['未检测到后端程序，请填写已安装程序的完整路径。','No backend executable detected. Enter the full path to an installed executable.']);
    worker.placeholder=tr('自动检测','Auto-detect');worker.closest('label').classList.add('l-wide');
    if(n||rad){
      const note=n?['将输入 token 的嵌入表放在 RAM，GPU 经 PCIe 读取。','Put the input token embedding table in RAM for the GPU to read over PCIe.']:
        ['RAM 可为视觉和 KV 释放显存。','RAM frees GPU memory for vision and KV.'];
      field(panels[0],{EmbeddingPlacement:'vram',...p},'EmbeddingPlacement','文本嵌入表位置','Text embedding placement','text',[['vram','GPU'],['ram','RAM']],note);
    }
    if(rad){
      field(panels[4],{CpuThreads:2,...p},'CpuThreads','CPU 编码线程数','CPU encoder threads','number');
      field(panels[4],{VisionCacheMiB:256,...p},'VisionCacheMiB','图片编码缓存 MiB','Image embedding cache MiB','number',null,['0 关闭；包含图片身份数据，独立于 KV 缓存预算。','0 disables; includes image identity data and has a separate budget from KV.']);
      field(panels[0],{WeightPlacement:'all_vram',...p},'WeightPlacement','模型权重位置','Model weight placement','text',[['all_vram','GPU'],['layer_offload',tr('主存卸载','RAM offload')]],['主存卸载需要足够的 RAM，推理速度取决于 GPU 连接带宽。','RAM offload requires available RAM; speed depends on the GPU link.']);
      field(panels[0],{WeightHostMiB:0,...p},'WeightHostMiB','模型权重主存预算 · MiB','Model weight RAM budget · MiB','number',null,['主存卸载时填写；与 KV 主存预算分开。','Set for RAM offload; separate from the KV host budget.']);
      for(const [key,zh,en] of [['RadianceHome','Radiance 资源目录','Radiance resource directory'],['RocmPath','ROCm 运行库目录','ROCm runtime directory']])field(ng,p,key,zh,en);
    }
    if(poly){
      for(const [key,zh,en,placeholderZh,placeholderEn] of [
        ['Python','Python 程序','Python executable','使用内置环境','Use bundled runtime'],
        ['Tokenizer','Tokenizer 目录','Tokenizer directory','从模型自动准备','Prepare from model'],
        ['PolystrataSource','Frontend 目录','Frontend directory','使用随附的 PolyStrata','Use bundled PolyStrata'],
        ['RocmPath','ROCm 运行库目录','ROCm runtime directory','自动检测（仅 AMD HIP）','Auto-detect (AMD HIP only)']
      ]){
        const input=field(ng,p,key,zh,en);input.placeholder=tr(placeholderZh,placeholderEn);
        if(key==='PolystrataSource')input.closest('label').classList.add('l-wide');
      }
      help(environment.box.querySelector('summary > span'),'PolyStrata',tr('这些路径由控制台自动解析，仅在使用自建环境或排查安装问题时覆盖。留空恢复自动配置。','The console resolves these paths automatically. Override only for a custom installation or troubleshooting; leave empty to restore automatic configuration.'));
    }
    if(l){
      const rocm=field(ng,p,'RocmPath','ROCm 运行库目录','ROCm runtime directory');
      rocm.placeholder=tr('自动检测（仅 AMD HIP）','Auto-detect (AMD HIP only)');
    }
    for(const input of ng.querySelectorAll('input')){
      input.closest('label').classList.remove('l-row');
      const updateTitle=()=>input.title=input.value;updateTitle();input.addEventListener('input',updateTitle);
    }
    const environmentStatus=()=>{
      const custom=[...ng.querySelectorAll('input')].some(input=>input.value.trim());
      environment.status.textContent=custom?tr('已自定义','Customized'):detected?.available?tr('自动配置','Automatic'):tr('需要配置','Setup needed');
      environment.box.dataset.custom=String(custom);
    };
    ng.addEventListener('input',environmentStatus);environmentStatus();
    const argumentsPanel=engineDisclosure('arguments','原生启动参数','Native launch arguments','JSON');
    const nativeLabel=make('label',{class:'l-field l-wide'}),nativeTitle=make('span',{},tr('参数数组','Argument array'));nativeLabel.append(nativeTitle);
    const raw=make('textarea',{'data-native':'',rows:'4',spellcheck:'false','aria-label':tr('原生选项 · JSON 参数数组','Native options · JSON argument array')});raw.value=JSON.stringify(p.WorkerArgs||[]);nativeLabel.append(raw);
    help(nativeTitle,tr('原生启动参数','Native launch arguments'),tr('仅用于界面未提供的选项。弹性专家等常用设置请使用对应页签；此处保留完整参数供高级检查。允许的选项：','Use for options without a dedicated control. Configure common settings such as elastic experts in their tabs; the full arguments remain available here for advanced inspection. Allowed options: ')+(info.native_options[b].join(', ')||tr('无','None')),raw);
    argumentsPanel.grid.append(nativeLabel);form.append(native);
    if(n&&info.native_options.ninfer?.includes(cudaGraphFlag))cudaGraphAllowanceControl(panels[1],raw);
    if(poly)elasticControls(panels[7],p,raw);
    pluginControls(panels[pluginsTabIndex],p);
    const actions=make('div',{class:'l-actions l-draft-actions'});const save=make('button',{type:'button',class:'s-button','data-action':'template'},tr('另存为模板','Save as template'));const preview=make('button',{type:'button',class:'s-button','data-action':'preview'},tr('检查配置','Check configuration'));actions.append(preview,save);heading.append(actions);const output=make('pre',{class:'l-result l-notice','data-launch-message':'','aria-live':'polite'});heading.after(updateBanner(),output);
    if(info.script_export_version){const generate=make('button',{type:'button',class:'s-button','data-action':'export'},tr('生成启动脚本','Generate launch script'));generate.onclick=exportDialog;actions.append(generate);}
    if(info.script_export_version){const services=make('button',{type:'button',class:'s-button','data-services-open':''},tr('后台服务管理','Background services'));services.onclick=servicesDialog;actions.append(services);}
    const status=make('section',{class:'s-card l-runtime'}),statusTitle=make('h2',{class:'s-title'},tr('当前运行服务','Running service'));status.append(statusTitle,make('p',{class:'l-status s-badge','data-runtime-state':''},tr('读取中','Loading')));help(statusTitle,tr('当前运行服务','Running service'),tr('只管理此控制台启动的服务。停止会卸载模型并清空其内存缓存。','Only services started here are managed. Stopping unloads the model and its in-memory cache.'));const progress=make('div',{class:'l-launch-progress','data-launch-progress':'',hidden:''});progress.append(make('p',{'data-launch-phase':'',role:'status'}),make('div',{class:'l-launch-track',role:'progressbar','data-launch-track':''}),make('small',{class:'l-muted','data-launch-help':''}));status.append(progress,make('dl',{'data-runtime-details':''}));const lifecycle=make('div',{class:'l-actions'});const start=make('button',{type:'button',class:'s-button l-primary','data-action':'start'},tr('启动服务','Start service'));const stop=make('button',{type:'button',class:'s-button','data-action':'stop',disabled:''},tr('停止服务','Stop service'));lifecycle.append(start,stop);status.append(lifecycle);side.append(status);
    progress.after(make('section',{class:'l-memory-recovery','data-memory-recovery':'','aria-label':tr('显存恢复建议','Memory recovery recommendations'),hidden:''}));
    presetPanel(side);
    const log=make('details',{class:'s-card l-log'});log.append(make('summary',{},tr('启动日志','Startup log')));const refresh=make('button',{type:'button',class:'s-button l-secondary'},tr('刷新日志','Refresh log'));log.append(refresh,make('pre',{class:'l-result','data-log':''}));side.append(log);refresh.onclick=async()=>{try{log.querySelector('[data-log]').textContent=(await api('log')).text||tr('暂无日志','No log yet');}catch(e){message(e.message,true);}};
    const liveLog=make('button',{type:'button',class:'s-button l-secondary'},tr('打开实时日志 →','Open live logs →'));log.insertBefore(liveLog,refresh);liveLog.onclick=()=>document.querySelector('[data-page=logs]').click();
    const origin=make('div',{class:'l-environment'});origin.append(make('span',{class:'l-muted'},tr('后端安装目录','Backend checkout')),make('p',{class:'l-muted',style:'overflow-wrap:anywhere'},info.backend_root));log.append(origin);
    updatePanel(side);
    syncAboutUpdateCard();
    backend.onchange=()=>{
      try{
        const target=backend.value,previous=captureDraft();previous.parameters.Backend=b;perBackend[b]=previous;
        const draft=structuredClone(perBackend[target]||{version:2,parameters:{...defaults,...enginePreset(target)}});
        const oldOrder=(draft.parameters.Gpu||'').split(',').filter(Boolean);
        for(const key of sharedSettings){
          // PolyStrata's measured default and explicit edits belong to its own draft.
          if(key==='Prefill'&&(target==='polystrata'||b==='polystrata'))continue;
          if(key==='RetainedSessions'&&Object.hasOwn(previous.parameters,key)){
            draft.parameters[key]=previous.parameters[key]+(target==='polystrata'?1:0)-(b==='polystrata'?1:0);continue;
          }
          if(Object.hasOwn(previous.parameters,key))draft.parameters[key]=previous.parameters[key];
        }
        const newOrder=(draft.parameters.Gpu||'').split(',').filter(Boolean),layers=draft.parameters.StageLayers||[];
        let layersCleared=false;
        if(oldOrder.join(',')!==newOrder.join(',')){
          if(layers.length===oldOrder.length&&layers.every(x=>Number.isInteger(x)&&x>0)&&oldOrder.length===newOrder.length&&newOrder.every(id=>oldOrder.includes(id))){
            draft.parameters.StageLayers=newOrder.map(id=>layers[oldOrder.indexOf(id)]);
            if(draft.raw)draft.raw.StageLayers=draft.parameters.StageLayers.join(',');
          }else{
            layersCleared=!!(draft.raw?.StageLayers?.trim()||layers.length);
            draft.parameters.StageLayers=[];if(draft.raw)draft.raw.StageLayers='';
          }
        }
        if(oldOrder.join(',')!==newOrder.join(',')){
          const weights=typeof draft.raw?.TensorSplit==='string'&&draft.raw.TensorSplit.trim()?draft.raw.TensorSplit.split(',').map(x=>x.trim()?Number(x):NaN):draft.parameters.TensorSplit||[];
          if(weights.length===oldOrder.length&&weights.every(x=>Number.isFinite(x)&&x>0)&&Number.isFinite(weights.reduce((total,x)=>total+x,0))&&oldOrder.length===newOrder.length&&newOrder.every(id=>oldOrder.includes(id))){draft.parameters.TensorSplit=newOrder.map(id=>weights[oldOrder.indexOf(id)]);if(draft.raw)draft.raw.TensorSplit=draft.parameters.TensorSplit.join(',');}
          else{draft.parameters.TensorSplit=[];if(draft.raw)draft.raw.TensorSplit='';}
        }
        polyAdaptedModel='';polyAutoSpecMode='';polyAutoDraftModel='';polySpecManuallySet=false;polyAutoVision=false;polyVisionManuallySet=false;polyModelSwitched=false;llamaAdaptedModel='';llamaAutoSpecMode='';llamaAutoDraftModel='';llamaVisionManuallySet=false;llamaSpecManuallySet=false;effortManuallySet=false;effortApplyDefault=false;selectedPreset=perBackend[target]?'':presets.find(p=>p.parameters.Backend===target).id;restoreDraft(draft);scheduleSave();
        if(layersCleared)message(tr('显卡选择已改变，原层数分配已清空，请重新设置。','GPU selection changed. Previous layer allocation cleared; configure it again.'));
      }catch(e){backend.value=b;message(e.message,true);}
    };
    [save,preview,start,stop].forEach(button=>button.onclick=()=>act(button.dataset.action));
    if(info.script_export_version){start.textContent=tr('生成并启动','Generate and start');root.querySelectorAll('[data-browse-template],[data-browse-model],[data-browse-dmtp],[data-scan-folder]').forEach(button=>button.hidden=true);}
    if(rad){
      for(const option of root.querySelector('[data-param=LogLevel]').options)option.disabled=!['info','debug','trace'].includes(option.value);
    }
    if(poly){
      for(const key of ['LogLevel']){const input=root.querySelector(`[data-param=${key}]`);if(input){input.disabled=true;input.dataset.backendSupported='false';}}
    }
    syncWorkerResourceDefaults(currentWorkerProfile());syncDependencies();
    scheduleHealth(true);
    updateStatus(runtime);
    draftStatus();
  }
  function pluginControls(parent,p){
    const fallback=[
      {
        "id": "live-compact",
        "config_key": "PluginLiveCompact",
        "layer": "L1",
        "default_enabled": false,
        "name_zh": "Live Compact · L1 工具结果瘦身",
        "name_en": "Live Compact · L1 tool output compaction",
        "summary_zh": "缩短长日志和源码输出，供编程 Agent 按需回查。摘要可能漏掉关键细节。",
        "summary_en": "Compacts large tool outputs for coding agents. Summaries may omit details. Disable for tasks requiring full text.",
        "detail_zh": "仅处理聊天补全接口的工具输出。原文临时保存在本地内存中，可能被淘汰。模型每次请求最多内部回查 3 轮，可能漏查、误改代码或在达到上限后仍输出工具调用，未给出答案。节省 Token 不保证提速或保持准确率。通读文档、逐字引用、跨段核对时建议关闭，并在新会话重新提供原文。也可用请求头 X-KVMem-L1: off 跳过本次网关插件处理（含证据保护）。",
        "detail_en": "For Chat Completions tool output. Originals are kept temporarily in local memory and may be evicted. Up to three internal recall rounds per request may miss evidence, introduce coding errors or end with a tool call instead of an answer. Fewer tokens do not guarantee faster or equally accurate results. For full documents, exact quotes or cross-section checks, disable and resend the original in a fresh session. Use X-KVMem-L1: off to bypass all gateway plugins for one request, including evidence protection.",
        "options": [
          {
            "config_key": "PluginLiveCompactBudgetGuard",
            "type": "boolean",
            "default": true,
            "label_zh": "KVMem 预算护栏",
            "label_en": "KVMem budget guard",
            "help_zh": "自动读取 KVMem 历史预算：在预算充裕时仅外置超大工具输出，接近预算上限时提高瘦身灵敏度。",
            "help_en": "Reads KVMem history budget from /props: keeps moderate tool outputs inline while comfortably within budget."
          },
          {
            "config_key": "PluginLiveCompactFailureEvidence",
            "type": "boolean",
            "default": false,
            "label_zh": "测试失败后补回证据（实验性）",
            "label_en": "Restore evidence on test failure (experimental)",
            "help_zh": "已有压缩记录时，从当前会话中提取 pytest 失败信息、测试断言和相关 Python 源码。最多补回两次。片段可能过时或无关，编辑前请核对当前文件。短日志可能更慢，修好目标用例后也可能引入回归。",
            "help_en": "After compaction, surface pytest failures, assertions and related Python excerpts from this session, at most twice. Snippets can be stale or unrelated. Verify before editing. Short logs can be slower. Run independent regression tests."
          },
          {
            "config_key": "PluginLiveCompactDelayedEvidence",
            "type": "boolean",
            "default": false,
            "label_zh": "补回时等待重复查找失败（B）",
            "label_en": "Wait for repeated lookup failures (B)",
            "help_zh": "仅在开启自动补回后生效。查找多轮落空时再提示，优先保留断言和未定义名称。对部分任务可能延缓修复。",
            "help_en": "Only with evidence recovery. Wait for misses across multiple turns and prioritize assertion mismatches and unresolved names. May delay a fix."
          },
          {
            "config_key": "PluginLiveCompactFocusedEvidence",
            "type": "boolean",
            "default": false,
            "label_zh": "按需补回（B 精简版，实验性）",
            "label_en": "Selective evidence (experimental)",
            "help_zh": "需开启自动补回和 B。只统计整轮落空，同一表达式跨三轮搜索落空或空替换被拒时可补充提示。遇到同名类的身份断言时沿用 B。只使用当前会话资料，可能错过有效线索、重复搜索或令代码回归。短日志未必提速，提交前应独立复测。",
            "help_en": "Requires recovery and B. Checks fully missed turns, repeated searches and rejected empty edits. Class identity assertions keep B behavior. Session excerpts can mislead or delay repairs. Check regressions independently."
          }
        ]
      }
    ];
    const catalog=Array.isArray(info?.plugins_catalog)&&info.plugins_catalog.length?info.plugins_catalog:fallback;
    parent.classList.add('l-plugins-panel');
    parent.append(make('p',{class:'l-muted l-wide'},tr(
      '插件默认关闭。开启后，控制台在服务端口前运行本地 Python 网关。更改设置后请重新启动模型服务。',
      'Plugins are off by default. Enabling one adds a local Python gateway. Restart the model service after changing settings.')));
    const list=make('div',{class:'l-plugin-list l-wide','data-plugin-list':''});
    parent.append(list);
    for(const item of catalog){
      const card=make('section',{class:'l-plugin-card','data-plugin-card':item.id});
      const head=make('div',{class:'l-plugin-head'});
      const toggleLabel=make('label',{class:'l-plugin-toggle'});
      const checkbox=make('input',{type:'checkbox','data-param':item.config_key});
      checkbox.checked=Boolean(p[item.config_key]??item.default_enabled);
      const title=make('strong',{},tr(item.name_zh,item.name_en));
      toggleLabel.append(checkbox,title);
      const badges=make('div',{class:'l-plugin-badges'});
      if(item.layer)badges.append(make('span',{class:'l-plugin-layer'},item.layer));
      const stateBadge=make('span',{class:'l-plugin-state','data-plugin-state':item.id});
      badges.append(stateBadge);
      head.append(toggleLabel,badges);
      card.append(head);
      if(item.summary_zh||item.summary_en)card.append(make('p',{class:'l-plugin-summary'},tr(item.summary_zh||'',item.summary_en||'')));
      if(item.detail_zh||item.detail_en)card.append(make('p',{class:'l-muted l-plugin-detail'},tr(item.detail_zh||'',item.detail_en||'')));
      const childControls=[];
      if(Array.isArray(item.options)&&item.options.length){
        const optsWrap=make('div',{class:'l-plugin-options'});
        for(const opt of item.options){
          if(opt.type!=='boolean')continue;
          const optLabel=make('label',{class:'l-plugin-option'});
          const optInput=make('input',{type:'checkbox','data-param':opt.config_key});
          optInput.dataset.explicitBoolean='true';
          optInput.checked=typeof p[opt.config_key]==='boolean'?p[opt.config_key]:Boolean(opt.default);
          const optText=make('span',{},tr(opt.label_zh,opt.label_en));
          optInput.addEventListener('change',()=>syncCard());
          optLabel.append(optInput,optText);
          if(opt.help_zh||opt.help_en)help(optLabel,tr(opt.label_zh,opt.label_en),tr(opt.help_zh||'',opt.help_en||''),optInput);
          optsWrap.append(optLabel);
          childControls.push(optInput);
        }
        card.append(optsWrap);
      }
      const syncCard=()=>{
        const on=checkbox.checked;
        card.dataset.enabled=String(on);
        stateBadge.textContent=on?tr('已开启','Enabled'):tr('默认关闭','Off');
        const checked=key=>childControls.some(el=>el.dataset.param===key&&el.checked);
        const evidence=checked('PluginLiveCompactFailureEvidence');
        const delayed=evidence&&checked('PluginLiveCompactDelayedEvidence');
        for(const child of childControls){
          child.disabled=configurationLocked()||!on||
            (child.dataset.param==='PluginLiveCompactDelayedEvidence'&&!evidence)||
            (child.dataset.param==='PluginLiveCompactFocusedEvidence'&&!delayed);
        }
      };
      checkbox.addEventListener('change',syncCard);
      syncCard();
      list.append(card);
    }
  }
  function updateStatus(status,confirmed=false){runtime=status;if(!status)return;if(confirmed)configUncertain=false;syncRunningConfiguration(status);window.dispatchEvent(new CustomEvent('kvmem-runtime-status',{detail:status}));const running=['starting','ready'].includes(status.state);const label=root.querySelector('[data-runtime-state]');if(!label)return;const translations={stopped:['未启动','Stopped'],starting:['正在加载模型','Loading model'],ready:['服务已就绪','Ready'],exited:['进程已退出','Process exited']};label.textContent=tr(...(translations[status.state]||translations.stopped));label.dataset.state=status.state;const dl=root.querySelector('[data-runtime-details]');dl.replaceChildren();const p=status.active_config?.parameters,o=status.effective_scoring,recallStrategyVal=o?.strategy??(p?p.RecallStrategy||'legacy':null);const lcState=status.plugins?.plugins?.['live-compact'];const pluginSummary=status.plugins?.enabled?(lcState&&lcState.total_offloads>0?tr(`Live Compact (L1) · ${lcState.total_offloads} 次外置 · 省 ~${lcState.total_saved_tokens.toLocaleString()} tok`,`Live Compact (L1) · ${lcState.total_offloads} offloads · ~${lcState.total_saved_tokens.toLocaleString()} tok saved`):'Live Compact (L1)'):(p?.PluginLiveCompact?'Live Compact (L1)':null);for(const [zh,en,value] of [['召回策略','Recall strategy',recallStrategyVal==='layerwise'?tr('分层召回（实验）','Layerwise (Experimental)'):recallStrategyVal],['插件网关','Plugins',pluginSummary],['MTP 历史来源','MTP history',o?.mtp_history],['MTP 历史来源（配置）','MTP history (configured)',!o?.mtp_history?p?.LayerwiseMtpHistory:null],['当前层 Q','Current-layer Q',o?.current_layer_q===undefined?null:o.current_layer_q?tr('开启','On'):tr('关闭','Off')],['Query 回放','Query replay',o?.query_replay===undefined?null:o.query_replay?tr('开启','On'):tr('关闭','Off')],['思考期采样','Thinking sampling',o?.sample_thinking===undefined?null:o.sample_thinking?tr('开启','On'):tr('关闭','Off')],['引擎','Backend',p?names[p.Backend]:null],['模型','Model',p?.Model],['监听地址','Listen address',p?p.ListenHost||'127.0.0.1':null],['本机地址','Local URL',status.url],['进程','PID',status.pid],['退出码','Exit code',status.exit_code],['KV 块大小','KV block size',o?.block_tokens],['评分器','Query scorer',o?.query_scorer??o?.scorer],['Prefill 淘汰评分','Prefill scoring',o?.prefill_scorer],['Indexer 半衰期','Indexer half-life',o?.indexer_half_life],['文件保护','File protection',o?.pins_enabled==null?null:o.pins_enabled?tr('开启','On'):tr('关闭','Off')],['聚合','Aggregation',o?.agg],['图传播强度','Graph strength',o?.graph_alpha],['历史累计','LRFU',o?.lrfu===undefined?null:o.lrfu?tr('开启','On'):tr('关闭','Off')],['问题／回放上限','Query / replay limits',o?.query_max_tokens===undefined?null:`${o.query_max_tokens} / ${o.query_replay_max_tokens??'—'}`],['配置确认','Configuration',p?(status.scoring_confirmed?tr('服务已确认','Confirmed by service'):status.scoring_mismatch?tr('与启动计划不一致','Differs from launch plan'):tr('等待完整服务报告','Awaiting full service report')):null],['程序校验值','Worker SHA-256',status.worker?.executable_sha256?.slice(0,12)]]){if(value!==null&&value!==undefined){dl.append(make('dt',{},tr(zh,en)),make('dd',{title:String(value)},zh==='模型'?String(value).split(/[\\/]/).pop():String(value)));}}root.querySelector('[data-action=start]').disabled=busy||running||status.budget_planning||configurationLocked()||healthBlocks()||workerBlocks();root.querySelector('[data-action=stop]').disabled=busy||!running;const chat=document.querySelector('[data-chat-link]');if(info){chat.hidden=false;chat.href='/chat/';chat.removeAttribute('aria-disabled');}renderLaunchProgress();renderMemoryRecovery();renderBudgetAdjustment();}
  function renderBudgetAdjustment(){
    const button=root.querySelector('[data-budget-auto]'),status=root.querySelector('[data-budget-status]');if(!button||!status)return;
    const gpu=root.querySelector('[data-param=Gpu]'),selection=gpu?.multiple?Array.from(gpu.selectedOptions).map(x=>x.value):(gpu?.value||'').split(',').filter(Boolean);
    const tensor=root.querySelector('[data-param=TensorParallel]');
    const layerwise=root.querySelector('[data-param=RecallStrategy]')?.value==='layerwise';
    const unsupported=layerwise&&currentWorkerProfile()?.budget_planning_version!==1;
    const unavailable=selection.length!==1||(tensor?.checked&&!tensor.disabled);
    button.disabled=busy||configurationLocked()||runtime?.budget_planning||unavailable||unsupported;
    button.dataset.disabledReason=unsupported?tr('所选 worker 需支持分层召回自动预算。','The selected worker must support layerwise automatic budget planning.'):unavailable?tr('请选择一张显卡；自动调整暂支持 NInfer 单卡。','Select one GPU; automatic adjustment currently supports single-GPU NInfer.'):'';
    button.textContent=budgetPending?tr('测算中…','Planning…'):tr('自动调整','Auto adjust');
    status.hidden=!budgetAdjustment;status.classList.toggle('l-error',budgetAdjustment?.kind==='error');
    if(!budgetAdjustment)return;
    if(budgetPending)status.textContent=tr(`正在加载模型并测算… ${Math.floor((Date.now()-budgetAdjustment.started)/1000)} 秒`,`Loading model and planning… ${Math.floor((Date.now()-budgetAdjustment.started)/1000)} s`);
    else if(budgetAdjustment.kind==='success'){
      const {budget,elapsed,adjustments}=budgetAdjustment;
      const labels={Reserve:tr('生成预留','Gen reserve'),Prefill:tr('预填充','Prefill')};
      const settings=adjustments.map(([name,requested,effective])=>
        `${labels[name]} ${requested.toLocaleString()} → ${effective.toLocaleString()}`);
      const summary=tr(`已调整为 ${budget.toLocaleString()} · 耗时 ${(elapsed/1000).toFixed(1)} 秒；待启动验证。`,`Set to ${budget.toLocaleString()} · ${(elapsed/1000).toFixed(1)} s; startup validation pending.`);
      status.textContent=[summary,...settings].join(' · ');
    }
    else status.textContent=budgetAdjustment.message;
  }
  async function adjustBudget(){
    if(busy||configurationLocked()||runtime?.budget_planning)return;
    let timer;
    try{
      const configuration=launchData(),key=JSON.stringify(configuration);
      busy=true;budgetPending=true;budgetAdjustment={started:Date.now()};applyConfigurationLock();renderMemoryRecovery();renderBudgetAdjustment();
      timer=setInterval(renderBudgetAdjustment,1000);
      const result=await api('adjust-budget',configuration,240000);
      if(JSON.stringify(launchData())!==key)throw Error(tr('设置已改变，测算结果未应用；请重新测算。','Settings changed; the result was not applied. Run adjustment again.'));
      const input=root.querySelector('[data-param=Budget]');
      input.value=String(result.changes.Budget);input.dispatchEvent(new Event('input',{bubbles:true}));
      const adjustments=[];
      for(const [name,effective] of [['Reserve',result.reserve],['Prefill',result.prefill]]){
        const requested=configuration.parameters[name];
        if(Number.isFinite(requested)&&Number.isFinite(effective)&&requested!==effective)
          adjustments.push([name,requested,effective]);
      }
      budgetAdjustment={kind:'success',budget:result.changes.Budget,elapsed:result.elapsed_ms,adjustments};
    }catch(error){budgetAdjustment={kind:'error',message:error.message||String(error)};}
    finally{clearInterval(timer);budgetPending=false;busy=false;applyConfigurationLock();updateStatus(runtime);renderBudgetAdjustment();}
  }
  function rankMemoryOptions(options){
    const qualityOrder={int8:0,rk8v4:1,nvfp4:2};
    return [...options].sort((a,b)=>{
      if(a.available!==b.available)return a.available?-1:1;
      if(a.available){
        const aBudget=a.changes.Budget,bBudget=b.changes.Budget;
        const aMeetsTarget=aBudget>=32768,bMeetsTarget=bBudget>=32768;
        if(aMeetsTarget!==bMeetsTarget)return aMeetsTarget?-1:1;
        if(!aMeetsTarget&&aBudget!==bBudget)return bBudget-aBudget;
      }
      return qualityOrder[a.id]-qualityOrder[b.id];
    });
  }
  function renderMemoryRecovery(){
    const box=root.querySelector('[data-memory-recovery]');if(!box)return;
    const diagnosis=runtime?.memory_diagnosis,trial=runtime?.memory_trial;
    const instance=runtime?.instance;
    const renderKey=JSON.stringify([instance,runtime?.state,diagnosis,trial,busy,configurationLocked(),window.monitorI18n.language]);
    if(box.dataset.renderKey===renderKey)return;box.dataset.renderKey=renderKey;
    box.hidden=!diagnosis&&!trial;box.dataset.state=diagnosis?'error':'trial';box.replaceChildren();if(box.hidden)return;
    if(!diagnosis){
      box.append(make('h2',{class:'s-title'},tr('显存推荐方案','Memory recommendation')),
        make('p',{},trial.startup_verified?tr('推荐方案已通过启动验证；推理峰值显存尚未验证。','Recommendation passed startup validation; peak inference memory remains unverified.'):runtime.state==='exited'?tr('推荐方案的进程已退出，请检查日志。','The recommended launch exited; check the log.'):tr('正在验证推荐方案，等待服务就绪。','Validating recommendation; waiting for readiness.')));return;
    }
    box.append(make('h2',{class:'s-title'},tr('启动时显存不足','Insufficient GPU memory at startup')));
    const reasons={layerwise_planning_unavailable:['分层召回尚无独立预算推荐；请保留 KV 格式并手动调整预算。','Layerwise budget recommendations are not qualified; retain the KV format and adjust its budget explicitly.'],single_ninfer_only:['暂仅支持 NInfer 单卡推荐。','Recommendations currently support single-GPU NInfer.'],missing_native_plan:['此次失败未生成后端内存规划，暂无法给出可靠的推荐参数。','No native memory plan was produced for this failure; reliable settings are unavailable.'],invalid_native_plan:['后端规划报告与本次启动参数不一致，无法使用该建议。','The native plan does not match this launch; its recommendations cannot be used.']};
    if(diagnosis.reason){box.append(make('p',{},tr(...(reasons[diagnosis.reason]||reasons.missing_native_plan))));return;}
    const mib=n=>`${Math.ceil(n/1048576).toLocaleString()} MiB`;
    box.append(make('p',{},tr(`后端需要 ${mib(diagnosis.required_bytes)}；模型加载后可用 ${mib(diagnosis.available_bytes)}。`,`Runtime requires ${mib(diagnosis.required_bytes)}; ${mib(diagnosis.available_bytes)} available after model loading.`)),
      make('p',{class:'l-muted'},tr(`后端已分别规划，耗时 ${(diagnosis.planning_us/1000).toFixed(1)} ms；需重新启动验证。格式变化可能影响质量和速度。`,`Native plans computed in ${(diagnosis.planning_us/1000).toFixed(1)} ms; restart to validate. Format changes may affect quality and speed.`)));
    const options=rankMemoryOptions(diagnosis.options);
    for(const [index,option] of options.entries()){
      const card=make('div',{class:'l-memory-option','data-memory-option':option.id});
      const heading=make('div',{class:'l-memory-heading'});
      heading.append(make('h3',{},`${index+1}. ${option.id.toUpperCase()} KV`));
      const recommended=index===0&&option.available;
      if(recommended){
        card.dataset.memoryRecommended='true';
        heading.append(make('span',{class:'l-memory-badge'},tr('推荐','Recommended')));
      }
      card.append(heading);
      if(!option.available){card.append(make('p',{},option.reason==='planning_unavailable'?tr('后端无法完成此格式的规划，此方案暂不可用。','The backend could not plan this format; this option is unavailable.'):tr('最低合法 budget 仍无法容纳，保留 reserve，此方案不可用。','Even the minimum legal budget does not fit with the retained reserve; this option is unavailable.')));box.append(card);continue;}
      const c=option.changes,old=diagnosis.original;
      if(recommended)card.append(make('p',{class:'l-memory-reason'},c.Budget>=32768?
        tr(`budget ≥ 32K，达标方案中 ${option.id.toUpperCase()} 的 KV 精度最高。`,`Budget ≥ 32K; ${option.id.toUpperCase()} is the highest-precision qualifying KV type.`):
        tr('可用方案均低于 32K，此方案 budget 最大；并列时优先 KV 精度。','All available budgets are below 32K; this has the largest budget, with KV precision breaking ties.')));
      card.append(make('p',{},`budget ${old.Budget.toLocaleString()} → ${c.Budget.toLocaleString()} · gen reserve ${old.Reserve.toLocaleString()} → ${c.Reserve.toLocaleString()}`));
      const details=make('details');details.append(make('summary',{},tr('估算详情','Estimate details')),
        make('p',{class:'l-muted'},tr(`预计运行空间 ${mib(option.estimated_runtime_bytes)}，另留 ${mib(option.safety_bytes)} 余量；不含已加载模型。`,`Estimated runtime ${mib(option.estimated_runtime_bytes)}, plus ${mib(option.safety_bytes)} headroom; excludes loaded weights.`)),
        make('p',{class:'l-muted'},tr(`prefill ${c.Prefill}；含静态 CUDA 图预留，未额外运行 GPU 探测。`,`prefill ${c.Prefill}; includes static CUDA graph allowance, without additional GPU probes.`)),
        make('p',{class:'l-muted'},tr('先将超过 4K 的 gen reserve 降到 4096，否则保留原值，再减少 budget。','Cap gen reserve at 4096, retaining smaller values, then reduce budget.')));card.append(details);
      if(option.id==='nvfp4'&&c.FastPrefill===false)card.append(make('p',{class:'l-muted'},tr('同时关闭快速预填充以匹配 NVFP4。','Also disables fast prefill for NVFP4.')));
      const button=make('button',{type:'button',class:'s-button l-primary','data-memory-retry':option.id},tr('应用此方案并重新启动','Apply and restart'));
      button.disabled=busy||configurationLocked();button.onclick=()=>retryMemory(option.id,instance);card.append(button);box.append(card);
    }
    box.append(make('p',{class:'l-muted'},tr('推荐基于本次失败配置；修改配置后请重新启动以获取新建议。','Recommendations apply to this failed launch. After editing settings, start again to get new recommendations.')));
  }
  async function retryMemory(option,instance){
    if(busy||configurationLocked())return;
    try{
      const configuration=launchData();busy=true;renderMemoryRecovery();applyConfigurationLock();
      const result=await api('retry-memory',{option,instance,configuration});
      launchFailure='';updateStatus(result,true);
      message(tr('已应用推荐并提交启动，等待服务验证。','Recommendation applied and launch submitted; awaiting validation.'));
    }catch(error){showError(error);try{updateStatus(await api('status'),true);}catch{configUncertain=true;}}
    finally{busy=false;updateStatus(runtime);}
  }
  function renderLaunchProgress(){
    const box=root.querySelector('[data-launch-progress]');if(!box)return;
    const state=startPending?'preparing':launchFailure?'failed':runtime?.state;
    box.hidden=!['preparing','starting','ready','exited','failed'].includes(state);
    if(box.hidden)return;
    const labels={preparing:['检查配置并启动进程…','Checking settings and starting process…'],starting:['正在加载模型，等待服务就绪…','Loading model; waiting for readiness…'],ready:['启动完成，可以开始聊天','Ready to chat'],exited:['服务进程已退出','Service process exited'],failed:['启动请求未完成','Launch request did not complete']};
    box.dataset.state=state;
    const phase=box.querySelector('[data-launch-phase]'),track=box.querySelector('[data-launch-track]');
    phase.textContent=tr(...labels[state]);track.setAttribute('aria-label',phase.textContent);
    track.hidden=state==='failed'||state==='exited';
    if(state==='ready')track.setAttribute('aria-valuenow','100');else track.removeAttribute('aria-valuenow');
    box.querySelector('[data-launch-help]').textContent=state==='failed'?launchFailure:state==='exited'?(runtime?.memory_diagnosis?tr('检测到显存不足，请查看紧接下方的调整建议。','GPU memory shortage detected. Review the recommendations immediately below.'):tr('请查看下方运行日志中的退出原因。','Check the service log below for the cause.')):state==='ready'?tr('右上角聊天入口已可用。','Chat is available in the top right.'):tr('请稍候。大模型首次加载可能需要较长时间。','Please wait. Loading a large model for the first time may take a while.');
  }
  function exportDialog(){
    if(busy||configurationLocked())return;
    if(!reportLaunchValidity())return;
    const dialog=make('dialog',{class:'l-model-dialog','aria-label':tr('生成启动脚本','Generate launch script')}),form=make('form',{method:'dialog'});
    const heading=make('div',{class:'l-heading'}),close=make('button',{type:'button',class:'s-button'},tr('关闭','Close'));
    heading.append(make('h2',{class:'s-title'},tr('生成启动脚本','Generate launch script')),close);
    const nameLabel=make('label',{class:'l-field'},tr('配置名称','Profile name'));
    const name=make('input',{type:'text',required:'',pattern:'[a-z0-9][a-z0-9_-]{0,63}','data-export-profile':''});name.value='default-'+root.querySelector('[data-param=Backend]').value;nameLabel.append(name);
    const scopeLabel=make('label',{class:'l-field'},tr('后台服务类型','Background service type'));
    const scope=make('select',{'data-export-scope':''});scope.append(make('option',{value:'user'},tr('用户服务','User service')),make('option',{value:'system'},tr('系统服务','System service')));scopeLabel.append(scope);
    const userLabel=make('label',{class:'l-field'},tr('运行账户','Runtime account'));
    const user=make('input',{type:'text','data-export-user':''});user.value=info.runtime_user||'';userLabel.append(user);userLabel.hidden=true;scope.onchange=()=>{userLabel.hidden=scope.value!=='system';user.required=scope.value==='system';};
    const secretLabel=make('label',{class:'l-field'}),store=make('input',{type:'checkbox','data-export-store-key':''});secretLabel.append(store,make('span',{},tr('将 API 密钥保存到本机私有文件，供后台启动使用','Save the API key to a private local file for background startup')));secretLabel.hidden=!launchData().parameters.ApiKey;
    const note=make('p',{class:'l-muted'},tr('每次生成保留独立版本，可直接在终端运行。服务文件同时生成；安装、启动和开机自启分别操作。','Each export preserves a separate version that can run from a terminal. A service file is included; installation, startup and boot activation are separate actions.'));
    if(launchData().parameters.PluginLiveCompact){
      note.textContent=tr(
        '单独导出的脚本、此处启动的版本和 systemd 服务仅运行推理引擎，不加载 Live Compact。使用插件时，请返回主面板点击“生成并启动”。',
        'Manually exported scripts, versions started here and systemd services run the worker without Live Compact. To use the plugin, choose Generate and start on the main panel.');
    }
    const row=make('div',{class:'l-actions'}),generate=make('button',{type:'button',class:'s-button l-primary','data-export-generate':''},tr('生成文件','Generate files')),start=make('button',{type:'button',class:'s-button',disabled:'','data-export-start':''},tr('启动此版本','Start this version'));
    const register=make('button',{type:'button',class:'s-button',disabled:'','data-export-register':''},tr('登记后台服务','Register background service'));
    const result=make('pre',{class:'l-result','data-export-result':'',role:'status'});row.append(generate,start,register);form.append(heading,nameLabel,scopeLabel,userLabel,secretLabel,note,row,result);dialog.append(form);root.append(dialog);
    let exported=null;
    close.onclick=()=>dialog.close();dialog.addEventListener('close',()=>dialog.remove(),{once:true});form.onsubmit=event=>event.preventDefault();
    generate.onclick=async()=>{if(!form.reportValidity())return;generate.disabled=true;start.disabled=true;result.textContent=tr('正在检查并生成…','Checking and generating…');try{const config=launchData();exported=await api('export',{config,profile_id:name.value,scope:scope.value,...(scope.value==='system'?{user:user.value}:{}),store_api_key:store.checked});result.textContent=tr('启动脚本：','Launch script: ')+exported.script+'\n\n'+tr('服务文件：','Service file: ')+exported.unit+'\n\n'+tr('版本：','Revision: ')+exported.revision+(exported.requires_api_key_environment?'\n\n'+tr('独立运行前需设置 KVMEM_API_KEY；本控制台当前仍保留此密钥。','Set KVMEM_API_KEY before running independently; this console still has the current key.'):'');start.disabled=false;}catch(error){exported=null;result.textContent=error.message;}finally{generate.disabled=false;}};
    start.onclick=async()=>{if(!exported||busy)return;start.disabled=true;generate.disabled=true;busy=true;try{const state=await api('start-revision',{profile_id:exported.profile_id,revision:exported.revision});updateStatus(state,true);dialog.close();message(tr('已启动生成的脚本版本，请查看服务状态。','Started the generated version; check service status.'));}catch(error){result.textContent=error.message;}finally{busy=false;start.disabled=false;generate.disabled=false;updateStatus(runtime);}};
    const originalGenerate=generate.onclick;
    generate.onclick=async()=>{register.disabled=true;await originalGenerate();if(exported){register.disabled=exported.requires_api_key_environment;if(exported.install_commands?.length)result.textContent+='\n\n'+tr('先在终端安装，再点击登记：\n','Install in a terminal, then register:\n')+exported.install_commands.join('\n');}};
    register.onclick=async()=>{if(!exported)return;register.disabled=true;try{await api('service',{action:'register',profile_id:exported.profile_id,revision:exported.revision,scope:exported.scope});dialog.close();await servicesDialog();}catch(error){result.textContent=error.message;}finally{register.disabled=false;}};
    dialog.showModal();name.focus();
  }
  async function servicesDialog(){
    const dialog=make('dialog',{class:'l-model-dialog','aria-label':tr('后台服务管理','Background services')}),body=make('div');
    const close=make('button',{type:'button',class:'s-button'},tr('关闭','Close'));
    dialog.append(make('h2',{class:'s-title'},tr('后台服务管理','Background services')),close,body);root.append(dialog);
    close.onclick=()=>dialog.close();dialog.addEventListener('close',()=>dialog.remove(),{once:true});dialog.showModal();
    async function refresh(){
      body.replaceChildren(make('p',{},tr('读取服务状态…','Reading service status…')));
      try{
        const data=await api('services');body.replaceChildren();
        body.append(make('p',{class:'l-muted'},tr('后台服务关闭控制台后仍会运行。生成脚本后，先登记服务，再分别选择启动与自启。','Background services survive closing the console. Generate a script, register it, then choose startup and boot activation separately.')));
        if(data.selected){
          const disconnect=make('button',{type:'button',class:'s-button','data-service-action':'disconnect'},tr('解除当前连接（不停止服务）','Disconnect current service (keep it running)'));
          const error=make('p',{role:'status'});body.append(disconnect,error);
          disconnect.onclick=async()=>{disconnect.disabled=true;try{await api('service',{action:'disconnect',profile_id:data.selected.profile,scope:data.selected.scope});updateStatus(await api('status'),true);await refresh();}catch(e){error.textContent=e.message;disconnect.disabled=false;}};
        }
        if(!data.capabilities.available||!data.capabilities.user)body.append(make('p',{class:'l-muted'},data.capabilities.reason||tr('用户会话服务不可用，可使用独立脚本或系统服务。','User services are unavailable; use independent scripts or system services.')));
        if(!data.capabilities.linger)body.append(make('p',{class:'l-muted'},tr('用户服务“启用自启”在登录时生效。如需无人登录运行，请在终端按需执行：','Enabling a user service starts it at login. For unattended startup, explicitly run in a terminal:')+' loginctl enable-linger '+(info.runtime_user||'<user>')));
        if(!data.services.length)body.append(make('p',{},tr('还没有登记的服务，请先生成启动脚本。','No services are registered. Generate a launch script first.')));
        for(const service of data.services){
          const card=make('section',{class:'s-card'}),actions=make('div',{class:'l-actions'}),error=make('p',{role:'status'});
          card.append(make('h3',{},service.profile_id+' · '+service.scope),make('p',{},service.error||`${service.active} / ${service.substate} · ${service.enabled?tr('已启用自启','Enabled'):tr('未启用自启','Disabled')} · ${service.revision||''}`));
          if(!service.error)for(const [action,zh,en] of [['select','查看／连接','View / connect'],['start','启动','Start'],['stop','停止','Stop'],['restart','重启','Restart'],[service.enabled?'disable':'enable',service.enabled?'取消自启':'启用自启',service.enabled?'Disable startup':'Enable startup'],['remove','移除登记','Remove registration']]){
            if(action==='remove'&&service.scope==='system')continue;
            const button=make('button',{type:'button',class:'s-button','data-service-action':action},tr(zh,en));
            button.onclick=async()=>{actions.querySelectorAll('button').forEach(b=>b.disabled=true);try{await api('service',{action,profile_id:service.profile_id,scope:service.scope});updateStatus(await api('status'),true);await refresh();}catch(e){error.textContent=e.message;actions.querySelectorAll('button').forEach(b=>b.disabled=false);}};
            actions.append(button);
          }
          card.append(actions,error);body.append(card);
        }
      }catch(error){body.replaceChildren(make('p',{role:'status'},error.message));}
    }
    await refresh();
  }
  async function act(action){
    if(busy||(configurationLocked()&&action!=='stop'))return;
    if(action==='template'){templateEditor();return;}
    if(action==='preview'){await checkConfiguration();return;}
    try{
      const data=action==='stop'?{}:launchData();
      if(action==='start'&&!reportLaunchValidity())return;
      saveEditing();busy=true;root.querySelectorAll('[data-action]').forEach(button=>button.disabled=true);
      if(action==='start'){pendingParameters=structuredClone(data.parameters);startPending=true;launchFailure='';applyConfigurationLock();renderLaunchProgress();root.querySelector('[data-launch-progress]').scrollIntoView({block:'nearest',behavior:'smooth'});}
      const result=await api(action,data);startPending=false;launchFailure='';updateStatus(result,true);
      message(action==='start'?tr('启动请求已提交，可查看右侧状态和日志。','Launch submitted; see status and logs.'):tr('服务已停止，配置页面仍可使用。','Service stopped; configuration remains available.'));
    }catch(error){if(action==='start'){launchFailure=error.message||String(error);try{updateStatus(await api('status'),true);}catch{configUncertain=true;}}showError(error);}
    finally{startPending=false;busy=false;root.querySelectorAll('[data-action]').forEach(button=>button.disabled=false);if(configUncertain)applyConfigurationLock();else updateStatus(runtime);}
  }
  async function poll(){if(info&&!busy){try{updateStatus(await api('status'),true);}catch(e){message(e.message,true);}}setTimeout(poll,document.hidden?5000:2000);}
  // The shared i18n bindings translate navigation, including its mobile label.
  window.addEventListener('kvmem-language-change',()=>{if(info){try{restoreDraft(captureDraft());}catch(e){message(e.message,true);}}});
  async function init(){try{info=await api('info');let saved;try{saved=JSON.parse(localStorage.getItem(DRAFT_KEY)||'null');}catch{saveError=true;}try{restoreBackendDrafts();}catch{saveError=true;}if(usableDraft(saved))restoreDraft(saved);else render(info.draft.parameters);updateStatus(info.status,true);scheduleUpdateRefresh();if(location.pathname!=='/chat/'&&!location.hash&&!['starting','ready'].includes(info.status.state))document.querySelector('[data-page=config]').click();poll();}catch(e){root.replaceChildren(make('section',{class:'s-card'},tr('启动配置需要独立的本地控制台。请运行 scripts/local-console.py，然后打开它显示的地址；推理服务停止后，这个控制台仍然可用。','Launch settings require the independent local console. Run scripts/local-console.py and open its printed URL; the console remains available when inference stops.')));}}
  init();
  document.documentElement.dataset.launcherReady = "true";
})();
