/* Model selection & dual-backend auto-adaptation browser regressions:
 * PolyStrata Vision reload/Layerwise cleanup, stale DMTP cleanup on arch switch, dead retry fix,
 * llama.cpp auto-adaptation (Vision + DFlash2 + MTP + ReasoningEffort default/sticky), stale asset clearing,
 * foreign GPU vendor validation & DraftModel tooltip copy. */
const assert = require('node:assert/strict');

module.exports = async function modelAdaptQaChecks({browser, base, info}) {
  // 1. PolyStrata model-adaptation: Layerwise Vision & DMTP cleanup, reload Vision clearing, retry fix & foreignGpu.
  {
    const context = await browser.newContext({viewport: {width: 1440, height: 1100}});
    const page = await context.newPage(), errors = [];
    page.on('pageerror', e => errors.push(e.message));
    const cudaGpu = {uuid: 'GPU-00000000-0000-0000-0000-000000000001', name: 'NVIDIA RTX 3080 Ti', vendor: 'nvidia', memory_mib: 12288};
    const amdGpu = {uuid: 'GPU-30303030303033363030303030303030', name: 'AMD Radeon RX 9070 XT', vendor: 'amd', memory_mib: 16384};
    let workerGpuBackend = 'cuda';
    let workerProfile = {
      available: true, model_architectures: ['qwen4exp'], max_concurrency: 1, max_devices: 1,
      kv_formats: ['f16', 'q8_0', 'sk4v4', 'sk4v2'], minimum_reserve_blocks: 3,
      qsa_indexer: true, indexer_half_life: true, working_set_pins: true, dynamic_pin_budget: true,
      vision_residency: ['cpu', 'resident', 'overlay'],
      speculative: {none: {available: true}, mtp: {available: true, max_draft_tokens: 3, adaptive: true, history_policies: ['first-layer'], default_history_policy: 'first-layer'}},
    };
    const baseParams = {
      ...info.draft.parameters, Backend: 'polystrata', Model: 'C:/models/qwen4-vision.gguf',
      Worker: 'C:/workers/strata-poly.exe', Gpu: cudaGpu.uuid, KvType: 'q8_0',
      Context: 262144, Budget: 16384, Reserve: 2048, HostMiB: 12288, Prefill: 1024, Concurrency: 1, RetainedSessions: 2,
      MaxTokens: 0, ThinkingMode: 'on', BlockTokens: 32, Vision: false, VisionResidency: 'resident',
      SpeculativeMode: 'none', DraftTokens: 0, DraftPolicy: 'fixed',
    };
    await page.route('**/api/launcher/info', r => r.fulfill({json: {
      ...info, gpus: [cudaGpu, amdGpu], status: {state: 'stopped'}, draft: {schema_version: 1, parameters: baseParams},
    }}));
    await page.route('**/api/launcher/status', r => r.fulfill({json: {state: 'stopped'}}));
    await page.route('**/api/launcher/worker-capabilities', r => {
      const p = r.request().postDataJSON().parameters;
      return r.fulfill({json: {
        schema_version: 1, backend: p.Backend, strategy: p.RecallStrategy, requested_worker: p.Worker,
        worker: {path: p.Worker, executable_sha256: 'b'.repeat(64), gpu_backend: workerGpuBackend, vision_overlay: workerGpuBackend === 'cuda'},
        profile: p.Backend === 'polystrata' ? workerProfile : null,
      }});
    });
    let unavailableOnce = true;
    await page.route('**/api/launcher/inspect-model', r => {
      const p = r.request().postDataJSON().parameters;
      const m = String(p.Model || '').toLowerCase();
      if (m.includes('retry-unavailable') && unavailableOnce) {
        unavailableOnce = false;
        return r.fulfill({json: {schema_version: 1, status: 'unavailable', can_start: true, model: {}, features: {}, checks: []}});
      }
      if (m.includes('glimmer')) {
        return r.fulfill({json: {schema_version: 1, status: 'blocked', can_start: false, model: {architecture: 'muse-glimmer', vision_auto_ready: true}, features: {mtp: 'absent'}, checks: [{code: 'poly_worker_arch', layer: 'worker', status: 'error', zh: '不支持 muse-glimmer', en: 'muse-glimmer unsupported'}]}});
      }
      if (m.includes('qwen4-text')) {
        return r.fulfill({json: {schema_version: 1, status: p.Vision ? 'blocked' : 'ready', can_start: !p.Vision, model: {architecture: 'qwen4exp', kv_types: ['f16', 'q8_0', 'sk4v4', 'sk4v2'], vision_auto_ready: false}, features: {mtp: 'present', dmtp: 'present', vision: 'external'}, checks: []}});
      }
      return r.fulfill({json: {
        schema_version: 1, status: 'ready', can_start: true,
        model: {architecture: 'qwen4exp', kv_types: ['f16', 'q8_0', 'sk4v4', 'sk4v2'], vision_auto_ready: true, vision_overlay_supported: workerGpuBackend === 'cuda'},
        features: {mtp: 'present', dmtp: 'present', vision: 'present'}, checks: [],
      }});
    });
    const f = k => page.locator(`[data-param=${k}]`);
    try {
      await page.goto(base + '/monitor/?lang=en#config');
      await page.waitForFunction(() => document.querySelector('[data-param=RecallStrategy]')?.dataset.capabilityState === 'ready');
      await page.waitForFunction(() => document.querySelector('[data-param=Vision]')?.checked === true && document.querySelector('[data-param=VisionResidency]')?.value === 'overlay' && document.querySelector('[data-param=SpeculativeMode]')?.value === 'dmtp');

      // Enter Layerwise QSA:
      // (a) switching CUDA -> HIP while in Layerwise downgrades VisionResidency overlay -> cpu;
      // (b) switching to text-only Qwen4 while in Layerwise clears auto-enabled Vision=true!
      await page.getByRole('tab', {name: 'Recall policy'}).click();
      await page.locator('[data-recall-quick=qsa]').click();
      await page.locator(`[data-gpu-choice="${cudaGpu.uuid}"]`).uncheck();
      await page.locator(`[data-gpu-choice="${amdGpu.uuid}"]`).check();
      await page.waitForFunction(() => document.querySelector('[data-param=VisionResidency]')?.value === 'cpu');
      await page.locator(`[data-gpu-choice="${amdGpu.uuid}"]`).uncheck();
      await page.locator(`[data-gpu-choice="${cudaGpu.uuid}"]`).check();
      await f('Model').fill('C:/models/qwen4-text.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=Vision]')?.checked === false && document.querySelector('[data-model-health]')?.dataset.state === 'ready');

      // Unsupported arch (muse-glimmer) on PolyStrata clears stale dmtp/DmtpDir/Vision=true in Layerwise!
      await page.locator('[data-recall-quick=legacy]').click();
      await f('Model').fill('C:/models/qwen4-vision.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=SpeculativeMode]')?.value === 'dmtp' && document.querySelector('[data-param=Vision]')?.checked === true);
      await page.locator('[data-recall-quick=qsa]').click();
      await f('Model').fill('C:/models/glimmer.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' && document.querySelector('[data-param=Vision]')?.checked === false);
      assert.equal(await f('DmtpDir').inputValue(), '', 'switching Layerwise Qwen4 -> Glimmer clears stale DmtpDir');

      // BUG-POLY-VISION-AFTER-RELOAD: auto-Vision saved in localStorage must still clear after page.reload() + switch to text-only model (Legacy & Layerwise)!
      await page.locator('[data-recall-quick=legacy]').click();
      await f('Model').fill('C:/models/qwen4-vision.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=Vision]')?.checked === true && document.querySelector('[data-param=SpeculativeMode]')?.value === 'dmtp');
      await page.waitForFunction(() => JSON.parse(localStorage.getItem('kvmem-launch-draft-v2') || '{}').parameters?.Vision === true);
      await page.reload();
      await page.locator('[data-param=Model]').waitFor();
      assert.equal(await f('Vision').isChecked(), true, 'reloaded draft restores Vision=true for Qwen4-vision');
      await f('Model').fill('C:/models/qwen4-text.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=Vision]')?.checked === false && document.querySelector('[data-model-health]')?.dataset.state === 'ready', {timeout: 8000});

      // Same reload test in Layerwise mode:
      await f('Model').fill('C:/models/qwen4-vision.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=Vision]')?.checked === true);
      await page.getByRole('tab', {name: 'Recall policy'}).click();
      await page.locator('[data-recall-quick=qsa]').click();
      await page.waitForFunction(() => JSON.parse(localStorage.getItem('kvmem-launch-draft-v2') || '{}').parameters?.RecallStrategy === 'layerwise');
      await page.reload();
      await page.locator('[data-param=Model]').waitFor();
      assert.equal(await f('Vision').isChecked(), true, 'reloaded Layerwise draft restores Vision=true');
      await f('Model').fill('C:/models/qwen4-text.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=Vision]')?.checked === false && document.querySelector('[data-model-health]')?.dataset.state === 'ready', {timeout: 8000});

      // Dead retry fix: 'unavailable' status retries automatically and resolves qwen4exp.
      await page.getByRole('tab', {name: 'Recall policy'}).click();
      await page.locator('[data-recall-quick=legacy]').click();
      await f('Model').fill('C:/models/retry-unavailable-qwen4.gguf');
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready' && document.querySelector('[data-param=SpeculativeMode]')?.value === 'dmtp', {timeout: 8000});

      // Foreign GPU mismatch on PolyStrata HIP worker when selecting NVIDIA GPU.
      workerGpuBackend = 'hip';
      workerProfile = null;
      await page.locator(`[data-gpu-choice="${cudaGpu.uuid}"]`).uncheck();
      await page.locator(`[data-gpu-choice="${amdGpu.uuid}"]`).check();
      await page.waitForFunction(() => document.querySelector('[data-gpu-limit]')?.hidden === true);
      await page.locator(`[data-gpu-choice="${amdGpu.uuid}"]`).uncheck();
      await page.locator(`[data-gpu-choice="${cudaGpu.uuid}"]`).check();
      await page.waitForFunction(() => document.querySelector('[data-gpu-limit]')?.textContent.includes('AMD GPU'));
      assert.equal(await page.locator('[data-gpu-choice]').first().evaluate(el => el.checkValidity()), false);
      assert.deepEqual(errors, []);
      console.log('PASS: PolyStrata Vision reload/Layerwise cleanup, stale DMTP cleanup, dead retry fix & foreign GPU check');
    } finally {
      await context.close();
    }
  }

  // 2. llama.cpp model-switch stale-state cleanup, auto-adaptation (Vision + DFlash2 + MTP + ReasoningEffort), foreignGpu & DraftModel tooltip.
  {
    const context = await browser.newContext({viewport: {width: 1440, height: 1100}});
    const page = await context.newPage(), errors = [], inspectCalls = [], capCalls = [];
    page.on('pageerror', e => errors.push(e.message));
    const cudaGpu = {uuid: 'GPU-00000000-0000-0000-0000-000000000001', name: 'NVIDIA RTX 3080 Ti', vendor: 'nvidia', memory_mib: 12288};
    const amdGpu = {uuid: 'GPU-30303030303033363030303030303030', name: 'AMD Radeon RX 9070 XT', vendor: 'amd', memory_mib: 16384};
    let llamaGpuBackend = 'cuda';
    await page.route('**/api/launcher/info', r => r.fulfill({json: {
      ...info, gpus: [cudaGpu, amdGpu], status: {state: 'stopped'},
      draft: {schema_version: 1, parameters: {...info.draft.parameters, Backend: 'llamacpp', Model: '', Gpu: cudaGpu.uuid, Vision: true, SpeculativeMode: 'mtp', DraftTokens: 3, DraftPolicy: 'fixed', KvTypeK: 'q8_0', KvTypeV: 'q8_0'}},
    }}));
    await page.route('**/api/launcher/status', r => r.fulfill({json: {state: 'stopped'}}));
    await page.route('**/api/launcher/worker-capabilities', r => {
      const p = r.request().postDataJSON().parameters;
      capCalls.push(p);
      return r.fulfill({json: {
        schema_version: 1, backend: p.Backend, strategy: p.RecallStrategy, requested_worker: p.Worker,
        worker: {path: p.Worker, executable_sha256: 'c'.repeat(64), gpu_backend: llamaGpuBackend}, profile: null,
      }});
    });
    const dflashGlimmer = 'C:/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf';
    await page.route('**/api/launcher/inspect-model', r => {
      const p = r.request().postDataJSON().parameters;
      inspectCalls.push(p);
      const m = String(p.Model || '').toLowerCase();
      if (m.includes('qwen4-35b')) {
        const ready = p.SpeculativeMode === 'none';
        return r.fulfill({json: {schema_version: 1, status: ready ? 'ready' : 'blocked', can_start: ready,
          model: {architecture: 'qwen4exp', vision_auto_ready: false, mtp_auto_path: 'C:/models/mtp.gguf', dflash_auto_path: 'C:/models/draft.gguf'},
          features: {mtp: 'present'}, checks: []}});
      }
      if (m.includes('qwen35-iq3')) {
        return r.fulfill({json: {schema_version: 1, status: p.Vision ? 'blocked' : 'ready', can_start: !p.Vision, model: {architecture: 'qwen35moe', vision_auto_ready: false, dflash_auto_path: null, reasoning_efforts: ['low', 'high', 'xhigh'], default_reasoning_effort: 'high'}, features: {mtp: 'present'}, checks: []}});
      }
      if (m.includes('glimmer-iq3')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'muse-glimmer', vision_auto_ready: true, dflash_auto_path: dflashGlimmer, reasoning_efforts: ['low', 'medium', 'high', 'xhigh'], default_reasoning_effort: 'xhigh'}, features: {mtp: 'absent'}, checks: []}});
      }
      if (m.includes('qwen35-q4')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen35moe', vision_auto_ready: true, dflash_auto_path: null, reasoning_efforts: ['low', 'high', 'xhigh'], default_reasoning_effort: 'high'}, features: {mtp: 'present'}, checks: []}});
      }
      return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'llama', vision_auto_ready: false, dflash_auto_path: null}, features: {mtp: 'absent'}, checks: []}});
    });
    const f = k => page.locator(`[data-param=${k}]`);
    try {
      await page.goto(base + '/monitor/?lang=zh-CN#config');
      await f('Backend').waitFor();
      // DraftModel tooltip uses llama.cpp-specific copy, NOT PolyStrata Inkling 2 / Gemma 4 copy.
      await page.getByRole('tab', {name: '硬件与加速'}).click();
      const draftHelpId = await f('DraftModel').getAttribute('aria-describedby');
      const draftHelpText = await page.locator('#' + draftHelpId).textContent();
      assert.match(draftHelpText, /llama\.cpp DFlash2/);
      assert.equal(/Inkling 2|Gemma 4 Guess/.test(draftHelpText), false, 'llama.cpp tooltip must not mention PolyStrata models');
      // RocmPath forwarded in healthParameters/workerSelection along with Gpu; foreignGpu check works.
      await page.locator('.l-native > summary').click();
      await page.locator('[data-engine-environment] > summary').click();
      assert.equal(await f('RocmPath').isVisible(), true, 'llamacpp exposes RocmPath');
      await f('RocmPath').fill('C:/rocm');
      await page.waitForFunction(() => document.querySelector('[data-param=RocmPath]')?.value === 'C:/rocm');
      // Foreign GPU mismatch: CUDA worker + AMD GPU -> error.
      await page.locator(`[data-gpu-choice="${cudaGpu.uuid}"]`).uncheck();
      await page.locator(`[data-gpu-choice="${amdGpu.uuid}"]`).check();
      await page.waitForFunction(() => document.querySelector('[data-gpu-limit]')?.textContent.includes('NVIDIA'));
      assert.equal(await page.locator('[data-gpu-choice]').first().evaluate(el => el.checkValidity()), false);
      // Switch worker to HIP -> wait for worker-capabilities probe with RocmPath + Gpu, then AMD GPU becomes valid!
      llamaGpuBackend = 'hip';
      const hipProbe = page.waitForResponse(r => r.url().includes('/api/launcher/worker-capabilities') && r.request().postDataJSON().parameters.RocmPath === 'C:/rocm-hip');
      await f('RocmPath').fill('C:/rocm-hip');
      await hipProbe;
      await page.waitForFunction(() => document.querySelector('[data-gpu-limit]')?.hidden === true);
      assert.ok(capCalls.some(c => c.Backend === 'llamacpp' && c.RocmPath === 'C:/rocm-hip' && c.Gpu === amdGpu.uuid));
      // HIP worker + NVIDIA GPU -> flags AMD GPU mismatch!
      await page.locator(`[data-gpu-choice="${amdGpu.uuid}"]`).uncheck();
      await page.locator(`[data-gpu-choice="${cudaGpu.uuid}"]`).check();
      await page.waitForFunction(() => document.querySelector('[data-gpu-limit]')?.textContent.includes('AMD'));
      assert.equal(await page.locator('[data-gpu-choice]').first().evaluate(el => el.checkValidity()), false);
      await page.locator(`[data-gpu-choice="${cudaGpu.uuid}"]`).uncheck();
      await page.locator(`[data-gpu-choice="${amdGpu.uuid}"]`).check();
      await page.waitForFunction(() => document.querySelector('[data-gpu-limit]')?.hidden === true);
      // Model auto-adaptation & stale path cleanup: Qwen3.5-IQ3 -> Glimmer-IQ3 -> Qwen3.5-Q4 -> Plain,
      // including default_reasoning_effort ('high' <-> 'xhigh') and manual override persistence across reload.
      await f('Model').fill('C:/models/Qwen35-IQ3_S.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=Vision]')?.checked === false && document.querySelector('[data-param=ReasoningEffort]')?.value === 'high' && document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('SpeculativeMode').inputValue(), 'mtp');
      assert.ok(inspectCalls.some(c => c.Backend === 'llamacpp' && c.RocmPath === 'C:/rocm-hip' && c.Gpu === amdGpu.uuid));
      await f('Model').fill('C:/models/Muse-Glimmer-IQ3_S.gguf');
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=Vision]')?.checked === true &&
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=ReasoningEffort]')?.value === 'xhigh',
      dflashGlimmer);
      assert.equal(await f('DraftTokens').inputValue(), '5');
      assert.equal(await f('DraftTokens').getAttribute('max'), '15', 'llamacpp DFlash2 DraftTokens max should be 15');
      // Manual ReasoningEffort override persists across re-inspection and reload on the same model.
      await page.getByRole('tab', {name: '思考设置'}).click();
      await f('ReasoningEffort').selectOption('low');
      await page.waitForFunction(() => JSON.parse(localStorage.getItem('kvmem-launch-draft-v2') || '{}').parameters?.ReasoningEffort === 'low');
      await page.reload();
      await f('ReasoningEffort').waitFor({state: 'attached'});
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('ReasoningEffort').inputValue(), 'low', 'manual ReasoningEffort survives reload on same model');
      // Switching to Qwen3.5-Q4 resets manual effort and applies Qwen3.5's default_reasoning_effort ('high') while clearing stale Glimmer Mmproj/DraftModel!
      await f('Mmproj').evaluate(el => { el.value = 'C:/models/mmproj-glimmer.gguf'; el.dispatchEvent(new Event('input', {bubbles: true})); });
      const beforeSwitchIdx = inspectCalls.length;
      await f('Model').fill('C:/models/Qwen35-Q4_K_M.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'mtp' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=Mmproj]')?.value === '' &&
        document.querySelector('[data-param=ReasoningEffort]')?.value === 'high');
      assert.equal(await f('Vision').isChecked(), true);
      assert.equal(await f('DraftTokens').inputValue(), '3');
      const qwenInspects = inspectCalls.slice(beforeSwitchIdx).filter(c => String(c.Model || '').includes('Qwen35-Q4_K_M'));
      assert.ok(qwenInspects.length > 0);
      assert.ok(qwenInspects.every(c => !c.Mmproj && !c.DraftModel), 'stale Glimmer Mmproj/DraftModel must never be sent when inspecting next model');
      // Qwen4 must clear inherited MTP and skip adjacent drafts even with an embedded head.
      await f('Model').fill('C:/models/Qwen4-35B-A3B.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' &&
        document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('DraftTokens').inputValue(), '0');
      assert.equal(await f('DraftModel').inputValue(), '');
      // Fresh default preset ('medium') -> selecting Glimmer directly picks template default 'xhigh'!
      await page.locator('[data-preset=llamacpp-default]').click();
      await f('Model').fill('C:/models/Muse-Glimmer-IQ3_S.gguf');
      await page.waitForFunction(() => document.querySelector('[data-param=ReasoningEffort]')?.value === 'xhigh' && document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2');
      // Switch to plain model with no MTP/dflash/mmproj -> SpeculativeMode falls back to none and Vision disables.
      await f('Model').fill('C:/models/plain-llama.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' &&
        document.querySelector('[data-param=Vision]')?.checked === false);
      assert.equal(await f('DraftTokens').inputValue(), '0');
      assert.deepEqual(errors, []);
      console.log('PASS: llama.cpp auto-adaptation, stale Mmproj/DraftModel cleanup, foreign GPU guard, effort default/sticky & tooltip copy');
    } finally {
      await context.close();
    }
  }

  // 3. llama.cpp speculative auto-cascade: llamacpp-default baseline & click recovery, reload recovery,
  //    multi-GPU skipping dflash2, and full embedded mtp -> external mtp -> dflash2 -> none priority cascade.
  {
    const context = await browser.newContext({viewport: {width: 1440, height: 1100}});
    const page = await context.newPage(), errors = [];
    page.on('pageerror', e => errors.push(e.message));
    const gpu1 = {uuid: 'GPU-00000000-0000-0000-0000-000000000001', name: 'NVIDIA RTX 3080 Ti A', vendor: 'nvidia', memory_mib: 12288};
    const gpu2 = {uuid: 'GPU-00000000-0000-0000-0000-000000000002', name: 'NVIDIA RTX 3080 Ti B', vendor: 'nvidia', memory_mib: 12288};
    const extMtp = 'C:/models/qwen-external-mtp.gguf';
    const dflashGlimmer = 'C:/models/glimmer-drafter.gguf';
    await page.route('**/api/launcher/info', r => r.fulfill({json: {
      ...info, gpus: [gpu1, gpu2], status: {state: 'stopped'},
      draft: {schema_version: 1, parameters: {...info.draft.parameters, Backend: 'llamacpp', Model: '', Gpu: gpu1.uuid, Vision: false, SpeculativeMode: 'none', DraftTokens: 0, DraftPolicy: 'fixed', KvTypeK: 'q8_0', KvTypeV: 'q8_0'}},
    }}));
    await page.route('**/api/launcher/status', r => r.fulfill({json: {state: 'stopped'}}));
    await page.route('**/api/launcher/worker-capabilities', r => {
      const p = r.request().postDataJSON().parameters;
      return r.fulfill({json: {
        schema_version: 1, backend: p.Backend, strategy: p.RecallStrategy, requested_worker: p.Worker,
        worker: {path: p.Worker, executable_sha256: 'd'.repeat(64), gpu_backend: 'cuda'}, profile: null,
      }});
    });
    await page.route('**/api/launcher/inspect-model', r => {
      const p = r.request().postDataJSON().parameters;
      const m = String(p.Model || '').toLowerCase();
      if (m.includes('embedded-mtp')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen35moe', vision_auto_ready: false, mtp_auto_path: extMtp, dflash_auto_path: dflashGlimmer}, features: {mtp: 'present'}, checks: []}});
      }
      if (m.includes('external-mtp')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen35moe', vision_auto_ready: false, mtp_auto_path: extMtp, dflash_auto_path: dflashGlimmer}, features: {mtp: 'absent'}, checks: []}});
      }
      if (m.includes('glimmer-dflash')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'muse-glimmer', vision_auto_ready: true, mtp_auto_path: null, dflash_auto_path: dflashGlimmer}, features: {mtp: 'absent'}, checks: []}});
      }
      return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'llama', vision_auto_ready: false, mtp_auto_path: null, dflash_auto_path: null}, features: {mtp: 'absent'}, checks: []}});
    });
    const f = k => page.locator(`[data-param=${k}]`);
    try {
      await page.goto(base + '/monitor/?lang=en#config');
      await f('Backend').waitFor();
      // Fresh llamacpp-default baseline uses SpeculativeMode=none, DraftTokens=0, Vision=false, Prefill=512.
      await page.locator('[data-preset=llamacpp-default]').click();
      assert.equal(await f('SpeculativeMode').inputValue(), 'none');
      assert.equal(await f('DraftTokens').inputValue(), '0');
      assert.equal(await f('DraftPolicy').inputValue(), 'fixed');
      assert.equal(await f('Vision').isChecked(), false);
      assert.equal(await f('Prefill').inputValue(), '512');

      // Priority 1: embedded MTP beats external MTP and DFlash2.
      await f('Model').fill('C:/models/embedded-mtp.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'mtp' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '3');
      assert.equal(await f('DraftPolicy').inputValue(), 'fixed');

      // Priority 2: external MTP beats DFlash2 when embedded MTP is absent.
      await f('Model').fill('C:/models/external-mtp.gguf');
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'mtp' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '3', extMtp);

      // Priority 3: DFlash2 when neither embedded nor external MTP exists.
      await f('Model').fill('C:/models/glimmer-dflash.gguf');
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '5' &&
        document.querySelector('[data-param=Vision]')?.checked === true, dflashGlimmer);

      // Clicking llamacpp-default while Glimmer+DFlash is active must NOT carry stale DraftModel into MTP;
      // it resets cleanly and re-adapts to dflash2 + dflashGlimmer.
      await page.locator('[data-preset=llamacpp-default]').click();
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '5' &&
        document.querySelector('[data-param=Vision]')?.checked === true, dflashGlimmer);

      // Reload recovery: even a stale saved draft with SpeculativeMode='mtp' + persisted auto DraftModel recovers to dflash2!
      await page.evaluate(draftPath => {
        const saved = JSON.parse(localStorage.getItem('kvmem-launch-draft-v2') || '{}');
        saved.parameters = {...saved.parameters, SpeculativeMode: 'mtp', DraftTokens: 3, DraftModel: draftPath};
        localStorage.setItem('kvmem-launch-draft-v2', JSON.stringify(saved));
      }, dflashGlimmer);
      await page.reload();
      await f('Model').waitFor();
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '5', dflashGlimmer);

      // Multi-GPU guard: selecting 2 GPUs skips dflash2 (max_devices=1) and falls back to none; unchecking re-enables dflash2.
      await page.locator(`[data-gpu-choice="${gpu2.uuid}"]`).check();
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '0');
      await page.locator(`[data-gpu-choice="${gpu2.uuid}"]`).uncheck();
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '5', dflashGlimmer);

      // Priority 4: fallback to none when neither MTP nor DFlash2 exists.
      await f('Model').fill('C:/models/plain-none.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '0');

      // Manual custom draft on reload must NOT be overwritten by auto-cascade.
      const customDraft = 'C:/models/user-custom-draft.gguf';
      await f('Model').fill('C:/models/glimmer-dflash.gguf');
      await page.waitForFunction(expected => document.querySelector('[data-param=DraftModel]')?.value === expected, dflashGlimmer);
      await page.getByRole('tab', {name: 'Hardware & acceleration'}).click();
      await f('DraftModel').fill(customDraft);
      await page.waitForFunction(expected => JSON.parse(localStorage.getItem('kvmem-launch-draft-v2') || '{}').parameters?.DraftModel === expected, customDraft);
      await page.reload();
      await f('DraftModel').waitFor({state: 'attached'});
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('DraftModel').inputValue(), customDraft, 'manual custom DraftModel survives reload without auto-overwrite');
      assert.deepEqual(errors, []);
      console.log('PASS: llama.cpp speculative auto-cascade (preset reset, reload recovery, multi-GPU guard, 4-tier priority & manual draft preservation)');
    } finally {
      await context.close();
    }
  }

  // 4. PolyStrata speculative auto-cascade completions: Inkling 2 dspark_auto_path + manual draft preservation,
  //    Qwen4 dmtp -> embedded mtp -> external mtp_auto_path -> none, and Qwen3.5 external mtp_auto_path -> none.
  {
    const context = await browser.newContext({viewport: {width: 1440, height: 1100}});
    const page = await context.newPage(), errors = [];
    page.on('pageerror', e => errors.push(e.message));
    const cudaGpu = {uuid: 'GPU-00000000-0000-0000-0000-000000000001', name: 'NVIDIA RTX 3080 Ti', vendor: 'nvidia', memory_mib: 12288};
    const dsparkPath = 'C:/models/inkling2-dspark.gguf';
    const qwen4ExtMtp = 'C:/models/qwen4-external-mtp.gguf';
    const qwen35ExtMtp = 'C:/models/qwen35-external-mtp.gguf';
    const baseParams = {
      ...info.draft.parameters, Backend: 'polystrata', Model: '', Worker: 'C:/workers/strata-poly.exe',
      Gpu: cudaGpu.uuid, KvType: 'q8_0', Context: 262144, Budget: 16384, Reserve: 2048, HostMiB: 12288,
      Prefill: 1024, Concurrency: 1, RetainedSessions: 2, MaxTokens: 0, ThinkingMode: 'on',
      BlockTokens: 32, Vision: false, VisionResidency: 'cpu', SpeculativeMode: 'none', DraftTokens: 0, DraftPolicy: 'fixed',
    };
    await page.route('**/api/launcher/info', r => r.fulfill({json: {
      ...info, gpus: [cudaGpu], status: {state: 'stopped'}, draft: {schema_version: 1, parameters: baseParams},
    }}));
    await page.route('**/api/launcher/status', r => r.fulfill({json: {state: 'stopped'}}));
    await page.route('**/api/launcher/worker-capabilities', r => {
      const p = r.request().postDataJSON().parameters;
      return r.fulfill({json: {
        schema_version: 1, backend: p.Backend, strategy: p.RecallStrategy, requested_worker: p.Worker,
        worker: {path: p.Worker, executable_sha256: 'e'.repeat(64), gpu_backend: 'cuda', vision_overlay: true}, profile: null,
      }});
    });
    await page.route('**/api/launcher/inspect-model', r => {
      const p = r.request().postDataJSON().parameters;
      const m = String(p.Model || '').toLowerCase();
      if (m.includes('inkling-with-dspark')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'inkling2_loop', kv_types: ['f16', 'q8_0'], vision_auto_ready: false, dspark_auto_path: dsparkPath}, features: {mtp: 'absent'}, checks: []}});
      }
      if (m.includes('inkling-no-dspark')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'inkling2_loop', kv_types: ['f16', 'q8_0'], vision_auto_ready: false, dspark_auto_path: null}, features: {mtp: 'absent'}, checks: []}});
      }
      if (m.includes('qwen4-dmtp')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen4exp', kv_types: ['f16', 'q8_0'], vision_auto_ready: false, mtp_auto_path: qwen4ExtMtp}, features: {mtp: 'present', dmtp: 'present'}, checks: []}});
      }
      if (m.includes('qwen4-emb-mtp')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen4exp', kv_types: ['f16', 'q8_0'], vision_auto_ready: false, mtp_auto_path: qwen4ExtMtp}, features: {mtp: 'present', dmtp: 'missing'}, checks: []}});
      }
      if (m.includes('qwen4-ext-mtp')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen4exp', kv_types: ['f16', 'q8_0'], vision_auto_ready: false, mtp_auto_path: qwen4ExtMtp}, features: {mtp: p.DraftModel ? 'external' : 'absent', dmtp: 'missing'}, checks: []}});
      }
      if (m.includes('qwen4-plain')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen4exp', kv_types: ['f16', 'q8_0'], vision_auto_ready: false, mtp_auto_path: null}, features: {mtp: 'absent', dmtp: 'missing'}, checks: []}});
      }
      if (m.includes('qwen35-ext-mtp')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen35moe', kv_types: ['f16', 'q8_0'], vision_auto_ready: false, mtp_auto_path: qwen35ExtMtp}, features: {mtp: p.DraftModel ? 'external' : 'absent'}, checks: []}});
      }
      return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen35moe', kv_types: ['f16', 'q8_0'], vision_auto_ready: false, mtp_auto_path: null}, features: {mtp: 'absent'}, checks: []}});
    });
    const f = k => page.locator(`[data-param=${k}]`);
    try {
      await page.goto(base + '/monitor/?lang=en#config');
      await f('Model').waitFor();

      // Inkling 2 with adjacent dSpark GGUF auto-selects MTP + dSpark path + adaptive 3.
      await f('Model').fill('C:/models/inkling-with-dspark.gguf');
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'mtp' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '3' &&
        document.querySelector('[data-param=DraftPolicy]')?.value === 'adaptive', dsparkPath);

      // Reload with auto-filled dSpark stays healthy, and switching to Inkling 2 without dSpark cleanly falls back to none.
      await page.waitForFunction(expected => JSON.parse(localStorage.getItem('kvmem-launch-draft-v2') || '{}').parameters?.DraftModel === expected, dsparkPath);
      await page.reload();
      await f('Model').waitFor();
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('DraftModel').inputValue(), dsparkPath);
      await f('Model').fill('C:/models/inkling-no-dspark.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '0');

      // Manual Inkling 2 draft path is NEVER overwritten by dspark_auto_path.
      const manualDspark = 'C:/models/manual-dspark.gguf';
      await f('Model').fill('C:/models/inkling-with-dspark.gguf');
      await page.waitForFunction(expected => document.querySelector('[data-param=DraftModel]')?.value === expected, dsparkPath);
      await page.getByRole('tab', {name: 'Hardware & acceleration'}).click();
      await f('DraftModel').fill(manualDspark);
      await page.waitForFunction(expected => JSON.parse(localStorage.getItem('kvmem-launch-draft-v2') || '{}').parameters?.DraftModel === expected, manualDspark);
      await page.reload();
      await f('DraftModel').waitFor({state: 'attached'});
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('DraftModel').inputValue(), manualDspark, 'manual PolyStrata DraftModel must not be overwritten');

      // Qwen4 full cascade: dmtp -> embedded mtp -> external mtp_auto_path -> none.
      await f('Model').fill('C:/models/qwen4-dmtp.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dmtp' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '7' &&
        document.querySelector('[data-param=DmtpDir]')?.value === 'auto');
      await f('Model').fill('C:/models/qwen4-emb-mtp.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'mtp' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '3' &&
        document.querySelector('[data-param=DmtpDir]')?.value === '');
      await f('Model').fill('C:/models/qwen4-ext-mtp.gguf');
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'mtp' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '3' &&
        document.querySelector('[data-param=DraftPolicy]')?.value === 'adaptive', qwen4ExtMtp);
      await f('Model').fill('C:/models/qwen4-plain.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '0');

      // Qwen3.5 external mtp_auto_path -> none cascade.
      await f('Model').fill('C:/models/qwen35-ext-mtp.gguf');
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'mtp' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '3', qwen35ExtMtp);
      await f('Model').fill('C:/models/qwen35-plain.gguf');
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' &&
        document.querySelector('[data-param=DraftModel]')?.value === '' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '0');

      assert.deepEqual(errors, []);
      console.log('PASS: PolyStrata speculative auto-cascade (Inkling2 dSpark + reload + manual guard, Qwen4/Qwen3.5 external MTP -> none)');
    } finally {
      await context.close();
    }
  }

  // 5. Glimmer 1M preset (P2-1 stale DraftModel clearing + P2-2 preserve dflash2(15) when no adjacent dflash exists)
  //    and P3-2 saved/shared templates preserving explicit SpeculativeMode: 'none'.
  {
    const context = await browser.newContext({viewport: {width: 1440, height: 1100}});
    const page = await context.newPage(), errors = [];
    page.on('pageerror', e => errors.push(e.message));
    const gpu1 = {uuid: 'GPU-00000000-0000-0000-0000-000000000001', name: 'NVIDIA RTX 3080 Ti A', vendor: 'nvidia', memory_mib: 12288};
    const gpu2 = {uuid: 'GPU-00000000-0000-0000-0000-000000000002', name: 'NVIDIA RTX 3080 Ti B', vendor: 'nvidia', memory_mib: 12288};
    const dflashGlimmer = 'C:/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf';
    const staleMtpDraft = 'C:/models/mtp-Qwen4-35B-A3B-Q8_0.gguf';
    const sharedTemplates = [
      {
        id: 'shared-llama-none',
        name: 'Shared llama no-spec',
        description: 'Explicitly disables speculative decoding',
        draft: {
          version: 2,
          parameters: {
            Backend: 'llamacpp',
            Model: 'C:/models/qwen38-embedded-mtp.gguf',
            Worker: '',
            Gpu: gpu1.uuid,
            Context: 65536, Budget: 16384, Reserve: 2048, HostMiB: 12288, Prefill: 512, MaxTokens: 0,
            Port: 18200, ListenHost: '127.0.0.1', Concurrency: 1, RetainedSessions: 1,
            KvTypeK: 'q8_0', KvTypeV: 'q8_0', ThinkingMode: 'on', ReasoningEffort: 'medium',
            SpeculativeMode: 'none', DraftTokens: 0, DraftPolicy: 'fixed', Vision: false,
            TensorSplit: [], StageLayers: [], WorkerArgs: [],
          },
          raw: {TensorSplit: '', StageLayers: '', WorkerArgs: '[]'},
        },
      },
      {
        id: 'shared-poly-none',
        name: 'Shared poly no-spec',
        description: 'Explicitly disables PolyStrata DMTP/MTP',
        draft: {
          version: 2,
          parameters: {
            Backend: 'polystrata',
            Model: 'C:/models/qwen4-dmtp.gguf',
            Worker: 'C:/workers/strata-poly.exe',
            Gpu: gpu1.uuid,
            Context: 262144, Budget: 16384, Reserve: 2048, HostMiB: 12288, Prefill: 1024, MaxTokens: 0,
            Port: 18200, ListenHost: '127.0.0.1', KvType: 'q8_0', BlockTokens: 32, Concurrency: 1, RetainedSessions: 2,
            ThinkingMode: 'on', ReasoningEffort: 'medium',
            SpeculativeMode: 'none', DraftTokens: 0, DraftPolicy: 'fixed', Vision: false,
            TensorSplit: [], StageLayers: [], WorkerArgs: [],
          },
          raw: {TensorSplit: '', StageLayers: '', WorkerArgs: '[]'},
        },
      },
    ];
    await page.route('**/api/launcher/info', r => r.fulfill({json: {
      ...info, gpus: [gpu1, gpu2], shared_templates: true, status: {state: 'stopped'},
      draft: {schema_version: 1, parameters: {
        ...info.draft.parameters, Backend: 'llamacpp', Model: 'C:/models/glimmer-with-dflash.gguf',
        Gpu: gpu1.uuid, Vision: false, SpeculativeMode: 'none', DraftTokens: 0, DraftPolicy: 'fixed', KvTypeK: 'q8_0', KvTypeV: 'q8_0',
      }},
    }}));
    await page.route('**/api/launcher/status', r => r.fulfill({json: {state: 'stopped'}}));
    await page.route('**/api/launcher/templates', r => r.fulfill({json: {templates: sharedTemplates}}));
    await page.route('**/api/launcher/worker-capabilities', r => {
      const p = r.request().postDataJSON().parameters;
      return r.fulfill({json: {
        schema_version: 1, backend: p.Backend, strategy: p.RecallStrategy, requested_worker: p.Worker,
        worker: {path: p.Worker, executable_sha256: 'f'.repeat(64), gpu_backend: 'cuda', vision_overlay: true}, profile: null,
      }});
    });
    await page.route('**/api/launcher/inspect-model', r => {
      const p = r.request().postDataJSON().parameters;
      const m = String(p.Model || '').toLowerCase();
      if (p.Backend === 'polystrata' && m.includes('qwen4-dmtp')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen4exp', kv_types: ['f16', 'q8_0'], vision_auto_ready: false}, features: {mtp: 'present', dmtp: 'present'}, checks: []}});
      }
      if (m.includes('glimmer-with-dflash')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'muse-glimmer', vision_auto_ready: false, dflash_auto_path: dflashGlimmer}, features: {mtp: 'absent'}, checks: []}});
      }
      if (m.includes('glimmer-no-dflash')) {
        const missingDraft = p.SpeculativeMode === 'dflash2' && !p.DraftModel;
        return r.fulfill({json: {
          schema_version: 1, status: missingDraft ? 'blocked' : 'ready', can_start: !missingDraft,
          model: {architecture: 'muse-glimmer', vision_auto_ready: false, dflash_auto_path: null},
          features: {mtp: 'absent'},
          checks: missingDraft ? [{code: 'llama_dflash2_draft_missing', layer: 'config', status: 'error', zh: '需要选择 DFlash2 草稿 GGUF', en: 'Select a compatible DFlash2 draft GGUF', fix: 'disable_speculative'}] : [],
        }});
      }
      if (m.includes('qwen38-embedded-mtp')) {
        return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'qwen35moe', vision_auto_ready: false, dflash_auto_path: null}, features: {mtp: 'present'}, checks: []}});
      }
      return r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {architecture: 'llama', vision_auto_ready: false, dflash_auto_path: null}, features: {mtp: 'absent'}, checks: []}});
    });
    const f = k => page.locator(`[data-param=${k}]`);
    try {
      await page.goto(base + '/monitor/?lang=en#config');
      await f('Model').waitFor();
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected, dflashGlimmer);

      // P2-1: Put an incompatible stale DraftModel (mtp-Qwen4) in DraftModel, then click llamacpp-glimmer-1m.
      // It MUST clear the stale DraftModel, auto-fill Glimmer's adjacent dflash GGUF, and preserve DraftTokens = 15!
      await page.getByRole('tab', {name: 'Hardware & acceleration'}).click();
      await f('DraftModel').fill(staleMtpDraft);
      assert.equal(await f('DraftModel').inputValue(), staleMtpDraft);
      await page.locator('[data-preset=llamacpp-glimmer-1m]').click();
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=Context]')?.value === '1048576' &&
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected &&
        document.querySelector('[data-param=DraftTokens]')?.value === '15', dflashGlimmer);

      // P2-2: Clicking llamacpp-glimmer-1m on a model WITHOUT an adjacent dflash GGUF preserves
      // SpeculativeMode='dflash2', DraftTokens='15', and keeps DraftModel enabled for manual selection!
      await f('Model').fill('C:/models/glimmer-no-dflash.gguf');
      await page.locator('[data-preset=llamacpp-glimmer-1m]').click();
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'blocked');
      assert.equal(await f('SpeculativeMode').inputValue(), 'dflash2', 'Glimmer 1M preset preserves dflash2 when no adjacent draft exists');
      assert.equal(await f('DraftTokens').inputValue(), '15', 'Glimmer 1M preset preserves DraftTokens=15');
      assert.equal(await f('DraftModel').inputValue(), '', 'DraftModel starts empty for manual pick');
      assert.equal(await f('DraftModel').isDisabled(), false, 'DraftModel remains enabled so user can select a draft from another folder');

      // Multi-GPU still overrides dflash2 (max_devices=1) to none; switching back to single GPU + preset restores dflash2(15).
      await page.locator(`[data-gpu-choice="${gpu2.uuid}"]`).check();
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'none' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '0');
      await page.locator(`[data-gpu-choice="${gpu2.uuid}"]`).uncheck();

      // Clicking llamacpp-glimmer-1m on an embedded-MTP model still cascades cleanly to mtp(3).
      await f('Model').fill('C:/models/qwen38-embedded-mtp.gguf');
      await page.locator('[data-preset=llamacpp-glimmer-1m]').click();
      await page.waitForFunction(() =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'mtp' &&
        document.querySelector('[data-param=DraftTokens]')?.value === '3' &&
        document.querySelector('[data-param=DraftModel]')?.value === '');

      // P3-2 (Personal saved template): Save Glimmer-with-dflash with explicit SpeculativeMode='none',
      // re-enable dflash2, apply saved template -> MUST keep SpeculativeMode='none' after inspection settles!
      await f('Model').fill('C:/models/glimmer-with-dflash.gguf');
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected, dflashGlimmer);
      await page.getByRole('tab', {name: 'Hardware & acceleration'}).click();
      await f('SpeculativeMode').selectOption('none');
      await page.locator('[data-action=template]').click();
      await page.locator('[data-template-name]').fill('Glimmer No Spec');
      await page.locator('[data-template-confirm]').click();
      await page.locator('[data-template-tab=builtin]').click();
      await page.locator('[data-preset=llamacpp-default]').click();
      await page.waitForFunction(() => document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2');
      await page.locator('[data-template-tab=mine]').click();
      await page.locator('[data-apply-template]').first().click();
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('SpeculativeMode').inputValue(), 'none', 'saved personal template with SpeculativeMode=none is not overridden by DFlash2 auto-cascade');

      // P3-2 (Shared template on llama.cpp embedded MTP): applying shared template with SpeculativeMode='none' keeps 'none'!
      await page.locator('[data-template-tab=shared]').click();
      await page.locator('[data-apply-template="shared-shared-llama-none"]').click();
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('Model').inputValue(), 'C:/models/qwen38-embedded-mtp.gguf');
      assert.equal(await f('SpeculativeMode').inputValue(), 'none', 'shared llama.cpp template with SpeculativeMode=none is not overridden by embedded MTP');

      // Switching away to a different model resumes normal auto-cascade cleanly.
      await f('Model').fill('C:/models/glimmer-with-dflash.gguf');
      await page.waitForFunction(expected =>
        document.querySelector('[data-param=SpeculativeMode]')?.value === 'dflash2' &&
        document.querySelector('[data-param=DraftModel]')?.value === expected, dflashGlimmer);

      // P3-2 (Shared template on PolyStrata DMTP model): explicit SpeculativeMode='none' stays 'none'!
      await f('Backend').selectOption('polystrata');
      await page.locator('[data-template-tab=shared]').click();
      await page.locator('[data-apply-template="shared-shared-poly-none"]').click();
      await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready');
      assert.equal(await f('Model').inputValue(), 'C:/models/qwen4-dmtp.gguf');
      assert.equal(await f('SpeculativeMode').inputValue(), 'none', 'shared PolyStrata template with SpeculativeMode=none is not overridden by DMTP auto-cascade');

      assert.deepEqual(errors, []);
      console.log('PASS: Glimmer 1M preset stale-draft cleanup & dflash2(15) preservation, plus saved/shared template explicit SpeculativeMode=none');
    } finally {
      await context.close();
    }
  }
};
