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
          model: {architecture: 'qwen4exp', vision_auto_ready: false, dflash_auto_path: 'C:/models/draft.gguf'}, features: {mtp: 'present'}, checks: []}});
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
};
