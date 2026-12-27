/* Standalone offline Playwright & static checks for Experimental Layerwise recall labels,
 * guardrails, SealKV QSA highlight/cleanup, HIP CUDA-only reason, Tab-0 switch_to_legacy,
 * and lightweight Chat UI binary-thinking guard. No GPU, model or native worker needed. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const root = path.resolve(__dirname, '..');
const profiles = JSON.parse(fs.readFileSync(path.join(root, 'scripts/speculative-capabilities.json'), 'utf8'));
const capabilities = JSON.parse(fs.readFileSync(path.join(root, 'scripts/launcher-capabilities.json'), 'utf8')).backends;

// 1. Static verification of Chat UI binary-thinking guard & radiance label in ui/lightweight/+page.svelte.
{
  const svelte = fs.readFileSync(path.join(__dirname, 'lightweight/+page.svelte'), 'utf8');
  assert.match(svelte, /radiance:\s*"Radiance"/, 'backendLabel includes Radiance');
  assert.match(svelte, /Array\.isArray\(ctx\.capabilities\?\.efforts\)/, 'chat UI guards reasoning_effort with ctx.capabilities?.efforts');
  assert.match(svelte, /efforts\.includes\("xhigh"\)\s*\?\s*"xhigh"\s*:\s*efforts\[efforts\.length - 1\]/, 'chat UI picks valid effort fallback');
  assert.match(svelte, /else \{\s*delete n\.reasoning_effort;\s*\}/, 'chat UI omits reasoning_effort when efforts is empty');
  console.log('PASS: Chat UI binary-thinking guard and radiance label verified');
}

const cudaGpu = {uuid: 'GPU-00000000-0000-0000-0000-000000000001', name: 'NVIDIA RTX 3080 Ti', vendor: 'nvidia', memory_mib: 12288};
const amdGpu = {uuid: 'GPU-30303030303033363030303030303030', name: 'AMD Radeon RX 9070 XT', vendor: 'amd', memory_mib: 16384};
const baseParams = {
  Backend: 'polystrata', Model: 'C:/models/qwen4-vision.gguf', Worker: 'C:/workers/strata-poly.exe',
  Gpu: cudaGpu.uuid, KvType: 'q8_0', Context: 262144, Budget: 16384, Reserve: 2048,
  HostMiB: 12288, Prefill: 1024, RetainedSessions: 2, MaxTokens: 0, ThinkingMode: 'on',
  BlockTokens: 32, SpeculativeMode: 'none', DraftTokens: 0, DraftPolicy: 'fixed',
  QueryScorer: 'page-softmax', GraphAlpha: 0.2,
};

let runtime = {state: 'stopped'};
const server = http.createServer((req, res) => {
  const pathname = new URL(req.url, 'http://localhost').pathname;
  const json = (value, code = 200) => {
    res.writeHead(code, {'Content-Type': 'application/json'});
    res.end(JSON.stringify(value));
  };
  if (pathname === '/api/launcher/info') {
    return json({
      token: 'offline', backends: Object.keys(capabilities), backend_capabilities: capabilities,
      speculative_capabilities: profiles, workers: {},
      native_options: Object.fromEntries(Object.keys(capabilities).map(b => [b, []])),
      backend_root: 'C:/fixture', platform: 'windows', native_picker: false,
      script_export_version: 0, query_scoring_version: 2, recall_strategy_version: 1,
      kv_cache_version: 1, model_inspection_version: 1, worker_capabilities_version: 1,
      budget_adjustment: false, gpus: [cudaGpu, amdGpu],
      draft: {schema_version: 1, parameters: baseParams}, status: runtime,
    });
  }
  if (pathname === '/api/launcher/status') return json(runtime);
  if (pathname === '/api/launcher/model-directories') return json({directories: []});
  if (pathname.startsWith('/api/')) return json({error: 'Unexpected unmocked API: ' + pathname}, 400);
  if (!pathname.startsWith('/monitor/')) return json({error: 'Not found'}, 404);
  const target = path.resolve(root, 'ui', pathname.slice(1));
  if (!target.startsWith(path.join(root, 'ui') + path.sep)) return json({}, 404);
  const file = pathname.endsWith('/') ? path.join(target, 'index.html') : target;
  try {
    res.writeHead(200, {'Content-Type': {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.woff2': 'font/woff2'}[path.extname(file)] || 'application/octet-stream'});
    res.end(fs.readFileSync(file));
  } catch {
    json({}, 404);
  }
});

let browser;
(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const base = 'http://127.0.0.1:' + server.address().port;
  browser = await chromium.launch({headless: true, ...(process.env.CHROMIUM ? {executablePath: process.env.CHROMIUM} : {}), args: ['--disable-gpu']});
  const context = await browser.newContext({viewport: {width: 1440, height: 1100}});
  const page = await context.newPage(), errors = [];
  page.on('pageerror', e => errors.push(e.message));

  let workerGpuBackend = 'cuda';
  let workerProfile = {
    available: true, model_architectures: ['qwen4exp'], max_concurrency: 1, max_devices: 1,
    kv_formats: ['f16', 'q8_0', 'sk4v4', 'sk4v2'], minimum_reserve_blocks: 3,
    qsa_indexer: true, indexer_half_life: true, working_set_pins: true, dynamic_pin_budget: true,
    vision_residency: ['cpu', 'resident', 'overlay'],
    speculative: {none: {available: true}, mtp: {available: true, max_draft_tokens: 3, adaptive: true, history_policies: ['first-layer'], default_history_policy: 'first-layer'}},
  };
  let backendLayerwiseCheck = false;

  await page.route('**/api/launcher/worker-capabilities', r => {
    const p = r.request().postDataJSON().parameters;
    return r.fulfill({json: {
      schema_version: 1, backend: p.Backend, strategy: p.RecallStrategy, requested_worker: p.Worker,
      worker: {path: p.Worker, executable_sha256: 'b'.repeat(64), gpu_backend: workerGpuBackend, vision_overlay: workerGpuBackend === 'cuda'},
      profile: p.Backend === 'polystrata' ? workerProfile : null,
    }});
  });
  await page.route('**/api/launcher/inspect-model', r => {
    const p = r.request().postDataJSON().parameters;
    const m = String(p.Model || '').toLowerCase();
    if (m.includes('gemma4')) {
      const checks = backendLayerwiseCheck && p.RecallStrategy === 'layerwise'
        ? [{code: 'layerwise_model_arch_unsupported', layer: 'worker', status: 'error', zh: '分层召回仅支持 qwen4exp', en: 'Layerwise recall supports only qwen4exp', detail: 'actual=gemma4', fix: 'use_legacy_recall'}]
        : [];
      return r.fulfill({json: {
        schema_version: 1, status: checks.length ? 'blocked' : 'ready', can_start: !checks.length,
        model: {architecture: 'gemma4', kv_types: ['f16', 'int8']}, features: {mtp: 'unsupported'}, checks,
      }});
    }
    return r.fulfill({json: {
      schema_version: 1, status: 'ready', can_start: true,
      model: {architecture: 'qwen4exp', kv_types: ['f16', 'q8_0', 'sk4v4', 'sk4v2'], vision_auto_ready: true, vision_overlay_supported: workerGpuBackend === 'cuda'},
      features: {mtp: 'present', dmtp: 'present', vision: 'present'}, checks: [],
    }});
  });
  await page.route('**/api/launcher/preview', r => r.fulfill({json: {
    argv: ['strata-poly.exe'], environment: {}, preflight: {port: 18200, port_available: true},
    resolved_scoring: {strategy: 'layerwise', query_scorer: 'qsa_indexer', prefill_scorer: 'indexer_raw', indexer_half_life: 4096},
  }}));

  const f = k => page.locator(`[data-param=${k}]`);
  try {
    await page.goto(base + '/monitor/?lang=zh-CN#config');
    await page.waitForFunction(() => document.querySelector('[data-param=RecallStrategy]')?.dataset.capabilityState === 'ready');

    // 2. CN Experimental labels on PolyStrata quick cards & generic RecallStrategy select.
    await page.getByRole('tab', {name: '召回策略'}).click();
    assert.match(await page.locator('[data-recall-quick=mean]').textContent(), /Layerwise · Mean-K（实验）/);
    assert.match(await page.locator('[data-recall-quick=qsa]').textContent(), /Layerwise · QSA（实验）/);
    assert.match(await page.locator('[data-param=RecallStrategy] option[value=layerwise]').textContent(), /分层召回 · 当前层 Q（实验）/);

    // 3. SealKV auto-select highlights Layerwise QSA (4096 half-life) and clears stale DmtpDir & DraftPolicy.
    await page.getByRole('tab', {name: '缓存与历史'}).click();
    await page.waitForFunction(() => document.querySelector('[data-param=SpeculativeMode]')?.value === 'dmtp');
    assert.equal(await f('DmtpDir').inputValue(), 'auto');
    await f('KvType').selectOption('sk4v4');
    await page.getByRole('tab', {name: '召回策略'}).click();
    assert.equal(await page.locator('[data-recall-quick=qsa]').getAttribute('aria-pressed'), 'true', 'SealKV highlights Layerwise QSA card');
    assert.equal(await f('LayerwiseIndexerHalfLife').inputValue(), '4096');
    assert.equal(await f('DmtpDir').inputValue(), '', 'SealKV clears stale DmtpDir');
    assert.equal(await f('DraftPolicy').inputValue(), 'fixed', 'SealKV resets DraftPolicy to fixed');

    // 4. Check configuration summary shows 分层召回（实验） in CN and Layerwise (Experimental) in EN.
    await page.locator('[data-action=preview]').click();
    await page.locator('[data-check-summary]').filter({hasText: '通过'}).waitFor();
    assert.match(await page.locator('[data-dialog=check]').textContent(), /分层召回（实验）/);
    await page.locator('[data-dialog=check] [data-dialog-close]').click();

    await page.locator('[data-language-select]').selectOption('en');
    await page.waitForFunction(() => document.querySelector('[data-param=RecallStrategy]')?.dataset.capabilityState === 'ready');
    await page.getByRole('tab', {name: 'Recall policy'}).click();
    assert.match(await page.locator('[data-recall-quick=mean]').textContent(), /Layerwise · Mean-K \(Experimental\)/);
    assert.match(await page.locator('[data-recall-quick=qsa]').textContent(), /Layerwise · QSA \(Experimental\)/);
    assert.match(await page.locator('[data-param=RecallStrategy] option[value=layerwise]').textContent(), /Layerwise recall · current-layer Q \(Experimental\)/);
    await page.locator('[data-action=preview]').click();
    await page.locator('[data-check-summary]').filter({hasText: 'passed'}).waitFor();
    assert.match(await page.locator('[data-dialog=check]').textContent(), /Layerwise \(Experimental\)/);
    await page.locator('[data-dialog=check] [data-dialog-close]').click();

    // 5. Running service details display Layerwise (Experimental).
    runtime = {state: 'ready', instance: 'lw-exp-run', active_config: {schema_version: 1, parameters: {...baseParams, RecallStrategy: 'layerwise'}}, effective_scoring: {strategy: 'layerwise'}};
    await page.waitForFunction(() => document.querySelector('[data-runtime-details]')?.textContent.includes('Layerwise (Experimental)'));
    runtime = {state: 'stopped'};
    await page.locator('[data-running-config]').waitFor({state: 'detached'});

    // 6. Tab-0 health banner surfaces blocked warning + one-click switch_to_legacy when switching to non-Qwen4 under Layerwise (both UI-only & backend fix='use_legacy_recall', including SealKV reset).
    await page.getByRole('tab', {name: 'Cache & history'}).click();
    await f('KvType').selectOption('sk4v4');
    await f('Model').fill('C:/models/gemma4.gguf');
    await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'blocked');
    assert.equal(await page.locator('[data-action=start]').isDisabled(), true);
    assert.equal(await page.locator('[data-health-fix=switch_to_legacy]').isVisible(), true);
    await page.locator('[data-health-fix=switch_to_legacy]').click();
    await page.waitForFunction(() => document.querySelector('[data-param=RecallStrategy]')?.value === 'legacy' && document.querySelector('[data-model-health]')?.dataset.state === 'ready');
    assert.notEqual(await f('KvType').inputValue(), 'sk4v4', 'switching from SealKV to Legacy replaces SealKV format');
    assert.equal(await page.locator('[data-action=start]').isEnabled(), true);

    // Also test backend-returned fix='use_legacy_recall' renders switch_to_legacy cleanly without duplicate issues.
    backendLayerwiseCheck = true;
    await f('Model').fill('C:/models/qwen4-vision.gguf');
    await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'ready');
    await page.getByRole('tab', {name: 'Recall policy'}).click();
    await page.locator('[data-recall-quick=qsa]').click();
    await page.getByRole('tab', {name: 'Cache & history'}).click();
    await f('Model').fill('C:/models/gemma4.gguf');
    await page.waitForFunction(() => document.querySelector('[data-model-health]')?.dataset.state === 'blocked');
    assert.equal(await page.locator('[data-model-health] .l-health-issue').count(), 1, 'no duplicate layerwise error lines');
    assert.equal(await page.locator('[data-health-fix=switch_to_legacy]').isVisible(), true);
    await page.locator('[data-health-fix=switch_to_legacy]').click();
    await page.waitForFunction(() => document.querySelector('[data-param=RecallStrategy]')?.value === 'legacy' && document.querySelector('[data-model-health]')?.dataset.state === 'ready');

    // 7. Real AMD HIP PolyStrata worker (profile=null -> capabilityState='unsupported', gpu_backend='hip')
    //    must show the specific CUDA + Qwen4 explanation rather than generic unsupported!
    backendLayerwiseCheck = false;
    await f('Model').fill('C:/models/qwen4-vision.gguf');
    workerGpuBackend = 'hip';
    workerProfile = null;
    await page.locator(`[data-gpu-choice="${cudaGpu.uuid}"]`).uncheck();
    await page.locator(`[data-gpu-choice="${amdGpu.uuid}"]`).check();
    await f('Worker').evaluate(el => { el.value = 'C:/workers/strata-poly-hip.exe'; el.dispatchEvent(new Event('input', {bubbles: true})); });
    await page.waitForFunction(() => document.querySelector('[data-param=RecallStrategy]')?.dataset.capabilityState === 'unsupported');
    await page.getByRole('tab', {name: 'Recall policy'}).click();
    await page.waitForFunction(() => document.querySelector('[data-recall-summary]')?.textContent.includes('one CUDA GPU'));
    assert.match(await page.locator('[data-recall-summary]').textContent(), /one CUDA GPU and a compatible Qwen4 model/);

    // 8. Preset checks: ninfer-layerwise has Experimental label (EN & CN), llamacpp-layerwise is removed.
    await f('Backend').selectOption('ninfer');
    assert.match(await page.locator('[data-preset=ninfer-layerwise]').textContent(), /Layerwise \(Experimental\)/);
    await page.locator('[data-language-select]').selectOption('zh-CN');
    assert.match(await page.locator('[data-preset=ninfer-layerwise]').textContent(), /分层召回（实验）/);
    await f('Backend').selectOption('llamacpp');
    assert.equal(await page.locator('[data-preset=llamacpp-layerwise]').count(), 0);
    assert.deepEqual(await page.locator('[data-preset]').evaluateAll(nodes => nodes.map(n => n.dataset.preset)), ['llamacpp-default', 'llamacpp-glimmer-1m']);

    assert.deepEqual(errors, []);
    console.log('PASS: Experimental Layerwise labels (CN/EN), llamacpp-layerwise removal, HIP CUDA-only reason, SealKV highlight/cleanup & Tab-0 switch_to_legacy');
  } finally {
    await context.close();
  }

  // 9. Multi-backend package (e.g. dual-backend llamacpp + polystrata) hides uninstalled backends,
  //    falls back from a stale ninfer draft, and preserves stored ninfer drafts/templates in localStorage.
  {
    const dualCtx = await browser.newContext({viewport: {width: 1440, height: 1000}});
    const dualPage = await dualCtx.newPage(), dualErrors = [];
    dualPage.on('pageerror', e => dualErrors.push(e.message));
    const staleNinferDraft = {version: 2, parameters: {Backend: 'ninfer', Model: 'C:/models/stale.ninfer', Context: 65536}, raw: {}};
    const staleNinferTpl = {id: 'ninfer-tpl-1', name: 'Saved NInfer', draft: staleNinferDraft};
    await dualPage.addInitScript(({draft, tpl}) => {
      localStorage.setItem('kvmem-launch-draft-v2', JSON.stringify(draft));
      localStorage.setItem('kvmem-launch-backends-v1', JSON.stringify({ninfer: draft}));
      localStorage.setItem('kvmem-launch-templates-v1', JSON.stringify([tpl]));
    }, {draft: staleNinferDraft, tpl: staleNinferTpl});
    await dualPage.route('**/api/launcher/info', r => r.fulfill({json: {
      token: 'offline', backends: ['llamacpp', 'polystrata'], backend_capabilities: capabilities,
      speculative_capabilities: profiles, workers: {},
      native_options: {llamacpp: [], polystrata: []},
      backend_root: 'C:/fixture', platform: 'windows', native_picker: false,
      script_export_version: 0, query_scoring_version: 2, recall_strategy_version: 1,
      kv_cache_version: 1, model_inspection_version: 1, worker_capabilities_version: 1,
      budget_adjustment: false, gpus: [cudaGpu],
      draft: {schema_version: 1, parameters: {...baseParams, Backend: 'llamacpp', Model: ''}}, status: {state: 'stopped'},
    }}));
    await dualPage.route('**/api/launcher/status', r => r.fulfill({json: {state: 'stopped'}}));
    await dualPage.route('**/api/launcher/worker-capabilities', r => {
      const p = r.request().postDataJSON().parameters;
      return r.fulfill({json: {schema_version: 1, backend: p.Backend, strategy: p.RecallStrategy, requested_worker: p.Worker, worker: {path: p.Worker, executable_sha256: 'c'.repeat(64)}, profile: null}});
    });
    try {
      await dualPage.goto(base + '/monitor/?lang=zh-CN#config');
      await dualPage.locator('[data-param=Backend]').waitFor();
      assert.equal(await dualPage.locator('[data-param=Backend]').inputValue(), 'llamacpp', 'stale ninfer draft falls back to installed llamacpp');
      const optValues = await dualPage.locator('[data-param=Backend] option').evaluateAll(items => items.map(o => o.value));
      const optTexts = await dualPage.locator('[data-param=Backend] option').allTextContents();
      assert.deepEqual(optValues, ['llamacpp', 'polystrata'], 'only installed backends are shown');
      assert.ok(optTexts.every(text => !text.includes('未安装') && !text.includes('not installed')), 'no uninstalled backend labels shown');
      // Edit draft and verify stale ninfer per-backend draft and personal template remain preserved in localStorage.
      await dualPage.locator('[data-param=Context]').fill('131072');
      await dualPage.waitForFunction(() => JSON.parse(localStorage.getItem('kvmem-launch-draft-v2') || '{}').parameters?.Context === 131072);
      assert.deepEqual(
        await dualPage.evaluate(() => JSON.parse(localStorage.getItem('kvmem-launch-backends-v1') || '{}').ninfer),
        staleNinferDraft,
        'stored ninfer per-backend draft stays preserved in localStorage'
      );
      assert.deepEqual(
        await dualPage.evaluate(() => JSON.parse(localStorage.getItem('kvmem-launch-templates-v1') || '[]')),
        [staleNinferTpl],
        'stored ninfer personal template stays preserved in localStorage'
      );
      assert.deepEqual(dualErrors, []);
      console.log('PASS: Dual-backend release shows only installed backends and preserves uninstalled localStorage drafts/templates');
    } finally {
      await dualCtx.close();
    }
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(async () => {
  if (browser) await browser.close();
  server.close();
});
