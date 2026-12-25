/* Browser regressions for Recent Models per-item delete popover, click isolation,
 * active-model safety, reload persistence, running-config lock & responsive layout. */
const assert = require('node:assert/strict');

module.exports = async function recentModelsBrowserChecks({browser, base, info}) {
  const context = await browser.newContext({viewport: {width: 1440, height: 1000}});
  const page = await context.newPage(), errors = [];
  page.on('pageerror', e => errors.push(e.message));
  const gpu = {uuid: 'GPU-recent-fixture', name: 'NVIDIA RTX 3080 Ti', vendor: 'nvidia', memory_mib: 12288};
  let runtime = {state: 'stopped'};
  const aPath = 'C:/alpha/qwen4.gguf', bPath = 'C:/beta/qwen4.gguf', cPath = 'C:/gamma/glimmer.gguf';
  const polyPath = 'C:/poly/qwen4.gguf';
  await page.route('**/api/launcher/info', r => r.fulfill({json: {
    ...info, gpus: [gpu], status: runtime,
    draft: {schema_version: 1, parameters: {...info.draft.parameters, Backend: 'llamacpp', Model: cPath, Gpu: gpu.uuid}},
  }}));
  await page.route('**/api/launcher/status', r => r.fulfill({json: runtime}));
  await page.route('**/api/launcher/inspect-model', r => r.fulfill({json: {schema_version: 1, status: 'ready', can_start: true, model: {}, features: {}, checks: []}}));
  await page.addInitScript(({a, b, c, poly}) => {
    if (!localStorage.getItem('kvmem-recent-seeded')) {
      localStorage.setItem('kvmem-recent-models-llamacpp', JSON.stringify([a, b, c]));
      localStorage.setItem('kvmem-recent-models-polystrata', JSON.stringify([poly]));
      localStorage.setItem('kvmem-recent-seeded', '1');
    }
  }, {a: aPath, b: bPath, c: cPath, poly: polyPath});
  try {
    await page.goto(base + '/monitor/?lang=zh-CN#config');
    await page.locator('[data-recent-toggle]').waitFor();
    assert.match(await page.locator('[data-recent-toggle]').textContent(), /最近选择（3）/);
    assert.equal(await page.locator('[data-recent-list]').isVisible(), false);
    await page.locator('[data-recent-toggle]').click();
    assert.equal(await page.locator('[data-recent-list]').isVisible(), true);
    assert.equal(await page.locator('[data-recent-item]').count(), 3);
    // Duplicate filenames disambiguate with parent folders, and delete button is a sibling with inline SVG.
    assert.deepEqual(
      await page.locator('[data-recent-pick]').allTextContents(),
      ['qwen4.gguf · alpha', 'qwen4.gguf · beta', 'glimmer.gguf']
    );
    assert.equal(await page.locator('[data-recent-pick] [data-recent-delete]').count(), 0, 'delete must be sibling, never nested');
    assert.equal(await page.locator('[data-recent-delete] svg[aria-hidden="true"]').count(), 3);
    // Spy on Model input events: clicking delete must NEVER select or dispatch input on Model.
    await page.evaluate(() => {
      window.__modelInputs = 0;
      document.querySelector('[data-param=Model]').addEventListener('input', () => { window.__modelInputs++; });
    });
    await page.locator('[data-recent-delete]').first().click();
    assert.equal(await page.evaluate(() => window.__modelInputs), 0, 'delete must not fire Model input');
    assert.equal(await page.locator('[data-param=Model]').inputValue(), cPath);
    assert.equal(await page.locator('[data-recent-list]').isVisible(), true, 'menu stays open for consecutive deletes');
    assert.match(await page.locator('[data-recent-toggle]').textContent(), /最近选择（2）/);
    assert.deepEqual(
      await page.locator('[data-recent-pick]').allTextContents(),
      ['qwen4.gguf', 'glimmer.gguf'],
      'removing colliding entry collapses peer label back to basename'
    );
    assert.match(await page.locator('[data-launch-message]').textContent(), /已从最近选择中移除（未删除本地文件）/);
    // Persists across reload and leaves other backends intact.
    await page.reload();
    await page.locator('[data-recent-toggle]').waitFor();
    assert.match(await page.locator('[data-recent-toggle]').textContent(), /最近选择（2）/);
    assert.deepEqual(await page.evaluate(() => JSON.parse(localStorage.getItem('kvmem-recent-models-polystrata'))), [polyPath]);
    // Outside click and Escape close the menu.
    await page.locator('[data-recent-toggle]').click();
    assert.equal(await page.locator('[data-recent-list]').isVisible(), true);
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('[data-recent-list]').isVisible(), false);
    await page.locator('[data-recent-toggle]').click();
    await page.getByRole('heading', {name: '启动配置', exact: true}).click();
    assert.equal(await page.locator('[data-recent-list]').isVisible(), false);
    // Deleting the currently active model NEVER clears [data-param=Model].
    await page.locator('[data-recent-toggle]').click();
    await page.locator(`[data-recent-delete][data-value="${cPath}"]`).click();
    assert.equal(await page.locator('[data-param=Model]').inputValue(), cPath, 'active model path stays intact');
    assert.match(await page.locator('[data-recent-toggle]').textContent(), /最近选择（1）/);
    assert.equal(await page.locator('[data-recent-list]').isVisible(), true);
    // Running-config lock closes open menu and disables trigger.
    runtime = {state: 'ready', instance: 'recent-lock', active_config: {schema_version: 1, parameters: {...info.draft.parameters, Backend: 'llamacpp', Model: cPath, Gpu: gpu.uuid}}};
    await page.locator('[data-running-config]').waitFor();
    assert.equal(await page.locator('[data-recent-list]').isVisible(), false, 'running lock closes open recent menu');
    assert.equal(await page.locator('[data-recent-toggle]').isDisabled(), true, 'running lock disables recent trigger');
    runtime = {state: 'stopped'};
    await page.locator('[data-running-config]').waitFor({state: 'detached'});
    assert.equal(await page.locator('[data-recent-toggle]').isEnabled(), true);
    // English labels + compact/blue/mobile overflow + deleting last entry hides widget and focuses #launch-model.
    await page.locator('[data-language-select]').selectOption('en');
    await page.locator('[data-theme-select]').selectOption('blue');
    await page.locator('[data-density-select]').selectOption('compact');
    await page.setViewportSize({width: 390, height: 844});
    assert.match(await page.locator('[data-recent-toggle]').textContent(), /Recent models \(1\)/);
    await page.locator('[data-recent-toggle]').click();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'no mobile overflow with recent menu open');
    await page.locator('[data-recent-delete]').first().click();
    assert.equal(await page.locator('[data-recent-model]').isVisible(), false, 'empty recent models hides container');
    assert.equal(await page.evaluate(() => localStorage.getItem('kvmem-recent-models-llamacpp')), null, 'empty key removed from localStorage');
    assert.equal(await page.evaluate(() => document.activeElement?.id), 'launch-model', 'focus returns to model input after deleting last item');
    assert.match(await page.locator('[data-launch-message]').textContent(), /Removed from recent models \(local file unchanged\)/);
    assert.deepEqual(errors, []);
    console.log('PASS: Recent Models custom dropdown, trailing trash delete, click isolation, active-model safety, reload, lock & responsive layout');
  } finally {
    await context.close();
  }
};
