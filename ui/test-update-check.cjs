/* Keep the real launcher open while only the console's cached update status changes. */
const assert = require('node:assert/strict');

module.exports = async function checkUpdateRefresh({browser, base, info}) {
  const page = await browser.newPage();
  const url = base + '/api/launcher/update-check';
  const calls = [], errors = [];
  let state = {supported:true, enabled:true, preference:true, source:'default_on',
    checking:false, current_version:'1.0.0', latest_version:'1.0.0', last_check_ok:true};
  let failNext = false, holdRead;
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/api/launcher/info', route => route.fulfill({json:{...info, update_check:state}}));
  await page.route(url + '**', async route => {
    const req = route.request();
    calls.push(req.method() + req.url().slice(url.length));
    if (req.method() === 'GET' && failNext) {
      failNext = false;
      return route.fulfill({status:503, json:{error:'temporary failure'}});
    }
    if (req.method() === 'POST' && req.url() === url) {
      const {enabled} = req.postDataJSON();
      state = {...state, enabled, preference:enabled, source:enabled ? 'preference_on' : 'preference_off'};
    }
    const snapshot = state;
    if (req.method() === 'GET' && holdRead) await holdRead;
    return route.fulfill({json:snapshot});
  });
  const sidebar = page.locator('[data-update-card=sidebar]');
  const status = page.locator('[data-update-check-status]');
  const banner = page.locator('[data-update-banner]');
  const tick = async ms => {
    const response = page.waitForResponse(url, {timeout:3000});
    await page.clock.fastForward(ms);
    await (await response).finished();
  };
  try {
    await page.clock.install({time:new Date('2025-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2025-01-01T00:00:01Z'));
    await page.goto(base + '/monitor/?lang=en#config');
    await sidebar.waitFor();
    assert.equal(await status.filter({hasText:'up to date'}).count(), 2);
    assert.equal(await banner.isVisible(), false);
    await page.clock.fastForward(10_000);
    assert.deepEqual(calls, [], 'idle consoles should not poll at the checking rate');

    state = {...state, checking:true};
    await tick(3_600_000);
    await sidebar.getByText(/Checking for updates/).waitFor();
    assert.equal(await status.filter({hasText:'Checking for updates'}).count(), 2);
    assert.equal(await page.locator('[data-update-check-now]:disabled').count(), 2);
    // Stay busy beyond the original four reads, then lose one response.
    for (let i = 0; i < 4; i++) await tick(2_000);
    await tick(60_000);
    failNext = true;
    await tick(60_000);
    assert.equal(await status.filter({hasText:'Checking for updates'}).count(), 2);
    state = {...state, checking:false, update_available:true, latest_version:'1.1.0',
      release_url:'https://github.com/kvmem/kvmem/releases/tag/v1.1.0'};
    await tick(60_000);
    await banner.waitFor();
    assert.match(await banner.textContent(), /v1\.1\.0/);
    assert.equal(await banner.locator('a').getAttribute('href'), state.release_url);
    for (const scope of ['sidebar', 'about']) {
      const card = page.locator('[data-update-card=' + scope + ']');
      assert.match(await card.locator('[data-update-check-status]').textContent(), /Update available: v1\.1\.0/);
      assert.equal(await card.locator('[data-update-check-now]').isEnabled(), true);
    }
    assert.deepEqual(calls, Array(8).fill('GET'));
    await banner.locator('button').click();
    await tick(60_000);
    assert.equal(await banner.isVisible(), false, 'a dismissed version stays dismissed');

    // An in-flight read must neither overlap another poll nor undo a preference change.
    calls.length = 0;
    let release;
    holdRead = new Promise(resolve => { release = resolve; });
    const pending = page.waitForRequest(url);
    await page.clock.fastForward(60_000);
    await pending;
    await page.clock.fastForward(60_000);
    const toggle = sidebar.locator('[data-update-check-toggle]');
    await toggle.uncheck();
    await status.filter({hasText:'Automatic checks off'}).first().waitFor({state:'attached'});
    const stale = page.waitForResponse(url);
    release();
    await (await stale).finished();
    await page.clock.fastForward(3_600_000);
    assert.equal(await toggle.isChecked(), false);
    assert.deepEqual(calls, ['GET', 'POST'], 'no duplicate reads or idle polling after opt-out');

    state = {...state, latest_version:'1.2.0', release_url:'https://github.com/kvmem/kvmem/releases/tag/v1.2.0'};
    await sidebar.locator('[data-update-check-now]').click();
    await banner.filter({hasText:'v1.2.0'}).waitFor();
    await page.clock.fastForward(3_600_000);
    assert.deepEqual(calls, ['GET', 'POST', 'POST/run'], 'manual checks still work while opted out');
    await toggle.check();
    await status.filter({hasText:'Automatic checks enabled'}).first().waitFor({state:'attached'});
    await tick(60_000);
    assert.deepEqual(calls, ['GET', 'POST', 'POST/run', 'POST', 'GET']);
    assert.deepEqual(errors, []);
    console.log('PASS: resident console update status, slow checks, retries, dismissal and opt-out');
  } finally {
    await page.close();
  }
};
