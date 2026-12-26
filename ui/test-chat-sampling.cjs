// Exercise the real settings drawer, browser history and outgoing requests.
// This fixture only replaces the model service, without starting a worker.
const assert = require('node:assert/strict');

module.exports = async function checkSamplingDefaults({ browser, url, expect }) {
  const page = await browser.newPage();
  const sent = [], errors = [];
  const ctx = {
    schema_version: 1, state: 'ready', instance: 'sample-1', context: 8192, limit: 8192,
    backend: 'llamacpp', model: 'local', model_scope: undefined,
    effective: { temperature: 0.7, top_p: 0.95, enable_thinking: false }, capabilities: {},
    sampling_by_mode: { thinking: { temperature: 0.6 }, non_thinking: { temperature: 0.7 } },
  };
  const defaults = { temperature: 0.35, top_p: 0.85, top_k: 40, min_p: 0, seed: 42 };
  const button = name => page.getByRole('button', { name, exact: true });
  const field = name => page.getByRole('dialog').getByLabel(name, { exact: true });
  const storage = () => page.evaluate(() =>
    Object.entries(localStorage).filter(([key]) => key.startsWith('kvmem-chat-sampling-v1:')));
  const settings = async () => {
    await button('参数').click();
    await page.locator('summary').filter({ hasText: '采样参数' }).click();
  };
  const change = async (name, value) => {
    await field(name).fill(String(value));
    await field(name).press('Tab');
  };
  const fresh = async () => {
    await button('新建对话').click();
    await expect(page.locator('article.user')).toHaveCount(0);
  };
  const send = async prompt => {
    const n = sent.length;
    await page.getByLabel('消息输入', { exact: true }).fill(prompt);
    await button('发送').click();
    await expect(page.locator('article.user').last()).toContainText(prompt);
    await expect(button('重新生成')).toBeEnabled();
    assert.equal(sent.length, n + 1);
    return sent[n];
  };
  const switchModel = async patch => {
    Object.assign(ctx, patch);
    ctx.instance = 'sample-' + (++ctx.context);
    // Wait for the new context even when both models have the same alias and filename.
    await expect(page.locator('.model-heading small')).toContainText(ctx.context.toLocaleString('zh-CN'));
  };
  const noSampling = body => {
    for (const key of Object.keys(defaults)) assert(!Object.hasOwn(body, key), key);
  };
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/api/launcher/info', r => r.fulfill({ json: { token: 'sensitive-token',
    status: { state: 'ready', instance: ctx.instance, active_config: ctx.model_scope && {
      parameters: { Model: 'C:/private/' + ctx.model_scope?.[0] + '/same.gguf' },
    } },
  } }));
  await page.route('**/api/chat/context', r => r.fulfill({ json: ctx }));
  await page.route('**/api/chat/requests/*', r => r.fulfill({ json: { state: 'completed' } }));
  await page.route('**/api/chat/completions', r => {
    sent.push(r.request().postDataJSON());
    return r.fulfill({ contentType: 'text/event-stream',
      body: 'data: {"choices":[{"delta":{"content":"reply"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n' });
  });
  try {
    await page.goto(url);
    await expect(page.locator('.model-heading strong')).toHaveText('local');
    noSampling(await send('Older conversation'));
    await fresh();
    await settings();
    await button('保存为模型默认值').click();
    await expect(page.getByRole('dialog').getByRole('status')).toHaveText('请先修改要保存的采样参数');
    await change('temperature', 0.25);
    await button('完成').click();
    assert.equal((await send('Only this chat')).temperature, 0.25);
    assert.deepEqual(await storage(), []);
    // Older conversations were saved by backend and alias only.
    await switchModel({ model_scope: 'a'.repeat(64) });
    assert.equal((await send('After upgrade')).temperature, 0.25);
    await fresh();
    await settings();
    await expect(field('temperature')).toHaveValue('0.7');
    // Clicking Save must commit the focused field even before pressing Tab.
    await field('temperature').fill('0.35');
    await button('保存为模型默认值').click();
    assert.deepEqual(JSON.parse((await storage())[0][1]), { temperature: 0.35 });
    for (const [key, value] of Object.entries(defaults)) await change(key, value);
    await change('总输出上限 · tokens', 100);
    await field('思考').selectOption('true');
    await button('保存为模型默认值').click();
    await expect(page.getByRole('dialog').getByRole('status')).toHaveText('已保存模型默认值');
    if (process.env.SCREENSHOT_DIR)
      await page.screenshot({ path: require('node:path').join(process.env.SCREENSHOT_DIR, 'sampling-zh.png') });
    const entries = await storage();
    assert.equal(entries.length, 1);
    const [[key, json]] = entries;
    assert.deepEqual(JSON.parse(json), defaults);
    assert.doesNotMatch(key + json, /private|sensitive-token|Only this chat/);
    await button('完成').click();
    await send('Source chat');
    await fresh();
    await page.reload();
    await expect(page.locator('.model-heading strong')).toHaveText('same');
    await settings();
    for (const [k, v] of Object.entries(defaults)) await expect(field(k)).toHaveValue(String(v));
    await change('temperature', 0.45);
    await button('完成').click();
    const custom = await send('With model defaults');
    for (const [k, v] of Object.entries(defaults)) assert.equal(custom[k], k === 'temperature' ? 0.45 : v);
    assert(!Object.hasOwn(custom, 'max_tokens') && !Object.hasOwn(custom, 'chat_template_kwargs'));
    await switchModel({ model_scope: 'b'.repeat(64) });
    noSampling(await send('Same alias, different file'));
    await switchModel({ model_scope: 'a'.repeat(64) });
    assert.equal((await send('Original file')).temperature, 0.45);
    await button('Older conversation').click();
    await expect(page.locator('article.user').first()).toContainText('Older conversation');
    noSampling(await send('Old chat intact'));
    await fresh();
    await switchModel({ backend: 'ninfer' });
    noSampling(await send('Different backend'));
    await fresh();
    await switchModel({ backend: 'llamacpp', model: 'different' });
    noSampling(await send('Different API model'));
    await fresh();
    await switchModel({ model: 'local' });
    await settings();
    await expect(field('temperature')).toHaveValue('0.35');
    await change('top_p', '');
    await expect(field('top_p')).toHaveValue('0.95');
    await button('恢复服务设置').click();
    await field('思考').selectOption('true');
    await expect(field('temperature')).toHaveValue('0.6');
    await button('完成').click();
    noSampling(await send('Only reset this conversation'));
    await fresh();
    await settings();
    await expect(field('temperature')).toHaveValue('0.35');
    await change('temperature', 0.55);
    await button('清除模型默认值').click();
    await expect(field('temperature')).toHaveValue('0.55');
    await expect(field('top_p')).toHaveValue('0.95');
    await button('完成').click();
    assert.deepEqual(await storage(), []);
    await fresh();
    noSampling(await send('Cleared defaults'));
    await button('With model defaults').click();
    await expect(page.locator('article.user').first()).toContainText('With model defaults');
    assert.equal((await send('Old overrides intact')).temperature, 0.45);

    await page.evaluate(k => localStorage.setItem(k, JSON.stringify({
      temperature: -1, min_p: 2, top_k: 1.2, top_p: '0.8', seed: false, stream: false, max_tokens: 32, api_key: 'no',
    })), key);
    await fresh();
    const malformed = await send('Ignore malformed defaults');
    noSampling(malformed);
    for (const k of ['max_tokens', 'api_key']) assert(!Object.hasOwn(malformed, k));
    assert.notEqual(malformed.stream, false);

    await page.evaluate(() => window.postMessage({ type: 'kvmem-appearance', language: 'en' }, location.origin));
    await page.setViewportSize({ width: 360, height: 720 });
    await button('Settings').click();
    await page.locator('summary').filter({ hasText: 'Sampling settings' }).click();
    await change('temperature', 0.2);
    await expect(button('Save as model defaults')).toBeEnabled();
    await expect(button('Clear model defaults')).toBeDisabled();
    assert(await page.locator('.settings-body').evaluate(el => el.scrollWidth <= el.clientWidth));
    if (process.env.SCREENSHOT_DIR) {
      await button('Save as model defaults').scrollIntoViewIfNeeded();
      await page.screenshot({ path: require('node:path').join(process.env.SCREENSHOT_DIR, 'sampling-en.png') });
    }
    await page.evaluate(() => {
      const store = Storage.prototype.setItem;
      Storage.prototype.setItem = function(k, v) {
        if (k.startsWith('kvmem-chat-sampling-v1:')) throw new DOMException('Quota', 'QuotaExceededError');
        return store.call(this, k, v);
      };
    });
    await button('Save as model defaults').click();
    await expect(page.getByRole('dialog').getByRole('alert')).toContainText('Could not update model defaults');
    await expect(button('Clear model defaults')).toBeDisabled();
    assert.deepEqual(errors, []);
    console.log('PASS opt-in sampling defaults, model/backend isolation, old conversations, service reset, malformed storage and mobile English');
  } finally {
    await page.close();
  }
};
