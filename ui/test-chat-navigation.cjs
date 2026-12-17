// Exercise the built chat and the monitor shell without a running model.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const modulePath = process.env.PLAYWRIGHT_MODULE || 'playwright';
const { chromium } = require(modulePath);
const { expect } = require(path.join(path.dirname(require.resolve(modulePath)), 'test'));
const directory = path.resolve(process.env.UI_DIST || path.join(__dirname, '../build/share/kvmem/ui'));
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2' };
const longReply = Array.from({ length: 110 }, (_, index) => 'Paragraph ' + index + ' from a long reply.').join('\n\n');
const json = (res, data) => { res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(data)); };
let activeResponse;
function delta(res, content) {
  res.write('data: ' + JSON.stringify({ choices: [{ delta: { content } }] }) + '\n\n');
}
const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  if (url.pathname === '/api/chat/context') return json(res, { state: 'ready', instance: 'fixture', backend: 'ninfer', model: 'fixture', effective: {}, capabilities: {}, limit: 8192 });
  if (url.pathname === '/api/chat/completions') {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
    activeResponse = res;
    delta(res, longReply);
    return;
  }
  if (url.pathname === '/api/launcher/info') return json(res, { token: 'fixture', status: {state:'ready'} });
  if (url.pathname.startsWith('/api/')) return json(res, {});
  const pathname = ['/chat/', '/monitor/'].includes(url.pathname)
    ? '/monitor/index.html'
    : (url.pathname === '/chat/view/' ? '/index.html' : url.pathname.replace(/^\/chat\/view\//, '/'));
  const file = path.resolve(directory, '.' + pathname);
  if (!file.startsWith(directory + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) { res.writeHead(404); return res.end(); }
  res.setHeader('Content-Type', types[path.extname(file)] || 'application/octet-stream');
  fs.createReadStream(file).pipe(res);
});
(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const browser = await chromium.launch({ headless: true, ...(process.env.CHROMIUM ? { executablePath: process.env.CHROMIUM } : {}) });
  const page = await browser.newPage({ viewport: process.env.MOBILE ? { width: 390, height: 844 } : { width: 1280, height: 900 } });
  const chat = page.frameLocator('#chat-frame');
  const chatLink = page.locator('[data-page="chat"]');
  const monitor = page.locator('[data-page="monitor"]');
  const scroll = chat.locator('.chat-scroll');
  const read = () => scroll.evaluate(el => ({ top: el.scrollTop, distance: el.scrollHeight - el.clientHeight - el.scrollTop }));
  const to = async fraction => scroll.evaluate((el, fraction) => el.scrollTop = (el.scrollHeight - el.clientHeight) * fraction, fraction);
  try {
    await page.goto('http://127.0.0.1:' + server.address().port + '/monitor/');
    await chatLink.click();
    await expect(chat.getByText('fixture', { exact: true })).toBeVisible();
    await chat.getByLabel('消息输入', { exact: true }).fill('Long reply');
    await chat.getByRole('button', { name: '发送', exact: true }).click();
    await expect(chat.getByText('Paragraph 109 from a long reply.')).toHaveCount(1);
    await to(1);
    await monitor.click();
    await expect(page.locator('#chat-frame')).toBeHidden();
    delta(activeResponse, '\n\n' + longReply.replaceAll('Paragraph', 'Background line'));
    await expect(chat.getByText('Background line 109 from a long reply.')).toHaveCount(1);
    await chatLink.click();
    await expect.poll(async () => (await read()).distance, { message:'returning to chat should keep a live follower at the latest response' }).toBeLessThan(5);
    await to(0.4);
    const saved = (await read()).top;
    assert.ok(saved > 0);
    await monitor.click();
    await expect(page.locator('#chat-frame')).toBeHidden();
    delta(activeResponse, '\n\n' + longReply.replaceAll('Paragraph', 'Next chunk'));
    await expect(chat.getByText('Next chunk 109 from a long reply.')).toHaveCount(1);
    await chatLink.click();
    await expect.poll(async () => Math.abs((await read()).top - saved), { message:'do not move a reader who scrolled back' }).toBeLessThan(5);
    activeResponse.end('data: [DONE]\n\n');
    await expect(chat.getByRole('button', { name: '重新生成', exact: true })).toBeEnabled();
    await to(1);
    await monitor.click();
    await expect(page.locator('#chat-frame')).toBeHidden();
    await chatLink.click();
    await expect.poll(async () => (await read()).distance).toBeLessThan(5);
    console.log('PASS monitor navigation preserves follow-latest and scrolled-back reading');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => { activeResponse?.end(); server.close(); });
