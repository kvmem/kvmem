// Execute production launcher.js Host KV capacity helpers in a model-free DOM harness.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, 'monitor/launcher.js'), 'utf8');
function production(name) {
  const start = source.indexOf(`  function ${name}(`);
  assert.ok(start >= 0, `missing production helper ${name}`);
  const lineEnd = source.indexOf('\n', start);
  if (source.slice(start, lineEnd).trimEnd().endsWith('}')) return source.slice(start, lineEnd);
  const end = source.indexOf('\n  }', start);
  assert.ok(end > start, `missing helper end ${name}`);
  return source.slice(start, end + 4);
}

class FakeNode {
  constructor(tag, attrs = {}, text) {
    this.tag = tag;
    this.attrs = { ...attrs };
    this.dataset = {};
    for (const [k, v] of Object.entries(attrs)) {
      if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        this.dataset[camel] = String(v);
      }
    }
    this.children = [];
    this.textContent = text === undefined ? '' : String(text);
    this.hidden = false;
    this.disabled = false;
    this.onclick = null;
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k.startsWith('data-')) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = String(v);
    }
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  querySelector(sel) {
    for (const child of this.children) {
      if (sel === 'details' && child.tag === 'details') return child;
      const found = child.querySelector?.(sel);
      if (found) return found;
    }
    return null;
  }
  findByAttr(key, value) {
    const out = [];
    const visit = (node) => {
      if (node.attrs && node.attrs[key] === value) out.push(node);
      for (const c of node.children || []) visit(c);
    };
    visit(this);
    return out;
  }
}

const input = (param, value, opts = {}) => ({
  value: String(value),
  type: opts.type || 'number',
  checked: Boolean(opts.checked),
  disabled: Boolean(opts.disabled),
  dataset: { param, ...(opts.dataset || {}) },
  events: [],
  dispatchEvent(ev) { this.events.push(ev.type); },
});

const inputs = {
  Backend: input('Backend', 'ninfer', { type: 'text' }),
  Model: input('Model', 'D:/Models/bonsai27b.ninfer', { type: 'text' }),
  KvType: input('KvType', 'int8', { type: 'text' }),
  SpeculativeMode: input('SpeculativeMode', 'mtp', { type: 'text' }),
  RecallStrategy: input('RecallStrategy', 'layerwise', { type: 'text' }),
  Context: input('Context', 262144),
  HostMiB: input('HostMiB', 8193),
  DiskEnabled: input('DiskEnabled', '', { type: 'checkbox', checked: false }),
  DiskMiB: input('DiskMiB', 4096, { disabled: true }),
  Budget: input('Budget', 24576),
  Reserve: input('Reserve', 4096),
  Concurrency: input('Concurrency', 1),
};
const healthBox = new FakeNode('section', { 'data-model-health': '' });
const capacityHint = new FakeNode('small', { 'data-host-capacity-hint': '' });
capacityHint.hidden = true;

let scheduledForce = [];
let locked = false;
const context = {
  console,
  Event: class { constructor(type, opts) { this.type = type; this.opts = opts; } },
  window: { monitorI18n: { language: 'zh-CN' } },
  document: { createElement: (tag) => new FakeNode(tag) },
  tr: (zh, en) => context.window.monitorI18n.language === 'en' ? en : zh,
  make: (tag, attrs = {}, text) => new FakeNode(tag, attrs, text),
  configurationLocked: () => locked,
  scheduleHealth: (force = false) => { scheduledForce.push(force); },
  healthState: 'idle',
  health: null,
  root: {
    querySelector(sel) {
      if (sel === '[data-model-health]') return healthBox;
      if (sel === '[data-host-capacity-hint]') return capacityHint;
      const m = sel.match(/^\[data-param=([^\]]+)\]$/);
      return m ? inputs[m[1]] || null : null;
    },
  },
};
vm.createContext(context);
vm.runInContext(
  ['healthParameters', 'renderHostCapacityHint', 'renderKvGuidance', 'renderHealth'].map(production).join('\n'),
  context
);

// 1. NInfer healthParameters includes capacity fields, skips disabled DiskMiB and transient non-integers.
const params = context.healthParameters();
assert.equal(params.Backend, 'ninfer');
assert.equal(params.Context, 262144);
assert.equal(params.HostMiB, 8193);
assert.equal(params.DiskEnabled, false);
assert.equal(params.DiskMiB, undefined);
assert.equal(params.Budget, 24576);
assert.equal(params.Reserve, 4096);
assert.equal(params.Concurrency, 1);

inputs.HostMiB.value = '8193.5';
assert.equal(context.healthParameters().HostMiB, undefined);
inputs.HostMiB.value = '8193';

// 2. Render warning state with one-click raise_host_mib button + inline hint.
context.healthState = 'warning';
context.health = {
  schema_version: 1,
  status: 'warning',
  can_start: true,
  model: {
    format: 'NInfer',
    architecture: 'qwen3_5_text',
    host_kv_capacity: {
      kv_type: 'int8',
      speculative_mode: 'mtp',
      backend_full_attention_layers: 1,
      page_bytes: 2297856,
      context_tokens: 262144,
      max_retained_tokens: 239232,
      required_mib: 8981,
      recommended_host_mib: 8981,
      covers_full_context: false,
      ssd_headroom_shortfall: false,
    },
  },
  features: { text: 'present', mtp: 'present' },
  checks: [{
    code: 'host_kv_capacity',
    layer: 'config',
    status: 'warning',
    zh: '历史 KV 缓存预算不足以覆盖完整上下文',
    en: 'History KV cache budget cannot cover the full context',
    detail: 'int8+MTP · budget 8,193 MiB -> max 239,232 tokens',
    fix: 'raise_host_mib',
  }],
};
context.renderHealth();
const fixButtons = healthBox.findByAttr('data-health-fix', 'raise_host_mib');
assert.equal(fixButtons.length, 1);
assert.match(fixButtons[0].textContent, /8981 MiB/);
assert.equal(capacityHint.hidden, false);
assert.equal(capacityHint.dataset.severity, 'warning');
assert.match(capacityHint.textContent, /239,232/);
assert.match(capacityHint.textContent, /8,981 MiB/);

// 3. Clicking the fix button updates HostMiB, fires input, and triggers immediate recheck.
fixButtons[0].onclick();
assert.equal(inputs.HostMiB.value, '8981');
assert.deepEqual(inputs.HostMiB.events, ['input']);
assert.deepEqual(scheduledForce, [true]);

// 4. Ready state renders calm capacity hint without warning severity.
context.healthState = 'ready';
context.health.model.host_kv_capacity.covers_full_context = true;
context.health.model.host_kv_capacity.max_retained_tokens = 262272;
context.health.checks = [{
  code: 'host_kv_capacity',
  layer: 'config',
  status: 'pass',
  zh: '历史 KV 缓存预算可覆盖完整上下文',
  en: 'History KV cache budget covers the full context',
  detail: 'ok',
}];
context.renderHealth();
assert.equal(healthBox.findByAttr('data-health-fix', 'raise_host_mib').length, 0);
assert.equal(capacityHint.hidden, false);
assert.equal(capacityHint.dataset.severity, undefined);
assert.match(capacityHint.textContent, /262,272/);

// 5. Locked running config hides the inline pre-launch hint.
locked = true;
context.renderHostCapacityHint();
assert.equal(capacityHint.hidden, true);

console.log('PASS: NInfer Host KV capacity health parameters, warning fix button, and inline hint');
