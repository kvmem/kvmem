// Execute production launcher.js recent-model helpers without Playwright.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const launcherSource = fs.readFileSync(path.join(__dirname, 'monitor/launcher.js'), 'utf8');
function production(name) {
  const start = launcherSource.indexOf(`  function ${name}(`);
  assert.ok(start >= 0, `missing production helper ${name}`);
  const end = launcherSource.indexOf('\n  }', start);
  assert.ok(end > start, `missing helper end ${name}`);
  return launcherSource.slice(start, end + 4);
}

const store = new Map();
const localStorage = {
  getItem: key => (store.has(key) ? store.get(key) : null),
  setItem: (key, value) => store.set(key, String(value)),
  removeItem: key => store.delete(key),
};
const context = vm.createContext({ localStorage });
vm.runInContext(
  ['recentModels', 'rememberModel', 'forgetRecentModel', 'recentModelLabel'].map(production).join('\n'),
  context
);

const a = 'C:/dir1/qwen4.gguf';
const b = 'C:/dir2/qwen4.gguf';
const c = 'C:/dir3/glimmer.gguf';
context.rememberModel('llamacpp', c);
context.rememberModel('llamacpp', b);
context.rememberModel('llamacpp', a);
context.rememberModel('polystrata', a);

assert.deepEqual([...context.recentModels('llamacpp')], [a, b, c]);
assert.equal(context.recentModelLabel(a, [a, b, c]), 'qwen4.gguf · dir1');
assert.equal(context.recentModelLabel(b, [a, b, c]), 'qwen4.gguf · dir2');
assert.equal(context.recentModelLabel(c, [a, b, c]), 'glimmer.gguf');

// Removing one colliding path collapses peer label and never affects other backends.
context.forgetRecentModel('llamacpp', a);
const afterOne = [...context.recentModels('llamacpp')];
assert.deepEqual(afterOne, [b, c]);
assert.equal(context.recentModelLabel(b, afterOne), 'qwen4.gguf');
assert.deepEqual([...context.recentModels('polystrata')], [a]);

// Removing all items deletes the localStorage key cleanly.
context.forgetRecentModel('llamacpp', b);
context.forgetRecentModel('llamacpp', c);
assert.deepEqual([...context.recentModels('llamacpp')], []);
assert.equal(localStorage.getItem('kvmem-recent-models-llamacpp'), null);

console.log('PASS: recentModels/forgetRecentModel storage & labels');
