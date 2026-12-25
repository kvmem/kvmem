// Exercise packaged bundled-runtime normalization in ui/monitor/launcher.js without Playwright.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, 'monitor/launcher.js'), 'utf8');
const start = source.indexOf('function preferBundledWorker(');
const end = source.indexOf('function draftStatus(');
assert.ok(start >= 0 && end > start, 'preferBundledWorker definition must exist in launcher.js');
const fnSource = source.slice(start, end);

// Verify all draft/template/preset entry points wire through preferBundledWorker.
assert.match(source, /function restoreDraft\(draft\)\{\s*draft=preferBundledWorker\(draft\);/);
assert.match(source, /perBackend\[key\]=preferBundledWorker\(value\);/);
assert.match(source, /const normalized = preferBundledWorker\(\{version: 2, parameters: next, raw: \{\}\}\)\.parameters;\s*render\(normalized\);/);

function loadWithInfo(info) {
  const context = vm.createContext({ info, structuredClone });
  vm.runInContext(fnSource, context);
  return context.preferBundledWorker;
}

const polyInfo = {
  prefer_bundled_worker: true,
  workers: {
    polystrata: { available: true, path: 'C:/new-pkg/workers/polystrata/strata-poly.exe' },
    llamacpp: { available: true, path: 'C:/new-pkg/workers/llamacpp/llama-kvmem-server.exe' },
    radiance: { available: true, path: 'C:/new-pkg/bin/radiance-kvmem-server.exe' },
  },
  bundled_runtime_resets: {
    polystrata: ['PolystrataSource', 'Python', 'VisionWorker', 'RocmPath'],
    llamacpp: ['RocmPath'],
    radiance: ['RadianceHome', 'RocmPath'],
  },
};

// 1. Packaged PolyStrata resets stale bundled runtime paths while keeping user assets and settings.
{
  const preferBundledWorker = loadWithInfo(polyInfo);
  const draft = {
    version: 2,
    parameters: {
      Backend: 'polystrata',
      Model: 'D:/models/inkling2.gguf',
      Mmproj: 'D:/models/mmproj.gguf',
      DraftModel: 'D:/models/dspark.gguf',
      Tokenizer: 'D:/models/tokenizer',
      ChatTemplateFile: 'D:/models/chat.jinja',
      DiskPath: 'D:/ssd-cache',
      Gpu: 'GPU-1111',
      Context: 131072,
      Budget: 32768,
      WorkerArgs: ['--elastic-experts-headroom'],
      Worker: 'C:/old-pkg/strata-poly.exe',
      PolystrataSource: 'C:/old-pkg/backends/polystrata',
      Python: 'C:/old-pkg/python.exe',
      VisionWorker: 'C:/old-pkg/strata-vision.exe',
      RocmPath: 'C:/old-pkg/rocm',
    },
    raw: { WorkerArgs: '["--elastic-experts-headroom"]' },
  };
  const migrated = preferBundledWorker(draft);
  assert.notEqual(migrated, draft);
  assert.equal(migrated.parameters.Worker, 'C:/new-pkg/workers/polystrata/strata-poly.exe');
  for (const key of ['PolystrataSource', 'Python', 'VisionWorker', 'RocmPath']) {
    assert.equal(Object.hasOwn(migrated.parameters, key), false, key + ' should be deleted');
  }
  assert.equal(migrated.parameters.Model, 'D:/models/inkling2.gguf');
  assert.equal(migrated.parameters.Mmproj, 'D:/models/mmproj.gguf');
  assert.equal(migrated.parameters.DraftModel, 'D:/models/dspark.gguf');
  assert.equal(migrated.parameters.Tokenizer, 'D:/models/tokenizer');
  assert.equal(migrated.parameters.ChatTemplateFile, 'D:/models/chat.jinja');
  assert.equal(migrated.parameters.DiskPath, 'D:/ssd-cache');
  assert.equal(migrated.parameters.Gpu, 'GPU-1111');
  assert.equal(migrated.parameters.Context, 131072);
  assert.equal(migrated.parameters.Budget, 32768);
  assert.deepEqual(migrated.parameters.WorkerArgs, ['--elastic-experts-headroom']);

  // 2. Stored personal template clone preserves original template intact.
  const template = { id: 'tpl-1', name: 'My Inkling2', draft: structuredClone(draft) };
  const applied = preferBundledWorker(structuredClone(template.draft));
  assert.equal(applied.parameters.Worker, 'C:/new-pkg/workers/polystrata/strata-poly.exe');
  assert.equal(Object.hasOwn(applied.parameters, 'PolystrataSource'), false);
  assert.equal(template.draft.parameters.PolystrataSource, 'C:/old-pkg/backends/polystrata');
  assert.equal(template.draft.parameters.VisionWorker, 'C:/old-pkg/strata-vision.exe');
  assert.equal(template.draft.parameters.Python, 'C:/old-pkg/python.exe');
}

// 3. Packaged Radiance resets RadianceHome and RocmPath while keeping Model.
{
  const preferBundledWorker = loadWithInfo(polyInfo);
  const radDraft = {
    version: 2,
    parameters: {
      Backend: 'radiance',
      Model: 'D:/models/qwen.rad',
      Worker: 'C:/old-rad/radiance-kvmem-server.exe',
      RadianceHome: 'C:/old-rad/radiance_home',
      RocmPath: 'C:/old-rad/rocm',
    },
    raw: {},
  };
  const migrated = preferBundledWorker(radDraft);
  assert.equal(migrated.parameters.Worker, 'C:/new-pkg/bin/radiance-kvmem-server.exe');
  assert.equal(Object.hasOwn(migrated.parameters, 'RadianceHome'), false);
  assert.equal(Object.hasOwn(migrated.parameters, 'RocmPath'), false);
  assert.equal(migrated.parameters.Model, 'D:/models/qwen.rad');
}

// 3b. Packaged llama.cpp resets stale RocmPath while keeping Model and DraftModel.
{
  const preferBundledWorker = loadWithInfo(polyInfo);
  const llamaDraft = {
    version: 2,
    parameters: {
      Backend: 'llamacpp',
      Model: 'D:/models/glimmer.gguf',
      DraftModel: 'D:/models/dflash-glimmer.gguf',
      Worker: 'C:/old-llama/llama-kvmem-server.exe',
      RocmPath: 'C:/old-llama/rocm',
    },
    raw: {},
  };
  const migrated = preferBundledWorker(llamaDraft);
  assert.equal(migrated.parameters.Worker, 'C:/new-pkg/workers/llamacpp/llama-kvmem-server.exe');
  assert.equal(Object.hasOwn(migrated.parameters, 'RocmPath'), false);
  assert.equal(migrated.parameters.Model, 'D:/models/glimmer.gguf');
  assert.equal(migrated.parameters.DraftModel, 'D:/models/dflash-glimmer.gguf');
}

// 4. Non-packaged mode leaves all custom runtime overrides untouched.
{
  const preferBundledWorker = loadWithInfo({ ...polyInfo, prefer_bundled_worker: false });
  const custom = {
    version: 2,
    parameters: {
      Backend: 'polystrata',
      Worker: 'C:/custom/strata-poly.exe',
      PolystrataSource: 'C:/custom/backends/polystrata',
      Python: 'C:/custom/python.exe',
      VisionWorker: 'C:/custom/strata-vision.exe',
      RocmPath: 'C:/custom/rocm',
    },
    raw: {},
  };
  const same = preferBundledWorker(custom);
  assert.equal(same, custom);
  assert.equal(same.parameters.PolystrataSource, 'C:/custom/backends/polystrata');
}

console.log('PASS: bundled runtime normalization clears stale package paths while keeping user templates and non-packaged overrides');
