#!/usr/bin/env node
/* Run independent Node/Playwright test scripts concurrently with clean buffered output. */
'use strict';

const { spawn } = require('node:child_process');
const path = require('node:path');

const args = process.argv.slice(2);
let concurrency = 3;
const scripts = [];

for (let i = 0; i < args.length; i++) {
  if (args[i] === '--concurrency' && i + 1 < args.length) {
    concurrency = Math.max(1, Number.parseInt(args[++i], 10) || 1);
  } else {
    scripts.push(args[i]);
  }
}

if (scripts.length === 0) {
  console.error('Usage: node run-tests.cjs [--concurrency N] <script1.cjs> [script2.cjs ...]');
  process.exit(2);
}

function runScript(script) {
  return new Promise((resolve) => {
    const start = Date.now();
    const child = spawn(process.execPath, [path.resolve(__dirname, script)], {
      cwd: __dirname,
      env: process.env,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk) => { stdout += chunk; });
    child.stderr.on('data', (chunk) => { stderr += chunk; });
    child.on('error', (err) => {
      resolve({ script, code: 1, ms: Date.now() - start, stdout, stderr: stderr + String(err) });
    });
    child.on('close', (code) => {
      resolve({ script, code: code ?? 1, ms: Date.now() - start, stdout, stderr });
    });
  });
}

(async () => {
  const wallStart = Date.now();
  const queue = [...scripts];
  const results = [];
  const workers = Array.from({ length: Math.min(concurrency, scripts.length) }, async () => {
    while (queue.length > 0) {
      const script = queue.shift();
      const res = await runScript(script);
      results.push(res);
      const sec = (res.ms / 1000).toFixed(1);
      if (res.code === 0) {
        console.log(`[PASS] ${sec.padStart(5)}s  ${res.script}`);
      } else {
        console.error(`[FAIL] ${sec.padStart(5)}s  ${res.script} (exit ${res.code})`);
        if (res.stdout.trim()) console.error(`--- stdout (${res.script}) ---\n${res.stdout.trimEnd()}`);
        if (res.stderr.trim()) console.error(`--- stderr (${res.script}) ---\n${res.stderr.trimEnd()}`);
      }
    }
  });

  await Promise.all(workers);
  const failed = results.filter((r) => r.code !== 0);
  const wallSec = ((Date.now() - wallStart) / 1000).toFixed(1);
  console.log(`Completed ${results.length} UI test scripts in ${wallSec}s (concurrency=${Math.min(concurrency, scripts.length)}); ${failed.length} failed.`);
  process.exit(failed.length > 0 ? 1 : 0);
})();
