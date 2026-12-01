"""Cross-language parity, contract boundaries, and capability-bridge tests for unified keep bands."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from launcher.config import DEFAULTS, ENGINE_DEFAULTS, normalize
from launcher.keep_bands import (
    KEEP_ALLOCATION_REVISION,
    apply_worker_keep_compat,
    auto_keep_tokens,
    minimum_budget_for_keep_bands,
    resolve_keep_bands,
    worker_supports_unified_keep,
)
from launcher.plan import build_plan, token_settings

BUDGETS = (
    64, 96, 128, 192, 256, 384, 512, 1024, 2048, 3072, 4096, 8192,
    16384, 32768, 36864, 47104, 49152, 96000, 102400, 131072, 200000, 204800, 262144,
)
BLOCKS = (32, 64, 128)


class UnifiedKeepBandsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name).resolve()
        self.worker = self.dir / 'worker.exe'
        self.worker.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
        self.worker.chmod(0o755)
        self.models = {}
        for backend, ext in (('ninfer', 'ninfer'), ('llamacpp', 'gguf')):
            path = self.dir / f'model.{ext}'
            path.touch()
            self.models[backend] = path

    def test_auto_formula_key_points_and_invariants(self):
        # Standard budgets >= 4096: symmetric 1% clamped to [1024, 2048], ceil-aligned to block.
        self.assertEqual(auto_keep_tokens(4096, 64), 1024)
        self.assertEqual(auto_keep_tokens(32768, 32), 1024)
        self.assertEqual(auto_keep_tokens(32768, 64), 1024)
        self.assertEqual(auto_keep_tokens(32768, 128), 1024)
        self.assertEqual(auto_keep_tokens(47104, 64), 1024)
        self.assertEqual(auto_keep_tokens(131072, 64), 1344)
        self.assertEqual(auto_keep_tokens(131072, 128), 1408)
        self.assertEqual(auto_keep_tokens(204800, 64), 2048)
        self.assertEqual(auto_keep_tokens(262144, 128), 2048)
        # Small budgets scale smoothly to budget_blocks // 4 with minimum 1 block.
        self.assertEqual(auto_keep_tokens(64, 32), 32)
        self.assertEqual(auto_keep_tokens(128, 64), 64)
        self.assertEqual(auto_keep_tokens(256, 128), 128)
        self.assertEqual(auto_keep_tokens(1024, 64), 256)
        self.assertEqual(auto_keep_tokens(2048, 64), 512)
        for block in BLOCKS:
            for budget in BUDGETS:
                if budget < 2 * block or budget % block != 0:
                    continue
                val = auto_keep_tokens(budget, block)
                self.assertGreaterEqual(val, block)
                self.assertEqual(val % block, 0)
                self.assertLessEqual(2 * val, budget)
                if budget >= 4 * block:
                    self.assertLessEqual(val, (budget // block // 4) * block)

    def test_zero_equals_auto_and_explicit_rounds_up_and_rejects_overflow(self):
        for block in BLOCKS:
            for req in (None, 0):
                res = resolve_keep_bands(32768, block, req, req)
                self.assertEqual(res['sink_tokens'], 1024)
                self.assertEqual(res['recent_tokens'], 1024)
                self.assertEqual(res['sink_source'], 'auto')
                self.assertEqual(res['recent_source'], 'auto')
            up = resolve_keep_bands(32768, block, 1, block + 1)
            self.assertEqual(up['sink_tokens'], block)
            self.assertEqual(up['recent_tokens'], 2 * block)
            self.assertEqual(up['sink_source'], 'explicit')
            self.assertEqual(up['recent_source'], 'explicit')
            with self.assertRaises(ValueError):
                resolve_keep_bands(block, block, None, None)
            with self.assertRaises(ValueError):
                resolve_keep_bands(2 * block, block, 2 * block, None)
            with self.assertRaises(ValueError):
                resolve_keep_bands(4 * block, block, 3 * block, 2 * block)

    def test_minimum_budget_for_keep_bands_always_fits(self):
        for block in BLOCKS:
            for sink in (None, 0, 1, block, 500, 1025, 12288):
                for recent in (None, 0, 1, block, 500, 1024):
                    for floor in (0, 2 * block, 256):
                        min_b = minimum_budget_for_keep_bands(block, sink, recent, floor)
                        self.assertEqual(min_b % block, 0)
                        self.assertGreaterEqual(min_b, max(2 * block, floor))
                        resolved = resolve_keep_bands(min_b, block, sink, recent)
                        self.assertLessEqual(resolved['sink_tokens'] + resolved['recent_tokens'], min_b)
                        if min_b - block >= max(2 * block, floor):
                            with self.assertRaises(ValueError):
                                resolve_keep_bands(min_b - block, block, sink, recent)

    def test_new_drafts_omit_keep_bands_and_saved_explicit_values_survive(self):
        self.assertNotIn('SinkTokens', DEFAULTS)
        self.assertNotIn('RecentTokens', DEFAULTS)
        for engine, values in ENGINE_DEFAULTS.items():
            self.assertNotIn('SinkTokens', values, engine)
            self.assertNotIn('RecentTokens', values, engine)
        saved = normalize({
            'schema_version': 1,
            'parameters': {
                'Backend': 'ninfer', 'Model': str(self.models['ninfer']),
                'Worker': str(self.worker), 'Gpu': 'GPU-00000000-0000-0000-0000-000000000001',
                'SinkTokens': 12288, 'RecentTokens': 1024,
            },
        }, ['ninfer'])
        self.assertEqual(saved['parameters']['SinkTokens'], 12288)
        self.assertEqual(saved['parameters']['RecentTokens'], 1024)
        plan = build_plan(saved)
        argv = plan['argv']
        self.assertEqual(argv[argv.index('--kvmem-sink-tokens') + 1], '12288')
        self.assertEqual(argv[argv.index('--kvmem-recent-tokens') + 1], '1024')
        self.assertEqual(plan['token_settings']['sources'], {'SinkTokens': 'explicit', 'RecentTokens': 'explicit'})

    def test_old_worker_capability_bridge_injects_before_worker_args(self):
        self.assertFalse(worker_supports_unified_keep(None))
        self.assertFalse(worker_supports_unified_keep({}))
        self.assertFalse(worker_supports_unified_keep({'keep_allocation_revision': 0}))
        self.assertFalse(worker_supports_unified_keep({'keep_allocation_revision': True}))
        self.assertTrue(worker_supports_unified_keep({'keep_allocation_revision': KEEP_ALLOCATION_REVISION}))

        for backend, tail in (('ninfer', ['--cuda-graph-allowance-mib', '16']),
                              ('llamacpp', ['--threads', '4'])):
            for strategy in ('legacy', 'layerwise'):
                cfg = {
                    'schema_version': 1,
                    'parameters': {
                        'Backend': backend, 'Model': str(self.models[backend]),
                        'Worker': str(self.worker), 'Gpu': 'GPU-00000000-0000-0000-0000-000000000001',
                        'RecallStrategy': strategy, 'Budget': 32768,
                        'WorkerArgs': tail,
                    },
                }
                new_plan = build_plan(cfg, worker_capabilities={'keep_allocation_revision': 1})
                self.assertNotIn('--kvmem-sink-tokens', new_plan['argv'])
                self.assertNotIn('--kvmem-recent-tokens', new_plan['argv'])
                self.assertEqual(new_plan['argv'][-2:], tail)

                old_plan = build_plan(cfg, worker_capabilities={'backend': backend})
                self.assertEqual(old_plan['argv'][old_plan['argv'].index('--kvmem-sink-tokens') + 1], '1024')
                self.assertEqual(old_plan['argv'][old_plan['argv'].index('--kvmem-recent-tokens') + 1], '1024')
                self.assertEqual(old_plan['argv'][-2:], tail)

        poly_plan = {
            'backend': 'polystrata',
            'argv': ['python', 'server.py', '--budget', '32768', '--', '--tail', '1'],
            'native_argv': ['strata-poly', '--kvmem-budget', '32768', '--kvmem-gen-reserve', '1024', '--tail', '1'],
            'token_settings': {
                'effective': {'SinkTokens': 1024, 'RecentTokens': 1024},
                'sources': {'SinkTokens': 'auto', 'RecentTokens': 'auto'},
            },
        }
        apply_worker_keep_compat(poly_plan, {'backend': 'polystrata'})
        self.assertLess(poly_plan['argv'].index('--sink'), poly_plan['argv'].index('--recent'))
        self.assertLess(poly_plan['argv'].index('--recent'), poly_plan['argv'].index('--'))
        self.assertEqual(poly_plan['native_argv'][-2:], ['--tail', '1'])
        self.assertLess(
            poly_plan['native_argv'].index('--kvmem-sink-tokens'),
            poly_plan['native_argv'].index('--kvmem-recent-tokens'),
        )
        self.assertEqual(poly_plan['native_argv'][poly_plan['native_argv'].index('--kvmem-sink-tokens') + 1], '1024')

    def test_packaging_and_entry_manifests_include_keep_bands(self):
        manifests = (
            'scripts/windows/package-console.ps1',
            'scripts/windows/package-polystrata.ps1',
            'scripts/windows/package-backends.ps1',
            'scripts/windows/package-unified.py',
            'scripts/windows/start-ui.ps1',
            'scripts/linux/start-ui.sh',
        )
        for rel in manifests:
            text = (ROOT / rel).read_text(encoding='utf-8')
            self.assertIn('keep_bands.py', text, f'keep_bands.py missing from {rel}')

    @unittest.skipUnless(os.name == 'nt' and shutil.which('powershell.exe'), 'Windows PowerShell parity')
    def test_powershell_auto_keep_parity(self):
        cases = [(b, blk) for blk in BLOCKS for b in BUDGETS if b >= 2 * blk and b % blk == 0]
        script = (
            f". '{ROOT / 'scripts/windows/token-settings.ps1'}'\n"
            "$pairs = @(" + ','.join(f"@({b},{blk})" for b, blk in cases) + ")\n"
            "$out = foreach ($p in $pairs) { Resolve-KVMemAutoKeepTokens $p[0] $p[1] }\n"
            "$out | ConvertTo-Json -Compress\n"
        )
        res = subprocess.run(
            ['powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', script],
            capture_output=True, encoding='utf-8', timeout=20,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        ps_values = json.loads(res.stdout)
        py_values = [auto_keep_tokens(b, blk) for b, blk in cases]
        self.assertEqual(ps_values, py_values)

    @unittest.skipUnless(shutil.which('node'), 'Node.js parity')
    def test_javascript_auto_keep_parity(self):
        src = (ROOT / 'ui/monitor/launcher.js').read_text(encoding='utf-8')
        match = re.search(r'function computeAutoKeepTokens\([^)]*\)\s*\{[^}]+\}', src)
        self.assertIsNotNone(match, 'computeAutoKeepTokens not found in ui/monitor/launcher.js')
        cases = [(b, blk) for blk in BLOCKS for b in BUDGETS if b >= 2 * blk and b % blk == 0]
        js = (
            match.group(0) + '\n'
            f'const cases = {json.dumps(cases)};\n'
            'console.log(JSON.stringify(cases.map(([b, blk]) => computeAutoKeepTokens(b, blk))));\n'
        )
        res = subprocess.run(['node', '-e', js], capture_output=True, encoding='utf-8', timeout=15)
        self.assertEqual(res.returncode, 0, res.stderr)
        js_values = json.loads(res.stdout)
        py_values = [auto_keep_tokens(b, blk) for b, blk in cases]
        self.assertEqual(js_values, py_values)

    def test_capabilities_and_kvmem_keep_log_parsing(self):
        caps = json.loads((ROOT / 'scripts/launcher-capabilities.json').read_text(encoding='utf-8'))
        self.assertEqual(caps['backends']['radiance']['keep_allocation_revision'], 1)
        contract_hpp = (ROOT / 'kvmem/include/kvmem/launch_contract.hpp').read_text(encoding='utf-8')
        self.assertIn('keep_allocation_revision', contract_hpp)

        spec = importlib.util.spec_from_file_location('keep_console', ROOT / 'scripts/local-console.py')
        console = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(console)
        ctrl = console.Controller(ROOT, self.dir / 'state', 18199)
        ctrl.parse_scoring(['KVMEM_KEEP sink_tokens=1024 recent_tokens=1024 sink_source=auto recent_source=auto'])
        for k, v in {'sink_tokens': 1024, 'recent_tokens': 1024, 'sink_source': 'auto', 'recent_source': 'auto'}.items():
            self.assertEqual(ctrl.observed_scoring.get(k), v)


if __name__ == '__main__':
    unittest.main()
