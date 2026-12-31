"""PolyStrata Linux launch contracts: no GPU access, no model loading."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from launcher.plan import build_plan, scoring_settings
from launcher.export import render_script
from launcher import polystrata


class PolyStrataPlanTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.worker = self.root / 'workers' / 'polystrata' / 'strata-poly'
        self.worker.parent.mkdir(parents=True); self.worker.write_bytes(b'worker'); self.worker.chmod(0o755)
        self.model = self.root / 'model.gguf'; self.model.write_bytes(b'model')
        self.source = self.root / 'backends' / 'polystrata'
        (self.source / 'terminal' / 'serve').mkdir(parents=True)
        (self.source / 'terminal' / 'serve' / 'server.py').touch()
        (self.source / 'terminal' / 'serve' / 'kvmem.py').touch()
        (self.root / 'tools' / 'polystrata').mkdir(parents=True)
        (self.root / 'tools' / 'polystrata' / 'server.py').touch()
        (self.root / 'scripts').mkdir()
        shutil.copyfile(ROOT / 'scripts/launcher-capabilities.json',
                        self.root / 'scripts/launcher-capabilities.json')
        self.ordinal = mock.patch.object(polystrata, 'hip_ordinal', return_value=0)
        self.real_ordinal = polystrata.hip_ordinal
        self.ordinal.start(); self.addCleanup(self.ordinal.stop)
        self.inventory = mock.patch.object(polystrata, 'amd_gpu_inventory', return_value=[
            dict(uuid='GPU-b3daa19c59249446', name='AMD Radeon RX 7900 XT',
                 memory_mib='20464', vendor='amd')])
        self.inventory.start(); self.addCleanup(self.inventory.stop)

    @unittest.skipUnless(sys.platform == "linux", "Linux PolyStrata launch contracts")
    def test_split_model_links_survive_launch_planning(self):
        links = self.root / "linked model"
        links.mkdir()
        first = links / "model-00001-of-00002.gguf"
        first.symlink_to(self.model)
        plan = self.plan(Model=str(first.relative_to(self.root)))
        for argv in (plan["argv"], plan["native_argv"]):
            self.assertEqual(argv[argv.index("--model") + 1], str(first))

    def test_query_peak_quota(self):
        from launcher.recall import query_peak_percent
        base = dict(Backend='polystrata', Model=self.model.name, Gpu='GPU-b3daa19c59249446')
        self.assertEqual(query_peak_percent(base), 50)
        self.assertEqual(query_peak_percent(dict(base, RecallStrategy='layerwise')), 0)
        self.assertEqual(query_peak_percent(dict(base, RecallStrategy='layerwise', LayerwiseQueryScorer='qsa_indexer')), 50)
        for options in (dict(QueryScorer='meanq-cosine'), dict(ScoreAggregation='max'), dict(Lrfu=True),
                        dict(RecallStrategy='layerwise', LayerwiseQueryScorer='mean_k')):
            self.assertEqual(query_peak_percent(dict(base, **options)), 0)
            with self.assertRaises(ValueError):
                query_peak_percent(dict(base, QueryPeakPercent=50, **options))
        for invalid in (-1, 101, True, 25.5, '50'):
            with self.assertRaises(ValueError):
                query_peak_percent(dict(base, QueryPeakPercent=invalid))
        with self.assertRaises(ValueError):
            query_peak_percent(dict(Backend='ninfer', QueryPeakPercent=50))
        for percent in (None, 0, 25, 50, 75, 100):
            parameters = base.copy()
            if percent is not None:
                parameters['QueryPeakPercent'] = percent
            plan = build_plan(dict(schema_version=1, parameters=parameters), self.root, platform='linux')
            value = 50 if percent is None else percent
            for source, flag in (('argv', '--query-peak-percent'), ('native_argv', '--kvmem-query-peak-percent')):
                args = plan[source]
                self.assertEqual(args.count(flag), 1)
                self.assertEqual(args[args.index(flag)+1], str(value))
            self.assertEqual(plan['resolved_scoring']['query_peak_percent'], value)

    def plan(self, **settings):
        parameters = dict(Backend='polystrata', Model=str(self.model), Gpu='GPU-b3daa19c59249446')
        parameters.update(settings)
        return build_plan(dict(schema_version=1, parameters=parameters), self.root)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_sealkv_launch_and_incompatible_profiles(self):
        for fmt in ('sk4v4', 'sk4v2'):
            settings = dict(Gpu='GPU-00000000-0000-0000-0000-000000000001', KvType=fmt,
                            RecallStrategy='layerwise', BlockTokens=64, LayerwiseQueryScorer='qsa_indexer',
                            LayerwisePrefillScorer='indexer_raw', Concurrency=1, SpeculativeMode='none')
            result = self.plan(**settings)
            args = result['argv']
            self.assertEqual(args[args.index('--kv-type') + 1], fmt)
            self.assertEqual(args[args.index('--backend') + 1], 'cuda')
            self.assertIn('--kv-whole', result['native_argv'])
            self.assertIn('--no-graphs', result['native_argv'])
            for key, value in [('BlockTokens', 32), ('LayerwiseQueryScorer', 'mean_k'),
                               ('LayerwisePrefillScorer', 'attention'), ('Concurrency', 2),
                               ('Vision', True), ('RecallStrategy', 'legacy')]:
                with self.subTest(fmt=fmt, key=key), self.assertRaisesRegex(ValueError, 'SealKV'):
                    self.plan(**{**settings, key: value})

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_hip_rejects_cuda_only_kv(self):
        for kv in ('nvfp4', 'q4_0'):
            with self.subTest(kv=kv), self.assertRaisesRegex(ValueError, 'CUDA SM80'):
                self.plan(KvType=kv)

    def test_linux_nvfp4_requires_cuda_layerwise_and_qualified_qwen4_worker(self):
        from launcher.worker import require_launch_features
        from test_layerwise_launcher import contract
        from test_model_health import gguf

        gguf(self.model, meta={'general.architecture': 'qwen4exp'})
        params = dict(Backend='polystrata', Model=self.model.name, KvType='nvfp4',
                      Gpu='GPU-00000000-0000-0000-0000-000000000001', RecallStrategy='layerwise',
                      BlockTokens=64, SpeculativeMode='none')
        for invalid in (dict(RecallStrategy='legacy'), dict(Gpu='GPU-b3daa19c59249446'), dict(RocmPath='rocm')):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'NVFP4.*CUDA SM80'):
                build_plan(dict(schema_version=1, parameters={**params, **invalid}), self.root, platform='linux')

        params.update(LayerwiseQueryScorer='qsa_indexer', LayerwisePrefillScorer='indexer_raw')
        plan = build_plan(dict(schema_version=1, parameters=params), self.root, platform='linux')
        for source, flag, value in [('argv', '--backend', 'cuda'), ('argv', '--gpu', params['Gpu']),
                                    ('argv', '--kv-type', 'nvfp4'), ('native_argv', '--kv', 'nvfp4')]:
            args = plan[source]
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn('--kv-whole', plan['native_argv'])
        self.assertNotIn('--no-graphs', plan['native_argv'])
        caps = contract(model_architectures=['qwen4exp'], kv_formats=['q8_0', 'nvfp4'], qsa_indexer=True)
        caps.update(gpu_backend='cuda', model_kv_formats={'qwen4exp': ['q8_0', 'nvfp4']})
        effective = plan['effective_parameters']
        require_launch_features(caps, effective)
        with self.assertRaisesRegex(ValueError, 'NVFP4'):
            require_launch_features(dict(caps, model_kv_formats={'qwen4exp': ['q8_0']}), effective)
        with self.assertRaisesRegex(ValueError, 'CUDA worker'):
            require_launch_features(dict(caps, gpu_backend='hip'), effective)
        gguf(self.model, meta={'general.architecture': 'gemma4'})
        with self.assertRaisesRegex(ValueError, 'architecture'):
            require_launch_features(caps, effective)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_draft_vocabulary_and_batch_mtp_limits(self):
        data = self.source / 'terminal' / 'data'
        data.mkdir()
        (data / 'draft_vocab.bin').write_bytes(bytes(4))
        plan = self.plan(SpeculativeMode='mtp', DraftTokens=3, DraftVocabFile='en-cjk')
        argv = plan['argv']
        self.assertEqual(argv[argv.index('--draft-vocab-file')+1], 'en-cjk')
        self.assertIn(str(data / 'draft_vocab.bin'), plan['native_argv'])
        self.assertIn(str(data / 'draft_vocab.bin'), render_script(plan, self.root / 'run.lock'))
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            self.plan(SpeculativeMode='mtp', DraftTokens=3, Concurrency=2, BatchMtpCap=1)

    def test_history_default_and_overrides(self):
        for choice, flags in ((None, []), (True, ['--preserve-thinking']), (False, ['--no-preserve-thinking'])):
            params = dict(Backend='polystrata', Model='model.gguf', Gpu='GPU-b3daa19c59249446')
            if choice is not None:
                params['PreserveThinking'] = choice
            plan = build_plan(dict(schema_version=1, parameters=params), self.root, platform='linux')
            self.assertEqual([arg for arg in plan['argv'] if arg.endswith('preserve-thinking')], flags)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_default_argv_contract(self):
        p = self.plan(ApiKey='local-secret')
        args = p['argv']
        self.assertEqual(p['native_worker'], str(self.worker.resolve()))
        self.assertTrue(Path(args[0]).samefile(sys.executable))
        self.assertEqual(args[1], str((self.root / 'tools/polystrata/server.py').resolve()))
        for flag, value in [('--worker', str(self.worker.resolve())), ('--model', str(self.model.resolve())),
                            ('--backend', 'hip'), ('--gpu', '0'), ('--kvmem-block-tokens', '32'),
                            ('--host', '127.0.0.1'), ('--port', '18200'), ('--context', '262144'),
                            ('--budget', '16384'), ('--reserve', '2048'), ('--mtp-drafts', '0'),
                            ('--kv-type', 'q8_0'), ('--thinking-mode', 'on')]:
            self.assertEqual(args.count(flag), 1); self.assertEqual(args[args.index(flag) + 1], value)
        self.assertEqual(args[args.index('--') + 1:], ['--elastic-experts-headroom', '--elastic-headroom-mib',
                                                       'auto', '--elastic-physical-reserve-mib', '512'])
        self.assertEqual(p['environment']['STRATA_API_KEY'], '<redacted>')
        self.assertEqual(p['secret_env'], ['STRATA_API_KEY'])
        self.assertEqual(p['monitor_devices'], [dict(rank=0, hip_ordinal=0, uuid='GPU-b3daa19c59249446',
                                                      name='AMD Radeon RX 7900 XT', total_bytes=20464 * 1024 * 1024)])
        self.assertNotIn('local-secret', json.dumps(p))

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_scoring_flags_are_translated(self):
        p = self.plan(QueryScorer='meanq-cosine')
        args = p['argv']
        self.assertEqual(args[args.index('--query-scorer') + 1], 'meanq-cosine')
        self.assertEqual(args[args.index('--score-agg') + 1], 'max')
        self.assertIn('--lrfu', args); self.assertNotIn('--no-lrfu', args)
        self.assertEqual(p['resolved_scoring']['scorer'], 'meanq-cosine')
        self.assertTrue(p['resolved_scoring']['lrfu'])
        plain = self.plan()
        self.assertIn('--no-lrfu', plain['argv'])
        self.assertFalse(plain['resolved_scoring']['lrfu'])

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_draft_none_and_mtp_limits(self):
        p = self.plan(SpeculativeMode='none', DraftTokens=0)
        self.assertEqual(p['argv'][p['argv'].index('--mtp-drafts') + 1], '0')
        p_mtp = self.plan(SpeculativeMode='mtp')
        self.assertEqual(p_mtp['argv'][p_mtp['argv'].index('--mtp-drafts') + 1], '3')
        with self.assertRaises(ValueError):
            self.plan(SpeculativeMode='mtp', DraftTokens=4)
        with self.assertRaises(ValueError):
            self.plan(StageLayers=[64])

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_monitor_device_accepts_any_amd_gpu(self):
        other = [dict(uuid='GPU-0123456789abcdef', name='AMD Radeon RX 6800',
                      memory_mib='16384', vendor='amd')]
        with mock.patch.object(polystrata, 'amd_gpu_inventory', return_value=other):
            p = self.plan(Gpu='GPU-0123456789abcdef')
        self.assertEqual(p['monitor_devices'], [dict(
            rank=0, hip_ordinal=0, uuid='GPU-0123456789abcdef',
            name='AMD Radeon RX 6800', total_bytes=16384 * 1024 * 1024)])

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_monitor_device_without_inventory_keeps_identity(self):
        with mock.patch.object(polystrata, 'amd_gpu_inventory', return_value=[]):
            p = self.plan()
        self.assertEqual(p['monitor_devices'], [dict(
            rank=0, hip_ordinal=0, uuid='GPU-b3daa19c59249446')])

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_vision_contract_and_projector_discovery(self):
        vision = self.root / 'workers' / 'polystrata' / 'strata-vision'
        vision.write_bytes(b'vision'); vision.chmod(0o755)
        vision_hip = self.root / 'workers' / 'polystrata' / 'strata-vision-hip'
        vision_hip.write_bytes(b'vision'); vision_hip.chmod(0o755)
        mmproj = self.root / 'model-mmproj.gguf'; mmproj.write_bytes(b'mmproj')
        p = self.plan(Vision=True)
        args = p['argv']
        self.assertEqual(args[args.index('--vision-worker') + 1], str(vision.resolve()))
        self.assertEqual(args[args.index('--mmproj') + 1], str(mmproj.resolve()))
        self.assertEqual(args[args.index('--vision-device') + 1], 'cpu')
        self.assertEqual(args[args.index('--vision-tokens') + 1], '1024')
        resident = self.plan(Vision=True, VisionResidency='resident')['argv']
        self.assertEqual(resident[resident.index('--vision-worker') + 1], str(vision_hip.resolve()))
        self.assertEqual(resident[resident.index('--vision-device') + 1], 'gpu')

    def test_layerwise_cuda_overlay_and_dmtp(self):
        vision = self.worker.with_name('strata-vision')
        vision.write_bytes(b'vision')
        vision.chmod(0o755)
        (self.root / 'model-mmproj.gguf').write_bytes(b'projector')
        params = dict(Backend='polystrata', Model='model.gguf', Vision=True, VisionResidency='overlay',
                      Gpu='GPU-00000000-0000-0000-0000-000000000001', RecallStrategy='layerwise',
                      SpeculativeMode='dmtp', DraftTokens=7, DmtpDir='auto', LayerwiseMtpHistory='first-layer')
        plan = build_plan(dict(schema_version=1, parameters=params), self.root, platform='linux')
        args = plan['argv']
        for flag, expected in [('--draft-method', 'dmtp'), ('--dmtp-dir', 'auto'), ('--mtp-drafts', '7'),
                               ('--vision-worker', str(vision.resolve())), ('--vision-device', 'gpu')]:
            self.assertEqual(args[args.index(flag)+1], expected)
        self.assertIn('--vision-elastic', args)
        self.assertEqual(plan['native_argv'][plan['native_argv'].index('--window')+1], '8')

    def test_layerwise_cuda_argv_keeps_pin_flags_in_frontend(self):
        params = dict(Backend='polystrata', Model='model.gguf',
                      Gpu='GPU-00000000-0000-0000-0000-000000000001',
                      RecallStrategy='layerwise', LayerwiseQueryScorer='qsa_indexer',
                      LayerwisePrefillScorer='indexer_raw', LayerwiseIndexerHalfLife=4096,
                      PinEditSteps=20, PinRatio=.125, SpeculativeMode='mtp', DraftTokens=3,
                      LayerwiseMtpHistory='first-layer', WorkerArgs=['--elastic-experts'])
        plan = build_plan(dict(schema_version=1, parameters=params), self.root, platform='linux')
        args = plan['argv']
        for flag, value in [('--backend','cuda'), ('--gpu',params['Gpu']), ('--draft-method','mtp'),
                            ('--mtp-drafts','3'), ('--layerwise-mtp-history','first-layer'),
                            ('--layerwise-query-scorer','qsa_indexer'), ('--pin-edit-steps','20'),
                            ('--pin-ratio','0.125000')]:
            self.assertLess(args.index(flag), args.index('--'))
            self.assertEqual(args[args.index(flag)+1], value)
        self.assertNotIn('--pin-edit-steps', plan['native_argv'])
        self.assertIn('--kvmem-layerwise-query-scorer', plan['native_argv'])
        self.assertIn('--kvmem-mtp', plan['native_argv'])
        self.assertEqual(plan['native_argv'][plan['native_argv'].index('--window') + 1], '4')
        self.assertEqual(plan['resolved_scoring']['block_tokens'], 32)
        self.assertEqual(plan['resolved_scoring']['pin_ratio_ppm'], 125000)
        self.assertEqual(plan['resolved_scoring']['pin_cap'], 'unlimited')
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            build_plan(dict(schema_version=1, parameters=dict(params, Gpu='GPU-b3daa19c59249446')),
                       self.root, platform='linux')

    def test_skydive_preset_shared_prefix_mib_contract(self):
        from launcher.config import normalize

        launcher_js = (ROOT / 'ui/monitor/launcher.js').read_text(encoding='utf-8')
        m = re.search(
            r"id:'polystrata-skydive'.*?WorkerArgs:\[([^\]]+)\]",
            launcher_js,
            flags=re.S,
        )
        self.assertIsNotNone(m, 'polystrata-skydive preset WorkerArgs missing from launcher.js')
        preset_worker_args = re.findall(r"'([^']+)'", m.group(1))
        self.assertIn('--shared-prefix-mib', preset_worker_args)
        self.assertEqual(preset_worker_args[preset_worker_args.index('--shared-prefix-mib') + 1], '512')

        # Validate the built-in polystrata-skydive WorkerArgs through config.normalize() and polystrata plan
        for mib in ('0', '512', '65536'):
            args_in = (
                list(preset_worker_args)
                if mib == '512'
                else ['--elastic-experts-headroom', '--elastic-headroom-mib', 'auto',
                      '--elastic-physical-reserve-mib', '512', '--shared-prefix-mib', mib]
            )
            cfg = dict(
                schema_version=1,
                parameters=dict(
                    Backend='polystrata',
                    Model='model.gguf',
                    Gpu='GPU-b3daa19c59249446',
                    Budget=16384,
                    Reserve=2048,
                    RetainedSessions=8,
                    VramReserveMiB=256,
                    WorkerArgs=args_in,
                ),
            )
            normalized = normalize(cfg, {'polystrata', 'llamacpp'}, path_root=self.root)
            self.assertEqual(normalized['parameters']['WorkerArgs'], args_in)
            plan = build_plan(normalized, self.root, platform='linux')
            tail = plan['argv'][plan['argv'].index('--') + 1:]
            self.assertEqual(tail, args_in)
            self.assertEqual(tail[tail.index('--shared-prefix-mib') + 1], mib)

        # Reject out-of-range, negative, non-numeric, incomplete, duplicate, and wrong-backend forms
        for bad_args, pattern in (
            (['--shared-prefix-mib', '65537'], r'Shared prefix cache must be 0\.\.65536 MiB'),
            (['--shared-prefix-mib', '-1'], r'Unsupported or incomplete native option'),
            (['--shared-prefix-mib', 'abc'], r'Unsupported or incomplete native option'),
            (['--shared-prefix-mib'], r'Unsupported or incomplete native option'),
            (['--shared-prefix-mib', '512', '--shared-prefix-mib', '512'], r'duplicate native option'),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                normalize(
                    dict(schema_version=1, parameters=dict(Backend='polystrata', WorkerArgs=bad_args)),
                    {'polystrata'},
                    path_root=self.root,
                )

        with self.assertRaisesRegex(ValueError, r'Unsupported or incomplete native option'):
            normalize(
                dict(schema_version=1, parameters=dict(Backend='llamacpp', WorkerArgs=['--shared-prefix-mib', '512'])),
                {'llamacpp'},
                path_root=self.root,
            )

    def test_windows_plan_is_rejected(self):
        with self.assertRaises(ValueError):
            build_plan(dict(schema_version=1, parameters=dict(Backend='polystrata', Model=str(self.model),
                                                              Gpu='GPU-b3daa19c59249446')), self.root, platform='windows')

    def test_hip_uuid_is_strict(self):
        with self.assertRaises(ValueError):
            self.real_ordinal('GPU-xyz')

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_cache_min_tokens_forwarding(self):
        plain = self.plan()
        self.assertNotIn('--cache-min-tokens', plain['argv'])
        self.assertNotIn('--kvmem-cache-min-tokens', plain['native_argv'])
        self.assertEqual(plain['effective_parameters']['CacheMinTokens'], 0)
        filtered = self.plan(CacheMinTokens=2048)
        self.assertEqual(filtered['argv'][filtered['argv'].index('--cache-min-tokens') + 1], '2048')
        self.assertEqual(filtered['native_argv'][filtered['native_argv'].index('--kvmem-cache-min-tokens') + 1], '2048')
        self.assertEqual(filtered['effective_parameters']['CacheMinTokens'], 2048)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux PolyStrata launch contracts')
    def test_script_binds_secret_and_native_worker(self):
        plan = self.plan(ApiKey='local-secret')
        plan['worker'] = {'executable_sha256': 'a' * 64}
        key = self.root / 'key.txt'; key.write_text('local-secret\n')
        script = render_script(plan, self.root / 'run.lock', dict(kind='file', path=str(key)))
        self.assertIn('export STRATA_API_KEY="${kvmem_api_key}"', script)
        self.assertNotIn('<redacted>', script)
        self.assertIn('sha256sum', script)
        self.assertIn(str(self.worker.resolve()), script)
        self.assertIn('"${kvmem_api_key}"', script)
        if shutil.which('bash'):
            run = subprocess.run(['bash', '-n'], input=script, text=True)
            self.assertEqual(run.returncode, 0)


if __name__ == '__main__':
    unittest.main()
