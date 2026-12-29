"""Portable launch contract: independent invariants and legacy CLI comparisons."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from launcher.plan import build_plan, token_settings, capabilities
from launcher.config import normalize
from launcher.worker import probe_worker, require_launch_features
from launcher.export import render_script

GPU = 'GPU-00000000-0000-0000-0000-000000000001'


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Hosted Windows TEMP may use an 8.3 alias (RUNNER~1). Use one path
        # spelling for exact argv comparisons with PowerShell's FullName.
        self.directory = Path(self.tmp.name).resolve()
        self.worker = self.directory / 'worker with spaces.exe'
        self.worker.write_text('#!/bin/sh\nexit 0\n')
        self.worker.chmod(0o755)
        self.models = {}
        for backend, extension in [('ninfer', 'ninfer'), ('llamacpp', 'gguf')]:
            path = self.directory / ('model with spaces.' + extension)
            path.touch()
            self.models[backend] = path

    def config(self, backend='ninfer', **values):
        return {'schema_version': 1, 'parameters': dict(Backend=backend,
            Model=str(self.models[backend]), Worker=str(self.worker), Gpu=GPU, **values)}

    def plan(self, backend='ninfer', **values):
        return build_plan(self.config(backend, **values))

    def test_kv_rejections_name_the_backend_format_and_choices(self):
        with self.assertRaisesRegex(ValueError, 'NInfer.*q4_0.*int8.*k8v4'):
            self.plan('ninfer', KvType='q4_0')
        with self.assertRaisesRegex(ValueError, 'llama.cpp.*K=k8v4.*q8_0.*q4_0'):
            self.plan('llamacpp', KvType='k8v4')
        with self.assertRaisesRegex(ValueError, 'llama.cpp.*K=f16, V=q4_0.*q8_0'):
            self.plan('llamacpp', KvTypeK='f16', KvTypeV='q4_0')
        self.models['polystrata'] = self.models['llamacpp']
        with self.assertRaisesRegex(ValueError, 'PolyStrata.*k8v4.*Qwen4.*q8_0'):
            normalize(self.config('polystrata', KvType='k8v4'), ['polystrata'])

    def test_polystrata_dflash2_assets_and_policy(self):
        self.models['polystrata'] = self.models['llamacpp']
        draft = self.directory / 'draft file.safetensors'
        draft.touch()
        good = dict(SpeculativeMode='dflash2', DraftModel=str(draft), DraftTokens=5, KvType='q8_0')
        def settings(**changes):
            cfg = self.config('polystrata', **{**good, **changes})
            return normalize(cfg, ['polystrata'])['parameters']
        self.assertEqual(settings()['DraftPolicy'], 'adaptive')
        self.assertEqual(settings(DraftTokens=7)['DraftTokens'], 7)
        self.assertEqual(settings(Concurrency=8)['Concurrency'], 8)
        for bad in (dict(Concurrency=9), dict(DraftTokens=8), dict(Vision=True), dict(KvType='f16'),
                    dict(Concurrency=2, BatchMtpCap=0), dict(DraftVocabFile='en-cjk'),
                    dict(RecallStrategy='layerwise'), dict(DraftModel=str(self.models['llamacpp'])),
                    dict(DraftModel=''), dict(SpeculativeMode='mtp', DraftTokens=3)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                settings(**bad)

    def test_explicit_ninfer_thinking_flags_and_worker_requirement(self):
        for mode, preserve in (('on', False), ('off', True)):
            with self.subTest(mode=mode, preserve=preserve):
                plan = self.plan(ThinkingMode=mode, PreserveThinking=preserve)
                self.assertIn('--thinking' if mode == 'on' else '--no-thinking', plan['argv'])
                self.assertIn('--preserve-thinking' if preserve else '--no-preserve-thinking', plan['argv'])
                caps = {'explicit_thinking_switches': mode == 'off', 'legacy_query_replay_revision': 1}
                if mode == 'on':
                    with self.assertRaisesRegex(ValueError, 'Update the NInfer worker'):
                        require_launch_features(caps, plan['effective_parameters'])
                caps['explicit_thinking_switches'] = mode == 'on'
                require_launch_features(caps, plan['effective_parameters'])
        argv = self.plan()['argv']
        for flag in ('--thinking', '--no-thinking', '--preserve-thinking', '--no-preserve-thinking'):
            self.assertNotIn(flag, argv)

    def test_ninfer_gpu_vision_overlay(self):
        plan = self.plan(Vision=True, VisionResidency='overlay', Concurrency=2)
        argv = plan['argv']
        self.assertIn('--vision', argv)
        self.assertEqual(argv[argv.index('--vision-residency') + 1], 'overlay')
        self.assertNotIn('--cpu-vision-idle-seconds', argv)

        capabilities = {'legacy_query_replay_revision': 1, 'recall_strategies': {
            'layerwise': {'vision_residency': ['resident', 'cpu']},
        }}
        with self.assertRaisesRegex(ValueError, 'does not support NInfer GPU Vision overlay'):
            require_launch_features(capabilities, plan['effective_parameters'])
        capabilities['recall_strategies']['layerwise']['vision_residency'].append('overlay')
        require_launch_features(capabilities, plan['effective_parameters'])

        with self.assertRaisesRegex(ValueError, 'requires Vision and a single GPU'):
            self.plan(VisionResidency='overlay')
        config = self.config(Vision=True, VisionResidency='overlay')
        config['parameters']['Gpu'] = GPU + ',GPU-00000000-0000-0000-0000-000000000002'
        with self.assertRaisesRegex(ValueError, 'requires Vision and a single GPU'):
            build_plan(config)
        with self.assertRaisesRegex(ValueError, 'only supported by NInfer'):
            self.plan('llamacpp', Vision=True, VisionResidency='overlay')

    def test_polystrata_gpu_vision_overlay_config_validation(self):
        base = dict(Backend='polystrata', Model=str(self.models['llamacpp']), Worker=str(self.worker),
                    Gpu=GPU, Vision=True, VisionResidency='overlay')
        poly_cfg = lambda **kw: {'schema_version': 1, 'parameters': {**base, **kw}}
        ok = normalize(poly_cfg(), ['polystrata'])
        self.assertEqual(ok['parameters']['VisionResidency'], 'overlay')
        with self.assertRaisesRegex(ValueError, 'single NVIDIA GPU'):
            normalize(poly_cfg(Gpu=GPU + ',GPU-00000000-0000-0000-0000-000000000002'), ['polystrata'])
        with self.assertRaisesRegex(ValueError, 'AMD HIP'):
            normalize(poly_cfg(RocmPath='C:/rocm'), ['polystrata'])
        with self.assertRaisesRegex(ValueError, 'AMD HIP'):
            normalize(poly_cfg(Gpu='GPU-' + 'a' * 32), ['polystrata'])
        lw = normalize(poly_cfg(RecallStrategy='layerwise'), ['polystrata'])
        self.assertEqual(lw['parameters']['VisionResidency'], 'overlay')
        with self.assertRaisesRegex(ValueError, 'resident, overlay, cpu or dynamic'):
            normalize(poly_cfg(VisionResidency='invalid'), ['polystrata'])
        with self.assertRaisesRegex(ValueError, 'only supported by llama.cpp'):
            normalize(poly_cfg(VisionResidency='dynamic'), ['polystrata'])

    def test_llamacpp_dynamic_vision_residency(self):
        mmproj = self.directory / 'mmproj.gguf'
        mmproj.write_text('gguf', encoding='utf-8')
        plan = self.plan('llamacpp', Vision=True, Mmproj=str(mmproj), VisionResidency='dynamic')
        self.assertIn('--mmproj-dynamic', plan['argv'])
        self.assertNotIn('--mmproj-offload', plan['argv'])
        self.assertNotIn('--no-mmproj-offload', plan['argv'])

    def test_ninfer_embedding_placement(self):
        caps = {'legacy_query_replay_revision': 1}
        for values in ({}, {'EmbeddingPlacement': 'vram'}):
            plan = self.plan(**values)
            self.assertNotIn('--embedding-residency', plan['argv'])
            require_launch_features(caps, plan['effective_parameters'])

        for recall in ('legacy', 'layerwise'):
            plan = self.plan(EmbeddingPlacement='ram', RecallStrategy=recall)
            argv = plan['argv']
            self.assertEqual(argv.count('--embedding-residency'), 1)
            self.assertEqual(argv[argv.index('--embedding-residency') + 1], 'host')
            with self.assertRaisesRegex(ValueError, 'does not support NInfer host embeddings'):
                require_launch_features(caps, plan['effective_parameters'])
        require_launch_features(dict(caps, host_embedding=True),
                                self.plan(EmbeddingPlacement='ram')['effective_parameters'])
        with self.assertRaisesRegex(ValueError, 'must be vram or ram'):
            self.plan(EmbeddingPlacement='host')
        with self.assertRaisesRegex(ValueError, 'configures NInfer and Radiance only'):
            self.plan('llamacpp', EmbeddingPlacement='ram')

    def test_ninfer_legacy_embedding_and_cuda_graph_allowance(self):
        graph = ['--cuda-graph-allowance-mib', '16']
        config = self.config(WorkerArgs=['--embedding-residency', 'host', *graph])
        plan = build_plan(config)
        argv = plan['argv']
        self.assertEqual(plan['effective_parameters']['EmbeddingPlacement'], 'ram')
        self.assertEqual(plan['effective_parameters']['WorkerArgs'], graph)
        self.assertEqual(argv.count('--embedding-residency'), 1)
        self.assertEqual(argv[argv.index('--embedding-residency') + 1], 'host')
        self.assertEqual(argv[argv.index(graph[0]) + 1], graph[1])
        self.assertEqual(config['parameters']['WorkerArgs'], ['--embedding-residency', 'host', *graph])

        device = self.plan(WorkerArgs=['--embedding-residency', 'device'])
        self.assertEqual(device['effective_parameters']['EmbeddingPlacement'], 'vram')
        self.assertNotIn('--embedding-residency', device['argv'])
        with self.assertRaisesRegex(ValueError, 'EmbeddingPlacement conflicts'):
            self.plan(EmbeddingPlacement='vram', WorkerArgs=['--embedding-residency', 'host'])
        with self.assertRaisesRegex(ValueError, 'duplicate native option'):
            self.plan(WorkerArgs=['--embedding-residency', 'host'] * 2)
        with self.assertRaisesRegex(ValueError, 'duplicate native option'):
            self.plan(WorkerArgs=graph * 2)
        with self.assertRaisesRegex(ValueError, 'Unsupported or incomplete native option'):
            self.plan(WorkerArgs=[graph[0], '-1'])
        with self.assertRaisesRegex(ValueError, 'Unsupported or incomplete native option'):
            self.plan('llamacpp', WorkerArgs=graph)

    def test_full_query_limits_require_new_worker_without_changing_requested_values(self):
        cases = ({}, {'QueryMaxTokens': 512}, {'QueryReplayMaxTokens': 2048},
                 {'QueryMaxTokens': 0, 'QueryReplayMaxTokens': 2048},
                 {'QueryMaxTokens': 512, 'QueryReplayMaxTokens': 0},
                 {'QueryMaxTokens': 0, 'QueryReplayMaxTokens': 0})
        for limits in cases:
            parameters = self.plan(**limits)['effective_parameters']
            for capabilities in ({}, *({'legacy_query_replay_revision': value}
                                      for value in (None, False, True, 0, -1, '1', 1.0))):
                with self.subTest(limits=limits, capabilities=capabilities), self.assertRaisesRegex(
                        ValueError, 'both QueryMaxTokens and QueryReplayMaxTokens'):
                    require_launch_features(capabilities, parameters)
            for revision in (1, 2):
                with self.subTest(limits=limits, revision=revision):
                    before = dict(parameters)
                    require_launch_features({'legacy_query_replay_revision': revision}, parameters)
                    self.assertEqual(parameters, before)
            argv = self.plan(**limits)['argv']
            for key, flag in (('QueryMaxTokens', '--kvmem-query-max-tokens'),
                              ('QueryReplayMaxTokens', '--kvmem-query-replay-max-tokens')):
                self.assertEqual(argv[argv.index(flag) + 1], str(limits.get(key, 0)))
        # Direct callers may supply an unexpanded parameter set.
        with self.assertRaisesRegex(ValueError, 'full Query/replay'):
            require_launch_features({}, {'Backend': 'ninfer'})

    def test_explicit_bounded_query_remains_compatible_with_old_workers(self):
        for backend in ('ninfer', 'llamacpp'):
            for limits in ((1, 1), (512, 2048)):
                p = self.plan(backend, QueryMaxTokens=limits[0], QueryReplayMaxTokens=limits[1])['effective_parameters']
                require_launch_features({}, p)
        for backend in ('llamacpp', 'polystrata', 'radiance'):
            require_launch_features({}, {'Backend': backend})
        for flag in ('--kvmem-query-max-tokens', '--kvmem-query-replay-max-tokens'):
            for args in ([flag, '0'], [flag + '=0']):
                with self.subTest(args=args), self.assertRaisesRegex(ValueError, 'native option'):
                    self.plan(QueryMaxTokens=512, QueryReplayMaxTokens=2048, WorkerArgs=args)

    def test_token_invariants_cover_page_boundaries(self):
        for backend in ('ninfer', 'llamacpp', 'polystrata'):
            for reserve in (128, 129, 255, 256, 1023, 1024):
                values = dict(Budget=1099, Reserve=reserve, SinkTokens=65,
                              RecentTokens=66, Prefill=517, Context=4096)
                plan = token_settings(backend, values)
                p, block = plan['effective'], plan['block_tokens']
                for key in ('Budget', 'Reserve', 'SinkTokens', 'RecentTokens'):
                    self.assertEqual(p[key] % block, 0)
                self.assertLessEqual(p['SinkTokens'] + p['RecentTokens'], p['Budget'])
                self.assertLessEqual(p['Budget'] + p['Reserve'], p['Context'])
                if backend != 'llamacpp':
                    self.assertLessEqual(p['Prefill'], p['Reserve'])
                if backend == 'ninfer':
                    self.assertEqual(p['Prefill'] % 128, 0)

    def test_capability_probe_and_digest_must_describe_the_same_worker(self):
        capability = dict(schema_version=1, backend='ninfer', query_scoring_revision=2,
                          independent_graph_lrfu=True, signed_lrfu_hits=True)
        def replace_during_probe(*args, **kwargs):
            replacement = self.worker.with_name('replacement.exe')
            replacement.write_text('a different worker without this contract\n')
            os.replace(replacement, self.worker)
            return subprocess.CompletedProcess(args[0], 0, stdout=json.dumps(capability), stderr='')
        with patch('launcher.worker.subprocess.run', side_effect=replace_during_probe):
            with self.assertRaisesRegex(ValueError, 'Worker changed'):
                probe_worker(self.worker, 'ninfer')

    def test_llamacpp_sealkv_options(self):
        for mode in ('sk4v4', 'sk4v2', 'sk2v2'):
            with self.subTest(mode=mode):
                argv = self.plan('llamacpp', KvTypeK=mode, KvTypeV=mode)['argv']
                self.assertEqual(argv[argv.index('--sealkv') + 1], mode)
                self.assertNotIn('--cache-type-k', argv)
                self.assertNotIn('--cache-type-v', argv)
                self.assertIn('--no-kvmem', argv)
                self.assertFalse(any(x.startswith('--kvmem') for x in argv))
        with self.assertRaisesRegex(ValueError, 'CUDA SM80'):
            data = self.config('llamacpp', KvType='sk4v4')
            data['parameters']['Gpu'] = 'GPU-0123456789abcdef0123456789abcdef'
            build_plan(data, platform='windows')
        for good in (
            dict(KvTypeK='sk4v4', KvTypeV='sk4v4', Concurrency=2),
            dict(KvTypeK='sk4v4', KvTypeV='sk4v4', SpeculativeMode='mtp', DraftTokens=3),
            dict(KvTypeK='sk4v2', KvTypeV='sk4v2', SpeculativeMode='dflash2', DraftTokens=5,
                 DraftModel=str(self.models['llamacpp'])),
        ):
            with self.subTest(good=good):
                argv = self.plan('llamacpp', **good)['argv']
                self.assertIn('--sealkv', argv)
                self.assertIn('--no-kvmem', argv)
                if 'Concurrency' in good:
                    self.assertEqual(argv[argv.index('--parallel') + 1], '2')
                if good.get('SpeculativeMode') == 'mtp':
                    self.assertEqual(argv[argv.index('--spec-type') + 1], 'draft-mtp')
                if good.get('SpeculativeMode') == 'dflash2':
                    self.assertEqual(argv[argv.index('--spec-type') + 1], 'draft-dflash')
        for bad in (
            dict(KvTypeK='sk4v4', KvTypeV='q8_0'),
            dict(KvTypeK='sk4v4', KvTypeV='sk4v2'),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.plan('llamacpp', **bad)

    def test_llamacpp_draft_gpu_layers(self):
        draft = dict(SpeculativeMode='dflash2', DraftTokens=5, DraftModel=str(self.models['llamacpp']))
        flags = ('--spec-draft-ngl', '-ngld', '--n-gpu-layers-draft')
        for flag in flags:
            for value in ('0', '5'):
                with self.subTest(flag=flag, value=value):
                    plan = self.plan('llamacpp', **draft, WorkerArgs=['--n-gpu-layers', '47', flag, value])
                    self.assertEqual(plan['argv'][-4:], ['--n-gpu-layers', '47', flag, value])
            with self.assertRaises(ValueError):
                self.plan('ninfer', WorkerArgs=[flag, '0'])
        for args in (['-ngld'], ['-ngld', '-1'], ['-ngld', '1.5'], ['-ngld', '0;echo'],
                     ['-ngld', '0', '--spec-draft-ngl', '1']):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.plan('llamacpp', **draft, WorkerArgs=args)

    def test_fixed_lora(self):
        adapter = self.directory / 'rank two.gguf'
        adapter.touch()
        argv = self.plan('llamacpp', Lora=str(adapter), LoraScale=-0.5)['argv']
        start = argv.index('--lora')
        self.assertEqual(argv[start:start+4], ['--lora', str(adapter), '--lora-scale', '-0.5'])
        self.assertNotIn('--lora', self.plan('llamacpp')['argv'])
        for scale in (0, -0.5, 1e-300):
            planned = self.plan('llamacpp', Lora=str(adapter), LoraScale=scale)['argv']
            self.assertEqual(float(planned[planned.index('--lora-scale')+1]), scale)
        for values in [dict(LoraScale=0.5), dict(Lora=str(adapter), LoraScale=float('nan')),
                       dict(Lora=str(adapter.with_suffix('.missing')))]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.plan('llamacpp', **values)
        with self.assertRaises(ValueError):
            self.plan('ninfer', Lora=str(adapter))
        with self.assertRaisesRegex(ValueError, 'worker'):
            require_launch_features({}, {'Lora': str(adapter)})

    def test_zero_native_prefill_sentinel_is_explicit(self):
        result = token_settings('ninfer', dict(Budget=1024, Reserve=512, SinkTokens=0,
                                              RecentTokens=64, Prefill=0, Context=2048))
        self.assertEqual(result['effective']['Prefill'], 512)
        self.assertEqual(result['effective']['SinkTokens'], 256)
        self.assertEqual(result['sources']['SinkTokens'], 'auto')
        self.assertEqual(result['sources']['RecentTokens'], 'explicit')

    def test_invalid_token_capacity_and_small_reserve_fail(self):
        for values in (dict(Budget=128, Reserve=128, SinkTokens=128, RecentTokens=64),
                       dict(Budget=1024, Reserve=1024, Context=1024),
                       dict(Budget=64, Reserve=128),
                       dict(Reserve=64),
                       dict(Budget=128, Reserve=128, RecentTokens=128)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.plan(**values)

    def test_effective_token_values_are_the_only_emitted_values(self):
        result = self.plan(Budget=1296, Reserve=385, Prefill=257,
                           SinkTokens=65, RecentTokens=64, Context=2048)
        args = result['argv']
        for flag, expected in [('--kvmem-budget', '1280'), ('--kvmem-gen-reserve', '384'),
                               ('--prefill-chunk', '256'), ('--kvmem-sink-tokens', '128'),
                               ('--kvmem-recent-tokens', '64')]:
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(args[args.index(flag) + 1], expected)
        self.assertEqual(result['requested_parameters']['Budget'], 1296)

    def test_unlimited_output_maps_to_native_semantics(self):
        self.assertNotIn('--default-max-tokens', self.plan(MaxTokens=0)['argv'])
        args = self.plan('llamacpp', MaxTokens=0)['argv']
        self.assertEqual(args[args.index('-n') + 1], '-1')

    def test_query_controls_are_independent_and_have_explicit_defaults(self):
        args = self.plan()['argv']
        self.assertIn('--no-kvmem-lrfu', args)
        self.assertEqual(args[args.index('--kvmem-graph-alpha') + 1], '0.2')
        args = self.plan(QueryScorer='meanq-cosine', GraphAlpha=.35, Lrfu=False,
                         ScoreAggregation='mean', QueryMaxTokens=128, QueryReplayMaxTokens=1024)['argv']
        for flag, value in [('--kvmem-graph-alpha', '0.35'), ('--kvmem-score-agg', 'mean'),
                            ('--kvmem-query-max-tokens', '128'), ('--kvmem-query-replay-max-tokens', '1024')]:
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn('--no-kvmem-lrfu', args)

    def test_ninfer_full_query_and_unlimited_replay_defaults(self):
        for values in ({}, {'QueryMaxTokens': 0, 'QueryReplayMaxTokens': 0}):
            result = self.plan(**values)
            for key in ('query_max_tokens', 'query_replay_max_tokens'):
                self.assertEqual(result['resolved_scoring'][key], 0)
        for key in ('QueryMaxTokens', 'QueryReplayMaxTokens'):
            with self.assertRaises(ValueError):
                self.plan(**{key: -1})
            with self.assertRaises(ValueError):
                self.plan('llamacpp', **{key: 0})

    def test_ninfer_explicit_no_drafting(self):
        args = self.plan('ninfer', SpeculativeMode='none', NgramDrafts=0)['argv']
        self.assertEqual(args[args.index('--spec') + 1], 'none')
        self.assertNotIn('--draft-tokens', args)

    def test_speculative_capability_boundaries(self):
        for backend, values in [('ninfer', dict(SpeculativeMode='dflash2', DraftPolicy='adaptive')),
                                ('llamacpp', dict(SpeculativeMode='mtp', DraftTokens=6)),
                                ('llamacpp', dict(SpeculativeMode='dflash2', DraftTokens=16,
                                                  DraftModel=str(self.models['llamacpp']))),
                                ('ninfer', dict(SpeculativeMode='none', NgramDrafts=5)),
                                ('llamacpp', dict(SpeculativeMode='dflash2')),
                                ('ninfer', dict(MtpDrafts=4, DraftTokens=3))]:
            with self.subTest(backend=backend, values=values), self.assertRaises(ValueError):
                self.plan(backend, **values)

    def test_llamacpp_default_prefill_is_512(self):
        from launcher.config import ENGINE_DEFAULTS
        self.assertEqual(ENGINE_DEFAULTS['llamacpp']['Prefill'], 512)
        self.assertEqual(ENGINE_DEFAULTS['llamacpp']['SpeculativeMode'], 'none')
        self.assertEqual(ENGINE_DEFAULTS['llamacpp']['DraftTokens'], 0)
        self.assertEqual(ENGINE_DEFAULTS['llamacpp']['DraftPolicy'], 'fixed')
        self.assertIs(ENGINE_DEFAULTS['llamacpp']['Vision'], False)
        plan = self.plan('llamacpp')
        argv = plan['argv']
        self.assertEqual(plan['token_settings']['effective']['Prefill'], 512)
        self.assertEqual(argv[argv.index('-b') + 1], '512')
        self.assertEqual(argv[argv.index('-ub') + 1], '512')
        override = self.plan('llamacpp', Prefill=256)
        self.assertEqual(override['argv'][override['argv'].index('-b') + 1], '256')
        self.assertEqual(override['argv'][override['argv'].index('-ub') + 1], '256')

    def test_llamacpp_dflash2_launch_contract_rejects_inkling_dspark(self):
        from launcher.worker import require_launch_features
        from test_model_health import gguf
        target = self.directory / 'glimmer-target.gguf'
        dspark = self.directory / 'inkling-dspark.gguf'
        gguf(target, meta={'general.architecture': 'muse-glimmer', 'muse-glimmer.embedding_length': 2048})
        gguf(dspark, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 2048},
             tensor='markov_w1.weight')
        with self.assertRaisesRegex(ValueError, 'Inkling dSpark'):
            require_launch_features({'backend': 'llamacpp'}, {
                'Backend': 'llamacpp',
                'Model': str(target),
                'SpeculativeMode': 'dflash2',
                'DraftTokens': 5,
                'DraftModel': str(dspark),
            })

    def test_llamacpp_dflash2_allows_up_to_15_draft_tokens(self):
        draft = self.models['llamacpp']
        for count in (1, 5, 7, 15):
            with self.subTest(count=count):
                plan = self.plan('llamacpp', SpeculativeMode='dflash2', DraftTokens=count, DraftModel=str(draft))
                args = plan['argv']
                self.assertEqual(args[args.index('--spec-type') + 1], 'draft-dflash')
                self.assertEqual(args[args.index('--spec-draft-n-max') + 1], str(count))
                self.assertEqual(args[args.index('--spec-draft-model') + 1], str(draft))

    def test_llamacpp_hip_launch_plan_shared_rocm_and_probe_env(self):
        amd_win_uuid = 'GPU-0123456789abcdef0123456789abcdef'
        amd_linux_uuid = 'GPU-0123456789abcdef'
        for layout in ('polystrata', 'runtime'):
            with self.subTest(layout=layout):
                pkg = self.directory / f'amd-pkg-{layout}'
                worker = pkg / 'workers/llamacpp/llama-kvmem-server.exe'
                worker.parent.mkdir(parents=True); worker.touch()
                rocm_root = pkg / ('workers/polystrata/rocm' if layout == 'polystrata' else 'runtime/rocm')
                (rocm_root / 'bin').mkdir(parents=True)
                (rocm_root / 'bin/amdhip64_7.dll').touch()
                fake_dev = [{'uuid': amd_win_uuid, 'ordinal': 1, 'name': 'AMD Radeon RX 9070 XT', 'pci_bus_id': '0000:03:00.0'}]
                data = self.config('llamacpp')
                data['parameters'].update(Worker=str(worker), Gpu=amd_win_uuid)
                with patch('console_hardware.windows_hip_inventory', return_value=fake_dev):
                    plan = build_plan(data, platform='windows')
                self.assertEqual(plan['gpu_backend'], 'hip')
                self.assertEqual(plan['argv'][plan['argv'].index('--device') + 1], 'ROCm0')
                self.assertEqual(plan['environment']['HIP_VISIBLE_DEVICES'], '1')
                self.assertNotIn('CUDA_VISIBLE_DEVICES', plan['environment'])
                self.assertEqual(plan['environment']['ROCM_PATH'], str(rocm_root.resolve()))
                self.assertEqual(plan['environment']['HIP_PATH'], str(rocm_root.resolve()))
                self.assertTrue(plan['environment']['PATH'].startswith(str((rocm_root / 'bin').resolve())))
                self.assertEqual(plan['monitor_devices'][0]['hip_ordinal'], 1)
                # HIP worker rejects NVIDIA UUID.
                bad_nv = self.config('llamacpp')
                bad_nv['parameters'].update(Worker=str(worker), Gpu=GPU)
                with self.assertRaisesRegex(ValueError, 'AMD HIP build'):
                    build_plan(bad_nv, platform='windows')
                # probe_worker prepends shared ROCm bin directory for llamacpp.
                cap = dict(schema_version=1, backend='llamacpp', query_scoring_revision=2,
                           independent_graph_lrfu=True, signed_lrfu_hits=True)
                seen_env = {}
                def fake_run(cmd, **kwargs):
                    seen_env.update(kwargs.get('env', {}))
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(cap), stderr='')
                with patch('launcher.worker.subprocess.run', side_effect=fake_run):
                    probe_worker(worker, 'llamacpp')
                self.assertIn(str((rocm_root / 'bin').resolve()), seen_env.get('PATH', '').split(os.pathsep))
        # CUDA worker rejects AMD HIP UUID (both local cublas and unified runtime/cuda layout).
        cuda_dir = self.directory / 'cuda-llama'
        cuda_worker = cuda_dir / 'llama-kvmem-server.exe'
        cuda_dir.mkdir(); cuda_worker.touch(); (cuda_dir / 'cublas64_12.dll').touch()
        bad_amd = self.config('llamacpp')
        bad_amd['parameters'].update(Worker=str(cuda_worker), Gpu=amd_win_uuid)
        with self.assertRaisesRegex(ValueError, 'NVIDIA CUDA build'):
            build_plan(bad_amd, platform='windows')
        nv_unified = self.directory / 'nv-unified-pkg'
        nv_worker = nv_unified / 'workers/llamacpp/llama-kvmem-server.exe'
        nv_worker.parent.mkdir(parents=True); nv_worker.touch()
        (nv_unified / 'runtime/cuda').mkdir(parents=True)
        (nv_unified / 'runtime/cuda/cublas64_12.dll').touch()
        for bad_gpu in (amd_win_uuid,):
            bad_unified = self.config('llamacpp')
            bad_unified['parameters'].update(Worker=str(nv_worker), Gpu=bad_gpu)
            with self.assertRaisesRegex(ValueError, 'NVIDIA CUDA build'):
                build_plan(bad_unified, platform='windows')
        ok_unified = self.config('llamacpp')
        ok_unified['parameters'].update(Worker=str(nv_worker), Gpu=GPU)
        nv_plan = build_plan(ok_unified, platform='windows')
        self.assertEqual(nv_plan['gpu_backend'], 'cuda')
        self.assertEqual(nv_plan['environment']['CUDA_VISIBLE_DEVICES'], GPU)
        self.assertNotIn('--device', nv_plan['argv'])
        # Linux HIP path with KFD UUID emits ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES and --device ROCm0.
        if os.name != 'nt':
            linux_pkg = self.directory / 'amd-linux-pkg'
            linux_worker = linux_pkg / 'workers/llamacpp/llama-kvmem-server'
            linux_worker.parent.mkdir(parents=True); linux_worker.touch(); linux_worker.chmod(0o755)
            (linux_pkg / 'runtime/rocm/lib').mkdir(parents=True)
            (linux_pkg / 'runtime/rocm/lib/libamdhip64.so').touch()
            linux_data = self.config('llamacpp')
            linux_data['parameters'].update(Worker=str(linux_worker), Gpu=amd_linux_uuid)
            with patch('launcher.polystrata.hip_ordinal', return_value=2):
                lplan = build_plan(linux_data, platform='linux')
            self.assertEqual(lplan['gpu_backend'], 'hip')
            self.assertEqual(lplan['argv'][lplan['argv'].index('--device') + 1], 'ROCm0')
            self.assertEqual(lplan['environment']['HIP_VISIBLE_DEVICES'], '2')
            self.assertEqual(lplan['environment']['ROCR_VISIBLE_DEVICES'], '2')
            self.assertIn(str((linux_pkg / 'runtime/rocm/lib').resolve()), lplan['environment']['LD_LIBRARY_PATH'])

    def test_concurrent_ngram_limit_preserves_other_settings(self):
        plan = self.plan(SpeculativeMode='mtp', DraftTokens=4, DraftPolicy='adaptive',
                         NgramDrafts=31, Concurrency=2)
        args = plan['argv']
        self.assertEqual(args[args.index('--ngram-draft-tokens') + 1], '15')
        self.assertEqual(plan['requested_parameters']['NgramDrafts'], 31)
        self.assertEqual(plan['effective_parameters']['NgramDrafts'], 15)
        self.assertIn('--adaptive-mtp', args)

    def test_multigpu_stage_order_and_identity(self):
        data = self.config(StageLayers=[10, 20])
        data['parameters']['Gpu'] = GPU + ',GPU-00000000-0000-0000-0000-000000000002'
        plan = build_plan(data)
        self.assertEqual(plan['environment']['CUDA_VISIBLE_DEVICES'], data['parameters']['Gpu'])
        self.assertEqual(plan['argv'][plan['argv'].index('--devices') + 1], '0,1')
        data['parameters']['Gpu'] = GPU + ',' + GPU
        with self.assertRaises(ValueError):
            build_plan(data)

    def test_dflash2_pipeline_preserves_devices_and_drafts(self):
        data = self.config(SpeculativeMode='dflash2', DraftTokens=5,
                           StageLayers=[40, 24], Concurrency=2)
        data['parameters']['Gpu'] = GPU + ',GPU-00000000-0000-0000-0000-000000000002'
        plan = build_plan(data)
        argv = plan['argv']
        self.assertEqual(plan['environment']['CUDA_VISIBLE_DEVICES'], data['parameters']['Gpu'])
        for flag, value in [('--devices', '0,1'), ('--stage-layers', '40,24'),
                            ('--spec', 'dflash2'), ('--draft-tokens', '5')]:
            self.assertEqual(argv[argv.index(flag) + 1], value)
        data['parameters'].update(Backend='llamacpp', Model=str(self.models['llamacpp']),
                                  DraftModel=str(self.models['llamacpp']))
        with self.assertRaises(ValueError):
            build_plan(data)

    def test_mixed_quantized_kv_and_literal_metadata(self):
        alias = 'model "quoted" $x `echo forbidden` ; 中文'
        plan = self.plan('llamacpp', KvTypeK='q8', KvTypeV='q4', ModelAlias=alias,
                         PreserveThinking=False)
        self.assertEqual(plan['argv'][plan['argv'].index('--alias') + 1], alias)
        self.assertEqual(plan['argv'][plan['argv'].index('--cache-type-k') + 1], 'q8_0')
        self.assertEqual(plan['argv'][plan['argv'].index('--cache-type-v') + 1], 'q4_0')
        with self.assertRaises(ValueError):
            self.plan('llamacpp', KvTypeK='q8', KvTypeV='f16')

    def test_heads_tensor_parallel_preserves_uuid_order_and_auto_weights(self):
        data = self.config()
        ids = [GPU, 'GPU-00000000-0000-0000-0000-000000000002']
        data['parameters'].update(Gpu=','.join(ids), TensorParallel=True)
        auto = build_plan(data)
        self.assertIn('--tensor-parallel', auto['argv'])
        self.assertEqual(auto['argv'][auto['argv'].index('--tensor-attention') + 1], 'heads')
        self.assertNotIn('--tensor-split', auto['argv'])
        self.assertEqual(auto['environment']['CUDA_VISIBLE_DEVICES'], ','.join(ids))
        data['parameters']['TensorSplit'] = [3, 1]
        manual = build_plan(data)
        self.assertEqual(manual['argv'][manual['argv'].index('--tensor-split') + 1], '3,1')
        data['parameters']['TensorParallel'] = False
        data['parameters']['TensorSplit'] = []
        self.assertNotIn('--tensor-parallel', build_plan(data)['argv'])
        for invalid in [dict(TensorParallel=True, Gpu=GPU),
                        dict(TensorParallel=True, Gpu=','.join(ids), StageLayers=[32, 32]),
                        dict(TensorParallel=True, Gpu=','.join(ids), TensorSplit=[3]),
                        dict(TensorParallel=True, Gpu=','.join(ids), TensorSplit=[float('nan'), 1]),
                        dict(TensorParallel=True, Gpu=','.join(ids), TensorSplit=[float('inf'), 1]),
                        dict(TensorParallel=True, Gpu=','.join(ids), TensorSplit=[True, 1]),
                        dict(TensorParallel=True, Gpu=','.join(ids), TensorSplit=[10**400, 1]),
                        dict(TensorParallel=True, Gpu=','.join(ids), TensorSplit=[1e308, 1e308]),
                        dict(TensorParallel=True, Gpu=','.join(ids), TensorSplit=[10**308, 10**308]),
                        dict(TensorParallel=True, Gpu=','.join(ids), TensorSplit=[0, 1]),
                        dict(TensorParallel=False, Gpu=','.join(ids), TensorSplit=[3, 1])]:
            bad = self.config(); bad['parameters'].update(invalid)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                build_plan(bad)

    def test_heads_tensor_parallel_requires_explicit_worker_capability(self):
        for contract in [{}, *[{'heads_tensor_parallel_revision': value}
                for value in (None, False, True, 0, -1, '1', 1.0)]]:
            with self.subTest(contract=contract):
                require_launch_features(contract, {})
                require_launch_features(contract, {'TensorParallel': False})
                with self.assertRaisesRegex(ValueError, 'heads tensor parallelism'):
                    require_launch_features(contract, {'TensorParallel': True})
        for revision in (1, 2):
            require_launch_features({'heads_tensor_parallel_revision': revision}, {'TensorParallel': True})

    def test_secret_redaction_and_private_plan(self):
        data = self.config(ApiKey='test-secret-value')
        public = build_plan(data)
        self.assertNotIn('test-secret-value', json.dumps(public))
        private = build_plan(data, reveal_secrets=True)
        self.assertEqual(private['argv'][private['argv'].index('--api-key') + 1], 'test-secret-value')
        self.assertNotIn('ApiKey', private['effective_parameters'])

    def test_checkpoint_recompute_setting_is_explicit_ninfer_environment(self):
        name = 'KVMEM_CHECKPOINT_EXTRA_RECOMPUTE_TOKENS'
        with patch.dict(os.environ, {name: '64', 'KVMEM_CHECKPOINT_MIN_GAP': '0'}):
            self.assertEqual(self.plan()['environment'][name], '0')
            for value in (0, 16, 2147483647):
                with self.subTest(value=value):
                    plan = self.plan(CheckpointExtraRecomputeTokens=value)
                    self.assertEqual(plan['environment'][name], str(value))
                    self.assertEqual(plan['effective_parameters']['CheckpointExtraRecomputeTokens'], value)
                    self.assertEqual(plan['argv'], self.plan()['argv'])
            linux = self.plan(CheckpointExtraRecomputeTokens=16)
            linux['target_platform'] = 'linux'
            self.assertIn('export ' + name + '=16', render_script(linux, '/tmp/worker.lock'))
        for value in (-1, 2147483648, True, 1.5, '16'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.plan(CheckpointExtraRecomputeTokens=value)
        with self.assertRaisesRegex(ValueError, 'NInfer only'):
            self.plan('llamacpp', CheckpointExtraRecomputeTokens=0)
        self.assertNotIn(name, self.plan('llamacpp')['environment'])
        with patch.dict(os.environ, {'KVMEM_CHECKPOINT_MIN_GAP': '64'}):
            self.plan(CheckpointExtraRecomputeTokens=0)
            with self.assertRaisesRegex(ValueError, 'MIN_GAP=0'):
                self.plan(CheckpointExtraRecomputeTokens=16)

    def test_cache_minimum_preserves_disabled_argv(self):
        self.assertEqual(self.plan()['argv'], self.plan(CacheMinTokens=0)['argv'])
        self.assertEqual(self.plan()['effective_parameters']['CacheMinTokens'], 0)
        for value in (1, 4096, 2147483647):
            plan = self.plan(CacheMinTokens=value)
            index = plan['argv'].index('--kvmem-cache-min-tokens')
            self.assertEqual(plan['argv'][index + 1], str(value))
            self.assertEqual(plan['effective_parameters']['CacheMinTokens'], value)
            plan['target_platform'] = 'linux'
            self.assertIn('--kvmem-cache-min-tokens', render_script(plan, '/tmp/worker.lock'))
        for value in (-1, 2147483648, True, 1.5, '4096'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.plan(CacheMinTokens=value)
        for backend in ('llamacpp', 'polystrata', 'radiance'):
            with self.subTest(backend=backend):
                normalize({'schema_version': 1, 'parameters': {'Backend': backend, 'CacheMinTokens': 4096}},
                          capabilities()['backends'])
        self.assertEqual(self.plan('llamacpp')['argv'], self.plan('llamacpp', CacheMinTokens=0)['argv'])
        argv=self.plan('llamacpp', CacheMinTokens=4096)['argv']
        self.assertEqual(argv[argv.index('--kvmem-cache-min-tokens')+1], '4096')
        with self.assertRaises(ValueError):
            self.plan(WorkerArgs=['--kvmem-cache-min-tokens', '4096'])

    def test_cache_minimum_requires_worker_support_only_when_enabled(self):
        for value in (None, False, True, 0, -1, '1', 1.0):
            contract = {'cache_admission_revision': value}
            require_launch_features(contract, {'CacheMinTokens': 0})
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'CacheMinTokens'):
                require_launch_features(contract, {'CacheMinTokens': 4096})
        require_launch_features({'cache_admission_revision': 1}, {'CacheMinTokens': 4096})

    def test_checkpoint_recompute_requires_worker_support_only_when_enabled(self):
        for value in (None, False, True, 0, -1, '1', 1.0):
            contract = {'checkpoint_recompute_revision': value}
            require_launch_features(contract, {'CheckpointExtraRecomputeTokens': 0})
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'checkpoint recompute'):
                require_launch_features(contract, {'CheckpointExtraRecomputeTokens': 16})
        for revision in (1, 2):
            require_launch_features({'checkpoint_recompute_revision': revision},
                                    {'CheckpointExtraRecomputeTokens': 16})

    def test_native_escape_hatch_is_bounded(self):
        for args in (['--threads', '4; echo bad'], ['--host', '0.0.0.0'],
                     ['--threads', '4', '--threads', '8'], ['--threads']):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.plan(WorkerArgs=args)
        args = self.plan(WorkerArgs=['--threads', '8'])['argv']
        self.assertEqual(args[-2:], ['--threads', '8'])

    def test_backend_native_mcp_file_options(self):
        path = self.directory / 'mcp config.json'
        path.write_text('{"mcpServers": {}}', encoding='utf-8')
        llama = ['--mcp-servers-config', str(path)]
        poly = ['--elastic-experts-headroom', '--mcp-config', str(path)]

        def checked(backend, args):
            return normalize({'schema_version': 1, 'parameters': {'Backend': backend, 'WorkerArgs': args}},
                             [backend])['parameters']['WorkerArgs']
        self.assertEqual(checked('polystrata', poly), poly)
        relative = self.config('llamacpp', WorkerArgs=[llama[0], path.name])
        resolved = normalize(relative, ['llamacpp'], path_root=self.directory)
        self.assertEqual(resolved['parameters']['WorkerArgs'], llama)
        self.assertEqual(self.plan('llamacpp', WorkerArgs=llama)['argv'][-2:], llama)
        params = {'Backend': 'llamacpp', 'WorkerArgs': llama}
        with self.assertRaisesRegex(ValueError, 'MCP'):
            require_launch_features({}, params)
        require_launch_features({'mcp_stdio': True}, params)
        for backend, args in [('llamacpp', poly[1:]), ('polystrata', llama),
                              ('ninfer', poly[1:]), ('radiance', poly[1:]), ('polystrata', poly[1:] * 2),
                              ('polystrata', ['--mcp-config']), ('polystrata', ['--mcp-config', str(path) + '.missing'])]:
            with self.subTest(backend=backend, args=args), self.assertRaises(ValueError):
                checked(backend, args)

    @unittest.skipUnless(os.name == 'nt', 'PowerShell regression comparison')
    def test_heads_capability_descriptions_agree_and_remain_runtime_gated(self):
        portable = capabilities()['backends']['ninfer']['supported_combinations']['multi_gpu']
        run = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive',
            '-ExecutionPolicy', 'Bypass', '-File', str(ROOT / 'scripts/windows/start-backend.ps1'),
            '-Backend', 'ninfer', '-Describe'], capture_output=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr.decode('utf-8', 'replace'))
        windows = json.loads(run.stdout.decode('utf-8-sig'))['supported_combinations']['multi_gpu']
        self.assertEqual(windows, portable)
        self.assertEqual(portable['mode'], 'layer')
        self.assertEqual(portable['modes'], ['layer', 'tensor'])
        self.assertEqual(portable['tensor_attention'], ['heads'])
        self.assertEqual(portable['heads_tensor_parallel_min_revision'], 1)
        with self.assertRaisesRegex(ValueError, 'heads tensor parallelism'):
            require_launch_features(portable, {'TensorParallel': True})

    @unittest.skipUnless(os.name == 'nt', 'PowerShell regression comparison')
    def test_windows_canonical_cli_equivalence(self):
        cases = [('ninfer', {}), ('llamacpp', {}),
                 ('llamacpp', dict(KvType='sk4v4')),
                 ('llamacpp', dict(KvTypeK='sk4v2', KvTypeV='sk4v2')),
                 ('llamacpp', dict(KvTypeK='sk2v2', KvTypeV='sk2v2', Concurrency=1,
                                   Vision=True, Mmproj=str(self.models['llamacpp']))),
                 ('ninfer', dict(EmbeddingPlacement='vram')),
                 ('ninfer', dict(EmbeddingPlacement='ram', Vision=True, VisionResidency='cpu')),
                 ('llamacpp', dict(Lora=str(self.models['llamacpp']), LoraScale=-0.5)),
                 ('ninfer', dict(CheckpointExtraRecomputeTokens=16)),
                 ('ninfer', dict(CacheMinTokens=4096)),
                 ('ninfer', dict(TensorParallel=True, TensorSplit=[3.5, 1],
                     Gpu=GPU+',GPU-00000000-0000-0000-0000-000000000002')),
                 ('ninfer', dict(SpeculativeMode='mtp', DraftTokens=4, DraftPolicy='adaptive',
                                 NgramDrafts=31, Concurrency=2, MaxTokens=0)),
                 ('ninfer', dict(SpeculativeMode='dflash2', DraftTokens=5, Vision=True,
                                 VisionResidency='cpu', PreserveThinking=True)),
                 ('ninfer', dict(Budget=1296, Reserve=385, Prefill=257, SinkTokens=65,
                                 RecentTokens=64, Context=2048)),
                 ('llamacpp', dict(KvTypeK='q8_0', KvTypeV='q4_0', MaxTokens=0,
                                   ThinkingBudget=0, PreserveThinking=False, Concurrency=2)),
                 ('llamacpp', dict(SpeculativeMode='mtp', DraftTokens=3, ReasoningEffort='high'))]
        for backend, values in cases:
            with self.subTest(backend=backend, values=values):
                data = self.config(backend)
                data['parameters'].update(values)
                path = self.directory / 'config.json'
                path.write_text(json.dumps(data['parameters']), encoding='utf-8')
                run = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive',
                    '-ExecutionPolicy', 'Bypass', '-File', str(ROOT / 'scripts/windows/describe-launch-json.ps1'),
                    '-BackendRoot', str(ROOT), '-ConfigFile', str(path)], capture_output=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stderr.decode('utf-8', 'replace'))
                output = run.stdout.decode('utf-8-sig')
                old = json.loads(output[output.index('{'):])
                new = build_plan(data)
                self.assertEqual(new['argv'], old['argv'])
                self.assertEqual(new['token_settings'], old['token_settings'])
                self.assertEqual(new['environment'], old['environment'])

    def test_llamacpp_flat_hip_dll_probe_runtime_cuda_and_poly_overlay_guard(self):
        from launcher import worker as worker_mod
        amd_win_uuid = 'GPU-0123456789abcdef0123456789abcdef'
        nv_uuid = GPU

        # 1. Flat worker_dir/amdhip64_7.dll passes DLL path directly to windows_hip_inventory
        flat_dir = self.directory / 'flat-hip'
        flat_dir.mkdir()
        flat_worker = flat_dir / 'llama-kvmem-server.exe'; flat_worker.touch()
        flat_dll = flat_dir / 'amdhip64_7.dll'; flat_dll.touch()
        model = self.models['llamacpp']
        fake_devs = [{'uuid': amd_win_uuid, 'ordinal': 1, 'name': 'AMD Radeon RX 9070 XT', 'pci_bus_id': '0000:24:00.0'}]
        seen_roots = []
        def fake_inv(root=None):
            seen_roots.append(root)
            return fake_devs
        with patch('console_hardware.windows_hip_inventory', side_effect=fake_inv):
            plan = build_plan({'schema_version': 1, 'parameters': {
                'Backend': 'llamacpp', 'Model': str(model), 'Worker': str(flat_worker), 'Gpu': amd_win_uuid,
            }}, root=ROOT, platform='windows')
        self.assertEqual(Path(seen_roots[0]).resolve(), flat_dll.resolve())
        self.assertEqual(plan['gpu_backend'], 'hip')
        self.assertEqual(plan['argv'][plan['argv'].index('--device') + 1], 'ROCm0')
        self.assertEqual(plan['environment']['HIP_VISIBLE_DEVICES'], '1')
        self.assertNotIn('CUDA_VISIBLE_DEVICES', plan['environment'])
        self.assertEqual(plan['monitor_devices'][0]['hip_ordinal'], 1)
        self.assertEqual(plan['monitor_devices'][0]['pci_bus_id'], '0000:24:00.0')

        # 2. probe_worker prepends pkg/runtime/cuda on Windows PATH for unified CUDA packages
        cuda_pkg = self.directory / 'pkg-cuda'
        (cuda_pkg / 'scripts').mkdir(parents=True)
        shutil.copyfile(ROOT / 'scripts/launcher-capabilities.json', cuda_pkg / 'scripts/launcher-capabilities.json')
        w_cuda = cuda_pkg / 'workers/llamacpp/llama-kvmem-server.exe'
        w_cuda.parent.mkdir(parents=True); w_cuda.touch()
        (cuda_pkg / 'runtime/cuda').mkdir(parents=True)
        (cuda_pkg / 'runtime/cuda/cublas64_12.dll').touch()
        if os.name == 'nt':
            seen_env = {}
            def fake_probe_run(cmd, **kwargs):
                seen_env.update(kwargs['env'])
                payload = {'schema_version': 1, 'backend': 'llamacpp', 'query_scoring_revision': 2,
                           'independent_graph_lrfu': True, 'signed_lrfu_hits': True}
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr='')
            with patch.object(worker_mod.subprocess, 'run', side_effect=fake_probe_run):
                worker_mod.probe_worker(w_cuda, 'llamacpp')
            self.assertIn(str((cuda_pkg / 'runtime/cuda').resolve()), seen_env['PATH'])

        # 3. PolyStrata overlay guard in config.normalize() recognizes shared runtime/rocm vs runtime/cuda
        poly_hip_pkg = self.directory / 'pkg-poly-hip'
        pw_hip = poly_hip_pkg / 'workers/polystrata/strata-poly.exe'
        pw_hip.parent.mkdir(parents=True); pw_hip.touch()
        (poly_hip_pkg / 'runtime/rocm/bin').mkdir(parents=True)
        (poly_hip_pkg / 'runtime/rocm/bin/amdhip64_7.dll').touch()
        with self.assertRaisesRegex(ValueError, 'AMD HIP'):
            normalize({'schema_version': 1, 'parameters': {
                'Backend': 'polystrata', 'Worker': str(pw_hip), 'Gpu': nv_uuid,
                'Vision': True, 'VisionResidency': 'overlay',
            }}, ('polystrata',), path_root=poly_hip_pkg)
        pw_cuda = cuda_pkg / 'workers/polystrata/strata-poly.exe'
        pw_cuda.parent.mkdir(parents=True); pw_cuda.touch()
        ok = normalize({'schema_version': 1, 'parameters': {
            'Backend': 'polystrata', 'Worker': str(pw_cuda), 'Gpu': nv_uuid,
            'Vision': True, 'VisionResidency': 'overlay',
        }}, ('polystrata',), path_root=cuda_pkg)
        self.assertEqual(ok['parameters']['VisionResidency'], 'overlay')


if __name__ == '__main__':
    unittest.main()
