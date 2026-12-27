import importlib.util
import json
import mimetypes
import shutil
import os
from pathlib import Path
import tempfile
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location('console', Path(__file__).resolve().parents[1] / 'scripts/local-console.py')
console = importlib.util.module_from_spec(spec)
spec.loader.exec_module(console)
EXE = '.exe' if os.name == 'nt' else ''


class ConsoleTests(unittest.TestCase):
    def test_ninfer_only_package_filters_backends_and_rejects_old_backend_drafts(self):
        package = Path(self.tmp.name) / 'ninfer-package'
        launcher = package / 'scripts/windows/start-backend.ps1'
        launcher.parent.mkdir(parents=True)
        launcher.write_bytes((console.ROOT / 'scripts/windows/start-backend.ps1').read_bytes())
        (package / 'scripts/launcher-capabilities.json').write_bytes((console.ROOT / 'scripts/launcher-capabilities.json').read_bytes())
        (package / 'console-build.json').write_text(json.dumps({'supported_backends': ['ninfer']}))
        state = package / 'state'
        controller = console.Controller(package, state, 18197)
        self.assertEqual(controller.backends, ['ninfer'])
        self.assertEqual(set(controller.worker_defaults()), {'ninfer'})
        registered = {name: str((Path(self.tmp.name) / (name + '-worker')).resolve())
                      for name in ('ninfer', 'llamacpp', 'polystrata')}
        (state / 'worker-paths.json').write_text(json.dumps(registered))
        self.assertEqual(controller.worker_defaults()['ninfer']['path'], registered['ninfer'])
        self.assertEqual(set(controller.worker_defaults()), {'ninfer'})
        (state / 'worker-paths.json').write_text(json.dumps({'unknown': registered['ninfer']}))
        with self.assertRaisesRegex(ValueError, 'Invalid worker-paths'):
            controller.worker_defaults()
        (state / 'worker-paths.json').unlink()
        with self.assertRaises(ValueError):
            console.normalize({'schema_version': 1, 'parameters': {'Backend': 'llamacpp'}}, controller.backends)
        controller.draft_path.write_text(json.dumps({'schema_version': 1, 'parameters': {'Backend': 'llamacpp', 'Model': 'old.gguf'}}))
        self.assertEqual(controller.draft()['parameters']['Backend'], 'ninfer')
        self.assertNotEqual(controller.draft()['parameters']['Model'], 'old.gguf')
        (package / 'console-build.json').write_text(json.dumps({'supported_backends': 'ninfer'}))
        with self.assertRaisesRegex(ValueError, 'backend list'):
            console.Controller(package, state, 18197)

    def test_polystrata_block_size_is_typed_backend_scoped_and_startup_fixed(self):
        def normalize(**values):
            return console.normalize({'schema_version':1,'parameters':{'Backend':'polystrata',**values}},
                                     ['polystrata','ninfer','llamacpp'])['parameters']
        self.assertEqual(normalize()['BlockTokens'],32)
        for size in (32,64):
            self.assertEqual(normalize(BlockTokens=size)['BlockTokens'],size)
        for value in (16,128,True,32.0,'32',None):
            with self.subTest(value=value), self.assertRaises(ValueError): normalize(BlockTokens=value)
        for backend in ('ninfer','llamacpp'):
            with self.assertRaises(ValueError): normalize(Backend=backend,BlockTokens=32)
        self.controller.active=self.config
        self.controller.active_plan={'resolved_scoring':{'block_tokens':32}}
        self.controller.log_path.write_text('KVMEM_BLOCKS block_tokens=32\n',encoding='utf-8')
        self.assertEqual(self.controller.status()['effective_scoring']['block_tokens'],32)
        self.assertTrue(self.controller.status()['scoring_confirmed'])
        self.controller.active_plan={'resolved_scoring':{'block_tokens':64}}
        self.assertTrue(self.controller.status()['scoring_mismatch'])

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_polystrata_plan_requires_matching_worker_block_capability(self):
        worker=Path(self.tmp.name)/f'worker{EXE}';worker.touch()
        config={'schema_version':1,'parameters':{'Backend':'polystrata','Worker':str(worker),'BlockTokens':32}}
        for supported,flag in (([32,64],32),([64],32),([],32),([32,64],64)):
            response={'argv':['python','server.py'],'native_argv':[str(worker),'--kvmem-block-tokens',str(flag)]}
            with patch.object(console.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=json.dumps(response))), \
                 patch.object(self.controller,'worker_capabilities',return_value={'block_tokens':{'supported':supported}}):
                if 32 in supported and flag==32:
                    self.assertEqual(self.controller.plan(config)['resolved_scoring']['block_tokens'],32)
                else:
                    with self.assertRaisesRegex(ValueError,'BlockTokens'):self.controller.plan(config)

    def test_elastic_experts_native_switch_is_opt_in_and_backend_scoped(self):
        def validate(args, backend='polystrata'):
            return console.normalize({'schema_version':1,'parameters':{'Backend':backend,'WorkerArgs':args}},
                                     ['polystrata','ninfer','llamacpp'])
        for args in ([], ['--elastic-experts'], ['--threads','8','--elastic-experts'],
                     ['--elastic-experts','--threads','8'], ['--elastic-experts-headroom'],
                     ['--elastic-experts','--elastic-experts-headroom'],
                     ['--elastic-experts-headroom','--elastic-headroom-mib','auto','--elastic-physical-reserve-mib','512'],
                     ['--elastic-experts-headroom','--elastic-headroom-mib','512','--elastic-physical-reserve-mib','256']):
            self.assertEqual(validate(args)['parameters']['WorkerArgs'],args)
        for args in (['--elastic-experts','--elastic-experts'], ['--elastic-experts','1'],
                     ['--elastic-experts-headroom','--elastic-experts-headroom'],
                     ['--elastic-headroom-mib','1025'], ['--elastic-headroom-mib','foo'],
                     ['--elastic-physical-reserve-mib','255'],
                     ['--elastic-headroom-mib','-1'], ['--elastic-physical-reserve-mib','4097'],
                     ['--elastic-headroom-mib','512','--elastic-headroom-mib','256'],
                     ['--threads'], ['--threads','--elastic-experts'], ['--unknown']):
            with self.assertRaises(ValueError): validate(args)
        for backend in ('ninfer','llamacpp'):
            with self.assertRaises(ValueError): validate(['--elastic-experts'],backend)
            with self.assertRaises(ValueError): validate(['--elastic-headroom-mib','512'],backend)

    def test_polystrata_draft_controls(self):
        def validate(**options):
            params = dict(Backend='polystrata', SpeculativeMode='mtp', Concurrency=4, KvType='nvfp4')
            params.update(options)
            return console.normalize({'schema_version': 1, 'parameters': params}, ['polystrata', 'ninfer'])['parameters']
        for cap in (0, 2, 4):
            self.assertEqual(validate(BatchMtpCap=cap)['BatchMtpCap'], cap)
        self.assertEqual(validate(DraftVocabFile='en-cjk')['DraftVocabFile'], 'en-cjk')
        for invalid in ({'BatchMtpCap': 5}, {'BatchMtpCap': True}, {'BatchMtpCap': -1},
                        {'BatchMtpCap': 0, 'Concurrency': 1}, {'BatchMtpCap': 1, 'DraftModel': 'external.gguf'},
                        {'DraftVocabFile': 'en-cjk', 'Backend': 'ninfer'}, {'DraftVocabFile': 'missing-vocab.bin'},
                        {'DraftVocabFile': 'en-cjk', 'SpeculativeMode': 'none'}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate(**invalid)

    def test_inkling_polystrata_preset_native_options(self):
        def validate(args, backend='polystrata'):
            config = {'schema_version': 1, 'parameters': {'Backend': backend, 'WorkerArgs': args}}
            return console.normalize(config, ['polystrata', 'ninfer', 'llamacpp'])['parameters']['WorkerArgs']

        args = ['--attn-requant', 'q5_0', '--loop-bf16', '--expert-swaps', '0']
        self.assertEqual(validate(args), args)
        for invalid in (['--attn-requant'], ['--attn-requant', 'f16'], ['--expert-swaps', '-1']):
            with self.subTest(args=invalid), self.assertRaises(ValueError):
                validate(invalid)
        for backend in ('ninfer', 'llamacpp'):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                validate(args, backend)

    def test_reply_handles_abandoned_browser_during_headers_and_body(self):
        for stage in ('end_headers', 'body'):
            with self.subTest(stage=stage):
                handler=MagicMock()
                target=handler.end_headers if stage=='end_headers' else handler.wfile.write
                target.side_effect=ConnectionAbortedError('Windows browser abort')
                console.Handler.reply(handler,503,{'error':'No managed service is running'})
                self.assertTrue(handler.close_connection)

    def test_speculative_config_validates_backend_algorithm_combinations(self):
        def normalize(**overrides):
            return console.normalize({'schema_version': 1, 'parameters': {
                **console.DEFAULTS, 'SpeculativeMode': 'dflash2', 'DraftTokens': 5, **overrides}}, ['ninfer', 'llamacpp'])
        self.assertEqual(normalize()['parameters']['SpeculativeMode'], 'dflash2')
        for lanes in (4, 5, 8):
            self.assertEqual(normalize(Concurrency=lanes)['parameters']['Concurrency'], lanes)
        for invalid in ({'DraftPolicy': 'adaptive'}, {'Concurrency': 9}, {'DraftTokens': 16},
                        {'DraftTokens': 0}, {'DraftModel': 'external.gguf'},
                        {'SpeculativeMode': 'none'}, {'MtpDrafts': 3}, {'DraftPolicy': 'unknown'}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError): normalize(**invalid)
        draft = Path(self.tmp.name) / 'draft with spaces.gguf'; draft.touch()
        value = normalize(Backend='llamacpp', DraftModel=str(draft))
        self.assertEqual(value['parameters']['DraftModel'], str(draft))
        self.assertEqual(normalize(Backend='llamacpp', DraftModel=str(draft), Concurrency=8)['parameters']['Concurrency'], 8)
        self.assertEqual(normalize(Backend='llamacpp', DraftModel=str(draft), DraftTokens=15)['parameters']['DraftTokens'], 15)
        for invalid in ({'DraftModel': ''}, {'DraftTokens': 16}, {'NgramDrafts': 8}, {'Concurrency': 9}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize(Backend='llamacpp', **{'DraftModel': str(draft), **invalid})

    def setUp(self):
        self.update_check_env = patch.dict(os.environ, {'KVMEM_NO_UPDATE_CHECK': '1'})
        self.update_check_env.start()
        self.addCleanup(self.update_check_env.stop)
        self.tmp = tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve())
        self.controller = console.Controller(console.ROOT, self.tmp.name, 18199)
        self.capability_stub = patch.object(self.controller, 'worker_capabilities', return_value={
            'schema_version': 1, 'query_scoring_revision': 2, 'independent_graph_lrfu': True,
            'signed_lrfu_hits': True, 'legacy_query_replay_revision': 1, 'executable_sha256': 'a' * 64})
        self.capability_stub.start()
        self.addCleanup(self.capability_stub.stop)
        self.config = {'schema_version': 1, 'parameters': dict(console.DEFAULTS)}

    def test_scoring_controls_and_legacy_migration(self):
        for scorer in ('page-softmax', 'meanq-cosine'):
            for history in (False, True):
                for alpha in (0, .2, 1):
                    params = dict(console.DEFAULTS, QueryScorer=scorer, Lrfu=history,
                                  GraphAlpha=alpha, ScoreAggregation='max', QueryMaxTokens=128,
                                  QueryReplayMaxTokens=1024)
                    normalized = console.normalize({'schema_version': 1, 'parameters': params}, self.controller.backends)
                    self.assertEqual(normalized['parameters'], params)
        for no_history in (False, True):
            legacy = dict(console.DEFAULTS, NoLrfu=no_history, ScoreAggregation='max',
                          LrfuLambda=.4, LrfuTopFraction=.8)
            migrated = console.normalize({'schema_version': 1, 'parameters': legacy}, self.controller.backends)['parameters']
            self.assertEqual(migrated['QueryScorer'], 'meanq-cosine')
            self.assertEqual(migrated['Lrfu'], not no_history)
            self.assertNotIn('NoLrfu', migrated)
            if no_history: self.assertNotIn('LrfuLambda', migrated)
        for invalid in ({'QueryScorer': 'bad'}, {'GraphAlpha': float('nan')}, {'GraphAlpha': 1.1},
                        {'ScoreAggregation': 'median'}, {'QueryMaxTokens': -1},
                        {'QueryReplayMaxTokens': -1}, {'QueryScorer': 'page-softmax', 'Lrfu': False, 'LrfuLambda': .4}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                console.normalize({'schema_version': 1, 'parameters': dict(console.DEFAULTS, **invalid)}, self.controller.backends)

    def test_worker_contract_rejects_old_or_wrong_worker_and_caches_probe(self):
        worker = Path(self.tmp.name) / f'worker{EXE}'; worker.write_bytes(b'fixture')
        contract = dict(schema_version=1, backend='ninfer', query_scoring_revision=2,
                        independent_graph_lrfu=True, signed_lrfu_hits=True)
        with patch.object(console.subprocess, 'run', side_effect=[
                SimpleNamespace(returncode=0, stdout=json.dumps(contract)),
                SimpleNamespace(returncode=1, stderr='ninfer-serve: artifact path is required'),
                SimpleNamespace(returncode=1, stderr='ninfer-serve: artifact path is required')]) as run:
            first = console.Controller.worker_capabilities(self.controller, worker, 'ninfer')
            second = console.Controller.worker_capabilities(self.controller, worker, 'ninfer')
            self.assertEqual(first, second); self.assertEqual(run.call_count, 3)
            self.assertTrue(first['explicit_thinking_switches'])
            self.assertTrue(first['host_embedding'])
            self.assertEqual(len(first['executable_sha256']), 64)
            self.assertEqual(run.call_args.args[0][1:], ['--embedding-residency', 'host'])
            self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '-1')
        for value in ([], dict(contract, backend='llamacpp'), dict(contract, query_scoring_revision=1)):
            self.controller.worker_cache.clear()
            with patch.object(console.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps(value))):
                with self.assertRaisesRegex(ValueError, 'Worker does not support'):
                    console.Controller.worker_capabilities(self.controller, worker, 'ninfer')

    def test_full_query_plan_rejects_old_worker_before_start(self):
        model = Path(self.tmp.name) / 'query.ninfer'; model.touch()
        worker = Path(self.tmp.name) / f'query{EXE}'; worker.touch(); worker.chmod(0o755)
        self.config['parameters'].update(Model=str(model), Worker=str(worker),
            Gpu='GPU-00000000-0000-0000-0000-000000000001')
        capabilities = self.controller.worker_capabilities.return_value
        capabilities.pop('legacy_query_replay_revision')
        with self.assertRaisesRegex(ValueError, 'full Query/replay'):
            self.controller.plan(self.config)
        self.assertIsNone(self.controller.process)
        capabilities['legacy_query_replay_revision'] = 1
        plan = self.controller.plan(self.config)
        for flag in ('--kvmem-query-max-tokens', '--kvmem-query-replay-max-tokens'):
            self.assertEqual(plan['argv'][plan['argv'].index(flag) + 1], '0')
        self.assertIsNone(self.controller.process)

    def test_checkpoint_recompute_plan_rejects_old_worker_before_start(self):
        config = json.loads(json.dumps(self.config))
        model = Path(self.tmp.name) / 'checkpoint.ninfer'; model.touch()
        worker = Path(self.tmp.name) / f'checkpoint{EXE}'; worker.touch(); worker.chmod(0o755)
        config['parameters'].update(Model=str(model), Worker=str(worker),
            Gpu='GPU-00000000-0000-0000-0000-000000000001', CheckpointExtraRecomputeTokens=16)
        with self.assertRaisesRegex(ValueError, 'checkpoint recompute'):
            self.controller.plan(config)
        self.controller.worker_capabilities.return_value['checkpoint_recompute_revision'] = 1
        plan = self.controller.plan(config)
        self.assertEqual(plan['environment']['KVMEM_CHECKPOINT_EXTRA_RECOMPUTE_TOKENS'], '16')

    def test_heads_tensor_parallel_plan_rejects_old_worker_before_start(self):
        model = Path(self.tmp.name) / 'tensor.ninfer'; model.touch()
        worker = Path(self.tmp.name) / f'tensor{EXE}'; worker.touch()
        worker.chmod(0o755)
        self.config['parameters'].update(Model=str(model), Worker=str(worker),
            Gpu='GPU-00000000-0000-0000-0000-000000000001,GPU-00000000-0000-0000-0000-000000000002',
            TensorParallel=True, TensorSplit=[3, 1])
        with self.assertRaisesRegex(ValueError, 'heads tensor parallelism'):
            self.controller.plan(self.config)
        self.assertIsNone(self.controller.process)
        self.controller.worker_capabilities.return_value['heads_tensor_parallel_revision'] = 1
        plan = self.controller.plan(self.config)
        self.assertEqual(plan['argv'][plan['argv'].index('--tensor-attention') + 1], 'heads')
        self.assertEqual(plan['argv'][plan['argv'].index('--tensor-split') + 1], '3,1')
        self.assertIsNone(self.controller.process)

    def test_cache_minimum_rejects_old_worker_before_start(self):
        model = Path(self.tmp.name) / 'admission.ninfer'; model.touch()
        worker = Path(self.tmp.name) / f'admission{EXE}'; worker.touch(); worker.chmod(0o755)
        self.config['parameters'].update(Model=str(model), Worker=str(worker),
            Gpu='GPU-00000000-0000-0000-0000-000000000001', CacheMinTokens=4096)
        with self.assertRaisesRegex(ValueError, 'CacheMinTokens'):
            self.controller.plan(self.config)
        self.assertIsNone(self.controller.process)
        self.controller.worker_capabilities.return_value['cache_admission_revision'] = 1
        plan = self.controller.plan(self.config)
        self.assertEqual(plan['argv'][plan['argv'].index('--kvmem-cache-min-tokens') + 1], '4096')
        self.assertIsNone(self.controller.process)

    def test_actual_scoring_is_observed_independently_of_the_editing_draft(self):
        planned = self.controller.scoring_from_argv(['worker', '--kvmem-query-scorer', 'meanq-cosine',
            '--kvmem-score-agg', 'max', '--kvmem-graph-alpha', '.123456789', '--no-kvmem-lrfu'])
        self.controller.active = self.config
        self.controller.active_plan = {'resolved_scoring': planned}
        self.controller.log_path.write_text('KVMEM_SCORING scorer=meanq-cosine agg=max lrfu=0 lambda=0.5 top_frac=0.9 graph_alpha=0.123456789\nKVMEM_LIMITS query_max_tokens=512', encoding='utf-8')
        status = self.controller.status()
        self.assertFalse(status['scoring_confirmed'])
        with self.controller.log_path.open('a', encoding='utf-8') as stream:
            stream.write(' query_replay_max_tokens=2048\n')
        self.assertTrue(self.controller.status()['scoring_confirmed'])
        self.controller.save({'schema_version': 1, 'parameters': dict(console.DEFAULTS, QueryScorer='page-softmax')})
        self.assertEqual(self.controller.status()['effective_scoring']['scorer'], 'meanq-cosine')
        self.controller.active_plan['resolved_scoring'] = dict(planned, graph_alpha=.5)
        self.assertTrue(self.controller.status()['scoring_mismatch'])

    def test_polystrata_layerwise_confirmation_needs_native_and_frontend_reports(self):
        from launcher.recall import pin_settings
        planned = self.controller.scoring_from_argv(['worker', '--kvmem-recall-strategy', 'layerwise',
            '--kvmem-layerwise-query-scorer', 'qsa_indexer', '--kvmem-layerwise-prefill-scorer', 'indexer_raw',
            '--kvmem-layerwise-indexer-half-life', '4096', '--kvmem-layerwise-mtp-history', 'first-layer',
            '--kvmem-query-peak-percent', '25'])
        planned.update(pin_settings(dict(PinEditSteps=20)))
        self.controller.active = self.config
        self.controller.active_plan = {'resolved_scoring': planned}
        self.controller.log_path.write_text(
            'INFO backend=polystrata recall_strategy=layerwise current_layer_q=1 query_replay=0 '
            'activation_ram_bytes=268435456 activation_disk_bytes=0 staging_bytes=16777216 '
            'metadata_bytes=268435456 activation_metadata_bytes=134217728\n', encoding='utf-8')
        self.assertFalse(self.controller.status()['scoring_confirmed'])
        with self.controller.log_path.open('a', encoding='utf-8') as stream:
            stream.write('INFO backend=polystrata recall_strategy=layerwise layerwise_query_scorer=qsa_indexer '
                         'layerwise_prefill_scorer=indexer_raw layerwise_indexer_half_life=4096 mtp_history=first-layer\n')
        self.assertFalse(self.controller.status()['scoring_confirmed'])
        with self.controller.log_path.open('a', encoding='utf-8') as stream:
            stream.write('KVMEM_RECALL pins_enabled=0\n')
        self.assertTrue(self.controller.status()['scoring_mismatch'])
        with self.controller.log_path.open('a', encoding='utf-8') as stream:
            stream.write('KVMEM_RECALL pins_enabled=1 pin_edit_steps=20 pin_reread_steps=0 '
                         'pin_read_steps=0 pin_ratio_ppm=200000 pin_cap=unlimited\n')
        self.assertFalse(self.controller.status()['scoring_confirmed'])
        with self.controller.log_path.open('a', encoding='utf-8') as stream:
            stream.write('KVMEM_QUERY_AGGREGATION mode=quota peak_percent=25\n')
        status = self.controller.status()
        self.assertEqual(status['effective_scoring']['query_peak_percent'], 25)
        self.assertTrue(status['scoring_confirmed'])
        self.controller.active_plan['resolved_scoring'] = dict(planned, query_peak_percent=50)
        self.assertTrue(self.controller.status()['scoring_mismatch'])
        self.controller.active_plan['resolved_scoring'] = dict(planned, indexer_half_life=0)
        self.assertTrue(self.controller.status()['scoring_mismatch'])

    def test_layerwise_omitted_limits_wait_for_complete_native_report(self):
        planned=self.controller.scoring_from_argv(['worker','--kvmem-recall-strategy','layerwise'])
        self.controller.active=self.config
        self.controller.active_plan={'resolved_scoring':planned}
        self.controller.log_path.write_text('KVMEM_RECALL strategy=layerwise current_layer_q=1 query_replay=0\n',encoding='utf-8')
        status=self.controller.status()
        self.assertFalse(status['scoring_confirmed'])
        self.assertFalse(status['scoring_mismatch'])
        with self.controller.log_path.open('a',encoding='utf-8') as stream:
            stream.write('KVMEM_RECALL activation_ram_bytes=268435456 activation_disk_bytes=0 staging_bytes=16777216 metadata_bytes=1073741824 activation_metadata_bytes=134217728\n')
        status=self.controller.status()
        self.assertTrue(status['scoring_confirmed'])
        self.assertEqual(status['effective_scoring']['metadata_bytes'],1<<30)
        self.controller.active_plan['resolved_scoring']=dict(planned,metadata_bytes=256<<20)
        self.assertTrue(self.controller.status()['scoring_mismatch'])

    def test_layerwise_auto_staging_waits_for_resolved_marker(self):
        planned=self.controller.scoring_from_argv(['worker','--kvmem-recall-strategy','layerwise'])
        self.controller.active=self.config
        self.controller.active_plan={'resolved_scoring':planned}
        self.controller.log_path.write_text(
            'KVMEM_RECALL strategy=layerwise current_layer_q=1 query_replay=0 '
            'activation_ram_bytes=268435456 activation_disk_bytes=0 '
            'requested_staging_bytes=0 (0=auto) requested_metadata_bytes=0 (0=auto) '
            'activation_metadata_bytes=134217728\n'
            'KVMEM_CHECKPOINT_RETENTION mode=auto target=10 estimated=10 metadata_bytes=1073741824 unit_bytes=1048576 state_bytes=524288\n',
            encoding='utf-8')
        status=self.controller.status()
        self.assertFalse(status['scoring_confirmed'])
        self.assertNotIn('staging_bytes', status['effective_scoring'])
        with self.controller.log_path.open('a',encoding='utf-8') as stream:
            stream.write('KVMEM_LAYERWISE_STAGING mode=auto staging_bytes=39845888 query_chunk=512 projection_bytes=22028288 graph_bytes=136 transfer_min_bytes=16777216\n')
        status=self.controller.status()
        self.assertTrue(status['scoring_confirmed'])
        self.assertEqual(status['effective_scoring']['staging_bytes'], 38 << 20)
        self.controller.active_plan['resolved_scoring']=dict(planned,staging_bytes=16<<20)
        self.assertTrue(self.controller.status()['scoring_mismatch'])

    def test_layerwise_sample_thinking_observation_and_mismatch(self):
        planned=self.controller.scoring_from_argv([
            'worker','--kvmem-recall-strategy','layerwise','--no-kvmem-layerwise-sample-thinking'])
        self.assertIs(planned['sample_thinking'], False)
        self.controller.active=self.config
        self.controller.active_plan={'resolved_scoring':planned}
        self.controller.log_path.write_text(
            'KVMEM_RECALL strategy=layerwise current_layer_q=1 query_replay=0 sample_thinking=0 '
            'activation_ram_bytes=268435456 activation_disk_bytes=0 staging_bytes=16777216 '
            'metadata_bytes=1073741824 activation_metadata_bytes=134217728\n',
            encoding='utf-8')
        status=self.controller.status()
        self.assertTrue(status['scoring_confirmed'])
        self.assertFalse(status['scoring_mismatch'])
        self.assertIs(status['effective_scoring']['sample_thinking'], False)
        self.controller.active_plan['resolved_scoring']=dict(planned,sample_thinking=True)
        self.assertTrue(self.controller.status()['scoring_mismatch'])

    def test_mixed_package_components_are_rejected(self):
        package = Path(self.tmp.name) / 'mixed-package'; package.mkdir()
        asset = package / 'launcher.js'; asset.write_text('original', encoding='utf-8')
        digest = console.hashlib.sha256(asset.read_bytes()).hexdigest()
        (package / 'console-build.json').write_text(json.dumps({
            'launch_contract_version': 2 if os.name == 'nt' else 3, 'controller_files': {'launcher.js': digest}}), encoding='utf-8')
        backend_root = console.ROOT
        with patch.object(console, 'ROOT', package):
            control = console.Controller(backend_root, package / 'state', 18199)
            control.stop()
            asset.write_text('partial update', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Console file mismatch'):
                console.Controller(backend_root, package / 'state2', 18199)

    def test_stale_launcher_reports_version_mismatch_before_running(self):
        folder = Path(self.tmp.name) / 'old-launcher'
        script = folder / 'scripts/windows/start-backend.ps1'; script.parent.mkdir(parents=True)
        script.write_text("[ValidateSet('llamacpp', 'ninfer')][string]$Backend", encoding='utf-8')
        if os.name != 'nt':
            with self.assertRaises(FileNotFoundError):
                console.Controller(folder, folder / 'state', 18199)
            return
        control = console.Controller(folder, folder / 'state', 18199)
        with self.assertRaisesRegex(ValueError, 'Launcher version mismatch'):
            control.plan(self.config)
        self.assertIsNone(control.process)

    def tearDown(self):
        self.controller.stop()
        self.tmp.cleanup()

    def test_console_limits_external_launchers_to_mainline_backends(self):
        folder = Path(self.tmp.name) / 'external'
        script = folder / 'scripts/windows/start-backend.ps1'
        script.parent.mkdir(parents=True)
        script.write_text("[ValidateSet('llamacpp', 'ninfer', 'strata', 'polystrata')][string]$Backend", encoding='utf-8')
        if os.name != 'nt':
            manifest = json.loads((console.ROOT / 'scripts/launcher-capabilities.json').read_text())
            manifest['backends']['strata'] = {}
            (folder / 'scripts/launcher-capabilities.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'manifest'):
                console.Controller(folder, folder / 'state', 18199)
            return
        controller = console.Controller(folder, folder / 'state', 18199)
        self.assertEqual(controller.backends, ['llamacpp', 'ninfer', 'polystrata'])
        for backend in ('strata',):
            bad = {'schema_version': 1, 'parameters': {'Backend': backend}}
            with self.assertRaises(ValueError):
                console.normalize(bad, ['llamacpp', 'ninfer', 'strata', 'polystrata'])

    def test_polystrata_uses_single_gpu_and_embedded_solo_mtp(self):
        value={'schema_version':1,'parameters':{'Backend':'polystrata','KvType':'q8_0',
               'SpeculativeMode':'mtp','DraftTokens':3,'Concurrency':4}}
        self.assertEqual(console.normalize(value,['polystrata'])['parameters']['DraftTokens'],3)
        self.assertEqual(console.normalize(value,['polystrata'])['parameters']['DraftPolicy'],'adaptive')
        mtp_default={'schema_version':1,'parameters':{'Backend':'polystrata','KvType':'q8_0','SpeculativeMode':'mtp'}}
        self.assertEqual(console.normalize(mtp_default,['polystrata'])['parameters']['DraftPolicy'],'adaptive')
        thinking={**value['parameters'],'ThinkingMode':'on','ThinkingBudget':128,'ReasoningEffort':'xhigh','PreserveThinking':True}
        self.assertEqual(console.normalize({'schema_version':1,'parameters':thinking},['polystrata'])['parameters']['ThinkingBudget'],128)
        for level in ('minimal', 'low', 'medium', 'high', 'xhigh', 'max'):
            with self.subTest(level=level):
                self.assertEqual(console.normalize({'schema_version':1,'parameters':{**value['parameters'],'ThinkingMode':'on','ReasoningEffort':level}},['polystrata'])['parameters']['ReasoningEffort'],level)
        for kv in ('f16','q8_0','int8','int8k','fp8','nvfp4','q4_0'):
            with self.subTest(kv=kv):
                parameters={**value['parameters'],'KvType':kv,'SpeculativeMode':'none','DraftTokens':0}
                self.assertEqual(console.normalize({'schema_version':1,'parameters':parameters},['polystrata'])['parameters']['KvType'],kv)
        for invalid in ({'DraftTokens':4},{'DraftModel':'draft.gguf'},{'DraftPolicy':'unknown'},
                        {'KvType':'q5_0'},{'KvType':'k8v4'},{'Gpu':'GPU-12345678,GPU-87654321'},
                        {'ReasoningEffort':'invalid_level'},{'ThinkingMode':'on','ReasoningEffort':'none'}):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                console.normalize({'schema_version':1,'parameters':{**value['parameters'],**invalid}},['polystrata'])

    def test_draft_is_independent_and_survives_controller_restart(self):
        self.controller.save(self.config)
        self.assertIsNone(self.controller.status()['active_config'])
        second = console.Controller(console.ROOT, self.tmp.name, 18199)
        self.assertEqual(second.draft(), self.config)

    def test_credentials_are_never_saved_or_returned_in_runtime_status(self):
        key = 'test-only-credential-123456'
        self.config['parameters']['ApiKey'] = key
        saved = self.controller.save(self.config)
        self.assertNotIn('ApiKey', saved['parameters'])
        self.assertNotIn(key, self.controller.draft_path.read_text(encoding='utf-8'))
        self.controller.active = self.config
        status = self.controller.status()
        self.assertTrue(status['api_key_configured'])
        self.assertNotIn(key, json.dumps(status))
        self.assertEqual(self.controller.monitor_authorization(), 'Bearer ' + key)
        self.controller.redactions.add(key)
        self.controller.log_path.write_text('worker error: ' + key, encoding='utf-8')
        self.assertEqual(self.controller.log_tail(), 'worker error: <redacted>')

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_polystrata_lan_key_reaches_real_preflight_without_disk_or_argv_exposure(self):
        root = Path(self.tmp.name)
        frontend = root / 'frontend/serve'; frontend.mkdir(parents=True)
        tokenizer = root / 'tokenizer'; tokenizer.mkdir()
        for path in (root/'worker.exe', root/'model.gguf', frontend/'server.py', frontend/'kvmem.py',
                     *(tokenizer/name for name in ('vocab.json', 'merges.txt', 'tokenizer.json',
                                                  'token_type.json', 'chat_template.jinja'))):
            path.touch()
        key = 'test-only-polystrata-page-key'
        params = dict(Backend='polystrata', Model=str(root/'model.gguf'), Worker=str(root/'worker.exe'),
                      Tokenizer=str(tokenizer), PolystrataSource=str(frontend.parent), Python=sys.executable,
                      Gpu='GPU-12345678', Budget=4096, Reserve=1024, SinkTokens=64, RecentTokens=64)
        actual_run = console.subprocess.run
        seen = []
        def inspect_run(argv, **kwargs):
            config_path = Path(argv[argv.index('-ConfigFile') + 1])
            self.assertNotIn(key, config_path.read_text(encoding='utf-8'))
            self.assertNotIn(key, json.dumps(argv))
            seen.append(kwargs.get('env'))
            return actual_run(argv, **kwargs)
        with patch.dict(os.environ, {'STRATA_API_KEY': ''}), \
             patch.object(console.subprocess, 'run', side_effect=inspect_run), \
             patch.object(self.controller, 'worker_capabilities', return_value={'block_tokens': {'supported': [32, 64]}}):
            for host in ('0.0.0.0', '127.0.0.1'):
                for reveal in (False, True):
                    data = {'schema_version': 1, 'parameters': dict(params, ListenHost=host, ApiKey=key)}
                    result = self.controller.plan(data, reveal_secrets=reveal)
                    self.assertEqual(seen[-1]['STRATA_API_KEY'], key)
                    self.assertEqual(result['environment']['STRATA_API_KEY'], key if reveal else '<redacted>')
                    if not reveal: self.assertNotIn(key, json.dumps(result))
                    self.assertEqual(data['parameters']['ApiKey'], key)
                    self.assertEqual(os.environ['STRATA_API_KEY'], '')
            with self.assertRaisesRegex(ValueError, 'non-loopback listener requires STRATA_API_KEY'):
                self.controller.plan({'schema_version': 1, 'parameters': dict(params, ListenHost='0.0.0.0')})
            self.controller.plan({'schema_version': 1, 'parameters': dict(params, ListenHost='127.0.0.1')})
        self.assertEqual(list(root.glob('*.json')), [])

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_polystrata_preflight_error_redacts_key(self):
        worker = Path(self.tmp.name)/'worker.exe'; worker.touch()
        key = 'test-only-preflight-error-key'
        data = {'schema_version': 1, 'parameters': dict(Backend='polystrata', Worker=str(worker), ApiKey=key)}
        response = SimpleNamespace(returncode=1, stdout='', stderr='[KVMEM_CONFIG] rejected ' + key)
        with patch.object(console.subprocess, 'run', return_value=response):
            with self.assertRaisesRegex(ValueError, 'rejected <redacted>') as error:
                self.controller.plan(data)
            self.assertNotIn(key, str(error.exception))

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_native_service_mapping_and_private_launch_plan(self):
        key = 'test-only-credential-123456'
        worker = Path(self.tmp.name) / f'worker{EXE}'; worker.touch()
        template = Path(self.tmp.name) / "chat & ' $literal.jinja"; template.write_text('template', encoding='utf-8')
        for backend, suffix, alias_flag, template_flag, log_flag, log_value, off_flag in (
            ('llamacpp', '.gguf', '--alias', '--chat-template-file', '--verbosity', '5', '--no-think'),
            ('ninfer', '.ninfer', '--model-id', '--chat-template', '--log-level', 'debug', '--no-thinking')
        ):
            model = Path(self.tmp.name) / ('model' + suffix); model.touch()
            self.config['parameters'].update(Backend=backend, Model=str(model), Worker=str(worker),
                Gpu='GPU-00000000-0000-0000-0000-000000000001', ApiKey=key,
                ModelAlias="friendly & ' $literal", ChatTemplateFile=str(template), LogLevel='debug',
                ThinkingMode='off', Concurrency=2)
            plan = self.controller.plan(self.config)
            args = plan['argv']
            for flag, value in ((alias_flag, "friendly & ' $literal"), (template_flag, str(template)),
                                (log_flag, log_value), ('--api-key', '<redacted>'),
                                ('--parallel' if backend == 'llamacpp' else '--max-concurrency', '2')):
                self.assertEqual(args[args.index(flag)+1], value)
            self.assertIn(off_flag, args)
            self.assertNotIn(key, json.dumps(plan))
            private = self.controller.plan(self.config, reveal_secrets=True)['argv']
            self.assertEqual(private[private.index('--api-key')+1], key)
            self.assertNotIn('ApiKey', self.controller.draft()['parameters'])
            self.assertEqual(list(Path(self.tmp.name).glob('*.json')), [])

    def test_new_fields_validate_native_capabilities_and_single_key(self):
        for key, value in [('ApiKey', 'key,second'), ('ApiKey', 'key with space'), ('ApiKey', 'key\nheader'),
                           ('LogLevel', 'verbose'), ('ThinkingMode', 'invalid'), ('Concurrency', 9),
                           ('ChatTemplateFile', str(Path(self.tmp.name) / 'missing.jinja'))]:
            bad = json.loads(json.dumps(self.config)); bad['parameters'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                console.normalize(bad, self.controller.backends)
        self.config['parameters'].update(Backend='llamacpp', ThinkingMode='on', Concurrency=8)
        self.assertEqual(console.normalize(self.config, self.controller.backends), self.config)
        self.config['parameters']['Concurrency'] = 9
        with self.assertRaises(ValueError):
            console.normalize(self.config, self.controller.backends)

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_ninfer_thinking_and_native_array_survive_json_bridge(self):
        worker = Path(self.tmp.name) / f'worker{EXE}'; worker.touch()
        model = Path(self.tmp.name) / 'model with spaces.ninfer'; model.touch()
        self.config['parameters'].update(Model=str(model), Worker=str(worker),
            Gpu='GPU-00000000-0000-0000-0000-000000000001', ThinkingBudget=256,
            ReasoningEffort='medium', ThinkingMode='on', PreserveThinking=True, WorkerArgs=['--threads', '2'])
        argv = self.controller.plan(self.config)['argv']
        self.assertEqual(argv[-2:], ['--threads', '2'])
        self.assertEqual(argv[argv.index('--default-reasoning-effort') + 1], 'medium')
        self.assertEqual(argv[argv.index('--default-thinking-budget') + 1], '256')
        self.assertIn('--thinking', argv)
        self.assertIn('--preserve-thinking', argv)
        self.assertEqual(list(Path(self.tmp.name).glob('*.json')), [])
        for overrides in ({'ReasoningEffort': 'bad'}, {'ThinkingMode': 'off'},
                          {'PreserveThinking': 'true'}):
            bad = json.loads(json.dumps(self.config))
            bad['parameters'].update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                console.normalize(bad, self.controller.backends)

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_registered_worker_default_and_explicit_override(self):
        model = Path(self.tmp.name) / 'test.ninfer'; model.touch()
        worker = Path(self.tmp.name) / f'installed worker{EXE}'; worker.touch()
        explicit = Path(self.tmp.name) / f'explicit worker{EXE}'; explicit.touch()
        registration = Path(self.tmp.name) / 'worker-paths.json'
        registration.write_text(json.dumps({'ninfer': str(worker)}), encoding='utf-8')
        self.config['parameters'].update(Model=str(model), Worker='',
                                         Gpu='GPU-00000000-0000-0000-0000-000000000001')
        self.assertEqual(self.controller.plan(self.config)['argv'][0], str(worker))
        self.assertEqual(self.config['parameters']['Worker'], '', 'do not mutate draft')
        self.config['parameters']['Worker'] = str(explicit)
        self.assertEqual(self.controller.plan(self.config)['argv'][0], str(explicit))
        explicit.unlink()
        with self.assertRaisesRegex(ValueError, '指定的后端程序不存在'):
            self.controller.plan(self.config)
        self.config['parameters']['Worker'] = ''
        worker.unlink()
        self.assertFalse(self.controller.worker_defaults()['ninfer']['available'])
        with self.assertRaisesRegex(ValueError, '未找到可用的后端程序'):
            self.controller.plan(self.config)

    def test_packaged_worker_default(self):
        old_root = self.controller.backend_root
        self.controller.backend_root = Path(self.tmp.name)
        worker = self.controller.backend_root / f'workers/ninfer/ninfer-kvmem-server{EXE}'
        worker.parent.mkdir(parents=True); worker.touch()
        try:
            self.assertEqual(self.controller.worker_defaults()['ninfer'],
                             {'path': str(worker), 'available': True})
        finally:
            self.controller.backend_root = old_root

    def test_worker_discovery_in_installation_root_bin_and_workers(self):
        installation = Path(self.tmp.name) / 'installation'
        self.controller.backend_root = installation
        cases = [('ninfer', f'ninfer-kvmem-server{EXE}', ''),
                 ('ninfer', f'ninfer-serve{EXE}', ''),
                 ('ninfer', f'ninfer-serve{EXE}', 'bin'),
                 ('ninfer', f'ninfer-kvmem-server{EXE}', 'workers/ninfer'),
                 ('llamacpp', f'llama-kvmem-server{EXE}', ''),
                 ('llamacpp', f'llama-kvmem-server{EXE}', 'bin'),
                 ('llamacpp', f'llama-kvmem-server{EXE}', 'workers/llamacpp')]
        with patch.object(console, 'ROOT', installation), patch.object(console.subprocess, 'run') as run:
            for backend, name, directory in cases:
                with self.subTest(backend=backend, name=name, directory=directory):
                    worker = installation / directory / name
                    worker.parent.mkdir(parents=True, exist_ok=True); worker.touch()
                    self.assertEqual(self.controller.worker_defaults()[backend],
                                     {'path': str(worker), 'available': True})
                    worker.unlink()
            run.assert_not_called()

    def test_worker_discovery_precedence_and_registration_failure(self):
        installation = Path(self.tmp.name) / 'installation'
        installation.mkdir()
        self.controller.backend_root = installation
        canonical = installation / f'ninfer-kvmem-server{EXE}'; canonical.touch()
        alias = installation / f'ninfer-serve{EXE}'; alias.touch()
        bin_worker = installation / f'bin/ninfer-kvmem-server{EXE}'
        bin_worker.parent.mkdir(); bin_worker.touch()
        with patch.object(console, 'ROOT', installation):
            self.assertEqual(self.controller.worker_defaults()['ninfer']['path'], str(canonical))
            canonical.unlink()
            self.assertEqual(self.controller.worker_defaults()['ninfer']['path'], str(alias))
            registered = Path(self.tmp.name) / f'registered{EXE}'; registered.touch()
            (Path(self.tmp.name) / 'worker-paths.json').write_text(json.dumps({'ninfer': str(registered)}))
            self.assertEqual(self.controller.worker_defaults()['ninfer']['path'], str(registered))
            registered.unlink()
            self.assertEqual(self.controller.worker_defaults()['ninfer'],
                             {'path': str(registered), 'available': False})

    def test_packaged_launch_prefers_bundled_worker_over_stale_paths(self):
        installation = Path(self.tmp.name) / 'installation'
        packaged = installation / f'workers/ninfer/ninfer-kvmem-server{EXE}'
        packaged.parent.mkdir(parents=True); packaged.touch()
        old = Path(self.tmp.name) / f'old-package/bin/ninfer-serve{EXE}'
        old.parent.mkdir(parents=True); old.touch()
        state = Path(self.tmp.name) / 'packaged-state'; state.mkdir()
        (state / 'worker-paths.json').write_text(json.dumps({'ninfer': str(old)}))
        controller = console.Controller(console.ROOT, state, 18197, prefer_bundled_worker=True)
        controller.backend_root = installation
        with patch.object(console, 'ROOT', installation):
            self.assertEqual(controller.worker_defaults()['ninfer']['path'], str(packaged))
            data = {'schema_version': 1, 'parameters': dict(console.DEFAULTS, Worker=str(old))}
            saved = controller.save(data)
            self.assertEqual(saved['parameters']['Worker'], str(packaged))
            self.assertEqual(controller.draft()['parameters']['Worker'], str(packaged))

    def test_packaged_launch_resets_stale_bundled_runtimes_and_preserves_user_assets(self):
        root = Path(self.tmp.name)
        model = root / 'model.gguf'; model.touch()
        mmproj = root / 'mmproj.gguf'; mmproj.touch()
        draft_model = root / 'draft.gguf'; draft_model.touch()
        chat_tpl = root / 'chat.jinja'; chat_tpl.touch()
        tokenizer = root / 'tokenizer'; tokenizer.mkdir()
        disk_dir = root / 'ssd'; disk_dir.mkdir()
        old_root = root / 'old-package'
        old_worker = old_root / f'strata-poly{EXE}'; old_worker.parent.mkdir(parents=True); old_worker.touch()
        old_poly_src = old_root / 'backends/polystrata'; old_poly_src.mkdir(parents=True)
        old_py = old_root / 'python.exe'; old_py.touch()
        old_vision = old_root / f'strata-vision{EXE}'; old_vision.touch()
        old_rocm = old_root / 'rocm'; old_rocm.mkdir()
        old_rad_home = old_root / 'radiance_home'; old_rad_home.mkdir()

        # 1. Packaged PolyStrata CUDA layout resets bundled runtime keys while preserving user assets.
        cuda_pkg = root / 'poly-cuda-pkg'
        poly_worker = cuda_pkg / f'workers/polystrata/strata-poly{EXE}'
        poly_worker.parent.mkdir(parents=True); poly_worker.touch()
        (poly_worker.parent / f'strata-vision{EXE}').touch()
        if os.name == 'nt':
            (poly_worker.parent / 'cublas64_12.dll').touch()
        else:
            (poly_worker.parent / 'rocm/lib').mkdir(parents=True)
            (poly_worker.parent / 'rocm/lib/libamdhip64.so').touch()
        (cuda_pkg / 'backends/polystrata/serve').mkdir(parents=True)
        (cuda_pkg / 'backends/polystrata/serve/server.py').write_text('# fixture\n')
        py_rel = 'runtime/python/python.exe' if os.name == 'nt' else 'runtime/python/bin/python3'
        (cuda_pkg / py_rel).parent.mkdir(parents=True)
        (cuda_pkg / py_rel).touch()

        state_cuda = root / 'state-cuda'; state_cuda.mkdir()
        controller = console.Controller(console.ROOT, state_cuda, 18197, prefer_bundled_worker=True)
        if 'polystrata' not in controller.backends:
            controller.backends.append('polystrata')
        controller.backend_root = cuda_pkg
        with patch.object(console, 'ROOT', cuda_pkg):
            self.assertEqual(set(controller.bundled_runtime_resets()['polystrata']),
                             {'PolystrataSource', 'Python', 'VisionWorker', 'RocmPath'})
            payload = {
                'schema_version': 1,
                'parameters': {
                    'Backend': 'polystrata',
                    'Model': str(model),
                    'Mmproj': str(mmproj),
                    'DraftModel': str(draft_model),
                    'SpeculativeMode': 'mtp',
                    'DraftTokens': 2,
                    'Tokenizer': str(tokenizer),
                    'ChatTemplateFile': str(chat_tpl),
                    'DiskPath': str(disk_dir),
                    'DiskMiB': 512,
                    'Gpu': 'GPU-12345678',
                    'Context': 65536,
                    'Budget': 8192,
                    'Worker': str(old_worker),
                    'PolystrataSource': str(old_poly_src),
                    'Python': str(old_py),
                    'VisionWorker': str(old_vision),
                    'RocmPath': str(old_rocm),
                },
            }
            saved = controller.save(payload)
            for container in (saved['parameters'], controller.draft()['parameters'],
                              controller.prefer_packaged_worker(payload['parameters'])):
                self.assertEqual(container['Worker'], str(poly_worker))
                for key in ('PolystrataSource', 'Python', 'VisionWorker', 'RocmPath'):
                    self.assertNotIn(key, container)
                self.assertEqual(container['Model'], str(model))
                self.assertEqual(container['Mmproj'], str(mmproj))
                self.assertEqual(container['DraftModel'], str(draft_model))
                self.assertEqual(container['Tokenizer'], str(tokenizer))
                self.assertEqual(container['ChatTemplateFile'], str(chat_tpl))
                self.assertEqual(container['DiskPath'], str(disk_dir))
                self.assertEqual(container['Gpu'], 'GPU-12345678')
                self.assertEqual(container['Context'], 65536)
                self.assertEqual(container['Budget'], 8192)

        # 2. Packaged PolyStrata HIP layout includes VisionWorker and RocmPath in resets.
        hip_pkg = root / 'poly-hip-pkg'
        hip_worker = hip_pkg / f'workers/polystrata/strata-poly{EXE}'
        hip_worker.parent.mkdir(parents=True); hip_worker.touch()
        (hip_worker.parent / f'strata-vision-hip{EXE}').touch()
        if os.name == 'nt':
            (hip_worker.parent / 'rocm/bin').mkdir(parents=True)
            (hip_worker.parent / 'rocm/bin/amdhip64_7.dll').touch()
        else:
            (hip_worker.parent / 'rocm/lib').mkdir(parents=True)
            (hip_worker.parent / 'rocm/lib/libamdhip64.so').touch()
        controller.backend_root = hip_pkg
        with patch.object(console, 'ROOT', hip_pkg):
            self.assertEqual(set(controller.bundled_runtime_resets()['polystrata']),
                             {'VisionWorker', 'RocmPath'})

        # 3. Packaged Radiance layout resets RadianceHome and RocmPath while preserving Model.
        rad_pkg = root / 'rad-pkg'
        rad_worker = rad_pkg / f'bin/radiance-kvmem-server{EXE}'
        rad_worker.parent.mkdir(parents=True); rad_worker.touch()
        (rad_worker.parent / 'radiance_home/architectures').mkdir(parents=True)
        (rad_worker.parent / 'radiance_home/kernels').mkdir(parents=True)
        (rad_worker.parent / 'radiance_home/kernels.rkb').write_bytes(b'rkb')
        (rad_worker.parent / ('amdhip64_7.dll' if os.name == 'nt' else 'libamdhip64.so')).touch()
        controller.backend_root = rad_pkg
        with patch.object(console, 'ROOT', rad_pkg):
            self.assertEqual(set(controller.bundled_runtime_resets()['radiance']),
                             {'RadianceHome', 'RocmPath'})
            rad_migrated = controller.prefer_packaged_worker({
                'Backend': 'radiance',
                'Model': str(model),
                'Worker': str(old_worker),
                'RadianceHome': str(old_rad_home),
                'RocmPath': str(old_rocm),
            })
            self.assertEqual(rad_migrated['Worker'], str(rad_worker))
            self.assertNotIn('RadianceHome', rad_migrated)
            self.assertNotIn('RocmPath', rad_migrated)
            self.assertEqual(rad_migrated['Model'], str(model))

        # 4. Partial PolyStrata package without bundled runtime assets leaves overrides untouched.
        partial_pkg = root / 'partial-pkg'
        partial_worker = partial_pkg / f'workers/polystrata/strata-poly{EXE}'
        partial_worker.parent.mkdir(parents=True); partial_worker.touch()
        controller.backend_root = partial_pkg
        with patch.object(console, 'ROOT', partial_pkg):
            self.assertEqual(controller.bundled_runtime_resets()['polystrata'], [])
            partial_migrated = controller.prefer_packaged_worker({
                'Backend': 'polystrata',
                'Worker': str(old_worker),
                'PolystrataSource': str(old_poly_src),
                'Python': str(old_py),
                'VisionWorker': str(old_vision),
                'RocmPath': str(old_rocm),
            })
            self.assertEqual(partial_migrated['Worker'], str(partial_worker))
            self.assertEqual(partial_migrated['PolystrataSource'], str(old_poly_src))
            self.assertEqual(partial_migrated['Python'], str(old_py))
            self.assertEqual(partial_migrated['VisionWorker'], str(old_vision))
            self.assertEqual(partial_migrated['RocmPath'], str(old_rocm))

        # 5. Direct/source launch (prefer_bundled_worker=False) preserves all explicit runtime overrides.
        source_ctrl = console.Controller(console.ROOT, root / 'state-source', 18197, prefer_bundled_worker=False)
        if 'polystrata' not in source_ctrl.backends:
            source_ctrl.backends.append('polystrata')
        source_ctrl.backend_root = cuda_pkg
        with patch.object(console, 'ROOT', cuda_pkg):
            direct = source_ctrl.prefer_packaged_worker({
                'Backend': 'polystrata',
                'Model': str(model),
                'Worker': str(old_worker),
                'PolystrataSource': str(old_poly_src),
                'Python': str(old_py),
                'VisionWorker': str(old_vision),
                'RocmPath': str(old_rocm),
                'RadianceHome': str(old_rad_home),
            })
            self.assertEqual(direct['Worker'], str(old_worker))
            self.assertEqual(direct['PolystrataSource'], str(old_poly_src))
            self.assertEqual(direct['Python'], str(old_py))
            self.assertEqual(direct['VisionWorker'], str(old_vision))
            self.assertEqual(direct['RocmPath'], str(old_rocm))
            self.assertEqual(direct['RadianceHome'], str(old_rad_home))

    def test_worker_discovery_separate_console_root_and_bounded_scope(self):
        installation = Path(self.tmp.name) / 'console'
        installation.mkdir()
        self.controller.backend_root = Path(self.tmp.name) / 'backend'
        # Plain upstream llama-server and arbitrary/nested EXEs are not KVMem workers.
        (installation / f'llama-server{EXE}').touch()
        (installation / f'other{EXE}').touch()
        nested = installation / f'other-build/ninfer-serve{EXE}'
        nested.parent.mkdir(); nested.touch()
        with patch.object(console, 'ROOT', installation):
            self.assertFalse(self.controller.worker_defaults()['ninfer']['available'])
            self.assertFalse(self.controller.worker_defaults()['llamacpp']['available'])
            worker = installation / f'ninfer-serve{EXE}'; worker.touch()
            self.assertEqual(self.controller.worker_defaults()['ninfer'],
                             {'path': str(worker), 'available': True})
            selected = self.controller.backend_root / f'ninfer-kvmem-server{EXE}'
            selected.parent.mkdir(); selected.touch()
            self.assertEqual(self.controller.worker_defaults()['ninfer']['path'], str(selected))

    def test_polystrata_ram_experts_mib_preserves_native_values(self):
        flag = '--ram-experts-mib'

        def normalize(backend, args):
            return console.normalize({
                'schema_version': 1, 'parameters': {'Backend': backend, 'WorkerArgs': args},
            }, ['polystrata', 'llamacpp'])['parameters'].get('WorkerArgs', [])

        self.assertEqual(normalize('polystrata', []), [])
        for value in ('-2', '-1', '0', '8192', '999999'):
            with self.subTest(value=value):
                self.assertEqual(normalize('polystrata', [flag, value]), [flag, value])

        for backend, args in (
            ('polystrata', [flag]),
            ('polystrata', [flag, '-3']),
            ('polystrata', [flag, 'auto']),
            ('polystrata', [flag, '1000000']),
            ('polystrata', [flag, '８１９２']),
            ('polystrata', [flag, '12３4']),
            ('polystrata', [flag, '-１']),
            ('polystrata', [flag, '8192', flag, '-1']),
            ('llamacpp', [flag, '8192']),
        ):
            with self.subTest(backend=backend, args=args), self.assertRaises(ValueError):
                normalize(backend, args)

    def test_reasoning_summary_is_llamacpp_only(self):
        def normalize(backend, args):
            return console.normalize({'schema_version': 1, 'parameters': {
                'Backend': backend, 'WorkerArgs': args}}, ['llamacpp', 'polystrata', 'ninfer'])

        flag = '--reasoning-summary'
        for value in ('on', 'off'):
            args = [flag, value]
            self.assertEqual(normalize('llamacpp', args)['parameters']['WorkerArgs'], args)
        for args in ([flag], [flag, '0'], [flag, 'auto'], [flag, 'on', flag, 'off']):
            with self.subTest(args=args), self.assertRaises(ValueError):
                normalize('llamacpp', args)
        for backend in ('polystrata', 'ninfer'):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                normalize(backend, [flag, 'off'])

    def test_polystrata_expert_profile_is_a_single_file_argument(self):
        flag = '--expert-profile'
        root = Path(self.tmp.name)

        def normalize(args, backend='polystrata'):
            return console.normalize({
                'schema_version': 1, 'parameters': {'Backend': backend, 'WorkerArgs': args},
            }, ['polystrata', 'llamacpp', 'ninfer'], path_root=root)['parameters']['WorkerArgs']

        profile = root / '专家 counts & cache.bin'
        args = ['--ram-experts-mib', '-1', flag, profile.name, '--threads', '8']
        expected = [*args[:3], str(profile.resolve()), *args[4:]]
        self.assertEqual(normalize(args), expected)
        self.assertFalse(profile.exists())
        self.assertEqual(args[3], profile.name)
        profile.touch()
        self.assertEqual(normalize(expected), expected)
        for invalid in ([flag], [flag, ''], [flag, '  '], [flag, '--threads'], [flag, ' --port'],
                        [flag, 'a\0b'], [flag, 'a\nb'], [flag, 'a\rb'], [flag, str(root)],
                        [flag, 'x.bin', flag, 'y.bin'], ['--expert-profile-out', 'x.bin']):
            with self.subTest(args=invalid), self.assertRaises(ValueError):
                normalize(invalid)
        for backend in ('llamacpp', 'ninfer'):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                normalize([flag, 'x.bin'], backend)

    def test_rejects_command_injection_and_common_native_conflicts(self):
        for key, value in [('WorkerArgs', ['--port', '80']), ('WorkerArgs', ['--threads', '$(calc)']),
                           ('WorkerArgs', ['--threads', '8', '--threads', '4']),
                           ('WorkerArgs', '--threads 8'), ('DryRun', False), ('Port', True),
                           ('ListenHost', 'https://attacker.invalid'), ('Gpu', '0'), ('StageLayers', [False])]:
            bad = json.loads(json.dumps(self.config)); bad['parameters'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                console.normalize(bad, self.controller.backends)

    @unittest.skipUnless(os.name == 'nt', 'Windows native picker')
    def test_model_picker_cancel_validation_and_literal_path(self):
        model = Path(self.tmp.name) / "model & ' $literal.ninfer"
        model.touch()
        request = {'backend': 'ninfer', 'current_path': str(model)}
        with patch.object(console.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='{"path":null}', stderr='')):
            self.assertEqual(self.controller.browse_model(request), {'path': None})
        with patch.object(console.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps({'path':str(model)}), stderr='')) as run:
            self.assertEqual(self.controller.browse_model(request)['path'], str(model.resolve()))
            self.assertIn(str(model.parent.resolve()), run.call_args.args[0])
            self.assertNotIn('shell', run.call_args.kwargs)
        wrong = Path(self.tmp.name) / 'not-a-model.txt'; wrong.touch()
        with patch.object(console.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps({'path':str(wrong)}), stderr='')):
            with self.assertRaises(ValueError):
                self.controller.browse_model(request)
        self.assertFalse(self.controller.picker_lock.locked())
        with self.assertRaises(ValueError):
            self.controller.browse_model({'backend': 'powershell'})
        self.assertEqual(self.controller.status()['state'], 'stopped')

    @unittest.skipUnless(os.name == 'nt', 'Windows native picker')
    def test_template_picker_returns_literal_file_and_allows_cancel(self):
        template = Path(self.tmp.name) / "chat & ' $literal.jinja"; template.touch()
        request = {'backend': 'llamacpp', 'current_path': str(template)}
        with patch.object(console.subprocess, 'run', return_value=SimpleNamespace(returncode=0,
                stdout=json.dumps({'path': str(template)}), stderr='')) as run:
            self.assertEqual(self.controller.browse_model(request, template=True)['path'], str(template))
            self.assertIn('-Template', run.call_args.args[0])
            self.assertNotIn('shell', run.call_args.kwargs)
        with patch.object(console.subprocess, 'run', return_value=SimpleNamespace(returncode=0,
                stdout='{"path":null}', stderr='')):
            self.assertEqual(self.controller.browse_model(request, template=True), {'path': None})
        self.assertFalse(self.controller.picker_lock.locked())

    @unittest.skipUnless(os.name == 'nt', 'Windows native picker')
    def test_projector_picker_accepts_any_gguf_name_and_cancel(self):
        projector=Path(self.tmp.name)/"视觉 & ' $custom.GGUF";projector.touch()
        request={'backend':'polystrata','current_path':str(projector)}
        with patch.object(console.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=json.dumps({'path':str(projector)}),stderr='')) as run:
            self.assertEqual(self.controller.browse_model(request,projector=True)['path'],str(projector.resolve()))
            self.assertIn('-Projector',run.call_args.args[0])
            self.assertIn(str(projector.parent.resolve()),run.call_args.args[0])
            self.assertNotIn('shell',run.call_args.kwargs)
        with patch.object(console.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='{"path":null}',stderr='')):
            self.assertEqual(self.controller.browse_model(request,projector=True),{'path':None})
        wrong=projector.with_suffix('.txt');wrong.touch()
        with patch.object(console.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=json.dumps({'path':str(wrong)}),stderr='')):
            with self.assertRaises(ValueError):
                self.controller.browse_model(request,projector=True)
        with self.assertRaises(ValueError):
            self.controller.browse_model({'backend':'ninfer'},projector=True)
        self.assertFalse(self.controller.picker_lock.locked())

    def test_browse_fs_filters_modes_paths_and_errors(self):
        root = Path(self.tmp.name).resolve()
        sub = root / 'sub_dir'
        sub.mkdir()
        gguf = root / 'alpha.gguf'
        gguf.write_bytes(b'gguf-data')
        rad = root / 'beta.rad'
        rad.write_bytes(b'rad-data')
        tpl = root / 'chat.jinja'
        tpl.write_text('{{ messages }}', encoding='utf-8')
        other = root / 'readme.bin'
        other.write_bytes(b'bin')

        res_model = self.controller.browse_fs({'backend': 'llamacpp', 'mode': 'model', 'current_path': str(gguf)})
        self.assertEqual(Path(res_model['path']), root)
        self.assertTrue(res_model['can_select_folder'])
        self.assertTrue(res_model['roots'])
        self.assertEqual([e['name'] for e in res_model['entries']], ['sub_dir', 'alpha.gguf'])

        res_draft = self.controller.browse_fs({'backend': 'llamacpp', 'mode': 'draft', 'path': str(root)})
        self.assertEqual([e['name'] for e in res_draft['entries']], ['sub_dir', 'alpha.gguf'])

        res_mmproj = self.controller.browse_fs({'backend': 'llamacpp', 'mode': 'mmproj', 'path': str(root)})
        self.assertEqual([e['name'] for e in res_mmproj['entries']], ['sub_dir', 'alpha.gguf'])

        if 'radiance' in self.controller.backends:
            res_rad = self.controller.browse_fs({'backend': 'radiance', 'mode': 'model', 'path': str(root)})
            self.assertEqual([e['name'] for e in res_rad['entries']], ['sub_dir', 'beta.rad'])

        res_tpl = self.controller.browse_fs({'backend': 'llamacpp', 'mode': 'template', 'path': str(root)})
        self.assertEqual([e['name'] for e in res_tpl['entries']], ['sub_dir', 'chat.jinja'])

        res_folder = self.controller.browse_fs({'backend': 'llamacpp', 'mode': 'folder', 'path': str(root)})
        self.assertEqual([e['name'] for e in res_folder['entries']], ['sub_dir'])

        res_all = self.controller.browse_fs({'backend': 'llamacpp', 'mode': 'model', 'path': str(root), 'show_all': True})
        names = [e['name'] for e in res_all['entries']]
        self.assertEqual(names[0], 'sub_dir')
        self.assertEqual(names[1], 'alpha.gguf')
        self.assertIn('readme.bin', names)
        alpha_entry = next(e for e in res_all['entries'] if e['name'] == 'alpha.gguf')
        bin_entry = next(e for e in res_all['entries'] if e['name'] == 'readme.bin')
        self.assertTrue(alpha_entry['matches'])
        self.assertFalse(bin_entry['matches'])

        anchor_res = self.controller.browse_fs({'backend': 'llamacpp', 'mode': 'folder', 'path': root.anchor})
        self.assertIsNone(anchor_res['parent'])
        self.assertFalse(anchor_res['can_select_folder'])

        for bad in (
            {'backend': 'unknown', 'mode': 'model'},
            {'backend': 'llamacpp', 'mode': 'badmode'},
            {'backend': 'llamacpp', 'mode': 'model', 'show_all': 'yes'},
            {'backend': 'llamacpp', 'mode': 'model', 'path': 'bad\x00path'},
            {'backend': 'llamacpp', 'mode': 'model', 'path': r'\\server\share\dir'},
            {'backend': 'llamacpp', 'mode': 'model', 'path': str(root / 'does_not_exist')},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.controller.browse_fs(bad)

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_polystrata_projector_plan_matches_discovery_and_explicit_choice(self):
        import ctypes
        import model_health
        from test_model_health import gguf

        root=Path(self.tmp.name)
        frontend=root/'frontend/serve';frontend.mkdir(parents=True)
        tokenizer=root/'tokenizer';tokenizer.mkdir()
        for path in (root/'worker.exe',root/'model.gguf',root/'strata-vision.exe',frontend/'server.py',frontend/'kvmem.py',
                     *(tokenizer/name for name in ('vocab.json','merges.txt','tokenizer.json','token_type.json','chat_template.jinja'))):
            path.touch()
        params=dict(Backend='polystrata',Model=str(root/'model.gguf'),Worker=str(root/'worker.exe'),
                    Vision=True,VisionWorker=str(root/'strata-vision.exe'),Tokenizer=str(tokenizer),
                    PolystrataSource=str(frontend.parent),Python=sys.executable,Gpu='GPU-12345678')
        def plan(**kwargs):
            return self.controller.plan({'schema_version':1,'parameters':dict(params,**kwargs)})
        def chosen(expected,**kwargs):
            argv=plan(**kwargs)['argv']
            self.assertEqual(argv[argv.index('--mmproj')+1],str(expected.resolve()))
        with patch.object(self.controller,'worker_capabilities',return_value={'block_tokens':{'supported':[32,64]}}):
            with self.assertRaisesRegex(ValueError,'no unique adjacent projector'):
                plan()
            projector=root/'MMPROJ-Q8_0.GGUF';projector.touch()
            chosen(projector)
            # Windows enumeration must include hidden files just like static inspection.
            gguf(root/'model.gguf',meta={'general.architecture':'qwen35moe'})
            gguf(projector,meta={'general.architecture':'clip'})
            (root/'strata-vision.exe').write_bytes(b'fixture')
            health_params={k:params[k] for k in ('Backend','Model','Vision','VisionWorker')}
            attrs=ctypes.windll.kernel32.GetFileAttributesW(str(projector))
            self.assertNotEqual(attrs,-1)
            self.assertTrue(ctypes.windll.kernel32.SetFileAttributesW(str(projector),attrs|2))
            try:
                self.assertTrue(model_health.Inspection(health_params,root).run()['can_start'])
                chosen(projector)
                visible=root/'visible-mmproj.gguf';gguf(visible,meta={'general.architecture':'clip'})
                try:
                    self.assertFalse(model_health.Inspection(health_params,root).run()['can_start'])
                    with self.assertRaisesRegex(ValueError,'no unique adjacent projector'):
                        plan()
                    chosen(projector,Mmproj=str(projector))
                finally:
                    visible.unlink()
            finally:
                self.assertTrue(ctypes.windll.kernel32.SetFileAttributesW(str(projector),attrs))
            default=root/'mmproj-BF16.gguf';default.touch()
            with self.assertRaisesRegex(ValueError,'no unique adjacent projector'):
                plan()
            chosen(projector,Mmproj=str(projector))
            exact=root/'model-mmproj.gguf';exact.touch()
            chosen(exact)
            (root/'mmproj-model.gguf').touch()
            with self.assertRaisesRegex(ValueError,'no unique adjacent projector'):
                plan()
            custom=root/"视觉 & ' $custom.gguf";custom.touch()
            chosen(custom,Mmproj=str(custom))
            with self.assertRaisesRegex(ValueError,'Missing PolyStrata vision asset'):
                plan(Mmproj=str(root/'missing.gguf'))
            wrong=root/'projector.txt';wrong.touch()
            with self.assertRaisesRegex(ValueError,'Mmproj must be'):
                plan(Mmproj=str(wrong))

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_polystrata_hip_worker_detection_vendor_guards_and_rocm_env(self):
        import subprocess
        root = Path(self.tmp.name)
        frontend = root / 'frontend/serve'; frontend.mkdir(parents=True)
        tokenizer = root / 'tokenizer'; tokenizer.mkdir()
        hip_dir = root / 'hip_worker'; (hip_dir / 'rocm/bin').mkdir(parents=True)
        cuda_dir = root / 'cuda_worker'; cuda_dir.mkdir(parents=True)
        for path in (hip_dir / 'strata-poly.exe', hip_dir / 'rocm/bin/amdhip64_7.dll',
                     cuda_dir / 'strata-poly.exe', cuda_dir / 'cublas64_12.dll',
                     root / 'model.gguf', frontend / 'server.py', frontend / 'kvmem.py',
                     *(tokenizer / name for name in ('vocab.json', 'merges.txt', 'tokenizer.json', 'token_type.json', 'chat_template.jinja'))):
            path.touch()
        base = dict(Backend='polystrata', Model=str(root / 'model.gguf'),
                    Tokenizer=str(tokenizer), PolystrataSource=str(frontend.parent), Python=sys.executable)
        # HIP worker rejects NVIDIA GPU UUID; CUDA worker rejects AMD HIP UUID.
        with patch.object(self.controller, 'worker_capabilities', return_value={'block_tokens': {'supported': [32, 64]}}):
            with self.assertRaisesRegex(ValueError, 'AMD HIP build'):
                self.controller.plan({'schema_version': 1, 'parameters': dict(
                    base, Worker=str(hip_dir / 'strata-poly.exe'), Gpu='GPU-12345678')})
            with self.assertRaisesRegex(ValueError, 'NVIDIA CUDA build'):
                self.controller.plan({'schema_version': 1, 'parameters': dict(
                    base, Worker=str(cuda_dir / 'strata-poly.exe'), Gpu='GPU-0123456789abcdef0123456789abcdef')})
        # Direct Windows launcher dry-run with HIP ordinal emits --backend hip and bundles ROCm env.
        ps = str(Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe')
        run = subprocess.run([
            ps, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
            '-File', str(Path(__file__).resolve().parents[1] / 'scripts/windows/start-backend.ps1'),
            '-Backend', 'polystrata', '-DryRun',
            '-Worker', str(hip_dir / 'strata-poly.exe'), '-Model', str(root / 'model.gguf'),
            '-Tokenizer', str(tokenizer), '-PolystrataSource', str(frontend.parent),
            '-Python', sys.executable, '-Gpu', '0', '-KvType', 'q8_0',
        ], capture_output=True, text=True, encoding='utf-8', timeout=45,
           creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        plan = json.loads(run.stdout[run.stdout.find('{'):])
        self.assertEqual(plan['gpu_backend'], 'hip')
        self.assertIn('--backend', plan['argv'])
        self.assertEqual(plan['argv'][plan['argv'].index('--backend') + 1], 'hip')
        self.assertEqual(plan['argv'][plan['argv'].index('--gpu') + 1], '0')
        rocm_expected = str((hip_dir / 'rocm').resolve())
        self.assertEqual(plan['environment']['ROCM_PATH'], rocm_expected)
        self.assertEqual(plan['environment']['HIP_PATH'], rocm_expected)
        self.assertTrue(plan['environment']['PATH'].startswith(str((hip_dir / 'rocm/bin').resolve())))
        self.assertNotIn('CUDA_DEVICE_ORDER', plan['environment'])
        # Dual-vision HIP layout selects strata-vision-hip.exe on GPU and strata-vision.exe on CPU,
        # and HIP-only vision layout succeeds without strata-vision.exe.
        mmproj = root / 'mmproj.gguf'; mmproj.touch()
        hip_vision = hip_dir / 'strata-vision-hip.exe'; hip_vision.touch()
        cpu_vision = hip_dir / 'strata-vision.exe'
        for create_cpu, residency, expected_vision in (
            (False, 'resident', hip_vision),
            (True, 'resident', hip_vision),
            (True, 'cpu', cpu_vision),
        ):
            if create_cpu:
                cpu_vision.touch()
            vrun = subprocess.run([
                ps, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                '-File', str(Path(__file__).resolve().parents[1] / 'scripts/windows/start-backend.ps1'),
                '-Backend', 'polystrata', '-DryRun',
                '-Worker', str(hip_dir / 'strata-poly.exe'), '-Model', str(root / 'model.gguf'),
                '-Mmproj', str(mmproj), '-Vision', '-VisionResidency', residency,
                '-Tokenizer', str(tokenizer), '-PolystrataSource', str(frontend.parent),
                '-Python', sys.executable, '-Gpu', '0', '-KvType', 'q8_0',
            ], capture_output=True, text=True, encoding='utf-8', timeout=45,
               creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(vrun.returncode, 0, vrun.stdout + vrun.stderr)
            vplan = json.loads(vrun.stdout[vrun.stdout.find('{'):])
            self.assertEqual(vplan['argv'][vplan['argv'].index('--vision-worker') + 1], str(expected_vision.resolve()))
            self.assertEqual(vplan['argv'][vplan['argv'].index('--vision-device') + 1], 'cpu' if residency == 'cpu' else 'gpu')

    def test_polystrata_rocm_path_reaches_capability_probe(self):
        import subprocess
        root = Path(self.tmp.name)
        worker = root / 'strata-poly.exe'; worker.write_bytes(b'fixture')
        rocm = root / 'custom-rocm'; (rocm / 'bin').mkdir(parents=True)
        model = root / 'inkling.gguf'; model.write_bytes(b'fixture')
        fake_caps = {'path': str(worker), 'executable_sha256': 'a' * 64,
                     'inkling2_vision': True, 'model_kv_formats': {'inkling2_loop': ['f16', 'q8_0']}}
        backends = list(dict.fromkeys([*self.controller.backends, 'polystrata']))
        with patch.object(self.controller, 'backends', backends):
            with patch.object(self.controller, 'worker_capabilities', return_value=fake_caps) as probe:
                self.controller.selected_worker_capabilities({
                    'schema_version': 1,
                    'parameters': {'Backend': 'polystrata', 'Worker': str(worker),
                                   'RocmPath': str(rocm), 'RecallStrategy': 'legacy'},
                })
            probe.assert_called_once_with(str(worker), 'polystrata', {'ROCM_PATH': str(rocm), 'HIP_PATH': str(rocm)})
            report = {'schema_version': 1, 'status': 'ready', 'can_start': True,
                      'model': {'architecture': 'inkling2_loop', 'kv_types': ['f16', 'fp8', 'q8_0']},
                      'features': {'vision': 'external'}, 'checks': []}
            with patch.object(console.subprocess, 'run',
                              return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(report))), \
                 patch.object(self.controller, 'worker_capabilities', return_value=fake_caps) as probe:
                result = self.controller.inspect_model({
                    'schema_version': 1,
                    'parameters': {'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker),
                                   'RocmPath': str(rocm), 'KvType': 'q8_0'},
                })
            self.assertTrue(result['can_start'])
            probe.assert_called_once_with(str(worker), 'polystrata', {'ROCM_PATH': str(rocm), 'HIP_PATH': str(rocm)})
        # probe_worker prepends ROCM_PATH/bin to PATH for source-built HIP workers.
        from launcher import worker as worker_mod
        seen_env = {}
        def fake_run(cmd, **kwargs):
            seen_env.update(kwargs['env'])
            payload = {'schema_version': 1, 'backend': 'polystrata', 'query_scoring_revision': 2,
                       'independent_graph_lrfu': True, 'signed_lrfu_hits': True}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr='')
        with patch.object(worker_mod.subprocess, 'run', side_effect=fake_run):
            worker_mod.probe_worker(worker, 'polystrata', {'ROCM_PATH': str(rocm), 'HIP_PATH': str(rocm)})
        self.assertTrue(seen_env['PATH'].startswith(str(rocm / 'bin')))

    def test_scan_filters_backend_auxiliary_and_split_files_without_loading(self):
        folder = Path(self.tmp.name)
        nested = folder / 'models'; nested.mkdir()
        for name in ('main.GGUF', 'Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf',
                     'mmproj-F16.gguf', 'vision-projector.gguf',
                     'dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf', 'dflash_draft.gguf',
                     'mtp-Qwen4-35B-A3B-Q8_0.gguf', 'mtp_head.gguf', 'dspark-inkling.gguf',
                     'split-00001-of-00002.gguf', 'split-00002-of-00002.gguf',
                     'native.ninfer', 'wrong.infer', 'download.gguf.part'):
            (nested / name).write_bytes(b'not parsed or loaded')
        result = self.controller.scan_models({'backend':'llamacpp','directory':str(folder)})
        self.assertEqual({x['name'] for x in result['models']},
                         {'main.GGUF', 'Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf', 'split-00001-of-00002.gguf'})
        self.assertFalse(result['limited'])
        result = self.controller.scan_models({'backend':'ninfer','directory':str(folder)})
        self.assertEqual([x['name'] for x in result['models']], ['native.ninfer'])
        self.assertEqual(self.controller.status()['state'], 'stopped')
        with self.assertRaises(ValueError):
            self.controller.scan_models({'backend':'ninfer','directory':folder.anchor})

    def test_scan_deduplicates_hardlinks_and_prefers_library_path(self):
        folder = Path(self.tmp.name)
        canonical = folder / 'ninfer' / 'iq3' / 'iq3.ninfer'
        canonical.parent.mkdir(parents=True)
        canonical.write_bytes(b'model')
        old = folder / 'iq3.ninfer'
        os.link(canonical, old)
        # Another copy with the same filename and size must remain a separate result.
        other = folder / 'experiment' / 'iq3.ninfer'
        other.parent.mkdir(); other.write_bytes(b'other')
        result = self.controller.scan_models({'backend': 'ninfer', 'directory': str(folder)})
        self.assertEqual({x['path'] for x in result['models']}, {str(canonical), str(other)})
        self.assertFalse(result['limited'])

    def test_scan_is_bounded_and_reports_partial_results(self):
        folder = Path(self.tmp.name)
        for i in range(205):
            (folder / f'model-{i}.ninfer').touch()
        result = self.controller.scan_models({'backend':'ninfer','directory':str(folder)})
        self.assertEqual(len(result['models']), 200)
        self.assertTrue(result['limited'])

    @unittest.skipUnless(os.name == 'nt', 'Windows native picker')
    def test_missing_or_failed_picker_has_readable_error_and_releases_lock(self):
        request = {'backend': 'ninfer', 'current_path': ''}
        with patch.object(console, 'ROOT', Path(self.tmp.name)), patch.object(console.subprocess, 'run') as run:
            with self.assertRaisesRegex(ValueError, '选择窗口组件缺失'):
                self.controller.browse_model(request, folder=True)
            run.assert_not_called()
        with patch.object(console.subprocess, 'run', return_value=SimpleNamespace(
                returncode=1, stderr='bad encoding \ufffd\ufffd PowerShell stack', stdout='')):
            with self.assertRaisesRegex(ValueError, '无法打开系统选择窗口') as error:
                self.controller.browse_model(request, folder=True)
            self.assertNotIn('\ufffd', str(error.exception))
            self.assertNotIn('PowerShell', str(error.exception))
        with patch.object(console.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='not json')):
            with self.assertRaisesRegex(ValueError, '选择窗口返回异常'):
                self.controller.browse_model(request, folder=True)
        self.assertFalse(self.controller.picker_lock.locked())

    @staticmethod
    def shared_request(name='Test', backend='llamacpp'):
        draft = {'version': 2, 'parameters': {
            'Backend': backend, 'Model': 'missing model.gguf', 'WorkerArgs': ['--threads', '4'],
            'StageLayers': [8, 12], 'TensorSplit': [], 'DiskEnabled': True},
            'raw': {'WorkerArgs': '[ "--threads", "4" ]', 'StageLayers': '8, 12', 'TensorSplit': ''}}
        return {'action': 'save', 'name': name, 'description': 'My draft', 'draft': draft}

    def test_shared_templates_survive_restart_without_changing_the_launch_draft(self):
        ctl = self.controller
        self.assertEqual(ctl.shared_templates(), {'templates': []})
        req = self.shared_request('  Example  ')
        req['draft']['parameters'].update(ApiKey='discard-this', API_KEY='discard-this')
        with patch.object(ctl, 'save', side_effect=AssertionError), patch.object(ctl, 'start', side_effect=AssertionError):
            result = ctl.update_shared_templates(req)
        item, = result['templates']
        self.assertEqual(item['name'], 'Example')
        self.assertEqual(item['draft']['raw'], req['draft']['raw'])
        self.assertNotIn('discard-this', json.dumps(result))
        self.assertNotIn('discard-this', (ctl.state_dir / 'launch-templates.json').read_text())
        self.assertFalse(ctl.draft_path.exists())
        other = console.Controller(console.ROOT, self.tmp.name, 18197)
        self.assertEqual(other.shared_templates(), result)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            other.update_shared_templates(self.shared_request('EXAMPLE'))
        other.backends = ['ninfer']
        other.update_shared_templates(self.shared_request('Example', 'ninfer'))
        self.assertEqual(len(ctl.shared_templates()['templates']), 2)
        with self.assertRaises(ValueError):
            other.update_shared_templates(self.shared_request('unavailable'))
        deleted = ctl.update_shared_templates({'action': 'delete', 'id': item['id']})
        self.assertEqual(deleted['templates'][0]['draft']['parameters']['Backend'], 'ninfer')
        self.assertEqual(other.shared_templates(), deleted)
        with self.assertRaises(ValueError):
            ctl.update_shared_templates({'action': 'delete', 'id': item['id']})

    def test_shared_templates_validate_drafts_and_editor_text(self):
        store = self.controller.update_shared_templates
        for bad in ({'name': '  '}, {'name': 'a'*81}, {'description': 'x'*241}, {'id': 'overwrite'},
                    {'draft': None}, {'action': 'write'}, {'action': 'delete'}, {'action': 'start'}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                store({**self.shared_request(), **bad})
        for overrides in [
                {'Backend': 'unknown'}, {'Model': 2}, {'Model': 'bad\0path'}, {'Worker': 'bad\npath'},
                {'Model': 'x'*8193}, {'Token': 'no'}, {'__proto__': {}}, {'Vision': []},
                {'Worker': r'\\server\worker.exe'}, {'Model': 'https://host/file'}, {'Budget': 10**400},
                {'StageLayers': [True]}, {'TensorSplit': [float('nan')]}, {'WorkerArgs': ['--threads', '5']}]:
            req = self.shared_request()
            req['draft']['parameters'].update(overrides)
            with self.subTest(params=overrides), self.assertRaises(ValueError):
                store(req)
        for overrides in [{'StageLayers': '8,13'}, {'TensorSplit': '1,2'}, {'WorkerArgs': '{}'},
                          {'WorkerArgs': '[]'}, {'ApiKey': 'should never be stored'}]:
            req = self.shared_request()
            req['draft']['raw'].update(overrides)
            with self.subTest(raw=overrides), self.assertRaises(ValueError):
                store(req)
        for args in [['--api-key', 'secret'], ['--threads'], ['--threads', '--api-key'],
                     ['--threads', '4', '--threads', '8'], ['--threads', 4], ['--threads', '4\n']]:
            req = self.shared_request()
            req['draft']['parameters']['WorkerArgs'] = args
            req['draft']['raw']['WorkerArgs'] = json.dumps(args)
            with self.subTest(args=args), self.assertRaises(ValueError):
                store(req)
        self.assertEqual(self.controller.shared_templates(), {'templates': []})

    def test_shared_template_count_limit_still_allows_deletion(self):
        ctl = self.controller
        req = self.shared_request()
        req.pop('action')
        entries = [dict(req, id=f'{i:032x}', name=str(i)) for i in range(100)]
        path = ctl.state_dir / 'launch-templates.json'
        path.write_text(json.dumps({'schema_version': 1, 'templates': entries}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '100'):
            ctl.update_shared_templates(self.shared_request('Full'))
        self.assertEqual(len(ctl.update_shared_templates({'action': 'delete', 'id': entries[0]['id']})['templates']), 99)

    def test_shared_templates_serialize_writes_and_preserve_existing_file_on_error(self):
        from concurrent.futures import ThreadPoolExecutor
        ctl = self.controller
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(ctl.update_shared_templates, [self.shared_request(str(i)) for i in range(8)]))
        self.assertEqual({x['name'] for x in ctl.shared_templates()['templates']}, {str(i) for i in range(8)})
        path = ctl.state_dir / 'launch-templates.json'
        previous = path.read_bytes()
        with patch.object(console, 'TEMPLATE_FILE_LIMIT', len(previous)), self.assertRaises(ValueError):
            ctl.update_shared_templates(self.shared_request())
        with patch.object(os, 'replace', side_effect=OSError), self.assertRaises(OSError):
            ctl.update_shared_templates(self.shared_request())
        self.assertEqual(path.read_bytes(), previous)
        self.assertFalse(list(ctl.state_dir.glob('.templates-*.tmp')))
        for corrupt in [b'{', b'{"schema_version":2,"templates":[]}', b'{"schema_version":1,"templates":[{}]}']:
            path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                ctl.shared_templates()
            with self.assertRaises(ValueError):
                ctl.update_shared_templates(self.shared_request())
            self.assertEqual(path.read_bytes(), corrupt)

    def test_model_directories_survive_restart_and_forgetting_keeps_files(self):
        folder = Path(self.tmp.name) / '模型 library & spaces'; folder.mkdir()
        model = folder / 'local.ninfer'; model.write_bytes(b'model')
        self.controller.update_model_directories({'action': 'add', 'path': '"' + str(folder) + '"'})
        second = console.Controller(console.ROOT, self.tmp.name, 18198)
        self.assertEqual(second.model_directories()['directories'], [{'path': str(folder), 'available': True}])
        second.update_model_directories({'action': 'add', 'path': str(folder)})
        self.assertEqual(len(second.model_directories()['directories']), 1)
        second.update_model_directories({'action': 'remove', 'path': str(folder)})
        self.assertTrue(model.is_file(), 'forgetting a folder must never remove model files')
        self.assertEqual(second.model_directories()['directories'], [])
        for path in ('relative-folder', str(folder / 'missing'), folder.anchor, str(model)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                second.update_model_directories({'action': 'add', 'path': path})

    def test_default_scan_finds_models_beside_exe_and_in_ancestor_library(self):
        base = Path(self.tmp.name) / 'fixture/KVMem'
        installation = base / 'monitor/build/bin'; installation.mkdir(parents=True)
        library = base / 'models/ninfer/local'; library.mkdir(parents=True)
        beside = installation / 'model.ninfer'; beside.write_bytes(b'model')
        canonical = library / 'local.ninfer'; canonical.write_bytes(b'model')
        unrelated = installation / 'other-build/unrelated.ninfer'
        unrelated.parent.mkdir(); unrelated.write_bytes(b'model')
        self.controller.backend_root = installation
        with patch.object(console, 'ROOT', installation), patch.object(console.subprocess, 'run') as run:
            result = self.controller.scan_models({'backend': 'ninfer'})
            self.assertEqual({item['path'] for item in result['models']}, {str(beside), str(canonical)})
            run.assert_not_called()

    def test_scan_remembers_folder_reports_other_formats_and_missing_location(self):
        library = Path(self.tmp.name) / 'library'; library.mkdir()
        (library / 'empty.ninfer').touch()
        (library / 'different.gguf').write_bytes(b'model')
        result = self.controller.scan_models({'backend': 'ninfer', 'directory': str(library)})
        self.assertEqual(result['models'][0]['warnings'], ['empty'])
        self.assertEqual(result['other_formats']['gguf'], 1)
        self.assertEqual(result['locations'][0]['status'], 'scanned')
        self.assertEqual(self.controller.model_directories()['directories'][0]['path'], str(library))
        # A saved library on a disconnected/removed volume must stay visible as unavailable.
        missing = Path(self.tmp.name) / 'unavailable library'
        missing.mkdir()
        self.controller.update_model_directories({'action': 'add', 'path': str(missing)})
        missing.rmdir()
        isolated = Path(self.tmp.name) / 'fixture/a/b/c/d/install'; isolated.mkdir(parents=True)
        self.controller.backend_root = isolated
        with patch.object(console, 'ROOT', isolated):
            result = self.controller.scan_models({'backend': 'ninfer'})
        self.assertTrue(any(item['path'] == str(missing) and item['status'] == 'unavailable'
                            for item in result['locations']))
        self.assertEqual(self.controller.status()['state'], 'stopped')

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_canonical_plan_preserves_literal_paths_and_gpu_identity(self):
        model = Path(self.tmp.name) / "model space & ' $literal.ninfer"
        worker = Path(self.tmp.name) / f'worker space{EXE}'
        model.touch(); worker.touch()
        self.config['parameters'].update(Model=str(model), Worker=str(worker),
                                         Gpu='GPU-00000000-0000-0000-0000-000000000001')
        plan = self.controller.plan(self.config)
        self.assertEqual(plan['argv'][:2], [str(worker), str(model)])
        self.assertEqual(plan['environment']['CUDA_VISIBLE_DEVICES'], self.config['parameters']['Gpu'])
        self.assertNotIn('DryRun', plan['argv'])
        self.assertEqual(list(Path(self.tmp.name).glob('*.json')), [])

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_multigpu_order_and_layers_reach_native_launcher(self):
        model = Path(self.tmp.name) / 'multi.ninfer'; model.touch()
        worker = Path(self.tmp.name) / f'worker{EXE}'; worker.touch()
        gpu_order = ['GPU-00000000-0000-0000-0000-000000000002',
                     'GPU-00000000-0000-0000-0000-000000000001']
        for devices, layers in [(gpu_order, [40, 24]), (gpu_order[::-1], [24, 40])]:
            self.config['parameters'].update(Model=str(model), Worker=str(worker),
                                             Gpu=','.join(devices), StageLayers=layers)
            self.controller.save(self.config)
            restored = console.Controller(console.ROOT, self.tmp.name, 18199).draft()
            plan = self.controller.plan(restored)
            self.assertEqual(plan['environment']['CUDA_VISIBLE_DEVICES'], ','.join(devices))
            args = plan['argv']
            self.assertEqual(args[args.index('--devices') + 1], '0,1')
            self.assertEqual(args[args.index('--stage-layers') + 1], ','.join(map(str, layers)))

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_independent_llama_kv_types_reach_native_flags(self):
        model = Path(self.tmp.name) / 'split kv.gguf'; model.touch()
        worker = Path(self.tmp.name) / f'worker{EXE}'; worker.touch()
        base = dict(console.DEFAULTS, Backend='llamacpp', Model=str(model), Worker=str(worker),
                    Gpu='GPU-00000000-0000-0000-0000-000000000001')
        quantized = ('q8_0', 'q5_0', 'q4_0')
        for key_type in (*quantized, 'f16', 'f32'):
            for value_type in (*quantized, 'f16', 'f32'):
                with self.subTest(k=key_type, v=value_type):
                    config = {'schema_version': 1, 'parameters': dict(base, KvTypeK=key_type, KvTypeV=value_type)}
                    if (key_type in quantized) != (value_type in quantized):
                        with self.assertRaisesRegex(ValueError, 'cannot mix floating-point and quantized'):
                            self.controller.plan(config)
                        continue
                    self.controller.save(config)
                    restored = console.Controller(console.ROOT, self.tmp.name, 18199).draft()
                    self.assertEqual(restored, config)
                    args = self.controller.plan(restored)['argv']
                    self.assertNotIn('--kv-dtype', args)
                    self.assertEqual(args[args.index('--cache-type-k') + 1], key_type)
                    self.assertEqual(args[args.index('--cache-type-v') + 1], value_type)
        for values, expected in [({'KvType': 'q5_0', 'KvTypeK': 'q8_0'}, ('q8_0', 'q5_0')),
                                 ({'KvTypeV': 'q4_0'}, ('q8_0', 'q4_0'))]:
            args = self.controller.plan({'schema_version': 1, 'parameters': dict(base, **values)})['argv']
            self.assertEqual(args[args.index('--cache-type-k') + 1], expected[0])
            self.assertEqual(args[args.index('--cache-type-v') + 1], expected[1])
        legacy = {'schema_version': 1, 'parameters': dict(base, KvType='f16')}
        args = self.controller.plan(legacy)['argv']
        self.assertEqual(args[args.index('--kv-dtype') + 1], 'f16')
        self.assertNotIn('--cache-type-k', args)
        for values in ({'KvTypeK': 'unsupported'}, {'KvTypeV': 'q3_0'}):
            with self.assertRaisesRegex(ValueError, 'K/V types must use'):
                self.controller.plan({'schema_version': 1, 'parameters': dict(base, **values)})
        self.assertIsNone(self.controller.process)

    def test_independent_kv_fields_are_llama_only_and_typed(self):
        for key in ('KvTypeK', 'KvTypeV'):
            for backend, value in [('ninfer', 'q4_0'), ('llamacpp', 4)]:
                with self.subTest(backend=backend, key=key, value=value):
                    with self.assertRaises(ValueError):
                        console.normalize({'schema_version': 1, 'parameters': {'Backend': backend, key: value}}, self.controller.backends)

    @unittest.skipUnless(os.name == 'nt', 'Windows canonical launcher')
    def test_preview_reports_port_occupancy_without_starting(self):
        model = Path(self.tmp.name) / 'port.ninfer'; model.touch()
        worker = Path(self.tmp.name) / f'port{EXE}'; worker.touch()
        self.config['parameters'].update(Model=str(model), Worker=str(worker),
                                         Gpu='GPU-00000000-0000-0000-0000-000000000001')
        with socket.socket() as occupied:
            occupied.bind(('127.0.0.1', 0)); occupied.listen()
            port = occupied.getsockname()[1]
            self.config['parameters']['Port'] = port
            result = self.controller.plan(self.config)
            self.assertEqual(result['preflight'], {'port': port, 'listen_host': '127.0.0.1', 'port_available': False})
        result = self.controller.plan(self.config)
        self.assertTrue(result['preflight']['port_available'])
        self.config['parameters']['ListenHost'] = '0.0.0.0'
        result = self.controller.plan(self.config)
        self.assertEqual(result['preflight']['listen_host'], '0.0.0.0')
        self.assertTrue(result['preflight']['port_available'])
        self.assertEqual(result['argv'][result['argv'].index('--host') + 1], '0.0.0.0')
        self.assertIsNone(self.controller.process)

    @unittest.skipUnless(os.name == 'nt', 'Windows start path; Linux covered by generated revision tests')
    def test_listen_address_validation_and_wildcard_bind(self):
        for host in ('127.0.0.1', '0.0.0.0'):
            self.config['parameters']['ListenHost'] = host
            self.assertEqual(console.normalize(self.config, self.controller.backends), self.config)
        with patch.object(self.controller, 'inspect_model', return_value={'can_start': True}), patch.object(self.controller, 'plan', return_value={'argv': ['unused']}), patch.object(console.socket, 'socket') as factory:
            probe = factory.return_value.__enter__.return_value
            probe.bind.side_effect = OSError('occupied')
            with self.assertRaisesRegex(ValueError, '端口'):
                self.controller.start(self.config)
            probe.bind.assert_called_once_with(('0.0.0.0', 18200))
        self.assertIsNone(self.controller.process)

    def test_wildcard_health_and_local_url_use_loopback(self):
        self.config['parameters']['ListenHost'] = '0.0.0.0'
        self.controller.active = self.config
        self.controller.process = SimpleNamespace(poll=lambda: None, pid=123)
        response = MagicMock()
        response.__enter__.return_value.status = 200
        try:
            with patch.object(console.urllib.request, 'urlopen', return_value=response) as request:
                route = self.controller.status(probe_health=False)
                self.assertEqual(route['url'], 'http://127.0.0.1:18200')
                request.assert_not_called()
                result = self.controller.status()
            self.assertEqual(result['state'], 'ready')
            self.assertEqual(result['url'], 'http://127.0.0.1:18200')
            request.assert_called_once_with('http://127.0.0.1:18200/health', timeout=0.5)
        finally:
            self.controller.process = None

    def test_monitor_routes_forward_without_rechecking_health(self):
        self.controller.active = self.config
        self.controller.process = SimpleNamespace(poll=lambda: None, pid=123)
        paths = ('/api/monitor/snapshot', '/props', '/slots')
        response = MagicMock()
        response.__enter__.return_value.status = 200
        response.__enter__.return_value.read.return_value = b'{}'
        try:
            with patch.object(console.urllib.request, 'urlopen', return_value=response) as send:
                for path in paths:
                    handler = MagicMock(path=path, control=self.controller, headers={})
                    handler.trusted.return_value = True
                    console.Handler.do_GET(handler)
                    handler.reply.assert_called_once_with(200, b'{}')
            self.assertEqual([args[0].full_url for args, _ in send.call_args_list],
                             ['http://127.0.0.1:18200' + path for path in paths])
        finally:
            self.controller.process = None

    def test_same_origin_token_and_static_allowlist(self):
        server = console.Server(('127.0.0.1', 0), console.Handler)
        server.control, server.gpus = self.controller, []
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        origin = f'http://127.0.0.1:{server.server_port}'
        def request(path, headers=None, data=None):
            req = urllib.request.Request(origin + path, headers=headers or {},
                data=json.dumps(data).encode() if data is not None else None)
            try:
                with urllib.request.urlopen(req) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as error:
                with error:
                    return error.code, error.read()
        try:
            code, body = request('/api/launcher/info')
            self.assertEqual(code, 200)
            info_json = json.loads(body)
            self.assertEqual(info_json['file_browser_version'], 1)
            self.assertTrue(info_json['shared_templates'])
            token = info_json['token']
            headers = {'Content-Type': 'application/json', 'X-KVMem-Token': token, 'Origin': origin}
            self.assertEqual(request('/api/launcher/save', headers, self.config)[0], 200)
            self.assertEqual(request('/api/launcher/browse-fs', headers, {'backend': 'llamacpp', 'mode': 'model', 'path': str(Path(self.tmp.name))})[0], 200)
            route = '/api/launcher/templates'
            self.assertEqual(json.loads(request(route)[1]), {'templates': []})
            self.assertEqual(request(route, headers, self.shared_request())[0], 200)
            self.assertEqual(json.loads(request(route)[1])['templates'][0]['name'], 'Test')
            self.assertEqual(request(route, headers, {'action': 'start'})[0], 400)
            with patch.object(console, 'TEMPLATE_BODY_LIMIT', 10):
                self.assertEqual(request(route, headers, self.shared_request('too big'))[0], 400)
            for bad in [dict(headers, Origin='https://attacker.invalid'), dict(headers, Host='attacker.invalid'),
                        dict(headers, **{'X-KVMem-Token': 'wrong'}),
                        dict(headers, **{'Sec-Fetch-Site': 'cross-site'})]:
                self.assertEqual(request('/api/launcher/start', bad, self.config)[0], 403)
                self.assertEqual(request(route, bad, self.shared_request('bad'))[0], 403)
            self.assertEqual(request('/monitor/../../scripts/local-console.py')[0], 404)
            self.assertEqual(request('/api/monitor/snapshot')[0], 503)
            self.assertEqual(request('/monitor/launcher.js')[0], 200)
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_repeated_launch_reuses_only_same_installation_and_state(self):
        server = console.Server(('127.0.0.1', 0), console.Handler)
        server.control, server.gpus = self.controller, []
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        port = server.server_port
        try:
            self.assertTrue(console.matching_console(port, console.ROOT, self.tmp.name))
            self.assertFalse(console.matching_console(port, console.ROOT, Path(self.tmp.name) / 'other-state'))
            self.assertFalse(console.matching_console(port, Path(self.tmp.name) / 'other-install', self.tmp.name))
            self.assertFalse(console.matching_console(port, console.ROOT, self.tmp.name, True))
            self.assertFalse(console.matching_console(port, console.ROOT, self.tmp.name, host='0.0.0.0'))
            self.assertFalse(console.matching_console(port, console.ROOT, self.tmp.name,
                                                     profiles_root=Path(self.tmp.name) / 'other-profiles'))
            with patch.object(console.sys, 'argv', ['local-console.py', '--port', str(port),
                              '--state-dir', self.tmp.name, '--profiles-root', str(self.controller.profiles_root),
                              '--open-browser', '--language', 'zh-CN']), \
                 patch.object(console, 'open_console_browser') as browser, \
                 patch.object(console, 'gpu_inventory') as inventory:
                console.main()
                browser.assert_called_once_with(f'http://127.0.0.1:{port}/monitor/?lang=zh-CN')
                inventory.assert_not_called()
            self.assertIsNone(self.controller.process)
            with patch.object(console.sys, 'argv', ['local-console.py', '--port', str(port),
                              '--state-dir', self.tmp.name, '--profiles-root', str(Path(self.tmp.name) / 'other-profiles'),
                              '--open-browser']), patch.object(console, 'open_console_browser') as browser:
                with self.assertRaises(SystemExit) as error:
                    console.main()
                self.assertEqual(error.exception.code, 1)
                browser.assert_not_called()
            with patch.object(console.sys, 'argv', ['local-console.py', '--port', str(port),
                              '--state-dir', str(Path(self.tmp.name) / 'other-state'), '--open-browser']), \
                 patch.object(console, 'open_console_browser') as browser:
                with self.assertRaises(SystemExit) as error:
                    console.main()
                self.assertEqual(error.exception.code, 1)
                browser.assert_not_called()
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_existing_non_console_is_not_reused(self):
        opener = MagicMock()
        for body in (b'[]', b'{}', b'not JSON', b'x' * 262145,
                     json.dumps({'console_protocol': 1, 'console_root': str(console.ROOT),
                                 'backend_root': str(console.ROOT), 'state_dir': None}).encode()):
            opener.open.return_value.__enter__.return_value.read.return_value = body
            with patch.object(console.urllib.request, 'build_opener', return_value=opener):
                self.assertFalse(console.matching_console(18199, console.ROOT, self.tmp.name))

    def test_port_prompt_validates_values_and_supports_cancel(self):
        with patch('builtins.input', side_effect=['text', '0', '65536', '18199', '18198']), \
             patch('builtins.print') as output:
            self.assertEqual(console.choose_console_port(18199), 18198)
            self.assertIn('默认端口 18199 不可用', output.call_args_list[0].args[0])
        for value in ('', 'q', 'Q', 'exit', 'quit'):
            with self.subTest(value=value), patch('builtins.input', return_value=value), patch('builtins.print'):
                self.assertIsNone(console.choose_console_port(18199))
        for error in (EOFError, KeyboardInterrupt):
            with self.subTest(error=error), patch('builtins.input', side_effect=error), patch('builtins.print'):
                self.assertIsNone(console.choose_console_port(18199))

    def test_address_prompt_defaults_validation_and_cancel(self):
        for language in ('zh-CN', 'en'):
            with self.subTest(language=language), patch('builtins.input', side_effect=['', '']), patch('builtins.print'):
                self.assertEqual(console.choose_console_address('127.0.0.1', 18199, language), ('127.0.0.1', 18199))
            with patch('builtins.input', side_effect=['http://bad', '::1', '999.1.1.1', '224.0.0.1', '0.0.0.0', 'no', '0', '65536', '18201']), patch('builtins.print'):
                self.assertEqual(console.choose_console_address('127.0.0.1', 18199, language), ('0.0.0.0', 18201))
        with patch('builtins.input', side_effect=['localhost', '18198']), patch('builtins.print'):
            self.assertEqual(console.choose_console_address('127.0.0.1', 18199), ('127.0.0.1', 18198))
        for values in (['q'], ['', 'q'], [EOFError()], ['', KeyboardInterrupt()]):
            with self.subTest(values=repr(values)), patch('builtins.input', side_effect=values), patch('builtins.print'):
                self.assertIsNone(console.choose_console_address('127.0.0.1', 18199))

    def test_address_retry_changes_bind_and_browser_without_changing_inference_host(self):
        for host in ('0.0.0.0', '192.0.2.7'):
            server = MagicMock(server_port=18198)
            server.serve_forever.side_effect = KeyboardInterrupt
            with self.subTest(host=host), patch.object(console.sys, 'argv', ['local-console.py', '--state-dir', self.tmp.name,
                              '--open-browser', '--prompt-address']), \
                 patch.object(console, 'Server', side_effect=[OSError('address unavailable'), server]) as factory, \
                 patch.object(console, 'matching_console', return_value=False), \
                 patch.object(console, 'choose_console_address', side_effect=[('192.0.2.8', 18199), (host, 18198)]), \
                 patch.object(console, 'gpu_inventory', return_value=[]), \
                 patch.object(console.threading, 'Thread') as thread, patch('builtins.print'):
                console.main()
            self.assertEqual([call.args[0] for call in factory.call_args_list], [('192.0.2.8', 18199), (host, 18198)])
            expected = '127.0.0.1' if host == '0.0.0.0' else host
            thread.assert_called_once_with(target=console.open_console_browser,
                                           args=(f'http://{expected}:18198/monitor/?lang=zh-CN',), daemon=True)
            self.assertEqual(server.control.draft()['parameters']['ListenHost'], '127.0.0.1')
            self.assertEqual(server.control.port, 18198)

    def test_address_prompt_cancel_does_not_create_controller(self):
        with patch.object(console.sys, 'argv', ['local-console.py', '--prompt-address']), \
             patch.object(console, 'choose_console_address', return_value=None), \
             patch.object(console, 'Controller') as controller, patch.object(console, 'Server') as server:
            console.main()
        controller.assert_not_called()
        server.assert_not_called()

    def test_lan_host_with_default_http_port_and_cross_site_rejection(self):
        handler = object.__new__(console.Handler)
        handler.connection = MagicMock()
        handler.connection.getsockname.return_value = ('192.0.2.7', 80)
        handler.server = SimpleNamespace(server_port=80, control=self.controller)
        handler.reply = MagicMock()
        for host in ('192.0.2.7', '192.0.2.7:80'):
            for origin in ('http://192.0.2.7', 'http://192.0.2.7:80'):
                handler.headers = {'Host': host, 'Origin': origin, 'X-KVMem-Token': self.controller.token}
                self.assertTrue(handler.trusted(mutate=True))
        for host, origin in [('192.0.2.7:81', 'http://192.0.2.7:81'),
                             ('attacker.invalid', 'http://attacker.invalid'),
                             ('192.0.2.7', 'http://attacker.invalid'),
                             ('localhost', 'http://localhost')]:
            handler.headers = {'Host': host, 'Origin': origin}
            self.assertFalse(handler.trusted())

    def test_nondefault_address_accepts_destination_host_but_rejects_other_origins(self):
        # A second loopback address exercises non-default binding without exposing
        # a test controller to the physical network.
        server = console.Server(('127.0.0.2', 0), console.Handler)
        server.control, server.gpus = self.controller, []
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        origin = f'http://127.0.0.2:{server.server_port}'
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def request(path, headers=None, data=None):
            req = urllib.request.Request(origin + path, headers=headers or {},
                data=json.dumps(data).encode() if data is not None else None)
            try:
                with opener.open(req, timeout=2) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as error:
                with error:
                    return error.code, error.read()
        try:
            code, body = request('/api/launcher/info')
            self.assertEqual(code, 200)
            info = json.loads(body)
            self.assertEqual(info['listen_host'], '127.0.0.2')
            self.assertEqual(request('/monitor/')[0], 200)
            headers = {'Content-Type': 'application/json', 'Origin': origin, 'X-KVMem-Token': info['token']}
            self.assertEqual(request('/api/launcher/save', headers, self.config)[0], 200)
            for bad in (dict(headers, Origin='http://attacker.invalid'), dict(headers, Host='attacker.invalid'),
                        dict(headers, Host=f'192.0.2.7:{server.server_port}'),
                        dict(headers, **{'X-KVMem-Token': 'wrong'})):
                self.assertEqual(request('/api/launcher/save', bad, self.config)[0], 403)
            self.assertTrue(console.matching_console(server.server_port, console.ROOT, self.tmp.name, host='127.0.0.2'))
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_port_retry_uses_new_port_for_readiness_and_browser(self):
        server = MagicMock(server_port=18197)
        server.serve_forever.side_effect = KeyboardInterrupt
        with patch.object(console.sys, 'argv', ['local-console.py', '--state-dir', self.tmp.name,
                          '--open-browser', '--prompt-port']), \
             patch.object(console, 'Server', side_effect=[OSError('occupied'), OSError('occupied'), server]) as factory, \
             patch.object(console, 'matching_console', return_value=False), \
             patch.object(console, 'choose_console_port', side_effect=[18198, 18197]) as prompt, \
             patch.object(console, 'gpu_inventory', return_value=[]), \
             patch.object(console.threading, 'Thread') as thread:
            console.main()
        self.assertEqual([call.args[0] for call in factory.call_args_list],
                         [('127.0.0.1', 18199), ('127.0.0.1', 18198), ('127.0.0.1', 18197)])
        self.assertEqual([call.args for call in prompt.call_args_list], [(18199, 'zh-CN'), (18198, 'zh-CN')])
        self.assertEqual(server.control.port, 18197)
        thread.assert_called_once_with(target=console.open_console_browser,
                                       args=('http://127.0.0.1:18197/monitor/?lang=zh-CN',), daemon=True)
        server.server_close.assert_called_once()

    def test_english_port_prompt_and_startup_instructions(self):
        with patch('builtins.input', side_effect=['text', '0', '65536', '18199', '18198']) as prompt, \
             patch('builtins.print') as output:
            self.assertEqual(console.choose_console_port(18199, 'en'), 18198)
        messages = '\n'.join(call.args[0] for call in output.call_args_list)
        self.assertIn('Default port 18199 is unavailable', messages)
        self.assertIn('Port must be an integer from 1 to 65535.', messages)
        self.assertIn('Choose a port other than 18199.', messages)
        self.assertTrue(messages.isascii())
        self.assertTrue(all(call.args[0].isascii() for call in prompt.call_args_list))
        for value in ('', 'q', EOFError(), KeyboardInterrupt()):
            options = {'side_effect': value} if isinstance(value, BaseException) else {'return_value': value}
            with self.subTest(value=repr(value)), patch('builtins.input', **options), patch('builtins.print') as output:
                self.assertIsNone(console.choose_console_port(18199, 'en'))
                self.assertIn('Startup cancelled.', output.call_args_list[-1].args[0])
        server = MagicMock(server_port=18198)
        server.serve_forever.side_effect = KeyboardInterrupt
        with patch.object(console.sys, 'argv', ['local-console.py', '--state-dir', self.tmp.name,
                          '--open-browser', '--prompt-port', '--language', 'en']), \
             patch.object(console, 'Server', side_effect=[OSError('occupied'), server]), \
             patch.object(console, 'matching_console', return_value=False), \
             patch.object(console, 'choose_console_port', return_value=18198) as prompt, \
             patch.object(console, 'gpu_inventory', return_value=[]), \
             patch.object(console.threading, 'Thread') as thread, patch('builtins.print') as output:
            console.main()
        prompt.assert_called_once_with(18199, 'en')
        thread.assert_called_once_with(target=console.open_console_browser,
                                       args=('http://127.0.0.1:18198/monitor/?lang=en',), daemon=True)
        messages = '\n'.join(call.args[0] for call in output.call_args_list)
        for expected in ('How to stop:', 'Ctrl+C', 'Stop service', 'Closing only the browser', 'Backends started separately'):
            self.assertIn(expected, messages)
        self.assertTrue(messages.isascii())
        server.server_close.assert_called_once()

    def test_english_entry_reuses_running_console_with_english_browser_hint(self):
        with patch.object(console.sys, 'argv', ['local-console.py', '--state-dir', self.tmp.name,
                          '--open-browser', '--language', 'en']), \
             patch.object(console, 'Server', side_effect=OSError('occupied')), \
             patch.object(console, 'matching_console', return_value=True), \
             patch.object(console, 'open_console_browser') as browser, \
             patch.object(console, 'gpu_inventory') as inventory:
            console.main()
        browser.assert_called_once_with('http://127.0.0.1:18199/monitor/?lang=en')
        inventory.assert_not_called()

    def test_port_prompt_cancel_does_not_start_server_or_browser(self):
        with patch.object(console.sys, 'argv', ['local-console.py', '--state-dir', self.tmp.name, '--prompt-port']), \
             patch.object(console, 'Server', side_effect=OSError('occupied')), \
             patch.object(console, 'matching_console', return_value=False), \
             patch.object(console, 'choose_console_port', return_value=None), \
             patch.object(console, 'gpu_inventory') as inventory, \
             patch.object(console, 'open_console_browser') as browser:
            console.main()
        inventory.assert_not_called()
        browser.assert_not_called()

    def test_preview_contract_rejects_unsupported_polystrata_arch_exl3_and_companions(self):
        from test_model_health import gguf
        from launcher.worker import require_launch_features
        root = Path(self.tmp.name)
        glim = root / 'glimmer.gguf'
        gguf(glim, meta={'general.architecture': 'muse-glimmer'})
        exl3 = root / 'q4-exl3.gguf'
        gguf(exl3, meta={'general.architecture': 'qwen4exp'}, kind=152, columns=16, payload=b'\0' * 7)
        dflash = root / 'dflash.gguf'
        gguf(dflash, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656})
        mmproj = root / 'mmproj.gguf'
        gguf(mmproj, meta={'general.architecture': 'clip', 'general.type': 'mmproj'})
        mtp_only = root / 'mtp-q4.gguf'
        gguf(mtp_only, meta={'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 41, 'qwen4exp.nextn_predict_layers': 1},
             tensors=('token_embd.weight', 'blk.40.nextn.eh_proj.weight'))
        poly_caps = {'model_architectures': ['qwen35moe', 'gemma4', 'inkling2_loop', 'qwen4exp']}

        with self.assertRaisesRegex(ValueError, 'muse-glimmer'):
            require_launch_features(poly_caps, {'Backend': 'polystrata', 'Model': str(glim)})
        with self.assertRaisesRegex(ValueError, 'EXL3'):
            require_launch_features(poly_caps, {'Backend': 'polystrata', 'Model': str(exl3)})
        for backend in ('llamacpp', 'polystrata'):
            for path, pattern in ((dflash, 'draft'), (mmproj, 'mmproj|projector'), (mtp_only, 'MTP')):
                with self.subTest(backend=backend, file=path.name), self.assertRaisesRegex(ValueError, pattern):
                    require_launch_features(poly_caps, {'Backend': backend, 'Model': str(path)})

        # llamacpp MTP parity between /preview (require_launch_features) and /inspect-model
        q35_no_mtp = root / 'q35-no-mtp.gguf'
        gguf(q35_no_mtp, meta={'general.architecture': 'qwen35moe', 'qwen35moe.block_count': 41, 'qwen35moe.embedding_length': 2048},
             tensors=('blk.0.attn_q.weight',))
        q35_with_mtp = root / 'q35-with-mtp.gguf'
        gguf(q35_with_mtp, meta={'general.architecture': 'qwen35moe', 'qwen35moe.block_count': 41,
                                 'qwen35moe.embedding_length': 2048, 'qwen35moe.nextn_predict_layers': 1},
             tensors=('blk.0.attn_q.weight', 'blk.40.nextn.eh_proj.weight'))
        mtp_no_nextn = root / 'mtp-bad-nonextn.gguf'
        gguf(mtp_no_nextn, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048},
             tensors=('blk.0.attn_q.weight',))
        mtp_bad_dim = root / 'mtp-bad-dim.gguf'
        gguf(mtp_bad_dim, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 4096,
                                'qwen35moe.nextn_predict_layers': 1},
             tensors=('token_embd.weight', 'blk.40.nextn.eh_proj.weight'))
        mtp_good = root / 'mtp-good.gguf'
        gguf(mtp_good, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048,
                             'qwen35moe.nextn_predict_layers': 1},
             tensors=('token_embd.weight', 'blk.40.nextn.eh_proj.weight'))
        q4_main = root / 'q4-main.gguf'
        gguf(q4_main, meta={'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 41, 'qwen4exp.embedding_length': 2048},
             tensors=('blk.0.attn_q.weight',))
        q4_pre = root / 'q4-pre.gguf'
        gguf(q4_pre, meta={'general.architecture': 'qwen35moe', 'tokenizer.ggml.pre': 'qwen4',
                           'qwen35moe.block_count': 41, 'qwen35moe.embedding_length': 2048},
             tensors=('blk.0.attn_q.weight',))

        # llamacpp rejects qwen4exp / tokenizer.ggml.pre=qwen4 unless worker declares qwen4exp support
        with self.assertRaisesRegex(ValueError, 'PolyStrata'):
            require_launch_features({}, {'Backend': 'llamacpp', 'Model': str(q4_main)})
        with self.assertRaisesRegex(ValueError, 'PolyStrata'):
            require_launch_features({}, {'Backend': 'llamacpp', 'Model': str(q4_pre)})
        q4_caps = {'model_architectures': ['qwen4exp']}
        q4_params = {'Backend': 'llamacpp', 'Model': str(q4_main)}
        require_launch_features(q4_caps, q4_params)
        for mode in ('mtp', 'dflash2'):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'Disable speculative'):
                require_launch_features(q4_caps, dict(q4_params, SpeculativeMode=mode))

        with self.assertRaisesRegex(ValueError, 'embedded MTP'):
            require_launch_features({}, {'Backend': 'llamacpp', 'Model': str(q35_no_mtp), 'SpeculativeMode': 'mtp'})
        with self.assertRaisesRegex(ValueError, 'nextn'):
            require_launch_features({}, {'Backend': 'llamacpp', 'Model': str(q35_no_mtp), 'SpeculativeMode': 'mtp',
                                         'DraftModel': str(mtp_no_nextn)})
        with self.assertRaisesRegex(ValueError, 'embedding_length'):
            require_launch_features({}, {'Backend': 'llamacpp', 'Model': str(q35_no_mtp), 'SpeculativeMode': 'mtp',
                                         'DraftModel': str(mtp_bad_dim)})
        with self.assertRaisesRegex(ValueError, 'DFlash2'):
            require_launch_features({}, {'Backend': 'llamacpp', 'Model': str(glim), 'SpeculativeMode': 'dflash2'})
        require_launch_features({}, {'Backend': 'llamacpp', 'Model': str(q35_with_mtp), 'SpeculativeMode': 'mtp'})
        require_launch_features({}, {'Backend': 'llamacpp', 'Model': str(q35_no_mtp), 'SpeculativeMode': 'mtp',
                                     'DraftModel': str(mtp_good)})

    def test_dual_backend_llamacpp_polystrata_without_ninfer_and_hip_resets(self):
        root = Path(self.tmp.name)
        for layout in ('polystrata', 'runtime'):
            with self.subTest(layout=layout):
                pkg = root / f'dual-amd-{layout}'
                llama_worker = pkg / f'workers/llamacpp/llama-kvmem-server{EXE}'
                poly_worker = pkg / f'workers/polystrata/strata-poly{EXE}'
                llama_worker.parent.mkdir(parents=True); llama_worker.touch()
                poly_worker.parent.mkdir(parents=True); poly_worker.touch()
                rocm_base = pkg / ('workers/polystrata/rocm' if layout == 'polystrata' else 'runtime/rocm')
                if os.name == 'nt':
                    (rocm_base / 'bin').mkdir(parents=True)
                    (rocm_base / 'bin/amdhip64_7.dll').touch()
                else:
                    (rocm_base / 'lib').mkdir(parents=True)
                    (rocm_base / 'lib/libamdhip64.so').touch()
                (pkg / 'BUILD-INFO.json').write_text(json.dumps({
                    'schema_version': 1, 'version': '0.21.0', 'backend': 'multi',
                    'gpu_backend': 'hip', 'supported_backends': ['llamacpp', 'polystrata'],
                }), encoding='utf-8')
                (pkg / 'console-build.json').write_text(json.dumps({
                    'schema_version': 1, 'version': '0.21.0', 'launch_contract_version': 3,
                    'supported_backends': ['llamacpp', 'polystrata'],
                }), encoding='utf-8')
                (pkg / 'scripts/windows').mkdir(parents=True)
                shutil.copyfile(console.ROOT / 'scripts/windows/start-backend.ps1',
                                pkg / 'scripts/windows/start-backend.ps1')
                shutil.copyfile(console.ROOT / 'scripts/launcher-capabilities.json',
                                pkg / 'scripts/launcher-capabilities.json')
                shutil.copyfile(console.ROOT / 'scripts/speculative-capabilities.json',
                                pkg / 'scripts/speculative-capabilities.json')
                state = root / f'state-dual-{layout}'; state.mkdir()
                with patch.object(console, 'ROOT', pkg):
                    ctrl = console.Controller(pkg, state, 18196, prefer_bundled_worker=True)
                    self.assertEqual(ctrl.backends, ['llamacpp', 'polystrata'])
                    draft = ctrl.draft()['parameters']
                    self.assertEqual(draft['Backend'], 'llamacpp')
                    self.assertNotIn('ninfer', ctrl.backends)
                    workers = ctrl.worker_defaults()
                    self.assertTrue(workers['llamacpp']['available'])
                    self.assertEqual(workers['llamacpp']['path'], str(llama_worker))
                    self.assertTrue(workers['polystrata']['available'])
                    self.assertEqual(workers['polystrata']['path'], str(poly_worker))
                    resets = ctrl.bundled_runtime_resets()
                    self.assertIn('RocmPath', resets['llamacpp'])
                    self.assertIn('RocmPath', resets['polystrata'])
                    fake_cap = dict(schema_version=1, backend='llamacpp', path=str(llama_worker),
                                    executable_sha256='a' * 64, query_scoring_revision=2,
                                    independent_graph_lrfu=True, signed_lrfu_hits=True)
                    with patch.object(ctrl, 'worker_capabilities', return_value=fake_cap):
                        selected = ctrl.selected_worker_capabilities({
                            'schema_version': 1,
                            'parameters': {'Backend': 'llamacpp', 'RecallStrategy': 'legacy'},
                        })
                    self.assertEqual(selected['worker']['gpu_backend'], 'hip')

    @unittest.skipUnless(os.name == 'nt', 'Windows PowerShell launcher test')
    def test_llamacpp_hip_shared_rocm_dry_run_and_vendor_guards(self):
        import subprocess
        root = Path(self.tmp.name)
        ps = str(Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe')
        model = root / 'exl3-model.gguf'; model.touch()
        for layout in ('polystrata', 'runtime'):
            with self.subTest(layout=layout):
                pkg = root / f'llama-hip-{layout}'
                worker = pkg / 'workers/llamacpp/llama-kvmem-server.exe'
                worker.parent.mkdir(parents=True); worker.touch()
                rocm_dir = pkg / ('workers/polystrata/rocm' if layout == 'polystrata' else 'runtime/rocm')
                (rocm_dir / 'bin').mkdir(parents=True)
                (rocm_dir / 'bin/amdhip64_7.dll').touch()
                # HIP llamacpp worker rejects NVIDIA UUID.
                bad = subprocess.run([
                    ps, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                    '-File', str(Path(__file__).resolve().parents[1] / 'scripts/windows/start-backend.ps1'),
                    '-Backend', 'llamacpp', '-DryRun', '-Worker', str(worker),
                    '-Model', str(model), '-Gpu', 'GPU-12345678',
                ], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
                   creationflags=subprocess.CREATE_NO_WINDOW)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn('AMD HIP build', (bad.stdout or '') + (bad.stderr or ''))
                # HIP ordinal succeeds with --device ROCm0 and shared ROCm PATH.
                ok = subprocess.run([
                    ps, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                    '-File', str(Path(__file__).resolve().parents[1] / 'scripts/windows/start-backend.ps1'),
                    '-Backend', 'llamacpp', '-DryRun', '-Worker', str(worker),
                    '-Model', str(model), '-Gpu', '0',
                ], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
                   creationflags=subprocess.CREATE_NO_WINDOW)
                self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
                plan = json.loads(ok.stdout[ok.stdout.find('{'):])
                self.assertEqual(plan['gpu_backend'], 'hip')
                self.assertEqual(plan['argv'][plan['argv'].index('--device') + 1], 'ROCm0')
                self.assertEqual(plan['environment']['HIP_VISIBLE_DEVICES'], '0')
                self.assertNotIn('CUDA_VISIBLE_DEVICES', plan['environment'])
                self.assertEqual(plan['environment']['ROCM_PATH'], str(rocm_dir.resolve()))
                self.assertEqual(plan['environment']['HIP_PATH'], str(rocm_dir.resolve()))
                self.assertTrue(plan['environment']['PATH'].startswith(str((rocm_dir / 'bin').resolve())))
        # NVIDIA unified package (cublas64_*.dll deduplicated into runtime/cuda, empty workers/llamacpp/)
        # must be recognized as CUDA and reject AMD HIP UUID and bare ordinal -Gpu 0.
        nv_pkg = root / 'nv-unified-llama'
        nv_worker = nv_pkg / 'workers/llamacpp/llama-kvmem-server.exe'
        nv_worker.parent.mkdir(parents=True); nv_worker.touch()
        (nv_pkg / 'runtime/cuda').mkdir(parents=True)
        (nv_pkg / 'runtime/cuda/cublas64_12.dll').touch()
        for bad_gpu in ('0', 'GPU-0123456789abcdef0123456789abcdef'):
            with self.subTest(bad_gpu=bad_gpu):
                rej = subprocess.run([
                    ps, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                    '-File', str(Path(__file__).resolve().parents[1] / 'scripts/windows/start-backend.ps1'),
                    '-Backend', 'llamacpp', '-DryRun', '-Worker', str(nv_worker),
                    '-Model', str(model), '-Gpu', bad_gpu,
                ], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
                   creationflags=subprocess.CREATE_NO_WINDOW)
                self.assertNotEqual(rej.returncode, 0)
                self.assertIn('NVIDIA CUDA build', (rej.stdout or '') + (rej.stderr or ''))
        nv_ok = subprocess.run([
            ps, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
            '-File', str(Path(__file__).resolve().parents[1] / 'scripts/windows/start-backend.ps1'),
            '-Backend', 'llamacpp', '-DryRun', '-Worker', str(nv_worker),
            '-Model', str(model), '-Gpu', 'GPU-00000000-0000-0000-0000-000000000001',
        ], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
           creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(nv_ok.returncode, 0, (nv_ok.stdout or '') + (nv_ok.stderr or ''))
        nv_plan = json.loads(nv_ok.stdout[nv_ok.stdout.find('{'):])
        self.assertEqual(nv_plan['gpu_backend'], 'cuda')
        self.assertNotIn('--device', nv_plan['argv'])
        self.assertEqual(nv_plan['environment']['CUDA_VISIBLE_DEVICES'], 'GPU-00000000-0000-0000-0000-000000000001')

    def test_llamacpp_hip_monitor_enriches_props_and_snapshot(self):
        class StubResp:
            def __init__(self, payload):
                self.status = 200
                self._data = json.dumps(payload).encode('utf-8')
            def read(self, _limit=-1): return self._data
            def __enter__(self): return self
            def __exit__(self, *args): return False

        monitor_dev = [{'rank': 0, 'hip_ordinal': 0, 'uuid': 'GPU-0123456789abcdef0123456789abcdef', 'name': 'AMD Radeon RX 9070 XT'}]
        hw_snap = {'gpus': [{'uuid': 'GPU-0123456789abcdef0123456789abcdef', 'name': 'AMD Radeon RX 9070 XT', 'utilization_pct': 42}],
                   'gpu_status': 'ok', 'gpu_sampled_at_ms': 123456}
        state = {
            'state': 'ready', 'url': 'http://127.0.0.1:18299', 'instance': 7,
            'active_config': {'parameters': {'Backend': 'llamacpp'}},
            'monitor_devices': monitor_dev,
        }
        server = console.Server(('127.0.0.1', 0), console.Handler)
        ctrl = MagicMock()
        ctrl.status.return_value = state
        ctrl.monitor_authorization.return_value = None
        server.control = ctrl
        server.hardware = MagicMock()
        server.hardware.snapshot.return_value = hw_snap
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            origin = f'http://127.0.0.1:{server.server_port}'
            def fake_urlopen(req, timeout=5):
                if req.full_url.endswith('/props'):
                    return StubResp({'execution': {'mode': 'single', 'monitor_devices': [{'rank': 0, 'backend': 'ROCm'}]}})
                return StubResp({'hardware': {'gpus': []}})
            with patch.object(console.urllib.request, 'urlopen', side_effect=fake_urlopen):
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(origin + '/props', timeout=5) as r:
                    props = json.loads(r.read())
                self.assertEqual(props['execution']['monitor_devices'][0]['uuid'], monitor_dev[0]['uuid'])
                self.assertEqual(props['execution']['monitor_devices'][0]['hip_ordinal'], 0)
                self.assertEqual(props['execution']['monitor_devices'][0]['backend'], 'ROCm')
                with opener.open(origin + '/api/monitor/snapshot', timeout=5) as r:
                    snap = json.loads(r.read())
                self.assertEqual(snap['hardware']['gpus'], hw_snap['gpus'])
                self.assertEqual(snap['hardware']['gpu_status'], 'ok')
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_worker_is_hip_capabilities_and_platform_override(self):
        root = Path(self.tmp.name)
        wdir = root / 'workers/llamacpp'; wdir.mkdir(parents=True)
        worker = wdir / 'llama-kvmem-server.exe'; worker.touch()
        self.assertTrue(self.controller._worker_is_hip('polystrata', str(worker), {'RocmPath': '/opt/rocm'}, platform='linux'))
        self.assertTrue(self.controller._worker_is_hip('llamacpp', str(worker), {'RocmPath': '/opt/rocm'}, platform='linux'))
        self.assertFalse(self.controller._worker_is_hip('llamacpp', str(worker), {}, platform='linux'))
        self.assertTrue(self.controller._worker_is_hip('polystrata', str(worker), {}, {'gpu_backend': 'hip'}))
        self.assertFalse(self.controller._worker_is_hip('polystrata', str(worker), {}, {'gpu_backend': 'cuda'}))

    def test_dual_gpu_hip_monitor_override_and_linux_cuda_guard(self):
        import copy
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        upstream_snap = {'hardware': {'gpus': [{'name': 'NVIDIA RTX 3080 Ti', 'vendor': 'nvidia', 'uuid': 'GPU-nv'}]}}

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_GET(self):
                if self.path == '/props':
                    body = json.dumps({'execution': {}}).encode('utf-8')
                elif self.path == '/api/monitor/snapshot':
                    body = json.dumps(upstream_snap).encode('utf-8')
                else:
                    body = b'{}'
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = ThreadingHTTPServer(('127.0.0.1', 0), MockUpstream)
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()
        self.addCleanup(lambda: (upstream.shutdown(), upstream.server_close(), up_thread.join()))

        amd_gpu = {'name': 'AMD Radeon RX 9070 XT', 'vendor': 'amd', 'hip_ordinal': 0,
                   'uuid': 'GPU-' + '3' * 32, 'pci_bus_id': '0000:24:00.0',
                   'total_bytes': 16 * 1024**3, 'used_bytes': 4 * 1024**3, 'utilization_percent': 42.0}
        state = {
            'url': f'http://127.0.0.1:{upstream.server_port}',
            'instance': 'inst-dual',
            'active_config': {'parameters': {'Backend': 'llamacpp', 'Gpu': '0'}},
            'worker': {'gpu_backend': 'hip'},
            'monitor_devices': [],
        }
        server = console.Server(('127.0.0.1', 0), console.Handler)
        server.control = SimpleNamespace(
            port=server.server_port, token='tok',
            status=lambda probe_health=False: copy.deepcopy(state),
            monitor_authorization=lambda: None,
        )
        server.hardware = SimpleNamespace(
            snapshot=lambda: {'gpus': [amd_gpu], 'gpu_status': 'ready', 'gpu_sampled_at_ms': 1234567890}
        )
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), srv_thread.join()))
        origin = f'http://127.0.0.1:{server.server_port}'
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        # 1. Ordinal -Gpu 0 HIP launch without monitor_devices populates execution.monitor_devices from AMD hardware
        with opener.open(origin + '/props', timeout=5) as resp:
            props = json.load(resp)
        self.assertEqual(props['execution']['monitor_devices'][0]['pci_bus_id'], '0000:24:00.0')

        # 2. Dual-GPU host: llamacpp HIP overrides NVML-only NVIDIA gpus with AMD console telemetry
        with opener.open(origin + '/api/monitor/snapshot', timeout=5) as resp:
            snap_hip = json.load(resp)
        self.assertEqual(snap_hip['hardware']['gpus'], [amd_gpu])

        # 3. Linux CUDA PolyStrata with monitor_devices populated must NOT overwrite NVIDIA NVML telemetry
        state['active_config']['parameters']['Backend'] = 'polystrata'
        state['worker'] = {'gpu_backend': 'cuda'}
        state['monitor_devices'] = [{'rank': 0, 'uuid': 'GPU-nv'}]
        with opener.open(origin + '/api/monitor/snapshot', timeout=5) as resp:
            snap_cuda = json.load(resp)
        self.assertEqual(snap_cuda['hardware']['gpus'], upstream_snap['hardware']['gpus'])

    def test_polystrata_legacy_switch_bool_serialization_and_query_peak(self):
        from launcher.recall import query_peak_percent
        self.assertEqual(query_peak_percent({
            'Backend': 'polystrata', 'RecallStrategy': 'legacy',
            'Lrfu': {'IsPresent': False}, 'QueryPeakPercent': 50,
        }), 50)
        with self.assertRaises(ValueError):
            query_peak_percent({
                'Backend': 'polystrata', 'RecallStrategy': 'legacy',
                'Lrfu': {'IsPresent': True}, 'QueryPeakPercent': 50,
            })
        if os.name == 'nt':
            root = Path(self.tmp.name) / 'poly_legacy_plan'
            serve = root / 'backends/polystrata/terminal/serve'
            serve.mkdir(parents=True)
            (serve / 'server.py').touch()
            (serve / 'kvmem.py').touch()
            worker = root / 'strata-poly.exe'; worker.touch()
            model = root / 'model.gguf'; model.touch()
            tok = root / 'tok'; tok.mkdir()
            for tf in ('vocab.json', 'merges.txt', 'tokenizer.json', 'token_type.json', 'chat_template.jinja'):
                (tok / tf).write_text('{}', encoding='utf-8')
            with patch.object(self.controller, 'worker_capabilities', return_value={
                'backend': 'polystrata', 'block_tokens': {'default': 32, 'supported': [32, 64]},
                'model_architectures': ['qwen4exp'], 'query_scoring_revision': 2,
                'independent_graph_lrfu': True, 'signed_lrfu_hits': True,
            }):
                plan = self.controller.plan({'schema_version': 1, 'parameters': {
                    'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker),
                    'PolystrataSource': str(root / 'backends/polystrata'), 'Tokenizer': str(tok),
                    'Gpu': 'GPU-00000000-0000-0000-0000-000000000001',
                    'RecallStrategy': 'legacy', 'Lrfu': False, 'QueryPeakPercent': 50,
                    'SpeculativeMode': 'none', 'KvType': 'q8_0',
                }})
            self.assertIs(plan['effective_parameters']['Lrfu'], False)
            self.assertEqual(plan['resolved_scoring']['query_peak_percent'], 50)

    def test_build_info_multi_backend_filters_installed_backends_without_console_build(self):
        root = Path(self.tmp.name)
        pkg = root / 'pkg-multi-build-info'
        (pkg / 'scripts/windows').mkdir(parents=True)
        shutil.copyfile(console.ROOT / 'scripts/windows/start-backend.ps1', pkg / 'scripts/windows/start-backend.ps1')
        shutil.copyfile(console.ROOT / 'scripts/launcher-capabilities.json', pkg / 'scripts/launcher-capabilities.json')
        shutil.copyfile(console.ROOT / 'scripts/speculative-capabilities.json', pkg / 'scripts/speculative-capabilities.json')
        (pkg / 'BUILD-INFO.json').write_text(json.dumps({
            'backend': 'multi',
            'supported_backends': ['llamacpp', 'polystrata'],
        }), encoding='utf-8')
        state = root / 'state-multi-build-info'; state.mkdir()
        ctrl = console.Controller(pkg, state, 18195)
        self.assertEqual(ctrl.backends, ['llamacpp', 'polystrata'])
        self.assertEqual(ctrl.draft()['parameters']['Backend'], 'llamacpp')

    def test_inspect_model_layerwise_guardrails_and_hip_uuids(self):
        from test_model_health import gguf
        root = Path(self.tmp.name)
        qwen4 = root / 'qwen4.gguf'
        gguf(qwen4, meta={'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 41, 'qwen4exp.embedding_length': 2048})
        gemma4 = root / 'gemma4.gguf'
        gguf(gemma4, meta={'general.architecture': 'gemma4', 'gemma4.block_count': 1, 'gemma4.embedding_length': 2048})
        worker = root / 'strata-poly'
        worker.write_bytes(b'worker')
        llama_worker = root / 'llama-kvmem-server'
        llama_worker.write_bytes(b'worker')
        poly_lw_caps = {
            'recall_strategy_revision': 1,
            'model_architectures': ['qwen4exp', 'gemma4'],
            'model_kv_formats': {'qwen4exp': ['f16', 'q8_0'], 'gemma4': ['f16', 'int8']},
            'recall_strategies': {'layerwise': {
                'available': True, 'current_layer_q': True, 'query_replay': False,
                'position_policy': 'original', 'model_architectures': ['qwen4exp'],
            }},
        }
        # 1. Compatible CUDA PolyStrata + Qwen4 passes.
        req_ok = {'schema_version': 1, 'parameters': {
            'Backend': 'polystrata', 'Worker': str(worker), 'Model': str(qwen4),
            'RecallStrategy': 'layerwise', 'Gpu': 'GPU-00000000-0000-0000-0000-000000000001',
        }}
        with patch.object(self.controller, 'worker_capabilities', return_value=poly_lw_caps):
            rep_ok = self.controller.inspect_model(req_ok)
        self.assertTrue(rep_ok['can_start'])
        self.assertEqual(rep_ok['status'], 'ready')
        # 2. Non-Qwen4 model under Layerwise fails with layerwise_model_arch_unsupported + use_legacy_recall.
        req_arch = {'schema_version': 1, 'parameters': {
            'Backend': 'polystrata', 'Worker': str(worker), 'Model': str(gemma4),
            'RecallStrategy': 'layerwise', 'Gpu': 'GPU-00000000-0000-0000-0000-000000000001',
        }}
        with patch.object(self.controller, 'worker_capabilities', return_value=poly_lw_caps):
            rep_arch = self.controller.inspect_model(req_arch)
        err_arch = {c['code']: c for c in rep_arch['checks'] if c.get('status') == 'error'}
        self.assertFalse(rep_arch['can_start'])
        self.assertIn('layerwise_model_arch_unsupported', err_arch)
        self.assertEqual(err_arch['layerwise_model_arch_unsupported'].get('fix'), 'use_legacy_recall')
        # 3. PolyStrata worker without layerwise support fails with layerwise_worker_unsupported.
        with patch.object(self.controller, 'worker_capabilities', return_value={'model_architectures': ['qwen4exp']}):
            rep_unsup = self.controller.inspect_model(req_ok)
        err_unsup = {c['code']: c for c in rep_unsup['checks'] if c.get('status') == 'error'}
        self.assertFalse(rep_unsup['can_start'])
        self.assertIn('layerwise_worker_unsupported', err_unsup)
        self.assertEqual(err_unsup['layerwise_worker_unsupported'].get('fix'), 'use_legacy_recall')
        # 4. Both Linux 16-hex and Windows 32-hex HIP UUIDs block Layerwise (probed and unprobed).
        for hip_uuid in ('GPU-0123456789abcdef', 'GPU-30303030303033363030303030303030'):
            req_hip = {'schema_version': 1, 'parameters': {
                'Backend': 'polystrata', 'Worker': str(worker), 'Model': str(qwen4),
                'RecallStrategy': 'layerwise', 'Gpu': hip_uuid,
            }}
            with patch.object(self.controller, 'worker_capabilities', return_value=poly_lw_caps):
                rep_probed = self.controller.inspect_model(req_hip)
            err_probed = {c['code']: c for c in rep_probed['checks'] if c.get('status') == 'error'}
            self.assertFalse(rep_probed['can_start'])
            self.assertIn('layerwise_cuda_only', err_probed)
            self.assertEqual(err_probed['layerwise_cuda_only'].get('fix'), 'use_legacy_recall')
            with patch.object(self.controller, 'worker_capabilities', side_effect=OSError('no probe')):
                rep_unprobed = self.controller.inspect_model(req_hip)
            err_unprobed = {c['code']: c for c in rep_unprobed['checks'] if c.get('status') == 'error'}
            self.assertFalse(rep_unprobed['can_start'])
            self.assertIn('layerwise_cuda_only', err_unprobed)
            self.assertEqual(err_unprobed['layerwise_cuda_only'].get('fix'), 'use_legacy_recall')
        # 5. llama.cpp worker lacking layerwise fails with layerwise_worker_unsupported + use_legacy_recall.
        req_llama = {'schema_version': 1, 'parameters': {
            'Backend': 'llamacpp', 'Worker': str(llama_worker), 'Model': str(qwen4),
            'RecallStrategy': 'layerwise',
        }}
        with patch.object(self.controller, 'worker_capabilities', return_value={'executable_sha256': 'a' * 64}):
            rep_llama = self.controller.inspect_model(req_llama)
        err_llama = {c['code']: c for c in rep_llama['checks'] if c.get('status') == 'error'}
        self.assertFalse(rep_llama['can_start'])
        self.assertIn('layerwise_worker_unsupported', err_llama)
        self.assertEqual(err_llama['layerwise_worker_unsupported'].get('fix'), 'use_legacy_recall')
        # 6. llama.cpp probing Qwen4 under legacy recall relaxes llama_qwen4_unsupported without emitting layerwise_worker_unsupported.
        req_llama_legacy = {'schema_version': 1, 'parameters': {
            'Backend': 'llamacpp', 'Worker': str(llama_worker), 'Model': str(qwen4),
            'RecallStrategy': 'legacy',
        }}
        with patch.object(self.controller, 'worker_capabilities', return_value={'model_architectures': ['qwen4exp']}):
            rep_llama_legacy = self.controller.inspect_model(req_llama_legacy)
        err_llama_legacy = {c['code']: c for c in rep_llama_legacy['checks'] if c.get('status') == 'error'}
        self.assertTrue(rep_llama_legacy['can_start'])
        self.assertNotIn('layerwise_worker_unsupported', err_llama_legacy)
        self.assertNotIn('llama_qwen4_unsupported', err_llama_legacy)


class ConsoleAssetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copytree(console.ROOT / 'ui/monitor', self.root / 'ui/monitor')
        self.chat = self.root / 'ui/dist'
        self.chat.mkdir()
        self.expected = {
            '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
            '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
            '.ico': 'image/x-icon', '.woff': 'font/woff', '.woff2': 'font/woff2',
        }
        for extension in self.expected:
            (self.chat / ('index' + extension)).write_bytes(b'fixture')
        (self.chat / 'private.py').write_bytes(b'private')
        (self.root / 'ui/private.js').write_bytes(b'private')
        root_patch = patch.object(console, 'ROOT', self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.server = console.Server(('127.0.0.1', 0), console.Handler)
        self.server.control = SimpleNamespace(backend_root=self.root)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.origin = f'http://127.0.0.1:{self.server.server_port}'

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def assert_asset(self, route, content_type, expected_body):
        with urllib.request.urlopen(self.origin + route, timeout=5) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get_content_type(), content_type)
            self.assertEqual(response.headers['X-Content-Type-Options'], 'nosniff')
            self.assertEqual(response.read(), expected_body)

    def test_monitor_assets_ignore_host_mime_configuration(self):
        # Simulates the value returned after Windows registry MIME overrides.
        with patch.object(mimetypes, 'guess_type', return_value=('text/plain', None)):
            for asset in (self.root / 'ui/monitor').iterdir():
                if not asset.is_file():
                    continue
                expected = {**self.expected, '.txt': 'text/plain'}[asset.suffix]
                with self.subTest(asset=asset.name):
                    self.assert_asset('/monitor/' + asset.name, expected, asset.read_bytes())
            for route in ('/monitor/', '/chat/'):
                self.assert_asset(route, 'text/html', (self.root / 'ui/monitor/index.html').read_bytes())

    def test_chat_assets_ignore_host_mime_configuration_in_all_locations(self):
        with patch.object(mimetypes, 'guess_type', return_value=('text/plain', None)):
            for directory in (self.chat, self.root / 'workers/share/kvmem/ui',
                              self.root / 'build/share/kvmem/ui'):
                if directory != self.chat:
                    directory.parent.mkdir(parents=True, exist_ok=True)
                    self.chat.rename(directory)
                    self.chat = directory
                self.assert_asset('/chat/view/', 'text/html', b'fixture')
                for extension, expected in self.expected.items():
                    with self.subTest(directory=directory, extension=extension):
                        self.assert_asset('/chat/view/index' + extension, expected, b'fixture')

    def test_static_allowlists_and_traversal_protection_remain_enforced(self):
        for route in ('/monitor/../private.js', '/monitor/private.py',
                      '/chat/view/../private.js', '/chat/view/private.py'):
            with self.subTest(route=route):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(self.origin + route, timeout=5)
                self.assertEqual(error.exception.code, 404)
                error.exception.close()


if __name__ == '__main__':
    unittest.main()
