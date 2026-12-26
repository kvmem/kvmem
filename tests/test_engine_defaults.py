"""Native startup contracts for the engine-specific Web UI templates (no GPU)."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from test_windows_worker_args import WorkerArgsTests, SHELLS, ROOT

sys.path.insert(0, str(ROOT / 'scripts'))
from console_chat import context_payload


@unittest.skipUnless(sys.platform == 'win32' and SHELLS, 'Windows PowerShell launchers')
class EngineSettingsTests(unittest.TestCase):
    setUpClass = classmethod(WorkerArgsTests.setUpClass.__func__)
    setUp = WorkerArgsTests.setUp
    tearDown = WorkerArgsTests.tearDown
    run_launcher = WorkerArgsTests.run_launcher
    plan = WorkerArgsTests.plan
    def llama(self, shell, extra):
        model = self.folder / "model & ' spaces.gguf"
        model.touch()
        return subprocess.run([shell, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
            '-File', str(ROOT / 'scripts/windows/start-backend.ps1'), '-Backend', 'llamacpp',
            '-Worker', sys.executable, '-Model', str(model), '-Gpu', 'GPU-test', '-DryRun', *extra],
            capture_output=True, encoding='utf-8', errors='replace', timeout=45)

    def test_llama_thinking_vision_and_unlimited(self):
        projector = self.folder / "matching mmproj.gguf"
        projector.touch()
        for shell in SHELLS:
            for explicit in (False, True):
                with self.subTest(shell=shell, explicit=explicit):
                    extra = ['-Mmproj', str(projector)] if explicit else []
                    args = self.plan(self.llama(shell, ['-MaxTokens', '0', '-ThinkingMode', 'on',
                        '-ThinkingBudget', '16384', '-ReasoningEffort', 'xhigh', '-PreserveThinking',
                        '-Vision', '-VisionResidency', 'cpu', '-VisionTokens', '1024', *extra]))['argv']
                    for flag, value in {'-n':'-1', '--reasoning-budget':'16384', '--reasoning-effort':'xhigh',
                                        '--image-max-tokens':'1024', '--mmproj':str(projector)}.items():
                        self.assertEqual(args[args.index(flag)+1],value)
                    self.assertIn('--enable-thinking',args)
                    self.assertIn('--no-mmproj-offload',args)
                    self.assertEqual(json.loads(args[args.index('--chat-template-kwargs')+1]),{'preserve_thinking':True})
            args = self.plan(self.llama(shell,['-ThinkingBudget','0']))['argv']
            self.assertEqual(args[args.index('--reasoning-budget')+1],'-1')
            self.assertNotIn('--mmproj',args)
            other = self.folder / 'ambiguous-mmproj.gguf';other.touch()
            self.assertNotEqual(self.llama(shell,['-Vision']).returncode,0)
            other.unlink()
            for options in (['-ThinkingBudget','10','-WorkerArgs','--reasoning-budget','20'],
                            ['-MaxTokens','0','-WorkerArgs','-n','30'],
                            ['-Vision','-WorkerArgs','--mmproj',str(projector)]):
                self.assertNotEqual(self.llama(shell,options).returncode,0)

    def test_ninfer_unlimited_omits_only_default_output_cap(self):
        for shell in SHELLS:
            args = self.plan(self.run_launcher(shell,'start-backend.ps1',[
                '-MaxTokens','0','-ThinkingBudget','16384','-ReasoningEffort','xhigh','-PreserveThinking']))['argv']
            self.assertNotIn('--default-max-tokens',args)
            self.assertIn('--preserve-thinking',args)
            self.assertEqual(args[args.index('--default-thinking-budget')+1],'16384')
            limited = self.plan(self.run_launcher(shell,'start-backend.ps1',['-MaxTokens','123']))['argv']
            self.assertEqual(limited[limited.index('--default-max-tokens')+1],'123')

    def test_polystrata_vision_residency_mapping_and_guards(self):
        source = self.folder / 'poly-src'
        (source / 'serve').mkdir(parents=True)
        for name in ('server.py', 'kvmem.py'):
            (source / 'serve' / name).touch()
        tok = self.folder / 'poly-tok'
        tok.mkdir()
        for name in ('vocab.json', 'merges.txt', 'tokenizer.json', 'token_type.json', 'chat_template.jinja'):
            (tok / name).touch()
        poly_worker = self.folder / 'strata-poly.exe'
        poly_vision = self.folder / 'strata-vision.exe'
        poly_model = self.folder / 'poly-model.gguf'
        poly_mmproj = self.folder / 'poly-model-mmproj.gguf'
        poly_draft = self.folder / 'poly-mtp.gguf'
        for p in (poly_worker, poly_vision, poly_model, poly_mmproj, poly_draft):
            p.write_bytes(b'fixture')

        def run_poly(shell, extra, gpu='GPU-00000000-0000-0000-0000-000000000001'):
            return subprocess.run([shell, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                '-File', str(ROOT / 'scripts/windows/start-backend.ps1'), '-Backend', 'polystrata',
                '-PolystrataSource', str(source), '-Python', sys.executable,
                '-Worker', str(poly_worker), '-Model', str(poly_model), '-Tokenizer', str(tok),
                '-Gpu', gpu, '-DryRun', *extra],
                capture_output=True, encoding='utf-8', errors='replace', timeout=45)

        for shell in SHELLS:
            with self.subTest(shell=shell):
                ov = self.plan(run_poly(shell, ['-Vision', '-VisionResidency', 'overlay',
                                                '-VisionWorker', str(poly_vision), '-Mmproj', str(poly_mmproj)]))
                self.assertEqual(ov['argv'][ov['argv'].index('--vision-device') + 1], 'gpu')
                self.assertIn('--vision-elastic', ov['argv'])
                self.assertEqual(ov['effective_parameters']['VisionResidency'], 'overlay')

                res = self.plan(run_poly(shell, ['-Vision', '-VisionResidency', 'resident',
                                                 '-VisionWorker', str(poly_vision), '-Mmproj', str(poly_mmproj)]))
                self.assertEqual(res['argv'][res['argv'].index('--vision-device') + 1], 'gpu')
                self.assertNotIn('--vision-elastic', res['argv'])

                cpu = self.plan(run_poly(shell, ['-Vision', '-VisionResidency', 'cpu',
                                                 '-VisionWorker', str(poly_vision), '-Mmproj', str(poly_mmproj)]))
                self.assertEqual(cpu['argv'][cpu['argv'].index('--vision-device') + 1], 'cpu')
                self.assertNotIn('--vision-elastic', cpu['argv'])

                mtp_default = self.plan(run_poly(shell, ['-SpeculativeMode', 'mtp']))
                self.assertEqual(mtp_default['argv'][mtp_default['argv'].index('--mtp-drafts') + 1], '3')
                self.assertEqual(mtp_default['effective_parameters']['DraftTokens'], 3)

                # Reject overlay without -Vision or on AMD HIP
                self.assertNotEqual(run_poly(shell, ['-VisionResidency', 'overlay']).returncode, 0)
                self.assertNotEqual(run_poly(shell, ['-Vision', '-VisionResidency', 'overlay',
                    '-VisionWorker', str(poly_vision), '-Mmproj', str(poly_mmproj)], gpu='0').returncode, 0)
                lw = self.plan(run_poly(shell, ['-Vision', '-VisionResidency', 'overlay',
                    '-SpeculativeMode', 'dmtp', '-DraftTokens', '7', '-DmtpDir', 'auto',
                    '-DraftModel', str(poly_draft), '-LayerwiseMtpHistory', 'first-layer',
                    '-LayerwiseQueryScorer', 'qsa_indexer', '-LayerwisePrefillScorer', 'indexer_raw',
                    '-RecallStrategy', 'layerwise', '-VisionWorker', str(poly_vision), '-Mmproj', str(poly_mmproj)]))
                self.assertIn('--vision-elastic', lw['argv'])
                for flag, expected in [('--vision-device', 'gpu'), ('--draft-method', 'dmtp'),
                        ('--mtp-drafts', '7'), ('--dmtp-dir', 'auto'), ('--draft-model', str(poly_draft)),
                        ('--layerwise-mtp-history', 'first-layer'), ('--layerwise-query-scorer', 'qsa_indexer')]:
                    self.assertEqual(lw['argv'][lw['argv'].index(flag) + 1], expected)


del WorkerArgsTests


class ChatDefaultsTests(unittest.TestCase):
    def state(self, backend, **params):
        return {'state':'ready','active_config':{'parameters':{'Backend':backend,**params}}}

    def test_model_scope_follows_loaded_path_not_instance_or_draft(self):
        state = self.state('llamacpp', Model='/a/模型.gguf')
        state['instance'] = 'one'
        params = state['active_config']['parameters']
        props = {'model_alias':'same'}
        first = context_payload(state, props)
        self.assertRegex(first['model_scope'], r'^[0-9a-f]{64}$')
        self.assertNotIn(params['Model'], str(first))
        state.update(instance='two', draft={'parameters':{'Model':'/b/模型.gguf'}})
        self.assertEqual(context_payload(state, props)['model_scope'], first['model_scope'])
        params['Model'] = '/b/模型.gguf'
        second = context_payload(state, props)
        self.assertEqual(first['model'], second['model'])
        self.assertNotEqual(first['model_scope'], second['model_scope'])
        del params['Model']
        self.assertNotIn('model_scope', context_payload(state, props))

    def test_native_preservation_takes_precedence(self):
        result=context_payload(self.state('llamacpp',PreserveThinking=False),{
            'kvmem':{'defaults':{'chat_template_kwargs':{'preserve_thinking':True,'reasoning_effort':'xhigh'}}}})
        self.assertTrue(result['effective']['preserve_thinking'])
        self.assertTrue(result['capabilities']['preserve'])
        self.assertIn('xhigh',result['capabilities']['efforts'])

    def test_ninfer_reasoning_uses_native_or_confirmed_launch_values(self):
        state = self.state('ninfer', Model='Qwen-unknown.ninfer', PreserveThinking=False)
        result = context_payload(state, {})
        self.assertNotIn('preserve_thinking',result['effective'])
        self.assertNotIn('enable_thinking',result['effective'])
        state['worker'] = {'explicit_thinking_switches': True}
        state['active_config']['parameters']['ThinkingMode'] = 'on'
        result = context_payload(state, {})
        self.assertFalse(result['effective']['preserve_thinking'])
        self.assertTrue(result['effective']['enable_thinking'])

    def test_poly_effort_alias_and_sampling_match(self):
        result=context_payload(self.state('polystrata'),{}, {'effective':{'reasoning_effort':'high'},
            'sampling_by_effort':{'high':{'temperature':.6}}})
        self.assertEqual(result['effective']['reasoning_effort'],'xhigh')
        self.assertEqual(result['sampling_by_effort']['xhigh'],{'temperature':.6})

    def test_poly_dynamic_model_efforts_and_numeric_normalization(self):
        ink_efforts={'efforts':['minimal','low','medium','high','xhigh','max']}
        res_num=context_payload(self.state('polystrata'),{},{'effective':{'reasoning_effort':0.4}},model_efforts=ink_efforts)
        self.assertEqual(res_num['capabilities']['efforts'],['minimal','low','medium','high','xhigh','max'])
        self.assertEqual(res_num['effective']['reasoning_effort'],'medium')
        self.assertTrue(res_num['effective']['enable_thinking'])
        res_high=context_payload(self.state('polystrata'),{},{'effective':{'reasoning_effort':'high'}},model_efforts=ink_efforts)
        self.assertEqual(res_high['effective']['reasoning_effort'],'high')

        res_gemma=context_payload(self.state('polystrata'),{},{'effective':{'reasoning_effort':'high'}},model_efforts={'efforts':[]})
        self.assertEqual(res_gemma['capabilities']['efforts'],[])
        self.assertNotIn('reasoning_effort',res_gemma['effective'])

        qwen4_efforts={'efforts':['low','high','xhigh'],'default':'high'}
        res_qwen4_med=context_payload(self.state('polystrata'),{},{'effective':{'reasoning_effort':'medium'}},model_efforts=qwen4_efforts)
        self.assertEqual(res_qwen4_med['capabilities']['efforts'],['low','high','xhigh'])
        self.assertEqual(res_qwen4_med['effective']['reasoning_effort'],'high')
        res_qwen4_none=context_payload(self.state('polystrata'),{},{'effective':{'reasoning_effort':'none'}},model_efforts=qwen4_efforts)
        self.assertEqual(res_qwen4_none['effective']['reasoning_effort'],'none')
        res_qwen4_fallback=context_payload(self.state('polystrata'),{},{'effective':{'reasoning_effort':'medium'}},model_efforts={'efforts':['low','high','xhigh']})
        self.assertEqual(res_qwen4_fallback['effective']['reasoning_effort'],'low')


if __name__ == '__main__':
    unittest.main()
