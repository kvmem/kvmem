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


del WorkerArgsTests


class ChatDefaultsTests(unittest.TestCase):
    def state(self, backend, **params):
        return {'state':'ready','active_config':{'parameters':{'Backend':backend,**params}}}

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

    def test_llamacpp_dynamic_model_efforts(self):
        qwen4_efforts={'efforts':['low','high','xhigh'],'default':'high'}
        res_q4=context_payload(self.state('llamacpp',ReasoningEffort='medium'),{},model_efforts=qwen4_efforts)
        self.assertEqual(res_q4['capabilities']['efforts'],['low','high','xhigh'])
        self.assertEqual(res_q4['effective']['reasoning_effort'],'high')

        res_bin=context_payload(self.state('llamacpp',ReasoningEffort='xhigh'),{
            'kvmem':{'defaults':{'enable_thinking':True,'chat_template_kwargs':{'reasoning_effort':'xhigh'}}}},model_efforts={'efforts':[]})
        self.assertEqual(res_bin['capabilities']['efforts'],[])
        self.assertNotIn('reasoning_effort',res_bin['effective'])

    def test_llamacpp_low_memory_and_moe_native_args(self):
        from launcher.config import normalize
        base = {'Backend': 'llamacpp', 'Model': 'qwen4.gguf', 'Gpu': 'GPU-11111111-1111-1111-1111-111111111111',
                'Context': 32768, 'Budget': 16384, 'Reserve': 2048, 'Prefill': 512, 'HostMiB': 4096}
        good = normalize({'schema_version': 1, 'parameters': {
            **base, 'WorkerArgs': [
                '--load-mode', 'dio', '--lazy-mode', 'auto', '--no-host', '--n-cpu-moe', '21',
                '--cpu-moe', '--override-tensor', 'blk\\.0\\.ffn_.*_exps=CPU',
                '--moe-cache-mib', '512', '--moe-cache-cpu-share', '0.5',
            ]}}, ['llamacpp'])
        self.assertEqual(good['parameters']['WorkerArgs'][0:7],
                         ['--load-mode', 'dio', '--lazy-mode', 'auto', '--no-host', '--n-cpu-moe', '21'])
        for bad_args in (
            ['--load-mode', 'invalid'],
            ['--lazy-mode', 'always'],
            ['--n-cpu-moe', '-1'],
            ['--override-tensor', 'missing_equals'],
            ['--override-tensor', '=CPU'],
            ['--moe-cache-cpu-share', '1.5'],
            ['--moe-cache-cpu-share', 'nan'],
        ):
            with self.subTest(bad_args=bad_args), self.assertRaises(ValueError):
                normalize({'schema_version': 1, 'parameters': {**base, 'WorkerArgs': bad_args}}, ['llamacpp'])


if __name__ == '__main__':
    unittest.main()
