"""Small synthetic containers exercise corruption without loading any model weights."""
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import model_health as health


def gguf(path, *, meta=None, tensor='weight', tensors=None, kind=0, offset=0, payload=b'\0'*4, columns=1):
    def string(s):
        raw = s.encode('utf-8'); return struct.pack('<Q', len(raw)) + raw
    metadata = {'general.architecture':'qwen35', **(meta or {})}
    metadata = {k: v for k, v in metadata.items() if v is not None}
    names = list(tensors) if tensors is not None else [tensor]
    raw = struct.pack('<4sIQQ', b'GGUF', 3, len(names), len(metadata))
    for key, value in metadata.items():
        raw += string(key)
        if isinstance(value, tuple):
            # Qwen4 converters can write signed layer IDs alongside UINT64 multipliers.
            subtype, fmt = (5, 'i') if key == 'qwen4exp.ple.layers' else (10, 'Q')
            raw += struct.pack('<IIQ', 9, subtype, len(value)) + struct.pack(f'<{len(value)}{fmt}', *value)
        elif isinstance(value, str):
            raw += struct.pack('<I', 8) + string(value)
        elif isinstance(value, float):
            raw += struct.pack('<If', 6, value)
        elif key in ('split.no', 'split.count'):
            raw += struct.pack('<IH', 2, value)
        elif key == 'split.tensors.count':
            raw += struct.pack('<Ii', 5, value)
        else:
            raw += struct.pack('<IQ', 10, value)
    if tensors is None:
        dims = columns if isinstance(columns, tuple) else (columns,)
        raw += string(names[0]) + struct.pack(f'<I{len(dims)}QIQ', len(dims), *dims, kind, offset)
        raw += b'\0' * (-len(raw) % 32) + payload
    else:
        stride = max(32, ((len(payload) + 31) // 32) * 32)
        for index, name in enumerate(names):
            raw += string(name) + struct.pack('<IQIQ', 1, columns, kind, index * stride)
        raw += b'\0' * (-len(raw) % 32)
        for _ in names:
            raw += payload + b'\0' * (stride - len(payload))
    path.write_bytes(raw)


def ninfer(path, *, parts=1, vision=None, mutate=None):
    resources = {'tokenizer.json':b'{}', 'tokenizer_config.json':b'{}', 'chat_template.jinja':b'hello'}
    payload = bytearray(b'\0'*4)
    objects = [dict(id='weight', kind='tensor', shape=[1], format='fp32', layout='contiguous_le_v1', offset=0, bytes=4)]
    components = {'text':{'config':{'model_type':'qwen3_5_text'}, 'resources':{}}}
    if vision is not None:
        components['vision'] = {'config':{}, 'resources':{}}
        resources['preprocessor_config.json'] = vision
    for role, data in resources.items():
        oid = 'resource/' + role
        objects.append(dict(id=oid, kind='resource', encoding='raw_bytes_v1', offset=len(payload), bytes=len(data)))
        payload.extend(data)
        components['vision' if role.startswith('preprocessor') else 'text']['resources'][role] = oid
    payload.extend(b'\0' * (512 * parts - len(payload)))
    directory = dict(components=components, objects=objects, bindings={'text.weight':{'object':'weight'}}, uses=[],
                     files=[{'path':None if i==0 else 'part.ninfer','payload_bytes':512} for i in range(parts)])
    if mutate:
        mutate(directory)
    encoded = json.dumps(directory).encode('utf-8')
    header = struct.pack('<8sQ16s', b'NINFER\0\3', len(encoded), b'a'*16)
    prefix = header + encoded
    path.write_bytes(prefix + b'\0' * (-len(prefix) % 4096) + payload[:512])
    if parts == 2:
        header = struct.pack('<8sQ16s', b'NINPRT\0\3', 1, b'a'*16)
        path.with_name('part.ninfer').write_bytes(header + b'\0'*(4096-len(header)) + payload[512:])


def glimmer(path, *, draft=True):
    def configure(directory):
        components = directory['components']
        components['text']['config'].update(architectures=['MuseGlimmerForCausalLM'])
        if draft:
            components['dflash2'] = {'config': {'architectures': ['MuseGlimmerDFlash2']}, 'resources': {}}
        components['vision'] = {'config': {'architectures': ['MuseGlimmerVisionModel']}, 'resources': {}}
    ninfer(path, mutate=configure)


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def inspect(self, path, backend='llamacpp', **kwargs):
        return health.Inspection(dict(Backend=backend, Model=str(path), **kwargs), self.root).run()

    def test_gguf_text_and_polystrata_inspect_same_format(self):
        model = self.root/'moe.gguf'; gguf(model, meta={'general.architecture':'qwen35moe'})
        for backend in ('llamacpp','polystrata'):
            result = self.inspect(model, backend)
            self.assertEqual(result['status'], 'ready')
            self.assertTrue(result['can_start'])
            self.assertEqual(result['model']['tensors'], 1)
            self.assertEqual(result['checks'][-1]['status'], 'unknown')

    def test_gemma_native_kv_and_mtp_unsupported(self):
        model=self.root/'gemma.gguf';gguf(model,meta={'general.architecture':'gemma4'})
        for kv in ('f16','int8','int8k'):
            ready=self.inspect(model,'polystrata',KvType=kv)
            self.assertTrue(ready['can_start'])
            self.assertEqual(ready['features']['mtp'],'unsupported')
        bad=self.inspect(model,'polystrata',KvType='q8_0')
        self.assertIn('poly_kv',[c['code'] for c in bad['checks'] if c['status']=='error'])
        mtp_no_draft=self.inspect(model,'polystrata',SpeculativeMode='mtp')
        self.assertFalse(mtp_no_draft['can_start'])
        self.assertIn('gemma_mtp_unsupported',[c['code'] for c in mtp_no_draft['checks'] if c['status']=='error'])
        assistant=self.root/'assistant.gguf';gguf(assistant,meta={'general.architecture':'gemma4-assistant'})
        mtp_with_draft=self.inspect(model,'polystrata',SpeculativeMode='mtp',DraftModel=str(assistant))
        self.assertFalse(mtp_with_draft['can_start'])
        self.assertIn('gemma_mtp_unsupported',[c['code'] for c in mtp_with_draft['checks'] if c['status']=='error'])
        lw_guess=self.inspect(model,'polystrata',RecallStrategy='layerwise',SpeculativeMode='guess',DraftModel=str(assistant))
        self.assertTrue(lw_guess['can_start'])
        self.assertEqual(lw_guess['features']['mtp'],'external')

    def test_inkling_accepts_ordinary_fp16_and_fp8_multi_session(self):
        model = self.root / 'inkling.gguf'
        gguf(model, meta={'general.architecture': 'inkling2_loop'})
        ready = self.inspect(model, 'polystrata', KvType='f16', RetainedSessions=1)
        self.assertTrue(ready['can_start'])
        self.assertNotIn('poly_arch', {check['code'] for check in ready['checks']})
        self.assertEqual(ready['model']['kv_types'], ['f16', 'fp8', 'q8_0', 'q4_0'])
        self.assertEqual(ready['features']['vision'], 'external')
        for kv_type in ('f16', 'fp8', 'q8_0'):
            for concurrency, retained in ((1, 2), (2, 1), (2, 2)):
                report = self.inspect(model, 'polystrata', KvType=kv_type, Concurrency=concurrency,
                                      RetainedSessions=retained)
                self.assertTrue(report['can_start'])
                warnings = {check['code'] for check in report['checks'] if check['status'] == 'warning'}
                self.assertEqual('inkling_q8_single_sequence' in warnings, kv_type == 'q8_0' and concurrency > 1)
        rejected = self.inspect(model, 'polystrata', KvType='int8', RetainedSessions=2, Vision=True,
                                SpeculativeMode='mtp')
        self.assertFalse(rejected['can_start'])
        self.assertEqual({check['code'] for check in rejected['checks'] if check['status'] == 'error'},
                         {'poly_kv', 'projector_missing', 'vision_worker', 'inkling_draft'})

    def test_inkling_vision_requires_assets_and_compatible_worker(self):
        console, controller = self.polystrata_console()
        for arch in ('inkling2_loop', 'inkling2'):
            model = self.root / f'{arch}.gguf'
            projector = self.root / f'mmproj-{arch}.gguf'
            worker = self.root / 'strata-poly.exe'
            vision_worker = self.root / 'strata-vision.exe'
            gguf(model, meta={'general.architecture': arch})
            gguf(projector, meta={'general.architecture': 'clip'})
            worker.write_bytes(b'fixture')
            vision_worker.write_bytes(b'fixture')
            report = self.inspect(model, 'polystrata', KvType='f16', Vision=True,
                                  Mmproj=str(projector), VisionWorker=str(vision_worker))
            self.assertTrue(report['can_start'], report)
            self.assertEqual(report['features']['vision'], 'present')
            parameters = {'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker),
                          'KvType': 'f16', 'Vision': True, 'Mmproj': str(projector),
                          'VisionWorker': str(vision_worker)}
            data = {'schema_version': 1, 'parameters': parameters}
            for supported in (False, True):
                caps = {'model_kv_formats': {'inkling2_loop': ['f16', 'fp8', 'q8_0']},
                        'inkling2_vision': supported}
                with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                        [], 0, stdout=json.dumps(report))), patch.object(
                        controller, 'worker_capabilities', return_value=caps):
                    result = controller.inspect_model(data)
                self.assertEqual(result['can_start'], supported, result)
                self.assertEqual(result['features']['vision'], 'present' if supported else 'unsupported')
                self.assertEqual('inkling_vision_worker' in {check['code'] for check in result['checks']},
                                 not supported)

    def test_polystrata_hip_vision_auto_discovers_hip_and_cpu_readers(self):
        model = self.root / 'inkling.gguf'
        projector = self.root / 'mmproj-inkling.gguf'
        hip_dir = self.root / 'hip_worker'
        (hip_dir / 'rocm' / 'bin').mkdir(parents=True)
        worker = hip_dir / 'strata-poly.exe'
        hip_vision = hip_dir / 'strata-vision-hip.exe'
        cpu_vision = hip_dir / 'strata-vision.exe'
        gguf(model, meta={'general.architecture': 'inkling2_loop'})
        gguf(projector, meta={'general.architecture': 'clip'})
        (hip_dir / 'rocm' / 'bin' / 'amdhip64_7.dll').write_bytes(b'fixture')
        worker.write_bytes(b'fixture')
        hip_vision.write_bytes(b'fixture')
        for residency in ('resident', 'cpu'):
            report = self.inspect(model, 'polystrata', Worker=str(worker), KvType='q8_0',
                                  Vision=True, VisionResidency=residency, Mmproj=str(projector))
            self.assertTrue(report['can_start'], report)
            self.assertEqual(report['features']['vision'], 'present')
        cpu_vision.write_bytes(b'fixture')
        for residency, expected_name in (('resident', 'strata-vision-hip.exe'), ('cpu', 'strata-vision.exe')):
            report = self.inspect(model, 'polystrata', Worker=str(worker), KvType='q8_0',
                                  Vision=True, VisionResidency=residency, Mmproj=str(projector))
            self.assertTrue(report['can_start'], report)
            vision_checks = [c for c in report['checks'] if c['code'] == 'vision_worker']
            self.assertEqual(len(vision_checks), 1)
            self.assertEqual(vision_checks[0]['detail'], expected_name)

    def test_inkling_dspark_requires_a_matching_external_draft(self):
        model = self.root / 'inkling.gguf'
        draft = self.root / 'draft.gguf'
        gguf(model, meta={'general.architecture': 'inkling2_loop'})
        gguf(draft, meta={'general.architecture': 'dflash'}, tensor='markov_w1.weight')
        for kv_type in ('f16', 'fp8', 'q8_0'):
            result = self.inspect(model, 'polystrata', SpeculativeMode='mtp', DraftTokens=3,
                                  DraftModel=str(draft), KvType=kv_type)
            self.assertTrue(result['can_start'])
            self.assertEqual(result['features']['mtp'], 'external')
        for concurrency, retained in ((1, 2), (2, 1), (2, 2)):
            result = self.inspect(model, 'polystrata', SpeculativeMode='mtp', DraftTokens=3,
                                  DraftModel=str(draft), Concurrency=concurrency, RetainedSessions=retained)
            self.assertTrue(result['can_start'], result)
        gguf(draft, meta={'general.architecture': 'dflash'})
        result = self.inspect(model, 'polystrata', SpeculativeMode='mtp', DraftTokens=3, DraftModel=str(draft))
        self.assertFalse(result['can_start'])
        self.assertIn('inkling_draft_arch', {check['code'] for check in result['checks']})

    def polystrata_console(self):
        spec = importlib.util.spec_from_file_location('health_console', ROOT / 'scripts/local-console.py')
        console = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(console)
        controller = console.Controller(ROOT, self.root / 'state', 18299)
        # Exercise the worker contract even on hosts that do not ship PolyStrata.
        controller.backends = ['polystrata']
        return console, controller

    def test_inkling_multi_session_requires_a_compatible_worker(self):
        console, controller = self.polystrata_console()
        model = self.root / 'inkling.gguf'
        gguf(model, meta={'general.architecture': 'inkling2_loop'})
        worker = self.root / 'worker.exe'
        worker.write_bytes(b'fixture')
        parameters = {'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker),
                      'Concurrency': 2, 'RetainedSessions': 2, 'KvType': 'f16'}
        data = {'schema_version': 1, 'parameters': parameters}
        for supported in (False, True):
            report = self.inspect(model, 'polystrata', Concurrency=2, RetainedSessions=2, KvType='f16')
            with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps(report))), patch.object(
                    controller, 'worker_capabilities', return_value={'inkling2_multi_session': supported}):
                result = controller.inspect_model(data)
            self.assertEqual(result['can_start'], supported, result)
            multi_checks = [c for c in result['checks'] if c['code'] == 'inkling_multi_session_worker']
            self.assertEqual(bool(multi_checks), not supported)
            if not supported:
                self.assertEqual(multi_checks[0].get('fix'), 'single_session')

    def test_inkling_q8_requires_a_compatible_worker(self):
        console, controller = self.polystrata_console()
        model = self.root / 'inkling.gguf'
        gguf(model, meta={'general.architecture': 'inkling2_loop'})
        worker = self.root / 'worker.exe'
        worker.write_bytes(b'fixture')
        parameters = {'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker),
                      'Concurrency': 1, 'RetainedSessions': 1, 'KvType': 'q8_0'}
        data = {'schema_version': 1, 'parameters': parameters}
        for supported in (False, True):
            report = self.inspect(model, 'polystrata', KvType='q8_0')
            caps = {'model_kv_formats': {'inkling2_loop': ['f16', 'q8_0'] if supported else ['f16']}}
            with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps(report))), patch.object(
                    controller, 'worker_capabilities', return_value=caps):
                result = controller.inspect_model(data)
            self.assertEqual(result['can_start'], supported, result)
            self.assertEqual('inkling_q8_worker' in {check['code'] for check in result['checks']}, not supported)
            self.assertEqual('q8_0' in result['model']['kv_types'], supported)

    def test_qwen4_q4_explains_architecture_and_worker_choices(self):
        model = self.root / 'qwen4.gguf'
        gguf(model, meta={'general.architecture': 'qwen4exp'})
        report = self.inspect(model, 'polystrata', KvType='q4_0')
        self.assertFalse(report['can_start'])
        check = next(c for c in report['checks'] if c['code'] == 'poly_kv')
        for language in ('zh', 'en'):
            self.assertIn('Inkling 2 Mini', check[language])
            self.assertIn('Windows CUDA', check[language])
        self.assertIn('qwen4exp', check['detail'])
        self.assertIn('KV=q4_0', check['detail'])
        console, controller = self.polystrata_console()
        worker = self.root / 'strata-poly.exe'
        worker.write_bytes(b'fixture')
        caps = {'model_architectures': ['qwen4exp'], 'model_kv_formats': {'qwen4exp': ['f16', 'q8_0']}}
        with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                [], 0, stdout=json.dumps(report))), patch.object(controller, 'worker_capabilities', return_value=caps):
            result = controller.inspect_model({'schema_version': 1, 'parameters': {
                'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker), 'KvType': 'q4_0'}})
        detail = next(c['detail'] for c in result['checks'] if c['code'] == 'poly_kv')
        self.assertIn('f16, q8_0', detail)
        self.assertNotIn('nvfp4', detail)
        self.assertNotIn('sk4v4', detail)

    def test_inkling_q4_worker_and_concurrency(self):
        console, controller = self.polystrata_console()
        worker = self.root / 'worker.exe'
        worker.write_bytes(b'fixture')
        for arch in ('inkling2', 'inkling2_loop'):
            model = self.root / (arch + '.gguf')
            gguf(model, meta={'general.architecture': arch})
            params = {'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker),
                      'Concurrency': 1, 'RetainedSessions': 1, 'KvType': 'q4_0'}
            blocked = self.inspect(model, 'polystrata', KvType='q4_0', Concurrency=2)
            self.assertFalse(blocked['can_start'])
            self.assertNotIn('q4_0', blocked['model']['kv_types'])
            report = self.inspect(model, 'polystrata', KvType='q4_0')
            for supported in (False, True):
                caps = {'model_kv_formats': {'inkling2_loop': ['f16', 'q4_0'] if supported else ['f16']}}
                with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                        [], 0, stdout=json.dumps(report))), patch.object(controller, 'worker_capabilities', return_value=caps):
                    result = controller.inspect_model({'schema_version': 1, 'parameters': params})
                self.assertEqual(result['can_start'], supported, result)
                self.assertEqual('q4_0' in result['model']['kv_types'], supported)

    def test_inkling_dspark_q8_is_detected_by_tensor_type(self):
        console, controller = self.polystrata_console()
        model, draft, worker = (self.root / name for name in ('inkling.gguf', 'draft.gguf', 'worker.exe'))
        gguf(model, meta={'general.architecture': 'inkling2'})
        worker.touch()
        options = dict(SpeculativeMode='mtp', DraftTokens=3, DraftModel=str(draft), Concurrency=1)
        parameters = dict(Backend='polystrata', Model=str(model), Worker=str(worker), **options)
        for kind, cols, size in ((8, 32, 34), (30, 1, 2)):
            gguf(draft, meta={'general.architecture': 'dflash'}, tensor='markov_w1.weight',
                 kind=kind, columns=cols, payload=bytes(size))
            report = self.inspect(model, 'polystrata', **options)
            self.assertEqual(report['model']['dspark_quantized'], kind == 8)
            for supported in (False, True):
                caps = {'inkling2_dspark': True, 'inkling2_dspark_q8': supported}
                with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                        [], 0, stdout=json.dumps(report))), patch.object(controller, 'worker_capabilities', return_value=caps):
                    result = controller.inspect_model({'schema_version': 1, 'parameters': parameters})
                self.assertEqual(result['can_start'], kind == 30 or supported, result)

    def test_inkling_dspark_batch_requires_a_compatible_worker(self):
        console, controller = self.polystrata_console()
        model, draft, worker = (self.root / name for name in ('inkling.gguf', 'draft.gguf', 'worker.exe'))
        gguf(model, meta={'general.architecture': 'inkling2_loop'})
        gguf(draft, meta={'general.architecture': 'dflash'}, tensor='markov_w1.weight')
        worker.write_bytes(b'fixture')
        for concurrency, retained in ((1, 1), (1, 4), (2, 1), (2, 4)):
            options = {'SpeculativeMode': 'mtp', 'DraftTokens': 3, 'DraftModel': str(draft),
                       'Concurrency': concurrency, 'RetainedSessions': retained, 'KvType': 'f16'}
            report = self.inspect(model, 'polystrata', **options)
            parameters = {'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker), **options}
            data = {'schema_version': 1, 'parameters': parameters}
            for supported in (False, True):
                capabilities = {'inkling2_multi_session': True, 'inkling2_dspark': True,
                                'inkling2_dspark_batch': supported}
                with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                        [], 0, stdout=json.dumps(report))), patch.object(
                        controller, 'worker_capabilities', return_value=capabilities):
                    result = controller.inspect_model(data)
                expected = supported or (concurrency, retained) == (1, 1)
                self.assertEqual(result['can_start'], expected, result)
                self.assertEqual('inkling_dspark_batch_worker' in {check['code'] for check in result['checks']},
                                 not expected)

    def test_extension_cannot_disguise_wrong_container(self):
        path=self.root/'fake.gguf'; path.write_bytes(b'not a model'*10)
        self.assertFalse(self.inspect(path)['can_start'])
        path=self.root/'wrong.ninfer'; gguf(path)
        self.assertFalse(self.inspect(path, 'ninfer')['can_start'])

    def test_llama_projector_selection_and_corruption(self):
        model=self.root/'model.gguf';gguf(model)
        self.assertFalse(self.inspect(model,Vision=True)['can_start'])
        projector=self.root/'mmproj.gguf';gguf(projector,meta={'general.architecture':'clip'})
        self.assertTrue(self.inspect(model,Vision=True)['can_start'])
        second=self.root/'other-mmproj.gguf';gguf(second,meta={'general.architecture':'clip'})
        self.assertFalse(self.inspect(model,Vision=True)['can_start'])
        self.assertTrue(self.inspect(model,Vision=True,Mmproj=str(projector))['can_start'])
        projector.write_bytes(b'corrupt')
        self.assertFalse(self.inspect(model,Vision=True,Mmproj=str(projector))['can_start'])

    def test_polystrata_projector_discovery_and_explicit_override(self):
        model=self.root/'model.gguf';gguf(model,meta={'general.architecture':'qwen35moe'})
        worker=self.root/'strata-vision.exe';worker.write_bytes(b'fixture')
        def inspect(**kwargs):
            return self.inspect(model,'polystrata',Vision=True,VisionWorker=str(worker),**kwargs)
        self.assertFalse(inspect()['can_start'])
        projector=self.root/'MMPROJ-Q8_0.GGUF';gguf(projector,meta={'general.architecture':'clip'})
        self.assertTrue(inspect()['can_start'])
        default=self.root/'mmproj-BF16.gguf';gguf(default,meta={'general.architecture':'clip'})
        self.assertFalse(inspect()['can_start'],'multiple projectors require a choice, even with BF16 present')
        self.assertTrue(inspect(Mmproj=str(projector))['can_start'])
        exact=self.root/'model-mmproj.gguf';gguf(exact,meta={'general.architecture':'clip'})
        self.assertTrue(inspect()['can_start'],'model-named projector takes priority')
        gguf(self.root/'mmproj-model.gguf',meta={'general.architecture':'clip'})
        self.assertFalse(inspect()['can_start'],'two model-named projectors are ambiguous')
        custom=self.root/"视觉 & ' $custom.gguf";gguf(custom,meta={'general.architecture':'clip'})
        self.assertTrue(inspect(Mmproj=str(custom))['can_start'])
        self.assertFalse(inspect(Mmproj=str(self.root/'missing.gguf'))['can_start'])
        wrong=self.root/'projector.txt';gguf(wrong,meta={'general.architecture':'clip'})
        self.assertFalse(inspect(Mmproj=str(wrong))['can_start'])
        custom.write_bytes(b'corrupt')
        self.assertFalse(inspect(Mmproj=str(custom))['can_start'])

    def test_bonsai_gguf_block_extents(self):
        path = self.root/'bonsai.gguf'
        for kind, size in [(142,34),(143,28)]:
            gguf(path, kind=kind, columns=128, payload=b'\0'*size)
            report = self.inspect(path)
            self.assertTrue(report['can_start'])
            self.assertNotIn('gguf_types', [c['code'] for c in report['checks']])
            gguf(path, kind=kind, columns=128, payload=b'\0'*(size-1))
            self.assertFalse(self.inspect(path)['can_start'])

    def test_bonsai_native_tensor_extents(self):
        path = self.root/'bonsai.ninfer'
        # Native row planes end at scale bytes 514 and 258. WaveCut stores
        # two rows of two raw 28-byte PTQ1_0 blocks in gguf_blocks_v1.
        for format_name, layout, shape, size in [
            ('ptq1_g128_fp16', 'row_split_k128_v1', [1, 128], 514),
            ('t5_g128_fp16', 'row_split_k128_v1', [1, 128], 258),
            ('gguf_ptq1_0', 'gguf_blocks_v1', [2, 256], 112),
        ]:
            directory = dict(components={'text':{'config':{'model_type':'qwen3_5_text'},'resources':{}}},
                objects=[dict(id='weight',kind='tensor',shape=shape,format=format_name,
                              layout=layout,offset=0,bytes=size)],
                bindings={'text.weight':{'object':'weight'}},uses=[],files=[dict(path=None,payload_bytes=1024)])
            def write():
                encoded=json.dumps(directory).encode()
                prefix=struct.pack('<8sQ16s',b'NINFER\0\3',len(encoded),b'a'*16)+encoded
                path.write_bytes(prefix+b'\0'*(-len(prefix)%4096)+b'\0'*1024)
            write()
            report=self.inspect(path,'ninfer')
            self.assertTrue(report['can_start'],report)
            self.assertNotIn('ninfer_encoding',[c['code'] for c in report['checks']])
            directory['objects'][0]['bytes']=size-1
            write()
            self.assertFalse(self.inspect(path,'ninfer')['can_start'])

    def test_missing_empty_and_truncated_files_block(self):
        path=self.root/'missing.gguf'
        self.assertFalse(self.inspect(path)['can_start'])
        path.touch(); self.assertFalse(self.inspect(path)['can_start'])
        gguf(path); path.write_bytes(path.read_bytes()[:-1])
        self.assertFalse(self.inspect(path)['can_start'])

    def test_future_version_is_unavailable_not_corrupt(self):
        path=self.root/'future.gguf'; path.write_bytes(b'GGUF'+struct.pack('<I',99))
        result=self.inspect(path)
        self.assertEqual(result['status'],'unavailable'); self.assertTrue(result['can_start'])

    def test_unknown_quantization_is_not_rejected(self):
        path=self.root/'future.gguf'; gguf(path,kind=9999)
        result=self.inspect(path)
        self.assertEqual(result['status'],'warning'); self.assertTrue(result['can_start'])

    def test_gguf_huge_metadata_has_bounded_read(self):
        path=self.root/'big.gguf'
        path.write_bytes(struct.pack('<4sIQQQ',b'GGUF',3,1,1,1<<60))
        result=self.inspect(path)
        self.assertEqual(result['status'],'unavailable')

    def test_gguf_shard_guidance_names_the_file_to_open_or_download(self):
        first = self.root / 'model-00001-of-00002.gguf'
        second = self.root / 'model-00002-of-00002.gguf'
        meta = {'general.architecture': 'qwen4exp', 'split.count': 2,
                'split.no': 0, 'split.tensors.count': 2}

        def blocked(path, code, filename):
            for backend in ('llamacpp', 'polystrata'):
                with self.subTest(backend=backend, case=code):
                    result = self.inspect(path, backend)
                    self.assertFalse(result['can_start'])
                    check = next(c for c in result['checks'] if c['status'] == 'error')
                    self.assertEqual(check['code'], code)
                    self.assertIn(filename, check['detail'])
                    self.assertIn('分片', check['zh'])
                    self.assertIn('shard', check['en'])

        blocked(first, 'gguf_shard_missing', first.name)
        gguf(first, meta=meta, tensor='first')
        blocked(first, 'gguf_shard_missing', second.name)
        gguf(second, meta={**meta, 'split.no': 1}, tensor='second')
        blocked(second, 'gguf_first_shard_required', first.name)
        self.assertEqual(self.inspect(first)['model']['files'], 2)
        # A malformed first shard must not tell the user to select the same file.
        gguf(first, meta={**meta, 'split.no': 1}, tensor='first')
        self.assertEqual(self.inspect(first)['checks'][0]['code'], 'invalid_file')
        self.assertEqual(self.inspect(self.root / 'absent.gguf')['checks'][0]['code'], 'invalid_file')

    def qwen4_ple_pair(self, *, main=None, table=None, name='per_layer_token_embd.weight',
                       dims=(32, 6), kind=8, size=204, offset=0, first_names=('token_embd.weight',)):
        first = self.root / 'model-00001-of-00002.gguf'
        second = self.root / 'model-00002-of-00002.gguf'
        # Two heads use rows [0, 3) and [3, 5). The exported table can have padding.
        gguf(first, tensors=first_names, meta={
            'general.architecture': 'qwen4exp', 'split.no': 0, 'split.count': 2,
            'split.tensors.count': len(first_names) + 1,
            'qwen4exp.embedding_length': 64, 'qwen4exp.embedding_length_per_layer_input': 32,
            'qwen4exp.block_count': 2, 'qwen4exp.ple.layers': (1,), 'qwen4exp.ple.ngram_size': 2,
            'qwen4exp.ple.heads_per_ngram': 2, 'qwen4exp.ple.conv_kernel': 4,
            'qwen4exp.ple.eos_token_id': 0, 'qwen4exp.ple.layer_multipliers': (131, 257),
            'qwen4exp.ple.head_offsets': (0, 3), 'qwen4exp.ple.head_vocab_sizes': (3, 2), **(main or {})})
        # Unsloth's set_split.py 2 2 updates only split.no and split.count. Its standalone
        # Engrams retain 882 even when the selected model declares a different total.
        gguf(second, tensor=name, columns=dims, kind=kind, offset=offset, payload=b'\0' * size, meta={
            'general.architecture': None, 'split.no': 1, 'split.count': 2, 'split.tensors.count': 882,
            **(table or {})})
        return first

    def test_qwen4_ple_swap_keeps_first_shard_tensor_total(self):
        for kind, row_bytes in ((20, 18), (7, 24), (8, 34), (30, 64)):
            with self.subTest(kind=kind):
                path = self.qwen4_ple_pair(kind=kind, size=6 * row_bytes)
                report = self.inspect(path, 'polystrata')
                self.assertEqual(report['status'], 'ready', report)
                self.assertTrue(report['can_start'], report)
                self.assertEqual(report['model']['files'], 2)
                self.assertEqual(report['model']['tensors'], 2)
                self.assertEqual(report['checks'][-1]['status'], 'unknown')

        path = self.qwen4_ple_pair(table={'split.tensors.count': 2}, dims=(32, 5), size=170)
        self.assertTrue(self.inspect(path, 'polystrata')['can_start'])

    def test_qwen4_ple_swap_allows_different_source_totals(self):
        # A standalone table can retain a smaller or larger total from its source model.
        for main_count, retained in ((2, 1), (3, 17), (4, 3)):
            with self.subTest(main_count=main_count, retained=retained):
                names = [f'blk.{i}.attn_norm.weight' for i in range(main_count)]
                path = self.qwen4_ple_pair(first_names=names, table={'split.tensors.count': retained})
                report = self.inspect(path, 'polystrata')
                self.assertEqual(report['status'], 'ready', report)
                self.assertEqual(report['model']['tensors'], main_count + 1)

    def test_qwen4_ple_swap_uses_gguf_block_layouts(self):
        # F32, F16, Q4_0 (with and without alignment padding), Q5_0 and Q2_K.
        for kind, width, size in ((0, 32, 768), (1, 32, 384), (2, 32, 108), (2, 32, 128),
                                  (6, 32, 132), (10, 256, 504)):
            with self.subTest(kind=kind, width=width, size=size):
                path = self.qwen4_ple_pair(kind=kind, dims=(width, 6), size=size, main={
                    'qwen4exp.embedding_length_per_layer_input': width, 'qwen4exp.embedding_length': 2 * width})
                report = self.inspect(path, 'polystrata')
                self.assertEqual(report['status'], 'ready', report)

    def test_qwen4_ple_swap_preserves_shard_checks(self):
        for case in (
            dict(main={'general.architecture': 'qwen35moe'}),
            dict(table={'general.architecture': 'qwen35moe'}),
            dict(main={'split.tensors.count': 3}),
            dict(table={'split.no': 0}), dict(table={'split.count': 1}),
            dict(table={'split.no': 1.0}), dict(table={'split.count': 2.0}),
            dict(table={'split.tensors.count': None}), dict(table={'split.tensors.count': 0}),
            dict(table={'split.tensors.count': -1}), dict(table={'split.tensors.count': 17.0}),
            dict(table={'split.tensors.count': health.MAX_TENSORS + 1}),
            dict(main={'split.tensors.count': 3}, table={'split.tensors.count': 3}),
            dict(first_names=()), dict(first_names=('per_layer_token_embd.weight',)),
            dict(name='output.weight'), dict(kind=9999), dict(kind=24, size=192),
            dict(kind=10, size=504), dict(size=203), dict(size=205), dict(size=256),
            dict(offset=32, size=236),
        ):
            with self.subTest(case=case):
                report = self.inspect(self.qwen4_ple_pair(**case), 'polystrata')
                self.assertFalse(report['can_start'], report)
                self.assertEqual(report['checks'][0]['code'], 'invalid_file')

        # Adding any other tensor makes this an ordinary shard, even if the aggregate is correct.
        first = self.qwen4_ple_pair(main={'split.tensors.count': 3})
        gguf(self.root / 'model-00002-of-00002.gguf', tensors=('per_layer_token_embd.weight', 'extra'),
             meta={'general.architecture': None, 'split.no': 1, 'split.count': 2, 'split.tensors.count': 882})
        self.assertFalse(self.inspect(first, 'polystrata')['can_start'])

    def test_qwen4_ple_table_must_fit_the_model(self):
        for total in (2, 882):
            for case in (
                dict(dims=192), dict(dims=(64, 6), size=408), dict(dims=(32, 4), size=136),
                dict(main={'qwen4exp.embedding_length_per_layer_input': None}),
                dict(main={'qwen4exp.ple.head_offsets': (0, 5)}),
                dict(main={'qwen4exp.ple.head_offsets': (0, 2)}),
                dict(main={'qwen4exp.ple.head_vocab_sizes': (3,)}),
                dict(main={'qwen4exp.ple.head_vocab_sizes': (3, 0)}),
            ):
                with self.subTest(total=total, case=case):
                    path = self.qwen4_ple_pair(table={'split.tensors.count': total}, **case)
                    self.assertFalse(self.inspect(path, 'polystrata')['can_start'])

    def test_qwen4_ple_swap_checks_the_target_layer_and_hash_config(self):
        for total in (2, 882):
            table = {'split.tensors.count': total}
            for key, value in (
                ('block_count', None), ('ple.layers', (-1,)), ('ple.layers', (2,)), ('ple.layers', (0, 1)),
                ('nextn_predict_layers', 1),  # Layer 1 would be the draft block.
                ('ple.conv_kernel', 0), ('ple.conv_kernel', None),
                ('ple.layer_multipliers', None), ('ple.layer_multipliers', (131,)),
                ('ple.layer_multipliers', (131, 257, 521)), ('ple.eos_token_id', None),
            ):
                with self.subTest(total=total, key=key, value=value):
                    path = self.qwen4_ple_pair(main={'qwen4exp.' + key: value}, table=table)
                    report = self.inspect(path, 'polystrata')
                    self.assertFalse(report['can_start'], report)
                    self.assertEqual(report['checks'][0]['code'], 'invalid_file')
                    self.assertIn(key.split('.')[-1], report['checks'][0]['detail'])

        # A real trunk layer remains valid when an MTP block follows it.
        path = self.qwen4_ple_pair(main={
            'qwen4exp.block_count': 3, 'qwen4exp.nextn_predict_layers': 1,
            'qwen4exp.ple.layer_multipliers': (131, 1 << 44)})
        self.assertTrue(self.inspect(path, 'polystrata')['can_start'])

    def test_gguf_shards_missing_wrong_index_and_tensor_overlap(self):
        path=self.root/'model-00001-of-00002.gguf'; second=self.root/'model-00002-of-00002.gguf'
        meta={'split.count':2,'split.no':0,'split.tensors.count':2}
        gguf(path,meta=meta,tensor='first')
        self.assertFalse(self.inspect(path)['can_start'])
        gguf(second,meta={**meta,'split.no':1},tensor='second')
        self.assertEqual(self.inspect(path)['model']['files'],2)
        self.assertFalse(self.inspect(second)['can_start'])
        gguf(second,meta={**meta,'split.no':1},tensor='first')
        self.assertFalse(self.inspect(path)['can_start'])

    def test_ninfer_native_schema_and_all_continuations(self):
        path=self.root/'text.ninfer'; ninfer(path,parts=2)
        result=self.inspect(path,'ninfer')
        self.assertEqual(result['status'],'ready'); self.assertEqual(result['model']['files'],2)
        second=self.root/'part.ninfer'; second.unlink()
        self.assertFalse(self.inspect(path,'ninfer')['can_start'])

    def test_ninfer_exact_architecture_comes_from_packed_config(self):
        path = self.root/'misleading-name.ninfer'
        ninfer(path, mutate=lambda d: d['components']['text']['config'].update(
            architectures=['ExactNativeArchitecture']))
        result = self.inspect(path, 'ninfer', RecallStrategy='layerwise')
        self.assertEqual(result['model']['architecture_id'], 'ExactNativeArchitecture')
        for values in (None, [], ['First', 'Second'], 'ExactNativeArchitecture'):
            ninfer(path, mutate=lambda d: d['components']['text']['config'].update(architectures=values))
            self.assertNotIn('architecture_id', self.inspect(path,'ninfer')['model'])

    def test_glimmer_health_and_native_plan(self):
        from launcher.plan import build_plan
        path, worker = self.root/'generic.ninfer', self.root/'worker.exe'
        worker.touch()
        worker.chmod(0o755)
        gpu = 'GPU-00000000-0000-0000-0000-000000000001'

        def plan(**settings):
            params = dict(Backend='ninfer', Model=str(path), Worker=str(worker), Gpu=gpu)
            params.update(settings)
            return build_plan({'schema_version': 1, 'parameters': params})

        glimmer(path)
        for mode in ('none', 'dflash2'):
            result = self.inspect(path, 'ninfer', SpeculativeMode=mode)
            self.assertTrue(result['can_start'], result)
            self.assertEqual(result['model']['kv_types'], ['bf16'])
            resolved = plan(SpeculativeMode=mode)
            self.assertNotIn('KvType', resolved['requested_parameters'])
            argv = resolved['argv']
            self.assertEqual(argv[argv.index('--kv-dtype')+1], 'bf16')
            self.assertEqual(argv[argv.index('--spec')+1], mode)
            if mode == 'dflash2':
                self.assertEqual(argv[argv.index('--draft-tokens')+1], '5')

        for code, settings in [('glimmer_gpu', dict(Gpu=gpu+','+gpu[:-1]+'2')),
                               ('glimmer_kv', dict(KvType='int8')),
                               ('glimmer_kv', dict(FastPrefill=True)),
                               ('glimmer_spec', dict(SpeculativeMode='mtp')),
                               ('glimmer_vision', dict(Vision=True, VisionResidency='cpu'))]:
            with self.subTest(settings=settings):
                params = health.request_parameters({'schema_version': 1, 'parameters': dict(Backend='ninfer', **settings)})
                result = health.Inspection(dict(Model=str(path), **params), self.root).run()
                self.assertFalse(result['can_start'])
                self.assertIn(code, [c['code'] for c in result['checks']])
                with self.assertRaisesRegex(ValueError, 'Muse Glimmer'):
                    plan(**settings)
        glimmer(path, draft=False)
        with self.assertRaisesRegex(ValueError, 'embedded DFlash2'):
            plan(SpeculativeMode='dflash2')
        self.assertFalse(self.inspect(path, 'ninfer', SpeculativeMode='dflash2')['can_start'])
        ninfer(path, mutate=lambda d: d['components']['text']['config'].update(model_type='muse_glimmer'))
        self.assertNotIn('kv_types', self.inspect(path, 'ninfer')['model'])
        self.assertEqual(plan()['effective_parameters']['KvType'], 'int8')
        path.write_bytes(struct.pack('<8sQ16s', b'NINFER\0\3', 2**62, b'x'*16))
        self.assertIsNone(health.glimmer_components(path))

    def test_isolated_inspector_reads_ninfer(self):
        path = self.root/'isolated.ninfer'
        ninfer(path, mutate=lambda d: d['components']['text']['config'].update(
            num_hidden_layers=4, num_key_value_heads=4, head_dim=256,
            layer_types=['linear_attention']*3 + ['full_attention']))
        # Bundled Python uses isolated paths; script-local imports must happen
        # after the command-line entry point adds its scripts directory.
        result = subprocess.run(
            [sys.executable, '-I', str(ROOT/'scripts'/'model_health.py')],
            input=json.dumps({'schema_version': 1, 'parameters': {
                'Backend': 'ninfer', 'Model': str(path)}}),
            cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report['can_start'], report)
        self.assertEqual(report['model']['layers'], 4)

    def test_ninfer_wrong_uuid_and_truncated_payload(self):
        path=self.root/'text.ninfer'; ninfer(path,parts=2)
        second=self.root/'part.ninfer'; data=bytearray(second.read_bytes());data[16]=0;second.write_bytes(data)
        self.assertFalse(self.inspect(path,'ninfer')['can_start'])
        ninfer(path);path.write_bytes(path.read_bytes()[:-1])
        self.assertFalse(self.inspect(path,'ninfer')['can_start'])

    def test_ninfer_traversal_is_rejected_before_open(self):
        path=self.root/'text.ninfer'
        for name in ('../escape.ninfer','C:escape.ninfer'):
            ninfer(path,parts=2,mutate=lambda d: d['files'][1].update(path=name))
            self.assertFalse(self.inspect(path,'ninfer')['can_start'])

    def test_ninfer_object_range_and_encoded_extent(self):
        path=self.root/'text.ninfer'
        for mutation in (lambda d:d['objects'][0].update(offset=900),lambda d:d['objects'][0].update(shape=[2])):
            ninfer(path,mutate=mutation)
            self.assertFalse(self.inspect(path,'ninfer')['can_start'])

    def test_ninfer_future_layout_is_unverified(self):
        path=self.root/'text.ninfer';ninfer(path,mutate=lambda d:d['objects'][0].update(layout='future_v9'))
        result=self.inspect(path,'ninfer')
        self.assertTrue(result['can_start']);self.assertEqual(result['status'],'warning')

    def test_ninfer_missing_directory_field_is_corrupt(self):
        path=self.root/'text.ninfer';ninfer(path,mutate=lambda d:d.pop('uses'))
        self.assertFalse(self.inspect(path,'ninfer')['can_start'])

    def test_ninfer_feature_failure_is_scoped_to_enabled_option(self):
        path=self.root/'text.ninfer';ninfer(path)
        for options in ({'Vision':True},{'SpeculativeMode':'mtp'},{'SpeculativeMode':'dflash2'}):
            result=self.inspect(path,'ninfer',**options)
            self.assertFalse(result['can_start'])
            self.assertTrue(any(c.get('fix') for c in result['checks']))
        self.assertTrue(self.inspect(path,'ninfer',Vision=False,SpeculativeMode='none')['can_start'])

    def test_invalid_vision_resource_does_not_disable_text(self):
        path=self.root/'vision.ninfer';ninfer(path,vision=b'{broken')
        self.assertTrue(self.inspect(path,'ninfer',Vision=False)['can_start'])
        self.assertFalse(self.inspect(path,'ninfer',Vision=True)['can_start'])

    def test_reference_contract_does_not_certify_unknown_worker(self):
        path=self.root/'vision.ninfer';ninfer(path,vision=b'{"image_mean":[0.1,0.2,0.3]}')
        result=self.inspect(path,'ninfer',Vision=True)
        self.assertTrue(result['can_start'])
        self.assertTrue(any(c['code']=='vision_reference' and 'actual=' in c['detail'] for c in result['checks']))

    def test_poly_vision_requires_both_external_files(self):
        path=self.root/'moe.gguf';gguf(path,meta={'general.architecture':'qwen35moe'})
        self.assertFalse(self.inspect(path,'polystrata',Vision=True)['can_start'])
        self.assertTrue(self.inspect(path,'polystrata',Vision=False)['can_start'])

    def test_no_tensor_payload_is_read(self):
        path=self.root/'text.ninfer';ninfer(path)
        from model_health_ninfer.reader import Artifact
        original=Artifact.read_object
        read_ids=[]
        def read(artifact,oid):
            self.assertTrue(oid.startswith('resource/'));read_ids.append(oid)
            return original(artifact,oid)
        with patch.object(Artifact,'read_object',read):
            self.assertTrue(self.inspect(path,'ninfer')['can_start'])
        self.assertNotIn('resource/tokenizer.json',read_ids)

    def test_inspector_ignores_credentials_and_rejects_bad_parameters(self):
        p=health.request_parameters({'schema_version':1,'parameters':{'Backend':'ninfer','ApiKey':'secret','Vision':True,
            'Context':262144,'HostMiB':8193,'DiskEnabled':False,'DiskMiB':4096,'Budget':24576,'Reserve':4096}})
        self.assertNotIn('ApiKey',p)
        self.assertEqual(p['HostMiB'], 8193)
        self.assertIs(p['DiskEnabled'], False)
        for bad in ({'Vision':'true'}, {'HostMiB':-1}, {'Context':262144.5}, {'DiskEnabled':'false'}):
            with self.assertRaises(ValueError):
                health.request_parameters({'schema_version':1,'parameters':{'Backend':'ninfer',**bad}})

    def test_ninfer_host_kv_capacity_warning_and_exact_strides(self):
        path = self.root / 'bonsai27b.ninfer'
        layer_types = ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'] * 16
        def make_bonsai(d):
            d['components']['text']['config'].update(
                num_hidden_layers=64, num_key_value_heads=4, head_dim=256,
                layer_types=layer_types, max_position_embeddings=262144)
            d['components']['mtp'] = {'config': {'num_hidden_layers': 1}, 'resources': {}}
            d['components']['dflash2'] = {
                'config': {'num_hidden_layers': 5, 'num_key_value_heads': 4, 'head_dim': 256,
                           'layer_types': ['sliding_attention'] * 5},
                'resources': {},
            }
        ninfer(path, mutate=make_bonsai)

        # Live 18590 scenario: int8 + MTP with HostMiB=8193 MiB under 256K context.
        warn = self.inspect(path, 'ninfer', KvType='int8', SpeculativeMode='mtp',
                            RecallStrategy='layerwise', Context=262144, HostMiB=8193)
        self.assertEqual(warn['status'], 'warning')
        self.assertTrue(warn['can_start'])
        cap = warn['model']['host_kv_capacity']
        self.assertEqual(cap['page_bytes'], 2297856)
        self.assertEqual(cap['max_retained_tokens'], 239232)
        self.assertEqual(cap['required_mib'], 8981)
        self.assertEqual(cap['recommended_host_mib'], 8981)
        self.assertFalse(cap['covers_full_context'])
        cap_check = next(c for c in warn['checks'] if c['code'] == 'host_kv_capacity')
        self.assertEqual(cap_check['status'], 'warning')
        self.assertEqual(cap_check['fix'], 'raise_host_mib')

        # 8980 MiB fits 4096 pages (262,144 tokens) but misses 2-page layerwise MTP prefill headroom.
        edge = self.inspect(path, 'ninfer', KvType='int8', SpeculativeMode='mtp',
                            RecallStrategy='layerwise', Context=262144, HostMiB=8980)
        self.assertEqual(edge['status'], 'warning')
        self.assertTrue(edge['can_start'])
        self.assertFalse(edge['model']['host_kv_capacity']['covers_full_context'])
        self.assertEqual(edge['model']['host_kv_capacity']['recommended_host_mib'], 8981)

        # Raising to recommended 8981 MiB clears the warning cleanly.
        ok = self.inspect(path, 'ninfer', KvType='int8', SpeculativeMode='mtp',
                          RecallStrategy='layerwise', Context=262144, HostMiB=8981)
        self.assertEqual(ok['status'], 'ready')
        self.assertTrue(ok['can_start'])
        self.assertTrue(ok['model']['host_kv_capacity']['covers_full_context'])
        ok_check = next(c for c in ok['checks'] if c['code'] == 'host_kv_capacity')
        self.assertEqual(ok_check['status'], 'pass')
        self.assertNotIn('fix', ok_check)

        # rk4v4 + MTP under 8193 MiB easily covers 256K (exact 1,218,560 B/page, 451,200 tokens).
        rk4 = self.inspect(path, 'ninfer', KvType='rk4v4', SpeculativeMode='mtp',
                           RecallStrategy='layerwise', Context=262144, HostMiB=8193)
        self.assertEqual(rk4['status'], 'ready')
        self.assertEqual(rk4['model']['host_kv_capacity']['page_bytes'], 1218560)
        self.assertEqual(rk4['model']['host_kv_capacity']['max_retained_tokens'], 451200)
        self.assertEqual(rk4['model']['host_kv_capacity']['required_mib'], 4763)

        # No MTP: 16 text layers only -> 2,162,688 B/page, exact 8448 MiB for 256K.
        no_mtp = self.inspect(path, 'ninfer', KvType='int8', SpeculativeMode='none',
                              RecallStrategy='layerwise', Context=262144, HostMiB=8448)
        self.assertEqual(no_mtp['status'], 'ready')
        self.assertEqual(no_mtp['model']['host_kv_capacity']['page_bytes'], 2162688)
        self.assertEqual(no_mtp['model']['host_kv_capacity']['required_mib'], 8448)

        # Sliding-window DFlash2 adds no paged host KV layers.
        df = self.inspect(path, 'ninfer', KvType='int8', SpeculativeMode='dflash2',
                          RecallStrategy='layerwise', Context=262144, HostMiB=8448)
        self.assertEqual(df['status'], 'ready')
        self.assertEqual(df['model']['host_kv_capacity']['page_bytes'], 2162688)

        # Canonical SSD covers full context when HostMiB holds the B+R transfer window.
        ssd_ok = self.inspect(path, 'ninfer', KvType='int8', SpeculativeMode='mtp',
                              RecallStrategy='layerwise', Context=262144, HostMiB=6144,
                              DiskEnabled=True, DiskMiB=4096, Budget=24576, Reserve=4096, Concurrency=1)
        self.assertEqual(ssd_ok['status'], 'ready')
        self.assertTrue(ssd_ok['model']['host_kv_capacity']['covers_full_context'])

        # DiskEnabled=False ignores DiskMiB.
        ssd_off = self.inspect(path, 'ninfer', KvType='int8', SpeculativeMode='mtp',
                               RecallStrategy='layerwise', Context=262144, HostMiB=6144,
                               DiskEnabled=False, DiskMiB=16384, Budget=24576, Reserve=4096)
        self.assertEqual(ssd_off['status'], 'warning')
        self.assertFalse(ssd_off['model']['host_kv_capacity']['disk_enabled'])

        # SSD headroom shortfall warns when HostMiB cannot hold one B+R transfer window.
        ssd_short = self.inspect(path, 'ninfer', KvType='int8', SpeculativeMode='mtp',
                                 RecallStrategy='layerwise', Context=262144, HostMiB=512,
                                 DiskEnabled=True, DiskMiB=16384, Budget=24576, Reserve=4096, Concurrency=1)
        self.assertEqual(ssd_short['status'], 'warning')
        self.assertTrue(ssd_short['can_start'])
        self.assertTrue(ssd_short['model']['host_kv_capacity']['ssd_headroom_shortfall'])
        self.assertGreaterEqual(ssd_short['model']['host_kv_capacity']['recommended_host_mib'], 982)

        # Isolated CLI round-trip preserves host_kv_capacity warning.
        proc = subprocess.run(
            [sys.executable, '-I', str(ROOT / 'scripts' / 'model_health.py')],
            input=json.dumps({'schema_version': 1, 'parameters': {
                'Backend': 'ninfer', 'Model': str(path), 'KvType': 'int8',
                'SpeculativeMode': 'mtp', 'RecallStrategy': 'layerwise',
                'Context': 262144, 'HostMiB': 8193}}),
            cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_report = json.loads(proc.stdout)
        self.assertEqual(cli_report['status'], 'warning')
        self.assertTrue(cli_report['can_start'])
        self.assertEqual(cli_report['model']['host_kv_capacity']['recommended_host_mib'], 8981)

    def test_controller_timeout_and_fresh_start_gate(self):
        spec=importlib.util.spec_from_file_location('health_console',ROOT/'scripts/local-console.py')
        console=importlib.util.module_from_spec(spec);spec.loader.exec_module(console)
        controller=console.Controller(ROOT,self.root/'state',18299)
        path=self.root/'text.ninfer';ninfer(path)
        worker=self.root/'worker.exe';worker.write_bytes(b'fixture')
        data={'schema_version':1,'parameters':{'Backend':'ninfer','Model':str(path),'Worker':str(worker)}}
        with patch.object(console.subprocess,'run',side_effect=console.subprocess.TimeoutExpired('inspector',10)):
            self.assertTrue(controller.inspect_model(data)['can_start'])
        with patch.object(controller.inspection_slots, 'acquire', return_value=False):
            self.assertEqual(controller.inspect_model(data)['status'], 'unavailable')
            with self.assertRaisesRegex(ValueError, 'inspection busy'):
                controller.start(data)
        path.write_bytes(b'broken')
        with patch.object(controller,'plan') as plan:
            with self.assertRaisesRegex(ValueError,'inspection blocked'):
                controller.start(data)
            plan.assert_not_called()


class RadianceHealthTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT/'backends/radiance/tests'))
        from draft_control_test import container
        self.container = container
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root/'ordinary-name.RAD'

    def inspect(self, **settings):
        p = health.request_parameters(dict(schema_version=1, parameters=dict(
            Backend='radiance', Model=str(self.model), **settings)))
        return health.Inspection(p, self.root).run()

    def dflash(self, block=8, names=('dflash.fc.weight',)):
        self.container(self.model, names, [('draft.architectures','DFlash2Model'),
            ('draft.dflash_config.block_size',block),('mtp_num_hidden_layers',1)])

    def test_dflash_is_detected_even_when_disabled_and_nextn_is_not_mtp(self):
        for block in (8, '8'):
            self.dflash(block)
            for mode in ('none','dflash2'):
                with self.subTest(block=block, mode=mode):
                    report = self.inspect(SpeculativeMode=mode, DraftTokens=7)
                    self.assertTrue(report['can_start'])
                    self.assertEqual(report['features']['dflash2'], 'present')
                    self.assertEqual(report['features']['mtp'], 'absent')

    def test_muse_rad_weights_do_not_imply_usable_vision_or_dflash(self):
        self.container(self.model, ['v.patch.weight', 'dflash.fc.weight'], [
            ('vision_config.patch_size', '14'), ('vision_config.merge_size', '2'),
            ('draft.architectures', 'DFlash2DraftModel'), ('draft.dflash_config.block_size', 16),
        ], arch='museglimmer')
        text = self.inspect(Vision=False)
        self.assertTrue(text['can_start'])
        self.assertEqual(text['features']['vision'], 'unknown')
        report = self.inspect(Vision=True, SpeculativeMode='dflash2', DraftTokens=15)
        self.assertFalse(report['can_start'])
        errors = {c['code']: c for c in report['checks'] if c['status'] == 'error'}
        for code, fix in [('rad_vision_config', 'disable_vision'), ('rad_draft_config', 'disable_speculative')]:
            self.assertEqual(errors[code]['fix'], fix)
            self.assertIn('museglimmer', errors[code]['detail'])
            self.assertIn('qwen35', errors[code]['detail'])

    def test_rad_vision_requires_usable_geometry_and_tower(self):
        for patch, merge, valid in [('14', 2, True), (128, '16', True), (0, 1, False),
                                    (129, 1, False), (16, 17, False), (16, 'bad', False), (16, None, False)]:
            with self.subTest(patch=patch, merge=merge):
                meta = [('vision_config.patch_size', patch)]
                if merge is not None:
                    meta.append(('vision_config.spatial_merge_size', merge))
                self.container(self.model, ['v.patch.weight'], meta)
                report = self.inspect(Vision=True)
                self.assertEqual(report['can_start'], valid)
                self.assertEqual(report['features']['vision'], 'present' if valid else 'unknown')
                self.assertTrue(self.inspect(Vision=False)['can_start'])
        self.container(self.model, ['blk.0.weight'])
        self.assertEqual(self.inspect()['features']['vision'], 'absent')
        self.assertFalse(self.inspect(Vision=True)['can_start'])

    def test_selected_depth_uses_the_container_training_block(self):
        self.dflash()
        report = self.inspect(SpeculativeMode='dflash2', DraftTokens=3)
        self.assertFalse(report['can_start'])
        self.assertEqual(report['features']['dflash2'], 'present')
        issue = next(x for x in report['checks'] if x['code']=='rad_draft_config')
        self.assertIn('requires 7', issue['detail'])
        self.assertEqual(issue['fix'], 'disable_speculative')
        self.assertTrue(self.inspect(SpeculativeMode='dflash2', DraftTokens=7)['can_start'])
        self.dflash(4)
        self.assertTrue(self.inspect(SpeculativeMode='dflash2', DraftTokens=3)['can_start'])

    def test_metadata_or_filename_without_weights_does_not_claim_dflash(self):
        self.model = self.root/'model-dflash.rad'
        self.dflash(names=('blk.0.weight',))
        report = self.inspect(SpeculativeMode='dflash2', DraftTokens=7)
        self.assertEqual(report['features']['dflash2'], 'absent')
        self.assertFalse(report['can_start'])
        self.assertTrue(self.inspect(SpeculativeMode='none')['can_start'])

    def test_invalid_or_undeclared_draft_weights_are_unverified(self):
        for metadata in ([], [('draft.architectures','DFlash2Model'),
                              ('draft.dflash_config.block_size','8.0')]):
            with self.subTest(metadata=metadata):
                self.container(self.model, ['dflash.fc.weight'], metadata)
                self.assertEqual(self.inspect()['features']['dflash2'], 'unknown')
                self.assertFalse(self.inspect(SpeculativeMode='dflash2', DraftTokens=7)['can_start'])
                self.assertTrue(self.inspect(SpeculativeMode='none')['can_start'])

    def test_mtp_and_native_dflash_priority(self):
        self.container(self.model, ['mtp.fc.weight'], [('mtp_num_hidden_layers','1')])
        report = self.inspect(SpeculativeMode='mtp', DraftTokens=3)
        self.assertTrue(report['can_start'])
        self.assertEqual(report['features']['mtp'], 'present')
        self.assertEqual(report['features']['dflash2'], 'absent')
        self.assertTrue(self.inspect(MtpDrafts=2)['can_start'])
        self.dflash(names=('mtp.fc.weight','dflash.fc.weight'))
        report = self.inspect(SpeculativeMode='mtp', DraftTokens=3)
        self.assertFalse(report['can_start'])
        self.assertTrue(any('prioritizes DFlash' in x['detail'] for x in report['checks']))

    def test_corrupt_directory_and_isolated_cli(self):
        self.dflash()
        request = dict(schema_version=1, parameters=dict(Backend='radiance',
            Model=str(self.model),SpeculativeMode='dflash2',DraftTokens=7))
        run = subprocess.run([sys.executable,'-I',str(ROOT/'scripts/model_health.py')],
            input=json.dumps(request),capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(run.stdout)['features']['dflash2'], 'present')
        self.model.write_bytes(self.model.read_bytes()[:-1])
        self.assertFalse(self.inspect(SpeculativeMode='dflash2',DraftTokens=7)['can_start'])

    def test_draft_depth_is_an_integer_parameter(self):
        for bad in (True, -1, '7', 7.5):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                health.request_parameters(dict(schema_version=1,parameters=dict(
                    Backend='radiance', DraftTokens=bad)))

    def test_embedded_tokenizer_and_template_are_reported(self):
        self.dflash()
        report=self.inspect()
        self.assertEqual(report['features']['tokenizer'],'present')
        self.assertEqual(report['features']['template'],'present')
        self.assertEqual(report['model']['tokenizer_kind'],'BPE')
        self.assertEqual(report['model']['vocab_size'],1)
        self.assertEqual(report['model']['chat_template_bytes'],len('{{ messages }}'))
        self.assertEqual(report['status'],'ready')

    def test_missing_tokenizer_blocks_text_chat(self):
        self.container(self.model,['blk.0.weight'],vocab=False)
        report=self.inspect()
        self.assertFalse(report['can_start'])
        self.assertEqual(report['features']['tokenizer'],'absent')
        self.assertEqual(report['features']['template'],'absent')
        self.assertTrue(any(c['code']=='rad_tokenizer' and c['status']=='error' for c in report['checks']))

    def test_missing_template_explains_fallback_and_selected_override(self):
        self.container(self.model,['blk.0.weight'],template='')
        report=self.inspect()
        self.assertTrue(report['can_start'])
        self.assertEqual(report['status'],'warning')
        self.assertEqual(report['features']['template'],'absent')
        self.assertTrue(any('ChatML' in c['en'] for c in report['checks']))
        external=self.root/'custom.jinja';external.write_text('{{ messages }}',encoding='utf8')
        report=self.inspect(ChatTemplateFile=str(external))
        self.assertEqual(report['features']['template'],'external_ready')
        self.assertEqual(report['status'],'ready')
        external.write_text('',encoding='utf8')
        report=self.inspect(ChatTemplateFile=str(external))
        self.assertFalse(report['can_start'])
        self.assertNotEqual(report['features']['template'],'external_ready')

    def test_invalid_vocab_ranges_and_template_reference_are_blocked(self):
        for corruption in ('section','short','unaligned','token_array','score_array','type_array',
                           'merge_array','step_array','template_ref'):
            with self.subTest(corruption=corruption):
                self.dflash()
                raw=bytearray(self.model.read_bytes());header=struct.Struct('<II30Q')
                h=list(header.unpack_from(raw));voff=h[18]
                if corruption=='section':h[19]=len(raw)
                elif corruption=='short':h[19]=127
                elif corruption=='unaligned':h[18]+=1
                else:
                    vh=struct.Struct('<4I5Q6i2I5Q');v=list(vh.unpack_from(raw,voff))
                    if corruption=='token_array':v[4]=len(raw)+8
                    elif corruption=='score_array':v[5]=len(raw)
                    elif corruption=='type_array':v[6]=len(raw)
                    elif corruption=='merge_array':v[2]=1;v[7]=0
                    elif corruption=='step_array':v[3]=1;v[8]=voff+1
                    else:v[17]=h[9]
                    vh.pack_into(raw,voff,*v)
                header.pack_into(raw,0,*h);self.model.write_bytes(raw)
                self.assertFalse(self.inspect()['can_start'])

    def test_vocab_payload_is_not_read_during_static_inspection(self):
        self.dflash();raw=self.model.read_bytes();h=struct.unpack_from('<II30Q',raw)
        forbidden=(h[18]+128,h[18]+h[19]);original=Path.open;reads=[]
        class Tracked:
            def __init__(self,stream):self.stream=stream
            def __enter__(self):return self
            def __exit__(self,*args):self.stream.close()
            def seek(self,*args):return self.stream.seek(*args)
            def read(self,count=-1):
                begin=self.stream.tell();reads.append((begin,count))
                if count < 0 or not (begin+count<=forbidden[0] or begin>=forbidden[1]):
                    raise AssertionError('Unbounded or vocabulary payload read')
                return self.stream.read(count)
        def opened(path,*args,**kwargs):
            stream=original(path,*args,**kwargs)
            return Tracked(stream) if path==self.model else stream
        with patch.object(Path,'open',opened):report=self.inspect()
        self.assertTrue(report['can_start']);self.assertTrue(reads)

    def test_selected_drafter_reuses_the_bounded_directory_read(self):
        self.dflash()
        reads = []
        original = Path.open
        def opened(path, *args, **kwargs):
            if path == self.model:
                reads.append(path)
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', opened):
            report = self.inspect(SpeculativeMode='dflash2', DraftTokens=7)
        self.assertTrue(report['can_start'])
        self.assertEqual(len(reads), 1)


class PolyStrataInspectionExtensionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def inspect(self, path, backend='llamacpp', **kwargs):
        return health.Inspection(dict(Backend=backend, Model=str(path), **kwargs), self.root).run()

    def test_new_ggml_quant_block_extents_and_fast_string_array_skip(self):
        path = self.root / 'quants.gguf'
        for kind, block, size in [
            (34, 256, 54), (35, 256, 66), (39, 32, 17), (40, 64, 36), (41, 128, 18),
            (44, 16, 2), (45, 16, 4), (46, 16, 6), (47, 16, 8), (48, 16, 10), (49, 16, 12),
            (144, 128, 34), (145, 128, 26), (146, 128, 30), (147, 128, 42), (148, 128, 50), (149, 128, 58),
            (150, 16, 3), (151, 16, 5), (152, 16, 7), (153, 16, 14), (154, 16, 16),
        ]:
            with self.subTest(kind=kind):
                gguf(path, kind=kind, columns=block, payload=b'\0' * size)
                report = self.inspect(path)
                self.assertTrue(report['can_start'])
                self.assertNotIn('gguf_types', [c['code'] for c in report['checks']])
                gguf(path, kind=kind, columns=block, payload=b'\0' * (size - 1))
                self.assertFalse(self.inspect(path)['can_start'])

        def write_str_array_gguf(target, *, truncate=False):
            def s(text):
                raw = text.encode('utf-8')
                return struct.pack('<Q', len(raw)) + raw
            items = ['tok_' + str(i) for i in range(6000)]
            meta = [
                s('general.architecture') + struct.pack('<I', 8) + s('qwen35moe'),
                s('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, len(items)) + b''.join(s(x) for x in items),
                s('tokenizer.ggml.merges') + struct.pack('<IIQ', 9, 8, len(items)) + b''.join(s(x + ' ' + x) for x in items),
            ]
            raw = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, 1, len(meta)))
            for entry in meta:
                raw.extend(entry)
            raw.extend(s('weight') + struct.pack('<IQIQ', 1, 1, 0, 0))
            raw.extend(b'\0' * (-len(raw) % 32) + b'\0' * 4)
            target.write_bytes(bytes(raw[:-10] if truncate else raw))

        write_str_array_gguf(path, truncate=False)
        ok = self.inspect(path, 'polystrata')
        self.assertEqual(ok['status'], 'ready')
        self.assertEqual(ok['features']['tokenizer'], 'present')
        write_str_array_gguf(path, truncate=True)
        self.assertFalse(self.inspect(path, 'polystrata')['can_start'])

    def test_exl3_extended_trellis_block_extents_and_alignment(self):
        path = self.root / 'exl3.gguf'
        # GGML_TYPE_TRL1_5 (150), TRL2_5 (151), TRL3_5 (152), TRL7 (153), TRL8 (154)
        trl_types = [(150, 16, 3), (151, 16, 5), (152, 16, 7), (153, 16, 14), (154, 16, 16)]

        def write_exl3_2d(target, *, kind, dims, payload_len):
            def s(text):
                raw = text.encode('utf-8')
                return struct.pack('<Q', len(raw)) + raw
            desc = [1, 128, 1, 1, 128, 1, 0]
            meta = [
                s('general.architecture') + struct.pack('<I', 8) + s('muse-glimmer'),
                s('trellis.version') + struct.pack('<II', 4, 2),
                s('trellis.codebook') + struct.pack('<II', 4, 1),
                s('trellis.desc.blk.0.attn_q') + struct.pack('<IIQ', 9, 5, len(desc)) + struct.pack(f'<{len(desc)}i', *desc),
                s('trellis.codebook.blk.0.attn_q') + struct.pack('<II', 4, 1),
            ]
            raw = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, 1, len(meta)))
            for entry in meta:
                raw.extend(entry)
            raw.extend(s('blk.0.attn_q.weight') + struct.pack('<I', len(dims)))
            for d in dims:
                raw.extend(struct.pack('<Q', d))
            raw.extend(struct.pack('<IQ', kind, 0))
            raw.extend(b'\0' * (-len(raw) % 32) + b'\0' * payload_len)
            target.write_bytes(bytes(raw))

        for kind, block, size in trl_types:
            with self.subTest(kind=kind):
                # Valid 1D single-block extent
                gguf(path, kind=kind, columns=block, payload=b'\0' * size)
                report = self.inspect(path)
                self.assertEqual(report['status'], 'ready', report)
                self.assertTrue(report['can_start'])
                self.assertNotIn('gguf_types', [c['code'] for c in report['checks']])

                # Truncated 1D payload is rejected
                gguf(path, kind=kind, columns=block, payload=b'\0' * (size - 1))
                trunc = self.inspect(path)
                self.assertFalse(trunc['can_start'])
                self.assertEqual(trunc['status'], 'blocked')
                self.assertTrue(any('Overlapping or truncated GGUF tensor' in c['detail'] for c in trunc['checks']))

                # Misaligned 1D block shape (dims[0] % 16 != 0) is rejected even with excess payload
                for bad_cols in (block - 1, block + 8):
                    gguf(path, kind=kind, columns=bad_cols, payload=b'\0' * (size * 4))
                    misaligned = self.inspect(path)
                    self.assertFalse(misaligned['can_start'])
                    self.assertEqual(misaligned['status'], 'blocked')
                    self.assertTrue(any('Invalid GGUF quantization block shape' in c['detail'] for c in misaligned['checks']))

                # Realistic 2D EXL3 tensor [K=128, N=64] with trellis.version / trellis.codebook / trellis.desc.* metadata
                exact_2d = (128 * 64 // block) * size
                write_exl3_2d(path, kind=kind, dims=(128, 64), payload_len=exact_2d)
                ok_2d = self.inspect(path)
                self.assertEqual(ok_2d['status'], 'ready', ok_2d)
                self.assertTrue(ok_2d['can_start'])
                self.assertNotIn('gguf_types', [c['code'] for c in ok_2d['checks']])

                # Truncated 2D payload is rejected
                write_exl3_2d(path, kind=kind, dims=(128, 64), payload_len=exact_2d - 1)
                trunc_2d = self.inspect(path)
                self.assertFalse(trunc_2d['can_start'])
                self.assertTrue(any('Overlapping or truncated GGUF tensor' in c['detail'] for c in trunc_2d['checks']))

                # Misaligned 2D K dimension (120 % 16 != 0) is rejected
                write_exl3_2d(path, kind=kind, dims=(120, 64), payload_len=exact_2d)
                bad_2d = self.inspect(path)
                self.assertFalse(bad_2d['can_start'])
                self.assertTrue(any('Invalid GGUF quantization block shape' in c['detail'] for c in bad_2d['checks']))

    def test_polystrata_projector_pair_and_speculative_fixes(self):
        vision_worker = self.root / 'strata-vision.exe'
        vision_worker.write_bytes(b'fixture')
        for arch, proj_type, embd in (
            ('gemma4', 'gemma4v', 2816),
            ('inkling2_loop', 'inkling2v', 2304),
            ('qwen35moe', 'qwen3vl_merger', 2048),
        ):
            model = self.root / f'{arch}.gguf'
            proj = self.root / f'mmproj-{arch}.gguf'
            gguf(model, meta={'general.architecture': arch, f'{arch}.embedding_length': embd})
            gguf(proj, meta={
                'general.architecture': 'clip',
                'clip.has_vision_encoder': 1,
                'clip.vision.projector_type': proj_type,
                'clip.vision.projection_dim': embd,
            })
            ok = self.inspect(model, 'polystrata', Vision=True, Mmproj=str(proj), VisionWorker=str(vision_worker))
            self.assertEqual(ok['status'], 'ready', ok)
            pair = next(c for c in ok['checks'] if c['code'] == 'projector_pair')
            self.assertEqual(pair['status'], 'pass')

        gemma = self.root / 'gemma4.gguf'
        wrong_dim = self.root / 'mmproj-wrong-dim.gguf'
        gguf(wrong_dim, meta={
            'general.architecture': 'clip',
            'clip.has_vision_encoder': 1,
            'clip.vision.projector_type': 'gemma4v',
            'clip.vision.projection_dim': 2304,
        })
        bad_dim = self.inspect(gemma, 'polystrata', Vision=True, Mmproj=str(wrong_dim), VisionWorker=str(vision_worker))
        self.assertFalse(bad_dim['can_start'])
        pair = next(c for c in bad_dim['checks'] if c['code'] == 'projector_pair')
        self.assertEqual(pair['status'], 'error')
        self.assertEqual(pair['fix'], 'disable_vision')

        wrong_type = self.root / 'mmproj-wrong-type.gguf'
        gguf(wrong_type, meta={
            'general.architecture': 'clip',
            'clip.has_vision_encoder': 1,
            'clip.vision.projector_type': 'inkling2v',
            'clip.vision.projection_dim': 2816,
        })
        bad_type = self.inspect(gemma, 'polystrata', Vision=True, Mmproj=str(wrong_type), VisionWorker=str(vision_worker))
        self.assertFalse(bad_type['can_start'])
        self.assertEqual(next(c for c in bad_type['checks'] if c['code'] == 'projector_pair')['status'], 'error')

        non_clip = self.root / 'not-clip.gguf'
        gguf(non_clip, meta={'general.architecture': 'gemma4'})
        bad_arch = self.inspect(gemma, 'polystrata', Vision=True, Mmproj=str(non_clip), VisionWorker=str(vision_worker))
        self.assertFalse(bad_arch['can_start'])
        self.assertEqual(next(c for c in bad_arch['checks'] if c['code'] == 'projector_pair')['status'], 'error')

        no_enc = self.root / 'no-enc.gguf'
        gguf(no_enc, meta={'general.architecture': 'clip', 'clip.has_vision_encoder': 0})
        bad_enc = self.inspect(gemma, 'polystrata', Vision=True, Mmproj=str(no_enc), VisionWorker=str(vision_worker))
        self.assertFalse(bad_enc['can_start'])
        self.assertEqual(next(c for c in bad_enc['checks'] if c['code'] == 'projector_pair')['status'], 'error')

        minimal = self.root / 'minimal-clip.gguf'
        gguf(minimal, meta={'general.architecture': 'clip'})
        unk = self.inspect(gemma, 'polystrata', Vision=True, Mmproj=str(minimal), VisionWorker=str(vision_worker))
        self.assertTrue(unk['can_start'])
        self.assertEqual(unk['status'], 'warning')
        self.assertEqual(next(c for c in unk['checks'] if c['code'] == 'projector_pair')['status'], 'unknown')

        gemma_mtp = self.inspect(gemma, 'polystrata', SpeculativeMode='mtp')
        self.assertEqual(next(c for c in gemma_mtp['checks'] if c['code'] == 'gemma_mtp_unsupported')['fix'], 'disable_speculative')
        inkling_draft = self.inspect(self.root / 'inkling2_loop.gguf', 'polystrata', SpeculativeMode='mtp')
        self.assertEqual(next(c for c in inkling_draft['checks'] if c['code'] == 'inkling_draft')['fix'], 'disable_speculative')

    def test_polystrata_external_tokenizer_pairing(self):
        model = self.root / 'gemma.gguf'
        def write_tok_gguf(target):
            def s(text):
                raw = text.encode('utf-8')
                return struct.pack('<Q', len(raw)) + raw
            meta = [
                s('general.architecture') + struct.pack('<I', 8) + s('gemma4'),
                s('tokenizer.ggml.model') + struct.pack('<I', 8) + s('gemma4'),
                s('tokenizer.ggml.bos_token_id') + struct.pack('<II', 4, 2),
                s('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, 3) + s('a') + s('b') + s('c'),
                s('tokenizer.ggml.merges') + struct.pack('<IIQ', 9, 8, 2) + s('a b') + s('b c'),
            ]
            raw = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, 1, len(meta)))
            for entry in meta:
                raw.extend(entry)
            raw.extend(s('weight') + struct.pack('<IQIQ', 1, 1, 0, 0))
            raw.extend(b'\0' * (-len(raw) % 32) + b'\0' * 4)
            target.write_bytes(bytes(raw))

        write_tok_gguf(model)
        tok_dir = self.root / 'tok'
        tok_dir.mkdir()
        for name in ('vocab.json', 'merges.json', 'token_type.json', 'chat_template.jinja'):
            (tok_dir / name).write_text('{}', encoding='utf-8')
        cfg = {'model': 'gemma4', 'pre': 'gemma4', 'vocab_size': 3, 'n_merges': 2,
               'special_ids': {'tokenizer.ggml.bos_token_id': 2}}
        (tok_dir / 'tokenizer.json').write_text(json.dumps(cfg), encoding='utf-8')
        ok = self.inspect(model, 'polystrata', Tokenizer=str(tok_dir))
        self.assertEqual(ok['status'], 'ready', ok)
        self.assertEqual(next(c for c in ok['checks'] if c['code'] == 'tokenizer_pair')['status'], 'pass')

        for bad_patch in (
            {'vocab_size': 999},
            {'n_merges': 999},
            {'model': 'gpt2'},
            {'pre': 'qwen35'},
            {'special_ids': {'tokenizer.ggml.bos_token_id': 9}},
        ):
            bad_cfg = {**cfg, **bad_patch}
            (tok_dir / 'tokenizer.json').write_text(json.dumps(bad_cfg), encoding='utf-8')
            res = self.inspect(model, 'polystrata', Tokenizer=str(tok_dir))
            self.assertFalse(res['can_start'], bad_patch)
            check = next(c for c in res['checks'] if c['code'] == 'tokenizer_pair')
            self.assertEqual(check['status'], 'error')
            self.assertEqual(check['fix'], 'clear_tokenizer')

        (tok_dir / 'tokenizer.json').write_text('{broken', encoding='utf-8')
        corrupt = self.inspect(model, 'polystrata', Tokenizer=str(tok_dir))
        self.assertFalse(corrupt['can_start'])
        self.assertEqual(next(c for c in corrupt['checks'] if c['code'] == 'tokenizer_pair')['fix'], 'clear_tokenizer')

    def test_polystrata_worker_capabilities_checked_for_all_architectures(self):
        spec = importlib.util.spec_from_file_location('health_console', ROOT / 'scripts/local-console.py')
        console = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(console)
        controller = console.Controller(ROOT, self.root / 'state', 18299)
        controller.backends = ['polystrata']
        worker = self.root / 'strata-poly.exe'
        worker.write_bytes(b'fixture')
        caps = {
            'model_architectures': ['qwen35moe', 'gemma4', 'inkling2_loop', 'qwen4exp'],
            'model_kv_formats': {
                'qwen35moe': ['f16', 'q8_0'],
                'qwen4exp': ['f16', 'q8_0', 'nvfp4'],
                'gemma4': ['f16', 'int8', 'int8k'],
                'inkling2_loop': ['f16', 'fp8', 'q8_0'],
            },
            'inkling2_vision': True,
            'inkling2_multi_session': True,
            'inkling2_dspark': True,
            'inkling2_dspark_batch': True,
        }
        for arch, kv in (('qwen35moe', 'q8_0'), ('qwen4exp', 'q8_0'), ('qwen4exp', 'nvfp4'), ('gemma4', 'int8k'), ('inkling2_loop', 'fp8'), ('inkling2', 'q8_0')):
            model = self.root / f'{arch}.gguf'
            gguf(model, meta={'general.architecture': arch})
            report = self.inspect(model, 'polystrata', KvType=kv)
            params = {'Backend': 'polystrata', 'Model': str(model), 'Worker': str(worker), 'KvType': kv}
            with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps(report))), patch.object(
                    controller, 'worker_capabilities', return_value=caps):
                result = controller.inspect_model({'schema_version': 1, 'parameters': params})
            self.assertTrue(result['can_start'], result)
            self.assertEqual(next(c for c in result['checks'] if c['code'] == 'worker_capabilities')['status'], 'pass')

        qwen4 = self.root / 'qwen4exp.gguf'
        for fmt in ('sk4v4', 'sk4v2'):
            report = self.inspect(qwen4, 'polystrata', KvType=fmt)
            for serve in (True, False):
                worker_caps = dict(caps, model_kv_formats={'qwen4exp': ['q8_0', fmt]},
                                   qwen4_sealkv={'serve': serve})
                with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                        [], 0, stdout=json.dumps(report))), patch.object(
                        controller, 'worker_capabilities', return_value=worker_caps):
                    result = controller.inspect_model({'schema_version': 1, 'parameters': {
                        'Backend': 'polystrata', 'Model': str(qwen4), 'Worker': str(worker), 'KvType': fmt}})
                self.assertEqual(result['can_start'], serve, result)
                self.assertEqual(fmt in result['model']['kv_types'], serve)

        report = self.inspect(qwen4, 'polystrata', KvType='nvfp4')
        for old_worker in ({'model_architectures': ['qwen4exp']},
                           {'model_kv_formats': {'qwen4exp': ['f16', 'q8_0']}}):
            with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps(report))), patch.object(
                    controller, 'worker_capabilities', return_value=old_worker):
                blocked = controller.inspect_model({'schema_version': 1, 'parameters': {
                    'Backend': 'polystrata', 'Model': str(qwen4), 'Worker': str(worker), 'KvType': 'nvfp4'}})
            self.assertFalse(blocked['can_start'])
            self.assertNotIn('nvfp4', blocked['model']['kv_types'])
            self.assertIn('poly_worker_kv', {c['code'] for c in blocked['checks']})

        gemma = self.root / 'gemma4.gguf'
        report = self.inspect(gemma, 'polystrata', KvType='int8k')
        old_caps = {'model_architectures': ['qwen35moe'], 'model_kv_formats': {'qwen35moe': ['f16', 'q8_0']}}
        with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                [], 0, stdout=json.dumps(report))), patch.object(
                controller, 'worker_capabilities', return_value=old_caps):
            blocked = controller.inspect_model({'schema_version': 1, 'parameters': {
                'Backend': 'polystrata', 'Model': str(gemma), 'Worker': str(worker), 'KvType': 'int8k'}})
        self.assertFalse(blocked['can_start'])
        self.assertIn('poly_worker_arch', {c['code'] for c in blocked['checks'] if c['status'] == 'error'})

        narrow_caps = {'model_architectures': ['gemma4'], 'model_kv_formats': {'gemma4': ['f16']}}
        with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess(
                [], 0, stdout=json.dumps(report))), patch.object(
                controller, 'worker_capabilities', return_value=narrow_caps):
            kv_blocked = controller.inspect_model({'schema_version': 1, 'parameters': {
                'Backend': 'polystrata', 'Model': str(gemma), 'Worker': str(worker), 'KvType': 'int8k'}})
        self.assertFalse(kv_blocked['can_start'])
        self.assertIn('poly_worker_kv', {c['code'] for c in kv_blocked['checks'] if c['status'] == 'error'})
        self.assertEqual(kv_blocked['model']['kv_types'], ['f16'])
        reason = next(c for c in kv_blocked['checks'] if c['code'] == 'poly_worker_kv')
        self.assertIn('KV=int8k', reason['detail'])
        self.assertIn('f16', reason['detail'])

    def test_polystrata_extracts_template_and_arch_reasoning_efforts(self):
        ink_tpl = '{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}{{ reasoning_effort }}'
        ink_model = self.root / 'inkling.gguf'
        gguf(ink_model, meta={'general.architecture': 'inkling2_loop', 'tokenizer.chat_template': ink_tpl})
        ink_report = self.inspect(ink_model, 'polystrata', KvType='fp8')
        self.assertEqual(ink_report['model']['reasoning_efforts'], ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'])
        self.assertEqual(ink_report['model']['reasoning_effort_source'], 'template')
        self.assertEqual(ink_report['model']['default_reasoning_effort'], 'medium')
        self.assertEqual(ink_report['model']['reasoning_effort_coeffs']['medium'], 0.4)
        self.assertEqual(ink_report['model']['reasoning_effort_coeffs']['xhigh'], 0.99)

        qwen_tpl = '{%- if enable_thinking is defined and enable_thinking is false -%}off{%- endif -%}'
        qwen_model = self.root / 'qwen.gguf'
        gguf(qwen_model, meta={'general.architecture': 'qwen35moe', 'tokenizer.chat_template': qwen_tpl})
        qwen_report = self.inspect(qwen_model, 'polystrata', KvType='q8_0')
        self.assertEqual(qwen_report['model']['reasoning_efforts'], ['low', 'medium', 'xhigh'])
        self.assertEqual(qwen_report['model']['reasoning_effort_source'], 'backend')
        self.assertEqual(qwen_report['model']['default_reasoning_effort'], 'medium')

        gemma_model = self.root / 'gemma_tpl.gguf'
        gguf(gemma_model, meta={'general.architecture': 'gemma4', 'tokenizer.chat_template': qwen_tpl})
        gemma_report = self.inspect(gemma_model, 'polystrata', KvType='int8')
        self.assertEqual(gemma_report['model']['reasoning_efforts'], [])
        self.assertEqual(gemma_report['model']['default_reasoning_effort'], '')

        override = self.root / 'custom.jinja'
        override.write_text('{% if reasoning_effort == "low" %}A{% elif reasoning_effort == "medium" %}B{% endif %}', encoding='utf-8')
        override_report = self.inspect(qwen_model, 'polystrata', KvType='q8_0', ChatTemplateFile=str(override))
        self.assertEqual(override_report['model']['reasoning_efforts'], ['low', 'medium'])
        self.assertEqual(override_report['model']['reasoning_effort_source'], 'template')

        # Generic *_effort_map extraction (e.g. reasoning_effort_map)
        map_tpl = (
            "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}\n"
            "{%- set _effort = reasoning_effort | default('xhigh', true) -%}\n"
            "Reasoning strength: {{ reasoning_effort_map.get(_effort, 512) }}.\n"
        )
        map_model = self.root / 'muse_like.gguf'
        gguf(map_model, meta={'general.architecture': 'qwen3moe', 'tokenizer.chat_template': map_tpl})
        map_report = self.inspect(map_model, 'llamacpp')
        self.assertEqual(map_report['model']['reasoning_efforts'], ['low', 'medium', 'high', 'xhigh'])
        self.assertEqual(map_report['model']['reasoning_effort_source'], 'template')
        self.assertEqual(map_report['model']['default_reasoning_effort'], 'xhigh')
        self.assertEqual(map_report['model']['reasoning_effort_coeffs'], {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512})

        # Effort map without explicit default() still falls back to medium
        map_no_default = "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
        gguf(map_model, meta={'general.architecture': 'qwen3moe', 'tokenizer.chat_template': map_no_default})
        self.assertEqual(self.inspect(map_model, 'llamacpp')['model']['default_reasoning_effort'], 'medium')

        # Conditional template with default('high', true)
        cond_tpl = (
            "{%- set e = reasoning_effort | default('high', true) -%}"
            "{%- if reasoning_effort == 'low' %}L{% elif reasoning_effort == 'high' %}H{% endif %}"
        )
        cond_model = self.root / 'cond_default_bool.gguf'
        gguf(cond_model, meta={'general.architecture': 'qwen3', 'tokenizer.chat_template': cond_tpl})
        cond_report = self.inspect(cond_model, 'llamacpp')
        self.assertEqual(cond_report['model']['reasoning_efforts'], ['low', 'high'])
        self.assertEqual(cond_report['model']['default_reasoning_effort'], 'high')

    def test_qwen4exp_shards_types_efforts_and_draft_guard(self):
        def s(text):
            raw = text.encode('utf-8')
            return struct.pack('<Q', len(raw)) + raw
        qwen4_tpl = '{{ reasoning_effort | default("high") }} {% if reasoning_effort == "xhigh" %}X{% elif reasoning_effort == "high" %}H{% elif reasoning_effort == "low" %}L{% endif %}'
        p1 = self.root / 'qwen4-00001-of-00002.gguf'
        p2 = self.root / 'qwen4-00002-of-00002.gguf'
        # Shard 1: Q2_0 (kind=42, 64 elems = 18 B), carries general.architecture
        gguf(p1, meta={'general.architecture': 'qwen4exp', 'split.no': 0, 'split.count': 2,
                       'split.tensors.count': 2, 'tokenizer.chat_template': qwen4_tpl},
             tensor='t1', kind=42, columns=64, payload=b'\0' * 18)
        # Shard 2: U8 (kind=43, 1 elem = 1 B), omits general.architecture intentionally
        raw2 = (struct.pack('<4sIQQ', b'GGUF', 3, 1, 3)
                + s('split.no') + struct.pack('<IQ', 10, 1)
                + s('split.count') + struct.pack('<IQ', 10, 2)
                + s('split.tensors.count') + struct.pack('<IQ', 10, 2)
                + s('t2') + struct.pack('<IQIQ', 1, 1, 43, 0))
        raw2 += b'\0' * (-len(raw2) % 32) + b'\0'
        p2.write_bytes(raw2)
        report = self.inspect(p1, 'polystrata', KvType='q8_0')
        self.assertTrue(report['can_start'], report)
        self.assertEqual(report['model']['architecture'], 'qwen4exp')
        self.assertEqual(report['model']['kv_types'], ['f16', 'q8_0', 'nvfp4', 'sk4v4', 'sk4v2'])
        self.assertEqual(report['model']['reasoning_efforts'], ['low', 'high', 'xhigh'])
        self.assertEqual(report['model']['default_reasoning_effort'], 'high')
        self.assertNotIn('gguf_types', {c['code'] for c in report['checks']})

        draft = self.root / 'draft.gguf'
        gguf(draft, meta={'general.architecture': 'dflash'})
        blocked = self.inspect(p1, 'polystrata', KvType='q8_0', DraftModel=str(draft))
        self.assertFalse(blocked['can_start'])
        self.assertIn('qwen4_draft_model_unsupported', {c['code'] for c in blocked['checks'] if c['status'] == 'error'})

        # Valid external homogeneous Qwen4 MTP GGUF (both blk.<n_layer> and standalone blk.0) overrides embedded MTP
        q4_with_mtp = self.root / 'qwen4-embedded.gguf'
        gguf(q4_with_mtp, meta={'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 41,
                                'qwen4exp.nextn_predict_layers': 1},
             tensors=('blk.0.attn_q.weight', 'blk.40.nextn.eh_proj.weight'))
        for name, tensor_name in (('q4-mtp-blk40.gguf', 'blk.40.nextn.eh_proj.weight'),
                                  ('q4-mtp-blk0.gguf', 'blk.0.nextn.eh_proj.weight')):
            ext = self.root / name
            gguf(ext, meta={'general.architecture': 'qwen4exp'}, tensor=tensor_name)
            ok = self.inspect(q4_with_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='mtp', DraftTokens=2,
                              DraftModel=str(ext))
            self.assertTrue(ok['can_start'], ok)
            self.assertEqual(ok['features']['mtp'], 'external')
            self.assertIn('poly_external_mtp', {c['code'] for c in ok['checks'] if c['status'] == 'pass'})

        # External MTP GGUF missing nextn.eh_proj.weight or carrying private embed/head is rejected
        no_nextn = self.root / 'q4-no-nextn.gguf'
        gguf(no_nextn, meta={'general.architecture': 'qwen4exp'}, tensor='blk.0.attn_q.weight')
        bad_missing = self.inspect(q4_with_mtp, 'polystrata', KvType='q8_0', DraftModel=str(no_nextn))
        self.assertFalse(bad_missing['can_start'])
        self.assertIn('qwen4_draft_model_unsupported', {c['code'] for c in bad_missing['checks'] if c['status'] == 'error'})

        priv_head = self.root / 'q4-priv-head.gguf'
        raw_priv = (struct.pack('<4sIQQ', b'GGUF', 3, 2, 1)
                    + s('general.architecture') + struct.pack('<I', 8) + s('qwen4exp')
                    + s('blk.0.nextn.eh_proj.weight') + struct.pack('<IQIQ', 1, 4, 0, 0)
                    + s('blk.0.nextn.embed_tokens.weight') + struct.pack('<IQIQ', 1, 4, 0, 32))
        raw_priv += b'\0' * (-len(raw_priv) % 32) + b'\0' * 64
        priv_head.write_bytes(raw_priv)
        bad_priv = self.inspect(q4_with_mtp, 'polystrata', KvType='q8_0', DraftModel=str(priv_head))
        self.assertFalse(bad_priv['can_start'])
        self.assertIn('poly_external_mtp_private_head', {c['code'] for c in bad_priv['checks'] if c['status'] == 'error'})

        # Qwen3.5 MoE also accepts external homogeneous MTP GGUF overriding embedded MTP
        q35_model = self.root / 'q35.gguf'
        gguf(q35_model, meta={'general.architecture': 'qwen35moe', 'qwen35moe.block_count': 41,
                              'qwen35moe.nextn_predict_layers': 1},
             tensors=('blk.0.attn_q.weight', 'blk.40.nextn.eh_proj.weight'))
        q35_ext = self.root / 'q35-mtp.gguf'
        gguf(q35_ext, meta={'general.architecture': 'qwen35moe'}, tensor='blk.0.nextn.eh_proj.weight')
        ok_q35 = self.inspect(q35_model, 'polystrata', KvType='q8_0', SpeculativeMode='mtp', DraftTokens=2,
                              DraftModel=str(q35_ext))
        self.assertTrue(ok_q35['can_start'], ok_q35)
        self.assertEqual(ok_q35['features']['mtp'], 'external')
        self.assertIn('poly_external_mtp', {c['code'] for c in ok_q35['checks'] if c['status'] == 'pass'})

    def test_polystrata_vision_overlay_health_checks(self):
        model = self.root / 'qwen4.gguf'
        projector = self.root / 'mmproj-F16.gguf'
        gguf(model, meta={'general.architecture': 'qwen4exp', 'qwen4exp.embedding_length': 2048})
        gguf(projector, meta={'general.architecture': 'clip', 'clip.has_vision_encoder': 1,
                              'clip.projector_type': 'qwen3vl_merger', 'clip.vision.projection_dim': 2048})
        cuda_dir = self.root / 'cuda_worker'
        cuda_dir.mkdir()
        cuda_worker = cuda_dir / 'strata-poly.exe'
        cuda_vision = cuda_dir / 'strata-vision.exe'
        cuda_worker.write_bytes(b'fixture')
        cuda_vision.write_bytes(b'fixture')
        nvidia_gpu = 'GPU-00000000-0000-0000-0000-000000000001'

        # Single NVIDIA CUDA GPU passes with poly_vision_overlay
        ok = self.inspect(model, 'polystrata', Worker=str(cuda_worker), Gpu=nvidia_gpu, KvType='q8_0',
                          Vision=True, VisionResidency='overlay', Mmproj=str(projector))
        self.assertTrue(ok['can_start'], ok)
        self.assertIn('poly_vision_overlay', {c['code'] for c in ok['checks'] if c['status'] == 'pass'})

        # Multi-GPU blocked
        multi = self.inspect(model, 'polystrata', Worker=str(cuda_worker),
                             Gpu=nvidia_gpu + ',GPU-00000000-0000-0000-0000-000000000002', KvType='q8_0',
                             Vision=True, VisionResidency='overlay', Mmproj=str(projector))
        self.assertFalse(multi['can_start'])
        self.assertIn('poly_vision_overlay_multigpu', {c['code'] for c in multi['checks'] if c['status'] == 'error'})

        # Layerwise support is checked against the selected CUDA worker.
        lw = self.inspect(model, 'polystrata', Worker=str(cuda_worker), Gpu=nvidia_gpu, KvType='q8_0',
                          RecallStrategy='layerwise', Vision=True, VisionResidency='overlay', Mmproj=str(projector))
        self.assertTrue(lw['can_start'], lw['checks'])
        self.assertTrue(lw['model']['vision_overlay_supported'])

        # AMD HIP (via DLL, RocmPath, HIP UUID, or strata-vision-hip.exe) blocked
        hip_dir = self.root / 'hip_worker_overlay'
        (hip_dir / 'rocm' / 'bin').mkdir(parents=True)
        (hip_dir / 'rocm' / 'bin' / 'amdhip64_7.dll').write_bytes(b'fixture')
        hip_worker = hip_dir / 'strata-poly.exe'
        hip_vision = hip_dir / 'strata-vision-hip.exe'
        hip_worker.write_bytes(b'fixture')
        hip_vision.write_bytes(b'fixture')
        for label, extra in (
            ('hip_dll', {'Worker': str(hip_worker), 'Gpu': nvidia_gpu}),
            ('rocm_path', {'Worker': str(cuda_worker), 'Gpu': nvidia_gpu, 'RocmPath': str(hip_dir / 'rocm')}),
            ('hip_uuid', {'Worker': str(cuda_worker), 'Gpu': 'GPU-' + 'a' * 32}),
            ('hip_vision_exe', {'Worker': str(cuda_worker), 'Gpu': nvidia_gpu, 'VisionWorker': str(hip_vision)}),
        ):
            with self.subTest(label=label):
                bad = self.inspect(model, 'polystrata', KvType='q8_0', Vision=True, VisionResidency='overlay',
                                   Mmproj=str(projector), **extra)
                self.assertFalse(bad['can_start'], bad)
                self.assertIn('poly_vision_overlay_hip', {c['code'] for c in bad['checks'] if c['status'] == 'error'})

    def test_polystrata_qwen4_dflash2_pair_and_corruption(self):
        target = self.root / 'qwen4.gguf'
        gguf(target, meta={'general.architecture': 'qwen4exp', 'qwen4exp.embedding_length': 2048,
                           'qwen4exp.block_count': 41})
        draft = self.root / 'model.safetensors'
        header = json.dumps({'fc.weight': {'shape': [2048, 10240], 'data_offsets': [0, 4]}}).encode()
        draft.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(4))
        config = self.root / 'config.json'
        options = dict(KvType='q8_0', SpeculativeMode='dflash2', DraftTokens=5, DraftModel=str(draft))
        self.assertEqual(self.inspect(target, 'polystrata', **options)['features']['dflash2'], 'invalid')
        cfg = {'architectures': ['DFlash2DraftModel'], 'hidden_size': 2048, 'block_size': 8,
               'dflash_config': {'target_layer_ids': [19, 23, 27, 31, 35]}}
        config.write_text(json.dumps(cfg), encoding='utf8')
        report = self.inspect(target, 'polystrata', **options)
        self.assertEqual(report['features']['dflash2'], 'present')
        self.assertFalse(any(c['status'] == 'error' for c in report['checks']), report['checks'])
        for change in ({'hidden_size': 512}, {'block_size': 16}, {'architectures': ['DMTP']},
                       {'dflash_config': {'target_layer_ids': [42]}}):
            config.write_text(json.dumps({**cfg, **change}), encoding='utf8')
            with self.assertRaises(ValueError):
                health.validate_polystrata_dflash2('qwen4exp', {}, draft)
        config.write_text(json.dumps(cfg), encoding='utf8')
        draft.write_bytes(draft.read_bytes()[:-1])
        self.assertEqual(self.inspect(target, 'polystrata', **options)['features']['dflash2'], 'invalid')

    def test_polystrata_qwen4_dmtp_validation(self):
        q4_with_mtp = self.root / 'qwen4-mtp.gguf'
        gguf(q4_with_mtp, meta={'general.architecture': 'qwen4exp', 'qwen4exp.embedding_length': 2048,
                                'qwen4exp.block_count': 41, 'qwen4exp.nextn_predict_layers': 1},
             tensors=('blk.0.attn_q.weight', 'blk.40.nextn.eh_proj.weight'))
        q4_no_mtp = self.root / 'qwen4-plain.gguf'
        gguf(q4_no_mtp, meta={'general.architecture': 'qwen4exp', 'qwen4exp.embedding_length': 2048,
                              'qwen4exp.block_count': 40})
        ext_mtp = self.root / 'mtp-qwen4.gguf'
        gguf(ext_mtp, meta={'general.architecture': 'qwen4exp'}, tensor='blk.0.nextn.eh_proj.weight')
        dmtp_dir = self.root / 'dmtp'
        dmtp_dir.mkdir()
        (dmtp_dir / 'config.json').write_text(json.dumps({
            'architectures': ['DFlash2DraftModel'],
            'hidden_size': 2048,
            'block_size': 8,
            'dflash_config': {'mtp_prefix': True, 'mtp': True},
        }), encoding='utf-8')
        (dmtp_dir / 'model.safetensors').write_bytes(b'{}')

        # request_parameters accepts DraftScreen/Leviathan booleans and rejects non-bool values
        poly = health.request_parameters({
            'schema_version': 1,
            'parameters': {
                'Backend': 'polystrata', 'SpeculativeMode': 'dmtp', 'DraftTokens': 7,
                'DmtpDir': 'auto', 'DmtpWeights': 'auto', 'DraftScreen': False, 'Leviathan': True,
            },
        })
        self.assertIs(poly['DraftScreen'], False)
        self.assertIs(poly['Leviathan'], True)
        for bad in ({'DraftScreen': 'false'}, {'DraftScreen': 1}, {'Leviathan': 'true'}, {'Leviathan': 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                health.request_parameters({'schema_version': 1, 'parameters': {'Backend': 'polystrata', **bad}})

        # Embedded MTP + valid DMTP directory + UI checkbox booleans passes
        ok = self.inspect(q4_with_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='dmtp', DraftTokens=7,
                          DmtpDir=str(dmtp_dir), DmtpWeights='auto', DraftScreen=False, Leviathan=True)
        self.assertTrue(ok['can_start'], ok)
        self.assertEqual(ok['features'].get('dmtp'), 'present')
        self.assertIn('poly_dmtp', {c['code'] for c in ok['checks'] if c['status'] == 'pass'})

        # External MTP GGUF + DMTP directory on a plain Qwen4 GGUF passes
        ok_ext = self.inspect(q4_no_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='dmtp', DraftTokens=7,
                              DraftModel=str(ext_mtp), DmtpDir=str(dmtp_dir))
        self.assertTrue(ok_ext['can_start'], ok_ext)
        self.assertEqual(ok_ext['features'].get('mtp'), 'external')
        self.assertEqual(ok_ext['features'].get('dmtp'), 'present')

        # Plain Qwen4 without embedded or external MTP rejects DMTP
        no_mtp = self.inspect(q4_no_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='dmtp', DraftTokens=7,
                              DmtpDir=str(dmtp_dir))
        self.assertFalse(no_mtp['can_start'])
        self.assertIn('poly_dmtp_requires_mtp', {c['code'] for c in no_mtp['checks'] if c['status'] == 'error'})

        # Geometry mismatch is rejected
        bad_geo_dir = self.root / 'other' / 'dmtp_bad_geo'
        bad_geo_dir.mkdir(parents=True)
        (bad_geo_dir / 'config.json').write_text(json.dumps({
            'hidden_size': 4096, 'dflash_config': {'mtp_prefix': True},
        }), encoding='utf-8')
        (bad_geo_dir / 'model.safetensors').write_bytes(b'{}')
        bad_geo = self.inspect(q4_with_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='dmtp', DraftTokens=7,
                               DmtpDir=str(bad_geo_dir))
        self.assertFalse(bad_geo['can_start'])
        self.assertIn('poly_dmtp_geometry_mismatch', {c['code'] for c in bad_geo['checks'] if c['status'] == 'error'})

        # Non-Qwen4 architecture rejects DMTP
        q35 = self.root / 'q35.gguf'
        gguf(q35, meta={'general.architecture': 'qwen35moe'})
        bad_arch = self.inspect(q35, 'polystrata', KvType='q8_0', SpeculativeMode='dmtp', DraftTokens=7,
                                DmtpDir=str(dmtp_dir))
        self.assertFalse(bad_arch['can_start'])
        self.assertIn('poly_dmtp_arch_unsupported', {c['code'] for c in bad_arch['checks'] if c['status'] == 'error'})

        # Auto discovery finds adjacent dmtp/, and gracefully warns/falls back when absent
        ok_auto = self.inspect(q4_with_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='dmtp', DraftTokens=7,
                               DmtpDir='auto')
        self.assertTrue(ok_auto['can_start'], ok_auto)
        self.assertEqual(ok_auto['features'].get('dmtp'), 'present')
        (dmtp_dir / 'model.safetensors').unlink()
        auto_fallback = self.inspect(q4_with_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='dmtp', DraftTokens=7,
                                     DmtpDir='auto')
        self.assertTrue(auto_fallback['can_start'], auto_fallback)
        self.assertIn('poly_dmtp_auto_fallback', {c['code'] for c in auto_fallback['checks'] if c['status'] == 'warning'})

    def test_polystrata_passive_vision_auto_detection(self):
        model_dir = self.root / 'qwen4_vis'
        model_dir.mkdir()
        model = model_dir / 'qwen4.gguf'
        gguf(model, meta={'general.architecture': 'qwen4exp', 'qwen4exp.embedding_length': 2048})
        proj = model_dir / 'mmproj-F16.gguf'
        gguf(proj, meta={'general.architecture': 'clip', 'clip.has_vision_encoder': 1,
                         'clip.projector_type': 'qwen3vl_merger', 'clip.vision.projection_dim': 2048})
        cuda_dir = self.root / 'cuda_bin'
        cuda_dir.mkdir()
        cuda_worker = cuda_dir / 'strata-poly.exe'
        cuda_worker.write_bytes(b'worker')
        # Missing strata-vision.exe -> passive probe stays external, never errors
        no_vworker = self.inspect(model, 'polystrata', KvType='q8_0', Vision=False,
                                  Worker=str(cuda_worker), Gpu='GPU-00000000-0000-0000-0000-000000000001')
        self.assertTrue(no_vworker['can_start'], no_vworker)
        self.assertEqual(no_vworker['features']['vision'], 'external')
        self.assertFalse(no_vworker['model'].get('vision_auto_ready'))

        # Present strata-vision.exe + matching mmproj -> vision_auto_ready + overlay supported on single NVIDIA GPU
        (cuda_dir / 'strata-vision.exe').write_bytes(b'vision')
        ready = self.inspect(model, 'polystrata', KvType='q8_0', Vision=False,
                             Worker=str(cuda_worker), Gpu='GPU-00000000-0000-0000-0000-000000000001')
        self.assertTrue(ready['can_start'], ready)
        self.assertEqual(ready['features']['vision'], 'present')
        self.assertTrue(ready['model'].get('vision_auto_ready'))
        self.assertTrue(ready['model'].get('vision_overlay_supported'))
        self.assertEqual(ready['model'].get('mmproj'), str(proj))

        # AMD HIP worker -> vision_auto_ready=True but vision_overlay_supported=False
        hip_dir = self.root / 'hip_bin'
        hip_dir.mkdir()
        hip_worker = hip_dir / 'strata-poly.exe'
        hip_worker.write_bytes(b'worker')
        (hip_dir / 'amdhip64_7.dll').write_bytes(b'hip')
        (hip_dir / 'strata-vision.exe').write_bytes(b'vision')
        hip_ready = self.inspect(model, 'polystrata', KvType='q8_0', Vision=False,
                                 Worker=str(hip_worker), Gpu='GPU-00000000000000000000000000000001')
        self.assertTrue(hip_ready['can_start'], hip_ready)
        self.assertTrue(hip_ready['model'].get('vision_auto_ready'))
        self.assertFalse(hip_ready['model'].get('vision_overlay_supported'))

        # Incompatible mmproj (wrong projection_dim) -> passive probe stays external and never blocks text launch
        bad_dir = self.root / 'qwen4_bad_vis'
        bad_dir.mkdir()
        bad_model = bad_dir / 'qwen4.gguf'
        gguf(bad_model, meta={'general.architecture': 'qwen4exp', 'qwen4exp.embedding_length': 2048})
        gguf(bad_dir / 'mmproj-wrong.gguf', meta={'general.architecture': 'clip', 'clip.has_vision_encoder': 1,
                                                  'clip.projector_type': 'qwen3vl_merger', 'clip.vision.projection_dim': 4096})
        bad_probe = self.inspect(bad_model, 'polystrata', KvType='q8_0', Vision=False,
                                 Worker=str(cuda_worker), Gpu='GPU-00000000-0000-0000-0000-000000000001')
        self.assertTrue(bad_probe['can_start'], bad_probe)
        self.assertEqual(bad_probe['features']['vision'], 'external')
        self.assertFalse(bad_probe['model'].get('vision_auto_ready'))

        # Ambiguous multiple mmproj files -> passive probe stays external
        gguf(model_dir / 'mmproj-BF16.gguf', meta={'general.architecture': 'clip', 'clip.has_vision_encoder': 1,
                                                   'clip.projector_type': 'qwen3vl_merger', 'clip.vision.projection_dim': 2048})
        ambig = self.inspect(model, 'polystrata', KvType='q8_0', Vision=False,
                             Worker=str(cuda_worker), Gpu='GPU-00000000-0000-0000-0000-000000000001')
        self.assertTrue(ambig['can_start'], ambig)
        self.assertEqual(ambig['features']['vision'], 'external')
        self.assertFalse(ambig['model'].get('vision_auto_ready'))

    def test_companion_draft_and_mmproj_blocked_as_main_model_and_no_self_match(self):
        # 1. mmproj / clip selected as Model is blocked and NEVER self-matches when Vision=True
        mmproj = self.root / 'mmproj-F16.gguf'
        gguf(mmproj, meta={'general.architecture': 'clip', 'general.type': 'mmproj',
                           'clip.has_vision_encoder': 1, 'clip.vision.projection_dim': 2048})
        for backend in ('llamacpp', 'polystrata'):
            for vision in (False, True):
                res = self.inspect(mmproj, backend, Vision=vision)
                self.assertFalse(res['can_start'], (backend, vision, res))
                self.assertEqual(res['status'], 'blocked')
                codes = {c['code'] for c in res['checks'] if c['status'] == 'error'}
                self.assertIn('model_is_mmproj', codes)
                self.assertNotIn('projector_pair', {c['code'] for c in res['checks']})
                self.assertFalse(res['model'].get('vision_auto_ready'))

        # 2. dflash draft selected as Model is blocked
        df = self.root / 'dflash-glimmer.gguf'
        gguf(df, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656})
        for backend in ('llamacpp', 'polystrata'):
            res = self.inspect(df, backend)
            self.assertFalse(res['can_start'])
            self.assertIn('model_is_draft', {c['code'] for c in res['checks'] if c['status'] == 'error'})
            self.assertFalse(res['model'].get('vision_auto_ready'))

        # 3. External nextn-only MTP GGUF (even WITH token_embd.weight & output.weight, like mtp-Qwen4) is blocked
        mtp_only = self.root / 'mtp-Qwen4-35B-A3B-Q8_0.gguf'
        gguf(mtp_only, meta={'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 41,
                             'qwen4exp.nextn_predict_layers': 1},
             tensors=('token_embd.weight', 'output.weight', 'blk.40.attn_q.weight', 'blk.40.nextn.eh_proj.weight'))
        for backend in ('llamacpp', 'polystrata'):
            res = self.inspect(mtp_only, backend, KvType='q8_0')
            self.assertFalse(res['can_start'], (backend, res))
            self.assertIn('model_is_mtp_draft', {c['code'] for c in res['checks'] if c['status'] == 'error'})
            self.assertFalse(res['model'].get('vision_auto_ready'))
            self.assertNotIn('dmtp_dir', res['model'])

    def test_exl3_trellis_flagged_and_blocked_on_polystrata(self):
        exl3_glim = self.root / 'glimmer-exl3.gguf'
        gguf(exl3_glim, meta={'general.architecture': 'muse-glimmer'}, tensor='blk.0.attn_q.weight',
             kind=152, columns=16, payload=b'\0' * 7)
        llama_res = self.inspect(exl3_glim, 'llamacpp')
        self.assertTrue(llama_res['can_start'], llama_res)
        self.assertTrue(llama_res['model']['exl3_trellis'])

        exl3_q4 = self.root / 'qwen4-exl3.gguf'
        gguf(exl3_q4, meta={'general.architecture': 'qwen4exp'}, tensor='blk.0.attn_q.weight',
             kind=152, columns=16, payload=b'\0' * 7)
        poly_res = self.inspect(exl3_q4, 'polystrata', KvType='q8_0')
        self.assertFalse(poly_res['can_start'])
        self.assertEqual(poly_res['status'], 'blocked')
        self.assertTrue(poly_res['model']['exl3_trellis'])
        self.assertIn('poly_exl3_unsupported', {c['code'] for c in poly_res['checks'] if c['status'] == 'error'})

        plain = self.root / 'glimmer-plain.gguf'
        gguf(plain, meta={'general.architecture': 'muse-glimmer'})
        self.assertFalse(self.inspect(plain, 'llamacpp')['model']['exl3_trellis'])

        # qwen4exp and tokenizer.ggml.pre='qwen4' are blocked on llamacpp with guidance to use PolyStrata
        q4_arch = self.root / 'qwen4-llama.gguf'
        gguf(q4_arch, meta={'general.architecture': 'qwen4exp'})
        q4_pre = self.root / 'qwen4-pretok.gguf'
        gguf(q4_pre, meta={'general.architecture': 'qwen35moe', 'tokenizer.ggml.pre': 'qwen4'})
        for path in (q4_arch, q4_pre):
            blk = self.inspect(path, 'llamacpp')
            self.assertFalse(blk['can_start'], blk)
            self.assertEqual(blk['status'], 'blocked')
            self.assertIn('llama_qwen4_unsupported', {c['code'] for c in blk['checks'] if c['status'] == 'error'})

    def test_polystrata_unsupported_arch_vision_auto_ready_dmtp_and_dflash2_mtp_prefix(self):
        glim_dir = self.root / 'glim_poly'
        glim_dir.mkdir()
        glim = glim_dir / 'glimmer.gguf'
        gguf(glim, meta={'general.architecture': 'muse-glimmer', 'muse-glimmer.embedding_length': 6656,
                         'tokenizer.ggml.pre': 'llama4'})
        proj = glim_dir / 'mmproj-glimmer.gguf'
        gguf(proj, meta={'general.architecture': 'clip', 'clip.has_vision_encoder': 1,
                         'clip.vision.projector_type': 'muse-glimmer-1.5', 'clip.vision.projection_dim': 6656})
        wdir = self.root / 'poly_cuda'; wdir.mkdir()
        worker = wdir / 'strata-poly.exe'; worker.write_bytes(b'w')
        (wdir / 'strata-vision.exe').write_bytes(b'v')
        # Unsupported PolyStrata arch must NEVER report vision_auto_ready=True
        res = self.inspect(glim, 'polystrata', Worker=str(worker), Vision=False)
        self.assertFalse(res['model'].get('vision_auto_ready'))
        self.assertEqual(res['features']['vision'], 'external')
        warning = next(c for c in res['checks'] if c['code'] == 'poly_arch')
        self.assertEqual(warning['status'], 'warning')
        self.assertIn('llama.cpp', warning['zh'])
        self.assertIn('tokenizer.ggml.pre=llama4', warning['detail'])
        # DMTP on unsupported arch outside poly_kv must emit poly_dmtp_arch_unsupported
        dmtp_res = self.inspect(glim, 'polystrata', SpeculativeMode='dmtp', DmtpDir='auto')
        self.assertFalse(dmtp_res['can_start'])
        self.assertIn('poly_dmtp_arch_unsupported', {c['code'] for c in dmtp_res['checks'] if c['status'] == 'error'})
        # validate_polystrata_dflash2 must reject DMTP checkpoint (mtp_prefix=true)
        dmtp_sf = self.root / 'dmtp_as_df2.safetensors'
        header = json.dumps({'fc.weight': {'shape': [2048, 10240], 'data_offsets': [0, 4]}}).encode()
        dmtp_sf.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(4))
        (self.root / 'config.json').write_text(json.dumps({
            'architectures': ['DFlash2DraftModel'], 'hidden_size': 2048, 'block_size': 8,
            'dflash_config': {'target_layer_ids': [0, 10, 20, 30, 39], 'mtp_prefix': True, 'mtp': True},
        }), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'DMTP'):
            health.validate_polystrata_dflash2('qwen4exp', {'qwen4exp.embedding_length': 2048, 'qwen4exp.block_count': 41}, dmtp_sf)

    def test_llamacpp_auto_discovery_and_speculative_validation(self):
        glim_dir = self.root / 'glim_llama'
        glim_dir.mkdir()
        glim = glim_dir / 'Muse-Glimmer.gguf'
        gguf(glim, meta={'general.architecture': 'muse-glimmer', 'muse-glimmer.embedding_length': 6656})
        df_ok = glim_dir / 'dflash-Muse-Glimmer-Q4_K.gguf'
        gguf(df_ok, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656})
        proj_ok = glim_dir / 'mmproj-Muse-Glimmer.gguf'
        gguf(proj_ok, meta={'general.architecture': 'clip', 'clip.has_vision_encoder': 1, 'clip.vision.projection_dim': 6656})

        # Passive auto-discovery: vision_auto_ready=True, dflash_auto_path=df_ok, mtp='absent'
        base = self.inspect(glim, 'llamacpp', Vision=False, SpeculativeMode='none')
        self.assertTrue(base['can_start'], base)
        self.assertIs(base['model']['vision_auto_ready'], True)
        self.assertEqual(base['model']['dflash_auto_path'], str(df_ok.resolve()))
        self.assertEqual(base['features']['mtp'], 'absent')
        self.assertEqual(base['model']['mtp'], 'absent')

        # MTP on non-MTP model without draft blocks with llama_mtp_absent
        bad_mtp = self.inspect(glim, 'llamacpp', SpeculativeMode='mtp', DraftTokens=3)
        self.assertFalse(bad_mtp['can_start'])
        self.assertIn('llama_mtp_absent', {c['code'] for c in bad_mtp['checks'] if c['status'] == 'error'})

        # DFlash2 without DraftModel blocks with llama_dflash2_draft_missing
        missing_df = self.inspect(glim, 'llamacpp', SpeculativeMode='dflash2', DraftTokens=5)
        self.assertFalse(missing_df['can_start'])
        self.assertIn('llama_dflash2_draft_missing', {c['code'] for c in missing_df['checks'] if c['status'] == 'error'})

        # DFlash2 with matching draft passes
        good_df = self.inspect(glim, 'llamacpp', SpeculativeMode='dflash2', DraftTokens=5, DraftModel=str(df_ok))
        self.assertTrue(good_df['can_start'], good_df)
        self.assertIn('llama_dflash2_draft', {c['code'] for c in good_df['checks'] if c['status'] == 'pass'})

        # DFlash2 with wrong dim, wrong arch, or mmproj blocks
        df_bad_dim = self.root / 'dflash-bad-dim.gguf'
        gguf(df_bad_dim, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 2048})
        r_dim = self.inspect(glim, 'llamacpp', SpeculativeMode='dflash2', DraftModel=str(df_bad_dim))
        self.assertFalse(r_dim['can_start'])
        self.assertIn('llama_dflash2_dim_mismatch', {c['code'] for c in r_dim['checks'] if c['status'] == 'error'})

        r_clip = self.inspect(glim, 'llamacpp', SpeculativeMode='dflash2', DraftModel=str(proj_ok))
        self.assertFalse(r_clip['can_start'])
        self.assertIn('llama_draft_is_mmproj', {c['code'] for c in r_clip['checks'] if c['status'] == 'error'})

        ext_mtp = self.root / 'mtp-q35.gguf'
        gguf(ext_mtp, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048,
                            'qwen35moe.nextn_predict_layers': 1}, tensor='blk.40.nextn.eh_proj.weight')
        r_wrong_arch = self.inspect(glim, 'llamacpp', SpeculativeMode='dflash2', DraftModel=str(ext_mtp))
        self.assertFalse(r_wrong_arch['can_start'])
        self.assertIn('llama_dflash2_draft_arch', {c['code'] for c in r_wrong_arch['checks'] if c['status'] == 'error'})

        # MTP mode with dflash draft blocks; matching external MTP on supported llamacpp arch (qwen35moe) passes
        q35_dir = self.root / 'q35_llama'; q35_dir.mkdir()
        q35 = q35_dir / 'qwen35.gguf'
        gguf(q35, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048,
                        'qwen35moe.nextn_predict_layers': 1},
             tensors=('blk.0.attn_q.weight', 'blk.40.nextn.eh_proj.weight'))
        q35_plain = self.inspect(q35, 'llamacpp', Vision=False, SpeculativeMode='mtp', DraftTokens=3)
        self.assertTrue(q35_plain['can_start'], q35_plain)
        self.assertIs(q35_plain['model']['vision_auto_ready'], False)
        self.assertIsNone(q35_plain['model']['dflash_auto_path'])
        self.assertEqual(q35_plain['model']['mtp'], 'present')

        r_mtp_df = self.inspect(q35, 'llamacpp', SpeculativeMode='mtp', DraftModel=str(df_ok))
        self.assertFalse(r_mtp_df['can_start'])
        self.assertIn('llama_mtp_draft_is_dflash', {c['code'] for c in r_mtp_df['checks'] if c['status'] == 'error'})

        r_mtp_ok = self.inspect(q35, 'llamacpp', SpeculativeMode='mtp', DraftModel=str(ext_mtp))
        self.assertTrue(r_mtp_ok['can_start'], r_mtp_ok)
        self.assertEqual(r_mtp_ok['features']['mtp'], 'external')
        self.assertIn('llama_mtp_draft', {c['code'] for c in r_mtp_ok['checks'] if c['status'] == 'pass'})

    def test_console_inspect_model_poly_dflash2_worker_blocks_and_llama_qwen4_compat(self):
        spec = importlib.util.spec_from_file_location('health_console_ext', ROOT / 'scripts/local-console.py')
        console = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(console)
        controller = console.Controller(ROOT, self.root / 'state_ext', 18298)
        controller.backends = ['polystrata', 'llamacpp']
        worker = self.root / 'strata-poly.exe'; worker.write_bytes(b'fixture')
        q4 = self.root / 'q4.gguf'
        gguf(q4, meta={'general.architecture': 'qwen4exp', 'qwen4exp.embedding_length': 2048, 'qwen4exp.block_count': 41})
        # Valid DFlash2 safetensors fixture
        sf = self.root / 'valid_df2.safetensors'
        header = json.dumps({'fc.weight': {'shape': [2048, 10240], 'data_offsets': [0, 4]}}).encode()
        sf.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(4))
        (self.root / 'config.json').write_text(json.dumps({
            'architectures': ['DFlash2DraftModel'], 'hidden_size': 2048, 'block_size': 8,
            'dflash_config': {'target_layer_ids': [0, 10, 20, 30, 39]},
        }), encoding='utf-8')

        # 1. poly_dflash2_worker error MUST set status='blocked', can_start=False
        df_report = self.inspect(q4, 'polystrata', KvType='q8_0', SpeculativeMode='dflash2', DraftModel=str(sf))
        self.assertTrue(df_report['can_start'], df_report)
        hip_caps = {'model_architectures': ['qwen4exp'], 'model_kv_formats': {'qwen4exp': ['f16', 'q8_0']}, 'qwen4_dflash2': False}
        with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(df_report))), \
             patch.object(controller, 'worker_capabilities', return_value=hip_caps):
            blocked = controller.inspect_model({'schema_version': 1, 'parameters': {
                'Backend': 'polystrata', 'Model': str(q4), 'Worker': str(worker), 'KvType': 'q8_0',
                'SpeculativeMode': 'dflash2', 'DraftModel': str(sf),
            }})
        self.assertEqual(blocked['status'], 'blocked')
        self.assertFalse(blocked['can_start'])
        self.assertIn('poly_dflash2_worker', {c['code'] for c in blocked['checks'] if c['status'] == 'error'})

        # 2. llamacpp blocks qwen4exp by default, and allows it if a future worker advertises model_architectures=['qwen4exp']
        q4_llama_rep = self.inspect(q4, 'llamacpp')
        self.assertFalse(q4_llama_rep['can_start'])
        with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(q4_llama_rep))), \
             patch.object(controller, 'worker_capabilities', return_value={'backend': 'llamacpp'}):
            still_blocked = controller.inspect_model({'schema_version': 1, 'parameters': {
                'Backend': 'llamacpp', 'Model': str(q4), 'Worker': str(worker),
            }})
        self.assertFalse(still_blocked['can_start'])
        self.assertIn('llama_qwen4_unsupported', {c['code'] for c in still_blocked['checks'] if c['status'] == 'error'})
        with patch.object(console.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(q4_llama_rep))), \
             patch.object(controller, 'worker_capabilities', return_value={'backend': 'llamacpp', 'model_architectures': ['qwen4exp']}):
            future_ok = controller.inspect_model({'schema_version': 1, 'parameters': {
                'Backend': 'llamacpp', 'Model': str(q4), 'Worker': str(worker),
            }})
        self.assertTrue(future_ok['can_start'], future_ok)
        self.assertEqual(future_ok['status'], 'ready')
        self.assertNotIn('llama_qwen4_unsupported', {c['code'] for c in future_ok['checks']})

    def test_llamacpp_unified_companion_discovery_and_dspark_rejection(self):
        # 1. External MTP discovery ignores full sibling models, wrong arch, and wrong embedding_length.
        mtp_dir = self.root / 'llama_mtp_auto'
        mtp_dir.mkdir()
        target = mtp_dir / 'qwen35-main.gguf'
        gguf(target, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048},
             tensor='blk.0.attn_q.weight')
        ext_mtp = mtp_dir / 'sidecar-head.gguf'
        gguf(ext_mtp, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048,
                            'qwen35moe.nextn_predict_layers': 1}, tensor='blk.40.nextn.eh_proj.weight')
        sibling_full = mtp_dir / 'qwen35-other-full.gguf'
        gguf(sibling_full, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048,
                                 'qwen35moe.nextn_predict_layers': 1},
             tensors=('blk.0.attn_q.weight', 'blk.40.nextn.eh_proj.weight'))
        wrong_arch_mtp = mtp_dir / 'mtp-llama.gguf'
        gguf(wrong_arch_mtp, meta={'general.architecture': 'llama', 'llama.embedding_length': 2048},
             tensor='blk.32.nextn.eh_proj.weight')
        wrong_dim_mtp = mtp_dir / 'mtp-q35-4096.gguf'
        gguf(wrong_dim_mtp, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 4096},
             tensor='blk.40.nextn.eh_proj.weight')

        res_mtp = self.inspect(target, 'llamacpp', Vision=False, SpeculativeMode='none')
        self.assertTrue(res_mtp['can_start'], res_mtp)
        self.assertEqual(res_mtp['model']['mtp'], 'absent')
        self.assertEqual(res_mtp['model']['mtp_auto_path'], str(ext_mtp.resolve()))
        self.assertIsNone(res_mtp['model']['dflash_auto_path'])

        # 2. Non-'dflash'-named valid DFlash GGUF is discovered while Inkling dSpark is excluded & rejected.
        df_dir = self.root / 'llama_dflash_noname'
        df_dir.mkdir()
        glim = df_dir / 'glimmer.gguf'
        gguf(glim, meta={'general.architecture': 'muse-glimmer', 'muse-glimmer.embedding_length': 6656})
        dspark = df_dir / 'dflash-inkling-dspark.gguf'
        gguf(dspark, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656},
             tensor='markov_w1.weight')
        only_dspark = self.inspect(glim, 'llamacpp', Vision=False, SpeculativeMode='none')
        self.assertIsNone(only_dspark['model']['dflash_auto_path'])
        self.assertIsNone(only_dspark['model']['mtp_auto_path'])

        bad_dspark = self.inspect(glim, 'llamacpp', SpeculativeMode='dflash2', DraftTokens=5, DraftModel=str(dspark))
        self.assertFalse(bad_dspark['can_start'])
        dspark_err = next((c for c in bad_dspark['checks'] if c['code'] == 'llama_dflash2_draft_is_dspark'), None)
        self.assertIsNotNone(dspark_err, bad_dspark['checks'])
        self.assertEqual(dspark_err['status'], 'error')
        self.assertEqual(dspark_err.get('fix'), 'disable_speculative')

        noname_df = df_dir / 'spec-head-custom.gguf'
        gguf(noname_df, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656})
        with_df = self.inspect(glim, 'llamacpp', Vision=False, SpeculativeMode='none')
        self.assertEqual(with_df['model']['dflash_auto_path'], str(noname_df.resolve()))

        # 3. EXL3 tie-breaker resolves dual EXL3/non-EXL3 drafts cleanly, while same-format pairs remain ambiguous.
        tie_dir = self.root / 'llama_exl3_tie'
        tie_dir.mkdir()
        m_exl3 = tie_dir / 'glim-exl3.gguf'
        m_std = tie_dir / 'glim-std.gguf'
        df_exl3 = tie_dir / 'spec-exl3.gguf'
        df_std = tie_dir / 'spec-std.gguf'
        gguf(m_exl3, meta={'general.architecture': 'muse-glimmer', 'muse-glimmer.embedding_length': 6656},
             kind=152, columns=16, payload=b'\0' * 7)
        gguf(m_std, meta={'general.architecture': 'muse-glimmer', 'muse-glimmer.embedding_length': 6656}, kind=0)
        gguf(df_exl3, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656},
             kind=152, columns=16, payload=b'\0' * 7)
        gguf(df_std, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656}, kind=0)
        self.assertEqual(
            self.inspect(m_exl3, 'llamacpp', SpeculativeMode='none')['model']['dflash_auto_path'],
            str(df_exl3.resolve()),
        )
        self.assertEqual(
            self.inspect(m_std, 'llamacpp', SpeculativeMode='none')['model']['dflash_auto_path'],
            str(df_std.resolve()),
        )
        df_std_2 = tie_dir / 'spec-std-2.gguf'
        gguf(df_std_2, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656}, kind=0)
        self.assertIsNone(self.inspect(m_std, 'llamacpp', SpeculativeMode='none')['model']['dflash_auto_path'])
        self.assertEqual(
            self.inspect(m_exl3, 'llamacpp', SpeculativeMode='none')['model']['dflash_auto_path'],
            str(df_exl3.resolve()),
        )

        # EXL3 tie-breaker for external MTP drafts as well.
        mtp_tie_dir = self.root / 'llama_mtp_exl3_tie'
        mtp_tie_dir.mkdir()
        q_exl3 = mtp_tie_dir / 'q-exl3.gguf'
        q_std = mtp_tie_dir / 'q-std.gguf'
        mtp_exl3 = mtp_tie_dir / 'mtp-exl3.gguf'
        mtp_std = mtp_tie_dir / 'mtp-std.gguf'
        gguf(q_exl3, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048},
             tensor='blk.0.attn_q.weight', kind=152, columns=16, payload=b'\0' * 7)
        gguf(q_std, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048},
             tensor='blk.0.attn_q.weight', kind=0)
        gguf(mtp_exl3, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048},
             tensor='blk.40.nextn.eh_proj.weight', kind=152, columns=16, payload=b'\0' * 7)
        gguf(mtp_std, meta={'general.architecture': 'qwen35moe', 'qwen35moe.embedding_length': 2048},
             tensor='blk.40.nextn.eh_proj.weight', kind=0)
        self.assertEqual(
            self.inspect(q_exl3, 'llamacpp', SpeculativeMode='none')['model']['mtp_auto_path'],
            str(mtp_exl3.resolve()),
        )
        self.assertEqual(
            self.inspect(q_std, 'llamacpp', SpeculativeMode='none')['model']['mtp_auto_path'],
            str(mtp_std.resolve()),
        )

        # 4. Split shards are skipped before MAX_COMPANION_SCAN, and non-shard scan stays bounded (<= 16).
        shard_dir = self.root / 'llama_shard_skip'
        shard_dir.mkdir()
        main_s = shard_dir / 'main.gguf'
        gguf(main_s, meta={'general.architecture': 'muse-glimmer', 'muse-glimmer.embedding_length': 6656})
        for idx in range(1, 21):
            (shard_dir / f'big-{idx:05d}-of-00020.gguf').write_bytes(b'not-parsed-shard')
        late_df = shard_dir / 'z-spec-draft.gguf'
        gguf(late_df, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656})
        res_shard = self.inspect(main_s, 'llamacpp', SpeculativeMode='none')
        self.assertEqual(res_shard['model']['dflash_auto_path'], str(late_df.resolve()))

        cap_dir = self.root / 'llama_scan_cap'
        cap_dir.mkdir()
        cap_main = cap_dir / '00-main.gguf'
        gguf(cap_main, meta={'general.architecture': 'muse-glimmer', 'muse-glimmer.embedding_length': 6656})
        for idx in range(20):
            gguf(cap_dir / f'a-{idx:02d}-other.gguf', meta={'general.architecture': 'llama'})
        gguf(cap_dir / 'z-after-cap.gguf', meta={'general.architecture': 'dflash', 'dflash.embedding_length': 6656})
        seen_paths = []
        orig_gguf = health.Inspection.gguf
        def counting_gguf(ins, p):
            seen_paths.append(p)
            return orig_gguf(ins, p)
        with patch.object(health.Inspection, 'gguf', counting_gguf):
            res_cap = self.inspect(cap_main, 'llamacpp', SpeculativeMode='none')
        self.assertLessEqual(len(seen_paths), 1 + health.MAX_COMPANION_SCAN)
        self.assertIsNone(res_cap['model']['dflash_auto_path'])

        # 5. Companion files inspected directly suppress auto-discovery fields.
        comp_res = self.inspect(noname_df, 'llamacpp', SpeculativeMode='none')
        self.assertFalse(comp_res['can_start'])
        self.assertIsNone(comp_res['model']['dflash_auto_path'])
        self.assertIsNone(comp_res['model']['mtp_auto_path'])
        self.assertIs(comp_res['model']['vision_auto_ready'], False)

    def test_polystrata_dspark_and_external_mtp_auto_discovery(self):
        # 1. Inkling 2 / inkling2_loop discovers unique adjacent Inkling dSpark GGUF and ignores plain dflash / EXL3.
        for arch in ('inkling2_loop', 'inkling2'):
            ink_dir = self.root / f'poly_{arch}'
            ink_dir.mkdir()
            model = ink_dir / f'{arch}.gguf'
            gguf(model, meta={'general.architecture': arch, f'{arch}.embedding_length': 2048})
            plain_df = ink_dir / 'plain-dflash.gguf'
            gguf(plain_df, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 2048})
            exl3_dspark = ink_dir / 'exl3-dspark.gguf'
            gguf(exl3_dspark, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 2048},
                 tensor='markov_w1.weight', kind=152, columns=16, payload=b'\0' * 7)
            dspark = ink_dir / 'inkling-draft.gguf'
            gguf(dspark, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 2048},
                 tensor='markov_w1.weight')
            res = self.inspect(model, 'polystrata', KvType='f16', SpeculativeMode='none')
            self.assertTrue(res['can_start'], res)
            self.assertEqual(res['model']['dspark_auto_path'], str(dspark.resolve()))
            self.assertIsNone(res['model']['mtp_auto_path'])

            # Ambiguous second valid dSpark -> None.
            dspark2 = ink_dir / 'inkling-draft-2.gguf'
            gguf(dspark2, meta={'general.architecture': 'dflash', 'dflash.embedding_length': 2048},
                 tensor='markov_w1.weight')
            ambig = self.inspect(model, 'polystrata', KvType='f16', SpeculativeMode='none')
            self.assertIsNone(ambig['model']['dspark_auto_path'])

        # Console inspect_model clears dspark_auto_path when worker lacks inkling2_dspark capability.
        spec = importlib.util.spec_from_file_location('health_console_dspark_cap', ROOT / 'scripts/local-console.py')
        console = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(console)
        controller = console.Controller(ROOT, self.root / 'state_dspark_cap', 18297)
        controller.backends = ['polystrata', 'llamacpp']
        ink_cap_dir = self.root / 'poly_ink_worker_cap'
        ink_cap_dir.mkdir()
        ink_m = ink_cap_dir / 'inkling.gguf'
        ink_d = ink_cap_dir / 'dspark.gguf'
        worker = ink_cap_dir / 'strata-poly.exe'; worker.write_bytes(b'fixture')
        gguf(ink_m, meta={'general.architecture': 'inkling2_loop'})
        gguf(ink_d, meta={'general.architecture': 'dflash'}, tensor='markov_w1.weight')
        base_rep = self.inspect(ink_m, 'polystrata', KvType='f16', SpeculativeMode='none')
        self.assertEqual(base_rep['model']['dspark_auto_path'], str(ink_d.resolve()))
        for supported in (False, True):
            caps = {'model_kv_formats': {'inkling2_loop': ['f16', 'fp8', 'q8_0']}, 'inkling2_dspark': supported}
            with patch.object(console.subprocess, 'run',
                              return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(base_rep))), \
                 patch.object(controller, 'worker_capabilities', return_value=caps):
                checked = controller.inspect_model({'schema_version': 1, 'parameters': {
                    'Backend': 'polystrata', 'Model': str(ink_m), 'Worker': str(worker),
                    'KvType': 'f16', 'SpeculativeMode': 'none',
                }})
            self.assertEqual(checked['model']['dspark_auto_path'], str(ink_d.resolve()) if supported else None)

        # 2. Qwen4 & Qwen3.5 without embedded MTP discover unique adjacent external MTP; suppressed when embedded MTP exists.
        for arch, bc in (('qwen4exp', 40), ('qwen35moe', 40)):
            q_dir = self.root / f'poly_mtp_{arch}'
            q_dir.mkdir()
            no_mtp = q_dir / f'{arch}-no-mtp.gguf'
            with_mtp = q_dir / f'{arch}-with-mtp.gguf'
            gguf(no_mtp, meta={'general.architecture': arch, f'{arch}.block_count': bc, f'{arch}.embedding_length': 2048},
                 tensor='blk.0.attn_q.weight')
            gguf(with_mtp, meta={'general.architecture': arch, f'{arch}.block_count': bc + 1,
                                 f'{arch}.nextn_predict_layers': 1, f'{arch}.embedding_length': 2048},
                 tensors=('blk.0.attn_q.weight', f'blk.{bc}.nextn.eh_proj.weight'))
            ext_ok = q_dir / f'sidecar-{arch}.gguf'
            gguf(ext_ok, meta={'general.architecture': arch, f'{arch}.embedding_length': 2048},
                 tensor=f'blk.{bc}.nextn.eh_proj.weight')
            ext_priv = q_dir / f'sidecar-{arch}-priv.gguf'
            gguf(ext_priv, meta={'general.architecture': arch, f'{arch}.embedding_length': 2048},
                 tensors=(f'blk.{bc}.nextn.eh_proj.weight', f'blk.{bc}.nextn.embed_tokens.weight'))
            ext_wrong_dim = q_dir / f'sidecar-{arch}-4096.gguf'
            gguf(ext_wrong_dim, meta={'general.architecture': arch, f'{arch}.embedding_length': 4096},
                 tensor=f'blk.{bc}.nextn.eh_proj.weight')

            r_no = self.inspect(no_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='none')
            self.assertTrue(r_no['can_start'], r_no)
            self.assertEqual(r_no['model']['mtp'], 'absent')
            self.assertEqual(r_no['model']['mtp_auto_path'], str(ext_ok.resolve()))
            self.assertIsNone(r_no['model']['dspark_auto_path'])

            r_with = self.inspect(with_mtp, 'polystrata', KvType='q8_0', SpeculativeMode='none')
            self.assertTrue(r_with['can_start'], r_with)
            self.assertEqual(r_with['model']['mtp'], 'present')
            self.assertIsNone(r_with['model']['mtp_auto_path'])

            # Companion inspected directly on PolyStrata suppresses auto-discovery fields.
            r_comp = self.inspect(ext_ok, 'polystrata', KvType='q8_0', SpeculativeMode='none')
            self.assertFalse(r_comp['can_start'])
            self.assertIsNone(r_comp['model']['mtp_auto_path'])
            self.assertIsNone(r_comp['model']['dspark_auto_path'])


if __name__ == '__main__':
    unittest.main()
