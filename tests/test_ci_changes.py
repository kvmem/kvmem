import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


changes = _load_module('ci_changes', '.github/scripts/classify_changes.py')
cache_key = _load_module('ci_cache_key', '.github/scripts/cache_key.py')


def _enabled(domains):
    return {k for k, v in domains.items() if v}


class ChangeRouterTest(unittest.TestCase):
    def test_documentation_and_images_skip_all_builds(self):
        paths = ['README.md', 'README.zh-CN.md', 'docs/guide.md', 'docs/assets/flow.svg',
                 'scripts/windows/README-quantizer.md', 'LICENSE']
        self.assertEqual(_enabled(changes.classify_domains(paths)), set())

    def test_offline_evidence_and_benchmark_json_skip_heavy_jobs(self):
        paths = [
            'backends/radiance/README.md',
            'backends/radiance/tools/check_cpu_image_evidence.py',
            'backends/radiance/tests/cpu_image_evidence_test.py',
            'docs/benchmarks/radiance-cpu-image-20261103.json',
            'docs/benchmarks/ninfer-fp8-image-stores-20261103.json',
            '.github/scripts/classify_changes.py',
            'tests/test_ci_changes.py',
        ]
        self.assertEqual(_enabled(changes.classify_domains(paths)), {'run_ci'})

    def test_docker_only_changes_skip_server_compat_builds(self):
        paths = ['Dockerfile', 'Dockerfile.dockerignore', 'scripts/docker/build.sh',
                 '.github/workflows/docker-worker.yml']
        self.assertEqual(_enabled(changes.classify_domains(paths)), {'run_ci'})

    def test_pr400_ui_console_and_polystrata_wrapper_skips_all_native_builds(self):
        paths = [
            'scripts/console_chat.py',
            'scripts/launcher/config.py',
            'scripts/local-console.py',
            'scripts/model_health.py',
            'scripts/windows/start-polystrata.ps1',
            'tests/test_engine_defaults.py',
            'tests/test_local_console.py',
            'tests/test_model_health.py',
            'tools/polystrata/server.py',
            'tools/polystrata/test_wrapper.py',
            'ui/monitor/launcher.css',
            'ui/monitor/launcher.js',
        ]
        self.assertEqual(
            _enabled(changes.classify_domains(paths)),
            {'run_ci', 'run_console', 'run_ui_build', 'run_polystrata_py'},
        )

    def test_scripts_only_console_change_skips_sveltekit_ui_build(self):
        paths = [
            'scripts/local-console.py',
            'scripts/launcher/plan.py',
            'scripts/windows/start-backend.ps1',
            'scripts/windows/token-settings.ps1',
            'tests/test_layerwise_launcher.py',
            'tests/test_layerwise_product.py',
            'tests/test_windows_worker_args.py',
            'tests/test_windows_amd_hardware.py',
            'tests/test_windows_gpu_hardware.py',
            'docs/linux-launcher.md',
        ]
        self.assertEqual(_enabled(changes.classify_domains(paths)), {'run_ci', 'run_console'})

    def test_polystrata_python_adapter_only_runs_polystrata_py(self):
        paths = ['tools/polystrata/server.py', 'tools/polystrata/test_wrapper.py',
                 'ui/test-polystrata-contract.cjs', 'ui/test-polystrata-stream.cjs']
        self.assertEqual(_enabled(changes.classify_domains(paths)), {'run_ci', 'run_polystrata_py'})

    def test_radiance_only_change_isolates_to_radiance(self):
        paths = ['backends/patches/radiance-1.17-kvmem.patch',
                 'backends/radiance/adapter/window_checkpoint.hpp',
                 'docs/benchmarks/radiance-vision-20261104.json']
        self.assertEqual(_enabled(changes.classify_domains(paths)), {'run_ci', 'run_radiance'})

    def test_ninfer_only_manifest_and_patch_isolates_to_ninfer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / 'backends/versions.json'
            manifest.parent.mkdir()
            base_data = {'layout': 'patched', 'ninfer': {'base_commit': 'old'},
                         'llamacpp': {'base_commit': 'llama'},
                         'polystrata': {'base_commit': 'poly'}}

            def run_git(*args):
                return subprocess.check_output(['git', *args], cwd=root, stderr=subprocess.PIPE).decode().strip()

            def commit(data):
                manifest.write_text(json.dumps(data) if isinstance(data, dict) else data, encoding='utf-8')
                run_git('add', '.')
                run_git('-c', 'user.name=CI', '-c', 'user.email=ci@example.invalid', 'commit', '-qm', 'c')
                return run_git('rev-parse', 'HEAD')

            run_git('init', '-q')
            before = commit(base_data)
            (root / 'backends/patches').mkdir()
            (root / 'backends/patches/ninfer-feature.patch').write_text('patch\n', encoding='utf-8')
            after = commit(dict(base_data, ninfer={'base_commit': 'new'}))
            event = {'pull_request': {'base': {'sha': before}, 'head': {'sha': after}}}
            domains, _, _ = changes.classify_event('pull_request', event, root)
            self.assertEqual(_enabled(domains), {'run_ci', 'run_ninfer'})

            # Changing a polystrata entry isolates to polystrata native + python only.
            poly_after = commit(dict(base_data, ninfer={'base_commit': 'new'}, polystrata={'base_commit': 'poly2'}))
            domains_poly, _, _ = changes.classify_event('push', {'before': after, 'after': poly_after}, root)
            self.assertEqual(_enabled(domains_poly), {'run_ci', 'run_polystrata_native', 'run_polystrata_py'})

            # Unknown key or malformed JSON fails closed to all domains.
            bad_after = commit(dict(base_data, hipfire={'base_commit': 'x'}))
            domains_bad, _, _ = changes.classify_event('push', {'before': poly_after, 'after': bad_after}, root)
            self.assertEqual(domains_bad, changes.full_domains())

    def test_llama_server_fast_path_skips_full_cuda(self):
        paths = ['tools/llama-kvmem-server.cpp', 'ui/monitor/monitor.js']
        domains = changes.classify_domains(paths)
        self.assertEqual(
            _enabled(domains),
            {'run_ci', 'run_console', 'run_ui_build', 'run_host_core', 'run_host_server_tests', 'run_llama_server'},
        )
        # Adding a CUDA input upgrades to full llama.cpp CUDA and clears the host shortcut.
        upgraded = changes.classify_domains(paths + ['src/adapter/llama-memory-kvmem.cpp'])
        self.assertTrue(upgraded['run_llamacpp_cuda'])
        self.assertFalse(upgraded['run_llama_server'])
        self.assertFalse(upgraded['run_polystrata_native'])
        self.assertFalse(upgraded['run_radiance'])
        self.assertFalse(upgraded['run_ninfer'])

    def test_nariq_mtp_patch_alone_uses_focused_host_objects(self):
        manifest = 'backends/versions.json'
        paths = [manifest, changes.NARIQ_MTP_PATCH]
        existing = {'path': 'mtp.patch', 'after_tree': 'original'}
        shared = {'path': changes.NARIQ_MTP_PATCH, 'after_tree': 'candidate'}
        old = {'llamacpp': {'base_commit': 'base', 'patched_tree': 'original', 'patches': [existing]},
               'polystrata': {'base_commit': 'polystrata'}}
        new = {**old, 'llamacpp': {**old['llamacpp'], 'patched_tree': 'candidate', 'patches': [existing, shared]}}
        source = (b'diff --git a/src/llama-model.cpp b/src/llama-model.cpp\n'
                  b'diff --git a/src/models/qwen35.cpp b/src/models/qwen35.cpp\n')
        inputs = {'old:' + manifest: json.dumps(old).encode(),
                  'new:' + manifest: json.dumps(new).encode(),
                  'new:' + changes.NARIQ_MTP_PATCH: source}
        with patch.object(changes, 'git', side_effect=lambda _op, ref, **_: inputs[ref]):
            domains = changes.classify_domains(paths, 'old', 'new')
            self.assertEqual(
                _enabled(domains),
                {'run_ci', 'run_host_core', 'run_host_server_tests', 'run_nariq_mtp_host'},
            )
            inputs['new:' + changes.NARIQ_MTP_PATCH] += b'diff --git a/ggml/kernels.cu b/ggml/kernels.cu\n'
            upgraded = changes.classify_domains(paths, 'old', 'new')
            self.assertTrue(upgraded['run_llamacpp_cuda'])
            self.assertFalse(upgraded['run_nariq_mtp_host'])

    def test_kvmem_core_fans_out_to_all_native_consumers_without_ui_build(self):
        domains = changes.classify_domains(['kvmem/src/host/kvmem_store.cpp'])
        self.assertEqual(
            _enabled(domains),
            {'run_ci', 'run_host_core', 'run_host_server_tests', 'run_llamacpp_cuda',
             'run_polystrata_native', 'run_polystrata_py'},
        )
        # Tier-1 LTS backends (Radiance / NInfer) stay frozen on core edits.
        self.assertFalse(domains['run_radiance'])
        self.assertFalse(domains['run_ninfer'])

    def test_tier1_lts_frozen_in_daily_schedule_but_enabled_on_dispatch(self):
        sched, _, _ = changes.classify_event('schedule', {})
        self.assertFalse(sched['run_radiance'])
        self.assertFalse(sched['run_ninfer'])
        self.assertTrue(sched['run_llamacpp_cuda'])
        self.assertTrue(sched['run_polystrata_native'])
        disp, _, _ = changes.classify_event('workflow_dispatch', {})
        self.assertTrue(disp['run_radiance'])
        self.assertTrue(disp['run_ninfer'])
        # Editing the separate monthly LTS workflow does not fan out server-compat.yml.
        self.assertEqual(_enabled(changes.classify_domains(['.github/workflows/tier1-lts-monthly.yml'])), {'run_ci'})

    def test_host_packaging_change_skips_llama_server_tests(self):
        domains = changes.classify_domains(['scripts/windows/package.ps1', 'scripts/windows/test-package.ps1'])
        self.assertEqual(_enabled(domains), {'run_ci', 'run_host_core'})

    def test_exl3_converter_change_routes_to_host_core(self):
        domains = changes.classify_domains(['tools/convert-exl3-to-gguf.py', 'tests/test_exl3_tokenizer.py'])
        self.assertEqual(_enabled(domains), {'run_ci', 'run_host_core'})

    def test_workflow_per_job_diff_scopes_to_edited_job_and_fails_closed_on_header(self):
        base = (
            'name: CI\n'
            'on: pull_request\n'
            'jobs:\n'
            '  changes:\n'
            '    runs-on: ubuntu-latest\n'
            '  console-python:\n'
            '    runs-on: ubuntu-24.04\n'
            '    steps:\n'
            '      - run: echo console\n'
            '  radiance-host-contracts:\n'
            '    runs-on: ubuntu-latest\n'
            '    steps:\n'
            '      - run: echo rad\n'
            '  cuda-build-linux:\n'
            '    runs-on: ubuntu-24.04\n'
            '    steps:\n'
            '      - run: echo cuda\n'
        )
        rad_edit = base.replace('echo rad', 'echo rad2')
        cuda_edit = base.replace('echo cuda', 'echo cuda2')
        header_edit = base.replace('name: CI', 'name: CI2')
        changes_edit = base.replace('runs-on: ubuntu-latest', 'runs-on: ubuntu-24.04', 1)

        for edited, expected in (
            (rad_edit, {'run_ci', 'run_radiance'}),
            (cuda_edit, {'run_ci', 'run_llamacpp_cuda'}),
            (header_edit, _enabled(changes.full_domains())),
            (changes_edit, _enabled(changes.full_domains())),
        ):
            with patch.object(changes, 'git', side_effect=lambda _op, ref, **_:
                              (base if ref.startswith('old:') else edited).encode()):
                self.assertEqual(_enabled(changes.classify_domains([changes.WORKFLOW], 'old', 'new')), expected)

    def test_gitattributes_crlf_notes_only_skip_heavy_builds(self):
        old = '*.md text\n'
        good = old + '\n# Preserve CRLF.\nui/lightweight/+page.svelte whitespace=cr-at-eol\n'
        bad = old + '* eol=crlf\n'
        with patch.object(changes, 'git', side_effect=lambda _op, ref, **_:
                          (old if ref.startswith('old:') else good).encode()):
            self.assertEqual(_enabled(changes.classify_domains(['.gitattributes'], 'old', 'new')), {'run_ci'})
        with patch.object(changes, 'git', side_effect=lambda _op, ref, **_:
                          (old if ref.startswith('old:') else bad).encode()):
            self.assertEqual(changes.classify_domains(['.gitattributes'], 'old', 'new'), changes.full_domains())

    def test_unknown_paths_and_traversal_fail_closed(self):
        for bad in ('docs/config.json', 'src/unknown.cpp', 'scripts/windows/build-backends.ps1',
                    '../README.md', '/etc/passwd', 'docs/benchmarks/../evil.json'):
            with self.subTest(path=bad):
                self.assertEqual(changes.classify_domains([bad]), changes.full_domains())

    def test_manual_schedule_missing_and_renames_behave_safely(self):
        for event_name, payload in (
            ('workflow_dispatch', {}),
            ('schedule', {}),
            ('unknown', {}),
            ('pull_request', {}),
            ('push', {'before': '0' * 40, 'after': '1' * 40}),
        ):
            domains, _, _ = changes.classify_event(event_name, payload)
            self.assertEqual(domains, changes.full_domains(include_tier1_lts=(event_name == 'workflow_dispatch')))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def run_git(*args):
                return subprocess.check_output(['git', *args], cwd=root, stderr=subprocess.PIPE).decode().strip()

            def commit(msg):
                run_git('add', '.')
                run_git('-c', 'user.name=CI', '-c', 'user.email=ci@example.invalid', 'commit', '-qm', msg)
                return run_git('rev-parse', 'HEAD')

            run_git('init', '-q', '-b', 'main')
            (root / 'README.md').write_text('base\n')
            (root / 'main.cpp').write_text('int main() {}\n')
            base = commit('base')
            (root / 'README.md').write_text('updated\n')
            docs = commit('docs')
            self.assertFalse(changes.classify_event('pull_request',
                             {'pull_request': {'base': {'sha': base}, 'head': {'sha': docs}}}, root)[0]['run_ci'])
            (root / 'main.cpp').rename(root / 'moved.md')
            renamed = commit('rename source to md')
            domains, _, paths = changes.classify_event('push', {'before': docs, 'after': renamed}, root)
            self.assertEqual(domains, changes.full_domains())
            self.assertIn('main.cpp', paths)

    def test_cache_key_isolates_backends_in_versions_json(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'backends/patches').mkdir(parents=True)
            (root / 'kvmem').mkdir()
            (root / 'ui').mkdir()
            (root / 'CMakeLists.txt').write_text('cmake\n')
            (root / 'kvmem/CMakeLists.txt').write_text('kvmem\n')
            (root / 'ui/package-lock.json').write_text('{}\n')
            (root / 'backends/patches/llamacpp-a.patch').write_text('llama\n')
            (root / 'backends/patches/polystrata-a.patch').write_text('poly\n')
            versions = {'llamacpp': {'base_commit': 'a'}, 'polystrata': {'base_commit': 'b'},
                        'ninfer': {'base_commit': 'c'}}
            (root / 'backends/versions.json').write_text(json.dumps(versions))

            llama_before = cache_key.compute_key('llamacpp-cuda', root)
            poly_before = cache_key.compute_key('polystrata', root)

            # Mutating polystrata or ninfer must NOT invalidate llamacpp-cuda cache key.
            versions['polystrata']['base_commit'] = 'b2'
            versions['ninfer']['base_commit'] = 'c2'
            (root / 'backends/patches/polystrata-a.patch').write_text('poly2\n')
            (root / 'backends/versions.json').write_text(json.dumps(versions))

            self.assertEqual(cache_key.compute_key('llamacpp-cuda', root), llama_before)
            self.assertNotEqual(cache_key.compute_key('polystrata', root), poly_before)


if __name__ == '__main__':
    unittest.main()
