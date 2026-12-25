"""Unit tests for scripts/windows/package-unified.py (NVIDIA CUDA 12/13 & AMD HIP)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from launcher import update_check

_SPEC = importlib.util.spec_from_file_location('package_unified', ROOT / 'scripts/windows/package-unified.py')
package_unified = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(package_unified)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def _make_zip(zip_path: Path, root_name: str, files: dict[str, bytes], *,
              extra_raw: dict[str, bytes] | None = None,
              tamper_sum: str | None = None) -> str:
    sums = {name: _digest(data) for name, data in sorted(files.items())}
    if tamper_sum:
        sums[tamper_sum] = '0' * 64
    manifest = ''.join(f'{digest}  {name}\n' for name, digest in sums.items()).encode('utf-8')
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for name, data in sorted(files.items()):
            zf.writestr(f'{root_name}/{name}', data)
        zf.writestr(f'{root_name}/SHA256SUMS', manifest)
        for raw_name, raw_data in (extra_raw or {}).items():
            zf.writestr(raw_name, raw_data)
    return package_unified.sha(zip_path)


def _base_poly_files(*, gpu_backend: str, version: str = '0.20.poly2',
                     include_console_build: bool = False,
                     cuda_major: int = 13,
                     include_cudart: bool = False,
                     target: str | None = None,
                     hip_archs: list[str] | None = None,
                     rocm_version: str = '10.2.0a20260930',
                     include_ui_monitor: bool = False) -> dict[str, bytes]:
    ui_build = _json_bytes({'console_chat_protocol': 1})
    files: dict[str, bytes] = {
        'VERSION': (version + '\n').encode('utf-8'),
        'workers/polystrata/strata-poly.exe': b'POLY-WORKER-BYTES-' + gpu_backend.encode(),
        'workers/polystrata/msvcp140.dll': b'MSVC-MSVCP140',
        'workers/polystrata/vcruntime140.dll': b'MSVC-VCRUNTIME140',
        'runtime/python/python.exe': b'PY-EXE',
        'runtime/python/python312.zip': b'PY-STDLIB',
        'backends/polystrata/serve/server.py': b'# poly server\n',
        'tools/polystrata/server.py': b'# poly bridge\n',
        'ui/dist/index.html': b'<html>chat</html>',
        'ui/dist/ui-build.json': ui_build,
        'licenses/PolyStrata-LICENSE.txt': b'poly license\n',
        'provenance/validation.json': _json_bytes({'ok': True}),
    }
    if include_ui_monitor:
        for name in ('launcher.js', 'monitor.js', 'i18n.js'):
            files[f'ui/dist/monitor/{name}'] = b'old monitor'
    build_info: dict = {
        'backend': 'polystrata',
        'gpu_backend': gpu_backend,
        'version': version,
        'target': target or ('amd-rx9000' if gpu_backend == 'hip' else f'nvidia-cuda{cuda_major}'),
        'models_included': False,
    }
    if gpu_backend == 'cuda':
        build_info['cuda_archs'] = ['120-real'] if cuda_major == 13 else ['86-real', '89-real']
        files[f'workers/polystrata/cublas64_{cuda_major}.dll'] = f'CUBLAS-{cuda_major}'.encode()
        files[f'workers/polystrata/cublasLt64_{cuda_major}.dll'] = f'CUBLASLT-{cuda_major}'.encode()
        if include_cudart:
            files[f'workers/polystrata/cudart64_{cuda_major}.dll'] = f'CUDART-{cuda_major}'.encode()
    else:
        archs = hip_archs or ['gfx1200', 'gfx1201']
        build_info['hip_archs'] = archs
        build_info['rocm_version'] = rocm_version
        rocm_dlls = {
            'amdhip64_7.dll': b'AMDHIP64-7-10.2',
            'amd_comgr.dll': b'AMD-COMGR-10.2',
            'rocm_kpack.dll': b'ROCM-KPACK-10.2',
            'hipblas.dll': b'HIPBLAS-10.2',
            'rocblas.dll': b'ROCBLAS-10.2',
            'libhipblaslt.dll': b'HIPBLASLT-10.2',
            'rocsolver.dll': b'ROCSOLVER-10.2',
        }
        for dll, payload in rocm_dlls.items():
            files[f'workers/polystrata/rocm/bin/{dll}'] = payload
        for shadow in ('amdhip64_7.dll', 'amd_comgr.dll', 'rocm_kpack.dll'):
            files[f'workers/polystrata/{shadow}'] = rocm_dlls[shadow]
        files['workers/polystrata/rocm/bin/rocblas/library/TensileLibrary_gfx1201.co'] = b'ROCBLAS-GFX1201'
        files['workers/polystrata/rocm/bin/hipblaslt/library/gfx1201/lt.co'] = b'HIPBLASLT-GFX1201'
        files['workers/polystrata/rocm/.kpack/blas_lib_gfx1201.kpack'] = b'KPACK-GFX1201'
        files['workers/polystrata/rocm/licenses/NOTICE.txt'] = b'ROCm notice\n'
    files['BUILD-INFO.json'] = _json_bytes(build_info)
    if include_console_build:
        files['console-build.json'] = _json_bytes({
            'schema_version': 1,
            'supported_backends': ['polystrata'],
            'launch_contract_version': 3,
            'console_chat_protocol': 1,
            'chat_manifest_sha256': _digest(ui_build),
            'python_version': '3.12.13',
            'controller_files': {},
        })
    return files


class UnifiedPackageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='kvmem-unified-test-')
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _run_prepare(self, argv: list[str]):
        args = package_unified.build_parser().parse_args(argv)
        return package_unified.prepare(args)

    def test_legacy_ninfer_polystrata_cuda13_composition(self):
        poly_files = _base_poly_files(gpu_backend='cuda', cuda_major=13, include_console_build=True, include_ui_monitor=True)
        ui_hash = json.loads(poly_files['console-build.json'])['chat_manifest_sha256']
        ninfer_files = {
            'VERSION': b'0.20.ninfer2\n',
            'BUILD-INFO.json': _json_bytes({'backend': 'ninfer', 'gpu_backend': 'cuda', 'target': 'windows-x64-nvidia-50-sm120a'}),
            'console-build.json': _json_bytes({
                'schema_version': 1,
                'supported_backends': ['ninfer'],
                'launch_contract_version': 3,
                'console_chat_protocol': 1,
                'chat_manifest_sha256': ui_hash,
                'source_commit': 'deadbeef',
            }),
            'workers/ninfer/ninfer-kvmem-server.exe': b'NINFER-WORKER-BYTES',
            'workers/ninfer/cublas64_13.dll': b'CUBLAS-13',
            'workers/ninfer/cublasLt64_13.dll': b'CUBLASLT-13',
            'scripts/windows/start-ninfer.ps1': b'# ninfer launcher\n',
            'licenses/ninfer-LICENSE': b'ninfer license\n',
        }
        poly_zip = self.tmp / 'poly-cuda13.zip'
        ninfer_zip = self.tmp / 'ninfer-cuda13.zip'
        poly_sha = _make_zip(poly_zip, 'poly', poly_files)
        ninfer_sha = _make_zip(ninfer_zip, 'ninfer', ninfer_files)
        out = self.tmp / 'out-legacy'

        info = self._run_prepare([
            '--ninfer-zip', str(ninfer_zip), '--ninfer-sha256', ninfer_sha,
            '--polystrata-zip', str(poly_zip), '--polystrata-sha256', poly_sha,
            '--output-dir', str(out), '--version', '0.20.1', '--launcher-source', str(ROOT),
        ])
        self.assertEqual(info['backend'], 'multi')
        self.assertEqual(info['gpu_backend'], 'cuda')
        self.assertEqual(info['supported_backends'], ['ninfer', 'polystrata'])
        self.assertEqual(info['target'], 'windows-x64-nvidia-50-sm120a')
        self.assertTrue((out / 'runtime/cuda/cublas64_13.dll').is_file())
        self.assertTrue((out / 'runtime/cuda/cublasLt64_13.dll').is_file())
        self.assertFalse((out / 'workers/ninfer/cublas64_13.dll').exists())
        self.assertFalse((out / 'workers/polystrata/cublas64_13.dll').exists())
        self.assertTrue((out / 'scripts/windows/start-ninfer.ps1').is_file())
        self.assertEqual((out / 'workers/ninfer/ninfer-kvmem-server.exe').read_bytes(), b'NINFER-WORKER-BYTES')
        self.assertEqual((out / 'ui/dist/monitor/launcher.js').read_bytes(), (out / 'ui/monitor/launcher.js').read_bytes())
        self.assertEqual((out / 'ui/dist/monitor/launcher.css').read_bytes(), (out / 'ui/monitor/launcher.css').read_bytes())
        self.assertIn('NInfer', (out / 'README.md').read_text(encoding='utf-8'))
        with patch.object(update_check, 'current_platform', return_value='windows'):
            self.assertEqual(update_check.detect_channel(out), 'windows-x64-nvidia-unified')

    def test_llamacpp_polystrata_cuda12_bin_layout_without_console_build(self):
        poly_files = _base_poly_files(
            gpu_backend='cuda', cuda_major=12, include_cudart=True,
            include_console_build=False, target='nvidia-gtx10-16-rtx20-30-40-p100-v100',
        )
        llama_files = {
            'VERSION': b'0.21.0\n',
            'BUILD-INFO.json': _json_bytes({
                'component': 'Runtime',
                'version': '0.21.0',
                'base_commit': 'e6d2f39b',
                'build_options': {'GGML_CUDA': 'ON', 'CMAKE_CUDA_ARCHITECTURES': '86-real;89-real'},
            }),
            'bin/llama-kvmem-server.exe': b'LLAMA-CUDA12-SERVER',
            'bin/llama-kvmem-cli.exe': b'LLAMA-CUDA12-CLI',
            'bin/ggml-cuda.dll': b'GGML-CUDA12-DLL',
            'bin/cublas64_12.dll': b'CUBLAS-12',
            'bin/cublasLt64_12.dll': b'CUBLASLT-12',
            'bin/cudart64_12.dll': b'CUDART-12',
            'licenses/libtrellis-Apache-2.0.txt': b'trellis license\n',
        }
        poly_zip = self.tmp / 'poly-cuda12.zip'
        llama_zip = self.tmp / 'llama-cuda12.zip'
        poly_sha = _make_zip(poly_zip, 'kvmem-v0.20.poly2', poly_files)
        llama_sha = _make_zip(llama_zip, 'kvmem-llama-cuda12', llama_files)
        out = self.tmp / 'out-nv-cuda12'

        info = self._run_prepare([
            '--llamacpp-zip', str(llama_zip), '--llamacpp-sha256', llama_sha,
            '--polystrata-zip', str(poly_zip), '--polystrata-sha256', poly_sha,
            '--output-dir', str(out), '--version', '0.21.0', '--launcher-source', str(ROOT),
        ])
        self.assertEqual(info['backend'], 'multi')
        self.assertEqual(info['gpu_backend'], 'cuda')
        self.assertEqual(info['supported_backends'], ['llamacpp', 'polystrata'])
        self.assertEqual(info['target'], 'windows-x64-nvidia-gtx10-16-rtx20-30-40-p100-v100-unified')
        self.assertEqual(sorted(info['shared_cuda']), ['cublas64_12.dll', 'cublasLt64_12.dll', 'cudart64_12.dll'])
        for dll in ('cublas64_12.dll', 'cublasLt64_12.dll', 'cudart64_12.dll'):
            self.assertTrue((out / 'runtime/cuda' / dll).is_file())
            self.assertFalse((out / 'workers/llamacpp' / dll).exists())
            self.assertFalse((out / 'workers/polystrata' / dll).exists())
        self.assertEqual((out / 'workers/llamacpp/llama-kvmem-server.exe').read_bytes(), b'LLAMA-CUDA12-SERVER')
        self.assertTrue((out / 'workers/llamacpp/llama-kvmem-cli.exe').is_file())
        self.assertTrue((out / 'workers/llamacpp/ggml-cuda.dll').is_file())
        self.assertTrue((out / 'workers/llamacpp/msvcp140.dll').is_file())
        self.assertTrue((out / 'licenses/libtrellis-Apache-2.0.txt').is_file())
        self.assertFalse((out / 'scripts/windows/start-ninfer.ps1').exists())

        console_meta = json.loads((out / 'console-build.json').read_text(encoding='utf-8'))
        self.assertEqual(console_meta['supported_backends'], ['llamacpp', 'polystrata'])
        self.assertEqual(console_meta['launch_contract_version'], 3)
        self.assertEqual(console_meta['console_chat_protocol'], 1)
        for rel, expected_sha in console_meta['controller_files'].items():
            self.assertEqual(package_unified.sha(out / rel), expected_sha, rel)
        with patch.object(update_check, 'current_platform', return_value='windows'):
            self.assertEqual(update_check.detect_channel(out), 'windows-x64-nvidia-unified')

    def test_alternate_ui_manifest_path_supported_in_console_build(self):
        poly_files = _base_poly_files(gpu_backend='cuda', cuda_major=12)
        ui_bytes = poly_files.pop('ui/dist/ui-build.json')
        poly_files.pop('ui/dist/index.html')
        poly_files['workers/share/kvmem/ui/ui-build.json'] = ui_bytes
        poly_files['workers/share/kvmem/ui/index.html'] = b'<html>chat</html>'
        llama_files = {
            'VERSION': b'0.21.0\n',
            'BUILD-INFO.json': _json_bytes({'backend': 'llamacpp', 'gpu_backend': 'cuda'}),
            'bin/llama-kvmem-server.exe': b'LLAMA-CUDA12',
            'bin/cublas64_12.dll': b'CUBLAS-12',
            'bin/cublasLt64_12.dll': b'CUBLASLT-12',
        }
        poly_zip = self.tmp / 'poly-alt-ui.zip'
        llama_zip = self.tmp / 'llama-alt-ui.zip'
        poly_sha = _make_zip(poly_zip, 'poly', poly_files)
        llama_sha = _make_zip(llama_zip, 'llama', llama_files)
        out = self.tmp / 'out-alt-ui'
        self._run_prepare([
            '--llamacpp-zip', str(llama_zip), '--llamacpp-sha256', llama_sha,
            '--polystrata-zip', str(poly_zip), '--polystrata-sha256', poly_sha,
            '--output-dir', str(out), '--version', '0.21.0', '--launcher-source', str(ROOT),
        ])
        console_meta = json.loads((out / 'console-build.json').read_text(encoding='utf-8'))
        self.assertEqual(console_meta['chat_manifest_sha256'], _digest(ui_bytes))

    def test_llamacpp_polystrata_amd_hip_rocm_dedup_both_layouts(self):
        poly_files = _base_poly_files(
            gpu_backend='hip', include_console_build=False,
            target='amd-rx9000', hip_archs=['gfx1200', 'gfx1201'], rocm_version='10.2.0a20260930',
        )
        llama_files = {
            'VERSION': b'0.21.0\n',
            'BUILD-INFO.json': _json_bytes({
                'backend': 'llamacpp',
                'gpu_backend': 'hip',
                'hip_archs': ['gfx1101', 'gfx1200', 'gfx1201'],
                'rocm_version': '10.2.0a20260930',
                'version': '0.21.0',
            }),
            'workers/llamacpp/llama-kvmem-server.exe': b'LLAMA-HIP-SERVER',
            'workers/llamacpp/amdhip64_7.dll': b'AMDHIP64-7-10.2',
            'workers/llamacpp/hipblas.dll': b'HIPBLAS-10.2',
            'workers/llamacpp/rocblas.dll': b'ROCBLAS-10.2',
            'workers/llamacpp/rocm/bin/rocblas/library/TensileLibrary_gfx1201.co': b'ROCBLAS-GFX1201',
            'workers/llamacpp/rocm/.kpack/blas_lib_gfx1201.kpack': b'KPACK-GFX1201',
            'workers/llamacpp/rocm/bin/extra_llama_rocm.dll': b'EXTRA-LLAMA-ROCM-DLL',
            'workers/llamacpp/rocblas/library/TensileLibrary_llama_only_gfx1201.co': b'LLAMA-ONLY-TENSILE',
            'workers/llamacpp/hipblaslt/library/gfx1201/llama_only_lt.co': b'LLAMA-ONLY-LT',
            'workers/llamacpp/.kpack/llama_only.kpack': b'LLAMA-ONLY-KPACK',
            'licenses/ExLlamaV3-MIT.txt': b'exl3 license\n',
        }
        poly_zip = self.tmp / 'poly-hip.zip'
        llama_zip = self.tmp / 'llama-hip.zip'
        poly_sha = _make_zip(poly_zip, 'kvmem-v0.20.poly2', poly_files)
        llama_sha = _make_zip(llama_zip, 'kvmem-llama-hip', llama_files)

        for layout, expected_rocm_dir in (('polystrata', 'workers/polystrata/rocm'), ('runtime', 'runtime/rocm')):
            with self.subTest(rocm_layout=layout):
                out = self.tmp / f'out-amd-{layout}'
                info = self._run_prepare([
                    '--llamacpp-zip', str(llama_zip), '--llamacpp-sha256', llama_sha,
                    '--polystrata-zip', str(poly_zip), '--polystrata-sha256', poly_sha,
                    '--output-dir', str(out), '--version', '0.21.0', '--launcher-source', str(ROOT),
                    '--rocm-layout', layout,
                ])
                self.assertEqual(info['backend'], 'multi')
                self.assertEqual(info['gpu_backend'], 'hip')
                self.assertEqual(info['supported_backends'], ['llamacpp', 'polystrata'])
                self.assertEqual(info['target'], 'windows-x64-amd-rx9000-unified')
                self.assertEqual(info['rocm_version'], '10.2.0a20260930')
                self.assertEqual(info['hip_archs'], ['gfx1200', 'gfx1201'])
                self.assertEqual(info['shared_rocm_dir'], expected_rocm_dir)
                self.assertTrue((out / expected_rocm_dir / 'bin/hipblas.dll').is_file())
                self.assertTrue((out / expected_rocm_dir / 'bin/rocblas/library/TensileLibrary_gfx1201.co').is_file())
                self.assertTrue((out / expected_rocm_dir / '.kpack/blas_lib_gfx1201.kpack').is_file())
                # Overlapping ROCm files are deduplicated, while non-overlapping llamacpp-unique ROCm files are preserved!
                self.assertFalse((out / 'workers/llamacpp/hipblas.dll').exists())
                self.assertFalse((out / 'workers/llamacpp/rocblas.dll').exists())
                self.assertFalse((out / 'workers/llamacpp/rocm/bin/rocblas/library/TensileLibrary_gfx1201.co').exists())
                self.assertFalse((out / 'workers/llamacpp/rocm/.kpack/blas_lib_gfx1201.kpack').exists())
                self.assertEqual((out / 'workers/llamacpp/rocm/bin/extra_llama_rocm.dll').read_bytes(), b'EXTRA-LLAMA-ROCM-DLL')
                self.assertEqual((out / 'workers/llamacpp/rocblas/library/TensileLibrary_llama_only_gfx1201.co').read_bytes(), b'LLAMA-ONLY-TENSILE')
                self.assertEqual((out / 'workers/llamacpp/hipblaslt/library/gfx1201/llama_only_lt.co').read_bytes(), b'LLAMA-ONLY-LT')
                self.assertEqual((out / 'workers/llamacpp/.kpack/llama_only.kpack').read_bytes(), b'LLAMA-ONLY-KPACK')
                self.assertEqual((out / 'workers/llamacpp/llama-kvmem-server.exe').read_bytes(), b'LLAMA-HIP-SERVER')
                for shadow in ('amdhip64_7.dll', 'amd_comgr.dll', 'rocm_kpack.dll', 'msvcp140.dll'):
                    self.assertTrue((out / 'workers/llamacpp' / shadow).is_file(), shadow)
                self.assertTrue((out / 'licenses/ExLlamaV3-MIT.txt').is_file())
                self.assertFalse((out / 'scripts/windows/start-ninfer.ps1').exists())
                self.assertIn('AMD ROCm/HIP', (out / 'README.md').read_text(encoding='utf-8'))
                with patch.object(update_check, 'current_platform', return_value='windows'):
                    self.assertEqual(update_check.detect_channel(out), 'windows-x64-amd-unified')

    def test_fail_closed_rejections(self):
        poly_cuda_zip = self.tmp / 'poly-cuda.zip'
        poly_cuda_sha = _make_zip(poly_cuda_zip, 'p', _base_poly_files(gpu_backend='cuda', cuda_major=12))
        poly_hip_zip = self.tmp / 'poly-hip.zip'
        poly_hip_sha = _make_zip(poly_hip_zip, 'p', _base_poly_files(gpu_backend='hip', hip_archs=['gfx1200', 'gfx1201']))

        llama_hip_files = {
            'VERSION': b'0.21.0\n',
            'BUILD-INFO.json': _json_bytes({
                'backend': 'llamacpp', 'gpu_backend': 'hip',
                'hip_archs': ['gfx1200', 'gfx1201'], 'rocm_version': '10.2.0a20260930',
            }),
            'workers/llamacpp/llama-kvmem-server.exe': b'LLAMA-HIP',
            'workers/llamacpp/amdhip64_7.dll': b'AMDHIP64-7-10.2',
            'workers/llamacpp/hipblas.dll': b'HIPBLAS-10.2',
        }
        llama_hip_zip = self.tmp / 'llama-hip.zip'
        llama_hip_sha = _make_zip(llama_hip_zip, 'l', llama_hip_files)

        # 1. Mixed vendor (HIP llamacpp + CUDA polystrata)
        out = self.tmp / 'fail-mixed'
        with self.assertRaisesRegex(ValueError, 'GPU backend mismatch'):
            self._run_prepare([
                '--llamacpp-zip', str(llama_hip_zip), '--llamacpp-sha256', llama_hip_sha,
                '--polystrata-zip', str(poly_cuda_zip), '--polystrata-sha256', poly_cuda_sha,
                '--output-dir', str(out), '--version', '0.21.0', '--launcher-source', str(ROOT),
            ])
        self.assertFalse(out.exists())

        # 2. ROCm DLL hash mismatch
        bad_rocm_files = dict(llama_hip_files, **{'workers/llamacpp/hipblas.dll': b'HIPBLAS-DIFFERENT'})
        bad_rocm_zip = self.tmp / 'llama-bad-rocm.zip'
        bad_rocm_sha = _make_zip(bad_rocm_zip, 'l', bad_rocm_files)
        out = self.tmp / 'fail-rocm-hash'
        with self.assertRaisesRegex(ValueError, 'ROCm runtime mismatch'):
            self._run_prepare([
                '--llamacpp-zip', str(bad_rocm_zip), '--llamacpp-sha256', bad_rocm_sha,
                '--polystrata-zip', str(poly_hip_zip), '--polystrata-sha256', poly_hip_sha,
                '--output-dir', str(out), '--version', '0.21.0', '--launcher-source', str(ROOT),
            ])
        self.assertFalse(out.exists())

        # 3. ROCm version mismatch
        bad_ver_files = dict(llama_hip_files)
        bad_ver_files['BUILD-INFO.json'] = _json_bytes({
            'backend': 'llamacpp', 'gpu_backend': 'hip',
            'hip_archs': ['gfx1200', 'gfx1201'], 'rocm_version': '7.2.0',
        })
        bad_ver_zip = self.tmp / 'llama-bad-ver.zip'
        bad_ver_sha = _make_zip(bad_ver_zip, 'l', bad_ver_files)
        out = self.tmp / 'fail-rocm-ver'
        with self.assertRaisesRegex(ValueError, 'ROCm version mismatch'):
            self._run_prepare([
                '--llamacpp-zip', str(bad_ver_zip), '--llamacpp-sha256', bad_ver_sha,
                '--polystrata-zip', str(poly_hip_zip), '--polystrata-sha256', poly_hip_sha,
                '--output-dir', str(out), '--version', '0.21.0', '--launcher-source', str(ROOT),
            ])
        self.assertFalse(out.exists())

        # 4. HIP architecture coverage mismatch
        bad_arch_files = dict(llama_hip_files)
        bad_arch_files['BUILD-INFO.json'] = _json_bytes({
            'backend': 'llamacpp', 'gpu_backend': 'hip',
            'hip_archs': ['gfx1101'], 'rocm_version': '10.2.0a20260930',
        })
        bad_arch_zip = self.tmp / 'llama-bad-arch.zip'
        bad_arch_sha = _make_zip(bad_arch_zip, 'l', bad_arch_files)
        out = self.tmp / 'fail-hip-arch'
        with self.assertRaisesRegex(ValueError, 'HIP architecture mismatch'):
            self._run_prepare([
                '--llamacpp-zip', str(bad_arch_zip), '--llamacpp-sha256', bad_arch_sha,
                '--polystrata-zip', str(poly_hip_zip), '--polystrata-sha256', poly_hip_sha,
                '--output-dir', str(out), '--version', '0.21.0', '--launcher-source', str(ROOT),
            ])
        self.assertFalse(out.exists())

        # 5. CUDA DLL hash mismatch
        bad_cuda_files = {
            'VERSION': b'0.21.0\n',
            'BUILD-INFO.json': _json_bytes({'backend': 'llamacpp', 'gpu_backend': 'cuda'}),
            'bin/llama-kvmem-server.exe': b'LLAMA-CUDA',
            'bin/cublas64_12.dll': b'CUBLAS-12-WRONG',
            'bin/cublasLt64_12.dll': b'CUBLASLT-12',
        }
        bad_cuda_zip = self.tmp / 'llama-bad-cuda.zip'
        bad_cuda_sha = _make_zip(bad_cuda_zip, 'l', bad_cuda_files)
        out = self.tmp / 'fail-cuda-hash'
        with self.assertRaisesRegex(ValueError, 'CUDA runtime mismatch'):
            self._run_prepare([
                '--llamacpp-zip', str(bad_cuda_zip), '--llamacpp-sha256', bad_cuda_sha,
                '--polystrata-zip', str(poly_cuda_zip), '--polystrata-sha256', poly_cuda_sha,
                '--output-dir', str(out), '--version', '0.21.0', '--launcher-source', str(ROOT),
            ])
        self.assertFalse(out.exists())

        # 6. Mutually exclusive CLI flags
        with self.assertRaisesRegex(ValueError, 'either --ninfer-zip'):
            self._run_prepare([
                '--ninfer-zip', str(llama_hip_zip), '--ninfer-sha256', llama_hip_sha,
                '--llamacpp-zip', str(llama_hip_zip), '--llamacpp-sha256', llama_hip_sha,
                '--polystrata-zip', str(poly_hip_zip), '--polystrata-sha256', poly_hip_sha,
                '--output-dir', str(self.tmp / 'fail-both'), '--version', '0.21.0', '--launcher-source', str(ROOT),
            ])

        # 7. Path traversal & payload checksum tamper
        trav_zip = self.tmp / 'trav.zip'
        trav_sha = _make_zip(trav_zip, 'l', llama_hip_files, extra_raw={'l/../escape.txt': b'bad'})
        with self.assertRaisesRegex(ValueError, 'Unsafe input archive path'):
            self._run_prepare([
                '--llamacpp-zip', str(trav_zip), '--llamacpp-sha256', trav_sha,
                '--polystrata-zip', str(poly_hip_zip), '--polystrata-sha256', poly_hip_sha,
                '--output-dir', str(self.tmp / 'fail-trav'), '--version', '0.21.0', '--launcher-source', str(ROOT),
            ])

        tamper_zip = self.tmp / 'tamper.zip'
        tamper_sha = _make_zip(tamper_zip, 'l', llama_hip_files, tamper_sum='workers/llamacpp/llama-kvmem-server.exe')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            self._run_prepare([
                '--llamacpp-zip', str(tamper_zip), '--llamacpp-sha256', tamper_sha,
                '--polystrata-zip', str(poly_hip_zip), '--polystrata-sha256', poly_hip_sha,
                '--output-dir', str(self.tmp / 'fail-tamper'), '--version', '0.21.0', '--launcher-source', str(ROOT),
            ])


if __name__ == '__main__':
    unittest.main()
