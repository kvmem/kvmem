"""Compose verified NInfer or llama.cpp + PolyStrata release ZIPs without native rebuilds.

The output directory must be new. Run the package acceptance checks before
archiving or distributing it. Input workers remain byte-identical.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import zipfile


CUDA_DLLS = ('cublas64_13.dll', 'cublasLt64_13.dll')
CUDA_SHARED_DLL_RE = re.compile(
    r'^(?:cublas64|cublasLt64|cudart64|curand64|cusolver64|cusparse64|nvrtc64|nvrtc-builtins64)_[0-9]+\.dll$',
    re.IGNORECASE,
)
CUBLAS_CORE_RE = re.compile(r'^cublas(Lt)?64_([0-9]+)\.dll$', re.IGNORECASE)
ROCM_TOP_SHADOW_RE = re.compile(r'^(?:amdhip64_[0-9]+|amd_comgr[^/]*|rocm_kpack)\.dll$', re.IGNORECASE)
ROCM_RUNTIME_DLL_RE = re.compile(
    r'^(?:amdhip64_[0-9]+|amd_comgr[^/]*|rocm_kpack|hipblas|rocblas|libhipblaslt|'
    r'libtensilelite-host|origami|rocsolver|hiprtc[^/]*|hipfft|rocfft|rocsparse|rocrand)\.dll$',
    re.IGNORECASE,
)
VC_CRT_RE = re.compile(r'^(?:msvcp|vcruntime|concrt|vcomp)140(?:_[a-z0-9_]+)?\.dll$', re.IGNORECASE)

METADATA = {'BUILD-INFO.json', 'console-build.json', 'SHA256SUMS',
            'README.md', 'RELEASE-NOTES.md', 'START-HERE.txt', 'VERSION'}
UPDATE_CHECK = 'scripts/launcher/update_check.py'
COMMON_OVERLAYS = (
    'START-HERE-CN.bat', 'START-HERE-EN.bat',
    'scripts/local-console.py', 'scripts/console_chat.py', 'scripts/console_hardware.py',
    'scripts/console_memory.py', 'scripts/console_radiance.py', 'scripts/console_state.py',
    'scripts/model_health.py', 'scripts/check-recall-worker.py',
    'scripts/windows_amd_hardware.py', 'scripts/windows_gpu_hardware.py',
    'scripts/launcher-capabilities.json', 'scripts/speculative-capabilities.json',
    'scripts/launcher/__init__.py', 'scripts/launcher/config.py', 'scripts/launcher/export.py',
    'scripts/launcher/keep_bands.py', 'scripts/launcher/plan.py', 'scripts/launcher/polystrata.py',
    'scripts/launcher/radiance.py', 'scripts/launcher/recall.py', 'scripts/launcher/services.py',
    'scripts/launcher/systemd.py', UPDATE_CHECK, 'scripts/launcher/worker.py',
    'scripts/launcher/working_set_pins.py',
    'scripts/windows/describe-launch-json.ps1', 'scripts/windows/native-process.ps1',
    'scripts/windows/query-scoring.ps1', 'scripts/windows/recall-strategy.ps1',
    'scripts/windows/select-model.ps1', 'scripts/windows/start-backend.ps1',
    'scripts/windows/start-dflash2.ps1', 'scripts/windows/start-polystrata.ps1',
    'scripts/windows/start-ui.ps1', 'scripts/windows/token-settings.ps1',
    'ui/monitor/index.html', 'ui/monitor/monitor.css', 'ui/monitor/monitor.js',
    'ui/monitor/i18n.js', 'ui/monitor/launcher.css', 'ui/monitor/launcher.js',
    'ui/monitor/console-shell.js', 'ui/monitor/console-shell.css',
    'ui/monitor/logs.js', 'ui/monitor/logs.css',
    'ui/monitor/history-export.html', 'ui/monitor/Strata-LICENSE.txt',
    'ui/monitor/Outfit-OFL.txt', 'ui/monitor/outfit-latin-wght.woff2',
)
NINFER_OVERLAYS = ('scripts/windows/start-ninfer.ps1',)
OVERLAYS = COMMON_OVERLAYS + NINFER_OVERLAYS


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def _normalize_arch_list(raw):
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw if str(x).strip()]
    elif isinstance(raw, str):
        items = [x.strip() for x in re.split(r'[;,\s]+', raw) if x.strip()]
    else:
        items = []
    return list(dict.fromkeys(items))


def _detect_python_version(out_dir, fallback='3.12.13'):
    py_dir = out_dir / 'runtime/python'
    if py_dir.is_dir():
        for entry in sorted(py_dir.glob('python3*.zip')):
            m = re.fullmatch(r'python(\d)(\d+)\.zip', entry.name, re.IGNORECASE)
            if m:
                major, minor = m.group(1), m.group(2)
                if fallback and fallback.startswith(f'{major}.{minor}.'):
                    return fallback
                return f'{major}.{minor}'
    return fallback


class Package:
    def __init__(self, path, expected):
        self.path = Path(path).resolve()
        if sha(self.path) != expected.lower():
            raise ValueError('Input ZIP SHA-256 mismatch: ' + str(self.path))
        self.sha256 = expected.lower()
        self.zip = zipfile.ZipFile(self.path)
        self.files = {}
        self.files_ci = {}
        roots = set()
        for entry in self.zip.infolist():
            parts = PurePosixPath(entry.filename).parts
            if (len(parts) < 2 or '..' in parts or entry.filename.startswith('/')
                    or '\\' in entry.filename or ':' in entry.filename):
                raise ValueError('Unsafe input archive path: ' + entry.filename)
            roots.add(parts[0])
            if entry.is_dir():
                continue
            name = '/'.join(parts[1:])
            key = name.casefold()
            if key in self.files_ci:
                raise ValueError('Duplicate archive entry: ' + name)
            self.files[name] = entry
            self.files_ci[key] = name
        if len(roots) != 1:
            raise ValueError('Input must have one package root')
        self.sums = {}
        for line in self.read('SHA256SUMS').decode('utf-8-sig').splitlines():
            digest, name = line.split('  ', 1)
            if name in self.sums or not re.fullmatch('[a-f0-9]{64}', digest):
                raise ValueError('Invalid input checksum manifest')
            self.sums[name] = digest
        if set(self.sums) != set(self.files) - {'SHA256SUMS'}:
            raise ValueError('Input manifest does not cover the whole package')
        for name, digest in self.sums.items():
            with self.zip.open(self.files[name]) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError('Input payload checksum mismatch: ' + name)
        self.build_info = json.loads(self.read('BUILD-INFO.json').decode('utf-8-sig')) if 'BUILD-INFO.json' in self.files else {}
        self.console = json.loads(self.read('console-build.json').decode('utf-8-sig')) if 'console-build.json' in self.files else {}
        self.version = (
            self.read('VERSION').decode('utf-8-sig').strip()
            if 'VERSION' in self.files
            else str(self.build_info.get('version') or '').strip()
        )
        if not self.version:
            raise ValueError('Input package is missing VERSION: ' + str(self.path))

    def read(self, name):
        return self.zip.read(self.files[name])

    def copy(self, name, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.zip.open(self.files[name]) as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst, 8 << 20)

    def ui_manifest_path(self):
        for candidate in ('ui/dist/ui-build.json', 'workers/share/kvmem/ui/ui-build.json', 'share/kvmem/ui/ui-build.json'):
            if candidate in self.files:
                return candidate
        return None

    def ui_manifest(self):
        path = self.ui_manifest_path()
        return json.loads(self.read(path).decode('utf-8-sig')) if path else None

    def detect_backend(self):
        supported = self.console.get('supported_backends')
        if isinstance(supported, list) and len(supported) == 1 and isinstance(supported[0], str):
            return supported[0].lower()
        backend = str(self.build_info.get('backend') or '').lower()
        if backend in ('ninfer', 'polystrata', 'llamacpp'):
            return backend
        has_ninfer = any(p in self.files for p in ('workers/ninfer/ninfer-kvmem-server.exe', 'bin/ninfer-kvmem-server.exe'))
        has_poly = 'workers/polystrata/strata-poly.exe' in self.files
        has_llama = any(p in self.files for p in ('workers/llamacpp/llama-kvmem-server.exe', 'bin/llama-kvmem-server.exe'))
        found = [b for b, ok in (('ninfer', has_ninfer), ('polystrata', has_poly), ('llamacpp', has_llama)) if ok]
        if len(found) == 1:
            return found[0]
        return ''

    def worker_prefix(self, backend):
        if backend == 'llamacpp':
            if 'workers/llamacpp/llama-kvmem-server.exe' in self.files:
                return 'workers/llamacpp/'
            if 'bin/llama-kvmem-server.exe' in self.files:
                return 'bin/'
            raise ValueError('Missing llama-kvmem-server.exe in llama.cpp package')
        if backend == 'ninfer':
            if 'workers/ninfer/ninfer-kvmem-server.exe' in self.files:
                return 'workers/ninfer/'
            raise ValueError('Missing workers/ninfer/ninfer-kvmem-server.exe in NInfer package')
        if backend == 'polystrata':
            if 'workers/polystrata/strata-poly.exe' in self.files:
                return 'workers/polystrata/'
            raise ValueError('Missing workers/polystrata/strata-poly.exe in PolyStrata package')
        raise ValueError('Unsupported component backend: ' + backend)

    def detect_gpu_backend(self):
        explicit = str(self.build_info.get('gpu_backend') or '').lower()
        build_opts = self.build_info.get('build_options') if isinstance(self.build_info.get('build_options'), dict) else {}
        target = str(self.build_info.get('target') or '').lower()
        dll_names = [Path(n).name for n in self.files if n.lower().endswith('.dll') and not n.lower().startswith('runtime/python/')]
        has_hip_dll = any(re.match(r'^amdhip64_\d+\.dll$', d, re.IGNORECASE) for d in dll_names)
        has_cuda_dll = any(CUDA_SHARED_DLL_RE.match(d) for d in dll_names)
        is_hip_meta = (
            explicit == 'hip'
            or str(build_opts.get('GGML_HIP') or '').upper() == 'ON'
            or bool(self.build_info.get('hip_archs'))
            or bool(self.build_info.get('rocm_version'))
            or any(tok in target for tok in ('amd', 'rocm', 'gfx'))
        )
        is_cuda_meta = (
            explicit == 'cuda'
            or str(build_opts.get('GGML_CUDA') or '').upper() == 'ON'
            or bool(self.build_info.get('cuda_archs'))
            or any(tok in target for tok in ('nvidia', 'cuda', 'rtx', 'gtx', 'sm120'))
        )
        if (is_hip_meta or has_hip_dll) and (is_cuda_meta or has_cuda_dll):
            raise ValueError('Ambiguous mixed CUDA/HIP package: ' + str(self.path))
        if is_hip_meta or has_hip_dll:
            return 'hip'
        if is_cuda_meta or has_cuda_dll:
            return 'cuda'
        return ''

    def hip_archs(self):
        archs = _normalize_arch_list(self.build_info.get('hip_archs'))
        if not archs:
            opts = self.build_info.get('build_options') if isinstance(self.build_info.get('build_options'), dict) else {}
            archs = _normalize_arch_list(opts.get('GPU_TARGETS') or opts.get('AMDGPU_TARGETS'))
        return archs

    def cuda_archs(self):
        archs = _normalize_arch_list(self.build_info.get('cuda_archs'))
        if not archs:
            opts = self.build_info.get('build_options') if isinstance(self.build_info.get('build_options'), dict) else {}
            archs = _normalize_arch_list(opts.get('CMAKE_CUDA_ARCHITECTURES'))
        return archs


def _resolve_target(args, primary_backend, gpu_backend, primary, poly):
    if getattr(args, 'target', None):
        return args.target.strip()
    if primary_backend == 'ninfer':
        return 'windows-x64-nvidia-50-sm120a'
    poly_target = str(poly.build_info.get('target') or '').strip().lower()
    if poly_target:
        base = re.sub(r'-(?:polystrata|llamacpp|ninfer|unified)$', '', poly_target)
        if not base.startswith('windows-x64-'):
            base = 'windows-x64-' + base
        return base + '-unified'
    return 'windows-x64-amd-unified' if gpu_backend == 'hip' else 'windows-x64-nvidia-unified'


def _render_readme(version, primary_backend, gpu_backend, primary, poly, target, shared_rocm_dir, hip_archs, cuda_archs, rocm_version):
    if primary_backend == 'ninfer':
        return f'''# KVMem {version} · Windows RTX 50 · 双后端统一版

同一个控制台选择 NInfer（稠密模型）或 PolyStrata（MoE 模型）。

1. 将完整 ZIP 解压到新目录。安装兼容 CUDA 13.2 的 NVIDIA 驱动和 Microsoft Visual C++ x64 运行库。
2. 双击 START-HERE-CN.bat，确认控制台 IP 和端口（回车保留默认；0.0.0.0 允许局域网访问），然后选择后端、本地模型和显卡，检查配置后启动。
3. NInfer 使用转换后的 .ninfer 模型；PolyStrata 使用 Qwen4 / Qwen3.5 MoE / Gemma 4 / Inkling 2 等 GGUF 模型，首次启动在本机导出 tokenizer。
4. 同一个控制台切换后端前，先停止当前模型服务，再选择另一后端并启动。

组件：NInfer {primary.version}；PolyStrata {poly.version}。两个引擎程序保持原发布包字节不变。
NInfer 极速档、质量档不设独立 thinking token 上限。PolyStrata 默认 B=36K、R=4K，thinking 不设固定上限。
模型、显卡能力和 KV 缓存按后端独立；合包不会扩大各后端支持的模型范围，也不跨后端转移 KV。
本包只适用于 Windows x64 / RTX 50（sm_120a）；PolyStrata 需要 AVX2 CPU，仅单 GPU。
Python、聊天界面及 CUDA 运行库离线随包提供；不含模型，无需安装 Python、Node.js 或 CUDA Toolkit。
两份完全相同的 cuBLAS 合为 runtime/cuda 中的一份，由控制台/启动脚本为子进程加载。
请使用随包启动器；直接运行 worker 时需自行将本包 runtime/cuda 加入该进程的 PATH。
普通启动脚本仍可使用 scripts/windows/start-backend.ps1 -Backend ninfer 或 -Backend polystrata。

## English

Extract into a new directory and run START-HERE-EN.bat. Confirm the console IP and
port (Enter keeps defaults; 0.0.0.0 allows LAN access). Select NInfer for supported
dense .ninfer models, or PolyStrata for Qwen4 / Qwen3.5 MoE / Gemma 4 / Inkling 2 GGUF models. Supply models separately.
Stop the current model service before changing backend. One console manages one
active backend at a time; switching unloads the model and its process-local KV cache.
The complete portable Python runtime, Chat and shared CUDA libraries are bundled.
Use the included launchers, which configure the private runtime path automatically.
Windows x64, RTX 50 (sm_120a), a CUDA 13.2-compatible driver and the Microsoft Visual
C++ x64 Runtime are required; PolyStrata requires AVX2 and supports a single GPU.
See BUILD-INFO.json for component identities and provenance/validation.json for
unified-package acceptance. Original component reports are preserved separately.
'''

    if gpu_backend == 'hip':
        arch_note = ', '.join(hip_archs) if hip_archs else target
        rocm_note = f'ROCm {rocm_version}' if rocm_version else 'ROCm HIP'
        return f'''# KVMem {version} · Windows AMD ROCm/HIP · 双后端统一版

同一个控制台选择 llama.cpp（通用 / EXL3 / IQ / DFlash2 GGUF 模型）或 PolyStrata（Qwen4 / Qwen3.5 MoE / Gemma 4 / Inkling 2 GGUF 模型）。

1. 将完整 ZIP 解压到新目录（建议使用纯英文路径）。安装兼容的 AMD Adrenalin 显卡驱动即可，无需单独安装 Python、Node.js 或 ROCm SDK。
2. 双击 START-HERE-CN.bat，确认控制台 IP 和端口（回车保留默认；0.0.0.0 允许局域网访问），然后选择后端、本地 GGUF 模型和 AMD 显卡，检查配置后启动。
3. llama.cpp 支持 GGUF 稠密与 MoE 模型（含 EXL3 Trellis 量化与 DFlash2 投机采样）；PolyStrata 针对 Qwen4 / Qwen3.5 MoE / Gemma 4 / Inkling 2 等 GGUF 模型优化，首次启动在本机导出 tokenizer。
4. 同一个控制台切换后端前，先停止当前模型服务，再选择另一后端并启动。

组件：llama.cpp {primary.version}；PolyStrata {poly.version}。两个引擎程序保持原发布包字节不变。
适用目标：{target}（HIP 架构：{arch_note}；随包 {rocm_note} 运行库，共享于 {shared_rocm_dir}）。
模型、显卡能力和 KV 缓存按后端独立；合包不会扩大各后端支持的模型范围，也不跨后端转移 KV。
请使用随包启动器；直接运行 worker 时需自行将本包 {shared_rocm_dir}/bin 加入该进程的 PATH 并设置 ROCM_PATH/HIP_PATH。
命令行启动可使用 scripts/windows/start-backend.ps1 -Backend llamacpp 或 -Backend polystrata。

## English

Extract into a new ASCII directory and run START-HERE-EN.bat. Confirm the console IP
and port (Enter keeps defaults; 0.0.0.0 allows LAN access). Select llama.cpp for GGUF
models (including EXL3 trellis quantization and DFlash2 speculative decoding) or
PolyStrata for Qwen4 / Qwen3.5 MoE / Gemma 4 / Inkling 2 GGUF models. Supply models separately.
Stop the current model service before changing backend. One console manages one
active backend at a time; switching unloads the model and its process-local KV cache.
The complete portable Python runtime, Chat, VC++ runtime and shared {rocm_note}
runtime ({shared_rocm_dir}) are bundled; no separate Python, Node.js or ROCm SDK install is required.
Target: {target} (HIP architectures: {arch_note}; compatible AMD driver and AVX2 CPU required).
Use the included launchers, which configure the private ROCm path automatically.
CLI launchers: scripts/windows/start-backend.ps1 -Backend llamacpp or -Backend polystrata.
See BUILD-INFO.json for component identities and provenance/validation.json for acceptance evidence.
'''

    arch_note = ', '.join(cuda_archs) if cuda_archs else target
    return f'''# KVMem {version} · Windows NVIDIA CUDA · 双后端统一版

同一个控制台选择 llama.cpp（通用 / EXL3 / IQ / DFlash2 GGUF 模型）或 PolyStrata（Qwen4 / Qwen3.5 MoE / Gemma 4 / Inkling 2 GGUF 模型）。

1. 将完整 ZIP 解压到新目录（建议使用纯英文路径）。安装兼容的 NVIDIA 显卡驱动即可，无需单独安装 Python、Node.js 或 CUDA Toolkit。
2. 双击 START-HERE-CN.bat，确认控制台 IP 和端口（回车保留默认；0.0.0.0 允许局域网访问），然后选择后端、本地 GGUF 模型和 NVIDIA 显卡，检查配置后启动。
3. llama.cpp 支持 GGUF 稠密与 MoE 模型（含 EXL3 Trellis 量化与 DFlash2 投机采样）；PolyStrata 针对 Qwen4 / Qwen3.5 MoE / Gemma 4 / Inkling 2 等 GGUF 模型优化，首次启动在本机导出 tokenizer。
4. 同一个控制台切换后端前，先停止当前模型服务，再选择另一后端并启动。

组件：llama.cpp {primary.version}；PolyStrata {poly.version}。两个引擎程序保持原发布包字节不变。
适用目标：{target}（CUDA 架构：{arch_note}）。
模型、显卡能力和 KV 缓存按后端独立；合包不会扩大各后端支持的模型范围，也不跨后端转移 KV。
两份完全相同的 CUDA 运行库 DLL 合为 runtime/cuda 中的一份，由控制台/启动脚本为子进程加载。
请使用随包启动器；直接运行 worker 时需自行将本包 runtime/cuda 加入该进程的 PATH。
命令行启动可使用 scripts/windows/start-backend.ps1 -Backend llamacpp 或 -Backend polystrata。

## English

Extract into a new ASCII directory and run START-HERE-EN.bat. Confirm the console IP
and port (Enter keeps defaults; 0.0.0.0 allows LAN access). Select llama.cpp for GGUF
models (including EXL3 trellis quantization and DFlash2 speculative decoding) or
PolyStrata for Qwen4 / Qwen3.5 MoE / Gemma 4 / Inkling 2 GGUF models. Supply models separately.
Stop the current model service before changing backend. One console manages one
active backend at a time; switching unloads the model and its process-local KV cache.
The complete portable Python runtime, Chat, VC++ runtime and shared CUDA libraries
(runtime/cuda) are bundled; no separate Python, Node.js or CUDA Toolkit install is required.
Target: {target} (CUDA architectures: {arch_note}; compatible NVIDIA driver and AVX2 CPU required).
Use the included launchers, which configure the private runtime path automatically.
CLI launchers: scripts/windows/start-backend.ps1 -Backend llamacpp or -Backend polystrata.
See BUILD-INFO.json for component identities and provenance/validation.json for acceptance evidence.
'''


def _validate_args(args):
    has_ninfer = bool(args.ninfer_zip or args.ninfer_sha256)
    has_llama = bool(args.llamacpp_zip or args.llamacpp_sha256)
    if has_ninfer == has_llama:
        raise ValueError('Supply either --ninfer-zip/--ninfer-sha256 or --llamacpp-zip/--llamacpp-sha256, not both')
    if has_ninfer and not (args.ninfer_zip and args.ninfer_sha256):
        raise ValueError('Both --ninfer-zip and --ninfer-sha256 are required')
    if has_llama and not (args.llamacpp_zip and args.llamacpp_sha256):
        raise ValueError('Both --llamacpp-zip and --llamacpp-sha256 are required')
    if has_ninfer:
        return 'ninfer', args.ninfer_zip, args.ninfer_sha256
    return 'llamacpp', args.llamacpp_zip, args.llamacpp_sha256


def prepare(args):
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+(?:[-.][A-Za-z0-9]+)*', args.version):
        raise ValueError('Invalid unified release version')
    primary_backend, primary_zip, primary_sha = _validate_args(args)
    rocm_layout = getattr(args, 'rocm_layout', 'polystrata') or 'polystrata'
    if rocm_layout not in ('polystrata', 'runtime'):
        raise ValueError('Invalid --rocm-layout: ' + rocm_layout)
    out = Path(args.output_dir).resolve()
    if out.exists():
        raise ValueError('Output directory must be new')
    source = Path(args.launcher_source).resolve()
    primary = Package(primary_zip, primary_sha)
    poly = Package(args.polystrata_zip, args.polystrata_sha256)
    try:
        if primary.detect_backend() != primary_backend or poly.detect_backend() != 'polystrata':
            raise ValueError('Expected two qualified single-backend packages')

        poly_ui = poly.ui_manifest()
        if not poly_ui or poly_ui.get('console_chat_protocol') != 1:
            raise ValueError('PolyStrata package must contain unified console chat assets (console_chat_protocol=1)')
        if primary.console and poly.console:
            for key in ('launch_contract_version', 'console_chat_protocol', 'chat_manifest_sha256'):
                if key in primary.console and key in poly.console and primary.console[key] != poly.console[key]:
                    raise ValueError('Frontend contracts differ: ' + key)
        primary_ui = primary.ui_manifest()
        if primary_ui is not None and primary_ui.get('console_chat_protocol') not in (None, 1):
            raise ValueError('Primary package chat protocol is incompatible')

        primary_gpu = primary.detect_gpu_backend()
        poly_gpu = poly.detect_gpu_backend()
        if not primary_gpu or not poly_gpu or primary_gpu != poly_gpu:
            raise ValueError(f'GPU backend mismatch: {primary_backend}={primary_gpu or "unknown"}, polystrata={poly_gpu or "unknown"}')
        gpu_backend = primary_gpu
        if primary_backend == 'ninfer' and gpu_backend != 'cuda':
            raise ValueError('NInfer unified composition supports NVIDIA CUDA only')

        primary_prefix = primary.worker_prefix(primary_backend)
        poly_prefix = poly.worker_prefix('polystrata')
        primary_worker_rel = primary_prefix + ('ninfer-kvmem-server.exe' if primary_backend == 'ninfer' else 'llama-kvmem-server.exe')
        poly_worker_rel = poly_prefix + 'strata-poly.exe'

        shared_cuda_poly = {}
        shared_cuda_primary_ci = set()
        shared_rocm_dir = None
        rocm_version = None
        hip_archs = []
        cuda_archs = []
        poly_rocm_bin_ci = {}
        primary_rocm_skip_ci = set()
        shadow_from_poly_rocm = []

        if gpu_backend == 'cuda':
            cuda_archs = poly.cuda_archs() or primary.cuda_archs()
            poly_cuda = {}
            for name in poly.files:
                if name.startswith(poly_prefix) and '/' not in name[len(poly_prefix):]:
                    leaf = name[len(poly_prefix):]
                    if CUDA_SHARED_DLL_RE.match(leaf):
                        poly_cuda[leaf.casefold()] = (leaf, name)
            primary_cuda = {}
            for name in primary.files:
                if name.startswith(primary_prefix) and '/' not in name[len(primary_prefix):]:
                    leaf = name[len(primary_prefix):]
                    if CUDA_SHARED_DLL_RE.match(leaf):
                        primary_cuda[leaf.casefold()] = (leaf, name)
            common_keys = sorted(set(poly_cuda) & set(primary_cuda))
            core_majors = {}
            for key in common_keys:
                leaf, p_rel = primary_cuda[key]
                _, poly_rel = poly_cuda[key]
                if primary.sums[p_rel] != poly.sums[poly_rel]:
                    raise ValueError('CUDA runtime mismatch; cannot share ' + leaf)
                shared_cuda_poly[poly_rel] = leaf
                shared_cuda_primary_ci.add(key)
                m = CUBLAS_CORE_RE.match(leaf)
                if m:
                    core_majors.setdefault(m.group(2), set()).add('lt' if m.group(1) else 'blas')
            if not any(parts == {'blas', 'lt'} for parts in core_majors.values()):
                raise ValueError('CUDA runtime mismatch; matching cublas64 and cublasLt64 DLLs are required in both packages')
        else:
            poly_rocm_ver = str(poly.build_info.get('rocm_version') or '').strip()
            primary_rocm_ver = str(primary.build_info.get('rocm_version') or '').strip()
            if poly_rocm_ver and primary_rocm_ver and poly_rocm_ver != primary_rocm_ver:
                raise ValueError(f'ROCm version mismatch: {primary_backend}={primary_rocm_ver}, polystrata={poly_rocm_ver}')
            rocm_version = poly_rocm_ver or primary_rocm_ver or None

            poly_archs = poly.hip_archs()
            primary_archs = primary.hip_archs()
            if poly_archs and primary_archs and not (set(poly_archs) <= set(primary_archs)):
                raise ValueError(f'HIP architecture mismatch: {primary_backend}={primary_archs} does not cover polystrata={poly_archs}')
            hip_archs = poly_archs or primary_archs

            poly_rocm_prefix = 'workers/polystrata/rocm/'
            poly_rocm_rel = {}
            for name in poly.files:
                if name.startswith(poly_rocm_prefix):
                    sub = name[len(poly_rocm_prefix):]
                    poly_rocm_rel[sub.casefold()] = name
                    if sub.lower().startswith('bin/') and '/' not in sub[4:] and sub.lower().endswith('.dll'):
                        poly_rocm_bin_ci[sub[4:].casefold()] = name
            if not any(re.match(r'^amdhip64_\d+\.dll$', k) for k in poly_rocm_bin_ci):
                raise ValueError('PolyStrata HIP package is missing workers/polystrata/rocm/bin/amdhip64_*.dll')

            # Verify every overlapping ROCm file/DLL in primary is byte-identical before deduplicating.
            primary_rocm_sub_prefix = primary_prefix + 'rocm/'
            primary_top_dlls_ci = {}
            for name in primary.files:
                if name.startswith(primary_rocm_sub_prefix):
                    sub_key = name[len(primary_rocm_sub_prefix):].casefold()
                    if sub_key in poly_rocm_rel:
                        if primary.sums[name] != poly.sums[poly_rocm_rel[sub_key]]:
                            raise ValueError('ROCm runtime mismatch; cannot share ' + name)
                        primary_rocm_skip_ci.add(name.casefold())
                elif name.startswith(primary_prefix):
                    rel = name[len(primary_prefix):]
                    if rel.lower().startswith(('rocblas/', 'hipblaslt/', '.kpack/')):
                        sub_key = ('bin/' + rel if not rel.lower().startswith('.kpack/') else rel).casefold()
                        if sub_key in poly_rocm_rel:
                            if primary.sums[name] != poly.sums[poly_rocm_rel[sub_key]]:
                                raise ValueError('ROCm runtime mismatch; cannot share ' + name)
                            primary_rocm_skip_ci.add(name.casefold())
                    elif '/' not in rel and rel.lower().endswith('.dll'):
                        low = rel.casefold()
                        primary_top_dlls_ci[low] = name
                        if low in poly_rocm_bin_ci and primary.sums[name] != poly.sums[poly_rocm_bin_ci[low]]:
                            raise ValueError('ROCm runtime mismatch; cannot share ' + rel)
                        if ROCM_RUNTIME_DLL_RE.match(rel) and not ROCM_TOP_SHADOW_RE.match(rel) and low in poly_rocm_bin_ci:
                            primary_rocm_skip_ci.add(name.casefold())
            # Ensure llama-kvmem-server.exe shadows any stale System32 amdhip64/amd_comgr/rocm_kpack (#468/#461).
            for low, poly_rel in sorted(poly_rocm_bin_ci.items()):
                leaf = Path(poly_rel).name
                if ROCM_TOP_SHADOW_RE.match(leaf) and low not in primary_top_dlls_ci:
                    shadow_from_poly_rocm.append((poly_rel, leaf))
            shared_rocm_dir = 'runtime/rocm' if rocm_layout == 'runtime' else 'workers/polystrata/rocm'

        out.mkdir(parents=True)

        # Use the full PolyStrata Python runtime as one unit, never overlay it
        # with another runtime's differently versioned DLLs/stdlib.
        for name in poly.files:
            if name in METADATA or name.startswith('provenance/'):
                target = out / 'provenance/components/polystrata' / name
            elif gpu_backend == 'cuda' and name in shared_cuda_poly:
                target = out / 'runtime/cuda' / shared_cuda_poly[name]
            elif gpu_backend == 'hip' and rocm_layout == 'runtime' and name.startswith('workers/polystrata/rocm/'):
                target = out / 'runtime/rocm' / name[len('workers/polystrata/rocm/'):]
            else:
                target = out / name
            poly.copy(name, target)

        primary_dest_prefix = 'workers/' + primary_backend + '/'
        for name in primary.files:
            if name in METADATA or name.startswith('provenance/'):
                target = out / 'provenance/components' / primary_backend / name
            elif name.startswith(primary_prefix):
                rel = name[len(primary_prefix):]
                if gpu_backend == 'cuda' and '/' not in rel and rel.casefold() in shared_cuda_primary_ci:
                    continue
                if gpu_backend == 'hip' and name.casefold() in primary_rocm_skip_ci:
                    continue
                target = out / primary_dest_prefix / rel
            elif name.startswith('licenses/') and not (out / name).exists():
                target = out / name
            elif primary_backend == 'ninfer' and name == 'scripts/windows/start-ninfer.ps1':
                target = out / name
            else:
                continue
            primary.copy(name, target)

        if gpu_backend == 'hip':
            for poly_rel, leaf in shadow_from_poly_rocm:
                dest = out / primary_dest_prefix / leaf
                if not dest.exists():
                    poly.copy(poly_rel, dest)
            # Ensure VC++ CRT DLLs from PolyStrata are also present beside llama-kvmem-server.exe if missing.
            for name in poly.files:
                if name.startswith(poly_prefix) and '/' not in name[len(poly_prefix):]:
                    leaf = name[len(poly_prefix):]
                    if VC_CRT_RE.match(leaf):
                        dest = out / primary_dest_prefix / leaf
                        if not dest.exists():
                            poly.copy(name, dest)
        elif primary_backend == 'llamacpp':
            for name in poly.files:
                if name.startswith(poly_prefix) and '/' not in name[len(poly_prefix):]:
                    leaf = name[len(poly_prefix):]
                    if VC_CRT_RE.match(leaf):
                        dest = out / primary_dest_prefix / leaf
                        if not dest.exists():
                            poly.copy(name, dest)

        active_overlays = COMMON_OVERLAYS + (NINFER_OVERLAYS if primary_backend == 'ninfer' else ())
        for name in active_overlays:
            dst = out / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, dst)
        # Keep the monitor embedded in Chat in sync with the console monitor when present.
        if (out / 'ui/dist/monitor').is_dir():
            for name in ('launcher.js', 'launcher.css', 'monitor.js', 'i18n.js'):
                src_asset = out / 'ui/monitor' / name
                if src_asset.is_file():
                    shutil.copyfile(src_asset, out / 'ui/dist/monitor' / name)
        if primary_backend == 'ninfer':
            launcher_text = (out / 'ui/monitor/launcher.js').read_text(encoding='utf-8-sig')
            preset = re.search(r'const ninferDefaultPreset=\{([^}]+)\}', launcher_text)
            if not preset or "ThinkingMode:'on'" not in preset[1] or 'ThinkingBudget:0' not in preset[1]:
                raise ValueError('NInfer presets must explicitly enable thinking with no separate cap')

        (out / 'VERSION').write_text(args.version + '\n', encoding='utf-8')
        supported_backends = [primary_backend, 'polystrata']
        worker_dest_paths = {
            primary_backend: primary_dest_prefix + ('ninfer-kvmem-server.exe' if primary_backend == 'ninfer' else 'llama-kvmem-server.exe'),
            'polystrata': 'workers/polystrata/strata-poly.exe',
        }
        worker_src_paths = {primary_backend: primary_worker_rel, 'polystrata': poly_worker_rel}
        components = {}
        for backend, package in [(primary_backend, primary), ('polystrata', poly)]:
            worker_dst = worker_dest_paths[backend]
            worker_src = worker_src_paths[backend]
            if sha(out / worker_dst) != package.sums[worker_src]:
                raise ValueError('Worker changed during composition')
            components[backend] = dict(
                version=package.version,
                worker=worker_dst,
                worker_sha256=package.sums[worker_src],
                source_commit=package.console.get('source_commit') or package.build_info.get('base_commit'),
                source_archive=package.path.name,
                source_archive_sha256=package.sha256,
                prior_validation=f'provenance/components/{backend}/provenance/validation.json',
            )

        resolved_target = _resolve_target(args, primary_backend, gpu_backend, primary, poly)
        python_version = _detect_python_version(out, str(poly.console.get('python_version') or '3.12.13'))
        info = dict(
            schema_version=1,
            version=args.version,
            backend='multi',
            gpu_backend=gpu_backend,
            supported_backends=supported_backends,
            components=components,
            target=resolved_target,
            models_included=False,
            kv_cross_backend_transfer=False,
            native_compiles=0,
            cuda_compiles=0,
            python_runtime=f'PolyStrata complete portable Python {python_version} runtime',
            launcher_overlays={name: sha(out / name) for name in active_overlays},
            validation='provenance/validation.json; component evidence is historical, not a full rerun',
        )
        if gpu_backend == 'cuda':
            info['shared_cuda'] = {
                leaf: sha(out / 'runtime/cuda' / leaf)
                for leaf in sorted(shared_cuda_poly.values())
            }
            if cuda_archs:
                info['cuda_archs'] = cuda_archs
        else:
            info['rocm_layout'] = rocm_layout
            info['shared_rocm_dir'] = shared_rocm_dir
            rocm_bin_out = out / shared_rocm_dir / 'bin'
            info['shared_rocm'] = {
                dll.name: sha(dll)
                for dll in sorted(rocm_bin_out.glob('*.dll'), key=lambda p: p.name.casefold())
            }
            if hip_archs:
                info['hip_archs'] = hip_archs
            if rocm_version:
                info['rocm_version'] = rocm_version

        write_json(out / 'BUILD-INFO.json', info)

        controllers = set(active_overlays)
        for name in poly.console.get('controller_files', ()):
            if (out / name).is_file():
                controllers.add(name)
        if primary_backend == 'ninfer' and (out / 'scripts/windows/start-ninfer.ps1').is_file():
            controllers.add('scripts/windows/start-ninfer.ps1')
        chat_manifest_rel = poly.ui_manifest_path()
        console = dict(
            schema_version=1,
            version=args.version,
            supported_backends=supported_backends,
            components={k: v['version'] for k, v in components.items()},
            launch_contract_version=poly.console.get('launch_contract_version', 3),
            console_chat_protocol=poly.console.get('console_chat_protocol', poly_ui.get('console_chat_protocol', 1)),
            chat_manifest_sha256=sha(out / chat_manifest_rel),
            offline_console=True,
            models_included=False,
            python_version=python_version,
            controller_files={name: sha(out / name) for name in sorted(controllers)},
        )
        write_json(out / 'console-build.json', console)

        readme = _render_readme(
            args.version, primary_backend, gpu_backend, primary, poly,
            resolved_target, shared_rocm_dir, hip_archs, cuda_archs, rocm_version,
        )
        (out / 'README.md').write_text(readme, encoding='utf-8')
        (out / 'START-HERE.txt').write_text(readme, encoding='utf-8')
        write_json(out / 'provenance/composition.json', info)
        print(json.dumps(dict(
            package=str(out),
            gpu_backend=gpu_backend,
            supported_backends=supported_backends,
            components=console['components'],
            native_compiles=0,
            cuda_compiles=0,
        ), ensure_ascii=True), flush=True)
        return info
    finally:
        primary.zip.close()
        poly.zip.close()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ninfer-zip')
    parser.add_argument('--ninfer-sha256')
    parser.add_argument('--llamacpp-zip')
    parser.add_argument('--llamacpp-sha256')
    for name in ('polystrata-zip', 'polystrata-sha256', 'output-dir', 'version', 'launcher-source'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--target', help='Optional target identifier override for BUILD-INFO.json')
    parser.add_argument('--rocm-layout', choices=('polystrata', 'runtime'), default='polystrata',
                        help='Shared ROCm tree location for AMD HIP unified packages')
    return parser


if __name__ == '__main__':
    prepare(build_parser().parse_args())
