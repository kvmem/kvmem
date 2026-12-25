"""Read the worker contract without loading a model or initializing a GPU."""
import copy
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import struct
import subprocess
from .recall import SEALKV_FORMATS, require_recall_features, resource_defaults, token_constraints, mtp_history_default


def pe_gpu_backend(executable):
    """Return 'hip', 'cuda', or None from a Windows PE executable's import table."""
    if os.name != 'nt' or not executable:
        return None
    try:
        path = Path(executable)
        if not path.is_file():
            return None
        with path.open('rb') as f:
            dos = f.read(64)
            if len(dos) < 64 or dos[:2] != b'MZ':
                return None
            pe_off = struct.unpack_from('<I', dos, 60)[0]
            f.seek(pe_off)
            sig = f.read(24)
            if len(sig) < 24 or sig[:4] != b'PE\0\0':
                return None
            num_sections = struct.unpack_from('<H', sig, 6)[0]
            opt_size = struct.unpack_from('<H', sig, 20)[0]
            if not 1 <= num_sections <= 128 or not 120 <= opt_size <= 4096:
                return None
            opt = f.read(opt_size)
            if len(opt) < opt_size:
                return None
            magic = struct.unpack_from('<H', opt, 0)[0]
            dd_off = 112 if magic == 0x20B else (96 if magic == 0x10B else None)
            if dd_off is None or dd_off + 16 > len(opt):
                return None
            imp_rva, _imp_size = struct.unpack_from('<II', opt, dd_off + 8)
            if not imp_rva:
                return None
            sections = []
            for _ in range(num_sections):
                sec = f.read(40)
                if len(sec) < 40:
                    return None
                vsize, vrva, raw_size, raw_ptr = struct.unpack_from('<IIII', sec, 8)
                sections.append((vrva, max(vsize, raw_size), raw_ptr, raw_size))

            def rva_to_off(rva):
                for vrva, span, raw_ptr, raw_size in sections:
                    if vrva <= rva < vrva + span and (rva - vrva) < raw_size:
                        return raw_ptr + (rva - vrva)
                return None

            imp_off = rva_to_off(imp_rva)
            if imp_off is None:
                return None
            has_hip = has_cuda = False
            for i in range(512):
                f.seek(imp_off + i * 20)
                desc = f.read(20)
                if len(desc) < 20 or desc == b'\0' * 20:
                    break
                name_rva = struct.unpack_from('<I', desc, 12)[0]
                if not name_rva:
                    continue
                name_off = rva_to_off(name_rva)
                if name_off is None:
                    continue
                f.seek(name_off)
                dll = f.read(256).split(b'\0', 1)[0].decode('ascii', errors='ignore').lower()
                if dll.startswith(('amdhip64', 'hipblas')):
                    has_hip = True
                elif dll.startswith(('cublas64_', 'cudart64_')) or dll == 'nvcuda.dll':
                    has_cuda = True
            if has_hip and not has_cuda:
                return 'hip'
            if has_cuda and not has_hip:
                return 'cuda'
            return None
    except (OSError, struct.error):
        return None


def strategy_profile(capabilities, selected):
    """Return only an explicitly declared strategy, never a legacy substitute."""
    if selected not in ('legacy', 'layerwise'):
        raise ValueError('Unknown recall strategy')
    profiles = capabilities.get('recall_strategies', {})
    profile = profiles.get(selected) if isinstance(profiles, dict) else None
    if selected == 'layerwise' and (type(capabilities.get('recall_strategy_revision')) is not int
            or capabilities['recall_strategy_revision'] < 1 or not isinstance(profile, dict)
            or profile.get('current_layer_q') is not True or profile.get('query_replay') is not False
            or profile.get('position_policy') != 'original'):
        return None
    if selected == 'layerwise' and isinstance(profile, dict):
        resource_defaults(profile)
        token_constraints(profile)
        specs = profile.get('speculative', {})
        if isinstance(specs, dict):
            for spec in specs.values():
                if not isinstance(spec, dict):
                    continue
                token_constraints(profile, spec)
                mtp_history_default(spec)
                policies = spec.get('history_policy_caps', {})
                if isinstance(policies, dict):
                    for policy in policies.values():
                        if isinstance(policy, dict):
                            token_constraints(profile, policy)
    return copy.deepcopy(profile) if isinstance(profile, dict) else None


def _identity(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


@lru_cache(maxsize=16)
def _digest(path, identity):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''): hasher.update(chunk)
    if _identity(Path(path)) != identity:
        raise ValueError('Worker changed during verification; retry after the update completes')
    return hasher.hexdigest()


def worker_digest(path):
    path = Path(path).resolve()
    return _digest(str(path), _identity(path))


def probe_worker(worker, backend, environment=None):
    path = Path(worker).resolve()
    identity = _identity(path)
    env = {**os.environ, **(environment or {}), 'CUDA_VISIBLE_DEVICES': '-1',
           'HIP_VISIBLE_DEVICES': '-1', 'ROCR_VISIBLE_DEVICES': '-1'}
    if backend in ('polystrata', 'llamacpp'):
        rocm_bins = []
        rocm_libs = []
        candidates = [path.parent / 'rocm']
        if path.parent.parent.name.lower() == 'workers':
            pkg = path.parent.parent.parent
            cuda_dir = pkg / 'runtime' / 'cuda'
            if os.name == 'nt' and cuda_dir.is_dir():
                rocm_bins.append(str(cuda_dir))
            candidates.append(pkg / 'runtime' / 'rocm')
            if backend == 'llamacpp':
                candidates.append(pkg / 'workers' / 'polystrata' / 'rocm')
        for key in ('ROCM_PATH', 'HIP_PATH'):
            if env.get(key):
                candidates.append(Path(env[key]))
        for base in candidates:
            bin_dir = base / 'bin'
            if bin_dir.is_dir():
                text = str(bin_dir)
                if text not in rocm_bins:
                    rocm_bins.append(text)
            lib_dir = base / 'lib'
            if os.name != 'nt' and lib_dir.is_dir():
                text = str(lib_dir)
                if text not in rocm_libs:
                    rocm_libs.append(text)
        if rocm_bins:
            current_path = env.get('PATH', '')
            env['PATH'] = os.pathsep.join(rocm_bins) + (os.pathsep + current_path if current_path else '')
        if rocm_libs:
            current_ld = env.get('LD_LIBRARY_PATH', '')
            env['LD_LIBRARY_PATH'] = os.pathsep.join(rocm_libs) + (os.pathsep + current_ld if current_ld else '')
    probe = dict(capture_output=True, encoding='utf-8', errors='replace', timeout=10, cwd=path.parent,
                 env=env,
                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        run = subprocess.run([str(path), '--kvmem-capabilities'], **probe)
        value = json.loads(run.stdout)
        if (run.returncode or not isinstance(value, dict) or value.get('schema_version') != 1
                or value.get('backend') != backend or value.get('query_scoring_revision', 0) < 2
                or not value.get('independent_graph_lrfu') or not value.get('signed_lrfu_hits')):
            raise ValueError('incompatible worker contract')
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise ValueError('Worker does not support this launch contract; update the complete package. ' + str(path)) from error
    if backend == 'ninfer':
        if _identity(path) != identity:
            raise ValueError('Worker changed during capability probing; retry after the update completes')
        # With no artifact argument, accepted options reach the missing-model
        # check without loading a model or initializing a GPU.
        for feature, args in (
            ('explicit_thinking_switches', ('--thinking', '--no-preserve-thinking')),
            ('host_embedding', ('--embedding-residency', 'host')),
        ):
            try:
                switches = subprocess.run([str(path), *args], **probe)
                value[feature] = bool(switches.returncode and 'artifact path is required' in switches.stderr)
            except (OSError, subprocess.TimeoutExpired):
                value[feature] = False
    digest = worker_digest(path)
    if _identity(path) != identity:
        raise ValueError('Worker changed during capability probing; retry after the update completes')
    value.update(executable_sha256=digest, path=str(path))
    return value


def supports_inkling_fp8(capabilities):
    models = capabilities.get('model_kv_formats')
    formats = models.get('inkling2_loop') if isinstance(models, dict) else None
    return isinstance(formats, list) and 'fp8' in formats


def supports_inkling_q4(capabilities):
    models = capabilities.get('model_kv_formats')
    formats = models.get('inkling2_loop') if isinstance(models, dict) else None
    return isinstance(formats, list) and 'q4_0' in formats


def supports_inkling_q8(capabilities):
    models = capabilities.get('model_kv_formats')
    formats = models.get('inkling2_loop') if isinstance(models, dict) else None
    return isinstance(formats, list) and 'q8_0' in formats


def supports_qwen4(capabilities):
    arches = capabilities.get('model_architectures')
    return isinstance(arches, list) and 'qwen4exp' in arches


def supports_qwen4_nvfp4(capabilities):
    models = capabilities.get('model_kv_formats')
    formats = models.get('qwen4exp') if isinstance(models, dict) else None
    return isinstance(formats, list) and 'nvfp4' in formats


def supports_qwen4_sealkv(capabilities, fmt):
    seal = capabilities.get('qwen4_sealkv')
    models = capabilities.get('model_kv_formats')
    formats = models.get('qwen4exp') if isinstance(models, dict) else None
    return (fmt in SEALKV_FORMATS and isinstance(seal, dict) and seal.get('serve') is True
            and isinstance(formats, list) and fmt in formats)


def supports_qwen4_dmtp(capabilities):
    return capabilities.get('qwen4_dmtp') is True


def supports_vision_overlay(capabilities):
    # The KVMem Vision overlay patch advertises this mode in the layerwise
    # profile and enables it on the legacy path as well.
    strategies = capabilities.get('recall_strategies')
    profile = strategies.get('layerwise') if isinstance(strategies, dict) else None
    residency = profile.get('vision_residency') if isinstance(profile, dict) else None
    return isinstance(residency, list) and 'overlay' in residency


def require_launch_features(capabilities, parameters):
    if parameters.get('Backend') == 'polystrata' and parameters.get('KvType') in SEALKV_FORMATS:
        if (parameters.get('ModelArchitecture', 'qwen4exp') != 'qwen4exp'
                or not supports_qwen4_sealkv(capabilities, parameters['KvType'])):
            raise ValueError('SealKV requires a Qwen4 CUDA worker with SealKV serving support')
    if (parameters.get('Backend') == 'ninfer' and parameters.get('Vision')
            and parameters.get('VisionResidency') == 'overlay' and not supports_vision_overlay(capabilities)):
        raise ValueError('所选 NInfer 不支持 GPU Vision Overlay，请更新后端。 / '
                         'This worker does not support NInfer GPU Vision overlay; update the backend.')
    if (parameters.get('Backend') == 'ninfer' and parameters.get('EmbeddingPlacement') == 'ram'
            and capabilities.get('host_embedding') is not True):
        raise ValueError('所选 NInfer 不支持将文本嵌入表放在 RAM，请更新后端。 / '
                         'This worker does not support NInfer host embeddings; update the backend.')
    if (parameters.get('Backend') == 'ninfer' and capabilities.get('explicit_thinking_switches') is False
            and (parameters.get('ThinkingMode') == 'on' or parameters.get('PreserveThinking') is False)):
        raise ValueError('当前 NInfer 无法在启动时显式开启思考或关闭历史思考保留，请更新后端。 / '
                         'Update the NInfer worker to explicitly enable thinking or disable reasoning history.')
    if (parameters.get('Backend') == 'llamacpp' and '--mcp-servers-config' in parameters.get('WorkerArgs', [])
            and capabilities.get('mcp_stdio') is not True):
        raise ValueError('Update the llama.cpp worker to a version with native stdio MCP support')
    if parameters.get('Lora') and capabilities.get('fixed_lora') is not True:
        raise ValueError('This worker does not support fixed LoRA; update the llama.cpp worker')
    batch_mtp = 'BatchMtpCap' in parameters or '--batch-mtp' in (parameters.get('WorkerArgs') or [])
    if parameters.get('Backend') == 'polystrata':
        if 'BatchMtpCap' in parameters and capabilities.get('qwen4_batch_mtp_cap') is not True:
            raise ValueError('Update the PolyStrata worker to use --batch-mtp-cap')
        if parameters.get('DraftVocabFile') and capabilities.get('qwen4_draft_vocab_file') is not True:
            raise ValueError('Update the PolyStrata worker to use --draft-vocab-file')
    if (parameters.get('Backend') == 'polystrata' and batch_mtp
            and capabilities.get('qwen4_batch_mtp') is not True):
        raise ValueError('当前 PolyStrata 后端不支持 Qwen4 并发 MTP，请更新后端。 / '
                         'Update the PolyStrata worker to use Qwen4 --batch-mtp')
    if parameters.get('Backend') == 'polystrata' and parameters.get('KvType') == 'q4_0':
        if (parameters.get('ModelArchitecture', 'inkling2_loop') not in ('inkling2_loop', 'inkling2')
                or parameters.get('Concurrency', 1) != 1 or not supports_inkling_q4(capabilities)):
            raise ValueError('Q4_0 KV requires Inkling 2 Mini, a Windows CUDA worker with Q4_0 support and concurrency 1')
    if parameters.get('Backend') == 'polystrata' and parameters.get('KvType') == 'nvfp4':
        if batch_mtp:
            formats = capabilities.get('qwen4_batch_mtp_kv_formats')
            if not isinstance(formats, list) or 'nvfp4' not in formats:
                raise ValueError('Update the PolyStrata worker to use NVFP4 with Qwen4 --batch-mtp')
        if parameters.get('ModelArchitecture', 'qwen4exp') != 'qwen4exp' or not supports_qwen4_nvfp4(capabilities):
            raise ValueError('NVFP4 KV requires Qwen4 and a PolyStrata CUDA worker with NVFP4 KV support (SM80+)')
    if parameters.get('Backend') == 'polystrata' and parameters.get('KvType') == 'fp8' and not supports_inkling_fp8(capabilities):
        raise ValueError('This worker does not support Inkling FP8 KV with KVMem')
    if (parameters.get('Backend') == 'polystrata' and parameters.get('KvType') == 'q8_0'
            and parameters.get('ModelArchitecture') in ('inkling2_loop', 'inkling2')
            and not supports_inkling_q8(capabilities)):
        raise ValueError('This worker does not support Inkling Q8_0 KV with KVMem')
    if (parameters.get('Backend') == 'polystrata' and parameters.get('ModelArchitecture') == 'qwen4exp'
            and not supports_qwen4(capabilities)):
        raise ValueError('当前 PolyStrata 后端程序不支持 Qwen4 (qwen4exp)，请更新后端程序。 / '
                         'This PolyStrata worker does not support Qwen4 (qwen4exp); update the worker.')
    if parameters.get('Backend') == 'polystrata' and parameters.get('SpeculativeMode') == 'dflash2':
        if (capabilities.get('qwen4_dflash2') is not True
                or parameters.get('DraftTokens', 5) > capabilities.get('qwen4_dflash2_max_drafts', 0)
                or parameters.get('KvType') not in capabilities.get('qwen4_dflash2_kv_formats', [])
                or parameters.get('Concurrency', 1) > capabilities.get('qwen4_dflash2_max_concurrency', 0)):
            raise ValueError('This PolyStrata worker does not support the selected Qwen4 DFlash2 configuration')
    if (parameters.get('Backend') == 'polystrata'
            and (parameters.get('SpeculativeMode') == 'dmtp' or parameters.get('DmtpDir'))
            and not supports_qwen4_dmtp(capabilities)):
        raise ValueError('当前 PolyStrata 后端程序不支持 Qwen4 DMTP，请升级到 poly.13+ 后端程序。 / '
                         'This PolyStrata worker does not support Qwen4 DMTP; update to poly.13+.')
    require_recall_features(capabilities, parameters)
    if (parameters.get('Backend') == 'ninfer' and parameters.get('RecallStrategy', 'legacy') == 'legacy'
            and any(parameters.get(key, 0) == 0 for key in ('QueryMaxTokens', 'QueryReplayMaxTokens'))):
        revision = capabilities.get('legacy_query_replay_revision')
        if type(revision) is not int or revision < 1:
            raise ValueError('This worker does not support NInfer full Query/replay (zero token limits); '
                             'update the complete NInfer package, or explicitly set both QueryMaxTokens '
                             'and QueryReplayMaxTokens to positive limits')
    admission_revision = capabilities.get('cache_admission_revision')
    if parameters.get('CacheMinTokens', 0) and (
            type(admission_revision) is not int or admission_revision < 1):
        raise ValueError('This worker does not support CacheMinTokens; update the complete backend package')
    checkpoint_revision = capabilities.get('checkpoint_recompute_revision')
    if parameters.get('CheckpointExtraRecomputeTokens', 0) and (
            type(checkpoint_revision) is not int or checkpoint_revision < 1):
        raise ValueError('This worker does not support checkpoint recompute limits; update the complete NInfer package')
    revision = capabilities.get('heads_tensor_parallel_revision')
    if parameters.get('TensorParallel') and (type(revision) is not int or revision < 1):
        raise ValueError('This worker does not support KVMem heads tensor parallelism; update the complete NInfer package')
