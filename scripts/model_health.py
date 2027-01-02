"""Bounded CPU-only model inspection. Never imports a worker or reads weight payloads.

The report distinguishes container facts from runtime compatibility. This module is
also a subprocess entry point so the controller can enforce a wall-clock timeout.
"""
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import time

MAX_DIRECTORY = 16 * 1024 * 1024
MAX_RESOURCE = 1024 * 1024
MAX_TENSORS = 200000
MAX_PARTS = 128
MAX_COMPANION_SCAN = 16
_PLE_TENSOR = 'per_layer_token_embd.weight'
_PLE_ARRAY_TYPES = {
    'qwen4exp.ple.head_offsets': (4, 10),
    'qwen4exp.ple.head_vocab_sizes': (4, 10),
    'qwen4exp.ple.layers': (0, 1, 2, 3, 4, 5, 10, 11),
    'qwen4exp.ple.layer_multipliers': (4, 5, 10, 11),
}
FIELDS = {'Backend', 'Model', 'Worker', 'Gpu', 'RocmPath', 'FastPrefill', 'Vision', 'VisionResidency', 'Mmproj', 'VisionWorker',
          'Tokenizer', 'ChatTemplateFile', 'SpeculativeMode', 'MtpDrafts', 'DraftTokens', 'DraftModel',
          'DmtpDir', 'DmtpWeights', 'DraftScreen', 'Leviathan', 'KvType', 'DraftVocabFile', 'BatchMtpCap',
          'RecallStrategy', 'Concurrency', 'RetainedSessions',
          'Context', 'HostMiB', 'DiskEnabled', 'DiskMiB', 'Budget', 'Reserve'}

ACTIVE_EFFORTS = ('minimal', 'low', 'medium', 'high', 'xhigh', 'max')
EXL3_TRELLIS_TYPES = frozenset({44, 45, 46, 47, 48, 49, 150, 151, 152, 153, 154})
_EFFORT_MAP_RE = re.compile(r'\b[a-zA-Z0-9_]*effort_map\s*=\s*\{([^}]{1,1000})\}')
_EFFORT_PAIR_RE = re.compile(r'''["']([a-zA-Z0-9_-]+)["']\s*:\s*([0-9]+(?:\.[0-9]+)?)''')
_EFFORT_COND_RE = re.compile(r'\b[a-zA-Z0-9_]*reasoning_effort\s*(?:==|!=|(?:not\s+)?in)\s*([^\n%}]+)')
_EFFORT_DEFAULT_RE = re.compile(r'\b[a-zA-Z0-9_]*reasoning_effort\s*\|\s*default\(\s*["\']([a-zA-Z0-9_-]+)["\'](?:\s*,\s*(?:true|false))?\s*\)')
_NEXTN_EH_PROJ_RE = re.compile(r'^blk\.(\d+)\.nextn\.eh_proj\.weight$')
_BLK_INDEX_RE = re.compile(r'^blk\.(\d+)\.')
_SPLIT_GGUF_RE = re.compile(r'(.+)-(\d{5})-of-(\d{5})\.gguf', re.I)


def poly_kv_detail(arch, selected, formats):
    choices = ', '.join(map(str, formats)) or '无 / none'
    return f'PolyStrata · {arch} · KV={selected} · 可选格式 / Available formats — {choices}'


def classify_gguf_companion(meta, names):
    """Return 'mmproj', 'draft', or 'mtp_draft' if GGUF is a companion asset rather than a main model, else None."""
    arch = str((meta or {}).get('general.architecture') or '').strip().lower()
    gtype = str((meta or {}).get('general.type') or '').strip().lower()
    if arch == 'clip' or gtype == 'mmproj':
        return 'mmproj'
    if arch in ('dflash', 'gemma4-assistant'):
        return 'draft'
    has_nextn = any('nextn' in n for n in names)
    if has_nextn:
        blk_indices = set()
        nextn_blk_indices = set()
        for n in names:
            m = _BLK_INDEX_RE.match(n)
            if m:
                idx = int(m.group(1))
                blk_indices.add(idx)
                if '.nextn.' in n:
                    nextn_blk_indices.add(idx)
        if (blk_indices and blk_indices <= nextn_blk_indices) or (not blk_indices and 'token_embd.weight' not in names):
            return 'mtp_draft'
    return None


def inspect_gguf_summary(path):
    """Bounded header-only summary across shards of a real GGUF file, or None if not a GGUF file."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with p.open('rb') as f:
            if f.read(4) != b'GGUF':
                return None
    except OSError:
        return None
    ins = Inspection({'Backend': 'llamacpp', 'Model': str(p)}, p.parent)
    first = ins.gguf(p)
    meta = first['metadata']
    names = set(first['names'])
    exl3 = bool(first.get('exl3_trellis'))
    count = meta.get('split.count', 1)
    if type(count) is int and 1 < count <= MAX_PARTS:
        match = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf', p.name, re.I)
        if match and int(match[3]) == count and int(match[2]) == 1 and meta.get('split.no') == 0:
            for index in range(1, count):
                part_path = p.with_name(f'{match[1]}-{index+1:05}-of-{count:05}.gguf')
                if part_path.is_file():
                    part = ins.gguf(part_path)
                    names.update(part['names'])
                    exl3 = exl3 or bool(part.get('exl3_trellis'))
    arch = str(meta.get('general.architecture') or '').strip().lower()
    return {
        'architecture': arch,
        'metadata': meta,
        'names': names,
        'exl3_trellis': exl3,
        'companion_kind': classify_gguf_companion(meta, names),
    }


def same_polystrata_mtp_family(target_arch, draft_arch):
    a = str(target_arch or '').strip().lower()
    b = str(draft_arch or '').strip().lower()
    if not a or not b:
        return False
    if a == b:
        return True
    return {a, b} <= {'qwen35moe', 'clover_moe'}


def validate_polystrata_external_mtp(target_arch, target_meta, draft_info):
    """Validate an external homogeneous MTP GGUF overriding embedded MTP on PolyStrata.

    Returns (True, src_layer_int, None) on success, or (False, None, (code, zh, en, detail)) on error.
    """
    arch = str(target_arch or '').strip().lower()
    draft_meta = draft_info.get('metadata') or {}
    draft_names = set(draft_info.get('names') or ())
    draft_arch = str(draft_meta.get('general.architecture') or '').strip().lower()
    err_code = 'qwen4_draft_model_unsupported' if arch == 'qwen4exp' else 'poly_external_mtp_incompatible'
    if not same_polystrata_mtp_family(arch, draft_arch):
        return False, None, (
            err_code,
            f'外部草稿 GGUF 架构不匹配（当前为 {draft_arch or "unknown"}，需要同架构 {arch} 的 MTP GGUF）',
            f'External draft GGUF architecture mismatch (got {draft_arch or "unknown"}, expected homogeneous {arch} MTP GGUF)',
            f'target={arch}, draft={draft_arch or "unknown"}',
        )
    bc = target_meta.get(arch + '.block_count') if isinstance(target_meta, dict) else None
    npl = target_meta.get(arch + '.nextn_predict_layers') if isinstance(target_meta, dict) else None
    if isinstance(bc, int) and bc > 0:
        n_layer = bc - npl if (isinstance(npl, int) and 0 <= npl < bc) else bc
    else:
        n_layer = None
    src_layer = None
    if n_layer is not None and f'blk.{n_layer}.nextn.eh_proj.weight' in draft_names:
        src_layer = n_layer
    elif 'blk.0.nextn.eh_proj.weight' in draft_names:
        src_layer = 0
    elif n_layer is None:
        for name in sorted(draft_names):
            m = _NEXTN_EH_PROJ_RE.match(name)
            if m:
                src_layer = int(m.group(1))
                break
    if src_layer is None:
        expected = f'blk.{n_layer}.nextn.eh_proj.weight / blk.0.nextn.eh_proj.weight' if n_layer is not None else 'blk.<N>.nextn.eh_proj.weight'
        return False, None, (
            err_code,
            '外部草稿 GGUF 不包含匹配的 MTP 预测层（缺少 nextn.eh_proj.weight）',
            'External draft GGUF has no matching MTP block (missing nextn.eh_proj.weight)',
            f'expected {expected}',
        )
    if (f'blk.{src_layer}.nextn.embed_tokens.weight' in draft_names or
            f'blk.{src_layer}.nextn.shared_head_head.weight' in draft_names):
        return False, None, (
            'poly_external_mtp_private_head',
            '外部 MTP GGUF 包含独立的 nextn embed/lm_head，PolyStrata 暂不支持',
            'External MTP GGUF carries private nextn.embed_tokens / nextn.shared_head_head tensors unsupported by PolyStrata',
            f'blk.{src_layer}',
        )
    return True, src_layer, None


def validate_polystrata_dflash2(target_arch, target_meta, draft_path):
    """Check the local draft pair before allocating a GPU. Tensor loading stays in the native worker."""
    if target_arch != 'qwen4exp':
        raise ValueError('DFlash2 requires a Qwen4 target (qwen4exp)')
    path = Path(draft_path or '')
    if path.suffix.lower() != '.safetensors' or not path.is_file():
        raise ValueError('DFlash2 requires an existing .safetensors DraftModel')
    config = path.with_name('config.json')
    try:
        if config.stat().st_size > 1024 * 1024:
            raise ValueError('config.json is too large')
        cfg = json.loads(config.read_text(encoding='utf-8'))
        if not isinstance(cfg, dict) or 'DFlash2DraftModel' not in (cfg.get('architectures') or []):
            raise ValueError('expected DFlash2DraftModel in config.json')
        dflash_cfg = cfg.get('dflash_config') or {}
        if dflash_cfg.get('mtp_prefix') or dflash_cfg.get('mtp'):
            raise ValueError('this checkpoint is a DMTP drafter (mtp_prefix=true); select DMTP mode instead of DFlash2')
        taps = dflash_cfg.get('target_layer_ids')
        width = cfg.get('hidden_size')
        if (not isinstance(taps, list) or not taps or type(width) is not int or width <= 0
                or any(type(i) is not int or not 0 <= i < target_meta.get('qwen4exp.block_count', 41) for i in taps)
                or width != target_meta.get('qwen4exp.embedding_length', width)
                or cfg.get('block_size') != 8):
            raise ValueError('incompatible Qwen4 hidden size, block size or target layers')
        with path.open('rb') as fp:
            size = int.from_bytes(fp.read(8), 'little')
            payload = path.stat().st_size - 8 - size
            if not 0 < size <= 16 * 1024 * 1024 or payload <= 0:
                raise ValueError('invalid safetensors header size')
            header = json.loads(fp.read(size))
        if header.get('fc.weight', {}).get('shape') != [width, len(taps) * width]:
            raise ValueError('incompatible DFlash2 fc.weight')
        for key, tensor in header.items():
            if key == '__metadata__':
                continue
            begin, end = tensor['data_offsets']
            if not 0 <= begin <= end <= payload:
                raise ValueError('truncated DFlash2 tensor data')
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ValueError(f'Invalid DFlash2 weights or adjacent config.json ({exc})') from exc


def _is_dmtp_dir_candidate(directory):
    try:
        path = Path(directory)
        if not path.is_dir():
            return False
        cfg_path = path / 'config.json'
        if not cfg_path.is_file():
            return False
        has_weights = (path / 'model.safetensors').is_file() or any(
            p.is_file() and p.suffix.lower() == '.safetensors' for p in path.iterdir()
        )
        if not has_weights:
            return False
        raw = cfg_path.read_bytes()
        if len(raw) > MAX_RESOURCE:
            return False
        cfg = json.loads(raw.decode('utf-8'))
        if not isinstance(cfg, dict):
            return False
        dflash_cfg = cfg.get('dflash_config') if isinstance(cfg.get('dflash_config'), dict) else {}
        return bool(
            dflash_cfg.get('mtp_prefix')
            or dflash_cfg.get('mtp')
            or cfg.get('tap_layers')
            or 'dmtp' in str(cfg.get('model_type', '')).lower()
            or any('dmtp' in str(a).lower() for a in (cfg.get('architectures') or ()))
        )
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return False


def find_adjacent_polystrata_dmtp_dir(model_path):
    """Locate a unique adjacent Qwen4 DMTP safetensors directory next to a GGUF model, or None."""
    try:
        model = Path(model_path).resolve()
    except OSError:
        return None
    parent = model.parent
    direct = [parent / 'dmtp', parent / 'Qwen4-35B-A3B-dmtp']
    found = [p for p in direct if _is_dmtp_dir_candidate(p)]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        return None
    try:
        children = [
            p for p in sorted(parent.iterdir())
            if p.is_dir() and 'dmtp' in p.name.lower() and _is_dmtp_dir_candidate(p)
        ]
    except OSError:
        children = []
    if len(children) == 1:
        return children[0]
    if len(children) > 1:
        return None
    grandparent = parent.parent
    if grandparent and grandparent != parent:
        try:
            siblings = [
                p for p in sorted(grandparent.iterdir())
                if p.is_dir() and p != parent and 'dmtp' in p.name.lower()
                and 'qwen4' in p.name.lower() and _is_dmtp_dir_candidate(p)
            ]
        except OSError:
            siblings = []
        if len(siblings) == 1:
            return siblings[0]
    return None


def validate_polystrata_dmtp_dir(target_arch, target_meta, dmtp_dir, has_mtp=True):
    """Validate a Qwen4 DMTP safetensors directory for PolyStrata KVMem.

    Returns (True, config_dict, None) on success, or (False, None, (code, zh, en, detail)) on error.
    """
    arch = str(target_arch or '').strip().lower()
    if arch != 'qwen4exp':
        return False, None, (
            'poly_dmtp_arch_unsupported',
            f'DMTP 投机解码仅支持 Qwen4 (qwen4exp)，当前架构为 {arch or "unknown"}',
            f'DMTP speculative decoding is supported only for Qwen4 (qwen4exp); got {arch or "unknown"}',
            f'arch={arch or "unknown"}',
        )
    if not has_mtp:
        return False, None, (
            'poly_dmtp_requires_mtp',
            'Qwen4 DMTP 需要原生 MTP 层（模型自带 blk.40 或通过外部 --draft-model 提供 mtp-*.gguf）',
            'Qwen4 DMTP requires native MTP (embedded blk.40 or external --draft-model mtp-*.gguf)',
            'missing native/external Qwen4 MTP',
        )
    path = Path(dmtp_dir)
    if not path.is_dir():
        return False, None, (
            'poly_dmtp_dir_missing',
            'DMTP 目录不存在（可从 Piggy12/Qwen4-35B-A3B-dmtp 下载或回退到 MTP-3）',
            'DMTP directory does not exist (download Piggy12/Qwen4-35B-A3B-dmtp or fall back to MTP-3)',
            str(path),
        )
    cfg_path = path / 'config.json'
    if not cfg_path.is_file():
        return False, None, (
            'poly_dmtp_config_missing',
            'DMTP 目录缺少 config.json',
            'DMTP directory is missing config.json',
            str(cfg_path),
        )
    has_weights = (path / 'model.safetensors').is_file() or any(
        p.is_file() and p.suffix.lower() == '.safetensors' for p in path.iterdir()
    )
    if not has_weights:
        return False, None, (
            'poly_dmtp_weights_missing',
            'DMTP 目录缺少 model.safetensors 权重文件',
            'DMTP directory is missing model.safetensors weights',
            str(path),
        )
    try:
        cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
        if not isinstance(cfg, dict):
            raise ValueError('config.json is not a JSON object')
    except (OSError, UnicodeDecodeError, ValueError) as error:
        return False, None, (
            'poly_dmtp_config_invalid',
            'DMTP config.json 无法解析',
            'DMTP config.json could not be parsed',
            str(error),
        )
    if isinstance(target_meta, dict):
        target_embd = target_meta.get('qwen4exp.embedding_length')
        dmtp_embd = cfg.get('hidden_size')
        if isinstance(target_embd, int) and isinstance(dmtp_embd, int) and target_embd != dmtp_embd:
            return False, None, (
                'poly_dmtp_geometry_mismatch',
                f'DMTP hidden_size ({dmtp_embd}) 与目标模型 ({target_embd}) 不匹配',
                f'DMTP hidden_size ({dmtp_embd}) does not match target model ({target_embd})',
                f'target={target_embd}, dmtp={dmtp_embd}',
            )
    return True, cfg, None


def extract_template_efforts(template_text, architecture=None, backend='polystrata'):
    """Extract supported active reasoning effort levels from a Jinja chat template,
    falling back cleanly to PolyStrata model-family defaults when templates use binary thinking only."""
    arch = str(architecture or '').strip().lower()
    if isinstance(template_text, str) and template_text:
        m = _EFFORT_MAP_RE.search(template_text)
        if m:
            raw_pairs = dict(_EFFORT_PAIR_RE.findall(m.group(1)))
            efforts = [name for name in ACTIVE_EFFORTS if name in raw_pairs]
            if efforts:
                coeffs = {
                    name: (int(raw_pairs[name]) if '.' not in raw_pairs[name] else round(float(raw_pairs[name]), 4))
                    for name in efforts
                }
                if backend == 'polystrata' and arch in ('inkling2_loop', 'inkling2') and 'medium' in coeffs:
                    # PolyStrata's Inkling frontend maps "medium" to 0.4 instead of template's 0.7.
                    coeffs['medium'] = 0.4
                default_m = _EFFORT_DEFAULT_RE.search(template_text)
                default_val = (
                    default_m.group(1)
                    if default_m and default_m.group(1) in efforts
                    else ('medium' if 'medium' in efforts else efforts[0])
                )
                return {
                    'efforts': efforts,
                    'source': 'template',
                    'default': default_val,
                    'coeffs': coeffs,
                }
        if 'reasoning_effort' in template_text:
            found = set()
            for expr in _EFFORT_COND_RE.findall(template_text):
                for tok in re.findall(r'''["']([a-zA-Z0-9_-]+)["']''', expr):
                    if tok in ACTIVE_EFFORTS:
                        found.add(tok)
            ordered = [name for name in ACTIVE_EFFORTS if name in found]
            if len(ordered) >= 2:
                default_m = _EFFORT_DEFAULT_RE.search(template_text)
                default_val = default_m.group(1) if default_m and default_m.group(1) in ordered else (
                    'medium' if 'medium' in ordered else ('high' if 'high' in ordered else ordered[0])
                )
                return {
                    'efforts': ordered,
                    'source': 'template',
                    'default': default_val,
                    'coeffs': {},
                }
    if backend == 'polystrata':
        if arch in ('inkling2_loop', 'inkling2'):
            return {
                'efforts': list(ACTIVE_EFFORTS),
                'source': 'architecture',
                'default': 'medium',
                'coeffs': {'minimal': 0.1, 'low': 0.2, 'medium': 0.4, 'high': 0.9, 'xhigh': 0.99, 'max': 0.99},
            }
        if arch == 'qwen4exp':
            return {'efforts': ['low', 'high', 'xhigh'], 'source': 'architecture', 'default': 'high', 'coeffs': {}}
        if arch == 'gemma4':
            return {'efforts': [], 'source': 'template', 'default': '', 'coeffs': {}}
        return {'efforts': ['low', 'medium', 'xhigh'], 'source': 'backend', 'default': 'medium', 'coeffs': {}}
    return None


def inspect_gguf_efforts(model_path, backend='polystrata', template_file=''):
    """Safely read GGUF header + optional override template to determine reasoning effort options."""
    tpl_text = ''
    if template_file:
        try:
            tpath = Path(template_file)
            if tpath.is_file() and tpath.stat().st_size <= MAX_RESOURCE:
                tpl_text = tpath.read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            tpl_text = ''
    arch = ''
    if model_path:
        try:
            mpath = Path(model_path)
            if mpath.is_file() and mpath.suffix.lower() == '.gguf':
                meta = Inspection({'Backend': backend}, mpath.parent).gguf(mpath)['metadata']
                arch = meta.get('general.architecture', '')
                if not tpl_text:
                    raw_tpl = meta.get('tokenizer.chat_template')
                    if isinstance(raw_tpl, str):
                        tpl_text = raw_tpl
        except Exception:
            pass
    return extract_template_efforts(tpl_text, arch, backend)

# Mirrors NInfer's plan_host_kv_page_layout (src/core/host_kv_arena.cpp) and
# d256_kv_cache_profile (src/ops/kv_cache/d256_profile.h) for 64-token pages.
NINFER_PAGE_TOKENS = 64
NINFER_HOST_ALIGN = 256
NINFER_D256_KV_PLANES = {
    'bf16': ((256, 2), (256, 2)),
    'fp16': ((256, 2), (256, 2)),
    'f16': ((256, 2), (256, 2)),
    'int8': ((256, 1), (256, 1), (4, 2), (4, 2)),
    'fp8': ((256, 1), (256, 1), (1, 2), (1, 2)),
    'rk8v4': ((256, 1), (128, 1), (4, 2), (8, 2)),
    'rk4v4': ((128, 1), (128, 1), (4, 2), (8, 2)),
    'rk4v4-e8': ((128, 1), (128, 1), (4, 2), (8, 2)),
    'rk2v4-e8': ((64, 1), (128, 1), (4, 2), (8, 2)),
    'nvfp4': ((128, 1), (128, 1), (16, 1), (16, 1)),
    'k8v4': ((256, 1), (128, 1), (1, 2), (16, 1)),
    'bf16p': ((384, 1), (384, 1), (8, 1), (8, 1)),
}


def _align_up(value, alignment):
    return (value + alignment - 1) & ~(alignment - 1)


GLIMMER_ARCHITECTURE = 'MuseGlimmerForCausalLM'


def glimmer_components(path):
    """Probe only the v3 directory. Unknown files keep the generic launch path."""
    from model_health_ninfer.framing import HEADER, MAGIC
    try:
        with Path(path).open('rb') as stream:
            magic, size, _ = HEADER.unpack(stream.read(HEADER.size))
            if magic != MAGIC or not 0 < size <= MAX_DIRECTORY:
                return None
            raw = stream.read(size)
        if len(raw) != size:
            return None
        components = json.loads(raw)['components']
        if components['text']['config']['architectures'] == [GLIMMER_ARCHITECTURE]:
            return components
    except (OSError, struct.error, ValueError, KeyError, TypeError, RecursionError):
        pass
    return None


def glimmer_checks(parameters, mode, components):
    def matches(name, architecture):
        component = components.get(name)
        config = component.get('config') if isinstance(component, dict) else None
        return isinstance(config, dict) and config.get('architectures') == [architecture]

    if ',' in parameters.get('Gpu', '') or parameters.get('TensorParallel'):
        yield ('glimmer_gpu', 'Muse Glimmer 的 KVMem 模式仅支持单卡',
               'Muse Glimmer KVMem requires a single GPU', 'Gpu', None)
    if parameters.get('KvType') not in (None, '', 'bf16') or parameters.get('FastPrefill'):
        yield ('glimmer_kv', 'Muse Glimmer 需要 BF16 KV 并关闭快速预填充',
               'Muse Glimmer requires bf16 KV with FastPrefill off',
               f"NInfer · KvType={parameters.get('KvType') or 'default'} · FastPrefill={bool(parameters.get('FastPrefill'))}", None)
    if mode not in ('none', 'dflash2'):
        yield ('glimmer_spec', 'Muse Glimmer 仅支持内置 DFlash2 或关闭推测解码',
               'Muse Glimmer supports embedded DFlash2 or no speculation', 'SpeculativeMode', 'disable_speculative')
    elif mode == 'dflash2' and not matches('dflash2', 'MuseGlimmerDFlash2'):
        yield ('no_draft', '模型缺少匹配的 Muse Glimmer DFlash2 组件',
               'Muse Glimmer requires an embedded DFlash2 component', 'MuseGlimmerDFlash2', 'disable_speculative')
    if parameters.get('Vision') and not matches('vision', 'MuseGlimmerVisionModel'):
        yield ('no_vision', '模型缺少匹配的 Muse Glimmer 视觉组件',
               'Muse Glimmer requires a compatible vision tower', 'MuseGlimmerVisionModel', 'disable_vision')
    elif parameters.get('Vision') and parameters.get('VisionResidency') == 'cpu':
        yield ('glimmer_vision', 'Muse Glimmer 图像编码器需使用 GPU 常驻或按需加载',
               'Muse Glimmer vision requires resident or overlay placement', 'VisionResidency', 'disable_vision')


def ninfer_pool_page_stride(layers, kv_heads, planes, page_tokens=NINFER_PAGE_TOKENS):
    if layers <= 0 or kv_heads <= 0 or not planes:
        return 0
    cursor = 0
    for _ in range(layers):
        for leading_extent, dtype_bytes in planes:
            cursor = _align_up(cursor, NINFER_HOST_ALIGN)
            cursor += leading_extent * page_tokens * dtype_bytes * kv_heads
    return _align_up(cursor, NINFER_HOST_ALIGN)


def estimate_ninfer_host_kv_capacity(components, parameters):
    text_cfg = (components.get('text') or {}).get('config') or {}
    head_dim = text_cfg.get('head_dim')
    kv_heads = text_cfg.get('num_key_value_heads')
    if type(head_dim) is not int or head_dim != 256 or type(kv_heads) is not int or kv_heads <= 0:
        return None
    kv_type = str(parameters.get('KvType') or 'int8').strip().lower()
    planes = NINFER_D256_KV_PLANES.get(kv_type)
    if not planes:
        return None
    layer_types = text_cfg.get('layer_types')
    if isinstance(layer_types, list) and layer_types:
        text_layers = sum(1 for kind in layer_types if kind == 'full_attention')
    else:
        total_layers = text_cfg.get('num_hidden_layers')
        if type(total_layers) is not int or total_layers <= 0:
            return None
        interval = text_cfg.get('full_attention_interval')
        text_layers = total_layers // interval if type(interval) is int and interval > 0 else total_layers
    if text_layers <= 0:
        return None
    mode = parameters.get('SpeculativeMode') or ('mtp' if parameters.get('MtpDrafts', 0) else 'none')
    backend_stride = 0
    backend_layers = 0
    if mode == 'mtp' and isinstance(components.get('mtp'), dict):
        mtp_cfg = components['mtp'].get('config') or {}
        mtp_layers = mtp_cfg.get('num_hidden_layers')
        backend_layers = mtp_layers if type(mtp_layers) is int and mtp_layers > 0 else 1
        backend_stride = ninfer_pool_page_stride(backend_layers, kv_heads, planes)
    elif mode == 'dflash2' and isinstance(components.get('dflash2'), dict):
        df_cfg = components['dflash2'].get('config') or {}
        df_layers = df_cfg.get('num_hidden_layers')
        df_types = df_cfg.get('layer_types')
        df_heads = df_cfg.get('num_key_value_heads')
        df_dim = df_cfg.get('head_dim')
        if (type(df_layers) is int and df_layers > 0 and type(df_heads) is int and df_heads > 0
                and type(df_dim) is int and df_dim > 0):
            if isinstance(df_types, list) and df_types:
                local_layers = sum(1 for kind in df_types if kind == 'sliding_attention')
                full_df_layers = max(0, df_layers - local_layers)
            else:
                full_df_layers = 0 if df_cfg.get('sliding_window') else df_layers
            if full_df_layers > 0:
                backend_layers = full_df_layers
                backend_stride = ninfer_pool_page_stride(full_df_layers, df_heads, ((df_dim, 2), (df_dim, 2)))
    page_bytes = ninfer_pool_page_stride(text_layers, kv_heads, planes) + backend_stride
    if page_bytes <= 0:
        return None
    context = parameters.get('Context')
    host_mib = parameters.get('HostMiB')
    if type(context) is not int or context <= 0 or type(host_mib) is not int or host_mib <= 0:
        return None
    mib = 1 << 20
    host_bytes = host_mib * mib
    disk_mib = parameters.get('DiskMiB', 0) if parameters.get('DiskEnabled') is not False else 0
    if type(disk_mib) is not int or disk_mib < 0:
        disk_mib = 0
    disk_bytes = disk_mib * mib
    concurrency = parameters.get('Concurrency', 1)
    if type(concurrency) is not int or concurrency <= 0:
        concurrency = 1
    budget = parameters.get('Budget', 0)
    reserve = parameters.get('Reserve', 0)
    window_tokens = ((budget if type(budget) is int and budget > 0 else 0)
                     + (reserve if type(reserve) is int and reserve > 0 else 0))
    retained_bytes = host_bytes
    headroom_bytes = 0
    ssd_headroom_shortfall = False
    if disk_bytes > 0:
        headroom_pages = (window_tokens // NINFER_PAGE_TOKENS) * concurrency
        headroom_bytes = headroom_pages * page_bytes
        if headroom_bytes > host_bytes:
            ssd_headroom_shortfall = True
        else:
            retained_bytes = max(host_bytes, host_bytes + disk_bytes - headroom_bytes)
    recall = parameters.get('RecallStrategy') or 'legacy'
    private_pages = 2 if (recall == 'layerwise' and mode == 'mtp' and backend_layers > 0) else 0
    full_pages = (context + NINFER_PAGE_TOKENS - 1) // NINFER_PAGE_TOKENS
    full_context_bytes = (full_pages + private_pages) * page_bytes
    required_mib = (full_context_bytes + mib - 1) // mib
    max_tokens = (retained_bytes // page_bytes) * NINFER_PAGE_TOKENS
    covers_full_context = (not ssd_headroom_shortfall and max_tokens >= context
                           and retained_bytes >= full_context_bytes)
    if disk_bytes > 0:
        needed_host_bytes = max(headroom_bytes, full_context_bytes + headroom_bytes - disk_bytes)
        recommended_host_mib = max(host_mib, (needed_host_bytes + mib - 1) // mib)
    else:
        recommended_host_mib = required_mib
    return {
        'kv_type': kv_type,
        'speculative_mode': mode,
        'text_full_attention_layers': text_layers,
        'backend_full_attention_layers': backend_layers,
        'page_bytes': page_bytes,
        'retained_budget_bytes': retained_bytes,
        'context_tokens': context,
        'max_retained_tokens': max_tokens,
        'full_context_bytes': full_context_bytes,
        'required_mib': required_mib,
        'recommended_host_mib': recommended_host_mib,
        'covers_full_context': covers_full_context,
        'disk_enabled': disk_bytes > 0,
        'ssd_headroom_shortfall': ssd_headroom_shortfall,
        'ssd_headroom_mib': (headroom_bytes + mib - 1) // mib if headroom_bytes > 0 else 0,
        'concurrency': concurrency,
    }


class Incomplete(Exception):
    """Not enough information; never grounds for rejecting a model."""


class Invalid(ValueError):
    pass


def _validate_qwen4_ple(meta, shape):
    """The table may have padding after the rows addressed by the model's n-gram heads."""
    ngram = meta.get('qwen4exp.ple.ngram_size')
    heads_per_ngram = meta.get('qwen4exp.ple.heads_per_ngram')
    width = meta.get('qwen4exp.embedding_length_per_layer_input')
    offsets = meta.get('qwen4exp.ple.head_offsets')
    sizes = meta.get('qwen4exp.ple.head_vocab_sizes')
    if (type(ngram) is not int or not 2 <= ngram <= 8
            or type(heads_per_ngram) is not int or heads_per_ngram < 1
            or type(width) is not int or len(shape) != 2 or shape[0] != width
            or not isinstance(offsets, tuple) or not isinstance(sizes, tuple)
            or len(offsets) != len(sizes) or len(offsets) != (ngram - 1) * heads_per_ngram
            or len(offsets) * width != meta.get('qwen4exp.embedding_length')):
        raise Invalid('Incompatible Qwen4 PLE table or head metadata')
    # PolyStrata indexes the trunk only. Appended MTP blocks are not PLE targets.
    blocks = meta.get('qwen4exp.block_count')
    draft = meta.get('qwen4exp.nextn_predict_layers', 0)
    layers = meta.get('qwen4exp.ple.layers')
    if type(blocks) is not int or type(draft) is not int or not 0 <= draft < blocks:
        raise Invalid('Invalid Qwen4 block_count or nextn_predict_layers for PLE')
    if not isinstance(layers, tuple) or len(layers) != 1 or not 0 <= layers[0] < blocks - draft:
        raise Invalid('Qwen4 ple.layers must select one layer below block_count - nextn_predict_layers')
    kernel = meta.get('qwen4exp.ple.conv_kernel')
    if type(kernel) is not int or kernel < 1:
        raise Invalid('Expected a positive Qwen4 ple.conv_kernel')
    multipliers = meta.get('qwen4exp.ple.layer_multipliers')
    if not isinstance(multipliers, tuple) or len(multipliers) != ngram:
        raise Invalid('Qwen4 ple.layer_multipliers must contain one integer per n-gram position')
    eos = meta.get('qwen4exp.ple.eos_token_id')
    if type(eos) is not int or eos < 0:
        raise Invalid('Expected a non-negative Qwen4 ple.eos_token_id')
    end = 0
    for offset, size in sorted(zip(offsets, sizes)):
        if not size or offset < end or offset + size > shape[1]:
            raise Invalid('Overlapping or out-of-range Qwen4 PLE vocabulary')
        end = offset + size


def request_parameters(data):
    if not isinstance(data, dict) or data.get('schema_version') != 1 or not isinstance(data.get('parameters'), dict):
        raise ValueError('Expected configuration schema 1')
    p = {k: v for k, v in data['parameters'].items() if k in FIELDS}
    if p.get('Backend') not in {'llamacpp', 'ninfer', 'polystrata', 'radiance'}:
        raise ValueError('Unsupported inspection backend')
    for k, v in p.items():
        if k in ('Vision', 'FastPrefill', 'DiskEnabled', 'DraftScreen', 'Leviathan'):
            valid = type(v) is bool
        elif k in ('MtpDrafts', 'DraftTokens', 'BatchMtpCap', 'Concurrency', 'RetainedSessions',
                   'Context', 'HostMiB', 'DiskMiB', 'Budget', 'Reserve'):
            valid = type(v) is int and 0 <= v <= 2147483647
        else:
            valid = isinstance(v, str) and '\0' not in v and len(v) <= 8192
        if not valid:
            raise ValueError('Invalid inspection parameter: ' + k)
    return p


def unchecked(reason):
    return {'schema_version': 1, 'status': 'unavailable', 'can_start': True,
            'model': {}, 'features': {}, 'checks': [
                {'code': 'inspection_unavailable', 'layer': 'file', 'status': 'unknown',
                 'zh': '体检未完成，可尝试启动', 'en': 'Inspection incomplete; launch may be attempted',
                 'detail': str(reason)[:600]}]}


class Inspection:
    POLY_PROJECTORS = {
        'qwen35moe': ('qwen3vl_merger', 'qwen2.5vl_merger'),
        'qwen4exp': ('qwen3vl_merger', 'qwen2.5vl_merger'),
        'gemma4': ('gemma4v',),
        'inkling2_loop': ('inkling2v',),
        'inkling2': ('inkling2v',),
    }

    def __init__(self, parameters, base):
        self.p, self.base = parameters, Path(base)
        self.deadline = time.monotonic() + 5
        self.files = {}
        self._gguf_meta = None
        self._draft_checked = False
        self.report = {'schema_version': 1, 'status': 'ready', 'can_start': True,
                       'model': {}, 'features': {}, 'checks': []}

    def tick(self):
        if time.monotonic() > self.deadline:
            raise Incomplete('Static inspection time limit reached')

    def check(self, code, status, zh, en, detail='', layer='file', fix=None):
        item = dict(code=code, status=status, zh=zh, en=en, detail=str(detail)[:600], layer=layer)
        if fix:
            item['fix'] = fix
        self.report['checks'].append(item)

    def path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.base / path

    def track(self, path):
        self.tick()
        value = path.stat()
        if not stat.S_ISREG(value.st_mode):
            raise Invalid('Expected a regular file: ' + path.name)
        self.files[path] = (value.st_size, value.st_mtime_ns, value.st_ino)
        return value.st_size

    def required_file(self, path, code, zh, en, fix=None):
        try:
            if self.track(path) == 0:
                raise Invalid('Empty file: ' + path.name)
            self.check(code, 'pass', zh, en, path.name, 'config')
            return True
        except (FileNotFoundError, Invalid) as e:
            self.check(code, 'error', zh, en, str(e), 'config', fix)
            return False

    def gguf(self, path):
        size = self.track(path)
        with path.open('rb') as f:
            used = 0

            def read(n):
                nonlocal used
                used += n
                if used > 64 * 1024 * 1024:
                    raise Incomplete('GGUF metadata read limit reached')
                self.tick()
                raw = f.read(n)
                if len(raw) != n:
                    raise Invalid('Truncated GGUF directory: ' + path.name)
                return raw

            def number(fmt):
                return struct.unpack('<' + fmt, read(struct.calcsize(fmt)))[0]

            def skip(n):
                self.tick()
                if n < 0 or f.tell() + n > size:
                    raise Invalid('GGUF metadata exceeds file: ' + path.name)
                f.seek(n, 1)

            def string(keep=True):
                n = number('Q')
                if keep and n > MAX_RESOURCE:
                    raise Incomplete('GGUF string exceeds inspection limit')
                if not keep:
                    skip(n)
                    return None
                return read(n).decode('utf-8')

            def skip_strings(count):
                nonlocal used
                self.tick()
                buf = b''
                pos = 0
                remaining = count
                while remaining > 0:
                    if (remaining & 4095) == 0:
                        self.tick()
                    if pos + 8 > len(buf):
                        tail = buf[pos:]
                        buf = tail + f.read(1 << 20)
                        pos = 0
                        if len(buf) < 8:
                            raise Invalid('Truncated GGUF directory: ' + path.name)
                    used += 8
                    if used > 64 * 1024 * 1024:
                        raise Incomplete('GGUF metadata read limit reached')
                    n = struct.unpack_from('<Q', buf, pos)[0]
                    pos += 8
                    avail = len(buf) - pos
                    if n <= avail:
                        pos += n
                    else:
                        skip_len = n - avail
                        if f.tell() + skip_len > size:
                            raise Invalid('GGUF metadata exceeds file: ' + path.name)
                        f.seek(skip_len, 1)
                        buf = b''
                        pos = 0
                    remaining -= 1
                if pos < len(buf):
                    f.seek(pos - len(buf), 1)

            types = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'B', 10:'Q', 11:'q', 12:'d'}

            def value(key, kind, keep):
                if kind in types:
                    result = number(types[kind])
                    if kind == 7 and result not in (0, 1):
                        raise Invalid('Invalid GGUF boolean')
                    if isinstance(result, float) and not math.isfinite(result):
                        raise Invalid('Nonfinite GGUF value')
                    return result
                if kind == 8:
                    return string(keep)
                if kind != 9:
                    raise Incomplete('Unknown GGUF metadata type: ' + str(kind))
                subtype, count = number('I'), number('Q')
                if count > 2000000:
                    raise Incomplete('GGUF array exceeds inspection limit')
                # PLE layers can be signed INT32. Multipliers can require UINT64.
                # Keep bounded metadata only, never the table or tokenizer arrays.
                if count <= 64 and subtype in _PLE_ARRAY_TYPES.get(key, ()):
                    return tuple(number(types[subtype]) for _ in range(count))
                if subtype in types:
                    skip(count * struct.calcsize(types[subtype]))
                elif subtype == 8:
                    skip_strings(count)
                else:
                    raise Incomplete('Unsupported GGUF array type')
                return {'count': count}

            if read(4) != b'GGUF':
                raise Invalid('Expected GGUF magic: ' + path.name)
            version = number('I')
            if version not in (2, 3):
                raise Incomplete('Unsupported GGUF version: ' + str(version))
            tensors, kvs = number('Q'), number('Q')
            if tensors > MAX_TENSORS or kvs > 10000:
                raise Incomplete('GGUF directory exceeds inspection limit')
            metadata, keys = {}, set()
            for _ in range(kvs):
                key = string()
                if key in keys:
                    raise Invalid('Duplicate GGUF metadata key: ' + key[:100])
                keys.add(key)
                kind = number('I')
                if key in {'split.no', 'split.count', 'split.tensors.count'} and kind not in (0, 1, 2, 3, 4, 5, 10, 11):
                    raise Invalid('Expected integer GGUF metadata: ' + key)
                keep = (key == 'tokenizer.chat_template'
                        or key.startswith(('general.', 'split.'))
                        or key in _PLE_ARRAY_TYPES
                        or key in {'qwen4exp.ple.conv_kernel', 'qwen4exp.ple.eos_token_id',
                                   'qwen4exp.ple.ngram_size', 'qwen4exp.ple.heads_per_ngram',
                                   'qwen4exp.embedding_length_per_layer_input'}
                        or key.endswith(('.block_count', '.context_length', '.expert_count',
                                         '.nextn_predict_layers', '.embedding_length'))
                        or key in {'clip.has_vision_encoder', 'clip.projector_type',
                                   'clip.vision.projector_type', 'clip.vision.projection_dim',
                                   'tokenizer.ggml.model', 'tokenizer.ggml.pre'}
                        or (key.startswith('tokenizer.ggml.') and key.endswith('_token_id')))
                result = value(key, kind, keep)
                if keep or key in {'tokenizer.ggml.tokens', 'tokenizer.ggml.merges', 'tokenizer.chat_template'}:
                    metadata[key] = result
            from model_health_ninfer.formats import GGUF_FORMATS_BY_TYPE
            blocks = {k: (v.block_elements, v.block_bytes) for k, v in GGUF_FORMATS_BY_TYPE.items()}
            # Raw integer tensors have known sizes but are not embedding weight formats.
            integer_blocks = {24:(1,1), 25:(1,2), 26:(1,4), 27:(1,8)}
            blocks.update(integer_blocks)
            blocks.update({0:(1,4), 1:(1,2), 3:(32,20), 7:(32,24), 9:(32,40), 15:(256,292),
                           28:(1,8), 30:(1,2),
                           34:(256,54), 35:(256,66), 39:(32,17), 40:(64,36), 41:(128,18),
                           42:(64,18), 43:(1,1),
                           44:(16,2), 45:(16,4), 46:(16,6), 47:(16,8), 48:(16,10), 49:(16,12),
                           142:(128,34), 143:(128,28), 144:(128,34), 145:(128,26),
                           146:(128,30), 147:(128,42), 148:(128,50), 149:(128,58),
                           150:(16,3), 151:(16,5), 152:(16,7), 153:(16,14), 154:(16,16)})
            names, spans, unknown = set(), [], set()
            ple_shape = ple_bytes = None
            dspark_quantized = False
            exl3_trellis = False
            alignment = metadata.get('general.alignment', 32)
            if type(alignment) is not int or not 1 <= alignment <= 1048576 or alignment & (alignment - 1):
                raise Invalid('Invalid GGUF alignment')
            for _ in range(tensors):
                name, rank = string(), number('I')
                if name in names or not 1 <= rank <= 4:
                    raise Invalid('Duplicate tensor or invalid GGUF tensor rank')
                names.add(name)
                dims = [number('Q') for _ in range(rank)]
                if any(d == 0 for d in dims) or math.prod(dims) > (1 << 63):
                    raise Invalid('Invalid GGUF tensor dimensions')
                kind, offset = number('I'), number('Q')
                if kind in EXL3_TRELLIS_TYPES:
                    exl3_trellis = True
                # Older dSpark loaders already accept Q8_0 attention weights, but these
                # projection tensors and BF16 masks need the extended loader.
                if (kind == 8 and name in ('markov_w1.weight', 'markov_w2.weight', 'joint_proj.weight',
                                           'mask_embd.weight')) or (kind == 30 and name == 'mask_embd.weight'):
                    dspark_quantized = True
                if offset % alignment:
                    raise Invalid('Misaligned GGUF tensor: ' + name)
                extent = None
                if kind in blocks:
                    block, nbytes = blocks[kind]
                    if dims[0] % block:
                        raise Invalid('Invalid GGUF quantization block shape: ' + name)
                    extent = math.prod(dims) // block * nbytes
                else:
                    unknown.add(kind)
                if tensors == 1 and name == _PLE_TENSOR:
                    ple_shape = dims
                    if offset == 0 and kind not in integer_blocks:
                        ple_bytes = extent
                spans.append((offset, extent, name))
            start = (f.tell() + alignment - 1) // alignment * alignment
            # A standalone table must account for the entire data section, except final alignment padding.
            complete_ple = (ple_bytes is not None
                            and size - start in (ple_bytes, ple_bytes + (-ple_bytes % alignment)))
            end = 0
            for offset, extent, name in sorted(spans):
                if offset < end or start + offset >= size or (extent is not None and start + offset + extent > size):
                    raise Invalid('Overlapping or truncated GGUF tensor: ' + name)
                end = offset + (extent or 1)
        return dict(metadata=metadata, names=names, unknown=unknown, bytes=size, version=version,
                    ple_shape=ple_shape, complete_ple=complete_ple,
                    dspark_quantized=dspark_quantized, exl3_trellis=exl3_trellis)

    def inspect_gguf(self, path):
        match = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf', path.name, re.I)
        try:
            first = self.gguf(path)
        except FileNotFoundError:
            if not match:
                raise
            self.check('gguf_shard_missing', 'error', '找不到所选 GGUF 分片，请检查下载目录和文件名',
                       'Selected GGUF shard not found. Check the download folder and filename.', path.name)
            return
        meta = first['metadata']
        count = meta.get('split.count', 1)
        if type(count) is not int or not 1 <= count <= MAX_PARTS:
            raise Incomplete('GGUF split count exceeds inspection limit')
        names, total = set(first['names']), first['bytes']
        unknown = set(first['unknown'])
        exl3_trellis = bool(first.get('exl3_trellis'))
        if count > 1:
            if not match or int(match[3]) != count:
                raise Invalid('GGUF split filename does not match split.count')
            if int(match[2]) != 1:
                self.check('gguf_first_shard_required', 'error', '请选择 GGUF 的第一个分片',
                           'Select the first GGUF shard.', f'{match[1]}-00001-of-{count:05}.gguf')
                return
            if meta.get('split.no') != 0:
                raise Invalid('Inconsistent GGUF shard metadata')
            expected_tensors = meta.get('split.tensors.count')
            for index in range(1, count):
                part_path = path.with_name(f'{match[1]}-{index+1:05}-of-{count:05}.gguf')
                try:
                    part = self.gguf(part_path)
                except FileNotFoundError:
                    self.check('gguf_shard_missing', 'error', '缺少 GGUF 分片，请下载并放在首个分片所在的目录',
                               'Missing GGUF shard. Download it into the same folder as the first shard.', part_path.name)
                    return
                pm = part['metadata']
                if (pm.get('split.no') != index or pm.get('split.count') != count
                        or ('general.architecture' in pm and pm.get('general.architecture') != meta.get('general.architecture'))):
                    raise Invalid('Inconsistent GGUF shard metadata')
                if names & part['names']:
                    raise Invalid('Duplicate tensors across GGUF shards')
                part_total = pm.get('split.tensors.count', 0)
                allow_source_total = False
                if count == 2 and meta.get('general.architecture') == 'qwen4exp' and part['ple_shape'] is not None:
                    if not names:
                        raise Invalid('No Qwen4 model tensors in the first GGUF shard')
                    _validate_qwen4_ple(meta, part['ple_shape'])
                    # set_split.py leaves the source model's tensor total on the table.
                    # Check the combined directory against the selected model below.
                    allow_source_total = part['complete_ple'] and 0 < part_total <= MAX_TENSORS
                if part_total != expected_tensors and not allow_source_total:
                    raise Invalid('Inconsistent GGUF shard metadata')
                names.update(part['names']); total += part['bytes']; unknown.update(part['unknown'])
                exl3_trellis = exl3_trellis or bool(part.get('exl3_trellis'))
            if len(names) != expected_tensors:
                raise Invalid('GGUF split tensor count does not match')
        if not names:
            raise Invalid('GGUF contains no tensors')
        arch = meta.get('general.architecture', '')
        if not isinstance(arch, str):
            raise Invalid('Invalid GGUF architecture metadata')
        tokenizer = meta.get('tokenizer.ggml.tokens', {})
        if not isinstance(tokenizer, dict):
            raise Invalid('Expected GGUF tokenizer token array')
        self._gguf_meta = meta
        companion_kind = classify_gguf_companion(meta, names)
        self.report['model'] = dict(name=str(meta.get('general.name', path.name))[:160],
            format='GGUF', version=first['version'], architecture=arch or 'unknown',
            tensors=len(names), files=count, bytes=total,
            context=meta.get(arch + '.context_length'), layers=meta.get(arch + '.block_count'),
            exl3_trellis=exl3_trellis)
        mtp = meta.get(arch + '.nextn_predict_layers')
        has_embedded_mtp = (isinstance(mtp, int) and mtp > 0) or any('nextn' in n for n in names)
        if companion_kind == 'mmproj':
            self.report['model']['companion_kind'] = 'mmproj'
            self.report['features'] = dict(text='absent', vision='external', mtp='absent',
                tokenizer='absent', template='absent')
        elif companion_kind == 'draft':
            self.report['model']['companion_kind'] = 'draft'
            self.report['features'] = dict(text='absent', vision='external', mtp='absent',
                tokenizer='present' if tokenizer.get('count', 0) else 'absent',
                template='present' if meta.get('tokenizer.chat_template') else 'absent')
        elif companion_kind == 'mtp_draft':
            self.report['model']['companion_kind'] = 'mtp_draft'
            self.report['features'] = dict(text='absent', vision='external', mtp='external',
                tokenizer='present' if tokenizer.get('count', 0) else 'absent',
                template='present' if meta.get('tokenizer.chat_template') else 'absent')
        else:
            self.report['features'] = dict(text='present', vision='external',
                mtp='present' if has_embedded_mtp else 'absent',
                tokenizer='present' if tokenizer.get('count', 0) else 'unknown',
                template='present' if meta.get('tokenizer.chat_template') else 'unknown')
        self.check('gguf_directory', 'pass', 'GGUF 目录与分片检查通过', 'GGUF directory and shards checked', f'{len(names)} tensors / {count} files')
        if companion_kind == 'mmproj':
            self.check('model_is_mmproj', 'error',
                       '所选文件是视觉投影文件（mmproj/CLIP），不能作为主模型使用，请在“模板与图像 → 图像配套文件”中选择它',
                       'Selected file is a vision projector (mmproj/CLIP), not a main model; select it under Vision assets instead',
                       f'architecture={arch or "unknown"}, type={meta.get("general.type", "")}', 'file')
        elif companion_kind == 'draft':
            self.check('model_is_draft', 'error',
                       '所选文件是投机解码草稿模型（DFlash/assistant），不能作为主模型使用，请在“草稿模型”中选择它',
                       'Selected file is a speculative draft model (DFlash/assistant), not a main model; select it under Draft model instead',
                       f'architecture={arch}', 'file')
        elif companion_kind == 'mtp_draft':
            self.check('model_is_mtp_draft', 'error',
                       '所选文件是外部 MTP 草稿层 GGUF（仅含 nextn 预测层，不含主模型层），不能作为主模型使用，请在“草稿模型”中选择它',
                       'Selected file is an external MTP draft GGUF (nextn layers only, no main model blocks), not a main model; select it under Draft model instead',
                       f'architecture={arch or "unknown"}, tensors={len(names)}', 'file')
        if unknown:
            self.check('gguf_types', 'unknown', '部分量化格式尚未验证尺寸', 'Some quantization sizes are unverified', ', '.join(map(str, sorted(unknown))))
        pre_tok = str(meta.get('tokenizer.ggml.pre') or '').strip().lower()
        if pre_tok:
            self.report['model']['tokenizer_pre'] = pre_tok
        if self.p['Backend'] == 'polystrata' and exl3_trellis:
            self.check('poly_exl3_unsupported', 'error',
                       'EXL3 Trellis 量化 GGUF 需要 llama.cpp 后端，PolyStrata 暂不支持 EXL3 量化权重',
                       'EXL3 Trellis quantized GGUF requires the llama.cpp backend; PolyStrata does not support EXL3 weights',
                       'exl3_trellis=true', 'worker')
        if self.p['Backend'] == 'llamacpp' and companion_kind is None and (arch == 'qwen4exp' or pre_tok == 'qwen4'):
            self.check('llama_qwen4_unsupported', 'error',
                       '当前 llama.cpp 后端不支持 Qwen4（qwen4exp / qwen4 分词器）模型，请切换至 PolyStrata 后端运行',
                       'The current llama.cpp worker does not support Qwen4 (qwen4exp / qwen4 pre-tokenizer) models; switch to the PolyStrata backend',
                       f'architecture={arch or "unknown"}, tokenizer.ggml.pre={pre_tok or "none"}', 'worker')
        tpl_text = meta.get('tokenizer.chat_template') if isinstance(meta.get('tokenizer.chat_template'), str) else ''
        if self.p.get('ChatTemplateFile'):
            try:
                tpath = Path(self.p['ChatTemplateFile'])
                if tpath.is_file() and tpath.stat().st_size <= MAX_RESOURCE:
                    tpl_text = tpath.read_text(encoding='utf-8')
            except (OSError, UnicodeError):
                pass
        effort_info = extract_template_efforts(tpl_text, arch, self.p['Backend'])
        if effort_info is not None:
            self.report['model']['reasoning_efforts'] = effort_info['efforts']
            self.report['model']['reasoning_effort_source'] = effort_info['source']
            self.report['model']['default_reasoning_effort'] = effort_info['default']
            if effort_info.get('coeffs'):
                self.report['model']['reasoning_effort_coeffs'] = effort_info['coeffs']
        poly_kv = {'qwen35moe': ('f16', 'q8_0'), 'qwen4exp': ('f16', 'q8_0', 'nvfp4', 'sk4v4', 'sk4v2'), 'gemma4': ('f16', 'int8', 'int8k'), 'inkling2_loop': ('f16', 'fp8', 'q8_0', 'q4_0'), 'inkling2': ('f16', 'fp8', 'q8_0', 'q4_0')}
        if self.p['Backend'] == 'polystrata' and companion_kind is None and arch not in poly_kv:
            if arch == 'muse-glimmer':
                self.check('poly_arch', 'warning',
                           '内置 PolyStrata 不支持 Muse Glimmer 推理，更换分词器无法解决。请用 llama.cpp 加载兼容的 GGUF',
                           'The bundled PolyStrata worker lacks Muse Glimmer inference support. Use llama.cpp with a compatible GGUF.',
                           f'architecture={arch}, tokenizer.ggml.pre={pre_tok or "unknown"}', 'worker')
            else:
                self.check('poly_arch', 'warning', '架构不在当前 PolyStrata 启动器声明范围', 'Architecture outside the current PolyStrata launcher profile', f'actual={arch}, profile={"/".join(poly_kv)}', 'worker')
        if self.p['Backend'] == 'polystrata' and companion_kind is None and arch != 'qwen4exp' and (
                self.p.get('SpeculativeMode') == 'dmtp' or self.p.get('DmtpDir')):
            self.check(
                'poly_dmtp_arch_unsupported', 'error',
                f'DMTP 投机解码仅支持 Qwen4 (qwen4exp)，当前架构为 {arch or "unknown"}',
                f'DMTP speculative decoding is supported only for Qwen4 (qwen4exp); got {arch or "unknown"}',
                f'arch={arch or "unknown"}', 'config', 'disable_speculative',
            )
        if self.p['Backend'] == 'polystrata' and companion_kind is None and arch in poly_kv:
            if arch != 'qwen4exp' and ('BatchMtpCap' in self.p or self.p.get('DraftVocabFile')):
                self.check('poly_qwen4_draft', 'error', '并发 MTP 上限和精选草稿词表仅适用于 Qwen4',
                           'Batch MTP limits and curated draft vocabularies require Qwen4', arch, 'config')
            allowed = poly_kv[arch]
            if self.p.get('Concurrency', 1) > 1 and 'q4_0' in allowed:
                allowed = tuple(fmt for fmt in allowed if fmt != 'q4_0')
            self.report['model']['kv_types'] = list(allowed)
            kv=self.p.get('KvType','f16')
            if kv not in allowed:
                zh = '当前模型或并发设置不支持所选 KV 格式。请选择下列格式。'
                en = 'The model or concurrency setting does not support this KV format. Choose a listed format.'
                if kv == 'q4_0':
                    zh = 'PolyStrata 的 q4_0 缓存仅支持 Inkling 2 Mini，需 Windows CUDA SM80+、单路并发并开启 Flash Attention。模型权重量化可保持不变。'
                    en = ('PolyStrata q4_0 KV requires Inkling 2 Mini on Windows CUDA SM80+, '
                          'concurrency 1 and Flash Attention. The model weights can stay quantized.')
                self.check('poly_kv', 'error', zh, en, poly_kv_detail(arch, kv, allowed), 'config')
            if self.p.get('SpeculativeMode') == 'dflash2':
                try:
                    draft = self.path(self.p['DraftModel']) if self.p.get('DraftModel') else None
                    validate_polystrata_dflash2(arch, meta, draft)
                except ValueError as exc:
                    self.report['features']['dflash2'] = 'invalid'
                    self.check('poly_dflash2', 'error', '请检查 Qwen4 DFlash2 草稿权重及同目录 config.json',
                               'Check the Qwen4 DFlash2 weights and adjacent config.json',
                               str(exc), 'config', 'disable_speculative')
                else:
                    self.report['features']['dflash2'] = 'present'
                    self.check('poly_dflash2', 'pass', 'Qwen4 DFlash2 草稿文件检查通过',
                               'Validated Qwen4 DFlash2 draft files', draft.name, 'config')
            elif arch in ('qwen4exp', 'qwen35moe', 'clover_moe') and self.p.get('DraftModel'):
                draft_path = self.path(self.p['DraftModel'])
                if draft_path.suffix.lower() != '.gguf':
                    err_code = 'qwen4_draft_model_unsupported' if arch == 'qwen4exp' else 'poly_external_mtp_incompatible'
                    self.check(err_code, 'error',
                               '外部 MTP 需要同架构 GGUF。使用 DFlash2 权重时请选择 DFlash2 模式',
                               'External MTP requires a matching GGUF. Select DFlash2 for a Qwen4 DFlash2 safetensors file.',
                               str(draft_path.name), 'config', 'disable_speculative')
                elif self.required_file(draft_path, 'draft', '外部 MTP 草稿模型', 'External MTP draft model', 'disable_speculative'):
                    draft_info = self.gguf(draft_path)
                    ok_mtp, src_layer, err = validate_polystrata_external_mtp(arch, meta, draft_info)
                    if not ok_mtp:
                        code, zh, en, detail = err
                        self.check(code, 'error', zh, en, detail, 'config', 'disable_speculative')
                    else:
                        had_embedded = self.report['features'].get('mtp') == 'present'
                        self.report['features']['mtp'] = 'external'
                        self.check(
                            'poly_external_mtp', 'pass',
                            '已配置外部 MTP GGUF，将覆盖并忽略模型自带 MTP 头' if had_embedded else '已配置外部 MTP GGUF',
                            'External MTP GGUF configured; embedded MTP head will be ignored' if had_embedded else 'External MTP GGUF configured',
                            f'blk.{src_layer} ({draft_path.name})', 'config',
                        )
            if arch == 'qwen4exp':
                dmtp_raw = str(self.p.get('DmtpDir') or '').strip()
                drafts = self.p.get('DraftTokens', self.p.get('MtpDrafts', 0))
                mode = self.p.get('SpeculativeMode') or ('dmtp' if dmtp_raw else ('mtp' if drafts else 'none'))
                has_mtp = self.report['features'].get('mtp') in ('present', 'external')
                auto_dmtp = find_adjacent_polystrata_dmtp_dir(path)
                if auto_dmtp is not None:
                    self.report['features']['dmtp'] = 'present'
                    self.report['model']['dmtp_dir'] = str(auto_dmtp)
                else:
                    self.report['features']['dmtp'] = 'missing'
                if mode == 'dmtp' or dmtp_raw:
                    resolved_dmtp = auto_dmtp if dmtp_raw.lower() == 'auto' else (self.path(dmtp_raw) if dmtp_raw else auto_dmtp)
                    if resolved_dmtp is None:
                        if dmtp_raw.lower() == 'auto':
                            self.check(
                                'poly_dmtp_auto_fallback', 'warning',
                                '未检测到本地 Qwen4 DMTP 目录，将自动回退到 MTP-3（可下载 Piggy12/Qwen4-35B-A3B-dmtp 启用 DMTP）',
                                'No local Qwen4 DMTP directory detected; falling back to MTP-3 (download Piggy12/Qwen4-35B-A3B-dmtp to enable DMTP)',
                                'Piggy12/Qwen4-35B-A3B-dmtp', 'config',
                            )
                        else:
                            self.check(
                                'poly_dmtp_dir_missing', 'error',
                                'DMTP 模式需要指定本地 DMTP 权重目录（如 Piggy12/Qwen4-35B-A3B-dmtp）',
                                'DMTP mode requires a local DMTP safetensors directory (e.g. Piggy12/Qwen4-35B-A3B-dmtp)',
                                'DmtpDir', 'config', 'disable_speculative',
                            )
                    else:
                        ok_dmtp, _cfg, err = validate_polystrata_dmtp_dir(arch, meta, resolved_dmtp, has_mtp=has_mtp)
                        if not ok_dmtp:
                            code, zh, en, detail = err
                            self.check(code, 'error', zh, en, detail, 'config', 'disable_speculative')
                        else:
                            self.report['features']['dmtp'] = 'present'
                            self.report['model']['dmtp_dir'] = str(resolved_dmtp)
                            self.check(
                                'poly_dmtp', 'pass',
                                '已就绪 Qwen4 DMTP 级联草稿目录',
                                'Qwen4 DMTP cascade drafter directory validated',
                                str(resolved_dmtp.name), 'config',
                            )
            if arch=='gemma4':
                drafts = self.p.get('DraftTokens', self.p.get('MtpDrafts', 0))
                mode = self.p.get('SpeculativeMode', 'mtp' if drafts else 'none')
                draft = self.p.get('DraftModel')
                if self.p.get('RecallStrategy', 'legacy') == 'layerwise' and mode == 'guess':
                    self.report['features']['mtp'] = 'external'
                    if not draft:
                        self.check('gemma_assistant_missing', 'error', 'Gemma 4 Guess 需要匹配的 assistant GGUF', 'Gemma 4 Guess requires its matching assistant GGUF', 'DraftModel', 'config', 'disable_speculative')
                    elif self.required_file(self.path(draft), 'draft', '草稿模型', 'Draft model', 'disable_speculative'):
                        assistant = self.gguf(self.path(draft))['metadata']
                        if assistant.get('general.architecture') != 'gemma4-assistant':
                            self.check('gemma_assistant_arch', 'error', 'Gemma 草稿架构不匹配', 'Gemma assistant architecture does not match', str(assistant.get('general.architecture')), 'config', 'disable_speculative')
                else:
                    self.report['features']['mtp'] = 'unsupported'
                    if mode in ('mtp', 'guess') or drafts > 0 or draft:
                        self.check('gemma_mtp_unsupported', 'error',
                                   '当前 PolyStrata KVMem 暂未启用 Gemma 4 外部 assistant MTP，请关闭投机解码',
                                   'PolyStrata KVMem does not yet enable external Gemma 4 assistant MTP; disable speculative decoding',
                                   'SpeculativeMode', 'config', 'disable_speculative')
            if arch in ('inkling2_loop', 'inkling2'):
                self.report['features']['mtp'] = 'external'
                if kv == 'q8_0' and self.p.get('Concurrency', 1) > 1:
                    self.check('inkling_q8_single_sequence', 'warning',
                               'Inkling 2 的 Q8_0 KV 仅支持单活跃请求，并发请求将自动串行执行；多请求并发请切换 FP8 或 FP16 KV',
                               'Inkling 2 Q8_0 KV runs one active sequence at a time and serializes concurrent requests; use FP8 or FP16 KV for concurrent batching',
                               f'Concurrency={self.p.get("Concurrency")}', 'config')
                drafts = self.p.get('DraftTokens', self.p.get('MtpDrafts', 0))
                mode = self.p.get('SpeculativeMode', 'mtp' if drafts else 'none')
                draft = self.p.get('DraftModel')
                if mode != 'none' or drafts or draft:
                    if mode != 'mtp' or not draft:
                        self.check('inkling_draft', 'error', 'Inkling 2 Mini 需要配套的 dSpark GGUF', 'Inkling 2 Mini requires its matching dSpark GGUF', 'DraftModel', 'config', 'disable_speculative')
                    elif self.required_file(self.path(draft), 'dspark_file', 'dSpark 草稿模型', 'dSpark draft model', 'disable_speculative'):
                        asset = self.gguf(self.path(draft))
                        self.report['model']['dspark_quantized'] = asset['dspark_quantized']
                        if asset['metadata'].get('general.architecture') != 'dflash' or 'markov_w1.weight' not in asset['names']:
                            self.check('inkling_draft_arch', 'error', '草稿文件不是 Inkling dSpark GGUF', 'The draft asset is not an Inkling dSpark GGUF', 'DraftModel', 'config', 'disable_speculative')
        if self.p['Backend'] == 'polystrata':
            dspark_auto_path = None
            mtp_auto_path = None
            if companion_kind is not None:
                self.report['model']['vision_auto_ready'] = False
            else:
                if arch in ('inkling2_loop', 'inkling2'):
                    dspark_auto_path = self._find_adjacent_polystrata_dspark(path, meta, arch)
                elif arch in ('qwen4exp', 'qwen35moe') and not has_embedded_mtp:
                    mtp_auto_path = self._find_adjacent_polystrata_mtp(path, meta, arch)
                projector = self._resolve_polystrata_projector(path)
                vision_worker, worker_is_hip = self._resolve_polystrata_vision_worker()
                gpu = self.p.get('Gpu', '')
                overlay_supported = (
                    not worker_is_hip
                    and ',' not in gpu
                )
                if self.p.get('Vision'):
                    proj_info = None
                    if projector is None:
                        self.check('projector_missing', 'error', '请在“模板与图像 → 图像配套文件”选择匹配的视觉投影文件', 'Select the matching projector in Templates & vision > Vision assets', 'Mmproj: no unique adjacent GGUF', 'config', 'disable_vision')
                    elif projector.suffix.lower() != '.gguf':
                        self.check('projector_invalid', 'error', '视觉投影文件必须是 GGUF', 'Vision projector must be a GGUF file', str(projector), 'config', 'disable_vision')
                    elif self.required_file(projector, 'projector', '视觉投影文件', 'Vision projector', 'disable_vision'):
                        try:
                            proj_info = self.gguf(projector)
                            self.report['features']['vision'] = 'present'
                        except (Invalid, UnicodeError) as e:
                            self.check('projector_invalid', 'error', '视觉投影文件损坏', 'Invalid vision projector', str(e), 'config', 'disable_vision')
                    worker_ok = vision_worker is not None and self.required_file(vision_worker, 'vision_worker', '视觉 worker', 'Vision worker', 'disable_vision')
                    if self.p.get('VisionResidency') == 'overlay':
                        if worker_is_hip:
                            self.check('poly_vision_overlay_hip', 'error',
                                       'PolyStrata AMD HIP 暂不支持 GPU Overlay（GPU 按需加载与自动卸载），请改选 GPU 常驻或 CPU',
                                       'PolyStrata GPU Overlay (on-demand GPU load/unload) is not supported on AMD HIP; select GPU resident or CPU',
                                       'VisionResidency=overlay', 'config')
                        elif ',' in gpu:
                            self.check('poly_vision_overlay_multigpu', 'error',
                                       'PolyStrata GPU Overlay 仅支持单张 NVIDIA 显卡',
                                       'PolyStrata GPU Overlay requires a single NVIDIA GPU',
                                       f'Gpu={gpu}', 'config')
                        else:
                            self.check('poly_vision_overlay', 'pass',
                                       '已启用 GPU Overlay（来图时按需加载视觉头，空闲自动卸载并归还专家显存）',
                                       'GPU Overlay enabled (loads vision encoder on demand and returns expert VRAM when idle)',
                                       'VisionResidency=overlay', 'config')
                    if proj_info is not None:
                        self.check_projector_pair(meta, arch, proj_info['metadata'], 'polystrata', projector.name)
                        if worker_ok and self._projector_is_compatible(meta, arch, proj_info['metadata'], 'polystrata'):
                            self.report['model']['vision_auto_ready'] = True
                            self.report['model']['mmproj'] = str(projector)
                            self.report['model']['vision_overlay_supported'] = overlay_supported
                elif (projector is not None and projector.is_file() and projector.suffix.lower() == '.gguf'
                      and vision_worker is not None and vision_worker.is_file()):
                    try:
                        proj_info = self.gguf(projector)
                    except (Invalid, UnicodeError, OSError):
                        proj_info = None
                    if proj_info is not None and self._projector_is_compatible(meta, arch, proj_info['metadata'], 'polystrata'):
                        self.report['features']['vision'] = 'present'
                        self.report['model']['vision_auto_ready'] = True
                        self.report['model']['mmproj'] = str(projector)
                        self.report['model']['vision_overlay_supported'] = overlay_supported
            self.report['model']['dspark_auto_path'] = dspark_auto_path
            self.report['model']['mtp_auto_path'] = mtp_auto_path
        else:
            if companion_kind is not None:
                self.report['model']['vision_auto_ready'] = False
                self.report['model']['dflash_auto_path'] = None
                self.report['model']['mtp_auto_path'] = None
            else:
                self._inspect_llamacpp_companions(path, meta, arch)
        self.report['model']['mtp'] = self.report['features'].get('mtp')

    def _scan_adjacent_gguf_companions(self, path):
        """Scan up to MAX_COMPANION_SCAN adjacent non-shard, non-projector GGUF headers."""
        try:
            entries = sorted(path.parent.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return []
        try:
            target_resolved = path.resolve()
        except OSError:
            target_resolved = None
        scanned = []
        checked = 0
        for cand in entries:
            if checked >= MAX_COMPANION_SCAN:
                break
            if cand == path or not cand.is_file() or cand.suffix.lower() != '.gguf':
                continue
            if target_resolved is not None:
                try:
                    if cand.resolve() == target_resolved:
                        continue
                except OSError:
                    pass
            low = cand.name.lower()
            if 'mmproj' in low or 'projector' in low or _SPLIT_GGUF_RE.fullmatch(cand.name):
                continue
            checked += 1
            try:
                info = self.gguf(cand)
            except (Invalid, Incomplete, UnicodeError, OSError):
                continue
            scanned.append((cand, info))
        return scanned

    @staticmethod
    def _pick_unique_companion(matches, target_exl3=None):
        """Return unique resolved path string from [(Path, info), ...], tie-breaking on exl3_trellis."""
        if len(matches) == 1:
            return str(matches[0][0].resolve())
        if len(matches) > 1 and target_exl3 is not None:
            narrowed = [item for item in matches if bool(item[1].get('exl3_trellis')) == bool(target_exl3)]
            if len(narrowed) == 1:
                return str(narrowed[0][0].resolve())
        return None

    def _find_adjacent_polystrata_dspark(self, path, text_meta, arch):
        text_embd = text_meta.get(arch + '.embedding_length') if arch else None
        matches = []
        for cand, info in self._scan_adjacent_gguf_companions(path):
            if info.get('exl3_trellis'):
                continue
            dmeta = info.get('metadata') or {}
            dnames = info.get('names') or ()
            if str(dmeta.get('general.architecture') or '').strip().lower() != 'dflash':
                continue
            if 'markov_w1.weight' not in dnames:
                continue
            dembd = dmeta.get('dflash.embedding_length')
            if type(text_embd) is int and type(dembd) is int and dembd != text_embd:
                continue
            matches.append((cand, info))
        return self._pick_unique_companion(matches)

    def _find_adjacent_polystrata_mtp(self, path, text_meta, arch):
        text_embd = text_meta.get(arch + '.embedding_length') if arch else None
        matches = []
        for cand, info in self._scan_adjacent_gguf_companions(path):
            if info.get('exl3_trellis'):
                continue
            dmeta = info.get('metadata') or {}
            dnames = info.get('names') or ()
            if classify_gguf_companion(dmeta, dnames) != 'mtp_draft':
                continue
            ok_mtp, _src_layer, _err = validate_polystrata_external_mtp(arch, text_meta, info)
            if not ok_mtp:
                continue
            d_arch = str(dmeta.get('general.architecture') or '').strip().lower()
            dembd = dmeta.get(d_arch + '.embedding_length') if d_arch else None
            if type(text_embd) is int and type(dembd) is int and dembd != text_embd:
                continue
            matches.append((cand, info))
        return self._pick_unique_companion(matches)

    def _find_adjacent_llamacpp_companions(self, path, text_meta, arch):
        target_arch = str(arch or '').strip().lower()
        target_exl3 = bool(self.report['model'].get('exl3_trellis'))
        text_embd = text_meta.get(arch + '.embedding_length') if arch else None
        dflash_matches = []
        mtp_matches = []
        for cand, info in self._scan_adjacent_gguf_companions(path):
            dmeta = info.get('metadata') or {}
            dnames = info.get('names') or ()
            d_arch = str(dmeta.get('general.architecture') or '').strip().lower()
            if d_arch == 'dflash' and 'markov_w1.weight' not in dnames:
                dembd = dmeta.get('dflash.embedding_length')
                if not (type(text_embd) is int and type(dembd) is int and dembd != text_embd):
                    dflash_matches.append((cand, info))
                continue
            if classify_gguf_companion(dmeta, dnames) == 'mtp_draft':
                if target_arch and d_arch == target_arch:
                    dembd = dmeta.get(d_arch + '.embedding_length')
                    if not (type(text_embd) is int and type(dembd) is int and dembd != text_embd):
                        mtp_matches.append((cand, info))
        return (
            self._pick_unique_companion(dflash_matches, target_exl3),
            self._pick_unique_companion(mtp_matches, target_exl3),
        )

    def _inspect_llamacpp_companions(self, path, meta, arch):
        explicit = self.p.get('Mmproj')
        exact = [p for p in (path.with_name(path.stem + '-mmproj.gguf'), path.with_name('mmproj-' + path.stem + '.gguf'))
                 if p != path and p.is_file()]
        candidates = exact or sorted(
            p for p in path.parent.iterdir()
            if p != path and p.is_file() and 'mmproj' in p.name.lower() and p.suffix.lower() == '.gguf'
        )
        vision_auto_ready = False
        if self.p.get('Vision'):
            if not explicit and len(candidates) != 1:
                self.check('projector_missing', 'error', '请选择匹配的视觉投影文件', 'Select the matching vision projector', 'Mmproj: no unique adjacent GGUF', 'config', 'disable_vision')
            else:
                projector = self.path(explicit) if explicit else candidates[0]
                if self.required_file(projector, 'projector', '视觉投影文件', 'Vision projector', 'disable_vision'):
                    try:
                        proj_info = self.gguf(projector)
                        self.report['features']['vision'] = 'present'
                        self.check_projector_pair(meta, arch, proj_info['metadata'], self.p['Backend'], str(projector))
                        if self._projector_is_compatible(meta, arch, proj_info['metadata'], self.p['Backend']):
                            vision_auto_ready = True
                            self.report['model']['mmproj'] = str(projector)
                    except (Invalid, UnicodeError) as e:
                        self.check('projector_invalid', 'error', '视觉投影文件损坏', 'Invalid vision projector', str(e), 'config', 'disable_vision')
        else:
            cand = self.path(explicit) if explicit else (candidates[0] if len(candidates) == 1 else None)
            if cand is not None and cand != path and cand.is_file() and cand.suffix.lower() == '.gguf':
                try:
                    proj_info = self.gguf(cand)
                except (Invalid, Incomplete, UnicodeError, OSError):
                    proj_info = None
                if proj_info is not None and self._projector_is_compatible(meta, arch, proj_info['metadata'], self.p['Backend']):
                    self.report['features']['vision'] = 'present'
                    vision_auto_ready = True
                    self.report['model']['mmproj'] = str(cand)
        self.report['model']['vision_auto_ready'] = vision_auto_ready
        dflash_auto_path, mtp_auto_path = self._find_adjacent_llamacpp_companions(path, meta, arch)
        self.report['model']['dflash_auto_path'] = dflash_auto_path
        self.report['model']['mtp_auto_path'] = mtp_auto_path

        spec_mode = self.p.get('SpeculativeMode') or ('mtp' if self.p.get('MtpDrafts', 0) else 'none')
        draft_raw = str(self.p.get('DraftModel') or '').strip()
        if spec_mode == 'dflash2':
            if not draft_raw:
                self.check('llama_dflash2_draft_missing', 'error',
                           'llama.cpp DFlash2 模式需要选择配套的 DFlash2 草稿 GGUF 文件',
                           'DFlash2 on llama.cpp requires selecting a compatible DFlash2 draft GGUF file',
                           'DraftModel', 'config', 'disable_speculative')
            else:
                self._validate_llamacpp_draft(meta, arch, spec_mode, self.path(draft_raw))
        elif spec_mode == 'mtp':
            if draft_raw:
                self._validate_llamacpp_draft(meta, arch, spec_mode, self.path(draft_raw))
            elif self.report['features'].get('mtp') != 'present':
                self.check('llama_mtp_absent', 'error',
                           '当前模型不包含内置 MTP 预测层；请关闭投机解码、选择外部 MTP 草稿，或改用配套 DFlash2 草稿',
                           'This model has no embedded MTP layers; disable speculative decoding, choose an external MTP draft, or switch to DFlash2',
                           f'architecture={arch or "unknown"}, mtp={self.report["features"].get("mtp")}',
                           'config', 'disable_speculative')
        elif draft_raw:
            self._validate_llamacpp_draft(meta, arch, spec_mode, self.path(draft_raw))

    def _validate_llamacpp_draft(self, target_meta, target_arch, spec_mode, draft_path):
        self._draft_checked = True
        if draft_path.suffix.lower() != '.gguf':
            self.check('draft_model', 'error', '草稿模型必须是 GGUF 文件',
                       'Draft model must be a GGUF file', draft_path.name, 'config', 'disable_speculative')
            return
        if not self.required_file(draft_path, 'draft_model', '外部草稿模型文件', 'External draft model file', 'disable_speculative'):
            return
        try:
            draft_info = self.gguf(draft_path)
        except (Invalid, UnicodeError) as e:
            self.check('draft_model_invalid', 'error', '外部草稿 GGUF 文件无效或损坏',
                       'External draft GGUF is invalid or corrupt', str(e), 'config', 'disable_speculative')
            return
        d_meta = draft_info['metadata']
        d_names = draft_info['names']
        d_arch = str(d_meta.get('general.architecture') or '').strip().lower()
        d_type = str(d_meta.get('general.type') or '').strip().lower()
        if d_arch == 'clip' or d_type == 'mmproj':
            self.check('llama_draft_is_mmproj', 'error',
                       '所选草稿文件是视觉投影文件（mmproj/CLIP），不能作为草稿模型使用',
                       'Selected draft file is a vision projector (mmproj/CLIP), not a draft model',
                       draft_path.name, 'config', 'disable_speculative')
            return
        target_embd = target_meta.get(target_arch + '.embedding_length') if target_arch else None
        if spec_mode == 'dflash2':
            if d_arch != 'dflash':
                self.check('llama_dflash2_draft_arch', 'error',
                           f'DFlash2 模式需要 dflash 架构草稿 GGUF，当前草稿架构为 {d_arch or "unknown"}',
                           f'DFlash2 mode requires a dflash draft GGUF; got architecture {d_arch or "unknown"}',
                           f'expected=dflash, actual={d_arch or "unknown"}', 'config', 'disable_speculative')
                return
            if 'markov_w1.weight' in d_names:
                self.check('llama_dflash2_draft_is_dspark', 'error',
                           '所选草稿是 Inkling dSpark GGUF，仅支持 PolyStrata（MTP 模式），不能用于 llama.cpp DFlash2',
                           'Selected draft is an Inkling dSpark GGUF, which requires PolyStrata (MTP mode) and cannot be used with llama.cpp DFlash2',
                           draft_path.name, 'config', 'disable_speculative')
                return
            d_embd = d_meta.get('dflash.embedding_length')
            if type(target_embd) is int and type(d_embd) is int and d_embd != target_embd:
                self.check('llama_dflash2_dim_mismatch', 'error',
                           f'DFlash2 草稿嵌入维度（{d_embd}）与主模型（{target_embd}）不匹配',
                           f'DFlash2 draft embedding_length ({d_embd}) does not match main model ({target_embd})',
                           f'target={target_embd}, draft={d_embd}', 'config', 'disable_speculative')
                return
            self.check('llama_dflash2_draft', 'pass', 'DFlash2 草稿 GGUF 与主模型匹配',
                       'DFlash2 draft GGUF matches the main model', draft_path.name, 'config')
        elif spec_mode == 'mtp':
            if d_arch == 'dflash':
                self.check('llama_mtp_draft_is_dflash', 'error',
                           '所选草稿是 DFlash2 模型，不能用于 MTP 模式；请切换为 DFlash2 或更换 MTP 草稿',
                           'Selected draft is a DFlash2 GGUF and cannot be used in MTP mode; switch to DFlash2 or choose an MTP draft',
                           f'draft_arch={d_arch}', 'config', 'disable_speculative')
                return
            if target_arch and d_arch and d_arch != target_arch.lower():
                self.check('llama_mtp_draft_arch', 'error',
                           f'外部 MTP 草稿架构（{d_arch}）与主模型（{target_arch}）不匹配',
                           f'External MTP draft architecture ({d_arch}) does not match main model ({target_arch})',
                           f'target={target_arch}, draft={d_arch}', 'config', 'disable_speculative')
                return
            d_mtp = d_meta.get(d_arch + '.nextn_predict_layers') if d_arch else None
            if not (any('nextn' in n for n in d_names) or (isinstance(d_mtp, int) and d_mtp > 0)):
                self.check('llama_mtp_draft_missing_nextn', 'error',
                           '外部 MTP 草稿 GGUF 不包含 MTP nextn 预测层',
                           'External MTP draft GGUF contains no MTP nextn layers',
                           draft_path.name, 'config', 'disable_speculative')
                return
            d_embd = d_meta.get(d_arch + '.embedding_length') if d_arch else None
            if type(target_embd) is int and type(d_embd) is int and d_embd != target_embd:
                self.check('llama_mtp_dim_mismatch', 'error',
                           f'外部 MTP 草稿嵌入维度（{d_embd}）与主模型（{target_embd}）不匹配',
                           f'External MTP draft embedding_length ({d_embd}) does not match main model ({target_embd})',
                           f'target={target_embd}, draft={d_embd}', 'config', 'disable_speculative')
                return
            self.report['features']['mtp'] = 'external'
            self.check('llama_mtp_draft', 'pass', '外部 MTP 草稿 GGUF 检查通过',
                       'External MTP draft GGUF validated', draft_path.name, 'config')

    def _resolve_polystrata_projector(self, path):
        explicit = self.p.get('Mmproj')
        if explicit:
            return self.path(explicit)
        exact = [p for p in (path.with_name(path.stem + '-mmproj.gguf'), path.with_name('mmproj-' + path.stem + '.gguf')) if p.is_file()]
        candidates = exact or sorted(p for p in path.parent.iterdir() if p != path and p.is_file() and 'mmproj' in p.name.lower() and p.suffix.lower() == '.gguf')
        return candidates[0] if len(candidates) == 1 else None

    def _resolve_polystrata_vision_worker(self):
        worker_raw = self.p.get('Worker', '')
        worker = self.path(worker_raw)
        gpu = self.p.get('Gpu', '')
        worker_dir = worker.parent if worker_raw else None
        pkg_root = (
            worker_dir.parent.parent
            if worker_dir is not None and worker_dir.name.lower() == 'polystrata' and worker_dir.parent.name.lower() == 'workers'
            else None
        )
        cuda_dirs = [worker_dir] if worker_dir is not None else []
        for candidate_root in (pkg_root, self.base if worker_dir is not None else None):
            if candidate_root is not None:
                cuda_dirs.append(candidate_root / 'runtime' / 'cuda')
        worker_has_cuda = any(d.is_dir() and any(d.glob('cublas64_*.dll')) for d in cuda_dirs)
        shared_rocm_hit = False
        if not worker_has_cuda:
            for candidate_root in (pkg_root, self.base if worker_dir is not None else None):
                if candidate_root is not None and (
                    (candidate_root / 'runtime' / 'rocm' / 'bin' / 'amdhip64_7.dll').is_file()
                    or (candidate_root / 'runtime' / 'rocm' / 'lib' / 'libamdhip64.so').is_file()
                ):
                    shared_rocm_hit = True
                    break
        worker_is_hip = (
            (worker_dir is not None and (
                (worker_dir / 'rocm' / 'bin' / 'amdhip64_7.dll').is_file()
                or (worker_dir / 'amdhip64_7.dll').is_file()
                or (worker_dir / 'rocm' / 'lib' / 'libamdhip64.so').is_file()))
            or shared_rocm_hit
            or bool(self.p.get('RocmPath'))
            or bool(re.fullmatch(r'GPU-[0-9a-fA-F]{32}|[0-9]{1,10}', gpu))
        )
        if self.p.get('VisionWorker'):
            vision_worker = self.path(self.p['VisionWorker'])
            if vision_worker.stem.lower() == 'strata-vision-hip':
                worker_is_hip = True
            return vision_worker, worker_is_hip
        if worker_dir is None and not self.p.get('Vision'):
            return None, worker_is_hip
        search_dir = worker.parent
        def pick_bin(stem):
            exe = search_dir / (stem + '.exe')
            plain = search_dir / stem
            if os.name != 'nt' and plain.is_file():
                return plain
            if exe.is_file():
                return exe
            return exe if (os.name == 'nt' or worker.suffix.lower() == '.exe' or not worker_raw) else plain
        cpu_vision = pick_bin('strata-vision')
        hip_vision = pick_bin('strata-vision-hip')
        if worker_is_hip:
            if self.p.get('VisionResidency') == 'cpu':
                vision_worker = cpu_vision if cpu_vision.is_file() else (hip_vision if hip_vision.is_file() else cpu_vision)
            else:
                vision_worker = hip_vision if hip_vision.is_file() else cpu_vision
        else:
            vision_worker = cpu_vision
        return vision_worker, worker_is_hip

    def _projector_is_compatible(self, text_meta, arch, proj_meta, backend):
        if proj_meta.get('general.architecture') != 'clip':
            return False
        if 'clip.has_vision_encoder' in proj_meta and not proj_meta['clip.has_vision_encoder']:
            return False
        proj_type = proj_meta.get('clip.projector_type') or proj_meta.get('clip.vision.projector_type') or ''
        proj_dim = proj_meta.get('clip.vision.projection_dim')
        text_embd = text_meta.get(arch + '.embedding_length') if arch else None
        if type(proj_dim) is int and type(text_embd) is int and proj_dim != text_embd:
            return False
        if backend == 'polystrata':
            expected_types = self.POLY_PROJECTORS.get(arch)
            if not expected_types:
                return False
            if isinstance(proj_type, str) and proj_type and proj_type not in expected_types:
                return False
        return True

    def check_projector_pair(self, text_meta, arch, proj_meta, backend, label=''):
        proj_arch = proj_meta.get('general.architecture')
        if proj_arch != 'clip':
            self.check('projector_pair', 'error', '所选视觉投影文件不是 CLIP/mmproj GGUF',
                       'Selected vision projector is not a CLIP mmproj GGUF',
                       f'general.architecture={proj_arch}', 'worker', 'disable_vision')
            return
        if 'clip.has_vision_encoder' in proj_meta and not proj_meta['clip.has_vision_encoder']:
            self.check('projector_pair', 'error', '视觉投影文件未包含视觉编码器',
                       'Vision projector declares no vision encoder', label, 'worker', 'disable_vision')
            return
        proj_type = proj_meta.get('clip.projector_type') or proj_meta.get('clip.vision.projector_type') or ''
        proj_dim = proj_meta.get('clip.vision.projection_dim')
        text_embd = text_meta.get(arch + '.embedding_length') if arch else None
        if type(proj_dim) is int and type(text_embd) is int and proj_dim != text_embd:
            self.check('projector_pair', 'error', '视觉投影输出维度与文本模型不匹配',
                       'Vision projector projection_dim does not match model embedding_length',
                       f'projection_dim={proj_dim}, {arch}.embedding_length={text_embd}', 'worker', 'disable_vision')
            return
        expected_types = self.POLY_PROJECTORS.get(arch) if backend == 'polystrata' else None
        if expected_types and isinstance(proj_type, str) and proj_type and proj_type not in expected_types:
            self.check('projector_pair', 'error', '视觉投影架构与当前文本模型不匹配',
                       'Vision projector type does not match the selected model architecture',
                       f'projector={proj_type}, expected={"/".join(expected_types)} for {arch}', 'worker', 'disable_vision')
            return
        dim_ok = type(proj_dim) is int and proj_dim > 0 and proj_dim == text_embd
        type_ok = (not expected_types) or (isinstance(proj_type, str) and proj_type in expected_types)
        if dim_ok and type_ok:
            detail = f'{proj_type} · projection_dim={proj_dim}' if proj_type else f'projection_dim={proj_dim}'
            self.check('projector_pair', 'pass', '视觉投影类型与嵌入维度与文本模型匹配',
                       'Vision projector type and embedding width match the text model', detail, 'worker')
        else:
            detail = f'projector={proj_type}' if proj_type else label
            self.check('projector_pair', 'unknown', '视觉投影缺少完整配对元数据，加载时由引擎校验',
                       'Vision projector lacks complete pairing metadata; verified on load', detail, 'worker')

    def check_tokenizer_pair(self, directory):
        tok_path = directory / 'tokenizer.json'
        if not self._gguf_meta:
            self.check('tokenizer_pair', 'unknown', '外部分词器与模型的语义一致性未验证',
                       'External tokenizer/model semantic pairing is unverified', layer='worker')
            return
        try:
            size = self.track(tok_path)
            if size > MAX_RESOURCE:
                self.check('tokenizer_pair', 'unknown', '外部 tokenizer.json 超出静态检查大小限制',
                           'External tokenizer.json exceeds inspection size limit', tok_path.name, 'worker')
                return
            tok_cfg = json.loads(tok_path.read_text(encoding='utf-8'))
            if not isinstance(tok_cfg, dict):
                raise ValueError('Expected a JSON object')
        except (OSError, ValueError, UnicodeError, Invalid) as e:
            self.check('tokenizer_pair', 'error', '外部 tokenizer.json 无法解析',
                       'External tokenizer.json cannot be parsed', str(e), 'worker', 'clear_tokenizer')
            return
        meta = self._gguf_meta
        mismatches = []
        model_vocab = (meta.get('tokenizer.ggml.tokens') or {}).get('count')
        tok_vocab = tok_cfg.get('vocab_size')
        if type(model_vocab) is int and model_vocab > 0 and type(tok_vocab) is int and tok_vocab != model_vocab:
            mismatches.append(f'vocab_size={tok_vocab} != {model_vocab}')
        model_merges = (meta.get('tokenizer.ggml.merges') or {}).get('count')
        tok_merges = tok_cfg.get('n_merges')
        if type(model_merges) is int and model_merges > 0 and type(tok_merges) is int and tok_merges != model_merges:
            mismatches.append(f'n_merges={tok_merges} != {model_merges}')
        model_tok_type = meta.get('tokenizer.ggml.model')
        tok_model = tok_cfg.get('model')
        if isinstance(model_tok_type, str) and model_tok_type and isinstance(tok_model, str) and tok_model and tok_model != model_tok_type:
            mismatches.append(f'model={tok_model} != {model_tok_type}')
        expected_pre = 'gemma4' if model_tok_type == 'gemma4' else (
            meta.get('tokenizer.ggml.pre') or ('qwen35' if model_tok_type == 'gpt2' else None))
        tok_pre = tok_cfg.get('pre')
        if isinstance(expected_pre, str) and expected_pre and isinstance(tok_pre, str) and tok_pre and tok_pre != expected_pre:
            mismatches.append(f'pre={tok_pre} != {expected_pre}')
        special_ids = tok_cfg.get('special_ids')
        if isinstance(special_ids, dict):
            for key, value in special_ids.items():
                if key in meta and type(meta[key]) is int and type(value) is int and value != meta[key]:
                    mismatches.append(f'{key}={value} != {meta[key]}')
        if mismatches:
            self.check('tokenizer_pair', 'error', '外部分词器与当前模型不匹配',
                       'External tokenizer does not match the selected model',
                       '; '.join(mismatches), 'worker', 'clear_tokenizer')
            return
        merges_ok = (type(model_merges) is not int or model_merges <= 0) or (tok_merges == model_merges)
        model_ok = (not isinstance(model_tok_type, str) or not model_tok_type) or (tok_model == model_tok_type)
        if type(model_vocab) is int and model_vocab > 0 and tok_vocab == model_vocab and merges_ok and model_ok:
            parts = [str(tok_model or 'unknown')]
            if tok_pre:
                parts.append(f'pre={tok_pre}')
            parts.append(f'vocab={tok_vocab}')
            if type(tok_merges) is int:
                parts.append(f'merges={tok_merges}')
            self.check('tokenizer_pair', 'pass', '外部分词器元数据与当前模型匹配',
                       'External tokenizer metadata matches the selected model',
                       ' · '.join(parts), 'worker')
        else:
            self.check('tokenizer_pair', 'unknown', '外部分词器缺少完整配对元数据，语义一致性未验证',
                       'External tokenizer lacks complete pairing metadata; semantic pairing is unverified', layer='worker')

    def inspect_ninfer(self, path):
        from model_health_ninfer.reader import Artifact
        from model_health_ninfer.schema import ArtifactError, TensorObject
        from model_health_ninfer.framing import HEADER, MAGIC
        size = self.track(path)
        with path.open('rb') as f:
            raw = f.read(HEADER.size)
        if len(raw) < HEADER.size:
            raise Invalid('Truncated NInfer entry header')
        magic, length, _ = HEADER.unpack(raw)
        if magic != MAGIC:
            if magic.startswith(b'NINFER'):
                raise Incomplete('Unsupported NInfer artifact version')
            raise Invalid('Expected NInfer v3 entry magic')
        if length > size - HEADER.size:
            raise Invalid('NInfer directory exceeds entry file')
        if length > MAX_DIRECTORY:
            raise Incomplete('NInfer directory exceeds 16 MiB inspection limit')
        try:
            with Artifact(path) as artifact:
                directory = artifact.directory
                if len(directory.files) > MAX_PARTS or len(directory.objects) > MAX_TENSORS:
                    raise Incomplete('NInfer directory exceeds inspection limit')
                for index, part in enumerate(directory.files[1:], 1):
                    self.tick()
                    name = part.path
                    if ':' in name or '\\' in name or '/' in name or Path(name).name != name:
                        raise Invalid('Unsafe NInfer continuation filename')
                    sibling = path.parent / name
                    if sibling.resolve().parent != path.parent.resolve():
                        raise Invalid('Continuation must remain in the model directory')
                    self.track(sibling)
                    artifact._file(index)  # Native reader checks UUID, index and exact file size.
                unknown = set()
                for obj in artifact.objects:
                    self.tick()
                    try:
                        artifact.object(obj.id)
                    except ArtifactError as e:
                        if any(s in str(e) for s in ('unknown numeric format', 'unknown tensor layout', 'unsupported resource encoding')):
                            unknown.add(str(e)[:160])
                        else:
                            raise
                components = directory.components
                text = components.get('text', {})
                config = text.get('config', {})
                self.report['model'] = dict(name=str(directory.metadata.get('name', path.name))[:160],
                    format='NInfer', version=3, architecture=str(config.get('model_type', 'unknown'))[:160],
                    tensors=sum(isinstance(o, TensorObject) for o in artifact.objects),
                    files=len(directory.files), bytes=artifact.file_bytes,
                    context=config.get('max_position_embeddings'), layers=config.get('num_hidden_layers'))
                # Native binding reads one exact implementation name from this
                # field. model_type is only a display label, never a substitute.
                architectures = config.get('architectures')
                if (isinstance(architectures, list) and len(architectures) == 1
                        and isinstance(architectures[0], str) and architectures[0]
                        and '\0' not in architectures[0] and len(architectures[0]) <= 160):
                    self.report['model']['architecture_id'] = architectures[0]
                if not self.report['model']['tensors']:
                    raise Invalid('NInfer model contains no tensors')
                features = self.report['features']
                features.update({key: 'present' if key in components else 'absent' for key in ('text','vision','mtp','dflash2')})
                resources = text.get('resources', {})
                features['tokenizer'] = 'present' if 'tokenizer.json' in resources else 'absent'
                features['template'] = 'present' if 'chat_template.jinja' in resources else 'absent'
                self.check('ninfer_directory', 'pass', 'NInfer 目录、对象范围与分片检查通过', 'NInfer directory, object ranges and shards checked', f'{len(directory.objects)} objects / {len(directory.files)} files')
                if unknown:
                    self.check('ninfer_encoding', 'unknown', '部分对象使用尚未支持的编码', 'Some object encodings are unverified', '; '.join(sorted(unknown)))
                if 'text' not in components:
                    self.check('no_text', 'error', '缺少文本组件', 'Text component missing', layer='config')
                for role in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
                    if role not in resources and not (role == 'chat_template.jinja' and self.p.get('ChatTemplateFile')):
                        self.check('missing_' + role, 'warning', '缺少文本资源', 'Text resource missing', role, 'config')
                glimmer = self.report['model'].get('architecture_id') == GLIMMER_ARCHITECTURE
                if not glimmer and self.p.get('Vision') and 'vision' not in components:
                    self.check('no_vision', 'error', '已启用图像，但模型没有视觉组件', 'Vision enabled but the model has no vision component', layer='config', fix='disable_vision')
                mode = self.p.get('SpeculativeMode') or ('mtp' if self.p.get('MtpDrafts', 0) else 'none')
                if glimmer:
                    self.report['model']['kv_types'] = ['bf16']
                    for code, zh, en, detail, fix in glimmer_checks(self.p, mode, components):
                        self.check(code, 'error', zh, en, detail, 'config', fix)
                elif mode in ('mtp','dflash2') and mode not in components:
                    self.check('no_draft', 'error', '模型缺少所选推测解码组件', 'Selected speculative component missing', mode, 'config', 'disable_speculative')
                capacity = estimate_ninfer_host_kv_capacity(components,
                    dict(self.p, KvType='bf16') if glimmer else self.p)
                if capacity is not None:
                    self.report['model']['host_kv_capacity'] = capacity
                    tag = capacity['kv_type'] + (
                        '+' + capacity['speculative_mode'].upper()
                        if capacity['backend_full_attention_layers'] > 0 else '')
                    budget_mib = capacity['retained_budget_bytes'] // (1 << 20)
                    page_mib = capacity['page_bytes'] / float(1 << 20)
                    detail = (
                        f"{tag} · {capacity['page_bytes']:,} B ({page_mib:.2f} MiB)/64-tok page · "
                        f"budget {budget_mib:,} MiB -> max {capacity['max_retained_tokens']:,} tokens "
                        f"(Context {capacity['context_tokens']:,}; 1 full session needs >= {capacity['required_mib']:,} MiB)"
                    )
                    if capacity['concurrency'] > 1:
                        detail += f"; Concurrency={capacity['concurrency']} may need up to {capacity['required_mib'] * capacity['concurrency']:,} MiB"
                    if capacity['ssd_headroom_shortfall']:
                        ssd_detail = (
                            f"SSD requires HostMiB >= {capacity['ssd_headroom_mib']:,} MiB for active B+R transfer window; "
                            + detail
                        )
                        self.check(
                            'host_kv_capacity', 'warning',
                            'RAM 历史预算低于 SSD 传输窗口或完整上下文需求',
                            'RAM history budget is below the SSD transfer window or full-context requirement',
                            ssd_detail, 'config', 'raise_host_mib')
                    elif not capacity['covers_full_context']:
                        self.check(
                            'host_kv_capacity', 'warning',
                            '历史 KV 缓存预算不足以覆盖完整上下文',
                            'History KV cache budget cannot cover the full context',
                            detail, 'config', 'raise_host_mib')
                    else:
                        self.check(
                            'host_kv_capacity', 'pass',
                            '历史 KV 缓存预算可覆盖完整上下文',
                            'History KV cache budget covers the full context',
                            detail, 'config')
                # Read only small resources; tokenizer vocabulary and all tensor payloads stay unread.
                resource_bytes = 0
                for component, body in components.items():
                    if component not in ('text', 'vision'):
                        continue
                    active = component == 'text' or self.p.get('Vision', False)
                    if len(body.get('resources', {})) > 128:
                        raise Incomplete('Component resource count exceeds inspection limit')
                    for role, oid in body.get('resources', {}).items():
                        self.tick()
                        if role not in {'tokenizer_config.json', 'generation_config.json', 'preprocessor_config.json', 'video_preprocessor_config.json', 'chat_template.jinja'}:
                            continue
                        obj = artifact.by_id[oid]
                        if obj.bytes > MAX_RESOURCE or obj.encoding != 'raw_bytes_v1':
                            self.check('resource_limit', 'unknown', '资源内容未检查', 'Resource content not checked', component + '/' + role)
                            continue
                        resource_bytes += obj.bytes
                        if resource_bytes > 8 * MAX_RESOURCE:
                            raise Incomplete('Embedded resource read limit reached')
                        try:
                            content = artifact.read_object(oid).decode('utf-8')
                            if not content.strip():
                                raise ValueError('Empty resource')
                            if role.endswith('.json'):
                                decoded = json.loads(content)
                                if not isinstance(decoded, dict):
                                    raise ValueError('Expected a JSON object')
                                if component == 'vision' and role in ('preprocessor_config.json', 'video_preprocessor_config.json') and config.get('model_type') == 'qwen3_5_text':
                                    # Reference frontend contract, not a claim about an arbitrary selected executable.
                                    expected = {'patch_size':16, 'temporal_patch_size':2, 'merge_size':2,
                                                'image_mean':[0.5]*3, 'image_std':[0.5]*3}
                                    for key, want in expected.items():
                                        if decoded.get(key) != want:
                                            self.check('vision_reference', 'warning', '视觉资源与参考前端要求不一致', 'Vision resource differs from the reference frontend contract',
                                                       f'{role}.{key}: actual={decoded.get(key)!r}; reference={want!r}',
                                                       'worker', 'disable_vision' if active else None)
                        except (ValueError, UnicodeError) as e:
                            self.check('resource_invalid', 'error' if active else 'warning', '内嵌资源无法解析', 'Embedded resource cannot be parsed', component + '/' + role + ': ' + str(e), 'config', 'disable_vision' if component == 'vision' and active else None)
        except ArtifactError as e:
            if re.search(r"unknown \[\x27", str(e)):
                raise Incomplete(str(e)) from e
            raise Invalid(str(e)) from e

    def inspect_radiance(self, path):
        import importlib.util
        source=Path(__file__).resolve().parents[1]/'backends/radiance/tools/draft_control.py'
        if not source.is_file():raise Incomplete('Radiance container inspector is not installed')
        size=self.track(path)
        spec=importlib.util.spec_from_file_location('model_health_rad_reader',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        try:info=module.inspect(path,max_directory_bytes=MAX_DIRECTORY,include_vocab=True)
        except ValueError as error:raise Invalid(str(error)) from error
        self.tick()
        self.report['model']=dict(format='rad',architecture=info['arch_id'],files=1,bytes=size,
                                  name=info['model'],quantization=info['quant'])
        self.report['features']=dict(text='present',vision='unknown',mtp='unknown',dflash2='unknown',tokenizer='unknown',template='unknown')
        vocab=info.get('vocab') or {}
        tokenizer=bool(vocab.get('tokens'))
        template=bool(vocab.get('chat_template_bytes'))
        self.report['features'].update(tokenizer='present' if tokenizer else 'absent',
                                       template='present' if template else 'absent')
        if tokenizer:
            self.report['model'].update(tokenizer_kind=vocab['kind_name'],vocab_size=vocab['tokens'])
            self.check('rad_tokenizer','pass','已包含分词器，词表头与范围检查通过',
                       'Embedded tokenizer header and ranges checked',
                       f"{vocab['kind_name']}; {vocab['tokens']} tokens; {vocab['merges']} merges; tokenization is checked when loading")
        else:
            self.check('rad_tokenizer','error','RAD 模型缺少文本分词器','RAD model has no text tokenizer')
        if template:
            self.report['model']['chat_template_bytes']=vocab['chat_template_bytes']
            self.check('rad_template','pass','已包含聊天模板','Embedded chat template found',
                       f"{vocab['chat_template_bytes']} UTF-8 bytes; SHA256 {vocab['chat_template_sha256']}; syntax is checked when loading")
        elif not self.p.get('ChatTemplateFile'):
            self.check('rad_template','warning','未包含聊天模板，将使用引擎默认 ChatML',
                       'No embedded chat template; engine defaults to ChatML',
                       'Choose the model\'s matching custom chat template if it was not trained with ChatML.','config')
        # Use the same declaration/weight/depth rules as the launcher. In
        # particular, retained NextN metadata does not prove MTP weights exist.
        # Pass the bounded directory through instead of reopening the model.
        for feature, mode, group, label in (('mtp','mtp','mtp','MTP'), ('dflash2','dflash','dflash','DFlash2')):
            if not info['entries_by_name_prefix'].get(group):
                self.report['features'][feature]='absent'
                continue
            try:
                draft=module.resolve(path,mode,inspected=info)
            except ValueError as error:
                self.check('rad_'+feature,'unknown',label+' 草稿信息尚未确认',label+' drafter is unverified',str(error))
            else:
                self.report['features'][feature]='present'
                self.check('rad_'+feature,'pass',label+' 草稿元数据与权重目录已确认',label+' metadata and weight directory confirmed',
                           f"{group}.* entries: {info['entries_by_name_prefix'][group]}; default draft tokens: {draft['depth']}")
        mode=self.p.get('SpeculativeMode') or ('mtp' if self.p.get('MtpDrafts',0) else 'none')
        if mode in ('mtp','dflash2'):
            try:
                draft=module.resolve(path,'dflash' if mode=='dflash2' else mode,
                                     self.p.get('DraftTokens',self.p.get('MtpDrafts')),inspected=info)
            except ValueError as error:
                self.check('rad_draft_config','error','所选草稿组件或长度与 RAD 模型不匹配',
                           'Selected drafter or depth does not match the RAD model',str(error),'config','disable_speculative')
            else:
                self.check('rad_draft_config','pass','所选草稿组件与长度检查通过','Selected drafter and depth checked',
                           f"{draft['expected_native']}; draft tokens: {draft['depth']}",'config')
        has_tower = bool(info['entries_by_name_prefix'].get('v'))
        self.report['features']['vision'] = 'absent'
        if has_tower or self.p.get('Vision'):
            try:
                module.vision_geometry(info)
            except ValueError as error:
                if has_tower:
                    self.report['features']['vision'] = 'unknown'
                enabled = self.p.get('Vision')
                self.check('rad_vision_config', 'error' if enabled else 'warning',
                           '当前 Radiance 读图需要带原生视觉塔和有效图像参数的 qwen35 模型',
                           'Radiance image input requires qwen35 with a native vision tower and valid geometry',
                           str(error), 'config', 'disable_vision' if enabled else None)
            else:
                self.report['features']['vision'] = 'present'
        self.check('rad_directory','pass','RAD 目录与文件范围检查通过','RAD directory and file ranges checked',
                   str(info['entries'])+' entries; not a weight checksum or runtime compatibility check')

    def run(self):
        try:
            if not self.p.get('Model', '').strip():
                raise Invalid('Choose a model file')
            path = self.path(self.p['Model'])
            if self.p['Backend'] == 'ninfer':
                self.inspect_ninfer(path)
            elif self.p['Backend']=='radiance':
                self.inspect_radiance(path)
            else:
                self.inspect_gguf(path)
            if self.p.get('ChatTemplateFile'):
                if self.required_file(self.path(self.p['ChatTemplateFile']), 'template_override', '自定义聊天模板文件', 'Custom chat template file'):
                    self.report['features']['template']='external_ready'
            if self.p['Backend'] == 'polystrata' and self.p.get('Tokenizer'):
                directory = self.path(self.p['Tokenizer'])
                merge='merges.json' if (directory/'merges.json').is_file() else 'merges.txt'
                tok_json_ok = False
                for name in ('vocab.json', merge, 'tokenizer.json', 'token_type.json', 'chat_template.jinja'):
                    ok = self.required_file(directory / name, 'poly_tokenizer', '外部 tokenizer 资源', 'External tokenizer resource', 'clear_tokenizer')
                    if name == 'tokenizer.json':
                        tok_json_ok = ok
                if tok_json_ok:
                    self.check_tokenizer_pair(directory)
            if self.p.get('DraftModel') and not self._draft_checked:
                self.required_file(self.path(self.p['DraftModel']), 'draft_model', '外部草稿模型文件', 'External draft model file')
            if self.p.get('Worker'):
                self.required_file(self.path(self.p['Worker']), 'worker_file', 'Worker 文件', 'Worker file')
            self.check('worker_compatibility', 'unknown', 'Worker 加载兼容性未验证', 'Worker loading compatibility is unverified',
                       'CPU metadata only; no weights loaded, GPU allocation or inference.', 'worker')
            for file, identity in self.files.items():
                info = file.stat()
                if (info.st_size, info.st_mtime_ns, info.st_ino) != identity:
                    raise Incomplete('A model/resource file changed during inspection; retry')
        except Incomplete as e:
            self.check('incomplete', 'unknown', '部分检查未完成，可尝试启动', 'Some checks incomplete; launch may be attempted', str(e))
            self.report['status'] = 'unavailable'
        except (Invalid, FileNotFoundError, UnicodeError) as e:
            self.check('invalid_file', 'error', '模型文件检查失败', 'Model file check failed', str(e))
        except (OSError, RecursionError, MemoryError) as e:
            self.check('unreadable', 'unknown', '无法完成静态检查', 'Static inspection could not complete', str(e))
            self.report['status'] = 'unavailable'
        checks = self.report['checks']
        if any(c['status'] == 'error' for c in checks):
            self.report.update(status='blocked', can_start=False)
        elif self.report['status'] != 'unavailable' and any(c['status'] in ('warning', 'unknown') and c['code'] != 'worker_compatibility' for c in checks):
            self.report['status'] = 'warning'
        return self.report


if __name__ == '__main__':
    # The packaged console uses isolated Python; import only the reader shipped
    # beside this entry point, independently of cwd and global site packages.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        parameters = request_parameters(json.loads(sys.stdin.buffer.read(65537)))
        result = Inspection(parameters, Path.cwd()).run()
    except Exception as error:
        # A reader failure is not evidence that the model is invalid.
        result = unchecked(type(error).__name__ + ': ' + str(error))
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
