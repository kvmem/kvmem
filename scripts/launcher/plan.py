"""Data-only launch plans. No model loading and no shell command evaluation."""
import copy
import json
import os
from pathlib import Path, PureWindowsPath
import re

from .config import DEFAULTS, SPECULATIVE_PROFILES, ROOT, normalize
from .keep_bands import apply_worker_keep_compat, resolve_keep_bands
from .recall import INDEXER_FLAGS, LAYERWISE_RESOURCES, recall_args, strategy

MANIFEST = ROOT / 'scripts/launcher-capabilities.json'
NINFER_KV = ('bf16', 'int8', 'fp8', 'nvfp4', 'k8v4', 'rk8v4', 'rk4v4', 'rk4v4-e8', 'rk2v4-e8')
LAUNCH_DEFAULTS = dict(DEFAULTS, MtpDrafts=0, AdaptiveMtp=False, FastPrefill=False,
    NgramDrafts=0, NgramMinMatch=12, Concurrency=1, RetainedSessions=4, Vision=False,
    VisionResidency='resident', CpuVisionIdleSeconds=300, VisionTokens=1024,
    DeviceProfile='off', ThinkingBudget=0, ThinkingMode='default', DiskMiB=4096,
    VramReserveMiB=256, BlockTokens=32)
RANGES = {'Context': (256, 2147483647), 'Budget': (64, 2147483647),
    'Reserve': (32, 2147483647), 'HostMiB': (1, 1048576), 'Prefill': (1, 2147483647),
    'MtpDrafts': (0, 15), 'DraftTokens': (0, 15), 'NgramDrafts': (0, 63),
    'NgramMinMatch': (4, 64), 'Concurrency': (1, 8), 'RetainedSessions': (1, 16),
    'VisionTokens': (1, 16384), 'DiskMiB': (0, 1048576), 'VramReserveMiB': (256, 65536),
    'ReplayMaxTokens': (1, 65536)}


def capabilities(root=ROOT):
    path = Path(root) / 'scripts/launcher-capabilities.json'
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if (data.get('schema_version') != 1 or data.get('launch_contract_version') != 3
            or data.get('query_scoring_revision', 0) < 2
            or not isinstance(data.get('backends'), dict)
            or not data['backends'] or set(data['backends']) - set(SPECULATIVE_PROFILES) - {'schema_version'}):
        raise ValueError('Incompatible launcher capability manifest')
    return data


def scoring_settings(argv):
    """Scoring metadata for UI and CLI consumers of the same native argv."""
    def value(flag, default):
        return argv[argv.index(flag) + 1] if flag in argv else default
    channels = {}
    if '--kvmem-query-peak-percent' in argv:
        channels['query_peak_percent'] = int(value('--kvmem-query-peak-percent', None))
    if value('--kvmem-recall-strategy', 'legacy') == 'layerwise':
        result = {**channels, 'strategy': 'layerwise', 'current_layer_q': True, 'query_replay': False}
        if '--kvmem-layerwise-checkpoint-target' in argv:
            result['checkpoint_target'] = int(value('--kvmem-layerwise-checkpoint-target', None))
        for arg in argv:
            if arg == '--kvmem-layerwise-sample-thinking':
                result['sample_thinking'] = True
            elif arg == '--no-kvmem-layerwise-sample-thinking':
                result['sample_thinking'] = False
        if '--kvmem-layerwise-mtp-history' in argv:
            result['mtp_history'] = value('--kvmem-layerwise-mtp-history', None)
        for flag in INDEXER_FLAGS.values():
            if flag in argv:
                name = flag.removeprefix('--kvmem-layerwise-').replace('-', '_')
                raw = value(flag, None)
                result[name] = int(raw) if name == 'indexer_half_life' else raw
        for _, (flag, _) in LAYERWISE_RESOURCES.items():
            if flag in argv:
                result[flag.removeprefix('--kvmem-layerwise-').replace('-', '_').replace('_mib', '_bytes')] = int(value(flag, None)) << 20
        return result
    return {**channels, 'scorer': value('--kvmem-query-scorer', 'page-softmax'),
            'agg': value('--kvmem-score-agg', 'mean'), 'lrfu': '--kvmem-lrfu' in argv,
            'lambda': float(value('--kvmem-lrfu-lambda', .5)),
            'top_frac': float(value('--kvmem-lrfu-top-frac', .9)),
            'graph_alpha': float(value('--kvmem-graph-alpha', .2)),
            'query_max_tokens': int(value('--kvmem-query-max-tokens', 512)),
            'query_replay_max_tokens': int(value('--kvmem-query-replay-max-tokens', 2048))}


def _token_adjustments(requested, effective, block, sources=None):
    sources = sources or {}
    return [dict(parameter=k, requested=v, effective=effective[k],
                 reason='prefill alignment and Reserve limit' if k == 'Prefill' else f'alignment to {block} tokens')
            for k, v in requested.items()
            if effective[k] != v and not (k in ('SinkTokens', 'RecentTokens') and sources.get(k) == 'auto')]


def _effective_prefill(prefill, reserve, alignment):
    effective = min(prefill, reserve) // alignment * alignment
    if effective < alignment:
        raise ValueError(f'Prefill and Reserve must allow at least {alignment} prefill tokens')
    return effective


def token_settings(backend, values, block=32, supplied=None):
    """Resolve token invariants; all consumers use the resulting effective values."""
    block = 128 if backend == 'radiance' else 64 if backend == 'ninfer' else block
    if block not in ((128,) if backend == 'radiance' else (32, 64)):
        raise ValueError('BlockTokens must be 32 or 64')
    explicit = values if supplied is None else supplied
    requested = {
        'Budget': values['Budget'],
        'Reserve': values['Reserve'],
        'SinkTokens': explicit.get('SinkTokens'),
        'RecentTokens': explicit.get('RecentTokens'),
        'Prefill': values['Prefill'],
        'Context': values['Context'],
    }
    effective = dict(requested)
    is_layerwise = strategy(values) == 'layerwise'
    min_budget = 2 * block
    if is_layerwise:
        if backend == 'ninfer':
            for key in ('Budget', 'Reserve'):
                effective[key] = requested[key] // block * block
            if effective['Budget'] < min_budget or effective['Reserve'] < block:
                raise ValueError(f'Layerwise Budget must allow at least {min_budget} tokens and Reserve at least {block} tokens after alignment')
        elif requested['Budget'] < min_budget or requested['Budget'] % block or requested['Reserve'] < block or requested['Reserve'] % block:
            raise ValueError(f'Layerwise Budget (>= {min_budget}) and Reserve (>= {block}) require block alignment')
    else:
        for key, minimum in (('Budget', min_budget), ('Reserve', block)):
            value = requested[key] // block * block
            if value < minimum:
                raise ValueError(f'{key} must retain at least {minimum} tokens after alignment')
            effective[key] = value
    bands = resolve_keep_bands(effective['Budget'], block, requested['SinkTokens'], requested['RecentTokens'])
    effective['SinkTokens'] = bands['sink_tokens']
    effective['RecentTokens'] = bands['recent_tokens']
    sources = {'SinkTokens': bands['sink_source'], 'RecentTokens': bands['recent_source']}
    if effective['Budget'] + effective['Reserve'] > effective['Context']:
        raise ValueError('Budget + Reserve must fit Context after alignment')
    if is_layerwise:
        if backend == 'ninfer':
            effective['Prefill'] = _effective_prefill(requested['Prefill'] or 1024, effective['Reserve'], block)
        elif requested['Prefill'] <= 0:
            raise ValueError('Layerwise Prefill must be positive')
    else:
        if backend in ('ninfer', 'polystrata', 'radiance'):
            prefill = requested['Prefill'] or (1024 if backend == 'ninfer' else 0)
            alignment = 128 if backend == 'ninfer' else 1
            effective['Prefill'] = _effective_prefill(prefill, effective['Reserve'], alignment)
        if backend == 'radiance' and effective['Reserve'] <= effective['Prefill'] + block:
            raise ValueError('Radiance Reserve must exceed Prefill plus one 128-token block')
    return dict(requested=requested, effective=effective, sources=sources, block_tokens=block,
                adjustments=_token_adjustments(requested, effective, block, sources))


def scoring_args(p):
    if strategy(p) == 'layerwise':
        return recall_args(p)
    cosine = p.get('QueryScorer', 'page-softmax') == 'meanq-cosine'
    scorer = p.get('QueryScorer', 'page-softmax')
    aggregation = p.get('ScoreAggregation', 'max' if cosine else 'mean')
    alpha = p.get('GraphAlpha', 0 if cosine else 0.2)
    history = p.get('Lrfu', cosine)
    args = ['--kvmem-query-scorer', scorer, '--kvmem-score-agg', aggregation,
            '--kvmem-graph-alpha', format(alpha, '.15g')]
    if history:
        args += ['--kvmem-lrfu', '--kvmem-lrfu-lambda', format(p.get('LrfuLambda', .5), '.15g'),
                 '--kvmem-lrfu-top-frac', format(p.get('LrfuTopFraction', .9), '.15g')]
    else:
        args += ['--no-kvmem-lrfu']
    for key, flag in [('QueryMaxTokens', '--kvmem-query-max-tokens'),
                      ('QueryReplayMaxTokens', '--kvmem-query-replay-max-tokens')]:
        if key in p or p.get('Backend', 'ninfer') == 'ninfer':
            args += [flag, str(p.get(key, 0))]
    return recall_args(p) + args


def _existing_file(value, label, *, resolve=True):
    path = Path(value)
    if not value or not path.is_file():
        raise ValueError(f'Missing {label} file: {value}')
    return str(path.resolve() if resolve else path.absolute())


def _speculative(p, supplied):
    backend = p['Backend']
    if backend == 'ninfer':
        p.setdefault('CheckpointExtraRecomputeTokens', 0)
    p.setdefault('CacheMinTokens', 0)
    mode = p.get('SpeculativeMode') or ('mtp' if p['MtpDrafts'] else 'none')
    spec = SPECULATIVE_PROFILES[backend].get(mode)
    if spec is None:
        raise ValueError('Unsupported SpeculativeMode')
    count = p.get('DraftTokens', p['MtpDrafts'])
    if (strategy(p) == 'layerwise' and mode != 'none'
            and 'DraftTokens' not in supplied and 'MtpDrafts' not in supplied):
        raise ValueError('Layerwise speculative decoding requires an explicit draft width')
    if 'DraftTokens' not in supplied and mode != 'none' and not count:
        count = 7 if mode == 'dmtp' else (5 if mode == 'dflash2' else 4)
    adaptive = p.get('DraftPolicy', 'adaptive' if p['AdaptiveMtp'] else 'fixed') == 'adaptive'
    if mode == 'none':
        if count or adaptive or p['NgramDrafts'] or p.get('DraftModel') or p.get('DmtpDir'):
            raise ValueError('Disabled speculative decoding cannot have active draft options')
    else:
        if not 1 <= count <= spec['max_draft_tokens']:
            raise ValueError('Draft count exceeds this backend/algorithm capability')
        if adaptive and not spec['adaptive']:
            raise ValueError('Adaptive drafts are unavailable for this backend/algorithm')
        if p['NgramDrafts'] and not spec['ngram']:
            raise ValueError('Ngram drafts are unavailable for this backend/algorithm')
        if p['Concurrency'] > spec['max_concurrency'] or len(p['Gpu'].split(',')) > spec['max_devices']:
            raise ValueError('Speculative mode does not support this concurrency or GPU count')
        draft = p.get('DraftModel')
        if spec['draft_asset'] == 'embedded' and draft:
            raise ValueError('This backend uses the embedded draft component')
        if spec['draft_asset'] == 'required_gguf' and not draft:
            raise ValueError('DFlash2 requires DraftModel with a compatible GGUF')
    if p.get('DraftModel'):
        p['DraftModel'] = _existing_file(p['DraftModel'], 'DraftModel')
        if Path(p['DraftModel']).suffix.lower() != '.gguf':
            raise ValueError('DraftModel must be a GGUF file')
    p.update(SpeculativeMode=mode, MtpDrafts=count, AdaptiveMtp=adaptive)


def build_plan(data, root=ROOT, *, platform=None, reveal_secrets=False, worker_capabilities=None):
    """Resolve the existing structured UI contract on either supported platform.

    The standalone PowerShell CLI keeps its wider native escape hatch. This API
    deliberately shares the console's bounded WorkerArgs contract.
    """
    root = Path(root).resolve()
    platform = platform or ('windows' if os.name == 'nt' else 'linux')
    if platform not in ('windows', 'linux'):
        raise ValueError('Unsupported target platform')
    data = copy.deepcopy(data)
    params = data.get('parameters') if isinstance(data, dict) else None
    if isinstance(params, dict):
        for key in ('Worker', 'Model', 'DraftModel', 'DmtpDir', 'DraftVocabFile', 'ChatTemplateFile', 'Mmproj', 'Lora', 'DiskPath',
                    'Tokenizer', 'PolystrataSource', 'Python', 'VisionWorker', 'RadianceHome', 'RocmPath'):
            value = params.get(key)
            if isinstance(value, str) and value:
                if key == 'DraftVocabFile' and value == 'en-cjk':
                    continue
                if key == 'DmtpDir' and value.strip().lower() == 'auto':
                    params[key] = 'auto'
                    continue
                if platform == 'linux' and PureWindowsPath(value).drive:
                    raise ValueError(f'{key} requires a Linux path')
                if '\x00' in value or '\n' in value or '\r' in value:
                    raise ValueError(f'{key} contains an unsupported control character')
                if key == "Model" and params.get("Backend") == "polystrata":
                    # PolyStrata derives sibling GGUF names from the supplied path.
                    params[key] = str(root / value)
                elif key == "Python":
                    # Keep a virtualenv symlink instead of resolving it to the base interpreter.
                    params[key] = os.path.abspath(os.path.join(str(root), value))
                else:
                    params[key] = str((root / value).resolve())
    caps = capabilities(root)['backends']
    supplied = normalize(data, tuple(caps), path_root=root)['parameters']
    p = dict(LAUNCH_DEFAULTS, **supplied)
    backend = p['Backend']
    if backend == 'llamacpp' and 'Prefill' not in supplied:
        p['Prefill'] = 512
    if backend == 'radiance':
        from .radiance import build_radiance_plan
        plan = build_radiance_plan(supplied, root, platform, reveal_secrets, caps[backend])
        if worker_capabilities is not None:
            apply_worker_keep_compat(plan, worker_capabilities)
        return plan
    if backend == 'polystrata':
        from .polystrata import build_polystrata_plan
        plan = build_polystrata_plan(supplied, root, platform, reveal_secrets, caps[backend])
        if worker_capabilities is not None:
            apply_worker_keep_compat(plan, worker_capabilities)
        return plan
    for key, (low, high) in RANGES.items():
        if strategy(p) == 'layerwise' and key == 'Budget':
            low = 1  # The strategy-specific token check enforces native block alignment.
        if backend == 'ninfer' and key == 'Prefill':
            low = 0  # Native sentinel for automatic prefill.
        if key in p and not low <= p[key] <= high:
            raise ValueError(f'{key} must be in [{low}, {high}]')
    if p['VisionResidency'] not in ('resident', 'cpu', 'overlay', 'dynamic') or p['DeviceProfile'] not in ('off', 'auto'):
        raise ValueError('Unsupported VisionResidency or DeviceProfile')
    gpu_ids = p['Gpu'].split(',') if p['Gpu'] else []
    if not 1 <= len(gpu_ids) <= 8 or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError('Select 1..8 distinct GPU UUIDs, in stage order')
    suffix = '.exe' if platform == 'windows' else ''
    name = ('ninfer-kvmem-server' if backend == 'ninfer' else 'llama-kvmem-server') + suffix
    p['Worker'] = _existing_file(p['Worker'] or str(root / 'workers' / backend / name), 'Worker')
    p['Model'] = _existing_file(p['Model'], 'Model')
    if Path(p['Model']).suffix.lower() != caps[backend]['model_format']:
        raise ValueError(f'{backend} requires a {caps[backend]["model_format"]} model')
    if os.name != 'nt' and platform == 'linux' and not os.access(p['Worker'], os.X_OK):
        raise ValueError('Worker is not executable')
    activation_disk = strategy(p) == 'layerwise' and p.get('LayerwiseActivationDiskMiB', 0) > 0
    if activation_disk and 'DiskMiB' not in supplied:
        p['DiskMiB'] = 0
    if p.get('DiskPath') and not p['DiskMiB'] and not activation_disk:
        raise ValueError('Omit DiskPath when DiskMiB is 0')
    if ('DiskPath' in supplied or supplied.get('DiskMiB', 0) > 0 or activation_disk) and not p.get('DiskPath', '').strip():
        raise ValueError('SSD storage requires a nonempty DiskPath')
    if p.get('ChatTemplateFile'):
        p['ChatTemplateFile'] = _existing_file(p['ChatTemplateFile'], 'ChatTemplateFile')
    physical_prefill = p['Prefill']
    tokens = token_settings(backend, p, supplied=supplied)
    p.update(tokens['effective'])
    _speculative(p, supplied)
    if backend == 'ninfer':
        from model_health import glimmer_checks, glimmer_components
        components = glimmer_components(p['Model'])
        if components is not None:
            for _, _, message, _, _ in glimmer_checks(p, p['SpeculativeMode'], components):
                raise ValueError(message)
            p['KvType'] = 'bf16'
    p['KvType'] = p.get('KvType') or ('int8' if backend == 'ninfer' else 'q8_0')
    argv = [p['Worker']]
    is_sealkv = False

    def pair(flag, value):
        if value is not None:
            argv.extend((flag, str(value)))

    if backend == 'ninfer':
        layers = p.get('StageLayers', [])
        if layers and (len(gpu_ids) < 2 or len(layers) != len(gpu_ids)):
            raise ValueError('StageLayers requires one positive count per GPU and at least two GPUs')
        if p['KvType'] not in NINFER_KV:
            raise ValueError(f"Unsupported NInfer KV format {p['KvType']!r}. Choose one of {', '.join(NINFER_KV)}.")
        if p['FastPrefill'] and p['KvType'] not in ('int8', 'rk8v4', 'rk4v4', 'rk4v4-e8', 'rk2v4-e8'):
            raise ValueError('Fast prefill requires INT8 or supported rotated KV')
        if p['VisionResidency'] == 'cpu' and not p['Vision']:
            raise ValueError('CPU Vision requires Vision')
        if p['VisionResidency'] == 'overlay' and (not p['Vision'] or len(gpu_ids) != 1):
            raise ValueError('GPU Vision overlay requires Vision and a single GPU')
        if strategy(p) != 'layerwise' and p['Concurrency'] > 1:
            p['NgramDrafts'] = min(p['NgramDrafts'], 15)
        if p['NgramDrafts'] and (not p['MtpDrafts'] or (strategy(p) != 'layerwise' and
                max(p['MtpDrafts'], p['NgramDrafts']) + p['MtpDrafts'] > p['Reserve'])):
            raise ValueError('Ngram requires speculative decoding and enough Reserve')
        argv.append(p['Model'])
        for flag, key in [('--host', 'ListenHost'), ('--port', 'Port'), ('--max-context', 'Context'),
            ('--max-concurrency', 'Concurrency'), ('--prefill-chunk', 'Prefill'),
            ('--kvmem-budget', 'Budget'), ('--kvmem-gen-reserve', 'Reserve'), ('--kvmem-host-mib', 'HostMiB'),
            ('--kvmem-sessions', 'RetainedSessions'), ('--kv-dtype', 'KvType'), ('--device-profile', 'DeviceProfile')]:
            pair(flag, p[key])
        for flag, key in [('--kvmem-sink-tokens', 'SinkTokens'), ('--kvmem-recent-tokens', 'RecentTokens')]:
            if tokens['sources'][key] == 'explicit':
                pair(flag, p[key])
        if p['MaxTokens']:
            pair('--default-max-tokens', p['MaxTokens'])
        pair('--devices' if len(gpu_ids) > 1 else '--device', ','.join(str(i) for i in range(len(gpu_ids))))
        if layers:
            pair('--stage-layers', ','.join(map(str, layers)))
        if p.get('TensorParallel'):
            argv.extend(('--tensor-parallel', '--tensor-attention', 'heads'))
            if p.get('TensorSplit'):
                pair('--tensor-split', ','.join(format(x, '.17g') for x in p['TensorSplit']))
        if p['MtpDrafts']:
            for flag, key in [('--spec', 'SpeculativeMode'), ('--draft-tokens', 'MtpDrafts'),
                              ('--ngram-draft-tokens', 'NgramDrafts'), ('--ngram-min-match', 'NgramMinMatch')]:
                pair(flag, p[key])
        else:
            # SpeculativeMode=none must reach the worker. Without --spec it picks its own drafter
            # and, when no --spec is given, the legacy lookup-ngram default, which KVMem rejects.
            pair('--spec', 'none')
        if p['AdaptiveMtp']:
            argv.append('--adaptive-mtp')
        if p['FastPrefill']:
            argv.append('--fast-prefill-kernel')
        if p.get('EmbeddingPlacement') == 'ram':
            pair('--embedding-residency', 'host')
        if p['Vision']:
            argv.append('--vision')
            pair('--vision-residency', p['VisionResidency'])
            pair('--vision-max-merged', p['VisionTokens'])
            if p['VisionResidency'] == 'cpu':
                pair('--cpu-vision-idle-seconds', p['CpuVisionIdleSeconds'])
        if p['ThinkingBudget']:
            pair('--default-thinking-budget', p['ThinkingBudget'])
        if p.get('ReasoningEffort'):
            pair('--default-reasoning-effort', p['ReasoningEffort'])
        if 'PreserveThinking' in supplied:
            argv.append('--preserve-thinking' if p['PreserveThinking'] else '--no-preserve-thinking')
    else:
        forbidden = {'StageLayers', 'FastPrefill', 'NgramDrafts', 'NgramMinMatch', 'DeviceProfile', 'CpuVisionIdleSeconds'} & supplied.keys()
        if forbidden:
            raise ValueError('NInfer-only settings: ' + ', '.join(sorted(forbidden)))
        aliases = dict(fp16='f16', fp32='f32', q8='q8_0', q5='q5_0', q4='q4_0')
        k = p.get('KvTypeK') or p['KvType']
        v = p.get('KvTypeV') or p['KvType']
        k, v = aliases.get(k, k), aliases.get(v, v)
        quantized = {'q8_0', 'q5_0', 'q4_0'}
        sealkv_formats = {'sk4v4', 'sk4v2', 'sk2v2'}
        is_sealkv = k in sealkv_formats or v in sealkv_formats
        if is_sealkv:
            if k != v or k not in sealkv_formats:
                raise ValueError(f'SealKV requires identical K and V format (K={k}, V={v}). '
                                 'Choose sk4v4, sk4v2 or sk2v2 for both sides.')
        else:
            if k not in quantized | {'f16', 'f32'} or v not in quantized | {'f16', 'f32'}:
                raise ValueError(f'Unsupported llama.cpp K/V format K={k}, V={v}. '
                                 'Choose q8_0, q5_0 or q4_0 for both caches, f16/f32 for both, or SealKV (sk4v4/sk4v2/sk2v2).')
            if (k in quantized) != (v in quantized):
                raise ValueError(f'Cannot mix floating-point and quantized K/V in llama.cpp (K={k}, V={v}). '
                                 'Choose q8_0, q5_0 or q4_0 for both caches, or use f16 or f32 for both.')
        for flag, value in [('-m', p['Model']), ('--host', p['ListenHost']), ('--port', p['Port']),
                            ('-c', p['Context']), ('-n', p['MaxTokens'] or -1)]:
            pair(flag, value)
        if not is_sealkv:
            pair('--kvmem-budget', p['Budget'])
            pair('--kvmem-gen-reserve', p['Reserve'])
        pair('-b', p['Prefill'])
        pair('-ub', physical_prefill)
        if is_sealkv:
            pair('--sealkv', k)
        else:
            for flag, key in [('--kvmem-sink-tokens', 'SinkTokens'), ('--kvmem-recent-tokens', 'RecentTokens')]:
                if tokens['sources'][key] == 'explicit':
                    pair(flag, p[key])
            if {'KvTypeK', 'KvTypeV'} & supplied.keys():
                pair('--cache-type-k', k)
                pair('--cache-type-v', v)
            else:
                pair('--kv-dtype', p['KvType'])
            pair('--kvmem-host-mib', p['HostMiB'])
            pair('--kvmem-sessions', p['RetainedSessions'])
        if 'Concurrency' in supplied:
            pair('--parallel', p['Concurrency'])
        if 'ThinkingBudget' in supplied:
            pair('--reasoning-budget', p['ThinkingBudget'] or -1)
        if p.get('ReasoningEffort'):
            pair('--reasoning-effort', p['ReasoningEffort'])
        if 'PreserveThinking' in supplied:
            pair('--chat-template-kwargs', json.dumps({'preserve_thinking': p['PreserveThinking']}, separators=(',', ':')))
        if p.get('Lora'):
            adapter = _existing_file(p['Lora'], 'Lora')
            if Path(adapter).suffix.lower() != '.gguf':
                raise ValueError('Lora must be a GGUF file')
            pair('--lora', adapter)
            pair('--lora-scale', p.get('LoraScale', 1))
        if p['Vision']:
            model = Path(p['Model'])
            if not p.get('Mmproj'):
                exact = [path for path in (model.parent / (model.stem + '-mmproj.gguf'), model.parent / ('mmproj-' + model.stem + '.gguf'))
                         if path.resolve() != model.resolve() and path.is_file()]
                candidates = exact or [path for path in model.parent.glob('*mmproj*.gguf') if path.resolve() != model.resolve()]
                if len(candidates) != 1:
                    raise ValueError('Vision requires Mmproj: no unique adjacent projector was found')
                p['Mmproj'] = str(candidates[0])
            projector = _existing_file(p['Mmproj'], 'Mmproj')
            if Path(projector).suffix.lower() != '.gguf':
                raise ValueError('Mmproj must be a GGUF file')
            pair('--mmproj', projector)
            if p['VisionResidency'] == 'cpu':
                argv.append('--no-mmproj-offload')
            elif p['VisionResidency'] == 'dynamic':
                argv.append('--mmproj-dynamic')
            else:
                argv.append('--mmproj-offload')
            pair('--image-max-tokens', p['VisionTokens'])
    if p.get('ApiKey'):
        pair('--api-key', p['ApiKey'] if reveal_secrets else '<redacted>')
    for key, flag in [('ModelAlias', '--model-id' if backend == 'ninfer' else '--alias'),
                      ('ChatTemplateFile', '--chat-template' if backend == 'ninfer' else '--chat-template-file')]:
        if p.get(key):
            pair(flag, p[key])
    if p.get('LogLevel'):
        pair('--log-level' if backend == 'ninfer' else '--verbosity', p['LogLevel'] if backend == 'ninfer'
             else ('off', 'error', 'warning', 'info', 'trace', 'debug').index(p['LogLevel']))
    if p['ThinkingMode'] == 'off':
        argv.append('--no-thinking' if backend == 'ninfer' else '--no-think')
    if p['ThinkingMode'] == 'on':
        argv.append('--thinking' if backend == 'ninfer' else '--enable-thinking')
    if is_sealkv:
        argv.append('--no-kvmem')
        if backend == 'llamacpp' and p['MtpDrafts']:
            pair('--spec-type', 'draft-mtp' if p['SpeculativeMode'] == 'mtp' else 'draft-dflash')
            pair('--spec-draft-n-max', p['MtpDrafts'])
            if p.get('DraftModel'):
                pair('--spec-draft-model', p['DraftModel'])
    else:
        argv.append('--kvmem')
        if p['CacheMinTokens']:
            pair('--kvmem-cache-min-tokens', p['CacheMinTokens'])
        if backend == 'llamacpp':
            pair('--kvmem-block-tokens', tokens['block_tokens'])
            if p['MtpDrafts']:
                pair('--spec-type', 'draft-mtp' if p['SpeculativeMode'] == 'mtp' else 'draft-dflash')
                pair('--spec-draft-n-max', p['MtpDrafts'])
                if p.get('DraftModel'):
                    pair('--spec-draft-model', p['DraftModel'])
        if p.get('DiskPath'):
            pair('--kvmem-disk-path', p['DiskPath'])
            pair('--kvmem-disk-mib', p['DiskMiB'])
        argv += scoring_args(supplied)
        if backend == 'llamacpp' and strategy(p) == 'layerwise' and p['SpeculativeMode'] == 'mtp':
            pair('--kvmem-mtp-state', 'replay')
    llama_gpu_backend = None
    llama_monitor_devices = []
    llama_rocm_root = None
    if backend == 'llamacpp':
        rocm_subdir, rocm_lib = ('bin', 'amdhip64_7.dll') if platform == 'windows' else ('lib', 'libamdhip64.so')
        hip_plugin = 'ggml-hip.dll' if platform == 'windows' else 'libggml-hip.so'
        cuda_plugin = 'ggml-cuda.dll' if platform == 'windows' else 'libggml-cuda.so'
        worker_dir = Path(p['Worker']).resolve().parent
        rocm_candidates = [worker_dir / 'rocm']
        cuda_dirs = [worker_dir]
        if worker_dir.name.lower() == 'llamacpp' and worker_dir.parent.name.lower() == 'workers':
            pkg = worker_dir.parent.parent
            rocm_candidates.extend((pkg / 'runtime' / 'rocm', pkg / 'workers' / 'polystrata' / 'rocm'))
            cuda_dirs.append(pkg / 'runtime' / 'cuda')
        try:
            if worker_dir.is_relative_to(root):
                rocm_candidates.extend((root / 'runtime' / 'rocm', root / 'workers' / 'polystrata' / 'rocm'))
                cuda_dirs.append(root / 'runtime' / 'cuda')
        except ValueError:
            pass
        from .worker import pe_gpu_backend
        pe_backend = pe_gpu_backend(p['Worker']) if platform == 'windows' else None
        worker_has_hip = (
            pe_backend == 'hip'
            or (worker_dir / 'rocm' / rocm_subdir / rocm_lib).is_file()
            or (worker_dir / rocm_lib).is_file()
            or (worker_dir / hip_plugin).is_file()
        )
        worker_has_cuda = (
            pe_backend == 'cuda'
            or (any(any(d.glob('cublas64_*.dll')) for d in cuda_dirs if d.is_dir()) if platform == 'windows' else False)
            or (worker_dir / cuda_plugin).is_file()
        )
        pkg_rocm = next((c.resolve() for c in rocm_candidates if (c / rocm_subdir / rocm_lib).is_file()), None)
        worker_is_hip = worker_has_hip or (pkg_rocm is not None and not worker_has_cuda)
        worker_is_cuda = worker_has_cuda and not worker_is_hip
        single_gpu = gpu_ids[0] if len(gpu_ids) == 1 else ''
        gpu_is_hip_uuid = bool(re.fullmatch(r'GPU-[0-9a-fA-F]{32}' if platform == 'windows' else r'GPU-[0-9a-fA-F]{16}', single_gpu))
        gpu_is_ordinal = bool(re.fullmatch(r'[0-9]{1,10}', single_gpu))
        if worker_is_hip and not (gpu_is_hip_uuid or gpu_is_ordinal):
            raise ValueError('This llama.cpp worker is an AMD HIP build; select an AMD GPU.')
        if worker_is_cuda and (gpu_is_hip_uuid or gpu_is_ordinal or bool(p.get('RocmPath'))):
            raise ValueError('This llama.cpp worker is an NVIDIA CUDA build; select an NVIDIA GPU.')
        use_hip = worker_is_hip or bool(p.get('RocmPath')) or gpu_is_hip_uuid or gpu_is_ordinal
        if use_hip:
            if is_sealkv:
                raise ValueError('llama.cpp SealKV requires CUDA SM80+ and is unavailable on AMD HIP.')
            if len(gpu_ids) != 1:
                raise ValueError('llama.cpp AMD HIP currently supports a single GPU.')
            llama_gpu_backend = 'hip'
            if p.get('RocmPath'):
                explicit_rocm = Path(p['RocmPath']).resolve()
                if not (explicit_rocm / rocm_subdir / rocm_lib).is_file():
                    raise ValueError(f'Missing ROCm runtime: {explicit_rocm / rocm_subdir / rocm_lib}')
                llama_rocm_root = explicit_rocm
            elif pkg_rocm is not None:
                llama_rocm_root = pkg_rocm
            else:
                for env_key in ('ROCM_PATH', 'HIP_PATH'):
                    env_val = os.environ.get(env_key)
                    if env_val and (Path(env_val) / rocm_subdir / rocm_lib).is_file():
                        llama_rocm_root = Path(env_val).resolve()
                        break
            if gpu_is_ordinal:
                hip_ord = single_gpu
            elif platform == 'linux' and gpu_is_hip_uuid:
                from .polystrata import hip_ordinal
                hip_ord = str(hip_ordinal(single_gpu))
            elif platform == 'windows' and gpu_is_hip_uuid:
                from console_hardware import windows_hip_inventory
                hip_dll = (llama_rocm_root / 'bin' / 'amdhip64_7.dll') if llama_rocm_root else (
                    (worker_dir / 'amdhip64_7.dll') if (worker_dir / 'amdhip64_7.dll').is_file() else None
                )
                if hip_dll is None:
                    raise ValueError('Windows HIP runtime (amdhip64_7.dll) not found; configure RocmPath or use an AMD KVMem package.')
                devices = windows_hip_inventory(str(llama_rocm_root) if llama_rocm_root else str(hip_dll))
                matches = [d for d in devices if str(d.get('uuid', '')).lower() == single_gpu.lower()]
                if len(matches) != 1:
                    raise ValueError(f'Windows HIP device {single_gpu} is missing or ambiguous; refresh GPU selection')
                matched = matches[0]
                hip_ord = str(matched['ordinal'])
                record = dict(rank=0, hip_ordinal=int(matched['ordinal']), uuid=str(matched['uuid']), name=str(matched.get('name', '')))
                if matched.get('pci_bus_id'):
                    record['pci_bus_id'] = str(matched['pci_bus_id'])
                llama_monitor_devices = [record]
            else:
                raise ValueError('llama.cpp HIP requires an AMD GPU UUID or non-negative device ordinal')
            if not any(a in ('--device', '-dev') or a.startswith(('--device=', '-dev=')) for a in p.get('WorkerArgs', [])):
                pair('--device', 'ROCm0')
            environment = {'HIP_VISIBLE_DEVICES': hip_ord}
            if platform == 'linux':
                environment['ROCR_VISIBLE_DEVICES'] = hip_ord
            if llama_rocm_root is not None:
                environment['ROCM_PATH'] = str(llama_rocm_root)
                environment['HIP_PATH'] = str(llama_rocm_root)
                if platform == 'windows':
                    current_path = os.environ.get('PATH', '')
                    environment['PATH'] = str(llama_rocm_root / 'bin') + (';' + current_path if current_path else '')
        else:
            llama_gpu_backend = 'cuda'
            environment = {'CUDA_VISIBLE_DEVICES': p['Gpu'], 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
    else:
        environment = {'CUDA_VISIBLE_DEVICES': p['Gpu'], 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
    argv += p.get('WorkerArgs', [])
    if backend == 'ninfer':
        # Explicit zero keeps an inherited environment from enabling an unsaved policy.
        environment['KVMEM_CHECKPOINT_EXTRA_RECOMPUTE_TOKENS'] = str(p['CheckpointExtraRecomputeTokens'])
        if p['CheckpointExtraRecomputeTokens'] and os.environ.get('KVMEM_CHECKPOINT_MIN_GAP', '0').strip() not in ('', '0'):
            raise ValueError('CheckpointExtraRecomputeTokens requires KVMEM_CHECKPOINT_MIN_GAP=0')
    if platform == 'linux':
        libraries = [Path(p['Worker']).parent, root / 'lib']
        if llama_rocm_root is not None and (llama_rocm_root / 'lib').is_dir():
            libraries.insert(0, llama_rocm_root / 'lib')
        environment['LD_LIBRARY_PATH'] = ':'.join(dict.fromkeys(str(x) for x in libraries if x.is_dir()))
    safe_supplied, safe_effective = copy.deepcopy(supplied), copy.deepcopy(p)
    for safe in (safe_supplied, safe_effective):
        safe.pop('ApiKey', None)
    plan = dict(schema_version=1, launch_contract_version=3, target_platform=platform,
                backend=backend, argv=argv, cwd=str(root), environment=environment,
                token_settings=tokens, requested_parameters=safe_supplied, effective_parameters=safe_effective,
                api_key_configured=bool(p.get('ApiKey')), capabilities=copy.deepcopy(caps[backend]),
                resolved_scoring=scoring_settings(argv),
                warnings='\n'.join(f"KVMEM_CONFIG {x['parameter']}: {x['requested']} -> {x['effective']} ({x['reason']})"
                                   for x in tokens['adjustments']))
    if llama_gpu_backend is not None:
        plan['gpu_backend'] = llama_gpu_backend
    if llama_monitor_devices:
        plan['monitor_devices'] = llama_monitor_devices
    if worker_capabilities is not None:
        apply_worker_keep_compat(plan, worker_capabilities)
    return plan
