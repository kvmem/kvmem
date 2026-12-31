#!/usr/bin/env python3
"""Launch the pinned PolyStrata frontend with a separately built KVMem worker."""
from __future__ import annotations

import argparse
import importlib.util
import threading
import json
import math
import os
import re
import struct
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from launcher.keep_bands import resolve_keep_bands, worker_supports_unified_keep
from launcher.recall import query_peak_percent, SEALKV_FORMATS, LAYERWISE_RESOURCES, recall_args, require_recall_features, validate_recall
from launcher.worker import probe_worker
from launcher.working_set_pins import add_pin_args, pin_config_from_args


def ple_direct_env(extra_args, *, environ=None):
    """Default STRATA_POLY_AUTO_PLE_DIRECT=1 so Windows Qwen4 preserves host RAM when tight.

    Explicit CLI flags (--ple-mmap / --ple-direct) override environment variables (last flag
    wins), matching strata-poly's argument parser. Explicit STRATA_POLY_AUTO_PLE_DIRECT or
    STRATA_PLE_DIRECT environment values are preserved without overriding them.
    """
    env_map = os.environ if environ is None else environ
    ple_flags = [arg for arg in extra_args if arg in ("--ple-mmap", "--ple-direct")]
    if ple_flags:
        return {"STRATA_POLY_AUTO_PLE_DIRECT": "0"} if ple_flags[-1] == "--ple-mmap" else {}
    if "STRATA_POLY_AUTO_PLE_DIRECT" in env_map:
        return {"STRATA_POLY_AUTO_PLE_DIRECT": env_map["STRATA_POLY_AUTO_PLE_DIRECT"]}
    if env_map.get("STRATA_PLE_DIRECT"):
        return {"STRATA_POLY_AUTO_PLE_DIRECT": "0"}
    return {"STRATA_POLY_AUTO_PLE_DIRECT": "1"}


def batch_optimization_env(args, model_arch, *, windows):
    """Resolve worker-only defaults once per launch, after GGUF and draft selection."""
    overrides = {key: os.environ[key] for key in (
        "KVMEM_ASYNC_CAPTURE", "KVMEM_POLY_DIRECT_SLOTS", "KVMEM_POLY_COMPACT_STEP",
        "KVMEM_POLY_RETAIN_VIEW", "KVMEM_POLY_QWEN4_FAST_BATCH",
    ) if key in os.environ}
    if (args.concurrency < 2 or model_arch != "qwen4exp" or args.backend != "cuda"
            or args.kv_type != "q8_0" or args.disk_mib or args.recall_strategy != "legacy"
            or args.draft_model or overrides.get("KVMEM_ASYNC_CAPTURE", "1") != "1"):
        return overrides

    defaults = {"KVMEM_ASYNC_CAPTURE": "1"}
    if windows:
        defaults["KVMEM_POLY_QWEN4_FAST_BATCH"] = "1"
    # With single-writer MTP configured, only the Windows fast batch path can
    # replay ordinary multi-slot steps after compaction.
    if not args.mtp_drafts or (windows and overrides.get("KVMEM_POLY_QWEN4_FAST_BATCH", "1") == "1"):
        defaults["KVMEM_POLY_COMPACT_STEP"] = "1"
    if args.history_reuse and args.retained_sessions > 1:
        # Retained checkpoints can use direct state staging even with MTP.
        # Native code checks exact KV identity before reusing a resident view.
        defaults["KVMEM_POLY_RETAIN_VIEW"] = "1"
        if not args.mtp_drafts:
            defaults["KVMEM_POLY_DIRECT_SLOTS"] = "1"
    return {**defaults, **overrides}


_READER_ROOM_CACHE = {}


def _load_reader_room(source: Path | None = None):
    """Load PolyStrata's header-only GGUF VRAM estimator without requiring PYTHONPATH setup."""
    cache_key = str(source) if source is not None else ""
    if cache_key in _READER_ROOM_CACHE:
        return _READER_ROOM_CACHE[cache_key]
    repo_root = Path(__file__).resolve().parents[2]
    candidates = []
    if source is not None:
        src = Path(source)
        candidates.append(src / "strata_control" / "reader_room.py")
        candidates.append(src / "terminal" / "strata_control" / "reader_room.py")
    candidates.append(repo_root / "backends" / "polystrata" / "terminal" / "strata_control" / "reader_room.py")
    candidates.append(repo_root / "backends" / "polystrata" / "strata_control" / "reader_room.py")
    mod = None
    for path in candidates:
        if not os.path.isfile(str(path)):
            continue
        mod_name = "_kvmem_polystrata_reader_room"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, str(path))
            if spec is not None and spec.loader is not None:
                loaded = importlib.util.module_from_spec(spec)
                # Register in sys.modules before exec_module so @dataclass with
                # `from __future__ import annotations` resolves cls.__module__ cleanly.
                sys.modules[mod_name] = loaded
                try:
                    spec.loader.exec_module(loaded)
                except Exception:
                    sys.modules.pop(mod_name, None)
                    raise
                if hasattr(loaded, "estimate_mmproj_vram_mib"):
                    mod = loaded
                    break
        except Exception:
            continue
    _READER_ROOM_CACHE[cache_key] = mod
    return mod


def default_vision_elastic_mib(mmproj: Path, vision_tokens: int, *, source: Path | None = None) -> int:
    """Compute a safe default elastic VRAM reservation (MiB) for GPU on-demand vision.

    Layer 1 parses the mmproj GGUF v2/v3 header (<2 ms, zero weight I/O) to compute exact
    VitGpu weight + work-buffer bytes plus CUDA context and margin (64 MiB aligned). When
    the file is missing, unreadable, or not a recognized vision GGUF, falls back cleanly
    to PolyStrata's linear token curve alongside file size + 640 MiB.
    """
    rr = _load_reader_room(source)
    if rr is not None:
        try:
            est = rr.estimate_mmproj_vram_mib(mmproj, vision_tokens)
            if isinstance(est, int) and est > 0:
                return est
        except Exception:
            pass
    limit = 16384 if vision_tokens <= 0 else min(max(vision_tokens, 1024), 16384)
    tokens_need = 1536.0 + (limit - 1024) * (3674.0 - 1536.0) / (16384.0 - 1024.0)
    try:
        mmproj_mib = mmproj.stat().st_size / (1024.0 * 1024.0)
    except OSError:
        mmproj_mib = 0.0
    size_need = mmproj_mib + 640.0
    raw = math.ceil(max(1536.0, tokens_need, size_need))
    return ((raw + 63) // 64) * 64


def normalize_tokens(args, parser):
    block = args.kvmem_block_tokens
    changes = []
    min_budget = 2 * block
    if args.recall_strategy == 'layerwise':
        for key, minimum in (('budget', min_budget), ('reserve', block)):
            value = getattr(args, key)
            if type(value) is not int or value < minimum or value > 2147483647 or value % block:
                parser.error(f'Layerwise {key} requires an exact native block-aligned value >= {minimum}')
    else:
        for key, label, minimum in (('budget', 'Budget', min_budget), ('reserve', 'Reserve', block)):
            requested = getattr(args, key)
            if not minimum <= requested <= 2147483647:
                parser.error(f'{label} must be between {minimum} and 2147483647')
            effective = requested // block * block
            if effective < minimum:
                parser.error(f'{label} must retain at least {minimum} tokens after alignment')
            setattr(args, key, effective)
            if effective != requested:
                changes.append(dict(parameter=label, requested=requested, effective=effective,
                                    reason=f'alignment to {block} tokens'))
    for key, label in (('sink', 'SinkTokens'), ('recent', 'RecentTokens')):
        value = getattr(args, key)
        if value is not None and (type(value) is not int or not 0 <= value <= 2147483647):
            parser.error(f'{label} must be between 0 and 2147483647')
    try:
        bands = resolve_keep_bands(args.budget, block, args.sink, args.recent)
    except ValueError as error:
        parser.error(str(error))
    for key, label, tok_key, src_key in (
        ('sink', 'SinkTokens', 'sink_tokens', 'sink_source'),
        ('recent', 'RecentTokens', 'recent_tokens', 'recent_source'),
    ):
        requested = getattr(args, key)
        effective = bands[tok_key]
        if bands[src_key] == 'explicit' and effective != requested:
            changes.append(dict(parameter=label, requested=requested, effective=effective,
                                reason=f'alignment to {block} tokens'))
        setattr(args, key, effective)
    args.sink_source = bands['sink_source']
    args.recent_source = bands['recent_source']
    if not 1 <= args.prefill <= 2147483647:
        parser.error('Prefill must be positive and <= 2147483647')
    if args.recall_strategy != 'layerwise' and args.prefill > args.reserve:
        changes.append(dict(parameter='Prefill', requested=args.prefill, effective=args.reserve,
                            reason='Reserve limit'))
        args.prefill = args.reserve
    for change in changes:
        print(f"KVMEM_CONFIG {change['parameter']}: {change['requested']} -> {change['effective']} tokens ({change['reason']})", file=sys.stderr)
    return changes


def draft_vocab_path(value, source, metadata):
    """Resolve the shipped Qwen4 vocabulary or validate a user-supplied int32 ID list."""
    path = source / "data" / "draft_vocab.bin" if value == "en-cjk" else Path(value).resolve()
    tokens = metadata.get("tokenizer.ggml.tokens")
    count = tokens.get("count") if isinstance(tokens, dict) else None
    # Some header-only inspections omit the tokenizer. The worker rechecks its actual n_vocab.
    limit = count if type(count) is int and count > 0 else 1 << 20
    try:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if not size or size % 4 or size // 4 > limit:
                raise ValueError("draft vocabulary must contain a nonempty list of int32 token IDs within the vocabulary size")
            data = stream.read(size)
    except OSError as exc:
        raise ValueError(f"cannot open draft vocabulary {path}: {exc}") from exc
    if len(data) != size:
        raise ValueError("draft vocabulary changed during inspection")
    seen = set()
    for (token,) in struct.iter_unpack("<i", data):
        if not 0 <= token < limit or token in seen:
            raise ValueError(f"duplicate or out-of-range draft token ID {token}")
        seen.add(token)
    return path


def _worker_supports_query_peak_percent(worker_path):
    """Return False only when a runnable strata-poly binary prints --help without --kvmem-query-peak-percent."""
    env = dict(os.environ)
    worker_dir = Path(worker_path).parent
    subdir = 'bin' if os.name == 'nt' else 'lib'
    rocm_dirs = [worker_dir / 'rocm' / subdir, worker_dir.parent.parent / 'runtime' / 'rocm' / subdir]
    if env.get('ROCM_PATH'):
        rocm_dirs.insert(0, Path(env['ROCM_PATH']) / subdir)
    prepend = [str(p) for p in rocm_dirs if p.is_dir()]
    if prepend:
        path_key = 'PATH' if os.name == 'nt' else 'LD_LIBRARY_PATH'
        existing = env.get(path_key, '')
        env[path_key] = os.pathsep.join(prepend + ([existing] if existing else []))
    try:
        run = subprocess.run(
            [str(worker_path), '--help'],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=10, env=env,
            **({'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}),
        )
    except (OSError, subprocess.SubprocessError):
        return True
    text = (run.stdout or '') + '\n' + (run.stderr or '')
    if not text.strip() or ('--kvmem-' not in text and '--model' not in text):
        return True
    return '--kvmem-query-peak-percent' in text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "worker", "model"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="explicit same-model export; omitted: export this GGUF to the local model-specific cache")
    parser.add_argument("--backend", choices=("cuda", "hip"), default="cuda")
    parser.add_argument("--gpu", required=True, help="CUDA GPU UUID, or HIP device ordinal with --backend hip")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--model-alias", default=None)
    parser.add_argument("--chat-template-file", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18200)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--budget", type=int, default=32768)
    parser.add_argument("--kvmem-block-tokens", type=int, choices=(32, 64), default=None,
                        help="KVMem block size in tokens; fixed for this worker (default: 32)")
    parser.add_argument("--reserve", type=int, default=2048)
    parser.add_argument("--host-mib", type=int)
    parser.add_argument("--disk-path", type=Path)
    parser.add_argument("--disk-mib", type=int, default=0)
    parser.add_argument("--verify-transfers", action="store_true", help="verify restored native KV and recurrent state bytes")
    parser.add_argument("--prefill", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--thinking-mode", choices=("default", "on", "off"), default="default")
    parser.add_argument("--thinking-budget", type=int)
    parser.add_argument(
        "--answer-room",
        action=argparse.BooleanOptionalAction,
        help="Reserve space for an answer when thinking (default automatic)",
    )
    parser.add_argument(
        "--answer-reserve-tokens",
        type=int,
        help="Fixed space for closing reasoning and answering (0 disables the reserve)",
    )
    parser.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--preserve-thinking", action=argparse.BooleanOptionalAction,
                        help="Replay assistant reasoning in subsequent prompts (default off for Qwen4, on otherwise)")
    parser.add_argument("--sample-thinking", action=argparse.BooleanOptionalAction, default=True,
                        help="sample attention feedback inside <think> for decode pressure eviction")
    parser.add_argument("--reasoning-close-retry", action=argparse.BooleanOptionalAction, default=True,
                        help="close thinking once and continue when a reply stops inside <think> with no answer")
    parser.add_argument("--vram-reserve-mib", type=int, default=256)
    def keep_tokens_arg(raw):
        text = str(raw).strip().lower()
        if text == "auto":
            return 0
        try:
            return int(text, 10)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"invalid keep token count: {raw}") from error

    parser.add_argument("--sink", type=keep_tokens_arg)
    parser.add_argument("--recent", type=keep_tokens_arg)
    parser.add_argument("--recall-strategy", choices=("legacy", "layerwise"), default=None)
    add_pin_args(parser)
    parser.add_argument("--layerwise-query-scorer", choices=("mean_k", "qsa_indexer"))
    parser.add_argument("--layerwise-prefill-scorer", choices=("attention", "indexer_raw"))
    parser.add_argument("--layerwise-indexer-half-life", type=int,
                        help="use a decayed mean per visible indexer_raw sample (half-life in tokens, default 0 keeps the raw sum)")
    parser.add_argument("--layerwise-sample-thinking", action=argparse.BooleanOptionalAction, default=None,
                        help="include accepted thinking tokens in Layerwise output attention sampling")
    parser.add_argument("--layerwise-mtp-history", choices=("upstream-global", "first-layer"))
    parser.add_argument("--draft-method", choices=("none", "mtp", "dmtp", "dflash2", "guess"))
    for key, (flag, default) in LAYERWISE_RESOURCES.items():
        parser.add_argument(flag.replace('--kvmem-', '--'), type=int)
    parser.add_argument("--query-peak-percent", type=int,
                        help="Peak share of free Query pages, 0 native, 100 peak, default 50 on supported scorers")
    parser.add_argument("--score-agg", choices=("mean", "max"), default=None)
    parser.add_argument("--query-scorer", choices=("page-softmax","meanq-cosine"), default="page-softmax")
    parser.add_argument("--graph-alpha", type=float)
    parser.add_argument("--query-max-tokens", type=int, default=512)
    parser.add_argument("--replay-max-tokens", type=int, default=2048)
    parser.add_argument("--legacy-tool-replay", nargs="?", type=int, const=96, metavar="N",
                        help="Replay up to N tool tail tokens after Legacy refresh (default 96, 0 disables)")
    parser.add_argument("--kv-type", choices=("f16","q8_0","int8","int8k","fp8","nvfp4","q4_0",*SEALKV_FORMATS), default="f16")
    parser.add_argument("--lrfu", action="store_true")
    parser.add_argument("--no-lrfu", action="store_true")
    parser.add_argument("--history-reuse", action=argparse.BooleanOptionalAction, default=True, help="reuse identical managed conversation prefixes")
    parser.add_argument("--retained-sessions", type=int, default=None, help="1..16 retained histories including the GPU owner; N>1 requires reuse")
    parser.add_argument("--cache-min-tokens", type=int, default=0, help="Minimum complete restorable history to retain; 0 disables filtering")
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=1,
                        help="1..8 active requests in one GPU worker; each slot owns B+R KV")
    parser.add_argument("--batch-mtp", action="store_true",
                        help="verify one embedded Qwen4 MTP prediction per active slot (CUDA, Q8_0 or NVFP4, concurrency 2..8)")
    parser.add_argument("--batch-mtp-cap", type=int, choices=range(9),
                        help="maximum slots drafting per batch step, 0 for automatic (requires --batch-mtp)")
    parser.add_argument("--draft-vocab-file", metavar="PATH|en-cjk",
                        help="Qwen4 draft token IDs, little-endian int32 file or the bundled en-cjk list")
    parser.add_argument("--draft-model", type=Path,
                        help="Qwen4 DFlash2 .safetensors with adjacent config.json, matching external MTP GGUF, Inkling dSpark or Gemma 4 assistant GGUF")
    parser.add_argument("--dmtp-dir", type=str, default=None,
                        help="Qwen4 DMTP safetensors directory (config.json + model.safetensors), or 'auto' for adjacent discovery with MTP-3 fallback")
    parser.add_argument("--dmtp-weights", choices=("auto", "nvfp4", "q8", "bf16"), default="auto",
                        help="DMTP weight format (default: auto = nvfp4 on sm_120+, q8 on sm_80/86/89 & HIP)")
    parser.add_argument("--dmtp-full-window", type=str, default=None,
                        help="DMTP layer-4 full-attention window cap: auto or non-negative integer")
    parser.add_argument("--draft-screen", action="store_true",
                        help="enable shared 2-bit shortlist draft LM head screening (+160 MiB VRAM)")
    parser.add_argument("--leviathan", action="store_true",
                        help="enable exact Leviathan rejection sampling for non-greedy speculative decode")
    parser.add_argument("--mtp-drafts", type=int, choices=range(8), default=None,
                        help="opt-in speculative draft tokens (1..3 for MTP, 1..7 for Qwen4 DMTP or DFlash2); DFlash2 takes a .safetensors --draft-model")
    parser.add_argument("--vision-worker", type=Path, help="strata-vision executable; requires --mmproj")
    parser.add_argument("--mmproj", type=Path, help="matching multimodal projection GGUF; requires --vision-worker")
    parser.add_argument("--vision-device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--vision-elastic", action="store_true",
                        help="on-demand GPU vision encoder with idle unload and expert-cache VRAM handoff (CUDA only)")
    parser.add_argument("--vision-idle-s", type=float, default=None,
                        help="idle seconds before unloading an elastic vision encoder (default: 120)")
    parser.add_argument("--vision-elastic-mib", type=int, default=None,
                        help="VRAM MiB kept free by expert cache before spawning elastic GPU vision encoder")
    parser.add_argument("--vision-tokens", type=int, default=1024,
                        help="maximum merged image tokens per image")
    parser.add_argument("--vision-threads", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    parser.add_argument("--lrfu-lambda", type=float, default=0.5)
    parser.add_argument("--lrfu-top-frac", type=float, default=0.9)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    seal = args.kv_type in SEALKV_FORMATS
    if args.kvmem_block_tokens is None:
        args.kvmem_block_tokens = 64 if seal else 32
    if args.recall_strategy is None:
        args.recall_strategy = 'layerwise' if seal else 'legacy'
    if seal:
        if args.recall_strategy != 'layerwise':
            parser.error(f'SealKV requires --recall-strategy layerwise for {args.kv_type}. '
                         'For Qwen4 Legacy use --kv-type q8_0 or f16.')
        args.layerwise_query_scorer = args.layerwise_query_scorer or 'qsa_indexer'
        args.layerwise_prefill_scorer = args.layerwise_prefill_scorer or 'indexer_raw'
        if (args.backend != 'cuda' or args.dmtp_dir or args.batch_mtp or args.draft_vocab_file
                or args.disk_mib or args.disk_path or os.environ.get('STRATA_POLY_DMTP_DIR')):
            parser.error('SealKV requires CUDA SM80+, RAM history and no speculative decoding')
    if args.legacy_tool_replay is not None:
        if args.recall_strategy != "legacy":
            parser.error("--legacy-tool-replay requires --recall-strategy legacy")
        if not 0 <= args.legacy_tool_replay <= 2048:
            parser.error("--legacy-tool-replay must be in 0..2048")
        if args.legacy_tool_replay and not args.history_reuse:
            parser.error("--legacy-tool-replay requires --history-reuse")
    try:
        pins = pin_config_from_args(args, args.kvmem_block_tokens)
    except ValueError as error:
        parser.error(str(error))
    if pins.enabled and args.recall_strategy != "layerwise":
        parser.error("working-set pins require --recall-strategy layerwise")
    if args.host_mib is None:
        args.host_mib = 16384 if args.recall_strategy == 'layerwise' else 12288
    dflash2 = args.draft_method == 'dflash2'
    if dflash2:
        if (args.backend != 'cuda' or args.concurrency > 8 or args.kv_type != 'q8_0'
                or args.recall_strategy != 'legacy' or args.dmtp_dir or os.environ.get('STRATA_POLY_DMTP_DIR')
                or args.batch_mtp or args.draft_vocab_file or args.vision_worker):
            parser.error('DFlash2 requires CUDA, 1..8 slots, legacy Q8_0 KV, text-only, no DMTP or batch MTP')
        if args.mtp_drafts is None:
            args.mtp_drafts = 5
        if not args.mtp_drafts or not args.draft_model:
            parser.error('DFlash2 requires a .safetensors --draft-model and 1..7 draft tokens')
        if args.concurrency > 1:
            if os.environ.get('KVMEM_POLY_DF2_SCHEDULE', 'adaptive') not in ('fixed','upstream','adaptive'):
                parser.error('KVMEM_POLY_DF2_SCHEDULE requires fixed, upstream or adaptive')
            if os.environ.get('KVMEM_POLY_DF2_GRAPH', '1') not in ('0','1'):
                parser.error('KVMEM_POLY_DF2_GRAPH requires 0 or 1')
            if os.environ.get('KVMEM_POLY_DF2_BUSY_PROBE', '0') not in ('0','1'):
                parser.error('KVMEM_POLY_DF2_BUSY_PROBE requires 0 or 1')
            if args.prefill < args.concurrency * (1 + args.mtp_drafts):
                parser.error('DFlash2 batch requires prefill >= concurrency * (1 + drafts)')
            if os.environ.get('STRATA_POLY_BATCH_DF2') == '0' or os.environ.get('STRATA_POLY_MULTI_SEG_ATTN') == '0':
                parser.error('Batched DFlash2 requires native batched drafting and segmented attention')
    dmtp_raw = (args.dmtp_dir or '').strip()
    dmtp_auto = dmtp_raw.lower() == 'auto'
    resolved_dmtp_dir = None
    if dmtp_raw:
        if dmtp_auto:
            import model_health
            if args.concurrency == 1:
                resolved_dmtp_dir = model_health.find_adjacent_polystrata_dmtp_dir(args.model)
            if resolved_dmtp_dir is None:
                print(
                    "KVMEM_DMTP fallback=mtp reason=no_local_dmtp_dir hint=Piggy12/Qwen4-35B-A3B-dmtp",
                    file=sys.stderr,
                )
        else:
            candidate = Path(dmtp_raw).resolve()
            if not candidate.is_dir() or not (candidate / 'config.json').is_file():
                parser.error('--dmtp-dir requires an existing DMTP directory containing config.json and model.safetensors')
            has_sf = (candidate / 'model.safetensors').is_file() or any(
                p.is_file() and p.suffix.lower() == '.safetensors' for p in candidate.iterdir()
            )
            if not has_sf:
                parser.error('--dmtp-dir requires model.safetensors inside the DMTP directory')
            resolved_dmtp_dir = candidate
    if args.dmtp_full_window is not None:
        fw = args.dmtp_full_window.strip().lower()
        if fw != 'auto' and (not fw.isdigit()):
            parser.error('--dmtp-full-window must be "auto" or a non-negative integer')
    if args.draft_method == 'dmtp' and not dmtp_raw:
        import model_health
        resolved_dmtp_dir = model_health.find_adjacent_polystrata_dmtp_dir(args.model)
        if resolved_dmtp_dir is None:
            parser.error('--draft-method dmtp requires --dmtp-dir (or an adjacent local DMTP directory)')
    dmtp_active = resolved_dmtp_dir is not None
    if args.mtp_drafts is None:
        if dmtp_active:
            args.mtp_drafts = 7
        elif dmtp_auto:
            args.mtp_drafts = 3
        elif args.draft_method == 'mtp':
            args.mtp_drafts = 3
        elif args.draft_method == 'guess':
            args.mtp_drafts = 2
        else:
            args.mtp_drafts = 0
    if dmtp_active:
        if args.concurrency > 1:
            parser.error('--dmtp-dir requires solo mode (--concurrency 1)')
        if not 1 <= args.mtp_drafts <= 7:
            parser.error('--dmtp-dir requires --mtp-drafts between 1 and 7')
    elif dmtp_auto:
        if args.mtp_drafts > 3:
            args.mtp_drafts = 3
    else:
        if not dflash2 and args.mtp_drafts > 3:
            parser.error('--mtp-drafts > 3 requires Qwen4 --dmtp-dir (plain MTP supports 0..3)')
    draft_method = args.draft_method or ('dmtp' if dmtp_active else ('mtp' if args.mtp_drafts else 'none'))
    if dmtp_auto and not dmtp_active and draft_method == 'dmtp':
        draft_method = 'mtp' if args.mtp_drafts else 'none'
    if (draft_method == 'none') != (args.mtp_drafts == 0):
        parser.error('draft method and physical draft count disagree')
    vision_residency = 'cpu' if args.vision_device == 'cpu' else ('overlay' if args.vision_elastic else 'resident')
    recall_parameters = dict(Backend='polystrata', RecallStrategy=args.recall_strategy,
        Model=str(args.model), Gpu=args.gpu, Concurrency=args.concurrency,
        SpeculativeMode=draft_method, DraftTokens=args.mtp_drafts, DraftPolicy='adaptive',
        KvType=args.kv_type, BlockTokens=args.kvmem_block_tokens, Reserve=args.reserve,
        Vision=bool(args.vision_worker), VisionResidency=vision_residency)
    indexer_args = {
        "query-scorer": args.layerwise_query_scorer,
        "prefill-scorer": args.layerwise_prefill_scorer,
        "indexer-half-life": args.layerwise_indexer_half_life,
    }
    if seal:
        recall_parameters.update(LayerwiseQueryScorer=args.layerwise_query_scorer,
                                 LayerwisePrefillScorer=args.layerwise_prefill_scorer)
    if args.recall_strategy != "layerwise" and any(value is not None for value in indexer_args.values()):
        parser.error("Layerwise indexer options require --recall-strategy layerwise")
    if args.layerwise_indexer_half_life is not None and not (
            args.layerwise_prefill_scorer == "indexer_raw" and 0 <= args.layerwise_indexer_half_life <= 0xffffffff):
        parser.error("--layerwise-indexer-half-life requires indexer_raw and a nonnegative 32-bit token count")
    if args.vision_worker:
        recall_parameters.update(VisionWorker=str(args.vision_worker), Mmproj=str(args.mmproj or ''))
    if dmtp_active:
        recall_parameters['DmtpDir'] = str(resolved_dmtp_dir)
    if args.draft_model: recall_parameters['DraftModel'] = str(args.draft_model)
    if args.layerwise_mtp_history: recall_parameters['LayerwiseMtpHistory'] = args.layerwise_mtp_history
    if args.layerwise_sample_thinking is not None:
        recall_parameters['LayerwiseSampleThinking'] = args.layerwise_sample_thinking
    for key, (flag, default) in LAYERWISE_RESOURCES.items():
        value = getattr(args, flag.removeprefix('--kvmem-').replace('-', '_'))
        if value is not None: recall_parameters[key] = value
    try: validate_recall(recall_parameters)
    except ValueError as error: parser.error(str(error))
    # A preview translates the generic strategy contract even for packages
    # that have not been installed yet. Gate this native profile at launch.
    if args.recall_strategy == 'layerwise' and not args.dry_run:
        if args.backend != 'cuda' or args.concurrency != 1:
            parser.error('PolyStrata Layerwise requires one CUDA GPU and concurrency 1')
        if draft_method not in ('none', 'mtp', 'dmtp') or (draft_method == 'dmtp') != dmtp_active:
            parser.error('PolyStrata Layerwise requires matching Qwen4 MTP or DMTP settings')
        if args.disk_mib or args.disk_path or recall_parameters.get('LayerwiseActivationDiskMiB'):
            parser.error('PolyStrata Layerwise supports RAM history only')
        if args.kv_type not in ('f16', 'q8_0', 'nvfp4', *SEALKV_FORMATS) or args.reserve < 3 * args.kvmem_block_tokens:
            parser.error('PolyStrata Layerwise requires F16, Q8_0, NVFP4 or SealKV and at least three reserve pages')
    if args.thinking_budget is not None and not 0 <= args.thinking_budget <= 2147483647:
        parser.error("thinking budget must be a nonnegative integer")
    if args.answer_reserve_tokens is not None and args.answer_reserve_tokens < 0:
        parser.error("answer reserve must be a nonnegative integer")
    if (args.thinking_mode == "off" and args.reasoning_effort not in (None, "none")) or \
            (args.thinking_mode == "on" and args.reasoning_effort == "none"):
        parser.error("thinking mode conflicts with reasoning effort")
    if args.retained_sessions is None:args.retained_sessions=max(4,args.concurrency+1)
    if not 0 <= args.cache_min_tokens <= 2147483647:
        parser.error("cache-min-tokens must be between 0 and 2147483647")
    if not 0 <= args.disk_mib <= (1<<20) or bool(args.disk_path) != bool(args.disk_mib):
        parser.error("SSD requires both --disk-path and positive --disk-mib")
    if not 1 <= args.retained_sessions <= 16 or (args.retained_sessions > 1 and not args.history_reuse):
        parser.error("retained sessions must be 1..16 and multiple histories require --history-reuse")
    if bool(args.vision_worker) != bool(args.mmproj):
        parser.error("vision requires both --vision-worker and --mmproj")
    if args.vision_elastic:
        if not args.vision_worker:
            parser.error("--vision-elastic requires --vision-worker and --mmproj")
        if args.vision_device != "gpu":
            parser.error("--vision-elastic requires --vision-device gpu")
        if args.backend == "hip":
            parser.error("--vision-elastic is not supported with --backend hip")
    if args.vision_elastic_mib is not None:
        if not args.vision_elastic:
            parser.error("--vision-elastic-mib requires --vision-elastic")
        if not 256 <= args.vision_elastic_mib <= 32768:
            parser.error("--vision-elastic-mib must be between 256 and 32768")
    if args.vision_idle_s is not None:
        if not args.vision_worker or (args.vision_device == "gpu" and not args.vision_elastic):
            parser.error("--vision-idle-s requires CPU vision or --vision-elastic")
        if not (math.isfinite(args.vision_idle_s) and 1 <= args.vision_idle_s <= 86400):
            parser.error("--vision-idle-s must be between 1 and 86400 seconds")
    if not 1 <= args.vision_tokens <= 16384 or not 1 <= args.vision_threads <= 1024:
        parser.error("invalid vision token or thread limit")
    block = args.kvmem_block_tokens
    token_adjustments = normalize_tokens(args, parser)
    if seal and (args.reserve < 192 or args.recent < 128):
        parser.error('SealKV requires at least 192 reserve tokens and 128 recent tokens')
    checks = [
        (2 * block <= args.budget <= 2147483647 and args.budget % block == 0, f"Budget must be at least {2 * block} and aligned to {block}"),
        (block <= args.reserve <= 2147483647 and args.reserve % block == 0, f"Reserve must be >={block} and a multiple of {block}"),
        (args.budget + args.reserve <= args.context <= 2147483647, "Context must be >= Budget + Reserve"),
        (1 <= args.prefill <= (2147483647 if args.recall_strategy=='layerwise' else args.reserve), "Prefill exceeds its admitted limit"),
        (0 <= args.max_tokens <= args.context, "MaxTokens must be 0 (unlimited) or positive and <= Context"),
        (args.sink >= block and args.sink % block == 0, f"SinkTokens must be positive and a multiple of {block}"),
        (args.recent >= block and args.recent % block == 0, f"RecentTokens must be positive and a multiple of {block}"),
        (args.sink + args.recent <= args.budget, "SinkTokens + RecentTokens must be <= Budget"),
        (1 <= args.host_mib <= (1 << 24), "HostMiB is outside the supported range"),
        (1 <= args.port <= 65535, "Port must be 1..65535"),
        (256 <= args.vram_reserve_mib <= 65536, "VramReserveMiB must be 256..65536; the worker enforces a 256 MiB minimum"),
    ]
    for valid, message in checks:
        if not valid: parser.error(message)
    if args.lrfu and args.no_lrfu:
        parser.error("conflicting LRFU options")
    if args.query_scorer=="meanq-cosine":
        if args.score_agg is None: args.score_agg="max"
        if args.graph_alpha is None: args.graph_alpha=0
    else:
        if args.score_agg is None: args.score_agg="mean"
        if args.graph_alpha is None: args.graph_alpha=.2
    # The general QSA flags are forwarded separately from recall_args().
    channels = dict(Backend='polystrata', RecallStrategy=args.recall_strategy,
                    LayerwiseQueryScorer=args.layerwise_query_scorer,
                    QueryScorer=args.query_scorer, ScoreAggregation=args.score_agg,
                    Lrfu=args.lrfu or (args.query_scorer == 'meanq-cosine' and not args.no_lrfu))
    if args.query_peak_percent is not None:
        channels['QueryPeakPercent'] = args.query_peak_percent
    try:
        peak_percent = query_peak_percent(channels)
    except ValueError as exc:
        parser.error(str(exc))
    if not (math.isfinite(args.graph_alpha) and 0<=args.graph_alpha<=1 and
            1<=args.query_max_tokens<=8192 and 1<=args.replay_max_tokens<=65536):
        parser.error("invalid bounded Query or graph settings")
    if not (math.isfinite(args.lrfu_lambda) and 0 <= args.lrfu_lambda <= 1 and
            math.isfinite(args.lrfu_top_frac) and 0 < args.lrfu_top_frac <= 1):
        parser.error("invalid finite LRFU coefficients")
    # The worker looks up the other split GGUF shards beside this link.
    args.model = args.model.absolute()
    for name in ("source", "worker", "tokenizer", "vision_worker", "mmproj"):
        if getattr(args, name) is None:
            continue
        setattr(args, name, getattr(args, name).resolve())
    from assets import frontend_root
    args.source = frontend_root(args.source)
    if not (args.source / "serve/server.py").is_file() or not (args.source / "serve/kvmem.py").is_file():
        parser.error("--source must contain the prepared PolyStrata frontend")
    if not args.worker.is_file() or not args.model.is_file():
        parser.error("worker or model is missing")
    automatic_tokenizer = args.tokenizer is None
    if automatic_tokenizer:
        from assets import tokenizer_path
        try:
            args.tokenizer = tokenizer_path(args.model, args.source, prepare=not args.dry_run)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    from assets import tokenizer_files
    if not (automatic_tokenizer and args.dry_run) and not all((args.tokenizer / name).is_file() for name in tokenizer_files(args.tokenizer)):
        parser.error("worker, model or same-GGUF exported tokenizer/template is missing")
    if args.vision_worker and (not args.vision_worker.is_file() or not args.mmproj.is_file()):
        parser.error("vision worker or mmproj is missing")
    gpu_uuids = [args.gpu.strip()]
    if args.backend == "cuda" and not re.fullmatch(r"GPU-[0-9a-fA-F-]{8,64}",gpu_uuids[0]):
        parser.error("this integration requires one GPU UUID")
    if args.backend == "hip" and (not re.fullmatch(r"[0-9]{1,10}", gpu_uuids[0]) or int(gpu_uuids[0]) > 2147483647):
        parser.error("the HIP backend requires one non-negative device ordinal")
    if args.backend == "hip":
        print("KVMEM_EXPERIMENTAL: HIP integration has not been qualified on AMD hardware; "
              "compile/link checks do not establish inference correctness.", file=sys.stderr)
    if args.host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("STRATA_API_KEY"):
        parser.error("a non-loopback listener requires STRATA_API_KEY")
    extra = args.worker_args[1:] if args.worker_args[:1] == ["--"] else args.worker_args
    # Accept the console's WorkerArgs spelling, but validate it through
    # the same capability check as a direct wrapper launch.
    if "--batch-mtp" in extra:
        args.batch_mtp = True
        extra = [option for option in extra if option != "--batch-mtp"]
    if os.environ.get("STRATA_BATCH_MTP") == "1":
        args.batch_mtp = True
    # Older workers already accepted these as native flags. Preserve that explicit
    # pass-through while requiring advertised capabilities for the new controls.
    native_cap = "--batch-mtp-cap" in extra
    native_vocab = "--draft-vocab-file" in extra
    for flag, key in (("--batch-mtp-cap", "batch_mtp_cap"), ("--draft-vocab-file", "draft_vocab_file")):
        if flag not in extra:
            continue
        i = extra.index(flag)
        if (getattr(args, key) is not None or extra.count(flag) > 1 or i+1 >= len(extra)
                or not extra[i+1].strip() or extra[i+1].startswith("--")):
            parser.error(f"{flag} requires exactly one value")
        value = extra[i+1]
        if key == "batch_mtp_cap":
            if not re.fullmatch("[0-8]", value):
                parser.error("--batch-mtp-cap must be in [0,8]")
            value = int(value)
        setattr(args, key, value)
        del extra[i:i+2]
    if args.batch_mtp_cap is not None and (not args.batch_mtp or args.batch_mtp_cap > args.concurrency):
        parser.error("--batch-mtp-cap requires --batch-mtp and must be between 0 and concurrency")
    # The console's native options cover both processes. Only serve.server owns MCP.
    frontend_args = []
    if "--mcp-config" in extra:
        index = extra.index("--mcp-config")
        if extra.count("--mcp-config") != 1 or index + 1 == len(extra):
            parser.error("--mcp-config requires exactly one configuration file")
        path = Path(extra[index + 1])
        if extra[index + 1].startswith("--") or not path.is_file():
            parser.error("--mcp-config requires an existing configuration file")
        frontend_args = ["--mcp-config", str(path.resolve())]
        del extra[index:index + 2]
    reserved = r"^--(kvmem-|model(?:=|$)|max-context(?:=|$)|prompt-batch(?:=|$)|window(?:=|$)|lookup(?:=|$)|draft-model(?:=|$)|draft-vocab-file(?:=|$)|batch-mtp-cap(?:=|$)|dflash2(?:=|$)|dmtp(?:[-=]|$)|draft-screen(?:=|$)|leviathan(?:=|$)|basinkv|kv-sparse(?:=|$)|kv-resident(?:=|$)|prompt-cache|conversation-cache|batch(?:=|$)|slots(?:=|$)|kv(?:=|$)|layer-split|images|image-pad)"
    if any(re.match(reserved, option) for option in extra):
        parser.error("worker arguments may not override the wrapper's model, memory or M1 capability settings")
    if args.mtp_drafts and "--no-draft" in extra:
        parser.error("--no-draft conflicts with --mtp-drafts")
    if not any(option == "--vram-reserve-mib" or option.startswith("--vram-reserve-mib=") for option in extra):
        extra += ["--vram-reserve-mib", str(args.vram_reserve_mib)]
    # Preserve the mapped-expert default used before poly.9. Its automatic RAM
    # pool can reduce decode throughput; an explicit limit (or -2 for auto) wins.
    if not any(re.match(r"^--ram-experts-mib(?:$|=|\s)", option) for option in extra):
        extra += ["--ram-experts-mib", "-1"]
    worker_args = ["--model", str(args.model), "--max-context", str(args.context),
                   "--prompt-batch", str(args.prefill), "--window", str(1+args.mtp_drafts), "--lookup", "0",
                   "--prompt-cache", "0", "--conversation-cache-mib", "0", "--conversation-cache-slots", "0",
                   "--kvmem-budget", str(args.budget), "--kvmem-gen-reserve", str(args.reserve),
                   "--kvmem-block-tokens", str(block),
                   "--kvmem-host-mib", str(args.host_mib), "--kvmem-score-agg", args.score_agg,
                   "--kvmem-query-scorer",args.query_scorer,"--kvmem-graph-alpha",str(args.graph_alpha),
                   "--kvmem-query-max-tokens",str(args.query_max_tokens),
                   "--kvmem-query-replay-max-tokens",str(args.replay_max_tokens),
                   "--kv","fp16" if args.kv_type=="f16" else args.kv_type]
    if args.dry_run or _worker_supports_query_peak_percent(args.worker):
        worker_args += ["--kvmem-query-peak-percent", str(peak_percent)]
    elif peak_percent in (0, 50):
        print("WARNING: PolyStrata worker does not support --kvmem-query-peak-percent; omitting query peak quota flag "
              "(update strata-poly to poly.16+ for query peak quota).", file=sys.stderr)
    else:
        parser.error("this PolyStrata worker does not support custom --query-peak-percent; "
                     "update strata-poly to poly.16+ or leave the default")
    if args.legacy_tool_replay is not None:
        worker_args += ["--kvmem-legacy-tool-replay", str(args.legacy_tool_replay)]
    if seal:
        worker_args += ['--kv-whole', '--no-graphs']
    if seal or args.sink_source == 'explicit':
        worker_args += ["--kvmem-sink-tokens", str(args.sink)]
    if seal or args.recent_source == 'explicit':
        worker_args += ["--kvmem-recent-tokens", str(args.recent)]
    probed_caps = None
    if args.recall_strategy == 'layerwise':
        omitted = {'--kvmem-score-agg', '--kvmem-query-scorer', '--kvmem-graph-alpha',
                   '--kvmem-query-max-tokens', '--kvmem-query-replay-max-tokens'}
        filtered = []
        index = 0
        while index < len(worker_args):
            if worker_args[index] in omitted:
                index += 2
            else:
                filtered.append(worker_args[index]); index += 1
        worker_args = filtered + recall_args(recall_parameters)
        for name, value in indexer_args.items():
            if value is not None:
                worker_args += ["--kvmem-layerwise-" + name, str(value)]
        if any(re.match(r'^--(?:(?:no-)?kvmem(?:$|-)|mtp|no-draft|draft-model|window|batch)', option) for option in extra):
            parser.error('Use named layerwise settings; worker arguments cannot override the recall or draft owner')
        if not args.dry_run:
            try:
                probed_caps = probe_worker(args.worker, 'polystrata')
                require_recall_features(probed_caps, recall_parameters)
                if pins.enabled:
                    profile = probed_caps["recall_strategies"]["layerwise"]
                    if any(profile.get(key) is not True for key in ("working_set_pins", "dynamic_pin_budget")):
                        raise ValueError("this worker lacks dynamic working-set pin support")
                if any(value is not None for value in indexer_args.values()):
                    profile = probed_caps["recall_strategies"]["layerwise"]
                    if profile.get("qsa_indexer") is not True:
                        raise ValueError("this worker lacks native QSA indexer support")
                    if args.layerwise_indexer_half_life is not None and profile.get("indexer_half_life") is not True:
                        raise ValueError("this worker lacks --layerwise-indexer-half-life support")
            except ValueError as error:
                parser.error(str(error))
    if args.concurrency>1:
        worker_args += ["--batch",str(args.concurrency)]
    worker_args += ["--kvmem-mtp"] if args.mtp_drafts else ["--no-draft"]
    if args.verify_transfers:
        worker_args += ["--kvmem-verify-transfers"]
    if dflash2:
        worker_args += ['--dflash2', str(args.draft_model.resolve())]
    elif args.draft_model:
        if not args.mtp_drafts or not args.draft_model.is_file() or args.draft_model.suffix.lower() != '.gguf':
            parser.error('--draft-model requires enabled MTP and an existing matching GGUF')
        worker_args += ['--draft-model', str(args.draft_model.resolve())]
    if dmtp_active:
        worker_args += ['--dmtp', str(resolved_dmtp_dir)]
        if args.dmtp_weights != 'auto':
            worker_args += ['--dmtp-weights', args.dmtp_weights]
        if args.dmtp_full_window is not None:
            worker_args += ['--dmtp-full-window', args.dmtp_full_window.strip().lower()]
    if args.draft_screen:
        if not args.mtp_drafts:
            parser.error('--draft-screen requires enabled MTP or DMTP')
        worker_args += ['--draft-screen']
    if args.leviathan:
        if not args.mtp_drafts:
            parser.error('--leviathan requires enabled MTP or DMTP')
        worker_args += ['--leviathan']
    if args.disk_path:
        worker_args += ["--kvmem-disk-path",str(args.disk_path.resolve()),"--kvmem-disk-mib",str(args.disk_mib)]
    if args.recall_strategy == 'layerwise':
        pass
    else:
        if args.lrfu or (args.query_scorer=="meanq-cosine" and not args.no_lrfu):
            worker_args += ["--kvmem-lrfu", "--kvmem-lrfu-lambda", str(args.lrfu_lambda),
                            "--kvmem-lrfu-top-frac", str(args.lrfu_top_frac)]
        else:
            worker_args += ["--no-kvmem-lrfu"]
        worker_args += ["--kvmem-sample-thinking"] if args.sample_thinking else ["--no-kvmem-sample-thinking"]
    if args.history_reuse:
        worker_args += ["--kvmem-history-reuse"]
    if args.retained_sessions != 1:
        worker_args += ["--kvmem-sessions", str(args.retained_sessions)]
    if args.cache_min_tokens:
        worker_args += ["--kvmem-cache-min-tokens", str(args.cache_min_tokens)]
    model_arch = None
    model_info = None
    if args.model.is_file():
        try:
            import model_health
            model_info = model_health.Inspection({'Backend': 'polystrata', 'Model': str(args.model)}, args.model.parent).gguf(args.model)
            arch_val = model_info['metadata'].get('general.architecture')
            model_arch = str(arch_val).lower() if arch_val else None
        except Exception:
            model_arch = None
    if seal and model_arch != 'qwen4exp':
        parser.error('SealKV requires a Qwen4 (qwen4exp) model on CUDA SM80+')
    if args.kv_type == "nvfp4" and (args.backend != "cuda" or model_arch != "qwen4exp"):
        parser.error("NVFP4 KV requires a Qwen4 (qwen4exp) model on CUDA SM80+")
    if args.kv_type == "q4_0":
        if args.backend != "cuda" or model_arch not in ("inkling2_loop", "inkling2") or args.concurrency != 1:
            hint = " For Qwen4 use --kv-type q8_0 or f16." if model_arch == "qwen4exp" else ""
            parser.error("PolyStrata Q4_0 KV requires Inkling 2 Mini on Windows CUDA SM80+ with concurrency 1 "
                         f"and Flash Attention. Selected model={model_arch}, backend={args.backend}, "
                         f"concurrency={args.concurrency}." + hint)
        if os.environ.get("STRATA_INK_FLASH") == "0":
            parser.error("Inkling Q4_0 KV requires Flash Attention (unset STRATA_INK_FLASH=0)")
    if args.batch_mtp:
        if (model_arch != "qwen4exp" or args.backend != "cuda" or args.kv_type not in ("q8_0", "nvfp4")
                or args.recall_strategy != "legacy" or args.concurrency < 2 or args.prefill < 2 * args.concurrency
                or draft_method != "mtp" or args.draft_model or dmtp_active or os.environ.get("STRATA_POLY_DMTP_DIR")):
            parser.error("--batch-mtp requires Qwen4 with embedded MTP, CUDA, legacy Q8_0 or NVFP4 KV, "
                         "2..8 concurrent slots and at least two prefill rows per slot")
        worker_args.append("--batch-mtp")
        if args.batch_mtp_cap is not None:
            worker_args += ["--batch-mtp-cap", str(args.batch_mtp_cap)]
            if not native_cap:
                recall_parameters["BatchMtpCap"] = args.batch_mtp_cap
    if args.draft_vocab_file is not None:
        if model_arch != "qwen4exp" or draft_method not in ("mtp", "dmtp") or not args.mtp_drafts:
            parser.error("--draft-vocab-file requires Qwen4 MTP or DMTP")
        if any(x == "--draft-vocab" or x.startswith("--draft-vocab=") for x in extra):
            parser.error("--draft-vocab-file conflicts with --draft-vocab")
        try:
            vocab_path = draft_vocab_path(args.draft_vocab_file, args.source, model_info["metadata"])
        except ValueError as error:
            parser.error(str(error))
        worker_args += ["--draft-vocab-file", str(vocab_path)]
        if not native_vocab:
            recall_parameters["DraftVocabFile"] = str(vocab_path)
    is_homogeneous_mtp_arch = model_arch in ("qwen4exp", "qwen35moe", "clover_moe")
    if dflash2:
        import model_health
        try:
            model_health.validate_polystrata_dflash2(model_arch, (model_info or {}).get('metadata', {}), args.draft_model)
        except ValueError as error:
            parser.error(str(error))
    elif is_homogeneous_mtp_arch and args.draft_model:
        try:
            import model_health
            draft_info = model_health.Inspection({'Backend': 'polystrata', 'Model': str(args.draft_model)}, args.draft_model.parent).gguf(args.draft_model)
        except Exception as error:
            parser.error(f'invalid external MTP --draft-model GGUF: {error}')
        ok_mtp, _src_layer, err = model_health.validate_polystrata_external_mtp(
            model_arch, model_info['metadata'] if model_info else {}, draft_info,
        )
        if not ok_mtp:
            parser.error(f'{err[2]} ({err[3]})')
    if dmtp_active and model_arch is not None:
        import model_health
        has_mtp = bool(args.draft_model) or (
            isinstance(model_info, dict)
            and any(name.endswith('.nextn.eh_proj.weight') for name in (model_info.get('names') or ()))
        )
        ok_dmtp, _cfg, err = model_health.validate_polystrata_dmtp_dir(
            model_arch, model_info['metadata'] if model_info else {}, resolved_dmtp_dir, has_mtp=has_mtp,
        )
        if not ok_dmtp:
            parser.error(f'{err[2]} ({err[3]})')
    needs_auto_keep = not seal and (args.sink_source == 'auto' or args.recent_source == 'auto')
    inkling_q8_probe = args.kv_type == "q8_0" and model_arch in ("inkling2_loop", "inkling2")
    qwen4_probe = model_arch == "qwen4exp"
    strict_probe = bool(args.cache_min_tokens or args.kv_type in ("fp8", "q4_0") or inkling_q8_probe or qwen4_probe or args.draft_model or dmtp_active)
    if not args.dry_run and (strict_probe or needs_auto_keep):
        from launcher.worker import require_launch_features
        try:
            if probed_caps is not None:
                capabilities = probed_caps
            elif strict_probe:
                capabilities = probe_worker(args.worker, 'polystrata')
            else:
                try:
                    capabilities = probe_worker(args.worker, 'polystrata')
                except ValueError:
                    capabilities = {}
            if strict_probe:
                launch_params = {**recall_parameters, 'CacheMinTokens': args.cache_min_tokens}
                if model_arch:
                    launch_params['ModelArchitecture'] = model_arch
                if dmtp_active:
                    launch_params['DmtpDir'] = str(resolved_dmtp_dir)
                if args.batch_mtp:
                    launch_params['WorkerArgs'] = ['--batch-mtp']
                require_launch_features(capabilities, launch_params)
                if dflash2 and args.concurrency > 1:
                    if ('KVMEM_POLY_DF2_SCHEDULE' in os.environ
                            and capabilities.get('qwen4_dflash2_schedule') is not True):
                        raise ValueError('Update the worker to use DFlash2 batch scheduling')
                    if ('KVMEM_POLY_DF2_GRAPH' in os.environ
                            and capabilities.get('qwen4_dflash2_slot_graph') is not True):
                        raise ValueError('Update the worker to use DFlash2 slot graphs')
                if args.draft_model and not dflash2 and is_homogeneous_mtp_arch:
                    if capabilities.get('external_mtp_gguf') is not True:
                        raise ValueError(f'This worker does not support external MTP GGUF override for {model_arch}; update the worker')
                elif args.draft_model and not dflash2:
                    if model_arch in ("inkling2", "inkling2_loop"):
                        try:
                            inspector = model_health.Inspection({"Backend": "polystrata"}, args.draft_model.parent)
                            asset = inspector.gguf(args.draft_model)
                        except (OSError, ValueError, model_health.Incomplete) as exc:
                            parser.error(f"invalid Inkling dSpark GGUF: {exc}")
                        if asset.get("dspark_quantized") and capabilities.get("inkling2_dspark_q8") is not True:
                            raise ValueError("Update the PolyStrata worker for this quantized Inkling dSpark GGUF")
                    if capabilities.get('inkling2_dspark') is not True:
                        raise ValueError('This worker does not support KVMem Inkling dSpark')
                    if (max(args.concurrency, args.retained_sessions) > 1 and
                            capabilities.get('inkling2_dspark_batch') is not True):
                        raise ValueError('Update the worker to use Inkling dSpark with multiple active or retained sessions')
            if needs_auto_keep and not worker_supports_unified_keep(capabilities):
                if args.sink_source == 'auto':
                    worker_args += ["--kvmem-sink-tokens", str(args.sink)]
                if args.recent_source == 'auto':
                    worker_args += ["--kvmem-recent-tokens", str(args.recent)]
        except ValueError as error:
            parser.error(str(error))
    worker_args += extra
    indices = [0]
    if args.backend == "hip":
        indices = [int(gpu_uuids[0])]
    elif not args.dry_run:
        devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
        found = {row.split(",")[1].strip(): int(row.split(",")[0]) for row in devices.splitlines()}
        if any(uuid not in found for uuid in gpu_uuids):
            parser.error("one or more GPU UUIDs were not found")
        indices = [found[uuid] for uuid in gpu_uuids]
    default_aliases = {
        "qwen4exp": "kvmem-polystrata-qwen4",
        "gemma4": "kvmem-polystrata-gemma4",
        "inkling2_loop": "kvmem-polystrata-inkling2",
        "inkling2": "kvmem-polystrata-inkling2",
        "qwen35moe": "kvmem-polystrata-qwen35",
    }
    model_alias = args.model_alias or default_aliases.get(model_arch or "", "kvmem-polystrata-qwen35")
    config = {
        "token_adjustments": token_adjustments,
        "exe": str(args.worker), "args": worker_args, "cwd": str(args.source),
        "tokenizer": str(args.tokenizer), "model_name": model_alias,
        "backend": args.backend, "gpu": indices[0],
        # Default STRATA_POLY_MIRROR=0 to prevent poly.13's full pinned cold-expert mirror
        # from locking 10+ GiB of Windows WDDM Shared GPU Memory / non-pageable RAM on 32 GB
        # hosts alongside KVMem's host cache; explicit STRATA_POLY_MIRROR=1 still opts in.
        "env": {"KVMEM_POLY_STORAGE_METRICS": "1",
                "KVMEM_POLY_SESSION_METRICS": "1",
                "STRATA_FATTN": os.environ.get("STRATA_FATTN", "1"),
                "STRATA_FDEC": os.environ.get("STRATA_FDEC", "1"),
                "STRATA_POLY_MIRROR": os.environ.get("STRATA_POLY_MIRROR", "0")},
        "warm_start": False, "kvmem_default_max_tokens": args.max_tokens or None,
    }
    config["env"].update(ple_direct_env(extra))
    config["env"].update(batch_optimization_env(args, model_arch, windows=os.name == "nt"))
    if (dflash2 and args.concurrency >= 7 and os.environ.get("KVMEM_POLY_DF2_SCHEDULE", "adaptive") == "adaptive"
            and os.environ.get("KVMEM_POLY_DF2_BUSY_PROBE", "0") != "1"
            and not os.environ.get("STRATA_POLY_BATCH_DF2_BUCKETS")):
        # An explicit default ladder keeps the native 7/8-slot anchor path
        # while retaining adaptive feedback on smaller batches. The optional
        # one-candidate probe increases expert work and graph churn on tools.
        config["env"]["STRATA_POLY_BATCH_DF2_BUCKETS"] = "default"
    if args.backend == "cuda":
        config["env"]["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        config["kvmem_monitor_gpu_uuid"] = gpu_uuids[0]
    if model_arch == "qwen4exp":
        config["arch"] = "qwen4exp"
    if args.log:
        config["log"]=str(args.log.resolve())
    effort = args.reasoning_effort
    if args.thinking_mode == "off": effort = "none"
    elif args.thinking_mode == "on" and effort is None: effort = "high" if model_arch == "qwen4exp" else "medium"
    if effort in ("medium", "xhigh", "minimal", "max"):
        arch = model_arch or ""
        if arch == "qwen4exp":
            if effort == "max":
                effort = "xhigh"
            elif effort == "medium":
                effort = "high"
            elif effort == "minimal":
                effort = "low"
        elif effort in ("xhigh", "minimal", "max") and arch not in ("inkling2_loop", "inkling2"):
            effort = "high" if effort in ("xhigh", "max") else "low"
    if effort is not None: config["reasoning_effort"] = effort
    if args.thinking_budget is not None: config["reasoning_budget_tokens"] = args.thinking_budget
    if args.answer_room is not None:
        config["answer_room"] = args.answer_room
    if args.answer_reserve_tokens is not None:
        config["answer_reserve_tokens"] = args.answer_reserve_tokens
    config["preserve_thinking"] = (model_arch != "qwen4exp" if args.preserve_thinking is None
                                   else args.preserve_thinking)
    config["reasoning_close_retry"] = args.reasoning_close_retry
    if pins.enabled:
        config["kvmem_working_set"] = vars(pins)
    config["kvmem_mtp_policy"] = "native-adaptive" if args.mtp_drafts else "off"
    config["kvmem_mtp_drafts_max"] = args.mtp_drafts
    config["kvmem_dflash2"] = dflash2
    config["kvmem_batch_dflash2"] = dflash2 and args.concurrency > 1
    config["kvmem_dmtp"] = dmtp_active
    if dmtp_active:
        config["kvmem_dmtp_dir"] = str(resolved_dmtp_dir)
        config["kvmem_dmtp_weights"] = args.dmtp_weights
    config["client_reasoning_history"] = True
    config["kvmem_console_only"] = True
    config["kvmem_vram_reserve_mib"] = args.vram_reserve_mib
    if args.chat_template_file:
        config["kvmem_chat_template"]=str(args.chat_template_file.resolve())
    if args.vision_worker:
        vision_exe = args.vision_worker
        vision_cpu_exe = None
        if args.backend == "hip":
            sibling_hip = vision_exe.with_name("strata-vision-hip" + vision_exe.suffix)
            sibling_cpu = vision_exe.with_name("strata-vision" + vision_exe.suffix)
            if args.vision_device == "gpu":
                if vision_exe.stem.lower() == "strata-vision" and sibling_hip.is_file():
                    vision_cpu_exe = vision_exe
                    vision_exe = sibling_hip
                elif vision_exe.stem.lower() == "strata-vision-hip" and sibling_cpu.is_file():
                    vision_cpu_exe = sibling_cpu
            elif vision_exe.stem.lower() == "strata-vision-hip" and sibling_cpu.is_file():
                vision_exe = sibling_cpu
        config["vision"] = {
            "exe": str(vision_exe), "mmproj": str(args.mmproj), "model": str(args.model),
            "gpu": args.vision_device == "gpu", "max_tokens": args.vision_tokens,
            "threads": args.vision_threads,
        }
        if vision_cpu_exe is not None:
            config["vision"]["cpu_exe"] = str(vision_cpu_exe)
        if args.vision_device == "gpu":
            config["vision"]["cuda_device"] = indices[0]
            config["vision"]["elastic"] = bool(args.vision_elastic)
            if args.vision_elastic:
                if args.vision_elastic_mib is not None:
                    config["vision"]["elastic_mib"] = args.vision_elastic_mib
                else:
                    config["vision"]["elastic_mib"] = default_vision_elastic_mib(
                        args.mmproj, args.vision_tokens, source=args.source
                    )
                    config["vision"]["elastic_mib_auto"] = True
        if args.vision_idle_s is not None:
            config["vision"]["elastic_idle_s"] = args.vision_idle_s
    if args.dry_run:
        config["kvmem_batch_mtp"] = args.batch_mtp or bool(
            args.draft_model and model_arch in ("inkling2", "inkling2_loop") and args.concurrency > 1)
        config["tokenizer_preparation"] = "automatic_from_model_on_start" if automatic_tokenizer else "explicit_export"
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0
    if args.backend == "hip":
        rocm_root = args.worker.parent / "rocm"
        rocm_bin = rocm_root / "bin"
        if rocm_bin.is_dir():
            rocm_bin_str = str(rocm_bin)
            current_path = os.environ.get("PATH", "")
            path_parts = [p for p in current_path.split(os.pathsep) if p]
            if not any(os.path.normcase(p) == os.path.normcase(rocm_bin_str) for p in path_parts):
                os.environ["PATH"] = rocm_bin_str + (os.pathsep + current_path if current_path else "")
            os.environ.setdefault("ROCM_PATH", str(rocm_root))
            os.environ.setdefault("HIP_PATH", str(rocm_root))
    sys.path.insert(0, str(args.source))
    from serve import server
    with tempfile.TemporaryDirectory(prefix="kvmem-polystrata-") as directory:
        # Keep native counters available to the monitor even without an explicit log path.
        if not args.log:
            config['log'] = str(Path(directory) / 'native.log')
        path = Path(directory) / "strata-kvmem.json"
        path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        sys.argv = ["polystrata-server", "--engine", "strata", "--config", str(path),
                    "--host", args.host, "--port", str(args.port)] + frontend_args
        # The native worker writes to its private log. Forward only its verified
        # scoring contract so the supervising console can confirm the launch.
        stop = threading.Event()
        def relay_scoring():
            seen = set()
            while not stop.wait(.2):
                try:
                    with open(config['log'], encoding='utf-8', errors='replace') as stream:
                        lines = stream.read(65536).splitlines(keepends=True)
                except OSError:
                    continue
                for line in lines:
                    marker = line.split(' ', 1)[0]
                    recall_report = marker == 'INFO' and 'recall_strategy=layerwise' in line
                    if line.endswith('\n') and (marker in {'KVMEM_QUERY_AGGREGATION', 'KVMEM_SCORING', 'KVMEM_LIMITS', 'KVMEM_BLOCKS', 'KVMEM_KEEP', 'KVMEM_DSPARK_KV'} or recall_report) and marker not in seen:
                        print(line.rstrip(), flush=True)
                        seen.add(marker)
                required = {'INFO', 'KVMEM_BLOCKS'} if args.recall_strategy == 'layerwise' else {'KVMEM_SCORING', 'KVMEM_LIMITS', 'KVMEM_BLOCKS'}
                if 'KVMEM_QUERY_AGGREGATION' in seen and required.issubset(seen):
                    return
        thread = threading.Thread(target=relay_scoring, daemon=True)
        thread.start()
        try:
            return server.main()
        finally:
            stop.set()
            thread.join(timeout=1)


if __name__ == "__main__":
    raise SystemExit(main())
