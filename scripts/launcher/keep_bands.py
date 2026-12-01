"""Unified KVMem keep-band (sink / recent) resolution and old-worker bridge.

Mirrors kvmem/include/kvmem/keep_bands.hpp identically across all backends and
recall strategies (Legacy and Layerwise):
  - None or 0 selects automatic sizing.
  - Positive N rounds upward to block_tokens (always >= 1 block).
  - Auto formula (symmetric for sink and recent):
      raw_auto_tokens = clamp(ceil(1% * budget_tokens), 1024, 2048)
      raw_auto_blocks = ceil(raw_auto_tokens / block_tokens)
      cap_blocks      = max(1, budget_blocks // 4)
      auto_blocks     = min(raw_auto_blocks, cap_blocks)
      auto_tokens     = auto_blocks * block_tokens
  - Requires block_tokens > 0, budget_tokens >= 2 * block_tokens,
    budget_tokens % block_tokens == 0, and sink + recent <= budget_tokens.
"""
from __future__ import annotations

AUTO_KEEP_MIN_TOKENS = 1024
AUTO_KEEP_MAX_TOKENS = 2048
KEEP_ALLOCATION_REVISION = 1


def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def auto_keep_tokens(budget_tokens: int, block_tokens: int) -> int:
    if block_tokens <= 0:
        raise ValueError('BlockTokens must be positive')
    if budget_tokens < 2 * block_tokens or budget_tokens % block_tokens != 0:
        raise ValueError(f'Budget must be block-aligned and at least {2 * block_tokens} tokens')
    budget_blocks = budget_tokens // block_tokens
    one_pct = (budget_tokens + 99) // 100
    raw_tokens = min(AUTO_KEEP_MAX_TOKENS, max(AUTO_KEEP_MIN_TOKENS, one_pct))
    raw_blocks = ceil_div(raw_tokens, block_tokens)
    cap_blocks = max(1, budget_blocks // 4)
    return min(raw_blocks, cap_blocks) * block_tokens


def resolve_keep_bands(budget_tokens: int, block_tokens: int,
                       requested_sink=None, requested_recent=None) -> dict:
    """Resolve effective sink/recent tokens and their sources ('auto'|'explicit')."""
    if block_tokens <= 0:
        raise ValueError('BlockTokens must be positive')
    if budget_tokens < 2 * block_tokens or budget_tokens % block_tokens != 0:
        raise ValueError(f'Budget must retain at least {2 * block_tokens} tokens after alignment')
    auto_tokens = auto_keep_tokens(budget_tokens, block_tokens)

    def resolve_one(name: str, requested):
        if requested is None or requested == 0:
            return auto_tokens, 'auto'
        if type(requested) is not int or requested < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
        return ceil_div(requested, block_tokens) * block_tokens, 'explicit'

    sink_tokens, sink_source = resolve_one('SinkTokens', requested_sink)
    recent_tokens, recent_source = resolve_one('RecentTokens', requested_recent)
    if sink_tokens + recent_tokens > budget_tokens:
        raise ValueError(
            f'SinkTokens + RecentTokens need {sink_tokens + recent_tokens} tokens '
            f'after alignment; effective Budget is {budget_tokens}')
    return {
        'sink_tokens': sink_tokens,
        'recent_tokens': recent_tokens,
        'sink_blocks': sink_tokens // block_tokens,
        'recent_blocks': recent_tokens // block_tokens,
        'sink_source': sink_source,
        'recent_source': recent_source,
    }


def minimum_budget_for_keep_bands(block_tokens: int, requested_sink=None,
                                  requested_recent=None, min_floor: int = 0) -> int:
    """Smallest block-aligned Budget >= max(2*block, min_floor) that fits sink+recent."""
    if block_tokens <= 0:
        raise ValueError('BlockTokens must be positive')

    def explicit_aligned(requested):
        if requested is None or requested == 0:
            return 0
        if type(requested) is not int or requested < 0:
            raise ValueError('Keep band must be a nonnegative integer')
        return ceil_div(requested, block_tokens) * block_tokens

    exp_sink = explicit_aligned(requested_sink)
    exp_recent = explicit_aligned(requested_recent)
    floor_aligned = ceil_div(max(0, min_floor), block_tokens) * block_tokens if min_floor > 0 else 0
    budget = max(2 * block_tokens, floor_aligned, exp_sink + exp_recent)
    for _ in range(8):
        auto_tokens = auto_keep_tokens(budget, block_tokens)
        needed = (exp_sink if exp_sink > 0 else auto_tokens) + (exp_recent if exp_recent > 0 else auto_tokens)
        if needed <= budget:
            return budget
        budget = needed
    raise ValueError('Failed to converge minimum budget for keep bands')


def worker_supports_unified_keep(capabilities) -> bool:
    if not isinstance(capabilities, dict):
        return False
    revision = capabilities.get('keep_allocation_revision')
    return type(revision) is int and revision >= KEEP_ALLOCATION_REVISION


def _inject_flags_if_missing(argv: list[str], pairs: list[tuple[str, int]], *, before_double_dash: bool = False) -> None:
    to_insert: list[str] = []
    for flag, value in pairs:
        if flag in argv or any(arg.startswith(flag + '=') for arg in argv):
            continue
        to_insert.extend([flag, str(value)])
    if not to_insert:
        return
    if before_double_dash and '--' in argv:
        idx = argv.index('--')
        argv[idx:idx] = to_insert
        return
    for anchor in ('--kvmem-gen-reserve', '--kvmem-budget'):
        if anchor in argv:
            idx = argv.index(anchor) + 2
            if idx <= len(argv):
                argv[idx:idx] = to_insert
                return
    argv.extend(to_insert)


def apply_worker_keep_compat(plan: dict, worker_caps: dict | None) -> dict:
    """Bridge auto keep bands to older workers lacking keep_allocation_revision >= 1.

    New workers natively compute the exact same unified symmetric auto formula when
    --kvmem-sink-tokens / --kvmem-recent-tokens are omitted. Older workers would fall
    back to legacy defaults (e.g. 64/64 or 8% recent), so pass the unified effective
    token counts explicitly when targeting an older worker.
    """
    if worker_supports_unified_keep(worker_caps):
        return plan
    tokens = plan.get('token_settings') or {}
    sources = tokens.get('sources') or {}
    effective = tokens.get('effective') or {}
    backend = plan.get('backend')
    if backend == 'polystrata':
        pairs = (('SinkTokens', '--sink', '--kvmem-sink-tokens'),
                 ('RecentTokens', '--recent', '--kvmem-recent-tokens'))
    else:
        pairs = (('SinkTokens', '--kvmem-sink-tokens', None),
                 ('RecentTokens', '--kvmem-recent-tokens', None))
    cli_insert: list[tuple[str, int]] = []
    native_insert: list[tuple[str, int]] = []
    for key, cli_flag, native_flag in pairs:
        if sources.get(key) != 'auto':
            continue
        value = effective.get(key)
        if type(value) is not int or value <= 0:
            continue
        cli_insert.append((cli_flag, value))
        if native_flag:
            native_insert.append((native_flag, value))
    argv = plan.get('argv')
    native_argv = plan.get('native_argv')
    if cli_insert and isinstance(argv, list):
        _inject_flags_if_missing(argv, cli_insert, before_double_dash=(backend == 'polystrata'))
    if native_insert and isinstance(native_argv, list):
        _inject_flags_if_missing(native_argv, native_insert)
    return plan
