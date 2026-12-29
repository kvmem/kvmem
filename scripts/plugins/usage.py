"""Real full-chain token usage accounting across internal plugin tool rounds.

Keep original per-call usage records for audit and never treat missing cache
fields as zero-hit observations.
"""
from __future__ import annotations

from typing import Any


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def normalize_kvmem_usage(usage: dict[str, Any] | None) -> dict[str, int] | None:
    """Extract normalized cache metrics across all KVMem backends.

    - llama.cpp / NInfer: usage.prompt_cache_hit_tokens
    - PolyStrata / OpenAI: usage.prompt_tokens_details.cached_tokens
    """
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    if not _is_num(prompt):
        prompt = usage.get("input_tokens")
    output = usage.get("completion_tokens")
    if not _is_num(output):
        output = usage.get("output_tokens")
    prompt_val = int(prompt) if _is_num(prompt) else 0
    output_val = int(output) if _is_num(output) else 0

    hit = usage.get("prompt_cache_hit_tokens")
    if not _is_num(hit):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            hit = details.get("cached_tokens")
    if not _is_num(hit):
        details = usage.get("input_tokens_details")
        if isinstance(details, dict):
            hit = details.get("cached_tokens")
    cache_read = int(hit) if _is_num(hit) else 0
    input_tokens = max(0, prompt_val - cache_read)
    return {
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": 0,
        "output_tokens": output_val,
        "total_tokens": prompt_val + output_val,
    }


def summarize_usage(rounds: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Aggregate usage across all upstream calls executed for one external request."""
    def sum_fn(getter):
        values = [getter(item) for item in rounds]
        if values and all(_is_num(v) for v in values):
            return sum(values)
        return None

    def get_prompt(u):
        if not isinstance(u, dict):
            return None
        v = u.get("prompt_tokens")
        return v if _is_num(v) else u.get("input_tokens")

    def get_output(u):
        if not isinstance(u, dict):
            return None
        v = u.get("completion_tokens")
        return v if _is_num(v) else u.get("output_tokens")

    def get_hit(u):
        if not isinstance(u, dict):
            return None
        v = u.get("prompt_cache_hit_tokens")
        if _is_num(v):
            return v
        pd = u.get("prompt_tokens_details")
        if isinstance(pd, dict) and _is_num(pd.get("cached_tokens")):
            return pd.get("cached_tokens")
        ind = u.get("input_tokens_details")
        if isinstance(ind, dict) and _is_num(ind.get("cached_tokens")):
            return ind.get("cached_tokens")
        return None

    p = sum_fn(get_prompt)
    c = sum_fn(get_output)
    h = sum_fn(get_hit)

    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for u in rounds:
        if isinstance(u, dict):
            for k in u:
                if k not in seen_keys:
                    seen_keys.add(k)
                    all_keys.append(k)

    usage: dict[str, Any] = {}
    for key in all_keys:
        if key.endswith("_details"):
            sub_keys: list[str] = []
            seen_sub: set[str] = set()
            for u in rounds:
                sub = u.get(key) if isinstance(u, dict) else None
                if isinstance(sub, dict):
                    for sk in sub:
                        if sk not in seen_sub:
                            seen_sub.add(sk)
                            sub_keys.append(sk)
            details: dict[str, Any] = {}
            for sk in sub_keys:
                val = sum_fn(lambda u, k=key, s=sk: u.get(k, {}).get(s) if isinstance(u, dict) and isinstance(u.get(k), dict) else None)
                if val is not None:
                    details[sk] = val
            if details:
                usage[key] = details
        else:
            val = sum_fn(lambda u, k=key: u.get(k) if isinstance(u, dict) else None)
            if val is not None:
                usage[key] = val

    if p is not None:
        usage["prompt_tokens"] = p
    if c is not None:
        usage["completion_tokens"] = c
    if p is not None and c is not None:
        usage["total_tokens"] = p + c
    if h is not None:
        usage["prompt_cache_hit_tokens"] = h
        if p is not None and h <= p and "prompt_cache_miss_tokens" not in usage:
            usage["prompt_cache_miss_tokens"] = p - h

    return {
        "usage": usage,
        "usage_complete": len(rounds) > 0 and p is not None and c is not None,
        "upstream_calls": len(rounds),
        "usage_by_call": rounds,
    }
