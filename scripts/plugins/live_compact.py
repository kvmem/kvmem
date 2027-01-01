"""Pure-Python Layer-1-only Live Compact plugin for KVMem.

Implements only Layer 1 (Ingress Tool-Output Offload + Shadow Page Recall +
Adaptive Deferred Tool Registration + Auto Stand-Down). Layer 2 (Local Cut) and
Layer 3 (Stage Fold) are intentionally omitted so KVMem's Append-Only prefix
cache can reuse unchanged history. Model-requested archive recalls add latency.

Zero third-party dependencies (Python stdlib only).
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import json
import math
import re
import threading
import time
from typing import Any

from .failure_evidence import recover


def revision(message: Any) -> bytes:
    """Compare the visible history, independent of hidden reasoning and key order."""
    if isinstance(message, dict) and message.get("role") == "assistant":
        keys = ("role", "tool_calls", "content", "name")
        message = {key: message[key] for key in keys if message.get(key)}
    raw = json.dumps(message, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.blake2b(raw.encode("utf-8", "replace"), digest_size=16).digest()


LIVE_COMPACT_L1_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "live_compact_context",
        "description": (
            "Read exact archived lines from Live Compact L1 shadow items "
            "(action='read', target='ingress:<id>' or '<toolCallId>', optional "
            "offset/limit/query) or search across ALL archived tool outputs in "
            "one call with exact match counts (action='grep_all', query='...' "
            "or queries=[...])."
        ),
        "parameters": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["read", "grep_all"]},
                "target": {
                    "type": "string",
                    "description": "Shadow target such as 'ingress:<tool_call_id>' or '<tool_call_id>'.",
                },
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
                "query": {"type": "string"},
                "queries": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
}

_EXCLUDED_TOOLS = frozenset({
    "live_compact_context",
    "penro_context",
    "edit",
    "write",
    "todo_write",
    "subagent_run",
    "job_kill",
    "job_list",
})
_FOCUSED_TOOLS = frozenset({
    "search",
    "read_file",
    "read",
    "view_file",
    "grep",
    "find",
    "test",
    "replace",
    "edit_file",
    "apply_patch",
    "write_file",
})
_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking", "thought", "thoughts")


def _coerce_pos_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value if value > 0 else 0
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value > 0 else 0
    if isinstance(value, str):
        try:
            v = int(float(value.strip()))
            return v if v > 0 else 0
        except (ValueError, OverflowError):
            return 0
    return 0


_CLIENT_LC_MARKER_RE = re.compile(
    r"\[shadow:(?:ingress|cut|fold):[A-Za-z0-9._-]+\]"
    r"|<live_compact_notice>[\s\S]*?</live_compact_notice>"
    r"|<penro_directory>"
)
_DIAGNOSTIC_RE = re.compile(
    r"error\b|exception\b|\b(?:fail(?:ed)?|fatal|panic:|traceback|TS\d+|HTTP [45]\d\d)",
    re.IGNORECASE,
)
_FAILURE_START_RE = re.compile(r"^(?:FAILED |Traceback |E +\w+Error)", re.MULTILINE)
_TIER1_CRITICAL_RE = re.compile(
    r"\b(?:FATAL|PANIC|CRITICAL|UNCAUGHT|SEGFAULT|SIGSEGV|OOM|OOMKilled|CrashLoopBackOff|"
    r"ImagePullBackOff|OutOfMemory(?:Error)?|MemoryPoolExhausted|Traceback|KeyError|"
    r"RuntimeError|TypeError|AttributeError|AssertionError|ZeroDivisionError|"
    r"ConnectionRefusedError|SocketTimeoutException|PoisonError|CLUSTERDOWN|NXDOMAIN|"
    r"RESOURCE_EXHAUSTED|DEADLOCK(?:_DETECTED)?|FAILED|exit[_\s]?code\s*[=:]\s*[1-9])\b"
    r"|\bHTTP(?:/[\d.]+)?\s+[45]\d\d\b|\bRetry-After\s*:"
    r"|^\s*(?:DROP\s+(?:INDEX|TABLE|VIEW|COLUMN|CONSTRAINT|DATABASE)"
    r"|ALTER\s+TABLE\b.*(?:DROP|NOT\s+NULL|TYPE|RENAME)|TRUNCATE\s+TABLE"
    r"|DELETE\s+FROM\s+\w+\s*;)\b"
    r"|must be replaced|will be destroyed"
    r"|【?(?:严重异常|重大障害|致命|崩溃|报错|失败|阻断|故障|核心告警|치명적|오류|KRITISCH|FEHLER|FALLO_CRITICO|СБОЙ|ОШИБКА)】?",
    re.IGNORECASE,
)
_CAUGHT_SOFT_RE = re.compile(r"\b(?:caught|handled|recovered|ignored|suppressed|retrying)\b", re.IGNORECASE)
_TIER2_STRUCTURAL_RE = re.compile(
    r"\b(?:SUMMARY|BENCHMARK_SUMMARY|ALERT|OVERRIDE|CONFIG_CHANGED|RELOAD(?:ED)?|"
    r"DEPRECATED|ANOMALY|ROLLBACK|EXCEEDED|P99|BREAKING|RECALLED|EXPIRED|MISMATCH|"
    r"Caused by:|Seq Scan)\b"
    r"|【?(?:配置变更|構成変更|破坏性变更|变更|调整|降级|已降级|告警|异常|风险|结论|覆盖|撤销|禁止|긴급조치|差额)】?",
    re.IGNORECASE,
)
_DIFF_SEC_RE = re.compile(
    r"(?:verify\s*=\s*False|\beval\s*\(|\bexec\s*\(|shell\s*=\s*True|pickle\.loads|"
    r"InsecureSkipVerify\s*:\s*true|privileged\s*:\s*true|0\.0\.0\.0/0|strcpy\s*\(|"
    r"unsafe\s*\{|Access-Control-Allow-Credentials.*true|AWS_SECRET_ACCESS_KEY|"
    r"ADMIN_API_KEY|ssl_verify\s*[:=]\s*false|tls_verify\s*[:=]\s*false|"
    r"chmod\s+777|password\s*=\s*[\"'][^\"']+[\"']|f[\"']SELECT\s)",
    re.IGNORECASE,
)
_TIER3_WARN_RE = re.compile(r"\b(?:WARN(?:ING)?|TIMEOUT|RETRY(?:ING)?|ValueError|Exception)\b|警告|超时", re.IGNORECASE)
_KV_ASSIGN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*(?:=|:)\s*([^\s,;'\x22`\]})]+)")
_METRIC_KV_RE = re.compile(
    r"\b(?:ms|sec|celsius|temp|latency|p99|rev|revenue|bytes|rate|lag|depth|queue|vram|mem|mib|rows)\w*\s*[=:]\s*(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_METRIC_TRAIL_RE = re.compile(r"(?:[\t,}\s])(-?\d+(?:\.\d+)?)\s*$")
_DIFF_FILE_RE = re.compile(r"^(?:\+\+\+ b/|diff --git a/\S+ b/)(.+)$")
_SECTION_RE = re.compile(r"^\s*(?:\[([^\]]+)\]|([a-zA-Z0-9_.-]+):\s*)$")
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z_][a-z0-9_]{3,}")
_PY_HEADER_RE = re.compile(r"^===== ([^\n]{1,200}\.py) =====$")
_PY_DEF_RE = re.compile(r"^\s*(?:async\s+)?(class|def)\s+([A-Za-z_]\w{0,95})\s*[(\[:]")
_FAIL_BLOCK_RE = re.compile(
    r"^(?:_{3,}\s+\S+|FAILED\s+\S+|E\s+assert\b|E\s+\w+Error\b|AssertionError:|"
    r"Expected:|Actual:|got:|want:)",
    re.IGNORECASE,
)


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 1
    return max(1, math.ceil(len(text.encode("utf-8", errors="replace")) / 3.2))


def extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    if not isinstance(msg, dict):
        return 1
    total = 4
    content = msg.get("content")
    if isinstance(content, str):
        total += estimate_text_tokens(content)
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                total += estimate_text_tokens(str(block))
            elif block.get("type") == "text":
                total += estimate_text_tokens(str(block.get("text", "")))
            elif block.get("type") in ("image_url", "image"):
                total += 256
            else:
                total += estimate_text_tokens(json.dumps(block, ensure_ascii=False))
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                total += estimate_text_tokens(str(fn.get("name", "")))
                total += estimate_text_tokens(str(fn.get("arguments", ""))) + 8
    return max(1, total)


def derive_session_id(headers: dict[str, str], body: dict[str, Any]) -> str:
    lower_headers = {k.lower(): v for k, v in (headers or {}).items()}
    explicit = lower_headers.get("x-session-id") or lower_headers.get("x-kvmem-session")
    if explicit and re.fullmatch(r"[a-zA-Z0-9._-]{3,80}", str(explicit).strip()):
        return str(explicit).strip()
    owner = body.get("kvmem", {}) if isinstance(body, dict) else {}
    if isinstance(owner, dict) and isinstance(owner.get("conversation_id"), str) and owner["conversation_id"]:
        return "owner-" + hashlib.sha256(owner["conversation_id"].encode()).hexdigest()[:24]
    messages = body.get("messages") if isinstance(body, dict) else None
    parts = []
    if isinstance(messages, list):
        for msg in messages[:2]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", ""))
            content = msg.get("content", "")
            raw = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            # Hash head + tail + length of the first 2 messages: stable across turns 1..N
            # while avoiding collisions when coding-agent sessions share long identical headers.
            snippet = f"{raw[:4096]}|{raw[-512:]}|len={len(raw)}"
            parts.append(f"{role}:{snippet}")
    seed = "|".join(parts) or "default"
    return "kv-" + hashlib.sha256(seed.encode("utf-8", errors="replace")).hexdigest()[:16]


def _normalize_template(line: str) -> str:
    line = _HEX_RE.sub("#", line)
    line = _NUM_RE.sub("#", line)
    line = _WS_RE.sub(" ", line).strip()
    return line[:96]


def _extract_metric_num(line: str) -> float | None:
    m = _METRIC_KV_RE.search(line)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    m = _METRIC_TRAIL_RE.search(line)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _structured_preview(text: str, lines: list[str]) -> str | None:
    stripped = text.lstrip()
    if not stripped or stripped[0] not in "[{":
        return None

    def sample(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)[:500]

    def keys(obj: dict[str, Any]) -> str:
        return ", ".join(list(obj.keys())[:32])[:500]

    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            first = sample(obj[0]) if obj else "null"
            last = sample(obj[-1]) if obj else "null"
            return f"JSON array ({len(obj)})\nFirst: {first}\nLast: {last}"
        if isinstance(obj, dict):
            return f"JSON object keys: {keys(obj)}\nSample: {stripped[:1000]}"
    except Exception:
        pass

    records = [s for s in lines if s.strip()]
    if len(records) < 2:
        return None
    try:
        first_obj = json.loads(records[0])
        if not isinstance(first_obj, dict):
            return None
        sample_records = records[:16] + records[-16:]
        for item in sample_records:
            if not item.lstrip().startswith("{"):
                return None
            json.loads(item)
        return (
            f"NDJSON ({len(records)} records) keys: {keys(first_obj)}\n"
            f"First: {records[0][:700]}\nLast: {records[-1][:700]}"
        )
    except Exception:
        return None


def _excerpt_preview(lines: list[str]) -> str:
    head = "\n".join(lines[:30])[:1500]
    tail = "\n".join(lines[-35:])[-1750:]
    parts = [head]
    err_idx = next((idx for idx, line in enumerate(lines) if _DIAGNOSTIC_RE.search(line)), -1)
    if err_idx >= 0:
        m = _DIAGNOSTIC_RE.search(lines[err_idx])
        at = m.start() if m else 0
        parts.append(f"[first error @ line {err_idx + 1}] {lines[err_idx][max(0, at - 150):at + 450]}")
    if len(lines) > 65:
        parts.append(f"[omitted lines 31–{len(lines) - 35}, edges may be clipped]")
    else:
        parts.append("[middle omitted]")
    parts.append(tail)
    return "\n".join(parts)


def _scan_json_anomalies(raw_text: str) -> list[str]:
    stripped = raw_text.lstrip()
    if not stripped or stripped[0] not in "[{":
        return []
    try:
        parsed = json.loads(raw_text)
    except Exception:
        return []

    arrays: list[tuple[str, list[dict[str, Any]]]] = []

    def visit(node: Any, path: str, depth: int) -> None:
        if depth > 5:
            return
        if isinstance(node, list):
            if len(node) >= 6 and all(isinstance(x, dict) for x in node):
                arrays.append((path, node))
            return
        if isinstance(node, dict):
            for k, v in node.items():
                visit(v, f"{path}.{k}" if path else str(k), depth + 1)

    visit(parsed, "", 0)
    findings: list[str] = []
    for path, items in arrays:
        n = len(items)
        key_counts: dict[str, dict[str, int]] = {}
        for item in items:
            for k, v in item.items():
                if not isinstance(v, (bool, int, float, str)):
                    continue
                counts = key_counts.setdefault(k, {})
                sv = str(v)
                counts[sv] = counts.get(sv, 0) + 1
        flagged: dict[int, list[str]] = {}
        for k, counts in key_counts.items():
            if len(counts) < 2:
                continue
            max_count = max(counts.values())
            if max_count / n < 0.8:
                continue
            for idx, item in enumerate(items):
                if k not in item:
                    continue
                c = counts.get(str(item[k]), 0)
                if c / n <= 0.15:
                    flagged.setdefault(idx, []).append(f"{k}={json.dumps(item[k], ensure_ascii=False)}")
        for idx, diffs in flagged.items():
            if len(findings) >= 5:
                break
            item = items[idx]
            id_key = "id"
            id_val = None
            for cand in ("name", "id", "cluster_id", "service", "key", "host", "endpoint"):
                if cand in item:
                    id_key = cand
                    id_val = item[cand]
                    break
            if id_val is None:
                id_val = next((v for v in item.values() if isinstance(v, str)), f"#{idx}")
            findings.append(
                f"  [json-outlier @ {path or 'root'}[{idx}] {id_key}={json.dumps(id_val, ensure_ascii=False)}] {', '.join(diffs)}"
            )
    return findings


def _scan_minified_anomalies(raw_text: str) -> list[str]:
    text = raw_text.replace("><", ">\n<").replace(";", ";\n").replace(" | ", "\n| ")
    chunks = [s.strip() for s in text.split("\n") if s.strip()]
    if len(chunks) < 10:
        return []
    tpl_counts: dict[str, int] = {}
    for c in chunks:
        t = _normalize_template(c)
        tpl_counts[t] = tpl_counts.get(t, 0) + 1
    top3_sum = sum(sorted(tpl_counts.values(), reverse=True)[:3])
    repetitive = (top3_sum / len(chunks)) >= 0.65
    hits: list[str] = []
    for idx, c in enumerate(chunks):
        if len(hits) >= 5:
            break
        t = _normalize_template(c)
        is_rare = repetitive and tpl_counts.get(t, 0) <= 2 and 2 < idx < len(chunks) - 2
        if _TIER1_CRITICAL_RE.search(c) or _DIFF_SEC_RE.search(c) or _TIER2_STRUCTURAL_RE.search(c) or is_rare:
            hits.append(f"  [minified-anomaly @ seg#{idx + 1}] {c[:220]}")
    return hits


def _repair_preview(raw_text: str, question: str, cap: int = 5200) -> str:
    if not question or len(raw_text) < 9000:
        return ""
    terms = set(_WORD_RE.findall(question[-12000:].lower()))
    if not terms:
        return ""
    groups: list[dict[str, Any]] = []
    for line in raw_text.split("\n"):
        m = _PY_HEADER_RE.match(line)
        if m:
            groups.append({"path": m.group(1), "lines": [], "selected": []})
            continue
        if groups:
            groups[-1]["lines"].append(line)
    if not groups or len(groups) > 20:
        return ""
    candidates: list[tuple[float, dict[str, Any], int]] = []
    for g in groups:
        spans: list[tuple[float, int]] = []
        for idx, line in enumerate(g["lines"]):
            words = set(_WORD_RE.findall(line.lower()))
            score = 0.0
            for w in words:
                if w in terms:
                    score += 5.0 if "_" in w else min(3.0, len(w) / 4.0)
            if score == 0.0:
                continue
            if re.search(r"\b(?:class|def)\s+", line):
                score *= 1.6
            spans.append((score, idx))
        spans.sort(key=lambda x: x[0], reverse=True)
        if spans:
            spans[0] = (spans[0][0] + 100.0, spans[0][1])
        for score, idx in spans[:24]:
            candidates.append((score, g, idx))
    candidates.sort(key=lambda x: x[0], reverse=True)
    result = ""
    for _, g, idx in candidates:
        if any(abs(idx - j) < 11 for j in g["selected"]):
            continue
        excerpt_lines = g["lines"][max(idx - 4, 0):idx + 7]
        block = "\n" + g["path"] + "\n" + "\n".join(excerpt_lines) + "\n"
        if len(block) > 1300 or len(result) + len(block) + 100 > cap:
            continue
        g["selected"].append(idx)
        result += block
    if not result:
        return ""
    return "[Source excerpts selected by terms in the request. Verify exact text before editing.]" + result


def _failure_fidelity_snippets(lines: list[str], cap: int = 1600) -> str:
    """Preserve exact failing test assertions / inputs from omitted middle (D2 fidelity)."""
    if len(lines) <= 65:
        return ""
    mid_start = min(30, len(lines))
    mid_end = max(mid_start, len(lines) - 35)
    blocks: list[str] = []
    total_len = 0
    idx = mid_start
    while idx < mid_end and len(blocks) < 4:
        if _FAIL_BLOCK_RE.match(lines[idx]):
            chunk = "\n".join(f"  L{j + 1}: {lines[j][:220]}" for j in range(idx, min(idx + 6, mid_end)))
            if total_len + len(chunk) > cap:
                break
            blocks.append(chunk)
            total_len += len(chunk)
            idx += 6
        else:
            idx += 1
    if not blocks:
        return ""
    return "[KVMem-L1 failing-test exact excerpts]:\n" + "\n---\n".join(blocks)


def build_enhanced_ingress_addendum(raw_text: str, repair_query: str = "") -> str:
    """Build domain-general KVMem-L1+++ preview highlights for omitted middle lines."""
    if repair_query:
        rp = _repair_preview(raw_text, repair_query)
        if rp:
            return rp

    json_findings = _scan_json_anomalies(raw_text)
    lines = raw_text.split("\n")
    minified_findings = (
        _scan_minified_anomalies(raw_text)
        if not json_findings and len(lines) <= 65 and len(raw_text) > 3000
        else []
    )
    if len(lines) <= 65 and not json_findings and not minified_findings:
        return ""

    mid_start = min(30, len(lines))
    mid_end = max(mid_start, len(lines) - 35)

    head_kv: dict[str, str] = {}
    for line in lines[:min(30, len(lines))]:
        for m in _KV_ASSIGN_RE.finditer(line):
            key, val = m.group(1), m.group(2)
            if not re.fullmatch(r"(?:status|latency_ms|ms|ts|time|id|req|seq|step)", key, re.IGNORECASE):
                head_kv[key] = val

    sample_nums: list[float] = []
    if len(lines) > 65:
        edge_lines = lines[:30] + lines[-35:]
        for line in edge_lines:
            v = _extract_metric_num(line)
            if v is not None and math.isfinite(v):
                sample_nums.append(v)
    sample_nums.sort()
    median = sample_nums[len(sample_nums) // 2] if len(sample_nums) >= 6 else None
    all_non_neg = len(sample_nums) >= 6 and sample_nums[0] >= 0

    mid_len = max(0, mid_end - mid_start)
    mid_tpl_counts: dict[str, int] = {}
    if mid_len >= 40:
        for i in range(mid_start, mid_end):
            t = _normalize_template(lines[i])
            if len(t) >= 6:
                mid_tpl_counts[t] = mid_tpl_counts.get(t, 0) + 1
    top3_mid = sum(sorted(mid_tpl_counts.values(), reverse=True)[:3])
    is_repetitive_middle = mid_len >= 40 and (top3_mid / mid_len) >= 0.65

    current_diff_file: str | None = None
    current_section: str | None = None
    for i in range(mid_start):
        dm = _DIFF_FILE_RE.match(lines[i])
        if dm:
            current_diff_file = dm.group(1).strip()
        sm = _SECTION_RE.match(lines[i])
        if sm:
            current_section = sm.group(1) or sm.group(2)

    tier1: list[tuple[int, str]] = []
    tier2: list[tuple[int, str]] = []
    rare_anomalies: list[tuple[int, str]] = []
    tier3_map: dict[str, dict[str, Any]] = {}
    overrides: dict[str, dict[str, Any]] = {}

    warn_count = 0
    error_count = 0
    summary_count = 0

    for i in range(mid_start, mid_end):
        line = lines[i]
        dm = _DIFF_FILE_RE.match(line)
        if dm:
            current_diff_file = dm.group(1).strip()
        sm = _SECTION_RE.match(line)
        if sm:
            current_section = sm.group(1) or sm.group(2)

        if re.search(r"\bWARN(?:ING)?\b|警告", line, re.IGNORECASE):
            warn_count += 1
        if re.search(r"\b(?:ERROR|FATAL|FAILED|CRITICAL|Traceback|KeyError)\b|严重|失败|报错", line, re.IGNORECASE):
            error_count += 1
        if re.search(r"\b(?:SUMMARY|ALERT|OVERRIDE|CONFIG_CHANGED)\b|配置变更|告警", line, re.IGNORECASE):
            summary_count += 1

        if head_kv:
            for km in _KV_ASSIGN_RE.finditer(line):
                k, v = km.group(1), km.group(2)
                if k in head_kv and head_kv[k] != v:
                    overrides[k] = {
                        "line_idx": i,
                        "old_val": head_kv[k],
                        "new_val": v,
                        "section": current_section,
                        "line": line,
                    }

        num_val = _extract_metric_num(line)
        is_num_outlier = num_val is not None and (
            (median is not None and median > 0 and num_val >= max(median * 3.5, median + 100.0))
            or (all_non_neg and num_val < 0)
        )

        if _TIER1_CRITICAL_RE.search(line) and not _CAUGHT_SOFT_RE.search(line):
            if len(tier1) < 12:
                snippet = line[:200]
                extras = []
                for j in range(i + 1, min(i + 4, mid_end)):
                    nxt = lines[j].strip()
                    if re.match(
                        r"^(?:Retry-After|X-|Error|KeyError|RuntimeError|MemoryPool|Caused by:|Filter:|exit|caused by|goroutine|#|~|\+|-|\s*at\s)",
                        nxt,
                        re.IGNORECASE,
                    ):
                        extras.append(nxt[:95])
                if extras:
                    snippet += " | " + " ; ".join(extras)
                tier1.append((i, f"  [critical @ L{i + 1}] {snippet}"))
        elif _DIFF_SEC_RE.search(line):
            if len(tier2) < 10:
                ctx_str = f" in {current_diff_file}" if current_diff_file else ""
                tier2.append((i, f"  [sec @ L{i + 1}{ctx_str}] {line[:200]}"))
        elif _TIER2_STRUCTURAL_RE.search(line):
            if len(tier2) < 10:
                tier2.append((i, f"  [salient @ L{i + 1}] {line[:200]}"))
        elif is_num_outlier:
            if len(tier2) < 10:
                tier2.append((i, f"  [outlier @ L{i + 1}] {line[:200]}"))
        elif is_repetitive_middle and mid_tpl_counts.get(_normalize_template(line), 99) <= 2:
            if len(_normalize_template(line)) >= 8 and len(rare_anomalies) < 8:
                rare_anomalies.append((i, f"  [rare-line @ L{i + 1}] {line[:200]}"))
        elif _TIER3_WARN_RE.search(line):
            tpl = _normalize_template(line)
            existing = tier3_map.get(tpl)
            if existing is not None:
                existing["count"] += 1
            elif len(tier3_map) < 6:
                tier3_map[tpl] = {"line_idx": i, "text": line[:190], "count": 1}

    override_items = []
    for k, o in list(overrides.items())[:4]:
        sec = f" [{o['section']}]" if o["section"] else ""
        override_items.append((
            o["line_idx"],
            f"  [override @ L{o['line_idx'] + 1}{sec}] {k}={o['new_val']} (was {o['old_val']} in head) | {o['line'][:130]}",
        ))

    max_highlights = 9
    chosen: list[tuple[int, str]] = []
    used_lines: set[int] = set()

    def push_unique(item: tuple[int, str]) -> None:
        if len(chosen) >= max_highlights or item[0] in used_lines:
            return
        used_lines.add(item[0])
        chosen.append(item)

    for item in override_items:
        push_unique(item)
    for item in tier1:
        push_unique(item)
    for item in tier2:
        push_unique(item)
    for item in rare_anomalies:
        push_unique(item)
    for rec in tier3_map.values():
        suffix = f" (x{rec['count']} similar)" if rec["count"] > 1 else ""
        push_unique((rec["line_idx"], f"  [warn @ L{rec['line_idx'] + 1}] {rec['text']}{suffix}"))
    chosen.sort(key=lambda x: x[0])

    out: list[str] = []
    if json_findings:
        out.append(f"[KVMem-L1 JSON structural outliers ({len(json_findings)} found)]:")
        out.extend(json_findings)
    if minified_findings:
        out.append(f"[KVMem-L1 minified-payload anomalies ({len(minified_findings)} found)]:")
        out.extend(minified_findings)
    if chosen:
        out.append(f"[KVMem-L1 omitted-middle highlights ({len(chosen)} shown, severity & rarity ranked)]:")
        out.extend(text for _, text in chosen)
    fail_block = _failure_fidelity_snippets(lines)
    if fail_block:
        out.append(fail_block)
    if len(lines) > 65 or minified_findings or json_findings:
        out.append(
            f"[KVMem-L1 guard: {len(lines)} lines | middle_counts: err={error_count}, warn={warn_count}, "
            f"summary={summary_count}, overrides={len(overrides)}. "
            "If the exact facts needed are ALREADY verbatim in the preview or highlights above, answer directly "
            "without extra tool calls. Only call live_compact_context({\"action\":\"grep_all\",\"query\":\"...\"}) "
            "when you need exact global counts or details not shown above.]"
        )
    return "\n".join(out)


class _L1Session:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.synced_client_count = 0
        self.client_revisions: list[bytes] = []
        self.messages: list[dict[str, Any]] = []
        self.tool_call_index: dict[str, dict[str, Any]] = {}
        self.archives: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.archive_bytes = 0
        self.failure_keys: set[bytes] = set()
        self.seen_recalls: set[str] = set()
        self.repair_query = ""
        self.ingress_offloads = 0
        self.ingress_saved_tokens = 0
        self.recall_count = 0
        self.stand_down_count = 0
        self.last_used = time.monotonic()


class LiveCompactL1Plugin:
    """KVMem Built-in Plugin #1: Layer-1-only Live Compact (Ingress Offload + Shadow Recall)."""

    name = "live-compact"

    def __init__(
        self,
        *,
        kvmem_budget: int = 0,
        kvmem_reserve: int = 0,
        kvmem_budget_guard: bool = True,
        adaptive_l1: bool = True,
        enhanced_ingress: bool = True,
        failure_evidence: bool = False,
        delayed_evidence: bool = False,
        focused_evidence: bool = False,
        ingress_min_tokens: int = 1200,
        always_offload_tokens: int = 3500,
        max_sessions: int = 64,
        max_archive_bytes_per_session: int = 32 * 1024 * 1024,
    ) -> None:
        self.context_limit = 0
        self.kvmem_budget = max(0, int(kvmem_budget))
        self.kvmem_reserve = max(0, int(kvmem_reserve))
        self.kvmem_budget_guard = bool(kvmem_budget_guard)
        self.adaptive_l1 = bool(adaptive_l1)
        self.enhanced_ingress = bool(enhanced_ingress)
        self.failure_evidence = bool(failure_evidence)
        self.delayed_evidence = self.failure_evidence and bool(delayed_evidence)
        self.focused_evidence = self.delayed_evidence and bool(focused_evidence)
        self._evidence_tokens = 0
        self._evidence_packets = 0
        self.ingress_min_tokens = max(256, int(ingress_min_tokens))
        self.always_offload_tokens = max(self.ingress_min_tokens, int(always_offload_tokens))
        self.max_sessions = max(4, int(max_sessions))
        self.max_archive_bytes_per_session = max(1024 * 1024, int(max_archive_bytes_per_session))

        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _L1Session] = OrderedDict()
        self._total_requests = 0
        self._total_stand_downs = 0
        self._total_deferred = 0
        self._total_offloads = 0
        self._total_saved_tokens = 0
        self._total_recalls = 0

    def on_stop(self) -> None:
        """Release all session-local archives when the gateway retires this plugin."""
        with self._lock:
            self._sessions.clear()

    def on_abort(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def on_props(self, props: dict[str, Any]) -> None:
        if not isinstance(props, dict):
            return
        kvmem = props.get("kvmem") if isinstance(props.get("kvmem"), dict) else {}
        gen = (
            props.get("default_generation_settings")
            if isinstance(props.get("default_generation_settings"), dict)
            else {}
        )
        budget = 0
        for cand in (
            kvmem.get("budget_tokens"),
            kvmem.get("budget"),
            kvmem.get("selected_tokens"),
            kvmem.get("history_budget"),
            gen.get("kvmem_budget"),
            props.get("budget"),
        ):
            budget = _coerce_pos_int(cand)
            if budget > 0:
                break
        reserve = 0
        for cand in (
            kvmem.get("reserve_tokens"),
            kvmem.get("gen_reserve"),
            gen.get("kvmem_gen_reserve"),
            props.get("gen_reserve"),
        ):
            reserve = _coerce_pos_int(cand)
            if reserve > 0:
                break
        context_limit = _coerce_pos_int(gen.get("n_ctx")) or _coerce_pos_int(props.get("n_ctx"))
        with self._lock:
            if context_limit:
                self.context_limit = context_limit
            if budget > 0:
                self.kvmem_budget = budget
            if reserve > 0:
                self.kvmem_reserve = reserve

    def _get_or_create_session(self, session_id: str) -> _L1Session:
        session = self._sessions.get(session_id)
        if session is None:
            session = _L1Session(session_id)
            self._sessions[session_id] = session
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        else:
            self._sessions.move_to_end(session_id)
        session.last_used = time.monotonic()
        return session

    def _request_session(self, ctx: dict[str, Any]) -> _L1Session:
        # Pin the same object across private tool rounds, even if the LRU fills.
        # Overlapping requests rebuild from their own complete client history
        # and must not mutate or evict the retained branch.
        if "_l1_session" not in ctx:
            owner = ctx["session_id"]
            ctx["_l1_session"] = _L1Session(owner) if ctx.get("isolated") else self._get_or_create_session(owner)
        return ctx["_l1_session"]

    def _client_already_runs_live_compact(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> bool:
        for tool in tools:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(fn, dict) and fn.get("name") in ("live_compact_context", "penro_context"):
                return True
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") in ("system", "developer"):
                continue
            text = extract_text_from_content(msg.get("content"))
            if _CLIENT_LC_MARKER_RE.search(text):
                return True
        return False

    def _session_tokens(self, session: _L1Session) -> int:
        return sum(estimate_message_tokens(m) for m in session.messages)

    def _should_offload_tool_text(
        self, session: _L1Session, tool_name: str, raw_text: str, is_error: bool, *, at_limit: bool
    ) -> tuple[bool, int]:
        if tool_name in _EXCLUDED_TOOLS:
            return False, 0
        # Preserve focused, actionable small tool results and concise failure output verbatim.
        if len(raw_text) <= 12000 and (
            tool_name in _FOCUSED_TOOLS or bool(_FAILURE_START_RE.search(raw_text))
        ):
            return False, 0
        tokens = estimate_text_tokens(raw_text)
        floor = max(self.ingress_min_tokens, 2000 if is_error else self.ingress_min_tokens)
        if tokens <= floor:
            return False, tokens
        if not at_limit and self.kvmem_budget_guard and self.kvmem_budget > 0:
            # While well inside KVMem's lossless working set B, scale the low-pressure
            # offload threshold with kvmem_budget so moderate code/tool payloads that fit
            # cleanly inside B stay inline (avoiding unnecessary re-reads on fast-prefill
            # engines like PolyStrata/Qwen4), while genuinely huge dumps (>= 65% of B) or
            # trajectories approaching 75% of B still offload immediately.
            current_tokens = self._session_tokens(session)
            effective_always_offload = max(
                self.always_offload_tokens,
                int(self.kvmem_budget * 0.65),
            )
            if current_tokens + tokens < int(self.kvmem_budget * 0.75) and tokens < effective_always_offload:
                return False, tokens
        return True, tokens

    def _archive_text(self, session: _L1Session, target: str, tool_name: str, tool_args: Any, raw_text: str) -> None:
        encoded_size = len(raw_text.encode("utf-8", errors="replace"))
        if target in session.archives:
            old = session.archives.pop(target)
            session.archive_bytes -= old["bytes"]
        session.archives[target] = {
            "tool": tool_name,
            "args": tool_args,
            "text": raw_text,
            "bytes": encoded_size,
        }
        session.archive_bytes += encoded_size
        while len(session.archives) > 1 and session.archive_bytes > self.max_archive_bytes_per_session:
            _, evicted = session.archives.popitem(last=False)
            session.archive_bytes -= evicted["bytes"]

    def _build_offload_preview(
        self,
        session: _L1Session,
        target: str,
        raw_text: str,
        total_tokens: int,
        is_error: bool,
    ) -> tuple[str, int] | None:
        lines = raw_text.split("\n")
        body = (not is_error and _structured_preview(raw_text, lines)) or _excerpt_preview(lines)

        def make_frame(saved: int) -> str:
            return (
                f"{body}\n[shadow:{target}]\n"
                f"[Live Compact L1 preview: {len(lines)} lines / ~{total_tokens} tokens ({saved} saved). "
                f"Verbatim output archived as {target} — call live_compact_context "
                f'{{"action":"read","target":"{target}","offset":1,"limit":120}} or '
                f'{{"action":"read","target":"{target}","query":"..."}} for omitted lines.]'
            )

        base_preview = make_frame(max(0, total_tokens - estimate_text_tokens(make_frame(total_tokens))))
        addendum = build_enhanced_ingress_addendum(raw_text, session.repair_query) if self.enhanced_ingress else ""
        preview = f"{base_preview}\n{addendum}" if addendum else base_preview
        cost = estimate_text_tokens(preview)
        if cost >= total_tokens:
            return None
        return preview, max(0, total_tokens - cost)

    @staticmethod
    def _index_assistant_tool_calls(session: _L1Session, msg: dict[str, Any]) -> None:
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            return
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id")
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            if tc_id:
                session.tool_call_index[str(tc_id)] = {
                    "name": str(fn.get("name") or tc.get("name") or tc.get("tool_name") or "shell"),
                    "arguments": fn.get("arguments", "{}"),
                }

    def _at_context_limit(self, messages: list[dict[str, Any]], completion_limit: Any) -> bool:
        if not (self.context_limit and self.kvmem_budget_guard and self.kvmem_budget):
            return False
        if not any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
            return False
        output = _coerce_pos_int(completion_limit)
        return sum(estimate_message_tokens(m) for m in messages) + output >= self.context_limit

    def _sync_client_messages(
        self, session: _L1Session, client_messages: list[dict[str, Any]], state: dict[str, Any], completion_limit: Any
    ) -> list[dict[str, Any]]:
        # Every externally visible message participates, including later tool
        # results. A same-length edit in a branch must invalidate all archives.
        fingerprints = [revision(m) for m in client_messages]
        changed = fingerprints[:session.synced_client_count] != session.client_revisions
        # A later turn can push a deferred log over the context limit. Only
        # replay a still-inline or edited history. Replaying an unchanged
        # archived prefix would discard the private tool rounds.
        at_limit = (changed or not session.archives) and self._at_context_limit(client_messages, completion_limit)
        if changed or at_limit:
            # Clients may replace an empty reply with display text before continuing.
            # Rebuild the history and discard all old archives even then. Retain
            # only packet deduplication keys when the preceding prefix is identical.
            end = session.synced_client_count
            empty_reply_replaced = (
                end > 1 and len(client_messages) > end
                and session.client_revisions[-1] == revision({"role": "assistant"})
                and isinstance(client_messages[end - 1], dict)
                and client_messages[end - 1].get("role") == "assistant"
                and not client_messages[end - 1].get("tool_calls")
                and fingerprints[:end - 1] == session.client_revisions[:-1]
            )
            session.synced_client_count = 0
            session.messages.clear()
            session.tool_call_index.clear()
            session.archives.clear()
            session.archive_bytes = 0
            session.seen_recalls.clear()
            if not empty_reply_replaced:
                session.failure_keys.clear()
            session.repair_query = ""
        session.client_revisions = fingerprints

        new_messages = client_messages[session.synced_client_count:]
        start = len(session.messages)
        feedback = ""
        ingress_actions: list[dict[str, Any]] = []

        for raw_msg in new_messages:
            if not isinstance(raw_msg, dict):
                continue
            msg = copy.deepcopy(raw_msg)
            role = msg.get("role")

            if role == "user":
                text = extract_text_from_content(msg.get("content"))
                if text:
                    session.repair_query = text[-12000:]
                    if re.match(r"(?i)^pytest failed\b", text):
                        feedback = text
                    elif feedback:
                        feedback = ""
            elif role == "assistant":
                self._index_assistant_tool_calls(session, msg)
            elif role == "tool":
                call_id = str(msg.get("tool_call_id") or "")
                call_info = session.tool_call_index.get(call_id) or {
                    "name": str(msg.get("name") or "shell"),
                    "arguments": {},
                }
                tool_name = call_info["name"]
                raw_text = extract_text_from_content(msg.get("content"))
                is_error = bool(msg.get("is_error"))
                if tool_name in {"test", "pytest", "shell", "bash", "exec_command", "terminal"}:
                    feedback = raw_text
                if call_id and raw_text:
                    should_offload, total_tokens = self._should_offload_tool_text(
                        session, tool_name, raw_text, is_error, at_limit=at_limit
                    )
                    if should_offload and len(raw_text.encode("utf-8", "replace")) <= self.max_archive_bytes_per_session:
                        target = f"ingress:{call_id}"
                        built = self._build_offload_preview(session, target, raw_text, total_tokens, is_error)
                        if built is not None:
                            preview, saved_tokens = built
                            self._archive_text(session, target, tool_name, call_info.get("arguments"), raw_text)
                            if isinstance(msg.get("content"), list):
                                non_text = [
                                    b for b in msg["content"]
                                    if not (isinstance(b, dict) and b.get("type") == "text") and not isinstance(b, str)
                                ]
                                msg["content"] = [{"type": "text", "text": preview}, *non_text]
                            else:
                                msg["content"] = preview
                            session.ingress_offloads += 1
                            session.ingress_saved_tokens += saved_tokens
                            self._total_offloads += 1
                            self._total_saved_tokens += saved_tokens
                            ingress_actions.append({
                                "call_id": call_id,
                                "tool": tool_name,
                                "target": target,
                                "saved_tokens": saved_tokens,
                            })

            session.messages.append(msg)

        if self.failure_evidence and session.archives and new_messages:
            available = 565
            if self.kvmem_budget_guard and self.kvmem_budget:
                available = min(available, self.kvmem_budget - self.kvmem_reserve - self._session_tokens(session))
            cost = recover(
                session, start, feedback, available,
                delayed=self.delayed_evidence, focused=self.focused_evidence,
            )
            if cost:
                state["evidence_tokens"] = cost
                self._evidence_tokens += cost
                self._evidence_packets += 1
        session.synced_client_count = len(client_messages)
        return ingress_actions

    def before_request(self, ctx: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            session = self._request_session(ctx)
            if ctx["internal_round"] == 0:
                self._total_requests += 1
                if self._client_already_runs_live_compact(ctx["messages"], ctx["tools"]):
                    session.stand_down_count += 1
                    self._total_stand_downs += 1
                    return {"stand_down": True, "diagnostics": {"mode": "stand-down"}}
                ingress_actions = self._sync_client_messages(
                    session, ctx["messages"], ctx["state"], ctx.get("completion_limit")
                )
                ctx["state"]["ingress_actions"] = ingress_actions

            # Adaptive L1: before any archive exists there is nothing to recall.
            # Keep original client messages & tools untouched (zero token tax on short chats).
            if self.adaptive_l1 and ctx["internal_round"] == 0 and not session.archives:
                self._total_deferred += 1
                return {
                    "deferred_passthrough": True,
                    "diagnostics": {"ingress_offloads": 0, "deferred_tool": True},
                }

            ctx["messages"] = copy.deepcopy(session.messages)
            has_lc_tool = any(
                isinstance(t, dict) and isinstance(t.get("function"), dict)
                and t["function"].get("name") == "live_compact_context"
                for t in ctx["tools"]
            )
            if not has_lc_tool:
                ctx["tools"] = [*ctx["tools"], copy.deepcopy(LIVE_COMPACT_L1_TOOL_SCHEMA)]

            actions = ctx["state"].get("ingress_actions") or []
            return {
                "diagnostics": {
                    "ingress_offloads": len(actions),
                    "deferred_tool": False,
                    "archives": len(session.archives),
                    "failure_evidence": int(bool(ctx["state"].get("evidence_tokens"))),
                    "evidence_tokens": ctx["state"].get("evidence_tokens", 0),
                }
            }

    def after_response(
        self,
        ctx: dict[str, Any],
        assistant_msg: dict[str, Any],
        _normalized_usage: dict[str, int] | None,
        _raw_usage: dict[str, Any] | None,
    ) -> None:
        with self._lock:
            session = self._request_session(ctx)
            tool_calls = assistant_msg.get("tool_calls") if isinstance(assistant_msg, dict) else None
            is_internal_lc = (
                isinstance(tool_calls, list)
                and len(tool_calls) > 0
                and all(
                    isinstance(tc, dict)
                    and isinstance(tc.get("function"), dict)
                    and tc["function"].get("name") == "live_compact_context"
                    for tc in tool_calls
                )
            )
            msg_copy = copy.deepcopy(assistant_msg)
            # Strip model thinking/reasoning fields across all backends/families before
            # persisting into cross-turn history (raw client response keeps them intact).
            for rk in _REASONING_KEYS:
                msg_copy.pop(rk, None)
            self._index_assistant_tool_calls(session, msg_copy)
            session.messages.append(msg_copy)
            if is_internal_lc:
                ctx["state"]["last_assistant_index"] = len(session.messages) - 1
            else:
                ctx["state"]["last_assistant_index"] = None
                session.synced_client_count += 1
                session.client_revisions.append(revision(msg_copy))

    def on_tool_call(self, ctx: dict[str, Any], tool_call: dict[str, Any]) -> dict[str, Any]:
        fn = tool_call.get("function") if isinstance(tool_call, dict) else None
        if not isinstance(fn, dict) or fn.get("name") != "live_compact_context":
            return {"handled": False}

        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(str(raw_args or "{}"))
            except Exception:
                args = {}

        with self._lock:
            session = self._request_session(ctx)
            is_error = False
            try:
                if not isinstance(args, dict):
                    raise ValueError("live_compact_context arguments must be a JSON object")
                action = args.get("action")
                recall_sig = json.dumps(
                    {
                        "a": action,
                        "t": args.get("target"),
                        "o": args.get("offset"),
                        "l": args.get("limit"),
                        "q": args.get("query"),
                        "qs": args.get("queries"),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                if recall_sig in session.seen_recalls:
                    result_obj = {
                        "action": action,
                        "duplicate": True,
                        "note": (
                            "This exact shadow query was already returned earlier in this session. "
                            "Use the previous output above or request a different offset/query."
                        ),
                    }
                elif action == "grep_all":
                    result_obj = self._exec_grep_all(session, args)
                    session.seen_recalls.add(recall_sig)
                elif action == "read":
                    result_obj = self._exec_read(session, args)
                    session.seen_recalls.add(recall_sig)
                else:
                    raise ValueError(f"Unsupported L1 action: {action!r} (only 'read' and 'grep_all' are enabled)")
                result_text = json.dumps(result_obj, ensure_ascii=False)
                session.recall_count += 1
                self._total_recalls += 1
            except Exception as exc:
                is_error = True
                result_text = json.dumps({"error": str(exc)}, ensure_ascii=False)

            tool_msg = {
                "role": "tool",
                "tool_call_id": tool_call.get("id", ""),
                "name": "live_compact_context",
                "content": result_text,
            }
            if is_error and ctx["state"].get("last_assistant_index") is not None:
                # Roll back failed internal assistant call so it never pollutes visible history.
                idx = ctx["state"]["last_assistant_index"]
                if 0 <= idx < len(session.messages):
                    del session.messages[idx:]
                ctx["state"]["last_assistant_index"] = None
            else:
                session.messages.append(tool_msg)

            return {"handled": True, "content": result_text, "is_error": is_error}

    def _exec_read(self, session: _L1Session, args: dict[str, Any]) -> dict[str, Any]:
        raw_target = str(args.get("target") or "").strip()
        if not raw_target:
            raise ValueError("read requires target (e.g. 'ingress:<tool_call_id>')")
        target = raw_target if raw_target.startswith("ingress:") else f"ingress:{raw_target}"
        rec = session.archives.get(target)
        if rec is None:
            available = list(session.archives.keys())[-10:]
            raise ValueError(f"Archive not found: {target} (available: {available})")
        lines = rec["text"].split("\n")
        query = args.get("query")
        if query:
            q = str(query).lower()
            limit = min(120, max(1, int(args.get("limit") or 40)))
            matched = []
            for idx, line in enumerate(lines):
                if q in line.lower():
                    if len(line) > 320:
                        pos = line.lower().find(q)
                        start = max(0, pos - 120)
                        end = min(len(line), pos + 240)
                        snippet = ("..." if start > 0 else "") + line[start:end] + ("..." if end < len(line) else "")
                    else:
                        snippet = line
                    matched.append(f"L{idx + 1}: {snippet}")
            return {
                "action": "read",
                "target": target,
                "query": str(query),
                "total_lines": len(lines),
                "total_matches": len(matched),
                "content": "\n".join(matched[:limit]) if matched else "(no matches)",
                "truncated": len(matched) > limit,
            }
        offset = max(1, int(args.get("offset") or 1))
        limit = min(250, max(1, int(args.get("limit") or 120)))
        sliced = [f"L{offset + i}: {line}" for i, line in enumerate(lines[offset - 1:offset - 1 + limit])]
        return {
            "action": "read",
            "target": target,
            "offset": offset,
            "limit": limit,
            "total_lines": len(lines),
            "content": "\n".join(sliced) if sliced else "(empty range)",
            "has_more": (offset - 1 + limit) < len(lines),
        }

    def _exec_grep_all(self, session: _L1Session, args: dict[str, Any]) -> dict[str, Any]:
        raw_queries = args.get("queries")
        if isinstance(raw_queries, list) and raw_queries:
            queries = [str(q) for q in raw_queries if str(q)]
        elif args.get("query"):
            queries = [str(args["query"])]
        else:
            raise ValueError("grep_all requires query or queries")
        if not queries:
            raise ValueError("grep_all requires non-empty query")
        limit_per_archive = min(40, max(5, int(args.get("limit") or 15)))
        per_archive = []
        grand_total = 0
        for target, rec in session.archives.items():
            lines = rec["text"].split("\n")
            matched = []
            for idx, line in enumerate(lines):
                lower = line.lower()
                hit_q = next((q for q in queries if q.lower() in lower), None)
                if hit_q is not None:
                    if len(line) > 280:
                        pos = lower.find(hit_q.lower())
                        start = max(0, pos - 120)
                        end = min(len(line), pos + 240)
                        snippet = ("..." if start > 0 else "") + line[start:end] + ("..." if end < len(line) else "")
                    else:
                        snippet = line
                    matched.append(f"L{idx + 1}: {snippet}")
            if matched:
                grand_total += len(matched)
                per_archive.append({
                    "target": target,
                    "total_matches": len(matched),
                    "total_lines": len(lines),
                    "matches": matched[:limit_per_archive],
                    "truncated": len(matched) > limit_per_archive,
                })
        return {
            "action": "grep_all",
            "queries": queries,
            "archives_scanned": len(session.archives),
            "grand_total_matches": grand_total,
            "results": per_archive,
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            sessions_summary = {
                sid: {
                    "messages": len(s.messages),
                    "archives": len(s.archives),
                    "archive_bytes": s.archive_bytes,
                    "ingress_offloads": s.ingress_offloads,
                    "ingress_saved_tokens": s.ingress_saved_tokens,
                    "recalls": s.recall_count,
                    "stand_downs": s.stand_down_count,
                }
                for sid, s in self._sessions.items()
            }
            return {
                "id": self.name,
                "layer": "L1",
                "active": True,
                "adaptive_l1": self.adaptive_l1,
                "kvmem_budget": self.kvmem_budget,
                "kvmem_reserve": self.kvmem_reserve,
                "kvmem_budget_guard": self.kvmem_budget_guard,
                "failure_evidence_enabled": self.failure_evidence,
                "delayed_evidence": self.delayed_evidence,
                "focused_evidence": self.focused_evidence,
                "total_evidence_packets": self._evidence_packets,
                "total_evidence_tokens": self._evidence_tokens,
                "total_requests": self._total_requests,
                "total_deferred": self._total_deferred,
                "total_stand_downs": self._total_stand_downs,
                "total_offloads": self._total_offloads,
                "total_saved_tokens": self._total_saved_tokens,
                "total_recalls": self._total_recalls,
                "active_sessions": len(self._sessions),
                "sessions": sessions_summary,
            }
