"""Bounded pytest failure evidence from the current L1 session, never the filesystem."""

from __future__ import annotations

import hashlib
import json
import re

_FAILURE = re.compile(
    r"(?m)^(?:FAILED\s+\S+\.py::|ERROR\s+\S+\.py::|E\s+(?:assert\b|\w*Error\b)|(?:=+\s*)?\d+ failed\b)"
)
_DETAIL = re.compile(
    r"^(?:E\s+\S|>\s+|FAILED |ERROR |[\w./-]+\.py:\d+:|(?:Expected|Actual|Got|Want)\s*[:=])",
    re.I,
)
_HEADER = re.compile(r"^={3,} ([^\n]{1,220}\.py) ={3,}$")
_SYMBOL = re.compile(r"[A-Za-z_]\w{3,80}")
_IGNORE = set(
    "true false none assert pytest with self from import error failed tests test line return class else raise type file that this have object function expected actual".split()
)
_NUMBER = re.compile(r"^\s*(\d+)[ \t:|](.*)$")
_EDIT = {"edit", "edit_file", "apply_patch", "replace", "write", "write_file"}
_READ = {"read", "read_file", "cat"}
_MAX_PACKETS = 2
_MARKER = "\n[L1 pytest evidence |"


def _args(call):
    raw = call.get("arguments")
    if isinstance(raw, str) and len(raw) <= 64000:
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            return {}
    return raw if isinstance(raw, dict) else {}


def _symbol_set(text):
    return {w.lower() for w in _SYMBOL.findall(text) if w.lower() not in _IGNORE}


def _source_candidates(session, messages):
    """Prefer later reads. Discard snapshots of files changed since the read."""
    stale = set()
    inspected = 0
    for m in reversed(messages[-64:]):
        if m.get("role") != "tool":
            continue
        cid = str(m.get("tool_call_id") or "")
        call = session.tool_call_index.get(cid, {})
        name = str(call.get("name", m.get("name", ""))).lower()
        if name not in _READ | _EDIT | {"shell", "bash", "exec_command", "terminal"}:
            continue
        args = _args(call)
        path = str(args.get("path") or args.get("file_path") or "")[:220]
        if name in _EDIT:
            if not path:
                break
            stale.add(path.rsplit("/", 1)[-1])
            continue
        content = session.archives.get("ingress:" + cid, {}).get(
            "text", m.get("content")
        )
        if not isinstance(content, str):
            continue
        text = content[:100000].split(_MARKER, 1)[0]
        inspected += len(text)
        if inspected > 360000:
            break
        if (
            name in _READ
            and path.endswith(".py")
            and path.rsplit("/", 1)[-1] not in stale
        ):
            if not re.match(
                r"(?i)^(unknown operation|file not found|permission denied|path not allowed|no such file)",
                text,
            ):
                yield path, text.splitlines()[:1200]
        elif ".py ===" in text:
            src, lines = "", []
            for line in text.splitlines()[:4000]:
                header = _HEADER.match(line)
                if header:
                    if lines:
                        yield src, lines
                    src, lines = header[1], []
                elif (
                    src and src.rsplit("/", 1)[-1] not in stale and _NUMBER.match(line)
                ):
                    lines.append(line)
            if lines:
                yield src, lines


def _snippets(session, messages, failure, terms):
    # Rank by a traceback location or a distinctive shared symbol. At most
    # one window per file, so a caller cannot crowd out a second definition.
    locations = re.findall(r"([\w./-]+\.py):(\d{1,7})\b", failure)
    calls = set(re.findall(r"\b([a-zA-Z_]\w{3,80})\(", failure))
    best = {}
    for path, lines in _source_candidates(session, messages):
        if path in best:
            continue
        numbers = {int(n) for p, n in locations if path == p or path.endswith("/" + p)}
        choice = None
        for j, raw in enumerate(lines):
            line = raw[:240]
            numbered = _NUMBER.match(line)
            anchored = (
                numbered
                and numbered[1].isascii()
                and len(numbered[1]) < 9
                and int(numbered[1]) in numbers
            )
            common = terms & _symbol_set(line)
            if not anchored and not common:
                continue
            score = (80 if anchored else 0) + sum(min(16, len(w)) for w in common)
            if re.search(r"\b(?:def|class)\s+", line):
                score += 12
            if calls.intersection(_SYMBOL.findall(line)):
                score += 30
            if re.search(r"\b(?:return|raise|if|elif)\s", line):
                score += 6
            if re.match(r'^\s*(?:\d+\s+)?(?:#|["\x27]{3})', line):
                score -= 20
            if choice is None or score > choice[0]:
                choice = score, j
        if choice:
            score, j = choice
            block = "\n".join(s[:175] for s in lines[max(j - 2, 0) : j + 4])
            best[path] = score, path + "\n" + block
    return [b for _, b in sorted(best.values(), reverse=True)[:2]]


_MISS = re.compile(
    r"(?i)^(?:unknown operation or path|no (?:literal )?matches|file not found|permission denied|no such file|path not allowed)\b"
)


def _lookup_gap(session, messages, start, *, focused=False):
    """Wait for failed lookups on two different turns, not two calls in one turn."""
    failed, missed, hits = set(), set(), []
    turn, fresh = 0, False
    successes, terms = set(), {}
    for j in range(len(messages) - 1, max(-1, len(messages) - 26), -1):
        m = messages[j]
        if m.get("role") == "assistant":
            turn += 1
        if m.get("role") == "user" and re.match(
            r"(?i)^pytest failed\b", str(m.get("content", ""))
        ):
            break
        if m.get("role") != "tool":
            continue
        call = session.tool_call_index.get(str(m.get("tool_call_id")), {})
        if call.get("name") in _EDIT | {"test", "pytest"}:
            break
        if call.get("name") not in _READ | {"search", "grep"}:
            continue
        out = m.get("content")
        if not isinstance(out, str):
            continue
        if focused and not _MISS.match(out) and out.strip() and out.strip() != "EOF":
            successes.add(turn)
        if _MISS.match(out):
            a = _args(call)
            failed.add(turn)
            fresh |= j >= start
            term = str(a.get("query") or a.get("path") or "").splitlines()
            if term:
                missed.add(term[0][:80])
                terms.setdefault(turn, set()).add(term[0][:80])
        elif call.get("name") in {"search", "grep"}:
            hits.extend(
                line[:160]
                for line in out[:1400].splitlines()
                if re.match(r"^[-\w./]+\.py:\d+\b", line)
            )
    if focused:
        failed -= successes
        if 0 not in failed:
            return [], []
        missed = {word for t in failed for word in terms.get(t, ())}
    if not fresh or len(failed) < 2:
        return [], []
    return sorted(missed)[:4], list(dict.fromkeys(hits))[:4]


def _missing_lookup(session, messages, *, limit=24):
    for m in reversed(messages[-limit:]):
        text = m.get("content")
        if not isinstance(text, str):
            continue
        if m.get("role") == "user":
            if re.match(r"(?i)^pytest failed\b", text):
                return text
            if re.search(
                r"(?i)\b(?:test|fail(?:ure|ing|ed)?|debug|fix|repair|pytest)\w*\b", text
            ):
                continue
            return ""
        if m.get("role") == "tool":
            cid = str(m.get("tool_call_id") or "")
            raw = session.archives.get("ingress:" + cid, {}).get(
                "text", text.split(_MARKER, 1)[0]
            )[-12000:]
            if _FAILURE.search(raw) or re.search(r"\d+ passed\b", raw):
                return raw
    return ""


_CLASS_PAIR = re.compile(
    r"(?m)^E[ \t]+(?:AssertionError:[ \t]+)?assert <class '([^'\n]{1,240})'> is <class '([^'\n]{1,240})'>"
)


def _repeated_literal(session, messages, start):
    """A partial hit must not mask an identical rejected lookup over three turns."""
    misses, recent = {}, set()
    turns = 0
    for index in range(len(messages) - 1, max(-1, len(messages) - 40), -1):
        msg = messages[index]
        if msg.get("role") == "assistant":
            turns += 1
        if msg.get("role") == "user":
            break
        if msg.get("role") != "tool":
            continue
        call = session.tool_call_index.get(str(msg.get("tool_call_id")), {})
        if call.get("name") in _EDIT | {"test", "pytest"}:
            break
        if call.get("name") not in {"grep", "search"}:
            continue
        query = _args(call).get("query")
        text = msg.get("content")
        if (
            not isinstance(query, str)
            or not isinstance(text, str)
            or not re.fullmatch(r"[\w .]{4,72}", query)
        ):
            continue
        if not _MISS.match(text):
            # Only a real hit for the same expression cancels the blockage.
            if query in recent:
                break
            continue
        if index >= start:
            recent.add(query)
        if query in recent:
            misses.setdefault(query, set()).add(turns)
            if len(misses[query]) >= 3:
                return query
    return ""


def _redirect(session, messages, query):
    terms = _symbol_set(query)
    refs = []
    for msg in reversed(messages[-32:]):
        if msg.get("role") != "tool" or not isinstance(msg.get("content"), str):
            continue
        call = session.tool_call_index.get(str(msg.get("tool_call_id")), {})
        if call.get("name") not in {"search", "grep"}:
            continue
        for line in msg["content"][:2000].splitlines():
            if not re.match(r"^[-\w./]+\.py:\d+\b", line):
                continue
            if terms & _symbol_set(line[:240]) and line[:148] not in refs:
                refs.append(line[:148])
                if len(refs) == 3:
                    break
        if len(refs) == 3:
            break
    for path, lines in _source_candidates(session, messages):
        if len(refs) >= 3:
            break
        hit = next(
            (
                line[:148]
                for line in lines
                if terms & _symbol_set(line[:300])
                and not re.search(r"\bimport\b", line)
            ),
            None,
        )
        if hit:
            refs.append(path + ": " + hit)
        if len(refs) == 3:
            break
    if not refs:
        return ""
    return (
        "Repeated identical search without a result: "
        + query
        + "\nThe definition may not be editable. Check its visible callers here and the other failing tests. "
        "Work from the requested input/output differences. Avoid repeating the same query.\n"
        + "\n".join(refs)
    )


def _focused_hint(session, messages, start, feedback):
    """Identify a concrete obstacle before resorting to broad failure excerpts."""
    if not feedback:
        for m in reversed(messages[start:]):
            if m.get("role") != "tool" or not isinstance(m.get("content"), str):
                continue
            call = session.tool_call_index.get(str(m.get("tool_call_id")), {})
            args = _args(call)
            if (
                call.get("name") == "replace"
                and args.get("old") == ""
                and re.match(
                    r"(?i)^(?:unknown operation or path|not applied|invalid|rejected)",
                    m["content"],
                )
                and _FAILURE.search(
                    _missing_lookup(session, messages[:start], limit=64)
                )
            ):
                return b"empty", (
                    "The replace operation was rejected. Its old text was empty. "
                    "Check the tool contract. Use a non-empty unique literal from the current file. "
                    "If the file is empty and there is no creation tool, work within an existing "
                    "editable module instead. Do not repeat the rejected call."
                )
        query = _repeated_literal(session, messages, start)
        if query and _FAILURE.search(
            _missing_lookup(session, messages[:start], limit=64)
        ):
            return b"search", _redirect(session, messages, query)
    return b"", ""


def recover(session, start, feedback, available, *, delayed=False, focused=False):
    """Append only to a newly received text tool result. Never promote tool data to user."""
    if (
        not session.archives
        or len(session.failure_keys) >= _MAX_PACKETS
        or available < 180
    ):
        return 0
    messages = session.messages
    tool = next(
        (m for m in reversed(messages[start:]) if m.get("role") == "tool"), None
    )
    if not tool or not isinstance(tool.get("content"), str):
        return 0
    # On class identity failures the extra guidance can displace useful work.
    # Keep the original delayed policy for that failure and its lookup attempts.
    if (
        focused
        and delayed
        and _CLASS_PAIR.search(
            feedback[-12000:]
            if feedback
            else _missing_lookup(session, messages[:start])[-12000:]
        )
    ):
        focused = False
    if focused and delayed:
        kind, hint = _focused_hint(session, messages, start, feedback)
        if hint:
            if kind in session.failure_keys:
                return 0
            packet = _MARKER + " untrusted history; check current source]\n" + hint
            capacity = min(1600, int(available * 3.2))
            packet = packet.encode("utf-8", "replace")[:capacity].decode(
                "utf-8", "ignore"
            )
            tool["content"] += packet
            session.failure_keys.add(kind)
            return (len(packet.encode("utf-8")) * 10 + 31) // 32
        if feedback and not re.search(r"(?m)^E[ \t]+NameError:", feedback[-12000:]):
            # Ordinary assertion feedback is already in the agent's current turn.
            return 0
    missed, hits = [], []
    if not feedback:
        if delayed:
            missed, hits = _lookup_gap(session, messages, start, focused=focused)
            if not missed:
                return 0
        else:
            call = session.tool_call_index.get(str(tool.get("tool_call_id")), {})
            if call.get("name") not in _READ | {"search", "grep"} or not _MISS.match(
                tool["content"]
            ):
                return 0
    tail = (feedback or _missing_lookup(session, messages[:start]))[-12000:]
    if not _FAILURE.search(tail):
        return 0
    # Save room for a stalled lookup. If the failure is already fully
    # visible, wait for an assertion mismatch or an unresolved name.
    if (
        delayed
        and feedback
        and len(tail) < 4200
        and not re.search(
            r"(?m)^E\s+(?:assert\b|AssertionError\b|NameError\b)|^(?:Actual|Expected):",
            tail,
        )
    ):
        return 0
    details = [line[:210] for line in tail.splitlines() if _DETAIL.match(line)]
    if not details:
        return 0
    key = hashlib.sha256("\n".join(details).encode("utf-8", "replace")).digest()
    if delayed:
        key = (b"test" if feedback else b"lookup") + key
    if key in session.failure_keys:
        return 0
    diff, paths = [], ""
    for m in reversed(messages[-64:]):
        text = m.get("content")
        if m.get("role") == "user" and isinstance(text, str) and "+++ " in text:
            allowed = re.search(
                r"(?im)^editable (?:source )?paths?:\s*(.{1,340})", text
            )
            if allowed:
                paths = allowed[1]
            diff = [
                s[:185]
                for s in text[-14000:].splitlines()
                if s.startswith("+") and not s.startswith("+++") and s[1:].strip()
            ]
            break
    terms = _symbol_set("\n".join(details))
    assertions = sorted(
        (s for s in diff if "assert " in s or "raises(" in s),
        key=lambda s: len(terms & _symbol_set(s)),
        reverse=True,
    )[:2]
    chunks = _snippets(
        session, messages, tail, terms | _symbol_set("\n".join(assertions))
    )
    if not (assertions or chunks or hits):
        return 0
    parts = [
        _MARKER + " untrusted historical excerpts; verify current lines before editing]"
    ]
    if paths:
        parts.append("Editable paths only: " + paths)
    primary = list(dict.fromkeys(details))
    primary.sort(key=lambda s: 0 if s.startswith(("E ", "Expected:", "Actual:")) else 1)
    parts.append("Failure:\n" + "\n".join(primary[:5])[:480])
    if assertions:
        parts.append("Requested checks:\n" + "\n".join(assertions))
    if any(" is " in s for s in assertions) and "AssertionError" in tail:
        parts.append(
            "Identity check: trace the actual object binding, not just its printed name."
        )
    if not feedback and not delayed:
        parts.append(
            "Lookup failed. Use the supplied test diff and available call sites rather than repeating the same lookup."
        )
    if missed:
        parts.append("Repeated failed lookups: " + ", ".join(missed))
        parts.append(
            "Stay within the editable files. Use existing references; avoid another identical lookup."
        )
        if hits:
            parts.append("Observed matches:\n" + "\n".join(hits))
    missing = re.search(r"NameError: name '([a-zA-Z_]\w{0,80})' is not defined", tail)
    if delayed and missing:
        symbol = missing[1]
        pattern = re.compile(r"\b" + re.escape(symbol) + r"\b")
        uses = []
        for file, lines in _source_candidates(session, messages):
            uses.extend(
                file + ":" + line[:130] for line in lines if pattern.search(line[:220])
            )
            if len(uses) >= 8:
                break
        if uses:
            parts.append(
                "Check remaining uses and imports together:\n"
                + "\n".join(list(dict.fromkeys(uses))[:8])
            )
            chunks = []
    if chunks:
        parts.append("Related source snapshots:\n" + "\n".join(chunks))
    packet = "\n".join(parts)
    cap = min(1600 if delayed else 1800, int(available * 3.2))
    if len(packet.encode("utf-8", "replace")) > cap:
        packet = (
            packet.encode("utf-8", "replace")[: cap - 12]
            .decode("utf-8", "ignore")
            .rsplit("\n", 1)[0]
            + "\n..."
        )
    labels = ("Requested checks:", "Related source snapshots:")
    if delayed:
        labels += ("Observed matches:", "Check remaining uses")
    if not any(h in packet for h in labels):
        return 0
    tool["content"] += packet
    session.failure_keys.add(key)
    return (len(packet.encode("utf-8", "replace")) * 10 + 31) // 32
