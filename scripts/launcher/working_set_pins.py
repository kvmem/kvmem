"""Gateway working-set pins (opt-in): keep an agent's recent working set inside the KVMem window.

Under a bounded window an agent re-reads files whose content is already in its history, and often reads the same
content again after reading it back: the window is reselected at every tool call, and content that was just read
back can be dropped again (KVMem K=32K on DeepSWE: 55% of the commands added over full context are redundant
re-reads, and 61% of those repeat an earlier re-read). This policy adds mandatory spans to a request's plan, so the
reselection keeps them:

  edits     assistant turns whose tool call edits files, from the last ``edit_steps`` steps (the agent's own record
            of what it changed; files edited earlier are a third of the redundant re-reads)
  rereads   tool results that re-read content already in the history, kept until ``reread_steps`` steps pass
            without that content being re-read again
  reads     tool results of read commands (cat, sed -n, grep, head, ...) from the last ``read_steps`` steps

Candidates are taken in that order, newest first, until ``cap_tokens`` (counted in whole KV blocks) is used. Spans
the plan already pins and the new input of the request (after the last assistant turn) are skipped.

A re-read is a read command whose output has at least five non-trivial lines (line numbers stripped) and at least
half of them already appeared earlier: in an earlier tool output or in the agent's own commands. It is redundant
unless the file was changed in the last three steps (a write command named it, or the output shows lines the agent
wrote): the definition of benchmarks' trajectory analysis (TRAJECTORY-ANALYSIS-20261206), so the gateway's counts
and the offline analysis agree.

The state is per session and incremental: each request decodes only its new locality spans. A history that changed
before the processed prefix (compaction) is rebuilt from the request's spans.
"""
# Ported from kvmem-vllm d7a4bf4c, src/vllm_kvmem/apps/working_set_pins.py.
# Gateways can supply structured calls and a fingerprint of the rendered span.
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import os
import re

__all__ = ['PinConfig', 'WorkingSetPins', 'add_pin_args', 'pin_config_from_args', 'tool_commands']

_RUN = re.compile(
    r"pytest|unittest|\bnpm\b|\bnpx\b|\byarn\b|\bpnpm\b|\bjest\b|vitest|mocha|\bgo (?:test|build|run|vet)\b|"
    r"\bcargo\b|\bmake\b|\btsc\b|\bnode\b|\bbun\b|\bdeno\b|\bmvn\b|gradle|\bruby\b|rspec|\bphp\b|composer|"
    r"dotnet|\bbash\s+\S+\.sh|\bsh\s+\S+\.sh|(?:^|[;&|]\s*)\./\S+|python3?\s+(?:-m\s+\S+|[\w./-]+\.py)|pip\b|"
    r"subprocess|\bgcc\b|\bg\+\+|cmake|\bjava\b|\bswift\b|\bmix\b|\bdune\b|\bstack\b|\bcabal\b")
_WRITE = re.compile(r"sed -i|perl -pi|(?<![0-9&])>>?\s*(?!/dev/null|&)\S|write_text|\.write\(|['\"][wa]['\"]|"
                    r"git (?:apply|checkout|stash|restore|reset|commit)|\bpatch\b|\bmv\b|\bcp\b|\brm\b|\bmkdir\b|truncate")
_WRITE_ANY = re.compile(_WRITE.pattern + r"|\btee\b|apply_patch|\bed\s|prettier --write|black\s|ruff .*--fix|"
                        r"gofmt -w|rustfmt")
_READ = re.compile(r"\b(?:cat|nl|head|tail|less|bat|awk|grep|rg|ag|egrep)\b|sed -n|git (?:show|diff|log|grep)|"
                   r"\.read\(|readlines")
_PATH = re.compile(r"(?<![\w.-])((?:[\w.-]+/)*[\w-][\w.-]*\.[A-Za-z][A-Za-z0-9]{0,7})(?![\w/])")
_NUMBER = re.compile(r"^(?:[\w./-]+[:-])?\s*\d+\s*[:\t|-]\s?")
_COMMAND = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>", re.S)
_RESPONSE = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)
VERIFY_STEPS = 3          # a re-read within this many steps of a change to its file is a verification


def command_kind(command):
    """'run', 'edit', 'read' or 'other', as the trajectory analysis classifies a shell command."""
    c = re.sub(r"^\s*cd\s+\S+\s*&&\s*", "", command)
    if _RUN.search(c):
        return 'run'
    if _WRITE.search(c) and not re.search(r"\.read\(", c) and not re.search(r"sed -n|\bcat\b|\bgrep\b", c.split(">")[0]):
        return 'edit'
    if _WRITE.search(c) and re.search(r"['\"][wa]['\"]|\.write\(|write_text|sed -i|perl -pi", c):
        return 'edit'
    if _READ.search(c):
        return 'read'
    return 'other'


def edits_files(command):
    return command_kind(command) != 'read' and bool(_WRITE_ANY.search(command))


def file_targets(command):
    return {os.path.basename(t) for t in _PATH.findall(command)}


def line_hashes(text):
    """Hashes of the non-trivial lines of `text`, line-number prefixes (cat -n, nl, grep -n) stripped."""
    out = []
    for line in text.splitlines():
        line = " ".join(_NUMBER.sub("", line.strip(), count=1).split())
        if len(line) >= 12 and sum(ch.isalnum() for ch in line) >= 6:
            out.append(hashlib.blake2b(line.encode("utf-8", "ignore"), digest_size=8).digest())
    return out


def tool_output(text):
    """The output of one rendered tool result: the <tool_response> body, or its JSON "output" field."""
    m = _RESPONSE.search(text)
    body = m.group(1) if m else text
    try:
        value = json.loads(body)
    except ValueError:
        return body
    if isinstance(value, dict) and 'output' in value:
        return str(value.get('output') or '')
    return body


def tool_commands(calls):
    """One (text, explicit kind) per call, including placeholders for unknown tools.

    Shell commands keep the original classifier. Native tools supply the kind
    from their name so e.g. an edit to a file named "cat.py" stays an edit.
    """
    commands = []
    for call in calls or ():
        call = call if isinstance(call, dict) else {}
        fn = call.get('function', call)
        fn = fn if isinstance(fn, dict) else {}
        name = str(fn.get('name', '')).lower()
        args = fn.get('arguments', fn.get('input', {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        args = args if isinstance(args, dict) else {}
        path = str(args.get('path') or args.get('file_path') or args.get('filePath') or args.get('filename') or '')
        if name in ('read', 'read_file', 'readfile', 'grep', 'glob', 'search_file', 'search_files') or (
                name == 'str_replace_editor' and args.get('command') == 'view'):
            commands.append((path, 'read'))
        elif name in ('edit', 'write', 'edit_file', 'write_file', 'multiedit', 'apply_patch', 'str_replace_editor'):
            body = next((args[k] for k in ('new_string', 'new_str', 'newText', 'content', 'patch', 'input') if k in args), '')
            commands.append((path + '\n' + str(body), 'edit'))
        else:
            commands.append((str(args.get('command') or args.get('cmd') or ''), None))
    return commands


@dataclass(frozen=True)
class PinConfig:
    read_steps: int = 0
    reread_steps: int = 0
    edit_steps: int = 0
    cap_tokens: int = 8192
    block_tokens: int = 32

    def __post_init__(self):
        for name in ('read_steps', 'reread_steps', 'edit_steps', 'cap_tokens', 'block_tokens'):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError('Working-set pin %s must be a non-negative integer' % name)
        if self.block_tokens == 0:
            raise ValueError('Working-set pins need a positive block size')

    @property
    def enabled(self):
        return bool(self.read_steps or self.reread_steps or self.edit_steps) and self.cap_tokens > 0


@dataclass
class _Span:
    begin: int
    end: int
    role: str
    step: int
    read: bool = False
    edit: bool = False
    reread: bool = False          # a redundant re-read
    last_use: int = 0             # for re-reads: the step it, or a later re-read of its content, happened
    lines: frozenset = frozenset()


@dataclass
class _Session:
    keys: list = field(default_factory=list)          # (begin, end, role) of the processed locality spans
    spans: list = field(default_factory=list)
    seen: dict = field(default_factory=dict)          # line hash -> (step, from the agent's command)
    last_edit: dict = field(default_factory=dict)     # file basename -> step
    pending: deque = field(default_factory=deque)     # commands of the last assistant turn not yet paired
    reread_lines: dict = field(default_factory=dict)  # line hash -> indices of re-read spans holding it
    step: int = 0                                     # assistant turns processed
    redundant: int = 0
    rereads: int = 0


class WorkingSetPins:
    """Per-session state and the pins of each request. Thread-safe per session only when calls for one session are
    serialized, as the gateway does (one request per session at a time)."""

    def __init__(self, config):
        if not isinstance(config, PinConfig):
            raise TypeError('WorkingSetPins needs a PinConfig')
        self.config = config
        self._sessions = {}

    def release(self, owner):
        self._sessions.pop(owner, None)

    def update(self, owner, locality_spans, span_text, mandatory=()):
        """Process the request's new spans; return (mandatory span dicts to add, diagnostics).

        `locality_spans`: the plan's ordered {'begin','end','role'} message spans; `span_text(begin, end)`: the
        decoded text of a token range; `mandatory`: the plan's existing mandatory spans (not pinned twice)."""
        keys = [(int(s['begin']), int(s['end']), str(s['role']), s.get('fingerprint')) for s in locality_spans]
        session = self._sessions.get(owner)
        if session is None or keys[:len(session.keys)] != session.keys:
            session = self._sessions[owner] = _Session()
        new_rereads = new_redundant = 0
        for i in range(len(session.keys), len(keys)):
            key = keys[i]
            kind = self._process(session, *key[:3], span_text, locality_spans[i].get('commands'))
            new_rereads += kind in ('reread', 'redundant')
            new_redundant += kind == 'redundant'
            session.keys.append(key)
        pins, used = self._select(session, keys, mandatory)
        info = dict(pinned_tokens=used, pinned_spans=len(pins), step=session.step,
                    by_kind={k: sum(1 for p in pins if p['why'] == k) for k in ('edit', 'reread', 'read')},
                    new_rereads=new_rereads, new_redundant_rereads=new_redundant,
                    session_rereads=session.rereads, session_redundant_rereads=session.redundant)
        return [dict(begin=p['begin'], end=p['end'], kind=p['kind']) for p in pins], info

    # ------------------------------------------------------------------------------------------------------------

    def _process(self, session, begin, end, role, span_text, commands=None):
        if role == 'assistant':
            session.step += 1
            if commands is None:
                commands = [(c, None) for c in _COMMAND.findall(span_text(begin, end))]
            span = _Span(begin, end, role, session.step)
            for command, kind in commands:
                for h in line_hashes(command):
                    session.seen[h] = (session.step, True)
                if kind == 'edit' or (kind is None and edits_files(command)):
                    span.edit = True
                    for target in file_targets(command):
                        session.last_edit[target] = session.step
            session.pending = deque(commands)
            session.spans.append(span)
            return 'assistant'
        if role != 'tool':
            # user and system turns are neither the agent's commands nor tool output: the trajectory
            # analysis does not count them as seen content either
            session.spans.append(_Span(begin, end, role, session.step))
            return role
        text = span_text(begin, end)
        command, explicit = session.pending.popleft() if session.pending else ('', None)
        lines = line_hashes(tool_output(text))
        kind = explicit or command_kind(command)
        span = _Span(begin, end, role, session.step, read=kind == 'read')
        result = 'tool'
        if kind == 'read' and len(lines) >= 5:
            known = [session.seen[h] for h in lines if h in session.seen]
            if len(known) >= 0.5 * len(lines):
                session.rereads += 1
                result = 'reread'
                last_seen = sorted(k[0] for k in known)[len(known) // 2]
                changes = [session.last_edit[t] for t in file_targets(command)
                           if t in session.last_edit and session.last_edit[t] >= last_seen]
                own = [k[0] for k in known if k[1]]
                if len(own) >= max(2, 0.1 * len(lines)):
                    changes.append(max(own))
                if not changes or session.step - max(changes) > VERIFY_STEPS:
                    session.redundant += 1
                    result = 'redundant'
                    span.reread, span.last_use, span.lines = True, session.step, frozenset(lines)
                    # content re-read again renews the re-reads that held it
                    for index in {i for h in lines for i in session.reread_lines.get(h, ())}:
                        session.spans[index].last_use = session.step
                    for h in span.lines:
                        session.reread_lines.setdefault(h, set()).add(len(session.spans))
        for h in lines:
            session.seen[h] = (session.step, False)
        session.spans.append(span)
        return result

    def _select(self, session, keys, mandatory):
        cfg = self.config
        if not cfg.enabled or not keys:
            return [], 0
        last_assistant = max((i for i, k in enumerate(keys) if k[2] == 'assistant'), default=-1)
        history_end = keys[last_assistant][1] if last_assistant >= 0 else 0
        pinned = [(int(m['begin']), int(m['end'])) for m in mandatory]
        block = cfg.block_tokens

        def cost(span):
            return (-(-span.end // block) - span.begin // block) * block

        def overlaps(span):
            return any(span.begin < e and b < span.end for b, e in pinned)

        candidates = []
        now = session.step
        history = [s for s in session.spans if s.end <= history_end]
        if cfg.edit_steps:
            candidates += [('edit', 'tool-call', s) for s in reversed(history)
                           if s.edit and now - s.step < cfg.edit_steps]
        if cfg.reread_steps:
            rereads = sorted((s for s in history if s.reread and now - s.last_use < cfg.reread_steps),
                             key=lambda s: (s.last_use, s.begin), reverse=True)
            candidates += [('reread', 'tool-result', s) for s in rereads]
        if cfg.read_steps:
            candidates += [('read', 'tool-result', s) for s in reversed(history)
                           if s.read and not s.reread and now - s.step < cfg.read_steps]
        pins, used, taken = [], 0, set()
        for why, kind, span in candidates:
            if id(span) in taken or overlaps(span):
                continue
            c = cost(span)
            if used + c > cfg.cap_tokens:
                continue
            taken.add(id(span))
            used += c
            pins.append(dict(begin=span.begin, end=span.end, kind=kind, why=why))
        pins.sort(key=lambda p: p['begin'])
        return pins, used


def add_pin_args(parser):
    group = parser.add_argument_group('working-set pins (KVMem backend; default off)')
    group.add_argument('--pin-edit-steps', type=int, default=0, metavar='STEPS',
                       help='Pin assistant turns whose tool call edits files, from the last STEPS steps')
    group.add_argument('--pin-reread-steps', type=int, default=0, metavar='STEPS',
                       help='Pin redundant re-reads until STEPS steps pass without their content being re-read')
    group.add_argument('--pin-read-steps', type=int, default=0, metavar='STEPS',
                       help='Pin the outputs of read commands from the last STEPS steps')
    group.add_argument('--pin-cap', type=int, default=8192, metavar='TOKENS',
                       help='Most tokens (whole KV blocks) the pins may hold; keep well below the selection budget K')
    return group


def pin_config_from_args(args, block_tokens=32):
    return PinConfig(read_steps=args.pin_read_steps, reread_steps=args.pin_reread_steps,
                     edit_steps=args.pin_edit_steps, cap_tokens=args.pin_cap, block_tokens=block_tokens)
