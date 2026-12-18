"""Working-set regression cases from kvmem-vllm plus structured tool calls."""
import argparse
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from launcher.working_set_pins import (PinConfig, WorkingSetPins, add_pin_args, command_kind,
                                       pin_config_from_args, tool_output)

FILE = ['def handler(request, response):', '    payload = parse_body(request.body)', '    if payload is None:',
        '        return response.error(400)', '    result = compute_result(payload)',
        '    response.send(result, status=200)', '    log_request(request, result)']


class Conversation:
    """Rendered locality spans and their text, as the gateway sees them (one token per character)."""

    def __init__(self):
        self.spans, self.text = [], {}
        self.add('user', 'Fix the handler bug in src/app.py')

    def add(self, role, text):
        begin = self.spans[-1]['end'] if self.spans else 100
        end = begin + max(1, len(text))
        self.spans.append(dict(begin=begin, end=end, role=role))
        self.text[(begin, end)] = text
        return begin, end

    def call(self, command):
        return self.add('assistant', 'Let me look.\n<tool_call>\n<function=bash>\n<parameter=command>\n%s\n'
                                     '</parameter>\n</function>\n</tool_call>' % command)

    def result(self, output):
        body = json.dumps({'returncode': 0, 'output': output})
        return self.add('tool', '<tool_response>\n%s\n</tool_response>' % body)

    def span_text(self, begin, end):
        return self.text[(begin, end)]


def run(pins, conv, owner='s', mandatory=()):
    return pins.update(owner, conv.spans, conv.span_text, list(mandatory))


def test_command_kinds_follow_the_trajectory_analysis():
    assert command_kind('cd /app && cat src/app.py') == 'read'
    assert command_kind("sed -n '10,40p' src/app.py") == 'read'
    assert command_kind("sed -i 's/a/b/' src/app.py") == 'edit'
    assert command_kind('cd /app && python -m pytest tests -q') == 'run'
    assert command_kind('ls -la') == 'other'


def test_tool_output_reads_json_inside_tool_response():
    rendered = '<tool_response>\n%s\n</tool_response>' % json.dumps({'returncode': 0, 'output': 'a\nb'})
    assert tool_output(rendered) == 'a\nb'
    assert tool_output('<tool_response>\nplain text\n</tool_response>') == 'plain text'


def test_redundant_reread_is_detected_and_pinned():
    pins = WorkingSetPins(PinConfig(reread_steps=10, cap_tokens=100000))
    conv = Conversation()
    conv.call('cat src/app.py'); conv.result('\n'.join(FILE))
    conv.call('ls'); conv.result('src tests')
    _, info = run(pins, conv)
    assert info['new_redundant_rereads'] == 0
    conv.call("sed -n '1,7p' src/app.py"); reread = conv.result('\n'.join(FILE))
    _, info = run(pins, conv)
    assert info['new_redundant_rereads'] == 1 and info['session_redundant_rereads'] == 1
    # the re-read is this request's new input: not pinned yet
    assert all(p['begin'] != reread[0] for p in run(pins, conv)[0])
    conv.call('ls tests'); conv.result('test_app.py')
    extra, info = run(pins, conv)
    assert [(p['begin'], p['end'], p['kind']) for p in extra] == [(reread[0], reread[1], 'tool-result')]
    assert info['by_kind']['reread'] == 1


def test_reread_after_a_recent_edit_is_verification():
    pins = WorkingSetPins(PinConfig(reread_steps=10, cap_tokens=100000))
    conv = Conversation()
    conv.call('cat src/app.py'); conv.result('\n'.join(FILE))
    conv.call("sed -i 's/400/422/' src/app.py"); conv.result('')
    conv.call('cat src/app.py'); conv.result('\n'.join(FILE))
    _, info = run(pins, conv)
    assert info['session_rereads'] == 1 and info['session_redundant_rereads'] == 0


def test_edit_and_read_pins_respect_their_step_windows():
    pins = WorkingSetPins(PinConfig(edit_steps=2, read_steps=1, cap_tokens=100000))
    conv = Conversation()
    edit = conv.call("sed -i 's/400/422/' src/app.py"); conv.result('')
    read = conv.call('cat src/app.py'); out = conv.result('\n'.join(FILE))
    conv.call('ls'); conv.result('src')
    extra, info = run(pins, conv)
    # step 3 now: the edit (step 1) is outside edit_steps=2; the read (step 2) is outside read_steps=1
    assert extra == [] and info['step'] == 3
    pins2 = WorkingSetPins(PinConfig(edit_steps=3, read_steps=2, cap_tokens=100000))
    extra, _ = run(pins2, conv)
    assert [(p['begin'], p['kind']) for p in extra] == [(edit[0], 'tool-call'), (out[0], 'tool-result')]
    assert read[0] not in [p['begin'] for p in extra]


def test_rank_before_native_budgeting_and_skip_only_fully_covered_spans():
    conv = Conversation()
    conv.call('cat src/app.py'); first = conv.result('\n'.join(FILE))
    conv.call('cat src/other.py'); second = conv.result('\n'.join(line + ' # other' for line in FILE))
    conv.call('ls'); conv.result('src')
    policy = WorkingSetPins(PinConfig(read_steps=10, cap_tokens=32))
    extra, info = run(policy, conv)
    assert [p['begin'] for p in extra] == [second[0], first[0]] and info['candidate_spans'] == 2
    partial = [dict(begin=second[0], end=second[1]-1)]
    assert run(policy, conv, mandatory=partial)[0] == extra
    mandatory = [dict(begin=second[0], end=second[1], kind='explicit')]
    extra, _ = run(WorkingSetPins(PinConfig(read_steps=10, cap_tokens=10**6)), conv, mandatory=mandatory)
    assert [p['begin'] for p in extra] == [first[0]]


def test_state_is_incremental_and_rebuilt_when_history_changes():
    pins = WorkingSetPins(PinConfig(reread_steps=10, cap_tokens=100000))
    conv = Conversation()
    conv.call('cat src/app.py'); conv.result('\n'.join(FILE))
    seen = []
    def counting(begin, end):
        seen.append((begin, end))
        return conv.span_text(begin, end)
    pins.update('s', conv.spans, counting, [])
    first = len(seen)
    conv.call('ls'); conv.result('src')
    pins.update('s', conv.spans, counting, [])
    assert len(seen) == first + 2                   # only the two new spans were decoded
    rewritten = [dict(s) for s in conv.spans]
    rewritten[2]['end'] -= 1                         # compaction rewrote an earlier tool result
    seen.clear()
    def any_text(begin, end):
        seen.append((begin, end))
        return conv.text.get((begin, end), '')
    pins.update('s', rewritten, any_text, [])
    # rebuilt from the start: every assistant and tool span is decoded again (user spans never are)
    assert len(seen) == sum(1 for s in rewritten if s['role'] in ('assistant', 'tool'))
    pins.release('s')
    assert run(pins, conv)[1]['session_rereads'] == 0


def test_config_and_arguments():
    assert not PinConfig().enabled
    with pytest.raises(ValueError):
        PinConfig(read_steps=-1)
    parser = argparse.ArgumentParser()
    add_pin_args(parser)
    config = pin_config_from_args(parser.parse_args(['--pin-reread-steps', '20', '--pin-edit-steps', '20']))
    assert config.enabled and config.cap_tokens is None and config.ratio_ppm == 200000
    assert config.reread_steps == 20 and config.read_steps == 0 and config.edit_steps == 20
    assert pin_config_from_args(parser.parse_args([])) == PinConfig()
    assert PinConfig(read_steps=1, cap_tokens=8192).ratio_ppm == 200000
    assert not PinConfig(read_steps=2, cap_tokens=0).enabled
    for text, ppm in (('0', 0), ('1', 1000000), ('.29', 290000), ('0.123456', 123456)):
        cfg = pin_config_from_args(parser.parse_args(['--pin-read-steps', '5', '--pin-ratio', text, '--pin-cap', '8192']))
        assert cfg.ratio_ppm == ppm and cfg.cap_tokens == 8192 and cfg.enabled == bool(ppm)
    for text in ('NaN', '-1', '1.01', '0.0000001', 'inf'):
        with pytest.raises(SystemExit):
            parser.parse_args(['--pin-ratio', text])
    for kwargs in (dict(cap_tokens=-1), dict(cap_tokens=2**32), dict(ratio_ppm=True), dict(ratio_ppm=1000001)):
        with pytest.raises(ValueError):
            PinConfig(**kwargs)


def test_native_calls_match_shell_policy_and_preserve_parallel_slots():
    from launcher.working_set_pins import tool_commands
    cfg = PinConfig(read_steps=20, reread_steps=40, edit_steps=20)
    conv = Conversation()
    edits = [('read', {'path': 'app.py'}), ('read_file', {'file_path': 'app.py'}),
             ('edit', {'file_path': 'app.py', 'new_string': 'change'}), ('bash', {'command': 'cat app.py'})]
    for name, args in edits:
        conv.call('opaque')
        conv.spans[-1]['commands'] = tool_commands([dict(function=dict(name=name, arguments=json.dumps(args)))])
        conv.result('\n'.join(FILE) if name != 'edit' else 'ok')
    conv.add('assistant', 'done')
    pins, info = WorkingSetPins(cfg).update('a', conv.spans, lambda a, b: conv.text[a, b])
    assert info['by_kind'] == dict(edit=1, reread=1, read=2)
    assert info['new_redundant_rereads'] == 1
    assert info['new_rereads'] == 2
    assert [p['begin'] for p in pins] == [conv.spans[i]['begin'] for i in (5, 4, 8, 2)]


def test_owner_switch_expiry_and_disabled_policy():
    conv = Conversation()
    conv.call('cat app.py')
    conv.result('text')
    conv.call('ls')
    assert not run(WorkingSetPins(PinConfig()), conv)[0]
    policy = WorkingSetPins(PinConfig(read_steps=2))
    saved = run(policy, conv, 'A')[0]
    assert saved and not run(policy, Conversation(), 'B')[0]
    assert run(policy, conv, 'A')[0] == saved
    conv.call('ls')
    assert not run(policy, conv, 'A')[0]


def test_same_length_rewrite_invalidates_cached_lines():
    conv = Conversation()
    conv.call('cat app.py')
    key = conv.result('\n'.join(FILE))
    conv.spans[-1]['fingerprint'] = '1'
    conv.call('cat app.py')
    conv.result('\n'.join(FILE))
    conv.add('assistant', 'done')
    policy = WorkingSetPins(PinConfig(reread_steps=40))
    def select():
        return policy.update('a', conv.spans, lambda a, b: conv.text[a, b])[0]
    assert len(select()) == 1
    conv.spans[2]['fingerprint'] = '2'
    conv.text[key] = conv.text[key].replace('a', 'z').replace('e', 'x')
    assert not select()
