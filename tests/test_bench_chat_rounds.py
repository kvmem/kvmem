"""Offline chat benchmark regression tests using a loopback endpoint."""

import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bench_chat_rounds as bench


def reply(content=None, reason='stop', **extra):
    return {'choices': [dict(message=dict(content=content, **extra), finish_reason=reason)]}


class ChatRoundsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cases = Path(temp.name) / 'cases.jsonl'
        self.output = Path(temp.name) / 'report.json'
        self.cases.write_text('{"id":"a","prompt":"2+2?","expected":"4"}\n'
                              '{"id":"b","messages":[{"role":"user","content":"天的颜色？"}],'
                              '"expected":"蓝"}\n', encoding='utf-8-sig')
        self.calls = []
        self.responses = []
        self.url = self.serve()

    def serve(self):
        calls, responses = self.calls, self.responses

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                calls.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                response = responses.pop(0)
                if isinstance(response, int):
                    self.send_error(response)
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(response if isinstance(response, bytes) else json.dumps(response).encode())

        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return f'http://127.0.0.1:{server.server_port}/v1/'

    def run_cli(self, *args):
        argv = ['--base-url', self.url, '--cases', str(self.cases), '--output', str(self.output),
                '--engine', 'test', '--hardware', 'cpu', '--model', 'local', '--context', '8192',
                '--quantization', 'q4', '--kv', 'f16', *args]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return bench.main(argv)

    def test_round_order_scores_and_request_fields(self):
        self.responses.extend([reply(' 4\n'), reply('蓝'), reply('wrong'), reply('蓝'),
                               reply('4'), reply('I cannot answer.')])
        self.responses[0].update(usage={'prompt_tokens': 1200, 'completion_tokens': 1})
        self.assertEqual(self.run_cli('--reasoning-effort', 'none'), 0)
        report = json.loads(self.output.read_bytes())
        self.assertEqual(report['cases_sha256'], hashlib.sha256(self.cases.read_bytes()).hexdigest())
        self.assertEqual(report['config']['context'], 8192)
        self.assertEqual([r['score'] for r in report['rounds']], [2, 1, 1])
        self.assertEqual(report['results'][0]['usage']['prompt_tokens'], 1200)
        self.assertEqual([r['id'] for r in report['results']], ['a', 'b'] * 3)
        self.assertEqual([r['round'] for r in report['results']], [1, 1, 2, 2, 3, 3])
        self.assertTrue(all(r['seconds'] >= 0 for r in report['results']))
        summary = report['summary']
        self.assertEqual(summary['mean_round_score'], 4 / 3)
        self.assertEqual(summary['refusals'], 0)
        self.assertEqual(summary['accuracy'], 4 / 6)
        self.assertAlmostEqual(summary['score_per_minute'], 240 / summary['seconds'])
        self.assertIsNone(report['vram']['peak_mib'])
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(self.calls[0], ('/v1/chat/completions', dict(
            model='local', stream=False, temperature=0, max_tokens=64, reasoning_effort='none',
            messages=[{'role': 'user', 'content': '2+2?'}])))
        self.assertEqual(self.calls[:2], self.calls[2:4])
        self.assertEqual(self.calls[:2], self.calls[4:])

    def test_failures_refusals_and_truncation_stay_in_denominator(self):
        self.responses.extend([503, b'bad json', reply(refusal='declined'), reply('蓝', reason='length'),
                               {'error': {'type': 'server_error'}}, reply(''), {}, reply('蓝')])
        with patch.object(bench.subprocess, 'check_output', side_effect=FileNotFoundError):
            self.assertEqual(self.run_cli('--rounds', '4', '--gpu', '0'), 1)
        report = json.loads(self.output.read_bytes())
        self.assertEqual(report['vram']['status'], 'unavailable')
        self.assertIsNone(report['vram']['peak_mib'])
        self.assertEqual(report['summary']['accuracy'], 1 / 8)
        self.assertEqual(report['summary']['failure_rate'], 6 / 8)
        self.assertEqual(report['summary']['refusal_rate'], 1 / 8)
        self.assertEqual(report['results'][2]['status'], 'refused')
        self.assertIn('503', report['results'][0]['error'])

    def test_invalid_inputs_rejected_before_first_request(self):
        for args in [('--rounds', '0'), ('--temperature', 'nan'), ('--timeout', 'inf'),
                     ('--base-url', 'http://example.org/v1'), ('--output', str(self.cases)),
                     ('--output', str(self.output.parent / 'missing' / 'report.json'))]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.run_cli(*args)
        for data in [b'', b'[]', b'invalid', b'{"id":"x","prompt":"?","expected":"ok"}\n' * 2,
                     b'{"id":"a","expected":"4","prompt":" ","messages":[]}',
                     b'{"id":"a","expected":"4","messages":[]}']:
            with self.subTest(data=data), self.assertRaises(ValueError):
                bench.load_cases(data)
        self.assertEqual(self.calls, [])

    def test_timeout_does_not_drop_following_case(self):
        with patch.object(bench.OPENER, 'open', side_effect=TimeoutError('timed out')) as opened:
            self.assertEqual(self.run_cli('--rounds', '1', '--timeout', '10'), 1)
        self.assertEqual(opened.call_count, 2)
        self.assertEqual(opened.call_args.kwargs['timeout'], 10)
        report = json.loads(self.output.read_bytes())
        self.assertEqual(report['summary']['score_per_minute'], 0)
        self.assertEqual(report['summary']['failure_rate'], 1)

    def test_device_peak_is_sampled_maximum(self):
        stop = Mock()
        stop.wait.side_effect = [False, False, True]
        metrics = dict(samples=0, peak_mib=None)
        with patch.object(bench.subprocess, 'check_output', side_effect=[b'90', b'110', b'80']):
            bench.sample_vram('0', stop, metrics)
        self.assertEqual(metrics, dict(samples=3, peak_mib=110, status='sampled'))


if __name__ == '__main__':
    unittest.main()
